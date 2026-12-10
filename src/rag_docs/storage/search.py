"""Find the stored chunks that match a question.

Vector search: the chunks whose embeddings are nearest to the embedding of the question, by
cosine distance, through the HNSW index of migration 0001.

Every search returns SearchHit values in the order of the search, best first. Their score
means something different for every search method and is comparable only within one list.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from psycopg import Connection
from psycopg.rows import args_row

from rag_docs.ingestion.models import HeadingPath
from rag_docs.storage.documents import to_vector_literal

# pgvector's HNSW index scan returns at most hnsw.ef_search rows, 40 by default: a query
# with LIMIT 50 would silently get 40. The search raises it to the limit for its own query.
_DEFAULT_EF_SEARCH = 40
MAX_SEARCH_LIMIT = 1000
"""The largest number of results one search returns: pgvector accepts hnsw.ef_search up to
1000."""

# ORDER BY the distance itself, ascending: only this form lets PostgreSQL walk the HNSW index
# (vector_cosine_ops) instead of computing the distance to every chunk and sorting. Ordering
# by "1 - distance DESC" would give the same order but could not use the index.
_VECTOR_SEARCH = """
    SELECT c.id, c.document_id, d.source_name, c.number, c.text, c.heading_path, c.page,
           c.embedding <=> %(embedding)s::vector AS distance
    FROM chunks AS c
    JOIN documents AS d ON d.id = c.document_id
    ORDER BY distance
    LIMIT %(limit)s
"""


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A chunk found by a search, with the name of its document and its score.

    score is the cosine similarity for vector search: 1 for the same direction, 0 for
    unrelated vectors, -1 for opposite ones.
    """

    chunk_id: int
    document_id: int
    source_name: str
    number: int
    text: str
    heading_path: HeadingPath
    page: int | None
    score: float


def vector_search(conn: Connection, embedding: Sequence[float], *, limit: int) -> list[SearchHit]:
    """Return the limit chunks nearest to embedding, the most similar first.

    The index is approximate: on a large table a chunk that is really among the nearest can
    occasionally be missed. Raises ValueError unless 1 <= limit <= MAX_SEARCH_LIMIT.
    """
    if not 1 <= limit <= MAX_SEARCH_LIMIT:
        msg = f"limit must be between 1 and {MAX_SEARCH_LIMIT}, got {limit}"
        raise ValueError(msg)
    with conn.transaction(), conn.cursor(row_factory=args_row(_vector_hit)) as cursor:
        # is_local = true: the setting ends with this transaction and never leaks into
        # other queries of a pooled connection.
        cursor.execute(
            "SELECT set_config('hnsw.ef_search', %s, true)",
            (str(max(limit, _DEFAULT_EF_SEARCH)),),
        )
        cursor.execute(_VECTOR_SEARCH, {"embedding": to_vector_literal(embedding), "limit": limit})
        return cursor.fetchall()


def _vector_hit(
    chunk_id: int,
    document_id: int,
    source_name: str,
    number: int,
    text: str,
    heading_path: list[str],
    page: int | None,
    distance: float,
) -> SearchHit:
    # pgvector's cosine distance is 1 - cosine similarity.
    return SearchHit(
        chunk_id, document_id, source_name, number, text, tuple(heading_path), page, 1 - distance
    )
