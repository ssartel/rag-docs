"""Find the stored chunks that match a question.

Vector search: the chunks whose embeddings are nearest to the embedding of the question, by
cosine distance, through the HNSW index of migration 0001.

Full-text search: the chunks that contain words of the question, after PostgreSQL has reduced
both to their stems, ranked by ts_rank, through the GIN index of migration 0001.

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

# The question becomes a tsquery in three steps:
# 1. plainto_tsquery reads it as plain text: punctuation and the tsquery operators a user
#    might type (& | ! : *) are just separators, never syntax. Words are stemmed and stop
#    words dropped, with the 'english' configuration of the text_search column: both sides
#    must be stemmed alike, or "vacations" (-> vacat) would not match "vacation".
# 2. It joins the words with AND (&): a chunk would have to contain every word of the
#    question. Its text form is "'hotel' & 'limit' & ...", lexemes quoted, so replacing
#    " & " with " | " turns it into OR: any word is enough, more words rank higher. A lexeme
#    never contains a space, so the replacement cannot change a lexeme.
# 3. The text is cast back to tsquery.
# Only stop words ("what is it") give an empty tsquery, which matches nothing.
#
# ts_rank counts how often the words of the query occur in the chunk. Normalization 1 divides
# it by 1 + log(number of words in the chunk), so that a long chunk does not win just because
# it repeats common words more often. Ties are ordered by chunk id, so the order is stable.
_TEXT_SEARCH = """
    WITH query AS (
        SELECT CAST(
            replace(plainto_tsquery('english', %(question)s)::text, ' & ', ' | ') AS tsquery
        ) AS q
    )
    SELECT c.id, c.document_id, d.source_name, c.number, c.text, c.heading_path, c.page,
           ts_rank(c.text_search, query.q, 1) AS rank
    FROM query
    CROSS JOIN chunks AS c
    JOIN documents AS d ON d.id = c.document_id
    WHERE c.text_search @@ query.q
    ORDER BY rank DESC, c.id
    LIMIT %(limit)s
"""


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A chunk found by a search, with the name of its document and its score.

    score is the cosine similarity for vector search: 1 for the same direction, 0 for
    unrelated vectors, -1 for opposite ones. For full-text search it is ts_rank: above 0,
    higher when more words of the question occur more often, with no fixed upper limit.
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
    _check_limit(limit)
    with conn.transaction(), conn.cursor(row_factory=args_row(_vector_hit)) as cursor:
        # is_local = true: the setting ends with this transaction and never leaks into
        # other queries of a pooled connection.
        cursor.execute(
            "SELECT set_config('hnsw.ef_search', %s, true)",
            (str(max(limit, _DEFAULT_EF_SEARCH)),),
        )
        cursor.execute(_VECTOR_SEARCH, {"embedding": to_vector_literal(embedding), "limit": limit})
        return cursor.fetchall()


def text_search(conn: Connection, question: str, *, limit: int) -> list[SearchHit]:
    """Return at most limit chunks that contain words of the question, the best ranked first.

    The question is plain text from the user: tsquery operators in it are not interpreted.
    A question of stop words only, or without any word found in the chunks, finds nothing.
    Raises ValueError unless 1 <= limit <= MAX_SEARCH_LIMIT.
    """
    _check_limit(limit)
    with conn.cursor(row_factory=args_row(_hit)) as cursor:
        cursor.execute(_TEXT_SEARCH, {"question": question, "limit": limit})
        return cursor.fetchall()


def _check_limit(limit: int) -> None:
    if not 1 <= limit <= MAX_SEARCH_LIMIT:
        msg = f"limit must be between 1 and {MAX_SEARCH_LIMIT}, got {limit}"
        raise ValueError(msg)


def _hit(
    chunk_id: int,
    document_id: int,
    source_name: str,
    number: int,
    text: str,
    heading_path: list[str],
    page: int | None,
    score: float,
) -> SearchHit:
    # psycopg returns a PostgreSQL array as a list; HeadingPath is a tuple.
    return SearchHit(
        chunk_id, document_id, source_name, number, text, tuple(heading_path), page, score
    )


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
    return _hit(chunk_id, document_id, source_name, number, text, heading_path, page, 1 - distance)
