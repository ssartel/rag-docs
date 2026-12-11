"""Find the chunks for a question: vector search, full-text search, or both fused with RRF.

The three modes return the same Retrieved values, so the API, the command line, the
evaluation script and the answer step (stage 4) treat them alike. Every result
keeps what each search method said about it: its rank and score in the vector search and in
the full-text search, as far as that method was used and found it. That is the debug view.

The question is embedded as it is, without an instruction prefix: BAAI/bge-m3 embeds
questions and passages the same way. A model that needs a prefix ("query: ...", as the e5
models do) would need it added here.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from psycopg import Connection

from rag_docs.embeddings import Embedder
from rag_docs.search.fusion import reciprocal_rank_fusion
from rag_docs.storage.search import SearchHit, text_search, vector_search


class SearchMode(StrEnum):
    VECTOR = "vector"
    TEXT = "text"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class MethodResult:
    """Where one search method put a chunk: its rank (starting at 1) and its own score."""

    rank: int
    score: float


@dataclass(frozen=True, slots=True)
class Retrieved:
    """A chunk found for a question.

    score orders the results and means what the mode means: the cosine similarity for
    "vector", ts_rank for "text", the RRF score for "hybrid". vector and text are None when
    that method was not used or did not find the chunk.
    """

    hit: SearchHit
    score: float
    vector: MethodResult | None
    text: MethodResult | None


def retrieve(
    conn: Connection,
    embedder: Embedder,
    question: str,
    *,
    mode: SearchMode,
    top_k: int,
    candidates: int,
    rrf_k: int,
) -> list[Retrieved]:
    """Return at most top_k chunks for the question, the best first.

    In hybrid mode each method collects max(candidates, top_k) chunks before the lists are
    fused: fusing two lists of 20 cannot give the best 30. The full-text mode does not call
    the embeddings provider at all.

    Raises ValueError for a question without visible characters, EmbeddingError if the
    provider fails.
    """
    if not question.strip():
        msg = "the question is empty"
        raise ValueError(msg)

    if mode is SearchMode.TEXT:
        return _single(text_search(conn, question, limit=top_k), vector=False)
    embedding = embedder.embed([question])[0]
    if mode is SearchMode.VECTOR:
        return _single(vector_search(conn, embedding, limit=top_k), vector=True)

    depth = max(candidates, top_k)
    vector_hits = vector_search(conn, embedding, limit=depth)
    text_hits = text_search(conn, question, limit=depth)
    # The vector list goes first: it wins ties, and its hit is the one kept for a chunk that
    # both methods found (the same chunk, only the score differs).
    fused = reciprocal_rank_fusion([vector_hits, text_hits], key=_chunk_id, k=rrf_k)
    return [
        Retrieved(
            hit=entry.item,
            score=entry.score,
            vector=_method_result(entry.ranks[0], entry.items[0]),
            text=_method_result(entry.ranks[1], entry.items[1]),
        )
        for entry in fused[:top_k]
    ]


def _single(hits: Sequence[SearchHit], *, vector: bool) -> list[Retrieved]:
    """Results of one method: its own score orders them, and the other method is None."""
    results = []
    for rank, hit in enumerate(hits, start=1):
        method = MethodResult(rank, hit.score)
        results.append(
            Retrieved(
                hit=hit,
                score=hit.score,
                vector=method if vector else None,
                text=None if vector else method,
            )
        )
    return results


def _method_result(rank: int | None, hit: SearchHit | None) -> MethodResult | None:
    if rank is None or hit is None:
        return None
    return MethodResult(rank, hit.score)


def _chunk_id(hit: SearchHit) -> int:
    return hit.chunk_id
