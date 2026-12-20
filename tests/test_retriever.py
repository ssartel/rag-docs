"""retrieve in its three modes, against a real PostgreSQL with pgvector and a fake embedder."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import psycopg
import pytest

from rag_docs.embeddings import embedding_input
from rag_docs.ingestion.models import Chunk
from rag_docs.search.retriever import MethodResult, SearchMode, retrieve
from rag_docs.storage import documents
from rag_docs.storage.documents import Processing
from rag_docs.storage.search import text_search, vector_search

if TYPE_CHECKING:
    from tests.conftest import FakeEmbedder

pytestmark = pytest.mark.integration

HOTEL = Chunk(0, "Hotel costs are reimbursed up to 120 EUR per night.", ("Travel", "Hotel"))
TAXI = Chunk(1, "Taxi rides are reimbursed after 22:00.", ("Travel", "Transport"))
VACATION = Chunk(2, "Employees get 25 days of paid vacation.", ("Vacation",))
PARKING = Chunk(3, "Parking in the garage is free.", ("Office",))

QUESTION = "What is the hotel limit per night?"


@pytest.fixture
def embedder(embedder: FakeEmbedder) -> FakeEmbedder:
    """The fake embedder, but the question gets the vector of the vacation chunk.

    So vector search puts VACATION first, while full-text search puts HOTEL first: the two
    methods disagree, which is the case fusion is for.
    """
    embed = embedder.embed

    def embed_question_as_vacation(texts: Sequence[str]) -> list[list[float]]:
        aliased = [embedding_input(VACATION) if text == QUESTION else text for text in texts]
        vectors = embed(aliased)
        embedder.calls[-1] = list(texts)  # record what was asked, not the alias
        return vectors

    embedder.embed = embed_question_as_vacation  # type: ignore[method-assign]
    return embedder


@pytest.fixture
def stored(conn: psycopg.Connection, embedder: FakeEmbedder) -> psycopg.Connection:
    chunks = [HOTEL, TAXI, VACATION, PARKING]
    with conn.transaction():
        documents.save_document(
            conn,
            source_name="policy.md",
            size_bytes=1,
            processing=Processing("0" * 64, embedder.model, 1000, 0),
            chunks=chunks,
            vectors=embedder.embed([embedding_input(chunk) for chunk in chunks]),
            existing_id=None,
        )
    embedder.calls.clear()
    return conn


def search(
    conn: psycopg.Connection,
    embedder: FakeEmbedder,
    mode: SearchMode,
    *,
    question: str = QUESTION,
    top_k: int = 4,
    candidates: int = 20,
    rrf_k: int = 60,
) -> list:
    return retrieve(
        conn,
        embedder,
        question,
        mode=mode,
        top_k=top_k,
        candidates=candidates,
        rrf_k=rrf_k,
    )


def test_text_mode_is_full_text_search_without_the_provider(
    stored: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    results = search(stored, embedder, SearchMode.TEXT)

    expected = text_search(stored, QUESTION, limit=4)
    assert [result.hit for result in results] == expected
    assert [result.score for result in results] == [hit.score for hit in expected]
    assert [result.text for result in results] == [
        MethodResult(rank, hit.score) for rank, hit in enumerate(expected, start=1)
    ]
    assert all(result.vector is None for result in results)
    assert embedder.calls == []


def test_vector_mode_embeds_the_question_once(
    stored: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    results = search(stored, embedder, SearchMode.VECTOR, top_k=3)

    assert embedder.calls == [[QUESTION]]
    expected = vector_search(stored, embedder.embed([QUESTION])[0], limit=3)
    assert [result.hit for result in results] == expected
    assert results[0].hit.text == VACATION.text
    assert [result.vector for result in results] == [
        MethodResult(rank, hit.score) for rank, hit in enumerate(expected, start=1)
    ]
    assert all(result.text is None for result in results)


def test_hybrid_mode_fuses_both_rankings(
    stored: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    vector_ranks = {
        hit.text: rank
        for rank, hit in enumerate(
            vector_search(stored, embedder.embed([QUESTION])[0], limit=4), start=1
        )
    }
    embedder.calls.clear()

    results = search(stored, embedder, SearchMode.HYBRID)

    assert embedder.calls == [[QUESTION]]
    # HOTEL is the only chunk with words of the question: first in full-text search and
    # somewhere in vector search, so it collects two shares and beats VACATION, which only
    # vector search found, even as its first.
    first = results[0]
    assert first.hit.text == HOTEL.text
    assert first.vector is not None
    assert first.text is not None
    assert (first.vector.rank, first.text.rank) == (vector_ranks[HOTEL.text], 1)
    assert first.score == pytest.approx(1 / (60 + vector_ranks[HOTEL.text]) + 1 / 61)
    # The debug view keeps each method's own score: similarity and ts_rank.
    assert -1 <= first.vector.score <= 1
    assert 0 < first.text.score < 1

    vacation = next(result for result in results if result.hit.text == VACATION.text)
    assert vacation.vector == MethodResult(1, pytest.approx(1.0, abs=1e-6))
    assert vacation.text is None  # no word of the question is in it
    assert vacation.score == pytest.approx(1 / 61)


def test_hybrid_returns_top_k(stored: psycopg.Connection, embedder: FakeEmbedder) -> None:
    results = search(stored, embedder, SearchMode.HYBRID, top_k=2)

    assert len(results) == 2


def test_hybrid_collects_at_least_top_k_candidates(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    """With 5 candidates per method, 10 results are possible only if the depth is raised."""
    chunks = [Chunk(n, f"Unrelated sentence number {n}.", ()) for n in range(30)]
    with conn.transaction():
        documents.save_document(
            conn,
            source_name="many.md",
            size_bytes=1,
            processing=Processing("0" * 64, embedder.model, 1000, 0),
            chunks=chunks,
            vectors=embedder.embed([embedding_input(chunk) for chunk in chunks]),
            existing_id=None,
        )

    results = search(conn, embedder, SearchMode.HYBRID, top_k=10, candidates=5)

    assert len(results) == 10


def test_hybrid_uses_rrf_k(stored: psycopg.Connection, embedder: FakeEmbedder) -> None:
    results = search(stored, embedder, SearchMode.HYBRID, rrf_k=0)

    vacation = next(result for result in results if result.hit.text == VACATION.text)
    assert vacation.score == 1.0  # first in vector search: 1 / (0 + 1)


def test_hybrid_without_matching_words_keeps_the_vector_order(
    stored: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    question = "Who won the football world cup?"

    hybrid = search(stored, embedder, SearchMode.HYBRID, question=question)
    vector = search(stored, embedder, SearchMode.VECTOR, question=question)

    assert [result.hit for result in hybrid] == [result.hit for result in vector]
    assert all(result.text is None for result in hybrid)


@pytest.mark.parametrize("mode", list(SearchMode))
@pytest.mark.parametrize("question", ["", "  \n "])
def test_empty_question_is_rejected_before_any_search(
    stored: psycopg.Connection, embedder: FakeEmbedder, mode: SearchMode, question: str
) -> None:
    with pytest.raises(ValueError, match="the question is empty"):
        search(stored, embedder, mode, question=question)

    assert embedder.calls == []
