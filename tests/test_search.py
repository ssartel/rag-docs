"""vector_search and text_search against a real PostgreSQL with pgvector and a fake embedder."""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg
import pytest

from rag_docs.embeddings import embedding_input
from rag_docs.ingestion.models import Chunk
from rag_docs.ingestion.pipeline import ingest_document
from rag_docs.storage import documents, search
from rag_docs.storage.documents import Processing, StoredDocument, to_vector_literal
from rag_docs.storage.search import MAX_SEARCH_LIMIT, text_search, vector_search

if TYPE_CHECKING:
    from tests.conftest import FakeEmbedder

pytestmark = pytest.mark.integration

SAMPLE_DOCS = Path(__file__).parents[1] / "test_data" / "sample_docs"


def store(
    conn: psycopg.Connection, embedder: FakeEmbedder, name: str, chunks: Sequence[Chunk]
) -> StoredDocument:
    """Save chunks as they are, without the loader and the chunker."""
    with conn.transaction():
        return documents.save_document(
            conn,
            source_name=name,
            size_bytes=1,
            processing=Processing("0" * 64, embedder.model, 1000, 0),
            chunks=chunks,
            vectors=embedder.embed([embedding_input(chunk) for chunk in chunks]),
            existing_id=None,
        )


def ingest_sample_docs(conn: psycopg.Connection, embedder: FakeEmbedder) -> None:
    for path in sorted(SAMPLE_DOCS.glob("*.md")):
        ingest_document(
            conn,
            embedder,
            source_name=path.name,
            data=path.read_bytes(),
            chunk_size=1000,
            chunk_overlap=200,
        )


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def test_the_vector_of_a_chunk_finds_that_chunk_first(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    chunks = [
        Chunk(0, "Hotel costs are reimbursed up to 120 EUR per night.", ("Expenses", "Hotel")),
        Chunk(1, "Taxi rides are reimbursed at night.", ("Expenses", "Transport"), page=3),
    ]
    document = store(conn, embedder, "expenses.pdf", chunks)
    store(conn, embedder, "other.md", [Chunk(0, "Unrelated text.", ())])

    query = embedder.embed([embedding_input(chunks[1])])[0]
    best = vector_search(conn, query, limit=3)[0]

    assert (best.document_id, best.source_name, best.number) == (document.id, "expenses.pdf", 1)
    assert (best.text, best.heading_path, best.page) == (
        "Taxi rides are reimbursed at night.",
        ("Expenses", "Transport"),
        3,
    )
    # pgvector stores 32-bit floats: the same vector comes back as similarity 1 - tiny error.
    assert best.score == pytest.approx(1.0, abs=1e-6)


def test_results_are_the_most_similar_chunks_in_order(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    ingest_sample_docs(conn, embedder)
    query = embedder.embed(["What is the hotel limit per night in Vienna?"])[0]

    hits = vector_search(conn, query, limit=5)

    # The expected answer, computed in Python from every stored vector.
    rows = conn.execute("SELECT id, embedding::text FROM chunks").fetchall()
    similarities = {
        chunk_id: cosine(query, [float(value) for value in text.strip("[]").split(",")])
        for chunk_id, text in rows
    }
    expected = sorted(similarities, key=similarities.__getitem__, reverse=True)[:5]
    assert [hit.chunk_id for hit in hits] == expected
    assert [hit.score for hit in hits] == pytest.approx(
        [similarities[chunk_id] for chunk_id in expected], abs=1e-6
    )


@pytest.mark.parametrize("limit", [1, 3, 100])
def test_limit_caps_the_number_of_results(
    conn: psycopg.Connection, embedder: FakeEmbedder, limit: int
) -> None:
    ingest_sample_docs(conn, embedder)
    total = conn.execute("SELECT count(*) FROM chunks").fetchone()
    assert total is not None

    hits = vector_search(conn, embedder.embed(["vacation"])[0], limit=limit)

    assert len(hits) == min(limit, total[0])
    assert len({hit.chunk_id for hit in hits}) == len(hits)


def test_empty_database_finds_nothing(conn: psycopg.Connection, embedder: FakeEmbedder) -> None:
    assert vector_search(conn, embedder.embed(["vacation"])[0], limit=5) == []


@pytest.mark.parametrize("limit", [0, -1, MAX_SEARCH_LIMIT + 1])
def test_impossible_limit_is_rejected(
    conn: psycopg.Connection, embedder: FakeEmbedder, limit: int
) -> None:
    with pytest.raises(ValueError, match="limit must be between 1 and 1000"):
        vector_search(conn, embedder.embed(["vacation"])[0], limit=limit)


@pytest.fixture
def index_only(conn: psycopg.Connection) -> psycopg.Connection:
    """Make PostgreSQL use the HNSW index even on a table this small.

    On a few dozen rows a full scan is cheaper, and the planner picks it: the tests below
    would then check the full scan, not the index the search uses on real data.
    """
    conn.execute("SET enable_seqscan = off")
    return conn


def test_search_uses_the_hnsw_index(index_only: psycopg.Connection, embedder: FakeEmbedder) -> None:
    store(index_only, embedder, "a.md", [Chunk(0, "Text.", ())])
    parameters = {"embedding": to_vector_literal(embedder.embed(["x"])[0]), "limit": 5}

    plan = "\n".join(
        row[0] for row in index_only.execute("EXPLAIN " + search._VECTOR_SEARCH, parameters)
    )

    assert "Index Scan using chunks_embedding_idx" in plan


def test_more_results_than_the_default_hnsw_search_width(
    index_only: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    """An HNSW scan returns at most hnsw.ef_search rows (40 by default): 50 needs more."""
    store(index_only, embedder, "many.md", [Chunk(n, f"Sentence {n}.", ()) for n in range(60)])

    hits = vector_search(index_only, embedder.embed(["sentence"])[0], limit=50)

    assert len(hits) == 50
    # The setting is local to the search's transaction: nothing changes for the connection.
    assert index_only.execute("SHOW hnsw.ef_search").fetchone() == ("40",)


# --- Full-text search ---------------------------------------------------------------------


def test_a_question_finds_chunks_without_all_of_its_words(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    """No chunk of the sample documents contains "Vienna", "limit" and "hotel" together."""
    ingest_sample_docs(conn, embedder)

    hits = text_search(conn, "What is the hotel limit per night in Vienna?", limit=5)

    assert hits[0].source_name == "expense-policy.md"
    assert hits[0].heading_path == ("Travel and Expense Policy", "Business travel", "Accommodation")
    assert "Hotel costs are reimbursed up to 120 EUR per night" in hits[0].text


def test_words_are_matched_by_their_stems(conn: psycopg.Connection, embedder: FakeEmbedder) -> None:
    store(conn, embedder, "a.md", [Chunk(0, "Taxi rides are reimbursed.", ("Travel",), page=2)])

    # Neither "reimbursements" nor "rides" is in the text as it is written.
    (hit,) = text_search(conn, "reimbursements of rides", limit=5)

    assert (hit.source_name, hit.number, hit.text, hit.heading_path, hit.page) == (
        "a.md",
        0,
        "Taxi rides are reimbursed.",
        ("Travel",),
        2,
    )
    assert hit.score > 0


def test_more_matching_words_rank_higher(conn: psycopg.Connection, embedder: FakeEmbedder) -> None:
    store(
        conn,
        embedder,
        "a.md",
        [
            Chunk(0, "The hotel is near the station.", ()),
            Chunk(1, "The hotel limit is 120 EUR per night.", ()),
            Chunk(2, "Parking is free.", ()),
        ],
    )

    hits = text_search(conn, "hotel limit per night", limit=5)

    assert [hit.number for hit in hits] == [1, 0]
    assert hits[0].score > hits[1].score > 0


def test_a_long_chunk_does_not_win_by_repeating_a_word(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    sentence = "The hotel is booked by the travel team, close to the office of the client."
    store(
        conn,
        embedder,
        "a.md",
        [Chunk(0, " ".join([sentence] * 3), ()), Chunk(1, "Book the hotel early.", ())],
    )

    hits = text_search(conn, "hotel", limit=5)

    assert [hit.number for hit in hits] == [1, 0]


def test_equal_ranks_are_ordered_by_chunk_id(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    """Without a tie-breaker PostgreSQL may return equal ranks in any order (top-N sort)."""
    store(conn, embedder, "a.md", [Chunk(n, "Vacation rules.", ()) for n in range(30)])

    hits = text_search(conn, "vacation", limit=10)

    assert [hit.chunk_id for hit in hits] == list(range(1, 11))


@pytest.mark.parametrize(
    "question",
    ["", "   ", "What is it?", "Who won the football world cup in 2022?"],
    ids=["empty", "spaces", "stop-words", "no-matching-word"],
)
def test_questions_without_matching_words_find_nothing(
    conn: psycopg.Connection, embedder: FakeEmbedder, question: str
) -> None:
    ingest_sample_docs(conn, embedder)

    assert text_search(conn, question, limit=5) == []


@pytest.mark.parametrize(
    "question",
    [
        "taxi & !ride",
        "taxi | (ride <-> night)",
        "taxi:*",
        "taxi'; DROP TABLE chunks; --",
        'O\'Reilly \\ taxi "ride"',
    ],
)
def test_query_syntax_in_the_question_is_plain_text(
    conn: psycopg.Connection, embedder: FakeEmbedder, question: str
) -> None:
    store(conn, embedder, "a.md", [Chunk(0, "Taxi rides are reimbursed.", ())])

    hits = text_search(conn, question, limit=5)

    assert [hit.text for hit in hits] == ["Taxi rides are reimbursed."]


@pytest.mark.parametrize("limit", [1, 3])
def test_text_search_limit(conn: psycopg.Connection, embedder: FakeEmbedder, limit: int) -> None:
    store(conn, embedder, "a.md", [Chunk(n, f"Vacation rule {n}.", ()) for n in range(5)])

    assert len(text_search(conn, "vacation", limit=limit)) == limit


@pytest.mark.parametrize("limit", [0, MAX_SEARCH_LIMIT + 1])
def test_text_search_rejects_an_impossible_limit(conn: psycopg.Connection, limit: int) -> None:
    with pytest.raises(ValueError, match="limit must be between 1 and 1000"):
        text_search(conn, "vacation", limit=limit)


def test_text_search_uses_the_gin_index(
    index_only: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    store(index_only, embedder, "a.md", [Chunk(0, "Text.", ())])
    parameters = {"question": "hotel limit", "limit": 5}

    plan = "\n".join(
        row[0] for row in index_only.execute("EXPLAIN " + search._TEXT_SEARCH, parameters)
    )

    assert "Bitmap Index Scan on chunks_text_search_idx" in plan
