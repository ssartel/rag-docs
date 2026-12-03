"""ingest_document against a real PostgreSQL with pgvector and a fake embedder."""

import hashlib
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg
import pytest

from rag_docs.embeddings import embedding_input
from rag_docs.ingestion.chunking import chunk_document
from rag_docs.ingestion.errors import DocumentLoadError
from rag_docs.ingestion.loaders import load_document
from rag_docs.ingestion.pipeline import IngestResult, IngestStatus, ingest_document
from rag_docs.storage import documents
from rag_docs.storage.documents import Processing, to_vector_literal

if TYPE_CHECKING:  # annotations only: conftest is not imported as a module at runtime
    from tests.conftest import FakeEmbedder

pytestmark = pytest.mark.integration

SAMPLE_DOCS = Path(__file__).parents[1] / "test_data" / "sample_docs"

HANDBOOK = b"""# Handbook

## Vacation

Employees get 25 days of paid vacation.

## Remote work

Up to four days per week from home.
"""


def ingest(
    conn: psycopg.Connection,
    embedder: FakeEmbedder,
    data: bytes = HANDBOOK,
    *,
    name: str = "handbook.md",
    chunk_size: int = 1000,
    force: bool = False,
) -> IngestResult:
    return ingest_document(
        conn,
        embedder,
        source_name=name,
        data=data,
        chunk_size=chunk_size,
        chunk_overlap=0,
        force=force,
    )


def stored_chunks(conn: psycopg.Connection, document_id: int) -> list[tuple]:
    return conn.execute(
        """
        SELECT number, text, heading_path, page FROM chunks
        WHERE document_id = %s ORDER BY number
        """,
        (document_id,),
    ).fetchall()


def test_new_document_is_created_with_its_chunks(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    result = ingest(conn, embedder)

    assert result.status == IngestStatus.CREATED
    document = result.document
    assert (document.source_name, document.size_bytes, document.chunk_count) == (
        "handbook.md",
        len(HANDBOOK),
        2,
    )
    assert (document.embedding_model, document.chunk_size, document.chunk_overlap) == (
        "fake-embedding-model",
        1000,
        0,
    )
    assert stored_chunks(conn, document.id) == [
        (0, "Employees get 25 days of paid vacation.", ["Handbook", "Vacation"], None),
        (1, "Up to four days per week from home.", ["Handbook", "Remote work"], None),
    ]


def test_stored_vectors_are_the_embeddings_of_the_heading_path_and_text(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    document = ingest(conn, embedder).document

    stored = conn.execute(
        "SELECT embedding::text FROM chunks WHERE document_id = %s ORDER BY number",
        (document.id,),
    ).fetchall()

    chunks = chunk_document(
        load_document("handbook.md", HANDBOOK), chunk_size=1000, chunk_overlap=0
    )
    expected_texts = [embedding_input(chunk) for chunk in chunks]
    assert embedder.embedded_texts == expected_texts
    # pgvector stores 32-bit floats: compare after the same rounding on both sides.
    for (vector_text,), text in zip(stored, expected_texts, strict=True):
        stored_vector = [float(value) for value in vector_text.strip("[]").split(",")]
        assert stored_vector == pytest.approx(embedder.embed([text])[0], rel=1e-6)


def test_same_file_again_is_unchanged_and_not_embedded(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    first = ingest(conn, embedder).document
    embedder.calls.clear()

    second = ingest(conn, embedder)

    assert second.status == IngestStatus.UNCHANGED
    assert second.document == first  # same id, same updated_at: nothing was written
    assert embedder.calls == []


def test_changed_file_replaces_all_old_chunks(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    first = ingest(conn, embedder).document

    changed = HANDBOOK.replace(b"25 days", b"30 days") + b"\n## Sick leave\n\nCall your lead.\n"
    second = ingest(conn, embedder, changed)

    assert second.status == IngestStatus.UPDATED
    assert second.document.id == first.id
    assert second.document.created_at == first.created_at
    assert second.document.updated_at > first.updated_at
    assert second.document.chunk_count == 3
    assert [row[1] for row in stored_chunks(conn, first.id)] == [
        "Employees get 30 days of paid vacation.",
        "Up to four days per week from home.",
        "Call your lead.",
    ]
    assert conn.execute("SELECT count(*) FROM chunks").fetchone() == (3,)


def test_other_chunk_size_reprocesses_the_same_file(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    ingest(conn, embedder, chunk_size=1000)
    embedder.calls.clear()

    result = ingest(conn, embedder, chunk_size=20)

    assert result.status == IngestStatus.UPDATED
    assert result.document.chunk_size == 20
    assert embedder.calls != []
    assert all(len(row[1]) <= 20 for row in stored_chunks(conn, result.document.id))


def test_other_embedding_model_reprocesses_the_same_file(
    conn: psycopg.Connection, make_embedder: Callable[..., FakeEmbedder]
) -> None:
    ingest(conn, make_embedder(model="model-a"))

    result = ingest(conn, make_embedder(model="model-b"))

    assert result.status == IngestStatus.UPDATED
    assert result.document.embedding_model == "model-b"


def test_force_reprocesses_an_unchanged_file(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    ingest(conn, embedder)
    embedder.calls.clear()

    result = ingest(conn, embedder, force=True)

    assert result.status == IngestStatus.UPDATED
    assert len(embedder.embedded_texts) == 2


def test_same_content_under_another_name_is_another_document(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    first = ingest(conn, embedder, name="a.md").document
    second = ingest(conn, embedder, name="b.md")

    assert second.status == IngestStatus.CREATED
    assert second.document.id != first.id


@pytest.mark.parametrize(
    ("name", "data"),
    [("table.csv", b"a,b"), ("empty.md", b""), ("notes.txt", "Dovolenka".encode("utf-16"))],
)
def test_unreadable_file_stores_nothing_and_embeds_nothing(
    conn: psycopg.Connection, embedder: FakeEmbedder, name: str, data: bytes
) -> None:
    with pytest.raises(DocumentLoadError):
        ingest(conn, embedder, data, name=name)

    assert embedder.calls == []
    assert documents.list_documents(conn) == []


def test_unreadable_new_version_keeps_the_old_one(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    first = ingest(conn, embedder).document

    with pytest.raises(DocumentLoadError):
        ingest(conn, embedder, b"   \n")

    assert documents.find_by_name(conn, "handbook.md") == first
    assert len(stored_chunks(conn, first.id)) == 2


def test_failed_replacement_is_rolled_back(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    """The delete of the old chunks and the insert of the new ones are one transaction."""
    first = ingest(conn, embedder).document
    chunks = chunk_document(
        load_document("handbook.md", b"New text."), chunk_size=1000, chunk_overlap=0
    )

    with pytest.raises(psycopg.errors.DataException), conn.transaction():
        documents.save_document(
            conn,
            source_name="handbook.md",
            size_bytes=9,
            processing=Processing("0" * 64, "fake-embedding-model", 1000, 0),
            chunks=chunks,
            vectors=[[0.1, 0.2]],  # vector(2) does not fit vector(1024): the insert fails
            existing_id=first.id,
        )

    assert documents.find_by_name(conn, "handbook.md") == first
    assert [row[1] for row in stored_chunks(conn, first.id)] == [
        "Employees get 25 days of paid vacation.",
        "Up to four days per week from home.",
    ]


def test_save_outside_a_transaction_is_refused(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    with pytest.raises(RuntimeError, match="inside a transaction"):
        documents.save_document(
            conn,
            source_name="x.md",
            size_bytes=1,
            processing=Processing("0" * 64, "m", 1000, 0),
            chunks=[],
            vectors=[],
            existing_id=None,
        )


def test_connection_must_be_in_autocommit_mode(
    migrated_database: str, embedder: FakeEmbedder
) -> None:
    with (
        psycopg.connect(migrated_database) as connection,
        pytest.raises(ValueError, match="autocommit"),
    ):
        ingest(connection, embedder)


def test_deleting_a_document_deletes_its_chunks(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    kept = ingest(conn, embedder, name="kept.md").document
    deleted = ingest(conn, embedder, name="deleted.md").document

    assert documents.delete_document(conn, deleted.id) is True
    assert documents.delete_document(conn, deleted.id) is False

    assert conn.execute("SELECT DISTINCT document_id FROM chunks").fetchall() == [(kept.id,)]


def test_full_text_vector_is_computed_by_the_database(
    conn: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    ingest(conn, embedder)

    # "vacations" finds "vacation": the english configuration reduces both to "vacat".
    rows = conn.execute(
        "SELECT text FROM chunks WHERE text_search @@ plainto_tsquery('english', 'vacations')"
    ).fetchall()

    assert rows == [("Employees get 25 days of paid vacation.",)]


def test_sample_documents_are_stored(conn: psycopg.Connection, embedder: FakeEmbedder) -> None:
    for path in sorted(SAMPLE_DOCS.glob("*.md")):
        result = ingest(conn, embedder, path.read_bytes(), name=path.name)
        assert result.status == IngestStatus.CREATED

    stored = {document.source_name: document for document in documents.list_documents(conn)}
    assert sorted(stored) == sorted(path.name for path in SAMPLE_DOCS.glob("*.md"))
    for document in stored.values():
        assert document.chunk_count == len(stored_chunks(conn, document.id)) > 0


def test_vector_literal() -> None:
    assert to_vector_literal([0.5, -1e-05, 3]) == "[0.5,-1e-05,3.0]"


@pytest.mark.parametrize(
    ("parallel_data", "status"),
    [(HANDBOOK, IngestStatus.UNCHANGED), (b"# Other\n\nOther text.\n", IngestStatus.UPDATED)],
    ids=["same-content", "other-content"],
)
def test_parallel_upload_of_the_same_name(
    conn: psycopg.Connection,
    migrated_database: str,
    make_embedder: Callable[..., FakeEmbedder],
    parallel_data: bytes,
    status: IngestStatus,
) -> None:
    """Another upload of the same name finishes while this one waits for its embeddings.

    Same content: the second save is skipped, nothing is written twice. Other content: this
    upload replaces it instead of failing on the UNIQUE constraint with a duplicate INSERT.
    """
    parallel_embedder = make_embedder()

    class SlowEmbedder(type(parallel_embedder)):
        def embed(self, texts: Sequence[str]) -> list[list[float]]:
            with psycopg.connect(migrated_database, autocommit=True) as other:
                parallel = ingest(other, parallel_embedder, parallel_data)
                assert parallel.status == IngestStatus.CREATED
            return super().embed(texts)

    result = ingest(conn, SlowEmbedder())

    assert result.status == status
    (stored,) = documents.list_documents(conn)
    assert stored.content_hash == hashlib.sha256(HANDBOOK).hexdigest()
    assert [row[1] for row in stored_chunks(conn, stored.id)] == [
        "Employees get 25 days of paid vacation.",
        "Up to four days per week from home.",
    ]


def test_saving_waits_for_another_save_of_the_same_name(
    conn: psycopg.Connection, migrated_database: str, embedder: FakeEmbedder
) -> None:
    """While another transaction holds the lock of the name, this upload waits to save."""
    results: list[IngestResult] = []
    upload = threading.Thread(target=lambda: results.append(ingest(conn, embedder)))

    with psycopg.connect(migrated_database, autocommit=True) as other, other.transaction():
        documents.lock_source_name(other, "handbook.md")
        upload.start()
        assert wait_until_a_lock_is_awaited(other), "the upload did not wait for the lock"
        assert results == []
    # The transaction of `other` has ended: the lock is released, the upload can finish.
    upload.join(timeout=10)

    assert [result.status for result in results] == [IngestStatus.CREATED]


def wait_until_a_lock_is_awaited(conn: psycopg.Connection, timeout: float = 5.0) -> bool:
    """True as soon as some session waits for an advisory lock; False after the timeout.

    Polling pg_locks instead of sleeping a fixed time: the test is as fast as the machine
    allows and does not fail on a slow CI runner.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        row = conn.execute(
            "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
        ).fetchone()
        if row is not None and row[0] > 0:
            return True
        time.sleep(0.01)
    return False
