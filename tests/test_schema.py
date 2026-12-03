import psycopg
import pytest

from rag_docs.storage import schema
from rag_docs.storage.schema import check_embedding_dimensions, migrate

pytestmark = pytest.mark.integration


def test_migrations_are_recorded_and_applied_once(conn: psycopg.Connection) -> None:
    # The session fixture has applied everything already: nothing is left to apply.
    assert migrate(conn) == []
    versions = [row[0] for row in conn.execute("SELECT version FROM schema_migrations")]
    assert versions == [1]


def test_failed_migration_rolls_back_every_pending_one(
    conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two new files: the first one works, the second one fails. Both are rolled back, so
    # the next start applies them again from the same state.
    working = (2, "CREATE TABLE half_done (id integer)")
    failing = (3, "SELECT 1 / 0")
    existing = schema._migrations()
    monkeypatch.setattr(schema, "_migrations", lambda: [*existing, working, failing])

    with pytest.raises(psycopg.errors.DivisionByZero):
        migrate(conn)

    assert conn.execute("SELECT to_regclass('half_done')").fetchone() == (None,)
    versions = [row[0] for row in conn.execute("SELECT version FROM schema_migrations")]
    assert versions == [1]


def test_tables_have_the_search_indexes(conn: psycopg.Connection) -> None:
    indexes = dict(
        conn.execute("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'chunks'")
    )

    assert "USING hnsw (embedding vector_cosine_ops)" in indexes["chunks_embedding_idx"]
    assert "USING gin (text_search)" in indexes["chunks_text_search_idx"]


def test_embedding_dimensions_match_the_schema(conn: psycopg.Connection) -> None:
    check_embedding_dimensions(conn, 1024)


def test_other_embedding_dimensions_are_rejected(conn: psycopg.Connection) -> None:
    with pytest.raises(RuntimeError, match=r"EMBEDDING_DIMENSIONS is 768, .* vector\(1024\)"):
        check_embedding_dimensions(conn, 768)
