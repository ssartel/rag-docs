"""Shared fixtures: a real PostgreSQL with pgvector for integration tests.

Integration tests run against the database in TEST_DATABASE_URL (from the environment or
.env) and are skipped when it is not set, so `uv run pytest` works without a database.
CI sets it, with pgvector as a service container. The tests drop and empty tables, so the
database name must end with "test": the development database can never be wiped by mistake.
"""

from collections.abc import Iterator

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_docs.storage.schema import migrate


class _TestEnvironment(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    test_database_url: str | None = None


@pytest.fixture(scope="session")
def integration_database_url() -> str:
    url = _TestEnvironment().test_database_url
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    name = conninfo_to_dict(url).get("dbname", "")
    if not str(name).endswith("test"):
        pytest.fail(f"refusing to drop tables in {name!r}: the name must end with 'test'")
    return url


@pytest.fixture(scope="session")
def migrated_database(integration_database_url: str) -> str:
    """Build the schema from scratch once per test run: the migrations are tested too."""
    with psycopg.connect(integration_database_url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents, schema_migrations")
        migrate(conn)
    return integration_database_url


@pytest.fixture
def conn(migrated_database: str) -> Iterator[psycopg.Connection]:
    """A connection to empty tables, in autocommit mode like the app's pool."""
    with psycopg.connect(migrated_database, autocommit=True) as connection:
        connection.execute("TRUNCATE documents, chunks RESTART IDENTITY")
        yield connection
