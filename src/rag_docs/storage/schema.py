"""Create and upgrade the database schema: numbered SQL files, applied once each, in order.

The files live in the migrations folder next to this module: 0001_name.sql, 0002_name.sql.
The table schema_migrations records which versions are applied. A file that is applied is
never edited: a change of the schema is a new file.

All pending migrations run in one transaction under an advisory lock: two app processes
starting at the same time do not apply the same file twice, and a failing file leaves the
database as it was, without a half-created schema. PostgreSQL runs DDL in transactions,
CREATE EXTENSION and CREATE INDEX included.
"""

import re
from importlib.resources import files

from psycopg import Connection

_MIGRATION_FILE = re.compile(r"(\d{4})_\w+\.sql")

# Advisory locks are identified by two numbers: the first one names the kind of lock.
# Document uploads use another one (see storage/documents.py).
_MIGRATIONS_LOCK = 1


def migrate(conn: Connection) -> list[int]:
    """Apply the migrations that are not applied yet. Return their versions, in order."""
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s, 0)", (_MIGRATIONS_LOCK,))
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version    integer     PRIMARY KEY,
                applied_at timestamptz NOT NULL DEFAULT now()
            )
            """
        )
        applied = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
        pending = [(version, sql) for version, sql in _migrations() if version not in applied]
        for version, sql in pending:
            # The SQL comes from our own package files, never from user input.
            conn.execute(sql)  # type: ignore[arg-type]
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))
    return [version for version, _ in pending]


def check_embedding_dimensions(conn: Connection, expected: int) -> None:
    """Raise RuntimeError unless chunks.embedding is vector(expected).

    A model with another dimension would fail on the first insert, after the provider was
    already paid for the vectors. Checked at startup, the mistake stops the app with a
    message that says what to change.
    """
    row = conn.execute(
        """
        SELECT atttypmod FROM pg_attribute
        WHERE attrelid = 'chunks'::regclass AND attname = 'embedding' AND NOT attisdropped
        """
    ).fetchone()
    # For the vector type, the type modifier is the number of dimensions.
    actual = row[0] if row is not None else None
    if actual != expected:
        msg = (
            f"EMBEDDING_DIMENSIONS is {expected}, but the database stores vector({actual}): "
            "a model with another dimension needs a migration that changes the column "
            "and a new upload of every document"
        )
        raise RuntimeError(msg)


def _migrations() -> list[tuple[int, str]]:
    """Return (version, SQL) of every migration file, sorted by version."""
    migrations = []
    for entry in files(__package__).joinpath("migrations").iterdir():
        match = _MIGRATION_FILE.fullmatch(entry.name)
        if match is None:
            continue
        migrations.append((int(match[1]), entry.read_text(encoding="utf-8")))
    migrations.sort()
    versions = [version for version, _ in migrations]
    if len(set(versions)) != len(versions):
        msg = f"two migration files share a version number: {versions}"
        raise RuntimeError(msg)
    return migrations
