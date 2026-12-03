"""SQL for the documents and chunks tables.

Every query passes values as parameters (%s), never by formatting them into the SQL text:
psycopg sends them separately from the query, so a file name like "x'; DROP TABLE ..." is
just a string. For the same reason the columns of StoredDocument are written out in every
query instead of being formatted in: the SQL text is always a constant.

Functions get a connection and do not commit: the caller decides where a transaction starts
and ends.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from psycopg import Connection
from psycopg.pq import TransactionStatus
from psycopg.rows import class_row

from rag_docs.embeddings import Vector
from rag_docs.ingestion.models import Chunk

# See _MIGRATIONS_LOCK in storage/schema.py.
_DOCUMENT_LOCK = 2


@dataclass(frozen=True, slots=True)
class Processing:
    """Everything that decides which chunks and vectors a file gets.

    The same file processed with the same values gives the same chunks and vectors, so a
    new upload with an equal Processing changes nothing and can be skipped.
    """

    content_hash: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int


@dataclass(frozen=True, slots=True)
class StoredDocument:
    """A row of the documents table."""

    id: int
    source_name: str
    content_hash: str
    size_bytes: int
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    created_at: datetime
    updated_at: datetime

    @property
    def processing(self) -> Processing:
        return Processing(
            self.content_hash, self.embedding_model, self.chunk_size, self.chunk_overlap
        )


def lock_source_name(conn: Connection, source_name: str) -> None:
    """Wait until no other transaction is saving a document with this name, then hold it.

    The lock is released when the current transaction ends. Uploads of different names do
    not wait for each other; hashtext may give two names the same number, then they wait
    for each other once, which is harmless.
    """
    if conn.info.transaction_status != TransactionStatus.INTRANS:
        msg = "lock_source_name must run inside a transaction"
        raise RuntimeError(msg)
    conn.execute("SELECT pg_advisory_xact_lock(%s, hashtext(%s))", (_DOCUMENT_LOCK, source_name))


def find_by_name(conn: Connection, source_name: str) -> StoredDocument | None:
    with conn.cursor(row_factory=class_row(StoredDocument)) as cursor:
        cursor.execute(
            """
            SELECT id, source_name, content_hash, size_bytes, embedding_model, chunk_size,
                   chunk_overlap, chunk_count, created_at, updated_at
            FROM documents WHERE source_name = %s
            """,
            (source_name,),
        )
        return cursor.fetchone()


def list_documents(conn: Connection) -> list[StoredDocument]:
    with conn.cursor(row_factory=class_row(StoredDocument)) as cursor:
        cursor.execute(
            """
            SELECT id, source_name, content_hash, size_bytes, embedding_model, chunk_size,
                   chunk_overlap, chunk_count, created_at, updated_at
            FROM documents ORDER BY source_name
            """
        )
        return cursor.fetchall()


def delete_document(conn: Connection, document_id: int) -> bool:
    """Delete a document and, through ON DELETE CASCADE, its chunks. False if not found."""
    cursor = conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
    return cursor.rowcount == 1


def save_document(
    conn: Connection,
    *,
    source_name: str,
    size_bytes: int,
    processing: Processing,
    chunks: Sequence[Chunk],
    vectors: Sequence[Vector],
    existing_id: int | None,
) -> StoredDocument:
    """Insert a new document, or replace the row and all chunks of existing_id.

    Must run inside a transaction: the old chunks are deleted before the new ones are
    inserted, and nobody may see the document without chunks or with a mix of both.
    """
    if len(chunks) != len(vectors):
        msg = f"got {len(chunks)} chunks but {len(vectors)} vectors"
        raise ValueError(msg)
    if conn.info.transaction_status != TransactionStatus.INTRANS:
        msg = "save_document must run inside a transaction"
        raise RuntimeError(msg)

    values = (
        source_name,
        processing.content_hash,
        size_bytes,
        processing.embedding_model,
        processing.chunk_size,
        processing.chunk_overlap,
        len(chunks),
    )
    with conn.cursor(row_factory=class_row(StoredDocument)) as cursor:
        if existing_id is None:
            cursor.execute(
                """
                INSERT INTO documents (source_name, content_hash, size_bytes, embedding_model,
                                       chunk_size, chunk_overlap, chunk_count)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id, source_name, content_hash, size_bytes, embedding_model, chunk_size,
                          chunk_overlap, chunk_count, created_at, updated_at
                """,
                values,
            )
        else:
            cursor.execute(
                """
                UPDATE documents
                SET source_name = %s, content_hash = %s, size_bytes = %s, embedding_model = %s,
                    chunk_size = %s, chunk_overlap = %s, chunk_count = %s, updated_at = now()
                WHERE id = %s
                RETURNING id, source_name, content_hash, size_bytes, embedding_model, chunk_size,
                          chunk_overlap, chunk_count, created_at, updated_at
                """,
                (*values, existing_id),
            )
        document = cursor.fetchone()
    if document is None:
        msg = f"document {existing_id} disappeared while it was being replaced"
        raise RuntimeError(msg)

    conn.execute("DELETE FROM chunks WHERE document_id = %s", (document.id,))
    with conn.cursor() as cursor:
        # executemany sends all rows in one round trip (psycopg uses pipeline mode).
        cursor.executemany(
            """
            INSERT INTO chunks (document_id, number, text, heading_path, page, embedding)
            VALUES (%s, %s, %s, %s, %s, %s::vector)
            """,
            [
                (
                    document.id,
                    chunk.number,
                    chunk.text,
                    list(chunk.heading_path),
                    chunk.page,
                    to_vector_literal(vector),
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )
    return document


def to_vector_literal(vector: Sequence[float]) -> str:
    """Format a vector as pgvector's text input: "[0.1,-0.25,1e-05]".

    The query casts the parameter with ::vector. repr() gives the shortest text that reads
    back as the same float, so no precision is lost on the way.
    """
    return "[" + ",".join(repr(float(value)) for value in vector) + "]"
