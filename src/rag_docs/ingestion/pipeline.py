"""Store a file as a document with embedded chunks: parse, chunk, embed, save.

Uploading is idempotent. A file is identified by its name, and its content by a SHA-256 hash:

- a new name is created;
- the same name with the same content and the same processing settings is unchanged: nothing
  is parsed, embedded or written, so a repeated upload costs nothing;
- the same name with other content, another embedding model or other chunk sizes is updated:
  the old chunks are replaced by the new ones in one transaction.

The expensive part, the embeddings request, runs outside any database transaction: a
transaction that waits for the network holds its locks and a connection the whole time.
Only the final write is a transaction, and it checks the state of the document again,
because another upload of the same name may have finished in the meantime.
"""

import hashlib
from dataclasses import dataclass
from enum import StrEnum

from psycopg import Connection

from rag_docs.embeddings import Embedder, embedding_input
from rag_docs.ingestion.chunking import chunk_document
from rag_docs.ingestion.loaders import load_document
from rag_docs.storage import documents
from rag_docs.storage.documents import Processing, StoredDocument


class IngestStatus(StrEnum):
    CREATED = "created"
    UPDATED = "updated"
    UNCHANGED = "unchanged"


@dataclass(frozen=True, slots=True)
class IngestResult:
    status: IngestStatus
    document: StoredDocument


def ingest_document(
    conn: Connection,
    embedder: Embedder,
    *,
    source_name: str,
    data: bytes,
    chunk_size: int,
    chunk_overlap: int,
    force: bool = False,
) -> IngestResult:
    """Store the file under source_name, unless it is stored already as it is.

    force processes the file even if nothing changed: after a change in the code of the
    parsers, the chunker or the embedding input, which the stored values do not capture.

    The connection must be in autocommit mode: the reads before the transaction must not
    open an implicit one that stays open during the embeddings request.

    Raises DocumentLoadError if the file cannot be read and EmbeddingError if the
    embeddings provider fails; nothing is written in both cases.
    """
    if not conn.autocommit:
        msg = "ingest_document needs a connection in autocommit mode"
        raise ValueError(msg)

    processing = Processing(
        content_hash=hashlib.sha256(data).hexdigest(),
        embedding_model=embedder.model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    existing = documents.find_by_name(conn, source_name)
    if existing is not None and existing.processing == processing and not force:
        return IngestResult(IngestStatus.UNCHANGED, existing)

    document = load_document(source_name, data)
    chunks = chunk_document(document, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    vectors = embedder.embed([embedding_input(chunk) for chunk in chunks])

    with conn.transaction():
        documents.lock_source_name(conn, source_name)
        # Read again under the lock: a parallel upload of this name may have saved it.
        current = documents.find_by_name(conn, source_name)
        if current is not None and current.processing == processing and not force:
            return IngestResult(IngestStatus.UNCHANGED, current)
        stored = documents.save_document(
            conn,
            source_name=source_name,
            size_bytes=len(data),
            processing=processing,
            chunks=chunks,
            vectors=vectors,
            existing_id=current.id if current is not None else None,
        )
    status = IngestStatus.CREATED if current is None else IngestStatus.UPDATED
    return IngestResult(status, stored)
