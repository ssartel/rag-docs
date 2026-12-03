"""Documents API: upload, list and delete.

The endpoints are plain `def`, not `async def`: parsing, chunking, the embeddings request
and psycopg are all blocking code. FastAPI runs such endpoints in a thread pool, so a long
upload does not stop the server from answering other requests. In an `async def` endpoint
the same calls would block the whole event loop.
"""

import unicodedata
from datetime import datetime
from pathlib import PureWindowsPath
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Response, UploadFile, status
from pydantic import BaseModel

from rag_docs.api.dependencies import ConnectionDep, EmbedderDep, SettingsDep
from rag_docs.ingestion.errors import DocumentLoadError, UnsupportedFileTypeError
from rag_docs.ingestion.loaders import check_file_type
from rag_docs.ingestion.pipeline import IngestStatus, ingest_document
from rag_docs.storage import documents
from rag_docs.storage.documents import StoredDocument

router = APIRouter(prefix="/documents", tags=["documents"])

_MAX_NAME_LENGTH = 255
_BIGINT_MAX = 2**63 - 1


class DocumentOut(BaseModel):
    id: int
    source_name: str
    content_hash: str
    size_bytes: int
    chunk_count: int
    embedding_model: str
    created_at: datetime
    updated_at: datetime

    @classmethod
    def of(cls, document: StoredDocument) -> DocumentOut:
        return cls(
            id=document.id,
            source_name=document.source_name,
            content_hash=document.content_hash,
            size_bytes=document.size_bytes,
            chunk_count=document.chunk_count,
            embedding_model=document.embedding_model,
            created_at=document.created_at,
            updated_at=document.updated_at,
        )


class UploadOut(BaseModel):
    status: IngestStatus
    document: DocumentOut


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_200_OK: {"model": UploadOut, "description": "Updated or unchanged"},
        status.HTTP_413_CONTENT_TOO_LARGE: {"description": "The file is too large"},
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"description": "Unsupported file type"},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "The file cannot be read"},
        status.HTTP_502_BAD_GATEWAY: {"description": "The embeddings provider failed"},
    },
)
def upload_document(
    file: UploadFile,
    response: Response,
    conn: ConnectionDep,
    embedder: EmbedderDep,
    settings: SettingsDep,
) -> UploadOut:
    """Upload a .md, .txt or .pdf file: 201 if it is new, 200 if it replaced or matched
    a stored document with the same name."""
    source_name = _source_name(file.filename)
    try:
        check_file_type(source_name)
    except UnsupportedFileTypeError as error:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(error)) from error

    # Read one byte more than allowed: that is enough to know the file is too large,
    # without reading a huge file into memory.
    data = file.file.read(settings.max_upload_size + 1)
    if len(data) > settings.max_upload_size:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"the file is larger than {settings.max_upload_size} bytes",
        )

    try:
        result = ingest_document(
            conn,
            embedder,
            source_name=source_name,
            data=data,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    except DocumentLoadError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from error

    if result.status != IngestStatus.CREATED:
        response.status_code = status.HTTP_200_OK
    return UploadOut(status=result.status, document=DocumentOut.of(result.document))


@router.get("")
def list_documents(conn: ConnectionDep) -> list[DocumentOut]:
    """All stored documents, sorted by name."""
    return [DocumentOut.of(document) for document in documents.list_documents(conn)]


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={status.HTTP_404_NOT_FOUND: {"description": "No document with this id"}},
)
def delete_document(
    document_id: Annotated[int, Path(gt=0, le=_BIGINT_MAX)], conn: ConnectionDep
) -> None:
    """Delete a document and all its chunks."""
    if not documents.delete_document(conn, document_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no document with id {document_id}")


def _source_name(filename: str | None) -> str:
    """Return the name to store the upload under: the file name without any directories.

    Browsers send only the name, but any client can send "../../x.md" or "C:\\docs\\x.md".
    PureWindowsPath splits on both "/" and "\\". Control characters are rejected: PostgreSQL
    cannot store NUL, and the name is shown to users as the source of an answer.
    """
    name = PureWindowsPath((filename or "").strip()).name.strip()
    if not name:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "the file has no name")
    if len(name) > _MAX_NAME_LENGTH:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"the file name is longer than {_MAX_NAME_LENGTH} characters",
        )
    if any(unicodedata.category(character) == "Cc" for character in name):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "the file name contains control characters"
        )
    return name
