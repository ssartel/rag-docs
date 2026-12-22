import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from psycopg import OperationalError
from psycopg_pool import ConnectionPool

from rag_docs.api import ask, documents, search
from rag_docs.chat import ChatError, OpenAIChatModel
from rag_docs.core.config import get_settings
from rag_docs.embeddings import EmbeddingError, OpenAIEmbedder
from rag_docs.storage.schema import check_embedding_dimensions, migrate

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Prepare everything the endpoints need; a mistake here stops the app from starting.

    Wrong settings, an unreachable database or a schema that does not fit the embedding
    model are reported once at startup, not as errors on every request.
    """
    settings = get_settings()
    pool = ConnectionPool(
        str(settings.database_url),
        min_size=1,
        max_size=10,
        # A request waits at most this long for a connection, then gets a 503 (PoolTimeout).
        timeout=10,
        # See ingest_document: no implicit transactions that outlive a statement.
        kwargs={"autocommit": True},
        # Check a connection before lending it: after a database restart the pool hands out
        # a new connection instead of a dead one.
        check=ConnectionPool.check_connection,
        open=False,
    )
    pool.open(wait=True, timeout=30)
    try:
        with pool.connection() as conn:
            applied = migrate(conn)
            if applied:
                logger.info("Applied migrations: %s", applied)
            check_embedding_dimensions(conn, settings.embedding_dimensions)
        app.state.pool = pool
        app.state.embedder = OpenAIEmbedder.from_settings(settings)
        app.state.chat_model = OpenAIChatModel.from_settings(settings)
        yield
    finally:
        pool.close()


app = FastAPI(title="rag-docs", lifespan=lifespan)
app.include_router(documents.router)
app.include_router(search.router)
app.include_router(ask.router)


@app.exception_handler(OperationalError)
def database_unavailable(request: Request, error: OperationalError) -> JSONResponse:
    # The database is down or the pool has no free connection (PoolTimeout is a subclass).
    logger.error("Database error on %s %s: %s", request.method, request.url.path, error)
    return JSONResponse(
        {"detail": "the database is unavailable, try again later"},
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
    )


@app.exception_handler(EmbeddingError)
def embeddings_failed(request: Request, error: EmbeddingError) -> JSONResponse:
    # The details are for the logs: they name the provider and the model, not the user's file.
    logger.error("Embeddings failed on %s %s: %s", request.method, request.url.path, error)
    return JSONResponse(
        {"detail": "the embeddings provider failed, try again later"},
        status_code=status.HTTP_502_BAD_GATEWAY,
    )


@app.exception_handler(ChatError)
def chat_failed(request: Request, error: ChatError) -> JSONResponse:
    # As for the embeddings: the details name the provider and the model, so only the logs
    # get them.
    logger.error("Chat model failed on %s %s: %s", request.method, request.url.path, error)
    return JSONResponse(
        {"detail": "the chat model provider failed, try again later"},
        status_code=status.HTTP_502_BAD_GATEWAY,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
