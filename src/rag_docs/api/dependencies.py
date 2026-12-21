"""FastAPI dependencies: what an endpoint needs, resolved per request.

The objects are created once in the app's lifespan (main.py) and kept in app.state. Tests
replace these functions through app.dependency_overrides, with a test database, a fake
embedder and a fake chat model, without touching the endpoints.
"""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from psycopg import Connection

from rag_docs.chat import ChatModel
from rag_docs.core.config import Settings, get_settings
from rag_docs.embeddings import Embedder


def get_connection(request: Request) -> Iterator[Connection]:
    """Borrow a connection from the pool for one request and return it afterwards."""
    with request.app.state.pool.connection() as conn:
        yield conn


def get_embedder(request: Request) -> Embedder:
    return request.app.state.embedder


def get_chat_model(request: Request) -> ChatModel:
    return request.app.state.chat_model


ConnectionDep = Annotated[Connection, Depends(get_connection)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
ChatModelDep = Annotated[ChatModel, Depends(get_chat_model)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
