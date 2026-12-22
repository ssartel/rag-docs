"""FastAPI dependencies: what an endpoint needs, resolved per request.

The objects are created once in the app's lifespan (main.py) and kept in app.state. Tests
replace these functions through app.dependency_overrides, with a test database, a fake
embedder and a fake chat model, without touching the endpoints.
"""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from typing import Annotated

from fastapi import Depends, Request
from psycopg import Connection

from rag_docs.chat import ChatModel
from rag_docs.core.config import Settings, get_settings
from rag_docs.embeddings import Embedder

type Connect = Callable[[], AbstractContextManager[Connection]]
"""Borrows a connection from the pool: `with connect() as conn`."""


def get_connection(request: Request) -> Iterator[Connection]:
    """Borrow a connection from the pool for one request and return it afterwards."""
    with request.app.state.pool.connection() as conn:
        yield conn


def get_connect(request: Request) -> Connect:
    """For an endpoint that needs a connection only for a part of its work.

    get_connection keeps one until the response is ready: too long for an endpoint that
    waits for a chat model.
    """
    return request.app.state.pool.connection


def get_embedder(request: Request) -> Embedder:
    return request.app.state.embedder


def get_chat_model(request: Request) -> ChatModel:
    return request.app.state.chat_model


ConnectionDep = Annotated[Connection, Depends(get_connection)]
ConnectDep = Annotated[Connect, Depends(get_connect)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
ChatModelDep = Annotated[ChatModel, Depends(get_chat_model)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
