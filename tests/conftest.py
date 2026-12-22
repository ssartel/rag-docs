"""Shared fixtures: a fake embedder and a fake chat model for every test, a real database for
integration tests.

Integration tests run against the database in TEST_DATABASE_URL (from the environment or
.env) and are skipped when it is not set, so `uv run pytest` works without a database.
CI sets it, with pgvector as a service container. The tests drop and empty tables, so the
database name must end with "test": the development database can never be wiped by mistake.
"""

import hashlib
import math
from collections.abc import Callable, Iterator, Sequence

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_docs.chat import ChatError, ChatMessage, ChatReply, Usage
from rag_docs.storage.schema import migrate


class FakeEmbedder:
    """Deterministic vectors without network access: equal texts get equal vectors.

    Every call is recorded, so a test can check that nothing was embedded.
    """

    def __init__(self, dimensions: int = 1024, model: str = "fake-embedding-model") -> None:
        self.dimensions = dimensions
        self.model = model
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    @property
    def embedded_texts(self) -> list[str]:
        return [text for call in self.calls for text in call]

    def _vector(self, text: str) -> list[float]:
        seed = hashlib.sha256(text.encode()).digest()
        values = [math.sin(seed[i % len(seed)] + i) for i in range(self.dimensions)]
        norm = math.sqrt(sum(value * value for value in values))
        return [value / norm for value in values]


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def make_embedder() -> Callable[..., FakeEmbedder]:
    """For tests that need another model name or dimension."""
    return FakeEmbedder


class FakeChatModel:
    """Scripted replies without network access: the test lists them, one per call, in order.

    A scripted reply is a text, a whole ChatReply (to script a truncated one) or a ChatError
    to raise. Every conversation sent is recorded, so a test sees what the model was asked,
    and that it was not called at all. A text reply reports PROMPT_TOKENS and
    COMPLETION_TOKENS, so the token totals of a test are easy to compute.
    """

    PROMPT_TOKENS = 100
    COMPLETION_TOKENS = 20

    def __init__(
        self, replies: Sequence[str | ChatReply | ChatError] = (), model: str = "fake-chat-model"
    ) -> None:
        self.model = model
        self.replies = list(replies)
        self.calls: list[list[ChatMessage]] = []

    def complete(self, messages: Sequence[ChatMessage]) -> ChatReply:
        self.calls.append(list(messages))
        if not self.replies:
            pytest.fail(f"call {len(self.calls)} to the chat model, but no reply is scripted")
        reply = self.replies.pop(0)
        if isinstance(reply, ChatError):
            raise reply
        if isinstance(reply, ChatReply):
            return reply
        return ChatReply(
            text=reply,
            usage=Usage(self.PROMPT_TOKENS, self.COMPLETION_TOKENS),
            truncated=False,
        )


@pytest.fixture
def chat_model() -> FakeChatModel:
    """A fake chat model without replies: script them with chat_model.replies = [...]."""
    return FakeChatModel()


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
