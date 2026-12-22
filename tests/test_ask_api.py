"""POST /ask through FastAPI's TestClient, with a fake embedder and a scripted chat model.

What the answer step decides is tested in test_answering.py; here it is what the endpoint
adds: validation, settings, the JSON of the response, HTTP errors, and that no database
connection is held while the model is asked.
"""

import json
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING

import httpx2
import psycopg
import pytest
from fastapi.testclient import TestClient

from rag_docs.api.dependencies import get_chat_model, get_connect, get_embedder
from rag_docs.chat import ChatError, ChatMessage, ChatReply
from rag_docs.core.config import Settings, get_settings
from rag_docs.embeddings import EmbeddingError
from rag_docs.ingestion.pipeline import ingest_document
from rag_docs.main import app

if TYPE_CHECKING:
    from tests.conftest import FakeChatModel, FakeEmbedder

HANDBOOK = b"""# Handbook

## Vacation

Employees get 25 days of paid vacation.

## Travel

Hotel costs are reimbursed up to 120 EUR per night.

## Office

Parking in the garage is free.
"""
QUESTION = "What is the hotel limit per night?"
QUOTE = "Hotel costs are reimbursed up to 120 EUR per night."


def reply(source: str, quote: str, answer: str = "120 EUR per night.") -> str:
    citations = [{"source": source, "quote": quote}]
    return json.dumps({"answerable": True, "citations": citations, "answer": answer})


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://user:secret@db:5432/rag",
        llm_api_key="test-key",
        search_top_k=2,
        search_candidates=20,
        # The vectors of the fake embedder mean nothing: let every question through.
        answer_min_similarity=-1,
    )


def no_database() -> None:
    pytest.fail("the request should be answered before it uses the database")


@pytest.fixture
def client(
    settings: Settings, embedder: FakeEmbedder, chat_model: FakeChatModel
) -> Iterator[TestClient]:
    app.dependency_overrides = {
        get_settings: lambda: settings,
        get_embedder: lambda: embedder,
        get_chat_model: lambda: chat_model,
        get_connect: lambda: no_database,
    }
    yield TestClient(app)
    app.dependency_overrides = {}


@pytest.fixture
def stored(conn: psycopg.Connection, embedder: FakeEmbedder) -> psycopg.Connection:
    """The test database with the handbook in it."""
    ingest_document(
        conn, embedder, source_name="handbook.md", data=HANDBOOK, chunk_size=1000, chunk_overlap=0
    )
    embedder.calls.clear()
    return conn


@pytest.fixture
def db_client(client: TestClient, stored: psycopg.Connection) -> TestClient:
    app.dependency_overrides[get_connect] = lambda: lambda: nullcontext(stored)
    return client


def ask(client: TestClient, **body: object) -> httpx2.Response:
    return client.post("/ask", json={"question": QUESTION, **body})


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "hotel\x00limit"},
        {"question": "x" * 2001},
        {"question": "hotel", "top_k": 0},
        {"question": "hotel", "top_k": 21},
    ],
    ids=["missing", "empty", "spaces", "nul", "too-long", "top-k-0", "top-k-21"],
)
def test_invalid_request_is_422(
    client: TestClient, embedder: FakeEmbedder, chat_model: FakeChatModel, body: dict
) -> None:
    response = client.post("/ask", json=body)

    assert response.status_code == 422
    assert (embedder.calls, chat_model.calls) == ([], [])


@pytest.mark.integration
def test_answer_with_a_verified_citation(
    db_client: TestClient, embedder: FakeEmbedder, chat_model: FakeChatModel
) -> None:
    # Only the travel chunk contains words of the question: hybrid search puts it first.
    chat_model.replies = [reply("S1", QUOTE)]

    response = ask(db_client, question=f"  {QUESTION} ")

    assert response.status_code == 200
    body = response.json()
    # Numbers that depend on the run or the database are checked by type and removed.
    (citation,) = body["citations"]
    assert isinstance(citation.pop("document_id"), int)
    assert isinstance(citation.pop("chunk_id"), int)
    assert isinstance(body.pop("best_similarity"), float)
    assert body["usage"].pop("elapsed_ms") >= 0
    assert body == {
        "outcome": "answered",
        "answerable": True,
        "answer": "120 EUR per night.",
        "citations": [
            {
                "source": "S1",
                "source_name": "handbook.md",
                "heading_path": ["Handbook", "Travel"],
                "page": None,
                "quote": QUOTE,
                "verified": True,
            }
        ],
        "warnings": [],
        "model": "fake-chat-model",
        "usage": {
            "llm_calls": 1,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
        },
    }
    assert embedder.calls == [[QUESTION]]  # the question is stripped


@pytest.mark.integration
@pytest.mark.parametrize(("body", "sources"), [({}, 2), ({"top_k": 3}, 3)])
def test_top_k_is_the_number_of_sources(
    db_client: TestClient, chat_model: FakeChatModel, body: dict, sources: int
) -> None:
    chat_model.replies = [reply("S1", QUOTE)]

    ask(db_client, **body)

    assert chat_model.calls[0][1].content.count("<source id=") == sources


@pytest.mark.integration
def test_refusal_by_the_threshold_does_not_ask_the_model(
    db_client: TestClient, settings: Settings, chat_model: FakeChatModel
) -> None:
    settings.answer_min_similarity = 0.99

    response = ask(db_client)

    assert response.status_code == 200
    body = response.json()
    assert (body["outcome"], body["answerable"], body["citations"]) == ("no_sources", False, [])
    assert body["model"] is None
    assert (body["usage"]["llm_calls"], body["usage"]["total_tokens"]) == (0, 0)
    assert chat_model.calls == []


@pytest.mark.integration
def test_unverified_answer_comes_with_warnings(
    db_client: TestClient, chat_model: FakeChatModel
) -> None:
    chat_model.replies = [reply("S1", "Hotels cost 500 EUR.")] * 2

    response = ask(db_client)

    assert response.status_code == 200
    body = response.json()
    assert (body["outcome"], body["answerable"]) == ("unverified", True)
    assert [citation["verified"] for citation in body["citations"]] == [False]
    assert body["warnings"][0].startswith("no citation of the answer could be verified")
    assert body["usage"]["llm_calls"] == 2


@pytest.mark.integration
def test_unreadable_reply_is_not_an_http_error(
    db_client: TestClient, chat_model: FakeChatModel
) -> None:
    chat_model.replies = ["No JSON here."] * 2

    response = ask(db_client)

    assert response.status_code == 200
    assert (response.json()["outcome"], response.json()["answerable"]) == ("failed", False)
    assert len(response.json()["warnings"]) == 1


@pytest.mark.integration
def test_unknown_tokens_are_null(db_client: TestClient, chat_model: FakeChatModel) -> None:
    chat_model.replies = [ChatReply(reply("S1", QUOTE), usage=None, truncated=False)]

    usage = ask(db_client).json()["usage"]

    assert usage["llm_calls"] == 1
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (
        None,
        None,
        None,
    )


@pytest.mark.integration
def test_chat_provider_failure_is_502(db_client: TestClient, chat_model: FakeChatModel) -> None:
    chat_model.replies = [ChatError("the chat request failed: 401 invalid key")]

    response = ask(db_client)

    assert response.status_code == 502
    assert response.json() == {"detail": "the chat model provider failed, try again later"}


@pytest.mark.integration
def test_embeddings_provider_failure_is_502(
    db_client: TestClient, embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(texts: object) -> None:
        raise EmbeddingError("the embeddings request failed: 401 invalid key")

    monkeypatch.setattr(embedder, "embed", fail)

    response = ask(db_client)

    assert response.status_code == 502
    assert response.json() == {"detail": "the embeddings provider failed, try again later"}


def test_unavailable_database_is_503(client: TestClient, chat_model: FakeChatModel) -> None:
    def unavailable() -> None:
        raise psycopg.OperationalError("connection refused")

    app.dependency_overrides[get_connect] = lambda: unavailable

    response = ask(client)

    assert response.status_code == 503
    assert chat_model.calls == []


@pytest.mark.integration
def test_no_connection_is_held_while_the_model_is_asked(
    stored: psycopg.Connection,
    migrated_database: str,
    embedder: FakeEmbedder,
    chat_model: FakeChatModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole app with its real pool, only the two providers are fakes."""
    monkeypatch.setenv("DATABASE_URL", migrated_database)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("ANSWER_MIN_SIMILARITY", "-1")
    get_settings.cache_clear()
    borrowed: list[int] = []

    class WatchingModel:
        model = "watching"

        def complete(self, messages: Sequence[ChatMessage]) -> ChatReply:
            stats = app.state.pool.get_stats()
            borrowed.append(stats["pool_size"] - stats["pool_available"])
            return chat_model.complete(messages)

    chat_model.replies = [reply("S1", "Hotels cost 500 EUR."), reply("S1", QUOTE)]
    try:
        with TestClient(app) as client:
            app.state.embedder = embedder
            app.state.chat_model = WatchingModel()
            response = ask(client)
    finally:
        get_settings.cache_clear()

    assert (response.status_code, response.json()["outcome"]) == (200, "answered")
    assert borrowed == [0, 0]  # the first request and the request to fix the reply
