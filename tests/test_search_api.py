"""POST /search through FastAPI's TestClient, with a fake embedder.

Validation is checked without a database: those requests must be answered before the
endpoint runs. The searches themselves run against the test database.
"""

from collections.abc import Iterator
from typing import TYPE_CHECKING

import httpx2
import psycopg
import pytest
from fastapi.testclient import TestClient

from rag_docs.api.dependencies import get_connection, get_embedder
from rag_docs.core.config import Settings, get_settings
from rag_docs.embeddings import EmbeddingError
from rag_docs.ingestion.pipeline import ingest_document
from rag_docs.main import app

if TYPE_CHECKING:
    from tests.conftest import FakeEmbedder

HANDBOOK = b"""# Handbook

## Vacation

Employees get 25 days of paid vacation.

## Travel

Hotel costs are reimbursed up to 120 EUR per night.

## Office

Parking in the garage is free.
"""


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://user:secret@db:5432/rag",
        llm_api_key="test-key",
        search_top_k=2,
        search_candidates=20,
    )


class NoDatabase:
    """Fails the test if the endpoint uses the connection."""

    def __getattr__(self, name: str) -> None:
        pytest.fail(f"the request should be answered before it uses the database ({name})")


@pytest.fixture
def client(settings: Settings, embedder: FakeEmbedder) -> Iterator[TestClient]:
    app.dependency_overrides = {
        get_settings: lambda: settings,
        get_embedder: lambda: embedder,
        get_connection: NoDatabase,
    }
    yield TestClient(app)
    app.dependency_overrides = {}


@pytest.fixture
def db_client(client: TestClient, conn: psycopg.Connection, embedder: FakeEmbedder) -> TestClient:
    """A client on the test database with the handbook stored in it."""
    ingest_document(
        conn, embedder, source_name="handbook.md", data=HANDBOOK, chunk_size=1000, chunk_overlap=0
    )
    embedder.calls.clear()
    app.dependency_overrides[get_connection] = lambda: conn
    return client


def search(client: TestClient, **body: object) -> httpx2.Response:
    return client.post("/search", json=body)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "hotel\x00limit"},
        {"question": "x" * 2001},
        {"question": "hotel", "top_k": 0},
        {"question": "hotel", "top_k": 51},
        {"question": "hotel", "mode": "fuzzy"},
    ],
    ids=["missing", "empty", "spaces", "nul", "too-long", "top-k-0", "top-k-51", "bad-mode"],
)
def test_invalid_request_is_422(client: TestClient, embedder: FakeEmbedder, body: dict) -> None:
    response = client.post("/search", json=body)

    assert response.status_code == 422
    assert embedder.calls == []


@pytest.mark.integration
def test_hybrid_search_with_debug(db_client: TestClient, embedder: FakeEmbedder) -> None:
    response = search(db_client, question="  hotel limit per night ", debug=True)

    assert response.status_code == 200
    body = response.json()
    assert (body["mode"], body["top_k"]) == ("hybrid", 2)  # top_k from the settings
    assert embedder.calls == [["hotel limit per night"]]  # the question is stripped
    assert len(body["results"]) == 2
    first = body["results"][0]
    # Only the travel chunk contains words of the question: it collects two shares.
    assert first["text"] == "Hotel costs are reimbursed up to 120 EUR per night."
    assert (first["source_name"], first["heading_path"], first["page"], first["number"]) == (
        "handbook.md",
        ["Handbook", "Travel"],
        None,
        1,
    )
    debug = first["debug"]
    assert debug["text"]["rank"] == 1
    assert debug["vector"]["rank"] in {1, 2, 3}
    assert first["score"] == pytest.approx(
        1 / (60 + debug["vector"]["rank"]) + 1 / (60 + debug["text"]["rank"])
    )


@pytest.mark.integration
def test_without_debug_there_is_no_debug_view(db_client: TestClient) -> None:
    response = search(db_client, question="hotel", top_k=3)

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 3
    assert all(result["debug"] is None for result in results)


@pytest.mark.integration
def test_text_mode_works_without_the_provider(
    db_client: TestClient, embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(texts: object) -> None:
        raise EmbeddingError("the embeddings request failed: 401 invalid key")

    monkeypatch.setattr(embedder, "embed", fail)

    response = search(db_client, question="vacation days", mode="text", debug=True)

    assert response.status_code == 200
    (result,) = response.json()["results"]
    assert result["text"] == "Employees get 25 days of paid vacation."
    assert result["debug"]["vector"] is None
    assert result["score"] == result["debug"]["text"]["score"]


@pytest.mark.integration
def test_provider_failure_is_502(
    db_client: TestClient, embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(texts: object) -> None:
        raise EmbeddingError("the embeddings request failed: 401 invalid key")

    monkeypatch.setattr(embedder, "embed", fail)

    response = search(db_client, question="vacation")

    assert response.status_code == 502
    assert response.json() == {"detail": "the embeddings provider failed, try again later"}


@pytest.mark.integration
def test_empty_database_finds_nothing(client: TestClient, conn: psycopg.Connection) -> None:
    app.dependency_overrides[get_connection] = lambda: conn

    response = search(client, question="vacation")

    assert response.status_code == 200
    assert response.json()["results"] == []
