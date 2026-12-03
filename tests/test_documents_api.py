"""The /documents endpoints through FastAPI's TestClient.

The dependencies are replaced: a fake embedder, small limits, and either the test database
(integration tests) or no database at all (checks that answer before using it).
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
from rag_docs.main import app

if TYPE_CHECKING:
    from tests.conftest import FakeEmbedder

HANDBOOK = b"# Handbook\n\n## Vacation\n\nEmployees get 25 days of paid vacation.\n"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://user:secret@db:5432/rag",
        llm_api_key="test-key",
        max_upload_size=1000,
    )


class NoDatabase:
    """Stands in for the connection: FastAPI resolves dependencies before the endpoint runs,
    so the test fails only if the endpoint really uses the connection."""

    def __getattr__(self, name: str) -> None:
        pytest.fail(f"the request should be answered before it uses the database ({name})")


@pytest.fixture
def client(settings: Settings, embedder: FakeEmbedder) -> Iterator[TestClient]:
    """A client whose requests fail if they reach the database."""
    app.dependency_overrides = {
        get_settings: lambda: settings,
        get_embedder: lambda: embedder,
        get_connection: NoDatabase,
    }
    # Without `with`, TestClient does not run the lifespan: no pool, no real provider.
    yield TestClient(app)
    app.dependency_overrides = {}


@pytest.fixture
def db_client(client: TestClient, conn: psycopg.Connection) -> TestClient:
    """A client that works on the test database."""
    app.dependency_overrides[get_connection] = lambda: conn
    return client


def upload(client: TestClient, name: str, data: bytes = HANDBOOK) -> httpx2.Response:
    return client.post("/documents", files={"file": (name, data, "application/octet-stream")})


@pytest.mark.parametrize("name", ["table.csv", "README", "report.docx"])
def test_unsupported_type_is_415(client: TestClient, name: str) -> None:
    response = upload(client, name)

    assert response.status_code == 415
    assert "supported types: .md, .pdf, .txt" in response.json()["detail"]


def test_file_larger_than_the_limit_is_413(client: TestClient) -> None:
    response = upload(client, "big.md", b"a" * 1001)

    assert response.status_code == 413
    assert response.json() == {"detail": "the file is larger than 1000 bytes"}


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("   ", "the file has no name"),
        ("C:\\", "the file has no name"),
        ("x" * 253 + ".md", "the file name is longer than 255 characters"),
    ],
)
def test_invalid_file_name_is_422(client: TestClient, name: str, message: str) -> None:
    response = upload(client, name)

    assert response.status_code == 422
    assert response.json() == {"detail": message}


def test_control_characters_in_the_file_name_are_422(client: TestClient) -> None:
    # httpx2 would percent-encode the name; curl and other clients send the bytes as they are.
    body = (
        b"--boundary\r\n"
        b'Content-Disposition: form-data; name="file"; filename="bad\x01name.md"\r\n'
        b"\r\n"
        b"Text.\r\n"
        b"--boundary--\r\n"
    )
    response = client.post(
        "/documents",
        content=body,
        headers={"Content-Type": "multipart/form-data; boundary=boundary"},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "the file name contains control characters"}


@pytest.mark.parametrize(
    "files",
    [
        {"file": ("", HANDBOOK)},  # an empty file name makes it a text field, not a file
        {"other": ("handbook.md", HANDBOOK)},
    ],
    ids=["empty-name", "other-field"],
)
def test_request_without_a_file_is_422(client: TestClient, files: dict) -> None:
    response = client.post("/documents", files=files)

    assert response.status_code == 422


@pytest.mark.parametrize("document_id", [0, -1, 2**63])
def test_delete_with_an_impossible_id_is_422(client: TestClient, document_id: int) -> None:
    assert client.delete(f"/documents/{document_id}").status_code == 422


@pytest.mark.integration
def test_upload_list_and_delete(db_client: TestClient, embedder: FakeEmbedder) -> None:
    created = upload(db_client, "handbook.md")
    assert created.status_code == 201
    body = created.json()
    assert body["status"] == "created"
    document = body["document"]
    assert (document["source_name"], document["chunk_count"], document["size_bytes"]) == (
        "handbook.md",
        1,
        len(HANDBOOK),
    )

    embedder.calls.clear()
    again = upload(db_client, "handbook.md")
    assert again.status_code == 200
    assert again.json() == {**body, "status": "unchanged"}
    assert embedder.calls == []

    updated = upload(db_client, "handbook.md", HANDBOOK.replace(b"25", b"30"))
    assert updated.status_code == 200
    assert updated.json()["status"] == "updated"
    assert updated.json()["document"]["id"] == document["id"]

    listed = db_client.get("/documents")
    assert listed.status_code == 200
    assert [item["source_name"] for item in listed.json()] == ["handbook.md"]

    assert db_client.delete(f"/documents/{document['id']}").status_code == 204
    missing = db_client.delete(f"/documents/{document['id']}")
    assert missing.status_code == 404
    assert missing.json() == {"detail": f"no document with id {document['id']}"}
    assert db_client.get("/documents").json() == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("sent", "stored"),
    [
        ("../../etc/handbook.md", "handbook.md"),
        ("C:\\Users\\alex\\handbook.md", "handbook.md"),
        ("  handbook.md  ", "handbook.md"),
    ],
)
def test_only_the_file_name_is_stored(db_client: TestClient, sent: str, stored: str) -> None:
    response = upload(db_client, sent)

    assert response.status_code == 201
    assert response.json()["document"]["source_name"] == stored


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("empty.md", b"", "the file contains no text"),
        ("notes.txt", "Dovolenka".encode("cp1250") + b"\xe8", "not UTF-8 text"),
        ("broken.pdf", b"not a pdf", "not a readable PDF"),
    ],
)
def test_unreadable_file_is_422(
    db_client: TestClient, name: str, data: bytes, message: str
) -> None:
    response = upload(db_client, name, data)

    assert response.status_code == 422
    assert message in response.json()["detail"]
    assert db_client.get("/documents").json() == []


@pytest.mark.integration
def test_provider_failure_is_502_and_stores_nothing(
    db_client: TestClient, embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(texts: object) -> None:
        raise EmbeddingError("the embeddings request failed: 401 invalid key")

    monkeypatch.setattr(embedder, "embed", fail)

    response = upload(db_client, "handbook.md")

    assert response.status_code == 502
    # The provider's message stays in the logs: the user gets a generic one.
    assert response.json() == {"detail": "the embeddings provider failed, try again later"}
    assert db_client.get("/documents").json() == []


def test_database_failure_is_503(client: TestClient) -> None:
    def broken_database() -> Iterator[None]:
        raise psycopg.OperationalError("connection refused")
        yield

    app.dependency_overrides[get_connection] = broken_database

    response = client.get("/documents")

    assert response.status_code == 503
    assert response.json() == {"detail": "the database is unavailable, try again later"}
