"""OpenAIEmbedder with the real OpenAI SDK, but without network access.

httpx2.MockTransport answers the SDK's HTTP requests with a function of ours: the tests see
exactly what is sent (URL, key, model, texts) and control what comes back.
"""

import json
from collections.abc import Callable

import httpx2
import pytest
from openai import OpenAI

from rag_docs.embeddings import EmbeddingError, OpenAIEmbedder, embedding_input
from rag_docs.ingestion.models import Chunk

type Handler = Callable[[httpx2.Request], httpx2.Response]

BASE_URL = "https://provider.example/v1/openai"


def make_embedder(handler: Handler, *, dimensions: int = 3, batch_size: int = 2) -> OpenAIEmbedder:
    client = OpenAI(
        api_key="test-key",
        base_url=BASE_URL,
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return OpenAIEmbedder(client, model="test-model", dimensions=dimensions, batch_size=batch_size)


def embeddings_response(
    vectors: list[list[float]], indexes: list[int] | None = None
) -> httpx2.Response:
    indexes = list(range(len(vectors))) if indexes is None else indexes
    return httpx2.Response(
        200,
        json={
            "object": "list",
            "model": "test-model",
            "data": [
                {"object": "embedding", "index": index, "embedding": vector}
                for index, vector in zip(indexes, vectors, strict=True)
            ],
            "usage": {"prompt_tokens": 7, "total_tokens": 7},
        },
    )


def vector_for(text: str) -> list[float]:
    """A recognisable vector per text, so a test sees which text a vector belongs to."""
    return [float(len(text)), 0.5, -1.0]


def echo(request: httpx2.Request) -> httpx2.Response:
    texts = json.loads(request.content)["input"]
    return embeddings_response([vector_for(text) for text in texts])


def test_texts_are_sent_in_batches_and_vectors_keep_their_order() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return echo(request)

    texts = ["a", "bb", "ccc", "dddd", "eeeee"]

    vectors = make_embedder(handler, batch_size=2).embed(texts)

    assert vectors == [vector_for(text) for text in texts]
    assert [json.loads(request.content)["input"] for request in requests] == [
        ["a", "bb"],
        ["ccc", "dddd"],
        ["eeeee"],
    ]


def test_request_goes_to_the_configured_provider() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return echo(request)

    make_embedder(handler).embed(["text"])

    (request,) = requests
    assert str(request.url) == f"{BASE_URL}/embeddings"
    assert request.headers["Authorization"] == "Bearer test-key"
    body = json.loads(request.content)
    assert (body["model"], body["encoding_format"]) == ("test-model", "float")


def test_no_texts_no_request() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("no request expected")

    assert make_embedder(handler).embed([]) == []


def test_vectors_are_ordered_by_index_not_by_position() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return embeddings_response([vector_for("second"), vector_for("1")], indexes=[1, 0])

    assert make_embedder(handler).embed(["1", "second"]) == [
        vector_for("1"),
        vector_for("second"),
    ]


@pytest.mark.parametrize(
    ("vectors", "indexes"),
    [
        ([[1.0, 2.0, 3.0]], [0]),  # one vector for two texts
        ([[1.0, 2.0, 3.0]] * 3, [0, 1, 2]),  # three vectors for two texts
        ([[1.0, 2.0, 3.0]] * 2, [0, 0]),  # an index repeated, another missing
    ],
    ids=["missing", "extra", "duplicate-index"],
)
def test_wrong_number_of_vectors_is_an_error(
    vectors: list[list[float]], indexes: list[int]
) -> None:
    embedder = make_embedder(lambda request: embeddings_response(vectors, indexes))

    with pytest.raises(EmbeddingError, match=r"expected vectors for indexes 0\.\.1"):
        embedder.embed(["a", "b"])


def test_wrong_dimension_is_an_error() -> None:
    embedder = make_embedder(lambda request: embeddings_response([[0.1, 0.2]]), dimensions=3)

    with pytest.raises(EmbeddingError, match="2 dimensions, expected 3: EMBEDDING_DIMENSIONS"):
        embedder.embed(["a"])


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_values_are_an_error(value: float) -> None:
    # json.dumps writes NaN and Infinity, as a broken server could.
    body = {
        "object": "list",
        "model": "test-model",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, value, 0.3]}],
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    }
    embedder = make_embedder(lambda request: httpx2.Response(200, content=json.dumps(body)))

    with pytest.raises(EmbeddingError, match="NaN or infinite"):
        embedder.embed(["a"])


@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_errors_become_embedding_errors(status: int) -> None:
    embedder = make_embedder(lambda request: httpx2.Response(status, json={"error": "no"}))

    with pytest.raises(EmbeddingError, match="the embeddings request failed"):
        embedder.embed(["a"])


def test_connection_errors_become_embedding_errors() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused")

    with pytest.raises(EmbeddingError, match="the embeddings request failed"):
        make_embedder(handler).embed(["a"])


def test_embedding_input_starts_with_the_heading_path() -> None:
    chunk = Chunk(0, "Up to five days.", ("Employee Handbook", "Vacation", "Carry-over"))

    assert embedding_input(chunk) == (
        "Employee Handbook > Vacation > Carry-over\n\nUp to five days."
    )


def test_embedding_input_without_headings_is_the_text() -> None:
    assert embedding_input(Chunk(0, "Plain text.", (), page=2)) == "Plain text."
