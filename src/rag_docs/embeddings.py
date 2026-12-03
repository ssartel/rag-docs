"""Turn texts into embedding vectors through an OpenAI-compatible API.

The rest of the code depends on the Embedder protocol, not on the OpenAI SDK: the tests use
a fake embedder without network access, and another provider needs only another class.

Everything a provider can get wrong raises EmbeddingError: a failed request, a missing or
extra vector, a vector of the wrong length, a value that is not a finite number. Such a
vector must never reach the database: pgvector would reject it in the middle of a
transaction, or, worse, a vector of the wrong model would be stored and break the search.
"""

import logging
import math
from collections.abc import Sequence
from itertools import batched
from typing import Protocol, Self

from openai import OpenAI, OpenAIError

from rag_docs.core.config import Settings
from rag_docs.ingestion.models import Chunk

logger = logging.getLogger(__name__)

type Vector = list[float]


class EmbeddingError(Exception):
    """The embeddings provider failed or returned vectors that cannot be stored.

    The message describes the problem for the operator of the service, not for the user who
    uploaded a file: the API answers with a generic 502 and logs the message.
    """


class Embedder(Protocol):
    """Anything that turns texts into vectors of a fixed length, one vector per text."""

    @property
    def model(self) -> str:
        """The name of the model: stored with every document to know how it was embedded."""
        ...

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        """Return one vector per text, in the order of the texts."""
        ...


def embedding_input(chunk: Chunk) -> str:
    """Return the text that is embedded for a chunk: its heading path, then its text.

    A chunk often does not repeat what its section is about: "Up to five unused days can be
    carried over" never says "vacation". The heading path ("Employee Handbook > Vacation >
    Carry-over") adds that context to the vector. Only the vector gets it: the stored text
    stays an exact slice of the document, so quotes can be verified against it (stage 4).
    """
    if not chunk.heading_path:
        return chunk.text
    return f"{' > '.join(chunk.heading_path)}\n\n{chunk.text}"


class OpenAIEmbedder:
    """Embedder for any OpenAI-compatible embeddings API (DeepInfra, OpenAI, Ollama, vLLM)."""

    def __init__(self, client: OpenAI, *, model: str, dimensions: int, batch_size: int) -> None:
        self._client = client
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        client = OpenAI(
            api_key=settings.llm_api_key.get_secret_value(),
            base_url=str(settings.llm_base_url),
            timeout=settings.llm_timeout,
            # The SDK retries timeouts, connection errors, 429 and 5xx with a backoff.
            max_retries=settings.llm_max_retries,
        )
        return cls(
            client,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size,
        )

    @property
    def model(self) -> str:
        return self._model

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        """Return one vector per text, sending at most batch_size texts per request."""
        vectors: list[Vector] = []
        # strict=False: the last batch may be shorter than batch_size.
        for batch in batched(texts, self._batch_size, strict=False):
            vectors.extend(self._embed_batch(batch))
        return vectors

    def _embed_batch(self, batch: tuple[str, ...]) -> list[Vector]:
        try:
            response = self._client.embeddings.create(
                model=self._model, input=list(batch), encoding_format="float"
            )
        except OpenAIError as error:
            msg = f"the embeddings request failed: {error}"
            raise EmbeddingError(msg) from error

        # The API returns an index with every vector; the order of the list is not a promise.
        items = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in items] != list(range(len(batch))):
            msg = f"expected vectors for indexes 0..{len(batch) - 1}, got {len(items)} vectors"
            raise EmbeddingError(msg)
        for item in items:
            self._check_vector(item.embedding)

        if response.usage is not None:
            logger.info(
                "Embedded %d texts with %s: %d tokens",
                len(batch),
                self._model,
                response.usage.prompt_tokens,
            )
        return [item.embedding for item in items]

    def _check_vector(self, vector: Vector) -> None:
        if len(vector) != self._dimensions:
            msg = (
                f"the model {self._model} returned a vector of {len(vector)} dimensions, "
                f"expected {self._dimensions}: EMBEDDING_DIMENSIONS and the vector column of "
                "the database must match the model"
            )
            raise EmbeddingError(msg)
        # pgvector rejects NaN and infinity; JSON from a broken server can contain them.
        if not all(math.isfinite(value) for value in vector):
            msg = f"the model {self._model} returned a vector with NaN or infinite values"
            raise EmbeddingError(msg)
