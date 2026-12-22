"""Application settings, read from the environment and `.env`."""

from functools import lru_cache
from typing import Self

from pydantic import Field, HttpUrl, PostgresDsn, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings.

    Environment variables take precedence over `.env`. Entries in `.env` without a
    matching field (POSTGRES_*, APP_PORT: read by docker compose) are ignored.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # Validation errors must not echo values: .env holds passwords.
        hide_input_in_errors=True,
    )

    database_url: PostgresDsn

    # Chunking: lengths in characters. The chunker gets them as arguments and never reads
    # settings itself, so it can be tested without a DATABASE_URL.
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)

    # Model provider: any OpenAI-compatible API. Switching from DeepInfra to OpenAI or to a
    # local server (Ollama, vLLM) is a change of these values, not of the code.
    llm_base_url: HttpUrl = HttpUrl("https://api.deepinfra.com/v1/openai")
    # SecretStr hides the key in repr() and logs; get_secret_value() reads it. An empty value
    # (LLM_API_KEY= copied from .env.example) fails here, not as a 401 on the first upload.
    llm_api_key: SecretStr = Field(min_length=1)
    llm_timeout: float = Field(default=60.0, gt=0)  # seconds per request
    llm_max_retries: int = Field(default=2, ge=0)

    embedding_model: str = Field(default="BAAI/bge-m3", min_length=1)
    # Must match the vector(N) column of the chunks table: checked when the app starts.
    embedding_dimensions: int = Field(default=1024, gt=0)
    # Texts per embeddings request. Providers limit the batch size and the request size.
    embedding_batch_size: int = Field(default=32, gt=0)

    # Largest file POST /documents accepts, in bytes.
    max_upload_size: int = Field(default=10 * 1024 * 1024, gt=0)

    # Search: how many chunks a search returns, and how many chunks each search method
    # collects before the lists are merged (hybrid search). The upper limit is pgvector's:
    # one HNSW index scan returns at most 1000 rows (see storage/search.py).
    search_top_k: int = Field(default=5, gt=0)
    search_candidates: int = Field(default=20, gt=0, le=1000)
    # Reciprocal Rank Fusion: a chunk at rank r of a list gets 1 / (rrf_k + r) from it.
    # 60 is the value of the original RRF paper (Cormack et al., 2009).
    rrf_k: int = Field(default=60, ge=0)

    # Answers: the chat model at the same provider (LLM_BASE_URL, LLM_API_KEY) as the
    # embeddings. Any instruct model of the provider's list works; this one is in DeepInfra's
    # own examples for JSON replies.
    chat_model: str = Field(default="deepseek-ai/DeepSeek-V4-Flash-0731", min_length=1)
    # 0 picks the most likely words: quotes must be copied, not varied. OpenAI's range is 0-2.
    chat_temperature: float = Field(default=0.0, ge=0, le=2)
    # The longest reply in tokens: an answer with its quotes, as JSON.
    chat_max_tokens: int = Field(default=1024, gt=0)
    # Ask the provider for a reply that is valid JSON (response_format "json_object"). Off for
    # a model or server that rejects the parameter: the reply is then parsed from plain text.
    chat_json_mode: bool = True
    # Refuse without calling the chat model when no found chunk has at least this cosine
    # similarity to the question. -1, the lowest possible similarity, turns the check off.
    answer_min_similarity: float = Field(default=0.45, ge=-1, le=1)

    @model_validator(mode="after")
    def _overlap_is_smaller_than_chunk_size(self) -> Self:
        # A configuration error: it fails when the settings are created, not mid-upload.
        if self.chunk_overlap >= self.chunk_size:
            msg = "chunk_overlap must be less than chunk_size"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _candidates_cover_top_k(self) -> Self:
        # Merging lists of 20 chunks cannot give the 50 best ones.
        if self.search_candidates < self.search_top_k:
            msg = "search_candidates must be at least search_top_k"
            raise ValueError(msg)
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the settings, created on first use and cached.

    Lazy creation keeps imports free of side effects: the app and the tests import
    without DATABASE_URL, which only the code that talks to the database needs.
    """
    return Settings()
