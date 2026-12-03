"""Application settings, read from the environment and `.env`."""

from functools import lru_cache
from typing import Self

from pydantic import Field, PostgresDsn, model_validator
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

    @model_validator(mode="after")
    def _overlap_is_smaller_than_chunk_size(self) -> Self:
        # A configuration error: it fails when the settings are created, not mid-upload.
        if self.chunk_overlap >= self.chunk_size:
            msg = "chunk_overlap must be less than chunk_size"
            raise ValueError(msg)
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the settings, created on first use and cached.

    Lazy creation keeps imports free of side effects: the app and the tests import
    without DATABASE_URL, which only the code that talks to the database needs.
    """
    return Settings()
