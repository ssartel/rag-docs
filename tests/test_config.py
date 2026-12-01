import pytest
from pydantic import ValidationError
from pydantic_settings import SettingsConfigDict

from rag_docs.core.config import Settings


class SettingsWithoutEnvFile(Settings):
    """Settings that skip `.env`: the tests must not depend on a developer's local file.

    Pydantic merges model_config with the parent's, so the other options stay in effect.
    """

    model_config = SettingsConfigDict(env_file=None)


def test_database_url_is_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret@db:5432/rag")

    settings = SettingsWithoutEnvFile()

    assert str(settings.database_url) == "postgresql://user:secret@db:5432/rag"


def test_missing_database_url_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(ValidationError, match="database_url"):
        SettingsWithoutEnvFile()


def test_non_postgres_database_url_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "mysql://user:secret@db:3306/rag")

    with pytest.raises(ValidationError, match="database_url"):
        SettingsWithoutEnvFile()


def test_env_file_is_skipped_and_parent_options_are_kept() -> None:
    config = SettingsWithoutEnvFile.model_config

    assert config["env_file"] is None
    assert config["extra"] == "ignore"
    assert config["hide_input_in_errors"] is True
