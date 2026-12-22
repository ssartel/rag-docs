import pytest
from pydantic import ValidationError
from pydantic_settings import SettingsConfigDict

from rag_docs.core.config import Settings


class SettingsWithoutEnvFile(Settings):
    """Settings that skip `.env`: the tests must not depend on a developer's local file.

    Pydantic merges model_config with the parent's, so the other options stay in effect.
    """

    model_config = SettingsConfigDict(env_file=None)


@pytest.fixture(autouse=True)
def llm_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """LLM_API_KEY is required too; the tests that check it is required remove it."""
    monkeypatch.setenv("LLM_API_KEY", "test-key")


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


@pytest.fixture
def database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every Settings needs a DATABASE_URL; most tests do not care about its value."""
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret@db:5432/rag")


@pytest.mark.usefixtures("database_url")
def test_chunking_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHUNK_SIZE", raising=False)
    monkeypatch.delenv("CHUNK_OVERLAP", raising=False)

    settings = SettingsWithoutEnvFile()

    assert (settings.chunk_size, settings.chunk_overlap) == (1000, 200)


@pytest.mark.usefixtures("database_url")
def test_chunking_is_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "0")

    settings = SettingsWithoutEnvFile()

    assert (settings.chunk_size, settings.chunk_overlap) == (500, 0)


@pytest.mark.usefixtures("database_url")
@pytest.mark.parametrize(
    ("size", "overlap", "message"),
    [
        ("0", "0", "chunk_size"),
        ("-5", "0", "chunk_size"),
        ("500", "-1", "chunk_overlap"),
        ("500", "500", "chunk_overlap must be less than chunk_size"),
        ("500", "600", "chunk_overlap must be less than chunk_size"),
        ("many", "0", "chunk_size"),
    ],
)
def test_invalid_chunking_fails(
    monkeypatch: pytest.MonkeyPatch, size: str, overlap: str, message: str
) -> None:
    monkeypatch.setenv("CHUNK_SIZE", size)
    monkeypatch.setenv("CHUNK_OVERLAP", overlap)

    with pytest.raises(ValidationError, match=message):
        SettingsWithoutEnvFile()


@pytest.mark.usefixtures("database_url")
def test_missing_llm_api_key_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY")

    with pytest.raises(ValidationError, match="llm_api_key"):
        SettingsWithoutEnvFile()


@pytest.mark.usefixtures("database_url")
def test_empty_llm_api_key_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "")

    with pytest.raises(ValidationError, match="llm_api_key"):
        SettingsWithoutEnvFile()


@pytest.mark.usefixtures("database_url")
def test_llm_api_key_is_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-very-secret")

    settings = SettingsWithoutEnvFile()

    assert "sk-very-secret" not in repr(settings)
    assert "sk-very-secret" not in str(settings.llm_api_key)
    assert settings.llm_api_key.get_secret_value() == "sk-very-secret"


_PROVIDER_VARIABLES = [
    "LLM_BASE_URL",
    "LLM_TIMEOUT",
    "LLM_MAX_RETRIES",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIMENSIONS",
    "EMBEDDING_BATCH_SIZE",
    "MAX_UPLOAD_SIZE",
]


@pytest.mark.usefixtures("database_url")
def test_provider_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _PROVIDER_VARIABLES:
        monkeypatch.delenv(name, raising=False)

    settings = SettingsWithoutEnvFile()

    assert str(settings.llm_base_url) == "https://api.deepinfra.com/v1/openai"
    assert (settings.llm_timeout, settings.llm_max_retries) == (60.0, 2)
    assert settings.embedding_model == "BAAI/bge-m3"
    assert (settings.embedding_dimensions, settings.embedding_batch_size) == (1024, 32)
    assert settings.max_upload_size == 10 * 1024 * 1024


@pytest.mark.usefixtures("database_url")
def test_provider_is_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # A local Ollama server instead of DeepInfra: only the environment changes.
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "768")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "8")

    settings = SettingsWithoutEnvFile()

    assert str(settings.llm_base_url) == "http://localhost:11434/v1"
    assert settings.embedding_model == "nomic-embed-text"
    assert (settings.embedding_dimensions, settings.embedding_batch_size) == (768, 8)


@pytest.mark.usefixtures("database_url")
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LLM_BASE_URL", "not a url"),
        ("LLM_TIMEOUT", "0"),
        ("LLM_MAX_RETRIES", "-1"),
        ("EMBEDDING_MODEL", ""),
        ("EMBEDDING_DIMENSIONS", "0"),
        ("EMBEDDING_BATCH_SIZE", "0"),
        ("MAX_UPLOAD_SIZE", "0"),
    ],
)
def test_invalid_provider_settings_fail(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name.lower()):
        SettingsWithoutEnvFile()


@pytest.mark.usefixtures("database_url")
def test_search_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEARCH_TOP_K", raising=False)
    monkeypatch.delenv("SEARCH_CANDIDATES", raising=False)
    monkeypatch.delenv("RRF_K", raising=False)

    settings = SettingsWithoutEnvFile()

    assert (settings.search_top_k, settings.search_candidates) == (5, 20)
    assert settings.rrf_k == 60


@pytest.mark.usefixtures("database_url")
def test_search_is_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARCH_TOP_K", "8")
    monkeypatch.setenv("SEARCH_CANDIDATES", "8")
    monkeypatch.setenv("RRF_K", "0")

    settings = SettingsWithoutEnvFile()

    assert (settings.search_top_k, settings.search_candidates) == (8, 8)
    assert settings.rrf_k == 0


@pytest.mark.usefixtures("database_url")
@pytest.mark.parametrize(
    ("top_k", "candidates", "message"),
    [
        ("0", "20", "search_top_k"),
        ("5", "0", "search_candidates"),
        ("5", "1001", "search_candidates"),
        ("10", "9", "search_candidates must be at least search_top_k"),
    ],
)
def test_invalid_search_settings_fail(
    monkeypatch: pytest.MonkeyPatch, top_k: str, candidates: str, message: str
) -> None:
    monkeypatch.setenv("SEARCH_TOP_K", top_k)
    monkeypatch.setenv("SEARCH_CANDIDATES", candidates)

    with pytest.raises(ValidationError, match=message):
        SettingsWithoutEnvFile()


@pytest.mark.usefixtures("database_url")
@pytest.mark.parametrize("value", ["-1", "sixty"])
def test_invalid_rrf_k_fails(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("RRF_K", value)

    with pytest.raises(ValidationError, match="rrf_k"):
        SettingsWithoutEnvFile()


_ANSWER_VARIABLES = [
    "CHAT_MODEL",
    "CHAT_TEMPERATURE",
    "CHAT_MAX_TOKENS",
    "CHAT_JSON_MODE",
    "ANSWER_MIN_SIMILARITY",
]


@pytest.mark.usefixtures("database_url")
def test_answer_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ANSWER_VARIABLES:
        monkeypatch.delenv(name, raising=False)

    settings = SettingsWithoutEnvFile()

    assert settings.chat_model == "deepseek-ai/DeepSeek-V4-Flash-0731"
    assert (settings.chat_temperature, settings.chat_max_tokens) == (0.0, 1024)
    assert settings.chat_json_mode is True
    assert settings.answer_min_similarity == 0.45


@pytest.mark.usefixtures("database_url")
def test_answer_settings_are_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHAT_MODEL", "llama3.2")
    monkeypatch.setenv("CHAT_TEMPERATURE", "0.3")
    monkeypatch.setenv("CHAT_MAX_TOKENS", "2000")
    monkeypatch.setenv("CHAT_JSON_MODE", "false")
    monkeypatch.setenv("ANSWER_MIN_SIMILARITY", "-1")

    settings = SettingsWithoutEnvFile()

    assert settings.chat_model == "llama3.2"
    assert (settings.chat_temperature, settings.chat_max_tokens) == (0.3, 2000)
    assert settings.chat_json_mode is False
    assert settings.answer_min_similarity == -1


@pytest.mark.usefixtures("database_url")
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CHAT_MODEL", ""),
        ("CHAT_TEMPERATURE", "-0.1"),
        ("CHAT_TEMPERATURE", "2.1"),
        ("CHAT_MAX_TOKENS", "0"),
        ("CHAT_JSON_MODE", "maybe"),
        ("ANSWER_MIN_SIMILARITY", "1.1"),
        ("ANSWER_MIN_SIMILARITY", "-1.1"),
    ],
)
def test_invalid_answer_settings_fail(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name.lower()):
        SettingsWithoutEnvFile()
