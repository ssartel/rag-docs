from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg
import pytest

from rag_docs import cli
from rag_docs.core.config import get_settings
from rag_docs.embeddings import EmbeddingError
from rag_docs.ingestion.pipeline import IngestStatus

if TYPE_CHECKING:
    from tests.conftest import FakeEmbedder

pytestmark = pytest.mark.integration


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "b-handbook.md").write_bytes(b"# Handbook\n\nVacation is 25 days.\n")
    (tmp_path / "a-empty.txt").write_bytes(b"")
    (tmp_path / "C-NOTES.TXT").write_bytes(b"Notes.")
    (tmp_path / "table.csv").write_bytes(b"a,b")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.md").write_bytes(b"# Not ingested\n\nText.")
    return tmp_path


def test_supported_files_are_ingested_and_broken_ones_reported(
    conn: psycopg.Connection, embedder: FakeEmbedder, folder: Path
) -> None:
    outcomes = list(cli.ingest_folder(conn, embedder, folder, chunk_size=1000, chunk_overlap=0))

    assert [outcome.path.name for outcome in outcomes] == [
        "C-NOTES.TXT",
        "a-empty.txt",
        "b-handbook.md",
    ]
    notes, empty, handbook = outcomes
    assert notes.result is not None
    assert notes.result.status == IngestStatus.CREATED
    assert (empty.result, empty.error) == (None, "the file contains no text")
    assert handbook.result is not None
    assert handbook.result.status == IngestStatus.CREATED


def test_second_run_changes_nothing(
    conn: psycopg.Connection, embedder: FakeEmbedder, folder: Path
) -> None:
    list(cli.ingest_folder(conn, embedder, folder, chunk_size=1000, chunk_overlap=0))
    embedder.calls.clear()

    outcomes = cli.ingest_folder(conn, embedder, folder, chunk_size=1000, chunk_overlap=0)

    statuses = [outcome.result.status for outcome in outcomes if outcome.result is not None]
    assert statuses == [IngestStatus.UNCHANGED, IngestStatus.UNCHANGED]
    assert embedder.calls == []


@pytest.fixture
def environment(migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("DATABASE_URL", migrated_database)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.usefixtures("environment")
def test_migrate_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["migrate"]) == 0
    assert capsys.readouterr().out == ""  # the schema is up to date: nothing applied


@pytest.mark.usefixtures("environment")
def test_ingest_command_needs_a_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["ingest", str(tmp_path / "missing")]) == 2
    assert "not a folder" in capsys.readouterr().err


@pytest.fixture
def searchable(
    conn: psycopg.Connection,
    embedder: FakeEmbedder,
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> FakeEmbedder:
    """The folder ingested, and the command's provider replaced by the fake embedder."""
    list(cli.ingest_folder(conn, embedder, folder, chunk_size=1000, chunk_overlap=0))
    embedder.calls.clear()
    monkeypatch.setattr(cli.OpenAIEmbedder, "from_settings", lambda settings: embedder)
    return embedder


@pytest.mark.usefixtures("environment")
def test_search_command_in_text_mode(
    searchable: FakeEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["search", "vacation", "--mode", "text", "--debug"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(" 1  ")
    assert lines[0].endswith("b-handbook.md > Handbook")
    assert lines[1] == "    Vacation is 25 days."
    assert lines[2].startswith("    vector: -   text: #1 ")
    assert searchable.calls == []


@pytest.mark.usefixtures("environment")
def test_search_command_in_hybrid_mode(
    searchable: FakeEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["search", "vacation days", "--top-k", "1"]) == 0

    output = capsys.readouterr().out
    assert output.count("\n\n") == 0  # one result
    assert "Vacation is 25 days." in output
    assert searchable.calls == [["vacation days"]]


@pytest.mark.usefixtures("environment")
def test_search_command_finds_nothing(
    searchable: FakeEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["search", "football", "--mode", "text"]) == 0
    assert capsys.readouterr().out == "nothing found\n"


@pytest.mark.usefixtures("environment")
def test_search_command_reports_a_provider_failure(
    searchable: FakeEmbedder,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(texts: object) -> None:
        raise EmbeddingError("the embeddings request failed: 401 invalid key")

    monkeypatch.setattr(searchable, "embed", fail)

    assert cli.main(["search", "vacation"]) == 1
    assert "stopped: the embeddings request failed: 401" in capsys.readouterr().err


@pytest.mark.usefixtures("environment")
@pytest.mark.parametrize(
    "arguments",
    [["search", "  "], ["search", "x", "--top-k", "0"], ["search", "x", "--mode", "fuzzy"]],
    ids=["empty-question", "top-k-0", "bad-mode"],
)
def test_search_command_rejects_wrong_arguments(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(arguments)

    assert exit_info.value.code == 2
