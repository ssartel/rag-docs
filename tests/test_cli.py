import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg
import pytest

from rag_docs import cli
from rag_docs.chat import ChatError
from rag_docs.core.config import get_settings
from rag_docs.embeddings import EmbeddingError
from rag_docs.ingestion.pipeline import IngestStatus

if TYPE_CHECKING:
    from tests.conftest import FakeChatModel, FakeEmbedder

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def reports_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The reports of the tests must not end up among the developer's own."""
    folder = tmp_path / "eval-reports"
    monkeypatch.setattr(cli, "DEFAULT_REPORTS_DIR", folder)
    return folder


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


@pytest.fixture
def answering(
    environment: None,
    searchable: FakeEmbedder,
    chat_model: FakeChatModel,
    monkeypatch: pytest.MonkeyPatch,
) -> FakeChatModel:
    """The folder ingested, both providers replaced by fakes, no similarity threshold."""
    monkeypatch.setenv("ANSWER_MIN_SIMILARITY", "-1")
    get_settings.cache_clear()
    monkeypatch.setattr(cli.OpenAIChatModel, "from_settings", lambda settings: chat_model)
    return chat_model


VACATION_REPLY = json.dumps(
    {
        "answerable": True,
        "citations": [{"source": "S1", "quote": "Vacation is 25 days."}],
        "answer": "25 days.",
    }
)


def test_ask_command_prints_the_answer_and_its_citations(
    answering: FakeChatModel, capsys: pytest.CaptureFixture[str]
) -> None:
    answering.replies = [VACATION_REPLY]

    assert cli.main(["ask", "How long is the vacation?", "--top-k", "1"]) == 0

    output = capsys.readouterr().out
    assert output.startswith(
        '25 days.\n\n[verified] S1  b-handbook.md > Handbook\n    "Vacation is 25 days."\n\n'
    )
    assert "answered, LLM calls: 1, tokens: 120, " in output
    assert answering.calls[0][1].content.count("<source id=") == 1  # --top-k


def test_ask_command_uses_the_top_k_of_the_settings(answering: FakeChatModel) -> None:
    answering.replies = [VACATION_REPLY]

    assert cli.main(["ask", "How long is the vacation?"]) == 0

    assert answering.calls[0][1].content.count("<source id=") == 2  # both stored chunks


def test_ask_command_refuses_below_the_threshold(
    answering: FakeChatModel, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANSWER_MIN_SIMILARITY", "0.99")
    get_settings.cache_clear()

    assert cli.main(["ask", "Who won the cup?"]) == 0  # a refusal is a normal answer

    assert "no_sources, LLM calls: 0, tokens: 0, " in capsys.readouterr().out
    assert answering.calls == []


def test_ask_command_fails_if_the_reply_cannot_be_read(
    answering: FakeChatModel, capsys: pytest.CaptureFixture[str]
) -> None:
    answering.replies = ["No JSON here."] * 2

    assert cli.main(["ask", "Vacation?"]) == 1
    assert "warning: the model's reply could not be read" in capsys.readouterr().out


def test_ask_command_reports_a_provider_failure(
    answering: FakeChatModel, capsys: pytest.CaptureFixture[str]
) -> None:
    answering.replies = [ChatError("the chat request failed: 401 invalid key")]

    assert cli.main(["ask", "Vacation?"]) == 1
    assert "stopped: the chat request failed: 401" in capsys.readouterr().err


def test_ask_command_reports_an_embeddings_failure(
    answering: FakeChatModel,
    searchable: FakeEmbedder,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(texts: object) -> None:
        raise EmbeddingError("the embeddings request failed: 401 invalid key")

    monkeypatch.setattr(searchable, "embed", fail)

    assert cli.main(["ask", "Vacation?"]) == 1
    assert "stopped: the embeddings request failed: 401" in capsys.readouterr().err


@pytest.mark.usefixtures("environment")
@pytest.mark.parametrize("arguments", [["ask", "  "], ["ask", "x", "--top-k", "0"]])
def test_ask_command_rejects_wrong_arguments(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(arguments)

    assert exit_info.value.code == 2


def questions_file(folder: Path, *records: dict) -> Path:
    path = folder / "questions.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


@pytest.mark.usefixtures("environment")
def test_eval_command_prints_the_report(
    searchable: FakeEmbedder, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = questions_file(
        tmp_path,
        {"question": "How long is the vacation?", "expected_source": "b-handbook.md"},
        {"question": "Who won the cup?", "expected_source": None},
    )

    assert cli.main(["eval", str(path), "--top-k", "2"]) == 0

    output = capsys.readouterr().out
    assert output.startswith(
        "Retrieval evaluation, k = 2. Questions with an answer: 1, without: 1."
    )
    for mode in ("vector", "text", "hybrid"):
        assert f"| {mode} | " in output
    assert "| 1 | How long is the vacation? | b-handbook.md |" in output
    assert "| 2 | Who won the cup? | no |" in output
    assert sorted(searchable.embedded_texts) == ["How long is the vacation?", "Who won the cup?"]


@pytest.mark.usefixtures("environment")
def test_eval_command_runs_the_chosen_modes(
    searchable: FakeEmbedder, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = questions_file(tmp_path, {"question": "Vacation?", "expected_source": "b-handbook.md"})

    assert cli.main(["eval", str(path), "--mode", "text", "--mode", "text"]) == 0

    output = capsys.readouterr().out
    assert output.count("| text | 1.000 (1/1) | 1.000 (1/1) | 1.000 |") == 1
    assert "| vector |" not in output
    assert "| # | Question | Expected | text |" in output
    assert searchable.calls == []


@pytest.mark.usefixtures("environment")
def test_eval_command_needs_the_expected_documents(
    searchable: FakeEmbedder, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = questions_file(tmp_path, {"question": "Vacation?", "expected_source": "absent.md"})

    assert cli.main(["eval", str(path)]) == 1

    assert "not in the database: absent.md" in capsys.readouterr().err
    assert searchable.calls == []


@pytest.mark.usefixtures("environment")
def test_eval_command_reports_a_provider_failure(
    searchable: FakeEmbedder,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(texts: object) -> None:
        raise EmbeddingError("the embeddings request failed: 401 invalid key")

    monkeypatch.setattr(searchable, "embed", fail)
    path = questions_file(tmp_path, {"question": "Vacation?", "expected_source": "b-handbook.md"})

    assert cli.main(["eval", str(path)]) == 1
    assert "stopped: the embeddings request failed: 401" in capsys.readouterr().err


VACATION = {"question": "How long is the vacation?", "expected_source": "b-handbook.md"}
CUP = {"question": "Who won the cup?", "expected_source": None}


def test_eval_answers_command_prints_the_report_and_the_progress(
    answering: FakeChatModel,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHAT_MODEL", "test-model")
    monkeypatch.setenv("CHAT_JSON_MODE", "false")
    get_settings.cache_clear()
    # The second question should be refused, but the model answers it.
    answering.replies = [VACATION_REPLY, VACATION_REPLY]
    path = questions_file(tmp_path, VACATION, CUP)

    assert cli.main(["eval", str(path), "--answers", "--top-k", "1"]) == 0

    captured = capsys.readouterr()
    assert captured.out.startswith(
        "Answer evaluation: test-model, k = 1, threshold -1.0, temperature 0.0, JSON mode off.\n"
    )
    assert "| Answered with a verified citation from the expected document | 1/1 |" in captured.out
    assert "| Refused when the documents have no answer | 0/1 |" in captured.out
    progress = captured.err.splitlines()
    assert progress[0].startswith("1/2  ok  answered  ")
    assert progress[1].startswith("2/2  NOT OK  ")
    assert answering.calls[0][1].content.count("<source id=") == 1  # --top-k


def test_eval_answers_command_works_without_answerable_questions(
    answering: FakeChatModel, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    answering.replies = ['{"answerable": false, "answer": "Not in the documents."}']
    path = questions_file(tmp_path, CUP)

    assert cli.main(["eval", str(path), "--answers"]) == 0
    assert "| Refused when the documents have no answer | 1/1 |" in capsys.readouterr().out


def test_eval_answers_command_stops_when_the_provider_fails(
    answering: FakeChatModel,
    tmp_path: Path,
    reports_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    answering.replies = [VACATION_REPLY, ChatError("the chat request failed: 401 invalid key")]
    path = questions_file(tmp_path, VACATION, CUP)

    assert cli.main(["eval", str(path), "--answers"]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""  # no half of a report
    assert list(reports_dir.iterdir()) == []
    assert "stopped at question 2: the chat request failed: 401" in captured.err


def test_eval_answers_command_needs_the_expected_documents(
    answering: FakeChatModel, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = questions_file(tmp_path, {"question": "Vacation?", "expected_source": "absent.md"})

    assert cli.main(["eval", str(path), "--answers"]) == 1
    assert "not in the database: absent.md" in capsys.readouterr().err
    assert answering.calls == []


def test_eval_commands_keep_every_report(
    answering: FakeChatModel,
    tmp_path: Path,
    reports_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    answering.replies = [VACATION_REPLY]
    path = questions_file(tmp_path, VACATION)

    assert cli.main(["eval", str(path)]) == 0
    search = capsys.readouterr()
    assert cli.main(["eval", str(path), "--answers"]) == 0
    answers = capsys.readouterr()

    saved = {file.name.split("_")[-1]: file for file in reports_dir.iterdir()}
    assert sorted(saved) == ["answers.md", "search.md"]
    for file in saved.values():
        assert re.fullmatch(r"\d{4}-\d\d-\d\d_\d{6}_(answers|search)\.md", file.name)
    # The file is what was printed; where it is goes to stderr.
    assert saved["search.md"].read_text(encoding="utf-8") == search.out
    assert saved["answers.md"].read_text(encoding="utf-8") == answers.out
    assert f"saved: {saved['search.md']}" in search.err
    assert f"saved: {saved['answers.md']}" in answers.err


def test_eval_command_saves_to_the_chosen_folder(
    answering: FakeChatModel, tmp_path: Path, reports_dir: Path
) -> None:
    folder = tmp_path / "runs" / "december"
    path = questions_file(tmp_path, VACATION)

    assert cli.main(["eval", str(path), "--reports-dir", str(folder)]) == 0

    assert len(list(folder.iterdir())) == 1
    assert not reports_dir.exists()


def test_a_report_that_cannot_be_saved_is_still_printed(
    answering: FakeChatModel,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_open = Path.open

    def disk_full(self: Path, mode: str = "r", *args: object, **kwargs: object) -> object:
        if mode == "x":
            raise OSError("No space left on device")
        return real_open(self, mode, *args, **kwargs)

    answering.replies = [VACATION_REPLY]
    path = questions_file(tmp_path, VACATION)
    monkeypatch.setattr(Path, "open", disk_full)

    assert cli.main(["eval", str(path), "--answers"]) == 1

    captured = capsys.readouterr()
    assert captured.out.startswith("Answer evaluation: ")
    assert "the report is not saved: No space left on device" in captured.err


def test_eval_command_needs_a_usable_reports_folder_before_it_asks(
    answering: FakeChatModel,
    searchable: FakeEmbedder,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = questions_file(tmp_path, VACATION)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["eval", str(path), "--answers", "--reports-dir", str(path)])  # it is a file

    assert exit_info.value.code == 2
    assert "cannot create the folder for the reports" in capsys.readouterr().err
    assert (answering.calls, searchable.calls) == ([], [])


@pytest.mark.parametrize(
    ("records", "arguments", "message"),
    [
        ([VACATION], ["--mode", "text"], "--mode does not go with --answers"),
        ([], [], "has no questions"),
    ],
    ids=["mode", "empty-file"],
)
def test_eval_answers_command_rejects_wrong_arguments(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    records: list[dict],
    arguments: list[str],
    message: str,
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["eval", str(questions_file(tmp_path, *records)), "--answers", *arguments])

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "No such file"),
        ("{not json\n", "line 1: not JSON"),
        ('{"question": "Q?", "expected_source": null}\n', "has no question with an expected"),
    ],
    ids=["missing-file", "bad-line", "nothing-to-measure"],
)
def test_eval_command_rejects_a_bad_question_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str | None, message: str
) -> None:
    path = tmp_path / "questions.jsonl"
    if content is not None:
        path.write_text(content, encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["eval", str(path)])

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
