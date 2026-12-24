"""The retrieval evaluation: metrics, question files and the report without a database,
evaluate() against the test database with the sample documents."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg
import pytest

from rag_docs.ingestion.pipeline import ingest_document
from rag_docs.search.evaluation import (
    CachingEmbedder,
    EvalQuestion,
    ModeReport,
    QuestionResult,
    compute_metrics,
    evaluate,
    first_relevant_rank,
    format_report,
    load_questions,
    missing_sources,
)
from rag_docs.search.retriever import SearchMode

if TYPE_CHECKING:
    from tests.conftest import FakeEmbedder

ROOT = Path(__file__).parents[1]
SAMPLE_DOCS = ROOT / "test_data" / "sample_docs"
QUESTIONS = ROOT / "test_data" / "eval" / "questions.jsonl"
HOLDOUT = ROOT / "test_data" / "eval" / "holdout.jsonl"


# --- Metrics --------------------------------------------------------------------------------


def test_first_relevant_rank() -> None:
    sources = ["a.md", "b.md", "b.md", "c.md"]

    assert first_relevant_rank(sources, "a.md") == 1
    assert first_relevant_rank(sources, "b.md") == 2
    assert first_relevant_rank(sources, "d.md") is None
    assert first_relevant_rank([], "a.md") is None


def test_metrics() -> None:
    metrics = compute_metrics([1, 2, None, 4], k=5)

    assert (metrics.questions, metrics.hits_at_1, metrics.hits_at_k) == (4, 1, 3)
    assert (metrics.hit_at_1, metrics.hit_at_k) == (0.25, 0.75)
    assert metrics.mrr == pytest.approx((1 + 1 / 2 + 0 + 1 / 4) / 4)


def test_a_rank_above_k_is_a_miss() -> None:
    metrics = compute_metrics([1, 6], k=5)

    assert metrics.hits_at_k == 1
    assert metrics.mrr == 0.5


def test_perfect_and_empty_rankings() -> None:
    perfect = compute_metrics([1, 1, 1], k=3)
    assert (perfect.hit_at_1, perfect.hit_at_k, perfect.mrr) == (1.0, 1.0, 1.0)

    nothing = compute_metrics([None, None], k=3)
    assert (nothing.hit_at_1, nothing.hit_at_k, nothing.mrr) == (0.0, 0.0, 0.0)

    with pytest.raises(ValueError, match="no answerable questions"):
        compute_metrics([], k=3)


# --- Question files -------------------------------------------------------------------------


def write_lines(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_the_project_question_file_loads() -> None:
    questions = load_questions(QUESTIONS)

    assert len({question.question for question in questions}) == len(questions) == 38
    assert sum(question.answerable for question in questions) == 20
    assert questions[6] == EvalQuestion(
        "What is the hotel limit per night in Vienna?", "expense-policy.md"
    )


def test_the_holdout_questions_are_new() -> None:
    holdout = load_questions(HOLDOUT)

    assert sum(question.answerable for question in holdout) == 6
    assert len({question.question for question in holdout}) == len(holdout) == 14
    assert not {q.question for q in holdout} & {q.question for q in load_questions(QUESTIONS)}


def test_blank_lines_are_skipped_and_questions_stripped(tmp_path: Path) -> None:
    path = write_lines(
        tmp_path,
        json.dumps({"question": "  Q1? ", "expected_source": "a.md"}),
        "",
        "   ",
        json.dumps({"question": "Q2?", "expected_source": None}),
    )

    assert load_questions(path) == [EvalQuestion("Q1?", "a.md"), EvalQuestion("Q2?", None)]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("{not json", "not JSON"),
        ('["a list"]', "must be a JSON object"),
        ('{"expected_source": "a.md"}', '"question" must be a non-empty string'),
        ('{"question": " ", "expected_source": "a.md"}', '"question" must be a non-empty'),
        ('{"question": 5, "expected_source": "a.md"}', '"question" must be a non-empty'),
        ('{"question": "Q?"}', '"expected_source" must be a file name or null'),
        ('{"question": "Q?", "expected_source": ""}', '"expected_source" must be a file'),
        ('{"question": "Q?", "expected_source": 1}', '"expected_source" must be a file'),
    ],
)
def test_invalid_lines_are_reported_with_their_number(
    tmp_path: Path, line: str, message: str
) -> None:
    path = write_lines(tmp_path, '{"question": "Fine?", "expected_source": null}', line)

    with pytest.raises(ValueError, match=f"questions.jsonl, line 2: {message}"):
        load_questions(path)


def test_missing_sources() -> None:
    questions = [
        EvalQuestion("Q1?", "a.md"),
        EvalQuestion("Q2?", "b.md"),
        EvalQuestion("Q3?", "b.md"),
        EvalQuestion("Q4?", None),
    ]

    assert missing_sources(questions, ["a.md", "c.md"]) == ["b.md"]
    assert missing_sources(questions, ["a.md", "b.md"]) == []


# --- Caching embedder -----------------------------------------------------------------------


def test_every_distinct_text_is_embedded_once(embedder: FakeEmbedder) -> None:
    cached = CachingEmbedder(embedder)

    first = cached.embed(["a", "b", "a"])
    second = cached.embed(["b", "c"])

    assert embedder.calls == [["a", "b"], ["c"]]
    assert first == embedder.embed(["a", "b", "a"])
    assert second == embedder.embed(["b", "c"])
    assert cached.model == embedder.model


# --- Report ---------------------------------------------------------------------------------


def report(mode: SearchMode, ranks: Sequence[int | None], similarity: float | None) -> ModeReport:
    questions = [
        EvalQuestion("Vacation days?", "handbook.md"),
        EvalQuestion("Hotel | limit?", "expenses.md"),
        EvalQuestion("Football?", None),
    ]
    results = []
    for question, rank in zip(questions, [*ranks, None], strict=True):
        sources = ("other.md",) if rank is None else ("other.md",) * (rank - 1) + ("x",)
        results.append(QuestionResult(question, sources, rank, similarity))
    return ModeReport(mode, 3, tuple(results))


def test_report_metrics_and_ranks() -> None:
    text = format_report(
        [
            report(SearchMode.VECTOR, [1, None], 0.6),
            report(SearchMode.HYBRID, [1, 2], None),
        ]
    )

    lines = text.splitlines()
    assert lines[0] == "Retrieval evaluation, k = 3. Questions with an answer: 2, without: 1."
    assert "| vector | 0.500 (1/2) | 0.500 (1/2) | 0.500 |" in lines
    assert "| hybrid | 0.500 (1/2) | 1.000 (2/2) | 0.750 |" in lines
    assert "| # | Question | Expected | vector | hybrid |" in lines
    assert "| 1 | Vacation days? | handbook.md | 1 | 1 |" in lines
    # A "|" in a question would split the cell: it is escaped.
    assert "| 2 | Hotel \\| limit? | expenses.md | - | 2 |" in lines
    assert "- vector, #2: other.md" in lines


def test_report_shows_similarities_of_both_groups_in_vector_mode() -> None:
    text = format_report([report(SearchMode.VECTOR, [1, 1], 0.6)])

    assert "| 3 | Football? | no | 0.600 |" in text
    assert "Lowest with an answer: 0.600. Highest without: 0.600." in text
    assert "Misses" not in text


def test_report_without_vector_mode_has_no_similarities() -> None:
    text = format_report([report(SearchMode.TEXT, [1, 1], None)])

    assert "similarity" not in text


def test_empty_report() -> None:
    assert format_report([]) == ""


# --- evaluate() on the sample documents ------------------------------------------------------


@pytest.fixture
def sample_docs(conn: psycopg.Connection, embedder: FakeEmbedder) -> psycopg.Connection:
    for path in sorted(SAMPLE_DOCS.glob("*.md")):
        ingest_document(
            conn,
            embedder,
            source_name=path.name,
            data=path.read_bytes(),
            chunk_size=1000,
            chunk_overlap=200,
        )
    embedder.calls.clear()
    return conn


@pytest.mark.integration
def test_evaluate_every_mode(sample_docs: psycopg.Connection, embedder: FakeEmbedder) -> None:
    questions = load_questions(QUESTIONS)

    reports = evaluate(
        sample_docs,
        embedder,
        questions,
        modes=list(SearchMode),
        top_k=5,
        candidates=20,
        rrf_k=60,
    )

    assert [report.mode for report in reports] == list(SearchMode)
    # Vector and hybrid mode share the question vectors: every question is embedded once.
    assert sorted(embedder.embedded_texts) == sorted(question.question for question in questions)
    for report in reports:
        assert len(report.results) == 38
        assert all(len(result.sources) <= 5 for result in report.results)
    vector, text, hybrid = reports
    # Full-text search finds the expected document of every answerable question: words of
    # each question occur in its document.
    assert text.metrics.hits_at_k == 20
    assert all(result.best_similarity is None for result in text.results)
    assert all(result.best_similarity is not None for result in vector.results)
    for result in vector.results:
        expected = result.question.expected_source
        if expected is not None:
            assert result.rank == first_relevant_rank(result.sources, expected)
        else:
            assert result.rank is None
    assert hybrid.metrics.questions == 20
