"""Measure the retrieval on a set of questions with known answers: hit@1, hit@k and MRR.

A question is a line of a JSONL file: {"question": "...", "expected_source": "file.md"}, or
"expected_source": null for a question the documents do not answer. Relevance is judged by
document: a result is relevant when it comes from the expected file. The rank of a question
is the position of the first relevant result, starting at 1, or None if none of the top k
results is relevant.

- hit@1: the share of questions whose first result is relevant.
- hit@k: the share of questions with a relevant result among the first k.
- MRR (mean reciprocal rank): the mean of 1 / rank, with 0 for a question without a relevant
  result in the first k. 1.0 means every first result is relevant; a relevant result always
  at rank 2 gives 0.5.

The metrics count answerable questions only. For the others the report shows how similar the
best chunk was, which is what a refusal threshold (stage 4) has to be chosen from.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from psycopg import Connection

from rag_docs.embeddings import Embedder, Vector
from rag_docs.search.retriever import Retrieved, SearchMode, retrieve


@dataclass(frozen=True, slots=True)
class EvalQuestion:
    question: str
    expected_source: str | None

    @property
    def answerable(self) -> bool:
        return self.expected_source is not None


def load_questions(path: Path) -> list[EvalQuestion]:
    """Read the questions of a JSONL file. Blank lines are skipped.

    Raises ValueError with the line number for a line that is not a valid question.
    """
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path.name}, line {number}"
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            msg = f"{where}: not JSON ({error.msg})"
            raise ValueError(msg) from error
        if not isinstance(record, dict):
            msg = f"{where}: must be a JSON object"
            raise ValueError(msg)
        question = record.get("question")
        if not isinstance(question, str) or not question.strip():
            msg = f'{where}: "question" must be a non-empty string'
            raise ValueError(msg)
        # The key is required: a forgotten expected_source must not turn a question into
        # one without an answer.
        expected = record.get("expected_source", "")
        if expected is not None and (not isinstance(expected, str) or not expected):
            msg = f'{where}: "expected_source" must be a file name or null'
            raise ValueError(msg)
        questions.append(EvalQuestion(question.strip(), expected))
    return questions


def first_relevant_rank(sources: Sequence[str], expected: str) -> int | None:
    """The position (starting at 1) of the first source equal to expected, or None."""
    for rank, source in enumerate(sources, start=1):
        if source == expected:
            return rank
    return None


@dataclass(frozen=True, slots=True)
class Metrics:
    questions: int
    hits_at_1: int
    hits_at_k: int
    mrr: float

    @property
    def hit_at_1(self) -> float:
        return self.hits_at_1 / self.questions

    @property
    def hit_at_k(self) -> float:
        return self.hits_at_k / self.questions


def compute_metrics(ranks: Sequence[int | None], *, k: int) -> Metrics:
    """Metrics of answerable questions from their ranks; a rank above k counts as a miss.

    Raises ValueError for an empty list: the metrics of no questions are undefined.
    """
    if not ranks:
        msg = "no answerable questions to compute metrics for"
        raise ValueError(msg)
    found = [rank for rank in ranks if rank is not None and rank <= k]
    return Metrics(
        questions=len(ranks),
        hits_at_1=sum(1 for rank in found if rank == 1),
        hits_at_k=len(found),
        mrr=sum(1 / rank for rank in found) / len(ranks),
    )


@dataclass(frozen=True, slots=True)
class QuestionResult:
    """What one mode found for one question.

    sources are the documents of the results, best first, one entry per chunk. best_similarity
    is the highest cosine similarity among the results, None in full-text mode.
    """

    question: EvalQuestion
    sources: tuple[str, ...]
    rank: int | None
    best_similarity: float | None


@dataclass(frozen=True, slots=True)
class ModeReport:
    mode: SearchMode
    k: int
    results: tuple[QuestionResult, ...]

    @property
    def metrics(self) -> Metrics:
        return compute_metrics(
            [result.rank for result in self.results if result.question.answerable], k=self.k
        )


class CachingEmbedder:
    """Embeds every distinct text once: vector and hybrid mode share the question vectors.

    Half the provider requests, and both modes are compared on exactly the same vectors.
    """

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._vectors: dict[str, Vector] = {}

    @property
    def model(self) -> str:
        return self._embedder.model

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        missing = list(dict.fromkeys(text for text in texts if text not in self._vectors))
        if missing:
            self._vectors.update(zip(missing, self._embedder.embed(missing), strict=True))
        return [self._vectors[text] for text in texts]


def evaluate(
    conn: Connection,
    embedder: Embedder,
    questions: Sequence[EvalQuestion],
    *,
    modes: Sequence[SearchMode],
    top_k: int,
    candidates: int,
    rrf_k: int,
) -> list[ModeReport]:
    """Run every question in every mode, one report per mode, in the order of modes."""
    cached = CachingEmbedder(embedder)
    reports = []
    for mode in modes:
        results = []
        for question in questions:
            found = retrieve(
                conn,
                cached,
                question.question,
                mode=mode,
                top_k=top_k,
                candidates=candidates,
                rrf_k=rrf_k,
            )
            results.append(_question_result(question, found))
        reports.append(ModeReport(mode, top_k, tuple(results)))
    return reports


def _question_result(question: EvalQuestion, found: Sequence[Retrieved]) -> QuestionResult:
    sources = tuple(result.hit.source_name for result in found)
    similarities = [result.vector.score for result in found if result.vector is not None]
    return QuestionResult(
        question=question,
        sources=sources,
        rank=None
        if question.expected_source is None
        else first_relevant_rank(sources, question.expected_source),
        best_similarity=max(similarities, default=None),
    )


def missing_sources(questions: Sequence[EvalQuestion], stored: Sequence[str]) -> list[str]:
    """Expected sources that are not stored: the metrics would count them as misses."""
    expected = {question.expected_source for question in questions if question.answerable}
    return sorted(str(source) for source in expected - set(stored))


def format_report(reports: Sequence[ModeReport]) -> str:
    """The report as Markdown: metrics per mode, every answerable question, the others.

    The tables can be pasted as they are into a stage report or the README.
    """
    if not reports:
        return ""
    k = reports[0].k
    questions = [result.question for result in reports[0].results]
    answerable = [question for question in questions if question.answerable]
    lines = [
        f"Retrieval evaluation, k = {k}. Questions with an answer: {len(answerable)}, "
        f"without: {len(questions) - len(answerable)}.",
        "",
        f"| Mode | hit@1 | hit@{k} | MRR |",
        "|---|---|---|---|",
    ]
    for report in reports:
        metrics = report.metrics
        lines.append(
            f"| {report.mode} | {metrics.hit_at_1:.3f} ({metrics.hits_at_1}/{metrics.questions})"
            f" | {metrics.hit_at_k:.3f} ({metrics.hits_at_k}/{metrics.questions})"
            f" | {metrics.mrr:.3f} |"
        )

    modes = " | ".join(str(report.mode) for report in reports)
    lines += [
        "",
        "Rank of the first chunk from the expected document (- if not in the first k):",
        "",
        f"| # | Question | Expected | {modes} |",
        "|---|---|---|" + "---|" * len(reports),
    ]
    rows = [
        (number, question)
        for number, question in enumerate(questions, start=1)
        if question.answerable
    ]
    for number, question in rows:
        ranks = " | ".join(_rank(report.results[number - 1].rank) for report in reports)
        lines.append(
            f"| {number} | {_cell(question.question)} | {question.expected_source} | {ranks} |"
        )

    misses = [
        (report.mode, number, result)
        for report in reports
        for number, result in enumerate(report.results, start=1)
        if result.question.answerable and result.rank is None
    ]
    if misses:
        lines += ["", "Misses: the documents of the first k chunks instead.", ""]
        lines += [
            f"- {mode}, #{number}: {', '.join(result.sources) or 'nothing found'}"
            for mode, number, result in misses
        ]

    vector = next((report for report in reports if report.mode is SearchMode.VECTOR), None)
    if vector is not None:
        lines += _similarities(vector)
    return "\n".join(lines)


def _similarities(report: ModeReport) -> list[str]:
    """The best cosine similarity per question: how far apart the two groups are."""
    lines = [
        "",
        "Best cosine similarity in vector mode:",
        "",
        "| # | Question | Answer in the documents | Best similarity |",
        "|---|---|---|---|",
    ]
    for number, result in enumerate(report.results, start=1):
        similarity = "-" if result.best_similarity is None else f"{result.best_similarity:.3f}"
        has_answer = "yes" if result.question.answerable else "no"
        lines.append(
            f"| {number} | {_cell(result.question.question)} | {has_answer} | {similarity} |"
        )
    groups = {
        answerable: [
            result.best_similarity
            for result in report.results
            if result.question.answerable is answerable and result.best_similarity is not None
        ]
        for answerable in (True, False)
    }
    if groups[True] and groups[False]:
        lines += [
            "",
            f"Lowest with an answer: {min(groups[True]):.3f}. "
            f"Highest without: {max(groups[False]):.3f}.",
        ]
    return lines


def _rank(rank: int | None) -> str:
    return "-" if rank is None else str(rank)


def _cell(text: str) -> str:
    """Text for a Markdown table cell: a "|" would end the cell."""
    return text.replace("|", "\\|")
