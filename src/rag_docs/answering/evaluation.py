"""Measure the answers on a set of questions with known answers, with the real chat model.

The questions are those of the retrieval evaluation (search/evaluation.py): each names the
document that answers it, or null if no document does. A question passes when

- a document answers it: the outcome is ANSWERED and at least one verified citation is from
  the expected document;
- no document answers it: the question is refused, by the similarity threshold or by the
  model. A reply that could not be read is not a refusal.

This checks where an answer comes from, not whether it is right: "120 EUR" with a real quote
about 200 EUR passes. So the report ends with every answer and its quotes, for a person to
read.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from statistics import median

from rag_docs.answering.service import Answer, Outcome
from rag_docs.search.evaluation import EvalQuestion


@dataclass(frozen=True, slots=True)
class AnswerResult:
    """A question and its answer."""

    question: EvalQuestion
    answer: Answer

    @property
    def problem(self) -> str | None:
        """Why the question does not pass, or None if it passes."""
        outcome = self.answer.outcome
        expected = self.question.expected_source
        if outcome is Outcome.FAILED:
            return "the model's reply could not be read"
        if expected is None:
            return "answered, but the documents have no answer" if self.answer.answerable else None
        if outcome is Outcome.NO_SOURCES:
            return "refused by the similarity threshold"
        if outcome is Outcome.ANSWERED:
            cited = [citation.source.hit.source_name for citation in self.answer.verified]
            if expected in cited:
                return None
            problem = f"verified citations only from {', '.join(dict.fromkeys(cited))}"
        elif outcome is Outcome.UNVERIFIED:
            problem = "no verified citation"
        else:
            problem = "refused by the model"
        # The model can only cite what the search found: then it is not the model's mistake.
        if expected not in {source.hit.source_name for source in self.answer.sources}:
            problem += "; the expected document was not among the sources"
        return problem


def evaluate_answers(
    questions: Sequence[EvalQuestion], *, ask: Callable[[str], Answer]
) -> Iterator[AnswerResult]:
    """Ask the questions one by one. ask is answer_question() with its settings bound.

    The results come one at a time: a run takes minutes, and the caller can show progress.
    """
    for question in questions:
        yield AnswerResult(question, ask(question.question))


def format_answer_report(results: Sequence[AnswerResult], *, run: str) -> str:
    """The report as Markdown: totals, a row per question, what did not pass, the answers.

    run describes the settings that shape the answers (model, k, threshold), so that the
    reports of two runs can be compared.
    """
    lines = [f"Answer evaluation: {run}.", "", "| Measure | Value |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in _totals(results)]

    lines += [
        "",
        "| # | Question | Expected | Passed | Outcome | Verified citations | Best similarity "
        "| LLM calls | Tokens | ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for number, result in enumerate(results, start=1):
        answer = result.answer
        similarity = "-" if answer.best_similarity is None else f"{answer.best_similarity:.3f}"
        lines.append(
            f"| {number} | {_line(result.question.question).replace('|', '\\|')}"
            f" | {result.question.expected_source or 'refusal'}"
            f" | {'yes' if result.problem is None else 'NO'} | {answer.outcome}"
            f" | {len(answer.verified)}/{len(answer.citations)} | {similarity}"
            f" | {answer.llm_calls} | {_tokens([result])} | {answer.elapsed_ms} |"
        )

    problems = [
        f"- #{number}: {result.problem}"
        for number, result in enumerate(results, start=1)
        if result.problem is not None
    ]
    if problems:
        lines += ["", "Not passed:", "", *problems]

    lines += ["", "Answers. The checks above do not tell whether an answer is right: read them."]
    for number, result in enumerate(results, start=1):
        lines += ["", f"**{number}. {_line(result.question.question)}**", ""]
        lines.append(_line(result.answer.text))
        details = [
            f"- {'verified' if citation.verified else 'NOT VERIFIED'}, "
            f'{citation.source.hit.source_name}: "{_line(citation.quote)}"'
            for citation in result.answer.citations
        ]
        details += [f"- warning: {_line(warning)}" for warning in result.answer.warnings]
        if details:
            lines += ["", *details]
    return "\n".join(lines)


def _totals(results: Sequence[AnswerResult]) -> list[tuple[str, str]]:
    """The rows of the first table. A group without questions has no row."""
    rows = []
    for answerable, name in (
        (True, "Answered with a verified citation from the expected document"),
        (False, "Refused when the documents have no answer"),
    ):
        group = [result for result in results if result.question.answerable is answerable]
        if group:
            passed = sum(1 for result in group if result.problem is None)
            rows.append((name, f"{passed}/{len(group)}"))
    citations = [citation for result in results for citation in result.answer.citations]
    verified = sum(1 for citation in citations if citation.verified)
    times = [result.answer.elapsed_ms for result in results]
    return [
        *rows,
        ("Verified citations", f"{verified}/{len(citations)}"),
        (
            "Questions with a second request to fix the reply",
            f"{sum(1 for result in results if result.answer.llm_calls > 1)}/{len(results)}",
        ),
        ("LLM calls", str(sum(result.answer.llm_calls for result in results))),
        ("Tokens", _tokens(results)),
        ("Time per question, median / longest", f"{median(times):.0f} / {max(times)} ms"),
    ]


def _tokens(results: Sequence[AnswerResult]) -> str:
    """The tokens of all results, "unknown" if the provider did not report some of them."""
    total = 0
    for result in results:
        if result.answer.usage is None:
            return "unknown"
        total += result.answer.usage.total_tokens
    return str(total)


def _line(text: str) -> str:
    """Text on one line: a line break would end a table row or a list item."""
    return " ".join(text.split())
