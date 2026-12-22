"""The answer evaluation: when a question passes, and the report. No database, no network:
the answers are built in the test."""

from collections.abc import Sequence

import pytest

from rag_docs.answering.citations import CheckedCitation
from rag_docs.answering.evaluation import AnswerResult, evaluate_answers, format_answer_report
from rag_docs.answering.prompt import Source
from rag_docs.answering.service import Answer, Outcome
from rag_docs.chat import Usage
from rag_docs.search.evaluation import EvalQuestion
from rag_docs.storage.search import SearchHit

HOTEL = EvalQuestion("What is the hotel limit?", "expenses.md")
FOOTBALL = EvalQuestion("Who won the cup?", None)


def source(number: int, name: str) -> Source:
    return Source(f"S{number}", SearchHit(number, 1, name, 0, "Text.", (), None, 0.5))


EXPENSES = source(1, "expenses.md")
HANDBOOK = source(2, "handbook.md")


def answer(
    outcome: Outcome,
    *citations: tuple[Source, bool],
    text: str = "120 EUR.",
    sources: Sequence[Source] = (EXPENSES, HANDBOOK),
    warnings: tuple[str, ...] = (),
    similarity: float | None = 0.6154,
    llm_calls: int = 1,
    usage: Usage | None = Usage(900, 60),  # noqa: B008 - immutable
    elapsed_ms: int = 1000,
) -> Answer:
    return Answer(
        outcome=outcome,
        text=text,
        citations=tuple(
            CheckedCitation(cited, "Hotels: up\nto 120 EUR.", verified)
            for cited, verified in citations
        ),
        sources=tuple(sources),
        warnings=warnings,
        best_similarity=similarity,
        llm_calls=llm_calls,
        usage=usage,
        elapsed_ms=elapsed_ms,
    )


@pytest.mark.parametrize(
    ("given", "problem"),
    [
        (answer(Outcome.ANSWERED, (EXPENSES, True)), None),
        # One verified citation of the expected document is enough.
        (answer(Outcome.ANSWERED, (HANDBOOK, True), (EXPENSES, True)), None),
        (
            answer(Outcome.ANSWERED, (HANDBOOK, True), (HANDBOOK, True)),
            "verified citations only from handbook.md",
        ),
        # The expected document is cited, but that quote is not in it.
        (
            answer(Outcome.ANSWERED, (HANDBOOK, True), (EXPENSES, False)),
            "verified citations only from handbook.md",
        ),
        (answer(Outcome.UNVERIFIED, (EXPENSES, False)), "no verified citation"),
        (answer(Outcome.REFUSED), "refused by the model"),
        (
            answer(Outcome.REFUSED, sources=[HANDBOOK]),
            "refused by the model; the expected document was not among the sources",
        ),
        (answer(Outcome.NO_SOURCES), "refused by the similarity threshold"),
        (answer(Outcome.FAILED), "the model's reply could not be read"),
    ],
    ids=[
        "expected-document",
        "one-of-two",
        "other-document",
        "expected-unverified",
        "unverified",
        "refused",
        "refused-not-found",
        "threshold",
        "failed",
    ],
)
def test_a_question_with_an_answer(given: Answer, problem: str | None) -> None:
    assert AnswerResult(HOTEL, given).problem == problem


@pytest.mark.parametrize(
    ("given", "problem"),
    [
        (answer(Outcome.NO_SOURCES), None),
        (answer(Outcome.REFUSED), None),
        (
            answer(Outcome.ANSWERED, (EXPENSES, True)),
            "answered, but the documents have no answer",
        ),
        (
            answer(Outcome.UNVERIFIED, (EXPENSES, False)),
            "answered, but the documents have no answer",
        ),
        # Nothing was invented, but the service did not refuse either: it broke.
        (answer(Outcome.FAILED), "the model's reply could not be read"),
    ],
    ids=["threshold", "refused", "answered", "unverified", "failed"],
)
def test_a_question_without_an_answer(given: Answer, problem: str | None) -> None:
    assert AnswerResult(FOOTBALL, given).problem == problem


def test_questions_are_asked_one_at_a_time() -> None:
    asked: list[str] = []

    def ask(question: str) -> Answer:
        asked.append(question)
        return answer(Outcome.REFUSED)

    results = evaluate_answers([HOTEL, FOOTBALL], ask=ask)

    assert asked == []
    assert next(results).question == HOTEL
    assert asked == [HOTEL.question]  # the second is asked only when its result is needed
    assert next(results).question == FOOTBALL
    assert asked == [HOTEL.question, FOOTBALL.question]


def test_the_whole_report() -> None:
    results = [
        AnswerResult(HOTEL, answer(Outcome.ANSWERED, (EXPENSES, True), elapsed_ms=1200)),
        AnswerResult(
            EvalQuestion("Taxi | bus?", "expenses.md"),
            answer(
                Outcome.ANSWERED,
                (HANDBOOK, True),
                (EXPENSES, False),
                text="By taxi.\nOr by bus.",
                warnings=("citation 2: the quote is not in S1 word for word",),
                llm_calls=2,
                usage=Usage(1900, 100),
                elapsed_ms=3000,
            ),
        ),
        AnswerResult(
            FOOTBALL,
            answer(
                Outcome.NO_SOURCES,
                text="No relevant information.",
                similarity=None,
                llm_calls=0,
                usage=Usage(0, 0),
                elapsed_ms=80,
            ),
        ),
    ]

    assert format_answer_report(results, run="test-model, k = 5") == (
        "Answer evaluation: test-model, k = 5.\n"
        "\n"
        "| Measure | Value |\n"
        "|---|---|\n"
        "| Answered with a verified citation from the expected document | 1/2 |\n"
        "| Refused when the documents have no answer | 1/1 |\n"
        "| Verified citations | 2/3 |\n"
        "| Questions with a second request to fix the reply | 1/3 |\n"
        "| LLM calls | 3 |\n"
        "| Tokens | 2960 |\n"
        "| Time per question, median / longest | 1200 / 3000 ms |\n"
        "\n"
        "| # | Question | Expected | Passed | Outcome | Verified citations | Best similarity "
        "| LLM calls | Tokens | ms |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
        "| 1 | What is the hotel limit? | expenses.md | yes | answered | 1/1 | 0.615 "
        "| 1 | 960 | 1200 |\n"
        "| 2 | Taxi \\| bus? | expenses.md | NO | answered | 1/2 | 0.615 | 2 | 2000 | 3000 |\n"
        "| 3 | Who won the cup? | refusal | yes | no_sources | 0/0 | - | 0 | 0 | 80 |\n"
        "\n"
        "Not passed:\n"
        "\n"
        "- #2: verified citations only from handbook.md\n"
        "\n"
        "Answers. The checks above do not tell whether an answer is right: read them.\n"
        "\n"
        "**1. What is the hotel limit?**\n"
        "\n"
        "120 EUR.\n"
        "\n"
        '- verified, expenses.md: "Hotels: up to 120 EUR."\n'
        "\n"
        "**2. Taxi | bus?**\n"
        "\n"
        "By taxi. Or by bus.\n"
        "\n"
        '- verified, handbook.md: "Hotels: up to 120 EUR."\n'
        '- NOT VERIFIED, expenses.md: "Hotels: up to 120 EUR."\n'
        "- warning: citation 2: the quote is not in S1 word for word\n"
        "\n"
        "**3. Who won the cup?**\n"
        "\n"
        "No relevant information."
    )


def test_a_report_when_everything_passed() -> None:
    text = format_answer_report([AnswerResult(FOOTBALL, answer(Outcome.REFUSED))], run="m")

    assert "Not passed" not in text
    assert "expected document" not in text  # no question of that group, no row


def test_unknown_tokens_make_the_total_unknown() -> None:
    results = [
        AnswerResult(FOOTBALL, answer(Outcome.REFUSED)),
        AnswerResult(FOOTBALL, answer(Outcome.REFUSED, usage=None)),
    ]

    text = format_answer_report(results, run="m")

    assert "| Tokens | unknown |" in text
    assert "| 1 | 960 | 1000 |" in text  # the row of the first question knows its own
