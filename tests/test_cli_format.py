"""The output of `rag-docs search` and `rag-docs ask`: pure functions, no database."""

from rag_docs.answering.citations import CheckedCitation
from rag_docs.answering.prompt import Source
from rag_docs.answering.service import Answer, Outcome
from rag_docs.chat import Usage
from rag_docs.cli import format_answer, format_results
from rag_docs.search.retriever import MethodResult, Retrieved
from rag_docs.storage.search import SearchHit


def result(
    text: str,
    *,
    heading_path: tuple[str, ...] = ("Policy", "Hotel"),
    page: int | None = None,
    vector: MethodResult | None = None,
    found_by_text: MethodResult | None = None,
) -> Retrieved:
    hit = SearchHit(1, 1, "expenses.md", 0, text, heading_path, page, 0.5)
    return Retrieved(hit=hit, score=0.0325, vector=vector, text=found_by_text)


def test_a_result_shows_rank_score_source_and_text() -> None:
    output = format_results([result("Hotel costs are\nreimbursed.")], debug=False)

    assert output == (" 1  0.0325  expenses.md > Policy > Hotel\n    Hotel costs are reimbursed.")


def test_page_and_long_text() -> None:
    output = format_results([result("word " * 50, heading_path=(), page=3)], debug=False)

    source, text = output.split("\n")
    assert source == " 1  0.0325  expenses.md (page 3)"
    assert len(text) == 4 + 100
    assert text.endswith("...")


def test_debug_shows_each_method() -> None:
    output = format_results(
        [
            result("A.", vector=MethodResult(2, 0.61234), found_by_text=MethodResult(1, 0.0129)),
            result("B.", vector=MethodResult(1, 0.7)),
        ],
        debug=True,
    )

    first, second = output.split("\n\n")
    assert first.splitlines()[2] == "    vector: #2 0.6123   text: #1 0.0129"
    assert second.splitlines()[0].startswith(" 2  ")
    assert second.splitlines()[2] == "    vector: #1 0.7000   text: -"


def test_an_answer_with_citations_and_a_warning() -> None:
    hotel = Source("S1", result("...").hit)
    scan = Source("S3", result("...", heading_path=(), page=3).hit)
    answer = Answer(
        outcome=Outcome.ANSWERED,
        text="120 EUR.",
        citations=(
            CheckedCitation(hotel, "Hotel costs\nup to 120 EUR", verified=True),
            CheckedCitation(scan, "Hotels are free.", verified=False),
        ),
        sources=(hotel, scan),
        warnings=("citation 2: the quote is not in S3 word for word",),
        best_similarity=0.61549,
        llm_calls=2,
        usage=Usage(1800, 120),
        elapsed_ms=2345,
    )

    assert format_answer(answer) == (
        "120 EUR.\n"
        "\n"
        "[verified] S1  expenses.md > Policy > Hotel\n"
        '    "Hotel costs up to 120 EUR"\n'
        "\n"
        "[NOT VERIFIED] S3  expenses.md (page 3)\n"
        '    "Hotels are free."\n'
        "\n"
        "warning: citation 2: the quote is not in S3 word for word\n"
        "\n"
        "answered, LLM calls: 2, tokens: 1920, 2345 ms, best similarity: 0.615"
    )


def test_an_answer_with_unknown_numbers() -> None:
    answer = Answer(
        outcome=Outcome.REFUSED,
        text="The documents do not say.",
        citations=(),
        sources=(),
        warnings=(),
        best_similarity=None,
        llm_calls=1,
        usage=None,
        elapsed_ms=10,
    )

    assert format_answer(answer) == (
        "The documents do not say.\n"
        "\n"
        "refused, LLM calls: 1, tokens: unknown, 10 ms, best similarity: -"
    )
