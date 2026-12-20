"""The output of `rag-docs search`: a pure function, no database."""

from rag_docs.cli import format_results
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
