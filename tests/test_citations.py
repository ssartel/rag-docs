"""Checking citations against the sources: real quotes, invented quotes, sources that do not
exist. No database, no network: the sources are SearchHit values built in the test, with
texts from test_data/sample_docs."""

import pytest

from rag_docs.answering.citations import (
    MIN_QUOTE_WORDS,
    CheckedCitation,
    CitationCheck,
    check_citations,
    normalize,
)
from rag_docs.answering.parsing import Citation
from rag_docs.answering.prompt import Source, number_sources
from rag_docs.storage.search import SearchHit

ACCOMMODATION = (
    "Hotel costs are reimbursed up to 120 EUR per night in Slovakia and up to 160 EUR per "
    "night abroad. In capital cities abroad, the limit is 200 EUR per night."
)
SICK_LEAVE = (
    "Employees who are sick must inform their team lead before 10:00 on the first day of "
    "absence. For absences longer than three days, a doctor's confirmation is required."
)
FIRST_DAY = (
    "Your first day starts at 9:30 in the Prešov office. You will:\n\n"
    "- receive your laptop and set up the password manager and MFA together with IT;\n"
    "- meet your team lead and your onboarding buddy;"
)


def hit(text: str, chunk_id: int) -> SearchHit:
    return SearchHit(chunk_id, 1, "doc.md", 0, text, ("Doc",), None, 0.5)


SOURCES = number_sources([hit(ACCOMMODATION, 1), hit(SICK_LEAVE, 2), hit(FIRST_DAY, 3)])
S1, S2, S3 = SOURCES


def check(*citations: tuple[str, str], sources: tuple[Source, ...] = SOURCES) -> CitationCheck:
    return check_citations([Citation(source, quote) for source, quote in citations], sources)


def test_exact_quote_is_verified() -> None:
    result = check(("S1", "In capital cities abroad, the limit is 200 EUR per night."))

    assert result.citations == (
        CheckedCitation(S1, "In capital cities abroad, the limit is 200 EUR per night.", True),
    )
    assert result.problems == ()
    assert result.verified == result.citations


@pytest.mark.parametrize(
    "quote",
    [
        "in capital cities abroad, THE LIMIT is 200 eur per night",  # letter case
        "In capital  cities\nabroad,\tthe limit is 200 EUR per night.",  # whitespace
        "In capital cities abroad, the limit is 200\N{NO-BREAK SPACE}EUR per night.",
        '"In capital cities abroad, the limit is 200 EUR per night."',  # quote marks
        "\u201cthe limit is 200 EUR per night\u201d",  # typographic quote marks
        "...the limit is 200 EUR per night.",  # the end of a sentence
        "Hotel costs are reimbursed up to 120 EUR per night in Slovakia\N{HORIZONTAL ELLIPSIS}",
        "Hotel costs are reimbursed up to 120 EUR per night in Slovakia.",  # an added full stop
        "  up to 160 EUR per night abroad  ",
    ],
    ids=[
        "case",
        "whitespace",
        "no-break-space",
        "straight-quotes",
        "typographic-quotes",
        "leading-dots",
        "ellipsis-character",
        "added-full-stop",
        "surrounding-spaces",
    ],
)
def test_equivalent_quotes_are_verified(quote: str) -> None:
    result = check(("S1", quote))

    assert result.problems == ()
    assert result.citations == (CheckedCitation(S1, quote.strip(), True),)


def test_typographic_apostrophe_matches_a_straight_one() -> None:
    quote = (
        "For absences longer than three days, a doctor\N{RIGHT SINGLE QUOTATION MARK}s confirmation"
    )

    assert check(("S2", quote)).problems == ()


def test_dashes_are_compared_as_hyphens() -> None:
    sources = number_sources([hit("Office hours are 9-17 on weekdays.", 1)])

    result = check(("S1", "Office hours are 9\N{EN DASH}17"), sources=sources)

    assert result.problems == ()


@pytest.mark.parametrize(
    "quote",
    [
        "In capital cities abroad, the limit is 250 EUR per night.",  # a changed number
        "In capital cities, the limit is 200 EUR per night.",  # a missing word
        "In all capital cities abroad, the limit is 200 EUR per night.",  # an added word
        "The hotel limit in capitals abroad is 200 EUR per night.",  # a paraphrase
        "Vienna hotels are reimbursed up to 200 EUR per night.",  # invented
    ],
    ids=["number", "missing-word", "added-word", "paraphrase", "invented"],
)
def test_changed_quotes_are_not_verified(quote: str) -> None:
    result = check(("S1", quote))

    assert result.citations == (CheckedCitation(S1, quote, False),)
    assert result.verified == ()
    assert result.problems == (
        "citation 1: the quote is not in S1 word for word; "
        "copy the words exactly as they stand in the source",
    )


@pytest.mark.parametrize(
    "quote",
    [
        "In capital cities abroad, the limit is 20",  # the start of "200"
        "apital cities abroad, the limit",  # the end of "capital"
        "the limit is 200 EUR per nigh",  # the start of "night"
    ],
    ids=["number-cut", "word-cut-at-start", "word-cut-at-end"],
)
def test_a_quote_must_not_cut_a_word(quote: str) -> None:
    result = check(("S1", quote))

    assert result.verified == ()


def test_a_quote_ending_before_punctuation_is_whole() -> None:
    # "abroad" is followed by "," in the text: a word boundary, not part of the word.
    assert check(("S1", "In capital cities abroad")).problems == ()


def test_characters_of_regular_expressions_are_plain_text() -> None:
    # The search uses a regular expression; in a quote "." and "(" are just characters.
    sources = number_sources([hit("Multi-factor authentication (MFA) is mandatory.", 1)])

    assert check(("S1", "authentication (MFA) is mandatory"), sources=sources).problems == ()
    assert check(("S3", "Your first day starts at 9.30")).verified == ()  # 9:30 in S3


def test_a_quote_that_leaves_words_out_is_told_so() -> None:
    result = check(("S1", "Hotel costs are reimbursed ... 200 EUR per night."))

    assert result.problems == (
        "citation 1: the quote is not in S1 word for word: it leaves words out with '...'; "
        "quote one continuous passage",
    )


def test_a_quote_from_another_source_is_told_where_it_is() -> None:
    result = check(("S1", "a doctor's confirmation is required"))

    assert result.citations == (CheckedCitation(S1, "a doctor's confirmation is required", False),)
    assert result.problems == (
        "citation 1: the quote is not in S1 word for word, it is in S2: cite that source instead",
    )


@pytest.mark.parametrize("source", ["S4", "S0", "Source 1", ""])
def test_a_citation_of_a_source_that_was_not_given_is_dropped(source: str) -> None:
    result = check((source, "In capital cities abroad, the limit is 200 EUR per night."))

    assert result.citations == ()
    assert result.problems == (
        f"citation 1: there is no source {source!r}; the sources are S1 to S3",
    )


def test_with_one_source_the_problem_names_it() -> None:
    result = check(("S2", "the limit is 200 EUR per night"), sources=(S1,))

    assert result.problems == ("citation 1: there is no source 'S2'; the sources are S1",)


@pytest.mark.parametrize("quote", ["", "   ", '""', "..."])
def test_an_empty_quote_is_not_verified(quote: str) -> None:
    result = check(("S1", quote))

    assert result.citations == (CheckedCitation(S1, quote.strip(), False),)
    assert result.problems == ("citation 1: the quote is empty",)


def test_a_short_quote_is_not_verified_even_if_it_is_in_the_source() -> None:
    result = check(("S1", "200 EUR"), ("S1", "EUR."))

    assert [citation.verified for citation in result.citations] == [False, False]
    assert result.problems == (
        "citation 1: the quote has 2 words, too few to show where the fact comes from; "
        "quote at least 3 words of the sentence that states it",
        "citation 2: the quote has 1 word, too few to show where the fact comes from; "
        "quote at least 3 words of the sentence that states it",
    )


def test_a_quote_of_exactly_the_minimum_length_is_verified() -> None:
    assert MIN_QUOTE_WORDS == 3

    assert check(("S1", "200 EUR per")).problems == ()


def test_problems_number_the_citations_in_the_model_order() -> None:
    result = check(
        ("S1", "the limit is 200 EUR per night"),
        ("S9", "a doctor's confirmation is required"),
        ("S2", "a doctor's note is required"),
        ("S3", "Your first day starts at 9:30"),
    )

    assert [(c.source.id, c.verified) for c in result.citations] == [
        ("S1", True),
        ("S2", False),
        ("S3", True),
    ]
    assert [problem.split(":")[0] for problem in result.problems] == ["citation 2", "citation 3"]
    assert [c.source.id for c in result.verified] == ["S1", "S3"]


def test_a_repeated_citation_is_kept_once() -> None:
    result = check(
        ("S1", "the limit is 200 EUR per night"),
        ("S1", "The limit is 200 EUR per night."),  # the same after normalization
        ("S2", "Employees who are sick must inform their team lead"),
    )

    assert [(c.source.id, c.quote) for c in result.citations] == [
        ("S1", "the limit is 200 EUR per night"),
        ("S2", "Employees who are sick must inform their team lead"),
    ]
    assert result.problems == ()


def test_a_quote_across_list_items_must_keep_the_marker() -> None:
    # Line breaks are forgiven, the "- " of the next list item is text like any other.
    with_marker = "You will:\n- receive your laptop"
    without_marker = "together with IT; meet your team lead and your onboarding buddy"

    result = check(("S3", with_marker), ("S3", without_marker))

    assert [citation.verified for citation in result.citations] == [True, False]


def test_normalize() -> None:
    assert normalize("  A\u00a0B\N{EN DASH}C\n\nD\N{RIGHT SINGLE QUOTATION MARK}s ﬁle \u2026 ") == (
        "a b-c d's file ..."
    )
