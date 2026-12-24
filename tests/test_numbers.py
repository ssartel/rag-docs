"""The numbers of an answer against the evidence: compared by value, not by spelling."""

import pytest

from rag_docs.answering.numbers import unconfirmed_numbers

LIMIT = "In capital cities abroad, the limit is 200 EUR per night."


def test_a_number_of_the_quote_is_confirmed() -> None:
    assert unconfirmed_numbers("The limit is 200 EUR.", [LIMIT]) == ()


def test_another_number_is_not() -> None:
    assert unconfirmed_numbers("The limit is 500 EUR.", [LIMIT]) == ("500",)


@pytest.mark.parametrize("number", ["20", "2", "2000", "00", "200.5"])
def test_a_similar_number_is_not(number: str) -> None:
    assert unconfirmed_numbers(f"The limit is {number} EUR.", [LIMIT]) == (number,)


def test_any_evidence_text_confirms() -> None:
    question = "Who has to approve an expense of 500 EUR?"
    quote = "Expenses from 100 EUR to 1,000 EUR must be approved by the team lead."

    answer = "An expense of 500 EUR (between 100 and 1000) is approved by the team lead."

    assert unconfirmed_numbers(answer, [question, quote]) == ()
    assert unconfirmed_numbers(answer, [quote]) == ("500",)


def test_numbers_are_reported_once_in_the_order_of_the_answer() -> None:
    answer = "Up to 90 days, 200 EUR, 14 nights, 90 days."

    assert unconfirmed_numbers(answer, [LIMIT]) == ("90", "14")


@pytest.mark.parametrize(
    ("answer", "evidence"),
    [
        ("1000 EUR", "1,000 EUR"),
        ("1 000 EUR", "1,000 EUR"),
        ("1\N{NO-BREAK SPACE}000 EUR", "1,000 EUR"),
        ("1\N{NARROW NO-BREAK SPACE}000 EUR", "1000 EUR"),
        ("1.000 EUR", "1,000 EUR"),
        ("1.250.000 EUR", "1,250,000 EUR"),
        ("1.250,50 EUR", "1,250.50 EUR"),
        ("1 250,5 EUR", "1,250.50 EUR"),
        ("200.00 EUR", "200 EUR"),
        ("3,5 hours", "3.5 hours"),
        ("0,125 l", "0.125 l"),
        ("at 09:30", "at 9:30"),
        ("o 9.30", "at 9:30"),
        ("after 22", "after 22:00"),
        ("after 22:00", "after 22"),
        ("€200", "200 EUR"),
        ("200EUR", "200 EUR"),
        ("a 30-minute call", "30 minutes"),
        ("10:00-15:00", "10:00 to 15:00"),
        ("10\N{EN DASH}15 days", "10 to 15 days"),
        ("until 31.12.2026", "until 31.12.2026"),
        ("05 days", "5 days"),
        ("on floor 2 2000 EUR", "floor 2: 2000 EUR"),
    ],
)
def test_the_same_value_in_another_spelling(answer: str, evidence: str) -> None:
    assert unconfirmed_numbers(answer, [evidence]) == ()


@pytest.mark.parametrize(
    ("answer", "evidence", "unconfirmed"),
    [
        ("1,000 EUR", "1 hour", "1,000"),
        ("1.000 EUR", "1 hour", "1.000"),
        ("10,000 EUR", "1,000 EUR", "10,000"),
        ("0.125 l", "125 l", "0.125"),
        ("3.5 hours", "35 hours", "3.5"),
        ("at 9:30", "at 9:00", "9:30"),
        ("at 9:30", "930 EUR", "9:30"),
        ("until 31.12.2026", "until 31.12.2025", "31.12.2026"),
    ],
)
def test_a_similar_spelling_of_another_value(answer: str, evidence: str, unconfirmed: str) -> None:
    assert unconfirmed_numbers(answer, [evidence]) == (unconfirmed,)


@pytest.mark.parametrize(
    ("answer", "evidence"),
    [
        ("4 days", "up to four days per week"),
        ("4 dni", "Up to Four days"),
        ("0 days", "zero days"),
        ("19 days", "nineteen days"),
        ("20 days", "twenty days"),
        ("25 days", "twenty-five days"),
        ("99 days", "ninety nine days"),
        ("a 3-month period", "three-month period"),
    ],
)
def test_a_number_word_of_the_evidence_confirms_digits(answer: str, evidence: str) -> None:
    assert unconfirmed_numbers(answer, [evidence]) == ()


@pytest.mark.parametrize(
    ("answer", "evidence"),
    [("5 days", "twenty-five days"), ("10 days", "often"), ("1 day", "someone"), ("8 h", "weight")],
)
def test_a_part_of_a_word_or_of_a_compound_does_not_confirm(answer: str, evidence: str) -> None:
    assert unconfirmed_numbers(answer, [evidence]) == (answer.split()[0],)


def test_number_words_in_the_answer_are_not_checked() -> None:
    assert unconfirmed_numbers("There are two cases, five days each.", [LIMIT]) == ()


@pytest.mark.parametrize("name", ["S1", "MP3", "v2.1", "A4"])
def test_digits_of_a_name_are_not_numbers(name: str) -> None:
    assert unconfirmed_numbers(f"See {name}: 200 EUR.", [LIMIT]) == ()


@pytest.mark.parametrize("answer", ["1. Ask HR.\n2. Pay 200 EUR.", "Steps:\n 1) Ask.\n 2) Pay."])
def test_markers_of_a_numbered_list_are_not_numbers(answer: str) -> None:
    assert unconfirmed_numbers(answer, [LIMIT]) == ()


def test_numbers_inside_a_numbered_list_are_checked() -> None:
    answer = "1. Ask HR within 7 days.\n2. Pay 200 EUR."

    assert unconfirmed_numbers(answer, [LIMIT]) == ("7",)


@pytest.mark.parametrize(
    ("answer", "unconfirmed"),
    [("31. marca", ("31",)), ("1. marca", ("1",)), ("30. marca\n31. marca", ("30", "31"))],
)
def test_a_date_at_the_start_of_a_line_is_not_a_list(
    answer: str, unconfirmed: tuple[str, ...]
) -> None:
    assert unconfirmed_numbers(answer, [LIMIT]) == unconfirmed


def test_an_answer_without_numbers() -> None:
    assert unconfirmed_numbers("The team lead approves it.", []) == ()
