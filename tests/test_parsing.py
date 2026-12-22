"""Reading the answer JSON out of a model's reply: clean JSON, JSON in a code block or among
other text, JSON of the wrong shape, broken JSON. No network: the replies are strings."""

import pytest

from rag_docs.answering.parsing import AnswerParseError, Citation, ParsedAnswer, parse_answer

ANSWER_JSON = (
    '{"answerable": true, '
    '"citations": [{"source": "S1", "quote": "In capital cities abroad, the limit is 200 EUR '
    'per night."}], '
    '"answer": "200 EUR per night: Vienna is a capital city abroad."}'
)
ANSWER = ParsedAnswer(
    answerable=True,
    answer="200 EUR per night: Vienna is a capital city abroad.",
    citations=(Citation("S1", "In capital cities abroad, the limit is 200 EUR per night."),),
)


@pytest.mark.parametrize(
    "reply",
    [
        ANSWER_JSON,
        f"\n  {ANSWER_JSON}  \n",
        f"```json\n{ANSWER_JSON}\n```",
        f"```\n{ANSWER_JSON}\n```",
        f"Here is the answer:\n\n{ANSWER_JSON}\n\nLet me know if you need more.",
        f"<think>The user means {{a city}}; Vienna is a capital.</think>\n{ANSWER_JSON}",
        f'{{"note": "first draft"}} {ANSWER_JSON}',
        f'{{"response": {ANSWER_JSON}}}',
        f"[{ANSWER_JSON}]",
    ],
    ids=[
        "clean",
        "whitespace",
        "json-code-block",
        "plain-code-block",
        "text-around",
        "reasoning-with-braces",
        "other-object-first",
        "wrapped-in-an-object",
        "in-a-list",
    ],
)
def test_the_answer_is_found(reply: str) -> None:
    assert parse_answer(reply) == ANSWER


def test_first_fitting_object_wins() -> None:
    second = ANSWER_JSON.replace("200 EUR per night:", "Two hundred:")

    assert parse_answer(f"{ANSWER_JSON}\n{second}") == ANSWER


def test_refusal() -> None:
    reply = '{"answerable": false, "citations": [], "answer": "The documents do not say."}'

    assert parse_answer(reply) == ParsedAnswer(False, "The documents do not say.", ())


@pytest.mark.parametrize(
    "reply",
    [
        '{"answerable": false, "answer": "Not in the documents."}',
        '{"answerable": false, "citations": null, "answer": "Not in the documents."}',
    ],
    ids=["missing", "null"],
)
def test_missing_or_null_citations_are_empty(reply: str) -> None:
    assert parse_answer(reply).citations == ()


def test_null_answer_is_empty() -> None:
    assert parse_answer('{"answerable": false, "citations": [], "answer": null}').answer == ""


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('"S1"', "S1"),
        ('"s2"', "S2"),
        ('"[S3]"', "S3"),
        ('" S4 "', "S4"),
        ('"S05"', "S5"),
        ("6", "S6"),
        ('"Source 1"', "Source 1"),  # kept: item 4 reports a source that does not exist
        ('"S1, S2"', "S1, S2"),
    ],
)
def test_source_ids_are_normalized(source: str, expected: str) -> None:
    citation = f'{{"source": {source}, "quote": "q"}}'
    reply = f'{{"answerable": true, "citations": [{citation}], "answer": "a"}}'

    assert parse_answer(reply).citations == (Citation(expected, "q"),)


def test_quote_and_answer_are_kept_as_they_are() -> None:
    # Whitespace in a quote is item 4's business: it compares with normalized spacing.
    reply = (
        '{"answerable": true, "citations": [{"source": "S1", "quote": "  Up to\\n5 days. "}], '
        '"answer": " Five days.\\n"}'
    )

    parsed = parse_answer(reply)

    assert parsed.citations == (Citation("S1", "  Up to\n5 days. "),)
    assert parsed.answer == " Five days.\n"


def test_unknown_keys_are_ignored() -> None:
    reply = ANSWER_JSON.replace('{"answerable"', '{"confidence": 0.9, "answerable"')

    assert parse_answer(reply) == ANSWER


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ("", "the reply contains no JSON object"),
        ("The documents do not say.", "the reply contains no JSON object"),
        ('["S1", "S2"]', "the reply contains no JSON object"),
        (
            '{"answerable": true, "citations": [], "answer": "a",}',
            r"not valid JSON: Illegal trailing comma before end of object: line 1, column 52",
        ),
        (
            "{'answerable': true, 'citations': [], 'answer': 'a'}",
            r"not valid JSON: Expecting property name enclosed in double quotes",
        ),
        (
            '{"answerable": true, "citations": [], "answer": "a"',
            r"not valid JSON: Expecting ',' delimiter: line 1, column 52",
        ),
        (
            '{"citations": [], "answer": "a"}',
            r"does not have the required shape: answerable: Field required",
        ),
        (
            '{"answerable": "maybe", "citations": [], "answer": "a"}',
            r"does not have the required shape: answerable: Input should be a valid boolean",
        ),
        (
            '{"answerable": true, "citations": [{"source": "S1"}], "answer": "a"}',
            r"does not have the required shape: citations\.0\.quote: Field required",
        ),
        (
            '{"answerable": true, "citations": "S1", "answer": "a"}',
            r"does not have the required shape: citations: Input should be a valid list",
        ),
    ],
    ids=[
        "empty",
        "prose",
        "array-of-strings",
        "trailing-comma",
        "single-quotes",
        "unclosed",
        "no-answerable",
        "answerable-not-bool",
        "citation-without-quote",
        "citations-not-a-list",
    ],
)
def test_unusable_replies_are_explained(reply: str, message: str) -> None:
    with pytest.raises(AnswerParseError, match=message):
        parse_answer(reply)


def test_a_reply_cut_off_is_reported_as_broken_json() -> None:
    # Cut at the token limit inside the answer: only the quote object can still be read, and
    # it lacks "answerable". The message must be about the cut, the longest attempt.
    reply = (
        '{"answerable": true, "citations": [{"source": "S1", "quote": "200 EUR per night."}], '
        '"answer": "In Vienna the limit is'
    )

    with pytest.raises(
        AnswerParseError,
        match=r"not valid JSON: Unterminated string starting at: line 1, column \d+$",
    ):
        parse_answer(reply)


def test_the_problem_of_the_longest_attempt_is_reported() -> None:
    # "{a city}" is the first "{", and it is not JSON. The answer object after it is the
    # longest attempt: its wrong value is what the model has to fix.
    reply = (
        "<think>The user means {a city}.</think>"
        '{"answerable": "maybe", "citations": [], "answer": "200 EUR."}'
    )

    with pytest.raises(AnswerParseError, match=r"answerable: Input should be a valid boolean"):
        parse_answer(reply)


def test_the_error_position_counts_from_the_start_of_the_reply() -> None:
    reply = 'Sure!\n```json\n{"answerable": true,\n "answer": "a"\n "citations": []}\n```'

    with pytest.raises(AnswerParseError, match=r"Expecting ',' delimiter: line 5, column 2"):
        parse_answer(reply)
