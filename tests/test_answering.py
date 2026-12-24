"""The answer step with a scripted fake chat model and a fake search: no database, no network.

The six cases the spec asks for are the first tests: a valid citation, an invented
citation, a source that does not exist, a successful repair, a failed repair, a refusal.
"""

import json
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

import pytest

from rag_docs.answering.service import (
    FAILED_TEXT,
    NO_SOURCES_TEXT,
    REFUSED_TEXT,
    Answer,
    Outcome,
    answer_question,
)
from rag_docs.chat import ChatError, ChatReply, Usage
from rag_docs.search.retriever import MethodResult, Retrieved
from rag_docs.storage.search import SearchHit

if TYPE_CHECKING:
    from tests.conftest import FakeChatModel

QUESTION = "What is the hotel limit per night in Vienna?"
ACCOMMODATION = (
    "Hotel costs are reimbursed up to 120 EUR per night in Slovakia and up to 160 EUR per "
    "night abroad. In capital cities abroad, the limit is 200 EUR per night."
)
TRANSPORT = "Taxi rides are reimbursed when public transport is not available."
QUOTE = "In capital cities abroad, the limit is 200 EUR per night."
MIN_SIMILARITY = 0.45


def found(text: str, chunk_id: int, *, similarity: float | None) -> Retrieved:
    hit = SearchHit(
        chunk_id, 1, "expense-policy.md", chunk_id, text, ("Expense Policy",), None, 0.0
    )
    vector = None if similarity is None else MethodResult(chunk_id, similarity)
    return Retrieved(hit=hit, score=0.03, vector=vector, text=None)


RESULTS = [
    found(ACCOMMODATION, 1, similarity=0.62),
    found(TRANSPORT, 2, similarity=0.41),
]


def reply(answer: str = "200 EUR per night.", *citations: tuple[str, str]) -> str:
    return json.dumps(
        {
            "answerable": True,
            "citations": [{"source": source, "quote": quote} for source, quote in citations],
            "answer": answer,
        }
    )


REFUSAL = json.dumps({"answerable": False, "citations": [], "answer": "The documents do not say."})


class Clock:
    """A clock that moves 0.25 s every time it is read: elapsed_ms is predictable."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        self.now += 0.25
        return self.now


@pytest.fixture
def searches() -> list[str]:
    return []


def ask(
    chat_model: FakeChatModel,
    *,
    results: Sequence[Retrieved] = RESULTS,
    searches: list[str] | None = None,
    question: str = QUESTION,
) -> Answer:
    def search(text: str) -> Sequence[Retrieved]:
        if searches is not None:
            searches.append(text)
        return results

    return answer_question(
        question,
        search=search,
        chat_model=chat_model,
        min_similarity=MIN_SIMILARITY,
        clock=Clock(),
    )


def repair_request(chat_model: FakeChatModel) -> str:
    """The last message of the second call: the problems the model was asked to fix."""
    second = chat_model.calls[1]
    assert [message.role for message in second] == ["system", "user", "assistant", "user"]
    assert second[:2] == chat_model.calls[0]  # the same rules, sources and question
    return second[3].content


# The six cases of the spec.


def test_valid_citation(chat_model: FakeChatModel) -> None:
    chat_model.replies = [reply("200 EUR per night.", ("S1", QUOTE))]

    answer = ask(chat_model)

    assert (answer.outcome, answer.text, answer.answerable) == (
        Outcome.ANSWERED,
        "200 EUR per night.",
        True,
    )
    (citation,) = answer.citations
    assert (citation.source.id, citation.quote, citation.verified) == ("S1", QUOTE, True)
    assert citation.source.hit.text == ACCOMMODATION
    assert answer.warnings == ()
    assert (answer.llm_calls, answer.usage) == (1, Usage(100, 20))
    assert [source.id for source in answer.sources] == ["S1", "S2"]


def test_invented_citation(chat_model: FakeChatModel) -> None:
    invented = "Vienna hotels are reimbursed up to 200 EUR per night."
    chat_model.replies = [
        reply("200 EUR.", ("S1", invented)),
        reply("200 EUR.", ("S1", invented)),  # the repair does not help
    ]

    answer = ask(chat_model)

    assert "citation 1: the quote is not in S1 word for word" in repair_request(chat_model)
    assert answer.outcome is Outcome.UNVERIFIED
    assert answer.answerable
    assert [(c.quote, c.verified) for c in answer.citations] == [(invented, False)]
    assert answer.warnings[0] == "no citation of the answer could be verified against the sources"
    assert answer.warnings[1].startswith("citation 1: the quote is not in S1 word for word")


def test_citation_of_a_source_that_does_not_exist(chat_model: FakeChatModel) -> None:
    chat_model.replies = [
        reply("200 EUR.", ("S1", QUOTE), ("S9", "Hotels in Vienna cost 200 EUR.")),
        reply("200 EUR.", ("S1", QUOTE)),
    ]

    answer = ask(chat_model)

    assert "citation 2: there is no source 'S9'; the sources are S1 to S2" in repair_request(
        chat_model
    )
    assert answer.outcome is Outcome.ANSWERED
    assert [c.source.id for c in answer.citations] == ["S1"]
    assert answer.warnings == ()


def test_successful_repair(chat_model: FakeChatModel) -> None:
    broken = '{"answerable": true, "citations": [], "answer": "200 EUR",}'
    chat_model.replies = [broken, reply("200 EUR per night.", ("S1", QUOTE))]

    answer = ask(chat_model)

    request = repair_request(chat_model)
    assert chat_model.calls[1][2].content == broken  # the model sees its own reply
    assert "- the reply is not valid JSON: Illegal trailing comma" in request
    assert "Reply again with the whole JSON object" in request
    assert (answer.outcome, answer.text, answer.warnings) == (
        Outcome.ANSWERED,
        "200 EUR per night.",
        (),
    )
    assert (answer.llm_calls, answer.usage) == (2, Usage(200, 40))


def test_failed_repair(chat_model: FakeChatModel) -> None:
    chat_model.replies = ["The limit is 200 EUR.", "Sorry, the limit is 200 EUR."]

    answer = ask(chat_model)

    assert answer.outcome is Outcome.FAILED
    assert not answer.answerable
    assert answer.text == FAILED_TEXT
    assert answer.citations == ()
    assert answer.warnings == (
        "the model's reply could not be read: the reply contains no JSON object",
    )
    assert answer.llm_calls == 2


def test_refusal_without_the_model_when_nothing_is_similar(chat_model: FakeChatModel) -> None:
    results = [found(TRANSPORT, 2, similarity=0.30), found(ACCOMMODATION, 1, similarity=0.26)]

    answer = ask(chat_model, results=results)

    assert chat_model.calls == []
    assert (answer.outcome, answer.text, answer.answerable) == (
        Outcome.NO_SOURCES,
        NO_SOURCES_TEXT,
        False,
    )
    assert answer.best_similarity == 0.30
    assert (answer.llm_calls, answer.usage, answer.citations) == (0, Usage(0, 0), ())
    assert [source.id for source in answer.sources] == ["S1", "S2"]  # shown for debugging


# More refusals.


def test_refusal_by_the_model(chat_model: FakeChatModel) -> None:
    chat_model.replies = [REFUSAL]

    answer = ask(chat_model)

    assert (answer.outcome, answer.text, answer.citations) == (
        Outcome.REFUSED,
        "The documents do not say.",
        (),
    )
    assert (answer.llm_calls, answer.warnings) == (1, ())


def test_refusal_by_the_model_without_text_gets_a_standard_one(
    chat_model: FakeChatModel,
) -> None:
    chat_model.replies = ['{"answerable": false, "answer": null}']

    assert ask(chat_model).text == REFUSED_TEXT


def test_nothing_found_is_a_refusal_without_the_model(chat_model: FakeChatModel) -> None:
    answer = ask(chat_model, results=[])

    assert (answer.outcome, answer.best_similarity, answer.sources) == (
        Outcome.NO_SOURCES,
        None,
        (),
    )
    assert chat_model.calls == []


def test_chunks_found_only_by_words_are_not_enough(chat_model: FakeChatModel) -> None:
    # Full-text matches without any similarity: the threshold cannot be checked, so no.
    answer = ask(chat_model, results=[found(ACCOMMODATION, 1, similarity=None)])

    assert (answer.outcome, answer.best_similarity) == (Outcome.NO_SOURCES, None)
    assert chat_model.calls == []


def test_the_threshold_itself_is_enough(chat_model: FakeChatModel) -> None:
    chat_model.replies = [reply("200 EUR.", ("S1", QUOTE))]
    results = [found(ACCOMMODATION, 1, similarity=MIN_SIMILARITY)]

    assert ask(chat_model, results=results).outcome is Outcome.ANSWERED


def test_best_similarity_is_the_highest_of_all_results(chat_model: FakeChatModel) -> None:
    # The fused order is not the order of similarity: the best chunk may not be the first.
    chat_model.replies = [reply("200 EUR.", ("S2", QUOTE))]
    results = [
        found(TRANSPORT, 2, similarity=0.40),
        found(ACCOMMODATION, 1, similarity=0.58),
        found("Meals.", 3, similarity=None),
    ]

    answer = ask(chat_model, results=results)

    assert answer.best_similarity == 0.58
    assert answer.outcome is Outcome.ANSWERED


# Choosing between the first reply and the repaired one.


def test_the_repaired_reply_is_used_when_it_is_better(chat_model: FakeChatModel) -> None:
    chat_model.replies = [
        reply("About 200.", ("S1", "Vienna is 200 EUR."), ("S1", QUOTE)),
        reply("200 EUR per night.", ("S1", QUOTE), ("S2", TRANSPORT)),
    ]

    answer = ask(chat_model)

    assert answer.text == "200 EUR per night."
    assert [c.verified for c in answer.citations] == [True, True]
    assert answer.warnings == ()


def test_the_first_reply_is_kept_when_the_repair_is_worse(chat_model: FakeChatModel) -> None:
    chat_model.replies = [
        reply("200 EUR per night.", ("S1", QUOTE), ("S1", "Vienna is 200 EUR.")),
        "I am sorry, I cannot fix it.",
    ]

    answer = ask(chat_model)

    assert (answer.outcome, answer.text) == (Outcome.ANSWERED, "200 EUR per night.")
    assert [c.verified for c in answer.citations] == [True, False]
    # The problem of the kept reply is a warning: one of its citations is not verified.
    assert answer.warnings == (
        "citation 2: the quote is not in S1 word for word; "
        "copy the words exactly as they stand in the source",
    )
    assert answer.llm_calls == 2


def test_on_a_tie_the_repaired_reply_wins(chat_model: FakeChatModel) -> None:
    # Both: one verified citation, one problem. The model saw the problems the second time.
    chat_model.replies = [
        reply("First.", ("S1", QUOTE), ("S1", "Vienna is 200 EUR.")),
        reply("Second.", ("S1", QUOTE), ("S2", "Taxis are always paid.")),
    ]

    assert ask(chat_model).text == "Second."


def test_with_equal_evidence_fewer_problems_win(chat_model: FakeChatModel) -> None:
    chat_model.replies = [
        reply("First.", ("S1", QUOTE), ("S1", "Vienna is 200 EUR.")),
        reply("Second.", ("S1", QUOTE), ("S1", "Vienna is 200 EUR."), ("S2", "Taxis: always.")),
    ]

    assert ask(chat_model).text == "First."


def test_more_verified_citations_win_over_fewer_problems(chat_model: FakeChatModel) -> None:
    # Unverified citations are shown with verified false; verified ones are the evidence.
    chat_model.replies = [
        reply("First.", ("S1", QUOTE), ("S2", TRANSPORT), ("S1", "Vienna is 200 EUR.")),
        reply("Second.", ("S1", QUOTE)),
    ]

    answer = ask(chat_model)

    assert answer.text == "First."
    assert [c.verified for c in answer.citations] == [True, True, False]


def test_a_refusal_after_a_reply_without_verified_citations_wins(
    chat_model: FakeChatModel,
) -> None:
    chat_model.replies = [reply("About 200.", ("S1", "Vienna is 200 EUR.")), REFUSAL]

    answer = ask(chat_model)

    assert answer.outcome is Outcome.REFUSED


def test_a_partly_verified_answer_after_the_repair_has_warnings(
    chat_model: FakeChatModel,
) -> None:
    half = reply("200 EUR.", ("S1", QUOTE), ("S2", "Taxis are always paid."))
    chat_model.replies = [half, half]

    answer = ask(chat_model)

    assert answer.outcome is Outcome.ANSWERED
    assert [c.verified for c in answer.citations] == [True, False]
    assert answer.warnings == (
        "citation 2: the quote is not in S2 word for word; "
        "copy the words exactly as they stand in the source",
    )


# Numbers of the answer that no verified quote states.

NIGHTS_ABROAD = "up to 160 EUR per night abroad"
UNCONFIRMED_500 = (
    "the answer has numbers that no verified quote states: 500; "
    "correct them, or quote the words that state them"
)


def test_a_wrong_number_is_sent_back_and_fixed(chat_model: FakeChatModel) -> None:
    chat_model.replies = [reply("500 EUR.", ("S1", QUOTE)), reply("200 EUR.", ("S1", QUOTE))]

    answer = ask(chat_model)

    assert f"- {UNCONFIRMED_500}" in repair_request(chat_model)
    assert (answer.outcome, answer.text, answer.warnings) == (Outcome.ANSWERED, "200 EUR.", ())


def test_a_wrong_number_that_stays_is_a_warning(chat_model: FakeChatModel) -> None:
    wrong = reply("500 EUR.", ("S1", QUOTE))
    chat_model.replies = [wrong, wrong]

    answer = ask(chat_model)

    assert (answer.outcome, answer.warnings) == (Outcome.ANSWERED, (UNCONFIRMED_500,))


def test_a_number_of_the_question_needs_no_quote(chat_model: FakeChatModel) -> None:
    chat_model.replies = [reply("No, 500 EUR is above the limit of 200 EUR.", ("S1", QUOTE))]

    answer = ask(chat_model, question="Is a hotel for 500 EUR in Vienna reimbursed?")

    assert (answer.llm_calls, answer.warnings) == (1, ())


def test_an_unverified_quote_does_not_confirm_a_number(chat_model: FakeChatModel) -> None:
    half = reply("200 or 500 EUR.", ("S1", QUOTE), ("S1", "In Vienna, the limit is 500 EUR."))
    chat_model.replies = [half, half]

    assert UNCONFIRMED_500 in ask(chat_model).warnings


def test_a_right_number_wins_over_more_citations(chat_model: FakeChatModel) -> None:
    chat_model.replies = [
        reply("500 EUR.", ("S1", QUOTE), ("S1", NIGHTS_ABROAD)),
        reply("200 EUR.", ("S1", QUOTE)),
    ]

    assert ask(chat_model).text == "200 EUR."


def test_a_verified_citation_wins_over_an_answer_without_numbers(
    chat_model: FakeChatModel,
) -> None:
    chat_model.replies = [
        reply("500 EUR.", ("S1", QUOTE)),
        reply("It is limited.", ("S1", "Vienna is limited.")),
    ]

    answer = ask(chat_model)

    assert (answer.text, answer.warnings) == ("500 EUR.", (UNCONFIRMED_500,))


def test_without_a_verified_citation_numbers_are_not_reported(chat_model: FakeChatModel) -> None:
    invented = reply("500 EUR.", ("S1", "Vienna is 500 EUR."))
    chat_model.replies = [invented, invented]

    answer = ask(chat_model)

    assert answer.outcome is Outcome.UNVERIFIED
    assert not any("numbers" in warning for warning in answer.warnings)


# Problems that only the answer step sees.


def test_an_answer_without_citations_is_sent_back(chat_model: FakeChatModel) -> None:
    chat_model.replies = [reply("200 EUR."), reply("200 EUR.", ("S1", QUOTE))]

    answer = ask(chat_model)

    assert "- the answer has no citations: support every fact with a quote" in repair_request(
        chat_model
    )
    assert answer.outcome is Outcome.ANSWERED


def test_an_empty_answer_is_sent_back(chat_model: FakeChatModel) -> None:
    chat_model.replies = [reply(" ", ("S1", QUOTE)), reply("200 EUR.", ("S1", QUOTE))]

    answer = ask(chat_model)

    assert '- "answer" is empty: write the answer to the question' in repair_request(chat_model)
    assert answer.text == "200 EUR."


def test_a_truncated_reply_is_asked_to_be_shorter(chat_model: FakeChatModel) -> None:
    cut = ChatReply('{"answerable": true, "citations": [', Usage(100, 1024), truncated=True)
    chat_model.replies = [cut, reply("200 EUR.", ("S1", QUOTE))]

    answer = ask(chat_model)

    request = repair_request(chat_model)
    assert "- the reply is not valid JSON" in request
    assert "- the reply was cut off at the token limit" in request
    assert (answer.outcome, answer.usage) == (Outcome.ANSWERED, Usage(200, 1044))


def test_a_refusal_is_not_sent_back(chat_model: FakeChatModel) -> None:
    chat_model.replies = [REFUSAL]

    ask(chat_model)

    assert len(chat_model.calls) == 1


# Providers, usage, time.


def test_a_failed_first_request_propagates(chat_model: FakeChatModel) -> None:
    chat_model.replies = [ChatError("the chat request failed: 503")]

    with pytest.raises(ChatError):
        ask(chat_model)


def test_a_failed_repair_request_keeps_the_first_reply(chat_model: FakeChatModel) -> None:
    chat_model.replies = [
        reply("200 EUR.", ("S1", QUOTE), ("S1", "Vienna is 200 EUR.")),
        ChatError("the chat request failed: 503"),
    ]

    answer = ask(chat_model)

    assert answer.outcome is Outcome.ANSWERED
    assert answer.warnings[0] == (
        "the model could not be asked to fix its reply: the provider failed"
    )
    # One call failed: only the first reply is counted.
    assert (answer.llm_calls, answer.usage) == (1, Usage(100, 20))


def test_unknown_usage_of_one_call_makes_the_total_unknown(chat_model: FakeChatModel) -> None:
    chat_model.replies = [
        ChatReply("not JSON", None, truncated=False),
        reply("200 EUR.", ("S1", QUOTE)),
    ]

    assert ask(chat_model).usage is None


def test_elapsed_time_covers_the_search_and_the_model(chat_model: FakeChatModel) -> None:
    # The fake clock moves 0.25 s per reading: read at the start and at the end.
    chat_model.replies = [reply("200 EUR.", ("S1", QUOTE))]

    assert ask(chat_model).elapsed_ms == 250


def test_the_question_goes_to_search_and_into_the_prompt(
    chat_model: FakeChatModel, searches: list[str]
) -> None:
    chat_model.replies = [reply("200 EUR.", ("S1", QUOTE))]

    ask(chat_model, searches=searches, question="Hotel in Vienna?")

    assert searches == ["Hotel in Vienna?"]
    assert chat_model.calls[0][1].content.endswith("<question>\nHotel in Vienna?\n</question>")


@pytest.mark.parametrize("question", ["", "  \n"])
def test_an_empty_question_is_rejected_before_the_search(
    chat_model: FakeChatModel, searches: list[str], question: str
) -> None:
    with pytest.raises(ValueError, match="the question is empty"):
        ask(chat_model, searches=searches, question=question)

    assert searches == []


@pytest.fixture(autouse=True)
def no_unused_replies(chat_model: FakeChatModel) -> Iterator[None]:
    """Every scripted reply must be used: a test that expects a repair gets one."""
    yield
    assert chat_model.replies == [], "scripted replies were left unused"
