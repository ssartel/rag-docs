"""Answer a question from the documents: search, ask the model, check its citations.

    question
       │
       ▼ search                                   search/retriever.py, hybrid mode
       │  nothing found, or no chunk similar enough  →  NO_SOURCES, the model is not called
       ▼ number_sources, build_messages            prompt.py
       ▼ ChatModel.complete                        chat.py
       ▼ review: parse_answer, check_citations     parsing.py, citations.py
       │         and unconfirmed_numbers           numbers.py
       │  problems?  →  one more request: the model sees its reply and the problems
       ▼ the better of the two replies
    Answer: outcome, text, citations with "verified", warnings, LLM calls, tokens, time

Outcomes:

- ANSWERED: an answer with at least one verified citation. Citations that failed are kept
  with verified False, and their problems become warnings. So does a number of the answer
  that is neither in a verified quote nor in the question.
- UNVERIFIED: the model answered, but none of its citations could be verified, not even
  after the attempt to fix them. The answer is returned with a warning: it may be right,
  but nothing in the sources confirms it.
- REFUSED: the model said the sources do not answer the question.
- NO_SOURCES: the search found nothing similar enough to the question, so the model was not
  asked. No call, no cost, and no chance to invent an answer.
- FAILED: the model's reply could not be read, not even after the attempt to fix it.

Errors of the providers are not outcomes: EmbeddingError and ChatError propagate, and the API
answers them with a 502. The one exception is a failed request to fix a reply: the first
reply is kept, with a warning.
"""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from rag_docs.answering.citations import CheckedCitation, CitationCheck, check_citations
from rag_docs.answering.numbers import unconfirmed_numbers
from rag_docs.answering.parsing import AnswerParseError, ParsedAnswer, parse_answer
from rag_docs.answering.prompt import Source, build_messages, number_sources
from rag_docs.chat import ChatError, ChatMessage, ChatModel, ChatReply, Usage
from rag_docs.search.retriever import Retrieved

logger = logging.getLogger(__name__)

type Search = Callable[[str], Sequence[Retrieved]]
"""The question in, the found chunks out, best first: retrieve() with its settings bound."""

NO_SOURCES_TEXT = "No relevant information was found in the documents."
REFUSED_TEXT = "The documents do not contain the answer to this question."
FAILED_TEXT = "No answer could be produced from the documents."

_REPAIR_REQUEST = """\
Your reply has these problems:
{problems}

Reply again with the whole JSON object in the same form, with the problems fixed. Copy every \
quote word for word from the source it cites. If the sources do not answer the question, set \
"answerable" to false.\
"""

_NOTHING_CHECKED = CitationCheck((), ())


class Outcome(StrEnum):
    ANSWERED = "answered"
    UNVERIFIED = "unverified"
    REFUSED = "refused"
    NO_SOURCES = "no_sources"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Answer:
    """What the API and the evaluation get for a question.

    sources are all chunks the model was given, citations only those it cited. best_similarity
    is the highest cosine similarity of a found chunk to the question, None if no chunk was
    found by vector search: the refusal threshold is compared with it. usage is the total of
    all LLM calls, None if a provider did not report the tokens of one of them.
    """

    outcome: Outcome
    text: str
    citations: tuple[CheckedCitation, ...]
    sources: tuple[Source, ...]
    warnings: tuple[str, ...]
    best_similarity: float | None
    llm_calls: int
    usage: Usage | None
    elapsed_ms: int

    @property
    def answerable(self) -> bool:
        return self.outcome in {Outcome.ANSWERED, Outcome.UNVERIFIED}

    @property
    def verified(self) -> tuple[CheckedCitation, ...]:
        return tuple(citation for citation in self.citations if citation.verified)


@dataclass(frozen=True, slots=True)
class _Review:
    """One reply of the model, read and checked."""

    reply: ChatReply
    parsed: ParsedAnswer | None  # None: the reply could not be read
    check: CitationCheck  # empty for a reply that could not be read and for a refusal
    numbers: tuple[str, ...]  # of the answer, not confirmed; empty without a verified citation
    problems: tuple[str, ...]  # for the model, in English

    @property
    def rank(self) -> tuple[bool, bool, int, int, int]:
        """Which of two replies is better: readable first, then with a verified citation, then
        with fewer unconfirmed numbers, then more verified citations, then fewer problems.

        The numbers come before the count of citations: a second quote does not make up for a
        wrong limit.
        """
        verified = len(self.check.verified)
        return (
            self.parsed is not None,
            verified > 0,
            -len(self.numbers),
            verified,
            -len(self.problems),
        )


def answer_question(
    question: str,
    *,
    search: Search,
    chat_model: ChatModel,
    min_similarity: float,
    clock: Callable[[], float] = time.perf_counter,
) -> Answer:
    """Answer the question from what search finds; see the module docstring for the steps.

    clock is for the tests: it measures elapsed_ms. Raises ValueError for an empty question,
    EmbeddingError or ChatError if a provider fails.
    """
    if not question.strip():
        msg = "the question is empty"
        raise ValueError(msg)
    started = clock()
    found = search(question)
    sources = number_sources([result.hit for result in found])
    # A chunk that only the full-text search found has no similarity. But the results hold a
    # chunk with one whenever the vector search found anything: its first chunk, or a chunk
    # fused above it, and only a chunk that both searches found can rank above it.
    similarities = [result.vector.score for result in found if result.vector is not None]
    best_similarity = max(similarities, default=None)

    def finish(
        outcome: Outcome,
        text: str,
        *,
        citations: tuple[CheckedCitation, ...] = (),
        warnings: Sequence[str] = (),
        llm_calls: int,
        usage: Usage | None,
    ) -> Answer:
        answer = Answer(
            outcome=outcome,
            text=text,
            citations=citations,
            sources=sources,
            warnings=tuple(warnings),
            best_similarity=best_similarity,
            llm_calls=llm_calls,
            usage=usage,
            elapsed_ms=round((clock() - started) * 1000),
        )
        logger.info(
            "Answered with %s: %d LLM calls, %s tokens, %d ms",
            answer.outcome,
            answer.llm_calls,
            "unknown" if answer.usage is None else answer.usage.total_tokens,
            answer.elapsed_ms,
        )
        return answer

    if best_similarity is None or best_similarity < min_similarity:
        return finish(Outcome.NO_SOURCES, NO_SOURCES_TEXT, llm_calls=0, usage=Usage(0, 0))

    messages = build_messages(question, sources)
    first = _review(chat_model.complete(messages), question, sources)
    reviews = [first]
    warnings: list[str] = []
    if first.problems:
        repair = [
            *messages,
            ChatMessage("assistant", first.reply.text),
            ChatMessage("user", _repair_request(first.problems)),
        ]
        try:
            reviews.append(_review(chat_model.complete(repair), question, sources))
        except ChatError as error:
            logger.warning("The request to fix a reply failed: %s", error)
            warnings.append("the model could not be asked to fix its reply: the provider failed")
    # The second reply wins ties: the model had the problems in front of it.
    best = max(reversed(reviews), key=lambda review: review.rank)
    llm_calls = len(reviews)
    usage = _total([review.reply.usage for review in reviews])

    if best.parsed is None:
        return finish(
            Outcome.FAILED,
            FAILED_TEXT,
            warnings=[*warnings, f"the model's reply could not be read: {best.problems[0]}"],
            llm_calls=llm_calls,
            usage=usage,
        )
    if not best.parsed.answerable:
        return finish(
            Outcome.REFUSED,
            best.parsed.answer.strip() or REFUSED_TEXT,
            warnings=warnings,
            llm_calls=llm_calls,
            usage=usage,
        )
    outcome = Outcome.ANSWERED if best.check.verified else Outcome.UNVERIFIED
    if outcome is Outcome.UNVERIFIED:
        warnings.append("no citation of the answer could be verified against the sources")
    return finish(
        outcome,
        best.parsed.answer.strip(),
        citations=best.check.citations,
        warnings=[*warnings, *best.problems],
        llm_calls=llm_calls,
        usage=usage,
    )


def _review(reply: ChatReply, question: str, sources: Sequence[Source]) -> _Review:
    """Read a reply and check its citations and numbers: what the model should fix, if anything."""
    cut = (
        ("the reply was cut off at the token limit: make the answer and the quotes shorter",)
        if reply.truncated
        else ()
    )
    try:
        parsed = parse_answer(reply.text)
    except AnswerParseError as error:
        return _Review(reply, None, _NOTHING_CHECKED, (), (str(error), *cut))
    if not parsed.answerable:
        # A refusal needs no citations, and is not questioned: the code cannot know better.
        return _Review(reply, parsed, _NOTHING_CHECKED, (), ())
    check = check_citations(parsed.citations, sources)
    problems = list(check.problems)
    if not parsed.citations:
        problems.append("the answer has no citations: support every fact with a quote")
    if not parsed.answer.strip():
        problems.append('"answer" is empty: write the answer to the question')
    # Without a verified quote there is nothing to compare with, and that is already reported.
    numbers: tuple[str, ...] = ()
    if check.verified:
        quotes = [citation.quote for citation in check.verified]
        numbers = unconfirmed_numbers(parsed.answer, [question, *quotes])
    if numbers:
        problems.append(
            f"the answer has numbers that no verified quote states: {', '.join(numbers)}; "
            "correct them, or quote the words that state them"
        )
    return _Review(reply, parsed, check, numbers, (*problems, *cut))


def _repair_request(problems: Sequence[str]) -> str:
    return _REPAIR_REQUEST.format(problems="\n".join(f"- {problem}" for problem in problems))


def _total(usages: Sequence[Usage | None]) -> Usage | None:
    """The sum of the calls, or None if one of them is unknown: a partial sum would be wrong."""
    if any(usage is None for usage in usages):
        return None
    return Usage(
        sum(usage.prompt_tokens for usage in usages if usage is not None),
        sum(usage.completion_tokens for usage in usages if usage is not None),
    )
