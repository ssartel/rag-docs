"""Read the answer JSON out of the text the chat model replied with.

The prompt asks for one JSON object and nothing else, and JSON mode usually ensures it. But
not every model or server supports JSON mode, and models still wrap the object in a Markdown
code block, put a sentence before it or a note after it, or write their reasoning first. So
the object is searched for, not expected: every "{" of the text, from left to right, is tried
as the start of a JSON object, and whatever follows the end of that object is ignored. The
first object that has the shape of an answer wins.

So these all give the same answer:

    {"answerable": true, ...}
    the same object in a Markdown code block: ```json ... ```
    Here is the answer: {"answerable": true, ...} Hope this helps!
    <think>The user means {a city}...</think>{"answerable": true, ...}
    {"response": {"answerable": true, ...}}

An object of another shape ("{a city}" is not even JSON, {"response": ...} lacks the keys) is
skipped as long as a later one fits. Objects inside an object are candidates too, after it.

Broken JSON (a missing comma, a reply cut off at the token limit) is not repaired by
guessing: AnswerParseError says what is wrong, and the answer step sends that message to the
model in its one attempt to fix the reply. That is why the messages are in English
and speak to the model.
"""

import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
)

# A source id as a model may write it: "S1", "s1", "[S1]", " S1 ", "S01".
_SOURCE_ID = re.compile(r"\[?\s*[sS](\d+)\s*\]?")


class AnswerParseError(ValueError):
    """The reply holds no JSON object of the answer's shape. The message is for the model."""


@dataclass(frozen=True, slots=True)
class Citation:
    """A quote the model gives for a fact, and the id of the source it says it is from.

    Nothing about it is checked yet: the source may not exist and the quote may be invented.
    That is the job of citations.py.
    """

    source: str
    quote: str


@dataclass(frozen=True, slots=True)
class ParsedAnswer:
    answerable: bool
    answer: str
    citations: tuple[Citation, ...]


class _Citation(BaseModel):
    source: str
    quote: str

    @field_validator("source", mode="before")
    @classmethod
    def _source_id(cls, value: Any) -> Any:
        # "[S1]", "s1" and a bare 1 all mean S1. Anything else is kept as it is:
        # check_citations reports a source that does not exist.
        if isinstance(value, int) and not isinstance(value, bool):
            return f"S{value}"
        if isinstance(value, str) and (match := _SOURCE_ID.fullmatch(value)):
            return f"S{int(match[1])}"
        return value


class _Reply(BaseModel):
    """The shape the prompt asks for. Unknown keys are ignored."""

    model_config = ConfigDict(extra="ignore")

    answerable: bool
    citations: list[_Citation] = Field(default_factory=list)
    answer: str

    @field_validator("citations", "answer", mode="before")
    @classmethod
    def _null_is_empty(cls, value: Any, info: ValidationInfo) -> Any:
        # A refusal often comes as "citations": null or "answer": null.
        if value is None:
            return [] if info.field_name == "citations" else ""
        return value


def parse_answer(text: str) -> ParsedAnswer:
    """Return the first JSON object in text that has the shape of an answer.

    Raises AnswerParseError if there is none, about the attempt that read the most text: the
    reply's main object is the longest one, broken or not. A reply cut off at the token limit
    then gets "not valid JSON", not a complaint about the shape of a quote object inside it,
    which is the only object that could still be read.
    """
    problems: list[tuple[int, str]] = []  # (characters read, what is wrong)
    for attempt in _attempts(text):
        length = attempt.end - attempt.start
        if isinstance(attempt.result, json.JSONDecodeError):
            error = attempt.result
            problems.append(
                (
                    length,
                    f"the reply is not valid JSON: {error.msg}"
                    f": line {error.lineno}, column {error.colno}",
                )
            )
            continue
        try:
            reply = _Reply.model_validate(attempt.result)
        except ValidationError as error:
            problems.append(
                (length, f"the JSON object does not have the required shape: {_describe(error)}")
            )
            continue
        return ParsedAnswer(
            answerable=reply.answerable,
            answer=reply.answer,
            citations=tuple(Citation(item.source, item.quote) for item in reply.citations),
        )
    if not problems:
        msg = "the reply contains no JSON object"
        raise AnswerParseError(msg)
    # max keeps the first of equal lengths: the earlier attempt.
    _, msg = max(problems, key=lambda problem: problem[0])
    raise AnswerParseError(msg)


@dataclass(frozen=True, slots=True)
class _Attempt:
    """Reading JSON from one "{" of the text: the object, or why it failed and where."""

    start: int
    end: int  # where the object ended or the reading failed
    result: dict | json.JSONDecodeError


def _attempts(text: str) -> list[_Attempt]:
    """Try every "{" of the text as the start of a JSON object, from left to right.

    Line and column of an error count from the start of the whole text.
    """
    decoder = json.JSONDecoder()
    attempts = []
    position = text.find("{")
    while position != -1:
        try:
            # A value that starts with "{" is always an object.
            value, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError as error:
            attempts.append(_Attempt(position, error.pos, error))
        else:
            attempts.append(_Attempt(position, end, value))
        position = text.find("{", position + 1)
    return attempts


def _describe(error: ValidationError) -> str:
    """The first validation problem, as "citations.0.quote: Field required"."""
    first = error.errors(include_url=False)[0]
    location = ".".join(str(part) for part in first["loc"]) or "the object"
    return f"{location}: {first['msg']}"
