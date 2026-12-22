"""Request fields that several endpoints share, with their validation."""

from typing import Annotated

from pydantic import AfterValidator, Field

MAX_QUESTION_LENGTH = 2000


def _visible_text(question: str) -> str:
    # PostgreSQL cannot store or compare text with NUL: reject it here with a 422, not
    # later with a database error. Blank questions are a 422 too, not an empty result.
    if "\x00" in question:
        msg = "the question contains a NUL character"
        raise ValueError(msg)
    question = question.strip()
    if not question:
        msg = "the question is empty"
        raise ValueError(msg)
    return question


Question = Annotated[str, Field(max_length=MAX_QUESTION_LENGTH), AfterValidator(_visible_text)]
"""A question from the user: stripped, not blank, without NUL, of a limited length."""
