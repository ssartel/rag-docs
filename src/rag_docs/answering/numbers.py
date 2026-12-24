"""Find the numbers of an answer that nothing confirms.

A verified quote proves that the words are in the document, not that the answer repeats them
correctly: "The limit is 500 EUR" with a real quote about 200 EUR passes the citation check.
Numbers (limits, deadlines, amounts) are where such a mistake costs most, and code can
compare them. So every number written in digits in the answer must occur in the evidence:
the verified quotes, or the question, which the answer may repeat ("an expense of 500 EUR
must be approved by the team lead").

Numbers are compared by value, not by spelling:

- 1,000 = 1.000 = 1 000 = 1000, and 200.00 = 200;
- 3.5 = 3,5;
- 9:30 = 09:30 = 9.30, and 22:00 = 22;
- 4 in the answer is confirmed by "four" in the evidence (English words, up to 99).

Not checked: numbers written as words in the answer, because "two" is too often not a fact
("there are two cases"), and digits that belong to a name ("S1", "MP3"). A number the model
computed or converted (60 minutes for "1 hour") is reported: it may be right, but no quote
states it. And only the number is compared, not what it counts: "200 days" is confirmed by
"200 EUR".
"""

import re
from collections.abc import Iterable

from rag_docs.answering.citations import normalize

# A number that does not start inside a word ("S1") or inside another number ("v2.1"). Groups
# of three after spaces are one number ("1 000"); a separator counts only between digits, so
# the full stop of a sentence stays out.
_NUMBER = re.compile(
    r"(?<!\w)(?<!\d[.,:])(?:\d{1,3}(?: \d{3})+(?!\d)(?:[.,]\d+)?|\d+(?:[.,:]\d+)*)"
)
_THOUSANDS = re.compile(
    r"([1-9]\d{0,2}(?:,\d{3})+)(?:\.(\d+))?|([1-9]\d{0,2}(?:\.\d{3})+)(?:,(\d+))?"
)
_DECIMAL = re.compile(r"(\d+)(?:[.,](\d+))?")
_TIME = re.compile(r"([01]?\d|2[0-4])[:.]([0-5]\d)")
_LIST_MARKER = re.compile(r"^[ \t]*(\d+)[.)][ \t]+", re.MULTILINE)

_UNITS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_WORDS = {word: value for value, word in enumerate(_UNITS)} | {
    word: value * 10 for value, word in enumerate(_TENS, start=2)
}
_NUMBER_WORD = re.compile(
    rf"\b(?:({'|'.join(_TENS)})[- ]({'|'.join(_UNITS[1:10])})|({'|'.join([*_UNITS, *_TENS])}))\b"
)


def unconfirmed_numbers(answer: str, evidence: Iterable[str]) -> tuple[str, ...]:
    """The numbers of the answer that are in none of the evidence texts, each once, in order."""
    confirmed: set[str] = set()
    for text in evidence:
        text = normalize(text)
        for number in _NUMBER.findall(text):
            confirmed |= _values(number)
        confirmed |= _word_values(text)
    numbers = _NUMBER.findall(normalize(_without_list_markers(answer)))
    return tuple(dict.fromkeys(n for n in numbers if confirmed.isdisjoint(_values(n))))


def _values(number: str) -> set[str]:
    """Every value the spelling can stand for: "9.30" is 9.3 and half past nine."""
    number = number.replace(" ", "")
    values = set()
    if match := _TIME.fullmatch(number):
        hour, minutes = match.groups()
        values.add(f"{int(hour)}:{minutes}")
        if minutes == "00":
            values.add(str(int(hour)))
    if match := _THOUSANDS.fullmatch(number):
        whole = re.sub(r"[.,]", "", match[1] or match[3])
        values.add(_decimal(whole, match[2] or match[4]))
    elif match := _DECIMAL.fullmatch(number):
        values.add(_decimal(match[1], match[2]))
    # Anything else (a version, a date like 31.12.2026) is compared as it is written.
    return values or {number}


def _decimal(whole: str, fraction: str | None) -> str:
    fraction = (fraction or "").rstrip("0")
    return f"{int(whole)}.{fraction}" if fraction else str(int(whole))


def _word_values(text: str) -> set[str]:
    return {
        str(_WORDS[tens] + _WORDS[unit] if tens else _WORDS[single])
        for tens, unit, single in _NUMBER_WORD.findall(text)
    }


def _without_list_markers(answer: str) -> str:
    """The answer without the "1.", "2.", ... of a numbered list.

    Only a list that counts from 1 is one: "31. marca" at the start of a line is a date.
    """
    markers = [int(marker) for marker in _LIST_MARKER.findall(answer)]
    if len(markers) < 2 or markers != list(range(1, len(markers) + 1)):
        return answer
    return _LIST_MARKER.sub("", answer)
