"""Check the model's citations against the sources it was given: the step that makes a
citation worth trusting.

A citation names a source (S1, S2, ...) and quotes it. The model can get both wrong: cite a
source that does not exist, paraphrase instead of quoting, merge two sentences, leave words
out, or invent the quote altogether. So every citation is checked by code:

1. A citation of a source that was not given ("S7" with five sources) is dropped.
2. The quote must occur in the text of the cited source. Both are compared after the same
   normalization: Unicode compatibility forms (NFKC), typographic quotes and dashes as plain
   ones, letter case ignored, every run of whitespace as one space. And the quote's ends lose
   spaces, quote marks, "..." and sentence punctuation: "...the limit is 200 EUR per night."
   is a fine quote of "In capital cities abroad, the limit is 200 EUR per night." Inside the
   quote nothing is forgiven: a changed, added or missing word fails. And the quote must
   start and end at word boundaries of the text: "the limit is 20" is not in "the limit is
   200", even though the letters are.
3. A quote of fewer than MIN_QUOTE_WORDS words fails too: "200 EUR" occurs in many places
   and proves nothing about which rule it comes from.

Every kept citation gets verified True or False. Every failure is described in a problem
for the model, in English: the answer step sends the problems back in its one attempt to fix
the reply (item 5), so they say what is wrong and, where the code can tell, how to fix it.
"""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from rag_docs.answering.parsing import Citation
from rag_docs.answering.prompt import Source

MIN_QUOTE_WORDS = 3

# Characters that look different but mean the same in a quote. NFKC already turns "…" into
# "...", a non-breaking space into a space and ligatures like "ﬁ" into "fi".
_TYPOGRAPHY = str.maketrans(
    {
        "\N{LEFT SINGLE QUOTATION MARK}": "'",
        "\N{RIGHT SINGLE QUOTATION MARK}": "'",
        "\N{SINGLE LOW-9 QUOTATION MARK}": "'",
        "\N{LEFT DOUBLE QUOTATION MARK}": '"',
        "\N{RIGHT DOUBLE QUOTATION MARK}": '"',
        "\N{DOUBLE LOW-9 QUOTATION MARK}": '"',
        "\N{LEFT-POINTING DOUBLE ANGLE QUOTATION MARK}": '"',
        "\N{RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK}": '"',
        "\N{HYPHEN}": "-",
        "\N{NON-BREAKING HYPHEN}": "-",
        "\N{EN DASH}": "-",
        "\N{EM DASH}": "-",
        "\N{MINUS SIGN}": "-",
    }
)

# What the ends of a quote lose after normalization: quote marks, "...", punctuation.
_QUOTE_EDGES = " \"'.,;:!?"


@dataclass(frozen=True, slots=True)
class CheckedCitation:
    """A citation of a source that was given, and whether its quote is really in it.

    quote is the model's text without surrounding whitespace, not the source's: for a
    verified quote the two differ at most in spacing, letter case and typography.
    """

    source: Source
    quote: str
    verified: bool


@dataclass(frozen=True, slots=True)
class CitationCheck:
    """The citations of existing sources, in the model's order, and what is wrong with them."""

    citations: tuple[CheckedCitation, ...]
    problems: tuple[str, ...]

    @property
    def verified(self) -> tuple[CheckedCitation, ...]:
        return tuple(citation for citation in self.citations if citation.verified)


def check_citations(citations: Sequence[Citation], sources: Sequence[Source]) -> CitationCheck:
    """Check every citation against the given sources.

    The problems number the citations from 1, in the order of the model's reply, so the
    model can find them in its own text. A citation repeated with the same source and the
    same normalized quote is kept once, without a problem.
    """
    by_id = {source.id: source for source in sources}
    texts = {source.id: normalize(source.hit.text) for source in sources}
    checked: list[CheckedCitation] = []
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    for number, citation in enumerate(citations, start=1):
        source = by_id.get(citation.source)
        if source is None:
            problems.append(
                f"citation {number}: there is no source {citation.source!r}; "
                f"the sources are {_id_range(sources)}"
            )
            continue
        quote = quote_core(citation.quote)
        if (source.id, quote) in seen:
            continue
        seen.add((source.id, quote))
        problem = _quote_problem(quote, source.id, texts)
        if problem is not None:
            problems.append(f"citation {number}: {problem}")
        checked.append(CheckedCitation(source, citation.quote.strip(), problem is None))
    return CitationCheck(tuple(checked), tuple(problems))


def normalize(text: str) -> str:
    """Text as the comparison sees it: NFKC, plain quotes and dashes, no case, single spaces."""
    text = unicodedata.normalize("NFKC", text).translate(_TYPOGRAPHY).casefold()
    return " ".join(text.split())


def quote_core(quote: str) -> str:
    """The normalized quote without quote marks, "..." and punctuation at its ends."""
    return normalize(quote).strip(_QUOTE_EDGES)


def _quote_problem(quote: str, source_id: str, texts: dict[str, str]) -> str | None:
    """What is wrong with a normalized quote of source_id, or None if it is verified."""
    if not quote:
        return "the quote is empty"
    words = len(quote.split())
    if words < MIN_QUOTE_WORDS:
        return (
            f"the quote has {words} word{'s' if words > 1 else ''}, too few to show where "
            f"the fact comes from; quote at least {MIN_QUOTE_WORDS} words of the sentence "
            "that states it"
        )
    if _contains(texts[source_id], quote):
        return None
    problem = f"the quote is not in {source_id} word for word"
    if "..." in quote:
        return f"{problem}: it leaves words out with '...'; quote one continuous passage"
    # The cited source is not among them: the quote is not in it, or we would not be here.
    elsewhere = [other for other, text in texts.items() if _contains(text, quote)]
    if elsewhere:
        return f"{problem}, it is in {', '.join(elsewhere)}: cite that source instead"
    return f"{problem}; copy the words exactly as they stand in the source"


def _contains(text: str, quote: str) -> bool:
    """Whether quote occurs in text with no letter or digit glued to either end of it.

    A plain substring test would find "the limit is 20" in "the limit is 200 EUR".
    """
    return re.search(rf"(?<!\w){re.escape(quote)}(?!\w)", text) is not None


def _id_range(sources: Sequence[Source]) -> str:
    if not sources:
        return "none"
    if len(sources) == 1:
        return sources[0].id
    return f"{sources[0].id} to {sources[-1].id}"
