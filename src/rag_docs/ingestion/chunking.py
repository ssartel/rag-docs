"""Split the sections of a document into chunks of at most chunk_size characters.

Text is cut at the largest boundary that works: between paragraphs while they fit, between
sentences when a paragraph is too long, between words when a sentence is too long. A single
"word" longer than chunk_size (a long URL, an encoded key) is cut into pieces of chunk_size
characters: rejecting the whole document because of one such word would be worse.

Every chunk is an exact slice of its section's text, line breaks and blank lines included:
nothing is rewritten, so a quote taken from a chunk is a quote from the document. chunk_size
counts every character of the slice, the separators and the overlap too.

Overlap: a new chunk starts with the end of the previous chunk, at most chunk_overlap
characters of it, made of whole sentences. If the last sentence is longer than chunk_overlap,
there is no overlap: half a sentence at the start of a chunk only adds noise. The exception
is a sentence that is itself cut into words: then the overlap is whole words of it, because
the overlap is the only thing that keeps the two halves of that sentence together.

Chunks never cross a section boundary, and so the overlap never does either. Chunks are
numbered through the whole document, starting at 0.
"""

import re
from dataclasses import dataclass

from rag_docs.ingestion.models import Chunk, Document

_PARAGRAPH = re.compile(r"\S(?:.*?\S)?(?=\s*\n\s*\n|\s*\Z)", re.DOTALL)
"""A paragraph: from its first visible character to its last one before a blank line
(a line break, optional spaces, another line break) or the end of the text."""

_SENTENCE_BREAK = re.compile(
    r"[.!?]"  # the end of a sentence
    r"[\"')\]\N{RIGHT DOUBLE QUOTATION MARK}\N{RIGHT SINGLE QUOTATION MARK}]*"  # closing marks
    r"(\s+)(?=\S)"  # whitespace (group 1), then more text
)
"""The end of a sentence and the whitespace after it: optional closing quotes and brackets
after the punctuation, typographic ones included. "3.5" and "acme.example" have no whitespace
after the dot, so they do not match. The caller also skips a break followed by a lower-case
letter: "e.g. the", "approx. five"."""

_WORD = re.compile(r"\S+")


@dataclass(frozen=True, slots=True)
class _Piece:
    """The smallest unit chunks are built from: a sentence, or a part of a sentence that is
    longer than chunk_size (a word, or a slice of a very long word).

    start and end are offsets in the section text. unit_end is where the text that must stay
    in one chunk with the start of this piece ends: the end of the paragraph for the first
    piece of a paragraph that fits into one chunk, otherwise the end of the piece itself.
    """

    start: int
    end: int
    sentence: int  # number of the sentence the piece belongs to, counted through the section
    starts_sentence: bool
    unit_end: int


def chunk_document(document: Document, *, chunk_size: int, chunk_overlap: int) -> tuple[Chunk, ...]:
    """Split every section of the document into chunks, in reading order.

    chunk_size is the maximum length of a chunk in characters. chunk_overlap is the maximum
    number of characters repeated from the end of the previous chunk of the same section;
    the real overlap is whole sentences up to that length and can be 0. Both are keyword-only:
    two int arguments are too easy to swap.

    Raises ValueError unless 0 <= chunk_overlap < chunk_size.
    """
    if chunk_size < 1:
        msg = f"chunk_size must be at least 1, got {chunk_size}"
        raise ValueError(msg)
    if not 0 <= chunk_overlap < chunk_size:
        msg = f"chunk_overlap must be at least 0 and less than chunk_size, got {chunk_overlap}"
        raise ValueError(msg)

    spans = (
        (section, start, end)
        for section in document.sections
        for start, end in _chunk_spans(section.text, chunk_size, chunk_overlap)
    )
    return tuple(
        Chunk(
            number=number,
            text=section.text[start:end],
            heading_path=section.heading_path,
            page=section.page,
        )
        for number, (section, start, end) in enumerate(spans)
    )


def _chunk_spans(text: str, chunk_size: int, chunk_overlap: int) -> list[tuple[int, int]]:
    """Return the (start, end) offsets of the chunks of one section text.

    Pieces are added to the current chunk while the next unit still fits. When it does not,
    the chunk is closed, and the next one starts with the overlap taken from its end.
    """
    pieces = _pieces(text, chunk_size)
    if not pieces:
        return []
    spans = []
    first = 0  # index of the first piece of the current chunk
    for index in range(1, len(pieces)):
        if pieces[index].unit_end - pieces[first].start <= chunk_size:
            continue
        spans.append((pieces[first].start, pieces[index - 1].end))
        first = _overlap_start(pieces, first, index, chunk_size, chunk_overlap)
    spans.append((pieces[first].start, pieces[-1].end))
    return spans


def _overlap_start(
    pieces: list[_Piece], first: int, index: int, chunk_size: int, chunk_overlap: int
) -> int:
    """Return the index of the piece the next chunk starts with.

    The closed chunk is pieces[first:index], pieces[index] did not fit into it. The next chunk
    starts at the earliest piece of the closed chunk from which the overlap is at most
    chunk_overlap and the overlap plus the unit of pieces[index] fits into chunk_size.
    If there is no such piece, there is no overlap: the next chunk starts at pieces[index].
    """
    closed_end = pieces[index - 1].end
    following = pieces[index]
    for candidate in range(first + 1, index):
        piece = pieces[candidate]
        # Overlap starts at a sentence, or at a word of the sentence the chunk boundary cuts.
        allowed = piece.starts_sentence or (
            not following.starts_sentence and piece.sentence == following.sentence
        )
        if (
            allowed
            and closed_end - piece.start <= chunk_overlap
            and following.unit_end - piece.start <= chunk_size
        ):
            return candidate
    return index


def _pieces(text: str, chunk_size: int) -> list[_Piece]:
    """Cut the text into pieces: sentences, and words of the sentences that are too long."""
    pieces = []
    sentence = 0
    for paragraph in _PARAGRAPH.finditer(text):
        paragraph_fits = paragraph.end() - paragraph.start() <= chunk_size
        for sentence_start, sentence_end in _sentences(text, paragraph.start(), paragraph.end()):
            parts = _parts(text, sentence_start, sentence_end, chunk_size)
            for number, (start, end) in enumerate(parts):
                unit_end = paragraph.end() if paragraph_fits and start == paragraph.start() else end
                pieces.append(_Piece(start, end, sentence, number == 0, unit_end))
            sentence += 1
    return pieces


def _sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Return the (start, end) offsets of the sentences in text[start:end]."""
    sentences = []
    sentence_start = start
    for match in _SENTENCE_BREAK.finditer(text, start, end):
        if text[match.end()].islower():
            continue
        sentences.append((sentence_start, match.start(1)))
        sentence_start = match.end()
    sentences.append((sentence_start, end))
    return sentences


def _parts(text: str, start: int, end: int, chunk_size: int) -> list[tuple[int, int]]:
    """Return a sentence as one part if it fits into chunk_size, otherwise its words.

    A word longer than chunk_size is cut into slices of chunk_size characters.
    """
    if end - start <= chunk_size:
        return [(start, end)]
    parts = []
    for word in _WORD.finditer(text, start, end):
        parts.extend(
            (offset, min(offset + chunk_size, word.end()))
            for offset in range(word.start(), word.end(), chunk_size)
        )
    return parts
