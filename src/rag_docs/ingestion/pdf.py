"""Split a PDF into sections: one per page that has text, numbered from 1.

The text comes from the PDF's text layer. Scanned pages have none, so they come out empty
and produce no sections: OCR is out of scope.

A sentence that starts at the bottom of one page and ends at the top of the next would be
cut in two, because a chunk never crosses a section boundary. So the unfinished tail of a
page is moved to the start of the next page: the whole sentence gets the next page's number.
The README lists the known limitations of this approach.
"""

import re
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from rag_docs.ingestion.errors import DocumentLoadError
from rag_docs.ingestion.models import Section

_SENTENCE_END = re.compile(r"""[.!?]["')\]]*(?=\s|$)""")
"""A full stop, "!" or "?", optionally followed by closing quotes or brackets, then a space
or the end of the text. "3.5", "acme.example" and the first dot of "e.g." do not match."""

_BLANK_LINES = re.compile(r"\n\s*\n")


def parse_pdf(data: bytes) -> tuple[Section, ...]:
    """Return the sections of a PDF given as raw bytes.

    Raises DocumentLoadError for a file that is not a readable PDF or needs a password.
    """
    pages = [_normalize(text) for text in _extract_pages(data)]
    pages = _move_unfinished_tails(pages)
    return tuple(
        Section(heading_path=(), text=text, page=number)
        for number, text in enumerate(pages, start=1)
        if text
    )


def _extract_pages(data: bytes) -> list[str]:
    """Extract the raw text of every page, blank pages included, in page order."""
    try:
        reader = PdfReader(BytesIO(data))
        # Many PDFs are encrypted only to restrict printing or copying: they open with an
        # empty password. Anything else needs a password we do not have.
        if reader.is_encrypted and not reader.decrypt(""):
            msg = "the PDF is protected with a password"
            raise DocumentLoadError(msg)
        # Layout mode keeps the vertical gaps between paragraphs as blank lines.
        # The default ("plain") mode drops them, and every page becomes one paragraph.
        return [page.extract_text(extraction_mode="layout") for page in reader.pages]
    except PyPdfError as error:
        msg = f"not a readable PDF: {error}"
        raise DocumentLoadError(msg) from error


def _normalize(raw: str) -> str:
    """Rebuild paragraphs: blank lines separate them, wrapped lines inside are joined.

    Layout mode pads lines with spaces to keep horizontal positions; every run of whitespace
    inside a paragraph becomes one space. Paragraphs are separated by one blank line,
    as in Markdown, so the chunker can split every format the same way.
    """
    paragraphs = (" ".join(block.split()) for block in _BLANK_LINES.split(raw))
    return "\n\n".join(paragraph for paragraph in paragraphs if paragraph)


def _move_unfinished_tails(pages: list[str]) -> list[str]:
    """Move the text after the last sentence end of a page to the start of the next page.

    A tail is moved only when both pages have text and the page has at least one sentence
    end: a page of a table or a list without full stops stays where it is, so text never
    rolls over several pages. The last page keeps its tail, there is nowhere to move it.
    """
    pages = pages.copy()
    for index in range(len(pages) - 1):
        current, following = pages[index], pages[index + 1]
        if not current or not following:
            continue
        sentence_ends = [match.end() for match in _SENTENCE_END.finditer(current)]
        if not sentence_ends:
            continue
        cut = sentence_ends[-1]
        tail = current[cut:].strip()
        if tail:
            pages[index] = current[:cut]
            pages[index + 1] = f"{tail} {following}"
    return pages
