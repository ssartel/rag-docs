"""Split plain text into sections, and the line handling shared with Markdown.

Plain text has no structure that can be trusted: a short first line or a line starting
with "#" may look like a heading, but nothing marks it as one. So the whole text is a single
section with an empty heading path and no page.

Line breaks inside a paragraph are kept, as in Markdown: plain text files often hold lists
and column-aligned tables. Paragraphs are separated by exactly one blank line, as for every
other format.
"""

import re

from rag_docs.ingestion.models import Section

_EXTRA_BLANK_LINES = re.compile(r"\n{3,}")


def parse_text(text: str) -> tuple[Section, ...]:
    """Return the text as one section, or no sections if there is no visible text."""
    body = join_lines(split_lines(text))
    return (Section(heading_path=(), text=body),) if body else ()


def split_lines(text: str) -> list[str]:
    """Split into lines, accepting Windows (\\r\\n) and old Mac (\\r) line endings.

    A UTF-8 byte order mark is dropped here even if the loader already removed it: in
    Markdown it would hide a heading on the first line, in any text it is an invisible
    character at the start of the first chunk.
    """
    text = text.removeprefix("\N{BYTE ORDER MARK}").replace("\r\n", "\n").replace("\r", "\n")
    return text.split("\n")


def join_lines(lines: list[str]) -> str:
    """Join lines back into text: no trailing spaces, one blank line between paragraphs.

    Leading spaces are kept: they carry the structure of nested lists, tables and code.
    """
    text = "\n".join(line.rstrip() for line in lines)
    return _EXTRA_BLANK_LINES.sub("\n\n", text).strip("\n")
