"""Split Markdown into sections: one per heading, each with its full heading path.

Headings follow the CommonMark rules for ATX headings ("# Title" to "###### Title"): up to
three spaces before the hashes, a space or tab after them, an optional closing run of hashes.
Lines inside fenced code blocks (``` or ~~~) are never headings. Setext headings (a line
underlined with === or ---) are not supported and stay ordinary text.

Line breaks inside a paragraph are kept, because in Markdown they can matter (lists, tables,
code). Paragraphs are separated by exactly one blank line, as for every other format.
"""

import re

from rag_docs.ingestion.models import Section

_HEADING = re.compile(r" {0,3}(#{1,6})(?:[ \t](.*))?")
"""An opening run of 1-6 hashes, then a space or tab and the title, or the end of the line.
Used with fullmatch: "#hashtag" and "####### seven" do not match."""

_CLOSING_HASHES = re.compile(r"(?:^|[ \t]+)#+[ \t]*$")
"""The optional closing run in "## Parking ##". It must follow a space, so "C#" keeps its hash."""

_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
"""A code fence: three or more backticks or tildes, then an optional info string ("bash")."""

_EXTRA_BLANK_LINES = re.compile(r"\n{3,}")


def parse_markdown(text: str) -> tuple[Section, ...]:
    """Return the sections of a Markdown document in reading order.

    Text before the first heading gets an empty heading path. A heading without text of its
    own (directly followed by a subheading) produces no section: its title is in the paths
    of the sections below it.
    """
    sections: list[Section] = []
    headings: list[tuple[int, str]] = []  # (level, title) of the open headings, top level first
    lines: list[str] = []  # lines of the current section
    fence: str | None = None  # opening fence of the code block we are in, if any

    def close_section() -> None:
        body = _join_lines(lines)
        if body:
            path = tuple(title for _, title in headings)
            sections.append(Section(heading_path=path, text=body))
        lines.clear()

    for line in _split_lines(text):
        if fence is not None:
            if _closes_fence(line, fence):
                fence = None
            lines.append(line)
        elif (opening := _opening_fence(line)) is not None:
            fence = opening
            lines.append(line)
        elif (heading := _parse_heading(line)) is not None:
            close_section()
            level, title = heading
            while headings and headings[-1][0] >= level:
                headings.pop()
            if title:
                headings.append((level, title))
        else:
            lines.append(line)
    close_section()
    return tuple(sections)


def _split_lines(text: str) -> list[str]:
    """Split into lines, accepting Windows (\\r\\n) and old Mac (\\r) line endings.

    A UTF-8 byte order mark would hide a heading on the first line, so it is dropped here
    even if the loader already removed it.
    """
    text = text.removeprefix("\N{BYTE ORDER MARK}").replace("\r\n", "\n").replace("\r", "\n")
    return text.split("\n")


def _parse_heading(line: str) -> tuple[int, str] | None:
    """Return (level, title) for a heading line, None for any other line.

    The title may be empty ("#" alone is a valid heading): it still closes deeper levels.
    """
    match = _HEADING.fullmatch(line)
    if match is None:
        return None
    title = _CLOSING_HASHES.sub("", (match[2] or "").strip())
    return len(match[1]), " ".join(title.split())


def _opening_fence(line: str) -> str | None:
    """Return the fence ("```", "~~~~"...) if the line opens a code block, else None."""
    match = _FENCE.fullmatch(line)
    if match is None:
        return None
    fence, info = match[1], match[2]
    # A backtick in the info string means inline code such as ```a`b```, not a fence.
    if fence[0] == "`" and "`" in info:
        return None
    return fence


def _closes_fence(line: str, fence: str) -> bool:
    """A closing fence uses the same character, is at least as long and has nothing after it.

    So a ~~~ line inside a ``` block, or ``` inside a ```` block, is just code.
    """
    match = _FENCE.fullmatch(line)
    return (
        match is not None
        and match[1][0] == fence[0]
        and len(match[1]) >= len(fence)
        and not match[2].strip()
    )


def _join_lines(lines: list[str]) -> str:
    """Join lines back into text: no trailing spaces, one blank line between paragraphs.

    Leading spaces are kept: they carry the structure of nested lists and code.
    """
    text = "\n".join(line.rstrip() for line in lines)
    return _EXTRA_BLANK_LINES.sub("\n\n", text).strip("\n")
