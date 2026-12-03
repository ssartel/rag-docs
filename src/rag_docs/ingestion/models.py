"""Data passed between the ingestion steps: loader -> Document/Section -> chunker -> Chunk.

These are internal values created by our own code, so they are plain frozen dataclasses:
immutable, cheap, no validation library. Pydantic stays at the system boundaries
(settings, API requests and responses).
"""

from dataclasses import dataclass

type HeadingPath = tuple[str, ...]
"""Headings from the top level down, e.g. ("Employee Handbook", "Vacation", "Carry-over").

Empty for text without headings (plain text, PDF). Kept as a tuple, not a "A > B" string:
a title may contain ">", and parents are just path[:-1]. Join it only for display.
"""


def _check_page(page: int | None) -> None:
    if page is not None and page < 1:
        msg = f"page numbers start at 1, got {page}"
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Section:
    """A piece of a document that shares one heading path and one page: the chunker's input.

    A chunk never crosses a section boundary, so everything in a section must belong
    under the same heading path.
    """

    heading_path: HeadingPath
    text: str
    page: int | None = None

    def __post_init__(self) -> None:
        _check_page(self.page)


@dataclass(frozen=True, slots=True)
class Document:
    """A loaded file: its original name and its sections in reading order.

    source_name is the original file name (e.g. "employee-handbook.md"), shown to the user
    as the source of an answer. Not a filesystem path: uploaded files live in temporary
    locations, and the stable reference to a document will be its database id (stage 2).
    """

    source_name: str
    sections: tuple[Section, ...]


@dataclass(frozen=True, slots=True)
class Chunk:
    """A piece of text that is embedded, stored and cited on its own.

    It carries its own heading path and page on purpose (duplicated across the chunks of one
    section): after chunking, a chunk lives alone in the database, in search results and in
    citations, and must know where it came from without a reference back to its section.

    number is the position in the whole document, starting at 0: it orders the document
    and finds a chunk's neighbours with a single field.
    """

    number: int
    text: str
    heading_path: HeadingPath
    page: int | None = None

    def __post_init__(self) -> None:
        if self.number < 0:
            msg = f"chunk numbers start at 0, got {self.number}"
            raise ValueError(msg)
        _check_page(self.page)
