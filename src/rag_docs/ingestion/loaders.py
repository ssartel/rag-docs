"""Turn a file into a Document: the file extension picks the parser.

Supported types: .md (Markdown), .txt (plain text) and .pdf. Markdown and plain text must be
UTF-8, with or without a byte order mark; other encodings are rejected, not guessed.

Everything a user can get wrong with a file raises DocumentLoadError with a message that can
be shown to them: an unsupported type, a wrong encoding, a broken or password-protected PDF,
a file without any text.
"""

from collections.abc import Callable
from pathlib import Path, PurePath

from rag_docs.ingestion.errors import DocumentLoadError, UnsupportedFileTypeError
from rag_docs.ingestion.markdown import parse_markdown
from rag_docs.ingestion.models import Document, Section
from rag_docs.ingestion.pdf import parse_pdf
from rag_docs.ingestion.text import parse_text

type Parser = Callable[[bytes], tuple[Section, ...]]
"""Raw file contents in, sections in reading order out."""


def _decoded(parse: Callable[[str], tuple[Section, ...]]) -> Parser:
    """Turn a parser of text into a parser of bytes: Markdown and plain text decode alike."""

    def parse_bytes(data: bytes) -> tuple[Section, ...]:
        return parse(_decode(data))

    return parse_bytes


_PARSERS: dict[str, Parser] = {
    ".md": _decoded(parse_markdown),
    ".pdf": parse_pdf,
    ".txt": _decoded(parse_text),
}

SUPPORTED_EXTENSIONS = frozenset(_PARSERS)
"""Lower-case extensions that have a parser, e.g. for an early 415 response in the API."""


def load_document(source_name: str, data: bytes) -> Document:
    """Parse the raw contents of a file into a Document.

    source_name is the original file name: its extension (in any letter case) picks the
    parser, and it is kept as the document's source_name. data is bytes, not str: only the
    parser knows how to read them (a PDF is binary, text formats are decoded here).

    Raises DocumentLoadError if the type is not supported (UnsupportedFileTypeError), the
    file cannot be read or it contains no text.
    """
    parser = _parser_for(source_name)
    sections = parser(data)
    # A document without text can never be found or cited. Rejecting it here tells the user
    # why at upload time; storing it would fail silently later.
    if not sections:
        msg = "the file contains no text"
        if parser is parse_pdf:
            msg += ": scanned PDFs without a text layer are not supported"
        raise DocumentLoadError(msg)

    return Document(source_name=source_name, sections=sections)


def check_file_type(source_name: str) -> None:
    """Raise UnsupportedFileTypeError unless the file name has a supported extension.

    For a check before the file is read: the API answers 415 without reading the upload.
    """
    _parser_for(source_name)


def _parser_for(source_name: str) -> Parser:
    """Return the parser for the file's extension, in any letter case."""
    extension = PurePath(source_name).suffix.lower()
    parser = _PARSERS.get(extension)
    if parser is None:
        what = f"'{extension}' files are" if extension else "files without an extension are"
        msg = f"{what} not supported; supported types: {', '.join(sorted(_PARSERS))}"
        raise UnsupportedFileTypeError(msg)
    return parser


def load_file(path: Path) -> Document:
    """Load a file from disk. Only the file name is kept as source_name, not the path."""
    return load_document(path.name, path.read_bytes())


def _decode(data: bytes) -> str:
    """Decode UTF-8 text; "utf-8-sig" also drops a byte order mark if there is one.

    Other encodings are rejected instead of decoded with replacement characters: garbled
    text would load without an error and fail much later, when quotes from it cannot be
    verified against the source (stage 4).
    """
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        msg = (
            f"the file is not UTF-8 text (invalid byte at position {error.start}); "
            "save it as UTF-8 and upload it again"
        )
        raise DocumentLoadError(msg) from error
    # UTF-16 without a byte order mark and many binary files are valid UTF-8 byte by byte,
    # but full of NUL characters. PostgreSQL cannot store NUL in text columns (stage 2).
    if "\x00" in text:
        msg = "the file contains NUL characters: it is binary or UTF-16, not UTF-8 text"
        raise DocumentLoadError(msg)
    return text
