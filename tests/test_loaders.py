import codecs
from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfWriter

from rag_docs.ingestion.errors import DocumentLoadError, UnsupportedFileTypeError
from rag_docs.ingestion.loaders import (
    SUPPORTED_EXTENSIONS,
    check_file_type,
    load_document,
    load_file,
)
from rag_docs.ingestion.markdown import parse_markdown
from rag_docs.ingestion.models import Document, Section
from rag_docs.ingestion.pdf import parse_pdf
from rag_docs.ingestion.text import parse_text

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_DOCS = Path(__file__).parents[1] / "test_data" / "sample_docs"


def test_supported_extensions() -> None:
    assert sorted(SUPPORTED_EXTENSIONS) == [".md", ".pdf", ".txt"]


def test_markdown_is_decoded_and_split_by_headings() -> None:
    path = FIXTURES / "nested-headings.md"

    assert load_file(path) == Document(
        "nested-headings.md", parse_markdown(path.read_text(encoding="utf-8"))
    )


def test_plain_text_is_decoded_into_one_section() -> None:
    path = FIXTURES / "plain.txt"

    assert load_file(path) == Document("plain.txt", parse_text(path.read_text(encoding="utf-8")))


def test_pdf_is_parsed_from_bytes() -> None:
    path = FIXTURES / "multi-page.pdf"

    assert load_file(path) == Document("multi-page.pdf", parse_pdf(path.read_bytes()))


def test_txt_is_not_parsed_as_markdown() -> None:
    # plain.txt has no "#" lines, so only this test notices .txt routed to parse_markdown.
    document = load_document("notes.txt", b"# Not a heading\ntext")

    assert document.sections == (Section((), "# Not a heading\ntext"),)


@pytest.mark.parametrize("path", sorted(SAMPLE_DOCS.glob("*.md")), ids=lambda p: p.name)
def test_sample_docs_load(path: Path) -> None:
    document = load_file(path)

    assert document.source_name == path.name
    assert document.sections == parse_markdown(path.read_text(encoding="utf-8"))


def test_non_ascii_utf8_is_decoded() -> None:
    document = load_document("notes.txt", "Kancelária v Prešove.".encode())

    assert document.sections == (Section((), "Kancelária v Prešove."),)


def test_utf8_byte_order_mark_is_dropped() -> None:
    document = load_document("notes.txt", codecs.BOM_UTF8 + b"Text.")

    assert document.sections == (Section((), "Text."),)


@pytest.mark.parametrize("name", ["NOTES.TXT", "Notes.Txt"])
def test_extension_is_case_insensitive(name: str) -> None:
    document = load_document(name, b"Text.")

    assert document == Document(name, (Section((), "Text."),))


def test_load_file_keeps_the_file_name_not_the_path(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_bytes(b"Text.")

    assert load_file(path).source_name == "notes.txt"


def test_unsupported_type_is_named_in_the_error() -> None:
    with pytest.raises(
        DocumentLoadError,
        match=r"^'\.csv' files are not supported; supported types: \.md, \.pdf, \.txt$",
    ):
        load_file(FIXTURES / "table.csv")


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("README", "files without an extension"),
        (".txt", "files without an extension"),  # a hidden file named ".txt"
        ("notes.txt.bak", r"'\.bak' files"),
        ("report.docx", r"'\.docx' files"),
    ],
)
def test_unsupported_names_are_rejected(name: str, message: str) -> None:
    with pytest.raises(DocumentLoadError, match=message):
        load_document(name, b"Text.")


@pytest.mark.parametrize(
    "data",
    [
        "Dovolenka sa čerpá".encode("cp1250"),  # Slovak text saved in the Windows encoding
        "Vacation".encode("utf-16"),  # with a byte order mark, as Notepad saves "Unicode"
    ],
    ids=["cp1250", "utf-16"],
)
def test_text_that_is_not_utf8_is_rejected(data: bytes) -> None:
    with pytest.raises(DocumentLoadError, match="not UTF-8 text"):
        load_document("notes.txt", data)


def test_utf16_without_byte_order_mark_is_rejected() -> None:
    # ASCII in UTF-16 is valid UTF-8 byte by byte, with a NUL byte after every letter.
    with pytest.raises(DocumentLoadError, match="NUL characters"):
        load_document("notes.md", "Vacation".encode("utf-16-le"))


@pytest.mark.parametrize(
    ("name", "data"),
    [
        pytest.param(name, data, id=name)
        for name, data in [
            ("empty.md", (FIXTURES / "empty.md").read_bytes()),
            ("whitespace-only.txt", (FIXTURES / "whitespace-only.txt").read_bytes()),
            ("empty.txt", b""),
            ("bom-only.txt", codecs.BOM_UTF8),
        ]
    ],
)
def test_file_without_text_is_rejected(name: str, data: bytes) -> None:
    with pytest.raises(DocumentLoadError, match=r"^the file contains no text$"):
        load_document(name, data)


def test_pdf_without_text_layer_is_rejected() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    buffer = BytesIO()
    writer.write(buffer)

    with pytest.raises(DocumentLoadError, match="scanned PDFs"):
        load_document("scan.pdf", buffer.getvalue())


def test_pdf_errors_reach_the_caller() -> None:
    with pytest.raises(DocumentLoadError, match="not a readable PDF"):
        load_document("broken.pdf", b"plain text, not a PDF")


@pytest.mark.parametrize("name", ["notes.md", "NOTES.TXT", "scan.pdf"])
def test_supported_file_type_passes_the_check(name: str) -> None:
    check_file_type(name)


@pytest.mark.parametrize("name", ["table.csv", "README", "notes.txt.bak"])
def test_unsupported_file_type_has_its_own_error(name: str) -> None:
    # The API answers it with 415 before reading the file; other load errors are 422.
    with pytest.raises(UnsupportedFileTypeError, match="not supported"):
        check_file_type(name)
    with pytest.raises(UnsupportedFileTypeError, match="not supported"):
        load_document(name, b"Text.")
