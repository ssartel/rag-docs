import re
from pathlib import Path

import pytest

from rag_docs.ingestion.chunking import chunk_document
from rag_docs.ingestion.loaders import load_file
from rag_docs.ingestion.models import Chunk, Document, Section

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_DOCS = Path(__file__).parents[1] / "test_data" / "sample_docs"
# Typographic quotes, as Word and many editors type them. Named: they look like ASCII ones.
APOSTROPHE = "\N{RIGHT SINGLE QUOTATION MARK}"
OPEN = "\N{LEFT DOUBLE QUOTATION MARK}"
CLOSE = "\N{RIGHT DOUBLE QUOTATION MARK}"


def chunk_texts(text: str, *, size: int, overlap: int = 0) -> list[str]:
    """Chunk one section of plain text and return only the chunk texts."""
    document = Document("notes.txt", (Section((), text),))
    chunks = chunk_document(document, chunk_size=size, chunk_overlap=overlap)
    return [chunk.text for chunk in chunks]


def test_section_that_fits_is_one_chunk() -> None:
    path = ("Employee Handbook", "Vacation")
    document = Document("handbook.md", (Section(path, "Five days.\n\nTen days."),))

    assert chunk_document(document, chunk_size=100, chunk_overlap=20) == (
        Chunk(number=0, text="Five days.\n\nTen days.", heading_path=path, page=None),
    )


def test_numbers_run_through_the_document_and_sections_are_copied() -> None:
    sections = (
        Section(("A",), "Aa. Bb. Cc.", page=1),
        Section(("A", "B"), "Dd.", page=1),
        Section((), "Ee. Ff.", page=2),
    )

    chunks = chunk_document(Document("doc.pdf", sections), chunk_size=7, chunk_overlap=0)

    assert [(c.number, c.text, c.heading_path, c.page) for c in chunks] == [
        (0, "Aa. Bb.", ("A",), 1),
        (1, "Cc.", ("A",), 1),
        (2, "Dd.", ("A", "B"), 1),
        (3, "Ee. Ff.", (), 2),
    ]


def test_document_without_text_has_no_chunks() -> None:
    sections = (Section((), ""), Section((), " \n\n\t "))

    assert chunk_document(Document("x.md", sections), chunk_size=10, chunk_overlap=0) == ()
    assert chunk_document(Document("x.md", ()), chunk_size=10, chunk_overlap=0) == ()


@pytest.mark.parametrize(
    ("size", "expected"),
    [(10, ["aaaa\n\nbbbb"]), (9, ["aaaa", "bbbb"])],
)
def test_separators_count_towards_chunk_size(size: int, expected: list[str]) -> None:
    assert chunk_texts("aaaa\n\nbbbb", size=size) == expected


def test_paragraph_that_fits_is_not_split() -> None:
    # "Ccc ccc." would still fit after the first paragraph (17 + 2 + 8 = 27 characters),
    # but then the second paragraph would be cut in two.
    text = "Aaa aaa. Bbb bbb.\n\nCcc ccc. Ddd ddd."

    assert chunk_texts(text, size=30) == ["Aaa aaa. Bbb bbb.", "Ccc ccc. Ddd ddd."]


def test_long_paragraph_is_split_by_sentences() -> None:
    chunks = chunk_texts((FIXTURES / "plain.txt").read_text(encoding="utf-8"), size=300)

    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)
    # Every chunk starts and ends at a sentence boundary.
    assert all(chunk[0].isupper() and chunk.endswith(".") for chunk in chunks)


def test_long_sentence_is_split_by_words() -> None:
    source = (FIXTURES / "long-sentence.txt").read_text(encoding="utf-8")

    chunks = chunk_texts(source, size=300)

    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)
    # No overlap: the chunks hold every word exactly once, and no word is cut in half.
    assert " ".join(chunks).split() == source.split()


def test_word_longer_than_chunk_size_is_cut_into_slices() -> None:
    url = "https://example.com/" + "x" * 30

    chunks = chunk_texts(f"See {url} now.", size=10)

    assert chunks == ["See", "https://ex", "ample.com/", "x" * 10, "x" * 10, "x" * 10, "now."]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Version 3.5 is out. Next.", ["Version 3.5 is out.", "Next."]),
        ("Write to acme.example now. Next.", ["Write to acme.example now.", "Next."]),
        ("See e.g. the list. Next.", ["See e.g. the list.", "Next."]),
        ('He said "yes." Next.', ['He said "yes."', "Next."]),
        ("(See section 4.) Next.", ["(See section 4.)", "Next."]),
        (
            f"It{APOSTROPHE}s {OPEN}done.{CLOSE} Next.",
            [f"It{APOSTROPHE}s {OPEN}done.{CLOSE}", "Next."],
        ),
        ("Really? Yes! Next.", ["Really? Yes!", "Next."]),
        ("One line\nper item. Next.", ["One line\nper item.", "Next."]),
    ],
)
def test_sentence_boundaries(text: str, expected: list[str]) -> None:
    # One character too small for the whole text: it must be split at a sentence boundary.
    assert chunk_texts(text, size=len(text) - 1) == expected


@pytest.mark.parametrize(
    ("overlap", "expected"),
    [
        (0, ["Aa. Bb. Cc.", "Dd. Ee."]),
        (3, ["Aa. Bb. Cc.", "Cc. Dd. Ee."]),
        (6, ["Aa. Bb. Cc.", "Cc. Dd. Ee."]),  # "Bb. Cc." is 7 characters: too long
        (7, ["Aa. Bb. Cc.", "Bb. Cc. Dd.", "Cc. Dd. Ee."]),
    ],
)
def test_overlap_repeats_whole_sentences(overlap: int, expected: list[str]) -> None:
    assert chunk_texts("Aa. Bb. Cc. Dd. Ee.", size=11, overlap=overlap) == expected


def test_no_overlap_when_the_last_sentence_is_longer_than_overlap() -> None:
    text = "Short. A much longer last one. Next."

    assert chunk_texts(text, size=30, overlap=10) == ["Short. A much longer last one.", "Next."]


def test_overlap_gives_way_to_a_paragraph_that_fits() -> None:
    # Overlap "Bb." plus the whole next paragraph would be 3 + 2 + 11 = 16 > 14 characters.
    # Keeping the overlap would cut that paragraph after "Ccc.".
    text = "Aa. Bb.\n\nCcc. Ddddd."

    assert chunk_texts(text, size=14, overlap=6) == ["Aa. Bb.", "Ccc. Ddddd."]


def test_overlap_inside_a_cut_sentence_is_whole_words() -> None:
    text = "one two three four five six."

    assert chunk_texts(text, size=14, overlap=9) == [
        "one two three",
        "two three four",
        "four five six.",
    ]


def test_overlap_after_a_cut_sentence_starts_at_a_sentence() -> None:
    # The boundary before "Six." is a sentence boundary: words of the cut sentence before it
    # ("five.") are not a sentence and are not repeated.
    text = "one two three four five. Six."

    assert chunk_texts(text, size=14, overlap=9) == [
        "one two three",
        "two three four",
        "four five.",
        "Six.",
    ]


def test_abbreviation_does_not_start_an_overlap() -> None:
    # "e.g. the" is not a sentence boundary, so "the list." is not a sentence to repeat.
    assert chunk_texts("See e.g. the list. Next.", size=20, overlap=10) == [
        "See e.g. the list.",
        "Next.",
    ]


def test_overlap_does_not_cross_sections() -> None:
    sections = (Section(("A",), "Aa. Bb. Cc."), Section(("B",), "Dd. Ee."))

    chunks = chunk_document(Document("doc.md", sections), chunk_size=7, chunk_overlap=3)

    assert [c.text for c in chunks] == ["Aa. Bb.", "Bb. Cc.", "Dd. Ee."]


def test_chunk_text_is_an_exact_slice_of_the_section() -> None:
    document = load_file(FIXTURES / "code-block.md")
    manual = document.sections[1]  # the section with both code blocks

    chunks = chunk_document(Document("code-block.md", (manual,)), chunk_size=60, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(chunk.text in manual.text for chunk in chunks)
    whole = chunk_document(Document("code-block.md", (manual,)), chunk_size=1000, chunk_overlap=0)
    assert [chunk.text for chunk in whole] == [manual.text]  # line breaks and code kept as is


def test_pdf_chunks_keep_the_page_of_their_section() -> None:
    chunks = chunk_document(
        load_file(FIXTURES / "multi-page.pdf"), chunk_size=200, chunk_overlap=80
    )

    assert sorted({chunk.page for chunk in chunks}) == [1, 2, 3]
    within = [chunk for chunk in chunks if "within two weeks." in chunk.text]
    assert [chunk.page for chunk in within] == [3]


@pytest.mark.parametrize(
    ("size", "overlap", "message"),
    [
        (0, 0, "chunk_size must be at least 1"),
        (10, -1, "chunk_overlap must be at least 0 and less than chunk_size"),
        (10, 10, "chunk_overlap must be at least 0 and less than chunk_size"),
    ],
)
def test_invalid_sizes_are_rejected(size: int, overlap: int, message: str) -> None:
    document = Document("notes.txt", (Section((), "Text."),))

    with pytest.raises(ValueError, match=message):
        chunk_document(document, chunk_size=size, chunk_overlap=overlap)


# The two promises of the chunker: on the sample documents (and the fixtures) no chunk is
# longer than chunk_size, and no sentence is lost.

ACCEPTANCE_FILES = [
    *sorted(SAMPLE_DOCS.glob("*.md")),
    *(FIXTURES / name for name in ["plain.txt", "long-sentence.txt", "multi-page.pdf"]),
    *(FIXTURES / name for name in ["nested-headings.md", "code-block.md", "no-headings.md"]),
]


def reference_sentences(text: str) -> list[str]:
    """Split text into sentences with a rule simpler than the chunker's, as an independent
    check: paragraphs at blank lines, sentences after ".", "!" or "?" and whitespace."""
    return [
        sentence
        for paragraph in re.split(r"\n\s*\n", text)
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph.strip())
        if sentence
    ]


@pytest.mark.parametrize(("size", "overlap"), [(80, 0), (150, 30), (300, 60), (1000, 200)])
@pytest.mark.parametrize("path", ACCEPTANCE_FILES, ids=lambda path: path.name)
def test_no_chunk_is_too_long_and_no_sentence_is_lost(path: Path, size: int, overlap: int) -> None:
    document = load_file(path)

    chunks = chunk_document(document, chunk_size=size, chunk_overlap=overlap)

    assert [chunk.number for chunk in chunks] == list(range(len(chunks)))
    position = 0
    for section in document.sections:
        # The chunks of a section depend on that section only.
        alone = chunk_document(
            Document(path.name, (section,)), chunk_size=size, chunk_overlap=overlap
        )
        own = chunks[position : position + len(alone)]
        position += len(alone)
        assert [(c.text, c.heading_path, c.page) for c in own] == [
            (c.text, section.heading_path, section.page) for c in alone
        ]

        texts = [chunk.text for chunk in own]
        assert all(0 < len(text) <= size for text in texts)
        assert all(text == text.strip() and text in section.text for text in texts)
        words = {word for text in texts for word in text.split()}
        for sentence in reference_sentences(section.text):
            if len(sentence) <= size:
                assert any(sentence in text for text in texts), sentence
            else:
                assert set(sentence.split()) <= words, sentence
        # No word is cut in half: no word in these files is longer than chunk_size.
        assert words <= set(section.text.split())
    assert position == len(chunks)
