from pathlib import Path

import pytest

from rag_docs.ingestion.markdown import parse_markdown
from rag_docs.ingestion.models import Section

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_DOCS = Path(__file__).parents[1] / "test_data" / "sample_docs"


def paths_and_texts(markdown: str) -> list[tuple[tuple[str, ...], str]]:
    return [(s.heading_path, s.text) for s in parse_markdown(markdown)]


def test_nested_headings_fixture() -> None:
    sections = parse_markdown((FIXTURES / "nested-headings.md").read_text(encoding="utf-8"))

    office, kitchen = "Office Guide", "Kitchen"
    assert sections == (
        Section((office,), "Short introduction to the office."),
        Section((office, kitchen), "The kitchen is on the second floor."),
        Section((office, kitchen, "Coffee machine"), "Descale the coffee machine every Friday."),
        Section(
            (office, kitchen, "Coffee machine", "Cleaning schedule"),
            "Teams take turns weekly; the schedule hangs next to the fridge.",
        ),
        # "## Parking ##": the closing hashes are not part of the title,
        # and the deeper Kitchen levels are closed.
        Section((office, "Parking"), "Parking spaces are assigned by the office manager."),
        Section(
            (office, "Parking", "Bicycles"),
            "Bicycles can be stored in the courtyard.\n\n"
            "#hashtag-without-space is ordinary text, not a heading.",
        ),
        Section(
            ("Second Top-Level Section",),
            "After a new top-level heading, all deeper levels are reset.",
        ),
        Section(
            ("Second Top-Level Section", "Skipped level"),
            "This heading jumps from level 1 to level 3.",
        ),
    )


def test_code_block_fixture() -> None:
    sections = parse_markdown((FIXTURES / "code-block.md").read_text(encoding="utf-8"))

    assert [s.heading_path for s in sections] == [
        ("Deployment Notes",),
        ("Deployment Notes", "Manual deployment"),
        ("Deployment Notes", "Rollback"),
    ]
    manual = sections[1].text
    assert "## This line is a comment, not a heading" in manual
    assert 'print("# not a heading either")' in manual
    assert manual.endswith("~~~")


def test_document_without_headings_has_empty_path() -> None:
    sections = parse_markdown((FIXTURES / "no-headings.md").read_text(encoding="utf-8"))

    assert len(sections) == 1
    assert sections[0].heading_path == ()
    assert sections[0].text.count("\n\n") == 2  # three paragraphs


@pytest.mark.parametrize(
    "text", ["", "   \n\n\t\n", (FIXTURES / "empty.md").read_text(encoding="utf-8")]
)
def test_empty_document_has_no_sections(text: str) -> None:
    assert parse_markdown(text) == ()


def test_text_before_first_heading_has_empty_path() -> None:
    assert paths_and_texts("Intro.\n\n# Title\n\nBody.") == [
        ((), "Intro."),
        (("Title",), "Body."),
    ]


def test_heading_without_own_text_produces_no_section() -> None:
    assert paths_and_texts("## Vacation\n\n### Carry-over\n\nFive days.") == [
        (("Vacation", "Carry-over"), "Five days."),
    ]


def test_skipped_level_does_not_keep_a_sibling_in_the_path() -> None:
    # Cutting the path by level number (path[:level - 1]) would give A > B > C here.
    assert paths_and_texts("# A\n### B\nb\n### C\nc") == [
        (("A", "B"), "b"),
        (("A", "C"), "c"),
    ]


@pytest.mark.parametrize(
    ("line", "title"),
    [
        ("# Title", "Title"),
        ("   # Three spaces of indentation", "Three spaces of indentation"),
        ("## Parking ##", "Parking"),
        ("##\tTab after hashes", "Tab after hashes"),
        ("# Learning C#", "Learning C#"),
        ("#   Extra   spaces   ", "Extra spaces"),
        ("###### Level six", "Level six"),
    ],
)
def test_heading_titles(line: str, title: str) -> None:
    assert paths_and_texts(f"{line}\ntext") == [((title,), "text")]


@pytest.mark.parametrize(
    "line",
    [
        "#hashtag-without-space",
        "####### Seven hashes",
        "    # Four spaces: indented code",
        "\t# Tab indentation",
    ],
)
def test_lines_that_are_not_headings(line: str) -> None:
    assert paths_and_texts(f"# Title\n{line}") == [(("Title",), line.rstrip())]


def test_empty_heading_closes_deeper_levels() -> None:
    assert paths_and_texts("# A\n## B\nb\n##\nafter") == [
        (("A", "B"), "b"),
        (("A",), "after"),
    ]


@pytest.mark.parametrize(
    "block",
    [
        "```\n~~~\n# Inside\n```",  # a tilde line does not close a backtick fence
        "````\n```\n# Inside\n````",  # a shorter fence does not close a longer one
        "```\n# Inside\n``` not a closing fence\n# Still inside\n```",
    ],
)
def test_fence_closes_only_with_matching_fence(block: str) -> None:
    sections = parse_markdown(f"# Title\n{block}\n# After\ntext")

    assert [s.heading_path for s in sections] == [("Title",), ("After",)]
    assert sections[0].text == block


def test_unclosed_fence_runs_to_the_end() -> None:
    assert [s.heading_path for s in parse_markdown("# Title\n```\n# Inside")] == [("Title",)]


def test_backtick_in_info_string_is_not_a_fence() -> None:
    assert [s.heading_path for s in parse_markdown("```a`b\n# Heading\ntext")] == [
        (),
        ("Heading",),
    ]


def test_windows_line_endings() -> None:
    lf = (FIXTURES / "nested-headings.md").read_text(encoding="utf-8")
    crlf = lf.replace("\n", "\r\n")

    sections = parse_markdown(crlf)

    assert sections == parse_markdown(lf)
    assert not any("\r" in s.text or "\r" in "".join(s.heading_path) for s in sections)


def test_byte_order_mark_does_not_hide_the_first_heading() -> None:
    assert paths_and_texts("\N{BYTE ORDER MARK}# Title\ntext") == [(("Title",), "text")]


def test_paragraph_whitespace_is_normalized() -> None:
    text = "# T\n\n\nFirst line  \nsecond line\n\n\n\n- item\n  - nested item\n\n"

    assert paths_and_texts(text) == [
        (("T",), "First line\nsecond line\n\n- item\n  - nested item"),
    ]


@pytest.mark.parametrize("path", sorted(SAMPLE_DOCS.glob("*.md")), ids=lambda p: p.name)
def test_sample_docs_lose_no_text(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    sections = parse_markdown(source)

    section_lines = {line for s in sections for line in s.text.split("\n")}
    titles = {title for s in sections for title in s.heading_path}
    for line in filter(None, (line.rstrip() for line in source.split("\n"))):
        if line.startswith("#"):
            assert line.lstrip("#").strip() in titles, line
        else:
            assert line in section_lines, line
