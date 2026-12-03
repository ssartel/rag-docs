from pathlib import Path

import pytest

from rag_docs.ingestion.models import Section
from rag_docs.ingestion.text import parse_text

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("name", ["plain.txt", "long-sentence.txt"])
def test_fixture_is_one_section_without_path_or_page(name: str) -> None:
    source = (FIXTURES / name).read_text(encoding="utf-8")

    # The short first line of plain.txt ("Records Retention Summary") stays text:
    # nothing marks it as a heading.
    assert parse_text(source) == (Section(heading_path=(), text=source.strip(), page=None),)


@pytest.mark.parametrize(
    "text", ["", "   \n\n\t\n", (FIXTURES / "whitespace-only.txt").read_text(encoding="utf-8")]
)
def test_text_without_visible_characters_has_no_sections(text: str) -> None:
    assert parse_text(text) == ()


def test_markdown_syntax_is_plain_text() -> None:
    text = "# Not a heading\n\n```\n## Not a heading either\n```"

    assert parse_text(text) == (Section((), text),)


@pytest.mark.parametrize("newline", ["\r\n", "\r"], ids=["windows", "old-mac"])
def test_line_endings(newline: str) -> None:
    lf = (FIXTURES / "plain.txt").read_text(encoding="utf-8")

    sections = parse_text(lf.replace("\n", newline))

    assert sections == parse_text(lf)
    assert "\r" not in sections[0].text


def test_byte_order_mark_is_dropped() -> None:
    assert parse_text("\N{BYTE ORDER MARK}Text.") == (Section((), "Text."),)


def test_paragraph_whitespace_is_normalized() -> None:
    text = "\n\nFirst line  \nsecond line\n \t \n\n\n- item\n  - nested item\n\n"

    assert parse_text(text) == (Section((), "First line\nsecond line\n\n- item\n  - nested item"),)
