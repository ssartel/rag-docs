import dataclasses

import pytest

from rag_docs.ingestion.models import Chunk, Section


def test_models_are_immutable() -> None:
    chunk = Chunk(number=0, text="Some text.", heading_path=("Handbook", "Vacation"))

    with pytest.raises(dataclasses.FrozenInstanceError):
        chunk.text = "Changed."  # type: ignore[misc]


def test_page_is_optional() -> None:
    section = Section(heading_path=(), text="Plain text without pages.")

    assert section.page is None


@pytest.mark.parametrize("page", [0, -1])
def test_page_numbers_start_at_one(page: int) -> None:
    with pytest.raises(ValueError, match="page numbers start at 1"):
        Section(heading_path=(), text="Text.", page=page)

    with pytest.raises(ValueError, match="page numbers start at 1"):
        Chunk(number=0, text="Text.", heading_path=(), page=page)


def test_chunk_numbers_start_at_zero() -> None:
    with pytest.raises(ValueError, match="chunk numbers start at 0"):
        Chunk(number=-1, text="Text.", heading_path=())
