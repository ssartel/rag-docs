"""Reciprocal Rank Fusion: pure functions, no database."""

import pytest

from rag_docs.search.fusion import Fused, reciprocal_rank_fusion
from rag_docs.storage.search import SearchHit


def fuse(*rankings: list[str], k: int = 60) -> list[Fused[str]]:
    """Fuse rankings of plain strings: a string is its own key."""
    return reciprocal_rank_fusion(rankings, key=lambda item: item, k=k)


def keys(fused: list[Fused[str]]) -> list[object]:
    return [entry.key for entry in fused]


def test_one_ranking_keeps_its_order_and_scores_by_position() -> None:
    fused = fuse(["a", "b", "c"])

    assert keys(fused) == ["a", "b", "c"]
    assert [entry.score for entry in fused] == [1 / 61, 1 / 62, 1 / 63]
    assert [entry.ranks for entry in fused] == [(1,), (2,), (3,)]


def test_an_item_found_by_both_rankings_comes_first() -> None:
    # "c" is only third and second, but it gets a share from each ranking.
    fused = fuse(["a", "b", "c"], ["d", "c"])

    assert keys(fused) == ["c", "a", "d", "b"]
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 62)
    assert fused[0].ranks == (3, 2)


def test_ranks_and_items_say_where_each_item_was_found() -> None:
    fused = {entry.key: entry for entry in fuse(["a", "b"], ["b", "c"])}

    assert (fused["a"].ranks, fused["a"].items) == ((1, None), ("a", None))
    assert (fused["b"].ranks, fused["b"].items) == ((2, 1), ("b", "b"))
    assert (fused["c"].ranks, fused["c"].items) == ((None, 2), (None, "c"))


def test_equal_scores_keep_the_order_of_first_appearance() -> None:
    # "a" and "x" are both first of one ranking; "p" (1st and 3rd) and "q" (3rd and 1st) tie
    # as well. The first ranking is read first, so its items come first.
    assert keys(fuse(["x"], ["a"])) == ["x", "a"]
    fused = fuse(["p", "m", "q"], ["q", "n", "p"])
    assert keys(fused) == ["p", "q", "m", "n"]
    assert fused[0].score == fused[1].score


def test_k_sets_how_much_the_top_positions_count() -> None:
    k0 = fuse(["a", "b"], k=0)
    k60 = fuse(["a", "b"], k=60)

    assert [entry.score for entry in k0] == [1.0, 0.5]
    assert k60[0].score / k60[1].score == pytest.approx(62 / 61)


@pytest.mark.parametrize("rankings", [[], [[]], [[], []]], ids=["none", "one-empty", "two-empty"])
def test_no_items_fuse_into_an_empty_list(rankings: list[list[str]]) -> None:
    assert reciprocal_rank_fusion(rankings, key=lambda item: item) == []


def test_every_item_appears_once() -> None:
    fused = fuse(["a", "b", "c", "d"], ["d", "c", "e"])

    assert sorted(keys(fused)) == ["a", "b", "c", "d", "e"]


def test_the_same_key_twice_in_one_ranking_is_an_error() -> None:
    with pytest.raises(ValueError, match="ranking 1 contains the key 'b' twice"):
        fuse(["a", "b"], ["b", "c", "b"])


def test_negative_k_is_an_error() -> None:
    with pytest.raises(ValueError, match="k must be 0 or more"):
        fuse(["a"], k=-1)


def hit(chunk_id: int, score: float) -> SearchHit:
    return SearchHit(chunk_id, 1, "a.md", chunk_id, f"Chunk {chunk_id}.", (), None, score)


def test_search_hits_are_matched_by_chunk_id() -> None:
    """How the retriever uses it: the same chunk from two searches, with two scores."""
    vector = [hit(7, 0.82), hit(3, 0.80)]
    text = [hit(3, 0.012), hit(9, 0.010)]

    fused = reciprocal_rank_fusion([vector, text], key=lambda found: found.chunk_id)

    assert [entry.key for entry in fused] == [3, 7, 9]
    both = fused[0]
    assert both.ranks == (2, 1)
    assert [found.score for found in both.items if found is not None] == [0.80, 0.012]
    # item: the hit from the first ranking that has it, here the vector one.
    assert both.item.score == 0.80
    assert fused[2].item.score == 0.010
