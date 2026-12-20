"""Merge several rankings of the same kind of items into one: Reciprocal Rank Fusion.

Every ranking gives an item 1 / (k + rank), where rank is its position in that ranking,
starting at 1. An item that a ranking does not contain gets nothing from it. The fused score
of an item is the sum over all rankings, and the fused list is sorted by it, highest first.

Only positions are used, never the scores the rankings were sorted by. k dampens the
difference between neighbouring positions: with k = 60, rank 1 gives 1/61 and rank 2 gives
1/62, almost the same, while an item found by two rankings collects two shares.

The module knows nothing about chunks, SQL or embeddings: rankings are plain sequences, and
a key function tells which items are the same thing (for search hits: the chunk id).
"""

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Fused[T]:
    """An item of the fused list, with what every input ranking said about it.

    ranks[i] and items[i] belong to rankings[i] as given to reciprocal_rank_fusion: the
    position (starting at 1) and the item itself in that ranking, or None if the ranking
    does not contain it. Each ranking's item keeps its own score, so nothing is lost.
    """

    key: Hashable
    score: float
    ranks: tuple[int | None, ...]
    items: tuple[T | None, ...]

    @property
    def item(self) -> T:
        """The item from the first ranking that contains it."""
        return next(item for item in self.items if item is not None)


def reciprocal_rank_fusion[T](
    rankings: Sequence[Sequence[T]], *, key: Callable[[T], Hashable], k: int = 60
) -> list[Fused[T]]:
    """Fuse the rankings, best item first. Every ranking is ordered best first.

    Items with equal fused scores keep the order in which they first appear: the rankings
    are read one after another, each from its top. So the result does not depend on chance,
    and the first ranking wins ties.

    Raises ValueError if k is negative or a ranking contains the same key twice.
    """
    if k < 0:
        msg = f"k must be 0 or more, got {k}"
        raise ValueError(msg)

    # dict keeps insertion order: the order of first appearance, used for ties below.
    ranks: dict[Hashable, list[int | None]] = {}
    items: dict[Hashable, list[T | None]] = {}
    for index, ranking in enumerate(rankings):
        for rank, item in enumerate(ranking, start=1):
            item_key = key(item)
            if item_key not in ranks:
                ranks[item_key] = [None] * len(rankings)
                items[item_key] = [None] * len(rankings)
            if ranks[item_key][index] is not None:
                msg = f"ranking {index} contains the key {item_key!r} twice"
                raise ValueError(msg)
            ranks[item_key][index] = rank
            items[item_key][index] = item

    fused = [
        Fused(
            key=item_key,
            score=sum(1 / (k + rank) for rank in item_ranks if rank is not None),
            ranks=tuple(item_ranks),
            items=tuple(items[item_key]),
        )
        for item_key, item_ranks in ranks.items()
    ]
    # sort is stable: equal scores keep the order of first appearance.
    return sorted(fused, key=lambda entry: entry.score, reverse=True)
