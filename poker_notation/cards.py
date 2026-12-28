"""Cards and combos. Numbering follows SPEC.md section 2 and 3."""
from __future__ import annotations

RANKS = "23456789TJQKA"
SUITS = "cdhs"
NUM_CARDS = 52
NUM_COMBOS = 1326


def card_to_index(card: str) -> int:
    """'As' -> 51. index = rank_index * 4 + suit_index."""
    if len(card) != 2 or card[0] not in RANKS or card[1] not in SUITS:
        raise ValueError(f"invalid card {card!r}")
    return RANKS.index(card[0]) * 4 + SUITS.index(card[1])


def index_to_card(index: int) -> str:
    if not 0 <= index < NUM_CARDS:
        raise ValueError(f"invalid card index {index}")
    return RANKS[index // 4] + SUITS[index % 4]


def combo_to_index(combo: str | tuple[int, int]) -> int:
    """'AsKd' (either order) or a pair of card indices -> 0..1325.

    index = hi * (hi - 1) // 2 + lo, with hi > lo the card indices.
    """
    if isinstance(combo, str):
        if len(combo) != 4:
            raise ValueError(f"invalid combo {combo!r}")
        a, b = card_to_index(combo[:2]), card_to_index(combo[2:])
    else:
        a, b = combo
    if a == b:
        raise ValueError("a combo needs two distinct cards")
    hi, lo = max(a, b), min(a, b)
    return hi * (hi - 1) // 2 + lo


def index_to_cards(index: int) -> tuple[int, int]:
    """combo index -> (hi, lo) card indices."""
    if not 0 <= index < NUM_COMBOS:
        raise ValueError(f"invalid combo index {index}")
    hi = 1
    while (hi + 1) * hi // 2 <= index:
        hi += 1
    return hi, index - hi * (hi - 1) // 2


def index_to_combo(index: int) -> str:
    """combo index -> canonical string, higher card index first ('AsKd')."""
    hi, lo = index_to_cards(index)
    return index_to_card(hi) + index_to_card(lo)


def all_combos() -> list[str]:
    return [index_to_combo(i) for i in range(NUM_COMBOS)]
