"""Suit permutations (SPEC.md section 7)."""
from __future__ import annotations

from itertools import permutations

from .cards import NUM_COMBOS, index_to_cards

SUIT_PERMUTATIONS = list(permutations(range(4)))  # 24 of them; perm[s] = new suit of s


def permute_card(card: int, perm: tuple[int, ...]) -> int:
    return (card // 4) * 4 + perm[card % 4]


def combo_permutation(perm: tuple[int, ...]) -> list[int]:
    """table[i] = index of combo i after renaming suits."""
    from .cards import combo_to_index
    return [combo_to_index((permute_card(a, perm), permute_card(b, perm)))
            for a, b in (index_to_cards(i) for i in range(NUM_COMBOS))]


def permute_vector(vec, perm: tuple[int, ...]) -> list:
    """Move the value of combo i to its renamed index."""
    table = combo_permutation(perm)
    out = [0.0] * NUM_COMBOS
    for i, j in enumerate(table):
        out[j] = vec[i]
    return out


def permute_board(board: list[str], perm: tuple[int, ...]) -> list[str]:
    from .cards import card_to_index, index_to_card
    return [index_to_card(permute_card(card_to_index(c), perm)) for c in board]
