"""Samplers for boards (stratified by texture), ranges, pot/stack and bet sizes."""
from __future__ import annotations

import math
import random
from collections import Counter

import numpy as np

from poker_notation import NUM_COMBOS, RANKS, blocked_by_board, card_to_index, index_to_card
from poker_notation.ranges import _class_combos

# ---------------------------------------------------------------- boards

def _ranks(board): return [RANKS.index(c[0]) for c in board]
def _suits(board): return [c[1] for c in board]


def _connected(board) -> bool:
    r = sorted(set(_ranks(board)) | ({-1} if 12 in _ranks(board) else set()))
    return any(sum(1 for x in r if lo <= x <= lo + 4) >= 4 for lo in range(-1, 9))


STRATA = {
    "dry_rainbow_high": lambda b: max(Counter(_suits(b)).values()) <= 2 and len(set(_ranks(b))) == 5
                                  and not _connected(b) and max(_ranks(b)) >= 9,
    "dry_low": lambda b: len(set(_ranks(b))) == 5 and max(_ranks(b)) <= 8 and not _connected(b),
    "paired": lambda b: max(Counter(_ranks(b)).values()) == 2 and len(set(_ranks(b))) == 4,
    "two_pair_or_trips": lambda b: len(set(_ranks(b))) <= 3,
    "connected": lambda b: _connected(b) and max(Counter(_suits(b)).values()) <= 2,
    "flush_possible": lambda b: max(Counter(_suits(b)).values()) == 3,
    "four_or_five_flush": lambda b: max(Counter(_suits(b)).values()) >= 4,
    "ace_high": lambda b: 12 in _ranks(b) and len(set(_ranks(b))) == 5,
}
STRATUM_NAMES = list(STRATA)


def sample_board(rng: random.Random, stratum: str, n_cards: int = 5) -> list[str]:
    pred = STRATA[stratum]
    deck = [index_to_card(i) for i in range(52)]
    for _ in range(100_000):
        b = rng.sample(deck, n_cards)
        if n_cards != 5 or pred(b):
            return b
    raise RuntimeError(f"cannot sample stratum {stratum}")


def board_stratum(board: list[str]) -> str:
    """First matching stratum name (for reporting), or 'other'."""
    for name, pred in STRATA.items():
        if pred(board):
            return name
    return "other"

# ---------------------------------------------------------------- ranges

def _class_scores() -> list[tuple[float, int, int, str]]:
    out = []
    for hi in range(13):
        for lo in range(hi + 1):
            for kind in ([""] if hi == lo else ["s", "o"]):
                def v(r): return {12: 10, 11: 8, 10: 7, 9: 6}.get(r, (r + 2) / 2)
                s = v(hi)
                if hi == lo:
                    s = max(5.0, 2 * s)
                else:
                    if kind == "s":
                        s += 2
                    gap = hi - lo - 1
                    s -= {0: 0, 1: 1, 2: 2, 3: 4}.get(gap, 5)
                    if gap <= 1 and hi < 10:
                        s += 1
                out.append((s + 0.001 * hi + 0.0001 * lo, hi, lo, kind))
    return sorted(out, reverse=True)


_CLASSES = _class_scores()
_CLASS_COMBOS = [_class_combos(hi, lo, kind) for _, hi, lo, kind in _CLASSES]


def sample_range(rng: random.Random, board: list[str]) -> list[float]:
    """Random range as a 1326 vector with the board's combos zeroed. Never empty."""
    nprng = np.random.default_rng(rng.getrandbits(63))
    n = len(_CLASSES)
    kind = rng.choices(["top", "polar", "mix", "random"], [0.4, 0.2, 0.25, 0.15])[0]
    w = np.zeros(n)
    if kind == "top":
        cut = rng.uniform(0.04, 0.7) * n
        w[: int(cut)] = 1.0
    elif kind == "polar":
        top = rng.uniform(0.03, 0.25) * n
        bot = rng.uniform(0.03, 0.2) * n
        w[: int(top)] = 1.0
        w[n - int(bot):] = 1.0
    elif kind == "mix":
        for _ in range(rng.randint(2, 3)):  # union of typical shapes with partial frequencies
            cut = rng.uniform(0.05, 0.6) * n
            lo = rng.uniform(0, 0.5) * n
            w[int(lo): int(cut) + int(lo)] = np.maximum(w[int(lo): int(cut) + int(lo)], rng.uniform(0.3, 1.0))
    else:
        w = nprng.random(n) * (nprng.random(n) < rng.uniform(0.1, 0.6))
    if rng.random() < 0.7:  # frequency noise
        w = w * np.where(w > 0, nprng.uniform(0.3, 1.0, n), 0.0)
    vec = [0.0] * NUM_COMBOS
    for wi, idxs in zip(w, _CLASS_COMBOS):
        if wi > 0.02:
            for i in idxs:
                vec[i] = float(round(wi, 3))
    vec = blocked_by_board(vec, board)
    if sum(1 for x in vec if x > 0) < 4:  # fallback so the spot is solvable
        top = [i for idxs in _CLASS_COMBOS[: rng.randint(15, 60)] for i in idxs]
        vec = blocked_by_board([1.0 if i in set(top) else 0.0 for i in range(NUM_COMBOS)], board)
    return vec

# ---------------------------------------------------------------- pot, stack, sizes

SIZE_MENUS = [[0.33], [0.5], [0.75], [0.33, 0.75], [0.5, 1.0], [0.25, 0.5, 1.0], [0.33, 0.66, 1.25]]


def sample_economy(rng: random.Random, spr_range=(0.5, 10.0)) -> tuple[float, float]:
    pot = round(math.exp(rng.uniform(math.log(4), math.log(60))), 1)
    spr = math.exp(rng.uniform(math.log(spr_range[0]), math.log(spr_range[1])))
    return pot, round(pot * spr, 1)


def sample_spot(rng: random.Random, stratum: str, street: str = "river", spr_range=(0.5, 10.0)) -> dict:
    n_cards = {"flop": 3, "turn": 4, "river": 5}[street]
    board = sample_board(rng, stratum, n_cards)
    pot, stack = sample_economy(rng, spr_range)
    return {"schema_version": "1.0", "street": street, "board": board, "pot": pot, "stacks_effective": stack,
            "range_oop": sample_range(rng, board), "range_ip": sample_range(rng, board),
            "bet_sizes": rng.choice(SIZE_MENUS), "to_act": "oop"}
