"""Textual range notation <-> 1326-vector of weights.

Syntax (SPEC.md section 4): comma separated tokens `spec` or `spec:weight`.
spec: AsKd | QQ | AKs | AKo | AK | QQ+ | ATs+ | 22-77 | A2s-A5s | T9s-54s.
Later tokens overwrite earlier ones. Weights are finite and in [0, 1].
"""
from __future__ import annotations

import math
import re
from itertools import combinations

from .cards import NUM_COMBOS, RANKS, SUITS, card_to_index, combo_to_index

_CLASS = re.compile(r"^([2-9TJQKA])([2-9TJQKA])([so]?)$")
_ONE_COMBO = re.compile(r"^[2-9TJQKA][cdhs][2-9TJQKA][cdhs]$")


def _class_combos(hi: int, lo: int, kind: str) -> list[int]:
    """Combo indices of a class; hi/lo are rank indices; kind in '', 's', 'o'."""
    out: list[int] = []
    if hi == lo:
        for s1, s2 in combinations(range(4), 2):
            out.append(combo_to_index((hi * 4 + s1, lo * 4 + s2)))
        return out
    for s1 in range(4):
        for s2 in range(4):
            if kind == "s" and s1 != s2:
                continue
            if kind == "o" and s1 == s2:
                continue
            out.append(combo_to_index((hi * 4 + s1, lo * 4 + s2)))
    return out


def _parse_class(text: str) -> tuple[int, int, str]:
    m = _CLASS.match(text)
    if not m:
        raise ValueError(f"invalid hand class {text!r}")
    hi, lo = RANKS.index(m.group(1)), RANKS.index(m.group(2))
    kind = m.group(3)
    if hi < lo:
        raise ValueError(f"higher rank must come first: {text!r}")
    if hi == lo and kind:
        raise ValueError(f"pairs take no suffix: {text!r}")
    return hi, lo, kind


def _expand_spec(spec: str) -> list[int]:
    if _ONE_COMBO.match(spec):
        return [combo_to_index(spec)]
    if "-" in spec:
        left, right = spec.split("-", 1)
        h1, l1, k1 = _parse_class(left)
        h2, l2, k2 = _parse_class(right)
        if k1 != k2:
            raise ValueError(f"mixed suit kinds in {spec!r}")
        if h1 == l1 and h2 == l2:
            a, b = sorted((h1, h2))
            pairs = [(r, r, "") for r in range(a, b + 1)]
        elif h1 != l1 and h2 != l2 and h1 == h2:
            a, b = sorted((l1, l2))
            pairs = [(h1, r, k1) for r in range(a, b + 1)]
        elif h1 != l1 and h2 != l2 and h1 - l1 == h2 - l2:
            a, b = sorted((h1, h2))
            gap = h1 - l1
            pairs = [(r, r - gap, k1) for r in range(a, b + 1)]
        else:
            raise ValueError(f"invalid range {spec!r}")
        return [c for h, l, k in pairs for c in _class_combos(h, l, k)]
    if spec.endswith("+"):
        hi, lo, kind = _parse_class(spec[:-1])
        if hi == lo:
            return [c for r in range(hi, 13) for c in _class_combos(r, r, "")]
        return [c for r in range(lo, hi) for c in _class_combos(hi, r, kind)]
    hi, lo, kind = _parse_class(spec)
    return _class_combos(hi, lo, kind)


def parse_range(text: str) -> list[float]:
    """Range text -> list of 1326 floats."""
    weights = [0.0] * NUM_COMBOS
    if text.strip() == "":
        return weights
    for token in text.split(","):
        token = token.strip()
        if not token:
            raise ValueError("empty token in range")
        spec, _, w = token.partition(":")
        weight = float(w) if w else 1.0
        if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
            raise ValueError(f"weight out of [0, 1]: {token!r}")
        for idx in _expand_spec(spec):
            weights[idx] = weight
    return weights


def _fmt(w: float) -> str:
    return "" if w == 1.0 else ":" + repr(float(w))


def range_to_text(weights: list[float]) -> str:
    """1326-vector -> canonical text. Parsing it gives back the same vector."""
    if len(weights) != NUM_COMBOS:
        raise ValueError("a range has 1326 weights")
    tokens: list[str] = []
    seen: set[int] = set()
    for hi in range(12, -1, -1):
        for lo in range(hi, -1, -1):
            kinds = [""] if hi == lo else ["s", "o"]
            for kind in kinds:
                idxs = _class_combos(hi, lo, kind)
                seen.update(idxs)
                ws = {weights[i] for i in idxs}
                name = RANKS[hi] + RANKS[lo] + kind
                if len(ws) == 1:
                    w = ws.pop()
                    if w > 0:
                        tokens.append(name + _fmt(w))
                else:
                    from .cards import index_to_combo
                    tokens.extend(index_to_combo(i) + _fmt(weights[i]) for i in idxs if weights[i] > 0)
    assert len(seen) == NUM_COMBOS
    return ",".join(tokens)


def blocked_by_board(weights: list[float], board: list[str]) -> list[float]:
    """Zero the weights of combos that use a board card."""
    from .cards import index_to_cards
    dead = {card_to_index(c) for c in board}
    return [0.0 if set(index_to_cards(i)) & dead else w for i, w in enumerate(weights)]
