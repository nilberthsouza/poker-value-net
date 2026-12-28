"""Loading shards, board-level split, features and suit augmentation."""
from __future__ import annotations

import glob
import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from poker_notation import NUM_COMBOS
from poker_notation.isomorphism import SUIT_PERMUTATIONS, combo_permutation, permute_card

RARE_STRATA = ("four_or_five_flush", "two_pair_or_trips")
N_BET = 4
N_SCALAR = 6 + N_BET  # log pot, log stack, log spr, 1/(1+spr), n_bets/4, n_cards/5, bet sizes
IN_DIM = 52 + N_SCALAR + 2 * NUM_COMBOS
OUT_DIM = 2 * NUM_COMBOS


@dataclass
class Data:
    board: np.ndarray       # (n, 5) int8, -1 padded
    pot: np.ndarray
    stack: np.ndarray
    bets: np.ndarray        # (n, 4) nan padded
    w_oop: np.ndarray       # (n, 1326) float32
    w_ip: np.ndarray
    cfv_oop: np.ndarray
    cfv_ip: np.ndarray
    stratum: np.ndarray
    expl: np.ndarray
    converged: np.ndarray

    def __len__(self): return len(self.pot)

    def take(self, idx) -> "Data":
        return Data(*(getattr(self, f)[idx] for f in self.__dataclass_fields__))


def load_shards(patterns: list[str], only_converged: bool = True, limit: int | None = None) -> Data:
    files = sorted(f for p in patterns for f in glob.glob(p))
    if not files:
        raise FileNotFoundError(f"no shards match {patterns}")
    parts = {k: [] for k in ("board", "pot", "stacks_effective", "bet_sizes", "range_oop", "range_ip", "cfv_oop",
                             "cfv_ip", "stratum", "exploitability_pct_pot", "converged")}
    total = 0
    for f in files:
        z = np.load(f)
        if str(z["schema_version"]).split(".")[0] != "1":
            raise ValueError(f"{f}: unsupported schema_version {z['schema_version']}")
        for k in parts:
            parts[k].append(z[k])
        total += len(z["pot"])
        if limit and total >= limit:
            break
    c = {}
    for k in list(parts):  # one key at a time, freeing the pieces, to keep peak RAM low
        c[k] = np.concatenate(parts.pop(k))
    d = Data(c["board"], c["pot"], c["stacks_effective"], c["bet_sizes"], c["range_oop"], c["range_ip"],
             c["cfv_oop"], c["cfv_ip"], c["stratum"], c["exploitability_pct_pot"], c["converged"])
    if only_converged and not d.converged.all():
        d = d.take(d.converged)
    return d.take(slice(0, limit)) if limit and len(d) > limit else d


def board_key(board_row: np.ndarray) -> tuple:
    """Canonical key of a board up to suit renaming (river: 5 cards, any length works)."""
    cards = [int(c) for c in board_row if c >= 0]
    return min(tuple(sorted(permute_card(c, p) for c in cards)) for p in SUIT_PERMUTATIONS)


def split_by_board(d: Data, seed: int = 0, fractions=(0.8, 0.1, 0.1), key_cards: int = 4) -> dict[str, np.ndarray]:
    """Index arrays for train / val / test / hard. A board (up to suit isomorphism) is in one set only.

    `hard`: spots with extreme SPR (<0.75 or >8) on boards of rare textures. Every spot of those
    boards, in any SPR, is removed from train/val/test, so the hard set is out of distribution.

    The key is the board up to suit renaming, taken over its first `key_cards` (4) cards: river spots that
    share a turn board (e.g. generated from one turn solve) stay in one set, so ranges never leak.
    """
    keys = [board_key(b[:key_cards]) for b in d.board]
    spr = d.stack / d.pot
    rare = np.isin(d.stratum, RARE_STRATA)
    hard_boards = {k for k, r, s in zip(keys, rare, spr) if r and (s < 0.75 or s > 8)}
    out = {"train": [], "val": [], "test": [], "hard": []}
    for i, k in enumerate(keys):
        if k in hard_boards:
            if rare[i] and (spr[i] < 0.75 or spr[i] > 8):
                out["hard"].append(i)
            continue
        h = int(hashlib.sha256(f"{seed}:{k}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        name = "train" if h < fractions[0] else "val" if h < fractions[0] + fractions[1] else "test"
        out[name].append(i)
    return {k: np.array(v, dtype=np.int64) for k, v in out.items()}


def features(board, pot, stack, bets, w_oop, w_ip) -> torch.Tensor:
    """Batch of numpy arrays -> (n, IN_DIM) float32."""
    n = len(pot)
    bm = np.zeros((n, 52), np.float32)
    for j in range(board.shape[1]):
        ok = board[:, j] >= 0
        bm[np.where(ok)[0], board[ok, j]] = 1.0
    spr = stack / pot
    nb = np.nan_to_num(bets, nan=0.0)
    sc = np.stack([np.log(pot) / 4, np.log1p(stack) / 5, np.log(np.maximum(spr, 1e-3)) / 2, 1 / (1 + spr),
                   (~np.isnan(bets)).sum(1) / 4, bm.sum(1) / 5], 1).astype(np.float32)
    x = np.concatenate([bm, sc, nb.astype(np.float32), w_oop, w_ip], 1)
    return torch.from_numpy(x)


_INV = None


def _inverse_tables() -> np.ndarray:
    global _INV
    if _INV is None:
        _INV = np.stack([np.argsort(combo_permutation(p)) for p in SUIT_PERMUTATIONS])
    return _INV


def augment(board, w_oop, w_ip, cfv_oop, cfv_ip, rng: np.random.Generator):
    """Apply one random suit permutation to a batch (board, ranges and labels consistently)."""
    k = int(rng.integers(len(SUIT_PERMUTATIONS)))
    perm = SUIT_PERMUTATIONS[k]
    inv = _inverse_tables()[k]
    newb = board.copy()
    ok = board >= 0
    newb[ok] = [permute_card(int(c), perm) for c in board[ok]]
    return newb, w_oop[:, inv], w_ip[:, inv], cfv_oop[:, inv], cfv_ip[:, inv]
