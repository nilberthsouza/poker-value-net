"""River shards whose RANGES come from solved turn equilibria (what a depth-limited search feeds the net).

python -m datagen.generate_eq --out data/river_eq --n 40000 --seed 7 --engine <exe>

Per turn spot: solve turn+river (single turn bet size, no raises), then build river spots at the end of
the turn for two lines (bet-call, check-check) with ranges = range * equilibrium reach, for a few river
cards each. Same shard format as datagen.generate; resumable the same way. Spots of one turn spot share a
4-card board, and `model.data.split_by_board` keys on those 4 cards, so they never cross sets.
"""
from __future__ import annotations

import os as _os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

from adapters.gto_advisor import EngineSolver, solve_turn_ranges
from poker_notation import SPEC_VERSION, card_to_index, index_to_card, index_to_cards
from .generate import shard_arrays
from .sampling import SIZE_MENUS, STRATUM_NAMES, board_stratum, sample_spot

BET_FRACS = (0.33, 0.5, 0.66, 1.0)
CARDS_PER_LINE = 6
_CARDS = None


def _blocked(card: int) -> np.ndarray:
    global _CARDS
    if _CARDS is None:
        _CARDS = [set(index_to_cards(i)) for i in range(1326)]
    return np.array([card in c for c in _CARDS])


def _line_spots(rng: random.Random, turn: dict, sol: dict) -> list[dict]:
    spots = []
    bet = sol["bet"]
    w_oop, w_ip = np.asarray(turn["range_oop"]), np.asarray(turn["range_ip"])
    lines = [("check_check", turn["pot"], turn["stacks_effective"],
              w_oop * np.asarray(sol["p_check"]), w_ip * np.asarray(sol["p_ip_check"]))]
    if turn["stacks_effective"] >= 1.3 * bet:
        lines.append(("bet_call", turn["pot"] + 2 * bet, turn["stacks_effective"] - bet,
                      w_oop * np.asarray(sol["p_bet"]), w_ip * np.asarray(sol["p_call"])))
    used = {card_to_index(c) for c in turn["board"]}
    for name, pot, stack, ro, ri in lines:
        if not (0.5 <= stack / pot <= 10) or ro.max() <= 0 or ri.max() <= 0:
            continue
        ro, ri = ro / ro.max(), ri / ri.max()       # labels are scale invariant
        free = [c for c in range(52) if c not in used]
        for c in rng.sample(free, CARDS_PER_LINE):
            keep = ~_blocked(c)
            a, b = ro * keep, ri * keep
            if a.sum() < 1 or b.sum() < 1:
                continue
            spots.append({"schema_version": "1.0", "street": "river",
                          "board": turn["board"] + [index_to_card(c)], "pot": round(pot, 4),
                          "stacks_effective": round(stack, 4), "range_oop": a.tolist(), "range_ip": b.tolist(),
                          "bet_sizes": rng.choice(SIZE_MENUS), "to_act": "oop"})
    return spots


def make_shard(args: tuple) -> dict:
    out, shard, per_shard, seed, kw = args
    path = Path(out) / f"shard_{shard:05d}.npz"
    if path.exists():
        z = np.load(path)
        return {"shard": shard, "path": path.name, "n": int(z["pot"].shape[0]), "failed": -1, "resumed": True}
    rng = random.Random(f"eq-{seed}-{shard}")
    fracs = kw.get("fracs")
    solver = EngineSolver(**{k: v for k, v in kw.items() if k != "fracs"})
    rows, failed, t = [], 0, 0
    while len(rows) < per_shard:
        stratum = STRATUM_NAMES[(shard * 1000 + t) % len(STRATUM_NAMES)]
        t += 1
        turn = sample_spot(rng, stratum, "turn")
        f = rng.choice(fracs or BET_FRACS)
        turn["bet_sizes"] = [f]
        try:
            sol = solve_turn_ranges(kw["exe"], turn)
            if sol is None:
                failed += 1
                continue
            for sp in _line_spots(rng, turn, sol):
                if len(rows) >= per_shard:
                    break
                rows.append((sp, solver.solve(sp), board_stratum(sp["board"])))
        except Exception:
            failed += 1
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, schema_version=np.array(SPEC_VERSION), **shard_arrays(rows))
    os.replace(tmp, path)
    return {"shard": shard, "path": path.name, "n": len(rows), "failed": failed, "resumed": False}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--per-shard", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--engine", default=os.environ.get("GTOADVISOR_ENGINE"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fracs", type=float, nargs="+", default=None, help="turn bet fractions to sample (default 0.33 0.5 0.66 1.0)")
    a = ap.parse_args(argv)
    if not a.engine:
        ap.error("--engine or GTOADVISOR_ENGINE is required")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = {"exe": a.engine, "iterations": 1000, "target_pct": 0.5, "seed": a.seed, "threads": 1}
    mk = dict(kw, fracs=a.fracs)  # `fracs` is for make_shard only, not for EngineSolver
    jobs = [(str(out), s, a.per_shard, a.seed, mk) for s in range(-(-a.n // a.per_shard))]
    t0, res = time.time(), []
    with mp.Pool(a.workers) as pool:
        for r in pool.imap_unordered(make_shard, jobs):
            res.append(r)
            print(f"shard {r['shard']:5d} n={r['n']} failed={r['failed']}", flush=True)
    res.sort(key=lambda r: r["shard"])
    conv = sum(int(np.load(out / r["path"])["converged"].sum()) for r in res)
    man = {"schema_version": SPEC_VERSION, "street": "river", "source": "turn-equilibrium ranges", "seed": a.seed,
           "per_shard": a.per_shard, "requested": a.n, "spots": sum(r["n"] for r in res), "converged": conv,
           "shards": [{"file": r["path"], "n": r["n"]} for r in res]}
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    print(f"done: {man['spots']} spots, {conv} converged, {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
