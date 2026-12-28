"""Generate (spot, label) shards with a solver.

python -m datagen.generate --out data/river_smoke --n 5000 --seed 0 --engine <path-to-engine-exe>

Reproducible: spot k of shard s is drawn from random.Random((seed, s)); resumable: finished shards
(`shard_00003.npz`) are skipped. Spots whose solve fails are skipped and counted; spots that did not
converge are kept with converged = False.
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

from poker_notation import NUM_COMBOS, SPEC_VERSION
from .sampling import STRATUM_NAMES, sample_spot
from .solver import make_solver

MAX_SIZES = 4
STREET_ID = {"flop": 0, "turn": 1, "river": 2}


def shard_arrays(rows: list[tuple[dict, dict, str]]) -> dict:
    n = len(rows)
    a = {k: np.zeros((n, NUM_COMBOS), np.float32) for k in ("range_oop", "range_ip", "cfv_oop", "cfv_ip")}
    board = np.full((n, 5), -1, np.int8)
    bets = np.full((n, MAX_SIZES), np.nan, np.float32)
    meta = {k: np.zeros(n, np.float32) for k in ("pot", "stacks_effective", "exploitability_pct_pot")}
    meta["iterations"] = np.zeros(n, np.int32)
    meta["converged"] = np.zeros(n, bool)
    meta["street"] = np.zeros(n, np.int8)
    from poker_notation import card_to_index
    strata = []
    for i, (spot, label, stratum) in enumerate(rows):
        for k in ("range_oop", "range_ip"):
            a[k][i] = spot[k]
        for k in ("cfv_oop", "cfv_ip"):
            a[k][i] = label[k]
        board[i, : len(spot["board"])] = [card_to_index(c) for c in spot["board"]]
        bets[i, : len(spot["bet_sizes"])] = spot["bet_sizes"]
        meta["pot"][i], meta["stacks_effective"][i] = spot["pot"], spot["stacks_effective"]
        sm = label["solver_meta"]
        meta["exploitability_pct_pot"][i] = sm["exploitability_pct_pot"]
        meta["iterations"][i], meta["converged"][i] = sm["iterations"], sm["converged"]
        meta["street"][i] = STREET_ID[spot["street"]]
        strata.append(stratum)
    ver = np.array(rows[0][1]["solver_meta"]["version"] if rows else "none")
    return {"solver_version": ver, "board": board, "bet_sizes": bets, "stratum": np.array(strata), **a, **meta}


def make_shard(args: tuple) -> dict:
    out, shard, per_shard, seed, street, solver_name, solver_kw, spr = args
    path = Path(out) / f"shard_{shard:05d}.npz"
    if path.exists():
        z = np.load(path)
        return {"shard": shard, "path": path.name, "n": int(z["pot"].shape[0]), "skipped_failed": -1,
                "resumed": True}
    rng = random.Random(f"{seed}-{shard}")
    solver = make_solver(solver_name, **solver_kw)
    rows, failed = [], 0
    for k in range(per_shard):
        stratum = STRATUM_NAMES[(shard * per_shard + k) % len(STRATUM_NAMES)]
        spot = sample_spot(rng, stratum, street, spr)
        try:
            rows.append((spot, solver.solve(spot), stratum))
        except Exception as e:  # solver failure: count it, keep going
            failed += 1
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, schema_version=np.array(SPEC_VERSION), **shard_arrays(rows))
    os.replace(tmp, path)
    return {"shard": shard, "path": path.name, "n": len(rows), "skipped_failed": failed, "resumed": False}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5000, help="spots requested")
    ap.add_argument("--per-shard", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--street", default="river", choices=["river"])  # turn and flop later
    ap.add_argument("--solver", default="engine")
    ap.add_argument("--engine", default=os.environ.get("GTOADVISOR_ENGINE"))
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--target-pct", type=float, default=0.5)
    ap.add_argument("--spr-min", type=float, default=0.5)
    ap.add_argument("--spr-max", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) - 1)), help="parallel workers; each solve can use hundreds of MB")
    a = ap.parse_args(argv)
    if a.solver == "engine" and not a.engine:
        ap.error("--engine or GTOADVISOR_ENGINE is required")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_shards = -(-a.n // a.per_shard)
    kw = {"exe": a.engine, "iterations": a.iterations, "target_pct": a.target_pct, "seed": a.seed, "threads": 1}
    jobs = [(str(out), s, a.per_shard, a.seed, a.street, a.solver, kw, (a.spr_min, a.spr_max))
            for s in range(n_shards)]
    t0 = time.time()
    results = []
    with mp.Pool(a.workers) as pool:
        for r in pool.imap_unordered(make_shard, jobs):
            results.append(r)
            print(f"shard {r['shard']:5d} n={r['n']} failed={r['skipped_failed']} "
                  f"{'(resumed)' if r['resumed'] else ''}", flush=True)
    results.sort(key=lambda r: r["shard"])
    zs = [np.load(out / r["path"]) for r in results if r["n"]]
    solver_version = str(zs[0]["solver_version"]) if zs else "none"
    conv = sum(int(np.load(out / r["path"])["converged"].sum()) for r in results)
    manifest = {
        "schema_version": SPEC_VERSION, "street": a.street, "seed": a.seed, "solver": a.solver,
        "solver_version": solver_version, "iterations_max": a.iterations, "target_exploitability_pct_pot": a.target_pct,
        "spr_range": [a.spr_min, a.spr_max], "per_shard": a.per_shard, "requested": a.n,
        "spots": sum(r["n"] for r in results), "converged": conv,
        "failed": sum(max(r["skipped_failed"], 0) for r in results),
        "shards": [{"file": r["path"], "n": r["n"]} for r in results],
        "strata": STRATUM_NAMES,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"done: {manifest['spots']} spots, {conv} converged, {manifest['failed']} failed, "
          f"{time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
