"""Solve a few turn (or flop) spots with the engine and report time, memory and output size.

Usage: python -m tools.turn_solve_probe --engine <exe> --n 3 --iterations 400 --threads 2
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

from adapters.gto_advisor import run_engine, spot_to_request
from datagen.sampling import STRATUM_NAMES, sample_spot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=os.environ.get("GTOADVISOR_ENGINE"))
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--iterations", type=int, default=400)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--street", default="turn", choices=["turn", "flop"])
    ap.add_argument("--mem-mb", type=int, default=4000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    for k in range(a.n):
        spot = sample_spot(rng, rng.choice(STRATUM_NAMES), street=a.street)
        req = spot_to_request(spot, iterations=a.iterations, seed=1, target_pct=None, batch_size=50,
                              threads=a.threads, memory_budget_mb=a.mem_mb)
        t = time.time()
        try:
            res = run_engine(a.engine, req, timeout=1800, retries=0)
        except Exception as e:  # report and go on
            rows.append({"spot": k, "board": spot["board"], "error": str(e)[:200]})
            continue
        dt = time.time() - t
        try:
            import resource
            peak_mb = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)
        except ImportError:
            peak_mb = None
        meta = res["metadata"]
        rows.append({"spot": k, "board": spot["board"], "pot": spot["pot"], "stack": spot["stacks_effective"],
                     "street": a.street, "seconds": round(dt, 1), "peak_rss_mb_so_far": peak_mb, "cpu": os.cpu_count(), "iterations": meta["iterations"],
                     "exploitability_pct_pot": meta["convergence"]["exploitability_percent_pot"],
                     "result_json_bytes": len(json.dumps(res["strategies"])),
                     "meta_keys": sorted(meta.keys())})
        print(rows[-1], flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
