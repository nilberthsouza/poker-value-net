"""End-to-end experiments.

python -m model.run compare --data "data/river_smoke/shard_*.npz"
python -m model.run train   --data "data/river_proto/shard_*.npz" --out runs/proto
python -m model.run curve   --data "data/river_proto/shard_*.npz" --out runs/proto
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_shards, split_by_board
from .train import evaluate, learning_curve, train


def _load(a):
    d = load_shards(a.data, limit=a.limit)
    sp = split_by_board(d, seed=a.seed)
    print(f"{len(d)} spots; split " + ", ".join(f"{k}={len(v)}" for k, v in sp.items()), flush=True)
    return d, sp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compare", "train", "curve"])
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--kind", default="resmlp", choices=["resmlp", "attn", "combo"])
    ap.add_argument("--zero-sum", type=float, default=0.0, help="weight of the zero-sum auxiliary loss")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--subset", type=int, default=1500, help="train spots for `compare`")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d, sp = _load(a)
    if a.cmd == "compare":
        sp = {**sp, "train": sp["train"][: a.subset]}
        res = {}
        for kind in ("resmlp", "attn"):
            r = train(d, sp, kind=kind, epochs=a.epochs, seed=a.seed, patience=a.epochs)
            res[kind] = {"params": r["params"], "seconds": r["seconds"], "val": r["best_val"],
                         "test": evaluate(r["model"], d, sp["test"])["wmae_pct_pot"]}
        (out / "arch_compare.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
    elif a.cmd == "train":
        r = train(d, sp, kind=a.kind, epochs=a.epochs, seed=a.seed, bs=a.bs, zero_sum=a.zero_sum, ckpt=str(out / "best.pt"))
        res = {"test": evaluate(r["model"], d, sp["test"]), "hard": evaluate(r["model"], d, sp["hard"])
               if len(sp["hard"]) else None, "val_best": r["best_val"], "params": r["params"],
               "n_train": r["n_train"], "seconds": r["seconds"], "history": r["history"]}
        (out / "results.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
    else:
        rows = learning_curve(d, sp, kind=a.kind, epochs=a.epochs, seed=a.seed)
        (out / "learning_curve.json").write_text(json.dumps(rows, indent=2))
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
