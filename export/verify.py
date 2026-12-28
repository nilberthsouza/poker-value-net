"""Check that model.onnx (and model.pt) match the PyTorch model.

python -m export.verify --ckpt runs/proto/best.pt --dir export/artifacts [--data "data/.../shard_?????.npz"]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .export import combos_hash, load_model
from .infer import run_chunked
from model.data import features, load_shards

TOL = 1e-4  # max absolute difference allowed, in fractions of the pot


def verify(ckpt: str, directory: str, data: list[str] | None = None, n: int = 16) -> dict:
    d = Path(directory)
    model, _ = load_model(ckpt)
    card = json.loads((d / "model_card.json").read_text())
    if card["combo_order"]["sha256"] != combos_hash():
        raise SystemExit("combo order hash mismatch")
    if data:
        ds = load_shards(data, limit=n)
        x = features(ds.board, ds.pot, ds.stack, ds.bets, ds.w_oop, ds.w_ip)
    else:
        x = torch.rand(n, card["inputs"][0]["shape"][1])
    with torch.no_grad():
        ref = model(x).numpy()
    sess = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_out = run_chunked(sess, x.numpy())
    load = getattr(torch.jit, "load", None) or torch.jit._serialization.load
    ts = load(str(d / "model.pt"))
    with torch.no_grad():
        ts_out = np.concatenate([ts(x[i: i + 1]).numpy() for i in range(len(x))])  # traced model has no blocks
    res = {"onnx_max_abs_diff": float(np.abs(onnx_out - ref).max()),
           "torchscript_max_abs_diff": float(np.abs(ts_out - ref).max()), "tolerance": TOL, "n": int(len(x))}
    res["ok"] = res["onnx_max_abs_diff"] <= TOL and res["torchscript_max_abs_diff"] <= TOL
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dir", default="export/artifacts")
    ap.add_argument("--data", nargs="*")
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args(argv)
    r = verify(a.ckpt, a.dir, a.data or None, a.n)
    print(json.dumps(r, indent=2))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
