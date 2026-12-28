"""Export a checkpoint to ONNX + TorchScript + model_card.json.

python -m export.export --ckpt runs/proto/best.pt --results runs/proto/results.json --out export/artifacts
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model.data import IN_DIM, N_SCALAR
from model.nets import build
from poker_notation import NUM_COMBOS, SPEC_VERSION, all_combos


def combos_hash() -> str:
    return hashlib.sha256("\n".join(all_combos()).encode()).hexdigest()


def load_model(ckpt: str) -> tuple[torch.nn.Module, dict]:
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    kw = dict(c["model_kw"])
    if c["kind"] == "resmlp":
        kw.setdefault("hand", False)  # checkpoints from before the hand features have no such field
    m = build(c["kind"], **kw)
    m.load_state_dict(c["state"])
    return m.eval(), c


def export(ckpt: str, out: str, results: str | None = None, dataset: dict | None = None,
           decision: dict | None = None) -> dict:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, c = load_model(ckpt)
    example = torch.zeros(2, IN_DIM)
    trace = getattr(torch.jit, "trace", None) or torch.jit._trace.trace  # TorchScript is deprecated
    ts = trace(model, example)
    ts.save(str(out_dir / "model.pt"))
    torch.onnx.export(model, (example,), str(out_dir / "model.onnx"), input_names=["features"],
                      output_names=["cfv"], dynamic_axes={"features": {0: "batch"}, "cfv": {0: "batch"}},
                      opset_version=17, dynamo=False)
    metrics = json.loads(Path(results).read_text()) if results else {}
    card = {
        "spec_version": SPEC_VERSION,
        "combo_order": {"rule": "index = hi*(hi-1)//2 + lo over card index rank*4+suit",
                        "sha256": combos_hash(), "table": "schemas/combos.json"},
        "architecture": {"kind": c["kind"], **c["model_kw"]},
        "inputs": [{"name": "features", "shape": ["batch", IN_DIM], "dtype": "float32",
                    "layout": f"[0:52] board multi-hot (card index); [52:{52+N_SCALAR}] scalars "
                              "[ln(pot)/4, ln(1+stack)/5, ln(max(spr,1e-3))/2, 1/(1+spr), n_bets/4, n_board_cards/5] "
                              "then 4 bet-size fractions (0 padded); then range_oop (1326) and range_ip (1326) "
                              "weights as in the spec; see export/infer.py spot_to_features"}],
        "outputs": [{"name": "cfv", "shape": ["batch", 2, NUM_COMBOS], "dtype": "float32",
                     "meaning": "[:,0] cfv_oop, [:,1] cfv_ip per combo, fractions of the pot; "
                                "ignore combos whose range weight is 0"}],
        "normalization": {"pot_unit": "bb", "values": "fraction of pot", "ranges": "weights, not normalised",
                          "street": "river only in this version"},
        "metrics": {k: metrics.get(k) for k in ("test", "hard", "val_best")},
        "training": {"seed": c["seed"], "best_epoch": c["epoch"], "n_train": metrics.get("n_train"),
                     "dataset": dataset or {}},
        "decision_impact": decision,
        "warning": "Approximates solver output; it is not a solver and not a guarantee of optimal play.",
    }
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=2))
    return card


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--results")
    ap.add_argument("--out", default="export/artifacts")
    ap.add_argument("--dataset-json", help="JSON file with dataset info (manifest) for the card")
    ap.add_argument("--decision-json", help="output of tools.decision_impact, stored in the card")
    a = ap.parse_args(argv)
    ds = json.loads(Path(a.dataset_json).read_text()) if a.dataset_json else None
    dec = json.loads(Path(a.decision_json).read_text()) if a.decision_json else None
    export(a.ckpt, a.out, a.results, ds, dec)
    print("exported to", a.out)


if __name__ == "__main__":
    main()
