"""Decision-level impact of the value net's error (option B).

For random TURN spots, IP faces a bet from OOP. The engine solves turn+river and gives, per IP
hand, the true value of calling (`ev_call`, relative to folding = 0) and the equilibrium ranges
at the end of the turn (OOP bet range, IP call range). The net replaces the river subtree: for
every river card it predicts IP's cfv from those ranges, and V_net(h) = mean_card cfv*pot' - bet.
We then compare the call/fold decision taken with V_net against the one taken with the true value.

    python -m tools.decision_impact --model export/artifacts/model.onnx --n 200 --out runs/decision
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from adapters.gto_advisor import EngineError, default_engine_path, solve_turn_ranges
from datagen.sampling import STRATA, sample_spot
from export.infer import run_chunked, spot_to_features
from poker_notation import combo_to_index, index_to_cards, card_to_index

BET_FRACS = (0.33, 0.5, 0.66, 1.0)
_CARDS = [set(index_to_cards(i)) for i in range(1326)]


def solve_turn(exe: str, spot: dict) -> dict | None:
    sol = None
    for attempt in range(4):          # the engine can die when the machine runs out of memory: wait and retry
        try:
            sol = solve_turn_ranges(exe, spot)
            break
        except EngineError:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    if sol is None:
        return None
    return {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in sol.items()}


def net_call_value(session, spot: dict, sol: dict) -> np.ndarray:
    """V_net(h) = mean over river cards of cfv_ip(h) * pot' - bet, from the equilibrium ranges."""
    bet = sol["bet"]
    pot2, stack2 = spot["pot"] + 2 * bet, spot["stacks_effective"] - bet
    oop = np.asarray(spot["range_oop"]) * sol["p_bet"]
    ip = np.asarray(spot["range_ip"]) * sol["p_call"]
    oop, ip = oop / max(oop.max(), 1e-12), ip / max(ip.max(), 1e-12)   # the labels are scale invariant
    board = set(card_to_index(c) for c in spot["board"])
    cards = [c for c in range(52) if c not in board]
    feats, masks = [], []
    for c in cards:
        keep = np.array([c not in _CARDS[i] for i in range(1326)], np.float32)
        feats.append(spot_to_features({"board": spot["board"] + [_card_name(c)], "pot": pot2,
                                       "stacks_effective": stack2, "bet_sizes": spot["bet_sizes"],
                                       "range_oop": (oop * keep).tolist(), "range_ip": (ip * keep).tolist()}))
        masks.append(keep)
    out = run_chunked(session, np.concatenate(feats))[:, 1, :]     # (cards, 1326) cfv_ip
    masks = np.stack(masks)
    v = (out * masks).sum(0) / np.maximum(masks.sum(0), 1)
    return v * pot2 - bet


def _card_name(c: int) -> str:
    return "23456789TJQKA"[c // 4] + "cdhs"[c % 4]


def metrics(rows: list[dict]) -> dict:
    agree = reg = reg_call = reg_fold = err = w_all = pot_w = 0.0
    for r in rows:
        w, t, v, pot = r["w"], r["true"], r["net"], r["pot"]
        best = np.maximum(t, 0.0)
        taken = np.where(v > 0, t, 0.0)
        agree += (w * ((t > 0) == (v > 0))).sum()
        reg += (w * (best - taken)).sum() / pot
        reg_call += (w * (best - t)).sum() / pot       # policy: always call
        reg_fold += (w * best).sum() / pot             # policy: always fold
        err += (w * np.abs(v - t)).sum() / pot
        w_all += w.sum()
    return {"decision_agreement": agree / w_all, "regret_pct_pot": 100 * reg / w_all,
            "always_call_regret_pct_pot": 100 * reg_call / w_all,
            "always_fold_regret_pct_pot": 100 * reg_fold / w_all,
            "call_value_mae_pct_pot": 100 * err / w_all}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="export/artifacts/model.onnx")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default="runs/decision")
    a = ap.parse_args(argv)
    import onnxruntime as ort
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    exe, rng = default_engine_path(), random.Random(a.seed)
    rows, per, tried = [], [], 0
    while len(rows) < a.n and tried < a.n * 6:
        tried += 1
        spot = sample_spot(rng, rng.choice(list(STRATA)), "turn")
        f = rng.choice(BET_FRACS)
        spot["bet_sizes"] = [f]
        b = f * spot["pot"]
        spr2 = (spot["stacks_effective"] - b) / (spot["pot"] + 2 * b)
        if spot["stacks_effective"] < 1.3 * b or not (0.5 <= spr2 <= 10):   # inside the net's training range
            continue
        sol = solve_turn(exe, spot)
        if sol is None:
            continue
        w = np.asarray(spot["range_ip"], dtype=float)   # IP hands that reach the decision
        if w.sum() <= 0:
            continue
        v = None
        for attempt in range(4):      # same for the network: a starved machine can fail small allocations
            try:
                v = net_call_value(sess, spot, sol)
                break
            except (MemoryError, RuntimeError):
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
        rows.append({"w": w, "true": sol["ev_call"], "net": v, "pot": spot["pot"]})
        per.append({"stratum": _stratum(spot), "frac": f, "spr_after": spr2})
        if len(rows) % 20 == 0:
            print(len(rows), json.dumps(metrics(rows)), flush=True)
    res = {"n_spots": len(rows), "overall": metrics(rows), "by_bet_fraction": {}, "by_spr_after": {}}
    for f in BET_FRACS:
        sel = [r for r, p in zip(rows, per) if p["frac"] == f]
        if sel:
            res["by_bet_fraction"][str(f)] = {"n": len(sel), **metrics(sel)}
    for name, lo, hi in (("<1.5", 0, 1.5), ("1.5-4", 1.5, 4), (">4", 4, 99)):
        sel = [r for r, p in zip(rows, per) if lo <= p["spr_after"] < hi]
        if sel:
            res["by_spr_after"][name] = {"n": len(sel), **metrics(sel)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "decision_impact.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def _stratum(spot):
    from datagen.sampling import board_stratum
    return board_stratum(spot["board"])


if __name__ == "__main__":
    main()
