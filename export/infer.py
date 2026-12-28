"""Spec spot -> model input, and ONNX inference. Needs numpy (+ onnxruntime to run the model)."""
from __future__ import annotations

import numpy as np

from poker_notation import card_to_index

N_BET = 4


def spot_to_features(spot: dict) -> np.ndarray:
    """One spec spot -> float32 array of shape (1, 2714). Mirrors model.data.features."""
    if len(spot["bet_sizes"]) > N_BET:
        raise ValueError(f"at most {N_BET} bet sizes")
    bm = np.zeros(52, np.float32)
    for c in spot["board"]:
        bm[card_to_index(c)] = 1.0
    pot, stack = float(spot["pot"]), float(spot["stacks_effective"])
    spr = stack / pot
    bets = np.zeros(N_BET, np.float32)
    bets[: len(spot["bet_sizes"])] = spot["bet_sizes"]
    sc = np.array([np.log(pot) / 4, np.log1p(stack) / 5, np.log(max(spr, 1e-3)) / 2, 1 / (1 + spr),
                   len(spot["bet_sizes"]) / 4, bm.sum() / 5], np.float32)
    x = np.concatenate([bm, sc, bets, np.asarray(spot["range_oop"], np.float32),
                        np.asarray(spot["range_ip"], np.float32)])
    return x[None, :]


def run_chunked(session, x: np.ndarray, chunk: int = 1) -> np.ndarray:
    """Run the ONNX model on (n, 2714) in small blocks: the hand-feature subgraph builds (n, 1326, 1326) tensors."""
    return np.concatenate([session.run(None, {"features": x[i: i + chunk]})[0] for i in range(0, len(x), chunk)])


def predict_cfv(session, spot: dict) -> dict:
    """onnxruntime session + spec spot -> {'cfv_oop': [...1326], 'cfv_ip': [...1326]} (fractions of pot)."""
    out = session.run(None, {"features": spot_to_features(spot)})[0][0]
    return {"cfv_oop": out[0].tolist(), "cfv_ip": out[1].tolist()}
