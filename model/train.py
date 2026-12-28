"""Training loop, metrics and learning curve for the value network."""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from poker_notation import NUM_COMBOS
from .data import Data, augment, features
from .nets import build


DEVICE = torch.device(os.environ.get("VALUENET_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))


def seed_all(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def weighted_huber(pred, target, w_oop, w_ip, delta: float = 0.05, zero_sum: float = 0.0):
    """Huber on cfv, weighted by range weight (weight 0 contributes nothing). pred (n,2,1326).

    zero_sum > 0 adds zero_sum * mean((range-weighted mean cfv of OOP + of IP - 1)^2): the two players share one
    pot, so their expected values must add up to 1 (measured on the data: 1.001, std 0.013).
    """
    w = torch.stack([w_oop, w_ip], 1)
    err = torch.nn.functional.huber_loss(pred, target, reduction="none", delta=delta)
    loss = (err * w).sum() / w.sum().clamp_min(1e-9)
    if zero_sum > 0:
        mean_cfv = (pred * w).sum(2) / w.sum(2).clamp_min(1e-9)                   # (n, 2)
        loss = loss + zero_sum * ((mean_cfv.sum(1) - 1.0) ** 2).mean()
    return loss


def batch_tensors(d: Data, idx, aug_rng=None):
    b, wo, wi = d.board[idx], d.w_oop[idx], d.w_ip[idx]
    co, ci = d.cfv_oop[idx], d.cfv_ip[idx]
    if aug_rng is not None:
        b, wo, wi, co, ci = augment(b, wo, wi, co, ci, aug_rng)
    x = features(b, d.pot[idx], d.stack[idx], d.bets[idx], wo, wi)
    y = torch.from_numpy(np.stack([co, ci], 1))
    return x, y, torch.from_numpy(wo), torch.from_numpy(wi)


@torch.no_grad()
def predict(model, d: Data, idx, bs: int = 256) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for s in range(0, len(idx), bs):
        x, *_ = batch_tensors(d, idx[s: s + bs])
        out.append(model(x.to(dev)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2, NUM_COMBOS), np.float32)


def evaluate(model, d: Data, idx) -> dict:
    """Weighted mean absolute error of the cfv in % of the pot, overall and per stratum."""
    pred = predict(model, d, idx)
    tgt = np.stack([d.cfv_oop[idx], d.cfv_ip[idx]], 1)
    w = np.stack([d.w_oop[idx], d.w_ip[idx]], 1)
    abs_err = np.abs(pred - tgt) * w
    per_spot = abs_err.sum((1, 2)) / np.maximum(w.sum((1, 2)), 1e-9)
    out = {"wmae_pct_pot": float(100 * abs_err.sum() / w.sum()), "n": int(len(idx))}
    sq = ((pred - tgt) ** 2 * w).sum() / w.sum()
    out["wrmse_pct_pot"] = float(100 * np.sqrt(sq))
    strata = {}
    for s in np.unique(d.stratum[idx]):
        m = d.stratum[idx] == s
        strata[str(s)] = float(100 * per_spot[m].mean())
    out["by_stratum"] = strata
    return out


def train(d: Data, split: dict, kind: str = "resmlp", model_kw: dict | None = None, epochs: int = 30,
          bs: int = 64, lr: float = 1e-3, wd: float = 1e-4, patience: int = 6, seed: int = 0,
          frac: float = 1.0, augment_suits: bool = True, zero_sum: float = 0.0, ckpt: str | None = None, log=print) -> dict:
    seed_all(seed)
    model_kw = dict(model_kw or {})
    if kind == "resmlp":
        model_kw.setdefault("hand", True)
    rng = np.random.default_rng(seed)
    tr = split["train"]
    if frac < 1.0:
        tr = rng.permutation(tr)[: max(bs, int(len(tr) * frac))]
    model = build(kind, **(model_kw or {})).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * max(1, len(tr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        order = rng.permutation(tr)
        tot, nb = 0.0, 0
        for s in range(0, len(order) - bs + 1, bs):
            x, y, wo, wi = batch_tensors(d, order[s: s + bs], rng if augment_suits else None)
            x, y, wo, wi = (t.to(DEVICE, non_blocking=True) for t in (x, y, wo, wi))
            loss = weighted_huber(model(x), y, wo, wi, zero_sum=zero_sum)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < steps - 1:
                sched.step()
            tot += loss.item(); nb += 1
        val = evaluate(model, d, split["val"])
        hist.append({"epoch": ep + 1, "train_loss": tot / max(nb, 1), "val_wmae_pct_pot": val["wmae_pct_pot"]})
        log(f"[{kind} {frac:.0%}] epoch {ep+1:2d} loss {tot/max(nb,1):.5f} val wMAE {val['wmae_pct_pot']:.3f}% pot "
            f"({time.time()-t0:.0f}s)")
        if val["wmae_pct_pot"] < best - 1e-4:
            best, bad = val["wmae_pct_pot"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ckpt:
                Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state": best_state, "kind": kind, "model_kw": model_kw or {}, "seed": seed,
                            "val_wmae_pct_pot": best, "epoch": ep + 1}, ckpt)
        else:
            bad += 1
            if bad >= patience:
                log("early stopping")
                break
    model.load_state_dict(best_state)
    model.cpu()    # callers (export, notebooks) work on CPU; predict() moves batches back as needed
    return {"model": model, "history": hist, "best_val": best, "seconds": time.time() - t0,
            "n_train": int(len(tr)), "params": sum(p.numel() for p in model.parameters())}


def learning_curve(d: Data, split: dict, fracs=(0.1, 0.25, 0.5, 1.0), **kw) -> list[dict]:
    rows = []
    for f in fracs:
        r = train(d, split, frac=f, **kw)
        rows.append({"frac": f, "n_train": r["n_train"], "val_wmae_pct_pot": r["best_val"],
                     "test_wmae_pct_pot": evaluate(r["model"], d, split["test"])["wmae_pct_pot"]})
    return rows
