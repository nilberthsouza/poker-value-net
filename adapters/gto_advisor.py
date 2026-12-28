"""Adapter between the neutral spec (docs/SPEC.md) and the gtoadvisor-engine CLI contract 1.0.

This is the only module that knows the engine's format. The engine is reached through its CLI
(one JSON request on stdin, NDJSON on stdout); no engine code is imported.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass

from poker_notation import NUM_COMBOS, combo_to_index, index_to_combo

OOP_POS, IP_POS = "BB", "BTN"


class EngineError(RuntimeError):
    pass


def _weights_to_engine(weights: list[float]) -> dict[str, float]:
    return {index_to_combo(i): float(w) for i, w in enumerate(weights) if w > 0}


def _street_cfg(bet_sizes: list[float]) -> dict:
    sizes = [[{"pot_fraction": float(f)} for f in bet_sizes], [{"pot_fraction": float(f)} for f in bet_sizes]]
    side = {"sizes": sizes, "max_aggressions": 2, "always_all_in": True,
            "all_in_stack_fraction": None}
    return {"oop": dict(side), "ip": dict(side), "allow_donk": True, "merge_tolerance": 0.0,
            "all_in_below_spr": 0.01}


def spot_to_request(spot: dict, *, iterations: int = 1000, seed: int = 1, target_pct: float | None = 0.5,
                    batch_size: int = 50, nodes: list[dict] | None = None, threads: int | None = None,
                    memory_budget_mb: int = 500) -> dict:
    """Spec spot -> engine `solve` request (heads-up, no rake)."""
    if spot["to_act"] != "oop":
        raise ValueError("version 1.0 supports to_act == 'oop' only")
    n_streets = {"flop": 3, "turn": 2, "river": 1}[spot["street"]]
    cfg = {
        "street": spot["street"], "board": list(spot["board"]),
        "oop_position": OOP_POS, "ip_position": IP_POS, "previous_aggressor": None,
        "streets": [_street_cfg(spot["bet_sizes"]) for _ in range(n_streets)],
        "ranges": {"oop": _weights_to_engine(spot["range_oop"]), "ip": _weights_to_engine(spot["range_ip"])},
        "max_nodes": 200000, "memory_budget_mb": memory_budget_mb,
        "iterations": iterations, "batch_size": batch_size, "seed": seed,
        "target_exploitability_percent_pot": target_pct,
        "nodes": nodes if nodes is not None else [{"path": [], "ev": True}],
    }
    if threads:
        cfg["threads"] = threads
    if target_pct is None:
        del cfg["target_exploitability_percent_pot"]
    return {"schema_version": "1.0", "operation": "solve",
            "game": {"variant": "NLHE", "format": "cash", "players": 2, "pot": spot["pot"],
                     "effective_stack": spot["stacks_effective"], "rake": {"percent": 0, "cap": None}},
            "configuration": cfg}


def run_engine(exe: str, request: dict, timeout: float = 120.0, retries: int = 1) -> dict:
    """Run the CLI; return the `result` message. Raises EngineError on an `error` message.

    A call that exceeds `timeout` seconds is killed and retried `retries` times, then fails.
    """
    for attempt in range(retries + 1):
        try:
            p = subprocess.run([exe], input=json.dumps(request), capture_output=True, text=True,
                               timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            if attempt == retries:
                raise EngineError(f"engine timed out after {timeout}s")
    result = None
    for line in p.stdout.splitlines():
        if not line.strip():
            continue
        m = json.loads(line)
        if m.get("type") == "error":
            raise EngineError(json.dumps(m.get("error", m))[:500])
        if m.get("type") == "result":
            result = m
    if result is None:
        raise EngineError(f"no result (exit {p.returncode}): {p.stderr[:300]}")
    return result


def _vec(d: dict, per_action: bool = False, n_actions: int = 0):
    out = [None] * NUM_COMBOS
    for k, v in d.items():
        out[combo_to_index(k)] = v
    return out


def _find(strategies: list[dict], path: list[str]) -> dict:
    for s in strategies:
        if s["path"] == path:
            return s
    raise EngineError(f"node {path} missing in result")


def result_to_label(result: dict, spot: dict, root_actions: list[str]) -> dict:
    """Engine result (nodes: root and one node per root action, all with ev) -> spec label.

    cfv_oop(h) = sum_a freq(a|h) ev_bb(a|h) / pot.
    cfv_ip(h)  = sum_a P(a|h) * sum_b freq_ip(b|h,a) ev_ip(b|h,a) / pot, where P(a|h) is OOP's
    probability of action a against the IP hand h (card removal included).
    """
    pot = float(spot["pot"])
    strat = result["strategies"]
    root = _find(strat, [])
    oop_freq = {combo_to_index(k): v for k, v in root["frequencies"].items()}
    oop_ev = {combo_to_index(k): v for k, v in root["ev_bb"].items()}
    cfv_oop = [0.0] * NUM_COMBOS
    for i, f in oop_freq.items():
        cfv_oop[i] = sum(fa * ea for fa, ea in zip(f, oop_ev[i])) / pot

    from poker_notation import index_to_cards
    cards = [set(index_to_cards(i)) for i in range(NUM_COMBOS)]
    w_oop = spot["range_oop"]
    # accumulate OOP action mass per IP combo
    ip_nodes = {a: _find(strat, [a]) for a in root_actions}
    ip_idx = {i for n in ip_nodes.values() for i in (combo_to_index(k) for k in n["frequencies"])}
    cfv_ip = [0.0] * NUM_COMBOS
    for j in ip_idx:
        mass = [0.0] * len(root_actions)
        for i, f in oop_freq.items():
            if cards[i] & cards[j]:
                continue
            for ai, fa in enumerate(f):
                mass[ai] += w_oop[i] * fa
        tot = sum(mass)
        if tot <= 0:
            continue
        v = 0.0
        for ai, a in enumerate(root_actions):
            node = ip_nodes[a]
            key = index_to_combo(j)
            fr = node["frequencies"].get(key) or node["frequencies"].get(key[2:] + key[:2])
            ev = node["ev_bb"].get(key) or node["ev_bb"].get(key[2:] + key[:2])
            if fr is None:
                continue
            v += (mass[ai] / tot) * sum(x * y for x, y in zip(fr, ev))
        cfv_ip[j] = v / pot

    meta = result["metadata"]
    conv = meta["convergence"]
    return {
        "schema_version": "1.0", "cfv_oop": cfv_oop, "cfv_ip": cfv_ip,
        "strategy_root": {"actions": root["actions"],
                          "frequencies": [[oop_freq.get(i, [0.0] * len(root["actions"]))[a]
                                           for i in range(NUM_COMBOS)] for a in range(len(root["actions"]))]},
        "solver_meta": {"name": "gtoadvisor-engine", "version": meta.get("algorithm_version", "unknown"),
                        "iterations": int(meta["iterations"]),
                        "exploitability_pct_pot": float(conv["exploitability_percent_pot"]),
                        "converged": conv["status"] == "converged"},
    }


@dataclass
class EngineSolver:
    """Solver backend: the engine CLI. `solve(spot) -> label` (see datagen/solver.py)."""
    exe: str
    iterations: int = 1000
    target_pct: float = 0.5
    seed: int = 1
    threads: int | None = 1

    def solve(self, spot: dict) -> dict:
        kw = dict(iterations=self.iterations, seed=self.seed, target_pct=self.target_pct, threads=self.threads)
        # probe: root actions of the tree for this spot (1 iteration, root only)
        probe = run_engine(self.exe, spot_to_request(spot, **{**kw, "iterations": 1, "target_pct": None,
                                                              "batch_size": 1}))
        actions = _find(probe["strategies"], [])["actions"]
        nodes = [{"path": [], "ev": True}] + [{"path": [a], "ev": True} for a in actions]
        res = run_engine(self.exe, spot_to_request(spot, nodes=nodes, **kw))
        return result_to_label(res, spot, actions)


def turn_request(spot: dict, **kw) -> dict:
    """Turn request whose turn street has a single bet size, no raises and no extra all-in
    (the river street keeps the full tree)."""
    r = spot_to_request(spot, threads=1, **kw)
    side = r["configuration"]["streets"][0]
    for s in ("oop", "ip"):
        side[s]["max_aggressions"] = 1
        side[s]["always_all_in"] = False
    return r


def solve_turn_ranges(exe: str, spot: dict, iterations: int = 1000, target_pct: float = 0.5) -> dict | None:
    """Solve a turn spot (single bet size) and return the equilibrium reach at the end of the turn.

    Returns per-combo arrays (length 1326): `p_bet` (OOP bets), `p_check` (OOP checks), `p_call`
    (IP calls the bet), `p_ip_check` (IP checks back after OOP checks), `ev_call` (IP's value of
    calling, relative to folding), plus `bet` (chips). None if the solve is not usable.
    """
    probe = run_engine(exe, turn_request(spot, iterations=1, target_pct=None, batch_size=1), timeout=300)
    actions = _find(probe["strategies"], [])["actions"]
    bets = [a for a in actions if a.startswith("bet")]
    if len(bets) != 1 or "check" not in actions:
        return None
    nodes = [{"path": [], "ev": True}, {"path": [bets[0]], "ev": True}, {"path": ["check"], "ev": False}]
    res = run_engine(exe, turn_request(spot, iterations=iterations, target_pct=target_pct, nodes=nodes),
                     timeout=600)
    if res["metadata"]["convergence"]["status"] != "converged":
        return None
    root, nb, nc = (_find(res["strategies"], p) for p in ([], [bets[0]], ["check"]))
    bi, ki = root["actions"].index(bets[0]), root["actions"].index("check")
    ci, ni = nb["actions"].index("call"), nc["actions"].index("check")
    z = lambda: [0.0] * NUM_COMBOS
    out = {k: z() for k in ("p_bet", "p_check", "p_call", "p_ip_check", "ev_call")}
    for k, f in root["frequencies"].items():
        i = combo_to_index(k)
        out["p_bet"][i], out["p_check"][i] = f[bi], f[ki]
    for k, f in nb["frequencies"].items():
        i = combo_to_index(k)
        out["p_call"][i], out["ev_call"][i] = f[ci], nb["ev_bb"][k][ci]
    for k, f in nc["frequencies"].items():
        out["p_ip_check"][combo_to_index(k)] = f[ni]
    out["bet"] = float(bets[0].split(":")[1])
    return out


def default_engine_path() -> str:
    env = os.environ.get("GTOADVISOR_ENGINE")
    if env:
        return env
    raise EngineError("set GTOADVISOR_ENGINE to the gtoadvisor-engine executable")
