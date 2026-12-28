"""Hand evaluator and per-combo features against slow independent references."""
import itertools

import numpy as np
import pytest
import torch

from model.data import N_SCALAR
from model.handeval import HandFeatures, hand_scores
from poker_notation import NUM_COMBOS, card_to_index, index_to_cards


def ref5(cards):
    """Independent 5-card evaluator: comparable tuple, larger is better."""
    ranks = sorted((c // 4 for c in cards), reverse=True)
    flush = len({c % 4 for c in cards}) == 1
    cnt = {r: ranks.count(r) for r in set(ranks)}
    groups = sorted(cnt, key=lambda r: (cnt[r], r), reverse=True)
    shape = sorted(cnt.values(), reverse=True)
    uniq = sorted(set(ranks), reverse=True)
    straight = len(uniq) == 5 and (uniq[0] - uniq[4] == 4 or uniq == [12, 3, 2, 1, 0])
    high = 3 if uniq == [12, 3, 2, 1, 0] else uniq[0]
    if straight and flush: return (8, high)
    if shape == [4, 1]: return (7, *groups)
    if shape == [3, 2]: return (6, *groups)
    if flush: return (5, *ranks)
    if straight: return (4, high)
    if shape == [3, 1, 1]: return (3, *groups)
    if shape == [2, 2, 1]: return (2, *groups)
    if shape == [2, 1, 1, 1]: return (1, *groups)
    return (0, *ranks)


def ref7(cards):
    return max(ref5(c) for c in itertools.combinations(cards, 5))


def test_known_hands():
    c = lambda s: [card_to_index(x) for x in s.split()]
    royal = hand_scores(torch.tensor([c("Ah Kh Qh Jh Th 2c 3d")]))
    quads = hand_scores(torch.tensor([c("9c 9d 9h 9s Ac 2c 3d")]))
    wheel = hand_scores(torch.tensor([c("Ah 2c 3d 4s 5h Kd Qc")]))
    six_high = hand_scores(torch.tensor([c("2h 3c 4d 5s 6h Kd Qc")]))
    assert royal > quads > six_high > wheel


def test_evaluator_matches_reference_ordering():
    rng = np.random.default_rng(0)
    hands = [rng.choice(52, 7, replace=False) for _ in range(3000)]
    # bias towards made hands: also add structured ones (many pairs, flushes)
    for _ in range(1500):
        r = rng.choice(13, 4, replace=False)
        cs = [r[0] * 4, r[0] * 4 + 1, r[1] * 4, r[1] * 4 + 2, r[2] * 4 + 1, r[3] * 4 + 3, int(rng.integers(52))]
        if len(set(cs)) == 7: hands.append(np.array(cs))
    for _ in range(800):
        s = rng.integers(4); rr = rng.choice(13, 5, replace=False)
        cs = [int(x) * 4 + s for x in rr] + [int(x) for x in rng.choice(52, 2, replace=False)]
        if len(set(cs)) == 7: hands.append(np.array(cs))
    sc = hand_scores(torch.tensor(np.stack(hands))).numpy()
    ref = [ref7(h.tolist()) for h in hands]
    order = np.argsort(sc, kind="stable")
    for a, b in zip(order[:-1], order[1:]):
        assert ref[a] <= ref[b], (hands[a], hands[b])          # never inverted
    for i in range(0, len(hands) - 1):
        assert (sc[i] == sc[i + 1]) == (ref[i] == ref[i + 1])  # ties agree


def _features(board, w_oop, w_ip):
    bm = np.zeros(52, np.float32); bm[[card_to_index(c) for c in board]] = 1
    x = np.concatenate([bm, np.zeros(N_SCALAR, np.float32), w_oop, w_ip])[None]
    return HandFeatures(N_SCALAR)(torch.from_numpy(x)).numpy().reshape(5, NUM_COMBOS)


def test_equity_matches_bruteforce():
    rng = np.random.default_rng(1)
    board = ["Ks", "7d", "7c", "2h", "Js"]
    bidx = {card_to_index(c) for c in board}
    w_oop = (rng.random(NUM_COMBOS) < 0.3) * rng.random(NUM_COMBOS)
    w_ip = (rng.random(NUM_COMBOS) < 0.2) * rng.random(NUM_COMBOS)
    f = _features(board, w_oop.astype(np.float32), w_ip.astype(np.float32))
    valid = [i for i in range(NUM_COMBOS) if not (set(index_to_cards(i)) & bidx)]
    sc = {i: ref7(list(index_to_cards(i)) + sorted(bidx)) for i in valid}
    for hero in rng.choice(valid, 4, replace=False):
        hc = set(index_to_cards(int(hero)))
        for col, w in ((1, w_oop), (2, w_ip)):
            num = den = 0.0
            for j in valid:
                if set(index_to_cards(j)) & hc: continue
                den += w[j]; num += w[j] * (1.0 if sc[hero] > sc[j] else 0.5 if sc[hero] == sc[j] else 0.0)
            assert f[col, hero] == pytest.approx(num / den, abs=1e-4)
        blocked = sum(w_oop[j] for j in valid if set(index_to_cards(j)) & hc) / w_oop[valid].sum()
        assert f[3, hero] == pytest.approx(blocked, abs=1e-4)
    # combos touching the board are zeroed; percentile is within [0, 1]
    bad = [i for i in range(NUM_COMBOS) if i not in set(valid)]
    assert np.all(f[:, bad] == 0) and f.min() >= 0 and f.max() <= 1 + 1e-6
