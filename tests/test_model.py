import json
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

from datagen.sampling import STRATUM_NAMES, sample_spot
from model.data import IN_DIM, Data, augment, board_key, features, split_by_board
from model.train import weighted_huber
from poker_notation import NUM_COMBOS, card_to_index


def fake_data(n=400, seed=0):
    r = random.Random(seed)
    spots = [sample_spot(r, STRATUM_NAMES[i % 8]) for i in range(n)]
    board = np.full((n, 5), -1, np.int8)
    for i, s in enumerate(spots):
        board[i, :5] = [card_to_index(c) for c in s["board"]]
    wo = np.array([s["range_oop"] for s in spots], np.float32)
    wi = np.array([s["range_ip"] for s in spots], np.float32)
    bets = np.full((n, 4), np.nan, np.float32)
    for i, s in enumerate(spots):
        bets[i, : len(s["bet_sizes"])] = s["bet_sizes"]
    pot = np.array([s["pot"] for s in spots], np.float32)
    stack = np.array([s["stacks_effective"] for s in spots], np.float32)
    cfv = np.random.default_rng(seed).random((n, NUM_COMBOS)).astype(np.float32)
    return Data(board, pot, stack, bets, wo, wi, cfv * (wo > 0), cfv * (wi > 0),
                np.array([STRATUM_NAMES[i % 8] for i in range(n)]), np.zeros(n, np.float32), np.ones(n, bool))


def test_split_has_no_board_leak_even_under_suit_renaming():
    d = fake_data()
    # duplicate every board under a suit permutation: the copies must land in the same set
    d2 = d.take(np.arange(len(d)))
    d2.board = np.where(d.board >= 0, (d.board // 4) * 4 + (3 - d.board % 4), -1).astype(np.int8)
    both = Data(*(np.concatenate([getattr(d, f), getattr(d2, f)]) for f in d.__dataclass_fields__))
    sp = split_by_board(both)
    keys = {k: {board_key(both.board[i][:4]) for i in v} for k, v in sp.items()}
    names = list(keys)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not keys[a] & keys[b], (a, b)
    assert len(sp["train"]) > len(sp["val"]) > 0


def test_augmentation_is_consistent():
    d = fake_data(8)
    idx = np.arange(8)
    b, wo, wi, co, ci = augment(d.board[idx], d.w_oop[idx], d.w_ip[idx], d.cfv_oop[idx], d.cfv_ip[idx],
                                np.random.default_rng(5))
    assert (co * (wo == 0)).sum() == 0 and (ci * (wi == 0)).sum() == 0
    assert np.allclose(np.sort(wo, 1), np.sort(d.w_oop[idx], 1))


def test_loss_ignores_zero_weight_combos():
    pred = torch.zeros(2, 2, NUM_COMBOS)
    tgt = torch.ones(2, 2, NUM_COMBOS)
    w = torch.zeros(2, NUM_COMBOS)
    w[:, :10] = 1.0
    a = weighted_huber(pred, tgt, w, w)
    tgt2 = tgt.clone()
    tgt2[:, :, 10:] = 99.0
    assert torch.isclose(a, weighted_huber(pred, tgt2, w, w))


def test_infer_features_match_training_features():
    from export.infer import spot_to_features
    r = random.Random(2)
    s = sample_spot(r, "paired")
    d = fake_data(1)
    board = np.full((1, 5), -1, np.int8)
    board[0] = [card_to_index(c) for c in s["board"]]
    bets = np.full((1, 4), np.nan, np.float32)
    bets[0, : len(s["bet_sizes"])] = s["bet_sizes"]
    x = features(board, np.array([s["pot"]], np.float32), np.array([s["stacks_effective"]], np.float32), bets,
                 np.array([s["range_oop"]], np.float32), np.array([s["range_ip"]], np.float32)).numpy()
    assert x.shape == (1, IN_DIM)
    assert np.allclose(x, spot_to_features(s), atol=1e-6)


def test_export_roundtrip(tmp_path):
    from export.export import export
    from export.verify import verify
    from model.nets import build
    m = build("resmlp", d=32, layers=1)
    ck = tmp_path / "c.pt"
    torch.save({"state": m.state_dict(), "kind": "resmlp", "model_kw": {"d": 32, "layers": 1, "hand": True},
                "seed": 0, "epoch": 1}, ck)
    card = export(str(ck), str(tmp_path / "out"))
    assert card["spec_version"] == "1.0" and len(card["combo_order"]["sha256"]) == 64
    assert verify(str(ck), str(tmp_path / "out"))["ok"]


def test_legacy_checkpoint_without_hand_field_loads(tmp_path):
    """Checkpoints trained before the hand features (no `hand` key) must keep loading as plain MLPs."""
    from export.export import load_model
    from model.nets import build
    m = build("resmlp", d=32, layers=1, hand=False)
    ck = tmp_path / "old.pt"
    torch.save({"state": m.state_dict(), "kind": "resmlp", "model_kw": {"d": 32, "layers": 1}}, ck)
    loaded, _ = load_model(str(ck))
    x = torch.rand(2, IN_DIM)
    assert loaded.hand is None and torch.allclose(loaded(x), m.eval()(x))


def test_decision_metrics_basic():
    import numpy as np
    from tools.decision_impact import metrics
    w = np.ones(4)
    perfect = {"w": w, "true": np.array([2., -1., 1., -3.]), "net": np.array([2., -1., 1., -3.]), "pot": 10.0}
    wrong = {"w": w, "true": np.array([2., -1., 1., -3.]), "net": np.array([-2., 1., 1., -3.]), "pot": 10.0}
    m = metrics([perfect])
    assert m["decision_agreement"] == 1.0 and m["regret_pct_pot"] == 0.0
    m = metrics([wrong])
    assert m["decision_agreement"] == 0.5
    assert abs(m["regret_pct_pot"] - 100 * (3.0 / 10) / 4) < 1e-9     # lost the +2 call and paid -1 for a bad call


def test_zero_sum_loss_term():
    from model.train import weighted_huber
    pred = torch.full((1, 2, 1326), 0.5)
    tgt = pred.clone()
    w = torch.ones(1, 1326)
    assert weighted_huber(pred, tgt, w, w, zero_sum=1.0).item() == 0.0          # 0.5 + 0.5 = 1: nothing to punish
    assert abs(weighted_huber(pred + 0.1, pred + 0.1, w, w, zero_sum=1.0).item() - 0.04) < 1e-6   # sums to 1.2


def test_combo_net_shapes_and_export(tmp_path):
    from export.export import export
    from export.verify import verify
    from model.nets import build
    from poker_notation import NUM_COMBOS
    m = build("combo", d=16, blocks=2)
    x = torch.zeros(2, IN_DIM)
    x[:, [0, 5, 10, 20, 30]] = 1
    x[:, 52 + 10:] = torch.rand(2, 2 * NUM_COMBOS)
    assert m(x).shape == (2, 2, NUM_COMBOS) and torch.isfinite(m(x)).all()
    ck = tmp_path / "c.pt"
    torch.save({"state": m.state_dict(), "kind": "combo", "model_kw": {"d": 16, "blocks": 2}, "seed": 0, "epoch": 1}, ck)
    export(str(ck), str(tmp_path / "out"))
    assert verify(str(ck), str(tmp_path / "out"), n=2)["ok"]
