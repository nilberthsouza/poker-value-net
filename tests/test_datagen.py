import json
import os
import random
from pathlib import Path

import jsonschema
import pytest

from datagen.sampling import STRATA, STRATUM_NAMES, sample_board, sample_spot
from poker_notation import NUM_COMBOS, blocked_by_board, index_to_cards, parse_range, card_to_index

ROOT = Path(__file__).resolve().parent.parent
SPOT_SCHEMA = json.loads((ROOT / "schemas" / "spot.schema.json").read_text())
ENGINE = os.environ.get("GTOADVISOR_ENGINE")


@pytest.mark.parametrize("stratum", STRATUM_NAMES)
def test_board_matches_stratum(stratum):
    r = random.Random(3)
    for _ in range(20):
        b = sample_board(r, stratum)
        assert len(set(b)) == 5 and STRATA[stratum](b)


def test_sampled_spots_are_valid_and_deterministic():
    a = [sample_spot(random.Random(7), s) for s in STRATUM_NAMES]
    b = [sample_spot(random.Random(7), s) for s in STRATUM_NAMES]
    assert a == b
    for spot in a:
        jsonschema.validate(spot, SPOT_SCHEMA)
        dead = {card_to_index(c) for c in spot["board"]}
        for key in ("range_oop", "range_ip"):
            assert sum(1 for x in spot[key] if x > 0) >= 4
            assert all(w == 0 for i, w in enumerate(spot[key]) if set(index_to_cards(i)) & dead)


def test_request_shape():
    from adapters.gto_advisor import spot_to_request
    spot = sample_spot(random.Random(1), "dry_low")
    req = spot_to_request(spot)
    assert req["configuration"]["street"] == "river" and len(req["configuration"]["streets"]) == 1
    assert req["game"]["rake"] == {"percent": 0, "cap": None}
    assert len(req["configuration"]["ranges"]["oop"]) == sum(1 for x in spot["range_oop"] if x > 0)


@pytest.mark.skipif(not ENGINE, reason="set GTOADVISOR_ENGINE to run against the real engine")
def test_engine_label_is_zero_sum():
    from adapters.gto_advisor import EngineSolver
    board = ["As", "7d", "2c", "9h", "3s"]
    spot = {"schema_version": "1.0", "street": "river", "board": board, "pot": 10, "stacks_effective": 50,
            "range_oop": blocked_by_board(parse_range("AQs,KK,QQ,T9s,54s"), board),
            "range_ip": blocked_by_board(parse_range("AK,JJ,A9s,76s"), board), "bet_sizes": [0.75],
            "to_act": "oop"}
    label = EngineSolver(ENGINE).solve(spot)
    cards = [set(index_to_cards(i)) for i in range(NUM_COMBOS)]

    def value(wa, wb, cf):
        num = den = 0.0
        for i in range(NUM_COMBOS):
            if wa[i] > 0:
                m = sum(wb[j] for j in range(NUM_COMBOS) if wb[j] > 0 and not cards[i] & cards[j])
                num += wa[i] * m * cf[i]
                den += wa[i] * m
        return num / den

    total = value(spot["range_oop"], spot["range_ip"], label["cfv_oop"]) + \
        value(spot["range_ip"], spot["range_oop"], label["cfv_ip"])
    assert total == pytest.approx(1.0, abs=1e-6)
    assert label["solver_meta"]["converged"]
