import json
import hashlib
from pathlib import Path

import pytest

from poker_notation import (NUM_COMBOS, all_combos, blocked_by_board, card_to_index, combo_to_index,
                            index_to_card, index_to_combo, parse_range, range_to_text)

ROOT = Path(__file__).resolve().parent.parent


def test_card_roundtrip():
    for i in range(52):
        assert card_to_index(index_to_card(i)) == i
    assert card_to_index("2c") == 0 and card_to_index("As") == 51 and card_to_index("Td") == 33


@pytest.mark.parametrize("bad", ["", "A", "1s", "Ax", "AsK", "as"])
def test_bad_cards(bad):
    with pytest.raises(ValueError):
        card_to_index(bad)


def test_combo_index_bijection_and_order():
    seen = [combo_to_index(index_to_combo(i)) for i in range(NUM_COMBOS)]
    assert seen == list(range(NUM_COMBOS))
    assert combo_to_index("AsKd") == combo_to_index("KdAs") == 51 * 50 // 2 + 45
    assert index_to_combo(0) == "2d2c" and index_to_combo(1325) == "AsAh"


def test_combo_same_card_rejected():
    with pytest.raises(ValueError):
        combo_to_index("AsAs")


def test_combos_json_matches_code():
    data = json.loads((ROOT / "schemas" / "combos.json").read_text())
    assert data["combos"] == all_combos()
    assert data["sha256"] == hashlib.sha256("\n".join(all_combos()).encode()).hexdigest()


def count(w):
    return sum(1 for x in w if x > 0)


@pytest.mark.parametrize("text,n", [
    ("AsKd", 1), ("QQ", 6), ("AKs", 4), ("AKo", 12), ("AK", 16), ("QQ+", 18), ("ATs+", 16),
    ("22-77", 36), ("77-22", 36), ("A2s-A5s", 16), ("T9s-54s", 24), ("", 0), ("AK+", 16),
])
def test_range_sizes(text, n):
    assert count(parse_range(text)) == n


def test_weights_and_last_wins():
    w = parse_range("AA,AA:0.5")
    assert {x for x in w if x} == {0.5}
    w = parse_range("AA,AsAh:0")
    assert count(w) == 5
    assert parse_range("QJs:0.5")[combo_to_index("QsJs")] == 0.5


@pytest.mark.parametrize("bad", ["AA,,KK", "AA,", "KA", "AAs", "AA:2", "AA:nan", "A2s-K5s", "22-77o", "Zz"])
def test_bad_ranges(bad):
    with pytest.raises(ValueError):
        parse_range(bad)


def test_text_roundtrip():
    for text in ["AA,KK,AKs,QJs:0.5", "AA,AsAh:0", "AsKd:0.25,72o", "T9s-54s,22-55:0.3"]:
        w = parse_range(text)
        assert parse_range(range_to_text(w)) == w


def test_board_blocks():
    w = blocked_by_board(parse_range("AA"), ["As", "7d", "2c"])
    assert count(w) == 3


def test_schemas_validate_example():
    import jsonschema
    spot = {"schema_version": "1.0", "street": "river", "board": ["As", "7d", "2c", "9h", "3s"], "pot": 10,
            "stacks_effective": 50, "range_oop": blocked_by_board(parse_range("KK,QQ"), ["As", "7d", "2c", "9h", "3s"]),
            "range_ip": parse_range("AK,JJ"), "bet_sizes": [0.75], "to_act": "oop"}
    jsonschema.validate(spot, json.loads((ROOT / "schemas" / "spot.schema.json").read_text()))
    spot["board"] = ["As", "As", "2c"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(spot, json.loads((ROOT / "schemas" / "spot.schema.json").read_text()))


def test_suit_isomorphism():
    from poker_notation.isomorphism import SUIT_PERMUTATIONS, combo_permutation, permute_board, permute_vector
    assert len(SUIT_PERMUTATIONS) == 24
    perm = (3, 2, 1, 0)  # c<->s, d<->h
    assert permute_board(["As", "7d"], perm) == ["Ac", "7h"]
    w = parse_range("AKs:0.5,QQ")
    p = permute_vector(w, perm)
    assert sorted(p) == sorted(w)
    assert p[combo_to_index("AcKc")] == 0.5
    assert sorted(combo_permutation(perm)) == list(range(NUM_COMBOS))
