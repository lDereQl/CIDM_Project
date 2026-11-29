import json
from pathlib import Path

import pytest

from gaze.packs import load_pack, scan_packs
from gaze.scenarios import Scenario, Step, scan_scenarios

ROOT = Path(__file__).resolve().parents[1]
A = Scenario("a", "da", "sa", 1.0, [Step("x", 5.0)])
B = Scenario("b", "db", "sb", 1.0, [Step("y", 5.0)])
AVAILABLE = {"a": A, "b": B}


def write(tmp_path, data, name="p.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return str(path)


def test_load_pack_resolves_names_in_order(tmp_path):
    pack = load_pack(write(tmp_path, {"name": "std", "description": "d", "scenarios": ["b", "a"]}), AVAILABLE)
    assert pack.name == "std" and pack.scenarios == [B, A]


def test_pack_with_unknown_scenario_names_pack_and_scenario(tmp_path):
    path = write(tmp_path, {"name": "std", "scenarios": ["a", "zzz"]}, name="mypack.json")
    with pytest.raises(ValueError) as err:
        load_pack(path, AVAILABLE)
    assert "mypack.json" in str(err.value) and "zzz" in str(err.value)


@pytest.mark.parametrize("data", [{"scenarios": ["a"]}, {"name": "x"}, {"name": "x", "scenarios": []},
                                  {"name": "x", "scenarios": "a"}, {"name": "../x", "scenarios": ["a"]}])
def test_invalid_pack_shapes_rejected(tmp_path, data):
    with pytest.raises(ValueError, match="p.json"):
        load_pack(write(tmp_path, data), AVAILABLE)


def test_scan_packs_skips_invalid_and_reports(tmp_path):
    write(tmp_path, {"name": "good", "scenarios": ["a"]}, name="good.json")
    write(tmp_path, {"name": "bad", "scenarios": ["nope"]}, name="bad.json")
    packs, errors = scan_packs(str(tmp_path), AVAILABLE)
    assert [p.name for p in packs] == ["good"]
    assert len(errors) == 1 and "bad.json" in errors[0]


def test_real_standard_pack_loads_against_real_scenarios():
    scenarios, errors = scan_scenarios(str(ROOT / "scenarios"))
    assert errors == []
    packs, errors = scan_packs(str(ROOT / "packs"), {s.name: s for s in scenarios})
    assert errors == []
    standard = next(p for p in packs if p.name == "standard")
    assert [s.name for s in standard.scenarios] == [
        "three-objects", "two-bottles-20cm", "two-bottles-10cm", "two-bottles-5cm",
        "two-bottles-20cm-far", "two-bottles-20cm-dim",
    ]
    assert all({"spacing_cm", "distance_cm", "lighting"} <= set(s.params) for s in standard.scenarios)
