"""Rupee conversion and the scenario engine."""
import json

import numpy as np
import pytest

import india_data as india
from config import REFERENCE_DIR
from scenario import ASSUMPTIONS, CONTROLS, PRESETS, Scenario, price_effect, run_scenario, sensitivity


@pytest.fixture
def base():
    days = np.arange(1, 31)
    return {"wti": 80.0, "brent": 85.0, "fx": 90.0, "median": np.full(30, 80.0), "scale": lambda r: (0.02 + 0.02 * (r or 0)) * np.sqrt(days), "z": np.tile([-1.28, 1.28], (30, 1))}


@pytest.mark.parametrize("fuel", india.FUELS)
def test_published_pump_price_is_reproduced(fuel):
    p = india.reference()["pump"][fuel]
    pre_vat = p["base_before_excise"] + p["excise"] + p["dealer"]
    vat = pre_vat * p["vat_rate"] + p["cess"] * (1 + p["vat_rate"])
    assert vat == pytest.approx(p["vat_amount"], abs=0.02)
    assert pre_vat + vat == pytest.approx(p["retail"], abs=0.02)


@pytest.mark.parametrize("fuel", india.FUELS)
def test_breakdowns_add_up(fuel):
    linked = india.estimate_indian_fuel_prices(88, 93.5)
    for b in (linked["breakdown"][fuel], india.pump_breakdown(linked["crude_inr_per_litre"])[fuel]):
        assert sum(v for k, v in b.items() if k != "total") == pytest.approx(b["total"], abs=0.02)


def test_barrel_to_litre():
    out = india.estimate_indian_fuel_prices(158.987, 100)
    assert out["crude_inr_per_litre"] == pytest.approx(100)


def test_pass_through_matches_the_full_formula():
    step = india.fuel_passthrough(93.5, 88)
    for fuel in india.FUELS:
        key = f"estimated_{fuel}_inr"
        assert india.estimate_indian_fuel_prices(89, 93.5)[key] - india.estimate_indian_fuel_prices(88, 93.5)[key] == pytest.approx(step[fuel]["per_usd"])
        assert india.estimate_indian_fuel_prices(88, 94.5)[key] - india.estimate_indian_fuel_prices(88, 93.5)[key] == pytest.approx(step[fuel]["per_inr"])


def test_import_bill():
    assert india.import_bill(100, 90, 5)["usd_billion"] == pytest.approx(182.5)
    assert india.import_bill(100, 90, 5)["inr_lakh_crore"] == pytest.approx(16.425)
    ref = india.reference()["imports"]
    year = next(r for r in india.reference()["history"]["rows"] if r[0] in ref["year"])
    assert india.import_bill(year[1], 88, ref["mbd"])["usd_billion"] == pytest.approx(ref["bill_usd_bn"], rel=0.05)


def test_every_reference_block_names_its_source():
    ref, world = india.reference(), json.loads((REFERENCE_DIR / "world_oil.json").read_text(encoding="utf-8"))
    for block in ("pump", "calibration_year", "basket", "imports", "suppliers", "history"):
        assert ref[block]["source"], block
    for block in ("producers", "importers", "world_supply_mbd", "chokepoints"):
        assert world[block]["source"], block


# --- scenarios -------------------------------------------------------------
def test_nothing_changes_when_nothing_is_changed(base):
    s = Scenario(fx=90.0)
    r = run_scenario(s, base, -0.5)
    assert price_effect(s)["log_move"] == pytest.approx(0)
    assert all(abs(v) < 1e-9 for v in r["change_pct"].values())


def test_direction_of_each_driver():
    up = [{"supply": -2}, {"opec": -2}, {"disruption": 2}, {"demand": 2}, {"slowdown": 1}]
    for values in up:
        name, value = next(iter(values.items()))
        assert price_effect(Scenario(**values))["log_move"] > 0, name
        if CONTROLS[name][0] <= -value:
            assert price_effect(Scenario(**{name: -value}))["log_move"] < 0, name


def test_formula():
    s = Scenario(demand=2, elasticity=0.25)
    assert price_effect(s)["log_move"] == pytest.approx(np.log(1.02) / 0.25)


def test_contributions_add_up():
    e = price_effect(Scenario(supply=-1, opec=-1, disruption=1, demand=1, slowdown=-1))
    assert sum(e["contributions"].values()) == pytest.approx(e["log_move"])


def test_extreme_inputs_are_clipped_and_flagged():
    s = Scenario(disruption=1e9, elasticity=-5, offset=0, demand=99)
    assert s.disruption == CONTROLS["disruption"][1] and s.elasticity == ASSUMPTIONS["elasticity"][0]
    assert price_effect(s)["capped"]
    with pytest.raises(ValueError):
        Scenario(supply=float("nan"))


def test_weaker_rupee_hits_india_only(base):
    r = run_scenario(Scenario(fx=99.0), base, -0.5)
    assert r["change_pct"]["wti"] == pytest.approx(0) and r["change_pct"]["petrol"] > 3


def test_risk_widens_the_range_without_moving_the_centre(base):
    calm, tense = run_scenario(Scenario(risk=0.1, fx=90), base, 0), run_scenario(Scenario(risk=0.9, fx=90), base, 0)
    np.testing.assert_allclose(calm["median"], tense["median"])
    assert tense["upper"][-1] > calm["upper"][-1] and tense["lower"][-1] < calm["lower"][-1]


def test_presets_and_heatmap(base):
    for key, (_, _, values) in PRESETS.items():
        values = {k: v for k, v in values.items() if k != "fx_change"}
        assert np.isfinite(run_scenario(Scenario(**values, fx=90), base, 0)["median"]).all(), key
    grid = np.array(sensitivity(base, 0, Scenario())["wti"])
    assert (np.diff(grid, axis=1) < 0).all() and (np.diff(grid, axis=0) > 0).all()   # more supply cheaper, more demand dearer
