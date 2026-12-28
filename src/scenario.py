"""
Scenario engine
===============
"What if" arithmetic, kept separate from the trained forecasts and labelled as such.

Price effect (constant-elasticity supply and demand):

    P1 / P0 = [ (1 + dD) / (1 + dS) ] ^ (1 / e)

where dS and dD are the net supply and demand shocks as shares of world supply and e is the
combined short-run price elasticity of supply and demand. The default 0.24 is the sum of the
supply (0.10) and demand (0.14) elasticities estimated by Caldara, Cavallo and Iacoviello (2019).

What still comes from the trained models: the starting forecast, and the width of the range,
which the volatility engine sets from the risk level chosen here.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields

import numpy as np

from config import REFERENCE_DIR
from india_data import FUELS, estimate_indian_fuel_prices, import_bill

WORLD_SUPPLY_MBD = json.loads((REFERENCE_DIR / "world_oil.json").read_text(encoding="utf-8"))["world_supply_mbd"]["value"]
MAX_LOG_MOVE = 1.1     # the formula is a local approximation; beyond about 3x it stops meaning anything

# name -> (minimum, maximum, step, unit, label, help)
CONTROLS = {
    "supply": (-5.0, 5.0, 0.1, "mb/d", "Non-OPEC supply", "Change in output outside OPEC+, for example US shale"),
    "opec": (-5.0, 5.0, 0.1, "mb/d", "OPEC+ production", "Announced change. Delivery is scaled by the compliance setting"),
    "disruption": (0.0, 15.0, 0.25, "mb/d", "Supply disruption", "Barrels blocked by conflict, sanctions or outages"),
    "demand": (-8.0, 8.0, 0.25, "%", "Global demand", "Direct change in world oil demand"),
    "slowdown": (-4.0, 4.0, 0.25, "pp GDP", "World growth", "Change in world GDP growth. Oil demand follows with the income elasticity"),
    "risk": (0.0, 1.0, 0.01, "", "Geopolitical risk", "Replaces implied volatility with this percentile of its history. Sets the width of the range"),
    "volatility": (0.5, 2.5, 0.05, "x", "Volatility multiplier", "Scales the range directly"),
    "fx": (75.0, 120.0, 0.25, "Rs/$", "USD/INR", "Exchange rate used for Indian prices"),
}
ASSUMPTIONS = {
    "elasticity": (0.10, 0.60, 0.01, "", "Price elasticity", "Combined short-run supply and demand response. Lower means sharper price moves"),
    "offset": (0.0, 0.9, 0.05, "", "Disruption offset", "Share of a disruption covered by spare capacity, reserves and rerouting"),
    "compliance": (0.3, 1.0, 0.05, "", "OPEC+ compliance", "Share of an announced change that is delivered"),
    "income_elasticity": (0.2, 1.0, 0.05, "", "Income elasticity", "Change in oil demand for a 1% change in GDP"),
    "speed": (1.0, 20.0, 1.0, "days", "Pricing speed", "Trading days for about two thirds of the effect to be priced in"),
}


@dataclass
class Scenario:
    supply: float = 0.0
    opec: float = 0.0
    disruption: float = 0.0
    demand: float = 0.0
    slowdown: float = 0.0
    risk: float = 0.5
    volatility: float = 1.0
    fx: float = 90.0
    elasticity: float = 0.24
    offset: float = 0.5
    compliance: float = 0.75
    income_elasticity: float = 0.5
    speed: float = 5.0

    def __post_init__(self):
        for name, spec in {**CONTROLS, **ASSUMPTIONS}.items():
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be a number")
            setattr(self, name, float(np.clip(value, spec[0], spec[1])))


SCENARIO_FIELDS = {f.name for f in fields(Scenario)}

PRESETS = {
    "hormuz": ("Strait of Hormuz disruption", "Half of the 9.1 mb/d still flowing (EIA, 3Q26) stops; a third is covered by reserves and pipelines.",
               {"disruption": 4.5, "offset": 0.35, "risk": 0.98, "volatility": 1.2}),
    "conflict": ("Middle East escalation", "Attacks take 1.5 mb/d offline and lift the risk premium.", {"disruption": 1.5, "offset": 0.4, "risk": 0.93}),
    "opec_cut": ("OPEC+ production cut", "A 1.5 mb/d announced cut, three quarters delivered.", {"opec": -1.5, "risk": 0.6}),
    "recession": ("Global recession", "World growth falls by 2.5 points, as in a synchronised downturn.", {"slowdown": -2.5, "risk": 0.8}),
    "surplus": ("Supply surplus", "OPEC+ unwinds cuts while US output grows.", {"opec": 1.0, "supply": 0.8, "risk": 0.3}),
    "rupee": ("Rupee depreciation", "The rupee weakens 8% while world oil stays put.", {"fx_change": 8.0}),
    "calm": ("Geopolitical stabilisation", "Gulf flows recover by 1.2 mb/d and risk fades.", {"supply": 1.2, "risk": 0.12}),
}


def price_effect(s: Scenario, world: float = WORLD_SUPPLY_MBD) -> dict:
    """Long-run (fully priced) effect, with the log move attributed to each driver."""
    parts_supply = {"Non-OPEC supply": s.supply / world, "OPEC+ production": s.opec * s.compliance / world,
                    "Supply disruption": -s.disruption * (1 - s.offset) / world}
    parts_demand = {"Global demand": s.demand / 100, "World growth": s.slowdown * s.income_elasticity / 100}
    supply, demand = sum(parts_supply.values()), sum(parts_demand.values())
    raw = (np.log1p(demand) - np.log1p(supply)) / s.elasticity
    log_move = float(np.clip(raw, -MAX_LOG_MOVE, MAX_LOG_MOVE))
    # Attribution: each driver gets its share of the linearised shock, so the parts add up exactly.
    signed = {**{k: -v for k, v in parts_supply.items()}, **parts_demand}
    total = sum(signed.values())
    shares = {k: (v / total * log_move if abs(total) > 1e-12 else 0.0) for k, v in signed.items()}
    return {"log_move": log_move, "supply_pct": supply * 100, "demand_pct": demand * 100, "contributions": shares,
            "capped": bool(abs(raw) > MAX_LOG_MOVE)}


def run_scenario(s: Scenario, base: dict, spread_usd: float) -> dict:
    """
    ``base`` holds today's prices and the live forecast: ``wti``, ``brent``, ``fx``, ``median`` (30 prices),
    ``scale`` (callable: risk -> 30 standard deviations) and ``z`` (30 x 2 standardised 80% bounds).
    """
    days = np.arange(1, len(base["median"]) + 1)
    effect = price_effect(s)
    ramp = 1 - np.exp(-days / s.speed)
    median = base["median"] * np.exp(effect["log_move"] * ramp)
    scale = base["scale"](s.risk) * s.volatility
    lower, upper = median * np.exp(scale * base["z"][:, 0]), median * np.exp(scale * base["z"][:, 1])

    def outcome(wti, fx):
        basket = base["brent"] * wti / base["wti"] + spread_usd
        fuel = estimate_indian_fuel_prices(basket, fx)
        return {"wti": float(wti), "brent": float(base["brent"] * wti / base["wti"]), "basket": float(basket), "fx": float(fx),
                **{f: fuel[f"estimated_{f}_inr"] for f in FUELS}, "crude_inr_litre": fuel["crude_inr_per_litre"],
                "import_bill": import_bill(basket, fx)["usd_billion"], "import_bill_inr": import_bill(basket, fx)["inr_lakh_crore"]}

    baseline, simulated = outcome(base["median"][-1], base["fx"]), outcome(median[-1], s.fx)
    width = float(np.sqrt(252 / 30) * scale[-1] * 100)
    level = "Critical" if width > 70 else "Elevated" if width > 48 else "Moderate" if width > 32 else "Low"
    return {"inputs": asdict(s), "effect": effect, "median": median, "lower": lower, "upper": upper,
            "baseline_path": base["median"], "baseline": baseline, "simulated": simulated,
            "change_pct": {k: (simulated[k] / baseline[k] - 1) * 100 for k in baseline},
            "implied_volatility": width, "risk_level": level}


def sensitivity(base: dict, spread_usd: float, s: Scenario) -> dict:
    """WTI after 30 days over a grid of supply and demand shocks, everything else held at ``s``."""
    supply, demand = np.arange(-5, 5.1, 1.25), np.arange(-4, 4.1, 1.0)
    grid = []
    for d in demand:
        row = []
        for q in supply:
            point = Scenario(**{**asdict(s), "supply": float(q), "demand": float(d)})
            row.append(float(base["median"][-1] * np.exp(price_effect(point)["log_move"] * (1 - np.exp(-30 / s.speed)))))
        grid.append(row)
    return {"supply": supply.tolist(), "demand": demand.tolist(), "wti": grid}
