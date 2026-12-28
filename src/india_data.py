"""
India impact layer
==================
Turns a world crude price into rupees at a Delhi pump.

Two prices are shown side by side because they answer different questions:

* **Pump price**: the administered retail price with its published tax build-up.
* **Market-linked estimate**: what the pump price would be if today's crude cost were passed
  through in full: crude + refining, freight and margin + excise + dealer commission + VAT.

"Refining, freight and margin" is not a guess: it is what was left of the FY 2025-26 average
pump price after crude, excise, commission and VAT (all PPAC figures). Every input is in
``data/reference/india.json`` with its date and source.
"""

from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from config import REFERENCE_DIR

LITRES_PER_BARREL = 158.987
FUELS = ("petrol", "diesel")


@lru_cache(maxsize=1)
def reference() -> dict:
    return json.loads((REFERENCE_DIR / "india.json").read_text(encoding="utf-8"))


def _vat(pre_vat: float, fuel: dict) -> float:
    return pre_vat * fuel["vat_rate"] + fuel["cess"] * (1 + fuel["vat_rate"])


@lru_cache(maxsize=1)
def processing_margin() -> dict[str, float]:
    """Refining, freight and margin (Rs/L) implied by FY 2025-26 averages."""
    year = reference()["calibration_year"]
    out = {}
    for fuel in FUELS:
        f = year[fuel]
        pre_vat = (f["retail"] - f["cess"] * (1 + f["vat_rate"])) / (1 + f["vat_rate"])
        out[fuel] = pre_vat - f["dealer"] - f["excise"] - year["crude_inr_per_litre"]
    return out


FUEL_PARAMS = {fuel: {"processing": processing_margin()[fuel], **reference()["pump"][fuel]} for fuel in FUELS}
INDIA_CRUDE_IMPORTS_MBD = reference()["imports"]["mbd"]


def basket_spread(brent: pd.Series) -> float:
    """Indian basket minus Brent on the date of the last published basket price."""
    basket = reference()["basket"]
    known = brent.loc[: basket["date"]]
    return float(basket["usd"] - known.iloc[-1]) if len(known) else 0.0


def estimate_indian_fuel_prices(crude_usd_price: float, inr_rate: float, processing_change: float = 0.0,
                                excise_change: float = 0.0) -> dict:
    """Market-linked Delhi estimate for petrol and diesel (Rs per litre)."""
    crude_per_litre = crude_usd_price * inr_rate / LITRES_PER_BARREL
    out = {"crude_usd": crude_usd_price, "inr_rate": inr_rate, "crude_inr_per_barrel": crude_usd_price * inr_rate,
           "crude_inr_per_litre": crude_per_litre, "breakdown": {}}
    for fuel, p in FUEL_PARAMS.items():
        processing, excise = p["processing"] + processing_change, max(p["excise"] + excise_change, 0.0)
        pre_vat = crude_per_litre + processing + excise + p["dealer"]
        vat = _vat(pre_vat, p)
        out["breakdown"][fuel] = {"Crude cost": crude_per_litre, "Refining, freight & margin": processing,
                                  "Central excise": excise, "Dealer commission": p["dealer"], "State VAT": vat,
                                  "total": pre_vat + vat}
        out[f"estimated_{fuel}_inr"] = pre_vat + vat
    return out


def pump_breakdown(crude_inr_litre: float) -> dict:
    """The published pump price, with the oil company's share split into crude and what is left over."""
    out = {}
    for fuel in FUELS:
        p = reference()["pump"][fuel]
        out[fuel] = {"Crude cost": crude_inr_litre, "Refining, freight & margin": p["base_before_excise"] - crude_inr_litre,
                     "Central excise": p["excise"], "Dealer commission": p["dealer"], "State VAT": p["vat_amount"],
                     "total": p["retail"]}
    return out


def fuel_passthrough(inr_rate: float, crude_usd_price: float) -> dict:
    """Rs/L change per $1/bbl crude move and per Rs 1 exchange-rate move, if passed through in full."""
    return {fuel: {"per_usd": inr_rate / LITRES_PER_BARREL * (1 + p["vat_rate"]),
                   "per_inr": crude_usd_price / LITRES_PER_BARREL * (1 + p["vat_rate"])} for fuel, p in FUEL_PARAMS.items()}


def import_bill(crude_usd: float, inr_rate: float, mbd: float = INDIA_CRUDE_IMPORTS_MBD) -> dict:
    """Annualised crude import bill at a sustained price."""
    usd = crude_usd * mbd * 1e6 * 365
    return {"usd_billion": usd / 1e9, "inr_lakh_crore": usd * inr_rate / 1e12}


def import_bill_impact(price_change_usd: float, inr_rate: float) -> dict:
    usd = price_change_usd * INDIA_CRUDE_IMPORTS_MBD * 1e6 * 365
    return {"usd_billion": usd / 1e9, "inr_crore": usd * inr_rate / 1e7}


def household_cost(km_per_month: float, km_per_litre: float, price_per_litre: float) -> float:
    return km_per_month / max(km_per_litre, 0.1) * price_per_litre
