"""
NLP accuracy benchmark
======================
A hand-labelled set of 60 oil-market headlines used to measure the news
engine. Each headline carries two labels:

* ``direction`` - the price impact a market analyst would expect for crude:
  Bullish, Bearish or Neutral (20 of each).
* ``risk`` - 1 when the headline describes a geopolitical or supply-disruption
  risk (conflict, attacks, sanctions, chokepoints, outages), else 0.

Two systems are compared:

* **FinBERT only** - the classic rule: negative tone -> bullish, positive
  tone -> bearish, neutral -> neutral; risk = 0.5 + 0.5 * (P(neg) - P(pos)).
* **FinBERT + domain signals** - the platform's scorer (``nlp_scorer.py``).

The headlines were written to resemble real wire copy and labelled before
evaluation; they are a small, curated test set, so treat the numbers as
indicative rather than definitive.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

LABELS = ["Bullish", "Neutral", "Bearish"]

# (headline, direction, risk)
BENCHMARK = [
    # --- Bullish -----------------------------------------------------------
    ("Brent jumps 5% after drone strike hits Saudi processing facility", "Bullish", 1),
    ("Oil climbs as Houthi attacks force tankers to reroute around Africa", "Bullish", 1),
    ("OPEC+ agrees surprise output cut of 1 million barrels per day", "Bullish", 0),
    ("US imposes fresh sanctions on Iranian oil exports, tightening supply", "Bullish", 1),
    ("Crude rallies after US inventories post largest draw in a year", "Bullish", 0),
    ("Libya's largest oilfield shut after protesters storm facility", "Bullish", 1),
    ("Oil prices rise as Russia halts exports through key Baltic port", "Bullish", 1),
    ("Hurricane forces evacuation of Gulf of Mexico oil platforms", "Bullish", 1),
    ("Saudi Arabia extends voluntary production cut through year-end", "Bullish", 0),
    ("WTI hits three-month high on strong US driving demand", "Bullish", 0),
    ("Tensions flare in Strait of Hormuz after tanker seizure", "Bullish", 1),
    ("Oil gains as China stimulus lifts demand outlook", "Bullish", 0),
    ("Pipeline explosion in Nigeria cuts crude output by 200,000 bpd", "Bullish", 1),
    ("Crude surges as Israel-Iran conflict escalates", "Bullish", 1),
    ("Iraq's Kurdistan exports halted amid dispute with Turkey", "Bullish", 1),
    ("Oil prices extend gains as OPEC+ signals deeper cuts", "Bullish", 0),
    ("Canada wildfires shut in oil sands production", "Bullish", 1),
    ("Brent tops $90 as Ukrainian drones target Russian refineries", "Bullish", 1),
    ("Venezuela oil output falls after renewed US sanctions", "Bullish", 1),
    ("Oil futures rise as hedge funds boost bullish bets", "Bullish", 0),
    # --- Bearish -----------------------------------------------------------
    ("Oil slumps as OPEC+ agrees to boost output from next month", "Bearish", 0),
    ("Crude falls on fears of a US recession", "Bearish", 0),
    ("Brent drops below $70 as Chinese demand disappoints", "Bearish", 0),
    ("Oil eases as Gaza ceasefire talks make progress", "Bearish", 0),
    ("US crude stockpiles rise for fourth straight week, pressuring prices", "Bearish", 0),
    ("Oil tumbles as Saudi Arabia slashes prices for Asian buyers", "Bearish", 0),
    ("IEA forecasts oil surplus next year as supply outpaces demand", "Bearish", 0),
    ("Crude declines as US and Iran resume nuclear negotiations", "Bearish", 0),
    ("Oil prices sink to lowest since 2021 on weak global growth", "Bearish", 0),
    ("Record US shale production weighs on crude prices", "Bearish", 0),
    ("Libya restarts oilfields after political deal, adding supply", "Bearish", 0),
    ("Oil retreats as dollar strengthens after Fed signals higher rates", "Bearish", 0),
    ("Crude drops as Russia-Ukraine peace talks gain momentum", "Bearish", 0),
    ("Brazil and Guyana output growth adds to global oil glut", "Bearish", 0),
    ("Oil slides as China's factory activity contracts again", "Bearish", 0),
    ("OPEC+ members to unwind production cuts faster than expected", "Bearish", 0),
    ("Crude falls after US releases oil from Strategic Petroleum Reserve", "Bearish", 0),
    ("Oil prices plunge as trade war fears hit demand outlook", "Bearish", 0),
    ("Brent loses 3% as Middle East tensions ease", "Bearish", 0),
    ("Weak gasoline demand in US sends crude lower", "Bearish", 0),
    # --- Neutral -----------------------------------------------------------
    ("Oil steady ahead of OPEC+ meeting next week", "Neutral", 0),
    ("India's refiners sign long-term crude supply deal with UAE", "Neutral", 0),
    ("Oil prices little changed as traders await US inflation data", "Neutral", 0),
    ("OPEC+ keeps production policy unchanged, as expected", "Neutral", 0),
    ("ONGC appoints new chairman", "Neutral", 0),
    ("Crude trades flat as rising US output offsets Middle East risks", "Neutral", 1),
    ("Shell reports quarterly earnings in line with estimates", "Neutral", 0),
    ("India's fuel demand stable in October", "Neutral", 0),
    ("Oil holds near $75 as market weighs supply and demand", "Neutral", 0),
    ("Saudi Aramco keeps official selling prices unchanged for Asia", "Neutral", 0),
    ("Government reviews windfall tax on domestic crude", "Neutral", 0),
    ("Brent-WTI spread narrows to two-month low", "Neutral", 0),
    ("Oil market balanced for now, says IEA chief", "Neutral", 0),
    ("Traders cautious as oil hovers in narrow range", "Neutral", 0),
    ("Indian Oil to invest in green hydrogen projects", "Neutral", 0),
    ("Exxon completes acquisition of shale producer", "Neutral", 0),
    ("Oil prices mixed as investors weigh China data", "Neutral", 0),
    ("Russia and Saudi Arabia reaffirm commitment to OPEC+ cooperation", "Neutral", 0),
    ("US rig count unchanged this week", "Neutral", 0),
    ("Oil steadies as Iran talks and supply risks balance out", "Neutral", 1),
]

_FINBERT_RULE = {"Negative": "Bullish", "Positive": "Bearish", "Neutral": "Neutral"}


def _classification(y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred) * 100),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0) * 100),
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS),
        "per_class": {
            label: {"precision": float(p * 100), "recall": float(r * 100), "f1": float(f * 100), "support": int(s)}
            for label, p, r, f, s in zip(LABELS, precision, recall, f1, support)
        },
    }


def _risk_scores(y_true, scores):
    fpr, tpr, _ = roc_curve(y_true, scores)
    return {"auc": float(roc_auc_score(y_true, scores)), "fpr": fpr, "tpr": tpr}


def evaluate(scorer) -> dict:
    """Runs the benchmark through ``scorer`` and both evaluation methods."""
    headlines = [h for h, _, _ in BENCHMARK]
    y_dir = [d for _, d, _ in BENCHMARK]
    y_risk = np.array([r for _, _, r in BENCHMARK])

    start = time.perf_counter()
    results = scorer.analyze_headlines(headlines)
    elapsed_ms = (time.perf_counter() - start) * 1000
    engine_dir = [r["direction"] for r in results]
    finbert_dir = [_FINBERT_RULE[r["sentiment"]] for r in results]
    engine_risk = np.array([r["risk_score"] for r in results])
    p = [r["probabilities"] for r in results]
    finbert_risk = np.array([0.5 + 0.5 * (x["negative"] - x["positive"]) for x in p])

    rows = []
    for (headline, true_dir, true_risk), r, fb in zip(BENCHMARK, results, finbert_dir):
        rows.append({
            "Headline": headline,
            "Label": true_dir,
            "Engine": r["direction"],
            "FinBERT only": fb,
            "Engine correct": r["direction"] == true_dir,
            "Risk label": true_risk,
            "Risk score": r["risk_score"],
            "FinBERT tone": f"{r['sentiment']} ({r['confidence']:.0f}%)",
        })

    return {
        "n": len(BENCHMARK),
        "engine": _classification(y_dir, engine_dir),
        "finbert": _classification(y_dir, finbert_dir),
        "engine_risk": _risk_scores(y_risk, engine_risk),
        "finbert_risk": _risk_scores(y_risk, finbert_risk),
        "n_risk_positive": int(y_risk.sum()),
        "ms_per_headline": elapsed_ms / len(headlines),
        "rows": rows,
    }


if __name__ == "__main__":
    from nlp_scorer import GeopoliticalRiskScorer

    report = evaluate(GeopoliticalRiskScorer())
    for name in ("finbert", "engine"):
        m = report[name]
        print(f"{name:8s} accuracy {m['accuracy']:.1f}%  macro-F1 {m['macro_f1']:.1f}%")
        print(m["confusion"])
    print(f"Risk AUC  engine {report['engine_risk']['auc']:.3f}  finbert {report['finbert_risk']['auc']:.3f}")
    for row in report["rows"]:
        if not row["Engine correct"]:
            print(f"  MISS {row['Label']:8s} -> {row['Engine']:8s} | {row['Headline']}")
