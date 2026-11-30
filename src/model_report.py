"""
Model performance report
========================
Derives every accuracy metric shown on the *Models & Accuracy* page from the
stored validation results, and assembles the leaderboard and a long-format
metrics table for CSV export. Pure computation - no Streamlit here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtester import MODEL_LABELS


def param_count(torch_module) -> int:
    return int(sum(p.numel() for p in torch_module.parameters()))


def walkforward_details(bt) -> dict:
    """Per-model diagnostics on the walk-forward hold-out set."""
    info = bt.test_info
    actual = info["actual"]                 # (n_origins, horizon)
    origin = info["origin_prices"][:, None]
    out = {}
    for key in ("lstm", "hybrid", "naive"):
        pred = bt.walkforward[key]["paths"]
        a30, p30 = actual[:, -1], pred[:, -1]
        err_pct = (p30 - a30) / a30 * 100
        ss_res = float(((a30 - p30) ** 2).sum())
        ss_tot = float(((a30 - a30.mean()) ** 2).sum())
        d = {
            "mape_by_h": bt.walkforward[key]["mape_by_h"],
            "mape_1": bt.walkforward[key]["mape_1"],
            "mape_7": bt.walkforward[key]["mape_7"],
            "mape_30": bt.walkforward[key]["mape_30"],
            "rmse_30": bt.walkforward[key]["rmse_30"],
            "mae_30": float(np.mean(np.abs(p30 - a30))),
            "r2_30": 1 - ss_res / ss_tot if ss_tot else float("nan"),
            "bias_30": float(np.mean(err_pct)),
            "err_pct_30": err_pct,
            "pred_30": p30,
            "actual_30": a30,
            "abs_err_series": pd.Series(np.abs(err_pct), index=info["origin_dates"]),
        }
        if key != "naive":
            hits = np.sign(pred - origin) == np.sign(actual - origin)
            d["dir_by_h"] = hits.mean(axis=0) * 100
            d["dir_30"] = float(d["dir_by_h"][-1])
            d["skill_30"] = bt.walkforward[key]["skill_30"]
        out[key] = d
    if "coverage_by_h" in bt.walkforward.get("hybrid", {}):
        out["hybrid"]["coverage_by_h"] = bt.walkforward["hybrid"]["coverage_by_h"]
        out["hybrid"]["coverage"] = bt.walkforward["hybrid"]["coverage"]
    return out


def leaderboard(wf: dict, lt, nlp: dict, n_forecasts: int) -> pd.DataFrame:
    """One row per model and task, each with its benchmark."""
    m = lt.training_metrics
    rows = [
        {
            "Model": MODEL_LABELS["lstm"], "Task": "WTI price, 30 trading days",
            "Validation": f"Walk-forward, {n_forecasts:,} unseen forecasts",
            "Metric": "Accuracy day 30 (100 − MAPE)", "Score": f"{100 - wf['lstm']['mape_30']:.2f}%",
            "Benchmark": f"Naive {100 - wf['naive']['mape_30']:.2f}%",
            "Skill": f"{wf['lstm']['skill_30']:+.1f}%",
        },
        {
            "Model": MODEL_LABELS["hybrid"], "Task": "WTI price range, 30 trading days",
            "Validation": f"Walk-forward, {n_forecasts:,} unseen forecasts",
            "Metric": "Accuracy day 30 (100 − MAPE)", "Score": f"{100 - wf['hybrid']['mape_30']:.2f}%",
            "Benchmark": f"Naive {100 - wf['naive']['mape_30']:.2f}%",
            "Skill": f"{wf['hybrid']['skill_30']:+.1f}%",
        },
        {
            "Model": MODEL_LABELS["hybrid"], "Task": "80% prediction interval",
            "Validation": "Coverage on unseen data",
            "Metric": "Coverage", "Score": f"{wf['hybrid'].get('coverage', float('nan')):.1f}%",
            "Benchmark": "Target 80%",
            "Skill": f"{wf['hybrid'].get('coverage', 80) - 80:+.1f} pts",
        },
        {
            "Model": "XGBoost outlook", "Task": "WTI, 12 months ahead",
            "Validation": f"Time-series CV, {m['n_samples']} monthly samples",
            "Metric": "RMSE (log-return)", "Score": f"{m['cv_rmse_12m']:.3f}",
            "Benchmark": f"Naive {m['cv_rmse_naive_12m']:.3f}",
            "Skill": f"{m['skill_12m']:+.1f}%",
        },
        {
            "Model": "FinBERT + domain signals", "Task": "Headline price direction",
            "Validation": f"{nlp['n']}-headline labelled benchmark",
            "Metric": "Accuracy", "Score": f"{nlp['engine']['accuracy']:.1f}%",
            "Benchmark": f"FinBERT only {nlp['finbert']['accuracy']:.1f}%",
            "Skill": f"{nlp['engine']['accuracy'] - nlp['finbert']['accuracy']:+.1f} pts",
        },
        {
            "Model": "FinBERT + domain signals", "Task": "Supply-risk detection",
            "Validation": f"{nlp['n']}-headline labelled benchmark",
            "Metric": "ROC-AUC", "Score": f"{nlp['engine_risk']['auc']:.3f}",
            "Benchmark": f"FinBERT only {nlp['finbert_risk']['auc']:.3f}",
            "Skill": f"{nlp['engine_risk']['auc'] - nlp['finbert_risk']['auc']:+.3f}",
        },
    ]
    return pd.DataFrame(rows)


def metrics_table(wf: dict, lt, nlp: dict, crisis: dict | None = None) -> pd.DataFrame:
    """Long-format table of every metric, for download."""
    rows = []

    def add(model, metric, value, note=""):
        rows.append({"Model": model, "Metric": metric, "Value": round(float(value), 4), "Note": note})

    for key in ("lstm", "hybrid", "naive"):
        name, d = MODEL_LABELS[key], wf[key]
        add(name, "Accuracy day 1 (%)", 100 - d["mape_1"], "100 - MAPE, walk-forward hold-out")
        add(name, "Accuracy day 30 (%)", 100 - d["mape_30"], "100 - MAPE, walk-forward hold-out")
        add(name, "MAPE day 1 (%)", d["mape_1"], "walk-forward hold-out")
        add(name, "MAPE day 7 (%)", d["mape_7"], "walk-forward hold-out")
        add(name, "MAPE day 30 (%)", d["mape_30"], "walk-forward hold-out")
        add(name, "RMSE day 30 ($)", d["rmse_30"], "walk-forward hold-out")
        add(name, "MAE day 30 ($)", d["mae_30"], "walk-forward hold-out")
        add(name, "R2 day 30", d["r2_30"], "walk-forward hold-out")
        add(name, "Bias day 30 (%)", d["bias_30"], "mean signed error")
        if key != "naive":
            add(name, "Direction accuracy day 30 (%)", d["dir_30"], "move from origin price")
            add(name, "Skill vs naive day 30 (%)", d["skill_30"], "1 - MAPE/MAPE_naive")
    if "coverage" in wf["hybrid"]:
        add(MODEL_LABELS["hybrid"], "80% interval coverage (%)", wf["hybrid"]["coverage"], "target 80")

    for h, m in lt.training_metrics["per_horizon"].items():
        add("XGBoost outlook", f"RMSE log-return {h}m", m["rmse"], f"naive {m['rmse_naive']:.4f}")
        add("XGBoost outlook", f"Skill vs naive {h}m (%)", m["skill"], f"model weight {m['weight']:.2f}")

    for name, key in (("FinBERT + domain signals", "engine"), ("FinBERT only", "finbert")):
        add(name, "Direction accuracy (%)", nlp[key]["accuracy"], f"{nlp['n']}-headline benchmark")
        add(name, "Direction macro-F1 (%)", nlp[key]["macro_f1"], f"{nlp['n']}-headline benchmark")
        add(name, "Risk ROC-AUC", nlp[f"{key}_risk"]["auc"], f"{nlp['n']}-headline benchmark")

    for res in (crisis or {}).values():
        if not res.get("available"):
            continue
        for key in ("lstm", "hybrid", "naive"):
            m = res["results"][key]["metrics"]
            add(MODEL_LABELS[key], f"Crisis MAPE (%) - {res['event']['short']}", m["mape"],
                f"actual 30-day move {res['actual_move']:+.1f}%")
    return pd.DataFrame(rows)
