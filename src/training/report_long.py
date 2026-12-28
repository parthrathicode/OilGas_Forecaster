"""Scores the real-time long-term forecasts (v3 and v4) and writes artifacts/long_term.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from config import ARTIFACT_DIR  # noqa: E402
from forecasting.longterm import (HORIZONS, LONG_FEATURES, MODEL_SHARE, SELECTION_END, MonthlyDataset,  # noqa: E402
                                  realised_rows, shrinkage)
from forecasting.metrics import diebold_mariano, interval_metrics, point_metrics  # noqa: E402
from forecasting.protocol import TRAINING_DIR, WORK_DIR  # noqa: E402
from report_short import clean  # noqa: E402

CANDIDATES = {"Extra Trees": ["extra_trees"], "XGBoost": ["xgb"], "Ridge": ["ridge"], "Real-price mean reversion": ["reversion"],
              "Ridge + XGBoost": ["ridge", "xgb"], "Average of three": ["ridge", "xgb", "extra_trees"]}


def real_time_v4():
    return MODEL_SHARE * np.load(WORK_DIR / "long_extra_trees.npz")["pred"]


def main():
    data = MonthlyDataset(pd.read_parquet(TRAINING_DIR / "long_history.parquet"))
    stored = {n: np.load(WORK_DIR / f"long_{n}.npz")["pred"] for n in ("extra_trees", "xgb", "ridge", "reversion", "v3")}
    cut = int(np.searchsorted(data.periods, pd.Period(SELECTION_END))) + 1
    rows = np.arange(len(data.origins))

    # v3 as it ships: raw trees times its least-squares weight, here limited to what was known at the time.
    v3 = np.full_like(stored["v3"], np.nan)
    for j, h in enumerate(HORIZONS):
        for now in rows[np.isfinite(stored["v3"][:, j])]:
            past = np.arange(0, max(now - h, 0))
            past = past[np.isfinite(stored["v3"][past, j]) & np.isfinite(data.targets[h][past])]
            v3[now, j] = stored["v3"][now, j] * shrinkage(stored["v3"][past, j], data.targets[h][past], 0.0)
    v4 = real_time_v4()

    def ratio(pred, j, h, mask):
        ok = mask & np.isfinite(pred[:, j]) & np.isfinite(data.targets[h])
        y = data.targets[h][ok]
        return float(np.sqrt(np.mean((y - pred[ok, j]) ** 2) / np.mean(y ** 2))) if ok.sum() > 12 else None

    selection = []
    for share in (1.0, 0.5):
        for name, members in CANDIDATES.items():
            blend = share * np.mean([stored[m] for m in members], axis=0)
            dev = [ratio(blend, j, h, rows + h < cut) for j, h in enumerate(HORIZONS)]
            test = [ratio(blend, j, h, rows >= cut) for j, h in enumerate(HORIZONS)]
            selection.append({"model": name, "share": share, "development": float(np.mean(dev)), "test": float(np.mean(test)),
                              "selected": name == "Extra Trees" and share == MODEL_SHARE})
    selection.sort(key=lambda r: r["development"])

    metrics, coverage = {}, {}
    for j, h in enumerate(HORIZONS):
        ok = (rows >= cut) & np.isfinite(data.targets[h]) & np.isfinite(v3[:, j])
        base = data.origin_price[ok]
        actual = base * np.exp(data.targets[h][ok])
        entry = {}
        for name, pred in (("v4", v4), ("v3", v3), ("v3_raw", stored["v3"])):
            m = point_metrics(actual, base * np.exp(pred[ok, j]), base)
            error = (pred[ok, j] - data.targets[h][ok]) ** 2
            m["skill_log"] = (1 - np.sqrt(error.mean() / np.mean(data.targets[h][ok] ** 2))) * 100
            m["dm_p"] = diebold_mariano(error, data.targets[h][ok] ** 2, h)["p"]
            entry[name] = m
        entry["random_walk"] = point_metrics(actual, base, base)
        entry["n"], entry["independent"] = int(ok.sum()), int(ok.sum() // h)
        metrics[h] = entry

        # Interval check: at each origin the fan uses only errors already observed.
        low, high, low95, high95, index = [], [], [], [], np.flatnonzero(ok)
        for now in index:
            past = realised_rows(data, h, now)
            errors = data.targets[h][past] - v4[past, j]
            errors = errors[np.isfinite(errors)]
            a, b, c, d = np.quantile(errors - np.median(errors), [0.1, 0.9, 0.025, 0.975])
            low.append(a); high.append(b); low95.append(c); high95.append(d)
        centre = v4[index, j]
        coverage[h] = {level: interval_metrics(actual, base * np.exp(centre + np.array(lo)), base * np.exp(centre + np.array(hi)), share)
                       for level, lo, hi, share in (("80", low, high, 0.8), ("95", low95, high95, 0.95))}

    series = {}
    for h in (3, 6, 12, 24, 36):
        j = HORIZONS.index(h)
        ok = (rows >= cut) & np.isfinite(data.targets[h])
        base = data.origin_price[ok]
        series[h] = {"date": [str(p) for p in data.periods[ok] + h], "actual": base * np.exp(data.targets[h][ok]),
                     "v4": base * np.exp(v4[ok, j]), "v3": base * np.exp(v3[ok, j]), "origin": base}

    report = {"horizons": HORIZONS, "features": LONG_FEATURES, "model_share": MODEL_SHARE, "selection_end": SELECTION_END,
              "first_origin": str(data.origins[0].date()), "last_origin": str(data.origins[-1].date()), "n_origins": len(data.origins),
              "selection": selection, "metrics": metrics, "coverage": coverage, "series": series}
    path = ARTIFACT_DIR / "long_term.json"
    path.write_text(json.dumps(clean(report)), encoding="utf-8")
    print(f"wrote {path.name} ({path.stat().st_size / 1e6:.2f} MB)")
    for h, m in metrics.items():
        print(f"{h:2d}m n={m['n']:3d} skill v4 {m['v4']['skill_log']:+.1f}%  v3 {m['v3']['skill_log']:+.1f}%  v3 raw {m['v3_raw']['skill_log']:+.1f}%  "
              f"dm_p {m['v4']['dm_p']}  cover80 {coverage[h]['80']['coverage']:.0f}% cover95 {coverage[h]['95']['coverage']:.0f}%")


if __name__ == "__main__":
    main()
