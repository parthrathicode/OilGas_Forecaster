"""
Real-time simulation of the long-term models.

    python src/training/long_candidates.py --model reversion|ridge|xgb|xgb_v3params|extra_trees|v3

At every month-end the model is trained only on outcomes known by then, and forecasts 1-36 months
ahead. Predictions are written to artifacts/work/long_<model>.npz; combination happens afterwards.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
from forecasting.longterm import HORIZONS, LONG_NAMES, MonthlyDataset, realised_rows  # noqa: E402
from forecasting.protocol import TRAINING_DIR, WORK_DIR  # noqa: E402

FIRST_ORIGIN, MIN_TRAIN = "1998-01", 60


def factories():
    import xgboost as xgb
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    gap = LONG_NAMES.index("real_gap_10y")
    return {
        "reversion": lambda: make_pipeline(FunctionTransformer(lambda X: X[:, [gap]]), LinearRegression()),
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=200.0)),
        "xgb": lambda: xgb.XGBRegressor(n_estimators=80, max_depth=2, learning_rate=0.04, subsample=0.7,
                                        colsample_bytree=0.5, min_child_weight=20, reg_lambda=20, n_jobs=2, random_state=0),
        "extra_trees": lambda: ExtraTreesRegressor(150, max_depth=4, min_samples_leaf=20, max_features=0.5, n_jobs=2,
                                                   random_state=0),
    }


def run(name, data):
    make, start = factories()[name], int(np.searchsorted(data.periods, pd.Period(FIRST_ORIGIN)))
    out = np.full((len(data.origins), len(HORIZONS)), np.nan)
    for j, h in enumerate(HORIZONS):
        for now in range(start, len(data.origins), 6):          # refit twice a year
            rows = realised_rows(data, h, now)
            if len(rows) < MIN_TRAIN:
                continue
            block = np.arange(now, min(now + 6, len(data.origins)))
            out[block, j] = make().fit(data.X[rows], data.targets[h][rows]).predict(data.X[block])
    return out


def run_v3(data, history):
    """The v3 model (XGBoost on calendar-month averages since 2000) under the same real-time rules."""
    from forecasting.baseline_v3_long import LongTermForecaster

    engine = LongTermForecaster()
    price = history["price"].loc["2000-08-23":]
    monthly = price.resample("ME").mean()
    monthly.index = monthly.index.to_period("M")
    stamped = monthly.copy()
    stamped.index = stamped.index.to_timestamp("M")
    features = engine.engineer_features(stamped)
    features.index = monthly.index
    log_m = np.log(monthly)
    out = np.full((len(data.origins), len(HORIZONS)), np.nan)
    for j, h in enumerate(HORIZONS):
        frame = features.join((log_m.shift(-h) - log_m).rename("y")).loc[lambda d: d.drop(columns="y").notna().all(axis=1)]
        model = None
        for now, period in enumerate(data.periods):
            if period not in frame.index:
                continue
            train = frame.loc[: period - h - 1].dropna()   # outcome month complete before this origin
            if len(train) < 48:
                continue
            if model is None or now % 6 == 0:
                model = engine._new_model().set_params(n_jobs=2).fit(train.drop(columns="y").values, train["y"].values)
            out[now, j] = model.predict(frame.loc[[period]].drop(columns="y").values)[0]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    name = parser.parse_args().model
    started = time.time()
    history = pd.read_parquet(TRAINING_DIR / "long_history.parquet")
    data = MonthlyDataset(history)
    out = run_v3(data, history) if name == "v3" else run(name, data)
    np.savez_compressed(WORK_DIR / f"long_{name}.npz", pred=out)
    text = []
    for j, h in enumerate(HORIZONS):
        y, p = data.targets[h], out[:, j]
        ok = np.isfinite(y) & np.isfinite(p)
        text.append(f"{h}m {np.sqrt(np.mean((y[ok] - p[ok]) ** 2) / np.mean(y[ok] ** 2)):.3f}")
    print(f"{name:12s} RMSE ratio vs no change: {'  '.join(text)}  (n={ok.sum()}, {time.time() - started:.0f}s)")
