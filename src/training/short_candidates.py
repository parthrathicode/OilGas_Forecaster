"""
Development-fold comparison of every candidate for the 30-day forecast.

    python src/training/short_candidates.py --family linear|trees|boost|lstm|gru|...

Families are independent, so they can run side by side. Each writes its out-of-fold log-return
forecasts to ``artifacts/work``; the test period is never touched.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import torch  # noqa: E402

from features import FEATURE_NAMES  # noqa: E402
from forecasting.networks import ARCHITECTURES, make_sequences, predict_network, train_network  # noqa: E402
from forecasting.protocol import (ANCHORS, FOLDS, HORIZON, SEQUENCE_CHANNELS, WORK_DIR, fill_anchors,  # noqa: E402
                                  load_dataset, score_log_moves)

THREADS = 2


def tabular_models():
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "linear": {
            "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=3000.0)),
            "elastic_net": lambda: make_pipeline(StandardScaler(), ElasticNet(alpha=0.05, l1_ratio=0.3)),
        },
        "trees": {
            "random_forest": lambda: RandomForestRegressor(200, max_depth=5, min_samples_leaf=60, max_features=0.3,
                                                           n_jobs=THREADS, random_state=0),
            "extra_trees": lambda: ExtraTreesRegressor(300, max_depth=6, min_samples_leaf=50, max_features=0.4,
                                                       n_jobs=THREADS, random_state=0),
        },
        "boost": {
            "xgboost": lambda: xgb.XGBRegressor(n_estimators=150, max_depth=2, learning_rate=0.02, subsample=0.6,
                                                colsample_bytree=0.4, min_child_weight=60, reg_lambda=50,
                                                n_jobs=THREADS, random_state=0),
            "lightgbm": lambda: lgb.LGBMRegressor(n_estimators=150, num_leaves=5, learning_rate=0.02, subsample=0.6,
                                                  subsample_freq=1, colsample_bytree=0.4, min_child_samples=100,
                                                  reg_lambda=50, n_jobs=THREADS, random_state=0, verbose=-1),
        },
    }


def fit_tabular(factory, data, train, test):
    out = np.zeros((len(test), len(ANCHORS)))
    for j, h in enumerate(ANCHORS):
        y = np.clip(data.targets[train, h - 1], -4, 4)
        out[:, j] = factory().fit(np.nan_to_num(data.X[train]), y).predict(np.nan_to_num(data.X[test]))
        out[:, j] *= data.scale[test, h - 1]
    return fill_anchors(out)


def fit_network(arch, data, train, test, seeds=(0, 1), params=None, **options):
    columns = [FEATURE_NAMES.index(c) for c in SEQUENCE_CHANNELS]
    raw = np.nan_to_num(data.X[:, columns])
    mean, std = raw[train].mean(axis=0), raw[train].std(axis=0) + 1e-6
    channels = np.clip((raw - mean) / std, -5, 5)
    n_val = int(len(train) * 0.12)
    fit, val = train[: -(n_val + HORIZON)], train[-n_val:]     # purge gap inside the training data too
    y = np.clip(data.targets, -4, 4)
    seq_len = options.pop("seq_len", 40)
    X_fit, X_val, X_test = (make_sequences(channels, rows, seq_len) for rows in (fit, val, test))
    paths = []
    for seed in seeds:
        model, _ = train_network(arch, X_fit, y[fit], X_val, y[val], seed=seed, params=params, **options)
        paths.append(predict_network(model, X_test))
    return np.mean(paths, axis=0) * data.scale[test]


def statistical_forecasts(data, train, test):
    """Closed-form benchmarks, estimated on the training rows only."""
    r = np.diff(data.log_price, prepend=data.log_price[0])
    h = np.arange(1, HORIZON + 1)
    out = {"drift": np.tile(r[train].mean() * h, (len(test), 1))}
    kernel = np.array([data.log_price[t - 19: t + 1].mean() for t in test]) - data.log_price[test]
    out["moving_average"] = np.repeat(kernel[:, None], HORIZON, axis=1)

    from statsmodels.tsa.arima.model import ARIMA
    fitted = ARIMA(np.clip(r[train], -0.12, 0.12) * 100, order=(1, 0, 1), trend="c").fit()
    mu, phi, theta = (fitted.params[i] for i in range(3))
    mu /= 100
    shock = np.zeros(len(r))
    for t in range(1, len(r)):
        shock[t] = r[t] - (mu + phi * (r[t - 1] - mu) + theta * shock[t - 1])
    first = phi * (r[test] - mu) + theta * shock[test]
    out["arima"] = np.cumsum(mu + first[:, None] * phi ** (h - 1)[None, :], axis=1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True)
    family = parser.parse_args().family
    torch.set_num_threads(THREADS)
    data = load_dataset()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    started, results, origins = time.time(), {}, []
    for start, end in FOLDS:
        train, test = data.fold_indices(start, end)
        origins.append(test)
        if family == "statistical":
            forecasts = statistical_forecasts(data, train, test)
        elif family in ARCHITECTURES:
            forecasts = {family: fit_network(family, data, train, test)}
        else:
            forecasts = {name: fit_tabular(f, data, train, test) for name, f in tabular_models()[family].items()}
        for name, path in forecasts.items():
            results.setdefault(name, []).append(path)
    rows = np.concatenate(origins)
    for name, parts in results.items():
        path = np.concatenate(parts)
        np.savez_compressed(WORK_DIR / f"oof_{name}.npz", origins=rows, log_path=path)
        ratio = score_log_moves(data, rows, path)
        per_fold = [score_log_moves(data, o, p).mean() for o, p in zip(origins, parts)]
        print(f"{name:15s} ratio mean {ratio.mean():.4f}  h1 {ratio[0]:.4f} h7 {ratio[6]:.4f} h15 {ratio[14]:.4f} "
              f"h30 {ratio[29]:.4f}  folds {np.round(per_fold, 3)}  {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
