"""Turns the stored development and test forecasts into artifacts/short_term.json for the Model Lab."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from config import ARTIFACT_DIR  # noqa: E402
from features import FEATURE_NAMES, FEATURES  # noqa: E402
from final_short import EVENTS  # noqa: E402
from forecasting.metrics import METRIC_HELP, diebold_mariano, interval_metrics, pinball_loss, point_metrics  # noqa: E402
from forecasting.protocol import (ANCHORS, DEV_END, FOLDS, HORIZON, TEST_START, TRAIN_START, WORK_DIR,  # noqa: E402
                                  load_dataset, score_log_moves)
from forecasting.shortterm import GRID, LABELS, MEMBERS, stack_weights  # noqa: E402
from forecasting.volatility import BOOST_FEATURES, DAYS, QUANTILES, forward_log_vol, standardised_quantiles  # noqa: E402

KEY_HORIZONS = (1, 7, 15, 30)
NAMES = {**LABELS, "v3_lstm": "v3 LSTM + patterns", "v3_hybrid": "v3 risk-aware LSTM", "lstm": "LSTM",
         "stacked_lstm": "Stacked LSTM", "gru": "GRU", "tcn": "Temporal CNN", "xgboost": "XGBoost",
         "random_forest": "Random Forest", "elastic_net": "Elastic Net", "arima": "ARIMA(1,0,1)",
         "drift": "Random walk with drift", "moving_average": "20-day moving average"}
DENSITY_NAMES = {"constant": "Constant width", "ewma": "EWMA volatility", "garch": "GARCH(1,1)-t", "har": "HAR",
                 "har_ovx": "HAR + implied volatility", "lightgbm_vol": "LightGBM volatility", "q_lstm": "Quantile LSTM",
                 "q_gru": "Quantile GRU", "q_attention_lstm": "Quantile attention LSTM", "q_tcn": "Quantile TCN"}


def clean(value, digits=4):
    """JSON-safe, rounded copy of nested numpy / pandas data."""
    if isinstance(value, dict):
        return {str(k): clean(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v, digits) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist(), digits)
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def hit_rate_test(call, move, horizon):
    """Two-sided HAC test of the hit rate against 50%, allowing for overlapping windows."""
    hits = (np.sign(call) == np.sign(move)).astype(float)
    result = diebold_mariano(hits, np.full(len(hits), 0.5), horizon)
    return {"hit_rate": hits.mean() * 100, "p": result["p"], "independent": len(hits) // horizon,
            "always_up": float(np.mean(move > 0) * 100)}


def main():
    data = load_dataset()
    v4, v3 = (pickle.load(open(WORK_DIR / f"test_{n}.pkl", "rb")) for n in ("v4", "v3"))
    origins, engine = v4["origins"], v4["engine"]
    start_price, moves = data.price[origins], data.log_moves[origins]
    dates = data.dates
    test_paths = {"ensemble": v4["centre"], **v4["paths"], "v3_lstm": v3["lstm"], "v3_hybrid": v3["hybrid"],
                  "random_walk": np.zeros_like(moves)}
    naive_scale = float(np.mean(np.abs(np.diff(data.price[data.position("2010-01-01"): data.position(TEST_START)]))))

    # -- point accuracy on the test period --------------------------------------------------
    metrics, curves = {}, {}
    for name, path in test_paths.items():
        per_h = {}
        for h in range(1, HORIZON + 1):
            actual, forecast = start_price * np.exp(moves[:, h - 1]), start_price * np.exp(path[:, h - 1])
            per_h[h] = point_metrics(actual, forecast, start_price, naive_scale)
            if h in KEY_HORIZONS and name != "random_walk":
                per_h[h]["dm_p"] = diebold_mariano((forecast - actual) ** 2, (start_price - actual) ** 2, h)["p"]
        metrics[name] = {h: per_h[h] for h in KEY_HORIZONS}
        curves[name] = {k: [per_h[h][k] for h in per_h] for k in ("rmse", "mae", "mape", "skill_rmse", "direction")}
    known = np.isfinite(moves[:, 29])
    direction_test = hit_rate_test(v4["centre"][known, 29], moves[known, 29], 30)

    # -- distribution accuracy --------------------------------------------------------------
    train, _ = data.fold_indices(TEST_START, None)
    daily = np.diff(data.log_price, prepend=data.log_price[0])
    constant = np.tile(daily[train].std() * np.sqrt(DAYS), (len(train), 1))
    z_constant = standardised_quantiles(data, train, constant)
    v4_q = v4["centre"][:, :, None] + v4["scale"][:, :, None] * np.stack([np.interp(QUANTILES, GRID, r) for r in engine.z])[None]
    constant_q = np.tile(constant[0], (len(origins), 1))[:, :, None] * z_constant[None]
    ranges = {"v4_80": (v4_q[:, :, 1], v4_q[:, :, 5], 0.8), "v4_95": (v4_q[:, :, 0], v4_q[:, :, 6], 0.95),
              "constant_80": (constant_q[:, :, 1], constant_q[:, :, 5], 0.8),
              "v3_80": (v3["hybrid_q"][:, 0], v3["hybrid_q"][:, 2], 0.8)}
    intervals = {}
    for name, (low, high, level) in ranges.items():
        per_h = [interval_metrics(start_price * np.exp(moves[:, i]), start_price * np.exp(low[:, i]),
                                  start_price * np.exp(high[:, i]), level) for i in range(HORIZON)]
        intervals[name] = {k: [m[k] for m in per_h] for k in per_h[0]}
        intervals[name]["mean_coverage"] = float(np.mean(intervals[name]["coverage"]))
    crps = [np.nanmean(pinball_loss(moves, v4_q[:, :, i], q), axis=0) for i, q in enumerate(QUANTILES)]
    crps_c = [np.nanmean(pinball_loss(moves, constant_q[:, :, i], q), axis=0) for i, q in enumerate(QUANTILES)]
    pinball_ratio = np.mean(crps, axis=0) / np.mean(crps_c, axis=0)

    # Calibration: how often did the outcome fall below each stated quantile?
    levels = np.round(np.arange(0.05, 0.96, 0.05), 2)
    pit = np.stack([engine.probability_below(moves[:, h - 1], v4["scale"][:, h - 1], v4["centre"][:, h - 1], h)
                    for h in KEY_HORIZONS], axis=1)
    calibration = {h: [float(np.mean(pit[np.isfinite(moves[:, h - 1]), j] <= q) * 100) for q in levels]
                   for j, h in enumerate(KEY_HORIZONS)}

    # Probability of a large move: something the distribution can be checked on as a classifier.
    from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
    big = {}
    for h, threshold in ((7, 0.05), (30, 0.10)):
        ok = np.isfinite(moves[:, h - 1])
        s, c = v4["scale"][ok, h - 1], v4["centre"][ok, h - 1]
        up, down = np.log(1 + threshold), np.log(1 - threshold)
        p = 1 - engine.probability_below(np.full(ok.sum(), up), s, c, h) + engine.probability_below(np.full(ok.sum(), down), s, c, h)
        truth = ((moves[ok, h - 1] > up) | (moves[ok, h - 1] < down)).astype(int)
        past = data.log_moves[train, h - 1]
        base = float(np.mean((past > up) | (past < down)))
        fpr, tpr, _ = roc_curve(truth, p)
        bins = np.quantile(p, np.linspace(0, 1, 6))
        groups = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 4)
        keep = np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int)
        big[f"{h}"] = {"threshold": threshold * 100, "auc": roc_auc_score(truth, p), "brier": brier_score_loss(truth, p),
                       "brier_skill": (1 - brier_score_loss(truth, p) / np.mean((truth - base) ** 2)) * 100,
                       "event_rate": truth.mean() * 100, "training_rate": base * 100, "fpr": fpr[keep], "tpr": tpr[keep],
                       "reliability": [{"forecast": p[groups == g].mean() * 100, "observed": truth[groups == g].mean() * 100,
                                        "n": int((groups == g).sum())} for g in range(5)]}

    # -- series for the actual-vs-predicted, residual and rolling charts ---------------------
    series, qq = {}, {}
    from scipy.stats import norm
    for h in KEY_HORIZONS:
        ok = np.isfinite(moves[:, h - 1])
        o = origins[ok]
        price = data.price[o]
        q = v4_q[ok, h - 1]
        series[h] = {"date": [f"{dates[i + h]:%Y-%m-%d}" for i in o], "origin": price, "actual": data.price[o + h],
                     "v4": price * np.exp(v4["centre"][ok, h - 1]), "v3": price * np.exp(v3["lstm"][ok, h - 1]),
                     "lo95": price * np.exp(q[:, 0]), "lo80": price * np.exp(q[:, 1]),
                     "hi80": price * np.exp(q[:, 5]), "hi95": price * np.exp(q[:, 6])}
        residual = (moves[ok, h - 1] - v4["centre"][ok, h - 1]) / v4["scale"][ok, h - 1]
        probabilities = np.linspace(0.01, 0.99, 50)
        qq[h] = {"normal": norm.ppf(probabilities), "observed": np.quantile((residual - residual.mean()) / residual.std(), probabilities)}
    window = 120
    frame = pd.DataFrame({n: (start_price * np.exp(test_paths[n][:, 29]) - start_price * np.exp(moves[:, 29])) ** 2
                          for n in ("ensemble", "v3_lstm", "random_walk")}, index=dates[origins])[known]
    inside = pd.Series((moves[:, 29] >= v4_q[:, 29, 1]) & (moves[:, 29] <= v4_q[:, 29, 5]), index=dates[origins])[known]
    rolling = np.sqrt(frame.rolling(window).mean()).dropna()
    rolling_out = {"date": [f"{d:%Y-%m-%d}" for d in rolling.index], **{c: rolling[c].to_numpy() for c in rolling},
                   "coverage": inside.rolling(window).mean().dropna().to_numpy() * 100, "window": window}

    # -- development comparison ---------------------------------------------------------------
    stored = {p.stem[4:]: np.load(p) for p in WORK_DIR.glob("oof_*.npz")}
    dev_origins = stored["ridge"]["origins"]
    folds = [data.fold_indices(a, b)[1] for a, b in FOLDS]
    fold_id = np.concatenate([[i] * len(f) for i, f in enumerate(folds)])
    scale, target = data.scale[dev_origins], data.targets[dev_origins]

    def fold_ratio(path, k):
        rows = fold_id == k
        error = (path[rows] / scale[rows] - target[rows]) ** 2
        return float(np.mean(np.sqrt(np.nanmean(error, axis=0) / np.nanmean(target[rows] ** 2, axis=0))))

    leaderboard = []
    for name, z in stored.items():
        per_fold = [fold_ratio(z["log_path"], k) for k in range(len(folds))]
        leaderboard.append({"model": NAMES.get(name, name), "key": name, "folds": per_fold, "score": float(np.mean(per_fold)),
                            "pooled": float(score_log_moves(data, dev_origins, z["log_path"]).mean()),
                            "weight": engine.weights.get(name, 0.0)})
    held_out = []
    for k in range(len(folds)):
        rows = fold_id != k
        w = stack_weights({n: stored[n]["log_path"][rows] / scale[rows] for n in MEMBERS}, target[rows])
        held_out.append(fold_ratio(sum(w[n] * stored[n]["log_path"] for n in MEMBERS), k))
    leaderboard.append({"model": "GeoCognitive v4 (stack)", "key": "ensemble", "folds": held_out, "score": float(np.mean(held_out)),
                        "pooled": None, "weight": None})
    leaderboard.append({"model": "Random walk", "key": "random_walk", "folds": [1.0] * 4, "score": 1.0, "pooled": 1.0, "weight": None})
    leaderboard.sort(key=lambda r: r["score"])

    density = {p.stem[8:]: np.load(p)["q"].astype(float) for p in WORK_DIR.glob("density_*.npz")}

    def density_loss(q, k):
        rows = fold_id == k
        truth = data.log_moves[dev_origins[rows]]
        return np.mean([np.nanmean(pinball_loss(truth, q[rows][:, :, i], level), axis=0) for i, level in enumerate(QUANTILES)], axis=0)

    reference = [density_loss(density["constant"], k) for k in range(len(folds))]
    truth = data.log_moves[dev_origins]
    density_board = sorted(({"model": DENSITY_NAMES[n], "key": n,
                             "folds": [float(np.mean(density_loss(q, k) / reference[k])) for k in range(len(folds))],
                             "coverage80": float(np.nanmean((truth >= q[:, :, 1]) & (truth <= q[:, :, 5])) * 100),
                             "coverage95": float(np.nanmean((truth >= q[:, :, 0]) & (truth <= q[:, :, 6])) * 100)}
                            for n, q in density.items()), key=lambda r: np.mean(r["folds"]))
    for row in density_board:
        row["score"] = float(np.mean(row["folds"]))

    # -- overfitting: the same score on training, development and test data --------------------
    train_rows = v4["train_rows"]
    overfitting = [{"model": LABELS[n], "train": float(score_log_moves(data, train_rows, v4["train_paths"][n]).mean()),
                    "development": next(r["pooled"] for r in leaderboard if r["key"] == n),
                    "test": float(score_log_moves(data, origins, v4["paths"][n]).mean())} for n in MEMBERS]

    # -- crisis episodes ------------------------------------------------------------------------
    crisis_v3 = pickle.load(open(WORK_DIR / "crisis_v3.pkl", "rb"))
    crises = []
    for key, (label, last_day) in EVENTS.items():
        origin = data.position(last_day)
        if origin in set(origins.tolist()):
            row = int(np.flatnonzero(origins == origin)[0])
            centre, q = v4["centre"][row], v4_q[row]
        else:
            row = int(np.flatnonzero(dev_origins == origin)[0])
            rows = fold_id != fold_id[row]
            w = stack_weights({n: stored[n]["log_path"][rows] / scale[rows] for n in MEMBERS}, target[rows])
            centre = sum(w[n] * stored[n]["log_path"][row] for n in MEMBERS)
            q = centre[:, None] + density["har_ovx"][row]
        base, actual = data.price[origin], data.price[origin + 1: origin + 31]
        history = slice(origin - 60, origin + 1)
        crises.append({
            "key": key, "label": label, "origin": last_day, "origin_price": base,
            "history": {"date": [f"{d:%Y-%m-%d}" for d in dates[history]], "price": data.price[history]},
            "date": [f"{d:%Y-%m-%d}" for d in dates[origin + 1: origin + 31]], "actual": actual,
            "v4": base * np.exp(centre), "v3": base * np.exp(crisis_v3[key]), "lo80": base * np.exp(q[:, 1]),
            "hi80": base * np.exp(q[:, 5]), "lo95": base * np.exp(q[:, 0]), "hi95": base * np.exp(q[:, 6]),
            "move": (actual[-1] / base - 1) * 100,
            "mape_v4": np.mean(np.abs(base * np.exp(centre) - actual) / actual) * 100,
            "mape_v3": np.mean(np.abs(base * np.exp(crisis_v3[key]) - actual) / actual) * 100,
            "mape_rw": np.mean(np.abs(base - actual) / actual) * 100,
            "inside95": float(np.mean((actual >= base * np.exp(q[:, 0])) & (actual <= base * np.exp(q[:, 6]))) * 100)})

    # -- explanation: what moves the predicted volatility ----------------------------------------
    # XGBoost's exact TreeSHAP. (LightGBM and PyTorch load different OpenMP runtimes on Windows and
    # crash when used in one process, so LightGBM only runs in its own experiment script.)
    import xgboost as xgb
    columns = [FEATURE_NAMES.index(n) for n in BOOST_FEATURES]
    model = xgb.XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.7, colsample_bytree=0.6,
                             min_child_weight=80, reg_lambda=10, n_jobs=4, random_state=0
                             ).fit(data.X[np.ix_(train, columns)], forward_log_vol(data, train, 20))
    sample = origins[::4]
    shap = model.get_booster().predict(xgb.DMatrix(data.X[np.ix_(sample, columns)]), pred_contribs=True)[:, :-1]
    order = np.argsort(-np.abs(shap).mean(axis=0))
    values = data.X[np.ix_(sample, columns)]
    ranks = np.argsort(np.argsort(values, axis=0), axis=0) / (len(sample) - 1)
    shap_out = [{"feature": BOOST_FEATURES[i], "label": FEATURES[BOOST_FEATURES[i]][1], "importance": np.abs(shap[:, i]).mean(),
                 "values": shap[::2, i], "rank": ranks[::2, i]} for i in order]
    shap_check = float(np.corrcoef(model.predict(data.X[np.ix_(sample, columns)]), forward_log_vol(data, sample, 20))[0, 1])
    ridge = engine.models["ridge"][ANCHORS.index(30)]
    har = engine.har
    har_std = data.X[np.ix_(train, [FEATURE_NAMES.index(n) for n in har.names])].std(axis=0)

    # -- Optuna search ----------------------------------------------------------------------------
    trials = []
    try:
        from tune_quantile_net import STUDY, storage
        import optuna
        study = optuna.load_study(study_name=STUDY, storage=storage())
        trials = [{"number": t.number, "value": t.value, "state": t.state.name, "params": t.params} for t in study.trials]
    except Exception as exc:
        print("no Optuna study:", exc)

    report = {
        "protocol": {"train_start": TRAIN_START, "dev_end": DEV_END, "test_start": TEST_START, "folds": FOLDS,
                     "test_end": f"{dates[-1]:%Y-%m-%d}", "n_train": int(len(train)), "n_test": int(len(origins)),
                     "n_test_full": int(known.sum()), "gap_days": HORIZON, "n_features": len(FEATURE_NAMES)},
        "names": NAMES, "metric_help": METRIC_HELP, "weights": engine.weights, "metrics": metrics, "curves": curves,
        "direction_test": direction_test, "intervals": intervals, "pinball_ratio": pinball_ratio,
        "calibration": {"levels": levels * 100, "observed": calibration}, "big_move": big, "series": series, "qq": qq,
        "rolling": rolling_out, "leaderboard": leaderboard, "density_leaderboard": density_board, "overfitting": overfitting,
        "crises": crises, "learning_curves": {**{n: engine.histories[n][0] for n in engine.histories}, "v3_lstm": v3["histories"]["lstm"]},
        "parameters": engine.info["parameters"], "shap": {"features": shap_out, "correlation": shap_check},
        "ridge_coefficients": sorted(({"feature": n, "label": FEATURES[n][1], "value": c} for n, c in
                                      zip(FEATURE_NAMES, ridge[-1].coef_)), key=lambda r: -abs(r["value"]))[:15],
        "har": {"names": har.names, "horizons": ANCHORS, "elasticity": har.coef[:, 1:], "std_effect": har.coef[:, 1:] * har_std},
        "optuna": trials,
    }
    ARTIFACT_DIR.mkdir(exist_ok=True)
    path = ARTIFACT_DIR / "short_term.json"
    path.write_text(json.dumps(clean(report)), encoding="utf-8")
    print(f"wrote {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
    for h in KEY_HORIZONS:
        print(h, {n: (round(metrics[n][h]["rmse"], 3), round(metrics[n][h]["skill_rmse"], 2)) for n in ("ensemble", "v3_lstm", "random_walk")})
    print("direction", clean(direction_test), "| coverage", {k: round(v["mean_coverage"], 1) for k, v in intervals.items()})
    print("winkler 30d", {k: round(v["winkler"][29], 2) for k, v in intervals.items()}, "pinball ratio", pinball_ratio.mean().round(4))
    print("big move", {h: {k: round(float(v[k]), 3) for k in ("auc", "brier_skill", "event_rate", "training_rate")} for h, v in big.items()})
    print("overfitting", clean(overfitting))
    for c in crises:
        print(c["label"], {k: round(float(c[k]), 1) for k in ("move", "mape_v4", "mape_v3", "mape_rw", "inside95")})


if __name__ == "__main__":
    main()
