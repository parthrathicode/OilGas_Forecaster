"""Metrics, engines and whether the published scores can be reproduced from the stored forecasts."""
import pickle

import numpy as np
import pytest

from config import ARTIFACT_DIR
from forecasting.metrics import diebold_mariano, interval_metrics, pinball_loss, point_metrics
from forecasting.protocol import ANCHORS, HORIZON, fill_anchors
from forecasting.shortterm import MEMBERS, stack_weights


@pytest.fixture(scope="module")
def engine():
    return pickle.load(open(ARTIFACT_DIR / "models" / "short_term.pkl", "rb"))


# --- metrics ---------------------------------------------------------------
def test_point_metrics_by_hand():
    m = point_metrics([110, 90], [105, 95], [100, 100])
    assert (m["mae"], m["rmse"], m["mse"], m["bias"], m["direction"]) == (5, 5, 25, 0, 100)
    assert m["mape"] == pytest.approx((5 / 110 + 5 / 90) / 2 * 100)
    assert m["skill_rmse"] == pytest.approx(50)


def test_random_walk_has_zero_skill_and_makes_no_call():
    actual, origin = np.array([101.0, 97, 103]), np.array([100.0, 100, 100])
    m = point_metrics(actual, origin, origin)
    assert m["skill_rmse"] == 0 and m["direction"] is None


def test_interval_score_punishes_misses():
    inside, outside = interval_metrics([5], [0], [10], 0.8), interval_metrics([12], [0], [10], 0.8)
    assert inside["winkler"] == pytest.approx(10) and outside["winkler"] == pytest.approx(10 + 10 * 2)
    assert (inside["coverage"], outside["coverage"]) == (100, 0)
    assert pinball_loss([10], [8], 0.9)[0] == pytest.approx(1.8) and pinball_loss([8], [10], 0.9)[0] == pytest.approx(0.2)


def test_diebold_mariano():
    rng = np.random.default_rng(1)
    base = rng.chisquare(1, 600)
    assert diebold_mariano(base * 0.5, base, 1)["p"] < 0.01
    assert diebold_mariano(rng.chisquare(1, 600), base, 1)["p"] > 0.05
    assert diebold_mariano(base, base, 5)["p"] is None


# --- engine ----------------------------------------------------------------
def test_anchor_interpolation():
    values = np.array([[a / 10 for a in ANCHORS]])
    np.testing.assert_allclose(fill_anchors(values)[0], np.arange(1, HORIZON + 1) / 10)


def test_stack_never_exceeds_one_and_finds_no_signal_in_noise():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(500, 30))
    assert sum(stack_weights({"noise": rng.normal(size=(500, 30))}, y).values()) < 0.1
    assert 0.5 < sum(stack_weights({"truth": y, "noise": rng.normal(size=(500, 30))}, y).values()) <= 1


def test_quantiles_are_ordered_and_widen(engine, dataset):
    last = len(dataset.price) - 1
    q = engine.quantile_paths(dataset, [last], [0.025, 0.1, 0.5, 0.9, 0.975])[0]
    assert np.isfinite(q).all() and (np.diff(q, axis=1) > 0).all()
    width = q[:, 3] - q[:, 1]
    assert width[29] > width[6] > width[0]


def test_higher_risk_means_a_wider_range(engine, dataset):
    last = [len(dataset.price) - 1]
    widths = [engine.scale(dataset, last, r)[0, 29] for r in (0.05, 0.35, 0.65, 0.95)]
    assert np.all(np.diff(widths) > 0)


def test_probability_agrees_with_the_quantiles(engine, dataset):
    last = len(dataset.price) - 1
    scale = engine.scale(dataset, [last])[0]
    q = engine.quantile_paths(dataset, [last], [0.1, 0.9])[0]
    assert engine.probability_below(q[29, 0], scale[29], 0.0, 30) == pytest.approx(0.1, abs=1e-6)
    assert engine.probability_below(q[29, 1], scale[29], 0.0, 30) == pytest.approx(0.9, abs=1e-6)


def test_forecast_ignores_later_prices(engine, dataset):
    """A forecast for an old date must be identical whether or not later data exist."""
    from features import build_features
    from forecasting.protocol import Dataset

    origin = 5000
    panel = dataset.panel.iloc[: origin + 1]
    short = Dataset(panel, build_features(panel))
    full_paths, cut_paths = engine.member_paths(dataset, [origin]), engine.member_paths(short, [origin])
    for name in MEMBERS:
        np.testing.assert_allclose(full_paths[name], cut_paths[name], rtol=1e-4, atol=1e-6)


def test_simulated_paths_match_the_stated_spread(engine, dataset):
    last = len(dataset.price) - 1
    paths = engine.simulate(dataset, last, n_paths=4000, seed=1)
    assert paths.shape == (4000, HORIZON)
    assert paths[:, -1].std() == pytest.approx(engine.scale(dataset, [last])[0, 29], rel=0.12)


def test_typical_path_looks_like_the_market(engine, dataset):
    from forecasting import paths

    last = len(dataset.price) - 1
    sigma = engine.scale(dataset, [last])[0]
    moves = paths.past_moves(dataset.log_price, dataset.sigma)
    shocks = paths.typical_shocks(moves, sigma)
    walk = paths.draw(np.zeros(HORIZON), sigma, shocks)
    daily = np.diff(walk, prepend=0)
    assert walk[-1] == pytest.approx(0, abs=1e-9)
    assert daily.std() == pytest.approx(sigma[-1] / np.sqrt(HORIZON), rel=0.35)
    assert np.abs(shocks).max() <= 2.4 and np.isin(np.round(shocks, 9), np.round(moves, 9)).all()
    np.testing.assert_array_equal(shocks, paths.typical_shocks(moves, sigma))


def test_accuracy_report_compares_like_with_like():
    import json

    from config import ARTIFACT_DIR
    from forecasting.protocol import DEV_END
    report = json.loads((ARTIFACT_DIR / "accuracy.json").read_text(encoding="utf-8"))
    assert report["period"][1] == DEV_END and len(report["models"]) == 19
    for h in ("1", "7", "15", "30"):
        assert len({m["scores"][h]["n"] for m in report["models"]}) == 1
    assert {"lstm", "v3_hybrid", "random_forest"} <= {m["key"] for m in report["models"]}
    still = next(m for m in report["models"] if m["key"] == "random_walk")
    assert still["scores"]["30"]["skill_rmse"] == 0 and still["scores"]["30"]["direction"] is None


def test_attention_is_a_distribution(engine, dataset):
    w = engine.attention(dataset, len(dataset.price) - 1)
    assert w.shape == (40,) and w.sum() == pytest.approx(1, abs=1e-4) and (w >= 0).all()


def test_long_term_engine(reports):
    import pandas as pd

    from forecasting.longterm import MonthlyDataset
    from forecasting.protocol import TRAINING_DIR

    long_engine = pickle.load(open(ARTIFACT_DIR / "models" / "long_term.pkl", "rb"))
    monthly = MonthlyDataset(pd.read_parquet(TRAINING_DIR / "long_history.parquet"))
    out = long_engine.predict(monthly.features.iloc[-1].to_numpy(), 80.0, pd.Timestamp("2026-12-28"))
    columns = ["q2.5", "q10", "q25", "q75", "q90", "q97.5"]
    assert len(out) == 36 and np.isfinite(out.to_numpy(float)).all()
    assert (np.diff(out[columns].to_numpy(float), axis=1) > 0).all()


# --- published results -----------------------------------------------------
@pytest.mark.parametrize("h", ["1", "7", "15", "30"])
def test_published_short_scores_follow_from_the_stored_forecasts(reports, dataset, h):
    lab = reports["short_term"]
    s = lab["series"][h]
    actual = np.array(s["actual"])
    rows = [dataset.position(d) for d in s["date"]]
    np.testing.assert_allclose(actual, dataset.price[rows], atol=0.006)          # the outcomes are market prices
    origin = dataset.price[np.array(rows) - int(h)]
    for ours, stored in (("v4", "ensemble"), ("v3", "v3_lstm")):
        again = point_metrics(actual, s[ours], origin)
        for key in ("rmse", "mae", "mape"):
            assert again[key] == pytest.approx(lab["metrics"][stored][h][key], abs=0.02), (ours, key)
    naive = point_metrics(actual, origin, origin)
    assert naive["rmse"] == pytest.approx(lab["metrics"]["random_walk"][h]["rmse"], abs=0.02)
    for level, lo, hi in (("v4_80", "lo80", "hi80"), ("v4_95", "lo95", "hi95")):
        covered = np.mean((actual >= np.array(s[lo]) - 0.005) & (actual <= np.array(s[hi]) + 0.005)) * 100
        assert covered == pytest.approx(lab["intervals"][level]["coverage"][int(h) - 1], abs=0.8)


def test_the_test_period_was_never_trained_on(reports, dataset):
    p = reports["short_term"]["protocol"]
    assert p["dev_end"] < p["test_start"] == reports["short_term"]["series"]["1"]["date"][0]
    assert p["gap_days"] == HORIZON


def test_published_long_scores_follow_from_the_stored_forecasts(reports):
    lab = reports["long_term"]
    for h, s in lab["series"].items():
        error = np.array(s["v4"]) - np.array(s["actual"])
        assert np.sqrt(np.mean(error ** 2)) == pytest.approx(lab["metrics"][h]["v4"]["rmse"], abs=0.02), h


def test_stack_weights_in_use_match_the_report(reports, engine):
    for name, weight in reports["short_term"]["weights"].items():
        assert engine.weights[name] == pytest.approx(weight, abs=1e-3)
