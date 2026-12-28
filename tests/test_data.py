"""Cleaning, alignment and leakage."""
import numpy as np
import pandas as pd
import pytest

import market_data as md
from features import FEATURE_NAMES, GPR_LAG_DAYS, LATE_SERIES, build_features, build_panel, rsi, stationarity
from forecasting.protocol import DEV_END, FOLDS, HORIZON, TEST_START


@pytest.fixture(scope="module")
def raw():
    frames = {name: md.load_snapshot(name) for name in md.SERIES}
    return frames, md.load_gpr(refresh=False)


@pytest.fixture(scope="module")
def built(raw):
    panel = build_panel(*raw)
    return panel, build_features(panel)


def test_negative_settlement_is_bridged():
    index = pd.bdate_range("2020-04-17", periods=3)
    frame = pd.DataFrame({"Open": [19, 17, 8.0], "High": [20, 18, 12.0], "Low": [17, -40, 6.0], "Close": [18.0, -37.63, 10.0]}, index=index)
    clean, report = md.clean_ohlc(frame, "wti")
    assert clean["close"].tolist() == [18.0, 18.0, 10.0] and report["implausible"] == 1
    assert (clean["low"] > 0).all()


def test_duplicates_and_gaps_are_counted():
    index = pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04"])
    clean, report = md.clean_ohlc(pd.DataFrame({"Close": [1, 2, np.nan, 4]}, index=index), "gold")
    assert clean["close"].tolist() == [2.0, 4.0]
    assert report["duplicates"] == 1 and report["missing_close"] == 1


def test_snapshot_is_tidy(raw):
    for name, frame in raw[0].items():
        assert frame.index.is_monotonic_increasing and frame.index.is_unique, name
        assert np.isfinite(frame["close"]).all() and (frame["close"] > 0).all(), name
        if {"open", "high", "low"} <= set(frame):
            assert (frame["high"] >= frame[["open", "close"]].max(axis=1) - 1e-9).all(), name
            assert (frame["low"] <= frame[["open", "close"]].min(axis=1) + 1e-9).all(), name


def test_no_feature_sees_the_future(raw, built):
    """Rewrites every price after a cut-off. Features up to that day must not move at all."""
    frames, gpr = raw
    cut = pd.Timestamp("2022-06-15")
    changed = {k: v.copy() for k, v in frames.items()}
    for frame in changed.values():
        columns = [c for c in ("open", "high", "low", "close") if c in frame]
        frame.loc[frame.index > cut, columns] *= 1.9
    gpr2 = gpr.copy()
    gpr2.loc[gpr2.index > cut] *= 3
    after = build_features(build_panel(changed, gpr2))
    before = built[1]
    pd.testing.assert_frame_equal(before.loc[:cut], after.loc[:cut])
    assert not np.allclose(before.loc[cut + pd.Timedelta(days=5):].fillna(0), after.loc[cut + pd.Timedelta(days=5):].fillna(0))


def test_late_markets_are_used_one_day_later(raw, built):
    """A market that settles after New York must not influence the same day's row."""
    frames, gpr = raw
    day = frames["wti"].index[-200]
    for name in LATE_SERIES:
        changed = {**frames, name: frames[name].copy()}
        changed[name].loc[changed[name].index == day, "close"] *= 5
        panel = build_panel(changed, gpr)
        assert panel.loc[day, name] == pytest.approx(built[0].loc[day, name]), name


def test_risk_index_waits_for_publication(raw, built):
    frames, gpr = raw
    day = frames["wti"].index[-200]
    changed = gpr.copy()
    changed.loc[changed.index > day - pd.Timedelta(days=GPR_LAG_DAYS)] *= 50
    assert build_panel(frames, changed).loc[day, "gpr_7"] == pytest.approx(built[0].loc[day, "gpr_7"])


def test_targets_line_up_with_prices(dataset):
    for origin in (2500, 4000, 5200):
        for h in (1, 7, 30):
            assert dataset.log_moves[origin, h - 1] == pytest.approx(np.log(dataset.price[origin + h] / dataset.price[origin]))
    assert np.isnan(dataset.log_moves[-1]).all()


def test_folds_are_chronological_with_a_gap(dataset):
    for start, end in [*FOLDS, (TEST_START, None)]:
        train, evaluation = dataset.fold_indices(start, end)
        # The last training outcome is known no later than the first evaluated origin.
        assert train[-1] + HORIZON <= evaluation[0]
        assert np.all(np.diff(train) == 1) and dataset.dates[evaluation[0] + 1] >= pd.Timestamp(start)
    assert pd.Timestamp(FOLDS[-1][1]) == pd.Timestamp(DEV_END) < pd.Timestamp(TEST_START)


def test_stored_training_features_match_the_code(dataset):
    """The table the models were trained on is what build_features produces today."""
    fresh = build_features(dataset.panel)[FEATURE_NAMES]
    np.testing.assert_allclose(fresh.to_numpy(float), dataset.X, rtol=1e-6, atol=1e-8, equal_nan=True)


def test_indicators():
    rising = pd.Series(np.arange(1.0, 60))
    assert rsi(rising).iloc[-1] == 100 and rsi(-rising + 100).iloc[-1] == 0
    noise = pd.Series(np.random.default_rng(0).normal(size=1500))
    assert stationarity(noise)["verdict"] == "stationary"
    assert stationarity(noise.cumsum())["verdict"] != "stationary"


def test_market_risk_is_bounded(raw):
    wti, ovx = raw[0]["wti"], raw[0]["ovx"]
    assert md.market_risk_index(ovx["close"], wti.index).dropna().between(0, 1).all()
