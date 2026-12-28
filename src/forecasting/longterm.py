"""
Long-term outlook: 1 to 36 months ahead
=======================================
At the end of every month the model asks: relative to *today's* price, where will the
monthly average be h months from now? One model per horizon, trained on origins since 1986.

Differences from v3, each fixing a measured problem:

* Forty years of prices (EIA spot + futures) instead of twenty-six, so more full cycles.
* Rolling daily windows sampled at month end, instead of a partly finished calendar month.
* A slow anchor, the inflation-adjusted price against its own long-run average, which is the
  main regularity the literature finds at multi-year horizons.
* The weight given to the model over "no change" is estimated only from forecasts whose outcome
  was already known at the time. v3 fitted that weight on the same errors it then reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (1, 2, 3, 6, 9, 12, 18, 24, 30, 36)
LONG_FEATURES = {
    "ret_1m": "Return over the past month",
    "ret_3m": "Return over the past 3 months",
    "ret_6m": "Return over the past 6 months",
    "ret_12m": "Return over the past 12 months",
    "vol_3m": "Realised volatility over 3 months",
    "vol_12m": "Realised volatility over 12 months",
    "gap_1y": "Price against its 1-year average",
    "gap_3y": "Price against its 3-year average",
    "real_gap_5y": "Inflation-adjusted price against its 5-year average",
    "real_gap_10y": "Inflation-adjusted price against its average over up to 10 years",
    "drawdown_2y": "Distance below the 2-year high",
    "season_sin": "Position in the year (sine)",
    "season_cos": "Position in the year (cosine)",
}
LONG_NAMES = list(LONG_FEATURES)


def long_features(history: pd.DataFrame) -> pd.DataFrame:
    """Daily, causal features. ``history`` has columns ``price`` and ``real``."""
    log_p, log_real = np.log(history["price"]), np.log(history["real"])
    r = log_p.diff()
    f = pd.DataFrame(index=history.index)
    for name, days in (("ret_1m", 21), ("ret_3m", 63), ("ret_6m", 126), ("ret_12m", 252)):
        f[name] = log_p.diff(days)
    f["vol_3m"] = r.rolling(63).std() * np.sqrt(252)
    f["vol_12m"] = r.rolling(252).std() * np.sqrt(252)
    f["gap_1y"] = log_p - log_p.rolling(252).mean()
    f["gap_3y"] = log_p - log_p.rolling(756).mean()
    f["real_gap_5y"] = log_real - log_real.rolling(1260, min_periods=756).mean()
    f["real_gap_10y"] = log_real - log_real.rolling(2520, min_periods=756).mean()
    f["drawdown_2y"] = log_p - log_p.rolling(504).max()
    angle = 2 * np.pi * history.index.dayofyear / 365.25
    f["season_sin"], f["season_cos"] = np.sin(angle), np.cos(angle)
    return f[LONG_NAMES]


class MonthlyDataset:
    """Month-end origins with features and the h-month-ahead log move of the monthly average."""

    def __init__(self, history: pd.DataFrame):
        self.features = long_features(history).dropna()
        price = history["price"]
        month_average = price.resample("ME").mean()
        # The current month is incomplete, so its average is not used as an outcome.
        if price.index[-1] < price.index[-1] + pd.offsets.BMonthEnd(0):
            month_average = month_average.iloc[:-1]
        month_end = price.groupby(price.index.to_period("M")).apply(lambda s: s.index[-1])
        month_end = pd.DatetimeIndex([d for d in month_end if d in self.features.index])
        if month_end[-1] == price.index[-1] and price.index[-1] < price.index[-1] + pd.offsets.BMonthEnd(0):
            month_end = month_end[:-1]
        self.origins = month_end
        self.periods = month_end.to_period("M")
        self.X = self.features.loc[month_end].to_numpy()
        self.origin_price = price.loc[month_end].to_numpy()
        average = pd.Series(month_average.to_numpy(), index=month_average.index.to_period("M"))
        self.targets = {h: np.log(average.reindex(self.periods + h).to_numpy() / self.origin_price) for h in HORIZONS}
        self.price = price


def realised_rows(data: MonthlyDataset, h: int, now: int) -> np.ndarray:
    """Training rows whose h-month outcome was complete before origin ``now``."""
    rows = np.arange(0, now - h)
    return rows[np.isfinite(data.targets[h][rows])]


def shrinkage(predictions, outcomes, prior_strength=0.5) -> float:
    """
    Least-squares weight on the model versus "no change", pulled towards zero by a prior and
    limited to [0, 1]. Only pass forecasts whose outcomes were known at decision time.
    """
    predictions, outcomes = np.asarray(predictions), np.asarray(outcomes)
    if len(predictions) < 24:
        return 0.0
    energy = float(np.sum(predictions ** 2))
    if energy == 0:
        return 0.0
    return float(np.clip(np.sum(predictions * outcomes) / (energy * (1 + prior_strength)), 0, 1))


MODEL_SHARE = 0.5      # fixed equal-weight combination of the trees with "no change"
SELECTION_END = "2010-12"
FAN = (0.025, 0.1, 0.25, 0.75, 0.9, 0.975)


def new_model():
    """Selected on outcomes known by the end of 2010; see training/report_long.py."""
    from sklearn.ensemble import ExtraTreesRegressor

    return ExtraTreesRegressor(150, max_depth=4, min_samples_leaf=20, max_features=0.5, n_jobs=2, random_state=0)


class LongTermEngine:
    """One forest per horizon plus an error fan measured on real-time forecasts."""

    def fit(self, data: MonthlyDataset, real_time_errors: dict[int, np.ndarray]):
        self.models = {}
        for h in HORIZONS:
            rows = np.flatnonzero(np.isfinite(data.targets[h]))
            self.models[h] = new_model().fit(data.X[rows], data.targets[h][rows])
        self.fan = {}
        for h, errors in real_time_errors.items():
            errors = errors[np.isfinite(errors)]
            self.fan[h] = np.quantile(errors - np.median(errors), FAN)
        self.trained_to = str(data.origins[-1].date())
        self.importance = np.mean([m.feature_importances_ for m in self.models.values()], axis=0)
        return self

    def predict(self, features_row: np.ndarray, price: float, start: pd.Timestamp, months: int = 36) -> pd.DataFrame:
        """Monthly-average forecasts for the next 36 months, starting from the latest daily price."""
        anchors = np.array((0,) + HORIZONS, dtype=float)
        steps = np.arange(1, months + 1)
        centre = [0.0] + [MODEL_SHARE * float(self.models[h].predict(features_row[None])[0]) for h in HORIZONS]
        path = np.interp(steps, anchors, centre)
        out = {"price": price * np.exp(path)}
        for i, q in enumerate(FAN):
            # Uncertainty grows with the square root of time between anchors.
            spread = np.interp(np.sqrt(steps), np.sqrt(anchors), [0.0] + [self.fan[h][i] for h in HORIZONS])
            out[f"q{q * 100:g}"] = price * np.exp(path + spread)
        index = pd.period_range(start.to_period("M") + 1, periods=months, freq="M").to_timestamp("M").normalize()
        return pd.DataFrame(out, index=pd.DatetimeIndex(index, name="date"))
