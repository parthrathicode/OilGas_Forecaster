"""
Volatility engine: how far could the price move?
================================================
The direction of crude over the next month is close to unpredictable, but the *size* of its
moves is not: volatility clusters, and the options market prices it. This module forecasts
the volatility of the next h days and turns it into a calibrated price distribution.

Scale model (HAR with implied volatility), fitted by least squares for each horizon h:

    log RV(t, t+h) = a + b1 log RV5 + b2 log RV20 + b3 log RV60 + b4 log OVX + b5 log VIX

Distribution: the h-day log return divided by its predicted scale is roughly identically
distributed, so its empirical quantiles on past data times today's scale give the range.
"""

from __future__ import annotations

import numpy as np

from features import FEATURE_NAMES
from forecasting.protocol import ANCHORS, HORIZON

QUANTILES = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)
HAR_FEATURES = {
    "har": ["rv_5", "rv_20", "rv_60"],
    "har_ovx": ["rv_5", "rv_20", "rv_60", "ovx", "vix"],
}
BOOST_FEATURES = ["rv_5", "rv_20", "rv_60", "atr_14", "ovx", "ovx_change_5", "vix", "drawdown_250", "ret_20",
                  "gpr_level", "gpr_shock", "brent_wti", "season_sin", "season_cos"]
DAYS = np.arange(1, HORIZON + 1)


def _columns(names):
    return [FEATURE_NAMES.index(name) for name in names]


def forward_log_vol(data, rows, h) -> np.ndarray:
    """Log annualised realised volatility over days t+1..t+h."""
    r2 = np.diff(data.log_price, prepend=data.log_price[0]) ** 2
    total = np.concatenate([[0.0], np.cumsum(r2)])
    rows = np.asarray(rows)
    end = np.minimum(rows + h, len(r2) - 1)
    mean = (total[end + 1] - total[rows + 1]) / h
    return np.log(np.sqrt(np.maximum(mean, 1e-6) * 252))


def _interpolate(values):
    """Anchor-horizon log volatilities to all 30 days."""
    return np.stack([np.interp(DAYS, ANCHORS, row) for row in values])


class HarModel:
    """Per-horizon linear regression on log volatilities. Closed form, five inputs, fully inspectable."""

    def __init__(self, kind="har_ovx"):
        self.kind, self.names = kind, HAR_FEATURES[kind]
        self.coef = None

    def fit(self, data, rows):
        A = np.column_stack([np.ones(len(rows)), data.X[np.ix_(rows, _columns(self.names))]])
        self.coef = np.stack([np.linalg.lstsq(A, forward_log_vol(data, rows, h), rcond=None)[0] for h in ANCHORS])
        return self

    def log_vol(self, X):
        """(rows x 30) log annualised volatility from a feature matrix."""
        A = np.column_stack([np.ones(len(X)), X[:, _columns(self.names)]])
        return _interpolate(A @ self.coef.T)


class BoostModel:
    """LightGBM on the same target, able to learn interactions between the drivers."""

    def __init__(self, **params):
        self.params = {"n_estimators": 200, "num_leaves": 7, "learning_rate": 0.03, "subsample": 0.7,
                       "subsample_freq": 1, "colsample_bytree": 0.6, "min_child_samples": 80, "reg_lambda": 10,
                       "n_jobs": 2, "random_state": 0, "verbose": -1, **params}

    def fit(self, data, rows):
        import lightgbm as lgb

        X = data.X[np.ix_(rows, _columns(BOOST_FEATURES))]
        self.models = [lgb.LGBMRegressor(**self.params).fit(X, forward_log_vol(data, rows, h)) for h in ANCHORS]
        return self

    def log_vol(self, X):
        return _interpolate(np.column_stack([m.predict(X[:, _columns(BOOST_FEATURES)]) for m in self.models]))


def scale_from_log_vol(log_vol) -> np.ndarray:
    """Standard deviation of the h-day log return."""
    return np.exp(log_vol) / np.sqrt(252) * np.sqrt(DAYS)


def standardised_quantiles(data, rows, scale, quantiles=QUANTILES, smooth=2) -> np.ndarray:
    """
    (30 x Q) empirical quantiles of return / predicted scale on ``rows``. Neighbouring horizons
    are pooled (+-``smooth`` days) to steady the tails. The sample mean is removed first, so a
    past bull or bear market is not projected forward as drift.
    """
    z = data.log_moves[rows] / scale
    z = z - np.nanmean(z, axis=0)
    out = np.zeros((HORIZON, len(quantiles)))
    for h in range(HORIZON):
        pool = z[:, max(0, h - smooth): h + smooth + 1].ravel()
        out[h] = np.quantile(pool[np.isfinite(pool)], quantiles)
    return out
