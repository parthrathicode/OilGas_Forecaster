"""
Short-term engine (v4): the 30-day price distribution
=====================================================
Two parts, each responsible for what the evidence says it can do.

**Centre.** A stack of three diverse models (ridge regression, an attention LSTM and a small
Transformer; the tree ensembles earned zero weight and were dropped). The weights are non-negative, sum to at most one and
are fitted on out-of-fold forecasts with a penalty towards zero. Whatever weight is left over
stays on "no change". If the models had no skill, the centre collapses to today's price
instead of drawing a confident line that history does not support.

**Spread.** The volatility engine (``volatility.py``) turns realised and option-implied
volatility into a calibrated range that widens in stressed markets.

The same class is fitted on development data for the test evaluation and on all data for the
live forecast, so the published scores describe the code that runs.
"""

from __future__ import annotations

import numpy as np

from features import FEATURE_NAMES
from forecasting.networks import make_sequences, parameter_count, predict_network, train_network
from forecasting.protocol import ANCHORS, HORIZON, SEQUENCE_CHANNELS, fill_anchors
from forecasting.volatility import HarModel, scale_from_log_vol, standardised_quantiles

GRID = np.round(np.concatenate([[0.005, 0.01, 0.015], np.arange(0.02, 0.981, 0.01), [0.985, 0.99, 0.995]]), 4)
TABULAR = ("ridge",)
NETWORKS = ("attention_lstm", "transformer")
MEMBERS = TABULAR + NETWORKS
LABELS = {"ridge": "Ridge regression", "extra_trees": "Extra Trees", "lightgbm": "LightGBM",
          "attention_lstm": "Attention LSTM", "transformer": "Transformer", "ensemble": "GeoCognitive v4",
          "random_walk": "Random walk"}
STACK_PENALTY = 0.2
NETWORK_SEEDS = (0, 1)


def _tabular(name):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {"ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=3000.0))}[name]()


def stack_weights(standardised_paths: dict, targets: np.ndarray, penalty: float = STACK_PENALTY) -> dict:
    """Non-negative ridge stack on volatility-scaled out-of-fold forecasts; the weights sum to at most one."""
    from scipy.optimize import nnls

    names = list(standardised_paths)
    X = np.stack([standardised_paths[n].ravel() for n in names], axis=1)
    y = targets.ravel()
    keep = np.isfinite(y)
    X, y = X[keep], y[keep]
    A = np.vstack([X, np.sqrt(penalty * len(y)) * np.eye(len(names))])
    w, _ = nnls(A, np.concatenate([y, np.zeros(len(names))]))
    return dict(zip(names, (w / max(1.0, w.sum())).tolist()))


class ShortTermEngine:
    horizon = HORIZON

    def __init__(self, weights: dict | None = None):
        self.weights = weights or {}
        self.models, self.networks, self.histories = {}, {}, {}
        self.info: dict = {}

    # -- training -----------------------------------------------------------
    def fit(self, data, rows, members=MEMBERS):
        rows = np.asarray(rows)
        self.har = HarModel("har_ovx").fit(data, rows)
        self.z = standardised_quantiles(data, rows, self._scale(data.X[rows]), GRID)
        self.risk_curve = self._ovx_percentiles(data.X[rows])
        targets = np.clip(data.targets, -4, 4)
        X = np.nan_to_num(data.X)
        for name in (m for m in members if m in TABULAR):
            self.models[name] = [_tabular(name).fit(X[rows], targets[rows, h - 1]) for h in ANCHORS]
        nets = [m for m in members if m in NETWORKS]
        if nets:
            raw = X[:, self._channels()]
            self.channel_mean, self.channel_std = raw[rows].mean(axis=0), raw[rows].std(axis=0) + 1e-6
            channels = self._sequence_channels(data)
            n_val = int(len(rows) * 0.12)
            fit, val = rows[: -(n_val + HORIZON)], rows[-n_val:]
            for name in nets:
                self.networks[name], self.histories[name] = [], []
                for seed in NETWORK_SEEDS:
                    model, history = train_network(name, make_sequences(channels, fit), targets[fit],
                                                   make_sequences(channels, val), targets[val], seed=seed)
                    self.networks[name].append(model)
                    self.histories[name].append(history)
        self.info = {
            "train_start": str(data.dates[rows[0]].date()), "train_end": str(data.dates[rows[-1]].date()),
            "n_train": int(len(rows)),
            "parameters": {name: parameter_count(models[0]) for name, models in self.networks.items()},
        }
        return self

    @staticmethod
    def _channels():
        return [FEATURE_NAMES.index(c) for c in SEQUENCE_CHANNELS]

    def _sequence_channels(self, data):
        raw = np.nan_to_num(data.X[:, self._channels()])
        return np.clip((raw - self.channel_mean) / self.channel_std, -5, 5)

    # -- centre -------------------------------------------------------------
    def member_paths(self, data, origins) -> dict[str, np.ndarray]:
        """Each model's own (origins x 30) log-return path, before stacking."""
        origins, out = np.asarray(origins), {}
        X = np.nan_to_num(data.X[origins])
        for name, models in self.models.items():
            anchors = np.column_stack([m.predict(X) for m in models])
            out[name] = fill_anchors(anchors * data.scale[origins][:, [h - 1 for h in ANCHORS]])
        if self.networks:
            sequences = make_sequences(self._sequence_channels(data), origins)
            for name, models in self.networks.items():
                out[name] = np.mean([predict_network(m, sequences) for m in models], axis=0) * data.scale[origins]
        return out

    def attention(self, data, origin: int) -> np.ndarray:
        """Weight the attention LSTM gives to each day of its input window, averaged over seeds."""
        import torch

        sequence = torch.from_numpy(make_sequences(self._sequence_channels(data), np.array([origin])).astype(np.float32))
        with torch.no_grad():
            return np.mean([m(sequence, return_attention=True)[1][0].numpy() for m in self.networks["attention_lstm"]], axis=0)

    def centre(self, paths: dict) -> np.ndarray:
        return sum(self.weights.get(name, 0.0) * path for name, path in paths.items())

    # -- spread -------------------------------------------------------------
    def _scale(self, X, risk=None):
        if risk is not None:
            X = X.copy()
            X[:, FEATURE_NAMES.index("ovx")] = np.interp(np.clip(risk, 0, 1), np.linspace(0, 1, 101), self.risk_curve)
        return scale_from_log_vol(self.har.log_vol(X))

    @staticmethod
    def _ovx_percentiles(X):
        values = X[:, FEATURE_NAMES.index("ovx")]
        return np.nanpercentile(values, np.arange(101))

    def scale(self, data, origins, risk=None) -> np.ndarray:
        """Predicted standard deviation of the 1..30-day log return. ``risk`` (0-1) replaces implied volatility
        with that percentile of its history: the risk control in the interface."""
        return self._scale(data.X[np.asarray(origins)], risk)

    def quantile_paths(self, data, origins, quantiles, centre=None, risk=None) -> np.ndarray:
        """(origins x 30 x Q) log-return quantiles."""
        scale = self.scale(data, origins, risk)
        z = np.stack([np.interp(quantiles, GRID, row) for row in self.z])
        centre = np.zeros_like(scale) if centre is None else centre
        return centre[:, :, None] + scale[:, :, None] * z[None]

    def probability_below(self, log_moves, scale_h, centre_h, horizon: int) -> np.ndarray:
        """P(h-day log return <= x) from the calibrated distribution."""
        z = (np.asarray(log_moves) - centre_h) / scale_h
        return np.interp(z, self.z[horizon - 1], GRID, left=GRID[0] / 2, right=1 - (1 - GRID[-1]) / 2)

    def simulate(self, data, origin: int, n_paths=400, seed=0, block=5, risk=None) -> np.ndarray:
        """
        Filtered historical simulation: 5-day blocks of past standardised returns, rescaled to the
        volatility forecast for each coming day. These are illustrations of how the price could
        travel, not forecasts, and their spread matches the calibrated range.
        """
        rng = np.random.default_rng(seed)
        daily = np.diff(data.log_price, prepend=data.log_price[0])
        first = 300
        z = np.clip(daily[first: origin + 1] / data.sigma[first - 1: origin], -6, 6)
        z = (z - z.mean()) / z.std()
        variance = np.maximum(np.diff(self.scale(data, [origin], risk)[0] ** 2, prepend=0.0), 1e-8)
        starts = rng.integers(0, len(z) - block, size=(n_paths, HORIZON // block + 1))
        blocks = z[starts[:, :, None] + np.arange(block)].reshape(n_paths, -1)[:, :HORIZON]
        return np.cumsum(blocks * np.sqrt(variance), axis=1)
