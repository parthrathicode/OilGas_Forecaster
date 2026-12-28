"""
Experimental protocol for the 30-day models
===========================================
One module defines what counts as training, validation and test data, so no script can
quietly use a different split.

* **Development data**: everything up to ``DEV_END``. Architectures, features, hyper-parameters
  and ensemble weights are chosen here using four expanding-window folds.
* **Test data**: from ``TEST_START``. The same window the v3 project was scored on, used once.
* **Purge gap**: a training sample is only allowed if its 30-day outcome was known before the
  first forecast it is evaluated on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import ROOT
from features import FEATURE_NAMES

HORIZON = 30
ANCHORS = (1, 2, 3, 5, 7, 10, 15, 20, 25, 30)
TRAIN_START = "2008-07-01"
DEV_END = "2023-08-03"
TEST_START = "2023-08-04"
FOLDS = (("2015-01-01", "2016-12-31"), ("2017-01-01", "2018-12-31"),
         ("2019-01-01", "2020-12-31"), ("2021-01-01", DEV_END))
TRAINING_DIR = ROOT / "data" / "training"
WORK_DIR = ROOT / "artifacts" / "work"

# Channels read day by day by the sequence networks.
SEQUENCE_CHANNELS = ["ret_1", "rv_5", "rv_20", "ovx", "vol_premium", "bollinger_z", "macd_hist", "brent_wti",
                     "crack_spread", "dxy_ret_5", "sp500_ret_5", "energy_rel_5", "gpr_shock"]


@dataclass
class Dataset:
    panel: pd.DataFrame
    features: pd.DataFrame

    def __post_init__(self):
        self.dates = self.panel.index
        self.price = self.panel["close"].to_numpy(dtype=float)
        self.log_price = np.log(self.price)
        returns = pd.Series(self.log_price, index=self.dates).diff()
        self.sigma = returns.ewm(span=40, min_periods=20).std().clip(lower=0.004).bfill().to_numpy()
        self.X = self.features[FEATURE_NAMES].to_numpy(dtype=float)
        steps = np.arange(len(self.price))[:, None] + np.arange(1, HORIZON + 1)[None, :]
        known = steps < len(self.price)
        future = self.log_price[np.minimum(steps, len(self.price) - 1)]
        self.log_moves = np.where(known, future - self.log_price[:, None], np.nan)  # (day, horizon)
        self.scale = self.sigma[:, None] * np.sqrt(np.arange(1, HORIZON + 1))[None, :]
        self.targets = self.log_moves / self.scale

    def position(self, date: str) -> int:
        return int(self.dates.searchsorted(pd.Timestamp(date)))

    def fold_indices(self, start: str, end: str | None):
        """(training origins, evaluation origins) with the 30-day purge gap applied."""
        first, last = self.position(start), len(self.price) if end is None else self.position(end) + 1
        train = np.arange(self.position(TRAIN_START), first - HORIZON)
        # An origin is the last day whose close is known, so the first evaluated origin is the day before ``start``.
        return train, np.arange(first - 1, last - 1)


def load_dataset() -> Dataset:
    return Dataset(pd.read_parquet(TRAINING_DIR / "panel.parquet"), pd.read_parquet(TRAINING_DIR / "features.parquet"))


def fill_anchors(anchor_values: np.ndarray) -> np.ndarray:
    """Expands forecasts at the anchor horizons to all 30 days (linear in log return, starting at 0)."""
    x = np.array((0,) + ANCHORS, dtype=float)
    padded = np.concatenate([np.zeros((len(anchor_values), 1)), anchor_values], axis=1)
    return np.stack([np.interp(np.arange(1, HORIZON + 1), x, row) for row in padded])


def score_log_moves(data: Dataset, origins: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """RMSE of the log-price error divided by the random walk's, for each horizon (below 1 beats it)."""
    truth = data.log_moves[origins]
    return np.sqrt(np.nanmean((predicted - truth) ** 2, axis=0) / np.nanmean(truth ** 2, axis=0))
