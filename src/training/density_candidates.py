"""
Development-fold comparison of distribution forecasts (volatility models and quantile networks).

    python src/training/density_candidates.py --part classic | boost | net:<arch>

Score: mean pinball loss over seven quantiles (half the CRPS), in units of recent volatility,
relative to a constant-width range. Below 1 means a better distribution.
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
import torch.nn as nn  # noqa: E402

from features import FEATURE_NAMES  # noqa: E402
from forecasting import networks  # noqa: E402
from forecasting.metrics import pinball_loss  # noqa: E402
from forecasting.protocol import FOLDS, HORIZON, SEQUENCE_CHANNELS, WORK_DIR, load_dataset  # noqa: E402
from forecasting.volatility import (DAYS, QUANTILES, BoostModel, HarModel, scale_from_log_vol,  # noqa: E402
                                    standardised_quantiles)


def pinball_table(data, rows, quantile_paths):
    """(30,) mean pinball loss in log-return units, averaged over quantiles."""
    truth = data.log_moves[rows]
    return np.mean([np.nanmean(pinball_loss(truth, quantile_paths[:, :, i], q) , axis=0)
                    for i, q in enumerate(QUANTILES)], axis=0)


def garch_scale(data, train, test):
    """GARCH(1,1) with Student-t errors, parameters from the training rows, filtered forward."""
    from arch import arch_model

    r = np.diff(data.log_price, prepend=data.log_price[0]) * 100
    first = train[0]
    model = arch_model(r[first:], vol="GARCH", p=1, q=1, dist="t", mean="Zero")
    fit = model.fit(last_obs=train[-1] + HORIZON - first, disp="off")
    omega, alpha, beta = fit.params["omega"], fit.params["alpha[1]"], fit.params["beta[1]"]
    variance = np.zeros(len(r))
    variance[first] = np.var(r[train])
    for t in range(first, len(r) - 1):
        variance[t + 1] = omega + alpha * r[t] ** 2 + beta * variance[t]
    persistence, longrun = alpha + beta, omega / max(1 - alpha - beta, 1e-3)

    def scale(rows):
        nxt = omega + alpha * r[rows] ** 2 + beta * variance[rows]
        path = longrun + (nxt - longrun)[:, None] * persistence ** (DAYS - 1)[None, :]
        return np.sqrt(np.cumsum(path, axis=1)) / 100
    return scale(train), scale(test)


class QuantileNet(nn.Module):
    """Any encoder from ``networks`` with a head that emits ordered quantiles for all 30 days."""

    def __init__(self, arch, channels, **params):
        super().__init__()
        self.body = networks.ARCHITECTURES[arch][1](channels, horizon=HORIZON * len(QUANTILES), **params)

    def forward(self, x):
        raw = self.body(x).view(len(x), HORIZON, len(QUANTILES))
        steps = nn.functional.softplus(raw[..., 1:]) * 0.5
        ordered = torch.cat([raw[..., :1] * 0.1, steps], dim=-1).cumsum(-1)
        return ordered - ordered[..., 3:4] + raw[..., :1] * 0.02     # centred on the median


def fit_quantile_net(arch, data, train, test, seeds=(0,), epochs=30, lr=2e-3, seq_len=40, params=None, patience=5):
    columns = [FEATURE_NAMES.index(c) for c in SEQUENCE_CHANNELS]
    raw = np.nan_to_num(data.X[:, columns])
    channels = np.clip((raw - raw[train].mean(0)) / (raw[train].std(0) + 1e-6), -5, 5)
    n_val = int(len(train) * 0.12)
    fit, val = train[: -(n_val + HORIZON)], train[-n_val:]
    to = lambda rows: torch.from_numpy(networks.make_sequences(channels, rows, seq_len))  # noqa: E731
    y = torch.from_numpy(np.clip(data.targets, -8, 8).astype(np.float32))
    q = torch.tensor(QUANTILES).view(1, 1, -1)
    X_fit, X_val, X_test = to(fit), to(val), to(test)

    def loss_fn(pred, rows):
        gap = y[rows].unsqueeze(-1) - pred
        return torch.maximum(q * gap, (q - 1) * gap).mean()

    outputs = []
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = QuantileNet(arch, X_fit.shape[-1], **(params or {}))
        optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        best, state, stale = 9e9, None, 0
        for _ in range(epochs):
            model.train()
            order = rng.permutation(len(fit))
            for s in range(0, len(order), 128):
                b = order[s:s + 128]
                optimiser.zero_grad()
                loss = loss_fn(model(X_fit[b]), fit[b])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
            model.eval()
            with torch.no_grad():
                v = loss_fn(model(X_val), val).item()
            if v < best - 1e-4:
                best, stale, state = v, 0, {k: t.clone() for k, t in model.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            outputs.append(model(X_test).numpy())
    return np.mean(outputs, axis=0) * data.scale[test][:, :, None]


def forecasts(part, data, train, test):
    out = {}
    def add(name, scale_train, scale_test):
        out[name] = scale_test[:, :, None] * standardised_quantiles(data, train, scale_train)[None]
    if part == "classic":
        r = np.diff(data.log_price, prepend=data.log_price[0])
        constant = r[train].std() * np.sqrt(DAYS)
        add("constant", np.tile(constant, (len(train), 1)), np.tile(constant, (len(test), 1)))
        add("ewma", data.scale[train], data.scale[test])
        add("garch", *garch_scale(data, train, test))
        for kind in ("har", "har_ovx"):
            model = HarModel(kind).fit(data, train)
            add(kind, scale_from_log_vol(model.log_vol(data.X[train])), scale_from_log_vol(model.log_vol(data.X[test])))
    elif part == "boost":
        # Quantile multipliers come from a later slice the trees did not see, or they would be too narrow.
        cut = len(train) - 500
        early = BoostModel().fit(data, train[:cut - HORIZON])
        full = BoostModel().fit(data, train)
        z = standardised_quantiles(data, train[cut:], scale_from_log_vol(early.log_vol(data.X[train[cut:]])))
        out["lightgbm_vol"] = scale_from_log_vol(full.log_vol(data.X[test]))[:, :, None] * z[None]
    else:
        arch = part.split(":")[1]
        out[f"q_{arch}"] = fit_quantile_net(arch, data, train, test)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True)
    part = parser.parse_args().part
    torch.set_num_threads(2)
    data, started, parts, origins = load_dataset(), time.time(), {}, []
    for start, end in FOLDS:
        train, test = data.fold_indices(start, end)
        origins.append(test)
        for name, paths in forecasts(part, data, train, test).items():
            parts.setdefault(name, []).append(paths)
    for name, chunks in parts.items():
        np.savez_compressed(WORK_DIR / f"density_{name}.npz", origins=np.concatenate(origins),
                            q=np.concatenate(chunks).astype(np.float32))
        truth_cov = [np.nanmean((data.log_moves[o] >= c[:, :, 1]) & (data.log_moves[o] <= c[:, :, 5])) for o, c in zip(origins, chunks)]
        print(f"{name:18s} pinball x100 per fold {np.round([pinball_table(data, o, c).mean() * 100 for o, c in zip(origins, chunks)], 4)}"
              f"  80% coverage {np.round(np.array(truth_cov) * 100, 1)}  {time.time() - started:.0f}s")
