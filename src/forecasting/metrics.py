"""
Forecast evaluation metrics
===========================
Every number in the Model Lab comes from these functions. Errors are measured on prices
(USD/bbl) unless the name says otherwise, and skill is always relative to the random walk
("the price stays where it is"), the benchmark a crude oil model has to beat.
"""

from __future__ import annotations

import numpy as np

METRIC_HELP = {
    "mae": "Average size of the miss in dollars per barrel.",
    "mse": "Average squared miss. Punishes large errors heavily.",
    "rmse": "Square root of MSE, back in dollars. Always at least as large as MAE.",
    "mape": "Average miss as a percentage of the actual price.",
    "smape": "Like MAPE, but symmetric between over- and under-prediction.",
    "r2": "Share of the variation in the price *change* that the model explains. Zero equals the random walk's mean; negative is worse.",
    "direction": "How often the model called up versus down correctly. A coin toss scores 50%.",
    "mase": "Error relative to a one-step naive forecast over the training data. Lower is better.",
    "bias": "Average signed error. Positive means the model forecasts too high.",
    "skill_rmse": "Percentage reduction in RMSE versus the random walk. Positive beats it.",
    "skill_mae": "Percentage reduction in MAE versus the random walk. Positive beats it.",
    "coverage": "Share of outcomes that landed inside the prediction interval. Should match its label.",
    "pinball": "Quantile loss: rewards ranges that are both narrow and right. Lower is better.",
    "winkler": "Interval width plus a penalty for each miss. Lower is better.",
    "dm_p": "Diebold-Mariano test: the chance of seeing this gap if both models were equally good. Below 0.05 is significant.",
}


def point_metrics(actual, predicted, origin, naive_scale: float | None = None) -> dict:
    """Full metric set for one horizon. ``origin`` is the price when the forecast was made."""
    actual, predicted, origin = (np.asarray(a, dtype=float) for a in (actual, predicted, origin))
    keep = np.isfinite(actual) & np.isfinite(predicted) & np.isfinite(origin)
    actual, predicted, origin = actual[keep], predicted[keep], origin[keep]
    error, naive_error = predicted - actual, origin - actual
    rmse, mae = np.sqrt(np.mean(error ** 2)), np.mean(np.abs(error))
    naive_rmse, naive_mae = np.sqrt(np.mean(naive_error ** 2)), np.mean(np.abs(naive_error))

    move, call = np.log(actual / origin), np.log(predicted / origin)
    moved = (np.abs(call) > 1e-9) & (move != 0)
    spread = np.sum((move - move.mean()) ** 2)
    return {
        "n": int(len(actual)),
        "mae": float(mae), "mse": float(np.mean(error ** 2)), "rmse": float(rmse),
        "mape": float(np.mean(np.abs(error) / actual) * 100),
        "smape": float(np.mean(2 * np.abs(error) / (actual + predicted)) * 100),
        "r2": float(1 - np.sum((move - call) ** 2) / spread) if spread > 0 else None,
        "bias": float(error.mean()),
        "direction": float(np.mean(np.sign(call[moved]) == np.sign(move[moved])) * 100) if moved.any() else None,
        "mase": float(mae / naive_scale) if naive_scale else None,
        "skill_rmse": float((1 - rmse / naive_rmse) * 100),
        "skill_mae": float((1 - mae / naive_mae) * 100),
    }


def pinball_loss(actual, quantile_forecast, q: float) -> np.ndarray:
    gap = np.asarray(actual, dtype=float) - np.asarray(quantile_forecast, dtype=float)
    return np.maximum(q * gap, (q - 1) * gap)


def interval_metrics(actual, lower, upper, level: float) -> dict:
    """Coverage, width and the Winkler score for one interval."""
    actual, lower, upper = (np.asarray(a, dtype=float) for a in (actual, lower, upper))
    keep = np.isfinite(actual) & np.isfinite(lower) & np.isfinite(upper)
    actual, lower, upper = actual[keep], lower[keep], upper[keep]
    alpha = 1 - level
    penalty = (2 / alpha) * (np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0))
    return {
        "coverage": float(np.mean((actual >= lower) & (actual <= upper)) * 100),
        "width": float(np.mean((upper - lower) / actual) * 100),
        "winkler": float(np.mean(upper - lower + penalty)),
        "pinball": float(np.mean(pinball_loss(actual, lower, alpha / 2) + pinball_loss(actual, upper, 1 - alpha / 2)) / 2),
    }


def diebold_mariano(loss_model, loss_benchmark, horizon: int) -> dict:
    """
    Diebold-Mariano test with a Newey-West variance (overlapping h-step forecasts are
    autocorrelated) and the Harvey-Leybourne-Newbold small-sample correction.
    """
    from scipy.stats import t as student_t

    d = np.asarray(loss_model, dtype=float) - np.asarray(loss_benchmark, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 20 or np.allclose(d, 0):
        return {"stat": None, "p": None}
    centred = d - d.mean()
    lags = min(max(horizon - 1, 1), n // 3)
    variance = np.dot(centred, centred) / n
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * np.dot(centred[lag:], centred[:-lag]) / n
    if variance <= 0:
        return {"stat": None, "p": None}
    stat = d.mean() / np.sqrt(variance / n)
    correction = np.sqrt(max((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n, 1e-6))
    stat *= correction
    return {"stat": float(stat), "p": float(2 * student_t.sf(abs(stat), df=n - 1))}
