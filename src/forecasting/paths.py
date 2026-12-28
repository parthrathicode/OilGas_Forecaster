"""
Projected paths: one realistic route through a forecast range
==============================================================
The best single estimate of a future price is an average over every possible future, so it is a
smooth, nearly flat line. Real prices never look like that. For the charts this module draws one
*typical* route instead:

1. Blocks of past price moves are replayed, scaled to the volatility the model expects.
2. Out of thousands of such routes, the one with the most ordinary swings is kept: inside the 80%
   range throughout, and without a single extreme day.
3. It is tied to the forecast: it starts at today's price and ends on the model's own estimate.

The route shows what the coming weeks could look like. It carries no information about the days
on which the price will turn, and no score in this project is computed from it.
"""

from __future__ import annotations

import numpy as np

Z80 = 1.2816


def past_moves(log_price, sigma=None) -> np.ndarray:
    """Past log changes with mean 0 and standard deviation 1, each divided by the volatility known the day before."""
    moves = np.diff(np.asarray(log_price, dtype=float))
    if sigma is not None:
        moves = moves / np.asarray(sigma, dtype=float)[:-1]
    moves = np.clip(moves[np.isfinite(moves)], *np.nanquantile(moves, [0.002, 0.998]))
    return (moves - moves.mean()) / moves.std()


def sigma_from_band(low80, high80) -> np.ndarray:
    """Standard deviation of the log price at each step implied by an 80% range."""
    return (np.log(high80) - np.log(low80)) / (2 * Z80)


def _steps(sigma) -> np.ndarray:
    """Standard deviation of each single step, from the cumulative one."""
    variance = np.maximum.accumulate(np.asarray(sigma, dtype=float) ** 2)
    return np.sqrt(np.maximum(np.diff(variance, prepend=0.0), variance[-1] * 1e-4))


def _tie(walk, steps) -> np.ndarray:
    """Removes the drift of a walk so that it ends at zero (a Brownian bridge)."""
    share = np.cumsum(steps ** 2) / np.sum(steps ** 2)
    return walk - share * walk[..., -1:]


def typical_shocks(moves, sigma, block=5, candidates=4000, seed=7) -> np.ndarray:
    """The standardised daily moves of the most ordinary route, chosen from ``candidates`` replays of history."""
    steps, rng = _steps(sigma), np.random.default_rng(seed)
    n = len(steps)
    # Counted back from the newest move, so one more day of data does not reshuffle every block.
    offsets = rng.integers(block, min(len(moves), 2500), size=(candidates, n // block + 1))
    shocks = moves[(len(moves) - offsets)[:, :, None] + np.arange(block)].reshape(candidates, -1)[:, :n]
    raw = np.cumsum(shocks * steps, axis=1)
    walk, total = _tie(raw, steps), np.sqrt(np.sum(steps ** 2))
    swing = np.ptp(walk, axis=1) / total
    rough = np.sqrt(np.mean(shocks ** 2, axis=1))
    # Close to the estimate on average, ordinary swings, ordinary daily moves, and little drift to remove.
    unusual = (np.abs(walk.mean(axis=1)) / total * 2 + np.abs(swing - np.median(swing)) + np.abs(rough - 1)
               + np.abs(raw[:, -1]) / total * 0.5)
    outside = np.any(np.abs(walk) > Z80 * np.sqrt(np.cumsum(steps ** 2)), axis=1) | (np.abs(shocks).max(axis=1) > 2.4)
    return shocks[np.argmin(unusual + 10 * outside)]


def draw(centre, sigma, shocks) -> np.ndarray:
    """Log-price route around ``centre`` (log), ending exactly on it."""
    steps = _steps(sigma)
    return np.asarray(centre, dtype=float) + _tie(np.cumsum(shocks * steps), steps)


def draw_in_band(median, low80, high80, shocks) -> np.ndarray:
    """Price route around a median forecast, with swings that match its 80% range."""
    return np.exp(draw(np.log(median), sigma_from_band(low80, high80), shocks))
