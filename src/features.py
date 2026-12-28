"""
Feature engineering
===================
Turns the raw market series into model inputs. Two rules hold everywhere:

1. **Causal.** A feature on day *t* uses observations up to day *t* only.
2. **Publishable.** Series that settle after crude (equities, VIX, OVX, dollar, rupee) are
   lagged one trading day, and the GPR index is lagged seven calendar days, because their
   same-day values were not known when crude settled. Ignoring this gives a one-day-ahead
   model a small, fake edge.

``FEATURES`` documents every input for the Model Lab.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LATE_SERIES = ("ovx", "dxy", "sp500", "vix", "energy_equity", "usdinr")
GPR_LAG_DAYS = 7
TRADING_YEAR = 252

# feature -> (group, description)
FEATURES = {
    "ret_1": ("Momentum", "Return over 1 day, in units of recent volatility"),
    "ret_5": ("Momentum", "Return over 5 days, volatility-scaled"),
    "ret_20": ("Momentum", "Return over 20 days, volatility-scaled"),
    "ret_60": ("Momentum", "Return over 60 days, volatility-scaled"),
    "ret_250": ("Momentum", "Return over 250 days, volatility-scaled"),
    "rsi_14": ("Technical", "Relative Strength Index over 14 days, centred on 0"),
    "macd_hist": ("Technical", "MACD histogram divided by price volatility"),
    "bollinger_z": ("Technical", "Distance from the 20-day mean in standard deviations"),
    "ema_gap_20": ("Trend", "Price relative to its 20-day exponential average"),
    "ema_gap_50": ("Trend", "Price relative to its 50-day exponential average"),
    "ema_gap_200": ("Trend", "Price relative to its 200-day exponential average"),
    "drawdown_250": ("Trend", "Distance below the 250-day high"),
    "rv_5": ("Volatility", "Realised volatility over 5 days (log, annualised)"),
    "rv_20": ("Volatility", "Realised volatility over 20 days (log, annualised)"),
    "rv_60": ("Volatility", "Realised volatility over 60 days (log, annualised)"),
    "atr_14": ("Volatility", "Average True Range over 14 days, relative to price"),
    "ovx": ("Volatility", "Option-implied crude volatility (log)"),
    "ovx_change_5": ("Volatility", "Change in implied volatility over 5 days"),
    "vol_premium": ("Volatility", "Implied minus realised volatility: the price of insurance"),
    "vix": ("Volatility", "Equity implied volatility (log)"),
    "brent_wti": ("Oil market", "Brent premium over WTI, percent of price"),
    "brent_wti_change": ("Oil market", "Change in the Brent-WTI premium over 20 days"),
    "crack_spread": ("Oil market", "3-2-1 refining margin, percent of the crude price"),
    "crack_change": ("Oil market", "Change in the refining margin over 20 days"),
    "natgas_ret_20": ("Cross-market", "Natural gas return over 20 days"),
    "gold_ret_20": ("Cross-market", "Gold return over 20 days"),
    "copper_ret_20": ("Cross-market", "Copper return over 20 days, an industrial-demand proxy"),
    "dxy_ret_5": ("Cross-market", "US dollar index return over 5 days"),
    "dxy_ret_20": ("Cross-market", "US dollar index return over 20 days"),
    "sp500_ret_5": ("Cross-market", "S&P 500 return over 5 days"),
    "sp500_ret_20": ("Cross-market", "S&P 500 return over 20 days"),
    "energy_rel_5": ("Cross-market", "Energy-share return minus crude return over 5 days"),
    "energy_rel_20": ("Cross-market", "Energy-share return minus crude return over 20 days"),
    "usdinr_ret_20": ("Cross-market", "Rupee depreciation over 20 days"),
    "gpr_level": ("Geopolitics", "Geopolitical Risk index, 30-day average (log)"),
    "gpr_shock": ("Geopolitics", "7-day GPR average relative to its 30-day average"),
    "season_sin": ("Calendar", "Position in the year (sine)"),
    "season_cos": ("Calendar", "Position in the year (cosine)"),
}
FEATURE_NAMES = list(FEATURES)


def rsi(price: pd.Series, window: int = 14) -> pd.Series:
    change = price.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / window, min_periods=window).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / window, min_periods=window).mean()
    return 100 * gain / (gain + loss)      # same as 100 - 100 / (1 + gain / loss), and defined when nothing fell


def macd(price: pd.Series) -> pd.DataFrame:
    line = price.ewm(span=12, adjust=False).mean() - price.ewm(span=26, adjust=False).mean()
    signal = line.ewm(span=9, adjust=False).mean()
    return pd.DataFrame({"macd": line, "signal": signal, "hist": line - signal})


def bollinger(price: pd.Series, window: int = 20, width: float = 2.0) -> pd.DataFrame:
    mean, std = price.rolling(window).mean(), price.rolling(window).std()
    return pd.DataFrame({"mid": mean, "upper": mean + width * std, "lower": mean - width * std})


def average_true_range(ohlc: pd.DataFrame, window: int = 14) -> pd.Series:
    previous = ohlc["close"].shift()
    span = pd.concat([ohlc["high"] - ohlc["low"], (ohlc["high"] - previous).abs(),
                      (ohlc["low"] - previous).abs()], axis=1).max(axis=1)
    return span.ewm(alpha=1 / window, min_periods=window).mean()


def realised_vol(log_return: pd.Series, window: int) -> pd.Series:
    return np.sqrt(log_return.pow(2).rolling(window).mean() * TRADING_YEAR)


def _align(series: pd.Series, index: pd.DatetimeIndex, lag: int = 0) -> pd.Series:
    """Last known value on each crude trading day, optionally lagged by trading days."""
    merged = series.reindex(series.index.union(index)).sort_index().ffill(limit=10).reindex(index)
    return merged.shift(lag) if lag else merged


def build_panel(frames: dict[str, pd.DataFrame], gpr: pd.Series) -> pd.DataFrame:
    """Crude OHLC plus every driver on the WTI trading calendar, with publication lags applied."""
    wti = frames["wti"]
    panel = wti[["open", "high", "low", "close"]].copy()
    for name, frame in frames.items():
        if name != "wti":
            panel[name] = _align(frame["close"], wti.index, lag=1 if name in LATE_SERIES else 0)
    delayed = gpr.copy()
    delayed.index = delayed.index + pd.Timedelta(days=GPR_LAG_DAYS)
    panel["gpr_7"] = _align(delayed.rolling(7).mean(), wti.index)
    panel["gpr_30"] = _align(delayed.rolling(30).mean(), wti.index)
    return panel


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    price, log_p = panel["close"], np.log(panel["close"])
    ret = log_p.diff()
    daily_vol = ret.ewm(span=40, min_periods=20).std().clip(lower=0.004)
    f = pd.DataFrame(index=panel.index)

    for days in (1, 5, 20, 60, 250):
        f[f"ret_{days}"] = (log_p.diff(days) / (daily_vol * np.sqrt(days))).clip(-6, 6)
    f["rsi_14"] = rsi(price) / 50 - 1
    f["macd_hist"] = (macd(price)["hist"] / (price * daily_vol)).clip(-5, 5)
    bands = bollinger(price)
    f["bollinger_z"] = ((price - bands["mid"]) / ((bands["upper"] - bands["mid"]) / 2)).clip(-5, 5)
    for span in (20, 50, 200):
        f[f"ema_gap_{span}"] = log_p - np.log(price.ewm(span=span, min_periods=span).mean())
    f["drawdown_250"] = log_p - log_p.rolling(250).max()

    for window in (5, 20, 60):
        f[f"rv_{window}"] = np.log(realised_vol(ret, window).clip(lower=0.03))
    f["atr_14"] = average_true_range(panel) / price
    f["ovx"] = np.log(panel["ovx"] / 100)
    f["ovx_change_5"] = f["ovx"].diff(5)
    f["vol_premium"] = f["ovx"] - f["rv_20"]
    f["vix"] = np.log(panel["vix"] / 100)

    f["brent_wti"] = panel["brent"] / price - 1
    f["brent_wti_change"] = f["brent_wti"].diff(20)
    crack = (2 * panel["gasoline"] * 42 + panel["heating_oil"] * 42 - 3 * price) / 3
    f["crack_spread"] = crack / price
    f["crack_change"] = f["crack_spread"].diff(20)

    def move(name, days):
        return np.log(panel[name]).diff(days)

    f["natgas_ret_20"] = move("natgas", 20)
    f["gold_ret_20"] = move("gold", 20)
    f["copper_ret_20"] = move("copper", 20)
    f["dxy_ret_5"], f["dxy_ret_20"] = move("dxy", 5), move("dxy", 20)
    f["sp500_ret_5"], f["sp500_ret_20"] = move("sp500", 5), move("sp500", 20)
    f["energy_rel_5"] = move("energy_equity", 5) - log_p.shift(1).diff(5)
    f["energy_rel_20"] = move("energy_equity", 20) - log_p.shift(1).diff(20)
    f["usdinr_ret_20"] = move("usdinr", 20)
    f["gpr_level"] = np.log(panel["gpr_30"])
    f["gpr_shock"] = np.log(panel["gpr_7"] / panel["gpr_30"])
    angle = 2 * np.pi * panel.index.dayofyear / 365.25
    f["season_sin"], f["season_cos"] = np.sin(angle), np.cos(angle)
    return f[FEATURE_NAMES]


def stationarity(series: pd.Series) -> dict:
    """ADF (null: unit root) and KPSS (null: stationary) tests with a plain-language verdict."""
    import warnings

    from statsmodels.tsa.stattools import adfuller, kpss

    values = series.dropna().to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = adfuller(values, maxlag=20, autolag="AIC")
        k = kpss(values, regression="c", nlags="auto")
    stationary = adf[1] < 0.05 and k[1] > 0.05
    unit_root = adf[1] >= 0.05 and k[1] <= 0.05
    return {"adf_stat": float(adf[0]), "adf_p": float(adf[1]), "kpss_stat": float(k[0]), "kpss_p": float(k[1]),
            "verdict": "stationary" if stationary else ("non-stationary" if unit_root else "mixed evidence")}
