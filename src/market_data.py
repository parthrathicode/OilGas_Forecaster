"""
Market data layer
=================
Daily history for crude oil and the variables that drive it, from Yahoo Finance
(no API key), plus the Caldara-Iacoviello Geopolitical Risk index (GPR).

* Every download is cleaned the same way: tz-naive dates, duplicates removed,
  non-finite and impossible values dropped, and the removals are counted so the
  interface can show a data-quality report.
* The last successful download is saved under ``.cache/snapshot``. If the network
  fails (or offline mode is on) that snapshot of *real* data is used and labelled
  with its date. The platform never invents prices.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from config import HISTORY_START, HTTP_TIMEOUT_SECONDS, REFERENCE_DIR, SNAPSHOT_DIR, ensure_snapshot, get_logger, is_offline

log = get_logger("market_data")

# name -> (Yahoo symbol, label, unit)
SERIES = {
    "wti": ("CL=F", "WTI crude futures", "USD/bbl"),
    "brent": ("BZ=F", "Brent crude futures", "USD/bbl"),
    "ovx": ("^OVX", "CBOE crude oil volatility index", "%"),
    "usdinr": ("INR=X", "US dollar / Indian rupee", "INR per USD"),
    "dxy": ("DX-Y.NYB", "US dollar index", "index"),
    "gold": ("GC=F", "Gold futures", "USD/oz"),
    "natgas": ("NG=F", "Henry Hub natural gas futures", "USD/MMBtu"),
    "heating_oil": ("HO=F", "Heating oil futures", "USD/gal"),
    "gasoline": ("RB=F", "RBOB gasoline futures", "USD/gal"),
    "copper": ("HG=F", "Copper futures", "USD/lb"),
    "sp500": ("^GSPC", "S&P 500", "index"),
    "vix": ("^VIX", "CBOE volatility index", "%"),
    "energy_equity": ("XLE", "Energy Select Sector ETF", "USD"),
}
SYMBOLS = {name: spec[0] for name, spec in SERIES.items()}
OHLC_SERIES = ("wti", "brent")
CORE_SERIES = ("wti", "brent", "ovx", "usdinr")

GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
GPR_REFRESH_DAYS = 7
RISK_WINDOW = 756  # trading days (~3 years) used to turn OVX into a 0-1 percentile

_PLAUSIBLE = {"usdinr": (30, 200), "ovx": (5, 500), "vix": (5, 150)}
_snapshot_lock = threading.Lock()
ensure_snapshot()


# ---------------------------------------------------------------------------
# Download and cleaning
# ---------------------------------------------------------------------------
def clean_ohlc(raw: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict]:
    """Returns a tidy OHLCV frame and a count of everything that was corrected."""
    frame = raw.rename(columns=str.lower)
    columns = [c for c in ("open", "high", "low", "close", "volume") if c in frame]
    frame = frame[columns].apply(pd.to_numeric, errors="coerce").astype(float)
    index = pd.to_datetime(frame.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    frame.index = index.normalize()
    frame.index.name = "date"

    report = {"rows_raw": int(len(frame)), "duplicates": int(frame.index.duplicated(keep="last").sum())}
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    report["missing_close"] = int((~np.isfinite(frame["close"])).sum())
    frame = frame[np.isfinite(frame["close"])]

    low, high = _PLAUSIBLE.get(name, (None, None))
    if low is not None:
        bad = ~frame["close"].between(low, high)
        report["implausible"] = int(bad.sum())
        frame = frame[~bad]
    else:
        # On 20-Apr-2020 the expiring May WTI contract settled at -$37.63, a one-day delivery
        # anomaly. A log return is undefined there, so the previous close is carried forward.
        bad = frame["close"] <= 0
        report["implausible"] = int(bad.sum())
        if bad.any():
            frame.loc[bad, columns] = np.nan
            frame["close"] = frame["close"].ffill()
            for column in ("open", "high", "low"):
                if column in frame:
                    frame[column] = frame[column].fillna(frame["close"])
        frame = frame.dropna(subset=["close"])

    if {"open", "high", "low"} <= set(frame.columns):
        # Vendor bars occasionally have a high/low that excludes the open or close.
        body = frame[["open", "close"]].where(frame[["open", "close"]] > 0)
        frame["open"] = body["open"].fillna(frame["close"])
        frame["high"] = pd.concat([frame["high"], frame["open"], frame["close"]], axis=1).max(axis=1)
        frame["low"] = pd.concat([frame["low"].where(frame["low"] > 0), frame["open"], frame["close"]],
                                 axis=1).min(axis=1)
    return frame, report


def clean_wti(series: pd.Series) -> pd.Series:
    """Removes non-positive settlements (kept for the -$37.63 case above)."""
    return series.where(series > 0).ffill().dropna()


def _download(name: str) -> tuple[pd.DataFrame, dict]:
    import yfinance as yf

    history = yf.Ticker(SYMBOLS[name]).history(start=HISTORY_START, auto_adjust=False, actions=False,
                                               timeout=HTTP_TIMEOUT_SECONDS)
    if history is None or history.empty or "Close" not in history:
        raise ValueError(f"no data returned for {SYMBOLS[name]}")
    frame, report = clean_ohlc(history, name)
    if len(frame) < 250:
        raise ValueError(f"too little history for {SYMBOLS[name]} ({len(frame)} rows)")
    return (frame if name in OHLC_SERIES else frame[["close"]]), report


# ---------------------------------------------------------------------------
# Snapshot of the last real download
# ---------------------------------------------------------------------------
def _snapshot_path(name: str):
    return SNAPSHOT_DIR / f"{name}.parquet"


def save_snapshot(frames: dict[str, pd.DataFrame], reports: dict[str, dict]) -> None:
    with _snapshot_lock:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        meta = read_snapshot_meta()
        for name, frame in frames.items():
            temporary = _snapshot_path(name).with_suffix(".tmp")
            frame.to_parquet(temporary)
            temporary.replace(_snapshot_path(name))
            meta[name] = {"saved_at": dt.datetime.now().isoformat(timespec="seconds"),
                          "first": f"{frame.index[0]:%Y-%m-%d}", "last": f"{frame.index[-1]:%Y-%m-%d}",
                          "rows": len(frame), "quality": reports.get(name, {})}
        (SNAPSHOT_DIR / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def read_snapshot_meta() -> dict:
    path = SNAPSHOT_DIR / "meta.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except json.JSONDecodeError:
        return {}


def load_snapshot(name: str) -> pd.DataFrame:
    path = _snapshot_path(name)
    if not path.exists():
        raise FileNotFoundError(f"no stored snapshot for {name}; connect to the internet once to create it")
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Geopolitical Risk index
# ---------------------------------------------------------------------------
def load_gpr(refresh: bool = True) -> pd.Series:
    """Daily GPR index (Caldara & Iacoviello, 2022). Refreshed weekly, stored in the snapshot."""
    meta = read_snapshot_meta().get("gpr")
    fresh = meta and (dt.datetime.now() - dt.datetime.fromisoformat(meta["saved_at"])).days < GPR_REFRESH_DAYS
    if refresh and not fresh and not is_offline():
        try:
            import requests

            response = requests.get(GPR_URL, timeout=30)
            response.raise_for_status()
            raw = pd.read_excel(io.BytesIO(response.content), usecols=["date", "GPRD", "GPRD_ACT", "GPRD_THREAT"])
            frame = raw.dropna(subset=["GPRD"]).set_index("date").sort_index().rename(
                columns={"GPRD": "close", "GPRD_ACT": "acts", "GPRD_THREAT": "threats"})
            save_snapshot({"gpr": frame.loc["2000":]}, {"gpr": {"rows_raw": len(raw)}})
        except Exception as exc:
            log.warning("GPR refresh failed (%s); using the stored copy", exc)
    return load_snapshot("gpr")["close"]


# ---------------------------------------------------------------------------
# Derived signals
# ---------------------------------------------------------------------------
def market_risk_index(ovx: pd.Series, index: pd.DatetimeIndex, window: int = RISK_WINDOW) -> pd.Series:
    """
    Converts OVX into a 0-1 market-stress score: the percentile of today's implied
    volatility within the trailing ``window`` days. Uses past data only.
    """
    aligned = ovx.reindex(index.union(ovx.index)).sort_index().ffill().reindex(index)
    return aligned.rolling(window, min_periods=60).rank(pct=True).fillna(0.5).clip(0.0, 1.0)


def _last_change(series: pd.Series) -> tuple[float, float]:
    """(latest value, % change versus the previous observation)."""
    latest = float(series.iloc[-1])
    previous = float(series.iloc[-2]) if len(series) > 1 else latest
    return latest, (latest / previous - 1.0) * 100 if previous else 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def load_market_data(offline: bool | None = None) -> dict:
    """
    Loads every series the platform needs.

    Returns a dict with ``frames`` (cleaned OHLC or close frames by name), ``wti``
    (one-column ``Price`` frame), ``brent``/``ovx``/``usdinr`` series, ``risk_index``,
    ``live`` flags, ``quotes`` {name: (latest, % change)}, ``quality`` and ``fetched_at``.
    """
    offline = is_offline() if offline is None else offline
    frames, live, quality = {}, {}, {}
    if not offline:
        with ThreadPoolExecutor(max_workers=len(SYMBOLS)) as pool:
            futures = {name: pool.submit(_download, name) for name in SYMBOLS}
        for name, future in futures.items():
            try:
                frames[name], quality[name] = future.result()
                live[name] = True
            except Exception as exc:
                log.warning("%s download failed (%s); using the stored snapshot", SYMBOLS[name], exc)
        if frames:
            save_snapshot(dict(frames), quality)
    meta = read_snapshot_meta()
    for name in SYMBOLS:
        if name not in frames:
            frames[name] = load_snapshot(name)
            live[name] = False
            quality[name] = meta.get(name, {}).get("quality", {})

    wti = frames["wti"]["close"]
    ovx = frames["ovx"]["close"]
    log.info("market data: %d WTI days to %s, live %d/%d", len(wti), wti.index[-1].date(), sum(live.values()), len(live))
    return {
        "frames": frames,
        "wti": wti.to_frame("Price"),
        "brent": frames["brent"]["close"],
        "ovx": ovx.reindex(wti.index.union(ovx.index)).sort_index().ffill().reindex(wti.index).bfill(),
        "usdinr": frames["usdinr"]["close"],
        "risk_index": market_risk_index(ovx, wti.index),
        "live": live,
        "quality": quality,
        "quotes": {name: _last_change(frame["close"]) for name, frame in frames.items()},
        "fetched_at": dt.datetime.now(),
        "snapshot_date": max((m.get("saved_at", "") for m in meta.values()), default=""),
    }


def load_long_history(wti: pd.Series) -> pd.DataFrame:
    """
    Daily WTI from 1986: EIA Cushing spot until futures data begin, then futures.
    Returns nominal and real (CPI-deflated, latest dollars) prices. CPI is lagged two
    months because each month's index is only published in the middle of the next one.
    """
    spot = pd.read_csv(REFERENCE_DIR / "wti_spot_daily_eia.csv", parse_dates=["Date"]).set_index("Date")["Price"]
    spot = clean_wti(spot)
    price = pd.concat([spot[spot.index < wti.index[0]], wti])
    cpi = pd.read_csv(REFERENCE_DIR / "us_cpi.csv", parse_dates=["Date"]).set_index("Date")["Index"]
    known = cpi.copy()
    known.index = known.index + pd.DateOffset(months=2)
    known = known.reindex(price.index.union(known.index)).sort_index().ffill().reindex(price.index)
    return pd.DataFrame({"price": price, "cpi": known, "real": price / known * float(known.iloc[-1])})


if __name__ == "__main__":
    data = load_market_data()
    load_gpr()
    for name, (value, change) in data["quotes"].items():
        print(f"{name:14s} {value:10.2f}  {change:+.2f}%  live={data['live'][name]}  {data['quality'][name]}")
