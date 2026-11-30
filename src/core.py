"""
Service layer shared by every page.

* **Caching.** Downloads, model training and backtests are cached in memory
  (shared, read-only objects - no per-call copies) and on disk under
  ``.model_cache/`` keyed by the latest trading day, so models train once a day.
* **Concurrency.** FinBERT starts loading in a background thread while market
  data downloads; the downloads and news feeds themselves run in parallel.
* **One context per refresh.** Everything a page needs is assembled once per
  data refresh and reused by every page, widget interaction and the sidebar.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st

from backtester import ModelBacktester
from config import CACHE_DIR, LSTM_START, MARKET_TTL_SECONDS, NEWS_LIMIT, NEWS_TTL_SECONDS, get_logger, timed
from india_data import get_india_market_summary
from longterm_predictor import LongTermForecaster
from market_data import load_market_data
from news_feed import get_risk_gauge_data, score_news_feed
from nlp_scorer import clean_text, get_shared_scorer
from price_predictor import HORIZON, HybridPricePredictorEngine, PricePredictorEngine

log = get_logger("core")
MODEL_VERSION = "3.0"  # 3.0: LSTM + pattern ensemble, rolling out-of-sample predictions
RISK_LEVELS = np.round(np.linspace(0, 1, 11), 2)


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------
def _disk_cached(name: str, key: str, builder):
    """Loads ``name`` from disk if it was built for ``key``; otherwise builds and saves it."""
    CACHE_DIR.mkdir(exist_ok=True)
    digest = hashlib.sha1(f"{name}|{key}|{MODEL_VERSION}".encode()).hexdigest()[:16]
    path = CACHE_DIR / f"{name}-{digest}.pkl"
    if path.exists():
        try:
            with timed(log, f"loaded cached {name}"):
                return pickle.loads(path.read_bytes())
        except Exception as exc:
            log.warning("cache %s unreadable (%s); rebuilding", path.name, exc)
            path.unlink(missing_ok=True)

    with timed(log, f"built {name}"):
        result = builder()
    for stale in CACHE_DIR.glob(f"{name}-*.pkl"):
        stale.unlink(missing_ok=True)
    try:
        # Write to a temp file and rename, so a crash can never leave a half-written cache.
        fd, tmp = tempfile.mkstemp(dir=CACHE_DIR, suffix=".tmp")
        with os.fdopen(fd, "wb") as fh:
            pickle.dump(result, fh)
        os.replace(tmp, path)
    except Exception as exc:  # caching is an optimisation, never fatal
        log.warning("could not write cache %s: %s", path.name, exc)
    return result


def data_key(md: dict) -> str:
    """
    Identifies the training data by its last trading day. Intraday updates to
    today's price don't trigger retraining - forecasts always use the latest
    prices at inference time - but a new trading day does.
    """
    idx = md["wti"].index
    return f"{idx[-1]:%Y-%m-%d}|{len(idx)}|{md['live']['wti']}|{md['live']['ovx']}"


# ---------------------------------------------------------------------------
# Cached loaders (cache_resource = one shared object, no per-call copy)
# ---------------------------------------------------------------------------
@st.cache_resource(ttl=MARKET_TTL_SECONDS, show_spinner=False)
def get_market_data():
    with timed(log, "market data downloaded"):
        return load_market_data()


@st.cache_resource(show_spinner=False)
def get_nlp_engine():
    with timed(log, "FinBERT ready"):
        return get_shared_scorer()


@st.cache_resource(ttl=NEWS_TTL_SECONDS, show_spinner=False)
def get_news(_scorer, limit: int = NEWS_LIMIT):
    with timed(log, "news fetched and scored"):
        return score_news_feed(_scorer, max_headlines=limit)


@st.cache_resource(show_spinner=False)
def get_short_term_models(key: str, _prices, _risk, _dates):
    def build():
        std = PricePredictorEngine().fit(_prices)
        hybrid = HybridPricePredictorEngine().fit(_prices, _risk)
        backtest = ModelBacktester()
        backtest.run_walkforward(_prices, _dates, _risk)
        return {"std": std, "hybrid": hybrid, "backtest": backtest}

    return _disk_cached("short_term", key, build)


@st.cache_resource(show_spinner=False)
def get_long_term_model(key: str, _df):
    # "|lt2": the model stores out-of-sample diagnostics; bumping this retrains only this artifact.
    return _disk_cached("long_term", key + "|lt2", lambda: LongTermForecaster().train(_df))


@st.cache_resource(show_spinner=False)
def get_crisis_tests(key: str, _prices, _dates, _risk):
    def build():
        bt = ModelBacktester()
        bt.run_crisis_tests(_prices, _dates, _risk)
        return bt.crisis

    return _disk_cached("crisis", key, build)


@st.cache_resource(show_spinner=False)
def get_nlp_benchmark(_scorer, engine_name: str):
    from nlp_benchmark import evaluate

    with timed(log, "NLP benchmark scored"):
        return evaluate(_scorer)


@st.cache_resource(max_entries=4, show_spinner=False)
def get_risk_curve(key: str, as_of: str, _model, _prices):
    """Day-30 median and 80% range of the risk-aware model at each risk level (shared by pages)."""
    curve = [_model.forecast_quantiles(_prices, level) for level in RISK_LEVELS]
    return {
        "levels": RISK_LEVELS,
        "median": np.array([q["median"][-1] for q in curve]),
        "lower": np.array([q["lower"][-1] for q in curve]),
        "upper": np.array([q["upper"][-1] for q in curve]),
    }


@st.cache_data(max_entries=256, show_spinner=False)
def analyze_text(text: str, _scorer):
    """Cached single-headline analysis for the interactive analyzer."""
    return _scorer.analyze_headline(text)


def refresh_market_data():
    get_market_data.clear()


def refresh_news():
    get_news.clear()


# ---------------------------------------------------------------------------
# Context assembly
# ---------------------------------------------------------------------------
BOOT_STEPS = [
    "Downloading live market data",
    "Loading the FinBERT language model",
    "Fetching and scoring live news",
    "Loading the LSTM forecasters",
    "Loading the long-term outlook model",
]


def _warm_up_nlp():
    """Start loading FinBERT in the background (no-op once it is loaded)."""
    threading.Thread(target=get_shared_scorer, name="finbert-warmup", daemon=True).start()


def get_context(progress=None) -> SimpleNamespace:
    """
    Everything a page needs. ``progress(i, label)`` is called before each
    boot step so the first load can show a progress bar.
    """
    if progress:
        _warm_up_nlp()
        progress(0, BOOT_STEPS[0])
    md = get_market_data()
    key = data_key(md)
    if progress:
        progress(1, BOOT_STEPS[1])
    nlp = get_nlp_engine()
    if progress:
        progress(2, BOOT_STEPS[2])
    news = get_news(nlp)
    if progress:
        # Warm the model caches step by step so the bar can advance; _assemble
        # below then finds them cached. (Progress calls must stay outside
        # cached functions - Streamlit can't replay them.)
        progress(3, BOOT_STEPS[3])
        get_short_term_models(key, *_lstm_inputs(md))
        progress(4, BOOT_STEPS[4])
        get_long_term_model(key, md["wti"])
    return _assemble(key, md["fetched_at"].isoformat(), news["timestamp"].isoformat())


def _lstm_inputs(md):
    """(prices, risk, dates) for the LSTMs: 2010 onward, when the OVX risk series is mature."""
    df = md["wti"]
    mask = df.index >= pd.Timestamp(LSTM_START)
    return (df["Price"].to_numpy(dtype=float)[mask],
            md["risk_index"].to_numpy(dtype=float)[mask],
            df.index[mask])


@st.cache_resource(max_entries=4, show_spinner=False)
def _assemble(key: str, fetched_at: str, news_ts: str) -> SimpleNamespace:
    """Built once per (trading day, price refresh, news refresh); shared read-only by every run."""
    md = get_market_data()
    nlp = get_nlp_engine()
    news = get_news(nlp)
    df = md["wti"]
    prices, risk, dates = _lstm_inputs(md)
    st_models = get_short_term_models(key, prices, risk, dates)
    lt = get_long_term_model(key, df)

    spot = float(prices[-1])
    last_date = dates[-1]
    forecast_dates = pd.bdate_range(last_date + pd.offsets.BDay(1), periods=HORIZON)

    backtest: ModelBacktester = st_models["backtest"]
    std_path = st_models["std"].forecast(prices)
    iv = backtest.intervals.get("lstm")
    std_lower = std_path * np.exp(iv["lo"]) if iv else None
    std_upper = std_path * np.exp(iv["hi"]) if iv else None

    brent, brent_chg = md["quotes"]["brent"]
    inr_rate, inr_chg = md["quotes"]["usdinr"]
    india = get_india_market_summary(brent, inr_rate, md["live"]["usdinr"], inr_chg)
    lt_forecast = lt.predict_longterm(months=36)
    trend = LongTermForecaster.get_trend_analysis(lt_forecast, spot)
    log.info("context ready: WTI %.2f on %s, news risk %.2f", spot, last_date.date(), news["aggregate_risk"])

    return SimpleNamespace(
        md=md,
        key=key,
        as_of=fetched_at,
        df=df,
        prices=prices,
        dates=dates,
        risk=risk,
        market_risk=float(risk[-1]),
        spot=spot,
        spot_change=md["quotes"]["wti"][1],
        brent=brent,
        brent_change=brent_chg,
        inr_rate=inr_rate,
        inr_change=inr_chg,
        ovx=md["quotes"]["ovx"][0],
        last_date=last_date,
        live=md["live"],
        all_live=all(md["live"].values()),
        nlp=nlp,
        news=news,
        news_gauge=get_risk_gauge_data(news["aggregate_risk"]),
        std=st_models["std"],
        hybrid=st_models["hybrid"],
        backtest=backtest,
        validation=backtest.headline_metrics(),
        forecast_dates=forecast_dates,
        std_path=std_path,
        std_lower=std_lower,
        std_upper=std_upper,
        longterm=lt,
        lt_forecast=lt_forecast,
        lt_trend=trend,
        india=india,
    )


def risk_curve(ctx: SimpleNamespace) -> dict:
    return get_risk_curve(ctx.key, ctx.as_of, ctx.hybrid, ctx.prices)


def analyze_headline(ctx: SimpleNamespace, text: str):
    """Validated, cached analysis of user-entered text. Returns None for empty input."""
    text = clean_text(text)
    return analyze_text(text, ctx.nlp) if text else None


def chat_context(ctx: SimpleNamespace) -> dict:
    """Snapshot handed to the assistant on every run."""
    band = None
    if ctx.std_lower is not None:
        band = (float(ctx.std_lower[-1]), float(ctx.std_upper[-1]))
    return {
        "wti": ctx.spot,
        "brent": ctx.brent,
        "inr": ctx.inr_rate,
        "basket": ctx.india["indian_basket_usd"],
        "petrol": ctx.india["petrol_estimate_inr"],
        "diesel": ctx.india["diesel_estimate_inr"],
        "passthrough": ctx.india["passthrough"],
        "forecast": ctx.std_path,
        "forecast_band": band,
        "longterm": ctx.lt_trend,
        "news": ctx.news,
        "validation": ctx.validation,
        "market_risk": ctx.market_risk,
    }
