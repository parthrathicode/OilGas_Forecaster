"""
Application service
===================
Owns the live state of the platform and turns it into the payloads the interface needs.

Start-up is staged so the app is usable at once: the stored snapshot of real data and the trained
models load first (a few seconds), then FinBERT, then a live refresh replaces the snapshot. Every
stage reports its status, and a failed stage leaves the previous good state in place.
"""

from __future__ import annotations

import datetime as dt
import json
import pickle
import threading
import time

import numpy as np
import pandas as pd

import india_data as india
import scenario as scenarios
from config import ARTIFACT_DIR, MARKET_TTL_SECONDS, NEWS_TTL_SECONDS, REFERENCE_DIR, get_logger, is_offline, set_offline, timed
from features import (FEATURE_NAMES, FEATURES, TRADING_YEAR, average_true_range, bollinger, build_features, build_panel, macd,
                      realised_vol, rsi)
from forecasting import paths
from forecasting.longterm import HORIZONS, LONG_FEATURES, long_features
from forecasting.protocol import HORIZON, TEST_START, Dataset
from forecasting.shortterm import GRID, LABELS
from forecasting.volatility import DAYS
from market_data import SERIES, load_gpr, load_long_history, load_market_data, read_snapshot_meta

log = get_logger("service")
STAGES = [("market", "Market data"), ("models", "Forecasting models"), ("forecast", "Forecast distribution"),
          ("nlp", "FinBERT language model"), ("news", "News intelligence")]
EVENT_NOTES = [
    ("2014-11-27", "OPEC keeps pumping"), ("2020-03-06", "COVID demand shock"),
    ("2022-02-24", "Ukraine invasion"), ("2023-04-02", "OPEC+ surprise cut"),
    ("2026-02-28", "Hormuz disruption"),
]


def to_json(value, digits=4):
    """JSON-safe, rounded copy of nested numpy / pandas / datetime data."""
    if isinstance(value, dict):
        return {str(k): to_json(v, digits) for k, v in value.items()}
    if isinstance(value, pd.Series):
        value = value.to_numpy()
    if isinstance(value, (pd.DatetimeIndex, pd.PeriodIndex)):
        return [str(v)[:10] for v in value]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple, set)):
        return [to_json(v, digits) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    return value


class Platform:
    def __init__(self):
        self._lock = threading.RLock()
        self._refreshing = threading.Lock()
        self.stages = {key: {"label": label, "state": "waiting", "detail": "", "seconds": None} for key, label in STAGES}
        self.market = self.data = self.news = self.nlp = None
        self.short = self.long = None
        self.forecast = self.outlook = None
        self._lab: dict[str, dict] = {}
        self._payloads: dict[str, dict] = {}
        self._news_at = self._market_at = 0.0
        self.last_error = ""
        self.started = time.time()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _stage(self, key, work, detail=""):
        self.stages[key].update(state="running", detail=detail)
        begun = time.perf_counter()
        try:
            result = work()
        except Exception as exc:
            log.exception("stage %s failed", key)
            self.stages[key].update(state="failed", detail=str(exc)[:200])
            self.last_error = f"{key}: {exc}"
            raise
        self.stages[key].update(state="done", seconds=round(time.perf_counter() - begun, 2))
        return result

    def boot(self):
        """Runs once in a background thread when the server starts."""
        try:
            threading.Thread(target=self._import_heavy, daemon=True).start()
            market = self._stage("market", lambda: load_market_data(offline=True), "Stored snapshot")
            self._stage("models", self._load_models)
            self._stage("forecast", lambda: self._install(market, refresh_gpr=False))
            self._market_at = 0.0
            nlp = self._stage("nlp", self._load_nlp)
            self.nlp = nlp
            if not is_offline():
                live = threading.Thread(target=self.refresh_market, daemon=True)
                live.start()
            self._stage("news", self.refresh_news)
            log.info("platform ready in %.1fs", time.time() - self.started)
        except Exception:
            log.error("start-up stopped: %s", self.last_error)

    @staticmethod
    def _import_heavy():
        import transformers  # noqa: F401  (warms the import while data loads)

    @staticmethod
    def _load_nlp():
        from nlp_scorer import get_shared_scorer

        return get_shared_scorer()

    def _load_models(self):
        import torch

        torch.set_num_threads(4)
        folder = ARTIFACT_DIR / "models"
        self.short = pickle.loads((folder / "short_term.pkl").read_bytes())
        self.long = pickle.loads((folder / "long_term.pkl").read_bytes())
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))

    def _install(self, market, refresh_gpr=True):
        """Builds features and forecasts for a new data set, then swaps them in together."""
        gpr = load_gpr(refresh=refresh_gpr)
        panel = build_panel(market["frames"], gpr)
        data = Dataset(panel, build_features(panel))
        forecast = self._short_forecast(data)
        outlook = self._long_forecast(market)
        with self._lock:
            self.market, self.data, self.gpr = market, data, gpr
            self.forecast, self.outlook = forecast, outlook
            self._payloads = {}

    def refresh_market(self):
        """Downloads fresh prices. Skipped if a refresh is already running."""
        if not self._refreshing.acquire(blocking=False):
            return
        try:
            with timed(log, "market refresh"):
                self._install(load_market_data())
            self._market_at = time.time()
            self.stages["market"].update(detail="Live" if all(self.market["live"].values()) else "Partly stored data")
        except Exception as exc:
            log.warning("live refresh failed: %s", exc)
            self.last_error = str(exc)
        finally:
            self._refreshing.release()

    def refresh_news(self):
        from news_feed import score_news_feed

        news = score_news_feed(self.nlp)
        with self._lock:
            self.news, self._news_at, self._payloads = news, time.time(), {}
        return news

    def maybe_refresh(self):
        """Called by the status endpoint: renews stale data in the background."""
        if is_offline() or self.data is None or self.news is None:
            return
        if time.time() - self._market_at > MARKET_TTL_SECONDS and not self._refreshing.locked():
            self._market_at = time.time()
            threading.Thread(target=self.refresh_market, daemon=True).start()
        if time.time() - self._news_at > NEWS_TTL_SECONDS:
            self._news_at = time.time()
            threading.Thread(target=self.refresh_news, daemon=True).start()

    def set_mode(self, offline: bool):
        set_offline(offline)
        if offline:
            self._install(load_market_data(offline=True), refresh_gpr=False)
            self.stages["market"].update(detail="Stored snapshot")
        else:
            self.refresh_market()
        self.refresh_news()

    def cached(self, key: str, build) -> dict:
        """Keeps a payload until the market data or the news behind it change."""
        store = self._payloads
        if key not in store:
            store[key] = build()
        return store[key]

    @property
    def ready(self) -> bool:
        return self.forecast is not None

    # ------------------------------------------------------------------
    # Forecast assembly
    # ------------------------------------------------------------------
    def _short_forecast(self, data: Dataset) -> dict:
        engine, last = self.short, len(data.price) - 1
        members = engine.member_paths(data, [last])
        centre = engine.centre(members)
        shocks = paths.typical_shocks(paths.past_moves(data.log_price, data.sigma), engine.scale(data, [last])[0])
        return {"origin": last, "shocks": shocks, "backcast": self._backcast(data), "spot": float(data.price[last]), "date": data.dates[last],
                "dates": pd.bdate_range(data.dates[last] + pd.offsets.BDay(1), periods=HORIZON),
                "centre": centre[0], "members": {k: v[0] for k, v in members.items()},
                "simulated": engine.simulate(data, last, n_paths=60, seed=7)}

    def _backcast(self, data: Dataset) -> pd.Series:
        """
        What was predicted for each past day one trading day earlier. Stored test forecasts come first
        (their models stopped learning in August 2023); newer days use the released model, which had
        not seen them either.
        """
        stored = self.lab("short_term")["series"]["1"]
        past = pd.Series(stored["v4"], index=pd.DatetimeIndex(stored["date"]), dtype=float)
        newer = np.arange(max(data.position(stored["date"][-1]), 0), len(data.price) - 1)
        if len(newer):
            move = self.short.centre(self.short.member_paths(data, newer))[:, 0]
            past = pd.concat([past, pd.Series(data.price[newer] * np.exp(move), index=data.dates[newer + 1])])
        return past[~past.index.duplicated()]

    def _projected(self, centre=None, risk=None) -> np.ndarray:
        """
        The 30-day price drawn as one typical route around ``centre`` (log change), by default the
        published median, on which it ends. See forecasting/paths.py.
        """
        f = self.forecast
        sigma = self.short.scale(self.data, [f["origin"]], risk)[0]
        if centre is None:
            centre = np.log(self.quantiles([0.5], risk)[:, 0] / f["spot"])
        return f["spot"] * np.exp(paths.draw(centre, sigma, f["shocks"]))

    def _predicted(self, dates) -> np.ndarray:
        return self.forecast["backcast"].reindex(pd.DatetimeIndex(dates)).to_numpy()

    def _long_forecast(self, market) -> dict:
        history = load_long_history(market["wti"]["Price"])
        features = long_features(history).iloc[-1]
        price = float(history["price"].iloc[-1])
        table = self.long.predict(features.to_numpy(), price, history.index[-1])
        monthly = history["price"].resample("ME").mean()
        sigma = paths.sigma_from_band(table["q10"], table["q90"])
        shocks = paths.typical_shocks(paths.past_moves(np.log(monthly.iloc[:-1])), sigma, block=3)
        table["path"] = paths.draw_in_band(table["price"], table["q10"], table["q90"], shocks)
        return {"table": table, "features": features, "spot": price, "monthly": monthly,
                "real_monthly": history["real"].resample("ME").mean()}

    def quantiles(self, levels, risk=None) -> np.ndarray:
        """(30 x Q) price quantiles for the live forecast."""
        f = self.forecast
        q = self.short.quantile_paths(self.data, [f["origin"]], levels, f["centre"][None], risk)[0]
        return f["spot"] * np.exp(q)

    def chance(self, threshold: float, day: int, above: bool = True, risk: float | None = None) -> float:
        """Chance (%) that WTI closes above / below a level on trading day ``day``."""
        f = self.forecast
        scale = self.short.scale(self.data, [f["origin"]], risk)[0]
        below = float(self.short.probability_below(np.log(threshold / f["spot"]), scale[day - 1], f["centre"][day - 1], day))
        return (1 - below if above else below) * 100

    # ------------------------------------------------------------------
    # Payloads
    # ------------------------------------------------------------------
    def status(self) -> dict:
        self.maybe_refresh()
        meta = read_snapshot_meta()
        out = {"ready": self.ready, "news_ready": self.news is not None, "offline": is_offline(),
               "stages": [{"key": k, **self.stages[k]} for k, _ in STAGES], "refreshing": self._refreshing.locked(),
               "error": self.last_error, "server_time": dt.datetime.now()}
        if self.market:
            live = self.market["live"]
            out.update(live=all(live.values()) and not is_offline(), any_live=any(live.values()) and not is_offline(),
                       last_price_date=self.data.dates[-1].date(), fetched_at=self.market["fetched_at"],
                       snapshot_at=max((m["saved_at"] for m in meta.values()), default=None),
                       series=[{"key": k, "label": SERIES[k][1], "live": live[k], "last": f"{self.market['frames'][k].index[-1]:%Y-%m-%d}"}
                               for k in live])
        if self.news:
            out.update(news_live=self.news["live"], news_at=self.news["newest"])
        return to_json(out)

    def base_prices(self) -> dict:
        quotes = self.market["quotes"]
        spread = india.basket_spread(self.market["brent"])
        brent, fx = quotes["brent"][0], quotes["usdinr"][0]
        return {"wti": quotes["wti"][0], "brent": brent, "fx": fx, "spread": spread, "basket": brent + spread}

    def overview(self) -> dict:
        base, f = self.base_prices(), self.forecast
        q = self.quantiles([0.025, 0.1, 0.5, 0.9, 0.975])
        fuel = india.estimate_indian_fuel_prices(base["basket"], base["fx"])
        spark = {k: self.market["frames"][k]["close"].iloc[-60:] for k in ("wti", "brent", "usdinr", "ovx")}
        quotes = [{"key": k, "label": label, "unit": unit, "value": self.market["quotes"][k][0], "change": self.market["quotes"][k][1],
                   "spark": spark[k], "live": self.market["live"][k]}
                  for k, label, unit in (("wti", "WTI crude", "$/bbl"), ("brent", "Brent crude", "$/bbl"),
                                         ("usdinr", "USD / INR", "₹"), ("ovx", "Oil volatility (OVX)", "%"))]
        level = self._range_level()
        return to_json({
            "date": f["date"], "quotes": quotes, "spot": f["spot"],
            "forecast": {"day30": q[29, 2], "change": (q[29, 2] / f["spot"] - 1) * 100, "lo80": q[29, 1], "hi80": q[29, 3],
                         "lo95": q[29, 0], "hi95": q[29, 4], "volatility": level["volatility"], "volatility_rank": level["rank"]},
            "news": self._news_summary(), "pump": {k: india.reference()["pump"][k]["retail"] for k in india.FUELS},
            "linked": {k: fuel[f"estimated_{k}_inr"] for k in india.FUELS}, "basket": base["basket"],
            "accuracy": self._accuracy_summary(),
            "outlook": {"month12": self.outlook["table"]["price"].iloc[11], "lo80": self.outlook["table"]["q10"].iloc[11],
                        "hi80": self.outlook["table"]["q90"].iloc[11]},
            "history": {"date": self.data.dates[-1300:], "price": self.data.price[-1300:]},
            "path": {"date": f["dates"], "projected": self._projected(), "predicted": self._predicted(self.data.dates[-45:]),
                     "median": q[:, 2], "lo80": q[:, 1], "hi80": q[:, 3], "lo95": q[:, 0], "hi95": q[:, 4]},
        })

    def _accuracy_summary(self) -> dict:
        short, news = self.lab("short_term"), self.lab("nlp")
        m = short["metrics"]["ensemble"]
        return {"error1": m["1"]["mape"], "error30": m["30"]["mape"], "direction30": m["30"]["direction"],
                "inside95": short["intervals"]["v4_95"]["mean_coverage"], "news": news["independent"]["v4"]["accuracy"]}

    def _news_summary(self):
        if not self.news:
            return None
        from news_feed import get_risk_gauge_data

        return {"risk": self.news["aggregate_risk"], **get_risk_gauge_data(self.news["aggregate_risk"]),
                "bullish": self.news["bullish"], "bearish": self.news["bearish"], "neutral": self.news["neutral"],
                "count": self.news["total_analyzed"], "live": self.news["live"],
                "top": [{k: h[k] for k in ("title", "source", "link", "published", "direction", "risk_score", "event")}
                        for h in self.news["headlines"][:6]]}

    def _range_level(self):
        scale = self.short.scale(self.data, [self.forecast["origin"]])[0]
        volatility = float(scale[29] * np.sqrt(TRADING_YEAR / 30) * 100)
        past = self.short.scale(self.data, np.arange(len(self.data.price) - 1260, len(self.data.price)))[:, 29] * np.sqrt(TRADING_YEAR / 30) * 100
        return {"volatility": volatility, "rank": float(np.mean(past <= volatility) * 100)}

    def candles(self, symbol: str) -> dict:
        if symbol not in ("wti", "brent"):
            raise KeyError(symbol)
        frame = self.market["frames"][symbol]
        close, bands, lines = frame["close"], bollinger(frame["close"]), macd(frame["close"])
        out = {"date": frame.index, **{c: frame[c] for c in ("open", "high", "low", "close", "volume")},
               "ma20": close.rolling(20).mean(), "ma50": close.rolling(50).mean(), "ma200": close.rolling(200).mean(),
               "bb_upper": bands["upper"], "bb_lower": bands["lower"], "rsi": rsi(close), "macd": lines["macd"],
               "macd_signal": lines["signal"], "macd_hist": lines["hist"], "atr": average_true_range(frame)}
        return {**to_json(out, 3), "symbol": symbol, "label": SERIES[symbol][1],
                "events": [{"date": d, "label": t} for d, t in EVENT_NOTES if pd.Timestamp(d) >= frame.index[0]]}

    def market_context(self) -> dict:
        """Volatility, regimes, drawdown, spread, geopolitical risk and cross-market correlations."""
        frames, dates = self.market["frames"], self.data.dates
        start = max(self.data.position("2008-07-01"), 0)
        price = pd.Series(self.data.price, index=dates)
        r = np.log(price).diff()
        rv = realised_vol(r, 20) * 100
        ovx = self.market["ovx"]
        trend = price / price.rolling(200).mean() - 1
        rank = rv.rolling(756, min_periods=250).rank(pct=True)
        regime = np.select([(rank >= 0.8), (trend > 0.05), (trend < -0.05)], [3, 2, 0], 1)
        weekly = slice(start, None, 3)
        returns = pd.DataFrame({SERIES[k][1]: np.log(frames[k]["close"]).reindex(dates).ffill().diff() for k in
                                ("wti", "brent", "natgas", "gold", "copper", "dxy", "sp500", "energy_equity", "usdinr", "ovx")})
        correlation = {str(w): returns.iloc[-w:].corr().round(3) for w in (60, 250, 1250)}
        gpr = self.gpr.rolling(7).mean().loc["2008-07-01":].iloc[::3]
        spread = (frames["brent"]["close"].reindex(dates).ffill() - price)
        return to_json({
            "date": dates[weekly], "price": price.iloc[weekly], "realised": rv.iloc[weekly], "ovx": ovx.iloc[weekly],
            "drawdown": (price / price.cummax() - 1).iloc[weekly] * 100, "regime": regime[weekly],
            "regime_labels": ["Downtrend", "Range-bound", "Uptrend", "High volatility"], "regime_now": int(regime[-1]),
            "spread": spread.iloc[weekly], "gpr": {"date": gpr.index, "value": gpr},
            "risk_index": float(self.market["risk_index"].iloc[-1]), "ovx_now": float(ovx.iloc[-1]), "realised_now": float(rv.iloc[-1]),
            "correlation": {w: {"labels": list(c.columns), "matrix": c.to_numpy()} for w, c in correlation.items()},
            "events": [{"date": d, "label": t} for d, t in EVENT_NOTES],
        }, 3)

    def short_term(self, risk: float | None = None, history: int = 500) -> dict:
        f, engine = self.forecast, self.short
        levels = [0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975]
        q = self.quantiles(levels, risk)
        scale = engine.scale(self.data, [f["origin"]], risk)[0]
        spot = f["spot"]
        chance = lambda threshold, h, above=True: self.chance(threshold, h, above, risk)  # noqa: E731

        densities = {}
        for h in (7, 15, 30):
            x = spot * np.exp(f["centre"][h - 1] + scale[h - 1] * np.linspace(-3.6, 3.6, 90))
            cdf = engine.probability_below(np.log(x / spot), scale[h - 1], f["centre"][h - 1], h)
            density = np.gradient(cdf, x)
            kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.6) ** 2)
            densities[h] = {"price": x, "density": np.convolve(density, kernel / kernel.sum(), mode="same")}

        # Exact decomposition of the (linear) volatility model at the 30-day horizon.
        names, coef = engine.har.names, engine.har.coef[-1][1:]
        columns = [FEATURE_NAMES.index(n) for n in names]
        today, usual = self.data.X[f["origin"], columns], np.nanmean(self.data.X[self.data.position("2010-01-01"):, columns], axis=0)
        drivers = [{"feature": n, "label": FEATURES[n][1], "effect": float((np.exp(c * (a - b)) - 1) * 100)}
                   for n, c, a, b in zip(names, coef, today, usual)]
        steps = f["centre"] - np.concatenate([[0.0], f["centre"][:-1]])
        projected = self._projected(risk=risk)
        return to_json({
            "spot": spot, "origin": f["date"], "dates": f["dates"], "risk": risk, "levels": levels, "quantiles": q.T,
            "history": {"date": self.data.dates[-history:], "price": self.data.price[-history:], "predicted": self._predicted(self.data.dates[-history:])},
            "projected": projected,
            "members": [{"key": k, "label": LABELS[k], "weight": engine.weights.get(k, 0), "path": spot * np.exp(v), "projected": self._projected(v, risk)}
                        for k, v in f["members"].items()],
            "simulated": spot * np.exp(f["simulated"][:24] * (scale / engine.scale(self.data, [f["origin"]])[0])[None]),
            "projected_change": (projected / np.concatenate([[spot], projected[:-1]]) - 1) * 100, "daily_change": (np.exp(steps) - 1) * 100, "daily_sigma": np.sqrt(np.maximum(np.diff(scale ** 2, prepend=0), 0)) * 100,
            "probability": {"up": chance(spot, 30), "up10": chance(spot * 1.1, 30), "down10": chance(spot * 0.9, 30, False),
                            "up5_7d": chance(spot * 1.05, 7), "down5_7d": chance(spot * 0.95, 7, False)},
            "density": densities, "volatility": scale[29] * np.sqrt(TRADING_YEAR / 30) * 100, "drivers": drivers,
            "sensitivity": [{"risk": r, "lo": v[1], "hi": v[2]} for r, v in ((r, self._range_at(r)) for r in [*np.arange(0, 1, 0.05), 0.99])],
            "market_risk": float(self.market["risk_index"].iloc[-1]), "news_risk": self.news["aggregate_risk"] if self.news else None,
            "attention": self._attention(), "trained_to": self.manifest["short_term"]["train_end"], "stack_total": sum(engine.weights.values()),
        }, 3)

    def _attention(self) -> dict:
        weights = self.short.attention(self.data, self.forecast["origin"])
        return {"date": self.data.dates[-len(weights):], "weight": weights * 100}

    def _range_at(self, risk):
        q = self.quantiles([0.1, 0.9], risk)[29]
        return risk, q[0], q[1]

    def long_term(self) -> dict:
        o = self.outlook
        table, monthly = o["table"], o["monthly"].loc["1990":]
        report = self.lab("long_term")
        earlier = report["series"]["3"]
        predicted = pd.Series(earlier["v4"], index=pd.PeriodIndex(earlier["date"], freq="M"), dtype=float).reindex(monthly.index.to_period("M"))
        return to_json({
            "spot": o["spot"], "date": table.index, **{c.replace(".", "_"): table[c] for c in table.columns},
            "history": {"date": monthly.index, "price": monthly, "predicted": predicted.to_numpy(), "real": o["real_monthly"].loc["1990":]},
            "yearly": [{"year": int(y), "price": g["price"].mean(), "lo": g["q10"].mean(), "hi": g["q90"].mean()} for y, g in table.groupby(table.index.year)],
            "features": [{"name": k, "label": LONG_FEATURES[k], "value": o["features"][k], "importance": w}
                         for k, w in sorted(zip(LONG_FEATURES, self.long.importance), key=lambda p: -p[1])],
            "skill": {h: {"skill": report["metrics"][str(h)]["v4"]["skill_log"], "mape": report["metrics"][str(h)]["v4"]["mape"],
                          "coverage": report["coverage"][str(h)]["80"]["coverage"], "independent": report["metrics"][str(h)]["independent"]} for h in HORIZONS},
            "trained_to": self.long.trained_to,
        }, 3)

    def news_payload(self) -> dict:
        return to_json({**self.news, "gauge": self._news_summary()})

    def analyze(self, text: str) -> dict:
        result = self.nlp.analyze_headline(text)
        return to_json({**result, "words": self.nlp.explain_words(text), "engine": self.nlp.engine_name})

    def world_map(self) -> dict:
        reference = json.loads((REFERENCE_DIR / "world_oil.json").read_text(encoding="utf-8"))
        return to_json({**reference, "news": self.news["places"] if self.news else [], "news_live": bool(self.news and self.news["live"]),
                        "suppliers": india.reference()["suppliers"], "imports": india.reference()["imports"]})

    def india_payload(self) -> dict:
        base = self.base_prices()
        fuel = india.estimate_indian_fuel_prices(base["basket"], base["fx"])
        basket_axis = np.arange(50, 131, 10)
        fx_axis = np.arange(np.floor(base["fx"] / 2) * 2 - 8, np.floor(base["fx"] / 2) * 2 + 9, 2)
        recent = pd.DataFrame({"brent": self.market["brent"], "fx": self.market["usdinr"]}).ffill().dropna().iloc[-60:]
        past = {f: [india.estimate_indian_fuel_prices(b + base["spread"], r)[f"estimated_{f}_inr"] for b, r in recent.to_numpy()] for f in india.FUELS}
        ratio = self.quantiles([0.1, 0.5, 0.9]) / self.forecast["spot"]
        path = {f: [[india.estimate_indian_fuel_prices(base["brent"] * r + base["spread"], base["fx"])[f"estimated_{f}_inr"] for r in row] for row in ratio]
                for f in india.FUELS}
        projected = {f: [india.estimate_indian_fuel_prices(base["brent"] * r + base["spread"], base["fx"])[f"estimated_{f}_inr"]
                         for r in self._projected() / self.forecast["spot"]] for f in india.FUELS}
        # The move predicted for WTI a day earlier, applied to that earlier day's Brent and exchange rate.
        wti = pd.Series(self.data.price, index=self.data.dates).reindex(recent.index).ffill()
        ratios = (self._predicted(recent.index) / wti.shift(1)).to_numpy()
        earlier = recent.shift(1).to_numpy()
        predicted = {f: [india.estimate_indian_fuel_prices(b * r + base["spread"], x)[f"estimated_{f}_inr"] if np.isfinite(r) else None
                         for (b, x), r in zip(earlier, ratios)] for f in india.FUELS}
        fx = self.market["usdinr"].iloc[-1300:]
        return to_json({
            "base": base, "linked": fuel, "pump": india.pump_breakdown(fuel["crude_inr_per_litre"]), "passthrough": india.fuel_passthrough(base["fx"], base["basket"]),
            "bill": india.import_bill(base["basket"], base["fx"]), "bill_per_usd": india.import_bill_impact(1, base["fx"]), "reference": india.reference(),
            "bill_per_inr": india.import_bill(base["basket"], base["fx"] + 1)["inr_lakh_crore"] - india.import_bill(base["basket"], base["fx"])["inr_lakh_crore"],
            "processing": india.processing_margin(), "params": india.FUEL_PARAMS, "litres_per_barrel": india.LITRES_PER_BARREL,
            "heatmap": {"basket": basket_axis, "fx": fx_axis, **{f: [[india.estimate_indian_fuel_prices(c, r)[f"estimated_{f}_inr"] for c in basket_axis] for r in fx_axis] for f in india.FUELS}},
            "outlook": {"date": self.forecast["dates"], **path, "projected": projected},
            "linked_history": {"date": recent.index, **past, "predicted": predicted}, "fx_history": {"date": fx.index, "value": fx},
        }, 3)

    def scenario_base(self) -> dict:
        f, base = self.forecast, self.base_prices()
        z = np.stack([np.interp([0.1, 0.5, 0.9], GRID, row) for row in self.short.z])
        return {**base, "median": self.quantiles([0.5])[:, 0], "z": z[:, [0, 2]] - z[:, [1]],
                # The live options market is the baseline; the slider only takes over once it is moved.
                "scale": lambda risk: self.short.scale(self.data, [f["origin"]], None if abs(risk - self.default_scenario()["risk"]) < 0.006 else risk)[0]}

    def default_scenario(self) -> dict:
        return {"risk": round(float(self.market["risk_index"].iloc[-1]), 2), "fx": round(self.base_prices()["fx"], 2)}

    def scenario_config(self) -> dict:
        default = {**scenarios.asdict(scenarios.Scenario()), **self.default_scenario()}
        presets = []
        for key, (title, text, values) in scenarios.PRESETS.items():
            values = dict(values)
            if "fx_change" in values:
                values["fx"] = round(default["fx"] * (1 + values.pop("fx_change") / 100), 2)
            presets.append({"key": key, "title": title, "text": text, "values": values})
        spec = lambda group: [{"key": k, "min": v[0], "max": v[1], "step": v[2], "unit": v[3], "label": v[4], "help": v[5]} for k, v in group.items()]  # noqa: E731
        results = [{"key": p["key"], "title": p["title"], **{k: v for k, v in self.scenario({**default, **p["values"]}).items() if k in ("simulated", "change_pct", "risk_level")}} for p in presets]
        return to_json({"controls": spec(scenarios.CONTROLS), "assumptions": spec(scenarios.ASSUMPTIONS), "default": default, "presets": presets,
                        "comparison": results, "world_supply": scenarios.WORLD_SUPPLY_MBD})

    def scenario(self, values: dict) -> dict:
        s = scenarios.Scenario(**{**self.default_scenario(), **{k: v for k, v in values.items() if k in scenarios.SCENARIO_FIELDS}})
        base = self.scenario_base()
        result = scenarios.run_scenario(s, base, base["spread"])
        history = {"date": self.data.dates[-60:], "price": self.data.price[-60:], "predicted": self._predicted(self.data.dates[-60:])}
        # The same daily swings as the baseline (smaller if the scenario is calmer), so the gap between the lines is its effect.
        usual = self.short.scale(self.data, [self.forecast["origin"]])[0]
        sigma, spot, shocks = np.minimum(base["scale"](s.risk) * s.volatility, usual), self.forecast["spot"], self.forecast["shocks"]
        result.update(projected=spot * np.exp(paths.draw(np.log(result["median"] / spot), sigma, shocks)), baseline_projected=self._projected())
        return to_json({**result, "dates": self.forecast["dates"], "spot": self.forecast["spot"], "history": history,
                        "heatmap": scenarios.sensitivity(base, base["spread"], s)}, 3)

    def lab(self, name: str) -> dict:
        if name not in ("short_term", "long_term", "nlp", "accuracy"):
            raise KeyError(name)
        if name not in self._lab:
            self._lab[name] = json.loads((ARTIFACT_DIR / f"{name}.json").read_text(encoding="utf-8"))
        return self._lab[name]

    def short_lab(self) -> dict:
        """The stored test report, with a typical route added to each crisis from what was known on its first day."""
        report, crises = self.lab("short_term"), []
        for c in report["crises"]:
            end = self.data.position(c["origin"]) + 1
            sigma = paths.sigma_from_band(np.array(c["lo80"]), np.array(c["hi80"]))
            shocks = paths.typical_shocks(paths.past_moves(self.data.log_price[:end], self.data.sigma[:end]), sigma)
            crises.append({**c, "projected": np.round(paths.draw_in_band(np.array(c["v4"]), np.array(c["lo80"]), np.array(c["hi80"]), shocks), 3).tolist()})
        return {**report, "crises": crises}

    def dataset_report(self) -> dict:
        """Data quality, stationarity, feature definitions and correlations for the Model Lab."""
        meta = json.loads((ARTIFACT_DIR.parent / "data" / "training" / "meta.json").read_text(encoding="utf-8"))
        snapshot = read_snapshot_meta()
        start = self.data.position("2010-01-01")
        frame = pd.DataFrame(self.data.X[start:], columns=FEATURE_NAMES)
        chosen = ["ret_20", "rsi_14", "ema_gap_50", "rv_20", "ovx", "vol_premium", "vix", "brent_wti", "crack_spread", "gold_ret_20",
                  "copper_ret_20", "dxy_ret_20", "sp500_ret_20", "energy_rel_20", "gpr_level", "drawdown_250"]
        future_move = self.data.targets[start:, 19]
        future_size = np.abs(self.data.log_moves[start:, 19])
        ok = np.isfinite(future_move)
        signal = [{"feature": n, "group": FEATURES[n][0], "label": FEATURES[n][1],
                   "direction": frame[n][ok].corr(pd.Series(future_move[ok], index=frame.index[ok]), method="spearman"),
                   "size": frame[n][ok].corr(pd.Series(future_size[ok], index=frame.index[ok]), method="spearman")} for n in FEATURE_NAMES]
        return to_json({
            "series": [{"key": k, "symbol": SERIES[k][0] if k in SERIES else "GPR", "label": SERIES[k][1] if k in SERIES else "Geopolitical Risk index",
                        "unit": SERIES[k][2] if k in SERIES else "index", **{c: v[c] for c in ("first", "last", "rows", "quality")}} for k, v in snapshot.items()],
            "stationarity": meta["stationarity"], "training_rows": meta["rows"], "training_last": meta["last"], "long_first": meta["long_first"],
            "features": [{"name": n, "group": g, "label": t} for n, (g, t) in FEATURES.items()], "signal": signal,
            "correlation": {"labels": chosen, "matrix": frame[chosen].corr().to_numpy()}, "test_start": TEST_START, "manifest": self.manifest,
        }, 3)


platform = Platform()
