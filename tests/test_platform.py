"""
Offline tests for the platform's core logic (no network, no FinBERT download).

Run from the project root:
    .venv\\Scripts\\python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from backtester import ModelBacktester, compute_metrics  # noqa: E402
from chatbot import OilMarketChatbot  # noqa: E402
from config import MAX_CHAT_CHARS, MAX_HEADLINE_CHARS, get_secret  # noqa: E402
from india_data import estimate_indian_fuel_prices, fuel_passthrough  # noqa: E402
from longterm_predictor import LongTermForecaster, _shape_preserving_interpolate  # noqa: E402
from market_data import _fallback_ovx, _fallback_wti, clean_wti, market_risk_index  # noqa: E402
from news_feed import _safe_link, get_risk_gauge_data  # noqa: E402
from nlp_scorer import GeopoliticalRiskScorer, clean_text  # noqa: E402
from price_predictor import (  # noqa: E402
    HybridPricePredictorEngine, PatternMatcher, PricePredictorEngine, make_windows,
)
from views.common import forecast_figure  # noqa: E402


def lexicon_scorer():
    """A scorer that skips loading FinBERT, so domain logic is tested deterministically."""
    scorer = GeopoliticalRiskScorer.__new__(GeopoliticalRiskScorer)
    scorer.model_name, scorer.available, scorer.error, scorer.nlp_pipeline = "offline", False, None, None
    return scorer


def synthetic_prices(n=900, seed=3):
    rng = np.random.default_rng(seed)
    return 70 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))


class TestMarketData(unittest.TestCase):
    def test_negative_settlement_is_replaced(self):
        s = pd.Series([18.0, -37.6, 10.0], index=pd.bdate_range("2020-04-17", periods=3))
        cleaned = clean_wti(s)
        self.assertTrue((cleaned > 0).all())
        self.assertEqual(cleaned.iloc[1], 18.0)

    def test_risk_index_is_bounded(self):
        wti = _fallback_wti()
        risk = market_risk_index(_fallback_ovx(wti), wti.index)
        self.assertEqual(len(risk), len(wti))
        self.assertTrue(risk.between(0, 1).all())


class TestPricePredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices = synthetic_prices()
        cls.risk = np.linspace(0.2, 0.8, len(cls.prices))
        cls.std = PricePredictorEngine().fit(cls.prices, epochs=2)
        cls.hybrid = HybridPricePredictorEngine().fit(cls.prices, cls.risk, epochs=2)

    def test_window_shapes(self):
        X, y = make_windows(self.prices, [100, 200], risk=self.risk)
        self.assertEqual(X.shape, (2, 30, 2))
        self.assertEqual(y.shape, (2, 30))

    def test_forecast_is_finite_and_positive(self):
        path = self.std.forecast(self.prices)
        self.assertEqual(path.shape, (30,))
        self.assertTrue(np.all(np.isfinite(path)) and np.all(path > 0))

    def test_quantiles_are_ordered(self):
        q = self.hybrid.forecast_quantiles(self.prices, 0.7)
        self.assertTrue(np.all(q["lower"] <= q["median"]) and np.all(q["median"] <= q["upper"]))

    def test_risk_is_clipped(self):
        np.testing.assert_allclose(self.hybrid.forecast(self.prices, 5.0), self.hybrid.forecast(self.prices, 1.0))

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            self.std.forecast(self.prices[:10])                      # too short
        with self.assertRaises(ValueError):
            self.std.forecast(np.r_[self.prices[:-1], np.nan])       # NaN
        with self.assertRaises(ValueError):
            self.std.forecast(np.r_[self.prices[:-1], -5.0])         # negative
        with self.assertRaises(ValueError):
            self.hybrid.forecast(self.prices, float("nan"))          # bad risk


class TestPatternMatcher(unittest.TestCase):
    def test_uses_only_data_available_at_the_origin(self):
        prices = synthetic_prices()
        matcher, origin = PatternMatcher(k=5), 600
        before = matcher.predict_log_returns(prices, [origin])
        altered = prices.copy()
        altered[origin + 1:] *= 1.5                           # rewrite the future
        np.testing.assert_allclose(matcher.predict_log_returns(altered, [origin]), before)

    def test_repeating_pattern_is_continued(self):
        t = np.arange(700)
        prices = 80 * np.exp(0.05 * np.sin(2 * np.pi * t / 40))
        origin = 620
        forecast = 80 * np.exp(0.05 * np.sin(2 * np.pi * (origin + np.arange(1, 31)) / 40))
        path = prices[origin] * np.exp(PatternMatcher(k=5).predict_log_returns(prices, [origin])[0])
        np.testing.assert_allclose(path, forecast, rtol=1e-3)

    def test_too_little_history_gives_nan(self):
        out = PatternMatcher(k=12).predict_log_returns(synthetic_prices()[:80], [60])
        self.assertTrue(np.isnan(out).all())


class TestBacktester(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices = synthetic_prices()
        cls.dates = pd.bdate_range("2015-01-01", periods=len(cls.prices))
        cls.bt = ModelBacktester(train_kwargs={"epochs": 1})
        cls.bt.run_walkforward(cls.prices, cls.dates, np.linspace(0.2, 0.8, len(cls.prices)))

    def test_predictions_reach_the_latest_price(self):
        s = self.bt.prediction_series("lstm", 1)
        self.assertEqual(s.index[-1], self.dates[-1])
        self.assertAlmostEqual(s["actual"].iloc[-1], self.prices[-1])

    def test_accuracy_matches_the_plotted_series(self):
        for k in (1, 7, 30):
            s = self.bt.prediction_series("hybrid", k)
            expected = 100 - float((np.abs(s["predicted"] - s["actual"]) / s["actual"]).mean() * 100)
            self.assertAlmostEqual(self.bt.accuracy("hybrid", k), expected, places=6)

    def test_naive_predicts_the_origin_price(self):
        s = self.bt.prediction_series("naive", 5)
        np.testing.assert_allclose(s["predicted"], s["origin"])


class TestLongTerm(unittest.TestCase):
    def test_shape_preserving_interpolation_keeps_anchors_and_bounds(self):
        anchors = np.array([0, 1, 2, 6, 9], dtype=float)
        values = np.array([0.0, 0.02, 0.03, 0.08, 0.12])
        targets = np.linspace(0, 9, 91)
        result = _shape_preserving_interpolate(anchors, values, targets)

        np.testing.assert_allclose(_shape_preserving_interpolate(anchors, values, anchors), values)
        self.assertTrue(np.all(np.diff(result) >= 0))
        linear = np.interp(targets, anchors, values)
        self.assertGreater(np.max(np.abs(result - linear)), 1e-6)

    def test_outlook_shape_and_bands(self):
        df = _fallback_wti().to_frame("Price")
        model = LongTermForecaster().train(df)
        out = model.predict_longterm(months=36)
        self.assertEqual(len(out), 36)
        self.assertTrue(np.all(np.isfinite(out.values)))
        self.assertTrue((out["Lower"] <= out["Upper"]).all())
        self.assertTrue(all(0 <= w <= 1 for w in model.weights.values()))


class TestForecastFigure(unittest.TestCase):
    def test_predictions_are_clipped_to_the_window_and_forecast_is_anchored(self):
        dates = pd.bdate_range("2025-01-01", periods=126)
        full = pd.Series(np.linspace(45, 100, len(dates)), index=dates)
        history = full.iloc[-63:]
        predicted = full.shift(1).dropna() * 0.99            # covers more than the window shown
        forecast_dates = pd.bdate_range(dates[-1] + pd.offsets.BDay(1), periods=30)
        path = 100 + np.sin(np.arange(30) / 4)
        lower, upper = path - 3, path + 3

        fig = forecast_figure(history, forecast_dates, path, lower, upper, predicted=predicted)

        traces = {t.name: t for t in fig.data}
        shown = pd.DatetimeIndex(traces["Predicted (unseen data)"].x)
        self.assertGreaterEqual(shown.min(), history.index[0])
        self.assertLessEqual(shown.max(), history.index[-1])
        forecast = fig.data[-1]
        self.assertEqual(len(forecast.x), 31)
        self.assertAlmostEqual(forecast.y[0], history.iloc[-1])
        lo, hi = fig.layout.yaxis.range
        self.assertLess(lo, min(lower.min(), history.min()))
        self.assertGreater(hi, max(upper.max(), history.max()))


class TestNLP(unittest.TestCase):
    def setUp(self):
        self.scorer = lexicon_scorer()

    def test_clean_text(self):
        self.assertEqual(clean_text("  Oil\x00 jumps \n 5% "), "Oil jumps 5%")
        self.assertEqual(len(clean_text("x" * 1000)), MAX_HEADLINE_CHARS)
        self.assertEqual(clean_text(None), "")

    def test_direction(self):
        cases = {
            "Oil prices surge as Houthi drone attacks disrupt Red Sea shipping": "Bullish",
            "Crude slides as US inventories build and demand fears grow": "Bearish",
            "Crude oil prices near three-month lows as rising supply offsets Hormuz threat": "Bearish",
        }
        for headline, expected in cases.items():
            self.assertEqual(self.scorer.analyze_headline(headline)["direction"], expected, headline)

    def test_risk_scores_are_bounded(self):
        results = self.scorer.analyze_headlines(["War erupts near Hormuz", "Quiet day for oil", ""])
        self.assertEqual(len(results), 2)  # empty input dropped
        self.assertTrue(all(0 <= r["risk_score"] <= 1 for r in results))


class TestNewsAndIndia(unittest.TestCase):
    def test_safe_link(self):
        self.assertEqual(_safe_link("javascript:alert(1)"), "")
        self.assertEqual(_safe_link("https://example.com/a"), "https://example.com/a")

    def test_gauge_levels(self):
        self.assertEqual(get_risk_gauge_data(0.9)["level"], "Critical")
        self.assertEqual(get_risk_gauge_data(0.1)["level"], "Minimal")

    def test_fuel_estimate_matches_passthrough(self):
        base = estimate_indian_fuel_prices(70, 88)["estimated_petrol_inr"]
        plus_one = estimate_indian_fuel_prices(71, 88)["estimated_petrol_inr"]
        self.assertAlmostEqual(plus_one - base, fuel_passthrough(88, 70)["petrol"]["per_usd"], places=6)


class TestMetrics(unittest.TestCase):
    def test_perfect_forecast(self):
        m = compute_metrics([1, 2, 3], [1, 2, 3], origin_price=0.5)
        self.assertEqual(m["rmse"], 0)
        self.assertEqual(m["directional_accuracy"], 100)


class TestChatbot(unittest.TestCase):
    def setUp(self):
        os.environ.pop("GEMINI_API_KEY", None)
        self.bot = OilMarketChatbot(nlp_scorer=lexicon_scorer(), context={"wti": 80.0, "brent": 84.0, "inr": 88.0})

    def test_routing(self):
        self.assertIn("pushes crude higher", self.bot.respond("Why are oil prices rising?"))
        self.assertIn("Current prices", self.bot.respond("What's the current oil price?"))
        self.assertIn("Headline analysis", self.bot.respond("Tanker seized near the Strait of Hormuz today"))

    def test_accuracy_question_reports_accuracy(self):
        self.bot.update_context(validation={
            "lstm_acc_1": 98.1, "lstm_acc_30": 91.2, "hybrid_acc_1": 98.1, "hybrid_acc_30": 91.1,
            "naive_acc_1": 98.2, "naive_acc_30": 91.3, "lstm_dir_30": 48.0, "hybrid_dir_30": 48.0,
            "lstm_skill_30": -2.1, "n_forecasts": 822, "n_days": 851,
        })
        reply = self.bot.respond("How accurate are the forecasts?")
        self.assertIn("How accurate are the forecasts", reply)
        self.assertIn("98.1%", reply)

    def test_input_limits(self):
        self.assertIn("under", self.bot.respond("x" * (MAX_CHAT_CHARS + 1)))
        self.assertIn("Ask me anything", self.bot.respond("   "))

    def test_secret_from_environment(self):
        os.environ["GC_TEST_SECRET"] = " value "
        self.assertEqual(get_secret("GC_TEST_SECRET"), "value")
        del os.environ["GC_TEST_SECRET"]


if __name__ == "__main__":
    unittest.main()
