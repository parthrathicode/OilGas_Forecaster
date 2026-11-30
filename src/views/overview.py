"""Overview - the 15-second story: what the platform does and today's answer."""

from __future__ import annotations

import streamlit as st

import nav
import ui
from core import get_context
from views.common import data_pills, forecast_figure, range_picker


def render():
    ctx = get_context()
    gauge = ctx.news_gauge
    p30 = ctx.std_path[-1]
    d30 = (p30 / ctx.spot - 1) * 100

    ui.page_header(
        "Crude oil intelligence",
        "Where is oil heading, and what does it mean for India?",
        "Live market data and news, read by AI models, turned into price forecasts and fuel-cost impact.",
        pills=data_pills(ctx),
    )

    ui.flow([
        ("1 · Input", "Live data",
         f"WTI, Brent, oil volatility & USD/INR prices plus {ctx.news['total_analyzed']} news headlines.",
         ui.BLUE),
        ("2 · AI models", "Read, learn, forecast",
         "FinBERT scores the news · LSTM + pattern ensemble forecasts 30 days · XGBoost projects 3 years.",
         ui.ACCENT),
        ("3 · Output", "Decisions",
         "Price forecast with a risk range, a news-risk index and petrol & diesel impact.", ui.TEAL),
    ])

    bt = ctx.backtest
    acc1, acc30 = bt.accuracy("lstm", 1), bt.accuracy("lstm", 30)
    ui.kpi_grid([
        ui.kpi("WTI crude today", ui.usd(ctx.spot), "/bbl", ctx.spot_change, sub="vs previous close",
               accent=ui.BLUE),
        ui.kpi("30-day forecast", ui.usd(p30), "/bbl", d30, sub=f"range {ui.usd(ctx.std_lower[-1], 0)}–"
               f"{ui.usd(ctx.std_upper[-1], 0)}", accent=ui.ACCENT),
        ui.kpi("Forecast accuracy", f"{acc1:.1f}%", "", sub=f"1-day ahead · {acc30:.1f}% at 30 days",
               accent=ui.GREEN),
        ui.kpi("News risk", f"{ctx.news['aggregate_risk']:.2f}", "", tag=(gauge["level"], gauge["color"]),
               sub="0 calm · 1 extreme", accent=gauge["color"]),
        ui.kpi("Petrol in India", ui.inr(ctx.india["petrol_estimate_inr"]), "/L",
               sub="cost-based estimate, Delhi", accent=ui.TEAL),
    ])

    left, right = st.columns([2.1, 1], gap="medium")
    with left:
        with ui.card("WTI price and 30-day forecast",
                     "Dotted: the model's predictions on unseen data · shaded: 80% range of likely outcomes",
                     right=ui.accuracy_badges([(acc1, "1-day"), (acc30, "30-day")])):
            days = range_picker("overview_range", default="3M", options=("1M", "3M", "6M", "1Y", "3Y"))
            history = ctx.df["Price"].iloc[-days:]
            ui.chart(forecast_figure(history, ctx.forecast_dates, ctx.std_path, ctx.std_lower, ctx.std_upper,
                                     name="AI forecast", predicted=bt.prediction_series("lstm", 1)["predicted"],
                                     height=400))

    with right:
        with ui.card("Today's headlines", "Scored by the news AI"):
            top = sorted(ctx.news["headlines"], key=lambda h: h["published"], reverse=True)[:5]
            ui.html_block("".join(ui.news_card(h, compact=True) for h in top))
            st.page_link(nav.get("news"), label="All headlines & risk", icon=":material/arrow_forward:")
