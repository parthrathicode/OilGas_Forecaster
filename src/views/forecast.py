"""Short-term (30 trading day) forecast page."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from core import get_context, risk_curve
from views.common import data_pills, forecast_figure, prediction_check, range_picker, rgba

MODELS = ["Price-only LSTM", "Risk-aware LSTM"]
RISK_SOURCES = ["News", "Market (OVX)", "Custom"]


def render():
    ctx = get_context()
    ui.page_header("Forecasting", "30-day price forecast",
                   "Pick a model and a risk level - the forecast and its range update instantly.",
                   pills=data_pills(ctx))

    with ui.card():
        c1, c2, c3 = st.columns([1.4, 1.4, 1], gap="medium")
        model = c1.segmented_control("Model", MODELS, default=MODELS[1], key="fc_model") or MODELS[1]
        risk_aware = model == MODELS[1]
        source = c2.segmented_control("Risk input", RISK_SOURCES, default=RISK_SOURCES[0], key="fc_source",
                                      disabled=not risk_aware,
                                      help="News: today's headline risk. Market: oil options volatility "
                                           "(OVX) percentile. Custom: your own scenario.") or RISK_SOURCES[0]
        if source == "News":
            risk = float(ctx.news["aggregate_risk"])
            c3.slider("Risk level", 0.0, 1.0, round(risk, 2), 0.01, disabled=True, key="fc_risk_news")
        elif source == "Market (OVX)":
            risk = float(ctx.market_risk)
            c3.slider("Risk level", 0.0, 1.0, round(risk, 2), 0.01, disabled=True, key="fc_risk_mkt")
        else:
            risk = c3.slider("Risk level", 0.0, 1.0, 0.5, 0.05, key="fc_risk_custom", disabled=not risk_aware,
                             help="0 = calm markets, 1 = extreme stress")

    if risk_aware:
        q = ctx.hybrid.forecast_quantiles(ctx.prices, risk)
        path, lower, upper = q["median"], q["lower"], q["upper"]
        color, band_name, key = ui.TEAL, "Learned 80% range", "hybrid"
    else:
        path, lower, upper = ctx.std_path, ctx.std_lower, ctx.std_upper
        color, band_name, key = ui.ACCENT, "80% range", "lstm"

    bt = ctx.backtest
    acc1, acc7, acc30 = (bt.accuracy(key, k) for k in (1, 7, 30))
    chg = lambda v: (v / ctx.spot - 1) * 100  # noqa: E731
    ui.kpi_grid([
        ui.kpi("In 7 trading days", ui.usd(path[6]), "/bbl", chg(path[6]), sub=f"from {ui.usd(ctx.spot)} today"),
        ui.kpi("In 30 trading days", ui.usd(path[-1]), "/bbl", chg(path[-1]), sub=model, accent=color),
        ui.kpi("Likely range · day 30", f"{ui.usd(lower[-1], 0)} – {ui.usd(upper[-1], 0)}", "",
               sub=f"80% of outcomes · width {ui.usd(upper[-1] - lower[-1], 0)}"),
        ui.kpi("Model accuracy", f"{acc1:.1f}%", "", sub=f"1-day ahead · {acc30:.1f}% at 30 days", accent=ui.GREEN),
    ])

    subtitle = ("Blue: actual price · dotted: what the model predicted a day earlier, on data it never trained on · "
                "solid: the next 30 trading days" + (f" · risk input {risk:.2f}" if risk_aware else ""))
    badges = ui.accuracy_badges([(acc1, "1-day"), (acc7, "7-day"), (acc30, "30-day")])
    with ui.card(f"{model} forecast", subtitle, right=badges):
        days = range_picker("fc_range", default="3M", options=("1M", "3M", "6M", "1Y"))
        history = ctx.df["Price"].iloc[-days:]
        predicted = bt.prediction_series(key, 1)["predicted"]
        ui.chart(forecast_figure(history, ctx.forecast_dates, path, lower, upper, color=color,
                                 name=f"{model} · next 30 days", band_name=band_name, predicted=predicted,
                                 height=430))

    info = bt.test_info
    with ui.card("Predicted vs actual",
                 f"Every forecast below was made by a {model} trained only on data up to "
                 f"{info['train_end']:%b %Y}, then scored against what really happened"):
        prediction_check(bt, key, color, model, widget_key="fc_check")
        st.caption("Accuracy = 100% − mean absolute percentage error. Oil moves about 2% a day, so the error "
                   "grows with the horizon: a 30-day-ahead prediction is made a month before the price it is "
                   "compared with. The naive “no change” benchmark is shown for an honest comparison.")

    if risk_aware:
        with ui.card("How risk changes the forecast", "Day-30 median and 80% range at every risk level"):
            curve = risk_curve(ctx)
            fig = go.Figure()
            fig.add_trace(ui.band_trace(curve["levels"], curve["lower"], curve["upper"], rgba(ui.TEAL, 0.18),
                                        "80% range"))
            fig.add_trace(go.Scatter(x=curve["levels"], y=curve["median"], name="Median", mode="lines+markers",
                                     line=dict(color=ui.TEAL, width=2.4), marker=dict(size=6),
                                     hovertemplate="risk %{x:.1f}: $%{y:.2f}<extra></extra>"))
            fig.add_vline(x=risk, line=dict(color=ui.ACCENT, dash="dot", width=1.4))
            ui.style_fig(fig, height=280, yprefix="$", hovermode="closest")
            fig.update_xaxes(title=dict(text="Risk input (0 calm → 1 extreme)", font=dict(color=ui.SUBTLE, size=11)))
            ui.chart(fig)
            # "\$": Streamlit would otherwise render "$15 to $41" as LaTeX.
            st.caption(f"Higher stress widens the range from \\{ui.usd(curve['upper'][0] - curve['lower'][0], 0)} "
                       f"to \\{ui.usd(curve['upper'][-1] - curve['lower'][-1], 0)} - risk mostly predicts how far "
                       "prices may move, not which way.")

    with st.expander("Forecast table & CSV download"):
        table = pd.DataFrame({
            "Date": ctx.forecast_dates.strftime("%d %b %Y"),
            "Forecast ($)": np.round(path, 2),
            "Low ($)": np.round(lower, 2),
            "High ($)": np.round(upper, 2),
            "Forecast (₹/bbl)": np.round(path * ctx.inr_rate, 0),
        })
        st.dataframe(table, hide_index=True, use_container_width=True, height=280)
        st.download_button("Download CSV", table.to_csv(index=False).encode(), "wti_30day_forecast.csv",
                           "text/csv", icon=":material/download:")
