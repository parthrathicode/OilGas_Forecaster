"""Long-term (36-month) structural outlook page."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import nav
import ui
from core import get_context
from views.common import data_pills, prediction_figure, rgba, today_marker

TONE_COLOR = {"up": ui.GREEN, "down": ui.RED, "neutral": ui.YELLOW}
BACKTEST_HORIZONS = {"1 month ahead": 1, "3 months ahead": 3, "6 months ahead": 6, "12 months ahead": 12}


def render():
    ctx = get_context()
    fc, trend = ctx.lt_forecast, ctx.lt_trend

    ui.page_header("Forecasting", "3-year price outlook",
                   "XGBoost models trained on monthly data since 2000. The fan shows the range of plausible paths.",
                   pills=data_pills(ctx))

    lt = ctx.longterm
    acc = {h: lt.accuracy(lt.backtest_series(h)) for h in BACKTEST_HORIZONS.values()}
    chg = lambda v: (v / ctx.spot - 1) * 100  # noqa: E731
    ui.kpi_grid([
        ui.kpi("In 12 months", ui.usd(trend["price_12m"]), "/bbl", chg(trend["price_12m"]), sub="vs today"),
        ui.kpi("In 36 months", ui.usd(trend["end_price"]), "/bbl", trend["total_change_pct"], sub="vs today",
               accent=ui.VIOLET),
        ui.kpi("3-year trend", trend["trend"], "", tag=(f"{trend['total_change_pct']:+.1f}%",
                                                        TONE_COLOR[trend["tone"]]),
               sub=f"80% range at 36m {ui.usd(fc['Lower'].iloc[-1], 0)}–{ui.usd(fc['Upper'].iloc[-1], 0)}"),
        ui.kpi("Model accuracy", f"{acc[1]:.1f}%", "", sub=f"1 month ahead · {acc[12]:.1f}% at 12 months",
               accent=ui.GREEN),
    ])

    badges = ui.accuracy_badges([(acc[1], "1-month"), (acc[12], "12-month")])
    with ui.card("WTI monthly price and 36-month fan chart", "Inner band 50%, outer band 80% of outcomes",
                 right=badges):
        monthly = ctx.longterm.monthly.loc["2016":]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly.index, y=monthly.values, name="Monthly average", mode="lines",
                                 line=dict(color=ui.BLUE, width=2), hovertemplate="$%{y:.2f}<extra>History</extra>"))
        x = [ctx.last_date] + list(fc.index)
        anchor = ctx.spot
        fig.add_trace(ui.band_trace(x, [anchor] + list(fc["Lower"]), [anchor] + list(fc["Upper"]),
                                    rgba(ui.VIOLET, 0.12), "80% range"))
        fig.add_trace(ui.band_trace(x, [anchor] + list(fc["Lower50"]), [anchor] + list(fc["Upper50"]),
                                    rgba(ui.VIOLET, 0.22), "50% range"))
        fig.add_trace(go.Scatter(x=x, y=[anchor] + list(fc["Price"]), name="Central outlook",
                                 mode="lines+markers", marker=dict(size=3),
                                 line=dict(color=ui.VIOLET, width=2.6),
                                 hovertemplate="$%{y:.2f}<extra>Outlook</extra>"))
        today_marker(fig, ctx.last_date, "Today")
        ui.style_fig(fig, height=440, yprefix="$")
        ui.chart(fig)
        st.caption("Oil is close to a random walk over long horizons, so the outlook stays near today's price "
                   "unless the models have proven skill - plan for the range, not a single number.")

    with ui.card("Predicted vs actual",
                 "Monthly forecasts made in time-series cross-validation: each one by a model trained only on "
                 "earlier years"):
        choice = st.segmented_control("Horizon", list(BACKTEST_HORIZONS), default="1 month ahead",
                                      key="lt_check_h", label_visibility="collapsed") or "1 month ahead"
        h = BACKTEST_HORIZONS[choice]
        series = lt.backtest_series(h)
        if series.empty:
            st.caption("Out-of-sample predictions are not available for this model build.")
        else:
            err = series["predicted"] - series["actual"]
            naive = series.assign(predicted=series["origin"])
            ui.kpi_grid([
                ui.kpi("Accuracy", f"{acc[h]:.1f}%", "", sub=f"100 − MAPE · {h}-month ahead", accent=ui.GREEN),
                ui.kpi("Average error", ui.usd(float(err.abs().mean())), "/bbl", sub="mean absolute error"),
                ui.kpi("Unseen months tested", f"{len(series)}", "",
                       sub=f"{series.index[0]:%Y} – {series.index[-1]:%Y}"),
                ui.kpi("Naive benchmark", f"{lt.accuracy(naive):.1f}%", "", sub="“no change” forecast",
                       accent=ui.SLATE),
            ])
            ui.chart(prediction_figure(series, ui.VIOLET, "XGBoost", h, unit="month"))
            st.caption("The outlook leans on the naive forecast wherever the trees showed no skill, so its "
                       "predictions track the market with a lag - an honest picture of long-range oil forecasting.")

    st.page_link(nav.get("models"), label="Model diagnostics: skill by horizon, feature importance",
                 icon=":material/analytics:")
