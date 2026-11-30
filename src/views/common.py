"""Chart builders and widgets reused across pages."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import ui

RANGES = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252, "3Y": 756, "5Y": 1260, "Max": None, "All": None}
HORIZON_VIEWS = {"1 day ahead": 1, "7 days ahead": 7, "30 days ahead": 30}


def range_picker(key, default="6M", options=("3M", "6M", "1Y", "3Y", "5Y")):
    choice = st.segmented_control("History", list(options), default=default, key=key,
                                  label_visibility="collapsed")
    return RANGES[choice or default]


def today_marker(fig, x, label="Today"):
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper",
                  line=dict(color="rgba(231,236,243,0.28)", width=1, dash="dot"))
    fig.add_annotation(x=x, y=0, yref="paper", text=label, showarrow=False, yanchor="bottom",
                       xanchor="left", xshift=5, yshift=4, font=dict(color=ui.MUTED, size=11))


def _rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


rgba = _rgba


def data_pills(ctx):
    pills = []
    if ctx.all_live:
        pills.append(ui.pill(f"Live · Yahoo Finance · {ctx.last_date:%d %b %Y}", "live"))
    else:
        pills.append(ui.pill("Some series offline - showing estimates", "warn"))
    return pills


def _padded_range(values, anchor):
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    lo, hi = float(values.min()), float(values.max())
    pad = max((hi - lo) * 0.08, anchor * 0.004)
    return [lo - pad, hi + pad]


# ---------------------------------------------------------------------------
# Forecast chart: actual history, out-of-sample predictions, forecast + range
# ---------------------------------------------------------------------------
def forecast_figure(history: pd.Series, dates, path, lower=None, upper=None, color=ui.ACCENT,
                    name="Forecast", band_name="80% range", predicted: pd.Series | None = None,
                    predicted_name="Predicted (unseen data)", height=420):
    """
    One panel that tells the whole story: the actual price, what the model
    predicted for each of those days on data it never trained on (predicted vs
    actual), then the forecast for the next trading days with its range.
    """
    fig = go.Figure()
    x = [history.index[-1]] + list(dates)
    anchor = float(history.iloc[-1])

    fig.add_trace(go.Scatter(
        x=history.index, y=history.values, name="Actual WTI", mode="lines",
        line=dict(color=ui.BLUE, width=2.2), fill="tozeroy", fillcolor="rgba(79,142,247,0.06)",
        hovertemplate="$%{y:.2f}<extra>Actual</extra>",
    ))
    shown_pred = []
    if predicted is not None:
        pred = predicted.loc[(predicted.index >= history.index[0]) & (predicted.index <= history.index[-1])]
        if len(pred):
            shown_pred = list(pred.values)
            fig.add_trace(go.Scatter(
                x=pred.index, y=pred.values, name=predicted_name, mode="lines",
                line=dict(color=color, width=1.7, dash="dot"),
                hovertemplate="$%{y:.2f}<extra>Predicted</extra>",
            ))
    if lower is not None and upper is not None:
        fig.add_trace(ui.band_trace(x, [anchor] + list(lower), [anchor] + list(upper), _rgba(color, 0.16),
                                    band_name))
    fig.add_trace(go.Scatter(
        x=x, y=[anchor] + list(path), name=name, mode="lines",
        line=dict(color=color, width=2.8, shape="spline", smoothing=0.5),
        hovertemplate="$%{y:.2f}<extra>Forecast</extra>",
    ))

    today_marker(fig, history.index[-1])
    values = list(history.values) + shown_pred + list(path)
    if lower is not None and upper is not None:
        values += list(lower) + list(upper)
    ui.style_fig(fig, height=height, yprefix="$")
    fig.update_yaxes(range=_padded_range(values, anchor))
    return fig


# ---------------------------------------------------------------------------
# Predicted vs actual on the hold-out period
# ---------------------------------------------------------------------------
def prediction_figure(series: pd.DataFrame, color, name, k, unit="day", height=400):
    """Actual vs out-of-sample predicted prices, with the error of each prediction underneath."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(
        x=series.index, y=series["actual"], name="Actual WTI", mode="lines",
        line=dict(color=ui.BLUE, width=2.2), hovertemplate="$%{y:.2f}<extra>Actual</extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=series.index, y=series["predicted"], name=f"{name} · predicted {k} {unit}{'s' if k > 1 else ''} earlier",
        mode="lines", line=dict(color=color, width=2), hovertemplate="$%{y:.2f}<extra>Predicted</extra>",
    ), row=1, col=1)

    err = (series["predicted"] - series["actual"]) / series["actual"] * 100
    fig.add_trace(go.Bar(
        x=series.index, y=err, name="Error", showlegend=False,
        marker=dict(color=np.where(err.abs() <= err.abs().median(), _rgba(ui.GREEN, 0.65), _rgba(ui.RED, 0.55)),
                    line=dict(width=0)),
        hovertemplate="%{y:+.2f}%<extra>Error</extra>",
    ), row=2, col=1)

    ui.style_fig(fig, height=height, yprefix="$")
    fig.update_xaxes(gridcolor=ui.GRID, zeroline=False, showline=False, tickfont=dict(color=ui.SUBTLE))
    fig.update_yaxes(gridcolor=ui.GRID, zeroline=False, showline=False, tickfont=dict(color=ui.SUBTLE),
                     automargin=True)
    fig.update_yaxes(tickprefix="$", row=1, col=1)
    fig.update_yaxes(tickprefix="", ticksuffix="%", zeroline=True, zerolinecolor=ui.BORDER_STRONG, nticks=4,
                     title=dict(text="Error", font=dict(size=11, color=ui.SUBTLE)), row=2, col=1)
    fig.update_layout(bargap=0.15)
    return fig


def prediction_check(bt, key, color, name, widget_key, default="1 day ahead"):
    """
    Interactive predicted-vs-actual panel: horizon and window pickers, accuracy
    tiles (with the naive benchmark alongside) and the comparison chart.
    """
    c1, c2 = st.columns([1.5, 1], gap="medium")
    choice = c1.segmented_control("Forecast horizon", list(HORIZON_VIEWS), default=default,
                                  key=f"{widget_key}_h", label_visibility="collapsed") or default
    span = c2.segmented_control("Window", ["3M", "6M", "1Y", "All"], default="6M", key=f"{widget_key}_w",
                                label_visibility="collapsed") or "6M"
    k = HORIZON_VIEWS[choice]
    series = bt.prediction_series(key, k)
    err = series["predicted"] - series["actual"]
    within = float((err.abs() / series["actual"] <= 0.05).mean() * 100)

    ui.kpi_grid([
        ui.kpi("Accuracy", f"{bt.accuracy(key, k):.1f}%", "", sub=f"100 − MAPE · {k}-day ahead", accent=ui.GREEN),
        ui.kpi("Average error", ui.usd(float(err.abs().mean())), "/bbl", sub="mean absolute error"),
        ui.kpi("Within ±5% of actual", f"{within:.0f}%", "", sub="share of predictions"),
        ui.kpi("Unseen days tested", f"{len(series):,}", "",
               sub=f"naive benchmark {bt.accuracy('naive', k):.1f}%", accent=ui.SLATE),
    ])
    days = RANGES[span]
    ui.chart(prediction_figure(series.tail(days) if days else series, color, name, k))
    return k
