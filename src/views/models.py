"""Models & accuracy - every model, how it was validated, and how well it performs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from backtester import MODEL_LABELS
from core import get_context, get_crisis_tests, get_nlp_benchmark, risk_curve
from model_report import leaderboard, metrics_table, param_count, walkforward_details
from nlp_benchmark import LABELS
from views.common import prediction_check, rgba, today_marker

COLORS = {"lstm": ui.ACCENT, "hybrid": ui.TEAL, "naive": ui.SLATE, "xgb": ui.VIOLET, "nlp": ui.ORANGE}
SECTIONS = ["Summary", "Price-only LSTM", "Risk-aware LSTM", "XGBoost", "News NLP", "Backtests"]
HORIZON_CHOICES = {"1 day": 1, "5 days": 5, "10 days": 10, "30 days": 30}


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------
def _axis_title(fig, x=None, y=None):
    if x:
        fig.update_xaxes(title=dict(text=x, font=dict(size=11, color=ui.SUBTLE)))
    if y:
        fig.update_yaxes(title=dict(text=y, font=dict(size=11, color=ui.SUBTLE)))


def scatter_vs_actual(actual, predicted, color, name, unit="$", height=320):
    lo, hi = float(min(actual.min(), predicted.min())), float(max(actual.max(), predicted.max()))
    pad = (hi - lo) * 0.05
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo - pad, hi + pad], y=[lo - pad, hi + pad], mode="lines", name="Perfect forecast",
                             line=dict(color=ui.SUBTLE, dash="dot", width=1.2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=actual, y=predicted, mode="markers", name=name,
                             marker=dict(color=rgba(color, 0.55), size=5, line=dict(width=0)),
                             hovertemplate=f"actual {unit}%{{x:.2f}}<br>forecast {unit}%{{y:.2f}}<extra></extra>"))
    ui.style_fig(fig, height=height, hovermode="closest")
    _axis_title(fig, f"Actual ({unit})", f"Forecast ({unit})")
    return fig


def histogram(values, color, name, xsuffix="%", height=320, nbins=40):
    values = np.asarray(values)
    fig = go.Figure(go.Histogram(x=values, nbinsx=nbins, name=name, marker=dict(color=rgba(color, 0.75),
                                 line=dict(color=ui.BG, width=1)),
                                 hovertemplate="%{x}: %{y} forecasts<extra></extra>"))
    mean = float(values.mean())
    fig.add_vline(x=0, line=dict(color=ui.SUBTLE, width=1, dash="dot"))
    fig.add_vline(x=mean, line=dict(color=color, width=1.6))
    fig.add_annotation(x=mean, y=1, yref="paper", text=f"mean {mean:+.1f}{xsuffix}", showarrow=False,
                       yanchor="bottom", font=dict(color=color, size=11))
    ui.style_fig(fig, height=height, legend=False, hovermode="closest")
    fig.update_xaxes(ticksuffix=xsuffix)
    _axis_title(fig, None, "Forecasts")
    return fig


def confusion_figure(matrix, color, height=330):
    z = np.asarray(matrix)
    fig = go.Figure(go.Heatmap(
        z=z, x=LABELS, y=LABELS, colorscale=[[0, ui.SURFACE_2], [1, color]], showscale=False,
        text=z, texttemplate="<b>%{text}</b>", textfont=dict(size=16, color=ui.TEXT),
        hovertemplate="true %{y} → predicted %{x}: %{z}<extra></extra>", xgap=3, ygap=3,
    ))
    ui.style_fig(fig, height=height, legend=False, hovermode="closest", margin=dict(l=4, r=4, t=8, b=4))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=ui.MUTED, size=12))
    fig.update_xaxes(showgrid=False, side="bottom", tickfont=dict(color=ui.MUTED, size=12), type="category")
    _axis_title(fig, "Predicted", "Actual label")
    return fig


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def render():
    ctx = get_context()
    bt = ctx.backtest
    info = bt.test_info
    wf = walkforward_details(bt)
    lt = ctx.longterm
    with st.spinner("Scoring the NLP benchmark…"):
        nlp = get_nlp_benchmark(ctx.nlp, ctx.nlp.engine_name)

    ui.page_header(
        "Intelligence",
        "Models & accuracy",
        "Every score is measured on data the models never saw, against a simple benchmark.",
        pills=[ui.pill(f"{info['n_forecasts']:,} unseen price forecasts", "live"),
               ui.pill(f"{nlp['n']} labelled headlines", "accent")],
    )

    best = min(("lstm", "hybrid"), key=lambda k: wf[k]["mape_30"])
    ui.kpi_grid([
        ui.kpi("Forecast accuracy", f"{bt.accuracy('lstm', 1):.1f}%", "",
               sub=f"1-day ahead · {bt.accuracy('lstm', 30):.1f}% at 30 days", accent=ui.GREEN),
        ui.kpi("Best 30-day error", f"{wf[best]['mape_30']:.2f}%", " MAPE",
               sub=f"{MODEL_LABELS[best]} · naive {wf['naive']['mape_30']:.2f}%", accent=COLORS[best]),
        ui.kpi("30-day direction", f"{wf['lstm']['dir_30']:.0f}%", "", sub="price-only LSTM · chance 50%"),
        ui.kpi("80% range coverage", f"{wf['hybrid'].get('coverage', float('nan')):.0f}%", "",
               sub="risk-aware LSTM · target 80%", accent=ui.TEAL),
        ui.kpi("News direction accuracy", f"{nlp['engine']['accuracy']:.1f}%", "",
               sub=f"FinBERT alone {nlp['finbert']['accuracy']:.0f}%", accent=ui.ORANGE),
    ])

    # A section switch instead of st.tabs: only the selected section is rendered,
    # instead of building all ~30 charts on every interaction.
    section = st.segmented_control("Section", SECTIONS, default=SECTIONS[0], key="models_section",
                                   label_visibility="collapsed") or SECTIONS[0]
    if section == "Summary":
        overview_tab(ctx, wf, lt, nlp)
    elif section == "Price-only LSTM":
        lstm_tab(ctx, "lstm", wf)
    elif section == "Risk-aware LSTM":
        lstm_tab(ctx, "hybrid", wf)
    elif section == "XGBoost":
        xgb_tab(ctx, lt)
    elif section == "News NLP":
        nlp_tab(ctx, nlp)
    else:
        backtests_tab(ctx, wf)


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
def overview_tab(ctx, wf, lt, nlp):
    bt = ctx.backtest
    info = bt.test_info
    m = lt.training_metrics
    n_test = f"{info['n_forecasts']:,} unseen forecasts"
    finbert_params = param_count(ctx.nlp.nlp_pipeline.model) if ctx.nlp.available else None

    st.write("")
    ui.model_cards([
        {
            "role": "Short-term forecast", "name": "Price-only LSTM", "color": COLORS["lstm"],
            "desc": "Two-layer PyTorch LSTM that reads 30 trading days of relative prices and forecasts the "
                    "next 30 in one pass, blended with a pattern-matching model of similar past setups.",
            "rows": [("Inputs", "30-day price window"), ("Output", "30-day price path"),
                     ("Parameters", f"{param_count(ctx.std.model):,}"), ("Loss", "MSE · Adam · early stopping"),
                     ("Ensemble", f"+ {ctx.std.patterns.k} historical analogues"),
                     ("Validated on", n_test)],
            "metric": f"{bt.accuracy('lstm', 1):.1f}%",
            "metric_label": f"accuracy 1 day ahead · {bt.accuracy('lstm', 30):.1f}% at day 30",
        },
        {
            "role": "Short-term range", "name": "Risk-aware quantile LSTM", "color": COLORS["hybrid"],
            "desc": "Adds a market-stress channel (OVX percentile) and learns the 10th, 50th and 90th "
                    "percentile price paths with a quantile loss.",
            "rows": [("Inputs", "price window + risk index"), ("Output", "median + 80% range"),
                     ("Parameters", f"{param_count(ctx.hybrid.model):,}"), ("Loss", "pinball (quantile) · Adam"),
                     ("Ensemble", f"+ {ctx.hybrid.patterns.k} historical analogues"),
                     ("Validated on", n_test)],
            "metric": f"{wf['hybrid'].get('coverage', float('nan')):.1f}%",
            "metric_label": "of outcomes inside its 80% range",
        },
        {
            "role": "Long-term outlook", "name": "XGBoost multi-horizon", "color": COLORS["xgb"],
            "desc": "Ten gradient-boosted models, one per horizon from 1 to 36 months, on monthly momentum, "
                    "volatility and mean-reversion features.",
            "rows": [("Inputs", f"{m['n_features']} monthly features"), ("Output", "36-month path + fan"),
                     ("Training data", f"{m['n_samples']} months since {m['first_month']:%Y}"),
                     ("Shrinkage", f"avg {m['avg_weight'] * 100:.0f}% weight on model"),
                     ("Validated on", "5-fold time-series CV")],
            "metric": f"{m['skill_12m']:+.1f}%", "metric_label": "12-month skill vs naive",
        },
        {
            "role": "News intelligence", "name": "FinBERT + domain signals", "color": COLORS["nlp"],
            "desc": "FinBERT reads the financial tone of each headline; an energy-domain layer detects supply "
                    "risks and price direction.",
            "rows": [("Base model", "ProsusAI/finbert (BERT)"),
                     ("Parameters", f"{finbert_params / 1e6:.0f} M" if finbert_params else "offline"),
                     ("Output", "direction + 0–1 risk"), ("Risk detection AUC", f"{nlp['engine_risk']['auc']:.3f}"),
                     ("Validated on", f"{nlp['n']} labelled headlines")],
            "metric": f"{nlp['engine']['accuracy']:.1f}%", "metric_label": "direction accuracy",
        },
    ])

    st.write("")
    with ui.card("Leaderboard", "Each model against its benchmark - positive skill means it beats the benchmark"):
        st.dataframe(leaderboard(wf, lt, nlp, info["n_forecasts"]), hide_index=True, use_container_width=True)

    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("Short-term accuracy by horizon", "100 − MAPE on unseen data for each trading day ahead"):
            fig = go.Figure()
            h = np.arange(1, len(wf["lstm"]["mape_by_h"]) + 1)
            for key in ("lstm", "hybrid", "naive"):
                fig.add_trace(go.Scatter(
                    x=h, y=100 - np.asarray(wf[key]["mape_by_h"]), name=MODEL_LABELS[key], mode="lines",
                    line=dict(color=COLORS[key], width=2 if key == "naive" else 2.6,
                              dash="dash" if key == "naive" else "solid"),
                    hovertemplate="%{y:.2f}%<extra>" + MODEL_LABELS[key] + "</extra>",
                ))
            ui.style_fig(fig, height=320, ysuffix="%", hovermode="x unified")
            _axis_title(fig, "Trading days ahead")
            ui.chart(fig)
    with right:
        with ui.card("News engine vs FinBERT alone", f"{nlp['n']}-headline labelled benchmark - higher is better"):
            metrics = ["Direction accuracy", "Macro F1", "Risk AUC × 100"]
            fig = go.Figure()
            for name, key, color in (("FinBERT only", "finbert", ui.SLATE),
                                     ("FinBERT + domain signals", "engine", COLORS["nlp"])):
                vals = [nlp[key]["accuracy"], nlp[key]["macro_f1"], nlp[f"{key}_risk"]["auc"] * 100]
                fig.add_trace(go.Bar(x=metrics, y=vals, name=name, marker=dict(color=color),
                                     text=[f"{v:.0f}" for v in vals], textposition="outside",
                                     textfont=dict(color=ui.MUTED), cliponaxis=False,
                                     hovertemplate="%{x}: %{y:.1f}<extra>" + name + "</extra>"))
            fig.add_hline(y=100 / 3, line=dict(color=ui.SUBTLE, dash="dot", width=1))
            ui.style_fig(fig, height=320, hovermode="x unified")
            fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
            fig.update_yaxes(range=[0, 110])
            ui.chart(fig)

    a, b = st.columns([2.2, 1], vertical_alignment="center")
    with a:
        ui.callout(
            f"<b>How to read this.</b> The forecasts are about <b>{bt.accuracy('lstm', 1):.0f}% accurate a day "
            f"ahead</b> and <b>{bt.accuracy('lstm', 30):.0f}% a month ahead</b> on data they never saw. Oil is close "
            "to a random walk, so “price stays the same” is the honest bar for point accuracy; the extra value is in "
            "the <b>calibrated risk range</b> and the <b>news engine</b>, which more than doubles FinBERT's "
            "accuracy on oil headlines."
        )
    with b:
        table = metrics_table(wf, lt, nlp)
        st.download_button("Download all metrics (CSV)", table.to_csv(index=False).encode(), "model_metrics.csv",
                           "text/csv", icon=":material/download:", use_container_width=True)


# ---------------------------------------------------------------------------
# Backtests: hold-out timeline and crisis stress tests
# ---------------------------------------------------------------------------
def backtests_tab(ctx, wf):
    bt = ctx.backtest
    info = bt.test_info
    st.write("")
    with ui.card("Forecast vs actual on unseen data",
                 f"{info['test_start']:%b %Y} – {info['test_end']:%b %Y} · each point is a forecast made N days earlier"):
        choice = st.segmented_control("Horizon", list(HORIZON_CHOICES), default="30 days", key="bt_h",
                                      label_visibility="collapsed") or "30 days"
        k = HORIZON_CHOICES[choice]
        ui.html_block(ui.accuracy_badges([(bt.accuracy(key, k), f"{MODEL_LABELS[key]} · {k}-day")
                                          for key in ("lstm", "hybrid", "naive")], align="start"))
        actual = bt.prediction_series("naive", k)["actual"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=actual.index, y=actual.values, name="Actual WTI",
                                 line=dict(color=ui.BLUE, width=2), hovertemplate="$%{y:.2f}<extra>Actual</extra>"))
        for key in ("lstm", "hybrid"):
            pred = bt.prediction_series(key, k)["predicted"]
            fig.add_trace(go.Scatter(x=pred.index, y=pred.values, name=MODEL_LABELS[key],
                                     line=dict(color=COLORS[key], width=1.6),
                                     hovertemplate="$%{y:.2f}<extra>" + MODEL_LABELS[key] + "</extra>"))
        ui.style_fig(fig, height=340, yprefix="$")
        ui.chart(fig)

    with st.spinner("Training pre-crisis models (first run only, about a minute)…"):
        crisis = get_crisis_tests(ctx.key, ctx.prices, ctx.dates, ctx.risk)
    available = {k: r for k, r in crisis.items() if r.get("available")}
    if not available:
        st.info("Not enough price history to run the crisis stress tests.")
        return

    with ui.card("Crisis stress tests", "Fresh models trained only on data before each event, forecasting 30 days blind"):
        choice = st.segmented_control("Event", [r["event"]["short"] for r in available.values()],
                                      default=next(iter(available.values()))["event"]["short"], key="bt_event",
                                      label_visibility="collapsed")
        res = next((r for r in available.values() if r["event"]["short"] == choice), next(iter(available.values())))
        _render_crisis(res)

    with st.expander("Methodology"):
        st.markdown(
            "- **Hold-out split.** Models train on the first 80% of the daily history; the last 20% is never "
            "seen during training or early stopping.\n"
            "- **Walk-forward.** From every day in the hold-out period the models forecast 30 trading days ahead, "
            "compared with what actually happened.\n"
            "- **Benchmark.** The naive forecast assumes the price stays the same. Skill = 1 − MAPE(model) ÷ "
            "MAPE(naive).\n"
            "- **Intervals.** The price-only range comes from its hold-out errors; the risk-aware model learns its "
            "own 10th/50th/90th percentiles with a quantile loss.\n"
            "- **Crisis tests.** Separate models use only data available the day before each event."
        )


def _render_crisis(res):
    st.caption(res["event"]["description"])
    rows, actual_move = res["results"], res["actual_move"]
    tiles = [ui.kpi("Actual 30-day move", ui.pct(actual_move), "", sub=f"from {ui.usd(res['origin_price'])}",
                    accent=ui.BLUE)]
    for key in ("lstm", "hybrid", "naive"):
        m = rows[key]["metrics"]
        if key == "naive":
            tag = None
        elif abs(m["predicted_move"]) < 1.0:  # under 1% is not a directional call
            tag = ("No clear call", ui.SLATE)
        elif np.sign(m["predicted_move"]) == np.sign(actual_move):
            tag = ("Direction ✓", ui.GREEN)
        else:
            tag = ("Direction ✗", ui.RED)
        tiles.append(ui.kpi(MODEL_LABELS[key], f"{m['mape']:.1f}%", " MAPE", tag=tag,
                            sub=f"called {ui.pct(m['predicted_move'])}" if key != "naive" else "flat forecast",
                            accent=COLORS[key]))
    ui.kpi_grid(tiles)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res["context_dates"], y=res["context_prices"], name="Before the event",
                             line=dict(color=ui.SUBTLE, width=1.8), hovertemplate="$%{y:.2f}<extra>History</extra>"))
    x = [res["context_dates"][-1]] + list(res["forecast_dates"])
    anchor = res["origin_price"]
    fig.add_trace(go.Scatter(x=x, y=[anchor] + list(res["actual"]), name="What happened",
                             line=dict(color=ui.BLUE, width=2.6), hovertemplate="$%{y:.2f}<extra>Actual</extra>"))
    for key in ("lstm", "hybrid", "naive"):
        fig.add_trace(go.Scatter(x=x, y=[anchor] + list(rows[key]["path"]), name=MODEL_LABELS[key],
                                 line=dict(color=COLORS[key], width=2, dash="dash" if key == "naive" else "solid"),
                                 hovertemplate="$%{y:.2f}<extra>" + MODEL_LABELS[key] + "</extra>"))
    today_marker(fig, res["origin_date"], "Forecast made")
    ui.style_fig(fig, height=340, yprefix="$")
    ui.chart(fig)


# ---------------------------------------------------------------------------
# LSTM deep-dive (shared by both LSTMs)
# ---------------------------------------------------------------------------
def lstm_tab(ctx, key, wf):
    eng = ctx.std if key == "lstm" else ctx.hybrid
    d, naive = wf[key], wf["naive"]
    color = COLORS[key]
    name = MODEL_LABELS[key]
    tinfo = eng.train_info

    bt = ctx.backtest
    st.write("")
    ui.kpi_grid([
        ui.kpi("Accuracy · day 1", f"{bt.accuracy(key, 1):.2f}%", "", sub=f"naive {bt.accuracy('naive', 1):.2f}%",
               accent=ui.GREEN),
        ui.kpi("Accuracy · day 30", f"{bt.accuracy(key, 30):.2f}%", "",
               sub=f"MAPE {d['mape_30']:.2f}% · naive {naive['mape_30']:.2f}%", accent=color),
        ui.kpi("RMSE · day 30", ui.usd(d["rmse_30"]), "", sub=f"naive {ui.usd(naive['rmse_30'])}"),
        ui.kpi("R² · day 30", f"{d['r2_30']:.3f}", "", sub=f"naive {naive['r2_30']:.3f}"),
        ui.kpi("Direction · day 30", f"{d['dir_30']:.1f}%", "", sub="chance = 50%"),
        ui.kpi("Skill vs naive", f"{d['skill_30']:+.1f}%", "", sub="1 − MAPE ÷ naive MAPE"),
    ])

    with ui.card("Predicted vs actual on unseen data",
                 f"Trained on {bt.test_info['train_start']:%Y} – {bt.test_info['train_end']:%b %Y}, then "
                 f"forecasting every day since"):
        prediction_check(bt, key, color, name, widget_key=f"models_{key}")

    left, right = st.columns([1, 1.6], gap="medium")
    with left:
        with ui.card("Architecture & training"):
            lstm = eng.model.lstm
            ui.stat_list([
                ("Network", f"LSTM {lstm.num_layers} layers × {lstm.hidden_size} units"),
                ("Inputs per day", "relative price" + (" + OVX risk" if eng.uses_risk else "")),
                ("Window → horizon", f"{eng.seq_length} → {eng.output_days} trading days"),
                ("Trainable parameters", f"{param_count(eng.model):,}"),
                ("Pattern ensemble", f"{eng.patterns.k} nearest analogues · {eng.pattern_weight:.0%} weight"),
                ("Loss", "Pinball at 10/50/90%" if eng.quantiles else "Mean squared error"),
                ("Optimiser", "Adam, lr 0.001, grad clip 1.0"),
                ("Samples", f"{tinfo['n_train']:,} train · {tinfo['n_val']:,} validation"),
                ("Epochs (early stopping)", f"{tinfo['epochs_run']} · best val loss {tinfo['best_val_loss']:.4f}"),
                ("Training data", f"{ctx.dates[0]:%b %Y} – {ctx.dates[-1]:%b %Y}"),
            ])
    with right:
        with ui.card("Training curve", "Loss per epoch; the weights from the best validation epoch are kept"):
            hist = eng.history
            epochs = np.arange(1, len(hist["val"]) + 1)
            best = int(np.argmin(hist["val"])) + 1
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=epochs, y=hist["train"], name="Training loss", mode="lines+markers",
                                     line=dict(color=ui.BLUE, width=2.2), marker=dict(size=5)))
            fig.add_trace(go.Scatter(x=epochs, y=hist["val"], name="Validation loss", mode="lines+markers",
                                     line=dict(color=color, width=2.2), marker=dict(size=5)))
            fig.add_vline(x=best, line=dict(color=ui.GREEN, dash="dot", width=1.3))
            fig.add_annotation(x=best, y=1, yref="paper", text=f"best epoch {best}", showarrow=False,
                               yanchor="top", xanchor="left", xshift=4, font=dict(color=ui.GREEN, size=11))
            ui.style_fig(fig, height=300)
            _axis_title(fig, "Epoch", "Loss")
            ui.chart(fig)
            stopped = len(hist["val"])
            st.caption(
                f"Validation loss bottoms out at epoch {best}; training ran to epoch {stopped} before early "
                "stopping. Training loss keeps falling, but on a near-random-walk series further epochs mostly fit "
                f"noise, so the epoch-{best} weights generalise best."
                if best < stopped else
                f"Validation loss was still improving at epoch {best}, so those final weights are kept."
            )

    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("Error by horizon", "MAPE on unseen data for each day ahead"):
            h = np.arange(1, len(d["mape_by_h"]) + 1)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=h, y=naive["mape_by_h"], name=MODEL_LABELS["naive"],
                                     line=dict(color=ui.SLATE, dash="dash", width=2)))
            fig.add_trace(go.Scatter(x=h, y=d["mape_by_h"], name=name, line=dict(color=color, width=2.6)))
            ui.style_fig(fig, height=310, ysuffix="%")
            _axis_title(fig, "Trading days ahead")
            ui.chart(fig)
    with right:
        with ui.card("Direction accuracy by horizon", "Share of forecasts that called the up/down move correctly"):
            h = np.arange(1, len(d["dir_by_h"]) + 1)
            fig = go.Figure(go.Bar(x=h, y=d["dir_by_h"], marker=dict(color=rgba(color, 0.8)), name=name,
                                   hovertemplate="day %{x}: %{y:.1f}%<extra></extra>"))
            fig.add_hline(y=50, line=dict(color=ui.SUBTLE, dash="dot", width=1.2))
            ui.style_fig(fig, height=310, legend=False, ysuffix="%", hovermode="closest")
            fig.update_yaxes(range=[30, 70])
            _axis_title(fig, "Trading days ahead")
            ui.chart(fig)

    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("Forecast vs actual · day 30", "Each dot is one unseen 30-day forecast; the dotted line is perfect"):
            ui.chart(scatter_vs_actual(d["actual_30"], d["pred_30"], color, name))
    with right:
        with ui.card("Error distribution · day 30", "Forecast minus actual, in % of the actual price"):
            ui.chart(histogram(d["err_pct_30"], color, name))

    with ui.card("Error over time", "Absolute day-30 error by forecast date, 20-day rolling average"):
        fig = go.Figure()
        # Naive drawn last (dashed) so it stays visible where the two lines overlap.
        for k, c, dash in ((key, color, "solid"), ("naive", ui.SLATE, "dash")):
            series = wf[k]["abs_err_series"].rolling(20, min_periods=5).mean()
            fig.add_trace(go.Scatter(x=series.index, y=series.values, name=MODEL_LABELS[k],
                                     line=dict(color=c, width=2.2, dash=dash),
                                     hovertemplate="%{y:.2f}%<extra>" + MODEL_LABELS[k] + "</extra>"))
        ui.style_fig(fig, height=300, ysuffix="%")
        ui.chart(fig)

    if key == "hybrid" and "coverage_by_h" in d:
        left, right = st.columns(2, gap="medium")
        with left:
            with ui.card("Interval calibration", f"Coverage of the learned 80% range · overall {d['coverage']:.1f}%"):
                cov = d["coverage_by_h"]
                fig = go.Figure()
                fig.add_hrect(y0=75, y1=85, fillcolor=rgba(ui.GREEN, 0.08), line_width=0)
                fig.add_hline(y=80, line=dict(color=ui.GREEN, dash="dot", width=1.2))
                fig.add_trace(go.Scatter(x=np.arange(1, len(cov) + 1), y=cov, mode="lines+markers",
                                         line=dict(color=color, width=2.2), marker=dict(size=5), name="Coverage",
                                         hovertemplate="day %{x}: %{y:.1f}%<extra></extra>"))
                ui.style_fig(fig, height=300, legend=False, ysuffix="%", hovermode="closest")
                fig.update_yaxes(range=[50, 100])
                _axis_title(fig, "Trading days ahead")
                ui.chart(fig)
        with right:
            with ui.card("Learned range vs risk input", "Width of the day-30 80% range as market stress rises"):
                curve = risk_curve(ctx)
                widths = curve["upper"] - curve["lower"]
                fig = go.Figure(go.Bar(x=curve["levels"], y=widths, marker=dict(color=rgba(color, 0.8)),
                                       hovertemplate="risk %{x:.1f}: $%{y:.2f} wide<extra></extra>"))
                ui.style_fig(fig, height=300, legend=False, yprefix="$", hovermode="closest")
                _axis_title(fig, "Risk input (0 calm → 1 extreme)")
                ui.chart(fig)


# ---------------------------------------------------------------------------
# XGBoost deep-dive
# ---------------------------------------------------------------------------
def xgb_tab(ctx, lt):
    m = lt.training_metrics
    per_h = m["per_horizon"]
    hs = list(per_h)
    params = lt.models[hs[0]].get_params()
    color = COLORS["xgb"]
    oos = getattr(lt, "oos", {})

    st.write("")
    ui.kpi_grid([
        ui.kpi("Horizon models", str(m["n_models"]), "", sub="1 to 36 months ahead", accent=color),
        ui.kpi("Monthly samples", str(m["n_samples"]), "", sub=f"since {m['first_month']:%b %Y}"),
        ui.kpi("12-month RMSE", f"{m['cv_rmse_12m']:.3f}", "", sub=f"naive {m['cv_rmse_naive_12m']:.3f} (log-return)"),
        ui.kpi("12-month skill", f"{m['skill_12m']:+.1f}%", "", sub="vs naive forecast"),
        ui.kpi("1-month price error", f"{per_h[hs[0]].get('mape_price', float('nan')):.1f}%", "",
               sub="MAPE, cross-validated"),
        ui.kpi("Avg model weight", f"{m['avg_weight'] * 100:.0f}%", "", sub="rest on naive forecast"),
    ])

    left, right = st.columns([1, 1.6], gap="medium")
    with left:
        with ui.card("Configuration"):
            ui.stat_list([
                ("Algorithm", f"{lt.backend} regressor"),
                ("Strategy", "direct multi-horizon + shrinkage"),
                ("Horizons", ", ".join(f"{h}" for h in hs) + " months"),
                ("Trees per model", str(params.get("n_estimators"))),
                ("Max depth · learning rate", f"{params.get('max_depth')} · {params.get('learning_rate')}"),
                ("Row / column subsample", f"{params.get('subsample')} / {params.get('colsample_bytree')}"),
                ("Features", f"{m['n_features']} (momentum, volatility, mean reversion, seasonality)"),
                ("Validation", "5-fold expanding window, h-month gap"),
            ])
    with right:
        with ui.card("Error by horizon", "Cross-validated RMSE of log-returns - lower is better"):
            x = [f"{h}m" for h in hs]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=[per_h[h]["rmse_naive"] for h in hs], name="Naive (no change)",
                                     line=dict(color=ui.SLATE, dash="dash", width=2)))
            if "rmse_raw" in per_h[hs[0]]:
                fig.add_trace(go.Scatter(x=x, y=[per_h[h]["rmse_raw"] for h in hs], name="Raw XGBoost",
                                         line=dict(color=ui.RED, width=1.8, dash="dot")))
            fig.add_trace(go.Scatter(x=x, y=[per_h[h]["rmse"] for h in hs], name="Skill-weighted outlook",
                                     line=dict(color=color, width=2.6), mode="lines+markers"))
            ui.style_fig(fig, height=330)
            _axis_title(fig, "Horizon")
            ui.chart(fig)

    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("Forecast vs actual · 12 months", "Out-of-sample % change, raw model before shrinkage"):
            if 12 in oos and len(oos[12]["true"]):
                actual = np.expm1(oos[12]["true"]) * 100
                pred = np.expm1(oos[12]["raw"]) * 100
                fig = scatter_vs_actual(actual, pred, color, "XGBoost", unit="%")
                fig.update_traces(hovertemplate="actual %{x:.1f}%<br>forecast %{y:.1f}%<extra></extra>",
                                  selector=dict(mode="markers"))
                _axis_title(fig, "Actual 12-month change (%)", "Forecast (%)")
                ui.chart(fig)
            else:
                st.caption("Out-of-sample predictions are not available for this model build.")
    with right:
        with ui.card("Direction accuracy by horizon", "Raw model: did it call the up/down move correctly?"):
            if oos:
                acc = [float(np.mean(np.sign(oos[h]["raw"]) == np.sign(oos[h]["true"])) * 100)
                       if len(oos[h]["true"]) else np.nan for h in hs]
                fig = go.Figure(go.Bar(x=[f"{h}m" for h in hs], y=acc, marker=dict(color=rgba(color, 0.8)),
                                       hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
                fig.add_hline(y=50, line=dict(color=ui.SUBTLE, dash="dot", width=1.2))
                ui.style_fig(fig, height=330, legend=False, ysuffix="%", hovermode="closest")
                fig.update_yaxes(range=[0, 100])
                _axis_title(fig, "Horizon")
                ui.chart(fig)

    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("Feature importance", "Gain, averaged across the horizon models"):
            imp = pd.DataFrame(lt.get_feature_importance(), columns=["Feature", "Importance"])
            fig = go.Figure(go.Bar(
                x=imp["Importance"], y=imp["Feature"], orientation="h",
                marker=dict(color=imp["Importance"], colorscale=[[0, "#2B3850"], [1, color]]),
                hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            ui.style_fig(fig, height=360, legend=False, hovermode="closest")
            fig.update_yaxes(autorange="reversed", tickfont=dict(color=ui.MUTED))
            ui.chart(fig)
    with right:
        with ui.card("Skill & model weight by horizon", "Where the model is trusted over the naive forecast"):
            x = [f"{h}m" for h in hs]
            fig = go.Figure()
            fig.add_trace(go.Bar(x=x, y=[per_h[h]["weight"] * 100 for h in hs], name="Weight on model",
                                 marker=dict(color=rgba(color, 0.55))))
            fig.add_trace(go.Scatter(x=x, y=[per_h[h]["skill"] for h in hs], name="Skill vs naive",
                                     mode="lines+markers", yaxis="y2", line=dict(color=ui.ACCENT, width=2.2)))
            ui.style_fig(fig, height=360, ysuffix="%")
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", ticksuffix="%", showgrid=False,
                                          zeroline=False, tickfont=dict(color=ui.SUBTLE)))
            ui.chart(fig)


# ---------------------------------------------------------------------------
# NLP deep-dive
# ---------------------------------------------------------------------------
def nlp_tab(ctx, nlp):
    eng, fb = nlp["engine"], nlp["finbert"]
    color = COLORS["nlp"]

    st.write("")
    ui.kpi_grid([
        ui.kpi("Direction accuracy", f"{eng['accuracy']:.1f}%", "", eng["accuracy"] - fb["accuracy"],
               delta_text=f"{eng['accuracy'] - fb['accuracy']:+.1f} pts", sub="vs FinBERT only", accent=color),
        ui.kpi("Macro F1", f"{eng['macro_f1']:.1f}%", "", sub=f"FinBERT only {fb['macro_f1']:.1f}%"),
        ui.kpi("FinBERT-only accuracy", f"{fb['accuracy']:.1f}%", "", sub="chance = 33.3%", accent=ui.SLATE),
        ui.kpi("Risk detection AUC", f"{nlp['engine_risk']['auc']:.3f}", "",
               sub=f"FinBERT only {nlp['finbert_risk']['auc']:.3f}"),
        ui.kpi("Speed", f"{nlp.get('ms_per_headline', 0):.0f}", " ms", sub="per headline on CPU"),
        ui.kpi("Benchmark", str(nlp["n"]), " headlines", sub=f"{nlp['n_risk_positive']} risk events"),
    ])

    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("Confusion matrix · FinBERT + domain signals", f"{eng['accuracy']:.1f}% correct"):
            ui.chart(confusion_figure(eng["confusion"], color))
    with right:
        with ui.card("Confusion matrix · FinBERT only", f"{fb['accuracy']:.1f}% correct - negative tone ≠ bullish"):
            ui.chart(confusion_figure(fb["confusion"], ui.SLATE))

    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("Per-class F1 score", "Balance of precision and recall for each direction"):
            fig = go.Figure()
            for name, res, c in (("FinBERT only", fb, ui.SLATE), ("FinBERT + domain signals", eng, color)):
                vals = [res["per_class"][label]["f1"] for label in LABELS]
                fig.add_trace(go.Bar(x=LABELS, y=vals, name=name, marker=dict(color=c),
                                     text=[f"{v:.0f}" for v in vals], textposition="outside",
                                     textfont=dict(color=ui.MUTED), cliponaxis=False))
            ui.style_fig(fig, height=320, ysuffix="%", hovermode="x unified")
            fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
            fig.update_yaxes(range=[0, 110])
            ui.chart(fig)
    with right:
        with ui.card("Risk detection · ROC curve", "How well the risk score separates supply-risk headlines"):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Chance", line=dict(color=ui.SUBTLE, dash="dot")))
            for name, key, c in (("FinBERT only", "finbert_risk", ui.SLATE),
                                 ("FinBERT + domain signals", "engine_risk", color)):
                r = nlp[key]
                fig.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], name=f"{name} (AUC {r['auc']:.2f})",
                                         mode="lines", line=dict(color=c, width=2.4, shape="hv")))
            ui.style_fig(fig, height=320, hovermode="closest", margin=dict(l=4, r=8, t=12, b=4))
            fig.update_layout(legend=dict(orientation="v", x=0.98, y=0.04, xanchor="right", yanchor="bottom",
                                          bgcolor=rgba(ui.SURFACE, 0.9), bordercolor=ui.BORDER, borderwidth=1))
            _axis_title(fig, "False positive rate", "True positive rate")
            ui.chart(fig)

    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("Precision & recall", "FinBERT + domain signals, per direction"):
            rows = [{"Direction": label, "Precision (%)": eng["per_class"][label]["precision"],
                     "Recall (%)": eng["per_class"][label]["recall"], "F1 (%)": eng["per_class"][label]["f1"],
                     "Headlines": eng["per_class"][label]["support"]} for label in LABELS]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                         column_config={c: st.column_config.NumberColumn(format="%.1f")
                                        for c in ("Precision (%)", "Recall (%)", "F1 (%)")})
    with right:
        with ui.card("Live feed · risk score distribution", f"{ctx.news['total_analyzed']} headlines scored today"):
            scores = [h["risk_score"] for h in ctx.news["headlines"]]
            fig = go.Figure(go.Histogram(x=scores, xbins=dict(start=0, end=1, size=0.1),
                                         marker=dict(color=rgba(color, 0.8), line=dict(color=ui.BG, width=1)),
                                         hovertemplate="risk %{x}: %{y} headlines<extra></extra>"))
            ui.style_fig(fig, height=240, legend=False, hovermode="closest")
            fig.update_xaxes(range=[0, 1])
            ui.chart(fig)

    with st.expander(f"All {nlp['n']} benchmark headlines and predictions"):
        st.dataframe(pd.DataFrame(nlp["rows"]), hide_index=True, use_container_width=True,
                     column_config={"Engine correct": st.column_config.CheckboxColumn(),
                                    "Risk score": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Headlines were written to resemble real wire copy and labelled by hand before evaluation. "
                   "The domain rules were not adjusted to fit this set, so misses are shown as they are.")
