"""News intelligence & geopolitical risk page."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import core
import ui
from config import MAX_HEADLINE_CHARS
from core import get_context
from news_feed import RISK_BANDS
from views.common import rgba

FILTERS = ["All", "Bullish", "Bearish", "High risk"]
EXAMPLES = {
    "Tanker attack": "Tanker attacked near the Strait of Hormuz as Iran tensions escalate",
    "OPEC+ cut": "OPEC+ agrees surprise output cut of 1 million barrels per day",
    "Demand slump": "Crude slides as China's factory activity contracts and US stockpiles rise",
    "Ceasefire": "Oil eases as ceasefire talks make progress in the Middle East",
}


def gauge_figure(value, color):
    bands = sorted(RISK_BANDS, key=lambda b: b[0])
    steps = []
    for i, (threshold, _, band_color, _) in enumerate(bands):
        upper = bands[i + 1][0] if i + 1 < len(bands) else 1.0
        steps.append({"range": [threshold * 100, upper * 100], "color": rgba(band_color, 0.15)})
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        number={"font": {"color": ui.TEXT, "size": 42, "family": "Inter"}, "valueformat": ".0f"},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": ui.SUBTLE, "tickfont": {"color": ui.SUBTLE, "size": 10}},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": steps,
        },
    ))
    ui.style_fig(fig, height=220, legend=False, margin=dict(l=24, r=24, t=14, b=0))
    return fig


def _use_example():
    choice = st.session_state.get("news_example")
    if choice:
        st.session_state.news_headline = EXAMPLES[choice]
    st.session_state.news_example = None


def render():
    ctx = get_context()
    news, gauge = ctx.news, ctx.news_gauge

    source = (ui.pill(f"Live · Google News · {news['timestamp']:%H:%M}", "live") if news["live"]
              else ui.pill("Offline sample headlines", "warn"))
    ui.page_header("Markets", "News & geopolitical risk",
                   "Each headline is scored for supply risk and its likely effect on crude prices.",
                   pills=[source])

    ui.kpi_grid([
        ui.kpi("News risk index", f"{news['aggregate_risk']:.2f}", "", tag=(gauge["level"], gauge["color"]),
               sub="0 calm · 1 extreme", accent=gauge["color"]),
        ui.kpi("Bullish headlines", str(news["bullish"]), "", sub="push prices up", accent=ui.GREEN),
        ui.kpi("Bearish headlines", str(news["bearish"]), "", sub="push prices down", accent=ui.RED),
        ui.kpi("Headlines scored", str(news["total_analyzed"]), "", sub=f"{news['high_risk_count']} high risk"),
    ])

    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("Risk gauge", gauge["description"]):
            ui.chart(gauge_figure(news["aggregate_risk"], gauge["color"]))
    with right:
        with ui.card("What's driving risk", "Signals detected across today's headlines"):
            drivers = news["drivers"]
            if drivers:
                names, counts = list(drivers)[:6], list(drivers.values())[:6]
                fig = go.Figure(go.Bar(x=counts, y=names, orientation="h", marker=dict(color=ui.ORANGE),
                                       hovertemplate="%{y}: %{x} headlines<extra></extra>"))
                ui.style_fig(fig, height=220, legend=False, hovermode="closest", margin=dict(l=4, r=8, t=6, b=4))
                fig.update_yaxes(autorange="reversed", tickfont=dict(color=ui.MUTED))
                fig.update_xaxes(dtick=1)
                ui.chart(fig)
            else:
                st.caption("No strong risk drivers in today's headlines.")

    with ui.card("Try it: analyze any headline", "Type a headline or pick an example"):
        st.pills("Examples", list(EXAMPLES), key="news_example", on_change=_use_example,
                 label_visibility="collapsed")
        with st.form("analyzer", border=False):
            a, b = st.columns([5, 1], vertical_alignment="bottom")
            text = a.text_input("Headline", key="news_headline", max_chars=MAX_HEADLINE_CHARS,
                                placeholder="e.g. Pipeline explosion cuts Nigerian crude output",
                                label_visibility="collapsed")
            submitted = b.form_submit_button("Analyze", type="primary", use_container_width=True)
        if submitted:
            result = core.analyze_headline(ctx, text)
            if result is None:
                st.warning("Enter a headline to analyze.")
            else:
                ui.html_block(ui.news_card({**result, "title": result["headline"], "source": "Your headline",
                                            "published": None}, show_reasoning=True))

    head_l, head_r = st.columns([3, 2], vertical_alignment="bottom")
    head_l.markdown('<div class="gc-card-title">Scored headlines</div>', unsafe_allow_html=True)
    choice = head_r.segmented_control("Filter", FILTERS, default="All", key="news_filter",
                                      label_visibility="collapsed") or "All"
    items = news["headlines"]
    if choice in ("Bullish", "Bearish"):
        items = [h for h in items if h["direction"] == choice]
    elif choice == "High risk":
        items = sorted((h for h in items if h["risk_score"] >= 0.6), key=lambda h: -h["risk_score"])
    if items:
        ui.html_block("".join(ui.news_card(h) for h in items))
    else:
        st.caption("No headlines match this filter.")
