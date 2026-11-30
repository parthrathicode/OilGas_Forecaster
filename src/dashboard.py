"""
GeoCognitive - Energy Intelligence Platform
===========================================
Streamlit entry point. Run from the project root with:

    streamlit run src/dashboard.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="GeoCognitive · Energy Intelligence",
    page_icon=str(Path(__file__).parent / "assets" / "icon.svg"),
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, collapsed on phones
)

import core  # noqa: E402
import nav  # noqa: E402
import ui  # noqa: E402
from config import get_logger  # noqa: E402
from views import assistant, forecast, india, models, news, outlook, overview, scenarios  # noqa: E402

log = get_logger("app")
ASSETS = Path(__file__).parent / "assets"

ui.inject_css()
st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "icon.svg"))


# ---------------------------------------------------------------------------
# Navigation (declared before the boot screen so deep links like /forecast
# resolve to the right page on the very first load)
# ---------------------------------------------------------------------------
def page(name, fn, title, icon, **kwargs):
    return nav.register(name, st.Page(fn, title=title, icon=icon, url_path=name, **kwargs))


pages = {
    "Markets": [
        page("overview", overview.render, "Overview", ":material/space_dashboard:", default=True),
        page("news", news.render, "News & Risk", ":material/public:"),
    ],
    "Forecasting": [
        page("forecast", forecast.render, "30-day Forecast", ":material/show_chart:"),
        page("outlook", outlook.render, "3-year Outlook", ":material/timeline:"),
        page("scenarios", scenarios.render, "Scenario Lab", ":material/tune:"),
    ],
    "India": [
        page("india", india.render, "India Impact", ":material/currency_rupee:"),
    ],
    "Intelligence": [
        page("models", models.render, "Models & Accuracy", ":material/analytics:"),
        page("assistant", assistant.render, "AI Analyst", ":material/forum:"),
    ],
}
current = st.navigation(pages)


# ---------------------------------------------------------------------------
# First-load boot screen
# ---------------------------------------------------------------------------
def boot():
    holder = st.empty()
    with holder.container():
        ui.state("Preparing your workspace",
                 "Loading live prices, news and the AI models. Models retrain once per trading day.",
                 eyebrow="Energy intelligence")
        _, mid, _ = st.columns([1, 2, 1])
        bar = mid.progress(0.0, text="Starting…")

    def progress(i, label):
        bar.progress(i / len(core.BOOT_STEPS), text=f"{label}…")

    try:
        core.get_context(progress)
    except Exception:
        log.exception("startup failed")
        holder.empty()
        ui.state("Couldn't start the platform",
                 "Check your internet connection, then retry. Details are in the terminal log.",
                 eyebrow="Startup error")
        _, mid, _ = st.columns([2, 1, 2])
        if mid.button("Retry", type="primary", use_container_width=True):
            core.refresh_market_data()
            core.refresh_news()
            st.rerun()
        st.stop()
    holder.empty()
    st.session_state.booted = True


if not st.session_state.get("booted"):
    boot()


# ---------------------------------------------------------------------------
# Sidebar status
# ---------------------------------------------------------------------------
def sidebar_status(ctx):
    live = sum(ctx.live.values())
    data = ui.pill(f"Live data · {ctx.last_date:%d %b}", "live") if live == len(ctx.live) else \
        ui.pill(f"{live}/{len(ctx.live)} data feeds live", "warn")
    news_pill = ui.pill("News live", "live") if ctx.news["live"] else ui.pill("News: sample", "warn")
    with st.sidebar:
        st.divider()
        ui.html_block(f'<div style="display:flex;flex-wrap:wrap;gap:6px">{data}{news_pill}</div>'
                      f'<div class="gc-subtle" style="margin-top:8px">News scored at {ctx.news["timestamp"]:%H:%M}</div>')
        c1, c2 = st.columns(2)
        if c1.button("News", icon=":material/refresh:", use_container_width=True, help="Fetch the latest headlines"):
            core.refresh_news()
            st.rerun()
        if c2.button("Prices", icon=":material/sync:", use_container_width=True, help="Re-download market data"):
            core.refresh_market_data()
            st.rerun()


# ---------------------------------------------------------------------------
# Run the selected page with a friendly error boundary
# ---------------------------------------------------------------------------
try:
    sidebar_status(core.get_context())
    current.run()
except Exception:  # st.rerun()/st.stop() raise BaseException subclasses, so they pass through
    log.exception("page '%s' failed", current.title)
    ui.state("Something went wrong on this page",
             "The error has been logged. Try again, or refresh the data from the sidebar.",
             eyebrow=current.title)
    _, mid, _ = st.columns([2, 1, 2])
    if mid.button("Try again", type="primary", use_container_width=True):
        st.rerun()
