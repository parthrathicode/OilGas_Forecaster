"""
Design system: colour tokens, global CSS and reusable HTML components.
Every page builds its interface from these helpers so the look stays
consistent across the platform.
"""

from __future__ import annotations

import datetime as dt
import html
import re
from contextlib import contextmanager

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------
BG = "#0B0F16"
SURFACE = "#121824"
SURFACE_2 = "#19212F"
BORDER = "#1F2837"
BORDER_STRONG = "#2C3749"
TEXT = "#E8ECF2"
MUTED = "#9AA4B4"
SUBTLE = "#6B7587"
GRID = "rgba(148, 163, 184, 0.08)"

ACCENT = "#F5A524"     # crude amber - primary forecast colour
BLUE = "#4F8EF7"       # price history
TEAL = "#2DD4BF"       # risk-aware model
VIOLET = "#A78BFA"     # long-term model
SLATE = "#94A3B8"      # naive baseline
GREEN = "#17B26A"
RED = "#F04438"
YELLOW = "#EAAA08"
ORANGE = "#F79009"

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {{
  --bg:{BG}; --surface:{SURFACE}; --surface-2:{SURFACE_2}; --border:{BORDER}; --border-strong:{BORDER_STRONG};
  --text:{TEXT}; --muted:{MUTED}; --subtle:{SUBTLE}; --accent:{ACCENT}; --blue:{BLUE}; --teal:{TEAL};
  --violet:{VIOLET}; --green:{GREEN}; --red:{RED}; --yellow:{YELLOW};
  --radius:14px; --ease:cubic-bezier(.2,.7,.2,1);
}}

html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
.stApp button, .stApp table, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
  font-family:'Inter',-apple-system,'Segoe UI',Roboto,sans-serif;
}}
.stApp {{ background: var(--bg); color: var(--text); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"], [data-testid="stAppDeployButton"] {{ display:none; }}
.block-container {{ padding: 2.2rem 2.6rem 4rem; max-width: 1400px; }}
@media (max-width: 640px) {{ .block-container {{ padding: 4rem 1rem 3rem; }} }}

/* Motion: short entrance + hover lift; disabled for reduced-motion users */
@keyframes gcIn {{ from {{ opacity:0; transform: translateY(6px); }} to {{ opacity:1; transform:none; }} }}
.gc-kpi, .gc-news, .gc-model, .gc-flow-step, .gc-header {{ animation: gcIn .45s var(--ease) both; }}
.gc-kpi:nth-child(2) {{ animation-delay:.04s; }} .gc-kpi:nth-child(3) {{ animation-delay:.08s; }}
.gc-kpi:nth-child(4) {{ animation-delay:.12s; }} .gc-kpi:nth-child(5) {{ animation-delay:.16s; }}
.gc-flow-step:nth-child(3) {{ animation-delay:.06s; }} .gc-flow-step:nth-child(5) {{ animation-delay:.12s; }}
@media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ animation:none !important; transition:none !important; }} }}

/* Sidebar */
[data-testid="stSidebar"] {{ background: var(--surface); border-right:1px solid var(--border); }}
[data-testid="stSidebarNavLink"] {{ border-radius:9px; transition: background .15s ease; }}
[data-testid="stNavSectionHeader"] {{ text-transform:uppercase; letter-spacing:.09em; font-size:.66rem !important;
  color: var(--subtle) !important; font-weight:600; }}
[data-testid="stLogo"] {{ height:2.1rem; max-width:100%; }}

/* Cards: st.container(border=True) holding a .gc-card-marker */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .gc-card-marker) {{
  background: var(--surface); border:1px solid var(--border) !important; border-radius: var(--radius);
  transition: border-color .2s ease; animation: gcIn .45s var(--ease) both;
}}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .gc-card-marker):hover {{
  border-color: var(--border-strong) !important;
}}
[data-testid="stElementContainer"]:has(.gc-card-top > .gc-card-marker:only-child) {{ display:none; }}

/* Widgets */
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"] > div, .stApp textarea {{
  background: var(--surface-2); border-color: var(--border-strong); }}
.stButton > button, .stDownloadButton > button {{ border-radius:10px; border:1px solid var(--border-strong);
  background: var(--surface-2); font-weight:500; transition: border-color .15s ease, color .15s ease, transform .15s ease; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: var(--accent); color: var(--accent); }}
.stButton > button:active {{ transform: scale(.98); }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"] {{
  background: var(--accent); color:#1a1205; border-color: var(--accent); font-weight:600; }}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover {{
  filter: brightness(1.07); color:#1a1205; }}
[data-testid="stExpander"] details {{ border-color: var(--border); border-radius:12px; background: var(--surface); }}
[data-testid="stTabs"] [data-baseweb="tab-list"] {{ gap:4px; border-bottom:1px solid var(--border); }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background: var(--accent); }}
[data-testid="stChatMessage"] {{ background: var(--surface); border:1px solid var(--border); border-radius:var(--radius);
  animation: gcIn .35s var(--ease) both; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--border); border-radius:10px; }}
[data-testid="stAlert"] {{ border-radius:12px; }}
hr {{ border-color: var(--border) !important; }}

/* Page header */
.gc-header {{ display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; margin:0 0 1.3rem; }}
.gc-eyebrow {{ color: var(--accent); font-size:.7rem; font-weight:600; letter-spacing:.12em; text-transform:uppercase; }}
.gc-title {{ font-size:1.75rem; font-weight:700; color: var(--text); letter-spacing:-.02em; line-height:1.2; margin-top:.3rem; }}
.gc-sub {{ color: var(--muted); font-size:.95rem; margin-top:.35rem; max-width:720px; line-height:1.5; }}
.gc-meta {{ display:flex; gap:8px; flex-wrap:wrap; }}

/* Pills */
.gc-pill {{ display:inline-flex; align-items:center; gap:7px; padding:5px 11px; border-radius:999px; font-size:.75rem;
  font-weight:500; color: var(--muted); background: var(--surface); border:1px solid var(--border); white-space:nowrap; }}
.gc-pill i {{ width:7px; height:7px; border-radius:50%; background: var(--subtle); display:inline-block; }}
.gc-pill.live i {{ background: var(--green); box-shadow:0 0 0 3px rgba(23,178,106,.18); animation: gcPulse 2.4s ease-in-out infinite; }}
.gc-pill.warn i {{ background: var(--yellow); box-shadow:0 0 0 3px rgba(234,170,8,.18); }}
.gc-pill.accent {{ color: var(--accent); border-color: rgba(245,165,36,.35); background: rgba(245,165,36,.08); }}
@keyframes gcPulse {{ 0%,100% {{ box-shadow:0 0 0 3px rgba(23,178,106,.18); }} 50% {{ box-shadow:0 0 0 5px rgba(23,178,106,.05); }} }}

/* KPI tiles: N equal columns, reflowing to the width of their own column (container queries) */
.gc-kpi-wrap {{ container-type: inline-size; }}
.gc-kpis {{ display:grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap:12px; margin-bottom:1rem; }}
.gc-kpis.n1 {{ grid-template-columns: minmax(0, 1fr); }}
.gc-kpis.n2 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
.gc-kpis.n3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
.gc-kpis.n5 {{ grid-template-columns: repeat(5, minmax(0, 1fr)); }}
.gc-kpis.n6 {{ grid-template-columns: repeat(6, minmax(0, 1fr)); }}
@container (max-width: 900px) {{ .gc-kpi-wrap .gc-kpis.many {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
@container (max-width: 600px) {{ .gc-kpi-wrap .gc-kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
@container (max-width: 330px) {{ .gc-kpi-wrap .gc-kpis {{ grid-template-columns: 1fr; }} }}
.gc-kpi {{ background: var(--surface); border:1px solid var(--border); border-radius: var(--radius); padding:15px 17px 14px;
  position:relative; overflow:hidden; transition: transform .2s var(--ease), border-color .2s ease; }}
.gc-kpi:hover {{ transform: translateY(-2px); border-color: var(--border-strong); }}
.gc-kpi-label {{ color: var(--muted); font-size:.72rem; font-weight:500; letter-spacing:.05em; text-transform:uppercase; }}
.gc-kpi-value {{ color: var(--text); font-size:1.5rem; font-weight:650; letter-spacing:-.02em; margin-top:6px;
  font-variant-numeric: tabular-nums; line-height:1.15; overflow-wrap:anywhere; }}
.gc-kpi-unit {{ color: var(--subtle); font-size:.85rem; font-weight:500; margin-left:3px; }}
.gc-kpi-foot {{ display:flex; align-items:center; gap:8px; margin-top:8px; flex-wrap:wrap; }}
.gc-kpi-sub {{ color: var(--subtle); font-size:.76rem; }}
.gc-delta {{ font-size:.75rem; font-weight:600; padding:2px 7px; border-radius:6px; font-variant-numeric: tabular-nums; }}
.gc-delta.up {{ color: var(--green); background: rgba(23,178,106,.12); }}
.gc-delta.down {{ color: var(--red); background: rgba(240,68,56,.12); }}
.gc-delta.neutral {{ color: var(--muted); background: rgba(148,163,184,.12); }}

/* Accuracy badges (card headers) */
.gc-accs {{ display:flex; gap:6px; flex-wrap:wrap; justify-content:flex-end; }}
.gc-acc {{ display:inline-flex; align-items:baseline; gap:6px; padding:4px 10px; border-radius:999px; font-size:.72rem;
  color: var(--muted); background: rgba(23,178,106,.08); border:1px solid rgba(23,178,106,.32); white-space:nowrap; }}
.gc-acc b {{ color: var(--green); font-size:.88rem; font-weight:700; font-variant-numeric: tabular-nums; }}

/* Card header */
.gc-card-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:12px; margin-bottom:.1rem; flex-wrap:wrap; }}
.gc-card-title {{ font-size:.98rem; font-weight:600; color: var(--text); }}
.gc-card-sub {{ font-size:.8rem; color: var(--subtle); margin-top:2px; line-height:1.45; }}

/* Stat list */
.gc-stat {{ display:flex; justify-content:space-between; align-items:center; gap:12px; padding:10px 0;
  border-bottom:1px solid var(--border); font-size:.87rem; }}
.gc-stat:last-child {{ border-bottom:none; }}
.gc-stat span:first-child {{ color: var(--muted); }}
.gc-stat span:last-child {{ color: var(--text); font-weight:600; font-variant-numeric: tabular-nums; text-align:right; }}

/* "How it works" flow */
.gc-flow {{ display:grid; grid-template-columns: 1fr auto 1fr auto 1fr; gap:10px; align-items:stretch; margin-bottom:1.1rem; }}
.gc-flow-step {{ background: var(--surface); border:1px solid var(--border); border-radius: var(--radius); padding:13px 15px;
  transition: border-color .2s ease, transform .2s var(--ease); }}
.gc-flow-step:hover {{ border-color: var(--border-strong); transform: translateY(-2px); }}
.gc-flow-n {{ font-size:.66rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; color: var(--accent); }}
.gc-flow-t {{ font-size:.92rem; font-weight:600; color: var(--text); margin-top:4px; }}
.gc-flow-d {{ font-size:.79rem; color: var(--muted); margin-top:3px; line-height:1.45; }}
.gc-flow-arrow {{ display:flex; align-items:center; color: var(--subtle); font-size:1.1rem; }}

/* News */
.gc-news {{ display:flex; justify-content:space-between; gap:18px; padding:13px 15px; border-radius:12px; background: var(--surface);
  border:1px solid var(--border); margin-bottom:9px; text-decoration:none !important;
  transition: border-color .15s ease, transform .15s var(--ease); }}
.gc-news:hover {{ border-color: var(--border-strong); transform: translateY(-1px); }}
.gc-news > div:first-child {{ min-width:0; flex:1; }}
.gc-news.compact {{ flex-direction:column; padding:10px 12px; margin-bottom:7px; gap:6px; }}
.gc-news.compact .gc-news-title {{ font-size:.85rem; }}
.gc-news.compact .gc-news-side {{ flex-direction:row; align-items:center; }}
.gc-news-title {{ color: var(--text) !important; font-weight:550; font-size:.92rem; line-height:1.45; }}
.gc-news-meta {{ color: var(--subtle); font-size:.76rem; margin-top:5px; display:flex; gap:6px; flex-wrap:wrap; align-items:center; }}
.gc-chip {{ font-size:.69rem; padding:2px 8px; border-radius:6px; background: var(--surface-2); color: var(--muted); border:1px solid var(--border); }}
.gc-news-side {{ display:flex; flex-direction:column; align-items:flex-end; gap:8px; min-width:110px; }}
.gc-news.compact .gc-news-side {{ min-width:0; }}
.gc-dir {{ font-size:.73rem; font-weight:600; padding:3px 9px; border-radius:999px; white-space:nowrap; }}
.gc-dir.bullish {{ color: var(--green); background: rgba(23,178,106,.12); }}
.gc-dir.bearish {{ color: var(--red); background: rgba(240,68,56,.12); }}
.gc-dir.neutral {{ color: var(--muted); background: rgba(148,163,184,.12); }}
.gc-riskbar {{ display:flex; align-items:center; gap:8px; color: var(--muted); font-size:.74rem; font-variant-numeric: tabular-nums; }}
.gc-riskbar b {{ display:block; width:60px; height:5px; border-radius:99px; background: var(--surface-2); overflow:hidden; }}
.gc-riskbar b i {{ display:block; height:100%; border-radius:99px; }}

/* Model inventory cards */
.gc-models {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); gap:12px; }}
.gc-model {{ background: var(--surface); border:1px solid var(--border); border-top:3px solid var(--model-color, var(--accent));
  border-radius: var(--radius); padding:15px 16px; transition: transform .2s var(--ease), border-color .2s ease; }}
.gc-model:hover {{ transform: translateY(-2px); }}
.gc-model-role {{ font-size:.67rem; letter-spacing:.1em; text-transform:uppercase; font-weight:700; color: var(--accent); }}
.gc-model-name {{ font-size:1rem; font-weight:650; color: var(--text); margin-top:4px; }}
.gc-model-desc {{ font-size:.8rem; color: var(--muted); margin:6px 0 10px; line-height:1.5; min-height:3.6em; }}
.gc-model-row {{ display:flex; justify-content:space-between; gap:10px; font-size:.77rem; padding:6px 0; border-top:1px solid var(--border); }}
.gc-model-row span:first-child {{ color: var(--subtle); white-space:nowrap; }}
.gc-model-row span:last-child {{ color: var(--text); text-align:right; }}
.gc-model-metric {{ display:flex; align-items:baseline; gap:8px; margin-top:10px; padding-top:10px; border-top:1px solid var(--border); }}
.gc-model-metric b {{ font-size:1.4rem; font-weight:700; color: var(--text); font-variant-numeric: tabular-nums; }}
.gc-model-metric span {{ font-size:.75rem; color: var(--subtle); }}

/* Callout, states, misc */
.gc-callout {{ border:1px solid var(--border); border-left:3px solid var(--accent); background: var(--surface);
  border-radius:10px; padding:11px 14px; color: var(--muted); font-size:.85rem; line-height:1.55; }}
.gc-callout b {{ color: var(--text); }}
.gc-state {{ max-width:560px; margin:8vh auto 0; text-align:center; animation: gcIn .45s var(--ease) both; }}
.gc-state h2 {{ font-size:1.5rem; font-weight:700; color: var(--text); margin:14px 0 6px; }}
.gc-state p {{ color: var(--muted); }}
.gc-subtle {{ color: var(--subtle); font-size:.79rem; }}

@media (max-width: 640px) {{
  .gc-title {{ font-size:1.4rem; }}
  .gc-news {{ flex-direction:column; }}
  .gc-news-side {{ flex-direction:row; align-items:center; justify-content:space-between; min-width:0; }}
}}
/* Flow strip stacks when its own column gets narrow (wrapper-scoped container query) */
.gc-flow-wrap {{ container-type: inline-size; }}
@container (max-width: 760px) {{ .gc-flow-d {{ font-size:.75rem; }} .gc-flow {{ gap:6px; }} .gc-flow-step {{ padding:11px 12px; }} }}
@container (max-width: 520px) {{ .gc-flow {{ grid-template-columns:1fr; }} .gc-flow-arrow {{ justify-content:center; transform: rotate(90deg); }} }}
</style>
"""


# ---------------------------------------------------------------------------
# Rendering primitives
# ---------------------------------------------------------------------------
def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def html_block(markup: str):
    """
    Render raw HTML. The markup is wrapped in a block-level <div> and its
    newlines collapsed, so Markdown treats it as one raw HTML block and never
    wraps fragments (e.g. a leading <a> or <span>) in paragraphs.
    """
    body = re.sub(r"\n\s*", " ", markup).strip()
    st.markdown(f'<div class="gc-html">{body}</div>', unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text), quote=True)


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def usd(x, decimals=2):
    return f"${x:,.{decimals}f}"


def inr(x, decimals=2):
    return f"₹{x:,.{decimals}f}"


def pct(x, decimals=1, sign=True):
    return f"{x:+.{decimals}f}%" if sign else f"{x:.{decimals}f}%"


def tone_of(x, flat=0.05):
    if x > flat:
        return "up"
    if x < -flat:
        return "down"
    return "neutral"


def delta_html(x, text=None, invert=False):
    tone = tone_of(-x if invert else x)
    arrow = {"up": "▲", "down": "▼", "neutral": "■"}[tone_of(x)]
    return f'<span class="gc-delta {tone}">{arrow} {esc(text if text is not None else pct(x))}</span>'


def tag_html(text, color):
    return f'<span class="gc-delta" style="color:{color};background:{color}1f">{esc(text)}</span>'


def accuracy_badges(items, align="end"):
    """Green "98.2% 1-day" chips (card headers by default). items: [(accuracy %, label)]."""
    chips = "".join(f'<span class="gc-acc"><b>{value:.1f}%</b>{esc(label)}</span>' for value, label in items)
    return f'<div class="gc-accs" style="justify-content:flex-{align}">{chips}</div>'


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------
def pill(text, kind=""):
    return f'<span class="gc-pill {kind}"><i></i>{esc(text)}</span>'


def page_header(eyebrow, title, subtitle="", pills=None):
    meta = "".join(pills or [])
    sub = f'<div class="gc-sub">{esc(subtitle)}</div>' if subtitle else ""
    html_block(
        f'<div class="gc-header"><div><div class="gc-eyebrow">{esc(eyebrow)}</div>'
        f'<div class="gc-title">{esc(title)}</div>{sub}</div><div class="gc-meta">{meta}</div></div>'
    )


def kpi(label, value, unit="", delta=None, delta_text=None, sub="", accent=None, invert=False, tag=None):
    """HTML for one KPI tile (render several with ``kpi_grid``).
    ``tag`` is an optional (text, hex colour) status chip."""
    foot = ""
    if delta is not None or sub or tag:
        d = delta_html(delta, delta_text, invert) if delta is not None else ""
        if tag:
            d += tag_html(*tag)
        foot = f'<div class="gc-kpi-foot">{d}<span class="gc-kpi-sub">{esc(sub)}</span></div>'
    # Inline CSS custom properties are dropped by Streamlit's Markdown renderer,
    # so colours are applied with ordinary properties.
    style = f' style="box-shadow: inset 3px 0 0 {accent}"' if accent else ""
    unit_html = f'<span class="gc-kpi-unit">{esc(unit)}</span>' if unit else ""
    return (f'<div class="gc-kpi"{style}><div class="gc-kpi-label">{esc(label)}</div>'
            f'<div class="gc-kpi-value">{esc(value)}{unit_html}</div>{foot}</div>')


def kpi_grid(tiles):
    n = len(tiles)
    many = " many" if n > 4 else ""
    html_block(f'<div class="gc-kpi-wrap"><div class="gc-kpis{many} n{min(n, 6)}">{"".join(tiles)}</div></div>')


@contextmanager
def card(title=None, subtitle=None, right=None):
    """A bordered surface. Everything rendered inside the ``with`` block is in the card."""
    box = st.container(border=True)
    with box:
        head = ""
        if title:
            head = (f'<div class="gc-card-head"><div><div class="gc-card-title">{esc(title)}</div>'
                    + (f'<div class="gc-card-sub">{esc(subtitle)}</div>' if subtitle else "")
                    + f'</div><div>{right or ""}</div></div>')
        # Wrapped in a div so Markdown cannot split the marker into its own <p>.
        html_block(f'<div class="gc-card-top"><span class="gc-card-marker"></span>{head}</div>')
        yield box


def stat_list(rows):
    items = "".join(f'<div class="gc-stat"><span>{esc(k)}</span><span>{esc(v)}</span></div>' for k, v in rows)
    html_block(f'<div class="gc-stats">{items}</div>')


def callout(markup):
    html_block(f'<div class="gc-callout">{markup}</div>')


def flow(steps):
    """Three-step "how it works" strip. steps: [(label, title, description, colour)] x 3."""
    parts = []
    for i, (label, title, desc, color) in enumerate(steps):
        if i:
            parts.append('<div class="gc-flow-arrow">→</div>')
        parts.append(
            f'<div class="gc-flow-step" style="border-top: 2px solid {color}">'
            f'<div class="gc-flow-n" style="color:{color}">{esc(label)}</div>'
            f'<div class="gc-flow-t">{esc(title)}</div><div class="gc-flow-d">{esc(desc)}</div></div>'
        )
    html_block(f'<div class="gc-flow-wrap"><div class="gc-flow">{"".join(parts)}</div></div>')


def state(title, message, eyebrow=""):
    """Centered empty / loading / error message."""
    eb = f'<div class="gc-eyebrow">{esc(eyebrow)}</div>' if eyebrow else ""
    html_block(f'<div class="gc-state">{eb}<h2>{esc(title)}</h2><p>{esc(message)}</p></div>')


def model_cards(models):
    """models: list of dicts with role, name, desc, rows [(k, v)], metric, metric_label, color."""
    cards = []
    for m in models:
        rows = "".join(f'<div class="gc-model-row"><span>{esc(k)}</span><span>{esc(v)}</span></div>'
                       for k, v in m["rows"])
        cards.append(
            f'<div class="gc-model" style="border-top-color:{m["color"]}">'
            f'<div class="gc-model-role" style="color:{m["color"]}">{esc(m["role"])}</div>'
            f'<div class="gc-model-name">{esc(m["name"])}</div>'
            f'<div class="gc-model-desc">{esc(m["desc"])}</div>{rows}'
            f'<div class="gc-model-metric"><b>{esc(m["metric"])}</b><span>{esc(m["metric_label"])}</span></div></div>'
        )
    html_block(f'<div class="gc-models">{"".join(cards)}</div>')


def news_card(item, show_reasoning=False, compact=False):
    direction = item.get("direction", "Neutral")
    cls = direction.lower()
    arrow = {"bullish": "▲", "bearish": "▼"}.get(cls, "■")
    risk = float(item.get("risk_score", 0.5))
    chips = "" if compact else "".join(f'<span class="gc-chip">{esc(d)}</span>' for d in item.get("drivers", [])[:3])
    when = time_ago(item.get("published"))
    link = item.get("link") or ""
    tag = "a" if link else "div"
    href = f' href="{esc(link)}" target="_blank" rel="noopener noreferrer"' if link else ""
    reasoning = (f'<div class="gc-news-meta" style="margin-top:8px">{esc(item.get("reasoning", ""))}</div>'
                 if show_reasoning else "")
    risk_html = ("" if compact else
                 f'<span class="gc-riskbar"><b><i style="width:{risk * 100:.0f}%;background:{risk_color(risk)}"></i>'
                 f'</b>{risk:.2f}</span>')
    return (
        f'<{tag} class="gc-news{" compact" if compact else ""}"{href}><div>'
        f'<div class="gc-news-title">{esc(item["title"])}</div>'
        f'<div class="gc-news-meta"><span>{esc(item.get("source", ""))}</span>'
        + (f'<span>·</span><span>{esc(when)}</span>' if when else "")
        + f'{chips}</div>{reasoning}</div>'
        f'<div class="gc-news-side"><span class="gc-dir {cls}">{arrow} {esc(direction)}</span>{risk_html}</div>'
        f'</{tag}>'
    )


def risk_color(score):
    if score >= 0.75:
        return RED
    if score >= 0.6:
        return ORANGE
    if score >= 0.4:
        return YELLOW
    if score >= 0.25:
        return GREEN
    return BLUE


def time_ago(when):
    if when is None:
        return ""
    now = dt.datetime.now(when.tzinfo) if getattr(when, "tzinfo", None) else dt.datetime.now()
    seconds = max(0, (now - when).total_seconds())
    if seconds < 3600:
        return f"{max(1, int(seconds // 60))}m ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h ago"
    days = int(seconds // 86400)
    return f"{days}d ago" if days < 14 else when.strftime("%d %b %Y")


# ---------------------------------------------------------------------------
# Plotly
# ---------------------------------------------------------------------------
def style_fig(fig: go.Figure, height=360, legend=True, hovermode="x unified", yprefix="", ysuffix="",
              margin=None):
    fig.update_layout(
        height=height,
        margin=margin or dict(l=4, r=8, t=36 if legend else 12, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", color=MUTED, size=12),
        hovermode=hovermode,
        hoverlabel=dict(bgcolor=SURFACE_2, bordercolor=BORDER_STRONG,
                        font=dict(color=TEXT, family="Inter, sans-serif", size=12)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, xanchor="left",
                    bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED, size=12)),
        xaxis=dict(gridcolor=GRID, zeroline=False, showline=False, tickfont=dict(color=SUBTLE),
                   showspikes=False, automargin=True),
        yaxis=dict(gridcolor=GRID, zeroline=False, showline=False, tickfont=dict(color=SUBTLE),
                   tickprefix=yprefix, ticksuffix=ysuffix, automargin=True),
    )
    return fig


def chart(fig, key=None):
    st.plotly_chart(fig, use_container_width=True, theme=None, config=PLOTLY_CONFIG, key=key)


def band_trace(x, lower, upper, color_rgba, name="80% interval", showlegend=True):
    """Filled band between two series."""
    x = list(x)
    return go.Scatter(
        x=x + x[::-1],
        y=list(upper) + list(lower)[::-1],
        fill="toself",
        fillcolor=color_rgba,
        line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip",
        name=name,
        showlegend=showlegend,
    )
