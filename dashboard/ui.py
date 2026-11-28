"""Visual system: CSS, chart theme and small HTML components shared by every page."""
from __future__ import annotations

import html
from typing import Iterable, Optional

import plotly.graph_objects as go
import streamlit as st

# Chart palette: categorical dark-mode steps validated against the panel surface #111a2b
# (lightness band, chroma, CVD + normal-vision separation, 3:1 contrast: all PASS).
# Colour follows the entity, identically on every chart.
C = {
    "ours": "#338ced",       # adapted model (UDA chain, hybrid active learning)
    "random": "#e76624",     # random active learning
    "fewshot": "#00a888",    # real labels only
    "finetune": "#d28e05",   # classic fine-tuning
    "source": "#e24d8b",     # synthetic only
    "oracle": "#8b9ab3",     # neutral reference line
}
INK, INK2, GRID, AXIS, SURFACE = "#e6edf7", "#94a3bd", "#1f2b42", "#33425f", "#111a2b"
SEQ = [[0.0, "#16223a"], [0.35, "#1757ac"], [0.7, "#338ced"], [1.0, "#b6d5f8"]]
STATUS = {"good": ("#0aac23", "✔"), "warning": ("#fbb315", "▲"), "serious": ("#f18a59", "●"),
          "critical": ("#dc3c3d", "✖"), "info": ("#338ced", "◆")}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
:root { --bg:#0a1120; --panel:#111a2b; --panel2:#16223a; --line:#23314d; --ink:#e6edf7; --ink2:#94a3bd;
        --accent:#22d3ee; --blue:#338ced; }
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background:
   radial-gradient(1200px 600px at 85% -10%, rgba(34,211,238,.10), transparent 60%),
   radial-gradient(900px 500px at -10% 10%, rgba(51,140,237,.10), transparent 60%), var(--bg); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#0d1628 0%, #0a1120 100%); border-right:1px solid var(--line); }
.block-container { padding-top: 2.2rem; max-width: 1320px; }
h1, h2, h3, h4 { font-family:'Space Grotesk', 'Inter', sans-serif !important; letter-spacing:-.01em; color: var(--ink); }
code, pre, .mono { font-family:'JetBrains Mono', ui-monospace, monospace !important; }

/* hero */
.hero { position:relative; overflow:hidden; border:1px solid var(--line); border-radius:20px; padding:34px 38px 30px;
  background: linear-gradient(135deg, rgba(17,26,43,.95) 0%, rgba(14,34,64,.95) 55%, rgba(8,58,82,.9) 100%); }
.hero:after { content:""; position:absolute; inset:auto -10% -55% -10%; height:120%;
  background: repeating-radial-gradient(ellipse at 50% 100%, rgba(34,211,238,.07) 0 2px, transparent 2px 22px); pointer-events:none; }
.hero .eyebrow { color: var(--accent); font: 600 .78rem/1 'JetBrains Mono', monospace; letter-spacing:.18em; text-transform:uppercase; }
.hero h1 { font-size: 2.6rem; line-height:1.08; margin:.55rem 0 .7rem; }
.hero h1 span { background: linear-gradient(90deg,#22d3ee,#338ced); -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero p { color: var(--ink2); font-size:1.04rem; max-width: 860px; margin:0; }
.hero .tags { margin-top: 18px; display:flex; gap:8px; flex-wrap:wrap; position:relative; z-index:1; }
.tag { border:1px solid var(--line); background: rgba(10,17,32,.6); color: var(--ink); border-radius:999px; padding:5px 12px; font-size:.8rem; }

/* cards & tiles */
.card { border:1px solid var(--line); background: var(--panel); border-radius:16px; padding:18px 20px; height:100%; }
.card h4 { margin:0 0 6px; font-size:1.02rem; }
.card p { color: var(--ink2); margin:0; font-size:.9rem; }
.tile { border:1px solid var(--line); background: linear-gradient(180deg, var(--panel2), var(--panel)); border-radius:16px; padding:18px 20px; height:100%; }
.tile .k { color: var(--ink2); font-size:.8rem; text-transform:uppercase; letter-spacing:.08em; font-weight:600; }
.tile .v { color: var(--ink); font: 700 2.15rem/1.1 'Space Grotesk', sans-serif; margin-top:8px; }
.tile .s { color: var(--ink2); font-size:.86rem; margin-top:6px; }
.tile .s b { color: var(--ink); }
.delta-up { color:#53c556; font-weight:600; }
.delta-down { color:#eb6263; font-weight:600; }

/* pipeline flow */
.flow { display:grid; grid-template-columns: repeat(5, 1fr); gap:12px; }
.step { position:relative; border:1px solid var(--line); background: var(--panel); border-radius:14px; padding:16px 16px 14px; }
.step .n { font: 600 .72rem/1 'JetBrains Mono', monospace; color: var(--accent); letter-spacing:.12em; }
.step h5 { font-family:'Space Grotesk',sans-serif; margin:.45rem 0 .35rem; font-size:1rem; color:var(--ink); }
.step p { color: var(--ink2); font-size:.82rem; margin:0 0 .6rem; line-height:1.4; }
.step .lbl { display:inline-block; font-size:.72rem; padding:3px 9px; border-radius:999px; border:1px solid var(--line); color:var(--ink2); }
.step .lbl.zero { color:#53c556; border-color: rgba(10,172,35,.45); }
.step .lbl.few { color:#fbb315; border-color: rgba(251,179,21,.45); }
.step:not(:last-child):after { content:"→"; position:absolute; right:-12px; top:42%; color: var(--accent); font-weight:700; }
@media (max-width: 1100px) { .flow { grid-template-columns: 1fr 1fr; } .step:after { display:none; } }

/* status pill */
.pill { display:inline-flex; align-items:center; gap:7px; border-radius:999px; padding:4px 12px; font-size:.8rem; font-weight:600;
        border:1px solid var(--line); background: rgba(10,17,32,.6); color: var(--ink); }
.pill i { font-style:normal; }

/* stage list */
.stage { display:flex; align-items:center; gap:12px; padding:9px 12px; border-radius:10px; border:1px solid transparent; }
.stage.active { border-color: rgba(34,211,238,.4); background: rgba(34,211,238,.06); }
.stage .dot { width:22px; height:22px; border-radius:50%; display:grid; place-items:center; font-size:.72rem; flex:none;
              border:1px solid var(--line); color: var(--ink2); }
.stage.done .dot { background:#0aac23; border-color:#0aac23; color:#fff; }
.stage.active .dot { border-color: var(--accent); color: var(--accent); animation: pulse 1.4s infinite; }
.stage .t { flex:1; color: var(--ink); font-size:.9rem; }
.stage.pending .t { color: var(--ink2); }
.stage .m { color: var(--ink2); font: 500 .78rem 'JetBrains Mono', monospace; }
@keyframes pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(34,211,238,.45);} 50% { box-shadow: 0 0 0 6px rgba(34,211,238,0);} }

.section-title { display:flex; align-items:baseline; gap:12px; margin: 1.6rem 0 .6rem; }
.section-title h3 { margin:0; font-size:1.25rem; }
.section-title span { color: var(--ink2); font-size:.9rem; }
.muted { color: var(--ink2); }
.brand { font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.25rem; color:var(--ink); }
.brand span { color: var(--accent); }
.imgcap { color: var(--ink2); font-size:.78rem; text-align:center; margin-top:-6px; }
div[data-testid="stImage"] img { border-radius: 10px; }
.stButton > button[kind="primary"] { background: linear-gradient(90deg,#0891b2,#2563eb); border:0; font-weight:600; }
.stProgress > div > div > div > div { background: linear-gradient(90deg,#22d3ee,#338ced); }
div[data-testid="stExpander"] { border-color: var(--line); border-radius: 12px; }
</style>
"""


def setup(title: str = "MaritimeSim2Real"):
    st.markdown(CSS, unsafe_allow_html=True)


def esc(s) -> str:
    return html.escape(str(s))


def hero(eyebrow: str, title_html: str, sub: str, tags: Iterable[str] = ()):
    t = "".join(f'<span class="tag">{esc(x)}</span>' for x in tags)
    st.markdown(f'<div class="hero"><div class="eyebrow">{esc(eyebrow)}</div><h1>{title_html}</h1>'
                f'<p>{sub}</p><div class="tags">{t}</div></div>', unsafe_allow_html=True)


def page_header(title: str, sub: str):
    st.markdown(f"<h1 style='margin-bottom:.2rem'>{esc(title)}</h1><p class='muted' style='margin-top:0'>{sub}</p>",
                unsafe_allow_html=True)


def section(title: str, sub: str = ""):
    st.markdown(f'<div class="section-title"><h3>{esc(title)}</h3><span>{sub}</span></div>', unsafe_allow_html=True)


def tile(label: str, value: str, sub: str = ""):
    st.markdown(f'<div class="tile"><div class="k">{esc(label)}</div><div class="v">{value}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def card(title: str, body: str):
    st.markdown(f'<div class="card"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def pill(kind: str, text: str) -> str:
    color, icon = STATUS[kind]
    return (f'<span class="pill" style="border-color:{color}66"><i style="color:{color}">{icon}</i>'
            f'{esc(text)}</span>')


def pct(x: Optional[float], digits: int = 1) -> str:
    return "–" if x is None else f"{x * 100:.{digits}f}%"


def fig_layout(fig: go.Figure, height: int = 360, legend: bool = True, **kw) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=12, r=20, t=40 if legend else 16, b=12, pad=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color=INK, size=13),
        hoverlabel=dict(bgcolor="#0d1628", bordercolor=AXIS, font=dict(color=INK, family="Inter")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=INK2),
                    bgcolor="rgba(0,0,0,0)") if legend else None,
        showlegend=legend, bargap=0.28, **kw)
    axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont=dict(color=INK2, size=12),
                title_font=dict(color=INK2, size=12), automargin=True, title_standoff=10)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


PLOTLY_CFG = {"displayModeBar": False, "responsive": True}


def chart(fig: go.Figure):
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CFG)
