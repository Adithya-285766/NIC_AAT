"""Page chrome: global CSS, page headers, section titles, explanation boxes."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

from visualization.style import ACO_COLOR, FONT, GA_COLOR

CSS = f"""
<style>
:root {{
  --aco: {ACO_COLOR}; --ga: {GA_COLOR};
  --ink: #191919; --ink-2: #5f6368; --line: #e3e7ee; --card: #ffffff; --soft: #f4f6f9;
}}
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: {FONT};
}}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }}
h1, h2, h3, h4 {{ letter-spacing: -0.01em; color: var(--ink); }}
section[data-testid="stSidebar"] {{ background: #f7f8fb; border-right: 1px solid var(--line); }}

.hero {{
  position: relative; padding: 1.6rem 1.8rem 1.4rem 2.1rem; border-radius: 16px;
  background: linear-gradient(120deg, #fff 0%, #fff 55%, #f3f7fd 100%);
  border: 1px solid var(--line); margin-bottom: 1.2rem; overflow: hidden;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 4px 18px rgba(16,24,40,.04);
}}
.hero:before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 7px;
  background: linear-gradient(180deg, var(--aco) 0 50%, var(--ga) 50% 100%); }}
.hero .eyebrow {{ font-size: .78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .08em;
  color: var(--ink-2); margin-bottom: .35rem; }}
.hero h1 {{ font-size: 1.85rem; line-height: 1.2; margin: 0 0 .45rem 0; padding: 0; font-weight: 700; }}
.hero p {{ color: var(--ink-2); font-size: 1.0rem; margin: 0; max-width: 980px; }}

.section-title {{ display: flex; align-items: baseline; gap: .6rem; margin: 1.6rem 0 .6rem 0; }}
.section-title .t {{ margin: 0; padding: 0; font-size: 1.22rem; font-weight: 680; color: var(--ink);
  letter-spacing: -0.01em; }}
.section-title span {{ color: var(--ink-2); font-size: .9rem; }}

.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 1.05rem 1.2rem;
  box-shadow: 0 1px 2px rgba(16,24,40,.04); height: 100%; }}
.card h4 {{ margin: 0 0 .4rem 0; font-size: 1.02rem; font-weight: 650; }}
.card p, .card li {{ color: #3c4043; font-size: .93rem; line-height: 1.5; }}
.card ul {{ padding-left: 1.1rem; margin: .2rem 0 0 0; }}
.card.aco {{ border-top: 4px solid var(--aco); }}
.card.ga {{ border-top: 4px solid var(--ga); }}

.metric-grid {{ display: grid; gap: .8rem; margin: .4rem 0 1rem 0; }}
.metric-card {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  padding: .8rem 1rem .75rem 1rem; position: relative; overflow: hidden;
  box-shadow: 0 1px 2px rgba(16,24,40,.04); }}
.metric-card:before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
  background: var(--accent, #c9d1dc); }}
.metric-card .label {{ font-size: .74rem; font-weight: 600; letter-spacing: .05em; text-transform: uppercase;
  color: var(--ink-2); margin-bottom: .2rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.metric-card .value {{ font-size: 1.45rem; font-weight: 700; color: var(--ink); line-height: 1.2;
  font-variant-numeric: tabular-nums; }}
.metric-card .sub {{ font-size: .8rem; color: var(--ink-2); margin-top: .15rem; }}

.pill {{ display: inline-block; padding: .12rem .55rem; border-radius: 999px; font-size: .78rem; font-weight: 600;
  border: 1px solid var(--line); background: var(--soft); color: #3c4043; margin-right: .3rem; }}
.pill.aco {{ background: #fff1e9; border-color: #f9c9ad; color: #8a3608; }}
.pill.ga {{ background: #eaf3fd; border-color: #b6d5f8; color: #0f4a96; }}

.explain {{ background: var(--soft); border: 1px solid var(--line); border-radius: 12px; padding: .9rem 1.1rem;
  font-size: .93rem; color: #3c4043; line-height: 1.55; margin: .3rem 0 .8rem 0; }}
.explain b {{ color: var(--ink); }}
.conclusion {{ border-radius: 14px; padding: 1.1rem 1.3rem; border: 1px solid #cfd8e3;
  background: linear-gradient(120deg, #fbfcfe, #f2f6fb); margin: .4rem 0 1rem 0; }}
.conclusion .head {{ font-size: 1.07rem; font-weight: 650; color: var(--ink); margin-bottom: .5rem; }}
.steps {{ counter-reset: s; list-style: none; padding-left: 0; }}
.steps li {{ counter-increment: s; position: relative; padding: .45rem 0 .45rem 2.3rem; border-bottom: 1px dashed var(--line); }}
.steps li:before {{ content: counter(s); position: absolute; left: 0; top: .45rem; width: 1.6rem; height: 1.6rem;
  border-radius: 50%; background: var(--accent, #334e68); color: white; font-weight: 700; font-size: .8rem;
  display: flex; align-items: center; justify-content: center; }}
div[data-testid="stForm"] {{ border-radius: 14px; border-color: var(--line); background: #fff; }}
div[data-testid="stExpander"] details {{ border-radius: 12px; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str, eyebrow: str = "Nature-Inspired Computing · TSP") -> None:
    st.markdown(f"""<div class="hero"><div class="eyebrow">{html.escape(eyebrow)}</div>
<h1>{html.escape(title)}</h1><p>{subtitle}</p></div>""", unsafe_allow_html=True)


def section(title: str, note: str = "") -> None:
    st.markdown(f'<div class="section-title"><div class="t">{html.escape(title)}</div><span>{note}</span></div>',
                unsafe_allow_html=True)


def explain(body_html: str) -> None:
    st.markdown(f'<div class="explain">{body_html}</div>', unsafe_allow_html=True)


def card(title: str, body_html: str, kind: str = "") -> None:
    st.markdown(f'<div class="card {kind}"><h4>{html.escape(title)}</h4>{body_html}</div>',
                unsafe_allow_html=True)


def steps_list(items: list[str], accent: str) -> None:
    lis = "".join(f"<li>{it}</li>" for it in items)
    st.markdown(f'<ol class="steps" style="--accent:{accent}">{lis}</ol>', unsafe_allow_html=True)


def conclusion_box(headline: str, bullets: list[str]) -> None:
    import re
    def md(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        return re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"<i>\1</i>", s)
    lis = "".join(f"<li style='margin-bottom:.35rem'>{md(b)}</li>" for b in bullets)
    st.markdown(f'<div class="conclusion"><div class="head">{md(headline)}</div><ul>{lis}</ul></div>',
                unsafe_allow_html=True)


PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                 "toImageButtonOptions": {"format": "png", "scale": 2}}


def show(fig: go.Figure, key: str | None = None, **kw) -> None:
    st.plotly_chart(fig, theme=None, config=PLOTLY_CONFIG, key=key, **kw)


def view_switcher(label: str, options: list[str], key: str) -> str:
    choice = st.segmented_control(label, options, default=options[0], key=key,
                                  label_visibility="collapsed")
    return choice or options[0]
