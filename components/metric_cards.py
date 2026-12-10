"""Metric cards rendered as a responsive CSS grid."""
from __future__ import annotations

import html
from dataclasses import dataclass

import streamlit as st

from visualization.style import ACO_COLOR, GA_COLOR

ACCENTS = {"aco": ACO_COLOR, "ga": GA_COLOR, "neutral": "#9aa7b8", "ref": "#666666"}


@dataclass
class Metric:
    label: str
    value: str
    sub: str = ""
    accent: str = "neutral"


def metric_row(metrics: list[Metric], columns: int | None = None) -> None:
    cols = columns or len(metrics)
    cards = []
    for m in metrics:
        color = ACCENTS.get(m.accent, m.accent)
        sub = f'<div class="sub">{html.escape(m.sub)}</div>' if m.sub else ""
        cards.append(f'<div class="metric-card" style="--accent:{color}">'
                     f'<div class="label" title="{html.escape(m.label)}">{html.escape(m.label)}</div>'
                     f'<div class="value">{html.escape(m.value)}</div>{sub}</div>')
    st.markdown(f'<div class="metric-grid" style="grid-template-columns: repeat({cols}, minmax(0, 1fr));">'
                + "".join(cards) + "</div>", unsafe_allow_html=True)
