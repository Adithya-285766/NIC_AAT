"""Performance Analysis of Ant Colony Optimization and Genetic Algorithm for
the Traveling Salesman Problem Using Simulation.

Launch:  streamlit run app.py      (or:  py -m streamlit run app.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from components.dashboard_layout import inject_css  # noqa: E402
from components.sidebar import render_sidebar  # noqa: E402
from utils.helpers import init_state  # noqa: E402

st.set_page_config(page_title="ACO vs GA · TSP Simulation", page_icon="🐜", layout="wide",
                   initial_sidebar_state="expanded")
init_state()
inject_css()

VIEWS = ROOT / "views"
pages = [
    st.Page(VIEWS / "overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page(VIEWS / "problem_generator.py", title="TSP Problem Generator", icon=":material/scatter_plot:"),
    st.Page(VIEWS / "aco_simulation.py", title="ACO Simulation", icon=":material/bug_report:"),
    st.Page(VIEWS / "ga_simulation.py", title="Genetic Algorithm Simulation", icon=":material/genetics:"),
    st.Page(VIEWS / "comparative_analysis.py", title="Comparative Analysis", icon=":material/compare_arrows:"),
    st.Page(VIEWS / "experiment_manager.py", title="Experiment Manager", icon=":material/science:"),
]
nav = st.navigation(pages)
render_sidebar()
nav.run()
