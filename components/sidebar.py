"""Sidebar status panel: the shared instance and what has been run."""
from __future__ import annotations

import streamlit as st

from utils.helpers import active_experiment, get_instance, get_reference


def render_sidebar() -> None:
    inst = get_instance()
    ref = get_reference(inst)
    with st.sidebar:
        st.markdown("### Shared TSP instance")
        st.caption("Both algorithms always solve this exact instance.")
        st.markdown(f"**{inst.n} cities** · {inst.describe().split('·', 1)[1].strip()}")
        kind = "optimum" if ref.is_optimal else "reference (heuristic)"
        st.markdown(f"Best known {kind}: **{ref.length:,.1f}**")
        if ref.lower_bound:
            st.caption(f"1-tree lower bound: {ref.lower_bound:,.1f}")
        st.divider()
        exp = active_experiment()
        st.markdown("### Experiments")
        n_exp = len(st.session_state.get("experiments", []))
        if exp is None:
            st.caption("No experiment run yet. Use **Quick start** on the Overview page or the Experiment Manager.")
        else:
            st.markdown(f"{n_exp} in this session · active: **{exp.label}**")
            st.caption(f"{exp.created} · {len(exp.runs)} runs")
        st.divider()
        st.caption("ACO = orange · GA = blue\n\nAll values come from actual runs in this session.")
