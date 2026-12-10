"""Server-side step player: Play / Pause / Step / Reset / Speed.

The frame itself is drawn inside an ``st.fragment`` that re-runs on a timer
while playing, so only the inspector refreshes – the rest of the page (and
its heavy animations) is untouched.
"""
from __future__ import annotations

from typing import Callable

import streamlit as st

SPEEDS = {"0.5×": 2.0, "1×": 1.0, "2×": 0.5, "4×": 0.25}


def step_player(key: str, n_steps: int, render: Callable[[int], None], unit: str = "Iteration",
                offset: int = 1) -> None:
    """Steps are indexed 0..n_steps-1 and displayed as idx + offset."""
    ss = st.session_state
    idx_k, play_k, click_k = f"{key}_idx", f"{key}_playing", f"{key}_clicked"
    ss.setdefault(idx_k, 0)
    ss.setdefault(play_k, False)
    ss[idx_k] = min(ss[idx_k], n_steps - 1)

    def toggle():
        ss[play_k] = not ss[play_k]
        ss[click_k] = True
        if ss[play_k] and ss[idx_k] >= n_steps - 1:
            ss[idx_k] = 0

    c1, c2, _ = st.columns([1.2, 2.2, 4])
    c1.button("⏸ Pause" if ss[play_k] else "▶ Play", key=f"{key}_play_btn", on_click=toggle,
              type="primary", width="stretch")
    speed = c2.segmented_control("Speed", list(SPEEDS), default="1×", key=f"{key}_speed",
                                 label_visibility="collapsed") or "1×"
    run_every = SPEEDS[speed] if ss[play_k] else None

    @st.fragment(run_every=run_every)
    def _frame() -> None:
        def go(delta: int | None = None, to: int | None = None):
            ss[click_k] = True
            if ss[play_k]:                 # manual stepping pauses playback
                ss[play_k] = False
                ss[f"{key}_stop"] = True
            ss[idx_k] = to if to is not None else max(0, min(n_steps - 1, ss[idx_k] + delta))

        if ss.pop(f"{key}_stop", False):   # restart the page so the timer is removed
            st.rerun(scope="app")
        if ss[play_k] and not ss.pop(click_k, False):
            if ss[idx_k] < n_steps - 1:
                ss[idx_k] += 1
            else:
                ss[play_k] = False
                st.rerun(scope="app")
        else:
            ss.pop(click_k, None)

        b = st.columns([1, 1, 1, 1, 4])
        b[0].button("⏮ Reset", key=f"{key}_reset", on_click=go, kwargs={"to": 0}, width="stretch")
        b[1].button("◀ Step", key=f"{key}_prev", on_click=go, kwargs={"delta": -1}, width="stretch")
        b[2].button("Step ▶", key=f"{key}_next", on_click=go, kwargs={"delta": 1}, width="stretch")
        b[3].button("End ⏭", key=f"{key}_end", on_click=go, kwargs={"to": n_steps - 1}, width="stretch")
        b[4].markdown(f"<div style='padding-top:.45rem;color:#5f6368'>{unit} <b>{ss[idx_k] + offset}</b>"
                      f" of {n_steps - 1 + offset}"
                      + (" · playing" if ss[play_k] else "") + "</div>", unsafe_allow_html=True)
        render(ss[idx_k])

    _frame()
