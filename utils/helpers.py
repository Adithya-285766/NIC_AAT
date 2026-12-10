"""Session-state plumbing shared by all dashboard pages."""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import asdict

import numpy as np
import streamlit as st

from algorithms.aco import ACOParams, run_aco
from algorithms.genetic_algorithm import GAParams, run_ga
from simulation.tsp import Reference, TSPInstance, compute_reference, generate_instance

DEFAULT_INSTANCE = dict(n=20, layout="random", seed=42)
RUN_CACHE_SIZE = 4


def init_state() -> None:
    ss = st.session_state
    if "instance" not in ss:
        ss.instance = generate_instance(**DEFAULT_INSTANCE)
    ss.setdefault("aco_params", ACOParams(n_ants=20, n_iterations=100))
    ss.setdefault("ga_params", GAParams(population_size=80, n_generations=200))
    ss.setdefault("aco_cache", OrderedDict())
    ss.setdefault("ga_cache", OrderedDict())
    ss.setdefault("experiments", [])
    ss.setdefault("active_experiment", None)
    ss.setdefault("custom_points", [])


def get_instance() -> TSPInstance:
    init_state()
    return st.session_state.instance


def set_instance(inst: TSPInstance) -> None:
    st.session_state.instance = inst


@st.cache_data(show_spinner=False, max_entries=32)
def _reference(coords: np.ndarray, layout: str, known: float | None, src: str | None,
               name: str) -> Reference:
    return compute_reference(TSPInstance(coords, name, layout, None, known, src))


def get_reference(inst: TSPInstance) -> Reference:
    return _reference(np.asarray(inst.coords), inst.layout, inst.known_optimum, inst.optimum_source, inst.name)


def _key(inst: TSPInstance, params) -> tuple:
    return (inst.fingerprint, tuple(sorted(asdict(params).items())))


def _progress_cb(bar, label: str, total_hint: int):
    state = {"last": 0.0}

    def cb(i: int, total: int, best: float) -> None:
        now = time.perf_counter()
        if now - state["last"] > 0.08 or i == total:
            state["last"] = now
            bar.progress(min(i / total, 1.0), text=f"{label}: {i}/{total} · best tour {best:,.1f}")
    return cb


def run_cached(algo: str, inst: TSPInstance, params, show_progress: bool = True):
    """Run (or fetch) a recorded single run for the simulation pages."""
    cache: OrderedDict = st.session_state[f"{algo.lower()}_cache"]
    key = _key(inst, params)
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    bar = st.progress(0.0, text=f"Running {algo}…") if show_progress else None
    unit = "iteration" if algo == "ACO" else "generation"
    cb = _progress_cb(bar, f"{algo} {unit}", 0) if bar else None
    if algo == "ACO":
        res = run_aco(inst, params, record_snapshots=True, progress=cb)
    else:
        res = run_ga(inst, params, record_snapshots=True, progress=cb)
    if bar:
        bar.empty()
    cache[key] = res
    while len(cache) > RUN_CACHE_SIZE:
        cache.popitem(last=False)
    return res


def latest_run(algo: str, inst: TSPInstance):
    """Most recent cached run of ``algo`` on this instance, if any."""
    cache: OrderedDict = st.session_state.get(f"{algo.lower()}_cache", OrderedDict())
    for key in reversed(cache):
        if key[0] == inst.fingerprint:
            return cache[key]
    return None


def active_experiment():
    exps = st.session_state.get("experiments", [])
    idx = st.session_state.get("active_experiment")
    if not exps:
        return None
    if idx is None or idx >= len(exps):
        idx = len(exps) - 1
    return exps[idx]


def add_experiment(result) -> None:
    st.session_state.experiments.append(result)
    st.session_state.active_experiment = len(st.session_state.experiments) - 1


def fmt_len(x: float | None) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.1f}"


def fmt_pct(x: float | None, d: int = 2) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}%"


def gap_pct(length: float, ref: Reference) -> float:
    return 100.0 * (length - ref.length) / ref.length
