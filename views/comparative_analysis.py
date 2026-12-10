"""Page 5 – Comparative Analysis (the core results page)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from components.dashboard_layout import conclusion_box, explain, page_header, section, show
from components.metric_cards import Metric, metric_row
from simulation.experiment_runner import BUDGET_MODES, describe_layout, run_experiment
from simulation.metrics import generate_conclusion, statistical_tests, summarize
from simulation.presets import PRESETS, estimate_seconds, preset_config
from utils.export import save_experiment, to_csv_bytes
from utils.helpers import add_experiment
from visualization.charts import (convergence_band_figure, convergence_runs_figure, distribution_figure,
                                  metric_bars_figure, per_run_figure, runtime_figure, scaling_figure)
from visualization.route_visualizer import compare_routes_figure
from visualization.style import ACO_DARK, GA_DARK, REFERENCE_COLOR

page_header("Comparative Analysis",
            "ACO and GA on identical instances, matched budgets and seeded repeated trials. The conclusion below is "
            "generated from the measured results every time an experiment is run – no values are hard-coded.")

ss = st.session_state
exps = ss.get("experiments", [])

if not exps:
    st.info("No experiment has been run in this session yet. Run a preset below, or design your own in the "
            "**Experiment Manager**.")
    c1, c2 = st.columns([2, 1])
    key = c1.selectbox("Preset", list(PRESETS), format_func=lambda k: PRESETS[k][0], index=1)
    cfg = preset_config(key)
    c2.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    if c2.button("▶ Run comparison", type="primary", width="stretch"):
        bar = st.progress(0.0, text="Starting…")
        res = run_experiment(cfg, progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
        bar.empty()
        add_experiment(res)
        try:
            save_experiment(res)
        except OSError:
            pass
        st.rerun()
    st.caption(f"{cfg.budget_note()} · estimated ≈ {estimate_seconds(cfg):.0f} s")
    st.page_link("views/experiment_manager.py", label="Open the Experiment Manager", icon=":material/science:")
    st.stop()

# --------------------------------------------------------------------------- #
labels = [f"{i + 1}. {e.label} · {e.created}" for i, e in enumerate(exps)]
c1, c2 = st.columns([2, 1.2])
idx = c1.selectbox("Experiment", range(len(exps)), index=ss.get("active_experiment") or len(exps) - 1,
                   format_func=lambda i: labels[i])
ss.active_experiment = idx
exp = exps[idx]
cfg = exp.config
runs = exp.runs
summ = summarize(runs)
tests = statistical_tests(runs)
sizes = sorted(runs.n_cities.unique())
n = c2.segmented_control("City count", sizes, default=sizes[-1] if len(sizes) else None, key=f"cmp_n_{idx}") \
    or sizes[-1]

with st.expander("Experimental settings (fair-comparison protocol)", expanded=False):
    a, g = cfg.budgeted_params(cfg.base_seed)
    st.markdown(f"""
- **Instances:** {', '.join(str(s) for s in sizes)} cities · {describe_layout(cfg.layout) if cfg.custom_coords is None else 'custom layout'} · instance seed {cfg.instance_seed}. Both algorithms receive the *same* instance object.
- **Repetitions:** {cfg.n_runs} independent runs per algorithm and size; run *r* uses seed {cfg.base_seed} + r for both algorithms.
- **Budget mode:** {BUDGET_MODES[cfg.budget_mode]} – {cfg.budget_note()}.
- **ACO:** {a.variant}, m = {a.n_ants}, α = {a.alpha:g}, β = {a.beta:g}, ρ = {a.rho:g}, Q = {a.q:g}{'' if cfg.budget_mode == 'time' else f', {a.n_iterations} iterations'}.
- **GA:** population {g.population_size}, {g.crossover} crossover @ {g.crossover_rate:g}, {g.mutation} mutation @ {g.mutation_rate:g}, {g.selection}{f' (k = {g.tournament_size})' if g.selection == 'tournament' else ''}, elitism {g.elitism}{', NN-seeded' if g.seed_nearest_neighbor else ''}{'' if cfg.budget_mode == 'time' else f', {g.n_generations} generations'}.
- **Best known values:** """ + "; ".join(f"{k} cities = {v[0]:,.2f} ({v[1]})" for k, v in exp.best_known.items()) + f"""
- **Execution:** runs are sequential on this machine; total wall time {exp.wall_time_s:.1f} s. Execution time (seconds) and iteration counts are reported separately.
""")

# --------------------------------------------------------------------------- #
concl = generate_conclusion(runs, cfg.budget_note(), cfg.budget_mode)
section("Automatic experimental conclusion", "generated from this experiment's results")
conclusion_box(concl["headline"], concl["bullets"])

s = summ[summ.n_cities == n].set_index("algorithm")
A, G = s.loc["ACO"], s.loc["GA"]
bk = exp.best_known[n][0]
section(f"Key metrics · {n} cities", f"{int(A['runs'])} runs each · best known {bk:,.2f}")
metric_row([
    Metric("ACO best distance", f"{A['best']:,.2f}", f"gap {100 * (A['best'] / bk - 1):.2f}%", "aco"),
    Metric("GA best distance", f"{G['best']:,.2f}", f"gap {100 * (G['best'] / bk - 1):.2f}%", "ga"),
    Metric("ACO average ± σ", f"{A['mean']:,.1f}", f"σ = {A['std']:.2f} · CV {A['cv_pct']:.2f}%", "aco"),
    Metric("GA average ± σ", f"{G['mean']:,.1f}", f"σ = {G['std']:.2f} · CV {G['cv_pct']:.2f}%", "ga"),
], columns=4)
metric_row([
    Metric("ACO execution time", f"{A['mean_runtime_s']:.3f} s", f"{A['mean_evaluations']:,.0f} tours / run", "aco"),
    Metric("GA execution time", f"{G['mean_runtime_s']:.3f} s", f"{G['mean_evaluations']:,.0f} tours / run", "ga"),
    Metric("ACO convergence", f"{A['mean_evals_to_best']:,.0f} evals",
           f"to its final best · {100 * A['target_reach_rate']:.0f}% reach ≤1% gap", "aco"),
    Metric("GA convergence", f"{G['mean_evals_to_best']:,.0f} evals",
           f"to its final best · {100 * G['target_reach_rate']:.0f}% reach ≤1% gap", "ga"),
], columns=4)
t = tests[tests.n_cities == n]
if len(t):
    t = t.iloc[0]
    p_txt = "n/a" if pd.isna(t.mann_whitney_p) else f"{t.mann_whitney_p:.4f}"
    metric_row([
        Metric("ACO success rate", f"{100 * A['success_rate']:.0f}%", "runs within 1% of best known", "aco"),
        Metric("GA success rate", f"{100 * G['success_rate']:.0f}%", "runs within 1% of best known", "ga"),
        Metric("Mann–Whitney U p-value", p_txt, "significant at α = 0.05" if t.significant else "not significant"),
        Metric("Effect size A₁₂ (ACO shorter)", f"{t.a12_aco_better:.2f}", f"{t.effect_size} · 0.5 = no difference"),
    ], columns=4)

# --------------------------------------------------------------------------- #
section("1 · Route distance comparison", "best, average (± σ) and worst over all runs")
c1, c2 = st.columns(2)
with c1:
    show(metric_bars_figure(summ, n, bk))
with c2:
    show(distribution_figure(runs, n))
    st.caption("7 · Route quality distribution – every dot is one run; box = quartiles, dashed = mean.")

section("2–3 · Convergence", "best tour so far vs computational effort")
x_key = st.segmented_control("x-axis", ["evaluations", "iteration", "elapsed"], default="evaluations",
                             format_func={"evaluations": "Tour evaluations (fair budget)",
                                          "iteration": "Iterations / generations",
                                          "elapsed": "Wall-clock time"}.get, key="cmp_x") or "evaluations"
all_y = np.concatenate([np.concatenate([c["best_so_far"] for c in exp.curves[(a, n)]]) for a in ("ACO", "GA")])
yr = [float(np.min(all_y)) * 0.98, float(np.percentile(all_y, 97)) * 1.02]
show(convergence_band_figure(exp.curves, n, x_key, bk, title="Both algorithms · mean with min–max band"))
c1, c2 = st.columns(2)
with c1:
    show(convergence_runs_figure(exp.curves, "ACO", n, x_key, bk, yr))
with c2:
    show(convergence_runs_figure(exp.curves, "GA", n, x_key, bk, yr))
explain("Iterations are <b>not</b> a fair unit on their own: one ACO iteration evaluates m tours while one GA "
        "generation evaluates (population − elites) tours. Use <b>tour evaluations</b> to compare search efficiency and "
        "<b>wall-clock time</b> to compare practical speed.")

section("4–5 · Execution time and repeated trials")
c1, c2 = st.columns(2)
with c1:
    show(runtime_figure(runs, n))
    st.caption("Execution time per run (seconds). In equal-time mode both are ≈ the time budget by design.")
with c2:
    show(per_run_figure(runs, n))
    st.caption("Average performance across repeated trials – each point is one seeded run; dashed lines are means.")

section("6 · Performance across city counts")
if len(sizes) > 1:
    c1, c2 = st.columns(2)
    with c1:
        show(scaling_figure(summ, "mean_gap_pct"))
    with c2:
        show(scaling_figure(summ, "mean_runtime_s"))
    c1, c2 = st.columns(2)
    with c1:
        show(scaling_figure(summ, "cv_pct"))
        st.caption("Consistency: coefficient of variation of the final tour length (lower = more consistent).")
    with c2:
        show(scaling_figure(summ, "success_rate"))
        st.caption("Share of runs whose best tour is within 1% of the best known value.")
else:
    st.info("This experiment used a single city count. Select several city counts in the Experiment Manager to see "
            "how performance changes with problem size.")

section("8 · Best route comparison", f"{n} cities · best tour found by each algorithm across all runs")
routes = {f"ACO (run {exp.best_tours[('ACO', n)][2] + 1})": (exp.best_tours[("ACO", n)][0], ACO_DARK),
          f"GA (run {exp.best_tours[('GA', n)][2] + 1})": (exp.best_tours[("GA", n)][0], GA_DARK)}
ref = exp.references[n]
if ref.tour is not None:
    routes["Reference" + (" (optimal)" if ref.is_optimal else " (2-opt)")] = (ref.tour, REFERENCE_COLOR)
show(compare_routes_figure(exp.instances[n], routes))

section("Summary tables")
cols = ["n_cities", "algorithm", "runs", "best", "mean", "median", "worst", "std", "cv_pct", "mean_gap_pct",
        "success_rate", "mean_runtime_s", "mean_iterations", "mean_evaluations", "mean_evals_to_best",
        "mean_evals_to_target", "mean_improvement_pct"]
st.dataframe(summ[cols].round(4), hide_index=True, width="stretch")
st.markdown("**Statistical tests** (two-sided Mann–Whitney U on final tour lengths; Vargha–Delaney A₁₂ = probability "
            "that a random ACO run beats a random GA run)")
st.dataframe(tests.round(4), hide_index=True, width="stretch")
c1, c2, c3 = st.columns(3)
c1.download_button("⬇ Run-level results (CSV)", to_csv_bytes(runs), f"{exp.label}_runs.csv", "text/csv",
                   width="stretch")
c2.download_button("⬇ Summary statistics (CSV)", to_csv_bytes(summ), f"{exp.label}_summary.csv", "text/csv",
                   width="stretch")
c3.download_button("⬇ Convergence curves (CSV)", to_csv_bytes(exp.curves_frame()), f"{exp.label}_curves.csv",
                   "text/csv", width="stretch")
