"""Page 6 – Experiment Manager."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from components.dashboard_layout import explain, page_header, section, show
from components.param_forms import aco_inputs, ga_inputs
from simulation.experiment_runner import BUDGET_MODES, ExperimentConfig, run_experiment
from simulation.metrics import summarize
from simulation.presets import PRESETS, estimate_seconds, preset_config
from simulation.tsp import LAYOUTS, SUPPORTED_CITY_COUNTS
from utils.export import config_json, save_experiment, saved_runs_files, to_csv_bytes
from utils.helpers import add_experiment, get_instance
from visualization.charts import experiments_comparison_figure

page_header("Experiment Manager",
            "Design controlled experiments: choose instances, repetitions, seeds, the budget-matching rule and every "
            "algorithm parameter. Results are stored in this session, saved to the <code>results/</code> folder and "
            "can be downloaded as CSV.")

ss = st.session_state
WIDGET_PREFIXES = ("em_", "ema_", "emg_")
if "em_cfg" not in ss:
    ss.em_cfg = preset_config("balanced")

# --------------------------------------------------------------------------- #
section("1 · Start from a preset", "presets set conditions only – outcomes come from the runs")
c1, c2 = st.columns([3, 1])
preset = c1.selectbox("Preset", list(PRESETS), format_func=lambda k: PRESETS[k][0], label_visibility="collapsed")
if c2.button("Load preset", width="stretch"):
    ss.em_cfg = preset_config(preset)
    for k in [k for k in ss if isinstance(k, str) and k.startswith(WIDGET_PREFIXES)]:
        del ss[k]
    st.rerun()

d: ExperimentConfig = ss.em_cfg

section("2 · Configure")
with st.container(border=True):
    c1, c2, c3, c4 = st.columns([1.4, 1.6, 1, 1])
    label = c1.text_input("Experiment label", d.label, key="em_label")
    use_shared = c2.toggle("Use the shared instance (Problem Generator)", value=d.custom_coords is not None,
                           key="em_shared")
    runs = c3.number_input("Independent runs", 1, 100, int(d.n_runs), 1, key="em_runs")
    base_seed = c4.number_input("Base random seed", 0, 10_000_000, int(d.base_seed), 1, key="em_bseed",
                                help="Run r of both algorithms uses seed = base seed + r.")
    c1, c2, c3 = st.columns([1.6, 1.2, 1])
    if use_shared:
        inst = get_instance()
        c1.markdown(f"<div style='padding-top:1.9rem'><span class='pill'>{inst.describe()}</span></div>",
                    unsafe_allow_html=True)
        sizes, layout, iseed = (inst.n,), inst.layout, inst.seed or 0
    else:
        sizes = c1.multiselect("City counts", SUPPORTED_CITY_COUNTS,
                               default=[s for s in d.city_counts if s in SUPPORTED_CITY_COUNTS] or [20], key="em_sizes")
        layout = c2.selectbox("Layout", [k for k in LAYOUTS if k != "custom"], format_func=LAYOUTS.get,
                              index=[k for k in LAYOUTS if k != "custom"].index(d.layout) if d.layout in LAYOUTS
                              and d.layout != "custom" else 0, key="em_layout")
        iseed = c3.number_input("Instance seed", 0, 10_000_000, int(d.instance_seed), 1, key="em_iseed")

    c1, c2, c3 = st.columns([1.6, 1.2, 1])
    mode = c1.radio("Budget matching", list(BUDGET_MODES), format_func=BUDGET_MODES.get, horizontal=True,
                    index=list(BUDGET_MODES).index(d.budget_mode), key="em_mode")
    budget, tbudget = d.evaluation_budget, d.time_budget_s
    if mode == "evaluations":
        budget = c2.number_input("Tour evaluations per run", 200, 500_000, int(d.evaluation_budget), 1000,
                                 key="em_budget")
    elif mode == "time":
        tbudget = c2.number_input("Seconds per run", 0.05, 30.0, float(d.time_budget_s), 0.05, key="em_time")
    tol = c3.number_input("Success / target tolerance (%)", 0.0, 20.0, float(d.target_tol_pct), 0.5, key="em_tol")

    st.markdown("**Ant Colony Optimization parameters**")
    aco = aco_inputs(d.aco, "ema", show_budget=mode == "manual", show_seed=False, max_iter=5000)
    st.markdown("**Genetic Algorithm parameters**")
    ga = ga_inputs(d.ga, "emg", show_budget=mode == "manual", show_seed=False, max_gen=10_000)

cfg = ExperimentConfig(
    label=label or "Experiment", city_counts=tuple(int(s) for s in sizes), layout=layout,
    instance_seed=int(iseed), n_runs=int(runs), base_seed=int(base_seed), budget_mode=mode,
    evaluation_budget=int(budget), time_budget_s=float(tbudget), aco=aco, ga=ga, target_tol_pct=float(tol),
    custom_coords=get_instance().coords.tolist() if use_shared else None,
    custom_meta=dict(name=get_instance().name, layout=get_instance().layout, seed=get_instance().seed,
                     known_optimum=get_instance().known_optimum,
                     optimum_source=get_instance().optimum_source) if use_shared else None,
)
ss.em_cfg = cfg

valid = len(cfg.city_counts) > 0
est = estimate_seconds(cfg) if valid else 0
c1, c2 = st.columns([1, 3])
go = c1.button("▶ Run experiment", type="primary", disabled=not valid, width="stretch")
c2.markdown(f"<div style='padding-top:.5rem;color:#5f6368'>{cfg.budget_note() if valid else 'Select at least one city count.'}"
            f"{f' · estimated ≈ {est:.0f} s' if valid else ''}</div>", unsafe_allow_html=True)

if go:
    bar = st.progress(0.0, text="Starting…")
    res = run_experiment(cfg, progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
    bar.empty()
    add_experiment(res)
    try:
        paths = save_experiment(res)
        st.success(f"Finished {len(res.runs)} runs in {res.wall_time_s:.1f} s. Saved to `results/{paths['runs'].name}`.")
    except OSError as exc:
        st.warning(f"Finished, but could not save to disk: {exc}")

# --------------------------------------------------------------------------- #
exps = ss.get("experiments", [])
section("3 · Results", f"{len(exps)} experiment(s) in this session")
if not exps:
    st.info("Run an experiment to see results here.")
else:
    labels = [f"{i + 1}. {e.label} · {e.created}" for i, e in enumerate(exps)]
    i = st.selectbox("Show experiment", range(len(exps)), index=len(exps) - 1, format_func=lambda k: labels[k],
                     key="em_show")
    exp = exps[i]
    summ = summarize(exp.runs)
    st.caption(exp.config.budget_note())
    st.dataframe(summ[["n_cities", "algorithm", "runs", "best", "mean", "worst", "std", "mean_gap_pct",
                       "success_rate", "mean_runtime_s", "mean_evaluations", "mean_evals_to_best"]].round(4),
                 hide_index=True, width="stretch")
    with st.expander(f"All {len(exp.runs)} individual runs"):
        st.dataframe(exp.runs.round(4), hide_index=True, width="stretch", height=360)
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("⬇ Runs (CSV)", to_csv_bytes(exp.runs), f"{exp.label}_runs.csv", "text/csv", width="stretch")
    c2.download_button("⬇ Summary (CSV)", to_csv_bytes(summ), f"{exp.label}_summary.csv", "text/csv", width="stretch")
    c3.download_button("⬇ Curves (CSV)", to_csv_bytes(exp.curves_frame()), f"{exp.label}_curves.csv", "text/csv",
                       width="stretch")
    c4.download_button("⬇ Configuration (JSON)", config_json(exp).encode(), f"{exp.label}_config.json",
                       "application/json", width="stretch")
    if st.button("Open in Comparative Analysis →"):
        ss.active_experiment = i
        st.switch_page("views/comparative_analysis.py")

    section("4 · Compare configurations")
    if len(exps) < 2:
        st.caption("Run at least two experiments (e.g. different budgets or parameters) to compare them here.")
    else:
        chosen = st.multiselect("Experiments", range(len(exps)), default=list(range(len(exps)))[-4:],
                                format_func=lambda k: labels[k], key="em_cmp")
        if chosen:
            rows = []
            for k in chosen:
                s = summarize(exps[k].runs)
                s.insert(0, "experiment", f"{k + 1}. {exps[k].label}")
                rows.append(s)
            table = pd.concat(rows, ignore_index=True)
            common = sorted(set.intersection(*[set(exps[k].runs.n_cities.unique()) for k in chosen]))
            if common:
                c1, c2 = st.columns([1, 2])
                n_sel = c1.selectbox("City count", common, index=len(common) - 1, key="em_cmp_n")
                metric = c2.segmented_control("Metric", ["mean_gap_pct", "mean", "std", "mean_runtime_s", "success_rate"],
                                              default="mean_gap_pct", key="em_cmp_metric",
                                              format_func={"mean_gap_pct": "Mean gap %", "mean": "Mean length",
                                                           "std": "Std. dev.", "mean_runtime_s": "Runtime (s)",
                                                           "success_rate": "Success rate"}.get) or "mean_gap_pct"
                sub = table[table.n_cities == n_sel]
                show(experiments_comparison_figure(sub, metric, metric.replace("_", " ")))
            else:
                st.caption("The selected experiments share no city count; showing the table only.")
            st.dataframe(table[["experiment", "n_cities", "algorithm", "mean", "std", "mean_gap_pct", "success_rate",
                                "mean_runtime_s", "mean_evaluations"]].round(4), hide_index=True, width="stretch")
            st.download_button("⬇ Comparison table (CSV)", to_csv_bytes(table), "experiment_comparison.csv", "text/csv")

    section("5 · Reset")
    c1, c2 = st.columns([1, 3])
    confirm = c2.checkbox("I understand this clears all experiments from this session (saved CSV files are kept).")
    if c1.button("🗑 Reset experiments", disabled=not confirm, width="stretch"):
        ss.experiments = []
        ss.active_experiment = None
        st.rerun()

# --------------------------------------------------------------------------- #
section("Methodology")
explain("""
<b>Identical problems.</b> For each city count one instance is generated from the instance seed; ACO and GA receive the
same object (same coordinates, same distance matrix).<br>
<b>Controlled randomness.</b> Run <i>r</i> of both algorithms uses seed <i>base seed + r</i>, so every experiment is exactly
reproducible.<br>
<b>Comparable budgets.</b> The default matches the number of complete tours evaluated: ACO uses ants × iterations, GA uses
population + generations × (population − elites). Alternatively both get the same wall-clock time, or you set budgets
manually (they are then reported, not equalised).<br>
<b>Ground truth.</b> ≤ 13 cities: exact optimum by Held–Karp dynamic programming. Circle and even-grid layouts: optimum
known by construction. Otherwise the best known value is the better of a 2-opt multistart reference and the best tour any
run found – it is labelled heuristic and never claimed to be optimal; a 1-tree lower bound is shown on the generator page.<br>
<b>Statistics.</b> Final tour lengths are compared with a two-sided Mann–Whitney U test (no normality assumption) and the
Vargha–Delaney A₁₂ effect size. With fewer than ~10 runs, tests have little power – treat verdicts as preliminary.
""")
with st.expander("Metric definitions"):
    st.markdown("""
| Metric | Definition |
|---|---|
| **Best / average / worst distance** | min / mean / max of the final best tour length over the independent runs |
| **Standard deviation (σ), CV** | spread of final tour lengths; CV = σ / mean – lower means more consistent |
| **Gap to best known** | 100 · (L − L\\*) / L\\*, with L\\* the optimum or best-known value |
| **Success rate** | share of runs with gap ≤ tolerance (default 1 %) |
| **Execution time** | wall-clock seconds per run, measured with `time.perf_counter` |
| **Iterations** | ACO iterations or GA generations actually performed |
| **Evaluations** | number of complete tours whose length was computed |
| **Convergence speed** | evaluations (and time) until the run first reached its final best; and until it first came within the tolerance of the best known value |
| **Improvement** | 100 · (initial − final) / initial, initial = best tour of the first ACO iteration / initial GA population |
| **GA diversity** | 1 − mean fraction of edges shared by two chromosomes |
| **ACO λ-branching factor** | mean number of edges per city with τ > τ_min + 0.05·(τ_max − τ_min) – pheromone convergence |
""")

files = saved_runs_files()
if files:
    with st.expander(f"Saved result files in results/ ({len(files)})"):
        for f in files[:20]:
            st.markdown(f"- `{f.name}` · {f.stat().st_size / 1024:.1f} KB")
