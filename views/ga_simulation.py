"""Page 4 – Genetic Algorithm simulation."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from algorithms.genetic_algorithm import CROSSOVERS, MUTATIONS, SELECTIONS
from components.dashboard_layout import explain, page_header, section, show, steps_list, view_switcher
from components.metric_cards import Metric, metric_row
from components.param_forms import ga_inputs
from components.player import step_player
from utils.helpers import fmt_pct, gap_pct, get_instance, get_reference, run_cached
from visualization.charts import operator_activity_figure, run_convergence_figure, single_series_figure
from visualization.live_animation import ga_live_html, show_live
from visualization.ga_animation import (chromosome_figure, evolution_figure, operator_routes_figure,
                                        population_grid_figure, tournament_figure)
from visualization.style import GA_COLOR, GA_DARK, TEXT_2, base_layout, rgba

FRAME_SPEEDS = {"Slow": 700, "Normal": 350, "Fast": 150, "Very fast": 60}

page_header("Genetic Algorithm Simulation",
            "Watch a population of candidate tours evolve on the shared TSP instance. Tournaments, crossover cut "
            "points and mutations shown here are the real operations performed during the run.",
            eyebrow="Comparison algorithm · GA")

inst = get_instance()
ref = get_reference(inst)
ss = st.session_state

with st.form("ga_form"):
    st.markdown(f"**Parameters** &nbsp; <span class='pill ga'>instance: {inst.describe()}</span>",
                unsafe_allow_html=True)
    params = ga_inputs(ss.ga_params, "gap", max_gen=1000, max_pop=300)
    submitted = st.form_submit_button("▶ Run GA", type="primary")
if submitted:
    ss.ga_params = params
    for k in [k for k in ss if k.startswith("ga_insp")]:
        del ss[k]

res = run_cached("GA", inst, ss.ga_params)
H, S, p, logs = res.history, res.snapshots, res.params, res.op_logs
G = res.n_iterations
first_best = int(np.argmax(H["best_so_far"] <= res.best_length + 1e-9))

metric_row([
    Metric("Best tour length", f"{res.best_length:,.2f}", f"found in generation {first_best}", "ga"),
    Metric("Gap to best known", fmt_pct(gap_pct(res.best_length, ref)),
           ("optimal " if ref.is_optimal else "reference ") + f"{ref.length:,.1f}", "ref"),
    Metric("Generations × population", f"{G} × {p.population_size}", f"{res.evaluations:,} tour evaluations"),
    Metric("Execution time", f"{res.runtime_s:.3f} s", f"{1000 * res.runtime_s / max(G, 1):.2f} ms per generation"),
    Metric("Final diversity", f"{H['diversity'][-1]:.2f}", f"initial {H['diversity'][0]:.2f} (edge-based)"),
])

view = view_switcher("ga view", ["✨ Live evolution", "🎬 Evolution", "🧬 Genetic operators", "👥 Population",
                                 "📈 Convergence & diversity", "📘 How GA works"], "ga_view")

if view == "✨ Live evolution":
    frames = (st.slider("Generations replayed", 2, min(150, G + 1), min(80, G + 1), key="ga_live_frames")
              if G > 2 else G + 1)
    show_live(ga_live_html(inst, res, frames))
    explain("<b>Smooth live replay of the recorded run.</b> Faint blue routes are a fixed sample of chromosomes. They "
            "cross-fade from generation to generation as selection, crossover and mutation reshape the population. When "
            "the best-so-far tour (dark blue) improves, the edges that changed flash violet. On the right, every "
            "chromosome's length slides to its new value (diamonds = elites). Space = play/pause, ← / → = step.")

elif view == "🎬 Evolution":
    c1, c2, _ = st.columns([1, 1, 2])
    speed = c1.select_slider("Animation speed", list(FRAME_SPEEDS), value="Normal", key="ga_evo_speed")
    frames = c2.slider("Frames", 10, min(120, G + 1), min(60, G + 1), key="ga_evo_frames") if G > 10 else G + 1
    show(evolution_figure(inst, res, frames, FRAME_SPEEDS[speed]))
    explain("<b>How to read it:</b> left, faint blue lines are a fixed sample of chromosomes (complete tours) in the "
            "population; the dark blue line is the best tour found so far and the dashed grey line the best of the "
            "current generation. Right, every chromosome is plotted by its tour length, sorted; diamonds mark elites "
            "copied unchanged into the next generation and the dotted line is the population mean. As selection "
            "pressure acts, the cloud of routes collapses onto similar tours and diversity falls.")

elif view == "🧬 Genetic operators":
    st.caption("Step through generations; for each one, pick one of the recorded offspring to see exactly how it was "
               "created.")

    def render(gi: int) -> None:
        g = gi + 1                             # operator logs exist for generations 1..G
        entries = logs[g - 1]
        lens_prev = S["lengths"][g - 1]
        metric_row([
            Metric("Generation", f"{g} / {G}", accent="ga"),
            Metric("Population size", str(p.population_size), f"{p.elitism} elites + {p.offspring_per_generation} offspring"),
            Metric("Best fitness (length)", f"{H['gen_best'][g]:,.1f}", f"best so far {H['best_so_far'][g]:,.1f}", "ga"),
            Metric("Average fitness", f"{H['gen_mean'][g]:,.1f}", f"previous {H['gen_mean'][g - 1]:,.1f}"),
            Metric("Mutation activity", f"{H['mutations'][g]}", f"{H['crossovers'][g]} crossovers this generation"),
            Metric("Diversity", f"{H['diversity'][g]:.2f}", f"unique tours {100 * H['unique_ratio'][g]:.0f}%"),
        ], columns=6)
        first_cx = next((i for i, e_ in enumerate(entries) if e_["crossover"]), 0)
        k = st.radio("Offspring (recorded operations)", list(range(len(entries))), horizontal=True,
                     index=first_cx, key=f"ga_insp_child_{g}",
                     format_func=lambda i: f"Child {i + 1}" + ("" if entries[i]["crossover"] else " (no crossover)"))
        e = entries[k]
        a, b = e["cut"]
        tf = tournament_figure(e, lens_prev)
        if tf is not None:
            c1, c2 = st.columns([1.2, 1])
            with c1:
                show(tf, key="ga_insp_tour")
            with c2:
                ca, cb = e["contestants"]
                explain(f"<b>① Selection ({SELECTIONS[p.selection]}, k = {p.tournament_size}).</b> "
                        f"Chromosomes {', '.join('#' + str(i) for i in ca)} competed; "
                        f"<b>#{e['parent_idx'][0]}</b> won with the shortest tour ({e['parent_len'][0]:,.1f}) and "
                        f"became parent A. A second tournament among {', '.join('#' + str(i) for i in cb)} picked "
                        f"<b>#{e['parent_idx'][1]}</b> ({e['parent_len'][1]:,.1f}) as parent B.")
        else:
            explain(f"<b>① Selection ({SELECTIONS[p.selection]}).</b> Parents #{e['parent_idx'][0]} "
                    f"(length {e['parent_len'][0]:,.1f}) and #{e['parent_idx'][1]} ({e['parent_len'][1]:,.1f}) were "
                    "drawn with probability favouring shorter tours.")
        show(chromosome_figure(e), key="ga_insp_chrom")
        if e["crossover"]:
            if p.crossover == "OX":
                cx_txt = (f"<b>② Ordered crossover.</b> Genes at positions {a}–{b} (blue) were copied from parent A. "
                          "The remaining cities were filled in the order they appear in parent B (aqua), starting after "
                          "the second cut and skipping cities already present – so the child is always a valid tour.")
            else:
                cx_txt = (f"<b>② Partially mapped crossover.</b> Positions {a}–{b} were copied from parent A (blue); "
                          "other positions take parent B's city (aqua), following the segment's mapping whenever that "
                          "city is already used – no duplicates, no missing cities.")
        else:
            cx_txt = (f"<b>② No crossover</b> (probability {1 - p.crossover_rate:.0%}): the child is a copy of parent A.")
        if e["mutation"] is not None:
            i, j = e["mutation"]
            mt = (f"reversed the segment between positions {i} and {j}" if p.mutation == "inversion"
                  else f"swapped the cities at positions {i} and {j}")
            mut_txt = f"<b>③ {MUTATIONS[p.mutation]}</b> {mt} (violet)."
        else:
            mut_txt = f"<b>③ No mutation</b> this time (mutation rate {p.mutation_rate:.0%})."
        cl, (la, lb) = e["child_len"], e["parent_len"]
        verdict = ("the same length as parent A" if abs(cl - la) < 1e-9 else
                   "the same length as parent B" if abs(cl - lb) < 1e-9 else
                   "shorter than both parents" if e["child_len"] < min(e["parent_len"]) else
                   "between its parents" if e["child_len"] < max(e["parent_len"]) else "longer than both parents")
        explain(f"{cx_txt}<br>{mut_txt}<br><b>④ Evaluation.</b> The child's tour length is "
                f"<b>{e['child_len']:,.1f}</b> – {verdict}. Whether it survives depends on future selection; "
                f"the {p.elitism} best chromosomes are always kept (elitism).")
        show(operator_routes_figure(inst, e), key="ga_insp_routes")

    step_player("ga_insp", G, render, unit="Generation")

elif view == "👥 Population":
    g = st.slider("Generation", 0, G, G, key="ga_pop_g")
    pop, lens = S["population"][g], S["lengths"][g]
    c1, c2 = st.columns([1.5, 1])
    with c1:
        show(population_grid_figure(inst, pop, lens, p.elitism))
        st.caption("The 12 best chromosomes of this generation (dark blue = elite).")
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=S["lengths"][0], name="Generation 0", marker_color=rgba(TEXT_2, 0.35),
                                   nbinsx=30))
        fig.add_trace(go.Histogram(x=lens, name=f"Generation {g}", marker_color=rgba(GA_COLOR, 0.75), nbinsx=30))
        base_layout(fig, height=380)
        fig.update_layout(barmode="overlay", bargap=0.05)
        fig.update_xaxes(title="tour length")
        fig.update_yaxes(title="chromosomes")
        show(fig)
        metric_row([Metric("Best", f"{lens.min():,.1f}", accent="ga"), Metric("Mean", f"{lens.mean():,.1f}"),
                    Metric("Worst", f"{lens.max():,.1f}")], columns=3)
        with st.expander("Chromosomes as city permutations"):
            order = np.argsort(lens)[:15]
            st.dataframe({"rank": np.arange(1, len(order) + 1), "length": np.round(lens[order], 2),
                          "chromosome": [" ".join(map(str, pop[i])) for i in order]}, hide_index=True,
                         width="stretch")

elif view == "📈 Convergence & diversity":
    show(run_convergence_figure(H, "GA", ref.length, x0=0))
    x = np.arange(G + 1)
    c1, c2 = st.columns(2)
    with c1:
        show(single_series_figure(x, H["diversity"], GA_DARK, "generation", "population diversity (edge-based)",
                                  "diversity", y_range=[0, 1.02]))
        st.caption("1 − mean fraction of edges shared by two chromosomes. Falling diversity = the population is "
                   "converging; near 0 means almost all chromosomes are the same tour.")
    with c2:
        show(single_series_figure(x, 100 * H["unique_ratio"], GA_COLOR, "generation", "unique chromosomes (%)",
                                  "unique", y_range=[0, 102]))
        st.caption("Share of distinct permutations in the population.")
    show(operator_activity_figure(H))

else:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        section("Algorithm steps")
        steps_list([
            "<b>Initialise</b> a population of random permutations (each chromosome is a complete, valid tour).",
            "<b>Evaluate fitness</b> – total tour length (shorter = fitter).",
            "<b>Elitism</b> – copy the best chromosomes unchanged into the next generation.",
            "<b>Select parents</b> – tournament (best of k random chromosomes), roulette (probability ∝ 1/length) "
            "or linear rank.",
            "<b>Crossover</b> – with the crossover rate, combine two parents with OX or PMX into children.",
            "<b>Mutate</b> – with the mutation rate, apply inversion (reverse a segment) or swap (exchange two cities).",
            "<b>Replace</b> – children + elites form the next generation; track the best chromosome and diversity.",
            "<b>Repeat</b> for the given number of generations.",
        ], GA_COLOR)
    with c2:
        section("Operators in plain language")
        st.markdown(f"""
- **Tournament selection** – pick k random chromosomes, the shortest tour wins. Larger k = stronger selection pressure.
- **{CROSSOVERS['OX']}** – keep a slice of parent A, fill the rest in parent B's order.
- **{CROSSOVERS['PMX']}** – keep a slice of A, place B's genes elsewhere using a position mapping.
- **Inversion mutation** – reverse a segment; for the TSP this changes only two edges (a 2-opt move).
- **Swap mutation** – exchange two cities; changes up to four edges.
- **Elitism** – guarantees the best-so-far tour is never lost.
""")
        st.latex(r"\text{fitness}(\pi) = L(\pi)=\sum_{k=1}^{n} d\big(\pi_k,\pi_{(k \bmod n)+1}\big)\;\;(\min)")
    st.caption(f"Implementation: algorithms/genetic_algorithm.py. Current run: population {p.population_size}, "
               f"{G} generations, crossover {p.crossover} @ {p.crossover_rate:g}, mutation {p.mutation} @ "
               f"{p.mutation_rate:g}, {SELECTIONS[p.selection]}"
               + (f" (k = {p.tournament_size})" if p.selection == "tournament" else "")
               + f", elitism {p.elitism}, seed {p.seed}.")
