"""Page 3 – Ant Colony Optimization simulation."""
from __future__ import annotations

import numpy as np
import streamlit as st

from algorithms.aco import VARIANTS
from components.dashboard_layout import explain, page_header, section, show, steps_list, view_switcher
from components.metric_cards import Metric, metric_row
from components.param_forms import aco_inputs
from components.player import step_player
from utils.helpers import fmt_pct, gap_pct, get_instance, get_reference, run_cached
from visualization.aco_animation import (colony_evolution_figure, construction_figure, iteration_snapshot_figure,
                                         pheromone_heatmap)
from visualization.charts import run_convergence_figure, single_series_figure
from visualization.live_animation import aco_live_html, show_live
from visualization.style import ACO_COLOR, ACO_DARK, TEXT_2

FRAME_SPEEDS = {"Slow": 700, "Normal": 350, "Fast": 150, "Very fast": 60}

page_header("Ant Colony Optimization Simulation",
            "Watch a colony of artificial ants solve the shared TSP instance. Every frame below is a recorded "
            "state of the real algorithm – actual ant tours, actual pheromone matrices.",
            eyebrow="Main algorithm · ACO")

inst = get_instance()
ref = get_reference(inst)
ss = st.session_state

with st.form("aco_form"):
    st.markdown(f"**Parameters** &nbsp; <span class='pill aco'>instance: {inst.describe()}</span>",
                unsafe_allow_html=True)
    params = aco_inputs(ss.aco_params, "acop", max_iter=500, max_ants=100)
    submitted = st.form_submit_button("▶ Run ACO", type="primary")
if submitted:
    ss.aco_params = params
    for k in [k for k in ss if k.startswith("aco_insp")]:
        del ss[k]

res = run_cached("ACO", inst, ss.aco_params)
H, S, p = res.history, res.snapshots, res.params
I = res.n_iterations
first_best = int(np.argmax(H["best_so_far"] <= res.best_length + 1e-9))

metric_row([
    Metric("Best tour length", f"{res.best_length:,.2f}", f"found at iteration {first_best + 1}", "aco"),
    Metric("Gap to best known", fmt_pct(gap_pct(res.best_length, ref)),
           ("optimal " if ref.is_optimal else "reference ") + f"{ref.length:,.1f}", "ref"),
    Metric("Iterations × ants", f"{I} × {p.n_ants}", f"{res.evaluations:,} tour evaluations"),
    Metric("Execution time", f"{res.runtime_s:.3f} s", f"{1000 * res.runtime_s / I:.2f} ms per iteration"),
    Metric("Improvement", f"{100 * (H['iter_best'][0] - res.best_length) / H['iter_best'][0]:.1f}%",
           f"vs first iteration best {H['iter_best'][0]:,.1f}"),
])

view = view_switcher("aco view", ["✨ Live colony", "🎬 Colony evolution", "🐜 Tour construction", "🔍 Step-by-step",
                                  "📈 Convergence & pheromone", "📘 How ACO works"], "aco_view")

if view == "✨ Live colony":
    c1, c2, _ = st.columns([1, 1, 2])
    n_ants = c1.slider("Ants drawn", 1, max(2, min(60, p.n_ants)), min(24, p.n_ants), key="aco_live_ants")
    frames = c2.slider("Iterations replayed", 2, min(150, I), min(80, I), key="aco_live_frames") if I > 2 else I
    show_live(aco_live_html(inst, res, frames, n_ants))
    explain("<b>Smooth live replay of the recorded run.</b> Each iteration plays in three phases: the ants 🐜 walk the "
            "exact tours they built (the dashed grey trail is the iteration's best ant), then every pheromone trail "
            "fades by (1 − ρ) during <b>evaporation</b>, then trails on short tours thicken during "
            "<b>reinforcement</b>. A new best tour (dark orange) glows when it is found. "
            "Space = play/pause, ← / → = step.")

elif view == "🎬 Colony evolution":
    c1, c2, _ = st.columns([1, 1, 2])
    speed = c1.select_slider("Animation speed", list(FRAME_SPEEDS), value="Normal", key="aco_evo_speed")
    frames = c2.slider("Frames", 10, min(120, I), min(60, I), key="aco_evo_frames") if I > 10 else I
    show(colony_evolution_figure(inst, res, frames, FRAME_SPEEDS[speed]))
    explain("<b>How to read it:</b> orange edges are pheromone trails – thicker and darker means more pheromone. "
            "The dark orange line is the best tour found so far, the dashed grey line the best tour of the current "
            "iteration. Over time evaporation removes pheromone from unused edges while reinforcement concentrates "
            "it on short tours, so the colony's search narrows (the λ-branching factor in the title falls towards 2, "
            "i.e. about two strong edges per city). Use ▶ Play / ⏸ Pause / ⏮ Reset or drag the slider to step.")

elif view == "🐜 Tour construction":
    c1, c2, _ = st.columns([2, 1, 1])
    t = c1.slider("Iteration to replay", 1, I, min(5, I), key="aco_con_iter",
                  help="Iteration 1 starts from uniform pheromone τ₀; later iterations show learned trails.") - 1
    speed = c2.select_slider("Animation speed", list(FRAME_SPEEDS), value="Normal", key="aco_con_speed")
    show(construction_figure(inst, res, t, FRAME_SPEEDS[speed]))
    steps_list([
        "<b>Start:</b> every ant 🐜 is placed on a random city.",
        f"<b>Construct:</b> at each step an ant picks an unvisited city j with probability "
        f"∝ τ(i,j)<sup>{p.alpha:g}</sup> · (1/d(i,j))<sup>{p.beta:g}</sup> – a roulette-wheel draw, so good edges "
        "are likely but not certain.",
        "<b>Return:</b> after n − 1 moves the ant closes the tour back to its start city.",
        f"<b>Evaporate:</b> all pheromone is multiplied by (1 − ρ) = {1 - p.rho:.2f}, so the colony forgets.",
        "<b>Reinforce:</b> ants deposit Q/L on the edges of their tours – shorter tours deposit more. "
        "The highlighted tour is the best ant of this iteration.",
    ], ACO_COLOR)

elif view == "🔍 Step-by-step":
    st.caption("Step through the recorded run one iteration at a time, or press Play to advance automatically.")

    def render(t: int) -> None:
        lens = S["lengths"][t]
        ib = int(np.argmin(lens))
        metric_row([
            Metric("Iteration", f"{t + 1} / {I}", accent="aco"),
            Metric("Current route", f"{lens[ib]:,.1f}", f"best ant · colony mean {lens.mean():,.1f}", "aco"),
            Metric("Best route distance", f"{H['best_so_far'][t]:,.1f}", f"gap {gap_pct(H['best_so_far'][t], ref):.2f}%"),
            Metric("Pheromone evaporated", f"{H['evaporated'][t]:.3g}", f"deposited {H['deposited'][t]:.3g}"),
            Metric("λ-branching factor", f"{H['branching'][t]:.2f}", f"ant-tour diversity {H['diversity'][t]:.2f}"),
        ])
        c1, c2 = st.columns([1.15, 1])
        with c1:
            show(iteration_snapshot_figure(inst, res, t), key="aco_insp_map")
        with c2:
            show(run_convergence_figure(H, "ACO", ref.length, marker_at=t + 1, height=300), key="aco_insp_conv")
            improved = t == 0 or H["best_so_far"][t] < H["best_so_far"][t - 1] - 1e-9
            explain(f"In iteration <b>{t + 1}</b>, {p.n_ants} ants built complete tours. The best ant's tour has "
                    f"length <b>{lens[ib]:,.1f}</b>; the worst {lens.max():,.1f}. "
                    + ("<b>This is a new best-so-far tour.</b> " if improved else
                       f"The best-so-far tour ({H['best_so_far'][t]:,.1f}) did not change. ")
                    + f"Evaporation removed {H['evaporated'][t]:.3g} units of pheromone; reinforcement added "
                    f"{H['deposited'][t]:.3g}, concentrated on the edges of short tours.")

    step_player("aco_insp", I, render, unit="Iteration")

elif view == "📈 Convergence & pheromone":
    show(run_convergence_figure(H, "ACO", ref.length))
    c1, c2 = st.columns(2)
    x = np.arange(1, I + 1)
    with c1:
        show(single_series_figure(x, H["branching"], ACO_DARK, "iteration", "λ-branching factor (λ = 0.05)",
                                  "branching"))
        st.caption("Average number of edges per city whose pheromone is above τ_min + 0.05·(τ_max − τ_min). "
                   "A value near 2 means the colony has essentially converged on one tour.")
    with c2:
        show(single_series_figure(x, H["diversity"], ACO_COLOR, "iteration", "ant-tour diversity", "diversity",
                                  y_range=[0, 1.02]))
        st.caption("1 − mean fraction of edges shared by two ants' tours in the same iteration.")
    c1, c2 = st.columns([1, 1.2])
    with c1:
        t = st.slider("Pheromone matrix after iteration", 0, I, I, key="aco_tau_t")
        show(pheromone_heatmap(S["tau"][t], height=460,
                               title="Initial pheromone τ₀" if t == 0 else f"τ after iteration {t}"))
    with c2:
        show(single_series_figure(x, H["tau_max"], ACO_DARK, "iteration", "maximum pheromone on an edge", "τ max"))
        st.caption(f"Initial pheromone τ₀ = {res.tau0:.4g} "
                   + ("(m / C_nn, Dorigo & Stützle)." if p.variant != "MMAS" else "(Q / (ρ·C_nn), the τ_max estimate).")
                   + f" C_nn = {res.extra['c_nn']:,.1f} is the nearest-neighbour tour length.")

else:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        section("Algorithm steps")
        steps_list([
            "<b>Initialise</b> the distance matrix d, the heuristic η(i,j) = 1/d(i,j), and pheromone τ(i,j) = τ₀ on every edge.",
            "<b>Place ants</b> – each of the m ants starts at a random city.",
            "<b>Construct tours</b> – repeatedly choose the next city with the random-proportional rule "
            "P(i,j) = τ<sup>α</sup>η<sup>β</sup> / Σ τ<sup>α</sup>η<sup>β</sup> over unvisited cities.",
            "<b>Evaluate</b> each tour's total length L<sub>k</sub> (route fitness).",
            "<b>Track the best</b> tour found so far.",
            "<b>Evaporate</b> – τ ← (1 − ρ)·τ on every edge.",
            "<b>Reinforce</b> – ants deposit Δτ = Q / L<sub>k</sub> on the edges they used.",
            "<b>Repeat</b> for the given number of iterations.",
        ], ACO_COLOR)
    with c2:
        section("Parameters in plain language")
        st.markdown(f"""
- **α (pheromone influence)** – how much ants trust the colony's memory. High α → fast convergence, risk of stagnation.
- **β (heuristic influence)** – how greedy ants are for short edges. β = 0 makes ants ignore distance entirely.
- **ρ (evaporation)** – how fast the colony forgets. Low ρ → long memory; high ρ → more exploration.
- **Q (deposit)** – reinforcement strength relative to the initial pheromone.
- **m (ants)** – tours built per iteration; with iterations it sets the evaluation budget.
- **Variant** – {', '.join(VARIANTS.values())}.
""")
        st.latex(r"P(i,j)=\frac{\tau_{ij}^{\alpha}\,\eta_{ij}^{\beta}}{\sum_{k\in N_i}\tau_{ik}^{\alpha}\,\eta_{ik}^{\beta}},\qquad \eta_{ij}=\frac{1}{d_{ij}}")
        st.latex(r"\tau_{ij}\leftarrow(1-\rho)\,\tau_{ij}+\sum_{k}\Delta\tau_{ij}^{k},\qquad \Delta\tau_{ij}^{k}=\frac{Q}{L_k}")
    st.caption(f"Implementation: algorithms/aco.py – all ants construct simultaneously (vectorised NumPy). "
               f"Current run: {VARIANTS[p.variant]}, m = {p.n_ants}, α = {p.alpha:g}, β = {p.beta:g}, ρ = {p.rho:g}, "
               f"Q = {p.q:g}, seed = {p.seed}.")
    st.markdown(f"<span style='color:{TEXT_2}'>Tip: change β to 0 and rerun to see how much ACO depends on its "
                "distance heuristic.</span>", unsafe_allow_html=True)
