"""Page 1 – Overview."""
from __future__ import annotations

import streamlit as st

from components.dashboard_layout import card, conclusion_box, explain, page_header, section
from components.metric_cards import Metric, metric_row
from simulation.experiment_runner import run_experiment
from simulation.metrics import generate_conclusion, summarize
from simulation.presets import estimate_seconds, preset_config
from utils.export import load_runs, save_experiment, saved_runs_files
from utils.helpers import active_experiment, add_experiment
from visualization.style import ACO_COLOR, GA_COLOR

page_header(
    "Performance Analysis of Ant Colony Optimization and Genetic Algorithm for the Traveling Salesman Problem",
    "An interactive simulation laboratory. Both nature-inspired algorithms are implemented from scratch, solve "
    "<b>identical</b> TSP instances under matched computational budgets, and are compared over repeated, seeded "
    "trials. Every number on this dashboard comes from an actual run.",
)

c1, c2 = st.columns([1.35, 1])
with c1:
    section("Introduction")
    st.markdown(
        "Many real problems – delivery routing, drilling circuit boards, scheduling – reduce to finding a "
        "shortest round trip. Exact methods become infeasible as the number of cities grows, so we turn to "
        "**nature-inspired metaheuristics** that trade a guarantee of optimality for good solutions in "
        "reasonable time. This project studies two of the best known: **Ant Colony Optimization (ACO)**, "
        "inspired by how ant colonies find short paths using pheromone trails, and the **Genetic Algorithm (GA)**, "
        "inspired by natural selection and inheritance."
    )
    section("Problem statement")
    explain(
        "Given <b>n</b> cities with Euclidean distances <i>d(i, j)</i>, find a permutation π that visits every city "
        "exactly once and returns to the start, minimising<br>"
        "<b>L(π) = Σ<sub>k</sub> d(π<sub>k</sub>, π<sub>k+1</sub>) + d(π<sub>n</sub>, π<sub>1</sub>)</b>.<br>"
        "There are (n − 1)!/2 distinct tours – about 6 × 10<sup>16</sup> for 20 cities – so exhaustive search is "
        "impossible beyond very small n. <i>Main algorithm:</i> ACO · <i>Comparison algorithm:</i> GA."
    )
with c2:
    section("Objectives")
    card("What this project does", """<ul>
<li>Demonstrate how ACO builds tours with pheromone and heuristic information.</li>
<li>Demonstrate how a GA evolves a population with selection, crossover and mutation.</li>
<li>Solve the <b>same</b> TSP instances (10, 20, 30, 50 cities or custom) with both algorithms.</li>
<li>Run repeated, seeded, budget-matched experiments.</li>
<li>Compare quality, convergence, execution time and consistency, with statistical tests.</li>
<li>Let the data – not assumptions – decide which algorithm performs better.</li></ul>""")

section("The two algorithms")
a, g = st.columns(2)
with a:
    card("Ant Colony Optimization (main algorithm)", f"""
<p>Artificial ants build tours city-by-city. At city <i>i</i> an ant moves to an unvisited city <i>j</i> with probability</p>
<p style="text-align:center;font-size:1.02rem"><b>P(i,j) = τ(i,j)<sup>α</sup>·η(i,j)<sup>β</sup> / Σ<sub>k</sub> τ(i,k)<sup>α</sup>·η(i,k)<sup>β</sup></b></p>
<ul><li><b>τ</b> pheromone – the colony's shared memory of good edges</li>
<li><b>η = 1/d</b> heuristic – short edges look attractive</li>
<li>After each iteration pheromone <b>evaporates</b> (×(1−ρ)) and ants <b>deposit</b> Q/L on their edges –
short tours get more reinforcement (positive feedback).</li>
<li>Variants: Ant System, Elitist AS, MAX–MIN AS.</li></ul>""", "aco")
with g:
    card("Genetic Algorithm (comparison algorithm)", """
<p>A population of candidate tours (chromosomes = city permutations) evolves over generations:</p>
<ul><li><b>Selection</b> – tournament, roulette or rank: shorter tours reproduce more often.</li>
<li><b>Crossover</b> – OX or PMX combine two parents into a valid child tour.</li>
<li><b>Mutation</b> – inversion or swap keeps diversity and makes local changes.</li>
<li><b>Elitism</b> – the best tours survive unchanged.</li>
<li>Diversity is tracked as the fraction of edges <i>not</i> shared between chromosomes.</li></ul>""", "ga")

section("Algorithm comparison", "conceptual – performance is measured on the Comparative Analysis page")
st.dataframe(
    {
        "Aspect": ["Inspiration", "Solution representation", "Search memory", "Use of problem knowledge",
                   "Main operators", "Exploration source", "Exploitation source", "Cost per evaluated tour",
                   "Key parameters"],
        "ACO": ["Foraging ants & stigmergy", "Tour built incrementally by each ant",
                "Pheromone matrix τ (edge-level)", "Yes – η = 1/d guides every step",
                "Probabilistic construction, evaporation, deposit", "Randomness of the transition rule, evaporation",
                "Pheromone reinforcement of short tours", "O(n²) per tour (construction)",
                "m, α, β, ρ, Q"],
        "GA": ["Darwinian evolution", "Complete permutation (chromosome)",
               "Population of complete tours", "No (blind operators) unless seeded",
               "Selection, crossover, mutation, elitism", "Mutation, crossover recombination",
               "Selection pressure, elitism", "O(n) per tour (crossover + evaluation)",
               "population, generations, crossover/mutation rate, k, elitism"],
    },
    hide_index=True, width="stretch",
)

section("Quick-start simulation", "runs a real experiment now")
qcfg = preset_config("quick")
q1, q2 = st.columns([1, 2.2])
with q1:
    go_quick = st.button("🚀 Run quick-start experiment", type="primary", width="stretch")
with q2:
    st.caption(f"{qcfg.budget_note()}. Random layout, instance seed {qcfg.instance_seed}. "
               f"Estimated time ≈ {estimate_seconds(qcfg):.0f} s.")
if go_quick:
    bar = st.progress(0.0, text="Starting…")
    res = run_experiment(qcfg, progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
    bar.empty()
    add_experiment(res)
    try:
        save_experiment(res)
    except OSError:
        pass
    st.switch_page("views/comparative_analysis.py")

section("Latest experimental results")
exp = active_experiment()
if exp is not None:
    summ = summarize(exp.runs)
    st.caption(f"**{exp.label}** · {exp.created} · {exp.config.budget_note()}")
    rows = []
    for n in sorted(summ.n_cities.unique()):
        s = summ[summ.n_cities == n].set_index("algorithm")
        rows += [Metric(f"{n} cities · ACO mean", f"{s.loc['ACO', 'mean']:,.1f}",
                        f"gap {s.loc['ACO', 'mean_gap_pct']:.2f}% · σ {s.loc['ACO', 'std']:.2f}", "aco"),
                 Metric(f"{n} cities · GA mean", f"{s.loc['GA', 'mean']:,.1f}",
                        f"gap {s.loc['GA', 'mean_gap_pct']:.2f}% · σ {s.loc['GA', 'std']:.2f}", "ga")]
    metric_row(rows, columns=4)
    c = generate_conclusion(exp.runs, exp.config.budget_note(), exp.config.budget_mode)
    conclusion_box(c["headline"], c["bullets"][:-1])
    st.page_link("views/comparative_analysis.py", label="Open the full comparative analysis →",
                 icon=":material/compare_arrows:")
else:
    files = saved_runs_files()
    if files:
        runs = load_runs(files[0])
        summ = summarize(runs)
        st.caption(f"No experiment in this session yet – showing the latest saved results file "
                   f"`results/{files[0].name}` ({len(runs)} runs).")
        show = summ[["n_cities", "algorithm", "runs", "best", "mean", "worst", "std", "mean_gap_pct",
                     "mean_runtime_s"]].round(3)
        st.dataframe(show, hide_index=True, width="stretch")
    else:
        st.info("No experiments yet. Press **Run quick-start experiment** above, or configure one in the "
                "**Experiment Manager**.")

st.markdown(f"<div style='margin-top:2rem;color:#8a8f98;font-size:.82rem'>Colour key: "
            f"<span style='color:{ACO_COLOR};font-weight:700'>■ ACO</span> &nbsp; "
            f"<span style='color:{GA_COLOR};font-weight:700'>■ GA</span></div>", unsafe_allow_html=True)
