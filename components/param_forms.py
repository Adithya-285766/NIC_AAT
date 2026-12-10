"""Parameter widgets – the UI controls map 1:1 onto ACOParams / GAParams."""
from __future__ import annotations

import streamlit as st

from algorithms.aco import VARIANTS, ACOParams
from algorithms.genetic_algorithm import CROSSOVERS, MUTATIONS, SELECTIONS, GAParams


def aco_inputs(d: ACOParams, prefix: str, show_budget: bool = True, show_seed: bool = True,
               max_iter: int = 500, max_ants: int = 100) -> ACOParams:
    c1, c2, c3, c4 = st.columns(4)
    n_ants = c1.number_input("Number of ants (m)", 2, max_ants, int(d.n_ants), 1, key=f"{prefix}_ants",
                             help="Ants build tours in parallel each iteration.")
    n_iter = d.n_iterations
    if show_budget:
        n_iter = c2.number_input("Iterations", 1, max_iter, int(min(d.n_iterations, max_iter)), 10,
                                 key=f"{prefix}_iters")
    variant = c3.selectbox("Variant", list(VARIANTS), index=list(VARIANTS).index(d.variant),
                           format_func=VARIANTS.get, key=f"{prefix}_variant",
                           help="AS: every ant deposits. EAS: + elitist bonus on best tour. "
                                "MMAS: only the best ant deposits, τ bounded.")
    seed = d.seed if d.seed is not None else 0
    if show_seed:
        seed = c4.number_input("Random seed", 0, 10_000_000, int(seed), 1, key=f"{prefix}_seed")
    c1, c2, c3, c4 = st.columns(4)
    alpha = c1.slider("α – pheromone influence", 0.0, 5.0, float(d.alpha), 0.1, key=f"{prefix}_alpha")
    beta = c2.slider("β – heuristic influence", 0.0, 10.0, float(d.beta), 0.5, key=f"{prefix}_beta")
    rho = c3.slider("ρ – evaporation rate", 0.01, 1.0, float(d.rho), 0.01, key=f"{prefix}_rho")
    q = c4.number_input("Q – deposit amount", 0.01, 1000.0, float(d.q), 0.1, key=f"{prefix}_q",
                        help="Each ant adds Q / L_k to every edge of its tour (L_k = tour length).")
    e = d.elitist_weight
    if variant == "EAS":
        e = st.number_input("Elitist weight e (0 = n)", 0.0, 200.0, float(d.elitist_weight), 1.0,
                            key=f"{prefix}_e")
    return ACOParams(n_ants=int(n_ants), n_iterations=int(n_iter), alpha=float(alpha), beta=float(beta),
                     rho=float(rho), q=float(q), variant=variant, elitist_weight=float(e),
                     seed=int(seed))


def ga_inputs(d: GAParams, prefix: str, show_budget: bool = True, show_seed: bool = True,
              max_gen: int = 1000, max_pop: int = 300) -> GAParams:
    c1, c2, c3, c4 = st.columns(4)
    pop = c1.number_input("Population size", 4, max_pop, int(d.population_size), 2, key=f"{prefix}_pop")
    gens = d.n_generations
    if show_budget:
        gens = c2.number_input("Generations", 1, max_gen, int(min(d.n_generations, max_gen)), 10,
                               key=f"{prefix}_gens")
    elit = c3.number_input("Elitism count", 0, 20, int(d.elitism), 1, key=f"{prefix}_elit",
                           help="Best chromosomes copied unchanged into the next generation.")
    seed = d.seed if d.seed is not None else 0
    if show_seed:
        seed = c4.number_input("Random seed", 0, 10_000_000, int(seed), 1, key=f"{prefix}_seed")
    c1, c2, c3, c4 = st.columns(4)
    cx_rate = c1.slider("Crossover rate", 0.0, 1.0, float(d.crossover_rate), 0.05, key=f"{prefix}_cxr")
    mut_rate = c2.slider("Mutation rate", 0.0, 1.0, float(d.mutation_rate), 0.01, key=f"{prefix}_mr",
                         help="Probability that an offspring chromosome is mutated.")
    sel = c3.selectbox("Selection strategy", list(SELECTIONS), index=list(SELECTIONS).index(d.selection),
                       format_func=SELECTIONS.get, key=f"{prefix}_sel")
    ts = d.tournament_size
    if sel == "tournament":
        ts = c4.number_input("Tournament size k", 2, 20, int(d.tournament_size), 1, key=f"{prefix}_ts")
    c1, c2, c3, _ = st.columns(4)
    cx = c1.selectbox("Crossover operator", list(CROSSOVERS), index=list(CROSSOVERS).index(d.crossover),
                      format_func=CROSSOVERS.get, key=f"{prefix}_cx")
    mut = c2.selectbox("Mutation operator", list(MUTATIONS), index=list(MUTATIONS).index(d.mutation),
                       format_func=MUTATIONS.get, key=f"{prefix}_mut")
    nn = c3.checkbox("Seed one nearest-neighbour tour", value=d.seed_nearest_neighbor, key=f"{prefix}_nn",
                     help="Optional: inject one greedy tour into generation 0 (off by default "
                          "so the GA starts from purely random routes).")
    elit = min(int(elit), int(pop) - 1)
    return GAParams(population_size=int(pop), n_generations=int(gens), crossover_rate=float(cx_rate),
                    mutation_rate=float(mut_rate), selection=sel, tournament_size=int(ts), crossover=cx,
                    mutation=mut, elitism=int(elit), seed_nearest_neighbor=bool(nn), seed=int(seed))
