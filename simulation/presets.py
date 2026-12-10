"""Named experiment configurations. Presets only set *conditions* – the
outcome of each is whatever the simulation produces."""
from __future__ import annotations

from algorithms.aco import ACOParams
from algorithms.genetic_algorithm import GAParams
from simulation.experiment_runner import ExperimentConfig

DEFAULT_ACO = dict(n_ants=20, alpha=1.0, beta=3.0, rho=0.5, q=1.0, variant="AS")
DEFAULT_GA = dict(population_size=100, crossover_rate=0.9, mutation_rate=0.2, selection="tournament",
                  tournament_size=3, crossover="OX", mutation="inversion", elitism=2)


def _cfg(label: str, aco: dict | None = None, ga: dict | None = None, **kw) -> ExperimentConfig:
    base = dict(city_counts=(10, 20, 30, 50), layout="random", instance_seed=42, n_runs=10,
                base_seed=1000, budget_mode="evaluations", evaluation_budget=20_000)
    base.update(kw)
    return ExperimentConfig(label=label, aco=ACOParams(**{**DEFAULT_ACO, **(aco or {})}),
                            ga=GAParams(**{**DEFAULT_GA, **(ga or {})}), **base)


PRESETS: dict[str, tuple[str, callable]] = {
    "balanced": ("Balanced benchmark (10/20/30/50 cities, 20k evaluations)",
                 lambda: _cfg("Balanced benchmark")),
    "quick": ("Quick start (20 & 50 cities, 8 runs, 15k evaluations)",
              lambda: _cfg("Quick start", city_counts=(20, 50), n_runs=8, evaluation_budget=15_000)),
    "small_budget": ("Small budget (2k evaluations)",
                     lambda: _cfg("Small budget 2k", evaluation_budget=2_000)),
    "large_budget": ("Large budget (60k evaluations, 30 & 50 cities)",
                     lambda: _cfg("Large budget 60k", city_counts=(30, 50), n_runs=6, evaluation_budget=60_000)),
    "aco_no_heuristic": ("ACO without heuristic information (β = 0)",
                         lambda: _cfg("ACO beta=0", aco={"beta": 0.0}, city_counts=(20, 30, 50))),
    "ga_nn_seed": ("GA seeded with one nearest-neighbour tour",
                   lambda: _cfg("GA + NN seed", ga={"seed_nearest_neighbor": True}, city_counts=(20, 30, 50))),
    "mmas": ("MAX–MIN Ant System vs GA",
             lambda: _cfg("MMAS vs GA", aco={"variant": "MMAS", "rho": 0.02, "q": 1.0},
                          city_counts=(20, 30, 50))),
    "equal_time": ("Equal wall-clock time (0.5 s per run)",
                   lambda: _cfg("Equal time 0.5s", budget_mode="time", time_budget_s=0.5,
                                city_counts=(20, 30, 50), n_runs=6)),
    "circle": ("Provable-optimum benchmark (circle layout)",
               lambda: _cfg("Circle benchmark", layout="circle", city_counts=(20, 30, 50), n_runs=8)),
}


def preset_config(key: str) -> ExperimentConfig:
    return PRESETS[key][1]()


def estimate_seconds(cfg: ExperimentConfig) -> float:
    """Very rough runtime estimate on a typical laptop (used for UI hints)."""
    total = 0.0
    counts = [len(cfg.custom_coords)] if cfg.custom_coords is not None else list(cfg.city_counts)
    for n in counts:
        if cfg.budget_mode == "time":
            total += 2 * cfg.time_budget_s
        else:
            aco, ga = cfg.budgeted_params(0)
            total += aco.evaluations() * (2e-6 + 1e-6 * n) + ga.evaluations() * 1.6e-5
    return total * cfg.n_runs
