"""Experiment runner – repeated, seeded, budget-matched ACO vs GA trials.

Fairness rules enforced here
----------------------------
1. Both algorithms solve the *same* ``TSPInstance`` object per city count.
2. Run *r* of both algorithms uses the same seed (``base_seed + r``).
3. The computational budget is matched in one of three ways:

   * ``evaluations`` – equal number of complete-tour evaluations
     (ACO: ants × iterations, GA: population + generations × offspring);
   * ``time``        – equal wall-clock time per run;
   * ``manual``      – each algorithm's own parameters (budgets reported).

4. Runs are executed sequentially so execution times are not distorted by
   CPU contention.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np
import pandas as pd

from algorithms.aco import ACOParams, run_aco
from algorithms.genetic_algorithm import GAParams, run_ga
from simulation.metrics import SUCCESS_TOL_PCT, downsample_curve, run_metrics
from simulation.tsp import LAYOUTS, Reference, TSPInstance, compute_reference, custom_instance, generate_instance

BUDGET_MODES = {
    "evaluations": "Equal tour evaluations",
    "time": "Equal wall-clock time",
    "manual": "Manual (each algorithm's own settings)",
}
MAX_ITER_CAP = 100_000


@dataclass
class ExperimentConfig:
    label: str = "Experiment"
    city_counts: tuple = (20,)
    layout: str = "random"
    instance_seed: int = 42
    n_runs: int = 10
    base_seed: int = 1000
    budget_mode: str = "evaluations"
    evaluation_budget: int = 10_000
    time_budget_s: float = 0.5
    aco: ACOParams = field(default_factory=ACOParams)
    ga: GAParams = field(default_factory=GAParams)
    target_tol_pct: float = SUCCESS_TOL_PCT
    custom_coords: list | None = None     # when set, overrides city_counts/layout
    custom_meta: dict | None = None       # name / layout / seed / known optimum of that instance

    # ------------------------------------------------------------------ #
    def budgeted_params(self, run_seed: int) -> tuple[ACOParams, GAParams]:
        aco = copy.deepcopy(self.aco)
        ga = copy.deepcopy(self.ga)
        aco.seed = ga.seed = run_seed
        aco.time_limit_s = ga.time_limit_s = None
        if self.budget_mode == "evaluations":
            aco.n_iterations = max(1, round(self.evaluation_budget / aco.n_ants))
            ga.n_generations = max(1, round((self.evaluation_budget - ga.population_size)
                                            / max(1, ga.offspring_per_generation)))
        elif self.budget_mode == "time":
            aco.n_iterations = ga.n_generations = MAX_ITER_CAP
            aco.time_limit_s = ga.time_limit_s = self.time_budget_s
        return aco, ga

    def budget_note(self) -> str:
        aco, ga = self.budgeted_params(0)
        if self.budget_mode == "evaluations":
            return (f"equal evaluation budget ≈ {self.evaluation_budget:,} tours per run "
                    f"(ACO {aco.n_ants} ants × {aco.n_iterations} iterations = {aco.evaluations():,}; "
                    f"GA {ga.population_size} + {ga.n_generations} gens × {ga.offspring_per_generation} "
                    f"offspring = {ga.evaluations():,}), {self.n_runs} independent runs each")
        if self.budget_mode == "time":
            return f"equal wall-clock budget of {self.time_budget_s:g} s per run, {self.n_runs} independent runs each"
        return (f"manual budgets (ACO {aco.evaluations():,} tour evaluations, "
                f"GA {ga.evaluations():,}), {self.n_runs} independent runs each")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["city_counts"] = list(self.city_counts)
        return d

    def instances(self) -> list[TSPInstance]:
        if self.custom_coords is not None:
            m = self.custom_meta or {}
            if m.get("layout", "custom") == "custom":
                return [custom_instance(np.asarray(self.custom_coords), m.get("name", "custom"))]
            return [TSPInstance(np.asarray(self.custom_coords), m.get("name", "shared"), m["layout"],
                                m.get("seed"), m.get("known_optimum"), m.get("optimum_source"))]
        return [generate_instance(int(n), self.layout, self.instance_seed) for n in self.city_counts]


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    runs: pd.DataFrame
    curves: dict                 # (algo, n) -> list[curve dict] (one per run)
    best_tours: dict             # (algo, n) -> (tour, length, run)
    instances: dict              # n -> TSPInstance
    references: dict             # n -> Reference
    best_known: dict             # n -> (length, description)
    created: str
    wall_time_s: float

    @property
    def label(self) -> str:
        return self.config.label

    def curves_frame(self) -> pd.DataFrame:
        rows = []
        for (algo, n), lst in self.curves.items():
            for r, c in enumerate(lst):
                rows.append(pd.DataFrame({"algorithm": algo, "n_cities": n, "run": r,
                                          "iteration": c["iteration"], "evaluations": c["evaluations"],
                                          "elapsed_s": c["elapsed"], "best_so_far": c["best_so_far"]}))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_experiment(config: ExperimentConfig,
                   progress: Callable[[float, str], None] | None = None) -> ExperimentResult:
    t0 = time.perf_counter()
    instances = config.instances()
    total = len(instances) * config.n_runs * 2
    done = 0
    rows, curves, best_tours = [], {}, {}
    references: dict[int, Reference] = {}
    best_known: dict[int, tuple[float, str]] = {}

    for inst in instances:
        n = inst.n
        ref = compute_reference(inst)
        references[n] = ref
        raw = []
        for r in range(config.n_runs):
            seed = config.base_seed + r
            aco_p, ga_p = config.budgeted_params(seed)
            for algo in ("ACO", "GA"):
                if progress:
                    progress(done / total, f"{n} cities · run {r + 1}/{config.n_runs} · {algo}")
                if algo == "ACO":
                    res = run_aco(inst, aco_p)
                    init_key = "iter_best"
                    div = float(res.history["diversity"][-1])
                else:
                    res = run_ga(inst, ga_p)
                    init_key = "gen_best"
                    div = float(res.history["diversity"][-1])
                raw.append((algo, r, seed, res, init_key, div))
                done += 1

        # Best known value: the proven optimum, or the best tour seen anywhere
        # (heuristic reference or any run) – never smaller than a proven optimum.
        found = min(entry[3].best_length for entry in raw)
        if ref.is_optimal:
            bk, bk_desc = ref.length, ref.source
        elif found < ref.length - 1e-9:
            bk, bk_desc = found, "Best tour found in this experiment (heuristic, not proven optimal)"
        else:
            bk, bk_desc = ref.length, ref.source
        best_known[n] = (bk, bk_desc)

        for algo, r, seed, res, init_key, div in raw:
            m = run_metrics(res.history, bk, config.target_tol_pct, init_key)
            gap = 100.0 * (res.best_length - bk) / bk
            rows.append({
                "experiment": config.label, "algorithm": algo, "n_cities": n,
                "layout": inst.layout, "instance": inst.name, "run": r, "seed": seed,
                **m, "runtime_s": res.runtime_s, "best_known": bk,
                "best_known_is_optimal": ref.is_optimal, "gap_pct": max(gap, 0.0),
                "success": gap <= config.target_tol_pct + 1e-9, "final_diversity": div,
                "budget_mode": config.budget_mode,
            })
            curves.setdefault((algo, n), []).append(downsample_curve(res.history))
            key = (algo, n)
            if key not in best_tours or res.best_length < best_tours[key][1]:
                best_tours[key] = (res.best_tour, res.best_length, r)

    if progress:
        progress(1.0, "done")
    runs = pd.DataFrame(rows)
    return ExperimentResult(config, runs, curves, best_tours,
                            {i.n: i for i in instances}, references, best_known,
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            time.perf_counter() - t0)


def describe_layout(layout: str) -> str:
    return LAYOUTS.get(layout, layout)
