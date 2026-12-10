"""Genetic Algorithm for the symmetric TSP – implemented from scratch.

Chromosome  : a permutation of city indices (path representation) – every
              chromosome is a valid tour by construction.
Fitness     : total closed-tour distance (minimised). Roulette selection uses
              1 / distance as the fitness-proportional weight.
Selection   : tournament (size k), roulette wheel, or linear rank.
Crossover   : Ordered crossover (OX, Davis 1985) or Partially-Mapped
              crossover (PMX, Goldberg & Lingle 1985).
Mutation    : inversion (reverses a random segment – a 2-opt move) or swap.
Elitism     : the best ``elitism`` chromosomes survive unchanged.

Both crossovers and both mutations are permutation-preserving, so offspring
never contain duplicate or missing cities (verified in tests/).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from algorithms.aco import edge_diversity
from simulation.tsp import TSPInstance, nearest_neighbor_tour, tour_lengths

SELECTIONS = {"tournament": "Tournament", "roulette": "Roulette wheel", "rank": "Linear rank"}
CROSSOVERS = {"OX": "Ordered crossover (OX)", "PMX": "Partially mapped crossover (PMX)"}
MUTATIONS = {"inversion": "Inversion mutation", "swap": "Swap mutation"}


@dataclass
class GAParams:
    population_size: int = 100
    n_generations: int = 200
    crossover_rate: float = 0.9
    mutation_rate: float = 0.2      # probability that an offspring is mutated
    selection: str = "tournament"
    tournament_size: int = 3
    crossover: str = "OX"
    mutation: str = "inversion"
    elitism: int = 2
    seed_nearest_neighbor: bool = False   # inject one NN tour into generation 0
    seed: int | None = 0
    time_limit_s: float | None = None     # optional wall-clock budget (stops early)

    @property
    def offspring_per_generation(self) -> int:
        return self.population_size - self.elitism

    def evaluations(self) -> int:
        return self.population_size + self.n_generations * self.offspring_per_generation

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GAResult:
    params: GAParams
    best_tour: np.ndarray
    best_length: float
    runtime_s: float
    history: dict                    # index 0 = initial population, then 1 per generation
    snapshots: dict | None = None
    op_logs: list | None = None      # op_logs[g] = list of operator records for generation g+1
    extra: dict = field(default_factory=dict)

    @property
    def n_iterations(self) -> int:
        return len(self.history["best_so_far"]) - 1

    @property
    def evaluations(self) -> int:
        return int(self.history["evaluations"][-1])


# --------------------------------------------------------------------------- #
# Operators (pure functions – unit-tested for permutation validity)
# --------------------------------------------------------------------------- #
def ordered_crossover(p1: np.ndarray, p2: np.ndarray, a: int, b: int) -> np.ndarray:
    """OX: copy p1[a..b]; fill the rest with p2's cities in p2-order starting
    after b, skipping cities already present."""
    n = len(p1)
    child = np.empty(n, dtype=p1.dtype)
    child[a:b + 1] = p1[a:b + 1]
    taken = np.zeros(n, dtype=bool)
    taken[p1[a:b + 1]] = True
    order = np.roll(p2, -(b + 1))
    fill = order[~taken[order]]
    pos = (np.arange(b + 1, b + 1 + len(fill))) % n
    child[pos] = fill
    return child


def pmx_crossover(p1: np.ndarray, p2: np.ndarray, a: int, b: int) -> np.ndarray:
    """PMX: copy p1[a..b]; outside the segment take p2's city, following the
    segment's mapping chain whenever that city is already used."""
    n = len(p1)
    child = p2.copy()
    child[a:b + 1] = p1[a:b + 1]
    in_seg = np.zeros(n, dtype=bool)
    in_seg[p1[a:b + 1]] = True
    pos_in_p1 = np.empty(n, dtype=np.int64)
    pos_in_p1[p1] = np.arange(n)
    for i in list(range(0, a)) + list(range(b + 1, n)):
        v = p2[i]
        while in_seg[v]:
            v = p2[pos_in_p1[v]]
        child[i] = v
    return child


def inversion_mutation(t: np.ndarray, i: int, j: int) -> np.ndarray:
    t = t.copy()
    t[i:j + 1] = t[i:j + 1][::-1]
    return t


def swap_mutation(t: np.ndarray, i: int, j: int) -> np.ndarray:
    t = t.copy()
    t[i], t[j] = t[j], t[i]
    return t


def _two_points(rng: np.random.Generator, n: int) -> tuple[int, int]:
    a, b = sorted(rng.choice(n, size=2, replace=False).tolist())
    return int(a), int(b)


# --------------------------------------------------------------------------- #
class GeneticAlgorithm:
    def __init__(self, instance: TSPInstance, params: GAParams):
        p = params
        if p.population_size < 4:
            raise ValueError("population_size must be >= 4")
        if not 0 <= p.elitism < p.population_size:
            raise ValueError("elitism must be in [0, population_size)")
        if p.selection not in SELECTIONS or p.crossover not in CROSSOVERS or p.mutation not in MUTATIONS:
            raise ValueError("unknown GA operator")
        self.instance = instance
        self.p = params
        self.n = instance.n
        self.dist = instance.distances
        self._cx = ordered_crossover if p.crossover == "OX" else pmx_crossover
        self._mut = inversion_mutation if p.mutation == "inversion" else swap_mutation

    def _select(self, lengths: np.ndarray, k: int, rng: np.random.Generator):
        """Return k selected indices and, for tournaments, the contestants."""
        P = len(lengths)
        p = self.p
        if p.selection == "tournament":
            ts = max(2, min(p.tournament_size, P))
            contestants = rng.integers(0, P, size=(k, ts))
            winners = contestants[np.arange(k), np.argmin(lengths[contestants], axis=1)]
            return winners, contestants
        if p.selection == "roulette":
            fit = 1.0 / lengths
            prob = fit / fit.sum()
        else:  # linear rank: best gets weight P, worst gets 1
            ranks = np.empty(P)
            ranks[np.argsort(lengths)] = np.arange(P, 0, -1)
            prob = ranks / ranks.sum()
        return rng.choice(P, size=k, p=prob), None

    def run(self, record_snapshots: bool = False, log_ops: int = 4,
            progress: Callable[[int, int, float], None] | None = None) -> GAResult:
        p, n = self.p, self.n
        P, E = p.population_size, p.elitism
        rng = np.random.default_rng(p.seed)
        t_start = time.perf_counter()      # timing includes initialisation (as in ACO)

        pop = np.array([rng.permutation(n) for _ in range(P)], dtype=np.int64)
        if p.seed_nearest_neighbor:
            pop[0] = nearest_neighbor_tour(self.dist, int(rng.integers(n)))
        lengths = tour_lengths(pop, self.dist)
        evals = P

        H = {k: [] for k in ("gen_best", "gen_mean", "gen_worst", "best_so_far", "evaluations",
                             "elapsed", "diversity", "unique_ratio", "crossovers", "mutations")}
        snaps = {"population": [], "lengths": []} if record_snapshots else None
        op_logs: list | None = [] if record_snapshots else None

        b = int(np.argmin(lengths))
        best_tour, best_len = pop[b].copy(), float(lengths[b])

        def record(n_cx: int, n_mut: int) -> None:
            H["gen_best"].append(float(lengths.min()))
            H["gen_mean"].append(float(lengths.mean()))
            H["gen_worst"].append(float(lengths.max()))
            H["best_so_far"].append(best_len)
            H["evaluations"].append(evals)
            H["elapsed"].append(time.perf_counter() - t_start)
            H["diversity"].append(edge_diversity(pop, n))
            H["unique_ratio"].append(len({tuple(r) for r in pop.tolist()}) / P)
            H["crossovers"].append(n_cx)
            H["mutations"].append(n_mut)
            if snaps is not None:
                snaps["population"].append(pop.astype(np.int16))
                snaps["lengths"].append(lengths.copy())

        record(0, 0)
        n_off = P - E
        for g in range(p.n_generations):
            order = np.argsort(lengths, kind="stable")
            elites = pop[order[:E]].copy()

            n_pairs = (n_off + 1) // 2
            sel, contestants = self._select(lengths, 2 * n_pairs, rng)
            children = np.empty((2 * n_pairs, n), dtype=np.int64)
            n_cx = n_mut = 0
            logs = [] if op_logs is not None else None
            for k in range(n_pairs):
                i1, i2 = int(sel[2 * k]), int(sel[2 * k + 1])
                p1, p2 = pop[i1], pop[i2]
                do_cx = rng.random() < p.crossover_rate
                if do_cx:
                    a, bb = _two_points(rng, n)
                    c1 = self._cx(p1, p2, a, bb)
                    c2 = self._cx(p2, p1, a, bb)
                    n_cx += 1
                else:
                    a = bb = -1
                    c1, c2 = p1.copy(), p2.copy()
                pre1 = c1
                mut_info = []
                for idx, c in enumerate((c1, c2)):
                    if rng.random() < p.mutation_rate:
                        i, j = _two_points(rng, n)
                        c = self._mut(c, i, j)
                        n_mut += 1
                        mut_info.append((i, j))
                    else:
                        mut_info.append(None)
                    children[2 * k + idx] = c
                if logs is not None and len(logs) < log_ops:
                    logs.append({
                        "parent_idx": (i1, i2),
                        "parent_len": (float(lengths[i1]), float(lengths[i2])),
                        "contestants": None if contestants is None else
                        (contestants[2 * k].tolist(), contestants[2 * k + 1].tolist()),
                        "p1": p1.copy(), "p2": p2.copy(),
                        "crossover": bool(do_cx), "cut": (a, bb),
                        "child_pre": pre1.copy(), "mutation": mut_info[0],
                        "child": children[2 * k].copy(),
                    })
            children = children[:n_off]
            child_len = tour_lengths(children, self.dist)
            evals += n_off
            if logs is not None:
                for k, entry in enumerate(logs):
                    entry["child_len"] = float(child_len[2 * k]) if 2 * k < n_off else np.nan
                op_logs.append(logs)

            pop = np.vstack([elites, children]) if E else children
            lengths = np.concatenate([lengths[order[:E]], child_len]) if E else child_len
            b = int(np.argmin(lengths))
            if lengths[b] < best_len:
                best_len, best_tour = float(lengths[b]), pop[b].copy()
            record(n_cx, n_mut)
            if progress is not None:
                progress(g + 1, p.n_generations, best_len)
            if p.time_limit_s is not None and H["elapsed"][-1] >= p.time_limit_s:
                break

        runtime = time.perf_counter() - t_start
        history = {k: np.asarray(v) for k, v in H.items()}
        if snaps is not None:
            snaps = {k: np.asarray(v) for k, v in snaps.items()}
        return GAResult(p, best_tour, best_len, runtime, history, snaps, op_logs)


def run_ga(instance: TSPInstance, params: GAParams, record_snapshots: bool = False,
           progress=None) -> GAResult:
    return GeneticAlgorithm(instance, params).run(record_snapshots, progress=progress)
