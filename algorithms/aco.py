"""Ant Colony Optimization for the symmetric TSP – implemented from scratch.

Variants
--------
* ``AS``   – Ant System (Dorigo 1992/1996): every ant deposits Q / L_k.
* ``EAS``  – Elitist Ant System: AS + an extra ``e · Q / L_best`` on the
             best-so-far tour.
* ``MMAS`` – MAX–MIN Ant System (Stützle & Hoos 2000): only the iteration-best
             (periodically the best-so-far) ant deposits and pheromone is
             clamped to [τ_min, τ_max].

Transition rule (random-proportional rule)::

    P(i, j) = τ(i,j)^α · η(i,j)^β / Σ_{k ∈ unvisited} τ(i,k)^α · η(i,k)^β ,
    η(i, j) = 1 / d(i, j)

Pheromone update::

    τ ← (1 − ρ) · τ                      (evaporation)
    τ(i,j) ← τ(i,j) + Σ_k Δτ_k(i,j)      (reinforcement)

All ants build their tours *simultaneously*: each of the n−1 construction
steps is one vectorised NumPy operation over the whole colony.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from simulation.tsp import TSPInstance, nearest_neighbor_tour, tour_length, tour_lengths

VARIANTS = {
    "AS": "Ant System (AS)",
    "EAS": "Elitist Ant System (EAS)",
    "MMAS": "MAX–MIN Ant System (MMAS)",
}


@dataclass
class ACOParams:
    n_ants: int = 20
    n_iterations: int = 100
    alpha: float = 1.0          # pheromone influence
    beta: float = 3.0           # heuristic influence
    rho: float = 0.5            # evaporation rate
    q: float = 1.0              # pheromone deposit amount (Δτ = Q / L)
    variant: str = "AS"
    elitist_weight: float = 0.0  # EAS only; 0 → defaults to n (Dorigo)
    seed: int | None = 0
    time_limit_s: float | None = None   # optional wall-clock budget (stops early)

    def evaluations(self) -> int:
        return self.n_ants * self.n_iterations

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ACOResult:
    params: ACOParams
    best_tour: np.ndarray
    best_length: float
    runtime_s: float
    history: dict                     # per-iteration arrays (always recorded)
    snapshots: dict | None = None     # full state per iteration (for animation)
    tau0: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def n_iterations(self) -> int:
        return len(self.history["best_so_far"])

    @property
    def evaluations(self) -> int:
        return int(self.history["evaluations"][-1])


def edge_diversity(tours: np.ndarray, n: int) -> float:
    """1 − mean fraction of edges shared by two tours of the set (exact,
    O(k·n) via edge counts: Σ_e c_e(c_e − 1) counts shared edges over pairs)."""
    k = len(tours)
    if k < 2:
        return 0.0
    a = tours
    b = np.roll(tours, -1, axis=1)
    ids = np.minimum(a, b) * n + np.maximum(a, b)
    counts = np.bincount(ids.ravel(), minlength=n * n).astype(float)
    shared = (counts * (counts - 1)).sum()
    return float(1.0 - shared / (k * (k - 1) * n))


class AntColonyOptimizer:
    def __init__(self, instance: TSPInstance, params: ACOParams):
        if params.n_ants < 1 or params.n_iterations < 1:
            raise ValueError("n_ants and n_iterations must be >= 1")
        if not 0 < params.rho <= 1:
            raise ValueError("evaporation rate ρ must be in (0, 1]")
        if params.variant not in VARIANTS:
            raise ValueError(f"unknown ACO variant {params.variant!r}")
        self.instance = instance
        self.p = params
        self.n = instance.n
        self.dist = instance.distances
        d = self.dist.copy()
        np.fill_diagonal(d, np.inf)
        d = np.maximum(d, 1e-9)
        self.eta = 1.0 / d                       # heuristic desirability
        self.eta_beta = self.eta ** params.beta
        self.c_nn = tour_length(nearest_neighbor_tour(self.dist, 0), self.dist)

    # ------------------------------------------------------------------ #
    def _initial_tau(self) -> float:
        p = self.p
        if p.variant == "MMAS":
            return p.q / (p.rho * self.c_nn)     # start at τ_max estimate
        return p.n_ants / self.c_nn              # Dorigo & Stützle (2004)

    def _mmas_bounds(self, best_len: float) -> tuple[float, float]:
        p, n = self.p, self.n
        tau_max = p.q / (p.rho * best_len)
        p_best = 0.05
        root = p_best ** (1.0 / n)
        avg = n / 2.0
        tau_min = tau_max * (1 - root) / ((avg - 1) * root)
        return tau_max, min(tau_min, tau_max)

    def construct_tours(self, tau: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """All ants build a complete tour using the random-proportional rule."""
        m, n = self.p.n_ants, self.n
        weights = (tau ** self.p.alpha) * self.eta_beta
        np.fill_diagonal(weights, 0.0)
        tours = np.empty((m, n), dtype=np.int64)
        visited = np.zeros((m, n), dtype=bool)
        ants = np.arange(m)
        cur = rng.integers(0, n, size=m)           # random start city per ant
        tours[:, 0] = cur
        visited[ants, cur] = True
        for step in range(1, n):
            w = weights[cur]
            w = np.where(visited, 0.0, w)
            total = w.sum(axis=1)
            bad = ~np.isfinite(total) | (total <= 0)
            if bad.any():                          # numerical underflow → uniform
                w[bad] = (~visited[bad]).astype(float)
                total[bad] = w[bad].sum(axis=1)
            cum = np.cumsum(w, axis=1)
            r = rng.random(m) * total
            nxt = np.argmax(cum > r[:, None], axis=1)  # roulette-wheel draw
            tours[:, step] = nxt
            visited[ants, nxt] = True
            cur = nxt
        return tours

    def _deposit(self, tau: np.ndarray, tours: np.ndarray, amounts: np.ndarray) -> None:
        a = tours
        b = np.roll(tours, -1, axis=1)
        amt = np.broadcast_to(amounts[:, None], a.shape)
        np.add.at(tau, (a, b), amt)
        np.add.at(tau, (b, a), amt)               # symmetric TSP

    # ------------------------------------------------------------------ #
    def run(self, record_snapshots: bool = False,
            progress: Callable[[int, int, float], None] | None = None) -> ACOResult:
        p, n = self.p, self.n
        rng = np.random.default_rng(p.seed)
        tau0 = self._initial_tau()
        tau = np.full((n, n), tau0)
        np.fill_diagonal(tau, 0.0)
        elitist_w = p.elitist_weight if p.elitist_weight > 0 else float(n)

        best_tour, best_len = None, np.inf
        H = {k: [] for k in ("iter_best", "iter_mean", "iter_worst", "best_so_far",
                             "evaluations", "elapsed", "tau_mean", "tau_max",
                             "tau_min", "branching", "diversity", "evaporated", "deposited")}
        snaps = {"tau": [tau.copy()], "tours": [], "lengths": []} if record_snapshots else None

        t_start = time.perf_counter()
        for it in range(p.n_iterations):
            tours = self.construct_tours(tau, rng)
            lengths = tour_lengths(tours, self.dist)
            ib = int(np.argmin(lengths))
            if lengths[ib] < best_len:
                best_len, best_tour = float(lengths[ib]), tours[ib].copy()

            # --- evaporation -------------------------------------------------
            before = tau.sum()
            tau *= (1.0 - p.rho)
            evaporated = before - tau.sum()

            # --- reinforcement -----------------------------------------------
            before = tau.sum()
            if p.variant == "AS":
                self._deposit(tau, tours, p.q / lengths)
            elif p.variant == "EAS":
                self._deposit(tau, tours, p.q / lengths)
                self._deposit(tau, best_tour[None, :], np.array([elitist_w * p.q / best_len]))
            else:  # MMAS
                use_global = (it + 1) % 5 == 0
                t = best_tour if use_global else tours[ib]
                L = best_len if use_global else float(lengths[ib])
                self._deposit(tau, t[None, :], np.array([p.q / L]))
                tmax, tmin = self._mmas_bounds(best_len)
                np.clip(tau, tmin, tmax, out=tau)
                np.fill_diagonal(tau, 0.0)
            deposited = tau.sum() - before

            elapsed = time.perf_counter() - t_start
            off = tau[~np.eye(n, dtype=bool)]
            tmin_, tmax_ = off.min(), off.max()
            thr = tmin_ + 0.05 * (tmax_ - tmin_)
            branching = float((tau > thr).sum(axis=1).mean()) if tmax_ > tmin_ else float(n - 1)

            H["iter_best"].append(float(lengths[ib]))
            H["iter_mean"].append(float(lengths.mean()))
            H["iter_worst"].append(float(lengths.max()))
            H["best_so_far"].append(best_len)
            H["evaluations"].append((it + 1) * p.n_ants)
            H["elapsed"].append(elapsed)
            H["tau_mean"].append(float(off.mean()))
            H["tau_max"].append(float(tmax_))
            H["tau_min"].append(float(tmin_))
            H["branching"].append(branching)  # λ-branching factor, λ = 0.05
            H["diversity"].append(edge_diversity(tours, n))
            H["evaporated"].append(float(evaporated))
            H["deposited"].append(float(deposited))
            if snaps is not None:
                snaps["tau"].append(tau.copy())
                snaps["tours"].append(tours.astype(np.int16))
                snaps["lengths"].append(lengths.copy())
            if progress is not None:
                progress(it + 1, p.n_iterations, best_len)
            if p.time_limit_s is not None and elapsed >= p.time_limit_s:
                break

        runtime = time.perf_counter() - t_start
        history = {k: np.asarray(v) for k, v in H.items()}
        if snaps is not None:
            snaps = {k: np.asarray(v) for k, v in snaps.items()}
        return ACOResult(p, best_tour, best_len, runtime, history, snaps, tau0,
                         {"c_nn": self.c_nn, "elitist_weight": elitist_w})


def run_aco(instance: TSPInstance, params: ACOParams, record_snapshots: bool = False,
            progress=None) -> ACOResult:
    return AntColonyOptimizer(instance, params).run(record_snapshots, progress)
