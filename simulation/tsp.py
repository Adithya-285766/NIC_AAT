"""Shared Traveling Salesman Problem (TSP) model.

Everything both algorithms need lives here, so ACO and GA always see exactly
the same instance:

* ``TSPInstance``      – immutable city layout + cached Euclidean distance matrix
* instance generators  – random uniform, clustered, circle, grid, custom
* tour utilities       – length of one tour / a batch of tours, validity check
* ground-truth helpers – exact Held–Karp optimum (small n), provable optima for
  circle / even-grid layouts, a 1-tree lower bound, and a 2-opt multistart
  *reference* (clearly labelled heuristic, never claimed optimal).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

SUPPORTED_CITY_COUNTS = (10, 20, 30, 50)
LAYOUTS = {
    "random": "Random uniform",
    "clustered": "Clustered",
    "circle": "Circle (provable optimum)",
    "grid": "Grid (provable optimum)",
    "custom": "Custom",
}
EXACT_MAX_N = 13          # Held–Karp is O(n^2 2^n); 13 cities ≈ 0.1 s
COORD_SCALE = 100.0       # cities live in a 100 × 100 square


# --------------------------------------------------------------------------- #
# Instance
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TSPInstance:
    coords: np.ndarray
    name: str = "instance"
    layout: str = "random"
    seed: int | None = None
    known_optimum: float | None = None
    optimum_source: str | None = None
    distances: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        coords = np.asarray(self.coords, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError("coords must be an (n, 2) array")
        if len(coords) < 4:
            raise ValueError("a TSP instance needs at least 4 cities")
        coords.setflags(write=False)
        object.__setattr__(self, "coords", coords)
        d = distance_matrix(coords)
        d.setflags(write=False)
        object.__setattr__(self, "distances", d)

    @property
    def n(self) -> int:
        return len(self.coords)

    @property
    def fingerprint(self) -> str:
        """Stable hash of the coordinates – used as a cache key."""
        return hashlib.sha1(np.round(self.coords, 6).tobytes()).hexdigest()[:12]

    def describe(self) -> str:
        seed = f", seed {self.seed}" if self.seed is not None else ""
        return f"{self.n} cities · {LAYOUTS.get(self.layout, self.layout)}{seed}"


def distance_matrix(coords: np.ndarray) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #
def _shuffle(coords: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """City order must not reveal the optimal tour (index order is used as
    the 'initial route')."""
    return coords[rng.permutation(len(coords))]


def generate_instance(n: int, layout: str = "random", seed: int = 42) -> TSPInstance:
    rng = np.random.default_rng(seed)
    if layout == "random":
        coords = rng.uniform(0, COORD_SCALE, size=(n, 2))
        return TSPInstance(coords, f"rand{n}-s{seed}", layout, seed)

    if layout == "clustered":
        k = max(2, min(6, n // 8 + 2))
        centers = rng.uniform(15, COORD_SCALE - 15, size=(k, 2))
        labels = rng.integers(0, k, size=n)
        coords = centers[labels] + rng.normal(0, 7.0, size=(n, 2))
        coords = np.clip(coords, 0, COORD_SCALE)
        return TSPInstance(coords, f"clus{n}-s{seed}", layout, seed)

    if layout == "circle":
        # Points in convex position: the optimal tour is the hull order, so the
        # optimum is provably the perimeter of the polygon.
        angles = np.sort(rng.uniform(0, 2 * np.pi, size=n))
        r = COORD_SCALE * 0.45
        pts = np.c_[50 + r * np.cos(angles), 50 + r * np.sin(angles)]
        opt = float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).sum())
        return TSPInstance(_shuffle(pts, rng), f"circ{n}-s{seed}", layout, seed,
                           opt, "Provable: points in convex position (hull perimeter)")

    if layout == "grid":
        rows, cols = _grid_shape(n)
        spacing = COORD_SCALE / (max(rows, cols) + 1)
        xs, ys = np.meshgrid(np.arange(cols), np.arange(rows))
        pts = np.c_[xs.ravel(), ys.ravel()] * spacing + spacing
        opt, src = None, None
        if (rows * cols) % 2 == 0 and rows >= 2 and cols >= 2:
            # Every tour uses n edges of length >= spacing, and a Hamiltonian
            # cycle using only unit edges exists when n is even → optimum = n·s.
            opt = n * spacing
            src = "Provable: even grid, n edges of minimal length"
        return TSPInstance(_shuffle(pts, rng), f"grid{n}-s{seed}", layout, seed, opt, src)

    raise ValueError(f"unknown layout {layout!r}")


def _grid_shape(n: int) -> tuple[int, int]:
    best = (1, n)
    for r in range(2, int(math.isqrt(n)) + 1):
        if n % r == 0:
            best = (r, n // r)
    return best


def custom_instance(coords: np.ndarray, name: str = "custom") -> TSPInstance:
    coords = np.asarray(coords, dtype=float)
    # Remove exact duplicates – zero-length edges break the 1/d heuristic.
    _, idx = np.unique(np.round(coords, 6), axis=0, return_index=True)
    coords = coords[np.sort(idx)]
    return TSPInstance(coords, name, "custom", None)


# --------------------------------------------------------------------------- #
# Tour utilities
# --------------------------------------------------------------------------- #
def tour_length(tour: np.ndarray, dist: np.ndarray) -> float:
    tour = np.asarray(tour)
    return float(dist[tour, np.roll(tour, -1)].sum())


def tour_lengths(tours: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Vectorised length of a (k, n) batch of tours."""
    tours = np.asarray(tours)
    return dist[tours, np.roll(tours, -1, axis=1)].sum(axis=1)


def is_valid_tour(tour: np.ndarray, n: int) -> bool:
    tour = np.asarray(tour)
    return tour.shape == (n,) and np.array_equal(np.sort(tour), np.arange(n))


def nearest_neighbor_tour(dist: np.ndarray, start: int = 0) -> np.ndarray:
    n = len(dist)
    visited = np.zeros(n, dtype=bool)
    tour = np.empty(n, dtype=int)
    cur = start
    for i in range(n):
        tour[i] = cur
        visited[cur] = True
        if i < n - 1:
            d = np.where(visited, np.inf, dist[cur])
            cur = int(np.argmin(d))
    return tour


def two_opt(tour: np.ndarray, dist: np.ndarray, max_passes: int = 100) -> np.ndarray:
    """First-improvement 2-opt, vectorised over the second edge."""
    tour = np.array(tour)
    n = len(tour)
    for _ in range(max_passes):
        improved = False
        for i in range(n - 1):
            a, b = tour[i], tour[i + 1]
            js = np.arange(i + 2, n if i > 0 else n - 1)
            if len(js) == 0:
                continue
            c = tour[js]
            d = tour[(js + 1) % n]
            delta = dist[a, c] + dist[b, d] - dist[a, b] - dist[c, d]
            k = int(np.argmin(delta))
            if delta[k] < -1e-10:
                j = js[k]
                tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                improved = True
        if not improved:
            break
    return tour


# --------------------------------------------------------------------------- #
# Ground truth / reference values
# --------------------------------------------------------------------------- #
def held_karp(dist: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact dynamic-programming optimum (Bellman–Held–Karp). City 0 is fixed
    as the start; masks are over cities 1..n-1."""
    n = len(dist)
    if n > 16:
        raise ValueError("Held–Karp is limited to n <= 16 here")
    m = n - 1
    full = 1 << m
    sub = dist[1:, 1:]
    dp = np.full((full, m), np.inf)
    parent = np.full((full, m), -1, dtype=np.int16)
    for j in range(m):
        dp[1 << j, j] = dist[0, j + 1]
    bits = 1 << np.arange(m)
    ar = np.arange(m)
    for mask in range(1, full):
        row = dp[mask]
        if not np.isfinite(row).any():
            continue
        outside = (mask & bits) == 0
        if not outside.any():
            continue
        cand = row[:, None] + sub
        bj = np.argmin(cand, axis=0)
        best = cand[bj, ar]
        ks = ar[outside]
        targets = mask | bits[ks]
        # each (target, k) has exactly one source mask, so plain assignment is final
        dp[targets, ks] = best[ks]
        parent[targets, ks] = bj[ks]
    last = full - 1
    closing = dp[last] + dist[1:, 0]
    j = int(np.argmin(closing))
    length = float(closing[j])
    path, mask = [], last
    while j != -1:
        path.append(j + 1)
        pj = int(parent[mask, j])
        mask ^= 1 << j
        j = pj
    tour = np.array([0] + path[::-1])
    return length, tour


def _mst_weight(dist: np.ndarray) -> float:
    n = len(dist)
    in_tree = np.zeros(n, dtype=bool)
    best = np.full(n, np.inf)
    best[0] = 0.0
    total = 0.0
    for _ in range(n):
        u = int(np.argmin(np.where(in_tree, np.inf, best)))
        total += best[u]
        in_tree[u] = True
        best = np.minimum(best, dist[u])
    return float(total)


def one_tree_lower_bound(dist: np.ndarray) -> float:
    """Max over special nodes of (MST on the rest + 2 cheapest edges of the
    special node). Every tour is a 1-tree, so this is a valid lower bound."""
    n = len(dist)
    best = 0.0
    for s in range(n):
        rest = np.delete(np.arange(n), s)
        w = _mst_weight(dist[np.ix_(rest, rest)])
        two = np.sort(dist[s, rest])[:2].sum()
        best = max(best, w + two)
    return float(best)


@dataclass(frozen=True)
class Reference:
    length: float
    tour: np.ndarray | None
    kind: str            # "optimal" | "heuristic"
    source: str
    lower_bound: float | None = None

    @property
    def is_optimal(self) -> bool:
        return self.kind == "optimal"


def compute_reference(instance: TSPInstance, starts: int = 10) -> Reference:
    """Best available ground truth for an instance.

    * n <= EXACT_MAX_N       → Held–Karp exact optimum
    * circle / even grid     → provable optimum by construction
    * otherwise              → best of NN + 2-opt multistart, labelled heuristic,
                               with a 1-tree lower bound to bracket the optimum.
    """
    dist = instance.distances
    n = instance.n
    if n <= EXACT_MAX_N:
        length, tour = held_karp(dist)
        return Reference(length, tour, "optimal", "Exact (Held–Karp dynamic programming)")

    best_tour, best_len = None, np.inf
    rng = np.random.default_rng(0)
    starts_idx = rng.choice(n, size=min(starts, n), replace=False)
    for s in starts_idx:
        t = two_opt(nearest_neighbor_tour(dist, int(s)), dist)
        L = tour_length(t, dist)
        if L < best_len:
            best_tour, best_len = t, L

    if instance.known_optimum is not None:
        hit = best_tour if best_len <= instance.known_optimum * (1 + 1e-9) else None
        return Reference(instance.known_optimum, hit, "optimal", instance.optimum_source or "Known optimum")

    lb = one_tree_lower_bound(dist)
    return Reference(best_len, best_tour, "heuristic",
                     "Best of NN + 2-opt multistart (heuristic – not proven optimal)", lb)
