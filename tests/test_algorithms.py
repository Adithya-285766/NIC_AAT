"""Correctness tests. Run with ``python -m pytest`` or directly:
``python tests/test_algorithms.py``."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms.aco import ACOParams, AntColonyOptimizer, edge_diversity, run_aco  # noqa: E402
from algorithms.genetic_algorithm import (GAParams, inversion_mutation, ordered_crossover,  # noqa: E402
                                          pmx_crossover, run_ga, swap_mutation)
from simulation.experiment_runner import ExperimentConfig, run_experiment  # noqa: E402
from simulation.metrics import generate_conclusion, statistical_tests, summarize  # noqa: E402
from simulation.tsp import (compute_reference, generate_instance, held_karp, is_valid_tour,  # noqa: E402
                            one_tree_lower_bound, tour_length, tour_lengths)


def test_held_karp_matches_brute_force():
    for seed in range(3):
        inst = generate_instance(8, "random", seed)
        d = inst.distances
        brute = min(tour_length(np.array((0,) + p), d) for p in itertools.permutations(range(1, 8)))
        hk, tour = held_karp(d)
        assert abs(hk - brute) < 1e-9
        assert is_valid_tour(tour, 8) and abs(tour_length(tour, d) - hk) < 1e-9


def test_provable_optima_and_lower_bound():
    for n in (20, 30, 50):
        for layout in ("circle", "grid"):
            inst = generate_instance(n, layout, 1)
            assert inst.known_optimum is not None
            ref = compute_reference(inst)
            # a 2-opt tour can never beat a true optimum
            assert ref.length <= inst.known_optimum + 1e-9
            assert one_tree_lower_bound(inst.distances) <= inst.known_optimum + 1e-9


def test_operators_preserve_permutations():
    rng = np.random.default_rng(0)
    for n in (5, 10, 31):
        for _ in range(300):
            p1, p2 = rng.permutation(n), rng.permutation(n)
            a, b = sorted(rng.choice(n, 2, replace=False))
            for child in (ordered_crossover(p1, p2, a, b), pmx_crossover(p1, p2, a, b),
                          inversion_mutation(p1, a, b), swap_mutation(p1, a, b)):
                assert is_valid_tour(child, n)
            assert np.array_equal(ordered_crossover(p1, p2, a, b)[a:b + 1], p1[a:b + 1])
            assert np.array_equal(pmx_crossover(p1, p2, a, b)[a:b + 1], p1[a:b + 1])


def test_ox_known_example():
    # Classic textbook example (0-based): segment positions 3..6 copied from p1
    p1 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8])
    p2 = np.array([8, 7, 6, 5, 4, 3, 2, 1, 0])
    child = ordered_crossover(p1, p2, 3, 6)
    assert child.tolist() == [8, 7, 2, 3, 4, 5, 6, 1, 0]


def test_aco_tours_valid_and_probabilities():
    inst = generate_instance(15, "random", 3)
    opt = AntColonyOptimizer(inst, ACOParams(n_ants=30, seed=1))
    tau = np.ones((15, 15))
    tours = opt.construct_tours(tau, np.random.default_rng(0))
    assert all(is_valid_tour(t, 15) for t in tours)
    # Transition rule: with beta = 0 and tau one-hot, ants must follow the pheromone
    opt2 = AntColonyOptimizer(inst, ACOParams(n_ants=10, beta=0.0, alpha=1.0, seed=1))
    ring = np.arange(15)
    tau2 = np.full((15, 15), 1e-12)
    tau2[ring, np.roll(ring, -1)] = 1.0
    tau2[np.roll(ring, -1), ring] = 1.0
    t2 = opt2.construct_tours(tau2, np.random.default_rng(0))
    for t in t2:
        assert abs(tour_length(t, inst.distances) - tour_length(ring, inst.distances)) < 1e-9


def test_variants_run_and_track_best():
    inst = generate_instance(20, "random", 5)
    for variant in ("AS", "EAS", "MMAS"):
        res = run_aco(inst, ACOParams(n_ants=10, n_iterations=30, variant=variant, seed=2), record_snapshots=True)
        assert is_valid_tour(res.best_tour, 20)
        assert abs(tour_length(res.best_tour, inst.distances) - res.best_length) < 1e-9
        assert np.all(np.diff(res.history["best_so_far"]) <= 1e-12)
        assert res.snapshots["tau"].shape == (31, 20, 20)
        assert np.allclose(res.snapshots["tau"][-1], res.snapshots["tau"][-1].T)


def test_ga_runs_elitism_and_budget():
    inst = generate_instance(20, "random", 5)
    p = GAParams(population_size=40, n_generations=50, elitism=2, seed=4)
    res = run_ga(inst, p, record_snapshots=True)
    assert is_valid_tour(res.best_tour, 20)
    assert res.evaluations == p.evaluations()
    # with elitism the generation best can never get worse
    assert np.all(np.diff(res.history["gen_best"]) <= 1e-12)
    pops = res.snapshots["population"]
    assert all(is_valid_tour(t, 20) for t in pops[-1])
    assert np.allclose(tour_lengths(pops[-1].astype(int), inst.distances), res.snapshots["lengths"][-1])


def test_reproducibility():
    inst = generate_instance(20, "random", 9)
    a1 = run_aco(inst, ACOParams(n_iterations=20, seed=11)).best_length
    a2 = run_aco(inst, ACOParams(n_iterations=20, seed=11)).best_length
    g1 = run_ga(inst, GAParams(n_generations=20, seed=11)).best_length
    g2 = run_ga(inst, GAParams(n_generations=20, seed=11)).best_length
    assert a1 == a2 and g1 == g2


def test_edge_diversity_bounds():
    t = np.array([np.arange(10)] * 5)
    assert edge_diversity(t, 10) == 0.0
    rng = np.random.default_rng(1)
    r = np.array([rng.permutation(30) for _ in range(50)])
    assert 0.8 < edge_diversity(r, 30) <= 1.0


def test_experiment_fairness_and_conclusion():
    cfg = ExperimentConfig(label="t", city_counts=(10, 20), n_runs=3, evaluation_budget=2000)
    res = run_experiment(cfg)
    runs = res.runs
    assert len(runs) == 2 * 2 * 3
    for n in (10, 20):
        sub = runs[runs.n_cities == n]
        assert sub.instance.nunique() == 1                     # identical instance
        aco_ev = sub[sub.algorithm == "ACO"].evaluations.iloc[0]
        ga_ev = sub[sub.algorithm == "GA"].evaluations.iloc[0]
        assert abs(aco_ev - ga_ev) / 2000 < 0.06                # matched budget
        assert (sub.gap_pct >= 0).all()
    assert (runs[runs.n_cities == 10].best_known_is_optimal).all()
    s = summarize(runs)
    assert set(s.algorithm) == {"ACO", "GA"}
    statistical_tests(runs)
    c = generate_conclusion(runs, cfg.budget_note())
    assert c["headline"] and len(c["per_size"]) == 2


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
