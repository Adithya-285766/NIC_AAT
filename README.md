# Performance Analysis of Ant Colony Optimization and Genetic Algorithm for the Traveling Salesman Problem Using Simulation

An interactive simulation lab, built with Python and Streamlit. **Ant Colony Optimization (ACO)** is the main algorithm and the **Genetic Algorithm (GA)** is the comparison algorithm. Both are implemented from scratch and solve identical TSP instances. Their computational budgets are matched, and each runs repeated seeded trials. Every number and every conclusion in the dashboard comes from actual runs.

---

## 1. Quick start (Windows + VS Code)

```powershell
# from the project folder, in the VS Code terminal
python -m pip install -r requirements.txt
streamlit run app.py
```

The browser opens at <http://localhost:8501>.

> **If `python` opens the Microsoft Store or reports "Python was not found"**, use the Python launcher instead:
> ```powershell
> py -m pip install -r requirements.txt
> py -m streamlit run app.py
> ```

Optional virtual environment:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `python -m pytest tests` or, without pytest, `python tests/test_algorithms.py`.

Requirements: Python ≥ 3.10, plus streamlit, numpy, pandas, plotly and scipy. No GPU, internet API or paid service is needed. Tested with Python 3.14, Streamlit 1.67, NumPy 2.5, pandas 3.1 and Plotly 7.1.

---

## 2. Project structure

```
app.py                         Streamlit entry point (st.navigation, 6 pages)
requirements.txt
algorithms/
  aco.py                       Ant System / Elitist AS / MAX–MIN AS (vectorised NumPy)
  genetic_algorithm.py         Permutation GA: tournament/roulette/rank, OX/PMX, inversion/swap, elitism
simulation/
  tsp.py                       Shared TSPInstance, generators, distance matrix, Held–Karp, 2-opt, 1-tree bound
  experiment_runner.py         Budget-matched, seeded repeated trials → results DataFrame
  metrics.py                   Run metrics, summaries, Mann–Whitney U, A12, automatic conclusion
  presets.py                   Named experiment conditions + runtime estimate
visualization/
  style.py                     Palette (ACO = orange, GA = blue), Plotly layout, animation player
  route_visualizer.py          City maps, routes, distance heatmap, click-to-place canvas
  aco_animation.py             Colony evolution, ant tour construction, pheromone views
  ga_animation.py              Population evolution, chromosome/crossover/mutation views
  charts.py                    Convergence, distributions, runtime, scaling, comparison charts
components/
  dashboard_layout.py          CSS, headers, cards, explanation boxes
  metric_cards.py              Metric card grid
  sidebar.py                   Shared-instance / experiment status panel
  param_forms.py               Parameter widgets → ACOParams / GAParams
  player.py                    Play / Pause / Step / Reset / Speed step player (st.fragment)
utils/
  helpers.py                   Session state, cached recorded runs, reference cache
  export.py                    CSV/JSON export, results/ storage
views/                         The six dashboard pages
results/                       Experiment CSVs are saved here automatically
tests/test_algorithms.py       Correctness and fairness tests
```

The algorithm and simulation code (`algorithms/`, `simulation/`) does not import Streamlit, so it can be reused from scripts or notebooks:

```python
from simulation.presets import preset_config
from simulation.experiment_runner import run_experiment
from simulation.metrics import summarize
res = run_experiment(preset_config("balanced"))
print(summarize(res.runs))
```

---

## 3. Dashboard pages

| Page | What it offers |
|---|---|
| **Overview** | Introduction, problem statement, objectives, ACO/GA overviews, a conceptual comparison, a quick-start experiment button, latest results |
| **TSP Problem Generator** | 10/20/30/50 cities; random, clustered, circle or grid layouts; seed; click-to-place custom cities, a coordinate table and CSV upload; city map, distance-matrix heatmap, initial and reference routes. The generated instance is **shared** by both algorithms |
| **ACO Simulation** | All parameters (m, iterations, α, β, ρ, Q, variant, elitist weight, seed). Views: colony evolution animation (pheromone trails, iteration-best and best-so-far tours, live convergence); ants 🐜 building tours step by step, then evaporation and reinforcement frames; a step-by-step inspector with Play/Pause/Step/Reset/Speed; convergence, λ-branching factor, ant diversity and the pheromone matrix; plain-language explanations |
| **Genetic Algorithm Simulation** | All parameters (population, generations, crossover and mutation rate, selection, tournament k, operators, elitism, seed). Views: population evolution animation; operator inspector showing the recorded tournament, parents, the OX/PMX child with cut points and mutated genes, and the routes; population small multiples and fitness histogram; convergence, edge diversity, unique-tour share, operator activity |
| **Comparative Analysis** | An automatic conclusion; metric cards (best, average ± σ, time, convergence, success rate, p-value, A₁₂); best/average/worst bars; quality distribution; ACO and GA convergence (by evaluations, iterations or time); runtime; per-run results; scaling across city counts; best-route comparison; summary and statistics tables; CSV downloads |
| **Experiment Manager** | Presets; city counts; layout; instance seed; runs; base seed; budget mode (equal evaluations, equal time or manual); every ACO and GA parameter. It runs experiments, shows result tables, offers CSV/JSON downloads, compares configurations and can reset. Also explains the methodology and metrics |

Animations replay data recorded from the real run: pheromone matrices, every ant's tour, the GA population each generation, and logs of actual tournaments, crossovers and mutations. Plotly animations run in the browser, so the app never freezes. Long experiments report progress through a progress bar.

---

## 4. Algorithms

### ACO (`algorithms/aco.py`)
- Distance matrix `d`, heuristic `η = 1/d`, and initial pheromone `τ₀ = m / C_nn` (AS/EAS) or `Q / (ρ·C_nn)` (MMAS), where `C_nn` is the nearest-neighbour tour length.
- **Transition rule:** `P(i,j) = τ(i,j)^α · η(i,j)^β / Σ_k∈unvisited τ(i,k)^α · η(i,k)^β`. Each ant samples from this with a roulette wheel. All ants advance together, one vectorised step at a time.
- **Evaporation:** `τ ← (1 − ρ) τ`. **Reinforcement:** `Δτ = Q / L_k` on both directions of every edge each ant used.
- **Variants:**
  - **AS:** every ant deposits.
  - **EAS:** as AS, plus an extra `e·Q/L_best` on the best-so-far tour (default `e = n`).
  - **MMAS:** only the iteration-best ant deposits (the best-so-far ant every 5th iteration), and `τ` is clamped to `[τ_min, τ_max]` with `p_best = 0.05`.
- **Tracking:** best-so-far tour, colony mean/worst, λ-branching factor, ant-tour diversity, and amounts evaporated and deposited.

### GA (`algorithms/genetic_algorithm.py`)
- Chromosome = a permutation of the cities. Fitness = tour length, minimised.
- **Selection:** tournament (size k), roulette wheel (weight ∝ 1/L) or linear rank.
- **Crossover:** OX or PMX with two random cut points. **Mutation:** inversion (a 2-opt move) or swap. **Elitism:** the E best survive unchanged.
- Every operator preserves the permutation. This is verified over 1,200 random cases in `tests/`.
- **Diversity:** `1 − mean fraction of edges shared by two chromosomes`, computed exactly in O(P·n) from edge counts.

---

## 5. Fair-comparison protocol

1. **Identical instances.** For each city count, one instance is built from the instance seed, and both algorithms receive the same object.
2. **Controlled seeds.** Run *r* of both algorithms uses seed `base_seed + r`, so every experiment can be reproduced exactly.
3. **Comparable budgets.** There are three modes:
   - *Equal tour evaluations* (default): ACO = ants × iterations; GA = population + generations × (population − elites).
   - *Equal wall-clock time* per run.
   - *Manual*: each algorithm keeps its own settings, and both budgets are reported.
4. **Sequential execution.** Timings are not distorted by CPU contention. Iteration counts, evaluation counts and seconds are reported separately.
5. **Ground truth.** No approximate solution is ever called optimal.
   - n ≤ 13: the exact optimum by Held–Karp dynamic programming.
   - Circle and even-grid layouts: the optimum is provable by construction, so these work as benchmarks for 20–50 cities.
   - Other instances: the *best known* value is the better of a 2-opt multistart reference and the best tour any run found. It is labelled heuristic, and a 1-tree lower bound brackets the true optimum.
6. **Statistics.** A two-sided Mann–Whitney U test on final tour lengths, plus the Vargha–Delaney A₁₂ effect size. Differences that are not significant are reported as such, together with the observed difference and the number of runs.

---

## 6. Sample configuration and actual output

The results below were produced on the development laptop with preset **"Balanced benchmark"**. Its configuration:
- Random layout, instance seed 42, 10 runs per algorithm and size, base seed 1000.
- Equal budget of about 20,000 tour evaluations per run.
- ACO: AS, m = 20 (1,000 iterations), α = 1, β = 3, ρ = 0.5, Q = 1.
- GA: P = 100 (203 generations), tournament k = 3, OX @ 0.9, inversion @ 0.2, elitism 2.

Total wall time was 35 s. The files are in `results/20261210_212412_balanced-benchmark_*`.

| n | Algorithm | Best | Mean | Worst | σ | Mean gap % | Within 1 % | Time / run (s) |
|---|---|---|---|---|---|---|---|---|
| 10 | ACO | 264.53 | 264.53 | 264.53 | 0.00 | 0.00 | 100 % | 0.21 |
| 10 | GA | 264.53 | 264.53 | 264.53 | 0.00 | 0.00 | 100 % | 0.30 |
| 20 | ACO | 341.58 | 341.58 | 341.58 | 0.00 | 0.00 | 100 % | 0.37 |
| 20 | GA | 341.58 | 342.35 | 342.87 | 0.67 | 0.23 | 100 % | 0.32 |
| 30 | ACO | 461.46 | 462.16 | 462.55 | 0.32 | 1.13 | 10 % | 0.55 |
| 30 | GA | **457.46** | 463.79 | 485.43 | 8.82 | 1.49 | **60 %** | 0.32 |
| 50 | ACO | 553.31 | 553.57 | 555.98 | 0.85 | 0.05 | 100 % | 1.06 |
| 50 | GA | 592.94 | 639.62 | 703.13 | 31.18 | 15.60 | 0 % | 0.37 |

The optimum for 10 cities is exact (Held–Karp). For 20, 30 and 50 cities the best-known values (341.58, 456.98, 553.31) are heuristic.

**Automatically generated conclusion:**
> "ACO achieved better solution quality in 2 of 4 problem size(s) (GA: 0, ties: 2) under the current experimental conditions. GA had the lower mean execution time in 3 of 4 size(s)."

The picture is mixed, and that is the honest outcome:
- At 10 cities both algorithms always find the optimum.
- At 20 and 50 cities ACO is significantly better (p = 0.002 and p = 0.0002, large effects).
- At **30 cities the difference is not significant** (p = 0.23). The Ant System stagnates near 462, while GA is more erratic but finds the **best single tour** (457.46) and reaches the 1 % target in 60 % of runs, against 10 % for ACO.
- GA is cheaper per evaluation, so it is faster in wall-clock time from 20 cities upward.

**A condition where GA clearly wins.** With the preset *"ACO without heuristic information (β = 0)"* the conclusion becomes: "GA achieved better solution quality in 3 of 3 problem size(s)". ACO's mean gap rises to 80–231 %, against 0.2–14 % for GA (`results/20261210_212452_aco-beta-0_*`). This shows that ACO's advantage in the default setting comes largely from its distance heuristic η.

Results depend on the hardware for timings and on all parameters. Re-run the experiments to reproduce or extend them.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `python` opens the Microsoft Store / "Python was not found" | Use `py -m pip ...` and `py -m streamlit run app.py`, or disable the "App execution aliases" for python in Windows Settings |
| `streamlit` is not recognised | Run `python -m streamlit run app.py` (Scripts folder not on PATH) |
| `ModuleNotFoundError: algorithms` | Start Streamlit **from the project folder** (the one containing `app.py`) |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |
| PowerShell blocks `Activate.ps1` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or skip the venv |
| Experiments feel slow | Lower the runs, the evaluation budget or the city counts; the estimated time is shown before you run. 50-city ACO costs about 50 µs per tour |
| Animations stutter | Use fewer frames or a slower speed, or fewer ants/iterations on the simulation pages (each run is recorded in full) |
| Old results after editing code | Press **R** in the browser or restart Streamlit; session results live in memory, saved CSVs in `results/` |
