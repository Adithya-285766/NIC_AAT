"""Performance metrics, statistics and the data-driven conclusion generator.

Nothing in here knows which algorithm "should" win: every sentence of the
conclusion is derived from the numbers in the results table.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

try:  # SciPy is optional – only used for the Mann–Whitney U test
    from scipy.stats import mannwhitneyu
except Exception:  # pragma: no cover
    mannwhitneyu = None

ALGOS = ("ACO", "GA")
SUCCESS_TOL_PCT = 1.0       # a run is a "success" if within 1 % of best known


# --------------------------------------------------------------------------- #
# Per-run metrics
# --------------------------------------------------------------------------- #
def run_metrics(history: dict, best_known: float | None, target_tol_pct: float,
                initial_key: str) -> dict:
    best = np.asarray(history["best_so_far"])
    evals = np.asarray(history["evaluations"])
    elapsed = np.asarray(history["elapsed"])
    final = float(best[-1])
    initial = float(np.asarray(history[initial_key])[0])
    first_hit = int(np.argmax(best <= final + 1e-9))
    out = {
        "initial_length": initial,
        "best_length": final,
        "improvement_pct": 100.0 * (initial - final) / initial if initial > 0 else 0.0,
        "iters_to_best": first_hit,
        "evals_to_best": int(evals[first_hit]),
        "time_to_best_s": float(elapsed[first_hit]),
        "iterations": len(best),
        "evaluations": int(evals[-1]),
    }
    if best_known is not None:
        target = best_known * (1 + target_tol_pct / 100.0)
        hit = np.nonzero(best <= target + 1e-9)[0]
        out["evals_to_target"] = float(evals[hit[0]]) if len(hit) else np.nan
        out["time_to_target_s"] = float(elapsed[hit[0]]) if len(hit) else np.nan
    return out


def downsample_curve(history: dict, max_points: int = 300) -> dict:
    """Keep convergence curves light for storage and plotting."""
    k = len(history["best_so_far"])
    idx = np.unique(np.linspace(0, k - 1, min(k, max_points)).round().astype(int))
    return {
        "iteration": idx,
        "evaluations": np.asarray(history["evaluations"])[idx],
        "elapsed": np.asarray(history["elapsed"])[idx],
        "best_so_far": np.asarray(history["best_so_far"])[idx],
    }


def mean_curve_on_grid(curves: list[dict], x_key: str, grid: np.ndarray) -> np.ndarray:
    """Step-interpolate each run's best-so-far onto a common x grid and return
    an (n_runs, len(grid)) array (NaN before the first recorded point)."""
    out = np.full((len(curves), len(grid)), np.nan)
    for r, c in enumerate(curves):
        x = np.asarray(c[x_key], dtype=float)
        y = np.asarray(c["best_so_far"], dtype=float)
        pos = np.searchsorted(x, grid, side="right") - 1
        ok = pos >= 0
        out[r, ok] = y[pos[ok]]
    return out


# --------------------------------------------------------------------------- #
# Aggregates
# --------------------------------------------------------------------------- #
def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["n_cities", "algorithm"])
    s = g.agg(
        runs=("best_length", "size"),
        best=("best_length", "min"),
        mean=("best_length", "mean"),
        median=("best_length", "median"),
        worst=("best_length", "max"),
        std=("best_length", "std"),
        mean_gap_pct=("gap_pct", "mean"),
        success_rate=("success", "mean"),
        mean_runtime_s=("runtime_s", "mean"),
        std_runtime_s=("runtime_s", "std"),
        mean_evaluations=("evaluations", "mean"),
        mean_iterations=("iterations", "mean"),
        mean_evals_to_best=("evals_to_best", "mean"),
        mean_evals_to_target=("evals_to_target", "mean"),
        target_reach_rate=("evals_to_target", lambda x: x.notna().mean()),
        mean_time_to_best_s=("time_to_best_s", "mean"),
        mean_improvement_pct=("improvement_pct", "mean"),
        best_known=("best_known", "first"),
    ).reset_index()
    s["std"] = s["std"].fillna(0.0)
    s["cv_pct"] = 100 * s["std"] / s["mean"]
    return s


def vargha_delaney_a12(x: np.ndarray, y: np.ndarray) -> float:
    """P(X < Y) + 0.5·P(X = Y): probability a random x-run is shorter than a
    random y-run. 0.5 = no difference."""
    x = np.asarray(x)[:, None]
    y = np.asarray(y)[None, :]
    return float(((x < y).sum() + 0.5 * (np.isclose(x, y)).sum()) / (x.size * y.size))


def effect_label(a12: float) -> str:
    d = abs(a12 - 0.5)
    if d < 0.06:
        return "negligible"
    if d < 0.14:
        return "small"
    if d < 0.21:
        return "medium"
    return "large"


def statistical_tests(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for n, sub in runs.groupby("n_cities"):
        a = sub.loc[sub.algorithm == "ACO", "best_length"].to_numpy()
        g = sub.loc[sub.algorithm == "GA", "best_length"].to_numpy()
        if len(a) == 0 or len(g) == 0:
            continue
        p = np.nan
        if mannwhitneyu is not None and len(a) > 1 and len(g) > 1 and not (
                np.allclose(a, a[0]) and np.allclose(g, a[0])):
            try:
                p = float(mannwhitneyu(a, g, alternative="two-sided").pvalue)
            except ValueError:
                p = np.nan
        elif np.allclose(a, g.mean()) and np.allclose(g, g.mean()):
            p = 1.0
        a12 = vargha_delaney_a12(a, g)
        rows.append({"n_cities": n, "aco_mean": a.mean(), "ga_mean": g.mean(),
                     "mann_whitney_p": p, "a12_aco_better": a12,
                     "effect_size": effect_label(a12),
                     "significant": bool(p < 0.05) if not math.isnan(p) else False})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Conclusion generator
# --------------------------------------------------------------------------- #
def _fmt(x: float, d: int = 1) -> str:
    return f"{x:,.{d}f}"


def _rel(a: float, b: float) -> float:
    return 100.0 * (b - a) / b if b else 0.0


def generate_conclusion(runs: pd.DataFrame, budget_note: str, budget_mode: str = "evaluations") -> dict:
    """Return {"headline": str, "bullets": [str], "per_size": [dict]} built
    purely from the measured results."""
    summ = summarize(runs)
    tests = statistical_tests(runs)
    per_size, bullets = [], []
    score = {"ACO": 0, "GA": 0, "tie": 0}

    for n in sorted(summ.n_cities.unique()):
        s = summ[summ.n_cities == n].set_index("algorithm")
        if not set(ALGOS) <= set(s.index):
            continue
        A, G = s.loc["ACO"], s.loc["GA"]
        t = tests[tests.n_cities == n]
        p = float(t.mann_whitney_p.iloc[0]) if len(t) else np.nan
        sig = bool(t.significant.iloc[0]) if len(t) else False
        eff = t.effect_size.iloc[0] if len(t) else "n/a"

        if math.isclose(A["mean"], G["mean"], rel_tol=1e-9):
            quality_winner = "tie"
        elif sig or (math.isnan(p) and abs(_rel(min(A["mean"], G["mean"]), max(A["mean"], G["mean"]))) > 0.5):
            quality_winner = "ACO" if A["mean"] < G["mean"] else "GA"
        else:
            quality_winner = "tie"
        score[quality_winner] += 1

        better, worse = (A, G) if A["mean"] <= G["mean"] else (G, A)
        bname = "ACO" if better is A else "GA"
        faster = "ACO" if A["mean_runtime_s"] < G["mean_runtime_s"] else "GA"
        std_tol = 1e-6 * max(A["mean"], G["mean"])
        steadier = ("both" if abs(A["std"] - G["std"]) <= std_tol
                    else "ACO" if A["std"] < G["std"] else "GA")
        n_runs = int(min(A["runs"], G["runs"]))
        p_txt = f"p = {p:.3g}" if not math.isnan(p) else "test not applicable"

        if math.isclose(A["mean"], G["mean"], rel_tol=1e-9):
            q_sentence = (f"**{n} cities:** both algorithms reached the same mean tour length "
                          f"({_fmt(A['mean'])}).")
        elif quality_winner == "tie":
            q_sentence = (f"**{n} cities:** {bname}'s mean tour was {_fmt(_rel(better['mean'], worse['mean']), 2)}% shorter "
                          f"({_fmt(better['mean'])} vs {_fmt(worse['mean'])}), but the difference is not statistically "
                          f"significant ({p_txt}, {n_runs} runs per algorithm)"
                          + (" – more runs are needed for a firm verdict." if n_runs < 10 else "."))
        else:
            q_sentence = (f"**{n} cities:** {bname} found shorter tours on average "
                          f"({_fmt(better['mean'])} vs {_fmt(worse['mean'])}, "
                          f"{_fmt(_rel(better['mean'], worse['mean']), 2)}% shorter; {p_txt}, {eff} effect).")
        detail = f" Mean gap to best known: ACO {_fmt(A['mean_gap_pct'], 2)}%, GA {_fmt(G['mean_gap_pct'], 2)}%."
        if budget_mode == "time":
            ae, ge = A["mean_evaluations"], G["mean_evaluations"]
            more = "ACO" if ae > ge else "GA"
            detail += (f" With equal time, {more} evaluated more tours "
                       f"({_fmt(max(ae, ge), 0)} vs {_fmt(min(ae, ge), 0)} per run).")
        else:
            detail += (f" {faster} was faster in wall-clock time "
                       f"({_fmt(min(A['mean_runtime_s'], G['mean_runtime_s']), 3)} s vs "
                       f"{_fmt(max(A['mean_runtime_s'], G['mean_runtime_s']), 3)} s per run).")
        if steadier != "both":
            detail += (f" {steadier} was more consistent (σ = "
                       f"{_fmt(min(A['std'], G['std']), 2)} vs {_fmt(max(A['std'], G['std']), 2)}).")
        else:
            detail += f" Both were equally consistent (σ = {_fmt(A['std'], 2)})."
        a_t, g_t = A["mean_evals_to_target"], G["mean_evals_to_target"]
        if not (math.isnan(a_t) and math.isnan(g_t)):
            reach = (f" Within {SUCCESS_TOL_PCT:g}% of best known: ACO reached it in "
                     f"{_fmt(100 * A['target_reach_rate'], 0)}% of runs, GA in {_fmt(100 * G['target_reach_rate'], 0)}%")
            if not math.isnan(a_t) and not math.isnan(g_t):
                quick = "ACO" if a_t < g_t else "GA"
                reach += (f"; {quick} got there with fewer tour evaluations on average "
                          f"({_fmt(min(a_t, g_t), 0)} vs {_fmt(max(a_t, g_t), 0)}).")
            else:
                reach += "."
            detail += reach
        bullets.append(q_sentence + detail)
        per_size.append({"n_cities": n, "quality_winner": quality_winner, "faster": faster,
                         "more_consistent": steadier, "p_value": p})

    sizes = len(per_size)
    if sizes == 0:
        return {"headline": "Not enough results to compare.", "bullets": [], "per_size": []}
    if score["ACO"] > score["GA"]:
        head = (f"ACO achieved better solution quality in {score['ACO']} of {sizes} problem size(s)"
                + (f" (GA: {score['GA']}, ties: {score['tie']})" if sizes > 1 else "") + " under the current experimental conditions.")
    elif score["GA"] > score["ACO"]:
        head = (f"GA achieved better solution quality in {score['GA']} of {sizes} problem size(s)"
                + (f" (ACO: {score['ACO']}, ties: {score['tie']})" if sizes > 1 else "") + " under the current experimental conditions.")
    else:
        head = ("Neither algorithm was consistently better in solution quality under the current "
                f"experimental conditions (ACO wins: {score['ACO']}, GA wins: {score['GA']}, ties: {score['tie']}).")
    if budget_mode != "time":
        fast_counts = pd.Series([d["faster"] for d in per_size]).value_counts()
        head += f" {fast_counts.idxmax()} had the lower mean execution time in {fast_counts.max()} of {sizes} size(s)."
    bullets.append(f"_Budget: {budget_note}. Conclusions hold only for these settings; "
                   "change parameters or budget in the Experiment Manager to test other conditions._")
    return {"headline": head, "bullets": bullets, "per_size": per_size}
