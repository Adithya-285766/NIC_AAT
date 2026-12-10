"""Analysis charts: convergence, distributions, timing, scaling, diversity.

Rules followed throughout: one y-axis per chart, ACO = orange, GA = blue
(colour follows the algorithm, never its rank), thin marks, legend for 2+
series, unified hover on line charts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from simulation.metrics import mean_curve_on_grid
from visualization.style import (ALGO_COLORS, ACO_COLOR, ACO_DARK, GA_COLOR, GA_DARK, MUTATION_COLOR,
                                 REFERENCE_COLOR, TEXT_2, base_layout, rgba)

ALGO_ORDER = ["ACO", "GA"]
X_LABELS = {"evaluations": "tour evaluations", "iteration": "iteration / generation", "elapsed": "time (s)"}


def _ref_line(fig: go.Figure, y: float | None, label: str) -> None:
    if y is None:
        return
    fig.add_hline(y=y, line=dict(color=REFERENCE_COLOR, width=1.2, dash="dash"),
                  annotation_text=label, annotation_position="top right",
                  annotation_font=dict(size=11, color=TEXT_2))


# --------------------------------------------------------------------------- #
# Single-run charts (simulation pages)
# --------------------------------------------------------------------------- #
def run_convergence_figure(history: dict, algo: str, reference: float | None = None,
                           marker_at: int | None = None, height: int = 360,
                           x0: int = 1) -> go.Figure:
    """Best-so-far, iteration best and population/colony mean for one run."""
    c, dark = (ACO_COLOR, ACO_DARK) if algo == "ACO" else (GA_COLOR, GA_DARK)
    best_key, mean_key = ("iter_best", "iter_mean") if algo == "ACO" else ("gen_best", "gen_mean")
    x = np.arange(x0, x0 + len(history["best_so_far"]))
    unit = "iteration" if algo == "ACO" else "generation"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=history[mean_key], mode="lines", name=f"{unit.title()} mean",
                             line=dict(color=rgba(c, 0.45), width=1.5)))
    fig.add_trace(go.Scatter(x=x, y=history[best_key], mode="lines", name=f"{unit.title()} best",
                             line=dict(color=c, width=1.5)))
    fig.add_trace(go.Scatter(x=x, y=history["best_so_far"], mode="lines", name="Best so far",
                             line=dict(color=dark, width=2.5)))
    if marker_at is not None:
        fig.add_vline(x=marker_at, line=dict(color=TEXT_2, width=1, dash="dot"))
    _ref_line(fig, reference, "best known")
    base_layout(fig, height=height)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title=unit)
    fig.update_yaxes(title="tour length")
    return fig


def single_series_figure(x, y, color: str, x_title: str, y_title: str, name: str,
                         height: int = 300, marker_at: int | None = None,
                         y_range: list | None = None) -> go.Figure:
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", line=dict(color=color, width=2), name=name,
                               hovertemplate=f"{x_title} %{{x}}<br>{y_title} %{{y:.3g}}<extra></extra>"))
    if marker_at is not None:
        fig.add_vline(x=marker_at, line=dict(color=TEXT_2, width=1, dash="dot"))
    base_layout(fig, height=height, legend=False)
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title=y_title, range=y_range)
    return fig


def operator_activity_figure(history: dict, height: int = 300) -> go.Figure:
    x = np.arange(len(history["crossovers"]))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=history["crossovers"], name="Crossovers", marker_color=rgba(GA_COLOR, 0.7)))
    fig.add_trace(go.Bar(x=x, y=history["mutations"], name="Mutations", marker_color=rgba(MUTATION_COLOR, 0.75)))
    base_layout(fig, height=height)
    fig.update_layout(barmode="group", bargap=0.1, hovermode="x unified")
    fig.update_xaxes(title="generation")
    fig.update_yaxes(title="operations per generation")
    return fig


# --------------------------------------------------------------------------- #
# Experiment charts (comparative analysis)
# --------------------------------------------------------------------------- #
def convergence_band_figure(curves: dict, n: int, x_key: str = "evaluations",
                            best_known: float | None = None, algos=ALGO_ORDER,
                            height: int = 400, title: str | None = None) -> go.Figure:
    """Mean best-so-far across runs with a min–max band, per algorithm."""
    fig = go.Figure()
    xmax = max(float(np.max(c[x_key])) for a in algos for c in curves.get((a, n), []))
    grid = np.linspace(0, xmax, 250) if x_key != "iteration" else np.arange(0, int(xmax) + 1)
    for a in algos:
        runs = curves.get((a, n), [])
        if not runs:
            continue
        Y = mean_curve_on_grid(runs, x_key, grid)
        ok = ~np.all(np.isnan(Y), axis=0)
        g = grid[ok]
        with np.errstate(all="ignore"):
            mean, lo, hi = np.nanmean(Y[:, ok], 0), np.nanmin(Y[:, ok], 0), np.nanmax(Y[:, ok], 0)
        col = ALGO_COLORS[a]
        fig.add_trace(go.Scatter(x=np.r_[g, g[::-1]], y=np.r_[hi, lo[::-1]], fill="toself",
                                 fillcolor=rgba(col, 0.13), line=dict(width=0), hoverinfo="skip",
                                 name=f"{a} min–max", showlegend=False, legendgroup=a))
        fig.add_trace(go.Scatter(x=g, y=mean, mode="lines", line=dict(color=col, width=2.2),
                                 name=f"{a} mean of {len(runs)} runs", legendgroup=a,
                                 hovertemplate=f"{a}: %{{y:.1f}}<extra></extra>"))
    _ref_line(fig, best_known, "best known")
    base_layout(fig, height=height, title=title)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title=X_LABELS.get(x_key, x_key))
    fig.update_yaxes(title="best tour length so far")
    return fig


def metric_bars_figure(summary: pd.DataFrame, n: int, best_known: float | None = None,
                       height: int = 380) -> go.Figure:
    """Best / mean / worst tour length per algorithm (grouped bars)."""
    s = summary[summary.n_cities == n].set_index("algorithm")
    stats = [("best", "Best"), ("mean", "Average"), ("worst", "Worst")]
    fig = go.Figure()
    for a in ALGO_ORDER:
        if a not in s.index:
            continue
        vals = [s.loc[a, k] for k, _ in stats]
        err = [0, s.loc[a, "std"], 0]
        fig.add_trace(go.Bar(x=[lbl for _, lbl in stats], y=vals, name=a,
                             marker=dict(color=ALGO_COLORS[a], cornerradius=4),
                             error_y=dict(type="data", array=err, color=TEXT_2, thickness=1.2, width=5),
                             text=[f"{v:,.1f}" for v in vals], textposition="outside",
                             textfont=dict(size=11, color=TEXT_2),
                             hovertemplate=f"{a} %{{x}}: %{{y:.2f}}<extra></extra>"))
    lo = float(s[["best"]].min().iloc[0]) if len(s) else 0
    hi = float(s[["worst"]].max().iloc[0]) if len(s) else 1
    _ref_line(fig, best_known, "best known")
    base_layout(fig, height=height)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(title="tour length", range=[lo * 0.93, hi * 1.05])
    return fig


def distribution_figure(runs: pd.DataFrame, n: int, column: str = "best_length",
                        y_title: str = "best tour length", height: int = 380) -> go.Figure:
    sub = runs[runs.n_cities == n]
    fig = go.Figure()
    for a in ALGO_ORDER:
        v = sub.loc[sub.algorithm == a, column]
        if v.empty:
            continue
        fig.add_trace(go.Box(y=v, name=a, marker=dict(color=ALGO_COLORS[a], size=7, opacity=0.8),
                             line=dict(color=ALGO_COLORS[a], width=1.5), fillcolor=rgba(ALGO_COLORS[a], 0.15),
                             boxpoints="all", jitter=0.35, pointpos=0, boxmean=True,
                             customdata=sub.loc[sub.algorithm == a, "run"],
                             hovertemplate=f"{a} run %{{customdata}}: %{{y:.3f}}<extra></extra>"))
    base_layout(fig, height=height, legend=False)
    fig.update_yaxes(title=y_title)
    return fig


def per_run_figure(runs: pd.DataFrame, n: int, height: int = 360) -> go.Figure:
    """Each run's final best tour, with the across-run mean as a dashed line."""
    sub = runs[runs.n_cities == n]
    fig = go.Figure()
    for a in ALGO_ORDER:
        d = sub[sub.algorithm == a].sort_values("run")
        if d.empty:
            continue
        fig.add_trace(go.Scatter(x=d.run + 1, y=d.best_length, mode="lines+markers", name=a,
                                 line=dict(color=ALGO_COLORS[a], width=2),
                                 marker=dict(size=8, line=dict(width=2, color="white")),
                                 hovertemplate=f"{a} run %{{x}}: %{{y:.2f}}<extra></extra>"))
        fig.add_hline(y=d.best_length.mean(), line=dict(color=ALGO_COLORS[a], width=1, dash="dash"))
    base_layout(fig, height=height)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="independent run (seed = base seed + run − 1)", dtick=1)
    fig.update_yaxes(title="best tour length")
    return fig


def scaling_figure(summary: pd.DataFrame, metric: str = "mean_gap_pct", height: int = 360) -> go.Figure:
    labels = {"mean_gap_pct": "mean gap to best known (%)", "mean_runtime_s": "mean runtime per run (s)",
              "mean": "mean best tour length", "cv_pct": "coefficient of variation (%)",
              "success_rate": "success rate (within 1%)"}
    err_col = {"mean_runtime_s": "std_runtime_s", "mean": "std"}.get(metric)
    fig = go.Figure()
    for a in ALGO_ORDER:
        d = summary[summary.algorithm == a].sort_values("n_cities")
        if d.empty:
            continue
        y = d[metric] * (100 if metric == "success_rate" else 1)
        fig.add_trace(go.Scatter(
            x=d.n_cities, y=y, mode="lines+markers", name=a, line=dict(color=ALGO_COLORS[a], width=2),
            marker=dict(size=9, line=dict(width=2, color="white")),
            error_y=dict(type="data", array=d[err_col], color=rgba(ALGO_COLORS[a], 0.6), thickness=1.2)
            if err_col else None,
            hovertemplate=f"{a} · %{{x}} cities: %{{y:.3g}}<extra></extra>"))
    base_layout(fig, height=height)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="number of cities", tickvals=sorted(summary.n_cities.unique()))
    fig.update_yaxes(title=labels.get(metric, metric).replace("(within 1%)", "(%)"), rangemode="tozero")
    return fig


def runtime_figure(runs: pd.DataFrame, n: int, height: int = 360) -> go.Figure:
    return distribution_figure(runs, n, "runtime_s", "execution time per run (s)", height)


def experiments_comparison_figure(table: pd.DataFrame, metric: str, y_title: str,
                                  height: int = 380) -> go.Figure:
    """table columns: experiment, algorithm, <metric>."""
    fig = go.Figure()
    for a in ALGO_ORDER:
        d = table[table.algorithm == a]
        if d.empty:
            continue
        fig.add_trace(go.Bar(x=d.experiment, y=d[metric], name=a, marker=dict(color=ALGO_COLORS[a], cornerradius=4),
                             text=[f"{v:,.2f}" for v in d[metric]], textposition="outside",
                             textfont=dict(size=11, color=TEXT_2),
                             hovertemplate=f"{a} · %{{x}}: %{{y:.3f}}<extra></extra>"))
    base_layout(fig, height=height)
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_yaxes(title=y_title, rangemode="tozero")
    return fig


def convergence_runs_figure(curves: dict, algo: str, n: int, x_key: str = "evaluations",
                            best_known: float | None = None, y_range: list | None = None,
                            height: int = 360) -> go.Figure:
    """Every run's best-so-far curve (thin) plus the across-run mean (bold)."""
    runs = curves.get((algo, n), [])
    col = ALGO_COLORS[algo]
    dark = ACO_DARK if algo == "ACO" else GA_DARK
    fig = go.Figure()
    for r, c in enumerate(runs):
        fig.add_trace(go.Scatter(x=c[x_key], y=c["best_so_far"], mode="lines",
                                 line=dict(color=rgba(col, 0.35), width=1, shape="hv"),
                                 name="individual runs", legendgroup="runs", showlegend=r == 0,
                                 hovertemplate=f"run {r + 1}: %{{y:.1f}}<extra></extra>"))
    if runs:
        xmax = max(float(np.max(c[x_key])) for c in runs)
        grid = np.linspace(0, xmax, 250) if x_key != "iteration" else np.arange(0, int(xmax) + 1)
        Y = mean_curve_on_grid(runs, x_key, grid)
        ok = ~np.all(np.isnan(Y), axis=0)
        with np.errstate(all="ignore"):
            fig.add_trace(go.Scatter(x=grid[ok], y=np.nanmean(Y[:, ok], 0), mode="lines",
                                     line=dict(color=dark, width=2.6), name=f"mean of {len(runs)} runs",
                                     hovertemplate="mean: %{y:.1f}<extra></extra>"))
    _ref_line(fig, best_known, "best known")
    base_layout(fig, height=height, title=f"{algo} convergence ({n} cities)")
    fig.update_xaxes(title=X_LABELS.get(x_key, x_key))
    fig.update_yaxes(title="best tour length so far", range=y_range)
    return fig
