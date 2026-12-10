"""ACO visualisations built from the *recorded* execution of a run
(``ACOResult.snapshots``): pheromone matrices, every ant's tour and length.
Nothing here is decorative – every frame is a real algorithm state."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from algorithms.aco import ACOResult
from simulation.tsp import TSPInstance
from visualization.route_visualizer import city_trace, route_xy, segments_xy, tours_xy
from visualization.style import (ACO_COLOR, ACO_DARK, CITY_COLOR, TEXT_2, add_player, base_layout,
                                 map_axes, rgba)

N_BINS = 5
BIN_EDGES = np.array([0.08, 0.25, 0.45, 0.65, 0.85, 1.0001])
MAX_DRAWN_EDGES = 350
ANT_GLYPH = "🐜"


# --------------------------------------------------------------------------- #
def pheromone_traces(coords: np.ndarray, tau: np.ndarray, vmin: float | None = None,
                     vmax: float | None = None, legend: bool = True, faint: bool = False) -> list[go.Scatter]:
    """Pheromone on every edge, binned into N_BINS line traces whose width and
    opacity grow with τ (normalised to [vmin, vmax])."""
    n = len(tau)
    iu = np.triu_indices(n, 1)
    vals = tau[iu]
    lo = vals.min() if vmin is None else vmin
    hi = vals.max() if vmax is None else vmax
    rel = (vals - lo) / (hi - lo) if hi > lo else np.zeros_like(vals)
    keep = rel >= BIN_EDGES[0]
    if keep.sum() > MAX_DRAWN_EDGES:
        thr = np.sort(rel[keep])[-MAX_DRAWN_EDGES]
        keep &= rel >= thr
    traces = []
    for b in range(N_BINS):
        m = keep & (rel >= BIN_EDGES[b]) & (rel < BIN_EDGES[b + 1])
        x, y = segments_xy(coords, zip(iu[0][m], iu[1][m]))
        traces.append(go.Scatter(
            x=x or [None], y=y or [None], mode="lines",
            line=dict(color=rgba(ACO_COLOR, (0.06 + 0.08 * b) if faint else (0.14 + 0.17 * b)),
                      width=(0.6 + 0.9 * b) if faint else (0.8 + 1.5 * b)),
            name="Pheromone (thicker = stronger)", legendgroup="pher",
            showlegend=legend and b == N_BINS - 1, hoverinfo="skip"))
    return traces


def best_so_far_tours(result: ACOResult) -> list[np.ndarray]:
    tours, lengths = result.snapshots["tours"], result.snapshots["lengths"]
    out, best, best_len = [], None, np.inf
    for t in range(len(tours)):
        i = int(np.argmin(lengths[t]))
        if lengths[t][i] < best_len:
            best_len, best = lengths[t][i], tours[t][i]
        out.append(best)
    return out


def frame_indices(total: int, max_frames: int) -> np.ndarray:
    return np.unique(np.linspace(0, total - 1, min(total, max_frames)).round().astype(int))


# --------------------------------------------------------------------------- #
def colony_evolution_figure(instance: TSPInstance, result: ACOResult, max_frames: int = 60,
                            frame_ms: int = 300, height: int = 580) -> go.Figure:
    """Across iterations: pheromone trails, iteration-best and best-so-far
    tours, with the convergence curve drawn in sync."""
    S, H = result.snapshots, result.history
    coords = instance.coords
    I = len(S["tours"])
    bsf_tours = best_so_far_tours(result)
    idx = frame_indices(I, max_frames)
    iters = np.arange(1, I + 1)
    ymin = float(H["best_so_far"].min()) * 0.97
    ymax = float(H["iter_best"].max()) * 1.03

    def traces_at(t: int) -> list:
        tours_t, len_t = S["tours"][t], S["lengths"][t]
        ib = int(np.argmin(len_t))
        tr = pheromone_traces(coords, S["tau"][t + 1])
        x, y = route_xy(coords, tours_t[ib])
        tr.append(go.Scatter(x=x, y=y, mode="lines", line=dict(color=TEXT_2, width=1.4, dash="dash"),
                             name="Iteration-best tour", hoverinfo="skip"))
        x, y = route_xy(coords, bsf_tours[t])
        tr.append(go.Scatter(x=x, y=y, mode="lines", line=dict(color=ACO_DARK, width=3.2),
                             name="Best-so-far tour", hoverinfo="skip"))
        tr.append(city_trace(coords, labels=False, size=9))
        tr.append(go.Scatter(x=iters[:t + 1], y=H["iter_best"][:t + 1], mode="lines",
                             line=dict(color=rgba(ACO_COLOR, 0.45), width=1.5),
                             name="Iteration best", showlegend=False,
                             hovertemplate="iter %{x}: %{y:.1f}<extra>iteration best</extra>"))
        tr.append(go.Scatter(x=iters[:t + 1], y=H["best_so_far"][:t + 1], mode="lines",
                             line=dict(color=ACO_DARK, width=2.2), name="Best so far", showlegend=False,
                             hovertemplate="iter %{x}: %{y:.1f}<extra>best so far</extra>"))
        tr.append(go.Scatter(x=[t + 1], y=[H["best_so_far"][t]], mode="markers",
                             marker=dict(size=10, color=ACO_DARK, line=dict(width=2, color="white")),
                             showlegend=False, hoverinfo="skip"))
        return tr

    def title_at(t: int) -> str:
        return (f"Iteration {t + 1}/{I} · iteration best {H['iter_best'][t]:,.1f} · "
                f"best so far {H['best_so_far'][t]:,.1f} · λ-branching {H['branching'][t]:.2f}")

    fig = make_subplots(rows=1, cols=2, column_widths=[0.56, 0.44], horizontal_spacing=0.06,
                        subplot_titles=("Pheromone trails and tours", "Tour length per iteration"))
    first = traces_at(int(idx[0]))
    n_map = N_BINS + 3
    for k, tr in enumerate(first):
        fig.add_trace(tr, row=1, col=1 if k < n_map else 2)
    fig.frames = [go.Frame(data=traces_at(int(t)), name=str(int(t) + 1),
                           traces=list(range(len(first))),
                           layout=go.Layout(title_text=title_at(int(t)))) for t in idx]
    base_layout(fig, height=height, title=title_at(int(idx[0])), margin=dict(l=10, r=10, t=105, b=90))
    map_axes(fig, row=1, col=1)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_xaxes(range=[0, I + 1], title="iteration", row=1, col=2)
    fig.update_yaxes(range=[ymin, ymax], title="tour length", row=1, col=2)
    fig.update_annotations(font=dict(size=12, color=TEXT_2))
    fig.update_layout(legend=dict(x=0, xanchor="left", y=1.075, yanchor="bottom"),
                      title=dict(y=0.985, yanchor="top"))
    return add_player(fig, [str(int(t) + 1) for t in idx], frame_ms, prefix="Iteration ",
                      y=-0.04, accent=ACO_COLOR)


# --------------------------------------------------------------------------- #
def construction_figure(instance: TSPInstance, result: ACOResult, t: int, frame_ms: int = 350,
                        max_ants: int = 40, height: int = 600) -> go.Figure:
    """Inside iteration t: ants add one city per step (random-proportional
    rule), then evaporation, then reinforcement."""
    S, p = result.snapshots, result.params
    coords, n = instance.coords, instance.n
    tours = S["tours"][t].astype(int)
    lens = S["lengths"][t]
    focus = int(np.argmin(lens))
    shown = np.arange(min(len(tours), max_ants))
    if focus not in shown:
        shown = np.r_[shown[:-1], focus]
    tau_start, tau_end = S["tau"][t], S["tau"][t + 1]
    tau_evap = tau_start * (1 - p.rho)
    if p.variant == "MMAS":
        tau_evap = np.maximum(tau_evap, tau_end.min())
    off = ~np.eye(n, dtype=bool)
    vmax = float(max(tau_start[off].max(), tau_end[off].max()))
    jitter = np.random.default_rng(7).uniform(-1.3, 1.3, size=(len(tours), 2))

    def ants_xy(k: int):
        pos = coords[tours[shown, (k - 1) % n]] + jitter[shown]
        return pos[:, 0], pos[:, 1]

    def build(k: int | None, phase: str) -> list:
        tau = {"build": tau_start, "evap": tau_evap, "deposit": tau_end}[phase]
        tr = pheromone_traces(coords, tau, vmin=0.0, vmax=vmax, faint=True)
        closed = phase != "build" or k > n
        kk = n if k is None or k > n else k
        prefix = [tours[a, :kk] for a in shown]
        x, y = tours_xy(coords, prefix, closed=closed)
        tr.append(go.Scatter(x=x, y=y, mode="lines", line=dict(color=rgba(CITY_COLOR, 0.22), width=1),
                             name=f"Ant paths ({len(shown)} ants)", hoverinfo="skip"))
        fx, fy = route_xy(coords, tours[focus, :kk], closed=closed)
        tr.append(go.Scatter(x=fx, y=fy, mode="lines", line=dict(color=ACO_DARK, width=3),
                             name=f"Best ant of this iteration (L = {lens[focus]:,.1f})", hoverinfo="skip"))
        tr.append(city_trace(coords, labels=n <= 20, size=9))
        ax, ay = ants_xy(kk if phase == "build" and k <= n else 1)
        tr.append(go.Scatter(x=ax, y=ay, mode="text", text=[ANT_GLYPH] * len(shown),
                             textfont=dict(size=15), name="Ants", hoverinfo="skip",
                             showlegend=False))
        fpos = coords[tours[focus, (kk - 1) % n if phase == "build" and k <= n else 0]]
        tr.append(go.Scatter(x=[fpos[0]], y=[fpos[1]], mode="markers",
                             marker=dict(size=18, color=rgba(ACO_DARK, 0.25), line=dict(width=2, color=ACO_DARK)),
                             name="Tracked ant", hoverinfo="skip", showlegend=False))
        return tr

    steps = [("build", k) for k in range(1, n + 2)] + [("evap", None), ("deposit", None)]
    names, titles = [], []
    deposit_rule = {"AS": "every ant deposits Q / L_k on its edges",
                    "EAS": "every ant deposits Q / L_k + elitist bonus on the best tour",
                    "MMAS": "only the best ant deposits; τ is clamped to [τ_min, τ_max]"}[p.variant]
    for phase, k in steps:
        if phase == "build" and k <= n:
            names.append(f"step {k}")
            titles.append(f"Iteration {t + 1} · step {k}/{n} · each ant moves to an unvisited city, "
                          f"P ∝ τ<sup>{p.alpha:g}</sup>·η<sup>{p.beta:g}</sup>")
        elif phase == "build":
            names.append("return")
            titles.append(f"Iteration {t + 1} · all {len(tours)} ants return to their start city")
        elif phase == "evap":
            names.append("evaporate")
            titles.append(f"Evaporation · every trail × (1 − ρ) = {1 - p.rho:.2f}")
        else:
            names.append("reinforce")
            titles.append(f"Reinforcement · {deposit_rule}")

    fig = go.Figure(data=build(1, "build"))
    fig.frames = [go.Frame(data=build(k, ph), name=nm, layout=go.Layout(title_text=tt))
                  for (ph, k), nm, tt in zip(steps, names, titles)]
    base_layout(fig, height=height, title=titles[0], margin=dict(l=10, r=10, t=95, b=90))
    map_axes(fig)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_layout(legend=dict(x=0, xanchor="left", y=1.01, yanchor="bottom"),
                      title=dict(y=0.985, yanchor="top"))
    return add_player(fig, names, frame_ms, prefix="", y=-0.03, accent=ACO_COLOR)


# --------------------------------------------------------------------------- #
def iteration_snapshot_figure(instance: TSPInstance, result: ACOResult, t: int,
                              height: int = 520) -> go.Figure:
    """Static state at the end of iteration t (used by the step inspector)."""
    S = result.snapshots
    coords = instance.coords
    tours, lens = S["tours"][t].astype(int), S["lengths"][t]
    ib = int(np.argmin(lens))
    bsf = best_so_far_tours(result)[t]
    fig = go.Figure()
    for tr in pheromone_traces(coords, S["tau"][t + 1]):
        fig.add_trace(tr)
    x, y = tours_xy(coords, tours[:40])
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=rgba(CITY_COLOR, 0.12), width=1),
                             name="All ant tours", hoverinfo="skip"))
    x, y = route_xy(coords, tours[ib])
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=TEXT_2, width=1.5, dash="dash"),
                             name=f"Iteration best ({lens[ib]:,.1f})", hoverinfo="skip"))
    x, y = route_xy(coords, bsf)
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=ACO_DARK, width=3),
                             name=f"Best so far ({result.history['best_so_far'][t]:,.1f})", hoverinfo="skip"))
    fig.add_trace(city_trace(coords))
    base_layout(fig, height=height, margin=dict(l=10, r=10, t=40, b=10))
    map_axes(fig)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def pheromone_heatmap(tau: np.ndarray, height: int = 420, title: str | None = None) -> go.Figure:
    n = len(tau)
    z = tau.copy().astype(float)
    np.fill_diagonal(z, np.nan)
    scale = [[0, "#fff7f1"], [0.25, "#fcd3b8"], [0.5, "#f9a477"], [0.75, ACO_COLOR], [1, "#8a3608"]]
    fig = go.Figure(go.Heatmap(z=z, colorscale=scale, hovertemplate="τ(%{y}, %{x}) = %{z:.4g}<extra></extra>",
                               colorbar=dict(title=dict(text="τ", side="right"), thickness=12, outlinewidth=0)))
    base_layout(fig, height=height, title=title, legend=False)
    fig.update_xaxes(title="city j", showgrid=False, dtick=5 if n > 20 else 1)
    fig.update_yaxes(title="city i", showgrid=False, autorange="reversed", scaleanchor="x",
                     dtick=5 if n > 20 else 1)
    return fig
