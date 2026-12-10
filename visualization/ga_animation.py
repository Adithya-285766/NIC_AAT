"""GA visualisations built from the *recorded* execution of a run
(``GAResult.snapshots`` and ``GAResult.op_logs``): real populations, real
tournaments, real crossover cut points and real mutations."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from algorithms.genetic_algorithm import GAResult
from simulation.tsp import TSPInstance, tour_length
from visualization.aco_animation import frame_indices
from visualization.route_visualizer import city_trace, route_trace, route_xy, tours_xy
from visualization.style import (CITY_COLOR, GA_COLOR, GA_DARK, MUTATION_COLOR, NEUTRAL_CELL, TEXT,
                                 TEXT_2, add_player, base_layout, map_axes, rgba)

PARENT_A_CELL = "#9dc8f7"     # blue tint – genes inherited from parent A
PARENT_B_CELL = "#8fe3cf"     # aqua tint – genes inherited from parent B
MUTATION_CELL = "#c4b8f7"     # violet tint – genes moved by mutation
PARENT_B_LINE = "#00a888"


def best_so_far_tours(result: GAResult) -> list[np.ndarray]:
    pops, lens = result.snapshots["population"], result.snapshots["lengths"]
    out, best, best_len = [], None, np.inf
    for g in range(len(pops)):
        i = int(np.argmin(lens[g]))
        if lens[g][i] < best_len:
            best_len, best = lens[g][i], pops[g][i]
        out.append(best)
    return out


# --------------------------------------------------------------------------- #
def evolution_figure(instance: TSPInstance, result: GAResult, max_frames: int = 60,
                     frame_ms: int = 300, cloud: int = 14, height: int = 580) -> go.Figure:
    S, H, p = result.snapshots, result.history, result.params
    coords = instance.coords
    G = len(S["population"])
    P = p.population_size
    bsf = best_so_far_tours(result)
    idx = frame_indices(G, max_frames)
    sample = np.random.default_rng(3).choice(P, size=min(cloud, P), replace=False)
    ymin = float(H["best_so_far"].min()) * 0.97
    ymax = float(np.percentile(S["lengths"][0], 98)) * 1.03
    ranks = np.arange(1, P + 1)

    def traces_at(g: int) -> list:
        pop, lens = S["population"][g].astype(int), S["lengths"][g]
        order = np.argsort(lens)
        tr = []
        x, y = tours_xy(coords, pop[sample])
        tr.append(go.Scatter(x=x, y=y, mode="lines", line=dict(color=rgba(GA_COLOR, 0.13), width=1),
                             name=f"{len(sample)} sampled chromosomes", hoverinfo="skip"))
        x, y = route_xy(coords, pop[order[0]])
        tr.append(go.Scatter(x=x, y=y, mode="lines", line=dict(color=TEXT_2, width=1.4, dash="dash"),
                             name="Best of this generation", hoverinfo="skip"))
        x, y = route_xy(coords, bsf[g])
        tr.append(go.Scatter(x=x, y=y, mode="lines", line=dict(color=GA_DARK, width=3.2),
                             name="Best so far", hoverinfo="skip"))
        tr.append(city_trace(coords, labels=False, size=9))
        sl = lens[order]
        is_elite = np.zeros(P, dtype=bool)
        is_elite[:p.elitism] = True
        tr.append(go.Scatter(x=ranks[~is_elite], y=sl[~is_elite], mode="markers",
                             marker=dict(size=6, color=rgba(GA_COLOR, 0.55)), name="Chromosome",
                             showlegend=False, hovertemplate="rank %{x}: %{y:.1f}<extra></extra>"))
        tr.append(go.Scatter(x=ranks[is_elite] if p.elitism else [None], y=sl[is_elite] if p.elitism else [None],
                             mode="markers", marker=dict(size=11, color=GA_DARK, symbol="diamond",
                                                         line=dict(width=1.5, color="white")),
                             name="Elite (kept unchanged)", showlegend=False,
                             hovertemplate="elite rank %{x}: %{y:.1f}<extra></extra>"))
        tr.append(go.Scatter(x=[1, P], y=[lens.mean()] * 2, mode="lines",
                             line=dict(color=TEXT_2, width=1.2, dash="dot"), showlegend=False,
                             hovertemplate="population mean %{y:.1f}<extra></extra>"))
        return tr

    def title_at(g: int) -> str:
        return (f"Generation {g}/{G - 1} · best {H['gen_best'][g]:,.1f} · mean {H['gen_mean'][g]:,.1f} · "
                f"diversity {H['diversity'][g]:.2f} · crossovers {H['crossovers'][g]} · mutations {H['mutations'][g]}")

    fig = make_subplots(rows=1, cols=2, column_widths=[0.56, 0.44], horizontal_spacing=0.06,
                        subplot_titles=("Population routes", "Population sorted by tour length"))
    first = traces_at(int(idx[0]))
    for k, tr in enumerate(first):
        fig.add_trace(tr, row=1, col=1 if k < 4 else 2)
    fig.frames = [go.Frame(data=traces_at(int(g)), name=str(int(g)), traces=list(range(len(first))),
                           layout=go.Layout(title_text=title_at(int(g)))) for g in idx]
    base_layout(fig, height=height, title=title_at(int(idx[0])), margin=dict(l=10, r=10, t=105, b=90))
    map_axes(fig, row=1, col=1)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_xaxes(range=[0, P + 1], title="rank in population (1 = shortest tour)", row=1, col=2)
    fig.update_yaxes(range=[ymin, ymax], title="tour length", row=1, col=2)
    fig.update_annotations(font=dict(size=12, color=TEXT_2))
    fig.update_layout(legend=dict(x=0, xanchor="left", y=1.075, yanchor="bottom"),
                      title=dict(y=0.985, yanchor="top"))
    return add_player(fig, [str(int(g)) for g in idx], frame_ms, prefix="Generation ", y=-0.04,
                      accent=GA_COLOR)


# --------------------------------------------------------------------------- #
def _cell_codes(log: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rows: parent A, parent B, child after crossover, child after mutation.
    Codes: 0 neutral, 1 from A, 2 from B, 3 moved by mutation."""
    p1, p2, pre, child = (np.asarray(log[k]) for k in ("p1", "p2", "child_pre", "child"))
    n = len(p1)
    a, b = log["cut"]
    codes = np.zeros((4, n))
    if log["crossover"]:
        seg = np.zeros(n, dtype=bool)
        seg[a:b + 1] = True
        codes[0, seg] = 1
        from_a = set(p1[a:b + 1].tolist())
        codes[1] = [0 if c in from_a else 2 for c in p2]
        codes[2] = np.where(seg, 1, 2)
    else:
        codes[0] = 1
        codes[2] = 1
    codes[3] = codes[2]
    if log["mutation"] is not None:
        changed = pre != child
        codes[3, changed] = 3
    labels = np.vstack([p1, p2, pre, child])
    return codes, labels


def chromosome_figure(log: dict, height: int = 300) -> go.Figure:
    codes, labels = _cell_codes(log)
    n = codes.shape[1]
    rows = [f"Parent A · {log['parent_len'][0]:,.1f}", f"Parent B · {log['parent_len'][1]:,.1f}",
            "Child after crossover", f"Child after mutation · {log['child_len']:,.1f}"]
    cs = [NEUTRAL_CELL, PARENT_A_CELL, PARENT_B_CELL, MUTATION_CELL]
    scale = []
    for i, c in enumerate(cs):
        scale += [[i / 4, c], [(i + 1) / 4, c]]
    fig = go.Figure(go.Heatmap(
        z=codes, x=list(range(n)), y=rows, zmin=-0.5, zmax=3.5, colorscale=scale, showscale=False,
        text=labels.astype(int).astype(str), texttemplate="%{text}" if n <= 50 else "",
        textfont=dict(size=10 if n <= 30 else 8, color=TEXT), xgap=2, ygap=4,
        hovertemplate="%{y}<br>position %{x} → city %{text}<extra></extra>"))
    if log["crossover"]:
        a, b = log["cut"]
        for xv in (a - 0.5, b + 0.5):
            fig.add_shape(type="line", x0=xv, x1=xv, y0=-0.5, y1=2.5, line=dict(color=GA_DARK, width=2, dash="dot"))
    if log["mutation"] is not None:
        i, j = log["mutation"]
        fig.add_shape(type="rect", x0=i - 0.5, x1=j + 0.5, y0=2.5, y1=3.5,
                      line=dict(color=MUTATION_COLOR, width=2), fillcolor="rgba(0,0,0,0)")
    for label, color in (("from parent A", PARENT_A_CELL), ("from parent B", PARENT_B_CELL),
                         ("moved by mutation", MUTATION_CELL)):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=label,
                                 marker=dict(size=12, symbol="square", color=color)))
    base_layout(fig, height=height, margin=dict(l=10, r=10, t=30, b=10))
    fig.update_xaxes(title="gene position in chromosome", showgrid=False, dtick=1 if n <= 20 else 5)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(plot_bgcolor="white")
    return fig


def operator_routes_figure(instance: TSPInstance, log: dict, height: int = 330) -> go.Figure:
    coords, d = instance.coords, instance.distances
    items = [("Parent A", log["p1"], GA_COLOR), ("Parent B", log["p2"], PARENT_B_LINE),
             ("Child", log["child"], GA_DARK)]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.03,
                        subplot_titles=[f"{nm} · {tour_length(t, d):,.1f}" for nm, t, _ in items])
    for c, (nm, t, color) in enumerate(items, start=1):
        fig.add_trace(route_trace(coords, t, color, width=2.2, name=nm, showlegend=False), row=1, col=c)
        fig.add_trace(city_trace(coords, labels=False, size=7), row=1, col=c)
        map_axes(fig, row=1, col=c)
        fig.update_yaxes(scaleanchor=f"x{'' if c == 1 else c}", scaleratio=1, row=1, col=c)
    base_layout(fig, height=height, legend=False, margin=dict(l=5, r=5, t=35, b=5))
    fig.update_annotations(font=dict(size=12, color=TEXT_2))
    return fig


def tournament_figure(log: dict, gen_lengths: np.ndarray, height: int = 260) -> go.Figure | None:
    if log.get("contestants") is None:
        return None
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Tournament → Parent A", "Tournament → Parent B"),
                        horizontal_spacing=0.12)
    for c, (cont, winner) in enumerate(zip(log["contestants"], log["parent_idx"]), start=1):
        vals = gen_lengths[cont]
        colors = [GA_DARK if i == winner else rgba(GA_COLOR, 0.35) for i in cont]
        fig.add_trace(go.Bar(x=[f"#{i}" for i in cont], y=vals, marker=dict(color=colors, cornerradius=4),
                             text=[f"{v:,.0f}" for v in vals], textposition="outside",
                             textfont=dict(color=TEXT_2, size=11),
                             hovertemplate="chromosome %{x}<br>length %{y:.1f}<extra></extra>",
                             showlegend=False), row=1, col=c)
        fig.update_yaxes(range=[0, float(vals.max()) * 1.18], title="tour length" if c == 1 else None,
                         row=1, col=c)
    base_layout(fig, height=height, legend=False, margin=dict(l=10, r=10, t=35, b=10))
    fig.update_annotations(font=dict(size=12, color=TEXT_2))
    fig.update_layout(bargap=0.35)
    return fig


def population_grid_figure(instance: TSPInstance, pop: np.ndarray, lens: np.ndarray, elitism: int,
                           k: int = 12, cols: int = 4, height: int = 560) -> go.Figure:
    order = np.argsort(lens)[:k]
    rows = int(np.ceil(len(order) / cols))
    titles = [f"#{r + 1} · {lens[i]:,.1f}{' · elite' if r < elitism else ''}" for r, i in enumerate(order)]
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, horizontal_spacing=0.02,
                        vertical_spacing=0.07)
    for r, i in enumerate(order):
        rr, cc = r // cols + 1, r % cols + 1
        color = GA_DARK if r < elitism else GA_COLOR
        fig.add_trace(route_trace(instance.coords, pop[i].astype(int), color, width=1.8, showlegend=False),
                      row=rr, col=cc)
        fig.add_trace(go.Scatter(x=instance.coords[:, 0], y=instance.coords[:, 1], mode="markers",
                                 marker=dict(size=4, color=CITY_COLOR), hoverinfo="skip", showlegend=False),
                      row=rr, col=cc)
        map_axes(fig, row=rr, col=cc, pad=3)
    base_layout(fig, height=height, legend=False, margin=dict(l=5, r=5, t=30, b=5))
    fig.update_annotations(font=dict(size=11, color=TEXT_2))
    return fig
