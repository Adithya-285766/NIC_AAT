"""City maps, route drawings and the distance-matrix heatmap."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from simulation.tsp import TSPInstance, tour_length
from visualization.style import (BLUE_SEQ, CITY_COLOR, GRID, TEXT_2, base_layout, map_axes, rgba)


def route_xy(coords: np.ndarray, tour, closed: bool = True) -> tuple[list, list]:
    t = list(np.asarray(tour, dtype=int))
    if closed and len(t) > 0:
        t = t + [t[0]]
    return coords[t, 0].tolist(), coords[t, 1].tolist()


def segments_xy(coords: np.ndarray, pairs) -> tuple[list, list]:
    """Many disjoint segments in one trace (None-separated) – fast to render."""
    xs, ys = [], []
    for a, b in pairs:
        xs += [coords[a, 0], coords[b, 0], None]
        ys += [coords[a, 1], coords[b, 1], None]
    return xs, ys

def tours_xy(coords: np.ndarray, tours, closed: bool = True) -> tuple[list, list]:
    xs, ys = [], []
    for t in tours:
        x, y = route_xy(coords, t, closed)
        xs += x + [None]
        ys += y + [None]
    return xs, ys


def city_trace(coords: np.ndarray, labels: bool = True, size: int = 10, name: str = "Cities",
               start: int | None = None) -> go.Scatter:
    n = len(coords)
    colors = [CITY_COLOR] * n
    if start is not None:
        colors[start] = "#191919"
    return go.Scatter(
        x=coords[:, 0], y=coords[:, 1], mode="markers+text" if labels and n <= 30 else "markers",
        text=[str(i) for i in range(n)], textposition="top center",
        textfont=dict(size=9, color=TEXT_2),
        marker=dict(size=size, color=colors, line=dict(width=2, color="white")),
        name=name, hovertemplate="City %{text}<br>x=%{x:.1f}, y=%{y:.1f}<extra></extra>",
        showlegend=False,
    )


def route_trace(coords: np.ndarray, tour, color: str, width: float = 2.5, name: str = "Route",
                dash: str | None = None, opacity: float = 1.0, showlegend: bool = True) -> go.Scatter:
    x, y = route_xy(coords, tour)
    return go.Scatter(x=x, y=y, mode="lines", line=dict(color=color, width=width, dash=dash),
                      opacity=opacity, name=name, hoverinfo="skip", showlegend=showlegend)


def route_figure(instance: TSPInstance, tour=None, color: str = "#257de0", title: str | None = None,
                 height: int = 460, name: str = "Route", extra: list[go.BaseTraceType] | None = None) -> go.Figure:
    fig = go.Figure()
    for tr in extra or []:
        fig.add_trace(tr)
    if tour is not None:
        fig.add_trace(route_trace(instance.coords, tour, color, name=name))
    fig.add_trace(city_trace(instance.coords))
    base_layout(fig, height=height, title=title, legend=tour is not None)
    map_axes(fig)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def compare_routes_figure(instance: TSPInstance, routes: dict, height: int = 430) -> go.Figure:
    """routes: name -> (tour, color). Side-by-side small multiples."""
    names = list(routes)
    titles = [f"{nm} · length {tour_length(routes[nm][0], instance.distances):,.1f}" for nm in names]
    fig = make_subplots(rows=1, cols=len(names), subplot_titles=titles, horizontal_spacing=0.04)
    for c, nm in enumerate(names, start=1):
        tour, color = routes[nm]
        fig.add_trace(route_trace(instance.coords, tour, color, name=nm, showlegend=False), row=1, col=c)
        fig.add_trace(city_trace(instance.coords, labels=False, size=8), row=1, col=c)
        map_axes(fig, row=1, col=c)
    base_layout(fig, height=height, legend=False, margin=dict(l=10, r=10, t=40, b=10))
    for c in range(1, len(names) + 1):
        fig.update_yaxes(scaleanchor=f"x{'' if c == 1 else c}", scaleratio=1, row=1, col=c)
    fig.update_annotations(font=dict(size=13, color=TEXT_2))
    return fig


def distance_heatmap(instance: TSPInstance, height: int = 460) -> go.Figure:
    d = instance.distances
    n = instance.n
    fig = go.Figure(go.Heatmap(
        z=d, x=list(range(n)), y=list(range(n)),
        colorscale=[[i / (len(BLUE_SEQ) - 1), c] for i, c in enumerate(BLUE_SEQ)],
        colorbar=dict(title=dict(text="distance", side="right"), thickness=12, outlinewidth=0),
        hovertemplate="d(%{y}, %{x}) = %{z:.2f}<extra></extra>", xgap=1 if n <= 30 else 0,
        ygap=1 if n <= 30 else 0,
    ))
    base_layout(fig, height=height, legend=False)
    fig.update_xaxes(title="to city", showgrid=False, dtick=5 if n > 20 else 1)
    fig.update_yaxes(title="from city", showgrid=False, autorange="reversed", dtick=5 if n > 20 else 1,
                     scaleanchor="x")
    return fig


def lattice_trace(step: float = 5.0) -> go.Scatter:
    """Faint clickable lattice used for custom city placement."""
    g = np.arange(0, 100 + 1e-9, step)
    xx, yy = np.meshgrid(g, g)
    return go.Scatter(x=xx.ravel(), y=yy.ravel(), mode="markers",
                      marker=dict(size=9, color=rgba("#9c9c9c", 0.22), line=dict(width=0)),
                      name="grid", hovertemplate="click to add city at (%{x:.0f}, %{y:.0f})<extra></extra>",
                      showlegend=False)


def placement_figure(coords: np.ndarray, step: float = 5.0, height: int = 520) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(lattice_trace(step))
    if len(coords):
        fig.add_trace(go.Scatter(x=coords[:, 0], y=coords[:, 1], mode="markers+text",
                                 text=[str(i) for i in range(len(coords))], textposition="top center",
                                 textfont=dict(size=10, color=TEXT_2),
                                 marker=dict(size=13, color=CITY_COLOR, line=dict(width=2, color="white")),
                                 hoverinfo="skip", showlegend=False))
    base_layout(fig, height=height, legend=False)
    fig.update_xaxes(range=[-4, 104], showgrid=True, gridcolor=GRID, dtick=10)
    fig.update_yaxes(range=[-4, 104], showgrid=True, gridcolor=GRID, dtick=10, scaleanchor="x")
    fig.update_layout(dragmode=False, clickmode="event+select")
    return fig
