"""Single source of truth for colours, fonts and Plotly layout defaults.

Palette roles (validated reference palette, light mode):
* ACO  – categorical slot "orange" #f47230 (ants / pheromone)
* GA   – categorical slot "blue"   #257de0 (genes / population)
Pheromone intensity is a one-hue (orange) sequential ramp expressed as
increasing opacity on the white surface. Text always uses text inks.
"""
from __future__ import annotations

import plotly.graph_objects as go

ACO_COLOR = "#f47230"
GA_COLOR = "#257de0"
ALGO_COLORS = {"ACO": ACO_COLOR, "GA": GA_COLOR}
ACO_DARK = "#b84d14"
GA_DARK = "#0f4a96"
MUTATION_COLOR = "#6a4ce2"      # violet slot – mutation events
REFERENCE_COLOR = "#666666"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#ececec"
SURFACE = "#ffffff"
CITY_COLOR = "#2b2b2b"
NEUTRAL_CELL = "#e9edf2"
FONT = "Inter, 'Segoe UI', system-ui, -apple-system, Roboto, Helvetica, Arial, sans-serif"

BLUE_SEQ = ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha:.3f})"


def base_layout(fig: go.Figure, height: int = 420, title: str | None = None,
                legend: bool = True, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(family=FONT, size=13, color=TEXT),
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=15, color=TEXT)) if title else None,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        margin=margin or dict(l=10, r=10, t=50 if title else 20, b=10),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0,
                    font=dict(size=12, color=TEXT_2), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font=dict(family=FONT, size=12), bgcolor="white", bordercolor="#d0d0d0"),
        hovermode="closest",
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#d0d0d0", tickfont=dict(color=TEXT_2),
                     title_font=dict(color=TEXT_2, size=12))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#d0d0d0", tickfont=dict(color=TEXT_2),
                     title_font=dict(color=TEXT_2, size=12))
    return fig


def map_axes(fig: go.Figure, row: int | None = None, col: int | None = None, pad: float = 4.0) -> None:
    """Square, unlabeled axes for city maps."""
    kw = {} if row is None else dict(row=row, col=col)
    fig.update_xaxes(range=[-pad, 100 + pad], showgrid=False, showticklabels=False,
                     showline=False, zeroline=False, **kw)
    fig.update_yaxes(range=[-pad, 100 + pad], showgrid=False, showticklabels=False,
                     showline=False, zeroline=False, **kw)


def add_player(fig: go.Figure, frame_names: list[str], frame_ms: int, prefix: str = "",
               y: float = -0.02, accent: str = ACO_COLOR) -> go.Figure:
    """Play / Pause / Reset buttons + a slider for step-by-step scrubbing."""
    play_args = [None, dict(frame=dict(duration=frame_ms, redraw=True), fromcurrent=True,
                            transition=dict(duration=0), mode="immediate")]
    pause_args = [[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                               transition=dict(duration=0))]
    reset_args = [[frame_names[0]], dict(frame=dict(duration=0, redraw=True), mode="immediate",
                                         transition=dict(duration=0))]
    fig.update_layout(
        updatemenus=[dict(
            type="buttons", direction="left", showactive=False, x=0.0, xanchor="left", y=y,
            yanchor="top", pad=dict(r=8, t=8), bgcolor="#f4f6f9", bordercolor="#d0d6de",
            font=dict(size=12, color=TEXT),
            buttons=[dict(label="▶ Play", method="animate", args=play_args),
                     dict(label="⏸ Pause", method="animate", args=pause_args),
                     dict(label="⏮ Reset", method="animate", args=reset_args)],
        )],
        sliders=[dict(
            active=0, x=0.26, len=0.74, y=y, yanchor="top", pad=dict(t=8, b=4),
            currentvalue=dict(prefix=prefix, font=dict(size=12, color=TEXT_2), visible=True),
            tickcolor="#c0c0c0", font=dict(size=9, color=TEXT_2), bgcolor="#e9edf2",
            activebgcolor=accent,
            steps=[dict(method="animate", label=nm,
                        args=[[nm], dict(frame=dict(duration=0, redraw=True), mode="immediate",
                                         transition=dict(duration=0))]) for nm in frame_names],
        )],
    )
    return fig
