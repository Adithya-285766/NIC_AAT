"""Page 2 – TSP Problem Generator (shared by both algorithms)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from components.dashboard_layout import explain, page_header, section, show, view_switcher
from components.metric_cards import Metric, metric_row
from simulation.tsp import (LAYOUTS, SUPPORTED_CITY_COUNTS, custom_instance, generate_instance,
                            nearest_neighbor_tour, tour_length)
from utils.export import to_csv_bytes
from utils.helpers import get_instance, get_reference, set_instance
from visualization.route_visualizer import (compare_routes_figure, distance_heatmap, placement_figure,
                                            route_figure)
from visualization.style import GA_DARK, REFERENCE_COLOR, TEXT_2

page_header("TSP Problem Generator",
            "Create the instance both algorithms will solve. Whatever is generated here becomes the "
            "<b>shared problem</b> used by the ACO page, the GA page and the “current instance” option of the "
            "Experiment Manager.")

ss = st.session_state
ss.setdefault("place_counter", 0)

mode = view_switcher("mode", ["🎲 Generate", "✍️ Custom placement"], "gen_mode")

if mode == "🎲 Generate":
    with st.form("gen_form", border=True):
        c1, c2, c3, c4 = st.columns([1, 1.5, 1, 1])
        n = c1.selectbox("Number of cities", SUPPORTED_CITY_COUNTS, index=1)
        layout = c2.selectbox("Layout", [k for k in LAYOUTS if k != "custom"], format_func=LAYOUTS.get)
        seed = c3.number_input("Random seed", 0, 10_000_000, 42, 1)
        c4.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        submitted = c4.form_submit_button("Generate shared instance", type="primary", width="stretch")
    st.caption("Circle and even-grid layouts have a **provable optimum**, which makes them useful benchmarks for "
               "20–50 cities. Instances with ≤ 13 cities are solved exactly with Held–Karp dynamic programming.")
    if submitted:
        set_instance(generate_instance(int(n), layout, int(seed)))
        st.rerun()
else:
    explain("<b>Click</b> on the faint grid to add a city; click an existing city to remove it. You can also edit "
            "coordinates in the table or upload a CSV with columns <code>x,y</code> (0–100). Then press "
            "<b>Use as shared instance</b>.")
    pts = np.array(ss.custom_points, dtype=float).reshape(-1, 2)
    left, right = st.columns([1.35, 1])
    with left:
        ev = st.plotly_chart(placement_figure(pts), theme=None, key=f"place_{ss.place_counter}",
                             on_select="rerun", selection_mode="points",
                             config={"displaylogo": False, "displayModeBar": False})
        sel = (ev or {}).get("selection", {}).get("points", []) if isinstance(ev, dict) else \
            getattr(getattr(ev, "selection", None), "points", [])
        if sel:
            p = sel[0]
            x, y = float(p["x"]), float(p["y"])
            if p.get("curve_number", 0) == 1:        # clicked an existing city → remove
                ss.custom_points = [q for q in ss.custom_points if not (abs(q[0] - x) < 1e-6 and abs(q[1] - y) < 1e-6)]
            elif not any(abs(q[0] - x) < 1e-6 and abs(q[1] - y) < 1e-6 for q in ss.custom_points):
                ss.custom_points.append([x, y])
            ss.place_counter += 1
            st.rerun()
    with right:
        df = pd.DataFrame(pts, columns=["x", "y"])
        edited = st.data_editor(df, num_rows="dynamic", key=f"editor_{ss.place_counter}", height=300,
                                column_config={"x": st.column_config.NumberColumn(min_value=0, max_value=100, format="%.1f"),
                                               "y": st.column_config.NumberColumn(min_value=0, max_value=100, format="%.1f")},
                                width="stretch")
        new = edited.dropna().to_numpy(dtype=float).tolist()
        if new != ss.custom_points:
            ss.custom_points = new
        up = st.file_uploader("Upload CSV (x,y)", type="csv")
        if up is not None and st.button("Load uploaded coordinates"):
            try:
                cdf = pd.read_csv(up)
                cols = [c for c in cdf.columns if c.lower() in ("x", "y")]
                arr = cdf[cols[:2]].to_numpy(dtype=float) if len(cols) == 2 else cdf.iloc[:, :2].to_numpy(dtype=float)
                ss.custom_points = np.clip(arr, 0, 100).tolist()
                ss.place_counter += 1
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read CSV: {exc}")
        b1, b2, b3 = st.columns(3)
        if b1.button("Add 5 random", width="stretch"):
            rng = np.random.default_rng()
            ss.custom_points += np.round(rng.uniform(2, 98, size=(5, 2)), 1).tolist()
            ss.place_counter += 1
            st.rerun()
        if b2.button("Clear", width="stretch"):
            ss.custom_points = []
            ss.place_counter += 1
            st.rerun()
        k = len(ss.custom_points)
        if b3.button(f"Use as shared instance ({k})", type="primary", disabled=k < 4, width="stretch"):
            set_instance(custom_instance(np.array(ss.custom_points)))
            st.success(f"Custom instance with {get_instance().n} cities is now shared by both algorithms.")
        if k < 4:
            st.caption("At least 4 cities are needed.")

# --------------------------------------------------------------------------- #
inst = get_instance()
ref = get_reference(inst)
nn = nearest_neighbor_tour(inst.distances, 0)
init_route = np.arange(inst.n)
section("Current shared instance", inst.describe())
metric_row([
    Metric("Cities", str(inst.n), inst.name),
    Metric("Best known" + (" (optimal)" if ref.is_optimal else " (reference)"), f"{ref.length:,.2f}",
           ref.source, "ref"),
    Metric("Lower bound (1-tree)" if ref.lower_bound else "Optimality",
           f"{ref.lower_bound:,.2f}" if ref.lower_bound else "proven",
           f"optimum lies in [{ref.lower_bound:,.1f}, {ref.length:,.1f}]" if ref.lower_bound else "exact / by construction"),
    Metric("Nearest-neighbour tour", f"{tour_length(nn, inst.distances):,.1f}",
           f"+{100 * (tour_length(nn, inst.distances) / ref.length - 1):.1f}% vs best known"),
    Metric("Initial route (index order)", f"{tour_length(init_route, inst.distances):,.1f}",
           f"+{100 * (tour_length(init_route, inst.distances) / ref.length - 1):.0f}% vs best known"),
])
if not ref.is_optimal:
    st.caption("For random instances above 13 cities no exact optimum is computed. The reference is the best tour from "
               "a nearest-neighbour + 2-opt multistart and is **not claimed to be optimal**; the 1-tree lower bound "
               "brackets where the true optimum lies. If any run finds a shorter tour it becomes the best-known value.")

view = view_switcher("view", ["City map", "Distance matrix", "Initial routes", "Reference route"], "gen_view")
if view == "City map":
    show(route_figure(inst, None, height=560))
elif view == "Distance matrix":
    c1, c2 = st.columns([1.3, 1])
    with c1:
        show(distance_heatmap(inst, height=560))
    with c2:
        d = inst.distances[np.triu_indices(inst.n, 1)]
        metric_row([Metric("Edges", f"{len(d):,}"), Metric("Mean distance", f"{d.mean():.1f}"),
                    Metric("Min / max", f"{d.min():.1f} / {d.max():.1f}")], columns=1)
        st.caption("The matrix is symmetric (d(i,j) = d(j,i)); ACO uses η = 1/d(i,j) as its heuristic.")
        with st.expander("Raw distance matrix"):
            st.dataframe(pd.DataFrame(inst.distances).round(2), width="stretch", height=300)
elif view == "Initial routes":
    show(compare_routes_figure(inst, {"Initial route (city index order)": (init_route, TEXT_2),
                                      "Nearest-neighbour heuristic": (nn, GA_DARK)}))
    st.caption("The ‘initial route’ simply visits cities in index order (indices are shuffled at generation, so this "
               "is effectively a random tour). It is a baseline only – neither algorithm starts from it.")
else:
    if ref.tour is not None:
        show(route_figure(inst, ref.tour, REFERENCE_COLOR,
                          f"{'Optimal' if ref.is_optimal else 'Reference'} tour · {ref.length:,.2f}", 560,
                          name="Reference tour"))
    else:
        st.info("The optimum is known analytically for this layout, but no explicit reference tour was reproduced.")
    st.caption(ref.source)

st.download_button("⬇ Download city coordinates (CSV)",
                   to_csv_bytes(pd.DataFrame(inst.coords, columns=["x", "y"]).rename_axis("city").reset_index()),
                   file_name=f"{inst.name}_cities.csv", mime="text/csv")
