"""Smooth, real-time (60 fps) canvas animations of a recorded run.

Unlike the Plotly frame animations (one full redraw per frame), these run
entirely in the browser: ants walk continuously along the edges of the tours
they actually built, pheromone visibly evaporates and is reinforced, and the
GA population cross-fades from one generation to the next. All drawn state
comes from ``result.snapshots`` – nothing is invented, only interpolated.
"""
from __future__ import annotations

import json

import numpy as np
import streamlit as st

from algorithms.aco import ACOResult
from algorithms.genetic_algorithm import GAResult
from simulation.tsp import TSPInstance
from visualization.aco_animation import best_so_far_tours as aco_bsf
from visualization.aco_animation import frame_indices
from visualization.ga_animation import best_so_far_tours as ga_bsf
from visualization.style import (ACO_COLOR, ACO_DARK, CITY_COLOR, FONT, GA_COLOR, GA_DARK, MUTATION_COLOR,
                                 TEXT, TEXT_2)

CANVAS_H = 600
MAX_PHER_EDGES = 350


def _r(a, d: int = 2) -> list:
    return np.round(np.asarray(a, dtype=float), d).tolist()


def _tour(t) -> list[int]:
    return [int(x) for x in t]


def _pheromone_pairs(tau_before: np.ndarray, tau_after: np.ndarray) -> list:
    """Flat [i, j, v_before, v_after, ...] for the strongest edges, both
    scaled linearly by the pair's maximum so evaporation is exactly ×(1−ρ)."""
    iu = np.triu_indices(len(tau_before), 1)
    vb, va = tau_before[iu], tau_after[iu]
    hi = max(vb.max(), va.max()) or 1.0
    vb, va = vb / hi, va / hi
    strength = np.maximum(vb, va)
    keep = np.flatnonzero(strength >= 0.04)
    if len(keep) > MAX_PHER_EDGES:
        keep = keep[np.argsort(strength[keep])[-MAX_PHER_EDGES:]]
    out: list = []
    for k in keep:
        out += [int(iu[0][k]), int(iu[1][k]), round(float(vb[k]), 3), round(float(va[k]), 3)]
    return out


# --------------------------------------------------------------------------- #
def aco_live_data(instance: TSPInstance, result: ACOResult, max_frames: int = 80, n_ants: int = 24) -> dict:
    S, H, p = result.snapshots, result.history, result.params
    I = len(S["tours"])
    bsf = aco_bsf(result)
    frames, prev_bsf_len = [], np.inf
    for t in frame_indices(I, max_frames):
        t = int(t)
        tours, lens = S["tours"][t].astype(int), S["lengths"][t]
        best = int(np.argmin(lens))
        shown = list(range(min(len(tours), n_ants)))
        if best not in shown:
            shown[-1] = best
        frames.append(dict(
            it=t + 1, ants=[_tour(tours[a]) for a in shown], focus=shown.index(best),
            pe=_pheromone_pairs(S["tau"][t], S["tau"][t + 1]), bsf=_tour(bsf[t]),
            improved=bool(H["best_so_far"][t] < prev_bsf_len - 1e-9),
            ib=round(float(lens[best]), 2), bsfLen=round(float(H["best_so_far"][t]), 2),
            mean=round(float(lens.mean()), 2), br=round(float(H["branching"][t]), 2),
        ))
        prev_bsf_len = H["best_so_far"][t]
    return dict(algo="ACO", coords=_r(instance.coords), n=instance.n, rho=p.rho, variant=p.variant,
                nAntsTotal=p.n_ants, I=I, hIb=_r(H["iter_best"]), hBsf=_r(H["best_so_far"]), frames=frames)


def ga_live_data(instance: TSPInstance, result: GAResult, max_frames: int = 80, cloud: int = 14) -> dict:
    S, H, p = result.snapshots, result.history, result.params
    G = len(S["population"])
    P = p.population_size
    bsf = ga_bsf(result)
    sample = np.random.default_rng(3).choice(P, size=min(cloud, P), replace=False)
    strip = np.unique(np.linspace(0, P - 1, min(P, 120)).round().astype(int))
    frames, prev_len = [], np.inf
    for g in frame_indices(G, max_frames):
        g = int(g)
        pop, lens = S["population"][g].astype(int), S["lengths"][g]
        order = np.argsort(lens)
        frames.append(dict(
            g=g, cloud=[_tour(pop[i]) for i in sample], gbest=_tour(pop[order[0]]), bsf=_tour(bsf[g]),
            improved=bool(H["best_so_far"][g] < prev_len - 1e-9),
            bsfLen=round(float(H["best_so_far"][g]), 2), gb=round(float(H["gen_best"][g]), 2),
            mean=round(float(H["gen_mean"][g]), 2), div=round(float(H["diversity"][g]), 2),
            cx=int(H["crossovers"][g]), mu=int(H["mutations"][g]), lens=_r(lens[order][strip], 1),
        ))
        prev_len = H["best_so_far"][g]
    return dict(algo="GA", coords=_r(instance.coords), n=instance.n, G=G - 1, P=P,
                elite=[bool(r < p.elitism) for r in strip],
                yLo=round(float(H["best_so_far"].min()) * 0.97, 1),
                yHi=round(float(np.percentile(S["lengths"][0], 98)) * 1.03, 1),
                hGb=_r(H["gen_best"]), hBsf=_r(H["best_so_far"]), hMean=_r(H["gen_mean"]), frames=frames)


# --------------------------------------------------------------------------- #
_SHELL = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box} body{margin:0;font-family:__FONT__;color:__TEXT__;background:#fff}
.bar{display:flex;align-items:center;gap:6px;padding:4px 2px 10px;flex-wrap:wrap}
button{font:inherit;font-size:13px;border:1px solid #d0d6de;background:#f4f6f9;color:__TEXT__;border-radius:8px;
 padding:5px 11px;cursor:pointer;transition:background .15s} button:hover{background:#e7ebf1}
button.pri{background:__ACCENT__;border-color:__ACCENT__;color:#fff;min-width:92px} button.pri:hover{filter:brightness(.94)}
.chips{display:flex;border:1px solid #d0d6de;border-radius:8px;overflow:hidden;margin-left:6px}
.chips button{border:0;border-radius:0;background:#fff;padding:5px 9px} .chips button.on{background:__ACCENT__;color:#fff}
input[type=range]{flex:1;min-width:120px;accent-color:__ACCENT__;margin:0 8px}
#lbl{font-size:12.5px;color:__TEXT2__;min-width:120px;text-align:right;font-variant-numeric:tabular-nums}
canvas{display:block;width:100%;height:__H__px}
</style></head><body>
<div class="bar">
 <button id="play" class="pri">⏸ Pause</button>
 <button id="reset" title="Restart">⏮</button><button id="prev" title="Previous">◀</button>
 <button id="next" title="Next">▶</button>
 <div class="chips" id="speed"><button data-s="0.25">¼×</button><button data-s="0.5">½×</button>
  <button data-s="1" class="on">1×</button><button data-s="2">2×</button><button data-s="4">4×</button></div>
 <input type="range" id="scrub" min="0" value="0" step="1"><span id="lbl"></span>
</div>
<canvas id="cv"></canvas>
<script>
const D = __DATA__;
const ACC = "__ACCENT__", DARK = "__DARK__", CITY = "__CITY__", TXT = "__TEXT__", TXT2 = "__TEXT2__",
      VIOLET = "__VIOLET__", FONTF = "__FONT__";
const F = D.frames, NF = F.length, C = D.coords;
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
let W = 0, HH = 0, map = null, panel = null;
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const ease = x => x < .5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
function rgba(hex, a) { const h = hex.replace("#", ""); return `rgba(${parseInt(h.slice(0,2),16)},${parseInt(h.slice(2,4),16)},${parseInt(h.slice(4,6),16)},${a})`; }
function resize() {
  const dpr = window.devicePixelRatio || 1; W = cv.clientWidth; HH = cv.clientHeight;
  cv.width = W * dpr; cv.height = HH * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const narrow = W < 680, side = narrow ? Math.min(W, HH) : Math.min(HH, W * 0.58);
  map = { x: narrow ? (W - side) / 2 : 0, y: (HH - side) / 2, s: side };
  panel = narrow ? null : { x: side + 28, y: 4, w: W - side - 32, h: HH - 8 };
}
function P(c) { const pad = 5, k = map.s / (100 + 2 * pad); return [map.x + (c[0] + pad) * k, map.y + (100 + pad - c[1]) * k]; }
function lerpP(a, b, f) { return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]; }
function tourPath(t, closed) { ctx.beginPath(); let q = P(C[t[0]]); ctx.moveTo(q[0], q[1]);
  for (let i = 1; i < t.length; i++) { q = P(C[t[i]]); ctx.lineTo(q[0], q[1]); } if (closed) ctx.closePath(); }
function strokeTour(t, color, width, dash) { tourPath(t, true); ctx.strokeStyle = color; ctx.lineWidth = width;
  ctx.setLineDash(dash || []); ctx.lineJoin = "round"; ctx.stroke(); ctx.setLineDash([]); }
function drawCities() { const r = Math.max(2.6, map.s / 150);
  for (const c of C) { const q = P(c); ctx.beginPath(); ctx.arc(q[0], q[1], r, 0, 7);
    ctx.fillStyle = CITY; ctx.fill(); ctx.lineWidth = 1.6; ctx.strokeStyle = "#fff"; ctx.stroke(); } }
function text(s, x, y, size, color, weight, align) { ctx.font = `${weight || 400} ${size}px ${FONTF}`;
  ctx.fillStyle = color; ctx.textAlign = align || "left"; ctx.textBaseline = "alphabetic"; ctx.fillText(s, x, y); }
function fmt(v) { return v.toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 }); }
function stat(x, y, label, value, color, big) { text(label, x, y, 11.5, TXT2, 500);
  text(value, x, y + (big ? 26 : 19), big ? 24 : 16, color || TXT, 650); }
// line chart: series = [{y, color, width, alpha}], drawn for x in [x0, upto]
function chart(b, series, x0, xN, upto, lo, hi, marker, title) {
  text(title, b.x, b.y + 12, 12, TXT2, 600);
  const g = { x: b.x + 42, y: b.y + 22, w: b.w - 48, h: b.h - 40 };
  ctx.font = `400 10.5px ${FONTF}`; ctx.textAlign = "right"; ctx.fillStyle = TXT2;
  for (let k = 0; k <= 3; k++) { const yy = g.y + g.h * k / 3, v = hi - (hi - lo) * k / 3;
    ctx.strokeStyle = "#ececec"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(g.x, yy); ctx.lineTo(g.x + g.w, yy); ctx.stroke();
    ctx.fillText(Math.round(v).toLocaleString(), g.x - 6, yy + 3.5); }
  const X = i => g.x + g.w * (i - x0) / Math.max(1, xN - x0), Y = v => g.y + g.h * (1 - clamp((v - lo) / (hi - lo)));
  for (const s of series) { ctx.beginPath(); const last = Math.min(Math.floor(upto), s.y.length - 1 + x0);
    for (let i = x0; i <= last; i++) { const xx = X(i), yy = Y(s.y[i - x0]); i === x0 ? ctx.moveTo(xx, yy) : ctx.lineTo(xx, yy); }
    ctx.strokeStyle = rgba(s.color, s.alpha || 1); ctx.lineWidth = s.width || 1.5; ctx.setLineDash(s.dash || []); ctx.stroke(); ctx.setLineDash([]); }
  if (marker) { const xx = X(marker[0]), yy = Y(marker[1]); ctx.beginPath(); ctx.arc(xx, yy, 5, 0, 7);
    ctx.fillStyle = marker[2]; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.stroke(); }
  return g;
}
function legend(x, y, items) { ctx.font = `400 11.5px ${FONTF}`;
  for (const it of items) { ctx.strokeStyle = it.color; ctx.lineWidth = it.width; ctx.setLineDash(it.dash || []);
    ctx.beginPath(); ctx.moveTo(x, y - 4); ctx.lineTo(x + 18, y - 4); ctx.stroke(); ctx.setLineDash([]);
    text(it.label, x + 24, y, 11.5, TXT2); x += 30 + ctx.measureText(it.label).width + 14; } }

// ---------------- player engine ----------------
const E = { fi: 0, t: 0, playing: true, speed: 1, last: null, cycle: 1000 };
const $ = id => document.getElementById(id);
const scrub = $("scrub"); scrub.max = NF - 1;
function pause() { E.playing = false; }
function goTo(i) { E.fi = clamp(i, 0, NF - 1); E.t = E.cycle; pause(); }
$("play").onclick = () => { if (!E.playing && E.fi === NF - 1 && E.t >= E.cycle) { E.fi = 0; E.t = 0; } E.playing = !E.playing; };
$("reset").onclick = () => { E.fi = 0; E.t = 0; E.playing = true; };
$("prev").onclick = () => goTo(E.fi - 1); $("next").onclick = () => goTo(E.fi + 1);
scrub.oninput = () => goTo(+scrub.value);
for (const b of document.querySelectorAll("#speed button")) b.onclick = () => {
  E.speed = +b.dataset.s; document.querySelectorAll("#speed button").forEach(x => x.classList.toggle("on", x === b)); };
document.addEventListener("keydown", e => { if (e.code === "Space") { e.preventDefault(); $("play").click(); }
  if (e.code === "ArrowRight") goTo(E.fi + 1); if (e.code === "ArrowLeft") goTo(E.fi - 1); });
function loop(now) {
  if (E.last === null) E.last = now; const dt = Math.min(80, now - E.last); E.last = now;
  if (E.playing) { E.t += dt * E.speed;
    while (E.t >= E.cycle) { if (E.fi < NF - 1) { E.t -= E.cycle; E.fi++; } else { E.t = E.cycle; E.playing = false; break; } } }
  ctx.clearRect(0, 0, W, HH); draw(now);
  $("play").textContent = E.playing ? "⏸ Pause" : (E.fi === NF - 1 && E.t >= E.cycle ? "↻ Replay" : "▶ Play");
  if (+scrub.value !== E.fi) scrub.value = E.fi; $("lbl").textContent = label();
  requestAnimationFrame(loop);
}
__ALGO__
window.addEventListener("resize", resize); resize(); requestAnimationFrame(loop);
</script></body></html>"""

_ACO_JS = r"""
E.cycle = 900 + 45 * D.n;                         // walk time scales with tour length
const WALK = 0.7, EVAP = 0.4;                    // fractions of the cycle / of the update phase
const jitter = F[0].ants.map((_, a) => [Math.sin(a * 12.9898) * 0.9, Math.cos(a * 78.233) * 0.9]);
for (const f of F) { f.edges = []; for (let k = 0; k < f.pe.length; k += 4) f.edges.push(f.pe.slice(k, k + 4)); }
const label = () => `Iteration ${F[E.fi].it} of ${D.I}`;
function drawPheromone(f, u) {
  const bins = [[], [], [], [], [], []], ev = 1 - D.rho;
  for (const [i, j, vb, va] of f.edges) {
    let v;
    if (u <= 0) v = vb;
    else if (u < EVAP) v = vb * (1 - D.rho * ease(u / EVAP));
    else v = vb * ev + (va - vb * ev) * ease((u - EVAP) / (1 - EVAP));
    if (v < 0.03) continue; bins[Math.min(5, Math.floor(v * 6))].push([i, j]);
  }
  bins.forEach((es, b) => { if (!es.length) return; ctx.beginPath();
    for (const [i, j] of es) { const a = P(C[i]), c = P(C[j]); ctx.moveTo(a[0], a[1]); ctx.lineTo(c[0], c[1]); }
    ctx.strokeStyle = rgba(ACC, 0.07 + 0.11 * b); ctx.lineWidth = 0.7 + 1.0 * b; ctx.lineCap = "round"; ctx.stroke(); });
}
function antPos(t, a, w) {           // position along tour t at walk progress w ∈ [0, 1]
  const s = w * D.n, k = Math.min(D.n - 1, Math.floor(s)), fr = ease(s - k);
  const p = lerpP(P(C[t[k]]), P(C[t[(k + 1) % D.n]]), fr), sc = map.s / 110;
  const from = P(C[t[k]]), to = P(C[t[(k + 1) % D.n]]);
  return { x: p[0] + jitter[a][0] * sc, y: p[1] + jitter[a][1] * sc, ang: Math.atan2(to[1] - from[1], to[0] - from[0]), k, fr };
}
function drawAnt(x, y, ang, s, color, phase) {
  ctx.save(); ctx.translate(x, y); ctx.rotate(ang); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 0.55 * s;
  for (const i of [-1, 0, 1]) { const sw = Math.sin(phase + i * 2.1) * 0.9 * s;
    for (const sd of [-1, 1]) { ctx.beginPath(); ctx.moveTo(i * 1.1 * s, 0); ctx.lineTo(i * 1.6 * s + sw * sd, sd * 2.6 * s); ctx.stroke(); } }
  ctx.beginPath(); ctx.ellipse(-2.1 * s, 0, 1.8 * s, 1.2 * s, 0, 0, 7); ctx.fill();
  ctx.beginPath(); ctx.ellipse(0, 0, 0.95 * s, 0.7 * s, 0, 0, 7); ctx.fill();
  ctx.beginPath(); ctx.arc(1.6 * s, 0, 0.95 * s, 0, 7); ctx.fill();
  ctx.restore();
}
function draw(now) {
  const f = F[E.fi], prev = E.fi > 0 ? F[E.fi - 1] : null;
  const w = clamp(E.t / (E.cycle * WALK)), u = clamp((E.t - E.cycle * WALK) / (E.cycle * (1 - WALK)));
  drawPheromone(f, u);
  // ant trails (fade out once the update phase starts)
  const trailA = 1 - ease(u);
  if (trailA > 0.01) f.ants.forEach((t, a) => {
    if (a === f.focus) return; const p = antPos(t, a, w);
    tourPath(t.slice(0, p.k + 1), false); ctx.lineTo(p.x, p.y);
    ctx.strokeStyle = rgba(CITY, 0.11 * trailA); ctx.lineWidth = 1; ctx.stroke(); });
  // best-so-far tour: switches to the new one during reinforcement, with a pulse if it improved
  const showNew = u > 0 || !prev, cur = showNew ? f : prev;
  if (cur) { const pulse = showNew && f.improved && prev ? 1 - u : 0;
    if (pulse > 0) strokeTour(cur.bsf, rgba(ACC, 0.35 * pulse), 9 * pulse + 3);
    strokeTour(cur.bsf, rgba(DARK, 0.9), 3); }
  if (trailA > 0.01) { const t = f.ants[f.focus], p = antPos(t, f.focus, w);
    tourPath(t.slice(0, p.k + 1), false); ctx.lineTo(p.x, p.y);
    ctx.strokeStyle = rgba(TXT2, trailA); ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]); ctx.stroke(); ctx.setLineDash([]); }
  drawCities();
  const moving = E.playing && w < 1, s = Math.max(1.6, map.s / 260);
  f.ants.forEach((t, a) => { const p = antPos(t, a, w);
    drawAnt(p.x, p.y, p.ang, a === f.focus ? s * 1.35 : s, a === f.focus ? DARK : "#3b2a20", moving ? now * 0.03 + a : a); });
  if (!panel) return;
  // ---------------- side panel ----------------
  const x = panel.x, pw = panel.w;
  text(`Iteration ${f.it}`, x, 26, 22, TXT, 700); text(`of ${D.I}`, x + ctx.measureText(`Iteration ${f.it}`).width + 8, 26, 13, TXT2);
  let phase, pc = DARK;
  if (u <= 0) phase = `🐜 Ants building tours · step ${Math.min(D.n, Math.floor(w * D.n) + 1)} of ${D.n}`;
  else if (u < EVAP) phase = `💨 Evaporation · every trail × (1 − ρ) = ${(1 - D.rho).toFixed(2)}`;
  else phase = D.variant === "MMAS" ? "✨ Reinforcement · only the best ant deposits" : "✨ Reinforcement · ants deposit Q / L on their tours";
  text(phase, x, 50, 13, pc, 600);
  const showStats = u > 0 || !prev ? f : prev, cw = pw / 2;
  stat(x, 82, "Best so far", fmt(showStats.bsfLen), DARK, true);
  stat(x + cw, 82, "Best ant this iteration", u > 0 ? fmt(f.ib) : "…", TXT, true);
  stat(x, 136, `Colony mean · ${D.nAntsTotal} ants (${f.ants.length} drawn)`, u > 0 ? fmt(f.mean) : "…");
  stat(x + cw, 136, "λ-branching factor", u > 0 ? f.br.toFixed(2) : "…");
  if (f.improved && u > 0 && prev) text("▲ new best tour!", x + 4, 186, 12.5, ACC, 700);
  const lo = Math.min(...D.hBsf) * 0.97, hi = Math.max(...D.hIb) * 1.03, upto = f.it - 1 + (u > 0 ? 1 : 0);
  chart({ x, y: 200, w: pw, h: HH - 260 }, [
    { y: D.hIb, color: ACC, alpha: 0.45, width: 1.4 }, { y: D.hBsf, color: DARK, width: 2.2 }],
    1, D.I, upto, lo, hi, upto >= 1 ? [upto, D.hBsf[upto - 1], DARK] : null, "Tour length per iteration");
  legend(x, HH - 30, [{ color: rgba(ACC, 0.6), width: 4, label: "Pheromone" }, { color: DARK, width: 3, label: "Best so far" },
    { color: TXT2, width: 1.6, dash: [5, 4], label: "Best ant (iteration)" }]);
  legend(x, HH - 10, [{ color: rgba(ACC, 0.45), width: 1.4, label: "Iteration best" }, { color: DARK, width: 2.2, label: "Best-so-far curve" }]);
}
"""

_GA_JS = r"""
E.cycle = 750;
const label = () => `Generation ${F[E.fi].g} of ${D.G}`;
const edgeSet = t => { const s = new Set(); for (let i = 0; i < t.length; i++) { const a = t[i], b = t[(i + 1) % t.length]; s.add(a < b ? a * 10000 + b : b * 10000 + a); } return s; };
for (let k = 0; k < NF; k++) { const f = F[k]; f.newEdges = [];
  if (k > 0 && f.improved) { const old = edgeSet(F[k - 1].bsf);
    for (let i = 0; i < f.bsf.length; i++) { const a = f.bsf[i], b = f.bsf[(i + 1) % f.bsf.length];
      if (!old.has(a < b ? a * 10000 + b : b * 10000 + a)) f.newEdges.push([a, b]); } } }
function draw(now) {
  const f = F[E.fi], prev = E.fi > 0 ? F[E.fi - 1] : f, e = ease(clamp(E.t / (E.cycle * 0.6))), glow = 1 - clamp(E.t / E.cycle);
  const layers = prev === f ? [[f, 1]] : [[prev, 1 - e], [f, e]];
  for (const [fr, al] of layers) { if (al < 0.01) continue;
    ctx.beginPath(); for (const t of fr.cloud) { let q = P(C[t[0]]); ctx.moveTo(q[0], q[1]);
      for (let i = 1; i < t.length; i++) { q = P(C[t[i]]); ctx.lineTo(q[0], q[1]); } q = P(C[t[0]]); ctx.lineTo(q[0], q[1]); }
    ctx.strokeStyle = rgba(ACC, 0.14 * al); ctx.lineWidth = 1; ctx.stroke(); }
  strokeTour(f.gbest, rgba(TXT2, 0.55 + 0.45 * e), 1.4, [5, 4]);
  if (f.newEdges.length && glow > 0) { ctx.beginPath();
    for (const [a, b] of f.newEdges) { const p = P(C[a]), q = P(C[b]); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); }
    ctx.strokeStyle = rgba(VIOLET, 0.55 * glow); ctx.lineWidth = 4 + 8 * glow; ctx.lineCap = "round"; ctx.stroke(); }
  strokeTour(f.bsf, DARK, 3);
  ctx.save(); ctx.lineDashOffset = -now * 0.03; strokeTour(f.bsf, "rgba(255,255,255,.6)", 1.4, [3, 22]); ctx.restore();
  drawCities();
  if (!panel) return;
  const x = panel.x, pw = panel.w, cw = pw / 3;
  text(`Generation ${f.g}`, x, 26, 22, TXT, 700); text(`of ${D.G}`, x + ctx.measureText(`Generation ${f.g}`).width + 8, 26, 13, TXT2);
  text(f.g === 0 ? "🧬 Initial random population" : "🧬 Selection → crossover → mutation → replacement", x, 50, 13, DARK, 600);
  stat(x, 82, "Best so far", fmt(f.bsfLen), DARK, true);
  stat(x + cw, 82, "Generation best", fmt(f.gb), TXT, true);
  stat(x + 2 * cw, 82, "Population mean", fmt(f.mean), TXT, true);
  stat(x, 136, "Diversity", f.div.toFixed(2)); stat(x + cw, 136, "Crossovers", String(f.cx)); stat(x + 2 * cw, 136, "Mutations", String(f.mu));
  if (f.newEdges.length && glow > 0) text(`▲ new best · ${f.newEdges.length} edges changed (violet)`, x, 184, 12.5, VIOLET, 700);
  // population strip: every chromosome's length, sorted, tweening between generations
  const sh = (HH - 230) * 0.48, g = chart({ x, y: 196, w: pw, h: sh }, [], 0, 1, -1, D.yLo, D.yHi, null,
    `Population sorted by tour length (${D.P} chromosomes)`);
  const nL = f.lens.length;
  for (let r = 0; r < nL; r++) { const v = prev.lens[r] + (f.lens[r] - prev.lens[r]) * e;
    const xx = g.x + g.w * r / Math.max(1, nL - 1), yy = g.y + g.h * (1 - clamp((v - D.yLo) / (D.yHi - D.yLo)));
    ctx.beginPath(); if (D.elite[r]) { ctx.moveTo(xx, yy - 5); ctx.lineTo(xx + 5, yy); ctx.lineTo(xx, yy + 5); ctx.lineTo(xx - 5, yy); ctx.closePath();
      ctx.fillStyle = DARK; } else { ctx.arc(xx, yy, 2.8, 0, 7); ctx.fillStyle = rgba(ACC, 0.6); } ctx.fill(); }
  const my = g.y + g.h * (1 - clamp(((prev.mean + (f.mean - prev.mean) * e) - D.yLo) / (D.yHi - D.yLo)));
  ctx.strokeStyle = TXT2; ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(g.x, my); ctx.lineTo(g.x + g.w, my); ctx.stroke(); ctx.setLineDash([]);
  const cy = 196 + sh + 8, upto = prev.g + (f.g - prev.g) * e;
  chart({ x, y: cy, w: pw, h: HH - cy - 40 }, [
    { y: D.hMean, color: TXT2, alpha: 0.7, width: 1.2, dash: [2, 3] }, { y: D.hGb, color: ACC, alpha: 0.5, width: 1.4 },
    { y: D.hBsf, color: DARK, width: 2.2 }], 0, D.G, upto, D.yLo, D.yHi, [f.g, f.bsfLen, DARK], "Tour length per generation");
  legend(x, HH - 10, [{ color: rgba(ACC, 0.5), width: 3, label: "Sampled chromosomes" }, { color: DARK, width: 3, label: "Best so far" },
    { color: TXT2, width: 1.4, dash: [5, 4], label: "Generation best" }, { color: TXT2, width: 1.2, dash: [2, 3], label: "Mean" }]);
}
"""


def _build(data: dict, algo_js: str, accent: str, dark: str) -> str:
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    subs = {"__DATA__": payload, "__ALGO__": algo_js, "__ACCENT__": accent, "__DARK__": dark, "__CITY__": CITY_COLOR,
            "__TEXT2__": TEXT_2, "__TEXT__": TEXT, "__VIOLET__": MUTATION_COLOR, "__FONT__": FONT.replace('"', "'"),
            "__H__": str(CANVAS_H)}
    html = _SHELL
    for k, v in subs.items():
        html = html.replace(k, v)
    return html


def aco_live_html(instance: TSPInstance, result: ACOResult, max_frames: int = 80, n_ants: int = 24) -> str:
    return _build(aco_live_data(instance, result, max_frames, n_ants), _ACO_JS, ACO_COLOR, ACO_DARK)


def ga_live_html(instance: TSPInstance, result: GAResult, max_frames: int = 80) -> str:
    return _build(ga_live_data(instance, result, max_frames), _GA_JS, GA_COLOR, GA_DARK)


def show_live(html: str) -> None:
    if hasattr(st, "iframe"):
        st.iframe(html, height=CANVAS_H + 56)
    else:                                    # older Streamlit without st.iframe
        import streamlit.components.v1 as components
        components.html(html, height=CANVAS_H + 56, scrolling=False)
