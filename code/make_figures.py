"""Make every figure and number used in the report.

Run from the project folder:
    .venv\\Scripts\\python.exe code\\make_figures.py            (everything)
    .venv\\Scripts\\python.exe code\\make_figures.py fig3       (one figure)

Figures are written to figures/ as PDF (for LaTeX) and PNG (300 dpi).
Key numbers are written to figures/results.json. The two-parameter sweep is
slow (a few minutes), so it is cached in figures/two_parameter.json; delete
that file to recompute it.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from hasty import (PAPER, alpha_for_equilibrium, criticality, cycle_orbit,
                   equilibria, find_cycles, fold_of_cycles, hopf_points,
                   oscillation_period, params_with, simulate, stability,
                   x_nullcline, y_nullcline)

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

# gamma_y = 0.036 is the paper's Fig. 2d value ("just inside the oscillatory
# region" at alpha = 11). All other parameters are the paper's defaults.
GAMMA_Y = 0.036
BASE = params_with(gamma_y=GAMMA_Y)

# Colours: x (CI) is always blue, y (Lac) always orange; a third hue for
# trajectories. Checked for colour-blind separation; lines also differ in style.
X_COL = "#257de0"
Y_COL = "#f47230"
TRAJ_COL = "#00a383"
INK = "#1f1f1f"
MUTED = "#6b6b6b"
FIELD = "#c9c9c9"
REGION = {"SS": "#ffffff", "OSC": "#eaf2fc", "OSC+SS": "#fdeee5"}

mpl.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
})

TEXT_WIDTH = 6.3  # inches, A4 with 2.5 cm margins


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def panel_label(ax, letter):
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold",
            ha="right", va="bottom")


# ----------------------------------------------------------------------------
# Shared analysis (computed once, reused by several figures)
# ----------------------------------------------------------------------------

_cache: dict = {}


def landmarks():
    """Hopf points, their type, and the fold of cycles at GAMMA_Y."""
    if "landmarks" not in _cache:
        hopf = hopf_points(BASE)
        for h in hopf:
            h["type"] = criticality(BASE, h)
        sub = [h for h in hopf if h["type"] == "subcritical"][0]
        lpc = fold_of_cycles(BASE, sub["alpha"] + 0.05)
        _cache["landmarks"] = dict(hopf=hopf, lpc=lpc)
    return _cache["landmarks"]


def cycle_branches(n_alpha=140):
    """Stable and unstable limit cycles across alpha (max/min of x and y, period).

    Cached in figures/cycle_branches.json (delete it to recompute).
    """
    if "branches" in _cache:
        return _cache["branches"]
    cache = FIG_DIR / "cycle_branches.json"
    if cache.exists():
        _cache["branches"] = json.loads(cache.read_text())
        return _cache["branches"]
    lm = landmarks()
    a_h1, a_h2 = lm["hopf"][0]["alpha"], lm["hopf"][1]["alpha"]
    a_lpc = lm["lpc"]
    alphas = np.unique(np.concatenate([
        np.linspace(a_h1 + 1e-3, a_lpc - 1e-3, n_alpha),
        a_h1 + np.geomspace(1e-3, 0.5, 12),          # resolve the birth at HB1
        a_h2 + np.geomspace(2e-3, 0.5, 12),          # and the unstable cycle at HB2
        a_lpc - np.geomspace(2e-4, 0.3, 16),         # and the fold
    ]))
    rows = []
    window = None  # (u_lo, u_hi) around the last unstable/stable pair
    for a in alphas:
        p = {**BASE, "alpha": float(a)}
        eq = equilibria(p)[0]
        found = find_cycles(p, eq, u_min=1e-5, n_grid=90)
        if window is not None and len(found) < 2:
            # Near the fold the two cycles are too close for the coarse scan;
            # search finely between where they were at the previous alpha.
            found = find_cycles(p, eq, u_min=window[0], u_max=window[1], n_grid=300)
        pair = sorted(c["s"] - eq[0] for c in found)
        if len(found) == 2:
            window = (0.8 * pair[0], 1.2 * pair[1])
        for c in found:
            _, x, y = cycle_orbit(c["s"], c["period"], eq, p, n_points=3000)
            rows.append(dict(alpha=float(a), stable=c["stable"],
                             period=float(c["period"]), x_max=float(x.max()),
                             x_min=float(x.min()), y_max=float(y.max()),
                             y_min=float(y.min())))
    _cache["branches"] = rows
    cache.write_text(json.dumps(rows, indent=1))
    return rows


def equilibrium_branch(alpha_range=(2.0, 20.0), n=1500):
    """Equilibrium x* across alpha, with stability, via alpha(x*)."""
    xs = np.linspace(0.3, 1.4, n)
    alphas = alpha_for_equilibrium(xs, BASE)
    keep = (alphas >= alpha_range[0]) & (alphas <= alpha_range[1])
    xs, alphas = xs[keep], alphas[keep]
    ys = BASE["gamma_x"] / BASE["gamma_y"] * xs
    stable = np.array([stability([x, y], {**BASE, "alpha": a})[1]
                       for x, y, a in zip(xs, ys, alphas)])
    return alphas, xs, ys, stable


# ----------------------------------------------------------------------------
# Figure 1: time series in each dynamical regime
# ----------------------------------------------------------------------------

START = np.array([0.3, 2.0])  # low CI with Lac present (no huge first CI burst)


def parameter_note(fig, include_gamma_y=True):
    """Print the fixed parameter values at the top right of a figure, so every
    plot states its parameters (alpha is on the panel titles or the x axis)."""
    parts = [f"$\\sigma$ = {BASE['sigma']:g}", f"$\\gamma_x$ = {BASE['gamma_x']:g}"]
    if include_gamma_y:
        parts.append(f"$\\gamma_y$ = {BASE['gamma_y']:g}")
    parts.append(f"$\\tau_y$ = {BASE['tau_y']:g}")
    fig.suptitle("Fixed: " + ",  ".join(parts), x=0.995, ha="right",
                 fontsize=7, color=MUTED)


def label_lines(ax, marks):
    """Name the dotted HB1 / HB2 / LPC lines; marks = (alpha, name, height, side),
    height as a fraction of the axes, side +1 for right of the line, -1 for left."""
    for a_mark, name, height, side in marks:
        ax.text(a_mark + side * 0.15, height, name, transform=ax.get_xaxis_transform(),
                ha="left" if side > 0 else "right", va="center", fontsize=6.5,
                color=MUTED)


def fig1_timeseries():
    cases = [(4.0, "steady state"), (11.0, "oscillation"),
             (15.0, "bistable"), (18.0, "steady state")]
    t_end = 1500.0
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH, 3.4), sharex=True,
                             sharey="row", layout="constrained")
    for col, ((a, regime), letter) in enumerate(zip(cases, "abcd")):
        p = {**BASE, "alpha": a}
        eq = equilibria(p)[0]
        for row, val in ((0, eq[0]), (1, eq[1])):
            axes[row, col].axhline(val, color=MUTED, lw=0.7, ls=":",
                                   label="steady state" if col == 0 and row == 0 else None)
        t, x, y = simulate(p, START, t_end, n_points=12001)
        axes[0, col].plot(t, x, color=X_COL, label=f"CI, start ({START[0]:g}, {START[1]:g})")
        axes[1, col].plot(t, y, color=Y_COL, label=f"Lac, start ({START[0]:g}, {START[1]:g})")
        if regime == "bistable":
            # A start inside the unstable cycle returns to the steady state.
            start2 = eq + np.array([0.3, 0.0])
            t2, x2, y2 = simulate(p, start2, t_end, n_points=12001)
            lab = f"start ({start2[0]:.2f}, {start2[1]:.2f}), near steady state"
            axes[0, col].plot(t2, x2, color=INK, ls=(0, (2.5, 1.2)), lw=1.2, label=lab)
            axes[1, col].plot(t2, y2, color=INK, ls=(0, (2.5, 1.2)), lw=1.2)
        axes[0, col].set_title(f"({letter})  $\\alpha$ = {a:g}\n{regime}", loc="left")
    axes[0, 0].set_ylabel("CI, $x$")
    axes[1, 0].set_ylabel("Lac, $y$")
    for ax in axes[1]:
        ax.set_xlabel("time, $t$")
    axes[0, 0].set_ylim(0, 2.9)
    axes[1, 0].set_ylim(1.6, 3.4)
    handles = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = sorted(handles, key=lambda l: (l.startswith("steady"), "near" in l,
                                           l.startswith("Lac")))
    fig.legend([handles[l] for l in order], order, loc="outside lower center",
               ncol=4, fontsize=7)
    parameter_note(fig)
    save(fig, "fig1_timeseries")


# ----------------------------------------------------------------------------
# Figure 2: how the oscillation changes with alpha
# ----------------------------------------------------------------------------

def fig2_variation():
    lm = landmarks()
    a_h1, a_h2, a_lpc = lm["hopf"][0]["alpha"], lm["hopf"][1]["alpha"], lm["lpc"]
    rows = [r for r in cycle_branches() if r["stable"]]
    al = np.array([r["alpha"] for r in rows])
    order = np.argsort(al)
    al = al[order]
    period = np.array([r["period"] for r in rows])[order]
    amp = np.array([r["x_max"] - r["x_min"] for r in rows])[order]

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.3), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1.5, 1, 1]))

    # (a) one cycle of x(t), peaks aligned, for increasing alpha
    show = [7.0, 9.0, 11.0, 13.0, 15.0, 16.5]
    shades = plt.get_cmap("Blues")(np.linspace(0.35, 1.0, len(show)))
    for a, colour in zip(show, shades):
        p = {**BASE, "alpha": a}
        eq = equilibria(p)[0]
        cyc = [c for c in find_cycles(p, eq) if c["stable"]][0]
        t, x, _ = cycle_orbit(cyc["s"], 4.0 * cyc["period"], eq, p, n_points=8000)
        middle = (t > cyc["period"]) & (t < 2.0 * cyc["period"])
        k = np.flatnonzero(middle)[np.argmax(x[middle])]   # a peak in the middle turn
        axes[0].plot(t - t[k], x, color=colour, lw=1.3, label=f"{a:g}")
    axes[0].set_xlim(-60, 160)
    axes[0].set_xlabel("time from CI peak, $t$")
    axes[0].set_ylabel("CI, $x$")
    axes[0].legend(title="$\\alpha$", ncol=3, loc="upper center",
                   bbox_to_anchor=(0.6, 1.0), fontsize=6.5, title_fontsize=7,
                   columnspacing=0.8, handlelength=1.5)
    axes[0].set_ylim(0.2, 2.6)

    # (b) period and (c) amplitude of the stable cycle
    for ax, values, label in ((axes[1], period, "period, $T$"),
                              (axes[2], amp, "CI amplitude, $x_{\\max}-x_{\\min}$")):
        ax.plot(al, values, color=X_COL)
        for a_mark in (a_h1, a_h2, a_lpc):
            ax.axvline(a_mark, color=MUTED, lw=0.7, ls=":")
        label_lines(ax, ((a_h1, "HB1", 0.88, 1), (a_h2, "HB2", 0.2, -1),
                         (a_lpc, "LPC", 0.2, -1)))
        ax.set_xlabel("activation strength, $\\alpha$")
        ax.set_ylabel(label)
        ax.set_xlim(4, 18)
    # The period predicted at HB1, labelled on the plot (a legend marker here
    # looked like a second data point).
    p_h1 = lm["hopf"][0]["period"]
    axes[1].plot(a_h1, p_h1, "o", ms=4, mfc="white", mec=INK, zorder=4)
    axes[1].annotate("$2\\pi/\\omega$ at HB1", (a_h1, p_h1), xytext=(6, 0),
                     textcoords="offset points", va="center", fontsize=6.5)
    for ax, title in zip(axes, ("(a)  one cycle of CI", "(b)  period",
                                "(c)  amplitude")):
        ax.set_title(title, loc="left")
    parameter_note(fig)
    save(fig, "fig2_variation")


# ----------------------------------------------------------------------------
# Figure 3: phase planes
# ----------------------------------------------------------------------------

def draw_phase_plane(ax, a, trajectories, x_lim=(0.0, 2.3), y_lim=(1.6, 4.0)):
    p = {**BASE, "alpha": a}
    eq = equilibria(p)[0]
    _, eq_stable = stability(eq, p)

    # Flow field (direction only), drawn quietly behind everything else.
    xs = np.linspace(*x_lim, 40)
    ys = np.linspace(*y_lim, 40)
    xx, yy = np.meshgrid(xs, ys)
    from hasty import hasty
    uv = hasty(0.0, [xx, yy], p)
    ax.streamplot(xx, yy, uv[0], uv[1], color=FIELD, density=0.9, linewidth=0.6,
                  arrowsize=0.6, zorder=0)

    # Nullclines
    xn = np.linspace(max(x_lim[0], 1e-3), x_lim[1], 800)
    ax.plot(xn, x_nullcline(xn, p), color=X_COL, lw=1.6,
            label="CI nullcline, $\\dot x = 0$")
    ax.plot(xn, y_nullcline(xn, p), color=Y_COL, lw=1.6,
            label="Lac nullcline, $\\dot y = 0$")

    # Limit cycles
    for c in find_cycles(p, eq, u_min=1e-5, n_grid=90):
        _, cx, cy = cycle_orbit(c["s"], c["period"], eq, p, n_points=3000)
        if c["stable"]:
            ax.plot(cx, cy, color=INK, lw=2.0, label="stable cycle", zorder=3)
        else:
            ax.plot(cx, cy, color=INK, lw=1.3, ls=(0, (3, 2)),
                    label="unstable cycle", zorder=3)

    # Sample trajectories
    for i, item in enumerate(trajectories):
        # each item is a start [x, y], or ([x, y], run time)
        start, t_run = item if isinstance(item, tuple) else (item, 600.0)
        t, tx, ty = simulate(p, start, t_run, n_points=6000)
        ax.plot(tx, ty, color=TRAJ_COL, lw=0.9, zorder=2,
                label="trajectory" if i == 0 else None)
        ax.plot(*start, "o", ms=3.5, color=TRAJ_COL, zorder=4)
        k = len(t) // 12
        ax.annotate("", xy=(tx[k + 5], ty[k + 5]), xytext=(tx[k], ty[k]),
                    arrowprops=dict(arrowstyle="-|>", color=TRAJ_COL, lw=0.9),
                    zorder=4)

    ax.plot(*eq, "o", ms=6, zorder=5, mec=INK, mew=1.2,
            mfc=INK if eq_stable else "white",
            label="stable steady state" if eq_stable else "unstable steady state")
    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)
    ax.set_xlabel("CI, $x$")
    return eq


def fig3_phase_planes():
    cases = [
        (4.0, "steady state", [[0.2, 3.6], [1.9, 2.0]]),
        (11.0, "oscillation", [[0.93, 2.80], [2.0, 3.8]]),
        (15.0, "bistable", [([1.30, 2.85], 260.0), [1.30, 3.30], [0.2, 2.0]]),
        # one large excursion and one small perturbation that spirals back in
        (18.0, "steady state", [([0.2, 3.6], 900.0), ([1.25, 2.85], 900.0)]),
    ]
    fig, grid = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 4.9), sharex=True, sharey=True,
                             layout="constrained")
    axes = grid.ravel()
    for ax, (a, regime, starts), letter in zip(axes, cases, "abcd"):
        draw_phase_plane(ax, a, starts)
        ax.set_title(f"({letter})  $\\alpha$ = {a:g}: {regime}", loc="left")
    for ax in grid[0]:
        ax.set_xlabel("")
    for ax in grid[:, 0]:
        ax.set_ylabel("Lac, $y$")
    handles, labels = {}, []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center",
               ncol=4, fontsize=7)
    parameter_note(fig)
    save(fig, "fig3_phase_planes")


# ----------------------------------------------------------------------------
# Figure 4: bifurcation diagrams
# ----------------------------------------------------------------------------

def two_parameter_sweep():
    """Hopf curve and fold-of-cycles curve in the (alpha, gamma_y) plane (cached)."""
    cache = FIG_DIR / "two_parameter.json"
    if cache.exists():
        return json.loads(cache.read_text())
    t0 = time.time()
    hopf_rows = []
    for gy in np.linspace(0.028, 0.0376, 97):
        p = params_with(gamma_y=float(gy))
        for h in hopf_points(p, x_range=(0.2, 2.0), n_grid=1500):
            hopf_rows.append(dict(gamma_y=float(gy), alpha=h["alpha"], x=h["eq"][0],
                                  period=h["period"]))
    # Criticality and fold of cycles along the upper Hopf branch.
    lpc_rows = []
    for gy in np.arange(0.0330, 0.0374, 0.0002):
        p = params_with(gamma_y=float(gy))
        hs = hopf_points(p, x_range=(0.2, 2.0), n_grid=1500)
        if len(hs) < 2:
            continue
        upper = max(hs, key=lambda h: h["alpha"])
        kind = criticality(p, upper, delta=0.01)
        row = dict(gamma_y=float(gy), hopf_alpha=upper["alpha"], type=kind, lpc=None)
        if kind == "subcritical":
            try:
                row["lpc"] = fold_of_cycles(p, upper["alpha"] + 0.02, alpha_step=0.1,
                                            xtol=2e-3)
            except ValueError:
                pass
        lower = min(hs, key=lambda h: h["alpha"])
        row["lower_alpha"] = lower["alpha"]
        row["lower_type"] = criticality(p, lower, delta=0.01)
        lpc_rows.append(row)
        print(f"  gamma_y={gy:.4f}: upper Hopf {upper['alpha']:.3f} ({kind}), "
              f"LPC {row['lpc']}, lower {lower['alpha']:.3f} ({row['lower_type']})")
    out = dict(hopf=hopf_rows, upper=lpc_rows, seconds=time.time() - t0)
    cache.write_text(json.dumps(out, indent=1))
    return out


def fig4_bifurcation():
    lm = landmarks()
    a_h1, a_h2, a_lpc = lm["hopf"][0]["alpha"], lm["hopf"][1]["alpha"], lm["lpc"]
    rows = cycle_branches()
    alphas, xs, _, stable = equilibrium_branch()

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.9), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    a_lo, a_hi = 2.0, 20.0
    for lo, hi, key in ((a_lo, a_h1, "SS"), (a_h1, a_h2, "OSC"),
                        (a_h2, a_lpc, "OSC+SS"), (a_lpc, a_hi, "SS")):
        ax.axvspan(lo, hi, color=REGION[key], zorder=0, lw=0)
        ax.text(0.5 * (lo + hi), 2.32, key, ha="center", va="top", fontsize=6.5,
                color=MUTED)

    # Equilibrium branch: solid where stable, dashed where unstable.
    for mask, style, label in ((stable, "-", "stable steady state"),
                               (~stable, "--", "unstable steady state")):
        seg = np.where(mask, xs, np.nan)
        ax.plot(alphas, seg, color=INK, ls=style, lw=1.4, label=label)

    # Cycles: max and min of x.
    for want, style, label in ((True, "-", "stable cycle (max, min of $x$)"),
                               (False, (0, (3, 2)), "unstable cycle (max, min of $x$)")):
        sel = sorted([r for r in rows if r["stable"] == want], key=lambda r: r["alpha"])
        a_c = [r["alpha"] for r in sel]
        if want:
            a_c = [a_h1] + a_c
            x_eq_h1 = lm["hopf"][0]["eq"][0]
            top = [x_eq_h1] + [r["x_max"] for r in sel]
            bot = [x_eq_h1] + [r["x_min"] for r in sel]
        else:
            a_c = [a_h2] + a_c
            x_eq_h2 = lm["hopf"][1]["eq"][0]
            top = [x_eq_h2] + [r["x_max"] for r in sel]
            bot = [x_eq_h2] + [r["x_min"] for r in sel]
        ax.plot(a_c, top, color=X_COL, ls=style, lw=1.6, label=label)
        ax.plot(a_c, bot, color=X_COL, ls=style, lw=1.6)

    # Landmarks
    for h, name in zip(lm["hopf"], ("HB1", "HB2")):
        ax.plot(h["alpha"], h["eq"][0], "s", ms=4.5, color=INK, zorder=5)
        ax.annotate(f"{name}\n{h['alpha']:.2f}", (h["alpha"], h["eq"][0]),
                    xytext=(-6, -14), textcoords="offset points", ha="right",
                    va="top", fontsize=6.5)
    lpc_rows = sorted([r for r in rows if a_lpc - r["alpha"] < 0.01],
                      key=lambda r: r["alpha"])
    if lpc_rows:
        r = lpc_rows[-1]   # the two cycles closest to the fold; mark their mean
        top = np.mean([q["x_max"] for q in lpc_rows if q["alpha"] == r["alpha"]])
        bottom = np.mean([q["x_min"] for q in lpc_rows if q["alpha"] == r["alpha"]])
        for xv in (top, bottom):
            ax.plot(a_lpc, xv, "^", ms=4.5, color=INK, zorder=5)
        ax.annotate(f"LPC\n{a_lpc:.2f}", (a_lpc, top), xytext=(8, 0),
                    textcoords="offset points", fontsize=6.5, va="center")
    ax.set_xlim(a_lo, a_hi)
    ax.set_ylim(0, 2.35)
    ax.set_xlabel("activation strength, $\\alpha$")
    ax.set_ylabel("CI, $x$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.3)
    ax.set_title(f"(a)  one parameter, $\\gamma_y$ = {GAMMA_Y}", loc="left")

    # (b) two-parameter plane, reproducing the paper's Fig. 2c
    ax = axes[1]
    sweep = two_parameter_sweep()
    hopf = sweep["hopf"]
    upper = sweep["upper"]
    gys = sorted({r["gamma_y"] for r in hopf})
    lower_a, upper_a, g_ok = [], [], []
    for gy in gys:
        here = sorted(r["alpha"] for r in hopf if r["gamma_y"] == gy)
        if len(here) >= 2:
            lower_a.append(here[0])
            upper_a.append(here[-1])
            g_ok.append(gy)
    lower_a, upper_a, g_ok = map(np.array, (lower_a, upper_a, g_ok))
    # closed Hopf curve: lower branch up to the nose, upper branch back down
    curve_a = np.concatenate([lower_a, upper_a[::-1]])
    curve_g = np.concatenate([g_ok, g_ok[::-1]])
    ax.fill(curve_a, curve_g, color=REGION["OSC"], lw=0, zorder=0)

    subs = [r for r in upper if r["type"] == "subcritical" and r["lpc"] is not None]
    if subs:
        g_sub = np.array([r["gamma_y"] for r in subs])
        a_hb = np.array([r["hopf_alpha"] for r in subs])
        a_lp = np.array([r["lpc"] for r in subs])
        ax.fill(np.concatenate([a_hb, a_lp[::-1]]),
                np.concatenate([g_sub, g_sub[::-1]]),
                color=REGION["OSC+SS"], lw=0, zorder=0)
        ax.plot(a_lp, g_sub, color=Y_COL, lw=1.6, label="fold of cycles (LPC)")
        # Highest gamma_y where the upper Hopf point was confirmed subcritical.
        # The switch to supercritical (a generalised Hopf point) lies between
        # here and the top of the curve; it is not resolved more finely.
        g_bautin = g_sub.max()
    else:
        g_bautin = np.inf

    # Hopf curve: solid where supercritical, dashed where subcritical.
    ax.plot(lower_a, g_ok, color=INK, lw=1.4, label="Hopf, supercritical")
    sup = g_ok >= g_bautin
    ax.plot(np.where(sup, upper_a, np.nan), g_ok, color=INK, lw=1.4)
    ax.plot(np.where(g_ok <= g_bautin, upper_a, np.nan), g_ok, color=INK, lw=1.4,
            ls=(0, (3, 2)), label="Hopf, subcritical")

    ax.axhline(GAMMA_Y, color=X_COL, lw=0.9, ls=":")
    ax.text(7.0, GAMMA_Y, "slice in (a)", color=X_COL, fontsize=6.5, ha="left",
            va="bottom")
    ax.text(4.6, 0.0372, "SS", fontsize=7, color=MUTED)
    ax.text(9.5, 0.0335, "OSC", fontsize=7, color=MUTED)
    if subs:
        ax.text(18.7, 0.03495, "OSC+SS", fontsize=6.5, color=MUTED, ha="center",
                va="center")
    ax.set_xlim(4, 20)
    ax.set_ylim(0.030, 0.0378)
    ax.set_xlabel("activation strength, $\\alpha$")
    ax.set_ylabel("Lac degradation, $\\gamma_y$")
    ax.legend(loc="lower right", fontsize=6.3)
    ax.set_title("(b)  two parameters (cf. paper Fig. 2c)", loc="left")
    parameter_note(fig, include_gamma_y=False)   # gamma_y is in (a)'s title and (b)'s axis
    save(fig, "fig4_bifurcation")


# ----------------------------------------------------------------------------
# Figure 5: hysteresis, shown by sweeping alpha up and then down
# ----------------------------------------------------------------------------

SWEEP_STEP = 0.1      # change in alpha between runs
SWEEP_KICK = 0.005    # smallest distance kept from the steady state (a noise floor);
                      # smaller than the unstable cycle just above HB2 (about 0.01 at
                      # alpha = 13.08, 0.04 at 13.1), so it cannot trigger an early jump
SWEEP_CHUNK = 1400.0  # about 10 periods per simulation chunk
SWEEP_MAX_CHUNKS = 40
SWEEP_TOL = 1e-3      # settled when the amplitude changes by less than this per chunk


def settle(p, state):
    """Run from `state` until the long-term behaviour stops changing.

    Returns (final state, x_max, x_min, time run) over the last chunk.
    """
    eq = equilibria(p)[0]
    if np.hypot(*(np.asarray(state) - eq)) < SWEEP_KICK:
        state = eq + np.array([SWEEP_KICK, 0.0])
    prev, total = None, 0.0
    for _ in range(SWEEP_MAX_CHUNKS):
        _, x, y = simulate(p, state, SWEEP_CHUNK, n_points=5601)
        total += SWEEP_CHUNK
        state = np.array([x[-1], y[-1]])
        amp = x.max() - x.min()
        if prev is not None and abs(amp - prev) < SWEEP_TOL:
            break
        prev = amp
    return state, float(x.max()), float(x.min()), total


def hysteresis_sweep():
    """Quasi-static sweep: alpha stepped up from 4 to 20, then back down to 4.

    Each run starts where the previous one ended, so the system can only move
    to a new attractor when the one it is on disappears or loses stability.
    Cached in figures/hysteresis.json (delete it to recompute).
    """
    cache = FIG_DIR / "hysteresis.json"
    if cache.exists():
        return json.loads(cache.read_text())
    # Step 0.1, refined to 0.01 near the fold of cycles: there the stable and
    # unstable cycles are so close that a 0.1 step can land the state inside the
    # unstable cycle and switch off the oscillation just before the fold.
    grid = np.unique(np.round(np.concatenate([
        np.arange(4.0, 20.0 + 1e-9, SWEEP_STEP),
        np.arange(16.50, 16.70 + 1e-9, 0.01),
    ]), 6))
    out = dict(step=SWEEP_STEP, kick=SWEEP_KICK, chunk=SWEEP_CHUNK,
               max_chunks=SWEEP_MAX_CHUNKS, tol=SWEEP_TOL)
    state = equilibria({**BASE, "alpha": grid[0]})[0]
    for name, alphas in (("up", grid), ("down", grid[::-1])):
        rows = []
        for a in alphas:
            state, x_max, x_min, t_run = settle({**BASE, "alpha": float(a)}, state)
            rows.append(dict(alpha=float(a), x_max=x_max, x_min=x_min,
                             amplitude=x_max - x_min, time=t_run))
        out[name] = rows
        print(f"  sweep {name} done")
    cache.write_text(json.dumps(out, indent=1))
    return out


def sweep_jumps(sweep, big=0.5):
    """Where each sweep switches attractor: the last alpha before and first after."""
    up = sweep["up"]
    down = sweep["down"]
    i = next(k for k in range(1, len(up))
             if up[k - 1]["amplitude"] > big and up[k]["amplitude"] < big)
    j = next(k for k in range(1, len(down))
             if down[k - 1]["amplitude"] < big and down[k]["amplitude"] > big)
    return dict(up_off=(up[i - 1]["alpha"], up[i]["alpha"]),
                down_on=(down[j - 1]["alpha"], down[j]["alpha"]))


def fig5_hysteresis():
    lm = landmarks()
    a_h1, a_h2, a_lpc = lm["hopf"][0]["alpha"], lm["hopf"][1]["alpha"], lm["lpc"]
    sweep = hysteresis_sweep()
    jumps = sweep_jumps(sweep)
    rows = cycle_branches()
    alphas, xs, _, stable = equilibrium_branch(alpha_range=(4.0, 20.0))
    UP_COL, DOWN_COL = X_COL, TRAJ_COL

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.7), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1.25, 1]))

    def shade(ax, lo, hi):
        for a0, a1, key in ((lo, a_h1, "SS"), (a_h1, a_h2, "OSC"),
                            (a_h2, a_lpc, "OSC+SS"), (a_lpc, hi, "SS")):
            ax.axvspan(max(a0, lo), min(a1, hi), color=REGION[key], zorder=0, lw=0)
        for a_mark in (a_h1, a_h2, a_lpc):
            if lo < a_mark < hi:
                ax.axvline(a_mark, color=MUTED, lw=0.7, ls=":", zorder=1)

    def branch(sel_stable, key):
        sel = sorted([r for r in rows if r["stable"] == sel_stable], key=lambda r: r["alpha"])
        return np.array([r["alpha"] for r in sel]), np.array([r[key] for r in sel])

    # (a) amplitude along each sweep, over the computed branches
    ax = axes[0]
    shade(ax, 4.0, 20.0)
    a_s, top = branch(True, "x_max")
    _, bot = branch(True, "x_min")
    ax.plot(np.r_[a_h1, a_s], np.r_[0.0, top - bot], color=FIELD, lw=3.0, zorder=2,
            label="computed stable cycle / steady state")
    a_u, top_u = branch(False, "x_max")
    _, bot_u = branch(False, "x_min")
    ax.plot(np.r_[a_h2, a_u], np.r_[0.0, top_u - bot_u], color=FIELD, lw=1.6,
            ls=(0, (3, 2)), zorder=2, label="computed unstable cycle / steady state")
    ax.plot([4.0, a_h1], [0, 0], color=FIELD, lw=3.0, zorder=2)
    ax.plot([a_h1, a_h2], [0, 0], color=FIELD, lw=1.6, ls=(0, (3, 2)), zorder=2)
    ax.plot([a_h2, 20.0], [0, 0], color=FIELD, lw=3.0, zorder=2)
    for name, col, marker, lab in (("up", UP_COL, "^", "sweep up ($\\alpha$ increasing)"),
                                   ("down", DOWN_COL, "v", "sweep down ($\\alpha$ decreasing)")):
        r = sweep[name]
        ax.plot([q["alpha"] for q in r], [q["amplitude"] for q in r], marker, color=col,
                ms=2.6, mew=0, zorder=4, label=lab)
    # path arrows
    arrow = dict(arrowstyle="-|>", lw=1.0, mutation_scale=8)
    a_off = 0.5 * sum(jumps["up_off"])
    a_on = 0.5 * sum(jumps["down_on"])
    ax.annotate("", xy=(a_off, 0.12), xytext=(a_off, 1.45),
                arrowprops=dict(color=UP_COL, **arrow), zorder=5)
    ax.annotate("", xy=(a_on, 1.3), xytext=(a_on, 0.12),
                arrowprops=dict(color=DOWN_COL, **arrow), zorder=5)
    ax.annotate("", xy=(15.6, 1.86), xytext=(13.6, 1.72),
                arrowprops=dict(color=UP_COL, **arrow), zorder=5)
    ax.annotate("", xy=(14.0, -0.13), xytext=(16.2, -0.13),
                arrowprops=dict(color=DOWN_COL, **arrow), zorder=5)
    label_lines(ax, [(a_h1, "HB1", 0.93, 1), (a_h2, "HB2", 0.93, -1),
                     (a_lpc, "LPC", 0.93, 1)])
    ax.set_xlim(4.0, 20.0)
    ax.set_ylim(-0.25, 2.05)
    ax.set_xlabel("activation strength, $\\alpha$")
    ax.set_ylabel("CI amplitude, $x_{\\max}-x_{\\min}$")
    ax.set_title("(a)  amplitude reached along each sweep", loc="left")

    # (b) the bistable window: max and min of x, over Fig. 4(a)'s branches
    ax = axes[1]
    lo, hi = 11.5, 17.5
    shade(ax, lo, hi)
    keep = (alphas >= lo) & (alphas <= hi)
    for mask, style, lw in ((stable, "-", 3.0), (~stable, (0, (3, 2)), 1.6)):
        ax.plot(alphas[keep], np.where(mask, xs, np.nan)[keep], color=FIELD, ls=style,
                lw=lw, zorder=2)
    for sel_stable, style, lw in ((True, "-", 3.0), (False, (0, (3, 2)), 1.6)):
        a_c, t_c = branch(sel_stable, "x_max")
        _, b_c = branch(sel_stable, "x_min")
        ax.plot(a_c, t_c, color=FIELD, ls=style, lw=lw, zorder=2)
        ax.plot(a_c, b_c, color=FIELD, ls=style, lw=lw, zorder=2)
    for name, col, marker in (("up", UP_COL, "^"), ("down", DOWN_COL, "v")):
        r = [q for q in sweep[name] if lo <= q["alpha"] <= hi]
        a_r = [q["alpha"] for q in r]
        ax.plot(a_r, [q["x_max"] for q in r], marker, color=col, ms=2.6, mew=0, zorder=4)
        ax.plot(a_r, [q["x_min"] for q in r], marker, color=col, ms=2.6, mew=0, zorder=4)
    label_lines(ax, [(a_h2, "HB2", 0.95, -1), (a_lpc, "LPC", 0.95, 1)])
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.2, 2.3)
    ax.set_xlabel("activation strength, $\\alpha$")
    ax.set_ylabel("CI, $x$ (max and min)")
    ax.set_title("(b)  CI extremes in the bistable window", loc="left")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=6.8,
               markerscale=2.2)
    parameter_note(fig)
    save(fig, "fig5_hysteresis")


# ----------------------------------------------------------------------------
# Numbers for the report
# ----------------------------------------------------------------------------

def results():
    lm = landmarks()
    out = dict(parameters=dict(BASE), landmarks=dict(
        hopf=[dict(alpha=h["alpha"], type=h["type"], x=h["eq"][0], y=h["eq"][1],
                   onset_period=h["period"]) for h in lm["hopf"]],
        fold_of_cycles=lm["lpc"]))
    per_alpha = {}
    for a in (4.0, 7.0, 11.0, 13.0, 15.0, 18.0):
        p = {**BASE, "alpha": a}
        eq = equilibria(p)[0]
        eig, st = stability(eq, p)
        entry = dict(x_star=eq[0], y_star=eq[1], eigenvalues=[str(np.round(e, 5)) for e in eig],
                     stable=st, cycles=[])
        for c in find_cycles(p, eq, u_min=1e-5, n_grid=90):
            _, x, y = cycle_orbit(c["s"], c["period"], eq, p, n_points=3000)
            entry["cycles"].append(dict(stable=c["stable"], period=c["period"],
                                        period_minutes=c["period"] / 20.0,
                                        x_range=[x.min(), x.max()],
                                        y_range=[y.min(), y.max()],
                                        CI_nM=[8 * x.min(), 8 * x.max()],
                                        Lac_nM=[84 * y.min(), 84 * y.max()]))
        t, x, _ = simulate(p, [0.0, 0.0], 6000.0, n_points=60001)
        late = t > 3000
        entry["simulated_period_from_zero"] = oscillation_period(t[late], x[late])
        per_alpha[str(a)] = entry
    out["per_alpha"] = per_alpha
    out["unit_conversion"] = "X [nM] ~ 8x, Y [nM] ~ 84y, real time [min] ~ t/20 (paper, m1 = 50 nM)"
    (FIG_DIR / "results.json").write_text(json.dumps(out, indent=1, default=float))
    print("wrote results.json")


FIGURES = dict(fig1=fig1_timeseries, fig2=fig2_variation, fig3=fig3_phase_planes,
               fig4=fig4_bifurcation, fig5=fig5_hysteresis, results=results)

if __name__ == "__main__":
    chosen = sys.argv[1:] or list(FIGURES)
    for name in chosen:
        t0 = time.time()
        FIGURES[name]()
        print(f"  {name}: {time.time() - t0:.1f} s")
