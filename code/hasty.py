"""Hasty et al. (2002) synthetic CI/Lac gene oscillator: dimensionless model.

Eq. (2) of Hasty, Dolnik, Rottschafer & Collins, Phys. Rev. Lett. 88, 148101 (2002):

    dx/dt        = f(x, y) - gamma_x * x
    tau_y dy/dt  = f(x, y) - gamma_y * y

    f(x, y) = (1 + x^2 + alpha*sigma*x^4) / ((1 + x^2 + sigma*x^4) * (1 + y^4))

x is the scaled CI concentration (X [nM] ~ 8x), y the scaled Lac concentration
(Y [nM] ~ 84y) and t is dimensionless time (real time [min] ~ t/20).
Both genes sit behind the same promoter, so the same transcription term f
drives both equations.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# Parameter values from the paper (Table I and the Fig. 2 caption).
PAPER = dict(alpha=11.0, sigma=2.0, gamma_x=0.105, gamma_y=0.036, tau_y=5.0)


def params_with(**changes) -> dict:
    """Paper parameters with some values replaced."""
    unknown = set(changes) - set(PAPER)
    if unknown:
        raise KeyError(f"unknown parameter(s): {sorted(unknown)}")
    return {**PAPER, **changes}


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

def transcription(x, y, alpha, sigma):
    """Shared transcription term f(x, y) of the P*_RM promoter.

    Numerator: promoter states that transcribe (empty, one CI dimer at OR1,
    dimers at OR1 and OR2 with the rate boosted alpha times).
    Denominator: all CI binding states, times (1 + y^4) because a Lac
    tetramer at OR3* switches the promoter off.
    """
    x2 = x * x
    x4 = x2 * x2
    return (1.0 + x2 + alpha * sigma * x4) / ((1.0 + x2 + sigma * x4) * (1.0 + y**4))


def hasty(t, state, params):
    """Right-hand side of Eq. (2); same call pattern as the course models."""
    x, y = state
    p = {**PAPER, **params}
    f = transcription(x, y, p["alpha"], p["sigma"])
    return np.array([f - p["gamma_x"] * x, (f - p["gamma_y"] * y) / p["tau_y"]])


def transcription_gradient(x, y, alpha, sigma):
    """Analytic partial derivatives (df/dx, df/dy)."""
    x2 = x * x
    x4 = x2 * x2
    num = 1.0 + x2 + alpha * sigma * x4
    den = 1.0 + x2 + sigma * x4
    rep = 1.0 / (1.0 + y**4)
    dnum = 2.0 * x + 4.0 * alpha * sigma * x * x2
    dden = 2.0 * x + 4.0 * sigma * x * x2
    fx = rep * (dnum * den - num * dden) / den**2
    fy = -(num / den) * 4.0 * y**3 / (1.0 + y**4) ** 2
    return fx, fy


def jacobian(state, params) -> np.ndarray:
    """Analytic Jacobian of Eq. (2)."""
    x, y = state
    p = {**PAPER, **params}
    fx, fy = transcription_gradient(x, y, p["alpha"], p["sigma"])
    return np.array([
        [fx - p["gamma_x"], fy],
        [fx / p["tau_y"], (fy - p["gamma_y"]) / p["tau_y"]],
    ])


# ----------------------------------------------------------------------------
# Equilibria
# ----------------------------------------------------------------------------
# At equilibrium f = gamma_x x = gamma_y y, so y* = (gamma_x / gamma_y) x*.
# alpha appears linearly in f, so each x* fixes the alpha that makes it an
# equilibrium (the "choose p*, read off alpha" trick from practical 2, P2.6).

def alpha_for_equilibrium(x, params):
    """The alpha for which (x, gamma_x x / gamma_y) is an equilibrium."""
    p = {**PAPER, **params}
    x = np.asarray(x, dtype=float)
    y = p["gamma_x"] * x / p["gamma_y"]
    den = 1.0 + x**2 + p["sigma"] * x**4
    return (p["gamma_x"] * x * den * (1.0 + y**4) - 1.0 - x**2) / (p["sigma"] * x**4)


def equilibria(params, x_max=20.0, n_grid=4000):
    """All equilibria for the given parameters (reduced to one equation in x)."""
    p = {**PAPER, **params}
    ratio = p["gamma_x"] / p["gamma_y"]

    def g(x):
        return transcription(x, ratio * x, p["alpha"], p["sigma"]) - p["gamma_x"] * x

    xs = np.linspace(1e-9, x_max, n_grid)
    gs = g(xs)
    roots = []
    for a, b, ga, gb in zip(xs[:-1], xs[1:], gs[:-1], gs[1:]):
        if ga == 0.0:
            roots.append(a)
        elif ga * gb < 0.0:
            roots.append(brentq(g, a, b, xtol=1e-14))
    return [np.array([x, ratio * x]) for x in roots]


def stability(state, params):
    """Eigenvalues of the Jacobian and whether the equilibrium is stable."""
    eig = np.linalg.eigvals(jacobian(state, params))
    return eig, bool(np.all(eig.real < 0))


# ----------------------------------------------------------------------------
# Nullclines
# ----------------------------------------------------------------------------

def x_nullcline(x, params):
    """y on the curve dx/dt = 0, solved exactly: 1 + y^4 = N(x) / (gamma_x x D(x)).

    Returns nan where no non-negative y exists.
    """
    p = {**PAPER, **params}
    x = np.asarray(x, dtype=float)
    activation = transcription(x, 0.0, p["alpha"], p["sigma"])  # N/D, Lac absent
    inner = activation / (p["gamma_x"] * x) - 1.0
    return np.where(inner >= 0.0, np.abs(inner) ** 0.25, np.nan)


def y_nullcline(x, params):
    """y on the curve dy/dt = 0: y (1 + y^4) = N(x) / (gamma_y D(x)).

    The left side increases with y, so there is exactly one y for each x.
    """
    p = {**PAPER, **params}
    out = []
    for xi in np.atleast_1d(x):
        rhs = transcription(xi, 0.0, p["alpha"], p["sigma"]) / p["gamma_y"]
        out.append(brentq(lambda y: y * (1.0 + y**4) - rhs, 0.0, rhs + 1.0,
                          xtol=1e-13))
    return np.array(out)


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------

def simulate(params, initial_state, t_end, n_points=20001, t_start=0.0,
             rtol=1e-9, atol=1e-11):
    """Integrate Eq. (2) with LSODA and return (t, x, y)."""
    p = {**PAPER, **params}
    t_eval = np.linspace(t_start, t_end, n_points)
    sol = solve_ivp(hasty, (t_start, t_end), initial_state, args=(p,),
                    method="LSODA", t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y[0], sol.y[1]


# ----------------------------------------------------------------------------
# Limit cycles via a Poincare return map
# ----------------------------------------------------------------------------
# In a planar system every limit cycle must surround an equilibrium. With one
# equilibrium (x*, y*), every cycle crosses the ray {y = y*, x > x*} exactly
# once per turn, moving upwards (dy/dt > 0 there because f grows with x).
# Starting on the ray at x = s and following the flow once round gives the
# return map P(s). Limit cycles are fixed points P(s) = s; a cycle is stable
# when P'(s) < 1 and unstable when P'(s) > 1. Unlike stepping a stable orbit
# along in alpha, this finds stable AND unstable cycles, including the pair
# that meet at a fold of cycles.

def return_map(s, eq, params, t_max=4000.0, rtol=1e-10, atol=1e-12):
    """One turn of the flow from (s, y*) back to the ray. Returns (P(s), period)."""
    p = {**PAPER, **params}
    y_star = eq[1]

    # Leave the ray first: dy/dt > 0 on it, so after a short time y > y*
    # and the next upward crossing of y = y* is the return to the ray.
    t_leave = 1.0
    first = solve_ivp(hasty, (0.0, t_leave), [s, y_star], args=(p,),
                      method="LSODA", rtol=rtol, atol=atol)

    def crossing(t, state, _p):
        return state[1] - y_star
    crossing.direction = 1.0
    crossing.terminal = True

    sol = solve_ivp(hasty, (t_leave, t_max), first.y[:, -1], args=(p,),
                    method="LSODA", events=crossing, rtol=rtol, atol=atol)
    if sol.t_events[0].size == 0:
        return np.nan, np.nan
    x_back = sol.y_events[0][0][0]
    if x_back <= eq[0]:
        return np.nan, np.nan
    return x_back, sol.t_events[0][0]


def find_cycles(params, eq=None, u_min=1e-4, u_max=None, n_grid=60):
    """All limit cycles crossing the ray, found as roots of P(s) - s.

    s is scanned at x* + u with u log-spaced in [u_min, u_max].
    Returns a list of dicts with the crossing point, period and stability.
    """
    p = {**PAPER, **params}
    if eq is None:
        eqs = equilibria(p)
        if len(eqs) != 1:
            raise ValueError(f"expected one equilibrium, found {len(eqs)}")
        eq = eqs[0]
    if u_max is None:
        u_max = 6.0
    us = np.geomspace(u_min, u_max, n_grid)
    gs = np.array([return_map(eq[0] + u, eq, p)[0] - (eq[0] + u) for u in us])

    cycles = []
    for ua, ub, ga, gb in zip(us[:-1], us[1:], gs[:-1], gs[1:]):
        if np.isnan(ga) or np.isnan(gb) or ga * gb > 0.0:
            continue

        def g(u):
            return return_map(eq[0] + u, eq, p)[0] - (eq[0] + u)

        u_root = brentq(g, ua, ub, xtol=1e-10)
        s = eq[0] + u_root
        _, period = return_map(s, eq, p)
        cycles.append(dict(s=s, period=period, stable=bool(ga > 0.0 > gb)))
    return cycles


def max_return_gap(params, u_lo, u_hi, n_grid=25):
    """Largest value of P(s) - s for s = x* + u, u in [u_lo, u_hi].

    When the equilibrium is stable, P(s) - s < 0 next to it. A stable/unstable
    pair of cycles exists exactly when P(s) - s is positive between them, so
    (searched in a window around that bump) this maximum crosses zero at the
    fold of cycles. Returns (max gap, u where it occurs).
    """
    from scipy.optimize import minimize_scalar

    p = {**PAPER, **params}
    eq = equilibria(p)[0]

    def gap(u):
        back, _ = return_map(eq[0] + u, eq, p)
        return back - (eq[0] + u)

    us = np.linspace(u_lo, u_hi, n_grid)
    gaps = np.array([gap(u) for u in us])
    i = int(np.nanargmax(gaps))
    lo, hi = us[max(i - 1, 0)], us[min(i + 1, n_grid - 1)]
    best = minimize_scalar(lambda u: -gap(u), bounds=(lo, hi), method="bounded",
                           options=dict(xatol=1e-7))
    return -best.fun, best.x


def criticality(params, hopf, delta=0.02):
    """'supercritical' or 'subcritical' for a Hopf point in alpha.

    Supercritical: a small STABLE cycle appears on the side where the
    equilibrium is unstable. Subcritical: a small UNSTABLE cycle exists on the
    side where the equilibrium is still stable.
    """
    p = {**PAPER, **params}
    # Look on both sides and keep the smallest cycle: that is the one born at
    # this Hopf point (its size grows like sqrt(delta)). A larger cycle that
    # already exists on one side, e.g. the big stable cycle next to a
    # subcritical point, must not be mistaken for it.
    candidates = []
    for side in (-1.0, 1.0):
        q = {**p, "alpha": hopf["alpha"] + side * delta}
        eq = equilibria(q)[0]
        _, eq_stable = stability(eq, q)
        for c in find_cycles(q, eq, u_min=1e-5, u_max=0.3, n_grid=60):
            candidates.append((c["s"] - eq[0], eq_stable, c["stable"]))
    if not candidates:
        return "undetermined"
    _, eq_stable, cycle_stable = min(candidates)
    if eq_stable and not cycle_stable:
        return "subcritical"
    if not eq_stable and cycle_stable:
        return "supercritical"
    return "undetermined"


def hopf_points(params, x_range=(0.2, 3.0), n_grid=3000):
    """Hopf bifurcations in alpha with the other parameters fixed.

    Along the equilibrium branch (parametrised by x*, with alpha read off),
    a Hopf point is where trace(J) = 0 while det(J) > 0.
    Returns dicts with alpha, the equilibrium and the period at onset 2*pi/omega.
    """
    p = {**PAPER, **params}
    ratio = p["gamma_x"] / p["gamma_y"]

    def trace_at(x):
        a = float(alpha_for_equilibrium(x, p))
        return np.trace(jacobian([x, ratio * x], {**p, "alpha": a}))

    xs = np.linspace(*x_range, n_grid)
    trs = np.array([trace_at(x) for x in xs])
    points = []
    for xa, xb, ta, tb in zip(xs[:-1], xs[1:], trs[:-1], trs[1:]):
        if ta * tb >= 0.0:
            continue
        x_h = brentq(trace_at, xa, xb, xtol=1e-14)
        a_h = float(alpha_for_equilibrium(x_h, p))
        J = jacobian([x_h, ratio * x_h], {**p, "alpha": a_h})
        if np.linalg.det(J) <= 0.0 or a_h <= 1.0:
            continue
        omega = np.sqrt(np.linalg.det(J))
        points.append(dict(alpha=a_h, eq=np.array([x_h, ratio * x_h]),
                           omega=omega, period=2.0 * np.pi / omega))
    return points


def fold_of_cycles(params, alpha_start, alpha_step=0.05, alpha_max=60.0,
                   xtol=1e-4):
    """alpha at which the stable and unstable cycles meet and vanish.

    alpha_start must have a stable equilibrium with an unstable and a stable
    cycle round it (just past a subcritical Hopf). alpha is stepped upwards,
    following the positive bump of P(s) - s between the two cycles, until the
    bump disappears; the fold is then pinned down by bisection.
    """
    p = {**PAPER, **params}
    q = {**p, "alpha": alpha_start}
    eq = equilibria(q)[0]
    cycles = find_cycles(q, eq)
    unstable = [c for c in cycles if not c["stable"]]
    stable = [c for c in cycles if c["stable"]]
    if not (unstable and stable):
        raise ValueError(f"no cycle pair at alpha = {alpha_start}")
    u_lo, u_hi = unstable[0]["s"] - eq[0], stable[0]["s"] - eq[0]
    gap, u_peak = max_return_gap(q, u_lo, u_hi)

    def window(u):
        width = max(0.25 * u, 0.05)
        return max(u - width, 1e-4), u + width

    a_lo = alpha_start
    a_hi = None
    a = alpha_start
    while a < alpha_max:
        a = a + alpha_step
        g, u_new = max_return_gap({**p, "alpha": a}, *window(u_peak))
        if g > 0.0:
            a_lo, u_peak = a, u_new
        else:
            a_hi = a
            break
    if a_hi is None:
        raise ValueError("no fold of cycles found below alpha_max")
    while a_hi - a_lo > xtol:
        mid = 0.5 * (a_lo + a_hi)
        g, u_new = max_return_gap({**p, "alpha": mid}, *window(u_peak))
        if g > 0.0:
            a_lo, u_peak = mid, u_new
        else:
            a_hi = mid
    return 0.5 * (a_lo + a_hi)


def cycle_orbit(s, period, eq, params, n_points=4000):
    """Sample one full turn of the cycle through (s, y*)."""
    p = {**PAPER, **params}
    t = np.linspace(0.0, period, n_points)
    sol = solve_ivp(hasty, (0.0, period), [s, eq[1]], args=(p,), method="LSODA",
                    t_eval=t, rtol=1e-10, atol=1e-12)
    return sol.t, sol.y[0], sol.y[1]


def oscillation_period(t, x, prominence=0.05):
    """Mean peak-to-peak period of x (np.nan if it does not oscillate)."""
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(x, prominence=prominence)
    if len(peaks) < 3:
        return np.nan
    return float(np.mean(np.diff(t[peaks])))
