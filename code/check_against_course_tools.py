"""Cross-check my analysis against the course package (pySEMTM0009).

1. Equilibria: the course's pseudo-arclength continuation (continue_equilibria)
   against my exact parametrisation alpha(x*).
2. Stable limit cycles: the course's shooting continuation
   (continue_periodic_orbit, as in practical 2, P2.6) against my Poincare
   return map, comparing period and the max/min of x.

Run: .venv\\Scripts\\python.exe code\\check_against_course_tools.py
Writes figures/validation.json.
"""

import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from semtm0009 import continue_equilibria, continue_periodic_orbit

from hasty import (alpha_for_equilibrium, cycle_orbit, equilibria, find_cycles,
                   hasty, params_with, simulate)

ROOT = Path(__file__).resolve().parents[1]
BASE = params_with(gamma_y=0.036)
report = {}

# 1. Equilibrium branch ------------------------------------------------------
p0 = {**BASE, "alpha": 4.0}
eq0 = equilibria(p0)[0]
branch = continue_equilibria(hasty, eq0, "alpha", p0, max_points=400,
                             parameter_bounds=(4.0, 20.0))
alphas = np.asarray(branch.parameters)
states = np.asarray(branch.states)
mine = alpha_for_equilibrium(states[:, 0], BASE)
report["equilibrium_branch"] = dict(
    points=int(len(alphas)),
    alpha_range=[float(alphas.min()), float(alphas.max())],
    max_alpha_mismatch=float(np.max(np.abs(mine - alphas))),
)
print("equilibria:", report["equilibrium_branch"])

# 2. Stable cycles -----------------------------------------------------------
# Seed: one cycle of a long alpha = 11 simulation, peak to peak (as in P2.6).
p11 = {**BASE, "alpha": 11.0}
t, x, y = simulate(p11, [0.3, 2.0], 3000.0, n_points=30001)
late = t > 1500
peaks, _ = find_peaks(x[late], prominence=0.5)
one = slice(peaks[0], peaks[1] + 1)
seed_orbit = np.vstack([x[late][one], y[late][one]])
seed_times = t[late][one] - t[late][one][0]

rows = []
for direction, values in (("down", np.linspace(11.0, 6.3, 25)),
                          ("up", np.linspace(11.0, 16.4, 28))):
    pb = continue_periodic_orbit(hasty, seed_orbit, seed_times, "alpha", BASE,
                                 parameter_values=values)
    for a, ok, st, T, mx, mn in zip(values, pb.converged, pb.stable, pb.periods,
                                    pb.maxima, pb.minima):
        if not ok:
            continue
        p = {**BASE, "alpha": float(a)}
        eq = equilibria(p)[0]
        stable_cycles = [c for c in find_cycles(p, eq) if c["stable"]]
        c = max(stable_cycles, key=lambda c: c["s"])
        _, cx, _ = cycle_orbit(c["s"], c["period"], eq, p, n_points=3000)
        rows.append(dict(alpha=float(a), course_stable=bool(st),
                         course_period=float(T), my_period=float(c["period"]),
                         course_xmax=float(mx[0]), my_xmax=float(cx.max()),
                         course_xmin=float(mn[0]), my_xmin=float(cx.min())))

period_err = max(abs(r["course_period"] - r["my_period"]) / r["my_period"] for r in rows)
amp_err = max(max(abs(r["course_xmax"] - r["my_xmax"]), abs(r["course_xmin"] - r["my_xmin"]))
              for r in rows)
report["stable_cycles"] = dict(compared=len(rows),
                               all_stable_in_course_tool=all(r["course_stable"] for r in rows),
                               max_relative_period_difference=period_err,
                               max_abs_x_extreme_difference=amp_err,
                               rows=rows)
print(f"cycles: {len(rows)} compared, max period difference {100 * period_err:.3f} %, "
      f"max x difference {amp_err:.2e}")
(ROOT / "figures" / "validation.json").write_text(json.dumps(report, indent=1))
print("wrote figures/validation.json")
