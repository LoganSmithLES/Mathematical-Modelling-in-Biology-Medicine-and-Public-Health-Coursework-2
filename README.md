# Hasty et al. (2002) synthetic gene oscillator: dynamics and bifurcations in α

Code for my SEMTM0009 Part 2 coursework (paper: Hasty, Dolnik, Rottschäfer & Collins,
*Synthetic gene network for entraining and amplifying cellular oscillations*,
Phys. Rev. Lett. 88, 148101, 2002; case 3, free parameter α, dimensionless model, Eq. 2).

## Reproduce

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe code\test_hasty.py
.venv\Scripts\python.exe code\make_figures.py
.venv\Scripts\python.exe code\check_against_course_tools.py
```

`make_figures.py` writes every figure to `figures/` (PDF and 300 dpi PNG) and the key
numbers to `figures/results.json`. The slow parts are cached: the limit-cycle branches
in `figures/cycle_branches.json` (about 2 minutes), the two-parameter sweep in
`figures/two_parameter.json` (about 10 minutes) and the hysteresis sweep in
`figures/hysteresis.json`. Delete them to recompute.

## Files

| File | What it does |
|---|---|
| `code/hasty.py` | The model (Eq. 2), analytic Jacobian, equilibria, nullclines, simulation, Hopf points, limit cycles, fold of cycles |
| `code/test_hasty.py` | Hand-calculated rates, analytic vs numerical Jacobian, equilibrium checks |
| `code/make_figures.py` | All report figures and `results.json` |
| `code/check_against_course_tools.py` | Cross-check against the course package (`figures/validation.json`) |
| `requirements.txt` | Exact package versions, including the course package pySEMTM0009 |
| `report/main.tex`, `report/refs.bib` | The report (LaTeX source and references; uses `cwtemplate.cls`, `UoB.pdf` and the figure copies in `report/figures/`) |

## Model

```
dx/dt       = f(x, y) - γx x
τy dy/dt    = f(x, y) - γy y
f(x, y)     = (1 + x² + ασx⁴) / ((1 + x² + σx⁴)(1 + y⁴))
```

x = CI (X [nM] ≈ 8x), y = Lac (Y [nM] ≈ 84y), t dimensionless (real time [min] ≈ t/20).
Fixed parameters (paper, Table I and Fig. 2): σ = 2, γx = 0.105, τy = 5, γy = 0.036.
α (activation of P*RM when a CI dimer is bound at OR2) is the free parameter.

## Methods

* **Simulation.** `scipy.integrate.solve_ivp`, LSODA, rtol 1e-9, atol 1e-11.
* **Equilibria.** At equilibrium f = γx x = γy y, so y* = (γx/γy) x*. α enters f
  linearly, so each x* gives the α that makes it an equilibrium, α(x*), in closed form
  (the same idea as practical 2, P2.6). α(x*) is increasing, so there is exactly one
  equilibrium for each α.
* **Stability.** Eigenvalues of the analytic Jacobian (checked against the course's
  `numerical_jacobian`).
* **Hopf points.** Along the branch, trace J = 0 with det J > 0, solved with `brentq`.
  The period at onset is 2π/ω with ω² = det J.
* **Limit cycles.** In a planar system every cycle surrounds the equilibrium, so it
  crosses the ray {y = y*, x > x*} once per turn (upwards, since f increases with x).
  Following the flow once round from (s, y*) defines a return map P(s). Cycles are the
  roots of P(s) − s, found by scanning s and refining with `brentq`; a cycle is stable
  when P′(s) < 1. Unlike stepping a stable orbit along in α, this finds unstable cycles
  as well.
* **Criticality.** Just either side of a Hopf point, the smallest cycle round the
  equilibrium is the one born there. The point is supercritical if that cycle is stable
  and sits where the equilibrium is unstable, and subcritical if it is unstable and sits
  where the equilibrium is still stable.
* **Fold of cycles (LPC).** Past the subcritical Hopf point the stable and unstable
  cycles bound a region where P(s) − s > 0. α is stepped up while tracking the maximum
  of P(s) − s, and the fold is the α where that maximum reaches zero (bisection).
* **Two-parameter diagram.** Hopf points over a grid of γy (step 0.0001), with the
  criticality and fold of cycles along the upper Hopf branch (step 0.0002). The upper
  branch is subcritical up to at least γy = 0.03722; very close to the top of the Hopf
  curve (γy ≈ 0.0373) the small-cycle test cannot resolve the type, so the switch to
  supercritical (a generalised Hopf point) is not located precisely.
* **Hysteresis sweep.** α is stepped from 4 to 20 and back down in steps of 0.1 (0.01
  between 16.5 and 16.7, where the two cycles near the fold are very close). Each
  run starts from the end state of the previous one and is simulated in chunks of 1400
  (about 10 periods) until the amplitude of x changes by less than 1e-3 per chunk (at
  most 40 chunks). A state closer than 0.005 to the steady state is moved out to 0.005,
  a noise floor that lets an unstable steady state be left; it is smaller than the
  unstable cycle just above HB2, so it cannot cause an early switch.
* **Validation.** `check_against_course_tools.py` compares against the course package:
  `continue_equilibria` (pseudo-arclength) agrees with α(x*) to 1e-13, and
  `continue_periodic_orbit` (shooting, as in P2.6) agrees with the return-map cycles
  to within 0.001 % in period and 3e-4 in the max/min of x over 53 values of α.

## Figures

| Figure | Content | α values |
|---|---|---|
| `fig1_timeseries` | x(t), y(t) from (0.3, 2.0); at α = 15 also from just off the steady state | 4, 11, 15, 18 |
| `fig2_variation` | (a) one cycle of x for several α, peaks aligned; (b) period; (c) amplitude of the stable cycle | 7 to 16.5 |
| `fig3_phase_planes` | nullclines, flow, steady state, stable/unstable cycles, trajectories | 4, 11, 15, 18 |
| `fig4_bifurcation` | (a) x against α: steady state, cycles, HB1, HB2, LPC; (b) (α, γy) plane, cf. paper Fig. 2c | 2 to 20 |
| `fig5_hysteresis` | α swept up then down, each run starting where the last ended: (a) amplitude reached, over the computed branches; (b) max/min of x in the bistable window | 4 to 20, step 0.1 |

