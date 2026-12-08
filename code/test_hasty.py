"""Checks on the model code. Run: python code/test_hasty.py"""

import numpy as np
from semtm0009 import numerical_jacobian

from hasty import (PAPER, alpha_for_equilibrium, equilibria, hasty, jacobian,
                   params_with, transcription)


def test_rates_by_hand():
    # Empty promoter: f(0, 0) = 1, so dx/dt = 1 and dy/dt = 1 / tau_y.
    assert np.allclose(hasty(0, [0.0, 0.0], PAPER), [1.0, 0.2])
    # f(1, 1) = (1 + 1 + 22) / ((1 + 1 + 2)(1 + 1)) = 24 / 8 = 3.
    assert np.isclose(transcription(1.0, 1.0, 11.0, 2.0), 3.0)
    assert np.allclose(hasty(0, [1.0, 1.0], PAPER), [3 - 0.105, (3 - 0.036) / 5])


def test_jacobian_matches_finite_differences():
    for state in ([0.3, 1.2], [1.0, 2.9], [2.0, 0.5]):
        analytic = jacobian(state, PAPER)
        numeric = numerical_jacobian(hasty, state, PAPER)
        assert np.allclose(analytic, numeric, rtol=1e-5, atol=1e-8)


def test_equilibria():
    for alpha in (5.0, 11.0, 20.0):
        p = params_with(alpha=alpha)
        eqs = equilibria(p)
        assert len(eqs) == 1
        x, y = eqs[0]
        assert np.max(np.abs(hasty(0, eqs[0], p))) < 1e-10
        assert np.isclose(y, PAPER["gamma_x"] / PAPER["gamma_y"] * x)
        # Reading alpha off the equilibrium gives back the alpha we set.
        assert np.isclose(alpha_for_equilibrium(x, p), alpha)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)
