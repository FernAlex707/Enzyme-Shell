# Sections 3-4: free-enzyme Michaelis-Menten batch reactor against the
# integrated Michaelis-Menten equation.

import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw


# Integrated Michaelis-Menten equation, solved exactly with the Lambert W function:
#   C_S(t) = Km * W( (C_S0/Km) * exp((C_S0 - Vmax*t)/Km) )
# Accepts a single time or an array of times.
def analytical_mm(t, C_S0, Vmax, Km):

    t_array = np.asarray(t, dtype=float)

    if C_S0 / Km < 600:
        argument = (C_S0 / Km) * np.exp((C_S0 - Vmax * t_array) / Km)
        C_S = Km * np.real(lambertw(argument))

    else:
        # exp() would overflow for C_S0 >> Km, so fall back to root finding.
        C_S = np.vectorize(analytical_mm_brentq)(t_array, C_S0, Vmax, Km)

    return C_S if C_S.ndim else float(C_S)


# Root-finding version of the integrated Michaelis-Menten equation (fallback).
def analytical_mm_brentq(t, C_S0, Vmax, Km):

    if t == 0 or Vmax == 0:
        return C_S0

    def residual(z):
        return -C_S0 * np.expm1(z) - Km*z - Vmax*t

    z_lower = -(Vmax*t/Km) - 1
    z_upper = 0

    z = brentq(residual, z_lower, z_upper, xtol=1e-14)

    return C_S0 * np.exp(z)


def test_numerical_matches_integrated_mm(m, free_solution):
    C_S_analytical = analytical_mm(free_solution.t, m.C_S0, m.Vmax_free, m.Km)
    np.testing.assert_allclose(
        free_solution.y[0], C_S_analytical, rtol=1e-6, atol=1e-8)


# The two forms of the analytical solution must agree, so the fallback can be trusted.
def test_brentq_fallback_matches_lambert_w(m):
    times = np.array([0.0, 1.0, 100.0, 1000.0, m.t_batch])
    Vmax = 1e-3
    lambert = analytical_mm(times, m.C_S0, Vmax, m.Km)
    root = np.array([analytical_mm_brentq(t, m.C_S0, Vmax, m.Km) for t in times])
    np.testing.assert_allclose(root, lambert, rtol=1e-10)


def test_free_batch_mass_balance(m, free_solution):
    C_S, C_P = free_solution.y
    balance_error = np.abs((C_S + C_P) - (m.C_S0 + m.C_P0))
    assert np.max(balance_error) < 1e-8


def test_free_batch_nonnegative(m, free_solution):
    assert np.min(free_solution.y) >= -m.atol


# First-order (C << Km) and zero-order (C >> Km) limits of Michaelis-Menten kinetics.
def test_mm_first_order_limit(m):
    C_low = m.Km * 1e-6
    assert np.isclose(
        m.mm_rate(C_low, m.Vmax_free, m.Km),
        (m.Vmax_free / m.Km) * C_low,
        rtol=1e-5, atol=0)


def test_mm_zero_order_limit(m):
    C_high = m.Km * 1e6
    assert np.isclose(
        m.mm_rate(C_high, m.Vmax_free, m.Km), m.Vmax_free, rtol=1e-5, atol=0)
