# Sections 5-7: Renkin hindrance, the well-mixed shell model and the
# dimensionless groups.

import numpy as np
import pytest


def shell(m, C_out, permeability):
    return m.shell_state(
        C_out, permeability, m.A_shell, m.V_inner, m.Vmax_shell, m.Km)


# Molecules as large as the pore or larger are excluded; a point molecule is not hindered.
@pytest.mark.parametrize("ratio, expected", [(1, 0), (2, 0), (0, 1)])
def test_renkin_limits(m, ratio, expected):
    assert np.isclose(m.renkin(ratio * m.r_pore, m.r_pore), expected)


# The limits above hold for any polynomial coefficients, so also check a mid-range
# value. Renkin (1954): H = (1-lam)^2 (1 - 2.104 lam + 2.09 lam^3 - 0.95 lam^5),
# which at lam = 0.5 is 0.0449 by hand.
def test_renkin_mid_range_value(m):
    assert np.isclose(m.renkin(0.5 * m.r_pore, m.r_pore), 0.0449, rtol=5e-3)


# Larger molecules are always hindered more.
def test_renkin_decreases_with_solute_size(m):
    H = m.renkin(np.linspace(0, 1, 101) * m.r_pore, m.r_pore)
    assert np.all(np.diff(H) <= 0)


# A closed shell gives no steady-state reaction.
def test_zero_permeability_gives_zero_effectiveness(m):
    assert np.isclose(shell(m, m.C_S0, 0)["eta"], 0)


# An infinitely permeable shell gives no transport resistance.
def test_infinite_permeability_gives_unit_effectiveness(m):
    assert np.isclose(shell(m, m.C_S0, np.inf)["eta"], 1)


# At steady state, substrate transported in equals substrate consumed.
def test_transport_equals_reaction(m):
    state = shell(m, m.C_S0, m.P_shell)
    assert np.isclose(
        state["reaction_total"], state["transport_total"], rtol=1e-8, atol=0)


# For C << Km the kinetics are first order and eta = 1/(1 + Da).
def test_first_order_shell_effectiveness(m):
    state = shell(m, m.Km * 1e-6, m.P_shell)
    Da = m.damkohler_number(m.Vmax_shell, m.Km, m.V_inner, m.P_shell, m.A_shell)
    assert np.isclose(
        state["eta"], m.first_order_shell_effectiveness(Da), rtol=1e-5, atol=0)


# Internal effectiveness: eta -> 1 as phi -> 0, and eta -> 3/phi for large phi.
def test_spherical_effectiveness_small_phi(m):
    assert np.isclose(m.spherical_effectiveness(0), 1)


def test_spherical_effectiveness_large_phi(m):
    assert np.isclose(m.spherical_effectiveness(1000), 3/1000, rtol=0.002, atol=0)


# The three groups are related by Da = phi^2 / (3 Bi).
def test_damkohler_thiele_biot_relation(m):
    groups = m.dimensionless(
        m.P_shell, m.R_inner, m.D_lumen, m.Vmax_shell,
        m.Km, m.V_inner, m.A_shell, m.A_inner)
    assert np.isclose(
        groups["Da"], groups["phi"]**2 / (3 * groups["Bi"]), rtol=1e-10, atol=0)


# Effectiveness rises with permeability and stays between 0 and 1.
def test_permeability_sweep_monotonic_and_bounded(m):
    _, _, eta_values, _ = m.permeability_sweep(m.C_S0)
    assert np.all(np.diff(eta_values) >= -1e-12)
    assert np.all((eta_values >= 0) & (eta_values <= 1 + 1e-12))


# Encapsulation cannot make the enzyme faster than the free enzyme.
def test_encapsulated_not_faster_than_free(free_solution, mixed_solution):
    assert np.all(mixed_solution.y[0] >= free_solution.y[0] - 1e-7)


def test_encapsulated_batch_mass_balance(m, mixed_solution):
    C_S, C_P = mixed_solution.y
    assert np.max(np.abs((C_S + C_P) - (m.C_S0 + m.C_P0))) < 1e-8


def test_encapsulated_batch_nonnegative(m, mixed_solution):
    assert np.min(mixed_solution.y) >= -m.atol
