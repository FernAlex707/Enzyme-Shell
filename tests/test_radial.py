# Sections 8-9: radial finite-volume grid and the transient
# reaction-diffusion model, against analytical and well-mixed results.

import numpy as np
import pytest
from scipy.linalg import solve_banded


# Steady-state radial profile for first-order kinetics, solved directly as a
# tridiagonal linear system. Used only to check the grid against the analytical
# sinh solution.
def steady_first_order_profile(m, grid, D, k1, G_out, C_bulk):

    n = grid["n"]
    G = m.face_conductances(grid, D)
    G[-1] = G_out

    # Banded storage: row 0 = upper, 1 = main, 2 = lower diagonal.
    banded = np.zeros((3, n))
    banded[0, 1:] = G[1:n]
    banded[1] = -(G[:-1] + G[1:]) - k1 * grid["V_cell"]
    banded[2, :-1] = G[1:n]

    b = np.zeros(n)
    b[-1] = -G_out * C_bulk

    return solve_banded((1, 1), banded, b)


# ---- Section 8: the grid ----

def test_cell_volumes_sum_to_lumen_volume(m):
    assert np.isclose(m.grid["V_cell"].sum(), m.V_inner, rtol=1e-12, atol=0)


def test_outer_face_area_is_inner_shell_area(m):
    assert np.isclose(m.grid["A_face"][-1], m.A_inner, rtol=1e-12, atol=0)


def test_centre_face_has_zero_area(m):
    assert m.grid["A_face"][0] == 0.0


def test_cell_centres_increase(m):
    assert np.all(np.diff(m.grid["r_cell"]) > 0)


# A uniform concentration with no reaction must stay as it is.
def test_uniform_profile_without_reaction_is_steady(m):
    G_face = m.face_conductances(m.grid, m.D_lumen)
    G_out = m.boundary_conductance(m.grid, m.D_lumen, m.P_shell)

    dC_dt, F_out, _ = m.lumen_derivatives(
        np.full(m.grid["n"], m.C_S0), m.C_S0, m.grid, G_face, G_out, 0.0, m.Km)

    assert np.max(np.abs(dC_dt)) < 1e-12
    assert abs(F_out) < 1e-30


# First-order reaction in a sphere with a fixed surface concentration:
#   C(r) = C_s * R*sinh(phi*r/R) / (r*sinh(phi)),  eta = 3/phi^2*(phi/tanh(phi) - 1)
@pytest.fixture(scope="module")
def first_order_check(m):
    phi = 5.0
    k1 = m.D_lumen * (phi / m.R_inner)**2
    G_dirichlet = m.boundary_conductance(m.grid, m.D_lumen, np.inf)

    C_numerical = steady_first_order_profile(
        m, m.grid, m.D_lumen, k1, G_dirichlet, m.C_S0)

    r = m.grid["r_cell"]
    C_analytical = m.C_S0 * m.R_inner * np.sinh(phi * r / m.R_inner) / (
        r * np.sinh(phi))

    return phi, C_numerical, C_analytical


def test_first_order_profile_matches_analytical(first_order_check):
    _, C_numerical, C_analytical = first_order_check
    assert np.max(np.abs(C_numerical - C_analytical) / C_analytical) < 5e-3


def test_first_order_effectiveness_matches_analytical(m, first_order_check):
    phi, C_numerical, _ = first_order_check
    eta_numerical = np.sum(C_numerical * m.grid["V_cell"]) / (m.C_S0 * m.V_inner)
    assert np.isclose(
        eta_numerical, m.spherical_effectiveness(phi), rtol=5e-3, atol=0)


# ---- Section 9: the transient radial batch reactor ----

def test_radial_conservation(radial_result):
    assert np.max(radial_result["conservation_error"]) < 1e-6


def test_radial_concentrations_bounded(m, radial_result):
    C_cells = radial_result["C_cells"]
    assert np.min(C_cells) >= -1e-7
    assert np.all(C_cells <= m.C_S0 + 1e-7)
    assert np.all(radial_result["C_bulk"] <= m.C_S0 + 1e-9)


def test_radial_product_never_decreases(radial_result):
    assert np.all(np.diff(radial_result["C_P"]) >= -1e-9)


def test_radial_not_faster_than_free(m, radial_result, free_solution):
    X_free = m.conversion(m.C_S0, free_solution.y[0])
    X_radial = np.interp(m.t_eval, radial_result["time"], radial_result["X"])
    assert np.all(X_radial <= X_free + 1e-7)


# With negligible internal diffusion, the radial model must reduce to the
# well-mixed model of Section 6.
def test_radial_final_effectiveness_matches_well_mixed(m, radial_result):
    eta_mixed = m.shell_state(
        radial_result["C_bulk"][-1], m.P_shell,
        m.A_shell, m.V_inner, m.Vmax_shell, m.Km)["eta"]
    assert np.isclose(radial_result["eta"][-1], eta_mixed, rtol=1e-3, atol=0)


def test_radial_final_conversion_matches_well_mixed(m, radial_result, mixed_solution):
    X_mixed = m.conversion(m.C_S0, mixed_solution.y[0])
    assert np.isclose(radial_result["X"][-1], X_mixed[-1], rtol=5e-3, atol=0)


@pytest.mark.parametrize("name", ["P_shell", "P_shell_S"])
def test_steady_radial_matches_well_mixed(m, name):
    _, _, difference = m.compare_steady_models(m.C_S0, getattr(m, name))
    assert difference < 1e-3
