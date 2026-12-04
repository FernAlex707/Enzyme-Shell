# Section 10: external liquid-film mass transfer.

import numpy as np
import pytest


# A sphere in stagnant fluid has Sh = 2, so kL = 2*D/d.
def test_stagnant_sphere(m):
    stagnant = m.mass_transfer(0.0, m.D_S)
    assert np.isclose(stagnant["Sh"], 2.0, rtol=0, atol=1e-14)
    assert np.isclose(stagnant["kL"], 2 * m.D_S / m.d_particle, rtol=1e-14, atol=0)


# The viscous and inertial slip-velocity expressions agree at the Kolmogorov scale.
def test_slip_velocity_continuous_at_kolmogorov_scale(m):
    eps = m.energy_dissipation(m.N_RPM)
    eta_K = m.kolmogorov_scale(eps)
    u_viscous = eta_K * np.sqrt(eps / m.nu)
    u_inertial = (eps * eta_K)**(1/3)
    assert np.isclose(u_viscous, u_inertial, rtol=1e-10, atol=0)


def test_sherwood_never_decreases_with_mixing(m):
    Sh_values = [m.mass_transfer(n, m.D_S)["Sh"] for n in [10, 100, 1000]]
    assert np.all(np.diff(Sh_values) >= 0)


# kL = inf (no film) must give the same boundary as leaving kL out.
def test_no_film_reproduces_section9_boundary(m):
    assert np.isclose(
        m.boundary_conductance(m.grid, m.D_lumen, m.P_shell, np.inf),
        m.boundary_conductance(m.grid, m.D_lumen, m.P_shell),
        rtol=1e-14, atol=0)


# Film and shell resistances add in series: 1/P_eff = 1/P_shell + 1/kL.
def test_series_resistances(m):
    kL = 1.0e-4
    P_eff = m.combined_permeability(m.P_shell, kL)
    assert np.isclose(1/P_eff, 1/m.P_shell + 1/kL, rtol=1e-12, atol=0)


@pytest.mark.parametrize("name", ["P_shell", "P_shell_S"])
def test_steady_radial_with_film_matches_well_mixed(m, baseline_kL, name):
    _, _, difference = m.compare_steady_models(m.C_S0, getattr(m, name), baseline_kL)
    assert difference < 1e-3


@pytest.mark.parametrize("name", ["P_shell", "P_shell_S"])
def test_batch_with_film(m, baseline_kL, name):
    permeability = getattr(m, name)
    no_film = m.solve_lumen_batch(permeability)
    with_film = m.solve_lumen_batch(permeability, kL=baseline_kL)

    assert np.max(with_film["conservation_error"]) < 1e-6
    # An extra resistance cannot raise the conversion.
    assert with_film["X"][-1] <= no_film["X"][-1] + 1e-9
