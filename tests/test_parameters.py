# Sections 1-2: parameters and derived quantities.

import numpy as np
import pytest


# The free-enzyme and encapsulated cases must have the same total catalytic
# capacity, or the comparison between them is not fair.
def test_free_and_encapsulated_capacity_match(m):
    assert np.isclose(
        m.Vmax_shell * m.V_lumen_total,
        m.Vmax_free * m.V_reactor,
        rtol=1e-10, atol=0)


def test_porosity_rejects_negative_pore_radius(m):
    with pytest.raises(ValueError):
        m.porosity(-1e-9, m.N_pores, m.R_shell)


def test_porosity_rejects_pore_area_larger_than_shell(m):
    with pytest.raises(ValueError):
        m.porosity(m.R_shell, 10, m.R_shell)
