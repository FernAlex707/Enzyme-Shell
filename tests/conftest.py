# Shared fixtures for the test suite.
#
# Importing enzyme_shells runs only its definitions and the derived parameters
# (Sections 1-2); the run_part*() functions are not called. The slower solves are
# session-scoped fixtures, so each one runs once however many tests use it.

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import enzyme_shells  # noqa: E402


@pytest.fixture(scope="session")
def m():
    return enzyme_shells


# Free-enzyme batch reactor at the baseline parameters (Section 3).
@pytest.fixture(scope="session")
def free_solution(m):
    return m.free_reference()


# Well-mixed encapsulated batch reactor at the test permeability (Section 6).
@pytest.fixture(scope="session")
def mixed_solution(m):
    return m.solve_encapsulated_batch(m.P_shell)


# Radial batch reactor at the test permeability, with extra early output times
# so the start of the transient is resolved (Section 9).
@pytest.fixture(scope="session")
def radial_result(m):
    profile_times = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 5.0, m.t_batch])
    times = np.unique(np.concatenate([m.t_eval, profile_times]))
    return m.solve_lumen_batch(m.P_shell, times=times)


# External mass transfer at the baseline mixing rate (Section 10).
@pytest.fixture(scope="session")
def baseline_kL(m):
    return m.mass_transfer(m.N_RPM, m.D_S)["kL"]
