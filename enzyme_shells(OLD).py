# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
# ---

# %% [markdown]
# # Enzyme Shells: Model Code
#
# Paired with `enzyme_shells.py` by jupytext. Edit either file; the other one syncs on save.

# %%
# Overall reaction: Ethanol + NAD+ <--> Acetaldehyde + NADH + H+
# S = Substrate (ethanol)
# P = Product (acetaldehyde)
# NAD = Oxidized cofactor
# NADH = Reduced cofactor

import os
import re

import numpy as np
import matplotlib

# True when running inside Jupyter (or IPython), False when run as a script.
try:
    get_ipython()
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False

if not IN_NOTEBOOK:
    matplotlib.use("Agg")     # Save figures to files without opening windows
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

from functools import lru_cache

# Figures are saved as PNG files in a "figures" folder next to this script.
# A notebook has no __file__, but Jupyter starts in the notebook's own folder.
if IN_NOTEBOOK:
    FIGURE_DIR = os.path.join(os.getcwd(), "figures")
else:
    FIGURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
figure_count = 0


# Save every open figure, named by number and title, then close them
# (in a notebook, show them first).
def save_figures():

    global figure_count
    os.makedirs(FIGURE_DIR, exist_ok=True)

    for number in plt.get_fignums():

        fig = plt.figure(number)
        figure_count += 1

        title = fig.axes[0].get_title() if fig.axes else ""
        name = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").lower()

        fig.savefig(os.path.join(FIGURE_DIR, f"fig{figure_count:02d}_{name}.png"), dpi=200)

    if IN_NOTEBOOK:
        plt.show()            # Display inline; this also closes the figures
    else:
        plt.close("all")
    print(f"Figures saved to: {FIGURE_DIR}")


# %% [markdown]
# ## Section 1: Initial Conditions and Model Parameters

# %%
R_gas = 8.314             # Universal gas constant [J/(mol*K)]
N_A = 6.02214076e23       # Avogadro's constant [molecules/mol]
T = 298.15                # Operating temperature [K], assumed
T_ref = 298.15            # Reference temperature [K], provisional
P = 101325                # Operating pressure [Pa]
rho = 997.0               # Water density [kg/m^3]
mu = 8.90e-4              # Water dynamic viscosity [Pa*s]

# Pressure drop is not included in the baseline model because the system is a stirred batch reactor, not a packed bed.

V_reactor = 1.0e-3        # Bulk liquid volume [m^3], assumed
t_batch = 3600.0          # Batch duration [s], assumed
N_cycles = 10             # Number of operating cycles
N_shells = 1.0e15         # Total protein shells, assumed - determines total enzyme inventory catalytic capacity for reactor
N_RPM = 300               # Impeller speed [rpm], assumed - affects external mass-transfer resistance

# Part 1 assumes sufficient cofactor availability and neglects reversibility and product inhibition.
# These assumptions allow the reaction to be represented using single-substrate Michaelis-Menten kinetics.

# Reactor/Reaction Initial Conditions
C_S0 = 10.0               # Initial bulk substrate [mol/m^3]
C_P0 = 0.0                # Initial bulk product [mol/m^3]
C_NAD0 = 10.0             # Initial bulk NAD+ [mol/m^3]
C_NADH0 = 0.0             # Initial bulk NADH [mol/m^3]

C_S_in0 = 0.0             # Initial internal substrate
C_P_in0 = 0.0             # Initial internal product
C_NAD_in0 = 0.0           # Initial internal NAD+
C_NADH_in0 = 0.0          # Initial internal NADH

X_0 = 0.0                 # Initial substrate conversion [-]
activity_0 = 1.0          # Initial relative enzyme activity [-]

#Enzyme Shell Geometry
R_shell = 29.0e-9         # External shell radius [m]
L_shell = 4.0e-9          # Shell thickness [m], assumed
R_inner = R_shell - L_shell  # Internal lumen radius [m]

r_pore = 1.25e-9          # Individual pore radius [m]
N_pores = 60              # Number of pores, assumed
tau = 1.5                 # Shell tortuosity [-], assumed - accounts for the increased diffusion distance caused by non-straight transport pathways.

# Enzymatic properties
N_enzyme = 204            # Enzyme molecules per shell
kcat = 0.46               # Turnover frequency [1/s], provisional
Km = 4.7                  # Michaelis constant [mol/m^3], provisional
r_enzyme = 3.0e-9         # Enzyme hydrodynamic radius [m], assumed

# Each enzyme molecule is assumed to contribute one active catalytic site.

# Molecular diffusion properties
D_S = 1.0e-9              # Substrate diffusivity [m^2/s]
D_P = 1.0e-9              # Product diffusivity [m^2/s]
D_NAD = 4.0e-10           # NAD+ diffusivity [m^2/s]
D_NADH = 4.0e-10          # NADH diffusivity [m^2/s]

r_S = 0.23e-9             # Substrate hydrodynamic radius [m]
r_P = 0.23e-9             # Product hydrodynamic radius [m]
r_NAD = 0.70e-9           # NAD+ hydrodynamic radius [m]
r_NADH = 0.70e-9          # NADH hydrodynamic radius [m]

D_lumen = D_S             # Substrate diffusivity inside the lumen [m^2/s]

# Shell permeability
P_shell_min = 1.0e-9      # Minimum permeability [m/s]
P_shell_max = 1.0e-1      # Maximum permeability [m/s]
P_shell = 5.0e-9          # Independent test permeability [m/s]

# Temperature and enzyme deactivation
Ea = 40.0e3               # Reaction activation energy [J/mol], assumed
Ed = 100.0e3              # Deactivation activation energy [J/mol], assumed
kd = 0.0                  # Baseline deactivation constant [1/s]
kd_max = 9.0e-5           # Upper deactivation investigation bound [1/s]

# Enzyme leaching and pore blockage
k_leach = 0.0             # Fraction of enzyme lost per wash [-]
kb = 0.0                  # First-order blockage constant [1/s]
f_open_0 = 1.0            # Initial fraction of open pores [-]
f_enzyme_0 = 1.0          # Initial fraction of retained enzyme [-]
porosity_loss_max = 0.50  # Maximum porosity loss scenario [-]

# Numerical parameters
N_cells = 100             # Number of radial finite-volume cells
N_time = 1000             # Number of time evaluation points
N_sweep = 200             # Number of parameter sweep points

rtol = 1.0e-8             # Relative solver tolerance
atol = 1.0e-10            # Absolute solver tolerance

t_span = (0.0, t_batch)
t_eval = np.linspace(0.0, t_batch, N_time)

solver_method = "BDF"     # Implicit solver for differential equations

# Verify that the initial parameters are physically meaningful.
assert R_shell > L_shell > 0
assert r_pore > 0
assert N_pores >= 0
assert tau >= 1
assert Km > 0 and kcat > 0
assert N_enzyme > 0 and N_shells > 0
assert V_reactor > 0 and C_S0 > 0
assert D_S > 0
assert P_shell_max > P_shell_min > 0


# %% [markdown]
# ## Section 2: Derived Parameters

# %%
# The surface areas and volumes of the protein shell.

A_shell = 4 * np.pi * R_shell**2       # External surface area [m^2]
A_inner = 4 * np.pi * R_inner**2       # Internal surface area [m^2]

V_outer = (4/3) * np.pi * R_shell**3   # Total capsule volume [m^3]
V_inner = (4/3) * np.pi * R_inner**3   # Internal lumen volume [m^3]

V_shell_material = V_outer - V_inner  # Geometric shell-wall volume [m^3]

# The fraction of the external shell surface occupied by open pores.
def porosity(pore_radius, pore_number, shell_radius):

    if np.any(np.asarray(pore_radius) < 0):
        raise ValueError("Pore radius cannot be negative.")

    if pore_number < 0 or shell_radius <= 0:
        raise ValueError("Invalid pore geometry.")

    A_pore = np.pi * pore_radius**2
    A_pores_total = pore_number * A_pore
    A_surface = 4 * np.pi * shell_radius**2

    epsilon = A_pores_total / A_surface

    if np.any(epsilon > 1):
        raise ValueError("Pore area exceeds shell surface area.")

    return epsilon


A_pore = np.pi * r_pore**2             # Individual pore area [m^2]
A_pores_total = N_pores * A_pore       # Total open pore area [m^2]

epsilon = porosity(r_pore, N_pores, R_shell)

# The enzyme inventory and concentration inside one protein shell.
n_enzyme_shell = N_enzyme / N_A        # Enzyme per shell [mol]
C_E_shell = n_enzyme_shell / V_inner   # Internal enzyme concentration [mol/m^3]

Vmax_shell = kcat * C_E_shell          # Internal maximum reaction rate [mol/(m^3*s)]

n_enzyme_total = N_shells * n_enzyme_shell  # Total enzyme inventory [mol]
V_lumen_total = N_shells * V_inner          # Total lumen volume [m^3]
V_capsules_total = N_shells * V_outer       # Total capsule volume [m^3]
A_shell_total = N_shells * A_shell          # Total external area [m^2]

f_lumen = V_lumen_total / V_reactor         # Lumen-to-bulk volume ratio [-]

C_E_free = n_enzyme_total / V_reactor       # Free-enzyme concentration [mol/m^3]
Vmax_free = kcat * C_E_free                 # Free-enzyme maximum rate [mol/(m^3*s)]

# Both systems have the same total maximum catalytic capacity
# (tests/test_parameters.py checks this).


# %% [markdown]
# ## Section 3: Free-Enzyme Michaelis-Menten Model

# %%
# Michaelis-Menten equation: v = Vmax*C/(Km+C)
def mm_rate(C, Vmax, Km):

    if Vmax < 0 or Km <= 0:
        raise ValueError("Invalid kinetic parameters.")

    C = np.maximum(C, 0)  # Prevent negative rates from numerical errors

    rate = Vmax * C / (Km + C)

    return rate

# Establish the batch reactor mole balances using 1:1 reaction stoichiometry.
def free_batch(t, y, Vmax, Km):

    C_S = y[0]
    C_P = y[1]

    rate = mm_rate(C_S, Vmax, Km)

    dC_S_dt = -rate
    dC_P_dt = rate

    return [dC_S_dt, dC_P_dt]


# Solve the free-enzyme batch reactor using the initial substrate and product concentrations.
def solve_free_batch(C_S0, C_P0, Vmax, Km, times):

    initial = [C_S0, C_P0]

    solution = solve_ivp(
        free_batch,
        (times[0], times[-1]),
        initial,
        args=(Vmax, Km),
        method=solver_method,
        t_eval=times,
        rtol=rtol,
        atol=atol)

    if not solution.success:
        raise RuntimeError(solution.message)

    return solution


# Baseline free-enzyme solution, solved once and reused by every section.
# Uses the Section 1 baseline parameters; call solve_free_batch directly
# for any case where those parameters are changed.
@lru_cache(maxsize=None)
def free_reference():

    return solve_free_batch(C_S0, C_P0, Vmax_free, Km, t_eval)

# Conversion represents the fraction of initial substrate consumed.
def conversion(C_initial, C_current):

    X = (C_initial - C_current) / C_initial

    return X

# Product yield represents the amount of product formed relative to the initial substrate.
def product_yield(C_S_initial, C_P_initial, C_P_current):

    Y = (C_P_current - C_P_initial) / C_S_initial

    return Y


# %% [markdown]
# ## Section 4: Free-Enzyme Model Verification

# %% [markdown]
# The checks of the free-enzyme model against the integrated Michaelis-Menten
# equation, and every other verification check of the model, are unit tests in
# `tests/`. Run them with `pytest` from the project folder.


# %% [markdown]
# ## Section 5: Pore Geometry and Hindered Diffusion

# %%
# Renkin equation accounts for steric exclusion and hydrodynamic interactions within narrow pores.
def renkin(solute_radius, pore_radius):

    if np.any(np.asarray(solute_radius) < 0):
        raise ValueError("Solute radius cannot be negative.")

    if np.any(np.asarray(pore_radius) <= 0):
        raise ValueError("Pore radius must be positive.")

    lam = solute_radius / pore_radius
    lam = np.clip(lam, 0, 1)

    H = (1 - lam)**2 * (
        1 - 2.1044*lam + 2.089*lam**3 - 0.948*lam**5)

    return np.clip(H, 0, 1)

# Effective diffusivity accounts for porosity, molecular hindrance and tortuosity.
def effective_diffusivity(D, epsilon, H, tau):

    if D < 0 or tau < 1:
        raise ValueError("Invalid diffusion parameters.")

    if np.any((np.asarray(epsilon) < 0) | (np.asarray(epsilon) > 1)):
        raise ValueError("Invalid porosity.")

    if np.any((np.asarray(H) < 0) | (np.asarray(H) > 1)):
        raise ValueError("Invalid hindrance factor.")

    D_eff = D * epsilon * H / tau

    return D_eff

# Shell permeability relates the concentration difference across the shell to molecular flux.
def shell_permeability(
    D, solute_radius, pore_radius, pore_number,
    shell_radius, shell_thickness, tau):

    if shell_thickness <= 0:
        raise ValueError("Shell thickness must be positive.")

    epsilon_local = porosity(
        pore_radius, pore_number, shell_radius)

    H = renkin(solute_radius, pore_radius)

    D_eff = effective_diffusivity(D, epsilon_local, H, tau)

    permeability = D_eff / shell_thickness

    return permeability

# The hindrance factor for each molecular species.
H_S = renkin(r_S, r_pore)
H_P = renkin(r_P, r_pore)
H_NAD = renkin(r_NAD, r_pore)
H_NADH = renkin(r_NADH, r_pore)

# Species-specific effective diffusivities [m^2/s].
D_eff_S = effective_diffusivity(D_S, epsilon, H_S, tau)
D_eff_P = effective_diffusivity(D_P, epsilon, H_P, tau)
D_eff_NAD = effective_diffusivity(D_NAD, epsilon, H_NAD, tau)
D_eff_NADH = effective_diffusivity(D_NADH, epsilon, H_NADH, tau)

# Species-specific shell permeabilities [m/s].
P_shell_S = D_eff_S / L_shell
P_shell_P = D_eff_P / L_shell
P_shell_NAD = D_eff_NAD / L_shell
P_shell_NADH = D_eff_NADH / L_shell


# %% [markdown]
# ## Section 6: Well-Mixed Shell Interior Model

# %%
# Steady-state mole balance: P_shell*A_shell*(C_out-C_in) = V_inner*Vmax*C_in/(Km+C_in)
def shell_balance(C_in, C_out, permeability, area, volume, Vmax, Km):

    transport = permeability * area * (C_out - C_in)
    reaction = volume * mm_rate(C_in, Vmax, Km)

    return transport - reaction

# The nonlinear mole balance for the internal substrate concentration.
def internal_concentration(
    C_out, permeability, area, volume, Vmax, Km):

    if C_out < 0 or permeability < 0:
        raise ValueError("Invalid concentration or permeability.")

    if area <= 0 or volume <= 0 or Km <= 0 or Vmax < 0:
        raise ValueError("Invalid geometry or kinetic parameters.")

    if permeability == 0 and Vmax == 0:
        raise ValueError("Internal concentration is undetermined.")

    if C_out == 0 or permeability == 0:
        return 0.0

    if Vmax == 0 or np.isinf(permeability):
        return C_out

    Da = Vmax * volume / (Km * permeability * area)
    s_out = C_out / Km

    # The balance 1 - x - Da*x/(1 + s_out*x) = 0 rearranges to the quadratic
    #   s_out*x^2 + (1 + Da - s_out)*x - 1 = 0,
    # whose positive root (0 < x <= 1) is written in a form that avoids cancellation.
    b = 1 + Da - s_out
    x = 2 / (b + np.sqrt(b*b + 4*s_out))

    C_in = x * C_out

    return C_in


# The effectiveness factor compares the actual reaction rate to the unrestricted reaction rate.
def effectiveness_factor(C_in, C_out, Vmax, Km):

    actual_rate = mm_rate(C_in, Vmax, Km)
    unrestricted_rate = mm_rate(C_out, Vmax, Km)

    if unrestricted_rate == 0:
        return np.nan

    eta = actual_rate / unrestricted_rate

    return eta


# The internal concentration, reaction rate, transport rate and effectiveness factor.
def shell_state(C_out, permeability, area, volume, Vmax, Km):

    C_in = internal_concentration(
        C_out, permeability, area, volume, Vmax, Km)

    actual_rate = mm_rate(C_in, Vmax, Km)
    unrestricted_rate = mm_rate(C_out, Vmax, Km)

    eta = effectiveness_factor(C_in, C_out, Vmax, Km)

    reaction_total = actual_rate * volume

    if np.isinf(permeability):
        transport_total = reaction_total
    else:
        transport_total = permeability * area * (C_out - C_in)

    return {
        "C_in": C_in,
        "C_out": C_out,
        "actual_rate": actual_rate,
        "unrestricted_rate": unrestricted_rate,
        "eta": eta,
        "reaction_total": reaction_total,
        "transport_total": transport_total}


# Coupling the well-mixed shell model
def encapsulated_batch(
    t, y, permeability, area, volume,
    Vmax, Km, shell_number, reactor_volume):

    C_bulk = max(y[0], 0)

    state = shell_state(
        C_bulk, permeability, area, volume, Vmax, Km)

    rate_per_shell = state["reaction_total"]

    rate_bulk = shell_number * rate_per_shell / reactor_volume

    dC_S_dt = -rate_bulk
    dC_P_dt = rate_bulk

    return [dC_S_dt, dC_P_dt]

# The quasi-steady encapsulated batch reactor.
def solve_encapsulated_batch(permeability):

    initial = [C_S0, C_P0]

    solution = solve_ivp(
        encapsulated_batch,
        t_span,
        initial,
        args=(
            permeability, A_shell, V_inner,
            Vmax_shell, Km, N_shells, V_reactor),
        method=solver_method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol)

    if not solution.success:
        raise RuntimeError(solution.message)

    return solution


# %% [markdown]
# ## Section 7: Dimensionless Analysis

# %%
# The Thiele modulus compares the reaction rate to the internal diffusion rate.
def thiele_modulus(radius, Vmax, Km, diffusivity):

    phi = radius * np.sqrt(Vmax / (Km * diffusivity))

    return phi


# The shell Damkohler number compares the reaction capacity to the shell transport capacity.
# Da << 1 indicates reaction-controlled behavior.
# Da >> 1 indicates potentially significant shell transport resistance.

def damkohler_number(Vmax, Km, volume, permeability, area):

    if permeability == 0:
        return np.inf

    Da = Vmax * volume / (Km * permeability * area)

    return Da


# The shell Biot number compares transport through the shell to diffusion inside the lumen.
def biot_number(
    permeability, radius, diffusivity, area_outer, area_inner
):

    P_inner = permeability * area_outer / area_inner

    Bi = P_inner * radius / diffusivity

    return Bi


# Analytical internal effectiveness factor for a sphere with first-order kinetics.
def spherical_effectiveness(phi):

    if phi < 0:
        raise ValueError("Thiele modulus cannot be negative.")

    if phi < 1e-3:

        # Series approximation prevents numerical cancellation at small phi.

        eta = 1 - phi**2/15 + 2*phi**4/315

    else:

        eta = (3/phi**2) * (phi/np.tanh(phi) - 1)

    return eta


# Analytical shell effectiveness factor in the first-order kinetic limit.
def first_order_shell_effectiveness(Da):

    return 1 / (1 + Da)


# Calculate all dimensionless parameters using a common set of inputs.
def dimensionless(
    permeability, radius, diffusivity, Vmax,
    Km, volume, area_outer, area_inner):

    phi = thiele_modulus(radius, Vmax, Km, diffusivity)

    Da = damkohler_number(
        Vmax, Km, volume, permeability, area_outer)

    Bi = biot_number(
        permeability, radius, diffusivity, area_outer, area_inner)

    eta_internal = spherical_effectiveness(phi)

    return {
        "phi": phi,
        "Da": Da,
        "Bi": Bi,
        "eta_internal": eta_internal}

P_critical = Vmax_shell * V_inner / (Km * A_shell)


# Sweep shell permeability across the full uncertain range.
def permeability_sweep(C_out):

    P_values = np.logspace(
        np.log10(P_shell_min),
        np.log10(P_shell_max),
        N_sweep)

    C_in_values = np.zeros(N_sweep)
    eta_values = np.zeros(N_sweep)
    Da_values = np.zeros(N_sweep)

    for i, permeability in enumerate(P_values):

        state = shell_state(
            C_out, permeability, A_shell, V_inner, Vmax_shell, Km)

        C_in_values[i] = state["C_in"]
        eta_values[i] = state["eta"]

        Da_values[i] = damkohler_number(
            Vmax_shell, Km, V_inner, permeability, A_shell)

    return P_values, C_in_values, eta_values, Da_values


def run_part1():

    # Solve the free-enzyme reference reactor.
    free_solution = free_reference()

    time = free_solution.t

    C_S_free = free_solution.y[0]
    C_P_free = free_solution.y[1]

    X_free = conversion(C_S0, C_S_free)
    Y_free = product_yield(C_S0, C_P0, C_P_free)

    # Evaluate the shell using independent and geometry-derived permeabilities.
    state_test = shell_state(
        C_S0, P_shell, A_shell, V_inner, Vmax_shell, Km
    )

    state_geometry = shell_state(
        C_S0, P_shell_S, A_shell, V_inner, Vmax_shell, Km
    )

    # Solve the encapsulated batch reactor.
    encapsulated_solution = solve_encapsulated_batch(P_shell)

    C_S_encapsulated = encapsulated_solution.y[0]
    C_P_encapsulated = encapsulated_solution.y[1]

    X_encapsulated = conversion(C_S0, C_S_encapsulated)

    Y_encapsulated = product_yield(
        C_S0, C_P0, C_P_encapsulated
    )

    # Calculate dimensionless parameters.
    groups = dimensionless(
        P_shell, R_inner, D_lumen, Vmax_shell,
        Km, V_inner, A_shell, A_inner
    )

    phi = groups["phi"]
    Da = groups["Da"]
    Bi = groups["Bi"]
    eta_internal = groups["eta_internal"]

    # Sweep the shell permeability.
    P_values, C_in_values, eta_values, Da_values = permeability_sweep(C_S0)

    # Print shell geometry and enzyme properties.
    print("\nSHELL GEOMETRY")
    print(f"Outer radius: {R_shell*1e9:.3f} nm")
    print(f"Inner radius: {R_inner*1e9:.3f} nm")
    print(f"Pore radius: {r_pore*1e9:.3f} nm")
    print(f"Number of pores: {N_pores}")
    print(f"Shell porosity: {epsilon*100:.4f}%")
    print(f"Internal volume: {V_inner:.6e} m^3")

    print("\nENZYME PROPERTIES")
    print(f"Enzymes per shell: {N_enzyme}")
    print(f"Internal enzyme concentration: {C_E_shell:.6e} mM")
    print(f"Total enzyme inventory: {n_enzyme_total:.6e} mol")
    print(f"Internal Vmax: {Vmax_shell:.6e} mol/(m^3*s)")
    print(f"Free-enzyme Vmax: {Vmax_free:.6e} mol/(m^3*s)")

    print("\nSHELL DIFFUSION")
    print(f"Substrate hindrance: {H_S:.6f}")
    print(f"Product hindrance: {H_P:.6f}")
    print(f"NAD+ hindrance: {H_NAD:.6f}")
    print(f"NADH hindrance: {H_NADH:.6f}")
    print(f"Substrate permeability: {P_shell_S:.6e} m/s")
    print(f"Product permeability: {P_shell_P:.6e} m/s")
    print(f"NAD+ permeability: {P_shell_NAD:.6e} m/s")
    print(f"NADH permeability: {P_shell_NADH:.6e} m/s")

    print("\nSTEADY-STATE SHELL MODEL")
    print(f"Bulk substrate concentration: {C_S0:.6f} mM")
    print(f"Internal substrate concentration: {state_test['C_in']:.6f} mM")
    print(f"Test permeability: {P_shell:.6e} m/s")
    print(f"Test effectiveness: {state_test['eta']:.6f}")
    print(f"Geometry-derived effectiveness: {state_geometry['eta']:.6f}")

    print("\nDIMENSIONLESS ANALYSIS")
    print(f"Thiele modulus: {phi:.6e}")
    print(f"Damkohler number: {Da:.6e}")
    print(f"Biot number: {Bi:.6e}")
    print(f"Internal effectiveness: {eta_internal:.9f}")
    print(f"Critical permeability: {P_critical:.6e} m/s")

    print("\nBATCH REACTOR PERFORMANCE")
    print(f"Free-enzyme conversion: {X_free[-1]*100:.4f}%")
    print(f"Free-enzyme yield: {Y_free[-1]*100:.4f}%")
    print(f"Encapsulated conversion: {X_encapsulated[-1]*100:.4f}%")
    print(f"Encapsulated yield: {Y_encapsulated[-1]*100:.4f}%")

    # Figure 1: Free-enzyme substrate and product concentrations versus time.
    plt.figure(figsize=(8, 5))
    plt.plot(time/60, C_S_free, label="Substrate")
    plt.plot(time/60, C_P_free, label="Product")
    plt.xlabel("Time (min)")
    plt.ylabel("Concentration (mM)")
    plt.title("Free-Enzyme Batch Reactor")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 2: Renkin hindrance factor versus pore radius.
    pore_values = np.linspace(0.1e-9, 5e-9, N_sweep)
    plt.figure(figsize=(8, 5))
    plt.plot(pore_values*1e9, renkin(r_S, pore_values), label="Substrate")
    plt.plot(pore_values*1e9, renkin(r_P, pore_values), "--", label="Product")
    plt.plot(pore_values*1e9, renkin(r_NAD, pore_values), label="NAD+")
    plt.plot(pore_values*1e9, renkin(r_NADH, pore_values), "--", label="NADH")
    plt.xlabel("Pore Radius (nm)")
    plt.ylabel("Renkin Hindrance Factor")
    plt.title("Molecular Hindrance Through Protein-Shell Pores")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 3: Shell permeability versus pore radius for different pore numbers.
    plt.figure(figsize=(8, 5))
    for pore_number in [20, 60, 100]:

        epsilon_sweep = pore_number * np.pi * pore_values**2 / A_shell
        valid_radii = pore_values[epsilon_sweep <= 1]

        P_geometry = shell_permeability(
            D_S, r_S, valid_radii, pore_number,
            R_shell, L_shell, tau)

        plt.plot(
            valid_radii*1e9, P_geometry,
            label=f"{pore_number} pores")

    plt.xlabel("Pore Radius (nm)")
    plt.ylabel("Shell Permeability (m/s)")
    plt.title("Effect of Pore Geometry on Shell Permeability")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 4: Effectiveness factor versus shell permeability.
    plt.figure(figsize=(8, 5))
    plt.semilogx(P_values, eta_values, label="Michaelis-Menten")
    plt.axvline(P_critical, linestyle="--", label="Da = 1")
    plt.axvline(P_shell, linestyle=":", label="Test permeability")
    plt.xlabel("Shell Permeability (m/s)")
    plt.ylabel("Effectiveness Factor")
    plt.title("Effectiveness Factor vs. Shell Permeability")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 5: Effectiveness factor versus Damkohler number.
    order = np.argsort(Da_values)

    plt.figure(figsize=(8, 5))
    plt.semilogx(
        Da_values[order], eta_values[order],
        label="Michaelis-Menten")
    plt.semilogx(
        Da_values[order],
        first_order_shell_effectiveness(Da_values[order]),
        "--", label="First-order limit")
    
    plt.axvline(1, linestyle=":", label="Da = 1")
    plt.xlabel("Shell Damkohler Number")
    plt.ylabel("Effectiveness Factor")
    plt.title("Effectiveness Factor vs. Damkohler Number")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 6: Internal substrate concentration versus shell permeability.
    plt.figure(figsize=(8, 5))
    plt.semilogx(P_values, C_in_values, label="Internal substrate")
    plt.axhline(C_S0, linestyle="--", label="Bulk substrate")
    plt.xlabel("Shell Permeability (m/s)")
    plt.ylabel("Substrate Concentration (mM)")
    plt.title("Internal Substrate Concentration")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 7: Internal effectiveness factor versus Thiele modulus.
    phi_values = np.logspace(-5, 3, N_sweep)

    eta_phi = np.array([
        spherical_effectiveness(value)
        for value in phi_values])

    plt.figure(figsize=(8, 5))
    plt.semilogx(phi_values, eta_phi, label="First-order spherical solution")
    plt.axvline(phi, linestyle="--", label="Baseline Thiele modulus")
    plt.xlabel("Thiele Modulus")
    plt.ylabel("Internal Effectiveness Factor")
    plt.title("Internal Diffusion Effectiveness")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 8: Free-enzyme versus encapsulated enzyme conversion.
    plt.figure(figsize=(8, 5))
    plt.plot(time/60, X_free*100, label="Free enzyme")
    plt.plot(time/60, X_encapsulated*100, "--", label="Encapsulated enzyme")
    plt.xlabel("Time (min)")
    plt.ylabel("Substrate Conversion (%)")
    plt.title("Free vs. Encapsulated Enzyme Performance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    save_figures()

    return {
        "free_solution": free_solution,
        "encapsulated_solution": encapsulated_solution,
        "shell_state": state_test,
        "geometry_state": state_geometry,
        "dimensionless": groups,
        "permeability_values": P_values,
        "effectiveness_values": eta_values,
        "damkohler_values": Da_values}


# %% [markdown]
# # Part 2

# %%


# %% [markdown]
# ## Section 8: Radial Finite-Volume Discretization

# %%
# Governing equation inside the lumen (spherical symmetry):
#   dC/dt = (1/r^2) d/dr( D r^2 dC/dr ) - Vmax*C/(Km + C)
# Flux sign convention: positive flux points in the +r direction (towards the bulk).

from scipy.linalg import solve_banded

# Divide the spherical lumen into N_cells radial control volumes.
def build_radial_grid(radius=R_inner, n_cells=N_cells):

    if radius <= 0 or n_cells < 2:
        raise ValueError("Invalid radial grid.")

    r_face = np.linspace(0.0, radius, n_cells + 1)          # Cell boundaries [m]
    r_cell = 0.5 * (r_face[:-1] + r_face[1:])               # Cell centres [m]

    A_face = 4 * np.pi * r_face**2                          # Face areas [m^2]
    V_cell = (4/3) * np.pi * (r_face[1:]**3 - r_face[:-1]**3)  # Cell volumes [m^3]

    return {
        "n": n_cells,
        "radius": radius,
        "r_face": r_face,
        "r_cell": r_cell,
        "A_face": A_face,
        "V_cell": V_cell}


# Diffusive conductance D*A/dr between neighbouring cell centres [m^3/s].
# G[0] = 0 enforces the symmetry condition dC/dr = 0 at r = 0 (A_face[0] = 0).
# G[-1] is the boundary conductance and is set separately.
def face_conductances(grid, D):

    G = np.zeros(grid["n"] + 1)
    G[1:-1] = D * grid["A_face"][1:-1] / np.diff(grid["r_cell"])

    return G


# Resistance = 1/conductance, with 1/0 = inf and 1/inf = 0.
def resistance(conductance):

    if conductance == 0:
        return np.inf

    return 1.0 / conductance


# Series combination of film and shell resistances on the same reference area.
# The reference area is the external shell area A_shell.
def combined_permeability(permeability, kL=np.inf, area_ref=A_shell):

    R_total = resistance(permeability * area_ref) + resistance(kL * area_ref)

    if R_total == 0:
        return np.inf

    return 1.0 / (R_total * area_ref)


# Conductance between the outermost cell centre and the bulk liquid [m^3/s].
# Three resistances in series:
#   1. external liquid film   (kL, Section 10; kL = inf removes it)
#   2. permeable protein shell (permeability)
#   3. diffusion from the outermost cell centre to the internal shell surface
def boundary_conductance(grid, D, permeability, kL=np.inf, area_ref=A_shell):

    R_film = resistance(kL * area_ref)
    R_wall = resistance(permeability * area_ref)

    # Exact spherical conduction resistance between r_cell[-1] and R_inner.
    R_half = (1.0 / (4 * np.pi * D)) * (
        1.0 / grid["r_cell"][-1] - 1.0 / grid["radius"])

    return 1.0 / (R_film + R_wall + R_half)


# Right-hand side of the cell balances at fixed bulk concentration.
# Returns dC/dt for every cell, the outward flux through the outer boundary [mol/s]
# and the Michaelis-Menten rate in each cell (so callers need not recompute it).
def lumen_derivatives(C, C_bulk, grid, G_face, G_out, Vmax, Km):

    flux = np.zeros(grid["n"] + 1)                        # Face fluxes [mol/s]

    flux[1:-1] = G_face[1:-1] * (C[:-1] - C[1:])          # Interior faces
    flux[0] = 0.0                                         # Symmetry at r = 0
    flux[-1] = G_out * (C[-1] - C_bulk)                   # Permeable shell boundary

    rate = mm_rate(C, Vmax, Km)                           # Michaelis-Menten rate in each cell

    dC_dt = (flux[:-1] - flux[1:]) / grid["V_cell"] - rate

    return dC_dt, flux[-1], rate


# Initial radial concentration profile.
def initial_profile(grid, C_init=C_S_in0):

    return np.full(grid["n"], C_init)


grid = build_radial_grid()


# %% [markdown]
# ## Section 9: Transient Reaction-Diffusion Model

# %%
# State vector: y = [C_1 ... C_N (lumen cells), C_S_bulk, C_P_bulk]
# Product formed in the lumen is released to the bulk immediately (as in Part 1).
# Substrate balance: bulk + lumen. Product balance: bulk only.

def batch_lumen_rhs(
    t, y, grid, G_face, G_out, Vmax, Km, shell_number, reactor_volume):

    n = grid["n"]
    C = y[:n]
    C_bulk = y[n]

    dC_dt, F_out, rate = lumen_derivatives(
        C, C_bulk, grid, G_face, G_out, Vmax, Km)

    reaction_per_shell = rate @ grid["V_cell"]  # [mol/s]

    dC_bulk_dt = shell_number * F_out / reactor_volume
    dC_P_dt = shell_number * reaction_per_shell / reactor_volume

    return np.concatenate([dC_dt, [dC_bulk_dt, dC_P_dt]])


# Sparsity pattern of the Jacobian of batch_lumen_rhs.
# Each lumen cell depends only on its neighbours (tridiagonal block); the outer cell
# also depends on the bulk substrate; the bulk substrate depends on the outer cell
# and itself; the bulk product depends on every lumen cell (total reaction).
# Telling the BDF solver this lets it estimate the Jacobian in far fewer RHS calls.
def lumen_jac_sparsity(n):

    S = np.zeros((n + 2, n + 2), dtype=bool)

    i = np.arange(n)
    S[i, i] = True
    S[i[1:], i[:-1]] = True
    S[i[:-1], i[1:]] = True

    S[n - 1, n] = True       # outer cell <- bulk substrate
    S[n, n - 1] = True       # bulk substrate <- outer cell
    S[n, n] = True
    S[n + 1, :n] = True      # bulk product <- all cells

    return csr_matrix(S)


# Solve the coupled lumen + bulk batch reactor.
def solve_lumen_batch(
    permeability, kL=np.inf, times=None, grid=grid, D=D_lumen,
    Vmax=Vmax_shell, Km=Km, C_S_bulk0=C_S0, C_P_bulk0=C_P0,
    C_in_init=C_S_in0):

    if times is None:
        times = t_eval

    n = grid["n"]
    V_cell = grid["V_cell"]
    V_lumen = V_cell.sum()

    G_face = face_conductances(grid, D)
    G_out = boundary_conductance(grid, D, permeability, kL)

    y0 = np.concatenate([
        initial_profile(grid, C_in_init), [C_S_bulk0, C_P_bulk0]])

    solution = solve_ivp(
        batch_lumen_rhs,
        (times[0], times[-1]),
        y0,
        args=(grid, G_face, G_out, Vmax, Km, N_shells, V_reactor),
        method=solver_method,
        jac_sparsity=lumen_jac_sparsity(n),
        t_eval=times,
        rtol=rtol,
        atol=atol)

    if not solution.success:
        raise RuntimeError(solution.message)

    C_cells = solution.y[:n]
    C_bulk = solution.y[n]
    C_P = solution.y[n + 1]

    # Volume-integrated reaction rate per shell [mol/s].
    rate_shell = V_cell @ mm_rate(C_cells, Vmax, Km)

    # Transient effectiveness factor: actual rate / rate at bulk concentration.
    unrestricted = V_lumen * mm_rate(C_bulk, Vmax, Km)
    eta = np.divide(
        rate_shell, unrestricted,
        out=np.full_like(rate_shell, np.nan), where=unrestricted > 0)

    # Substrate held inside the lumens [mol/m^3 of reactor].
    lumen_substrate = N_shells * (V_cell @ C_cells) / V_reactor

    # Conversion = fraction of substrate consumed by reaction (bulk + lumen substrate remaining).
    X = conversion(C_S_bulk0, C_bulk + lumen_substrate)
    Y = product_yield(C_S_bulk0, C_P_bulk0, C_P)

    # Conservation across bulk liquid and internal lumens: S_bulk + S_lumen + P.
    total = C_bulk + lumen_substrate + C_P
    conservation_error = np.abs(total - total[0]) / total[0]

    return {
        "time": solution.t,
        "C_cells": C_cells,
        "C_bulk": C_bulk,
        "C_P": C_P,
        "rate_shell": rate_shell,
        "eta": eta,
        "X": X,
        "Y": Y,
        "conservation_error": conservation_error,
        "grid": grid,
        "solution": solution}


# Steady-state radial profile at a fixed bulk concentration.
# Newton iteration on the cell flux balances (tridiagonal Jacobian).
def steady_lumen_profile(
    C_bulk, permeability, kL=np.inf, grid=grid, D=D_lumen,
    Vmax=Vmax_shell, Km=Km):

    n = grid["n"]
    V_cell = grid["V_cell"]
    V_lumen = V_cell.sum()

    G = face_conductances(grid, D)
    G_out = boundary_conductance(grid, D, permeability, kL)
    G[-1] = G_out

    # Initial guess: well-mixed interior from Section 6 with combined permeability.
    P_eff = combined_permeability(permeability, kL)

    C = np.full(n, internal_concentration(
        C_bulk, P_eff, A_shell, V_lumen, Vmax, Km))

    converged = False

    for _ in range(50):

        flux = np.zeros(n + 1)
        flux[1:-1] = G[1:-1] * (C[:-1] - C[1:])
        flux[-1] = G_out * (C[-1] - C_bulk)

        F = flux[:-1] - flux[1:] - V_cell * mm_rate(C, Vmax, Km)   # [mol/s]

        drate_dC = Vmax * Km / (Km + np.maximum(C, 0.0))**2

        banded = np.zeros((3, n))
        banded[1] = -(G[:-1] + G[1:]) - V_cell * drate_dC
        banded[0, 1:] = G[1:n]
        banded[2, :-1] = G[1:n]

        dC = solve_banded((1, 1), banded, -F)
        C = np.maximum(C + dC, 0.0)

        if np.max(np.abs(dC)) < 1e-10 * max(C_bulk, 1e-12):
            converged = True
            break

    if not converged:
        raise RuntimeError("Steady-state lumen solution did not converge.")

    rate_shell = V_cell @ mm_rate(C, Vmax, Km)
    eta = rate_shell / (V_lumen * mm_rate(C_bulk, Vmax, Km))

    return C, eta


# Compare the steady radial model with the well-mixed shell model (Section 6).
def compare_steady_models(C_bulk, permeability, kL=np.inf):

    _, eta_radial = steady_lumen_profile(C_bulk, permeability, kL)

    P_eff = combined_permeability(permeability, kL)
    eta_mixed = shell_state(
        C_bulk, P_eff, A_shell, V_inner, Vmax_shell, Km)["eta"]

    return eta_radial, eta_mixed, abs(eta_radial - eta_mixed) / eta_mixed


def run_section9():

    profile_times = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 5.0, t_batch])
    times = np.unique(np.concatenate([t_eval, profile_times]))

    result = solve_lumen_batch(P_shell, times=times)

    time = result["time"]
    C_cells = result["C_cells"]
    C_bulk = result["C_bulk"]
    r_cell = result["grid"]["r_cell"]

    # Reference solutions: free enzyme and well-mixed shell (Sections 3 and 6).
    free_solution = free_reference()
    X_free = conversion(C_S0, free_solution.y[0])

    mixed_solution = solve_encapsulated_batch(P_shell)
    X_mixed = conversion(C_S0, mixed_solution.y[0])

    eta_final = result["eta"][-1]
    eta_mixed_final = shell_state(
        C_bulk[-1], P_shell, A_shell, V_inner, Vmax_shell, Km)["eta"]

    print("\nTRANSIENT RADIAL MODEL")
    print(f"Test permeability: {P_shell:.6e} m/s")
    print(f"Final conversion (radial): {result['X'][-1]*100:.4f}%")
    print(f"Final conversion (well-mixed, Section 6): {X_mixed[-1]*100:.4f}%")
    print(f"Final conversion (free enzyme): {X_free[-1]*100:.4f}%")
    print(f"Final yield (radial): {result['Y'][-1]*100:.4f}%")
    print(f"Final effectiveness (radial): {eta_final:.6f}")

    # Figure 9: Radial concentration profiles at different times.
    plt.figure(figsize=(8, 5))
    for t_p in profile_times:
        k = np.searchsorted(time, t_p)
        plt.plot(r_cell*1e9, C_cells[:, k], label=f"t = {time[k]:g} s")
    plt.xlabel("Radius (nm)")
    plt.ylabel("Internal Substrate Concentration (mM)")
    plt.title("Radial Substrate Profiles Inside the Lumen")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 10: Conversion versus time for the three models.
    plt.figure(figsize=(8, 5))
    plt.plot(t_eval/60, X_free*100, label="Free enzyme")
    plt.plot(t_eval/60, X_mixed*100, "--", label="Well-mixed shell (Section 6)")
    plt.plot(time/60, result["X"]*100, ":", label="Radial finite volume")
    plt.xlabel("Time (min)")
    plt.ylabel("Substrate Conversion (%)")
    plt.title("Conversion: Free, Well-Mixed and Radial Models")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 11: Transient effectiveness factor.
    plt.figure(figsize=(8, 5))
    plt.semilogx(time[1:], result["eta"][1:], label="Radial (transient)")
    plt.axhline(eta_mixed_final, linestyle="--", label="Well-mixed steady (Section 6)")
    plt.xlabel("Time (s)")
    plt.ylabel("Effectiveness Factor")
    plt.title("Transient Effectiveness Factor")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    save_figures()

    return result


# %% [markdown]
# ## Section 10: External Mass Transfer

# %%
# Stirred-tank geometry (assumed standard configuration: liquid height = tank diameter,
# impeller diameter = tank diameter / 3, turbulent flat-blade turbine).

T_tank = (4 * V_reactor / np.pi)**(1/3)   # Tank diameter [m]
D_impeller = T_tank / 3                   # Impeller diameter [m]
Np_impeller = 5.0                         # Impeller power number [-], assumed
nu = mu / rho                             # Kinematic viscosity [m^2/s]

N_rpm_min = 50.0                          # Lower mixing-rate bound [rpm]
N_rpm_max = 1500.0                        # Upper mixing-rate bound [rpm]
N_rpm_sweep = 30                          # Number of mixing-rate points

# Characteristic particle diameter [m].
d_particle = 2 * R_shell


# Mean energy dissipation rate per unit mass [W/kg]: eps = Np*N^3*D^5/V.
def energy_dissipation(N_rpm):

    N_rps = N_rpm / 60.0

    return Np_impeller * N_rps**3 * D_impeller**5 / V_reactor


# Kolmogorov microscale of the turbulence [m].
def kolmogorov_scale(eps):

    return (nu**3 / eps)**0.25


# Particle-fluid relative velocity from the mixing rate [m/s].
# A neutrally buoyant particle moves with the eddies at its own length scale:
#   d <= Kolmogorov scale (viscous range): u = d*sqrt(eps/nu)
#   d >  Kolmogorov scale (inertial range): u = (eps*d)^(1/3)
# The two expressions are equal at d = Kolmogorov scale.
def relative_velocity(N_rpm, d):

    if N_rpm <= 0:
        return 0.0

    eps = energy_dissipation(N_rpm)

    if d <= kolmogorov_scale(eps):
        return d * np.sqrt(eps / nu)

    return (eps * d)**(1/3)


def reynolds_number(u, d):

    return rho * u * d / mu


def schmidt_number(D):

    return mu / (rho * D)


# Ranz-Marshall correlation for a sphere: Sh = 2 + 0.6*Re^(1/2)*Sc^(1/3).
# Re = 0 gives the stagnant-sphere limit Sh = 2.
def sherwood_number(Re, Sc):

    if Re < 0 or Sc <= 0:
        raise ValueError("Invalid Reynolds or Schmidt number.")

    return 2.0 + 0.6 * np.sqrt(Re) * Sc**(1/3)


# External mass-transfer coefficient: kL = Sh*D/d_particle [m/s].
def mass_transfer(N_rpm, D, d=d_particle):

    u = relative_velocity(N_rpm, d)
    Re = reynolds_number(u, d)
    Sc = schmidt_number(D)
    Sh = sherwood_number(Re, Sc)

    eps = energy_dissipation(N_rpm) if N_rpm > 0 else 0.0

    return {
        "N_rpm": N_rpm,
        "eps": eps,
        "kolmogorov": kolmogorov_scale(eps) if eps > 0 else np.inf,
        "u_rel": u,
        "Re": Re,
        "Sc": Sc,
        "Sh": Sh,
        "kL": Sh * D / d}


# Fraction of the total external + shell resistance caused by the liquid film.
def film_resistance_fraction(permeability, kL):

    R_film = resistance(kL)
    R_wall = resistance(permeability)

    return R_film / (R_film + R_wall)


def run_section10():

    mt = mass_transfer(N_RPM, D_S)

    Re_impeller = rho * (N_RPM / 60.0) * D_impeller**2 / mu

    P_cases = [
        ("Test permeability", P_shell),
        ("Geometry-derived permeability", P_shell_S)]

    # Steady-state effectiveness with and without the external film.
    comparison = {}
    for label, permeability in P_cases:
        eta_film = steady_lumen_profile(C_S0, permeability, mt["kL"])[1]
        eta_no_film = steady_lumen_profile(C_S0, permeability)[1]
        comparison[label] = (eta_film, eta_no_film)

    print("\nEXTERNAL MASS TRANSFER (baseline mixing)")
    print(f"Particle diameter: {d_particle*1e9:.1f} nm")
    print(f"Impeller speed: {N_RPM} rpm, impeller Reynolds number: {Re_impeller:.0f}")
    print(f"Energy dissipation: {mt['eps']:.4e} W/kg")
    print(f"Kolmogorov scale: {mt['kolmogorov']*1e6:.2f} um")
    print(f"Relative velocity: {mt['u_rel']:.4e} m/s")
    print(f"Reynolds number: {mt['Re']:.4e}")
    print(f"Schmidt number: {mt['Sc']:.2f}")
    print(f"Sherwood number: {mt['Sh']:.6f}")
    print(f"kL: {mt['kL']:.6e} m/s")

    print("\nSTEADY-STATE EFFECTIVENESS WITH EXTERNAL FILM")
    for label, permeability in P_cases:
        eta_film, eta_no_film = comparison[label]
        print(f"{label} ({permeability:.4e} m/s): "
              f"film resistance {film_resistance_fraction(permeability, mt['kL'])*100:.4f}%, "
              f"eta with film {eta_film:.6f}, without film {eta_no_film:.6f}")

    # Effect of mixing rate on effectiveness.
    rpm_values = np.logspace(
        np.log10(N_rpm_min), np.log10(N_rpm_max), N_rpm_sweep)

    mt_values = [mass_transfer(n, D_S) for n in rpm_values]
    Sh_values = np.array([m["Sh"] for m in mt_values])
    kL_values = np.array([m["kL"] for m in mt_values])

    eta_sweep = {}
    film_sweep = {}
    for label, permeability in P_cases:
        eta_sweep[label] = np.array([
            steady_lumen_profile(C_S0, permeability, kL)[1]
            for kL in kL_values])
        film_sweep[label] = np.array([
            film_resistance_fraction(permeability, kL)
            for kL in kL_values])

    # Batch reactor with and without the external film.
    batch = {}
    for label, permeability in P_cases:
        batch[label] = (
            solve_lumen_batch(permeability),
            solve_lumen_batch(permeability, kL=mt["kL"]))

    free_solution = free_reference()
    X_free = conversion(C_S0, free_solution.y[0])

    print("\nBATCH REACTOR PERFORMANCE WITH EXTERNAL FILM")
    print(f"Free-enzyme conversion: {X_free[-1]*100:.4f}%")
    for label, permeability in P_cases:
        no_film, with_film = batch[label]
        print(f"{label}: without film {no_film['X'][-1]*100:.4f}%, "
              f"with film {with_film['X'][-1]*100:.4f}%")

    # Figure 12: Sherwood number excess over the stagnant limit versus mixing rate.
    plt.figure(figsize=(8, 5))
    plt.loglog(rpm_values, Sh_values - 2.0)
    plt.axvline(N_RPM, linestyle=":", label="Baseline mixing rate")
    plt.xlabel("Impeller Speed (rpm)")
    plt.ylabel("Sh - 2")
    plt.title("Sherwood Number Above the Stagnant-Sphere Limit")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()

    # Figure 13: Film resistance fraction versus mixing rate.
    plt.figure(figsize=(8, 5))
    for label, _ in P_cases:
        plt.loglog(rpm_values, film_sweep[label]*100, label=label)
    plt.axvline(N_RPM, linestyle=":", label="Baseline mixing rate")
    plt.xlabel("Impeller Speed (rpm)")
    plt.ylabel("Film Share of Total Resistance (%)")
    plt.title("External Film Resistance vs. Mixing Rate")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()

    # Figure 14: Effectiveness factor versus mixing rate.
    plt.figure(figsize=(8, 5))
    for label, permeability in P_cases:
        plt.semilogx(rpm_values, eta_sweep[label], label=label)
        plt.axhline(
            comparison[label][1], linestyle="--", alpha=0.6,
            label=f"{label}, no film")
    plt.axvline(N_RPM, linestyle=":", label="Baseline mixing rate")
    plt.xlabel("Impeller Speed (rpm)")
    plt.ylabel("Effectiveness Factor")
    plt.title("Effectiveness Factor vs. Mixing Rate")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 15: Conversion versus time with and without the external film.
    plt.figure(figsize=(8, 5))
    plt.plot(t_eval/60, X_free*100, label="Free enzyme")
    for label, _ in P_cases:
        no_film, with_film = batch[label]
        plt.plot(no_film["time"]/60, no_film["X"]*100, "--",
                 label=f"{label}, no film")
        plt.plot(with_film["time"]/60, with_film["X"]*100, ":",
                 label=f"{label}, with film")
    plt.xlabel("Time (min)")
    plt.ylabel("Substrate Conversion (%)")
    plt.title("Conversion With and Without External Film")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    save_figures()

    return {
        "mass_transfer": mt,
        "rpm_values": rpm_values,
        "Sh_values": Sh_values,
        "kL_values": kL_values,
        "eta_sweep": eta_sweep,
        "film_sweep": film_sweep,
        "batch": batch}

# Run all completed Part 2 sections in order.
def run_part2():

    return {
        "section9": run_section9(),
        "section10": run_section10()}


# %% [markdown]
# ## Section 11: Cofactor and Product Inhibition

# %%
# Overall reaction:
# Ethanol + NAD+ <--> Acetaldehyde + NADH + H+

# Species order:
# 0 = Substrate (ethanol)
# 1 = Product (acetaldehyde)
# 2 = NAD+
# 3 = NADH

species = ["Substrate", "Product", "NAD+", "NADH"]
N_species = len(species)

# Reaction stoichiometric coefficients.
stoichiometry = np.array([-1.0, 1.0, -1.0, 1.0])

# Additional kinetic parameters.
# Provisional values for sensitivity analysis and subsequent validation.

Km_NAD = 0.50             # NAD+ Michaelis constant [mol/m^3]
Km_P = 5.0                # Product Michaelis constant [mol/m^3]
Km_NADH = 0.10            # NADH Michaelis constant [mol/m^3]

Ki_P = 10.0               # Product inhibition constant [mol/m^3]
Ki_NADH = 1.0             # NADH inhibition constant [mol/m^3]

# Apparent equilibrium constant at fixed pH.
# Proton concentration is incorporated into this parameter.
Keq_app = 1.0             # Provisional equilibrium constant [-]

# Species-specific molecular diffusivities.
D_species = np.array([
    D_S, D_P, D_NAD, D_NADH])

# Species-specific molecular radii.
r_species = np.array([
    r_S, r_P, r_NAD, r_NADH])

# Species-specific shell permeabilities.
P_species = np.array([
    P_shell_S,
    P_shell_P,
    P_shell_NAD,
    P_shell_NADH])

# Initial bulk concentrations.
C_bulk_initial = np.array([
    C_S0, C_P0, C_NAD0, C_NADH0])

# Initial internal concentrations.
C_lumen_initial = np.array([
    C_S_in0, C_P_in0,
    C_NAD_in0, C_NADH_in0])

assert Km_NAD > 0
assert Km_P > 0
assert Km_NADH > 0
assert Ki_P > 0
assert Ki_NADH > 0
assert Keq_app > 0


# Calculate the reverse maximum reaction rate using
# the apparent equilibrium constraint.

def reverse_vmax(
    Vmax, Km_S, Km_NAD, Km_P, Km_NADH, Keq):

    return (
        Vmax * Km_P * Km_NADH
        / (Keq * Km_S * Km_NAD)
    )


# Simplified reversible two-substrate kinetic expression.
# Product inhibition is incorporated into the denominator.
# All kinetic parameters require experimental validation.

def reversible_rate(
    C_S, C_P, C_NAD, C_NADH,
    Vmax, Km_S=Km, Km_NAD=Km_NAD,
    Km_P=Km_P, Km_NADH=Km_NADH,
    Ki_P=Ki_P, Ki_NADH=Ki_NADH,
    Keq=Keq_app,
    reversible=True, inhibition=True):

    C_S = np.maximum(C_S, 0.0)
    C_P = np.maximum(C_P, 0.0)
    C_NAD = np.maximum(C_NAD, 0.0)
    C_NADH = np.maximum(C_NADH, 0.0)

    s = C_S / Km_S
    p = C_P / Km_P
    n = C_NAD / Km_NAD
    h = C_NADH / Km_NADH

    forward = Vmax * s * n

    if reversible:

        Vmax_reverse = reverse_vmax(
            Vmax, Km_S, Km_NAD,
            Km_P, Km_NADH, Keq)

        reverse = Vmax_reverse * p * h

    else:

        reverse = 0.0

    denominator = (1 + s) * (1 + n)

    if reversible:

        denominator += p + h + p*h

    if inhibition:

        denominator *= (
            1 + C_P/Ki_P + C_NADH/Ki_NADH
        )

    rate = (forward - reverse) / denominator

    return rate


# %% [markdown]
# # Part 3

# %%


# %% [markdown]
# ## Section 13: Enzyme Leaching

# %%
def leaching_fraction(r_enz=r_enzyme, r_p=r_pore, k_l=k_leach, f_att=1.0):
    if r_enz >= r_p:
        return 0.0
    return float(np.clip(k_l * renkin(r_enz, r_p) * (1.0 - f_att), 0.0, 1.0))


def wash_enzymes(f_ret, f_act, leach_frac, kcat_curr=kcat):
    f_ret_new = f_ret * (1.0 - leach_frac)
    f_act_new = f_act * (1.0 - leach_frac)
    Vmax_act = kcat_curr * (N_enzyme * f_act_new / N_A) / V_inner
    return f_ret_new, f_act_new, Vmax_act

# %% [markdown]
# ## Section 14: Pore Blockage

# %%
def update_f_open(f_open, kb_val=kb, exposure=0.0, min_open=1.0 - porosity_loss_max):
    return float(np.clip(f_open * np.exp(-kb_val * exposure), max(0.0, min_open), 1.0))


def blocked_permeabilities(f_open, r_p=r_pore, n_p=N_pores):
    eps_eff = porosity(r_p, n_p * f_open, R_shell)
    return {
        name: max(0.0, effective_diffusivity(D_val, eps_eff, renkin(r_val, r_p), tau) / L_shell)
        for name, D_val, r_val in zip(species, D_species, r_species)
    }


# %% [markdown]
# ## Section 15: Repeated-Batch Reactor

# %%
def run_repeated_batches(n_cycles=N_cycles, T_op=T, N_rpm_op=N_RPM, kd_val=kd, k_l=k_leach, kb_val=kb):
    kcat_T = kcat * np.exp(-(Ea / R_gas) * (1.0 / T_op - 1.0 / T_ref))
    kL_S = mass_transfer(N_rpm_op, D_S)["kL"]
    leach_frac = leaching_fraction(r_enzyme, r_pore, k_l)

    f_ret, f_act, f_open = f_enzyme_0, activity_0, f_open_0
    C_in_carry = np.full(grid["n"], C_S_in0)
    cum_P = 0.0
    out = {k: [] for k in ["X", "Y", "P_cum", "act", "f_open"]}

    for _ in range(n_cycles):
        P_S_curr = blocked_permeabilities(f_open)["Substrate"]
        Vmax_curr = kcat_T * (N_enzyme * f_act / N_A) / V_inner
        res = solve_lumen_batch(P_S_curr, kL=kL_S, Vmax=Vmax_curr, C_in_init=C_in_carry)

        S_in0 = N_shells * (grid["V_cell"] @ C_in_carry) / V_reactor
        S_in1 = N_shells * (grid["V_cell"] @ res["C_cells"][:, -1]) / V_reactor
        X_c = (C_S0 + S_in0 - (res["C_bulk"][-1] + S_in1)) / (C_S0 + S_in0)
        cum_P += res["C_P"][-1] * V_reactor

        out["X"].append(X_c)
        out["Y"].append(product_yield(C_S0, C_P0, res["C_P"][-1]))
        out["P_cum"].append(cum_P)
        out["act"].append(f_act)
        out["f_open"].append(f_open)

        f_act *= np.exp(-kd_val * t_batch)
        f_open = update_f_open(f_open, kb_val, np.trapezoid(res["C_P"], res["time"]))
        C_in_carry = res["C_cells"][:, -1].copy()
        f_ret, f_act, _ = wash_enzymes(f_ret, f_act, leach_frac, kcat_T)

    return {k: np.array(v) for k, v in out.items()}

# %% [markdown]
# ## Section 16: Numerical Verification

# %%
def test_mesh_convergence():
    X = [solve_lumen_batch(P_shell, grid=build_radial_grid(R_inner, n))["X"][-1] for n in (50, 100, 200)]
    assert abs(X[2] - X[1]) / max(X[2], 1e-12) < 1e-3

def test_tolerance_convergence():
    y0 = np.concatenate([initial_profile(grid, C_S_in0), [C_S0, C_P0]])
    Gf, Go = face_conductances(grid, D_lumen), boundary_conductance(grid, D_lumen, P_shell)
    tight = solve_ivp(batch_lumen_rhs, t_span, y0, args=(grid, Gf, Go, Vmax_shell, Km, N_shells, V_reactor),
                      method=solver_method, jac_sparsity=lumen_jac_sparsity(grid["n"]), t_eval=t_eval, rtol=1e-10, atol=1e-12)
    base = solve_lumen_batch(P_shell)["solution"]
    assert np.max(np.abs(base.y[-2] - tight.y[-2])) < 1e-6

def test_mass_balance_and_limits():
    rep = run_repeated_batches(n_cycles=3, kd_val=0.0, k_l=0.0, kb_val=0.0)
    assert np.max(rep["X"]) - np.min(rep["X"]) < 1e-4
    assert leaching_fraction(r_enzyme, r_pore, 1.0, 0.0) == 0.0


# %% [markdown]
# ## Section 17: Parameter Estimation and Validation
#
# All values in Sections 17-20 come from the published literature on AdhD from
# *Pyrococcus furiosus* encapsulated in the bacteriophage P22 capsid (`REFERENCES`).
# Sections 1-16 keep their provisional values; the comparison printed at the end of
# this section lists which of them the literature changes.
#
# The papers report fitted Michaelis-Menten constants for acetoin reduction with
# NADH, not progress curves or tables of rate points. This section therefore fits
# the model to the reported constants and their standard errors:
#
# 1. The model's apparent kinetics: the shell model (Section 6, with the stagnant
#    film of a cuvette assay) is evaluated over each paper's acetoin range and
#    fitted with the Michaelis-Menten equation, as the papers fitted their data.
# 2. A test of whether shell transport alone can turn the free-enzyme constants
#    into the encapsulated ones.
# 3. A lower bound on the shell permeability implied by the encapsulated data, and
#    the intrinsic constants consistent with the data at each permeability.
# 4. Validation against independent measurements: native AdhD, and the observed
#    activity of each shell morphology with NADH.
#
# Points digitized from the papers' rate plots can be saved as
# `data/initial_rates.csv` with columns `system,C_S0_mM,turnover_per_s`, where
# `system` is a key of `LITERATURE_KINETICS`. They then replace the reported
# constants for that system.

# %%
from scipy.stats import chi2

REFERENCES = {
    "Patterson2012": "Patterson, D. P.; Prevelige, P. E.; Douglas, T. Nanoreactors by programmed "
                     "enzyme encapsulation inside the capsid of the bacteriophage P22. ACS Nano 2012, "
                     "6(6), 5000-5009. doi:10.1021/nn300545z",
    "Selivanovitch2021": "Selivanovitch, E.; LaFrance, B.; Douglas, T. Molecular exclusion limits for "
                         "diffusion across a porous capsid. Nat. Commun. 2021, 12, 2903. "
                         "doi:10.1038/s41467-021-23200-1",
    "Sharma2020": "Sharma, J.; Douglas, T. Tuning the catalytic properties of P22 nanoreactors through "
                  "compositional control. Nanoscale 2020, 12, 336-346. doi:10.1039/c9nr08348k",
    "Machielsen2006": "Machielsen, R.; Uria, A. R.; Kengen, S. W. M.; van der Oost, J. Production and "
                      "characterization of a thermostable alcohol dehydrogenase that belongs to the "
                      "aldo-keto reductase superfamily. Appl. Environ. Microbiol. 2006, 72(1), 233-238. "
                      "doi:10.1128/AEM.72.1.233-238.2006",
    "Jakobson2017": "Jakobson, C. M.; Tullman-Ercek, D.; Slininger, M. F.; Mangan, N. M. A systems-level "
                    "model reveals that 1,2-propanediol utilization microcompartments enhance pathway "
                    "flux through intermediate sequestration. PLoS Comput. Biol. 2017, 13(5), e1005525. "
                    "doi:10.1371/journal.pcbi.1005525",
    "Hills2011": "Hills et al. Fluid Phase Equilibria 2011 (diffusivity of isopropanol in water; "
                 "ScienceDirect S0378381211000070)",
    "Pigliacelli2024": "Pigliacelli et al. J. Phys. Chem. B 2024, 128(35), 8504. "
                       "doi:10.1021/acs.jpcb.4c03162"}

# Reported Michaelis-Menten constants for acetoin reduction by AdhD with NADH.
# Each constant is (value, standard error); None where the source gives none.
# Units: kcat [1/s], Km [mol/m^3 = mM]. C_range is the acetoin range assayed [mM].
LITERATURE_KINETICS = {
    "free": {
        "label": "Free AdhD-SP",
        "kcat": (0.77, 0.03), "Km": (6.23, 0.21),
        "C_range": (0.1, 100.0), "source": "Patterson2012, Table 1"},
    "PC_in_vivo": {
        "label": "PC-AdhD (in vivo)",
        "kcat": (0.097, 0.005), "Km": (1.23, 0.31), "Km_NADH": (0.0648, 0.0103),
        "C_range": (0.1, 100.0), "source": "Patterson2012, Table 1"},
    "in_vitro": {
        "label": "AdhD-P22 (in vitro)",
        "kcat": (0.46, 0.02), "Km": (4.67, 0.30),
        "C_range": (0.3, 100.0), "source": "Sharma2020 (as quoted in secondary sources; confirm)"},
    "native": {
        "label": "Native AdhD",
        "kcat": (None, None), "Km": (6.5, None), "Km_NADH": (0.097, None),
        "C_range": (0.1, 100.0), "source": "Machielsen2006"}}

# Conditions and anchors.
T_assay = 323.15          # Assay temperature of the constants [K]: 50 C in Sharma2020 and the
                          # Patterson group protocol (confirm in the Patterson2012 Methods)
t_half_100 = 130 * 60.0   # AdhD half-life at 100 C [s] (Machielsen2006)
T_half = 373.15           # Temperature of that half-life [K]
kd_100 = np.log(2) / t_half_100   # Deactivation constant at 100 C [1/s]
T_WB_conversion = 348.15  # 20 min at 75 C converts shells to wiffleballs [K] (Selivanovitch2021)
r_NADH_lit = 0.72e-9      # NADH hydrodynamic radius [m] (Pigliacelli2024: 7.24 A)
L_shell_lit = L_shell     # Shell thickness [m]: no literature value, Section 1 assumption kept
P_MCP_optimal = 1.0e-7    # Optimal Pdu microcompartment permeability, 1e-5 cm/s [m/s] (Jakobson2017, analogy)
P_MCP_low = 1.0e-9        # Low-permeability regime of the same model, 1e-7 cm/s [m/s] (Jakobson2017)

# P22 morphologies (Selivanovitch2021 unless noted). Radii from the measured diameters
# (PC 56 nm, EX and WB 62 nm). "pores" are the functional pore radii fitted to the
# dendrimer-NADH size series; "pores_HOLE" are the narrower radii computed with the
# side chains in place. Pores are (radius [m], number) populations acting in parallel:
# 60 hexamer pores of the T = 7 lattice; the wiffleball also has 12 pentamer vacancies
# of ~10 nm (Teschke et al. 2003), and its hexamer pores are assumed to stay at the
# expanded-shell size.
LITERATURE_MORPHOLOGIES = {
    "PC": {"name": "Procapsid", "R_shell": 28.0e-9, "N_enzyme": 204,
           "pores": [(2.2e-9, 60)], "pores_HOLE": [(0.95e-9, 60)]},
    "EX": {"name": "Expanded shell", "R_shell": 31.0e-9, "N_enzyme": 174,
           "pores": [(1.35e-9, 60)], "pores_HOLE": [(0.65e-9, 60)]},
    "WB": {"name": "Wiffleball", "R_shell": 31.0e-9, "N_enzyme": 70,
           "pores": [(1.35e-9, 60), (5.0e-9, 12)], "pores_HOLE": None}}

pc_kinetics = LITERATURE_KINETICS["PC_in_vivo"]
pc_morph = LITERATURE_MORPHOLOGIES["PC"]

kb_max = 1.0e-4           # Upper blockage constant [m^3/(mol*s)], assumed (no literature value)
k_leach_max = 0.10        # Upper leaching constant [-], assumed (no literature value)
f_att_min = 0.90          # Lower tethered enzyme fraction [-], assumed (no literature value)

# Note: Section 15 integrates the blockage exposure as the time integral of the
# product concentration, so kb has units of m^3/(mol*s), not 1/s as in Section 1.

# Uncertainty ranges used by Sections 18-20.
# Each entry: (nominal, low, high, units, source, sampling scale).
PARAMETERS = {
    "kcat":     (0.097, 0.087, 0.46, "1/s",
                 "PC in vivo (Patterson2012), low = -2 SE; high = in-vitro shells (Sharma2020)", "log"),
    "Km":       (1.23, 0.61, 4.67, "mol/m^3",
                 "PC in vivo (Patterson2012), low = -2 SE; high = in-vitro shells (Sharma2020)", "log"),
    "N_enzyme": (204, 100, 250, "-",
                 "SEC-MALS (Selivanovitch2021); high ~250 (Patterson2012); low assumed", "linear"),
    "R_shell":  (28.0e-9, 28.0e-9, 32.0e-9, "m",
                 "PC 56 nm (Selivanovitch2021) to EX/WB 64 nm (Patterson2012)", "linear"),
    "r_pore":   (2.2e-9, 0.95e-9, 2.2e-9, "m",
                 "PC functional pore (Selivanovitch2021 fit); low = HOLE radius with side chains", "linear"),
    "N_pores":  (60, 60, 72, "-",
                 "60 hexamer pores of the T = 7 lattice; 72 if the pentamers also open", "linear"),
    "tau":      (tau, 1.0, 3.0, "-", "assumed (Section 1); no literature value", "linear"),
    "D_S":      (1.0e-9, 0.6e-9, 1.23e-9, "m^2/s",
                 "acetoin not measured; high = isopropanol (Hills2011); nominal and low assumed", "linear"),
    "N_rpm":    (N_RPM, N_rpm_min, N_rpm_max, "rpm", "assumed (Sections 1 and 10)", "log"),
    "T":        (T_assay, 298.15, 338.15, "K",
                 "assay at 50 C; high kept below the 75 C wiffleball conversion (Selivanovitch2021)", "linear"),
    "Ea":       (Ea, 20.0e3, 60.0e3, "J/mol", "assumed; not reported (Machielsen2006 gives no value)", "linear"),
    "Ed":       (Ed, 60.0e3, 140.0e3, "J/mol",
                 "assumed; anchors kd = ln2/130 min at 100 C (Machielsen2006)", "linear"),
    "kb":       (0.0, 0.0, kb_max, "m^3/(mol*s)", "no literature value; scenario bound assumed", "linear"),
    "k_leach":  (0.0, 0.0, k_leach_max, "-", "no literature value; scenario bound assumed", "linear"),
    "f_att":    (1.0, f_att_min, 1.0, "-",
                 "enzyme fused to scaffold protein (all tethered); lower bound assumed", "linear"),
    "P_lumped": (P_MCP_optimal, P_shell_min, P_shell_max, "m/s",
                 "Pdu microcompartment optimum (Jakobson2017, analogy); lumped route only", "log")}

PARAMETER_LABELS = {
    "kcat": "Turnover number",
    "Km": "Michaelis constant",
    "N_enzyme": "Enzyme loading",
    "R_shell": "Shell radius",
    "r_pore": "Pore radius",
    "N_pores": "Pore number",
    "tau": "Tortuosity",
    "D_S": "Substrate diffusivity",
    "N_rpm": "Mixing rate",
    "T": "Temperature",
    "Ea": "Reaction activation energy",
    "Ed": "Deactivation activation energy",
    "kb": "Blockage constant",
    "k_leach": "Leaching constant",
    "f_att": "Tethered enzyme fraction",
    "P_lumped": "Shell permeability (lumped)"}

for name, (nominal, low, high, *_) in PARAMETERS.items():
    assert low <= nominal <= high, f"Nominal {name} lies outside its range."


# A complete parameter set for one design and operating condition, built on the
# literature values. kcat is the value at T_kcat_ref and kd follows the Arrhenius law
# from its 100 C anchor. P_lumped = None takes the substrate permeability from the
# pore geometry (Section 5); a number replaces it with a lumped permeability.
def nominal_parameters(**overrides):

    params = {name: entry[0] for name, entry in PARAMETERS.items()}
    params.update(L_shell=L_shell_lit, P_lumped=None,
                  T_kcat_ref=T_assay, kd_ref=kd_100, T_kd_ref=T_half)

    for name, value in overrides.items():

        if name not in params:
            raise KeyError(f"Unknown parameter: {name}")

        params[name] = value

    return params


# The Section 1 values in the same form (used to check against Section 15).
def section1_parameters():

    return {
        "kcat": kcat, "Km": Km, "N_enzyme": N_enzyme, "R_shell": R_shell, "L_shell": L_shell,
        "r_pore": r_pore, "N_pores": N_pores, "tau": tau, "D_S": D_S, "N_rpm": N_RPM,
        "T": T, "Ea": Ea, "Ed": Ed, "kb": kb, "k_leach": k_leach, "f_att": 1.0,
        "P_lumped": None, "T_kcat_ref": T_ref, "kd_ref": kd, "T_kd_ref": T_ref}


# Substrate permeability of a design with a fraction f_open of its pores open.
def substrate_permeability(params, f_open=1.0):

    if params["P_lumped"] is not None:
        return params["P_lumped"] * f_open

    return shell_permeability(
        params["D_S"], r_S, params["r_pore"], params["N_pores"] * f_open,
        params["R_shell"], params["L_shell"], params["tau"])


# Geometry, kinetic and transport properties derived from a parameter set.
def shell_properties(params):

    R_out = params["R_shell"]
    R_in = R_out - params["L_shell"]

    if R_in <= 0:
        raise ValueError("Shell thickness must be smaller than the shell radius.")

    area = 4 * np.pi * R_out**2
    volume = (4/3) * np.pi * R_in**3

    Vmax_design = params["kcat"] * (params["N_enzyme"] / N_A) / volume
    P_S_design = substrate_permeability(params)
    kL_design = mass_transfer(params["N_rpm"], params["D_S"], d=2*R_out)["kL"]

    return {
        "R_inner": R_in,
        "area": area,
        "volume": volume,
        "porosity": porosity(params["r_pore"], params["N_pores"], R_out),
        "Vmax": Vmax_design,
        "P_S": P_S_design,
        "P_critical": Vmax_design * volume / (params["Km"] * area),
        "kL": kL_design,
        "Da": damkohler_number(Vmax_design, params["Km"], volume, P_S_design, area)}


# Permeability of a shell with several pore populations in parallel [m/s].
def population_permeability(D, solute_radius, pores, shell_radius,
                            shell_thickness=L_shell_lit, tortuosity=PARAMETERS["tau"][0]):

    return sum(
        shell_permeability(D, solute_radius, r_p, n_p, shell_radius, shell_thickness, tortuosity)
        for r_p, n_p in pores)


# Shell area, lumen volume and enzyme per shell for a literature morphology.
def morphology_geometry(morph):

    R_out = morph["R_shell"]

    return {
        "area": 4 * np.pi * R_out**2,
        "volume": (4/3) * np.pi * (R_out - L_shell_lit)**3,
        "n_enzyme": morph["N_enzyme"] / N_A}


# Optional digitized initial rates: data/initial_rates.csv with columns
# system,C_S0_mM,turnover_per_s. Returns {system: (C, v)}; empty without the file.
DATA_DIR = os.path.join(os.path.dirname(FIGURE_DIR), "data")


def load_initial_rates():

    path = os.path.join(DATA_DIR, "initial_rates.csv")

    if not os.path.exists(path):
        return {}

    table = np.atleast_1d(np.genfromtxt(
        path, delimiter=",", names=True, dtype=None, encoding="utf-8"))

    rates = {}
    for system in np.unique(table["system"]):
        rows = table[table["system"] == system]
        rates[str(system)] = (rows["C_S0_mM"].astype(float), rows["turnover_per_s"].astype(float))

    return rates


corr_limit = 0.95         # |correlation| above this flags parameters that cannot be separated
rel_se_limit = 0.50       # Relative standard error above this flags a poorly determined parameter


# Standard errors, confidence intervals, correlations and identifiability flags from
# the Jacobian at a least-squares solution in log10 parameters.
def identifiability(result, names):

    J = result.jac
    m, n = J.shape

    s2 = 2 * result.cost / max(m - n, 1)
    cov = s2 * np.linalg.pinv(J.T @ J)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))

    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.outer(se, se)

    rel_se = np.log(10) * se

    identifiable = {}
    for i, name in enumerate(names):
        others = np.delete(np.abs(corr[i]), i)
        max_corr = np.nanmax(others) if others.size else 0.0
        identifiable[name] = bool(rel_se[i] < rel_se_limit and max_corr < corr_limit)

    return {"rel_se": dict(zip(names, rel_se)), "corr": corr, "identifiable": identifiable}


# Michaelis-Menten fit to initial-rate points, with standard errors.
def fit_michaelis_menten(C, v, start=(1.0, 1.0)):

    def residuals(x):
        return 10**x[0] * C / (10**x[1] + C) - v

    result = least_squares(residuals, np.log10(start))
    stats = identifiability(result, ["kcat", "Km"])
    kcat_fit, Km_fit = 10**result.x

    return {
        "kcat": (kcat_fit, kcat_fit * stats["rel_se"]["kcat"]),
        "Km": (Km_fit, Km_fit * stats["rel_se"]["Km"]),
        "identifiable": stats["identifiable"]}


# Kinetic datasets: the reported constants, replaced by fits to digitized points where available.
def kinetic_datasets():

    datasets = {key: dict(entry, origin="reported") for key, entry in LITERATURE_KINETICS.items()}

    for system, (C, v) in load_initial_rates().items():

        if system not in datasets:
            raise KeyError(f"Unknown system in initial_rates.csv: {system}")

        reported = datasets[system]
        start = (reported["kcat"][0] or 1.0, reported["Km"][0] or 1.0)
        fit = fit_michaelis_menten(C, v, start)

        reported.update(kcat=fit["kcat"], Km=fit["Km"], C_range=(C.min(), C.max()),
                        origin="digitized", points=(C, v))

    return datasets


# Observed turnover per enzyme [1/s] of encapsulated AdhD at bulk acetoin C [mM],
# for given intrinsic constants and shell permeability. A cuvette is unstirred, so the
# external film is the stagnant-sphere limit (Sh = 2, Section 10).
def assay_turnover(C_values, kcat_int, Km_int, permeability, morph=pc_morph, D=PARAMETERS["D_S"][0]):

    geom = morphology_geometry(morph)
    Vmax_int = kcat_int * geom["n_enzyme"] / geom["volume"]

    kL_assay = mass_transfer(0.0, D, d=2*morph["R_shell"])["kL"]
    P_eff = combined_permeability(permeability, kL_assay)

    return np.array([
        shell_state(C, P_eff, geom["area"], geom["volume"], Vmax_int, Km_int)["reaction_total"]
        / geom["n_enzyme"]
        for C in C_values])


# Apparent Michaelis-Menten constants the model predicts for an assay over C_range,
# fitted with equal relative weight on every point.
def apparent_constants(kcat_int, Km_int, permeability, C_range, morph=pc_morph, n_points=12):

    C = np.logspace(np.log10(C_range[0]), np.log10(C_range[1]), n_points)
    v = assay_turnover(C, kcat_int, Km_int, permeability, morph)

    def residuals(x):
        return (10**x[0] * C / (10**x[1] + C) - v) / v

    result = least_squares(residuals, np.log10([kcat_int, Km_int]), xtol=1e-12, ftol=1e-12)

    return 10**result.x


# Lower bound on the shell permeability from encapsulated data [m/s].
# At the lowest assayed concentration the observed rate per shell is
# kcat*n*C/(Km + C), and the flux through the shell cannot exceed P*A*C (the
# internal concentration is >= 0 and the film only adds resistance), so
# P >= kcat*n/(A*(Km + C_min)). n_se > 0 gives a conservative bound.
def permeability_lower_bound(dataset, morph=pc_morph, n_se=0.0):

    kcat_obs, kcat_se = dataset["kcat"]
    Km_obs, Km_se = dataset["Km"]

    kcat_low = kcat_obs - n_se * (kcat_se or 0.0)
    Km_high = Km_obs + n_se * (Km_se or 0.0)

    geom = morphology_geometry(morph)

    return kcat_low * geom["n_enzyme"] / (geom["area"] * (Km_high + dataset["C_range"][0]))


# Hypothesis: encapsulated AdhD has the free-enzyme constants and only shell
# transport changes what is measured. Apparent constants and chi-square against
# each encapsulated dataset over a permeability sweep.
def transport_only_test(datasets, P_values, systems=("PC_in_vivo", "in_vitro")):

    free = datasets["free"]
    out = {"P": P_values}

    for system in systems:

        data = datasets[system]
        obs = np.array([data["kcat"][0], data["Km"][0]])
        se = np.array([data["kcat"][1], data["Km"][1]])

        app = np.array([
            apparent_constants(free["kcat"][0], free["Km"][0], P, data["C_range"])
            for P in P_values])

        chi2_values = np.sum(((app - obs) / se)**2, axis=1)
        k = np.argmin(chi2_values)

        out[system] = {
            "apparent": app,
            "chi2": chi2_values,
            "chi2_min": chi2_values[k],
            "P_best": P_values[k],
            "p_value": chi2.sf(chi2_values[k], df=1)}     # 2 constants, 1 fitted parameter

    return out


# Intrinsic constants that reproduce an encapsulated dataset's apparent constants at
# each permeability (NaN where no intrinsic constants can). Solved from high to low
# permeability, each solution starting from the previous one.
def consistent_intrinsic_constants(dataset, P_values, morph=pc_morph):

    obs = np.array([dataset["kcat"][0], dataset["Km"][0]])
    out = np.full((len(P_values), 2), np.nan)
    x = np.log10(obs)

    for i in np.argsort(P_values)[::-1]:

        def residuals(z):
            app = apparent_constants(10**z[0], 10**z[1], P_values[i], dataset["C_range"], morph)
            return np.log(app / obs)

        result = least_squares(residuals, x, bounds=([-6.0, -6.0], [3.0, 3.0]))

        if np.max(np.abs(result.fun)) < 1e-4:
            out[i] = 10**result.x
            x = result.x

    return out


# Substrate and NADH permeability of each morphology and pore estimate, with the
# acetoin Damkohler number and effectiveness at the process concentration.
# Only the procapsid has extracted kinetics; EX and WB use the PC constants.
def morphology_comparison(datasets):

    kin = datasets["PC_in_vivo"]
    kcat_pc, Km_pc = kin["kcat"][0], kin["Km"][0]
    Km_NADH = kin["Km_NADH"][0]

    rows = []
    for key, morph in LITERATURE_MORPHOLOGIES.items():

        geom = morphology_geometry(morph)
        Vmax_morph = kcat_pc * geom["n_enzyme"] / geom["volume"]

        estimates = [("functional", morph["pores"])]
        if morph["pores_HOLE"] is not None:
            estimates.append(("HOLE", morph["pores_HOLE"]))

        for label, pores in estimates:

            P_S_morph = population_permeability(PARAMETERS["D_S"][0], r_S, pores, morph["R_shell"])
            P_NADH_morph = population_permeability(D_NADH, r_NADH_lit, pores, morph["R_shell"])

            state = shell_state(C_S0, P_S_morph, geom["area"], geom["volume"], Vmax_morph, Km_pc)

            rows.append({
                "key": key,
                "name": morph["name"],
                "estimate": label,
                "pore_radius": pores[0][0],
                "P_S": P_S_morph,
                "P_NADH": P_NADH_morph,
                "P_critical": Vmax_morph * geom["volume"] / (Km_pc * geom["area"]),
                "Da_S": damkohler_number(Vmax_morph, Km_pc, geom["volume"], P_S_morph, geom["area"]),
                "Da_NADH": damkohler_number(Vmax_morph, Km_NADH, geom["volume"], P_NADH_morph, geom["area"]),
                "eta": state["eta"],
                "kinetics": "PC (Patterson2012)" if key == "PC" else "PC constants used (not extracted)"})

    return rows


# Section 1 values that the literature changes, for the record.
def section1_comparison(P_bound):

    return [
        ("kcat", f"{kcat} 1/s", "0.097 1/s (PC in vivo); 0.46 1/s is the in-vitro encapsulated value",
         "Patterson2012; Sharma2020"),
        ("Km", f"{Km} mM", "1.23 mM (PC in vivo); 4.67 mM is the in-vitro encapsulated value",
         "Patterson2012; Sharma2020"),
        ("Free-enzyme kinetics", f"same kcat and Km as encapsulated",
         "kcat 0.77 1/s, Km 6.23 mM: encapsulation changes the intrinsic kinetics", "Patterson2012"),
        ("Substrate", "ethanol oxidation with NAD+", "acetoin reduction with NADH (all P22 assays)",
         "Patterson2012"),
        ("Temperature", f"{T - 273.15:.0f} C", "constants measured at 50 C", "Sharma2020"),
        ("Outer radius", f"{R_shell*1e9:.0f} nm", "28 nm (PC), 31 nm (EX, WB)", "Selivanovitch2021"),
        ("Pore radius", f"{r_pore*1e9:.2f} nm", "2.2 nm functional (PC); 0.95 nm with side chains",
         "Selivanovitch2021"),
        ("NAD(H) radius", f"{r_NAD*1e9:.2f} nm", "0.72 nm", "Pigliacelli2024"),
        ("Deactivation", f"kd_max {kd_max:.1e} 1/s at {T_ref - 273.15:.0f} C",
         f"{kd_100:.2e} 1/s at 100 C (half-life 130 min)", "Machielsen2006"),
        ("Test permeability", f"{P_shell:.1e} m/s",
         f"must be >= {P_bound:.2e} m/s to match the PC data", "this section"),
        ("Enzymes per shell", f"{N_enzyme}", "204 (PC), 174 (EX), ~70 (WB)", "Selivanovitch2021")]


def run_section17():

    datasets = kinetic_datasets()
    free, pc = datasets["free"], datasets["PC_in_vivo"]

    # 1. Permeability bound and geometry estimate for the procapsid.
    P_bound = permeability_lower_bound(pc)
    P_bound_conservative = permeability_lower_bound(pc, n_se=2.0)
    P_geometry = population_permeability(PARAMETERS["D_S"][0], r_S, pc_morph["pores"], pc_morph["R_shell"])

    # 2. Transport-only hypothesis.
    P_sweep = np.logspace(np.log10(P_shell_min / 10), np.log10(P_shell_max), 60)
    h1 = transport_only_test(datasets, P_sweep)

    # 3. Intrinsic constants consistent with the PC data at each permeability.
    P_profile = np.logspace(np.log10(P_bound), np.log10(P_shell_max), 30)
    profile = consistent_intrinsic_constants(pc, P_profile)
    intrinsic_geometry = consistent_intrinsic_constants(pc, np.array([P_geometry]))[0]

    # How far each consistent model's rate curve departs from the reported
    # Michaelis-Menten curve: matching two constants does not mean matching the shape.
    C_check = np.logspace(np.log10(pc["C_range"][0]), np.log10(pc["C_range"][1]), 25)
    v_reported = pc["kcat"][0] * C_check / (pc["Km"][0] + C_check)
    shape_deviation = np.array([
        np.max(np.abs(assay_turnover(C_check, k_int, K_int, P) / v_reported - 1))
        if np.isfinite(k_int) else np.nan
        for P, (k_int, K_int) in zip(P_profile, profile)])

    # 4. Validation.
    native = datasets["native"]
    z_native = (native["Km"][0] - free["Km"][0]) / free["Km"][1]

    morphologies = morphology_comparison(datasets)

    comparison = section1_comparison(P_bound)

    # Printed results.
    print("\nLITERATURE KINETICS (acetoin reduction with NADH)")
    for key, data in datasets.items():
        kcat_text = (f"kcat {data['kcat'][0]:.3g}" + (f" +/- {data['kcat'][1]:.2g}" if data["kcat"][1] else "")
                     + " 1/s, ") if data["kcat"][0] else ""
        Km_text = f"Km {data['Km'][0]:.3g}" + (f" +/- {data['Km'][1]:.2g}" if data["Km"][1] else "") + " mM"
        print(f"{data['label']}: {kcat_text}{Km_text} ({data['origin']}; {data['source']})")

    print("\nFREE VS ENCAPSULATED")
    for system in ("PC_in_vivo", "in_vitro"):
        data = datasets[system]
        print(f"{data['label']}: kcat ratio {data['kcat'][0]/free['kcat'][0]:.3f}, "
              f"Km ratio {data['Km'][0]/free['Km'][0]:.3f}, "
              f"kcat/Km ratio {(data['kcat'][0]/data['Km'][0])/(free['kcat'][0]/free['Km'][0]):.3f}")

    print("\nTEST: SHELL TRANSPORT ALONE (intrinsic constants = free enzyme)")
    for system in ("PC_in_vivo", "in_vitro"):
        res = h1[system]
        verdict = "rejected" if res["p_value"] < 0.05 else "not rejected"
        print(f"{datasets[system]['label']}: best chi-square {res['chi2_min']:.4g} at P = {res['P_best']:.2e} m/s "
              f"(p = {res['p_value']:.1e}); {verdict}")
    print("Transport limitation can only raise the apparent Km and cannot lower the apparent kcat; "
          "the encapsulated enzyme shows a lower kcat and a lower Km, so its intrinsic kinetics differ "
          "from the free enzyme (Sharma2020 attributes this to crowding and confinement).")

    print("\nPROCAPSID PERMEABILITY")
    print(f"Lower bound from the PC data: {P_bound:.3e} m/s (conservative, 2 SE: {P_bound_conservative:.3e} m/s)")
    print(f"Geometry estimate (functional pores): {P_geometry:.3e} m/s, "
          f"{P_geometry/P_bound:.1e} times the bound")
    print(f"Pdu microcompartment values (Jakobson2017): optimum {P_MCP_optimal:.0e} m/s "
          f"{'(consistent)' if P_MCP_optimal >= P_bound else '(excluded)'}, low regime {P_MCP_low:.0e} m/s "
          f"{'(consistent)' if P_MCP_low >= P_bound else '(excluded)'}")
    print(f"Section 1 test permeability {P_shell:.1e} m/s "
          f"{'is consistent with' if P_shell >= P_bound else 'is excluded by'} the bound")
    feasible = np.isfinite(profile[:, 0])
    print(f"Intrinsic constants that reproduce the PC data exist for {feasible.sum()} of {len(P_profile)} "
          f"permeabilities from the bound to {P_shell_max:.0e} m/s; the data do not fix the permeability above the bound.")
    within = P_profile[np.nan_to_num(shape_deviation, nan=np.inf) <= 0.05]
    print(f"Near the bound, the model's rate curve departs from the reported Michaelis-Menten curve by up to "
          f"{np.nanmax(shape_deviation)*100:.0f}% (at {P_profile[np.nanargmax(shape_deviation)]:.2e} m/s); "
          f"it stays within 5% for P >= {within.min():.2e} m/s. Digitized rate points could test this shape.")
    print(f"At the geometry permeability: intrinsic kcat {intrinsic_geometry[0]:.4f} 1/s, "
          f"intrinsic Km {intrinsic_geometry[1]:.4f} mM (equal to the apparent constants)")

    print("\nVALIDATION")
    print(f"Free AdhD-SP Km {free['Km'][0]} mM (Patterson2012) vs native AdhD Km {native['Km'][0]} mM "
          f"(Machielsen2006, independent lab): difference {z_native:+.2f} SE of the free value")
    for row in morphologies:
        verdict = "consistent" if row["P_NADH"] > 0 else "INCONSISTENT"
        print(f"{row['name']} ({row['estimate']} pores, r = {row['pore_radius']*1e9:.2f} nm): "
              f"NADH permeability {row['P_NADH']:.2e} m/s; shells are active with NADH (Patterson2012), "
              f"so this pore estimate is {verdict}")

    print("\nSHELL MORPHOLOGIES (functional pores; kinetics as noted)")
    for row in morphologies:
        if row["estimate"] != "functional":
            continue
        print(f"{row['name']}: P_S {row['P_S']:.2e} m/s, P_NADH {row['P_NADH']:.2e} m/s, "
              f"P_critical {row['P_critical']:.2e} m/s, Da_S {row['Da_S']:.2e}, Da_NADH {row['Da_NADH']:.2e}, "
              f"eta {row['eta']:.6f} [{row['kinetics']}]")

    print("\nSECTION 1 VALUES CHANGED BY THE LITERATURE")
    for quantity, old, new, source in comparison:
        print(f"{quantity}: {old} -> {new} ({source})")

    # Figure 16: Reported kinetic constants.
    keys = [k for k in datasets if datasets[k]["kcat"][0] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(keys))
    axes[0].bar(x, [datasets[k]["kcat"][0] for k in keys],
                yerr=[datasets[k]["kcat"][1] or 0 for k in keys], capsize=4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([datasets[k]["label"] for k in keys], rotation=15)
    axes[0].set_ylabel("kcat (1/s)")
    axes[0].set_title("Reported AdhD Kinetic Constants (Acetoin, 50 C)")
    axes[0].grid(alpha=0.3, axis="y")
    keys_Km = list(datasets)
    x = np.arange(len(keys_Km))
    axes[1].bar(x, [datasets[k]["Km"][0] for k in keys_Km],
                yerr=[datasets[k]["Km"][1] or 0 for k in keys_Km], capsize=4, color="tab:orange")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([datasets[k]["label"] for k in keys_Km], rotation=15)
    axes[1].set_ylabel("Km, acetoin (mM)")
    axes[1].set_title("Michaelis Constant")
    axes[1].grid(alpha=0.3, axis="y")
    plt.tight_layout()

    # Figure 17: Apparent constants under shell transport alone.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, j, ylabel in ((axes[0], 0, "Apparent kcat (1/s)"), (axes[1], 1, "Apparent Km (mM)")):
        ax.semilogx(P_sweep, h1["PC_in_vivo"]["apparent"][:, j], color="k",
                    label="Model: free-enzyme constants + shell")
        for system, color in (("PC_in_vivo", "tab:blue"), ("in_vitro", "tab:green")):
            value, se = datasets[system][["kcat", "Km"][j]]
            ax.axhspan(value - 2*se, value + 2*se, color=color, alpha=0.25,
                       label=f"{datasets[system]['label']} (±2 SE)")
        ax.axvline(P_bound, linestyle="--", color="grey", label="PC permeability bound")
        ax.set_xlabel("Shell Permeability (m/s)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].set_title("Shell Transport Alone vs. Encapsulated AdhD Data")
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=8)
    plt.tight_layout()

    # Figure 18: Intrinsic constants consistent with the PC data.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, j, ylabel in ((axes[0], 0, "Intrinsic kcat (1/s)"), (axes[1], 1, "Intrinsic Km (mM)")):
        ax.loglog(P_profile, profile[:, j], "o-", ms=3, label="Consistent with PC data")
        ax.axvline(P_bound, linestyle="--", color="grey", label="Lower bound")
        ax.axvline(P_MCP_optimal, linestyle=":", color="tab:green", label="Pdu MCP optimum")
        ax.axvline(P_geometry, linestyle="-.", color="tab:red", label="Geometry estimate")
        ax.set_xlabel("Shell Permeability (m/s)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_title("Intrinsic Kinetics Consistent with Procapsid Data")
    axes[1].legend(fontsize=8)
    plt.tight_layout()

    # Figure 19: Acetoin and NADH permeability by morphology and pore estimate.
    labels = [f"{r['key']}\n{r['estimate']}" for r in morphologies]
    x = np.arange(len(morphologies))
    floor = 1e-14
    plt.figure(figsize=(11, 5))
    plt.bar(x - 0.2, [max(r["P_S"], floor) for r in morphologies], 0.4, label="Acetoin")
    plt.bar(x + 0.2, [max(r["P_NADH"], floor) for r in morphologies], 0.4, label="NADH")
    plt.plot(x, [r["P_critical"] for r in morphologies], "k_", ms=30, mew=2, label="Critical (acetoin)")
    for i, r in enumerate(morphologies):
        if r["P_NADH"] <= 0:
            plt.text(i + 0.2, floor * 3, "NADH\nexcluded", ha="center", fontsize=7)
    plt.axhline(P_bound, linestyle="--", color="grey", label="PC bound from data")
    plt.yscale("log")
    plt.ylim(floor, None)
    plt.xticks(x, labels)
    plt.ylabel("Permeability (m/s)")
    plt.title("Substrate and NADH Permeability by Shell Morphology")
    plt.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    save_figures()

    return {
        "datasets": datasets,
        "P_bound": P_bound,
        "P_bound_conservative": P_bound_conservative,
        "P_geometry": P_geometry,
        "transport_only": h1,
        "P_profile": P_profile,
        "profile": profile,
        "shape_deviation": shape_deviation,
        "intrinsic_geometry": intrinsic_geometry,
        "z_native": z_native,
        "morphologies": morphologies,
        "comparison": comparison}

# %% [markdown]
# ## Section 18: Sensitivity Analysis
#
# The output is the cumulative product over `N_cycles` repeated batches, around
# the literature baseline of Section 17 (procapsid AdhD at 50 C). Each design is
# simulated by `simulate_cycles`, which follows the Section 15 cycle logic but takes
# every uncertain parameter as an input (Section 15 reads its values from globals).
# kcat is scaled from its 50 C value with Ea, and kd from its 100 C anchor with Ed.
# Its `"mixed"` option uses the quasi-steady well-mixed shell (Sections 6 and 10)
# for speed; its `"radial"` option uses the Section 9 finite-volume model and
# reproduces Section 15 exactly with the Section 1 values (checked in Section 20).
#
# Global analysis (assignment requirement): Sobol indices computed with SALib on 15
# uncertain inputs. Output: the cumulative product (mol) after `N_cycles` batches.
# Each input's range and where it came from are in `PARAMETERS` (Section 17),
# printed below as a table; the one-at-a-time analysis is a cheaper cross-check.
#
# Dependent parameters: the substrate permeability follows from the pore radius,
# pore number, shell radius, tortuosity and diffusivity, so the sensitivity runs
# vary those and never the permeability at the same time. The permeability is
# studied on its own, as a lumped value with the geometry held fixed. Interior
# radius, enzyme concentration, Vmax and kL are always recomputed from the varied
# parameters rather than varied themselves.

# %%
# Operating scenarios. "Degradation" takes the fast end of the deactivation range
# (lowest Ed, so kd falls least from its 100 C value) with the upper blockage and
# leaching bounds.
SCENARIOS = {
    "Baseline": {},
    "Degradation": {"Ed": PARAMETERS["Ed"][1], "kb": kb_max,
                    "k_leach": k_leach_max, "f_att": f_att_min}}

# Independent parameters varied in the sensitivity analysis (geometry route).
SENSITIVITY_PARAMS = [
    "kcat", "Km", "N_enzyme", "R_shell", "r_pore", "N_pores", "tau",
    "D_S", "N_rpm", "T", "Ea", "Ed", "kb", "k_leach", "f_att"]

INTEGER_PARAMS = {"N_enzyme", "N_pores"}

N_sobol = 512             # Sobol base sample size (power of 2); cost = N_sobol*(k + 2) repeated-batch runs
N_bootstrap = 200         # SALib bootstrap resamples for the 95% confidence intervals
sobol_seed = 18           # Random seed for the SALib sample and bootstrap
N_lumped = 25             # Points in the lumped-permeability sweep


# One batch with the quasi-steady well-mixed shell. The quasi-steady form has no
# fast lumen dynamics, so an explicit solver is accurate and much faster than BDF.
# A third state integrates the product concentration for the blockage exposure.
def batch_mixed(params, props, Vmax_value, permeability, kL_value):

    P_eff = combined_permeability(permeability, kL_value)

    def rhs(t, y):

        dS, dP = encapsulated_batch(
            t, y[:2], P_eff, props["area"], props["volume"],
            Vmax_value, params["Km"], N_shells, V_reactor)

        return [dS, dP, max(y[1], 0.0)]

    solution = solve_ivp(
        rhs, t_span, [C_S0, C_P0, 0.0], method="RK45", rtol=rtol, atol=atol)

    if not solution.success:
        raise RuntimeError(solution.message)

    C_S_end, C_P_end, exposure = solution.y[:, -1]

    return {"X": conversion(C_S0, C_S_end), "C_P": C_P_end, "exposure": exposure}


# One batch with the radial finite-volume model (Section 9).
# solve_lumen_batch puts the shell and film resistances on the baseline area
# A_shell, so both are scaled by area/A_shell to keep the conductance of a shell
# of any radius exact.
def batch_radial(params, props, Vmax_value, permeability, kL_value, grid_design, C_in_carry):

    scale = props["area"] / A_shell

    res = solve_lumen_batch(
        permeability * scale, kL=kL_value * scale, grid=grid_design,
        D=params["D_S"], Vmax=Vmax_value, Km=params["Km"], C_in_init=C_in_carry)

    # Conversion including substrate held in the lumens (as in Section 15).
    S_in0 = N_shells * (grid_design["V_cell"] @ C_in_carry) / V_reactor
    S_in1 = N_shells * (grid_design["V_cell"] @ res["C_cells"][:, -1]) / V_reactor

    return {
        "X": (C_S0 + S_in0 - (res["C_bulk"][-1] + S_in1)) / (C_S0 + S_in0),
        "C_P": res["C_P"][-1],
        "exposure": np.trapezoid(res["C_P"], res["time"]),
        "C_cells": res["C_cells"][:, -1].copy()}


# Repeated-batch operation of one design (same cycle logic and order as Section 15).
# kcat and kd follow Arrhenius laws from their reference temperatures; with the
# Section 1 values (both references at T_ref) this is identical to Section 15.
def simulate_cycles(params, model="mixed", n_cycles=N_cycles, n_cells=N_cells):

    if model not in ("mixed", "radial"):
        raise ValueError("model must be 'mixed' or 'radial'.")

    props = shell_properties(params)

    kcat_T = params["kcat"] * np.exp(
        -(params["Ea"] / R_gas) * (1.0 / params["T"] - 1.0 / params["T_kcat_ref"]))
    kd_T = params["kd_ref"] * np.exp(
        -(params["Ed"] / R_gas) * (1.0 / params["T"] - 1.0 / params["T_kd_ref"]))

    leach_frac = leaching_fraction(
        r_enzyme, params["r_pore"], params["k_leach"], params["f_att"])

    if model == "radial":
        grid_design = build_radial_grid(props["R_inner"], n_cells)
        C_in_carry = initial_profile(grid_design, C_S_in0)

    f_ret, f_act, f_open = f_enzyme_0, activity_0, f_open_0
    cum_P = 0.0
    out = {k: [] for k in ["X", "Y", "P_cum", "act", "f_open", "f_ret"]}

    for _ in range(n_cycles):

        permeability = substrate_permeability(params, f_open)
        Vmax_value = kcat_T * (params["N_enzyme"] * f_act / N_A) / props["volume"]

        if model == "mixed":
            batch = batch_mixed(params, props, Vmax_value, permeability, props["kL"])
        else:
            batch = batch_radial(
                params, props, Vmax_value, permeability, props["kL"],
                grid_design, C_in_carry)
            C_in_carry = batch["C_cells"]

        cum_P += batch["C_P"] * V_reactor

        out["X"].append(batch["X"])
        out["Y"].append(product_yield(C_S0, C_P0, batch["C_P"]))
        out["P_cum"].append(cum_P)
        out["act"].append(f_act)
        out["f_open"].append(f_open)
        out["f_ret"].append(f_ret)

        f_act *= np.exp(-kd_T * t_batch)
        f_open = update_f_open(f_open, params["kb"], batch["exposure"])
        f_ret, f_act, _ = wash_enzymes(f_ret, f_act, leach_frac)

    result = {k: np.array(v) for k, v in out.items()}
    result["props"] = props

    return result


# Cumulative product after N_cycles [mol]: the sensitivity output.
def cumulative_product(params, model="mixed"):

    return simulate_cycles(params, model)["P_cum"][-1]


# Parameter set with integer-valued parameters rounded.
def with_values(base, names, values):

    params = dict(base)

    for name, value in zip(names, values):
        params[name] = float(np.round(value)) if name in INTEGER_PARAMS else float(value)

    return params


# One-at-a-time sensitivity: each parameter at its low and high bound, the others nominal.
def oat_sensitivity(scenario="Baseline", names=SENSITIVITY_PARAMS):

    base = nominal_parameters(**SCENARIOS[scenario])
    f_nom = cumulative_product(base)

    rows = []
    for name in names:

        low, high = PARAMETERS[name][1:3]

        f_low = cumulative_product(with_values(base, [name], [low]))
        f_high = cumulative_product(with_values(base, [name], [high]))

        rows.append({
            "name": name,
            "low": low,
            "high": high,
            "change_low": (f_low - f_nom) / f_nom,
            "change_high": (f_high - f_nom) / f_nom,
            "swing": abs(f_high - f_low) / f_nom})

    rows.sort(key=lambda row: row["swing"], reverse=True)

    return f_nom, rows


# Lumped-permeability route: permeability varied over the full uncertain range
# with the pore geometry fixed (never combined with the geometry parameters).
def lumped_permeability_sweep(n_points=N_lumped):

    P_values = np.logspace(np.log10(P_shell_min), np.log10(P_shell_max), n_points)

    curves = {}
    for scenario, overrides in SCENARIOS.items():
        curves[scenario] = np.array([
            cumulative_product(nominal_parameters(**overrides, P_lumped=P))
            for P in P_values])

    return P_values, curves


# SALib problem definition for the Sobol analysis. Parameters with a "log" scale in
# PARAMETERS are sampled uniformly in log10 (their bounds here are log10 values) and
# converted back in sobol_indices; the rest are sampled uniformly.
def salib_problem(names=SENSITIVITY_PARAMS):

    bounds = []
    for name in names:
        _, low, high, _, _, scale = PARAMETERS[name]
        bounds.append([np.log10(low), np.log10(high)] if scale == "log" else [low, high])

    return {"num_vars": len(names), "names": list(names), "bounds": bounds}


# Undo the log10 transform of the "log" parameters in a SALib sample matrix.
def physical_values(samples, names):

    values = np.array(samples, dtype=float)

    for j, name in enumerate(names):
        if PARAMETERS[name][5] == "log":
            values[:, j] = 10**values[:, j]

    return values


# Global variance-based (Sobol) sensitivity indices with SALib: Saltelli/Sobol
# sampling, first-order (Saltelli 2010) and total (Jansen 1999) indices, and
# bootstrap 95% confidence intervals. Second-order indices are skipped, so the cost
# is n_base*(k + 2) repeated-batch runs.
def sobol_indices(names=SENSITIVITY_PARAMS, n_base=N_sobol, scenario="Baseline", seed=sobol_seed):

    try:
        from SALib.analyze import sobol as sobol_analyze
    except ImportError as error:
        raise ImportError("Section 18 needs SALib: pip install SALib "
                          "(or conda install -c conda-forge salib)") from error

    try:
        from SALib.sample import sobol as sobol_sample          # SALib >= 1.4.6
    except ImportError:
        from SALib.sample import saltelli as sobol_sample       # older SALib

    problem = salib_problem(names)
    base = nominal_parameters(**SCENARIOS[scenario])

    samples = sobol_sample.sample(problem, n_base, calc_second_order=False, seed=seed)
    values = physical_values(samples, names)

    Y = np.array([cumulative_product(with_values(base, names, row)) for row in values])

    Si = sobol_analyze.analyze(
        problem, Y, calc_second_order=False, num_resamples=N_bootstrap,
        conf_level=0.95, print_to_console=False, seed=seed)

    S1, ST = np.asarray(Si["S1"]), np.asarray(Si["ST"])
    S1_conf, ST_conf = np.asarray(Si["S1_conf"]), np.asarray(Si["ST_conf"])

    return {
        "names": list(names),
        "S1": S1,
        "ST": ST,
        "S1_ci": np.vstack([S1 - S1_conf, S1 + S1_conf]),
        "ST_ci": np.vstack([ST - ST_conf, ST + ST_conf]),
        "mean": np.mean(Y),
        "std": np.std(Y),
        "n_runs": len(Y),
        "samples": values,
        "Y": Y}


def run_section18():

    f_nom, oat_rows = oat_sensitivity()
    P_values, lumped_curves = lumped_permeability_sweep()
    sobol = sobol_indices()

    order = np.argsort(sobol["ST"])[::-1]
    base = nominal_parameters()
    base_props = shell_properties(base)
    P_bound = permeability_lower_bound(kinetic_datasets()["PC_in_vivo"])

    print("\nSENSITIVITY ANALYSIS")
    print(f"Output: cumulative product after {N_cycles} batches (mol)")
    print("Input ranges:")
    for name in SENSITIVITY_PARAMS:
        nominal, low, high, units, source, scale = PARAMETERS[name]
        print(f"  {PARAMETER_LABELS[name]:<31s} {low:.3g} to {high:.3g} {units} "
              f"({'log-uniform' if scale == 'log' else 'uniform'}): {source}")
    print(f"Baseline: procapsid AdhD at {base['T'] - 273.15:.0f} C, kcat {base['kcat']} 1/s, "
          f"Km {base['Km']} mM, pore radius {base['r_pore']*1e9:.2f} nm")
    print(f"Baseline cumulative product: {f_nom:.6e} mol")
    print(f"Baseline substrate Damkohler number (geometry route): {base_props['Da']:.3e}")

    print("\nONE-AT-A-TIME (Baseline scenario), ranked by swing")
    for rank, row in enumerate(oat_rows, start=1):
        print(f"{rank:2d}. {PARAMETER_LABELS[row['name']]:<31s} "
              f"low {row['change_low']*100:+9.4f}%, high {row['change_high']*100:+9.4f}%, "
              f"swing {row['swing']*100:9.4f}%")

    if r_enzyme >= PARAMETERS["r_pore"][2]:
        print(f"Leaching is zero over the whole pore-radius range: the enzyme radius "
              f"({r_enzyme*1e9:.2f} nm) exceeds the largest pore ({PARAMETERS['r_pore'][2]*1e9:.2f} nm).")

    print("\nLUMPED PERMEABILITY (geometry fixed)")
    for scenario, curve in lumped_curves.items():
        relative = curve / np.max(curve)
        P_99 = P_values[np.argmax(relative >= 0.99)]
        print(f"{scenario}: cumulative product {curve[0]:.4e} mol at {P_values[0]:.1e} m/s "
              f"({relative[0]*100:.1f}% of maximum), {curve[-1]:.4e} mol at {P_values[-1]:.1e} m/s; "
              f"99% of maximum from about {P_99:.2e} m/s")
    print(f"Geometry-derived permeability: {base_props['P_S']:.3e} m/s, "
          f"critical permeability: {base_props['P_critical']:.3e} m/s, "
          f"lower bound from the PC data: {P_bound:.3e} m/s")
    for scenario, curve in lumped_curves.items():
        at_bound = np.interp(np.log10(P_bound), np.log10(P_values), curve)
        print(f"{scenario}: at the data bound the cumulative product is "
              f"{at_bound / np.max(curve) * 100:.1f}% of its maximum")

    print(f"\nSOBOL INDICES (SALib, Baseline scenario, {sobol['n_runs']} repeated-batch runs), ranked by total index")
    print(f"Output mean {sobol['mean']:.4e} mol, standard deviation {sobol['std']:.4e} mol")
    for rank, i in enumerate(order, start=1):
        print(f"{rank:2d}. {PARAMETER_LABELS[sobol['names'][i]]:<31s} "
              f"S1 {sobol['S1'][i]:+.4f} [{sobol['S1_ci'][0, i]:+.3f}, {sobol['S1_ci'][1, i]:+.3f}], "
              f"ST {sobol['ST'][i]:.4f} [{sobol['ST_ci'][0, i]:.3f}, {sobol['ST_ci'][1, i]:.3f}]")
    print(f"Sum of first-order indices: {np.sum(sobol['S1']):.4f} "
          f"(1 - sum = share of variance from interactions)")

    # Figure 20: One-at-a-time tornado chart.
    rows = oat_rows[::-1]
    y = np.arange(len(rows))
    plt.figure(figsize=(9, 6))
    plt.barh(y, [r["change_low"]*100 for r in rows], label="Low bound")
    plt.barh(y, [r["change_high"]*100 for r in rows], label="High bound")
    plt.yticks(y, [PARAMETER_LABELS[r["name"]] for r in rows])
    plt.axvline(0, color="k", lw=0.8)
    plt.xlabel(f"Change in Cumulative Product After {N_cycles} Batches (%)")
    plt.title("One-at-a-Time Sensitivity")
    plt.legend()
    plt.grid(alpha=0.3, axis="x")
    plt.tight_layout()

    # Figure 21: Lumped permeability sweep.
    plt.figure(figsize=(8, 5))
    for scenario, curve in lumped_curves.items():
        plt.semilogx(P_values, curve*1e3, label=scenario)
    plt.axvspan(P_values[0], P_bound, color="grey", alpha=0.25, label="Excluded by PC data")
    plt.axvline(base_props["P_critical"], linestyle="--", color="k", label="Da = 1")
    plt.axvline(P_MCP_optimal, linestyle=":", color="tab:green", label="Pdu MCP optimum")
    plt.axvline(base_props["P_S"], linestyle="-.", color="grey", label="Geometry-derived permeability")
    plt.xlabel("Lumped Shell Permeability (m/s)")
    plt.ylabel(f"Cumulative Product After {N_cycles} Batches (mmol)")
    plt.title("Sensitivity to Shell Permeability")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 22: Sobol indices (SALib) with bootstrap 95% intervals.
    x = np.arange(len(order))
    width = 0.4
    plt.figure(figsize=(10, 5))
    for offset, key, label in ((-width/2, "S1", "First order"), (width/2, "ST", "Total")):
        values = sobol[key][order]
        ci = sobol[f"{key}_ci"][:, order]
        plt.bar(x + offset, values, width,
                yerr=[np.clip(values - ci[0], 0, None), np.clip(ci[1] - values, 0, None)],
                capsize=3, label=label)
    plt.xticks(x, [PARAMETER_LABELS[sobol["names"][i]] for i in order], rotation=45, ha="right")
    plt.ylabel("Sobol Index")
    plt.title(f"Global Sensitivity (Sobol Indices): Cumulative Product After {N_cycles} Batches")
    plt.legend()
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    save_figures()

    return {
        "f_nominal": f_nom,
        "oat": oat_rows,
        "lumped_P": P_values,
        "lumped_curves": lumped_curves,
        "sobol": sobol}

# %% [markdown]
# ## Section 19: Pore Design Optimization
#
# Each candidate (pore radius, pore number) is simulated over `N_cycles` repeated
# batches in both scenarios. Designs are rejected when their open-area fraction
# exceeds the structural limit or when their pores are too narrow to admit NADH
# (radius 0.72 nm, Pigliacelli2024), which the acetoin reduction needs from the bulk.
# Everything else is the literature baseline of Section 17 (procapsid, 28 nm
# radius). Designs whose production lies within `near_optimal_tol` of the best in
# every scenario, and that keep at least `retention_min` of their enzyme, are
# treated as equivalent. Among them, the
# designs that lose the least enzyme are kept (enzyme loss is irreversible), and
# of those the design with the highest substrate permeability is selected,
# because it keeps the widest margin against pore blockage and against a real
# permeability below the geometry estimate.

# %%
r_pore_candidates = np.linspace(0.5e-9, 6.0e-9, 12)   # Candidate pore radii [m]
N_pores_candidates = np.arange(12, 241, 12)           # Candidate pore numbers [-]

porosity_max_structural = 0.30   # Largest open-area fraction for a stable shell [-], assumed
retention_min = 0.90             # Smallest enzyme fraction retained after N_cycles [-], assumed
near_optimal_tol = 1.0e-3        # Production within 0.1% of the best counts as equivalent


# Structural and functional constraints on one pore design.
def design_feasibility(pore_radius, pore_number, shell_radius=PARAMETERS["R_shell"][0]):

    eps_design = pore_number * np.pi * pore_radius**2 / (4 * np.pi * shell_radius**2)

    reasons = []

    if eps_design > porosity_max_structural:
        reasons.append("open area above structural limit")

    if pore_radius <= r_NADH_lit:
        reasons.append("pores exclude NADH")

    return len(reasons) == 0, eps_design, reasons


# Simulate every feasible design on the candidate grid in one scenario.
# Arrays are indexed [pore number, pore radius]; infeasible designs hold NaN.
def evaluate_pore_designs(scenario, model="mixed"):

    shape = (N_pores_candidates.size, r_pore_candidates.size)

    product = np.full(shape, np.nan)
    retention = np.full(shape, np.nan)
    permeability = np.full(shape, np.nan)
    eps_grid = np.zeros(shape)
    feasible = np.zeros(shape, dtype=bool)

    for i, n_p in enumerate(N_pores_candidates):
        for j, r_p in enumerate(r_pore_candidates):

            ok, eps_grid[i, j], _ = design_feasibility(r_p, n_p)

            if not ok:
                continue

            params = nominal_parameters(
                **SCENARIOS[scenario], r_pore=float(r_p), N_pores=float(n_p))
            cycles = simulate_cycles(params, model)

            product[i, j] = cycles["P_cum"][-1]
            retention[i, j] = cycles["f_ret"][-1]
            permeability[i, j] = cycles["props"]["P_S"]
            feasible[i, j] = True

    return {
        "scenario": scenario,
        "product": product,
        "retention": retention,
        "permeability": permeability,
        "porosity": eps_grid,
        "feasible": feasible}


# Robust selection across scenarios (see the section notes above).
def select_pore_design(evaluations):

    feasible = next(iter(evaluations.values()))["feasible"].copy()
    score = np.where(feasible, 1.0, np.nan)
    retention = np.where(feasible, 1.0, np.nan)

    for ev in evaluations.values():
        score = np.fmin(score, ev["product"] / np.nanmax(ev["product"]))
        retention = np.fmin(retention, ev["retention"])

    eligible = feasible & (np.nan_to_num(retention) >= retention_min)
    candidates = eligible & (np.nan_to_num(score) >= 1 - near_optimal_tol)
    n_equivalent = int(candidates.sum())

    # Keep the equivalent designs with the highest worst-case retention.
    if candidates.any():
        best_retention = np.max(retention[candidates])
        candidates &= retention >= best_retention - 1e-9

    if not candidates.any():
        # No design is near-optimal everywhere: take the best worst-case score.
        pool = eligible if eligible.any() else feasible
        i, j = np.unravel_index(np.nanargmax(np.where(pool, score, np.nan)), score.shape)
    else:
        margin = np.where(candidates, evaluations["Baseline"]["permeability"], -np.inf)
        i, j = np.unravel_index(np.argmax(margin), margin.shape)

    return {
        "index": (i, j),
        "r_pore": r_pore_candidates[j],
        "N_pores": N_pores_candidates[i],
        "score": score,
        "candidates": candidates,
        "n_equivalent": n_equivalent,
        "n_full_retention": int(candidates.sum())}


# Heatmap of a design-grid quantity; infeasible designs are grey.
def pore_heatmap(values, title, label, selected=None, vmin=None, vmax=None, ax=None):

    if ax is None:
        plt.figure(figsize=(8, 5.5))
        ax = plt.gca()

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgrey")

    mesh = ax.pcolormesh(
        r_pore_candidates*1e9, N_pores_candidates, np.ma.masked_invalid(values),
        cmap=cmap, shading="nearest", vmin=vmin, vmax=vmax)
    plt.colorbar(mesh, ax=ax, label=label)

    ax.axvline(r_enzyme*1e9, color="black", linestyle="--", lw=1, label="Enzyme radius")
    ax.axvline(r_NADH_lit*1e9, color="orange", linestyle=":", lw=1.5, label="NADH radius")

    if selected is not None:
        ax.plot(selected["r_pore"]*1e9, selected["N_pores"], marker="*", color="red",
                ms=16, mec="k", linestyle="none", label="Selected design")

    ax.set_xlabel("Pore Radius (nm)")
    ax.set_ylabel("Number of Pores")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)

    return ax


# Production as a percentage of the best feasible design, with at least a 1% colour
# span so that differences at solver-tolerance level do not look like structure.
def relative_production(product):

    relative = 100 * product / np.nanmax(product)
    vmin = min(np.nanmin(relative), 99.0)

    return relative, vmin


def run_section19():

    evaluations = {
        scenario: evaluate_pore_designs(scenario) for scenario in SCENARIOS}

    selected = select_pore_design(evaluations)
    i, j = selected["index"]

    # Confirm the selected design with the radial model in both scenarios.
    confirmation = {}
    for scenario in SCENARIOS:
        params = nominal_parameters(
            **SCENARIOS[scenario], r_pore=float(selected["r_pore"]),
            N_pores=float(selected["N_pores"]))
        radial = simulate_cycles(params, "radial")["P_cum"][-1]
        mixed = evaluations[scenario]["product"][i, j]
        confirmation[scenario] = {"radial": radial, "mixed": mixed,
                                  "rel_diff": abs(radial - mixed) / radial}

    baseline_design = {}
    for scenario in SCENARIOS:
        baseline_design[scenario] = cumulative_product(
            nominal_parameters(**SCENARIOS[scenario]), "radial")

    feasible = evaluations["Baseline"]["feasible"]

    print("\nPORE DESIGN OPTIMIZATION")
    print(f"Candidates: {feasible.size}, feasible: {feasible.sum()} "
          f"(open area <= {porosity_max_structural*100:.0f}%, pore radius > NADH radius {r_NADH_lit*1e9:.2f} nm)")
    for scenario, ev in evaluations.items():
        product = ev["product"]
        print(f"{scenario}: cumulative product {np.nanmin(product):.6e} to {np.nanmax(product):.6e} mol "
              f"(spread {(np.nanmax(product) - np.nanmin(product))/np.nanmax(product)*100:.4f}%), "
              f"retention {np.nanmin(ev['retention']):.4f} to {np.nanmax(ev['retention']):.4f}")
    print(f"Equivalent designs (within {near_optimal_tol*100:.1f}% in every scenario, "
          f"retention >= {retention_min:.2f}): {selected['n_equivalent']}, "
          f"of which {selected['n_full_retention']} lose the least enzyme")
    print(f"Selected design: pore radius {selected['r_pore']*1e9:.2f} nm, {selected['N_pores']} pores, "
          f"open area {evaluations['Baseline']['porosity'][i, j]*100:.2f}%, "
          f"substrate permeability {evaluations['Baseline']['permeability'][i, j]:.3e} m/s")
    for scenario, conf in confirmation.items():
        change = (conf["radial"] - baseline_design[scenario]) / baseline_design[scenario]
        print(f"{scenario}: selected {conf['radial']:.6e} mol (radial check; mixed differs by "
              f"{conf['rel_diff']*100:.2e}%), literature PC design {baseline_design[scenario]:.6e} mol "
              f"({change*100:+.4f}%)")

    # Figures 23 and 24: Cumulative product heatmaps.
    for scenario, ev in evaluations.items():
        relative, vmin = relative_production(ev["product"])
        pore_heatmap(relative, f"Cumulative Product by Pore Design ({scenario})",
                     "Cumulative product (% of best design)", selected, vmin=vmin, vmax=100)
        plt.tight_layout()

    # Figure 25: Enzyme retention heatmap in the degradation scenario.
    pore_heatmap(evaluations["Degradation"]["retention"]*100,
                 "Enzyme Retention by Pore Design (Degradation)",
                 f"Enzyme retained after {N_cycles} cycles (%)", selected,
                 vmin=min(np.nanmin(evaluations["Degradation"]["retention"])*100, 99.0), vmax=100)
    plt.tight_layout()
    save_figures()

    return {
        "evaluations": evaluations,
        "selected": selected,
        "confirmation": confirmation,
        "baseline_design": baseline_design}

# %% [markdown]
# ## Section 20: Final Figures and Results
#
# `run_section20` takes the results of Sections 17-19 (or recomputes them), runs
# the verification checks, draws the final figures and writes the numerical
# results, references, parameter table, assumptions and limitations to a
# `results` folder next to the `figures` folder. `run_part3` runs Sections 17-20
# in order. Everything uses the literature baseline of Section 17 except the
# checks that compare with Sections 1-16.

# %%
import csv
import json

RESULTS_DIR = os.path.join(os.path.dirname(FIGURE_DIR), "results")

T_curve = np.linspace(298.15, 338.15, 17)          # Temperatures for the performance curves [K]
Ed_curve_cases = [60.0e3, 100.0e3, 140.0e3]        # Deactivation activation energies [J/mol]

MODEL_ASSUMPTIONS = [
    "Stirred batch reactor with a uniform bulk liquid; no pressure drop (Section 1).",
    "Single-substrate Michaelis-Menten kinetics in acetoin with excess NADH; no reversibility "
    "or product inhibition (the Section 11 rate law is not used yet).",
    "Encapsulated AdhD uses the procapsid constants measured in vivo at 50 C (Patterson2012); the free "
    "enzyme uses the free AdhD-SP constants. Both are treated as intrinsic, because shell transport "
    "cannot explain the difference between them (Section 17).",
    "kcat scales with temperature from 50 C through an Arrhenius law with an assumed Ea; kd scales from "
    "its 100 C value (half-life 130 min, Machielsen2006) with an assumed Ed.",
    "Procapsid geometry, loading and functional pore radius from Selivanovitch2021; shell thickness "
    "(4 nm) and tortuosity (1.5) assumed.",
    "Product leaves the lumen immediately (Section 9); substrate crosses the shell by hindered "
    "diffusion in cylindrical pores (Renkin equation, Section 5).",
    "External film from the Ranz-Marshall correlation with a turbulence-based particle velocity "
    "(Section 10); stagnant film (Sh = 2) for the cuvette assays.",
    "Fresh bulk substrate (10 mM) at the start of every cycle; substrate left in the lumens carries "
    "over (radial model only).",
    "Deactivation acts between cycles, blockage depends on the product exposure of the previous "
    "cycle, and leaching acts at each wash (Sections 13-15)."]

MODEL_LIMITATIONS = [
    "The literature gives fitted Michaelis-Menten constants, not raw rates or progress curves, so the "
    "model is fitted to constants; digitized rate points (data/initial_rates.csv) would allow a proper fit.",
    "The 50 C assay temperature for the Patterson2012 constants is taken from the group's protocol and "
    "should be confirmed in the paper's Methods; the Sharma2020 values are as quoted secondarily.",
    "The encapsulated data bound the shell permeability only from below; the geometry estimate is far "
    "above the bound, so pore geometry, mixing and blockage do not affect production at the baseline.",
    "Expanded-shell and wiffleball kinetic constants were not extracted; their predictions use the "
    "procapsid constants.",
    "Cofactor transport and the reversible two-substrate kinetics of Section 11 are not coupled to the "
    "reactor models, although the NADH Km (65 uM, Patterson2012) is close to typical assay levels; NADH "
    "enters only as a pore-size constraint.",
    "No activation energies are reported for AdhD; temperature effects rest on assumed Ea and Ed and on "
    "a single half-life measured at 100 C.",
    "No repeated-batch, leaching or fouling data exist for AdhD-P22; blockage and leaching remain "
    "scenario parameters, and leaching is zero whenever the enzyme is larger than the pores or tethered.",
    "Deactivation acts only between cycles, so each batch, including the first at a high temperature, "
    "runs at the activity it starts with.",
    "Acetoin diffusivity is not measured; an isopropanol value bounds it from above.",
    "Electrostatic interactions between solutes and the shell are neglected."]


# Verification of the numerical models against analytical limits, each other and
# the Section 16 checks.
def verification_results():

    checks = {}

    for test in (test_mesh_convergence, test_tolerance_convergence, test_mass_balance_and_limits):
        try:
            test()
            checks[test.__name__] = "passed"
        except AssertionError as error:
            checks[test.__name__] = f"FAILED {error}"

    # Free-enzyme ODE against the integrated Michaelis-Menten equation:
    # t = (C0 - C)/Vmax + (Km/Vmax)*ln(C0/C).
    free = free_reference()
    C_free = free.y[0]
    t_analytic = (C_S0 - C_free) / Vmax_free + (Km / Vmax_free) * np.log(C_S0 / C_free)
    checks["free_vs_integrated_MM_max_time_error_s"] = np.max(np.abs(t_analytic - free.t))

    # Steady radial model against the well-mixed shell model.
    for label, permeability in (("test", P_shell), ("geometry", P_shell_S)):
        checks[f"steady_radial_vs_mixed_rel_diff_{label}"] = compare_steady_models(
            C_S0, permeability)[2]

    # Mass conservation in the radial batch model.
    checks["radial_mass_balance_max_rel_error"] = np.max(
        solve_lumen_batch(P_shell)["conservation_error"])

    # simulate_cycles (radial) with the Section 1 values against Section 15.
    reference = run_repeated_batches()
    radial = simulate_cycles(section1_parameters(), "radial")
    checks["simulate_cycles_vs_section15_rel_diff"] = np.max(
        np.abs(radial["P_cum"] - reference["P_cum"]) / reference["P_cum"])

    # Quasi-steady (mixed) against radial cycles for the literature scenarios.
    for scenario, overrides in SCENARIOS.items():
        params = nominal_parameters(**overrides)
        mixed_value = cumulative_product(params, "mixed")
        radial_value = cumulative_product(params, "radial")
        checks[f"mixed_vs_radial_rel_diff_{scenario}"] = abs(mixed_value - radial_value) / radial_value

    # The apparent-constant routine returns the intrinsic constants when the shell is fully open.
    app = apparent_constants(0.097, 1.23, 1.0e3, (0.1, 100.0))
    checks["apparent_constants_open_shell_rel_error"] = np.max(np.abs(app / np.array([0.097, 1.23]) - 1))

    # Mesh convergence of the radial batch conversion.
    cells = np.array([10, 25, 50, 100, 200])
    X_cells = np.array([
        solve_lumen_batch(P_shell, grid=build_radial_grid(R_inner, n))["X"][-1] for n in cells])

    return checks, {
        "cells": cells,
        "X_cells": X_cells,
        "t_free": free.t,
        "C_free": C_free,
        "t_analytic": t_analytic}


# Cumulative product over N_cycles versus temperature for several deactivation activation energies.
def temperature_performance():

    return {
        Ed_value: np.array([
            cumulative_product(nominal_parameters(T=float(T_value), Ed=Ed_value))
            for T_value in T_curve])
        for Ed_value in Ed_curve_cases}


# Free AdhD-SP batch with the same enzyme inventory as the shells (literature constants).
def free_literature_batch(datasets):

    C_E_total = N_shells * (PARAMETERS["N_enzyme"][0] / N_A) / V_reactor

    return solve_free_batch(
        C_S0, C_P0, datasets["free"]["kcat"][0] * C_E_total, datasets["free"]["Km"][0], t_eval)


# Conversion versus time in one batch for a parameter set.
def batch_conversion_curve(params, model="mixed"):

    props = shell_properties(params)
    kcat_T = params["kcat"] * np.exp(
        -(params["Ea"] / R_gas) * (1.0 / params["T"] - 1.0 / params["T_kcat_ref"]))
    Vmax_value = kcat_T * (params["N_enzyme"] / N_A) / props["volume"]

    if model == "radial":
        scale = props["area"] / A_shell
        res = solve_lumen_batch(
            props["P_S"] * scale, kL=props["kL"] * scale,
            grid=build_radial_grid(props["R_inner"], N_cells),
            D=params["D_S"], Vmax=Vmax_value, Km=params["Km"])
        return res["X"]

    solution = solve_ivp(
        encapsulated_batch, t_span, [C_S0, C_P0],
        args=(combined_permeability(props["P_S"], props["kL"]), props["area"], props["volume"],
              Vmax_value, params["Km"], N_shells, V_reactor),
        method="RK45", t_eval=t_eval, rtol=rtol, atol=atol)

    return conversion(C_S0, solution.y[0])


# Convert NumPy values and containers to plain Python for JSON (non-finite -> None).
def to_builtin(value):

    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]

    if isinstance(value, np.ndarray):
        return to_builtin(value.tolist())

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if isinstance(value, (np.integer, int)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None

    return value


def write_csv(name, header, rows):

    with open(os.path.join(RESULTS_DIR, name), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


# Markdown record of the sources, parameters, Section 1 changes, verification,
# assumptions and limitations.
def model_notes(r17, checks):

    lines = ["# Enzyme Shells: Model Notes", ""]

    lines += ["## Kinetic data", "",
              "| System | kcat (1/s) | Km (mM) | Origin | Source |", "|---|---|---|---|---|"]
    for data in r17["datasets"].values():
        kcat_text = "-" if data["kcat"][0] is None else (
            f"{data['kcat'][0]:.3g}" + (f" ± {data['kcat'][1]:.2g}" if data["kcat"][1] else ""))
        Km_text = f"{data['Km'][0]:.3g}" + (f" ± {data['Km'][1]:.2g}" if data["Km"][1] else "")
        lines.append(f"| {data['label']} | {kcat_text} | {Km_text} | {data['origin']} | {data['source']} |")

    lines += ["", "## Parameters", "",
              "| Parameter | Nominal | Low | High | Units | Source |",
              "|---|---|---|---|---|---|"]
    for name, (nominal, low, high, units, source, _) in PARAMETERS.items():
        lines.append(f"| {PARAMETER_LABELS[name]} | {nominal:.4g} | {low:.4g} | "
                     f"{high:.4g} | {units} | {source} |")

    lines += ["", "## Results from the literature data", "",
              f"- Shell transport alone cannot reproduce the encapsulated constants "
              f"(minimum chi-square {r17['transport_only']['PC_in_vivo']['chi2_min']:.4g} for PC in vivo).",
              f"- Procapsid permeability lower bound: {r17['P_bound']:.3e} m/s "
              f"(conservative {r17['P_bound_conservative']:.3e} m/s); geometry estimate "
              f"{r17['P_geometry']:.3e} m/s.",
              f"- Free AdhD-SP Km vs native AdhD Km: {r17['z_native']:+.2f} SE."]

    lines += ["", "## Section 1 values changed by the literature", "",
              "| Quantity | Section 1 | Literature | Source |", "|---|---|---|---|"]
    for quantity, old, new, source in r17["comparison"]:
        lines.append(f"| {quantity} | {old} | {new} | {source} |")

    lines += ["", "## Verification", ""]
    for name, value in checks.items():
        text = value if isinstance(value, str) else f"{value:.3e}"
        lines.append(f"- {name}: {text}")

    lines += ["", "## Assumptions", ""] + [f"- {item}" for item in MODEL_ASSUMPTIONS]
    lines += ["", "## Limitations", ""] + [f"- {item}" for item in MODEL_LIMITATIONS]
    lines += ["", "## References", ""] + [f"- {key}: {text}" for key, text in REFERENCES.items()]

    with open(os.path.join(RESULTS_DIR, "model_notes.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")


def run_section20(r17=None, r18=None, r19=None):

    if r17 is None:
        r17 = run_section17()
    if r18 is None:
        r18 = run_section18()
    if r19 is None:
        r19 = run_section19()

    datasets = r17["datasets"]
    P_bound = r17["P_bound"]

    checks, verification = verification_results()
    temperature = temperature_performance()

    base = nominal_parameters()
    base_props = shell_properties(base)
    in_vitro = nominal_parameters(kcat=datasets["in_vitro"]["kcat"][0], Km=datasets["in_vitro"]["Km"][0])

    selected = r19["selected"]
    selected_degradation = nominal_parameters(
        **SCENARIOS["Degradation"], r_pore=float(selected["r_pore"]), N_pores=float(selected["N_pores"]))

    cycle_cases = {
        "PC, literature baseline": simulate_cycles(base, "radial"),
        "PC, in-vitro kinetics": simulate_cycles(in_vitro, "radial"),
        "PC, degradation": simulate_cycles(nominal_parameters(**SCENARIOS["Degradation"]), "radial"),
        "Selected pores, degradation": simulate_cycles(selected_degradation, "radial")}

    free = free_literature_batch(datasets)
    free_single = (free.y[1][-1] - C_P0) * V_reactor

    cycles = np.arange(1, N_cycles + 1)

    print("\nVERIFICATION")
    for name, value in checks.items():
        print(f"{name}: {value if isinstance(value, str) else f'{value:.3e}'}")

    print("\nTEMPERATURE PERFORMANCE (cumulative product over cycles)")
    for Ed_value, curve in temperature.items():
        k = np.argmax(curve)
        print(f"Ed = {Ed_value/1e3:.0f} kJ/mol: best {T_curve[k] - 273.15:.1f} C, {curve[k]:.4e} mol "
              f"(50 C: {np.interp(T_assay, T_curve, curve):.4e} mol)")

    print("\nREPEATED-BATCH SUMMARY (radial model)")
    print(f"Free AdhD-SP, one batch with the same enzyme inventory: {free_single:.4e} mol "
          f"(conversion {conversion(C_S0, free.y[0][-1])*100:.3f}%)")
    for label, case in cycle_cases.items():
        beyond = np.nonzero(case["P_cum"] >= free_single)[0]
        breakeven = f"overtakes single-use free enzyme in cycle {beyond[0] + 1}" if beyond.size else \
            f"does not overtake single-use free enzyme in {N_cycles} cycles"
        print(f"{label}: cumulative {case['P_cum'][-1]:.4e} mol, first-cycle conversion "
              f"{case['X'][0]*100:.3f}%, final activity {case['act'][-1]:.4f}, "
              f"final open pores {case['f_open'][-1]:.4f}, final retention {case['f_ret'][-1]:.4f}; {breakeven}")

    # Figure 26: Free and encapsulated AdhD over one batch.
    plt.figure(figsize=(8, 5))
    plt.plot(t_eval/60, conversion(C_S0, free.y[0])*100, label="Free AdhD-SP")
    plt.plot(t_eval/60, batch_conversion_curve(base, "radial")*100,
             label=f"PC, geometry permeability ({base_props['P_S']:.1e} m/s)")
    plt.plot(t_eval/60, batch_conversion_curve(nominal_parameters(P_lumped=P_MCP_optimal))*100, "--",
             label=f"PC, Pdu MCP permeability ({P_MCP_optimal:.0e} m/s)")
    plt.plot(t_eval/60, batch_conversion_curve(nominal_parameters(P_lumped=P_bound))*100, ":",
             label=f"PC, permeability at data bound ({P_bound:.1e} m/s)")
    plt.plot(t_eval/60, batch_conversion_curve(in_vitro, "radial")*100, "-.", label="In-vitro shell kinetics")
    plt.xlabel("Time (min)")
    plt.ylabel("Acetoin Conversion (%)")
    plt.title("Free vs. Encapsulated AdhD: One Batch at 50 C")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 27: Analytical and numerical verification.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    step = max(len(verification["t_free"]) // 20, 1)
    axes[0].plot(verification["t_free"]/60, verification["C_free"], label="Numerical (BDF)")
    axes[0].plot(verification["t_analytic"][::step]/60, verification["C_free"][::step], "o",
                 ms=4, label="Integrated Michaelis-Menten")
    axes[0].set_xlabel("Time (min)")
    axes[0].set_ylabel("Substrate Concentration (mM)")
    axes[0].set_title("Verification: Free-Enzyme Model vs. Analytical Solution")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    X_ref = verification["X_cells"][-1]
    change = np.abs(verification["X_cells"][:-1] - X_ref) / X_ref
    axes[1].loglog(verification["cells"][:-1], np.maximum(change, 1e-16), "o-",
                   label="Conversion after one batch")
    axes[1].axhline(rtol, linestyle="--", color="grey", label="Solver relative tolerance")
    axes[1].set_xlabel("Number of Radial Cells")
    axes[1].set_ylabel(f"Relative Difference from {verification['cells'][-1]} Cells")
    axes[1].set_title("Mesh Convergence of Batch Conversion")
    axes[1].legend()
    axes[1].grid(alpha=0.3, which="both")
    plt.tight_layout()

    # Figure 28: Steady radial profiles for the literature procapsid.
    grid_lit = build_radial_grid(base_props["R_inner"], N_cells)
    scale = base_props["area"] / A_shell
    plt.figure(figsize=(8, 5))
    for label, permeability, style in (
            ("Data bound", P_bound, "-"), ("10 x data bound", 10*P_bound, "-"),
            ("Pdu MCP optimum", P_MCP_optimal, "-"), ("Geometry estimate", base_props["P_S"], "--")):
        C_profile, eta_profile = steady_lumen_profile(
            C_S0, permeability * scale, grid=grid_lit, D=base["D_S"],
            Vmax=base_props["Vmax"], Km=base["Km"])
        plt.plot(grid_lit["r_cell"]/base_props["R_inner"], C_profile/C_S0, style,
                 label=f"{label}, {permeability:.1e} m/s (eta = {eta_profile:.4f})")
    plt.xlabel("Dimensionless Radius r / R_inner")
    plt.ylabel("Internal / Bulk Acetoin Concentration")
    plt.title("Steady Radial Acetoin Profiles in the Procapsid")
    plt.ylim(0, 1.05)
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 29: Effectiveness factor versus Thiele modulus and Damkohler number.
    phi_base = thiele_modulus(base_props["R_inner"], base_props["Vmax"], base["Km"], base["D_S"])
    phi_values = np.logspace(-5, 3, N_sweep)
    P_values = np.logspace(np.log10(P_shell_min / 10), np.log10(P_shell_max), N_sweep)
    eta_values = np.array([
        shell_state(C_S0, P, base_props["area"], base_props["volume"], base_props["Vmax"], base["Km"])["eta"]
        for P in P_values])
    Da_values = np.array([
        damkohler_number(base_props["Vmax"], base["Km"], base_props["volume"], P, base_props["area"])
        for P in P_values])
    order = np.argsort(Da_values)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].semilogx(phi_values, [spherical_effectiveness(p) for p in phi_values],
                     label="First-order sphere")
    axes[0].axvline(phi_base, linestyle="--", color="k", label=f"Procapsid ({phi_base:.1e})")
    axes[0].set_xlabel("Thiele Modulus")
    axes[0].set_ylabel("Internal Effectiveness Factor")
    axes[0].set_title("Effectiveness Factor vs. Thiele Modulus and Damkohler Number")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].semilogx(Da_values[order], eta_values[order], label="Michaelis-Menten shell (10 mM)")
    axes[1].semilogx(Da_values[order], first_order_shell_effectiveness(Da_values[order]),
                     "--", label="First-order limit")
    for label, permeability, style in (
            ("Data bound", P_bound, ":"), ("Pdu MCP", P_MCP_optimal, "-."),
            ("Geometry", base_props["P_S"], "--")):
        Da_mark = damkohler_number(base_props["Vmax"], base["Km"], base_props["volume"],
                                   permeability, base_props["area"])
        axes[1].axvline(Da_mark, linestyle=style, color="grey", label=f"{label} ({Da_mark:.1e})")
    axes[1].set_xlabel("Shell Damkohler Number")
    axes[1].set_ylabel("Shell Effectiveness Factor")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()

    # Figure 30: Temperature-dependent performance.
    plt.figure(figsize=(8, 5))
    for Ed_value, curve in temperature.items():
        plt.plot(T_curve - 273.15, curve*1e3, "o-", ms=3, label=f"Ed = {Ed_value/1e3:.0f} kJ/mol")
    plt.axvline(T_assay - 273.15, linestyle=":", color="grey", label="Assay temperature")
    plt.xlabel("Temperature (C)")
    plt.ylabel(f"Cumulative Product After {N_cycles} Batches (mmol)")
    plt.title("Temperature-Dependent Repeated-Batch Performance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 31: Activity, conversion and yield versus cycle number.
    styles = ["o-", "s--", "^:", "d-."]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for style, (label, case) in zip(styles, cycle_cases.items()):
        axes[0].plot(cycles, case["act"], style, ms=5, label=label)
        axes[1].plot(cycles, case["X"]*100, style, ms=5, label=label)
        axes[2].plot(cycles, case["Y"]*100, style, ms=5, label=label)
    for ax, ylabel, title in zip(
            axes, ["Relative Activity at Cycle Start", "Conversion (%)", "Yield (%)"],
            ["Enzyme Activity, Conversion and Yield per Cycle", "Conversion per Cycle", "Yield per Cycle"]):
        ax.set_xlabel("Cycle Number")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    plt.tight_layout()

    # Figure 32: Cumulative product versus cycle number.
    plt.figure(figsize=(8, 5))
    for style, (label, case) in zip(styles, cycle_cases.items()):
        plt.plot(cycles, case["P_cum"]*1e3, style, ms=5, label=label)
    plt.plot(cycles, np.full(N_cycles, free_single*1e3), "k--", label="Free AdhD-SP, single use")
    plt.xlabel("Cycle Number")
    plt.ylabel("Cumulative Product (mmol)")
    plt.title("Cumulative Product Formation")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Figure 33: Parameter sensitivity ranking (Sobol total index and OAT swing).
    sobol = r18["sobol"]
    swing = {row["name"]: row["swing"] for row in r18["oat"]}
    rank = np.argsort(sobol["ST"])
    names = [sobol["names"][i] for i in rank]
    y = np.arange(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    axes[0].barh(y, sobol["ST"][rank],
                 xerr=[np.clip(sobol["ST"][rank] - sobol["ST_ci"][0, rank], 0, None),
                       np.clip(sobol["ST_ci"][1, rank] - sobol["ST"][rank], 0, None)],
                 capsize=3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([PARAMETER_LABELS[n] for n in names])
    axes[0].set_xlabel("Sobol Total Index")
    axes[0].set_title("Parameter Sensitivity Ranking")
    axes[0].grid(alpha=0.3, axis="x")
    axes[1].barh(y, [swing[n]*100 for n in names], color="tab:orange")
    axes[1].set_xlabel("One-at-a-Time Swing (%)")
    axes[1].set_title("One-at-a-Time Swing")
    axes[1].grid(alpha=0.3, axis="x")
    plt.tight_layout()

    # Figure 34: Optimal pore design heatmaps.
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, (scenario, ev) in zip(axes, r19["evaluations"].items()):
        relative, vmin = relative_production(ev["product"])
        pore_heatmap(relative, f"Optimal Pore Design ({scenario})",
                     "Cumulative product (% of best design)", selected,
                     vmin=vmin, vmax=100, ax=ax)
    plt.tight_layout()
    save_figures()

    # Export numerical results.
    os.makedirs(RESULTS_DIR, exist_ok=True)

    i, j = selected["index"]
    summary = {
        "literature_kinetics": {k: {"kcat": v["kcat"], "Km": v["Km"], "origin": v["origin"],
                                    "source": v["source"]} for k, v in datasets.items()},
        "transport_only_test": {s: {"chi2_min": r17["transport_only"][s]["chi2_min"],
                                    "p_value": r17["transport_only"][s]["p_value"]}
                                for s in ("PC_in_vivo", "in_vitro")},
        "permeability": {"lower_bound": P_bound, "lower_bound_conservative": r17["P_bound_conservative"],
                         "geometry": r17["P_geometry"], "critical": base_props["P_critical"]},
        "intrinsic_constants_at_geometry_P": r17["intrinsic_geometry"],
        "native_vs_free_Km_z": r17["z_native"],
        "morphologies": r17["morphologies"],
        "verification": checks,
        "baseline": {"thiele_modulus": phi_base, "damkohler_geometry": base_props["Da"],
                     "free_single_use_mol": free_single},
        "repeated_batch": {label: {"P_cum_mol": case["P_cum"][-1], "first_conversion": case["X"][0],
                                   "final_activity": case["act"][-1], "final_retention": case["f_ret"][-1]}
                           for label, case in cycle_cases.items()},
        "sensitivity": {
            "oat_ranking": [row["name"] for row in r18["oat"]],
            "sobol_ranking": [sobol["names"][k] for k in np.argsort(sobol["ST"])[::-1]],
            "sobol_runs": sobol["n_runs"]},
        "pore_design": {
            "r_pore_m": selected["r_pore"],
            "N_pores": selected["N_pores"],
            "porosity": r19["evaluations"]["Baseline"]["porosity"][i, j],
            "substrate_permeability": r19["evaluations"]["Baseline"]["permeability"][i, j],
            "n_equivalent_designs": selected["n_equivalent"],
            "confirmation": r19["confirmation"]},
        "temperature": {"T_K": T_curve, "Ed_cases": Ed_curve_cases,
                        "P_cum_mol": [temperature[k] for k in Ed_curve_cases]}}

    with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as handle:
        json.dump(to_builtin(summary), handle, indent=2)

    write_csv("literature_kinetics.csv",
              ["system", "label", "kcat_per_s", "kcat_se", "Km_mM", "Km_se", "origin", "source"],
              [[k, v["label"], v["kcat"][0], v["kcat"][1], v["Km"][0], v["Km"][1], v["origin"], v["source"]]
               for k, v in datasets.items()])

    write_csv("morphologies.csv",
              ["morphology", "pore_estimate", "pore_radius_nm", "P_acetoin_m_s", "P_NADH_m_s",
               "P_critical_m_s", "Da_acetoin", "Da_NADH", "eta", "kinetics"],
              [[r["name"], r["estimate"], r["pore_radius"]*1e9, r["P_S"], r["P_NADH"], r["P_critical"],
                r["Da_S"], r["Da_NADH"], r["eta"], r["kinetics"]] for r in r17["morphologies"]])

    write_csv("cycles.csv",
              ["case", "cycle", "activity", "f_open", "f_retained", "conversion", "yield", "P_cum_mol"],
              [[label, c, case["act"][c-1], case["f_open"][c-1], case["f_ret"][c-1],
                case["X"][c-1], case["Y"][c-1], case["P_cum"][c-1]]
               for label, case in cycle_cases.items() for c in cycles])

    oat = {row["name"]: row for row in r18["oat"]}
    write_csv("sensitivity.csv",
              ["parameter", "low", "high", "oat_change_low", "oat_change_high", "oat_swing",
               "S1", "S1_low", "S1_high", "ST", "ST_low", "ST_high"],
              [[n, oat[n]["low"], oat[n]["high"], oat[n]["change_low"], oat[n]["change_high"],
                oat[n]["swing"], sobol["S1"][k], *sobol["S1_ci"][:, k], sobol["ST"][k],
                *sobol["ST_ci"][:, k]]
               for k, n in enumerate(sobol["names"])])

    ev_base, ev_deg = r19["evaluations"]["Baseline"], r19["evaluations"]["Degradation"]
    write_csv("pore_designs.csv",
              ["r_pore_nm", "N_pores", "porosity", "feasible", "P_S_m_s",
               "P_cum_baseline_mol", "P_cum_degradation_mol",
               "retention_baseline", "retention_degradation"],
              [[r_pore_candidates[b]*1e9, N_pores_candidates[a], ev_base["porosity"][a, b],
                ev_base["feasible"][a, b], ev_base["permeability"][a, b],
                ev_base["product"][a, b], ev_deg["product"][a, b],
                ev_base["retention"][a, b], ev_deg["retention"][a, b]]
               for a in range(N_pores_candidates.size) for b in range(r_pore_candidates.size)])

    write_csv("temperature.csv",
              ["T_K"] + [f"P_cum_mol_Ed_{k/1e3:.0f}kJ" for k in Ed_curve_cases],
              [[T_curve[a]] + [temperature[k][a] for k in Ed_curve_cases] for a in range(T_curve.size)])

    model_notes(r17, checks)
    print(f"Results saved to: {RESULTS_DIR}")

    return {
        "verification": checks,
        "temperature": temperature,
        "cycle_cases": cycle_cases,
        "free_single_use": free_single,
        "summary": summary}


# Run all Part 3 analysis sections in order.
def run_part3():

    r17 = run_section17()
    r18 = run_section18()
    r19 = run_section19()

    return {
        "section17": r17,
        "section18": r18,
        "section19": r19,
        "section20": run_section20(r17, r18, r19)}

# %% [markdown]
# ## Run

# %%
if __name__ == "__main__":

    results_part1 = run_part1()
    results_part2 = run_part2()
    results_part3 = run_part3()
