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

# %%
# Collect experimental data and kinetic parameters from literature.
# Establish parameter uncertainty ranges.
# Define experimental and predicted responses.
# Calculate the residuals between experimental and predicted results.
# Perform parameter estimation using scipy.optimize.least_squares.
# Evaluate parameter identifiability.
# Compare free and encapsulated enzyme kinetics.
# Compare different P22 shell morphologies.
# Validate the model using independent experimental data.
# Treat parameters without sufficient experimental data as uncertain scenario variables.


# %% [markdown]
# ## Section 18: Sensitivity Analysis

# %%
# Establish lower and upper bounds for uncertain parameters.
# Investigate sensitivity to pore radius, pore number and shell radius.
# Investigate sensitivity to enzyme loading and molecular diffusivity.
# Investigate sensitivity to shell permeability and tortuosity.
# Investigate sensitivity to mixing rate and temperature.
# Investigate sensitivity to enzyme deactivation, leaching and pore blockage.
# Perform one-at-a-time sensitivity analysis.
# Perform global Sobol sensitivity analysis if feasible.
# Rank parameters according to their influence on model outputs.
# Avoid independently varying parameters that are mathematically dependent unless justified.


# %% [markdown]
# ## Section 19: Pore Design Optimization

# %%
# Establish a range of candidate pore radii and pore numbers.
# Construct a two-dimensional parameter grid.
# Reject geometries that violate pore-area or structural constraints.
# Simulate repeated-batch operation for each feasible pore design.
# Calculate cumulative product formation and enzyme retention.
# Identify the optimal feasible pore design.
# Generate a heatmap of cumulative product formation versus pore radius and pore number.


# %% [markdown]
# ## Section 20: Final Figures and Results

# %%
# Compile free-enzyme and encapsulated enzyme kinetic results.
# Compile analytical and numerical verification results.
# Generate radial concentration profiles.
# Generate effectiveness factor versus Thiele modulus and Damkohler number.
# Generate temperature-dependent performance curves.
# Generate activity, conversion and yield versus cycle number.
# Generate cumulative product formation versus cycle number.
# Generate parameter sensitivity rankings.
# Generate the optimal pore design heatmap.
# Export numerical results and figures.
# Document model assumptions, parameter sources and limitations.


# %% [markdown]
# ## Run

# %%
if __name__ == "__main__":

    results_part1 = run_part1()
    # results_part2 = run_part2()
    # results_part3 = run_part3()
