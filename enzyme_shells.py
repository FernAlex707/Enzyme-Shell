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
#
# Free vs P22-encapsulated AdhD, ethanol oxidation, stirred batch reactor with enzyme reuse:
#
#   Ethanol + NAD+ <--> Acetaldehyde + NADH + H+            (reversible, pH 8.8)
#
# Process: each batch runs for t_batch, the enzyme (free, or in shells) is washed, separated
# and reused in the next batch with fresh substrate and cofactor. Both systems carry the SAME
# enzyme inventory and follow the SAME protocol. They differ only in (i) kinetic parameters,
# (ii) thermal deactivation, (iii) enzyme retention per wash, and (iv) the shell's transport
# resistance.

# %%
# Overall reaction: Ethanol + NAD+ <--> Acetaldehyde + NADH + H+
# S = Substrate (ethanol)
# P = Product (acetaldehyde)
# NAD = Oxidized cofactor
# NADH = Reduced cofactor

import os
import re
import csv
import sys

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
from scipy.optimize import brentq
from scipy.stats import qmc
from scipy.sparse import diags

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


def write_csv(name, header, rows):

    os.makedirs(FIGURE_DIR, exist_ok=True)
    with open(os.path.join(FIGURE_DIR, name + ".csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 110})


# %% [markdown]
# # Part 1

# %% [markdown]
# ## Section 1: Initial Conditions and Model Parameters
#
# No publication reports AdhD kinetics for ethanol, free or encapsulated, so the ethanol
# constants are derived from published AdhD data (Machielsen et al. 2006, Appl. Environ.
# Microbiol. 72:233-238):
# - kcat(2,3-butanediol, 70 C, pH 8.8) = (kcat/Km = 0.7 1/(s mM)) x (Km = 86.8 mM) = 60.8 1/s
# - kcat(ethanol, 70 C) = 60.8 x relative activity of primary alcohols (0.01; 1-butanol, 1-pentanol)
# - Ea = from the rates at 30 C (6.3 U/mg) and 100 C (38.1 U/mg) -> 24.2 kJ/mol
# - Km(NAD+) = 0.6 mM, Km(NADH) = 0.097 mM
# - K' = Keq/[H+], Keq = 1e-11 M -> K' = 6.3e-3 at pH 8.8
# - Encapsulated enzyme: shell_kcat_ratio = kcat,enc/kcat,free = 0.097/0.77 = 0.126 and
#   shell_km_ratio = 1.23/6.23 = 0.197 (Patterson et al. 2012, PC-AdhD vs free AdhD-SP, acetoin
#   reduction). A study of NADH-dendrimer oxidation reports no change of kcat on encapsulation
#   (shell ratio = 1); shell ratio = 1 is therefore carried as the upper bound.
#
# Estimates (no literature value): ethanol Km (proxy 86.8 mM), acetaldehyde Km (5 mM),
# the relative activity for ethanol itself, Ed, thermal stability enhancement factor
# (baseline 10), free-enzyme retention per wash (baseline 0.80; shells 1.0). The baseline
# values of these two favour encapsulation; Section 6 gives the break-even values.

# %%
R_GAS = 8.314                   # Universal gas constant [J/(mol*K)]
N_A = 6.02214076e23             # Avogadro's constant [molecules/mol]
V_R = 1.0e-3                    # Reactor bulk liquid volume [m^3]
N_CYC = 10                      # Number of repeated batch cycles [-]
MU = 8.90e-4                    # Water dynamic viscosity [Pa*s]
RHO = 997.0                     # Water density [kg/m^3]
NU = MU / RHO                   # Kinematic viscosity [m^2/s]

T_KREF = 343.15                 # Reference temperature of AdhD assays [K] (70 C)
KCAT_BD = 0.7 * 86.8            # 2,3-butanediol oxidation turnover at 70 C [1/s]
EA_LIT = np.log(38.1 / 6.3) * R_GAS / (1 / 303.15 - 1 / 373.15)  # Activation energy [J/mol]
REL_ACT_ETOH = 0.01             # Ethanol / 2,3-butanediol relative activity [-] (estimate)
KM_S_PROXY = 86.8               # Ethanol Michaelis constant proxy [mol/m^3] (estimate)
KM_N = 0.6                      # NAD+ Michaelis constant [mol/m^3]
KM_H = 0.097                    # NADH Michaelis constant [mol/m^3]
KM_P = 5.0                      # Acetaldehyde Michaelis constant [mol/m^3] (estimate)
KEQ_M = 1.0e-11                 # Thermodynamic equilibrium constant [M]
PH = 8.8                        # Operating pH [-]

SHELL_KCAT_REPORTED = 0.097 / 0.77   # Encapsulated / free kcat ratio [-]
SHELL_KM_REPORTED = 1.23 / 6.23      # Encapsulated / free Km ratio [-]
T_HALF = 373.15                 # Temperature of AdhD half-life measurement [K] (100 C)
KD_100 = np.log(2) / (130 * 60.0)    # Deactivation rate constant at 100 C [1/s] (half-life 130 min)
T_WB = 348.15                   # 75 C: shells convert to wiffleballs (not modelled above) [K]

r_S = 0.23e-9                   # Ethanol hydrodynamic radius [m]
r_NADH = 0.72e-9                # NAD(H) hydrodynamic radius [m]
r_enz = 3.0e-9                  # AdhD hydrodynamic radius [m]
D_NAD = 4.0e-10                 # NAD(H) diffusivity [m^2/s]
L_SHELL = 4.0e-9                # Shell wall thickness [m]
C_NAD0 = 10.0                   # Initial bulk NAD+ concentration [mol/m^3]

T_TANK = (4 * V_R / np.pi) ** (1 / 3)  # Stirred-tank diameter [m]
D_IMP = T_TANK / 3                     # Impeller diameter [m]
NP_IMP = 5.0                           # Impeller power number [-]

BASE = dict(
    T=323.15, pH=PH, t_batch=3600.0, C_S0=10.0, C_N0=10.0, N_shells=1.0e15,
    rel_act=REL_ACT_ETOH, Km_S=KM_S_PROXY, Km_P=KM_P, Ea=EA_LIT, Ed=100.0e3,
    shell_kcat_ratio=SHELL_KCAT_REPORTED, shell_km_ratio=SHELL_KM_REPORTED,
    gamma=10.0,                                    # thermal stability enhancement factor kd,free / kd,enc
    ret_free=0.80, ret_enc=1.0,                    # fraction of enzyme retained per wash
    N_enzyme=204, R_shell=29.0e-9, L_shell=L_SHELL, r_pore=1.25e-9, N_pores=60,
    tau=1.5, D_S=1.0e-9, N_rpm=300.0, P_scale=1.0)


def P_(**over):

    p = dict(BASE)
    unknown = set(over) - set(p)
    if unknown:
        raise KeyError(f"Unknown parameter(s): {unknown}")
    p.update(over)
    return p


def arrh(k_ref, E, T, T_ref):

    return k_ref * np.exp(-E / R_GAS * (1.0 / T - 1.0 / T_ref))


def kd_free(T, Ed):

    return arrh(KD_100, Ed, T, T_HALF)


def renkin(a, rp):

    lam = np.clip(a / rp, 0.0, 1.0)
    return np.clip((1 - lam) ** 2 * (1 - 2.1044 * lam + 2.089 * lam ** 3 - 0.948 * lam ** 5), 0.0, 1.0)


def film_kL(D, d, N_rpm):

    eps = NP_IMP * (N_rpm / 60.0) ** 3 * D_IMP ** 5 / V_R
    Re, Sc = (d * np.sqrt(eps / NU)) * d / NU, NU / D
    return (2.0 + 0.6 * np.sqrt(Re) * Sc ** (1 / 3)) * D / d


def K_apparent(pH):

    return KEQ_M / 10.0 ** (-np.asarray(pH, float))


# %% [markdown]
# ## Section 2: Shell Transport, Reversible Rate Law, and Exact Batch Solver

# %%
def shell_transport(p):

    R, L = p["R_shell"], p["L_shell"]
    area = 4 * np.pi * R ** 2
    vol = 4 / 3 * np.pi * (R - L) ** 3
    eps = np.round(p["N_pores"]) * p["r_pore"] ** 2 / (4 * R ** 2)

    def perm(D, a):
        P0 = D * eps * renkin(a, p["r_pore"]) / (p["tau"] * L) * p["P_scale"]
        kL = film_kL(D, 2 * R, p["N_rpm"])
        return 1.0 / (1.0 / np.maximum(P0, 1e-30) + 1.0 / kL), P0

    P_S, P_S0 = perm(p["D_S"], r_S)
    P_N, P_N0 = perm(D_NAD, r_NADH)
    return dict(area=area, vol=vol, eps=eps, P_S=P_S, P_N=P_N, P_S0=P_S0, P_N0=P_N0, P_P=P_S, P_H=P_N)


# Equilibrium extent from (S0 - x)*(N0 - x)*K = x^2 (positive root below min(S0, N0)).
def x_equilibrium(S0, N0, K):

    a, b, c = K - 1.0, -K * (S0 + N0), K * S0 * N0
    return (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)


# Net rate / Vmax of the reversible two-substrate rate law (Haldane-consistent).
def F_net(S, N, P, H, d):

    s, n = np.maximum(S, 0) / d["Ks"], np.maximum(N, 0) / d["Kn"]
    p, h = np.maximum(P, 0) / d["Kp"], np.maximum(H, 0) / d["Kh"]
    num = s * n - np.maximum(P, 0) * np.maximum(H, 0) / (d["Keq"] * d["Ks"] * d["Kn"])
    return num / ((1 + s) * (1 + n) + p + h + p * h)


# mode: 'free' (soluble enzyme) or 'enc' (enzyme inside shells).
def derive(p, mode):

    T = p["T"]
    E_tot = p["N_shells"] * p["N_enzyme"] / N_A
    kd = kd_free(T, p["Ed"])
    kc = KCAT_BD * p["rel_act"] * arrh(1.0, p["Ea"], T, T_KREF)
    d = dict(Kn=KM_N, Kh=KM_H, Kp=p["Km_P"], Keq=K_apparent(p["pH"]), S0=p["C_S0"], N0=p["C_N0"], mode=mode, tb=p["t_batch"])
    if mode == "free":
        d.update(Ks=p["Km_S"], Vp=kc * E_tot / V_R, kd=kd, ret=p["ret_free"] + 0.0 * T, om=None)
    elif mode == "enc":
        tr = shell_transport(p)
        omega = lambda Pm: V_R / (p["N_shells"] * Pm * tr["area"])
        d.update(Ks=p["Km_S"] * p["shell_km_ratio"], Vp=kc * p["shell_kcat_ratio"] * E_tot / V_R, kd=kd / p["gamma"],
                 ret=p["ret_enc"] + 0.0 * T, om=(omega(tr["P_S"]), omega(tr["P_P"]), omega(tr["P_N"]), omega(tr["P_H"])), tr=tr)
    else:
        raise ValueError("mode must be 'free' or 'enc'")
    d["xeq"] = x_equilibrium(d["S0"], d["N0"], d["Keq"])
    return d


# dx/dtau at extent x (trailing grid axis). Encapsulated: quasi-steady lumen, fixed point q = Vp F(lumen conc.(q)).
def G_rate(x, d):

    S, N, P, H = d["S0"] - x, d["N0"] - x, x, x
    if d["om"] is None:
        return d["Vp"] * F_net(S, N, P, H, d)
    wS, wP, wN, wH = d["om"]
    q_hi = np.maximum(d["Vp"] * F_net(S, N, P, H, d), 0.0)
    lo, hi = np.zeros_like(q_hi), q_hi
    for _ in range(46):
        mid = 0.5 * (lo + hi)
        f = mid - d["Vp"] * F_net(S - mid * wS, N - mid * wN, P + mid * wP, H + mid * wH, d)
        lo, hi = np.where(f < 0, mid, lo), np.where(f < 0, hi, mid)
    return 0.5 * (lo + hi)


LAM = np.concatenate([np.linspace(0.0, 0.1, 81, endpoint=False), np.linspace(0.1, 12.0, 481)])


def _expand(d):

    ex = lambda a: np.asarray(a, float)[..., None]
    dd = {k: (ex(v) if k not in ("mode", "om", "tr") else v) for k, v in d.items() if k != "tr"}
    dd["om"] = None if d["om"] is None else tuple(ex(w) for w in d["om"])
    return dd


def build_table(p, mode):

    d = derive(p, mode)
    xeq = np.asarray(d["xeq"], float)[..., None]
    x = xeq * (1 - np.exp(-LAM))
    G = G_rate(x, _expand(d))
    integ = xeq * np.exp(-LAM) / np.maximum(G, 1e-300)
    tau = np.concatenate([np.zeros_like(integ[..., :1]),
                          np.cumsum(0.5 * (integ[..., 1:] + integ[..., :-1]) * np.diff(LAM), axis=-1)], axis=-1)
    return d, tau


def x_at_tau(d, tab, target):

    target = np.asarray(target, float)
    shape = np.broadcast_shapes(target.shape, tab.shape[:-1])
    tab_b = np.broadcast_to(tab, shape + (LAM.size,))
    tg = np.broadcast_to(target, shape)
    idx = np.clip((tab_b < tg[..., None]).sum(-1), 1, LAM.size - 1)
    t0 = np.take_along_axis(tab_b, (idx - 1)[..., None], -1)[..., 0]
    t1 = np.take_along_axis(tab_b, idx[..., None], -1)[..., 0]
    lam = LAM[idx - 1] + np.clip((tg - t0) / np.maximum(t1 - t0, 1e-300), 0, 1) * (LAM[idx] - LAM[idx - 1])
    return np.broadcast_to(d["xeq"], shape) * (1 - np.exp(-lam))


# Integral of exp(-kd * t') over a batch of length t.
def tau_unit(kd, t):

    x = kd * t
    return np.where(x < 1e-9, t, -np.expm1(-x) / np.where(kd > 0, kd, 1.0))


# Relative enzyme activity at the start of cycle i+1: retention per wash and deactivation in earlier batches.
def activity_start(d, i):

    return d["ret"] ** i * np.exp(-d["kd"] * d["tb"] * i)


# Conversion X (fraction) of cycles 1..n; shape (n, ...).
def cycle_conversions(p, mode, n=N_CYC):

    d, tab = build_table(p, mode)
    tu = tau_unit(d["kd"], p["t_batch"])
    X = np.array([x_at_tau(d, tab, activity_start(d, i) * tu) / p["C_S0"] for i in range(n)])
    assert np.all((X >= -1e-12) & (X <= 1 + 1e-12)), "conversion left [0, 1]"
    return np.clip(X, 0.0, 1.0)


def conversion_vs_time(p, mode, t, cycle=1):

    d, tab = build_table(p, mode)
    tau = activity_start(d, cycle - 1) * tau_unit(d["kd"], np.asarray(t, float))
    return x_at_tau(d, tab, tau) / p["C_S0"]


def X_eq_of(p):

    return float(x_equilibrium(p["C_S0"], p["C_N0"], K_apparent(p["pH"]))) / p["C_S0"]


# Initial reaction rate of cycle 1 [mol/(m^3*s)].
def initial_rate(p, mode):

    d = derive(p, mode)
    shape = np.broadcast_shapes(*[np.shape(v) for k, v in d.items() if k not in ("mode", "om", "tr")])
    G0 = G_rate(np.zeros(shape + (1,)), _expand(d))[..., 0]
    return float(G0) if G0.ndim == 0 else G0


# Product formed over n cycles per mole of enzyme [mol/mol].
def total_turnover(p, mode, n=N_CYC):

    return V_R * p["C_S0"] * cycle_conversions(p, mode, n).sum(0) / (p["N_shells"] * p["N_enzyme"] / N_A)


# Cycles until the enzyme activity has fallen to one half: n = ln2 / (kd * t_batch - ln(retention)).
def operational_half_life(p, mode):

    d = derive(p, mode)
    return np.log(2) / (d["kd"] * p["t_batch"] - np.log(d["ret"]))


# Independent check: integrate dx/dt with solve_ivp (shell fixed point by brentq).
def ode_reference(p, mode, t, cycle=1):

    d = derive(p, mode)
    a = float(activity_start(d, cycle - 1))
    sc = {k: (float(v) if np.ndim(v) == 0 and k not in ("mode", "om", "tr") else v) for k, v in d.items()}

    def rate(x):
        S, N = sc["S0"] - x, sc["N0"] - x
        if d["om"] is None:
            return sc["Vp"] * float(F_net(S, N, x, x, sc))
        w = [float(v) for v in d["om"]]
        f = lambda q: q - sc["Vp"] * float(F_net(S - q * w[0], N - q * w[2], x + q * w[1], x + q * w[3], sc))
        qh = max(sc["Vp"] * float(F_net(S, N, x, x, sc)), 0.0)
        return 0.0 if qh <= 0 else brentq(f, 0.0, qh, xtol=1e-16, rtol=1e-13)

    sol = solve_ivp(lambda tt, y: [a * np.exp(-sc["kd"] * tt) * rate(y[0])], (0, t[-1]), [0.0],
                    t_eval=t, method="LSODA", rtol=1e-10, atol=1e-14)
    return sol.y[0] / p["C_S0"]


# Batch time [s]: time for fresh free enzyme to reach 0.9 X_eq at operating temperature, rounded up to whole hour.
def compute_batch_time(p=None):

    p = p or P_()
    d, tab = build_table(p, "free")
    tau90 = float(np.interp(-np.log(1 - 0.9), LAM, tab))
    kd = float(d["kd"])
    t90 = tau90 if kd == 0 else -np.log(1 - kd * tau90) / kd
    return float(np.ceil(t90 / 3600.0) * 3600.0), t90


# %% [markdown]
# ## Section 3: Free-Enzyme Performance

# %%
def run_section3():

    p = P_()
    d, _ = build_table(p, "free")
    E_tot = p["N_shells"] * p["N_enzyme"] / N_A
    print(f"AdhD ethanol constants: kcat(70 C) = {KCAT_BD * REL_ACT_ETOH:.3f} 1/s (derived), Ea = {EA_LIT / 1e3:.1f} kJ/mol, "
          f"K'(pH {PH}) = {float(K_apparent(PH)):.2e}")
    print("\nSection 3, free AdhD, 50 C, pH 8.8:")
    print(f"  E_tot = {E_tot:.3e} mol ({E_tot / V_R * 1e3:.3f} uM), Vmax = {float(d['Vp']):.3e} mol/m3/s, Km(ethanol, proxy) = {p['Km_S']:.1f} mM")
    print(f"  X_eq = {X_eq_of(p):.4f};  time to 0.9 X_eq = {_T90 / 3600:.2f} h  ->  t_batch = {p['t_batch'] / 3600:.0f} h")

    t = np.linspace(0, p["t_batch"], 300)
    _, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for TC in (25, 37, 50, 60, 70, 75):
        ax[0].plot(t / 3600, conversion_vs_time(P_(T=TC + 273.15), "free", t), label=f"{TC} C")
    ax[0].axhline(X_eq_of(p), color="k", ls="--", lw=0.8, label="X_eq")
    ax[0].set(xlabel="time [h]", ylabel="conversion X [-]", title="Free AdhD: X(t)")
    ax[0].legend(ncol=2, fontsize=7)

    X = conversion_vs_time(p, "free", t)
    ax[1].plot(t / 3600, p["C_S0"] * (1 - X), label="ethanol")
    ax[1].plot(t / 3600, p["C_S0"] * X, label="acetaldehyde = NADH")
    ax[1].set(xlabel="time [h]", ylabel="C [mol/m3]", title="Free AdhD, 50 C")
    ax[1].legend()

    tt = np.linspace(0, p["t_batch"], 40)
    err = np.abs(ode_reference(p, "free", tt) - conversion_vs_time(p, "free", tt))
    ax[2].semilogy(tt / 3600, np.maximum(err, 1e-18))
    ax[2].set(xlabel="time [h]", ylabel="|X_table - X_ODE|", title=f"Check vs solve_ivp (max {err.max():.1e})")
    plt.tight_layout()
    save_figures()

    return {"free_parameters": p, "X_eq": X_eq_of(p), "t_batch": p["t_batch"]}


def run_part1():

    return {"section3": run_section3()}


# %% [markdown]
# # Part 2

# %% [markdown]
# ## Section 4: Protein-Shell Design
#
# Constraints: retention r_pore < 0.9 r_enzyme | open area <= 0.30 | lumen crowding <= 0.40 |
# transport effectiveness >= 0.99 for ethanol and for NAD(H).
# Selection: maximise the smallest normalised margin (tie-break: mean margin).

# %%
# Constraint margins of one shell design (worst case: 75 C, highest kcat, lowest ethanol Km, cofactor 10 mM).
def eval_design(R, L, rp, Np, N_enz, T_d=T_WB):

    area, Rin = 4 * np.pi * R ** 2, R - L
    vol = 4 / 3 * np.pi * Rin ** 3
    eps = Np * rp ** 2 / (4 * R ** 2)
    occ = N_enz * 4 / 3 * np.pi * r_enz ** 3 / vol
    P_S = 1.0e-9 * eps * renkin(r_S, rp) / (1.5 * L)
    P_N = D_NAD * eps * renkin(r_NADH, rp) / (1.5 * L)
    kc = KCAT_BD * 0.01 * arrh(1.0, EA_LIT, T_d, T_KREF)
    Da_S = kc * N_enz / (N_A * 10.0 * max(P_S, 1e-30) * area)
    Da_C = kc * N_enz / (N_A * max(P_N, 1e-30) * area * C_NAD0)
    eta = min(1 / (1 + Da_S), 1 / (1 + Da_C))
    m = dict(ret=(r_enz - rp) / r_enz, area=(0.30 - eps) / 0.30, occ=(0.40 - occ) / 0.40, eta=min((eta - 0.99) / 0.01, 1.0))
    feas = all(v >= 0 for v in m.values()) and rp < 0.9 * r_enz
    score = min(m.values()) + 0.01 * np.mean(list(m.values()))
    return dict(R=R, L=L, rp=rp, Np=Np, eps=eps, occ=occ, P_S=P_S, P_N=P_N, Da_S=Da_S, Da_C=Da_C, eta=eta,
                feasible=feas, score=score if feas else -1.0, **{"m_" + k: v for k, v in m.items()})


def select_design():

    grid = [eval_design(R, L_SHELL, rp, Np, 204) for R in (28e-9, 29e-9) for Np in (60, 72)
            for rp in np.linspace(0.80e-9, 2.95e-9, 44)]
    best = max([g for g in grid if g["feasible"]], key=lambda g: g["score"])
    return best, grid


DESIGN, DESIGN_GRID = select_design()
BASE.update(R_shell=DESIGN["R"], r_pore=DESIGN["rp"], N_pores=DESIGN["Np"])
BASE["t_batch"], _T90 = compute_batch_time()


def advantage(p, n=N_CYC):

    Xe, Xf = cycle_conversions(p, "enc", n), cycle_conversions(p, "free", n)
    return dict(X_free1=Xf[0], X_enc1=Xe[0], dX1=Xe[0] - Xf[0], dXmean=Xe.mean(0) - Xf.mean(0), Xe=Xe, Xf=Xf)


def cases():

    return [("Free AdhD (washed, reused)", "free", {}, "k", "-"),
            ("Encapsulated, reported kinetics (shell_kcat_ratio 0.126, shell_km_ratio 0.197)", "enc", {}, "C3", "-"),
            ("Encapsulated, unchanged intrinsic kinetics (shell ratio = 1)", "enc", dict(shell_kcat_ratio=1.0, shell_km_ratio=1.0), "C1", "--")]


def run_section4():

    best, grid = DESIGN, DESIGN_GRID
    print(f"\nSection 4: {sum(g['feasible'] for g in grid)} of {len(grid)} candidate shells feasible")
    print(f"  selected: R_shell {best['R'] * 1e9:.0f} nm, L {L_SHELL * 1e9:.0f} nm, r_pore {best['rp'] * 1e9:.2f} nm, N_pores {best['Np']}, N_enzyme 204")
    print(f"  open area {best['eps']:.3f}, lumen crowding {best['occ']:.3f}, P_ethanol {best['P_S']:.2e} m/s, P_NAD(H) {best['P_N']:.2e} m/s; "
          f"worst-case Da_S {best['Da_S']:.1e}, Da_cofactor {best['Da_C']:.1e}, eta_min {best['eta']:.4f}")
    Rin = best["R"] - L_SHELL
    Vsh = KCAT_BD * 0.01 * 204 / N_A / (4 / 3 * np.pi * Rin ** 3)
    print(f"  lumen Thiele modulus (worst case) {Rin / 3 * np.sqrt(Vsh / (10.0 * 1e-9)):.1e} -> well-mixed lumen valid")

    write_csv("step2_designs", ["R_nm", "r_pore_nm", "N_pores", "open_area", "crowding", "P_S", "P_NAD", "Da_S", "Da_cof", "eta_min", "feasible", "score"],
              [[g["R"] * 1e9, g["rp"] * 1e9, g["Np"], g["eps"], g["occ"], g["P_S"], g["P_N"], g["Da_S"], g["Da_C"], g["eta"], g["feasible"], g["score"]] for g in grid])

    _, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for Np, ls in ((60, "-"), (72, "--")):
        sel = [g for g in grid if g["R"] == best["R"] and g["Np"] == Np]
        rp = np.array([g["rp"] for g in sel]) * 1e9
        for key, c, lab in (("m_ret", "C0", "retention"), ("m_area", "C1", "open area"), ("m_eta", "C2", "transport eta")):
            ax[0].plot(rp, [g[key] for g in sel], c, ls=ls, label=f"{lab} ({Np})")
        ax[1].semilogy(rp, [g["P_S"] for g in sel], "C3", ls=ls, label=f"ethanol ({Np})")
        ax[1].semilogy(rp, [g["P_N"] for g in sel], "C4", ls=ls, label=f"NAD(H) ({Np})")
        ax[2].semilogy(rp, [g["Da_C"] for g in sel], "C4", ls=ls, label=f"Da cofactor ({Np})")
        ax[2].semilogy(rp, [g["Da_S"] for g in sel], "C3", ls=ls, label=f"Da ethanol ({Np})")
    for a in ax:
        a.axvline(best["rp"] * 1e9, color="k", ls=":")
    ax[0].axvline(r_NADH * 1e9, color="gray", ls="-.")
    ax[0].set(xlabel="pore radius [nm]", ylabel="normalised margin", ylim=(0, 1.05), title=f"Design margins (R = {best['R'] * 1e9:.0f} nm); dotted = selected")
    ax[0].legend(fontsize=6)
    ax[1].set(xlabel="pore radius [nm]", ylabel="permeability [m/s]", title="Shell permeability (Renkin)")
    ax[1].legend(fontsize=6)
    ax[2].axhline(0.0101, color="k", ls="--", lw=0.8)
    ax[2].set(xlabel="pore radius [nm]", ylabel="Da", title="Worst-case Damkohler; dashed: eta = 0.99")
    ax[2].legend(fontsize=6)
    plt.tight_layout()
    save_figures()

    return {"selected_design": best, "grid": grid}


# %% [markdown]
# ## Section 5: Free vs Encapsulated First-Cycle Comparison

# %%
def run_section5():

    t = np.linspace(0, BASE["t_batch"], 300)
    _, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    rows = []
    print(f"\nSection 5, cycle 1 at 50 C (X_eq = {X_eq_of(P_()):.4f}):")
    for (name, mode, kw, c, ls) in cases():
        p = P_(**kw)
        X = conversion_vs_time(p, mode, t)
        ax[0].plot(t / 3600, X, color=c, ls=ls, label=name)
        v0, X1 = initial_rate(p, mode), float(X[-1])
        rows.append([name, v0, X1, X1 / X_eq_of(p)])
        print(f"  {name:70s} initial rate {v0:.3e} mol/m3/s | X = {X1:.4f} | X/X_eq = {X1 / X_eq_of(p):.3f}")
    ax[0].axhline(X_eq_of(P_()), color="k", ls=":", lw=0.8)
    ax[0].set(xlabel="time [h]", ylabel="conversion X [-]", title="Cycle 1, 50 C, pH 8.8")
    ax[0].legend(fontsize=6)

    v_free, v_enc = initial_rate(P_(), "free"), initial_rate(P_(), "enc")
    v_notransport = initial_rate(P_(P_scale=1e6), "enc")
    f_kcat = BASE["shell_kcat_ratio"]
    f_Km = v_notransport / v_free / f_kcat
    f_tr = v_enc / v_notransport
    fac = [f_kcat, f_Km, f_tr, v_enc / v_free]
    ax[1].bar(["shell_kcat_ratio", "Km effect", "transport", "total"], fac, color=["C0", "C2", "C4", "C3"])
    ax[1].set(ylabel="encapsulated / free initial rate", title="Factors in the initial rate ratio")
    for i, v in enumerate(fac):
        ax[1].text(i, v * 1.02, f"{v:.3g}", ha="center", fontsize=8)

    tr = shell_transport(P_())
    R_wall, R_film = 1 / tr["P_S0"], 1 / film_kL(BASE["D_S"], 2 * BASE["R_shell"], BASE["N_rpm"])
    ax[2].bar(["Shell wall", "External film"], [R_wall, R_film], color=["C1", "C2"])
    ax[2].set_yscale("log")
    ax[2].set(ylabel="resistance [s/m]", title=f"Ethanol transport (wall = {R_wall / (R_wall + R_film):.3f} of total)")
    plt.tight_layout()
    save_figures()

    write_csv("step3_first_cycle", ["case", "initial_rate", "X_cycle1", "X_over_Xeq"], rows)
    print(f"  initial-rate ratio enc/free = shell_kcat_ratio {f_kcat:.3f} x Km effect {f_Km:.3f} x transport {f_tr:.5f} = {fac[3]:.3f}")
    return {"rows": rows, "factors": fac}


# %% [markdown]
# ## Section 6: Parameters Deciding Encapsulation Advantage (Break-Even Analysis)
#
# Break-even is reported for: thermal stability enhancement factor Gamma, relative turnover
# number shell_kcat_ratio, and the enzyme retention per wash of the free enzyme (soluble enzyme
# is harder to retain than enzyme inside shells).

# %%
def breakeven_gamma(T, **kw):

    g = np.logspace(0, 4, 300)
    ok = np.where(advantage(P_(T=T, gamma=g, **kw))["dXmean"] >= 0)[0]
    return g[ok[0]] if ok.size else np.inf


def breakeven_ret_free(T, **kw):

    r = np.linspace(1.0, 0.3, 300)
    ok = np.where(advantage(P_(T=T, ret_free=r, **kw))["dXmean"] >= 0)[0]
    return r[ok[0]] if ok.size else np.nan


def run_section6():

    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    g = np.logspace(0, 3, 50)
    for TC, c in ((50, "C0"), (60, "C2"), (75, "C3")):
        ax[0, 0].semilogx(g, advantage(P_(T=TC + 273.15, gamma=g))["dXmean"], c, label=f"{TC} C")
    ax[0, 0].axhline(0, color="k", lw=0.8)
    ax[0, 0].set(xlabel="thermal stability enhancement factor Gamma [-]", ylabel="mean (X_enc - X_free), 10 cycles [-]", title="(a) enhancement of thermal stability")
    ax[0, 0].legend()

    kk = np.logspace(-1.3, 0.2, 50)
    for TC, c in ((50, "C0"), (75, "C3")):
        for gm, ls in ((1, "-"), (10, "--")):
            ax[0, 1].semilogx(kk, advantage(P_(T=TC + 273.15, gamma=gm, shell_kcat_ratio=kk))["dXmean"], c, ls=ls, label=f"{TC} C, Gamma = {gm}")
    ax[0, 1].axvline(SHELL_KCAT_REPORTED, color="gray", ls=":")
    ax[0, 1].axhline(0, color="k", lw=0.8)
    ax[0, 1].set(xlabel="shell_kcat_ratio = kcat,enc / kcat,free [-] (dotted: reported)", ylabel="mean (X_enc - X_free) [-]", title="(b) intrinsic turnover in the shell")
    ax[0, 1].legend(fontsize=6)

    ps = np.logspace(-6, 3, 80)
    Xp, Xinf = cycle_conversions(P_(P_scale=ps), "enc", 1)[0], cycle_conversions(P_(P_scale=1e8), "enc", 1)[0]
    ax[0, 2].semilogx(ps * DESIGN["P_S"], Xp / Xinf, "C3")
    ax[0, 2].axvline(DESIGN["P_S"], color="k", ls=":", label="designed shell")
    ax[0, 2].set(xlabel="shell permeability to ethanol [m/s] (NAD(H) scaled together)", ylabel="X_enc,1 / X_enc,1 (no resistance)", ylim=(0, 1.05),
                 title="(c) shell transport limit")
    ax[0, 2].legend()

    P_crit = float(np.interp(0.95, Xp / Xinf, ps * DESIGN["P_S"]))
    print(f"\nSection 6: shell permeability must exceed ~{P_crit:.1e} m/s for 0.95 of the transport-free X; designed {DESIGN['P_S']:.1e} m/s ({DESIGN['P_S'] / P_crit:.0e}x margin)")

    rf = np.linspace(0.5, 1.0, 50)
    for TC, c in ((50, "C0"), (70, "C3")):
        ax[1, 0].plot(rf, advantage(P_(T=TC + 273.15, ret_free=rf, shell_kcat_ratio=1.0, shell_km_ratio=1.0))["dXmean"], c, label=f"{TC} C, shell ratio = 1")
        ax[1, 0].plot(rf, advantage(P_(T=TC + 273.15, ret_free=rf))["dXmean"], c, ls="--", label=f"{TC} C, reported kinetics")
    ax[1, 0].axhline(0, color="k", lw=0.8)
    ax[1, 0].set(xlabel="free-enzyme retention per wash [-]", ylabel="mean (X_enc - X_free) [-]", title="(d) enzyme loss in washing (shells: retention 1)")
    ax[1, 0].legend(fontsize=6)

    for gm, ls in ((1.0, "--"), (10.0, "-")):
        ax[1, 1].plot(np.linspace(25, 90, 40), advantage(P_(T=np.linspace(25, 90, 40) + 273.15, gamma=gm))["dXmean"], ls=ls, label=f"Gamma = {gm:g}")
    ax[1, 1].axhline(0, color="k", lw=0.8)
    ax[1, 1].axvline(T_WB - 273.15, color="gray", ls=":")
    ax[1, 1].set(xlabel="temperature [C]", ylabel="mean (X_enc - X_free) [-]", title="(e) advantage vs temperature")
    ax[1, 1].legend(fontsize=7)

    for gm, ls in ((1.0, "--"), (10.0, "-")):
        ax[1, 2].semilogx(kk, advantage(P_(T=343.15, gamma=gm, shell_kcat_ratio=kk))["dXmean"], ls=ls, label=f"70 C, Gamma = {gm:g}")
    ax[1, 2].axhline(0, color="k", lw=0.8)
    ax[1, 2].set(xlabel="shell_kcat_ratio", ylabel="mean (X_enc - X_free) [-]", title="(f) advantage vs kcat ratio at 70 C")
    ax[1, 2].legend(fontsize=7)
    plt.tight_layout()
    save_figures()

    print("  break-even (mean X_enc >= mean X_free over 10 cycles), the other advantage at its baseline:")
    rows = []
    for TC in (50, 60, 70, 75, 85):
        for lab, kw in (("reported kinetics", {}), ("shell ratio = 1", dict(shell_kcat_ratio=1.0, shell_km_ratio=1.0))):
            gb, rb = breakeven_gamma(TC + 273.15, **kw), breakeven_ret_free(TC + 273.15, **kw)
            rows.append([TC, lab, gb, rb])
            print(f"    {TC:3d} C, {lab:18s}: required Gamma = {'> 1e4' if np.isinf(gb) else f'{gb:6.2f}'} (free retention {BASE['ret_free']:.2f}); "
                  f"or free-enzyme retention per wash below {'n/a' if np.isnan(rb) else f'{rb:.2f}'} (Gamma = {BASE['gamma']:g})")
    write_csv("step4_breakeven", ["T_C", "kinetics", "required_Gamma", "free_retention_at_breakeven"], rows)

    # Single-advantage break-even: each advantage on its own, with the other switched off.
    print("  break-even with one advantage only (Gamma with free retention 1; free retention with Gamma 1):")
    rows1 = []
    for TC in (50, 60, 70, 75):
        for lab, kw in (("reported kinetics", {}), ("shell ratio = 1", dict(shell_kcat_ratio=1.0, shell_km_ratio=1.0))):
            gb, rb = breakeven_gamma(TC + 273.15, ret_free=1.0, **kw), breakeven_ret_free(TC + 273.15, gamma=1.0, **kw)
            rows1.append([TC, lab, gb, rb])
            print(f"    {TC:3d} C, {lab:18s}: required Gamma = {'> 1e4' if np.isinf(gb) else f'{gb:6.2f}'}; "
                  f"or free-enzyme retention per wash below {'n/a' if np.isnan(rb) else f'{rb:.2f}'}")
    write_csv("step4_breakeven_single", ["T_C", "kinetics", "required_Gamma_ret1", "free_retention_at_breakeven_gamma1"], rows1)
    return {"P_crit": P_crit, "breakeven_rows": rows}


def run_part2():

    return {
        "section4": run_section4(),
        "section5": run_section5(),
        "section6": run_section6(),
    }


# %% [markdown]
# # Part 3

# %% [markdown]
# ## Section 7: Repeated Cycles

# %%
def run_section7():

    n = np.arange(1, N_CYC + 1)
    _, ax = plt.subplots(2, 3, figsize=(14, 7.2))
    rows = []
    print("\nSection 7: X (fraction) in cycle 1 -> cycle 10; TTN = mol product per mol enzyme over 10 cycles; operational half-life in cycles")
    for j, TC in enumerate((50, 65, 75)):
        for name, mode, kw, c, ls in cases():
            p = P_(T=TC + 273.15, **kw)
            X = cycle_conversions(p, mode)
            ttn, nh = float(total_turnover(p, mode)), float(operational_half_life(p, mode))
            ax[0, j].plot(n, X, color=c, ls=ls, marker="o", ms=3, label=name)
            ax[1, j].plot(n, np.cumsum(X, axis=0) * p["C_S0"] * V_R / (p["N_shells"] * p["N_enzyme"] / N_A), color=c, ls=ls, marker="o", ms=3)
            rows += [[TC, name, i + 1, X[i]] for i in range(N_CYC)]
            print(f"  {TC} C | {name:70s} | X: {X[0]:.4f} -> {X[-1]:.4f} | TTN {ttn:7.0f} | half-life {nh:6.1f} cycles")
        ax[0, j].axhline(X_eq_of(P_()), color="gray", ls=":")
        ax[0, j].set(xlabel="cycle", ylabel="conversion per cycle X [-]", title=f"{TC} C")
        ax[1, j].set(xlabel="cycle", ylabel="cumulative product per enzyme [mol/mol]")
    ax[0, 0].legend(fontsize=6)
    plt.tight_layout()
    save_figures()
    write_csv("step5_cycles", ["T_C", "case", "cycle", "X"], rows)
    return {"rows": rows}


# %% [markdown]
# ## Section 8: Temperature Performance

# %%
def run_section8():

    TC = np.linspace(25, 90, 53)
    Tk = TC + 273.15
    _, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    rows = []
    for name, mode, kw, c, ls in cases():
        p = P_(T=Tk, **kw)
        X = cycle_conversions(p, mode)
        ax[0, 0].plot(TC, X[0], color=c, ls=ls, label=name)
        ax[0, 1].plot(TC, X[-1], color=c, ls=ls)
        ax[1, 0].plot(TC, total_turnover(p, mode), color=c, ls=ls)
        rows += [[TC[i], name, X[0, i], X[-1, i], float(total_turnover(p, mode)[i])] for i in range(TC.size)]
    ax[1, 1].semilogy(TC, kd_free(Tk, BASE["Ed"]), "C0", label="kd (free enzyme)")
    ax[1, 1].axhline(1 / BASE["t_batch"], color="gray", ls="--", label="1 / t_batch")
    for a in ax.ravel():
        a.axvspan(T_WB - 273.15, 90, color="gray", alpha=0.12)
    for a in (ax[0, 0], ax[0, 1]):
        a.axhline(X_eq_of(P_()), color="k", ls=":", lw=0.8)
    ax[0, 0].set(ylabel="X, cycle 1 [-]", title="Cycle 1 vs temperature (dotted: X_eq)")
    ax[0, 1].set(ylabel="X, cycle 10 [-]", title="Cycle 10 vs temperature")
    ax[1, 0].set(xlabel="temperature [C]", ylabel="TTN over 10 cycles [mol/mol]", title="Total turnover number")
    ax[1, 1].set(xlabel="temperature [C]", ylabel="kd [1/s]", title="Deactivation constant")
    ax[1, 1].text(0.03, 0.04, "shaded > 75 C: wiffleball conversion not modelled", transform=ax[1, 1].transAxes, fontsize=7)
    ax[1, 1].legend(fontsize=7)
    ax[0, 0].legend(fontsize=6)
    plt.tight_layout()
    save_figures()
    write_csv("step6_temperature", ["T_C", "case", "X_cycle1", "X_cycle10", "TTN_10_cycles"], rows)
    print("\nSection 8: see step6_temperature.csv / figure (shaded region > 75 C is extrapolation).")
    return {"rows": rows}


# %% [markdown]
# ## Section 9: Sensitivity Analysis (OAT + Sobol)
#
# - Set A (13 parameters): literature-bounded kinetics, equilibrium, geometry + operating variables.
# - Set B (22 parameters): Set A + parameters without literature values (ranges assumed).
# - Outputs (fractions): X_free,1 | X_enc,1 | mean X_free | mean X_enc | X_enc,1 - X_free,1 | mean(X_enc - X_free).

# %%
UNC_A = {  # name: (nominal, low, high, scale)
    "T":          (323.15, 298.15, 348.15, "lin"),
    "C_S0":       (10.0, 5.0, 50.0, "log"),
    "C_N0":       (10.0, 5.0, 50.0, "log"),
    "N_shells":   (1.0e15, 3.0e14, 3.0e15, "log"),
    "rel_act":    (REL_ACT_ETOH, 1.0e-3, 1.0e-2, "log"),
    "Km_S":       (KM_S_PROXY, 10.0, 120.0, "log"),
    "shell_kcat_ratio": (SHELL_KCAT_REPORTED, SHELL_KCAT_REPORTED, 1.0, "lin"),
    "shell_km_ratio":   (SHELL_KM_REPORTED, SHELL_KM_REPORTED, 1.0, "lin"),
    "pH":         (PH, 8.0, 9.5, "lin"),
    "N_enzyme":   (204, 175, 250, "lin"),
    "R_shell":    (DESIGN["R"], 28e-9, 32e-9, "lin"),
    "r_pore":     (DESIGN["rp"], 0.95e-9, 2.2e-9, "lin"),
    "N_pores":    (DESIGN["Np"], 60, 72, "lin")}

UNC_ASSUMED = {  # nominal = the BASE value, which is also the centre of the OAT runs
    "Ea":       (EA_LIT, 15e3, 35e3, "lin"),
    "Ed":       (100e3, 60e3, 140e3, "lin"),
    "gamma":    (10.0, 1.0, 100.0, "log"),
    "Km_P":     (KM_P, 0.5, 50.0, "log"),
    "tau":      (1.5, 1.0, 3.0, "lin"),
    "D_S":      (1.0e-9, 0.6e-9, 1.23e-9, "lin"),
    "N_rpm":    (300.0, 100.0, 600.0, "log"),
    "ret_free": (0.80, 0.7, 1.0, "lin"),
    "ret_enc":  (1.0, 0.9, 1.0, "lin")}

UNC = {**UNC_A, **UNC_ASSUMED}
for _k, (_nom, _lo, _hi, _) in UNC.items():
    assert _lo <= _nom <= _hi, _k

OUTPUTS = ["X_free1", "X_enc1", "Xmean_free", "Xmean_enc", "dX1", "dXmean"]
OUT_LABEL = {"X_free1": "X free, cycle 1", "X_enc1": "X enc., cycle 1", "Xmean_free": "mean X free (10 cyc)",
             "Xmean_enc": "mean X enc. (10 cyc)", "dX1": "X enc - X free, cycle 1", "dXmean": "mean (X enc - X free)"}


def model_outputs(**kw):

    a = advantage(P_(**kw))
    return dict(X_free1=a["X_free1"], X_enc1=a["X_enc1"], Xmean_free=a["Xf"].mean(0), Xmean_enc=a["Xe"].mean(0),
                dX1=a["dX1"], dXmean=a["dXmean"])


def to_physical(U, names):

    cols = {}
    for j, k in enumerate(names):
        _, lo, hi, sc = UNC[k]
        cols[k] = np.exp(np.log(lo) + U[:, j] * (np.log(hi) - np.log(lo))) if sc == "log" else lo + U[:, j] * (hi - lo)
    return cols


def run_oat(names):

    nom = model_outputs()
    rows, res = [], {}
    for k in names:
        _, lo, hi, _ = UNC[k]
        olo, ohi = model_outputs(**{k: lo}), model_outputs(**{k: hi})
        res[k] = {o: (float(olo[o]), float(ohi[o])) for o in OUTPUTS}
        rows.append([k, lo, hi] + [v for o in OUTPUTS for v in res[k][o]])
    swing = np.array([[abs(res[k][o][1] - res[k][o][0]) for o in OUTPUTS] for k in names])
    return nom, res, swing, rows


# Saltelli (2010) S1 and Jansen ST estimators, scrambled Sobol sequence, bootstrap 95 % CIs.
def sobol_generic(fun, d, outputs, m=10, n_boot=200, seed=7):

    N = 2 ** m
    M = qmc.Sobol(d=2 * d, scramble=True, seed=seed).random_base2(m)
    A, B = M[:, :d], M[:, d:]
    fA, fB = fun(A), fun(B)
    fAB = []
    for i in range(d):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fAB.append(fun(ABi))
    idx = np.random.default_rng(seed).integers(0, N, size=(n_boot, N))
    S1, ST, S1ci, STci = {}, {}, {}, {}
    for o in outputs:
        a, b, ab = fA[o], fB[o], np.array([f[o] for f in fAB])

        def est(ii):
            aa, bb, abb = a[ii], b[ii], ab[:, ii]
            var = np.var(np.concatenate([aa, bb])) + 1e-300
            return np.mean(bb * (abb - aa), axis=1) / var, 0.5 * np.mean((aa - abb) ** 2, axis=1) / var

        s1, st = est(np.arange(N))
        bs = np.array([est(ii) for ii in idx])
        S1[o], ST[o] = s1, st
        S1ci[o], STci[o] = np.percentile(bs[:, 0, :], [2.5, 97.5], axis=0), np.percentile(bs[:, 1, :], [2.5, 97.5], axis=0)
    return S1, ST, S1ci, STci, N


def run_sensitivity(names, tag, title):

    nom, oat, swing, rows = run_oat(names)
    write_csv(f"step7{tag}_oat", ["param", "low", "high"] + [f"{o}_{s}" for o in OUTPUTS for s in ("atLow", "atHigh")], rows)
    d = len(names)
    S1, ST, S1ci, STci, N = sobol_generic(lambda U: model_outputs(**to_physical(U, names)), d, OUTPUTS)
    print(f"\nSection 9{tag}: {title}: Sobol over {d} parameters, N = {N}, {N * (d + 2)} model runs, bootstrap 95 % CI")
    for o in ("X_enc1", "dX1", "dXmean"):
        order = np.argsort(-ST[o])[:5]
        print(f"  {OUT_LABEL[o]:24s} sum S1 = {S1[o].sum():.2f}, sum ST = {ST[o].sum():.2f}; top ST: " +
              ", ".join(f"{names[i]} {ST[o][i]:.2f} [{STci[o][0, i]:.2f},{STci[o][1, i]:.2f}]" for i in order))
    write_csv(f"step7{tag}_sobol", ["param"] + [f"{o}_{s}" for o in OUTPUTS for s in ("S1", "ST", "ST_lo", "ST_hi")],
              [[k] + [v for o in OUTPUTS for v in (S1[o][i], ST[o][i], STci[o][0, i], STci[o][1, i])] for i, k in enumerate(names)])

    order = np.argsort(ST["dXmean"])[::-1][:10][::-1]
    _, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    y_pos = np.arange(order.size)
    ax[0].barh(y_pos + 0.18, ST["dXmean"][order], 0.36, label="Sobol ST (mean dX)", color="C3")
    ax[0].barh(y_pos - 0.18, np.maximum(S1["dXmean"][order], 0.0), 0.36, label="Sobol S1 (mean dX)", color="C0")
    ax[0].set_yticks(y_pos)
    ax[0].set_yticklabels([names[i] for i in order])
    ax[0].set(xlabel="Sobol index", title=f"Top Sobol Indices ({title})")
    ax[0].legend(fontsize=7)

    idx_dxm = OUTPUTS.index("dXmean")
    ax[1].barh(y_pos, swing[order, idx_dxm], color="C2")
    ax[1].set_yticks(y_pos)
    ax[1].set_yticklabels([names[i] for i in order])
    ax[1].set(xlabel="OAT swing |high - low|", title=f"Top OAT Swings ({title})")
    plt.tight_layout()
    save_figures()

    _, ax = plt.subplots(2, 3, figsize=(15, 9))
    for j, o in enumerate(("X_enc1", "dX1", "dXmean")):
        o_idx = np.argsort(ST[o])[::-1][:10][::-1]
        y = np.arange(o_idx.size)
        ax[0, j].barh(y + 0.2, ST[o][o_idx], 0.4, xerr=[ST[o][o_idx] - STci[o][0, o_idx], STci[o][1, o_idx] - ST[o][o_idx]], label="ST", color="C3", error_kw=dict(lw=0.8))
        ax[0, j].barh(y - 0.2, S1[o][o_idx], 0.4, xerr=[S1[o][o_idx] - S1ci[o][0, o_idx], S1ci[o][1, o_idx] - S1[o][o_idx]], label="S1", color="C0", error_kw=dict(lw=0.8))
        ax[0, j].set_yticks(y)
        ax[0, j].set_yticklabels([names[i] for i in o_idx])
        ax[0, j].set_title(f"Sobol: {OUT_LABEL[o]}")
        ax[0, j].legend(fontsize=7)
        jj = OUTPUTS.index(o)
        tor = np.argsort(swing[:, jj])[::-1][:10][::-1]
        for yy, i in enumerate(tor):
            lo_v, hi_v = oat[names[i]][o]
            ax[1, j].barh(yy, hi_v - float(nom[o]), left=float(nom[o]), color="C2", alpha=0.7)
            ax[1, j].barh(yy, lo_v - float(nom[o]), left=float(nom[o]), color="C1", alpha=0.7)
        ax[1, j].axvline(float(nom[o]), color="k", lw=0.8)
        ax[1, j].set_yticks(range(tor.size))
        ax[1, j].set_yticklabels([names[i] for i in tor])
        ax[1, j].set_title(f"OAT: {OUT_LABEL[o]} (green = high, orange = low)")
    plt.tight_layout()
    save_figures()

    return {"S1": S1, "ST": ST, "S1ci": S1ci, "STci": STci, "oat": oat, "swing": swing}


def run_section9():

    return {
        "SetA": run_sensitivity(list(UNC_A), "A", "Set A: literature-bounded + operating"),
        "SetB": run_sensitivity(list(UNC), "B", "Set B: Set A + assumed parameters"),
    }


# %% [markdown]
# ## Section 10: Analytical vs Numerical Evaluation and Verification Tests

# %%
# Steady radial Michaelis-Menten profile in the lumen (finite volume); returns effectiveness factor.
def radial_fv(S_bulk, Vmax_sh, K, D, R_in, P, A_out, n=60):

    edge = np.linspace(0, R_in, n + 1)
    rc = 0.5 * (edge[1:] + edge[:-1])
    V = 4 / 3 * np.pi * (edge[1:] ** 3 - edge[:-1] ** 3)
    Gf = D * 4 * np.pi * edge[1:-1] ** 2 / (rc[1:] - rc[:-1])
    G_half = D * 4 * np.pi * R_in ** 2 / (R_in - rc[-1])
    G_out = G_half if np.isinf(P) else 1.0 / (1.0 / (P * A_out) + 1.0 / G_half)
    t_end = max(100 * R_in ** 2 / D, 200 * (R_in / 3) / (P if np.isfinite(P) else 1e3))

    def rhs(t, c):
        cc = np.maximum(c, 0.0)
        flux = Gf * (cc[:-1] - cc[1:])
        dc = -Vmax_sh * cc / (K + cc) * V
        dc[:-1] -= flux
        dc[1:] += flux
        dc[-1] += G_out * (S_bulk - cc[-1])
        return dc / V

    sp = diags([np.ones(n - 1), np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="csr")
    sol = solve_ivp(rhs, (0, t_end), np.full(n, S_bulk), method="BDF", jac_sparsity=sp, rtol=1e-9, atol=1e-14)
    c = np.maximum(sol.y[:, -1], 0.0)
    return np.sum(Vmax_sh * c / (K + c) * V) / V.sum() / (Vmax_sh * S_bulk / (K + S_bulk))


# Analytical effectiveness of a first-order reaction in a sphere, phi = R * sqrt(k / D).
def thiele_eta(phi):

    return 3 * (phi / np.tanh(phi) - 1) / phi ** 2


def well_mixed_eta(S, K, Da):

    b = K * (1 + Da) - S
    s = 2 * S * K / (b + np.sqrt(b * b + 4 * S * K))
    return (s / (K + s)) / (S / (K + S))


def ishigami_check(m=13):

    def f(U):
        x = -np.pi + 2 * np.pi * U
        return {"y": np.sin(x[:, 0]) + 7 * np.sin(x[:, 1]) ** 2 + 0.1 * x[:, 2] ** 4 * np.sin(x[:, 0])}

    s1, st, _, _, _ = sobol_generic(f, 3, ["y"], m=m, n_boot=20)
    a, b = 7.0, 0.1
    V = a ** 2 / 8 + b * np.pi ** 4 / 5 + b ** 2 * np.pi ** 8 / 18 + 0.5
    S1 = np.array([0.5 * (1 + b * np.pi ** 4 / 5) ** 2 / V, a ** 2 / 8 / V, 0.0])
    ST = np.array([(0.5 * (1 + b * np.pi ** 4 / 5) ** 2 + 8 * b ** 2 * np.pi ** 8 / 225) / V, a ** 2 / 8 / V, 8 * b ** 2 * np.pi ** 8 / 225 / V])
    return s1["y"], st["y"], S1, ST


def run_section10():

    print("\nSection 10 (analytical vs numerical):")
    rows = []
    for mode in ("free", "enc"):
        for TC in (50, 70):
            p = P_(T=TC + 273.15)
            tt = np.linspace(0, p["t_batch"], 30)
            err = np.max(np.abs(conversion_vs_time(p, mode, tt, cycle=3) - ode_reference(p, mode, tt, cycle=3)))
            rows.append([f"table vs ODE, {mode}, {TC} C, cycle 3", err])
            print(f"  (a) {mode:5s} {TC} C, cycle 3: max |X_table - X_ODE| = {err:.1e}")
    p = P_(Ed=1e12)
    d = derive(p, "free")
    x_long = float(ode_reference(p, "free", np.array([0.0, 1e9]))[-1]) * p["C_S0"]
    hal = x_long ** 2 / ((p["C_S0"] - x_long) * (p["C_N0"] - x_long))
    print(f"  (b) x_eq analytical {float(d['xeq']):.6f} | ODE long-time {x_long:.6f}; P H/(S N) = {hal:.4e} vs K' = {float(d['Keq']):.4e}")
    rows.append(["x_eq analytical vs ODE (rel)", abs(float(d["xeq"]) - x_long) / float(d["xeq"])])
    p = P_()
    d = derive(p, "free")
    v0_an = float(d["Vp"]) * (p["C_S0"] / d["Ks"]) * (p["C_N0"] / d["Kn"]) / ((1 + p["C_S0"] / d["Ks"]) * (1 + p["C_N0"] / d["Kn"]))
    print(f"  (c) initial rate analytical {v0_an:.4e} | solver {initial_rate(p, 'free'):.4e}")
    rows.append(["initial rate analytical vs solver (rel)", abs(v0_an - initial_rate(p, "free")) / v0_an])
    Rin, D, A_out = DESIGN["R"] - L_SHELL, 1.0e-9, 4 * np.pi * DESIGN["R"] ** 2
    phis = np.array([0.1, 0.3, 1.0, 2.0, 5.0, 10.0])
    eta_fv = np.array([radial_fv(1.0, D * (ph / Rin) ** 2 * 1e3, 1e3, D, Rin, np.inf, A_out) for ph in phis])
    print("  (d) lumen effectiveness (first order, phi = R sqrt(k/D)): analytical | radial finite volume")
    for ph, a_, n_ in zip(phis, thiele_eta(phis), eta_fv):
        print(f"      phi {ph:5.1f}: {a_:.5f} | {n_:.5f}  (rel. err {abs(a_ - n_) / a_:.1e})")
        rows.append([f"Thiele phi={ph} (rel)", abs(a_ - n_) / a_])
    Vsh0 = KCAT_BD * 0.01 * 204 / N_A / (4 / 3 * np.pi * Rin ** 3)
    for lab, sc, Pm in (("designed shell", 1.0, DESIGN["P_S"]), ("1e8x faster enzyme", 1e8, DESIGN["P_S"])):
        Vsh = Vsh0 * sc
        Da = Vsh * (4 / 3 * np.pi * Rin ** 3) / (86.8 * Pm * A_out)
        e1, e2 = well_mixed_eta(10.0, 86.8, Da), radial_fv(10.0, Vsh, 86.8, D, Rin, Pm, A_out)
        print(f"      Michaelis-Menten, {lab:20s} Da {Da:8.2e}: well-mixed {e1:.4f} | radial {e2:.4f}")
        rows.append([f"well-mixed vs radial, {lab}", abs(e1 - e2)])
    pl = P_(T=343.15, N_shells=1e11)
    d = derive(pl, "enc")
    Xn = cycle_conversions(pl, "enc")
    Xan = np.array([initial_rate(pl, "enc") * float(activity_start(d, i)) * float(tau_unit(d["kd"], pl["t_batch"])) / pl["C_S0"] for i in range(N_CYC)])
    print(f"  (e) low-conversion cycle decay (70 C): analytical vs solver max rel. error {np.max(np.abs(Xan - Xn) / Xn):.1e}")
    rows.append(["low-conversion cycle decay (rel)", np.max(np.abs(Xan - Xn) / Xn)])
    s1, st, S1, ST = ishigami_check()
    print("  (f) Sobol estimator vs analytical Ishigami: S1", np.round(s1, 3), "vs", np.round(S1, 3), "| ST", np.round(st, 3), "vs", np.round(ST, 3))
    rows.append(["Ishigami max |error|", max(np.max(np.abs(s1 - S1)), np.max(np.abs(st - ST)))])
    write_csv("step8_analytical_vs_numerical", ["check", "error"], rows)

    _, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    pp = np.logspace(-1.3, 1.3, 100)
    ax[0].loglog(pp, thiele_eta(pp), "k", label="analytical (Thiele)")
    ax[0].loglog(phis, eta_fv, "ro", label="radial finite volume")
    ax[0].set(xlabel="phi = R sqrt(k/D)", ylabel="effectiveness", title="Lumen: analytical vs numerical")
    ax[0].legend(fontsize=7)
    p = P_(T=343.15)
    t = np.linspace(0, p["t_batch"], 40)
    for mode, c in (("free", "C0"), ("enc", "C3")):
        ax[1].plot(t / 3600, conversion_vs_time(p, mode, t), c, label=f"{mode}: solver")
        ax[1].plot(t / 3600, ode_reference(p, mode, t), "k.", ms=4)
    ax[1].set(xlabel="time [h]", ylabel="X [-]", title="Solver (lines) vs ODE (dots), 70 C")
    ax[1].legend(fontsize=7)
    ax[2].semilogy(np.arange(1, N_CYC + 1), Xn, "C3o-", label="solver")
    ax[2].semilogy(np.arange(1, N_CYC + 1), Xan, "k--", label="analytical")
    ax[2].set(xlabel="cycle", ylabel="X (low conversion)", title="Cycle decay: analytical vs solver")
    ax[2].legend(fontsize=7)
    xx = np.arange(3)
    ax[3].bar(xx - 0.2, ST, 0.2, label="ST analytical")
    ax[3].bar(xx, st, 0.2, label="ST estimated")
    ax[3].bar(xx + 0.2, s1, 0.2, label="S1 estimated")
    ax[3].plot(xx + 0.2, S1, "k_", ms=14, label="S1 analytical")
    ax[3].set_xticks(xx)
    ax[3].set_xticklabels(["x1", "x2", "x3"])
    ax[3].set(title="Sobol estimator check (Ishigami)")
    ax[3].legend(fontsize=6)
    plt.tight_layout()
    save_figures()

    return {"rows": rows}


def run_part3():

    return {
        "section7": run_section7(),
        "section8": run_section8(),
        "section9": run_section9(),
        "section10": run_section10(),
    }


# ---- physical limits ---------------------------------------------------------------------------------------------
def test_conversion_is_a_fraction_and_below_equilibrium():
    rng = np.random.default_rng(1)
    for _ in range(40):
        p = P_(T=rng.uniform(298, 363), C_S0=10 ** rng.uniform(0.3, 1.7), C_N0=10 ** rng.uniform(0.3, 1.7),
                 N_shells=10 ** rng.uniform(14, 17), pH=rng.uniform(8, 9.5), gamma=10 ** rng.uniform(0, 2))
        for mode in ("free", "enc"):
            X = cycle_conversions(p, mode)
            assert np.all(X >= 0) and np.all(X <= 1)
            assert np.all(X <= X_eq_of(p) + 1e-9)


def test_equilibrium_satisfies_apparent_equilibrium_constant():
    p = P_()
    x = float(x_equilibrium(p["C_S0"], p["C_N0"], K_apparent(p["pH"])))
    K = x * x / ((p["C_S0"] - x) * (p["C_N0"] - x))
    assert abs(K - float(K_apparent(p["pH"]))) / K < 1e-10
    assert 0 < x < min(p["C_S0"], p["C_N0"])


def test_long_batch_reaches_equilibrium_without_deactivation():
    p = P_(Ed=1e12, t_batch=1e9)
    X = ode_reference(p, "free", np.array([0.0, 1e9]))[-1]
    assert abs(X - X_eq_of(p)) / X_eq_of(p) < 1e-6


# ---- numerical solver against an independent ODE integration -------------------------------------------------------
def test_table_solver_matches_solve_ivp():
    for mode in ("free", "enc"):
        for TC in (50, 70):
            p = P_(T=TC + 273.15)
            t = np.linspace(0, p["t_batch"], 25)
            err = np.max(np.abs(conversion_vs_time(p, mode, t, cycle=3) - ode_reference(p, mode, t, cycle=3)))
            assert err < 2e-5, (mode, TC, err)


def test_unchanged_kinetics_and_no_transport_resistance_reproduce_free_enzyme():
    p = P_(shell_kcat_ratio=1.0, shell_km_ratio=1.0, P_scale=1e8, gamma=1.0, ret_free=1.0, ret_enc=1.0)
    assert np.allclose(cycle_conversions(p, "enc"), cycle_conversions(p, "free"), atol=1e-6)


# ---- analytical results ----------------------------------------------------------------------------------------------
def test_initial_rate_matches_closed_form():
    p = P_()
    d = derive(p, "free")
    v = float(d["Vp"]) * (p["C_S0"] / d["Ks"]) * (p["C_N0"] / d["Kn"]) / ((1 + p["C_S0"] / d["Ks"]) * (1 + p["C_N0"] / d["Kn"]))
    assert abs(initial_rate(p, "free") - v) / v < 1e-9


def test_thiele_modulus_against_radial_finite_volume():
    Rin, D = 25e-9, 1e-9
    for phi in (0.3, 1.0, 5.0):
        eta = radial_fv(1.0, D * (phi / Rin) ** 2 * 1e3, 1e3, D, Rin, np.inf, 4 * np.pi * (29e-9) ** 2)
        assert abs(eta - thiele_eta(phi)) / thiele_eta(phi) < 1e-3


def test_well_mixed_lumen_matches_radial_model():
    Rin, D, A = 25e-9, 1e-9, 4 * np.pi * (29e-9) ** 2
    Vsh0 = KCAT_BD * 0.01 * 204 / N_A / (4 / 3 * np.pi * Rin ** 3)
    for scale in (1.0, 1e8):
        Da = Vsh0 * scale * (4 / 3 * np.pi * Rin ** 3) / (86.8 * DESIGN["P_S"] * A)
        e1 = well_mixed_eta(10.0, 86.8, Da)
        e2 = radial_fv(10.0, Vsh0 * scale, 86.8, D, Rin, DESIGN["P_S"], A)
        assert abs(e1 - e2) < 5e-3


def test_activity_decay_and_half_life_formula():
    for mode in ("free", "enc"):
        p = P_(T=343.15, ret_free=0.9, ret_enc=0.95, gamma=3.0)
        d = derive(p, mode)
        n_half = float(operational_half_life(p, mode))
        assert abs(float(activity_start(d, n_half)) - 0.5) < 1e-9


def test_low_conversion_cycle_decay_is_analytical():
    p = P_(T=343.15, N_shells=1e11)
    d = derive(p, "enc")
    X = cycle_conversions(p, "enc")
    Xan = np.array([initial_rate(p, "enc") * float(activity_start(d, i)) * float(tau_unit(d["kd"], p["t_batch"])) / p["C_S0"] for i in range(N_CYC)])
    assert np.max(np.abs(Xan - X) / X) < 5e-3


# ---- constants, trends, design -------------------------------------------------------------------------------------------
def test_deactivation_anchor_half_life_130_min_at_100C():
    assert abs(np.log(2) / float(kd_free(373.15, 100e3)) - 130 * 60) < 1e-6


def test_arrhenius_reference_value():
    assert abs(float(arrh(0.608, 24e3, T_KREF, T_KREF)) - 0.608) < 1e-12


def test_conversion_decreases_with_cycle_and_increases_with_enzyme_loading():
    X = cycle_conversions(P_(T=343.15), "enc")
    assert np.all(np.diff(X, axis=0) <= 1e-12)
    lo, hi = cycle_conversions(P_(N_shells=5e14), "free", 1)[0], cycle_conversions(P_(N_shells=2e15), "free", 1)[0]
    assert hi > lo


def test_more_washing_loss_or_less_stability_never_helps():
    base = cycle_conversions(P_(T=343.15, ret_enc=1.0, gamma=5.0), "enc")
    assert np.all(cycle_conversions(P_(T=343.15, ret_enc=0.9, gamma=5.0), "enc") <= base + 1e-12)
    assert np.all(cycle_conversions(P_(T=343.15, ret_enc=1.0, gamma=10.0), "enc") >= base - 1e-12)


def test_designed_shell_meets_all_constraints():
    g = DESIGN
    assert g["rp"] < 0.9 * r_enz and g["rp"] > r_NADH
    assert g["eps"] <= 0.30 and g["occ"] <= 0.40 and g["eta"] >= 0.99


def test_batch_time_reaches_90_percent_of_equilibrium():
    p = P_()
    assert conversion_vs_time(p, "free", np.array([p["t_batch"]]))[0] >= 0.9 * X_eq_of(p) - 1e-6


# ---- sensitivity-analysis machinery ----------------------------------------------------------------------------------------
def test_sobol_estimator_reproduces_ishigami_indices():
    s1, st, S1, ST = ishigami_check(m=12)
    assert np.max(np.abs(s1 - S1)) < 0.03 and np.max(np.abs(st - ST)) < 0.03


def test_sobol_sampling_stays_inside_parameter_ranges():
    names = list(UNC_A)
    U = np.random.default_rng(0).random((200, len(names)))
    phys = to_physical(U, names)
    for k in names:
        _, lo, hi, _ = UNC[k]
        assert np.all(phys[k] >= lo * (1 - 1e-12)) and np.all(phys[k] <= hi * (1 + 1e-12))


def run_tests():

    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}  {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return failed


# %% [markdown]
# ## Run

# %%
if __name__ == "__main__":

    if "--test" in sys.argv:
        sys.exit(1 if run_tests() else 0)
    results_part1 = run_part1()
    results_part2 = run_part2()
    results_part3 = run_part3()
