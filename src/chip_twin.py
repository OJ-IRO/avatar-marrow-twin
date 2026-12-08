"""
Mechanistic core of the AVATAR bone marrow chip digital twin.

Compartmental ODE model of hematopoiesis in the Chou et al. 2020
(Nat Biomed Eng 4:394-406) two-channel bone marrow chip, with a
four-component radiation survival term.

Everything here is specified in model-spec.md. Nothing is invented:
proliferation rates are derived from the published EdU labelling indices,
and all calibration targets are the anchors in calibration-data.md.
"""

import numpy as np
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------------------
# Compartments
# ---------------------------------------------------------------------------
# S   CD34+ stem/progenitor
# N1  immature neutrophil   (CD16lo)      proliferating
# N2  mature neutrophil     (CD16hi)      post-mitotic, in gel channel
# Nv  neutrophil in vascular channel      post-mitotic, intravasated
# E1  immature erythroid    (CD71+CD235-) proliferating
# E2  intermediate erythroid (CD71+CD235+) proliferating, transitional
# E3  mature erythroid      (CD71-CD235+) post-mitotic
# M   megakaryocyte         (CD41+)       minor lineage

NAMES = ["S", "N1", "N2", "Nv", "E1", "E2", "E3", "M"]
IDX = {n: i for i, n in enumerate(NAMES)}


# ---------------------------------------------------------------------------
# Proliferation rates derived from published EdU labelling indices
# ---------------------------------------------------------------------------
# A pulse of duration t_p labels every cell that passes through S phase
# during the pulse, so the labelling index is
#       LI = (t_p + T_S) / T_cycle
# with T_cycle = ln(2) / rho for a population growing at per-capita rate rho.
# Hence rho = LI * ln(2) / (t_p + T_S).
#
# Chou et al. used a 2 h EdU pulse. The labelling indices fix the RELATIVE
# rates exactly; the S-phase duration T_S sets their common scale and is the
# one estimated timescale (rho_dyn below; fitted value 4.7 h). S_PHASE_H = 8 h
# is only the textbook starting value.

EDU_PULSE_H = 2.0
S_PHASE_H = 8.0

# Measured labelling index at day 14 (calibration-data.md section A)
LABELLING_INDEX = {
    "E1": 0.42,   # Fig 2f
    "S":  0.30,   # Supp Fig 1h
    "N1": 0.21,   # Fig 2e
    "E2": 0.20,   # not reported separately; interpolated between E1 and E3
    "E3": 0.03,   # Fig 2f
    "N2": 0.02,   # Fig 2e
}


def rho_from_labelling_index(li, pulse_h=EDU_PULSE_H, ts_h=S_PHASE_H):
    """Per-day proliferation rate implied by an EdU labelling index."""
    return li * np.log(2.0) / ((pulse_h + ts_h) / 24.0)


RHO = {k: rho_from_labelling_index(v) for k, v in LABELLING_INDEX.items()}

# S-phase duration is not measured in the chip, so it is the one estimated
# timescale. The EdU indices fix the RELATIVE proliferation rates exactly;
# T_S sets the common scale. Physiological range for human hematopoietic
# progenitors is roughly 4-12 h.
def rho_dyn(ts_h):
    return {k: rho_from_labelling_index(LABELLING_INDEX[k], ts_h=ts_h)
            for k in ("S", "N1", "E1", "E2")}


# Post-mitotic compartments: the 2-3% labelling index is treated as
# background rather than real division, so their proliferation is zero in
# the dynamics. The measured fraction is still used in the radiation term.
RHO_DYN = rho_dyn(S_PHASE_H)

# Dividing fraction entering the radiation term (as measured)
DIVIDING_FRACTION = {
    "S": 0.30, "N1": 0.21, "N2": 0.02, "Nv": 0.02,
    "E1": 0.42, "E2": 0.20, "E3": 0.03, "M": 0.05,
}

LINEAGE = {  # 1 for erythroid, 0 otherwise
    "S": 0, "N1": 0, "N2": 0, "Nv": 0, "E1": 1, "E2": 1, "E3": 1, "M": 0,
}


# ---------------------------------------------------------------------------
# Fixed (non-estimated) kinetic parameters
# ---------------------------------------------------------------------------
FIXED = dict(
    delta_m=0.015,   # commitment to megakaryocyte, minor lineage
    lam_1=0.05,      # immature neutrophil death
    lam_e1=0.05,     # immature erythroid death
    lam_e2=0.05,     # intermediate erythroid death
    lam_v=0.15,      # clearance from vascular channel (perfused away)
    lam_m=0.10,      # megakaryocyte turnover
)

# Order of estimated parameters
FIT_NAMES = ["K", "delta_n", "delta_e", "mu_n", "mu_e", "mu_e2", "eps",
             "lam_2", "lam_e3", "T_S"]


def unpack(theta):
    p = dict(zip(FIT_NAMES, theta))
    p.update(FIXED)
    p["rho"] = rho_dyn(p["T_S"])
    return p


# ---------------------------------------------------------------------------
# The dynamics
# ---------------------------------------------------------------------------
def rhs(t, y, p):
    """Right-hand side. p may carry 'mat_boost', a multiplier on maturation
    rates representing radiation-driven differentiation of damaged
    progenitors (applied only after an insult)."""
    S, N1, N2, Nv, E1, E2, E3, M = np.maximum(y, 0.0)

    # Crowding: the gel channel fills and proliferation slows. Applied to
    # total cells in the gel channel (Nv has left it).
    gel_total = S + N1 + N2 + E1 + E2 + E3 + M
    c = max(0.0, 1.0 - gel_total / p["K"])

    delta_tot = p["delta_n"] + p["delta_e"] + p["delta_m"]
    rho = p["rho"]
    mb = p.get("mat_boost", 1.0)
    mu_n, mu_e, mu_e2 = p["mu_n"] * mb, p["mu_e"] * mb, p["mu_e2"] * mb

    dS = rho["S"] * S * c - delta_tot * S
    dN1 = p["delta_n"] * S + rho["N1"] * N1 * c - mu_n * N1 - p["lam_1"] * N1
    dN2 = mu_n * N1 - p["eps"] * N2 - p["lam_2"] * N2
    dNv = p["eps"] * N2 - p["lam_v"] * Nv
    dE1 = p["delta_e"] * S + rho["E1"] * E1 * c - mu_e * E1 - p["lam_e1"] * E1
    dE2 = (mu_e * E1 + rho["E2"] * E2 * c
           - mu_e2 * E2 - p["lam_e2"] * E2)
    dE3 = mu_e2 * E2 - p["lam_e3"] * E3
    dM = p["delta_m"] * S - p["lam_m"] * M

    return [dS, dN1, dN2, dNv, dE1, dE2, dE3, dM]


Y0 = np.array([1e4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # 1e4 CD34+ seeded, day 0


def simulate(theta, t_eval, y0=None, insult=None, t_insult=None,
             mat_boost=1.0):
    """
    Integrate the chip from day 0.

    insult      dict compartment -> survival fraction, applied instantaneously
    t_insult    day at which it is applied
    mat_boost   multiplier on maturation rates after the insult
    """
    p = unpack(theta)
    p_post = dict(p); p_post["mat_boost"] = mat_boost
    y0 = Y0.copy() if y0 is None else np.asarray(y0, float).copy()
    t_eval = np.atleast_1d(np.asarray(t_eval, float))

    def run(t0, t1, y_start, out_times, par=None):
        par = p if par is None else par
        if len(out_times) == 0:
            sol = solve_ivp(rhs, (t0, t1), y_start, args=(par,),
                            method="LSODA", rtol=1e-8, atol=1e-3)
            return sol.y[:, -1], np.empty((len(NAMES), 0))
        sol = solve_ivp(rhs, (t0, t1), y_start, args=(par,), t_eval=out_times,
                        method="LSODA", rtol=1e-8, atol=1e-3, dense_output=True)
        return sol.sol(t1), sol.y

    if insult is None:
        _, Y = run(0.0, max(t_eval.max(), 1e-6), y0, t_eval)
        return Y

    pre = t_eval[t_eval < t_insult]
    post = t_eval[t_eval >= t_insult]
    y_at, Ypre = run(0.0, t_insult, y0, pre)
    surv = np.array([insult.get(n, 1.0) for n in NAMES])
    y_at = np.maximum(y_at, 0.0) * surv
    if len(post):
        _, Ypost = run(t_insult, post.max(), y_at, post, par=p_post)
    else:
        Ypost = np.empty((len(NAMES), 0))
    return np.concatenate([Ypre, Ypost], axis=1)


# ---------------------------------------------------------------------------
# Readouts the experiment actually measures
# ---------------------------------------------------------------------------
def readouts(Y):
    """Y is (n_comp, n_times). Returns the quantities Chou et al. report."""
    S, N1, N2, Nv, E1, E2, E3, M = Y
    return dict(
        S=S, N1=N1, N2=N2, Nv=Nv, E1=E1, E2=E2, E3=E3, M=M,
        neutrophil=N1 + N2 + Nv,
        erythroid=E1 + E2 + E3,
        gel_total=S + N1 + N2 + E1 + E2 + E3 + M,
        total=S + N1 + N2 + Nv + E1 + E2 + E3 + M,
    )


# ---------------------------------------------------------------------------
# Four-component radiation survival
# ---------------------------------------------------------------------------
# alpha_X = a_base + a_prolif * f_X + a_lin * [erythroid] + a_stem * [CD34+]
# survival = exp(-alpha*D - beta*D^2), beta = alpha / (alpha/beta)
#
# The fitted model sets beta = 0 (pure exponential survival): run_chip_radiation
# passes alpha/beta = 1e6. Left free, beta is unidentifiable from 2-4 dose
# points over 0-4 Gy: raising the cap on alpha/beta simply moved the estimate
# to the new cap. ALPHA_BETA_RATIO below is only the fallback used when a
# caller passes no ratio; no reported result depends on it.

ALPHA_BETA_RATIO = 10.0
RAD_NAMES = ["a_base", "a_prolif", "a_lin", "a_stem", "alpha_beta",
             "kappa"]


def alpha_for(compartment, rad):
    a_base, a_prolif, a_lin, a_stem = rad[:4]
    return (a_base
            + a_prolif * DIVIDING_FRACTION[compartment]
            + a_lin * LINEAGE[compartment]
            + a_stem * (compartment == "S"))


def survival(compartment, dose, rad, alpha_beta=None):
    a = alpha_for(compartment, rad)
    if alpha_beta is None:
        alpha_beta = rad[4] if len(rad) > 4 else ALPHA_BETA_RATIO
    b = a / alpha_beta
    return float(np.exp(-a * dose - b * dose * dose))


def survival_dict(dose, rad, alpha_beta=None):
    return {n: survival(n, dose, rad, alpha_beta) for n in NAMES}
