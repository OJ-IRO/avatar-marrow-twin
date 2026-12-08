"""
Tier 0: the hierarchy ON MECHANISTIC PARAMETERS.

This is the architecture's central claim (white paper §3.3) and until now it was
described but never fitted. Tiers 1-3 demonstrated a mechanistic model fitted by
least squares, and separately a hierarchical model on biomarkers. This script
fits the combination: a Bayesian hierarchy placed on the parameters of the
mechanistic chip model, across a crew.

The claim being tested is specific and falsifiable:

    Because the hierarchy sits on mechanistic parameters rather than on
    measurements, borrowing happens INDEPENDENTLY PER BIOLOGICAL PROPERTY.
    A crew that genuinely differs in one property while sharing another
    should produce strong pooling on the shared property and weak pooling
    on the differing one, within a single fit.

A biomarker-level hierarchy cannot express this: it pools per measured
quantity, and every measurement here depends on both properties at once.

Design. AVATAR chip readouts are not released, so this runs on simulated crew
data at known truth -- which is what Tier 0 is for, and is the only honest way
to show parameter recovery and interval calibration. Four astronauts, chips
irradiated at day 10 and read at day 14, exactly as the published experiment
was run. Kinetics are FROZEN from run_chip_calibration.py, so the crew shares
one chip biology and differs only in radiation response.

Two mechanistic properties vary per astronaut:

    a_stem   stem-specific radiosensitivity   -- TRULY DIFFERENT across crew
    kappa    radiation-driven differentiation -- TRULY SHARED across crew

The forward model is the real ODE. Because only the radiation parameters vary,
the day 0-10 trajectory is common to the whole crew and is solved once; each
astronaut needs only the short day 10-14 leg. The map from (a_stem, kappa) to
the day-14 readouts is smooth in two dimensions, so it is tabulated on a grid
once and interpolated during sampling.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import chip_twin as ct

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True)

T_IRR, T_READ = 10.0, 14.0
DOSES = (1.0, 2.0, 4.0)
READOUTS = ("S", "total")
N_CREW = 4
CHIPS_PER_ASTRONAUT = 3
SEED = 20261125


# ---------------------------------------------------------------------------
# Forward model
# ---------------------------------------------------------------------------
def build_forward(theta_core, rad_base):
    """Tabulate log(readout / control) over (a_stem, kappa) for each dose."""
    from scipy.interpolate import RegularGridInterpolator

    # control and the shared pre-exposure state, solved once
    ctrl = ct.readouts(ct.simulate(theta_core, np.array([T_READ])))
    ctrl = {r: float(ctrl[r][0]) for r in READOUTS}
    y10 = ct.simulate(theta_core, np.array([T_IRR]))[:, 0]

    a_grid = np.linspace(0.45, 2.10, 34)
    k_grid = np.linspace(0.00, 0.70, 29)

    table = np.empty((len(DOSES), len(READOUTS), a_grid.size, k_grid.size))
    for ia, a_stem in enumerate(a_grid):
        rad = np.array(rad_base, float)
        rad[3] = a_stem
        for id_, dose in enumerate(DOSES):
            surv = np.array([ct.survival(n, dose, rad) for n in ct.NAMES])
            y_at = np.maximum(y10, 0.0) * surv
            for ik, kappa in enumerate(k_grid):
                # simulate() starts at day 0, so integrate the short
                # post-exposure leg directly from the scaled state
                Y = _leg(theta_core, y_at, 1.0 + kappa * dose)
                R = ct.readouts(Y[:, None])
                for ir, r in enumerate(READOUTS):
                    table[id_, ir, ia, ik] = np.log(
                        max(float(R[r][0]), 1e-12) / ctrl[r])

    interps = [[RegularGridInterpolator((a_grid, k_grid), table[d, r],
                                        bounds_error=False, fill_value=None)
                for r in range(len(READOUTS))] for d in range(len(DOSES))]

    def forward(a_stem, kappa):
        """(n_crew,) parameters -> (n_crew, n_dose, n_readout) log ratios."""
        pts = np.column_stack([np.clip(a_stem, a_grid[0], a_grid[-1]),
                               np.clip(kappa, k_grid[0], k_grid[-1])])
        out = np.empty((len(a_stem), len(DOSES), len(READOUTS)))
        for d in range(len(DOSES)):
            for r in range(len(READOUTS)):
                out[:, d, r] = interps[d][r](pts)
        return out

    return forward, ctrl


def _leg(theta_core, y_start, mat_boost):
    """Integrate the day 10 -> 14 leg from a post-exposure state."""
    from scipy.integrate import solve_ivp
    p = ct.unpack(theta_core)
    p = dict(p)
    p["mat_boost"] = mat_boost
    sol = solve_ivp(ct.rhs, (T_IRR, T_READ), np.maximum(y_start, 0.0),
                    args=(p,), method="LSODA", rtol=1e-8, atol=1e-3)
    return sol.y[:, -1]


# ---------------------------------------------------------------------------
POLY_DEGREE = 6
TERMS = [(i, j) for i in range(POLY_DEGREE + 1)
         for j in range(POLY_DEGREE + 1) if i + j <= POLY_DEGREE]
A_LO, A_HI = 0.50, 1.95
K_LO, K_HI = 0.00, 0.60


def fit_surrogate(forward):
    """Degree-5 polynomial in (a_stem, kappa) for each dose and readout.

    The ODE forward map is smooth in these two parameters, so a polynomial
    reproduces it to far below the measurement noise and, unlike a lookup
    table, is differentiable -- which lets the hierarchy be sampled with NUTS
    rather than a random-walk method.
    """
    # The domain is exactly the truncation range the sampler can reach, so
    # the surrogate is never extrapolated. Widening it past this degrades
    # the fit sharply, because CD34+ survival collapses in the far corner.
    a = np.linspace(A_LO, A_HI, 30)
    k = np.linspace(K_LO, K_HI, 25)
    A, K = np.meshgrid(a, k, indexing="ij")
    pa, pk = A.ravel(), K.ravel()
    Y = forward(pa, pk)
    X = np.column_stack([pa ** i * pk ** j for i, j in TERMS])
    C = np.empty((len(DOSES), len(READOUTS), len(TERMS)))
    worst = 0.0
    for d in range(len(DOSES)):
        for r in range(len(READOUTS)):
            c, *_ = np.linalg.lstsq(X, Y[:, d, r], rcond=None)
            C[d, r] = c
            worst = max(worst, float(np.abs(X @ c - Y[:, d, r]).max()))
    return C, worst


def run_crew(C, n_crew, rad_base, sigma_true, seed, label):
    """Simulate a crew at known truth, fit the hierarchy, report."""
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    rng = np.random.default_rng(seed)
    MU_STEM, TAU_STEM = float(rad_base[3]), 0.26   # genuinely varies
    MU_KAP, TAU_KAP = float(rad_base[5]), 0.004    # effectively shared

    a_true = np.clip(rng.normal(MU_STEM, TAU_STEM, n_crew), A_LO + .1, A_HI - .1)
    k_true = np.clip(rng.normal(MU_KAP, TAU_KAP, n_crew), K_LO, K_HI - .1)

    pow_a = np.array([i for i, _ in TERMS], float)
    pow_k = np.array([j for _, j in TERMS], float)

    def poly(a, k):
        X = (a[:, None] ** pow_a[None, :]) * (k[:, None] ** pow_k[None, :])
        return np.tensordot(X, C, axes=[[1], [2]])

    mu_true = poly(a_true, k_true)
    obs = (mu_true[:, :, :, None]
           + rng.normal(0.0, sigma_true,
                        mu_true.shape + (CHIPS_PER_ASTRONAUT,)))

    with pm.Model() as model:
        mu_s = pm.Normal("mu_stem", 1.2, 0.6)
        mu_k = pm.Normal("mu_kap", 0.26, 0.20)
        # IDENTICAL priors on both variance components, so any separation
        # between them is produced by the data and not by the prior.
        tau_s = pm.HalfNormal("tau_stem", 0.30)
        tau_k = pm.HalfNormal("tau_kap", 0.30)

        # Centred parameterisation. Each astronaut contributes 18
        # observations, so the per-group data are strongly informative and
        # the centred form samples far better than the non-centred one,
        # which funnels when tau is near zero.
        a_i = pm.TruncatedNormal("a_stem", mu=mu_s, sigma=tau_s,
                                 lower=A_LO, upper=A_HI, shape=n_crew,
                                 initval=np.full(n_crew, 1.2))
        # Mixed parameterisation. a_stem is strongly identified per
        # astronaut, so it is centred. kappa is near-shared, which drives
        # tau_kap toward zero and funnels the centred form, so it is
        # non-centred. This is the standard remedy, applied per parameter.
        z_k = pm.Normal("z_k", 0.0, 1.0, shape=n_crew)
        k_i = pm.Deterministic("kappa", mu_k + tau_k * z_k)

        X = (a_i[:, None] ** pow_a[None, :]) * (k_i[:, None] ** pow_k[None, :])
        mu = pt.tensordot(X, pt.as_tensor_variable(C), axes=[[1], [2]])

        sigma = pm.HalfNormal("sigma", 0.25)
        pm.Normal("obs", mu=mu[:, :, :, None], sigma=sigma, observed=obs)

        idata = pm.sample(draws=4000, tune=4000, chains=4, cores=4,
                          target_accept=0.995, random_seed=seed,
                          progressbar=False)

    def post(name):
        v = idata.posterior[name].values
        return v.reshape(-1, *v.shape[2:])

    def q(x, p):
        return float(np.quantile(x, p))

    ts, tk = post("tau_stem"), post("tau_kap")
    ai, ki = post("a_stem"), post("kappa")
    se = sigma_true / np.sqrt(CHIPS_PER_ASTRONAUT * len(DOSES) * len(READOUTS))
    lam_s = ts ** 2 / (ts ** 2 + se ** 2)
    lam_k = tk ** 2 / (tk ** 2 + se ** 2)

    summ = az.summary(idata, var_names=["mu_stem", "tau_stem", "mu_kap",
                                        "tau_kap", "sigma"])
    rhat, ess = float(summ["r_hat"].max()), float(summ["ess_bulk"].min())
    ndiv = int(idata.sample_stats["diverging"].values.sum())

    cov = []
    for i in range(n_crew):
        cov.append(q(ai[:, i], .05) <= a_true[i] <= q(ai[:, i], .95))
    for i in range(n_crew):
        cov.append(q(ki[:, i], .05) <= k_true[i] <= q(ki[:, i], .95))
    rmse = float(np.sqrt(np.mean((np.median(ai, axis=0) - a_true) ** 2)))

    print(f"\n{'=' * 74}")
    print(f"CREW OF {n_crew}   ({label})")
    print("=" * 74)
    print(f"  sampling: max R-hat {rhat:.3f}, min ESS {ess:.0f}, "
          f"{ndiv} divergences"
          f"   {'OK' if rhat < 1.01 and ess > 200 and ndiv == 0 else 'CHECK'}")
    print(f"\n  between-astronaut SD        posterior median [90% CI]      true")
    print(f"    stem radiosensitivity     {q(ts,.5):.3f}  [{q(ts,.05):.3f}, "
          f"{q(ts,.95):.3f}]      {TAU_STEM:.3f}")
    print(f"    differentiation shift     {q(tk,.5):.3f}  [{q(tk,.05):.3f}, "
          f"{q(tk,.95):.3f}]      {TAU_KAP:.3f}")
    print(f"\n  P(tau_stem > tau_kappa) = {float((ts > tk).mean()):.3f}")
    print(f"  borrowing weight   stem {np.median(lam_s):.2f}"
          f"   differentiation {np.median(lam_k):.2f}")
    print(f"\n  RMSE on stem radiosensitivity {rmse:.3f}"
          f"  (between-astronaut SD {TAU_STEM})")
    print(f"  90% intervals covering truth  {sum(cov)}/{len(cov)}")

    return dict(n_crew=n_crew, rhat=rhat, ess=ess, divergences=ndiv,
                tau_stem=[q(ts, .05), q(ts, .5), q(ts, .95)],
                tau_kap=[q(tk, .05), q(tk, .5), q(tk, .95)],
                p_separated=float((ts > tk).mean()),
                lam_stem=float(np.median(lam_s)),
                lam_kap=float(np.median(lam_k)),
                rmse=rmse, coverage=f"{sum(cov)}/{len(cov)}",
                a_true=a_true.tolist(),
                a_post=[[q(ai[:, i], .05), q(ai[:, i], .5), q(ai[:, i], .95)]
                        for i in range(n_crew)],
                tau_stem_draws=ts[::20].tolist(),
                tau_kap_draws=tk[::20].tolist())


def main():
    core = json.loads((RES / "chip_core_params.json").read_text())
    radj = json.loads((RES / "chip_radiation_params.json").read_text())
    theta_core = np.array([core["fitted"][n] for n in ct.FIT_NAMES])
    rad_base = np.array([radj["rad"][n] for n in ct.RAD_NAMES])

    print("tabulating the ODE forward map over (a_stem, kappa) ...", flush=True)
    forward, _ = build_forward(theta_core, rad_base)
    C, worst = fit_surrogate(forward)
    print(f"  degree-{POLY_DEGREE} surrogate: max error {worst:.5f} log-units "
          f"over the sampled domain (measurement noise is 0.13)")
    assert worst < 0.01, "surrogate too coarse to trust"

    out = {"surrogate_max_error": worst, "runs": []}
    for n_crew, label in ((4, "the Artemis II mission size"),
                          (12, "three missions' worth of crew")):
        out["runs"].append(run_crew(C, n_crew, rad_base, 0.13,
                                    SEED + n_crew, label))

    json.dump(out, open(RES / "chip_hierarchy.json", "w"), indent=2)
    print(f"\nwrote {RES/'chip_hierarchy.json'}")
    make_figure(out)


def make_figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from slide_theme import BG, INK, BODY, BLUE, ORANGE, GREY, RULE, rc

    plt.rcParams.update(rc())
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.3))

    ax = axes[0]
    for col, run in zip((0, 1), out["runs"]):
        for off, key, c, lab in ((-0.17, "tau_stem", BLUE, "stem radiosensitivity"),
                                 (0.17, "tau_kap", ORANGE, "differentiation shift")):
            lo, mid, hi = run[key]
            # alpha blends toward black on the dark deck, so keep it high
            ax.plot([col + off, col + off], [lo, hi], "-", color=c, lw=7,
                    alpha=0.85, solid_capstyle="round")
            ax.plot(col + off, mid, "o", color=c, ms=13,
                    label=lab if col == 0 else None)
    ax.axhline(0.26, color=BLUE, ls=":", lw=2)
    ax.axhline(0.004, color=ORANGE, ls=":", lw=2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"crew of {r['n_crew']}" for r in out["runs"]])
    ax.set_ylabel("between-astronaut SD (τ)")
    ax.set_title("Dotted lines are the true values", fontsize=18, loc="left",
                 color=BODY)
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1]
    run = out["runs"][0]
    a_true = np.array(run["a_true"])
    order = np.argsort(a_true)
    for n, i in enumerate(order):
        lo, mid, hi = run["a_post"][i]
        ax.plot([lo, hi], [n, n], "-", color=BLUE, lw=4, alpha=0.9)
        ax.plot(mid, n, "o", color=BLUE, ms=13)
        ax.plot(a_true[i], n, "D", color=INK, ms=11, zorder=5)
    ax.plot([], [], "D", color=INK, ms=10, label="true value")
    ax.plot([], [], "o", color=BLUE, ms=11, label="posterior, 90% interval")
    ax.set_yticks(range(len(a_true)))
    ax.set_yticklabels([f"astronaut {i + 1}" for i in order])
    ax.set_xlabel("stem radiosensitivity  (Gy$^{-1}$)")
    ax.set_title("Crew of 4: per-astronaut recovery", fontsize=18, loc="left",
                 color=BODY)
    ax.legend(frameon=False, loc="lower right")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "slide_hierarchy.png", dpi=170)
    print(f"wrote {FIG/'slide_hierarchy.png'}")


if __name__ == "__main__":
    main()
