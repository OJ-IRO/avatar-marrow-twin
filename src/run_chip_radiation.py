"""
Tier 1/2, stage 2: fit the four-component radiation structure, then predict
held-out observations the model never saw.

Design:
  FIT SET      Fig 4b   differentiated compartments (E1,E3,N1,N2) at 1 and 4 Gy
               Supp 5a  CD34+ at 1 and 2 Gy
               -> 10 observations, 5 free parameters (beta fixed at 0)

  HELD OUT     Supp 5a  total cells at 1, 2 and 4 Gy
               Supp 5a  CD34+ at 4 Gy          (extrapolation beyond fit doses)
               Supp 5b  5-donor replication, total and CD34+ at 1 and 2 Gy
               -> 8 observations, never used in fitting

The kinetic core is FROZEN from run_chip_calibration.py (untreated data only).
Irradiation is applied at day 10 and the model is read out at day 14, which is
exactly how the experiment was run - so the comparison includes four days of
altered dynamics, not instantaneous kill.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import chip_twin as ct

RES = Path(__file__).resolve().parents[1] / "results"
T_IRR, T_READ = 10.0, 14.0

# ---------------------------------------------------------------------------
# Fig 4b values are EXACT, extracted from the vector PDF by
# extract_chou_figures.py (bar heights from the content stream).
# Supplementary Fig 5a is a raster image but was measured in pixels by
# digitise_supplementary.py, validated against an overlay. Only the five-donor
# panel (Supp Fig 5b, used for the donor hold-out) remains a figure read.
FIT_OBS = [
    # (readout, dose, observed fraction of control, source)
    ("E1", 1.0, 0.457, "Fig 4b exact"),
    ("E1", 4.0, 0.015, "Fig 4b exact"),
    ("E3", 1.0, 0.766, "Fig 4b exact"),
    ("E3", 4.0, 0.373, "Fig 4b exact"),
    ("N1", 1.0, 0.768, "Fig 4b exact"),
    ("N1", 4.0, 0.135, "Fig 4b exact"),
    ("N2", 1.0, 0.887, "Fig 4b exact"),
    ("N2", 4.0, 0.374, "Fig 4b exact"),
    ("S",  1.0, 0.267, "Supp Fig 5a digitised"),
    ("S",  2.0, 0.078, "Supp Fig 5a digitised"),
]

HELDOUT_OBS = [
    ("total", 1.0, 0.712, "Supp Fig 5a digitised"),
    ("total", 2.0, 0.406, "Supp Fig 5a digitised"),
    ("total", 4.0, 0.164, "Supp Fig 5a digitised"),
    ("S",     4.0, 0.007, "Supp Fig 5a digitised, beyond fit doses"),
]

# Five independent donors, Supp Fig 5b - a different donor panel entirely
DONOR_OBS = [
    ("total", 1.0, 0.77, "Supp Fig 5b  5 donors"),
    ("total", 2.0, 0.48, "Supp Fig 5b  5 donors"),
    ("S",     1.0, 0.40, "Supp Fig 5b  5 donors"),
    ("S",     2.0, 0.17, "Supp Fig 5b  5 donors"),
]


def load_core():
    d = json.loads((RES / "chip_core_params.json").read_text())
    return np.array([d["fitted"][n] for n in ct.FIT_NAMES])


def predict_fraction(theta_core, rad, readout, dose):
    """Model value as a fraction of the unirradiated control at day 14.

    Radiation both kills and accelerates differentiation of surviving damaged
    progenitors; the latter is one parameter, kappa, applied as a multiplier
    (1 + kappa*D) on maturation rates after exposure.
    """
    times = np.array([T_READ])
    ctrl = ct.readouts(ct.simulate(theta_core, times))[readout][0]
    surv = ct.survival_dict(dose, rad)
    kappa = rad[5] if len(rad) > 5 else 0.0
    irr = ct.readouts(ct.simulate(theta_core, times, insult=surv,
                                  t_insult=T_IRR,
                                  mat_boost=1.0 + kappa * dose))[readout][0]
    return irr / max(ctrl, 1e-12)


def main():
    theta_core = load_core()

    def resid(rad):
        out = []
        for readout, dose, obs, _ in FIT_OBS:
            pred = predict_fraction(theta_core, rad, readout, dose)
            # fit in log space: these span 0.006 to 0.88
            out.append(np.log(max(pred, 1e-6)) - np.log(obs))
        return np.array(out)

    # beta is FIXED AT ZERO, not estimated. Left free it is unidentifiable:
    # raising the alpha/beta bound from 60 to 400 simply moved the estimate
    # from 60 to 300, i.e. the fit drives beta toward zero whatever cap it is
    # given. Over 0-4 Gy with four dose points the chip cannot constrain
    # curvature, so the survival relationship is taken as pure exponential.
    # This is a declared modelling choice, not a fitted result.
    ALPHA_BETA_FIXED = 1.0e6          # beta = alpha / this, numerically zero

    def expand(free):
        a_base, a_prolif, a_lin, a_stem, kappa = free
        return np.array([a_base, a_prolif, a_lin, a_stem,
                         ALPHA_BETA_FIXED, kappa])

    best = None
    rng = np.random.default_rng(1)
    p0 = np.array([0.12, 0.90, 0.35, 0.80, 0.30])
    lo = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    hi = np.array([2.0, 8.0, 4.0, 6.0, 2.0])
    for i in range(24):
        start = p0 if i == 0 else np.clip(p0 * np.exp(rng.normal(0, 0.4, 5)), lo + 1e-6, hi)
        try:
            sol = least_squares(lambda f: resid(expand(f)), start, bounds=(lo, hi),
                                xtol=1e-12, ftol=1e-12, max_nfev=600)
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    rad = expand(best.x)

    print("=" * 74)
    print("FOUR-COMPONENT RADIATION STRUCTURE")
    print("=" * 74)
    print("\nalpha_X = a_base + a_prolif*f_X + a_lin*[erythroid] + a_stem*[CD34+]")
    print("beta_X  = 0: four dose points over 0-4 Gy cannot identify\n"
          "          curvature, so beta is fixed, not fitted\n")
    for n, v in zip(ct.RAD_NAMES, rad):
        print(f"  {n:<10s} = {v:6.3f}")

    print("\nImplied alpha by compartment (Gy^-1), most sensitive first:")
    rows = sorted(ct.NAMES, key=lambda n: -ct.alpha_for(n, rad))
    for n in rows:
        print(f"  {n:<3s} alpha = {ct.alpha_for(n, rad):5.3f}   "
              f"f_div = {ct.DIVIDING_FRACTION[n]:.2f}")
    order = " > ".join(rows)
    print(f"\n  model ordering  : {order}")
    print("  published order : S > E1 > E3 ~ N1 > N2")

    def table(title, obs_list):
        print(f"\n{title}")
        print(f"  {'observation':<34s} {'obs':>7s} {'model':>7s} {'ratio':>7s}")
        errs = []
        for readout, dose, obs, src in obs_list:
            pred = predict_fraction(theta_core, rad, readout, dose)
            errs.append(abs(np.log(max(pred, 1e-6) / obs)))
            label = f"{readout} @ {dose:g} Gy  {src.split('  ')[0]}"
            print(f"  {label:<34s} {obs:7.3f} {pred:7.3f} {pred/obs:7.2f}")
        gm = float(np.exp(np.mean(errs)))
        print(f"  -> mean absolute fold error {gm:.2f}x")
        return gm

    gm_fit = table("FIT SET (10 observations, 5 free parameters)", FIT_OBS)
    gm_held = table("HELD OUT - never used in fitting", HELDOUT_OBS)
    gm_donor = table("HELD OUT - five independent donors (Supp Fig 5b)", DONOR_OBS)

    json.dump({"rad": dict(zip(ct.RAD_NAMES, rad.tolist())),
               "alpha": {n: ct.alpha_for(n, rad) for n in ct.NAMES},
               "fold_error_fit": gm_fit,
               "fold_error_heldout": gm_held,
               "fold_error_donors": gm_donor,
               "ordering": rows},
              open(RES / "chip_radiation_params.json", "w"), indent=2)
    print(f"\nwrote {RES/'chip_radiation_params.json'}")


if __name__ == "__main__":
    main()
