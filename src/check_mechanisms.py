"""
Checks on the differentiate-vs-retain result from run_chip_multimodal.py.

  1. How strongly does the real cytometry prefer one reading, and at what
     measurement noise does the preference vanish?
  2. A combined model with BOTH kappa and eta free: does the fit pick one?
  3. Does the choice matter operationally? Day-28 recovery under each.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import chip_twin as ct
import run_chip_multimodal as mm
from run_chip_radiation import FIT_OBS, HELDOUT_OBS, DONOR_OBS

RES = Path(__file__).resolve().parents[1] / "results"
theta = np.array([json.loads((RES / "chip_core_params.json").read_text())
                  ["fitted"][n] for n in ct.FIT_NAMES])
fw = mm.Forward(theta)
real = json.loads((RES / "chip_multimodal.json").read_text())["real"]
obs = np.array([np.log(o) for _, _, o, _ in FIT_OBS])

# ---------------------------------------------------------------- 1
print("=" * 72)
print("1. Strength of preference on the real cytometry")
print("=" * 72)
ss = {}
for fam in ("differentiate", "retain", "kill"):
    pred = mm.predict(fw, fam, np.array(real[fam]["params"]))["cyto"]
    ss[fam] = float(np.sum((pred - obs) ** 2))
    print(f"  {fam:<14s} sum of squared log residuals {ss[fam]:.4f}"
          f"   (RMS {np.sqrt(ss[fam]/len(obs)):.3f})")
d_ss = ss["differentiate"] - ss["retain"]
print(f"\n  log likelihood ratio, retain over differentiate, = {d_ss:.4f} / (2 sigma^2)")
for s in (0.10, 0.13, 0.20, 0.25, 0.30, 0.40):
    print(f"    sigma {s:.2f}:  log LR {d_ss / (2 * s * s):6.2f}"
          f"   ->  odds {np.exp(d_ss / (2 * s * s)):8.1f} : 1")
s_half = np.sqrt(d_ss / (2 * np.log(3)))
print(f"  odds fall below 3:1 (weak) once sigma exceeds {s_half:.2f}")
rms_best = np.sqrt(min(ss.values()) / (len(obs) - 5))
print(f"  residual SD of the better model (10 obs, 5 params): {rms_best:.3f}")

# ---------------------------------------------------------------- 1b
# The preference rests mostly on one observation (mature erythroid at 4 Gy).
# Refit BOTH families without it and recompute the odds, rather than reusing
# the 10-point fits.
print("\n  Without mature erythroid at 4 Gy (both families refitted on 9 points):")
drop = [i for i, (r, d, _, _) in enumerate(FIT_OBS) if (r, d) == ("E3", 4.0)][0]
keep = [i for i in range(len(FIT_OBS)) if i != drop]
ss9 = {}
for fam in ("differentiate", "retain"):
    def r9(f, fam=fam):
        return (mm.predict(fw, fam, f)["cyto"] - obs)[keep]
    starts = mm.multistart(fam, 16, 7) + [np.array(real[fam]["params"])]
    best9 = None
    for s0 in starts:
        famd = mm.FAMILIES[fam]
        sol = least_squares(r9, np.clip(s0, famd["lo"] + 1e-6, famd["hi"] - 1e-6),
                            bounds=(famd["lo"], famd["hi"]), xtol=1e-10,
                            ftol=1e-10, max_nfev=400)
        if best9 is None or sol.cost < best9.cost:
            best9 = sol
    ss9[fam] = float(2 * best9.cost)
    print(f"    {fam:<14s} sum of squared log residuals {ss9[fam]:.4f}")
d9 = ss9["differentiate"] - ss9["retain"]
for s in (0.20, rms_best, 0.30):
    print(f"    sigma {s:.3f}:  log LR {d9 / (2 * s * s):5.2f}   ->  odds "
          f"{np.exp(d9 / (2 * s * s)):6.1f} : 1")
odds9 = float(np.exp(d9 / (2 * rms_best ** 2)))
odds10 = float(np.exp(d_ss / (2 * rms_best ** 2)))
print(f"  at the residual SD {rms_best:.3f}: odds {odds10:.0f}:1 with all ten points,"
      f" {odds9:.1f}:1 without the one")

# ---------------------------------------------------------------- 2
print("\n" + "=" * 72)
print("2. Combined model: kappa AND eta free (6 parameters)")
print("=" * 72)


def run_both(f):
    a_base, a_prolif, a_lin, a_stem, kappa, eta = f
    rad = np.array([a_base, a_prolif, a_lin, a_stem, 1e6, kappa])
    alphas = {n: ct.alpha_for(n, rad) for n in ct.NAMES}
    return fw.run(alphas, kappa, eta)


def resid_both(f):
    runs = run_both(f)
    return np.array([np.log(mm.readout(runs[d]["y"], r) / mm.readout(fw.ctrl, r))
                     for r, d, _, _ in FIT_OBS]) - obs


rng = np.random.default_rng(5)
lo, hi = np.zeros(6), np.array([2, 8, 4, 6, 2, 5.0])
best = None
for i in range(24):
    s = np.array([0.11, 0.5, 0.2, 1.3, 0.3, 0.5]) * np.exp(rng.normal(0, 0.6, 6))
    sol = least_squares(resid_both, np.clip(s, lo + 1e-6, hi - 1e-6),
                        bounds=(lo, hi), xtol=1e-10, ftol=1e-10, max_nfev=500)
    if best is None or sol.cost < best.cost:
        best = sol
names = ["a_base", "a_prolif", "a_lin", "a_stem", "kappa", "eta"]
for n, v in zip(names, best.x):
    print(f"  {n:<9s} {v:6.3f}")
print(f"  RMS log residual {np.sqrt(2*best.cost/len(obs)):.3f}"
      f"  (fold {np.exp(np.mean(np.abs(resid_both(best.x)))):.2f}x)")

# ---------------------------------------------------------------- 3
print("\n" + "=" * 72)
print("3. Does the mechanism matter? Day-28 state after exposure at day 10")
print("=" * 72)


def to_day28(family, dose):
    alphas, kappa, eta = mm.FAMILIES[family]["map"](np.array(real[family]["params"]))
    surv = np.array([np.exp(-alphas[n] * dose) for n in ct.NAMES])
    p = fw.p
    r = 1.0 + eta * dose
    par = dict(p, mat_boost=1.0 + kappa * dose,
               lam_2=p["lam_2"] / r, eps=p["eps"] / r, lam_e3=p["lam_e3"] / r)
    sol = solve_ivp(ct.rhs, (10.0, 28.0), fw.y10 * surv, args=(par,),
                    method="LSODA", rtol=1e-8, atol=1e-3)
    return sol.y[:, -1]


ctrl = solve_ivp(ct.rhs, (10.0, 28.0), fw.y10, args=(fw.p,),
                 method="LSODA", rtol=1e-8, atol=1e-3).y[:, -1]
R = lambda y: ct.readouts(y[:, None])
rc = R(ctrl)
print(f"  {'':<8s}{'':<14s}{'CD34+':>9s}{'neutro gel':>12s}{'neutro vasc':>13s}{'erythroid':>11s}")
out3 = {}
for dose in (1.0, 2.0, 4.0):
    for fam in ("differentiate", "retain"):
        r = R(to_day28(fam, dose))
        row = dict(S=r["S"][0] / rc["S"][0],
                   gel_neut=(r["N1"][0] + r["N2"][0]) / (rc["N1"][0] + rc["N2"][0]),
                   vasc_neut=r["Nv"][0] / rc["Nv"][0],
                   ery=r["erythroid"][0] / rc["erythroid"][0])
        out3[f"{fam} {dose:g}Gy"] = row
        print(f"  {dose:g} Gy    {fam:<14s}{row['S']:9.3f}{row['gel_neut']:12.3f}"
              f"{row['vasc_neut']:13.3f}{row['ery']:11.3f}")

json.dump(dict(ss=ss, ss_without_E3_4Gy=ss9, residual_sd=float(rms_best),
               odds_retain_all10=odds10, odds_retain_without_E3_4Gy=odds9,
               combined=dict(zip(names, best.x.tolist())),
               sigma_where_odds_below_3=float(s_half), day28=out3),
          open(RES / "chip_mechanism_checks.json", "w"), indent=2)
print(f"\nwrote {RES/'chip_mechanism_checks.json'}")
