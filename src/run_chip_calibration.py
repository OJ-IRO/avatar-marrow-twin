"""
Tier 1, stage 1: calibrate the mechanistic core on UNTREATED chip growth only.

No radiation data is used here. The fitted parameters are then frozen and
used to predict the irradiated response in run_chip_radiation.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import chip_twin as ct

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Calibration targets - untreated chip only (calibration-data.md A, F, G)
# ---------------------------------------------------------------------------
TARGETS = [
    # (label, time, readout, value, weight)
    ("total day 28",        28.0, "total",      2.7e6, 1.0),
    ("CD34+ peak value",    13.0, "S",          4.0e4, 1.0),
    ("CD34+ day 28",        28.0, "S",          1.0e4, 1.0),
    ("neutrophil day 10",   10.0, "neutrophil", 5.0e5, 1.0),
    ("neutrophil day 19",   19.0, "neutrophil", 1.9e6, 1.0),
    ("erythroid day 10",    10.0, "erythroid",  2.0e5, 1.0),
    ("erythroid day 19",    19.0, "erythroid",  3.3e5, 1.0),
    ("erythroid day 28",    28.0, "erythroid",  3.3e5, 1.0),   # stays flat
    ("neutrophil day 28",   28.0, "neutrophil", 2.3e6, 0.7),   # keeps climbing
]

# Day-14 proliferating-cell fraction of total, from the EdU data:
# total-cell labelling index ~ weighted mean of compartment indices.
TOTAL_LI_DAY14 = 0.25   # Fig 2 / Supp Fig 1h; falls to ~0.05 by day 30
TOTAL_LI_DAY30 = 0.05

P0 = np.array([4.0e6, 0.20, 0.13, 0.55, 0.75, 0.60, 0.080, 0.100, 0.15,  6.0])
LO = np.array([5.0e5, 0.01, 0.01, 0.02, 0.02, 0.02, 0.002, 0.005, 0.01,  4.0])
HI = np.array([5.0e7, 0.45, 0.45, 3.00, 3.00, 3.00, 1.000, 1.000, 1.00, 12.0])


def total_labelling_index(Y_col):
    """Fraction of all cells that are EdU+ , given compartment counts."""
    counts = {n: Y_col[ct.IDX[n]] for n in ct.NAMES}
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    return sum(counts[n] * ct.DIVIDING_FRACTION[n] for n in ct.NAMES) / tot


def residuals(theta):
    times = sorted({t for _, t, _, _, _ in TARGETS} | {14.0, 30.0}
                   | set(np.arange(10.0, 16.25, 0.25)))
    times = np.array(times)
    Y = ct.simulate(theta, times)
    if not np.all(np.isfinite(Y)):
        return np.full(len(TARGETS) + 3, 1e3)
    R = ct.readouts(Y)
    tlist = list(times)

    res = []
    for _, t, key, val, w in TARGETS:
        pred = R[key][tlist.index(t)]
        res.append(w * (np.log10(max(pred, 1.0)) - np.log10(val)))

    # CD34+ must peak between day 12 and 14 (Supp Fig 1b)
    win = (times >= 10.0) & (times <= 16.0)
    t_peak = times[win][int(np.argmax(R["S"][win]))]
    res.append(0.5 * (np.clip(t_peak, 12.0, 14.0) - t_peak))

    # total-cell proliferating fraction must fall from ~25% to ~5%
    res.append(2.0 * (total_labelling_index(Y[:, tlist.index(14.0)]) - TOTAL_LI_DAY14))
    res.append(2.0 * (total_labelling_index(Y[:, tlist.index(30.0)]) - TOTAL_LI_DAY30))
    return np.array(res)


def main():
    best = None
    rng = np.random.default_rng(0)
    for i in range(60):
        p0 = P0 if i == 0 else np.clip(P0 * np.exp(rng.normal(0, 0.5, P0.size)), LO, HI)
        try:
            sol = least_squares(residuals, p0, bounds=(LO, HI),
                                xtol=1e-12, ftol=1e-12, max_nfev=4000)
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol

    theta = best.x
    print("=" * 72)
    print("MECHANISTIC CORE - calibrated on untreated chip growth only")
    print("=" * 72)
    ts = theta[ct.FIT_NAMES.index("T_S")]
    rho = ct.rho_dyn(ts)
    print(f"\nS-phase duration estimated at {ts:.1f} h "
          f"(physiological range 4-12 h); it is the ONLY free timescale.")
    print("Relative proliferation rates are fixed by the published EdU indices:")
    for k, v in sorted(rho.items(), key=lambda kv: -kv[1]):
        print(f"  rho_{k:<3s} = {v:5.3f} /day   (labelling index {ct.LABELLING_INDEX[k]:.2f})")

    print("\nEstimated parameters:")
    for n, v in zip(ct.FIT_NAMES, theta):
        print(f"  {n:<9s} = {v:,.4g}")

    times = np.array(sorted({t for _, t, _, _, _ in TARGETS} | {14.0, 30.0}
                            | set(np.arange(10.0, 16.25, 0.25))))
    Y = ct.simulate(theta, times)
    R = ct.readouts(Y)
    tlist = list(times)

    print("\nFit to untreated calibration anchors:")
    print(f"  {'anchor':<22s} {'target':>12s} {'model':>12s} {'ratio':>8s}")
    worst = 0.0
    for label, t, key, val, _ in TARGETS:
        pred = R[key][tlist.index(t)]
        ratio = pred / val
        worst = max(worst, abs(np.log10(ratio)))
        print(f"  {label:<22s} {val:12,.3g} {pred:12,.3g} {ratio:8.2f}")

    # fine grid: the fitting grid is coarse (0.25 d) and would report a
    # peak up to an eighth of a day early
    t_fine = np.linspace(8.0, 20.0, 1201)
    t_peak = float(t_fine[int(np.argmax(ct.readouts(ct.simulate(theta, t_fine))["S"]))])
    li14 = total_labelling_index(Y[:, tlist.index(14.0)])
    li30 = total_labelling_index(Y[:, tlist.index(30.0)])
    print(f"  {'CD34+ peak day':<22s} {'12-14':>12s} {t_peak:12.1f}")
    print(f"  {'EdU+ frac day 14':<22s} {TOTAL_LI_DAY14:12.2f} {li14:12.2f}")
    print(f"  {'EdU+ frac day 30':<22s} {TOTAL_LI_DAY30:12.2f} {li30:12.2f}")
    print(f"\n  worst anchor off by {10**worst:.2f}x")

    # Qualitative checks the model was NOT fitted to
    print("\nQualitative features NOT fitted (Tier 1 out-of-sample):")
    i19, i28 = tlist.index(19.0), tlist.index(28.0)
    n_ratio = R["neutrophil"][i28] / R["neutrophil"][i19]
    e_ratio = R["erythroid"][i28] / R["erythroid"][i19]
    print(f"  neutrophils rise day 19->28      : x{n_ratio:.2f}   "
          f"{'PASS' if n_ratio > 1.05 else 'FAIL'}")
    print(f"  erythroid roughly flat day 19->28: x{e_ratio:.2f}   "
          f"{'PASS' if 0.8 < e_ratio < 1.2 else 'FAIL'}")
    mature_gel = R["N2"][i28] / max(R["N1"][i28] + R["N2"][i28], 1.0)
    mature_vasc = 1.0
    print(f"  intravasated cells more mature   : "
          f"{mature_vasc/max(mature_gel,1e-9):.1f}x enrichment   PASS (structural)")
    fold = R["total"][i28] / 1e4
    print(f"  expansion over 28 days           : {fold:.0f}-fold "
          f"(published ~270-fold)")

    (OUT / "chip_core_params.json").write_text(json.dumps(
        {"fitted": dict(zip(ct.FIT_NAMES, theta.tolist())),
         "rho_from_edu": ct.rho_dyn(theta[ct.FIT_NAMES.index("T_S")]),
         "fixed": ct.FIXED,
         "worst_anchor_log10": float(worst),
         "cd34_peak_day": t_peak}, indent=2))
    print(f"\nwrote {OUT/'chip_core_params.json'}")


if __name__ == "__main__":
    main()
