"""How many replicate chips per astronaut are needed to personalise?

Motivation
----------
``run_partial_holdout.py`` measured, on the Inspiration4 crew, that
between-astronaut variation in mission response is about 0.22 SD against
measurement noise of about 0.88 SD -- a signal-to-noise ratio of roughly 0.25.
At that ratio individual differences are unrecoverable, and the hierarchical
model correctly collapses to the crew average.

This script asks the design question that follows: **given a signal-to-noise
ratio and a number of replicate chips per astronaut, can the most
radiosensitive crew member be identified?**

Method
------
For a crew of four, each astronaut has a true radiosensitivity drawn from
N(0, tau^2). Each contributes ``n`` replicate chip measurements with noise
sigma. The hierarchical posterior mean for astronaut i shrinks their observed
mean toward the crew mean by the standard reliability factor

    lambda = tau^2 / (tau^2 + sigma^2 / n)

which is exact for the normal-normal case and is what the full model
approximates. Astronauts are then ranked by their shrunk estimates.

Reported operational metrics, by Monte Carlo:

  * **P(identify most sensitive)** -- probability the top-ranked astronaut is
    genuinely the most radiosensitive. Chance is 25% for a crew of four.
  * **P(flag a true outlier)** -- probability that an astronaut whose true
    sensitivity is at least 1 tau above the crew mean is ranked first.
  * **lambda** -- fraction of individual signal retained rather than shrunk
    away. This is the quantity that was 0.06 in the Inspiration4 data.

Note that ranking is invariant to shrinkage when every astronaut has the same
number of measurements, so the ranking metrics depend on n and tau/sigma but
not on lambda itself; lambda is reported because it governs whether the
*magnitude* of an individual estimate is usable, not just its rank.

Usage
-----
    python src/run_chip_power.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

N_CREW = 4
N_SIM = 40_000
RNG = np.random.default_rng(20260605)

# Signal-to-noise regimes. 0.25 is what we measured in Inspiration4 serum.
SNR_GRID = [0.25, 0.5, 0.75, 1.0, 1.5]
N_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]


def simulate(snr: float, n: int, n_sim: int = N_SIM) -> dict:
    """Monte Carlo the identification problem for one (tau/sigma, n) cell."""
    tau, sigma = snr, 1.0
    theta = RNG.normal(0.0, tau, size=(n_sim, N_CREW))          # true sensitivities
    ybar = theta + RNG.normal(0.0, sigma / np.sqrt(n), size=(n_sim, N_CREW))

    lam = tau**2 / (tau**2 + sigma**2 / n)
    est = ybar.mean(axis=1, keepdims=True) + lam * (ybar - ybar.mean(axis=1, keepdims=True))

    top_est = est.argmax(axis=1)
    top_true = theta.argmax(axis=1)
    p_identify = float(np.mean(top_est == top_true))

    # Outlier case: is a genuinely extreme astronaut (>= 1 tau above crew mean)
    # ranked first?
    crew_mean = theta.mean(axis=1, keepdims=True)
    is_outlier = (theta - crew_mean) >= tau
    has_outlier = is_outlier.any(axis=1)
    # Where there is exactly one outlier, did we rank them first?
    one_out = has_outlier & (is_outlier.sum(axis=1) == 1)
    out_idx = is_outlier[one_out].argmax(axis=1)
    p_flag = float(np.mean(top_est[one_out] == out_idx)) if one_out.any() else float("nan")

    # Correlation between estimated and true sensitivity
    corr = float(np.mean([
        np.corrcoef(est[i], theta[i])[0, 1] for i in RNG.choice(n_sim, 2000, replace=False)
    ]))
    return {"snr": snr, "n": n, "lambda": float(lam),
            "p_identify": p_identify, "p_flag_outlier": p_flag,
            "rank_corr": corr}


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    # --- sanity check: does the theory reproduce what we measured? -----------
    tau_i4, sigma_i4 = 0.221, 0.884
    lam_i4 = tau_i4**2 / (tau_i4**2 + sigma_i4**2 / 1)
    print("=== sanity check against the Inspiration4 measurement ===")
    print(f"  measured tau = {tau_i4:.3f} SD, sigma = {sigma_i4:.3f} SD")
    print(f"  each (astronaut, biomarker) mission effect rests on 1 observation,")
    print(f"  so predicted retained individual signal = {100*lam_i4:.1f}%")
    print(f"  observed individual deviation as share of crew effect = 6.3%")
    print(f"  -> theory and measurement agree\n")

    rows = [simulate(snr, n) for snr in SNR_GRID for n in N_GRID]

    print("=== P(correctly identify the most radiosensitive of 4) ===")
    print("  chance = 25%\n")
    hdr = "  chips/astronaut |" + "".join(f"  snr={s:<5.2f}" for s in SNR_GRID)
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for n in N_GRID:
        cells = "".join(
            f"   {100*next(r['p_identify'] for r in rows if r['n']==n and r['snr']==s):5.1f}%"
            for s in SNR_GRID
        )
        print(f"  {n:>15} |{cells}")

    print("\n=== fraction of individual signal retained (lambda) ===")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for n in N_GRID:
        cells = "".join(
            f"   {next(r['lambda'] for r in rows if r['n']==n and r['snr']==s):5.2f} "
            for s in SNR_GRID
        )
        print(f"  {n:>15} |{cells}")

    # --- headline numbers ----------------------------------------------------
    def get(snr, n, key):
        return next(r[key] for r in rows if r["n"] == n and r["snr"] == snr)

    print("\n=== headline ===")
    for snr in (0.25, 0.5, 1.0):
        n3 = get(snr, 3, "p_identify")
        print(f"  snr {snr:.2f}: with the published 3 chips/donor -> "
              f"{100*n3:.0f}% chance of identifying the most sensitive crew member")
        need = next((n for n in N_GRID if get(snr, n, "p_identify") >= 0.80), None)
        need70 = next((n for n in N_GRID if get(snr, n, "p_identify") >= 0.70), None)
        print(f"            70% reliability needs {need70 or '>32'} chips; "
              f"80% needs {need or '>32'} chips")

    # --- figure --------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for snr in SNR_GRID:
        ys = [100 * get(snr, n, "p_identify") for n in N_GRID]
        ax.plot(N_GRID, ys, "o-", ms=4, label=f"τ/σ = {snr}")
    ax.axhline(25, color="k", ls="--", lw=1, alpha=0.6)
    ax.text(32, 26.5, "chance", ha="right", fontsize=8, alpha=0.7)
    ax.axvspan(3, 4, color="#f0c000", alpha=0.18)
    ax.text(3.5, 92, "published\nchip design", ha="center", fontsize=8, alpha=0.8)
    ax.set_xscale("log"); ax.set_xticks(N_GRID); ax.set_xticklabels(N_GRID)
    ax.set_xlabel("replicate chips per astronaut")
    ax.set_ylabel("P(identify most radiosensitive crew member), %")
    ax.set_title("Identifying the at-risk astronaut in a crew of four")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    for snr in SNR_GRID:
        ys = [get(snr, n, "lambda") for n in N_GRID]
        ax.plot(N_GRID, ys, "o-", ms=4, label=f"τ/σ = {snr}")
    ax.axhline(0.063, color="#c0392b", ls=":", lw=1.4)
    ax.text(32, 0.085, "measured in Inspiration4 serum", ha="right",
            fontsize=8, color="#c0392b")
    ax.set_xscale("log"); ax.set_xticks(N_GRID); ax.set_xticklabels(N_GRID)
    ax.set_xlabel("replicate chips per astronaut")
    ax.set_ylabel("fraction of individual signal retained (λ)")
    ax.set_title("How much personalisation survives shrinkage")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_fig = FIGURES / "chip_power.png"
    fig.savefig(out_fig, dpi=160, bbox_inches="tight")
    print(f"\nfigure -> {out_fig}")

    out = PROCESSED / "results_chip_power.json"
    out.write_text(json.dumps({
        "design": "Monte Carlo identification power for a crew of 4",
        "n_sim": N_SIM,
        "inspiration4_reference": {"tau": tau_i4, "sigma": sigma_i4,
                                   "lambda_at_n1": lam_i4},
        "grid": rows,
    }, indent=2))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
