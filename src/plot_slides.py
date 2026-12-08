"""Slide-sized figures: large type, deck palette, one idea per figure."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import chip_twin as ct
from run_chip_radiation import FIT_OBS, HELDOUT_OBS, DONOR_OBS, predict_fraction
from run_chip_recovery import drug_survival, DRUG_OBS

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"

from slide_theme import (BG, INK, BODY, GREY, CYAN, AMBER, MINT, ROSE,
                         BLUE, ORANGE, GREEN, RED, rc)

plt.rcParams.update(rc())


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def load():
    core = json.loads((RES / "chip_core_params.json").read_text())
    radj = json.loads((RES / "chip_radiation_params.json").read_text())
    return (np.array([core["fitted"][n] for n in ct.FIT_NAMES]),
            np.array([radj["rad"][n] for n in ct.RAD_NAMES]))


def fig_calibration(theta):
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    t = np.linspace(0.01, 28, 320)
    R = ct.readouts(ct.simulate(theta, t))
    for key, col, lab, lw in (("total", INK, "all cells", 3.0),
                              ("neutrophil", BLUE, "neutrophil", 2.4),
                              ("erythroid", RED, "erythroid", 2.4),
                              ("S", GREEN, "CD34+ stem", 2.4)):
        ax.plot(t, R[key], color=col, lw=lw, label=lab)
    for x, y, c in [(28, 2.7e6, INK), (13, 4.0e4, GREEN), (28, 1.0e4, GREEN),
                    (10, 5.0e5, BLUE), (19, 1.9e6, BLUE), (28, 2.3e6, BLUE),
                    (10, 2.0e5, RED), (19, 3.3e5, RED), (28, 3.3e5, RED)]:
        ax.plot(x, y, "o", mfc=BG, mec=c, mew=2.4, ms=13, zorder=5)
    ax.set_yscale("log"); ax.set_xlabel("day"); ax.set_ylabel("cells per chip")
    ax.set_ylim(3e3, 7e6); ax.set_xlim(0, 29)
    ax.legend(frameon=False, loc="lower right", ncol=2)
    ax.annotate("circles = the nine published anchors\nlines = model fitted to them"
                "\nno radiation data used at this stage",
                xy=(0.03, 0.97), xycoords="axes fraction", va="top",
                fontsize=16, color=BODY)
    style(ax); fig.tight_layout()
    fig.savefig(FIG / "slide_calibration.png", dpi=170)


def fig_heldout(theta, radp):
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    lim = [0.004, 1.5]
    ax.plot(lim, lim, "-", color=GREY, lw=1.4, zorder=0)
    for obs_list, col, mk, lab, ms in (
            (FIT_OBS, GREY, "o", "fitted  (10 observations)", 13),
            (HELDOUT_OBS, ORANGE, "s", "held out  (same donor)", 14),
            (DONOR_OBS, BLUE, "^", "held out  (5 other donors)", 15)):
        xs = [o[2] for o in obs_list]
        ys = [predict_fraction(theta, radp, o[0], o[1]) for o in obs_list]
        ax.plot(xs, ys, mk, color=col, ms=ms, mfc=BG if mk == "o" else col,
                mec=col, mew=2.2, lw=0, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("observed  (fraction of control)")
    ax.set_ylabel("model prediction")
    ax.legend(frameon=False, loc="upper left")
    style(ax); fig.tight_layout()
    fig.savefig(FIG / "slide_heldout.png", dpi=170)


def fig_recovery(theta, radp):
    """Released (vascular-channel) neutrophils after 1, 2, 4 Gy under the two
    radiation mechanisms that both fit day 14. The band between them is the
    prediction both share; a post-irradiation timecourse narrows it."""
    from scipy.integrate import solve_ivp
    import run_chip_multimodal as mm
    real = json.loads((RES / "chip_multimodal.json").read_text())["real"]
    fw = mm.Forward(theta)
    tt = np.linspace(10, 28, 181)

    def curve(par, y0):
        return solve_ivp(ct.rhs, (10, 28), y0, args=(par,), t_eval=tt,
                         method="LSODA", rtol=1e-8, atol=1e-3).y[ct.IDX["Nv"]]

    ctrl = curve(fw.p, fw.y10)
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    for d, col in ((1.0, CYAN), (2.0, AMBER), (4.0, ROSE)):
        ys = {}
        for fam in ("differentiate", "retain"):
            alphas, kappa, eta = mm.FAMILIES[fam]["map"](np.array(real[fam]["params"]))
            surv = np.array([np.exp(-alphas[n] * d) for n in ct.NAMES])
            p = fw.p; r = 1.0 + eta * d
            par = dict(p, mat_boost=1.0 + kappa * d, lam_2=p["lam_2"] / r,
                       eps=p["eps"] / r, lam_e3=p["lam_e3"] / r)
            ys[fam] = curve(par, fw.y10 * surv) / ctrl
        ax.fill_between(tt, ys["differentiate"], ys["retain"], color=col,
                        alpha=0.22, lw=0)
        ax.plot(tt, ys["differentiate"], "-", color=col, lw=2.6)
        ax.plot(tt, ys["retain"], "--", color=col, lw=2.6)
        ax.text(28.3, 0.5 * (ys["differentiate"][-1] + ys["retain"][-1]),
                f"{d:g} Gy", color=col, va="center", fontsize=17)
    ax.plot([], [], "-", color=BODY, lw=2.6, label="differentiate")
    ax.plot([], [], "--", color=BODY, lw=2.6, label="retain")
    ax.axhline(1.0, color=GREY, lw=1.0, ls=":")
    ax.axvline(14, color=GREY, lw=1.0, ls=":")
    ax.text(14.2, 1.13, "last measured\n(day 14)", color=GREY, fontsize=14,
            va="top")
    ax.set_xlabel("day   (exposure at day 10)")
    ax.set_ylabel("released neutrophils / control")
    ax.set_ylim(0, 1.15); ax.set_xlim(10, 28)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=16,
              bbox_to_anchor=(1.0, 1.04))
    style(ax); fig.tight_layout()
    fig.savefig(FIG / "slide_recovery.png", dpi=170)


def power_curve(snr, chips, reps=120_000, seed=7):
    """Monte Carlo, same model as run_chip_power.py: rank a crew of four by
    their observed means and ask how often the top rank is truly the most
    sensitive. tau = snr, sigma = 1."""
    rng = np.random.default_rng(seed)
    out = []
    for n in chips:
        true = rng.normal(0.0, snr, size=(reps, 4))
        obs = true + rng.normal(0.0, 1.0 / np.sqrt(n), size=(reps, 4))
        hit = np.argmax(obs, axis=1) == np.argmax(true, axis=1)
        out.append(100.0 * hit.mean())
    return np.array(out)


def fig_power():
    """Chips per astronaut vs chance of identifying the most sensitive crew member."""
    chips = np.array([2, 3, 4, 8, 16, 32])
    good = power_curve(1.00, chips)   # chip-quality: signal comparable to noise
    poor = power_curve(0.25, chips)   # the ratio measured in serum
    for lab, v in (("chip", good), ("serum", poor)):
        print(f"  {lab:6s}", " ".join(f"{c}:{p:.0f}%" for c, p in zip(chips, v)))

    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    ax.plot(chips, good, "o-", color=BLUE, lw=3.0, ms=12,
            label="chip-quality measurement")
    ax.plot(chips, poor, "s--", color=ORANGE, lw=3.0, ms=11,
            label="serum-level measurement")
    ax.axhline(25, color=GREY, lw=1.6, ls=":")
    ax.annotate("25% = chance", (2.05, 27.5), fontsize=16, color=BODY)
    # a 10% wash was invisible on the dark background
    ax.axvspan(2.7, 4.3, color=GREEN, alpha=0.18)
    ax.annotate("published\ndesign", (3.45, 92), ha="center", fontsize=16,
                color=GREEN)
    ax.set_xscale("log"); ax.set_xticks(chips)
    ax.set_xticklabels([str(c) for c in chips])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("chips per astronaut")
    ax.set_ylabel("% identifying the most\nsensitive crew member")
    ax.set_ylim(0, 102); ax.set_xlim(1.8, 36)
    ax.legend(frameon=False, loc="lower right")
    style(ax); fig.tight_layout()
    fig.savefig(FIG / "slide_power.png", dpi=170)


if __name__ == "__main__":
    theta, radp = load()
    fig_calibration(theta)
    fig_heldout(theta, radp)
    fig_recovery(theta, radp)
    fig_power()
    for f in ("slide_calibration", "slide_heldout", "slide_recovery", "slide_power"):
        p = FIG / f"{f}.png"
        print(f"{p}  {p.stat().st_size//1024} KB")
