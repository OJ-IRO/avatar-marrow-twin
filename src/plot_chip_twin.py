"""Headline figure: calibration, held-out radiation prediction, and the two
mechanisms that fit the radiation data equally well."""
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
from run_chip_recovery import drug_survival, DRUG_OBS, ratio_at

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"

BLUE, ORANGE, GREY, GREEN, RED = "#2c6fbb", "#e08214", "#888888", "#2a8a52", "#c0392b"


def main():
    core = json.loads((RES / "chip_core_params.json").read_text())
    radj = json.loads((RES / "chip_radiation_params.json").read_text())
    theta = np.array([core["fitted"][n] for n in ct.FIT_NAMES])
    radp = np.array([radj["rad"][n] for n in ct.RAD_NAMES])

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))

    # ---- A. untreated calibration ------------------------------------------
    ax = axes[0]
    t = np.linspace(0.01, 28, 300)
    R = ct.readouts(ct.simulate(theta, t))
    for key, col, lab in (("total", "k", "all cells"),
                          ("neutrophil", BLUE, "neutrophil"),
                          ("erythroid", RED, "erythroid"),
                          ("S", GREEN, "CD34+")):
        ax.plot(t, R[key], color=col, lw=1.8, label=lab)
    anchors = [(28, 2.7e6, "k"), (13, 4.0e4, GREEN), (28, 1.0e4, GREEN),
               (10, 5.0e5, BLUE), (19, 1.9e6, BLUE), (28, 2.3e6, BLUE),
               (10, 2.0e5, RED), (19, 3.3e5, RED), (28, 3.3e5, RED)]
    for x, y, c in anchors:
        ax.plot(x, y, "o", mfc="white", mec=c, mew=1.6, ms=7, zorder=5)
    ax.set_yscale("log")
    ax.set_xlabel("day")
    ax.set_ylabel("cells per chip")
    ax.set_title("A  Mechanistic core, untreated\n(open circles: published anchors)",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.set_ylim(3e3, 6e6)

    # ---- B. radiation, fitted vs held out ----------------------------------
    ax = axes[1]
    def scatter(obs_list, col, marker, label):
        xs, ys = [], []
        for readout, dose, obs, _ in obs_list:
            xs.append(obs)
            ys.append(predict_fraction(theta, radp, readout, dose))
        ax.plot(xs, ys, marker, color=col, ms=7, mfc="white" if marker == "o" else col,
                mec=col, mew=1.6, label=label, lw=0)
        return np.array(xs), np.array(ys)
    lim = [0.004, 1.4]
    ax.plot(lim, lim, "-", color=GREY, lw=1, zorder=0)
    scatter(FIT_OBS, GREY, "o", "fitted (10 obs, 5 params)")
    scatter(HELDOUT_OBS, ORANGE, "s", "held out, same donor")
    scatter(DONOR_OBS, BLUE, "^", "held out, 5 other donors")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("observed, fraction of control")
    ax.set_ylabel("model")
    ax.set_title("B  Radiation response at day 14\n(irradiated day 10)",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    # ---- C. two mechanisms: where they agree and where they diverge -------
    # From check_mechanisms.py: day 28 after exposure at day 10, each
    # mechanism as fitted to the real day-14 cytometry.
    ax = axes[2]
    d28 = json.loads((RES / "chip_mechanism_checks.json").read_text())["day28"]
    doses = (1.0, 2.0, 4.0)
    x = np.arange(len(doses))
    w = 0.19
    ymin = 2e-3          # log axis: bars must start at a finite floor
    for j, (fam, col) in enumerate((("differentiate", BLUE), ("retain", ORANGE))):
        rel = np.array([d28[f"{fam} {d:g}Gy"]["vasc_neut"] for d in doses])
        ery = np.array([d28[f"{fam} {d:g}Gy"]["ery"] for d in doses])
        ax.bar(x - 1.5 * w + j * w, rel - ymin, w, bottom=ymin, color=col,
               )
        ax.bar(x + 0.5 * w + j * w, ery - ymin, w, bottom=ymin, color="white",
               edgecolor=col, hatch="////", lw=1.2,
               )
    ax.axhline(1.0, color=GREY, lw=0.8, ls=":")
    ax.set_yscale("log"); ax.set_ylim(ymin, 40.0)
    ax.set_yticks([1e-2, 1e-1, 1.0])  # headroom is for the legend only
    ax.set_xticks(x); ax.set_xticklabels([f"{d:g} Gy" for d in doses])
    ax.set_ylabel("day 28 / control")
    ax.set_title("C  Two mechanisms fit day 14:\nagree on release, diverge in marrow",
                 fontsize=10, loc="left")
    # compact legend inside the headroom above y=1: colour = mechanism,
    # fill = readout, so four short entries instead of four long ones
    from matplotlib.patches import Patch
    handles = [Patch(color=BLUE, label="differentiate"),
               Patch(color=ORANGE, label="retain"),
               Patch(facecolor=GREY, label="neutrophils released"),
               Patch(facecolor="white", edgecolor=GREY, hatch="////",
                     label="erythroid in marrow")]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="upper center",
              ncol=2, columnspacing=1.0)

    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = FIG / "chip_twin_validation.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
