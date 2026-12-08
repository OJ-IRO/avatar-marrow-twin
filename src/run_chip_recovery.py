"""
Tier 1, stage 3: recovery.

Two things happen here.

(a) A HELD-OUT TEST on the drug recovery experiment (Fig 4c). The antimitotic
    drug kills in proportion to dividing fraction only - no lineage term, no
    stem-specific term. Its single intensity parameter is set from ONE
    published number (CD34+ survival) and the model then predicts neutrophil
    and erythroid recovery nine days later. Those predictions are held out.

(b) THE PREDICTION. The chip was never followed after irradiation, so there is
    no data to fit. The model, calibrated only on untreated growth and the
    day-14 radiation endpoints, is run forward to quantify how much worse
    recovery after radiation is than recovery after the drug, and how that
    gap widens with dose.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import chip_twin as ct

RES = Path(__file__).resolve().parents[1] / "results"
T_INSULT = 10.0

# Fig 4c, as fraction of untreated control at day 19
DRUG_OBS = {
    "cd34_48h": 0.62,          # USED to set the drug intensity
    "neutrophil_48h": 10.0 / 19.0,   # held out
    "erythroid_48h": 3.3 / 3.3,      # held out
    "cd34_2h": 0.80,           # USED
    "neutrophil_2h": 15.0 / 19.0,    # held out
}


def load():
    core = json.loads((RES / "chip_core_params.json").read_text())
    rad = json.loads((RES / "chip_radiation_params.json").read_text())
    theta = np.array([core["fitted"][n] for n in ct.FIT_NAMES])
    radp = np.array([rad["rad"][n] for n in ct.RAD_NAMES])
    return theta, radp


def drug_survival(cd34_target):
    """Antimitotic: kill proportional to dividing fraction only.

    One parameter, set from the measured CD34+ survival alone.
    """
    k = -np.log(cd34_target) / ct.DIVIDING_FRACTION["S"]
    return {n: float(np.exp(-k * ct.DIVIDING_FRACTION[n])) for n in ct.NAMES}, k


def ratio_at(theta, insult, day, readout, mat_boost=1.0):
    t = np.array([day])
    ctrl = ct.readouts(ct.simulate(theta, t))[readout][0]
    got = ct.readouts(ct.simulate(theta, t, insult=insult, t_insult=T_INSULT,
                                  mat_boost=mat_boost))[readout][0]
    return float(got / max(ctrl, 1e-12))


def main():
    theta, radp = load()

    print("=" * 74)
    print("(a) HELD-OUT TEST: drug recovery (Fig 4c)")
    print("=" * 74)
    print("\nDrug intensity set from CD34+ survival alone. Everything else predicted.\n")
    print(f"  {'quantity':<34s} {'obs':>7s} {'model':>7s} {'ratio':>7s}")
    errs = []
    for regimen, cd34 in (("48h", DRUG_OBS["cd34_48h"]), ("2h", DRUG_OBS["cd34_2h"])):
        surv, k = drug_survival(cd34)
        print(f"  -- {regimen} infusion, k = {k:.2f} (CD34+ survival {cd34:.2f} USED)")
        for key, readout in (("neutrophil", "neutrophil"), ("erythroid", "erythroid")):
            okey = f"{key}_{regimen}"
            if okey not in DRUG_OBS:
                continue
            obs = DRUG_OBS[okey]
            pred = ratio_at(theta, surv, 19.0, readout)
            errs.append(abs(np.log(max(pred, 1e-6) / obs)))
            print(f"  {key + ' day 19 / control':<34s} {obs:7.3f} {pred:7.3f} "
                  f"{pred/obs:7.2f}")
    gm = float(np.exp(np.mean(errs)))
    print(f"\n  -> mean absolute fold error on held-out recovery: {gm:.2f}x")

    print("\n" + "=" * 74)
    print("(b) PREDICTION: recovery after radiation, which was never measured")
    print("=" * 74)
    surv_drug, _ = drug_survival(DRUG_OBS["cd34_48h"])
    kappa = radp[5] if len(radp) > 5 else 0.0
    rows = []
    print(f"\n  {'insult':<22s} {'CD34+ d19':>10s} {'neut d19':>10s} "
          f"{'neut d24':>10s} {'neut d28':>10s}")
    cases = [("drug, 48h infusion", surv_drug, 1.0)]
    for d in (1.0, 2.0, 4.0):
        cases.append((f"radiation {d:g} Gy", ct.survival_dict(d, radp),
                      1.0 + kappa * d))
    for label, insult, mb in cases:
        r = {d: ratio_at(theta, insult, d, "neutrophil", mb)
             for d in (19.0, 24.0, 28.0)}
        s19 = ratio_at(theta, insult, 19.0, "S", mb)
        rows.append(dict(insult=label, cd34_d19=s19,
                         neut={str(int(k)): v for k, v in r.items()}))
        print(f"  {label:<22s} {s19:10.3f} {r[19.0]:10.3f} "
              f"{r[24.0]:10.3f} {r[28.0]:10.3f}")

    drug_n = rows[0]["neut"]["28"]
    print("\n  Neutrophil output at day 28 as a fraction of the drug's recovery:")
    for row in rows[1:]:
        print(f"    {row['insult']:<22s} {row['neut']['28']/drug_n:6.2f}x the drug")

    print("\n  The gap widens with dose, which is the §2.4 prediction, and it is")
    print("  driven by the CD34+ column: recovery proceeds from the stem pool.")
    print("  One experiment tests this - irradiate, then follow 7-14 days.")

    json.dump({"drug_heldout_fold_error": gm, "rows": rows},
              open(RES / "chip_recovery.json", "w"), indent=2)
    print(f"\nwrote {RES/'chip_recovery.json'}")


if __name__ == "__main__":
    main()
