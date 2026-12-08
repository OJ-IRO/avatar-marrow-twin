"""Partial hold-out: does an astronaut's own partial data beat the crew average?

Why this experiment, and why it is not the one first proposed
-------------------------------------------------------------
The full leave-one-astronaut-out test (``run_loao_inspiration4.py``) withholds
*all* of one astronaut's mission data. With none of their own data left, that
astronaut's predicted effect necessarily comes from the crew-level term. So the
full hold-out compares **crew average against no information** -- a real result,
but it says nothing about whether modelling individuals separately beats simply
pooling everyone.

This script tests that directly. It withholds only a *fraction* of an
astronaut's mission observations, leaving the rest to inform their own
parameters, and then scores three predictors on the withheld data:

  * **null**       -- no mission effect at all (own baseline only)
  * **pooled**     -- the crew-average effect, ignoring this individual entirely
                      (``theta_group``)
  * **individual** -- the hierarchical per-astronaut effect, which uses both the
                      crew and whatever of their own data was retained
                      (``effect[subject]``)

If partial pooling is doing real work, **individual beats pooled**, and the gap
should widen as more of the astronaut's own data is retained. If the gap is
flat or absent, the honest conclusion is that at this sample size the crew
average is as good as it gets -- and we would report that.

All three predictors come from the same fit, so the comparison is exact rather
than confounded by different models.

Usage
-----
    python src/run_partial_holdout.py [--quick]
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inspiration4_data import load_inspiration4  # noqa: E402
from model import build_nof1_model, sample_model  # noqa: E402
from run_loao_inspiration4 import max_rhat  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

FRACTIONS = [0.25, 0.50, 0.75, 1.00]


def predict_three(idata, md, held_subject, test_rows, train_time_mean):
    """Return (null, pooled, individual) prediction draws plus noise SDs."""
    post = idata.posterior
    s_pos = md.subjects.index(held_subject)

    intercept = post["intercept"].stack(sample=("chain", "draw")).values
    effect = post["effect"].stack(sample=("chain", "draw")).values
    theta = post["theta_group"].stack(sample=("chain", "draw")).values  # (cohort,bm,S)
    sigma = post["sigma"].stack(sample=("chain", "draw")).values
    has_drift = "drift" in post
    drift = post["drift"].stack(sample=("chain", "draw")).values if has_drift else None

    n = intercept.shape[-1]
    out = {k: np.empty((n, len(test_rows))) for k in ("null", "pooled", "individual")}
    sds = np.empty((n, len(test_rows)))

    for j, (_, row) in enumerate(test_rows.iterrows()):
        b = md.biomarkers.index(row["biomarker"])
        tc = row["time_index"] - train_time_mean
        base = intercept[s_pos, b, :]
        if has_drift:
            base = base + drift[s_pos, b, :] * tc
        out["null"][:, j] = base
        out["pooled"][:, j] = base + theta[0, b, :]
        out["individual"][:, j] = base + effect[s_pos, b, :]
        sds[:, j] = sigma[0, b, :]
    return out, sds


def score(preds, sds, truth, seed=20260605):
    mean = preds.mean(axis=0)
    rmse = float(np.sqrt(np.mean((mean - truth) ** 2)))
    rng = np.random.default_rng(seed)
    draws = preds + rng.normal(0.0, sds)
    lo, hi = np.quantile(draws, 0.05, axis=0), np.quantile(draws, 0.95, axis=0)
    return rmse, float(np.mean((truth >= lo) & (truth <= hi)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    kw = (dict(draws=500, tune=1000, chains=4, seed=20260605) if args.quick
          else dict(draws=1500, tune=2000, chains=4, seed=20260605))

    FIGURES.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    data = load_inspiration4()
    obs = data.observations
    subjects = sorted(obs["subject_id"].unique())
    print(f"=== Partial hold-out | {data.source} ===")
    print(f"  withholding 25/50/75/100% of each astronaut's mission data in turn")
    print(f"  three predictors scored on identical held-out rows, from one fit\n")

    rows = []
    for frac in FRACTIONS:
        for held in subjects:
            mission = obs[(obs["subject_id"] == held) & (obs["phase"] == "mission")]
            if mission.empty:
                continue
            rng = np.random.default_rng(abs(hash((held, frac))) % (2**31))
            n_hold = max(1, int(round(frac * len(mission))))
            hold_idx = rng.choice(mission.index.values, size=n_hold, replace=False)

            train = obs.drop(index=hold_idx)
            test = obs.loc[hold_idx]
            retained = len(mission) - n_hold
            tmean = train.loc[train["subject_id"] == held, "time_index"].mean()

            t0 = time.time()
            model, md = build_nof1_model(train, borrowing="none")
            idata = sample_model(model, **kw)
            preds, sds = predict_three(idata, md, held, test, tmean)
            truth = test["value"].to_numpy(dtype=float)

            r = {"fraction": frac, "astronaut": held,
                 "n_held": int(n_hold), "n_retained": int(retained),
                 "rhat": max_rhat(idata),
                 "divergences": int(np.asarray(idata.sample_stats["diverging"]).sum())}
            for k in ("null", "pooled", "individual"):
                rmse, cov = score(preds[k], sds, truth)
                r[f"rmse_{k}"] = rmse
                r[f"cov_{k}"] = cov
            r["indiv_vs_pooled_pct"] = 100.0 * (r["rmse_pooled"] - r["rmse_individual"]) / r["rmse_pooled"]
            rows.append(r)
            print(f"  f={frac:.2f} {held}: held {n_hold:2d}, kept {retained:2d} | "
                  f"null {r['rmse_null']:.3f}  pooled {r['rmse_pooled']:.3f}  "
                  f"individual {r['rmse_individual']:.3f}  "
                  f"({r['indiv_vs_pooled_pct']:+.1f}% vs pooled) "
                  f"[{time.time()-t0:.0f}s, rhat {r['rhat']:.3f}]")

    df = pd.DataFrame(rows)
    print("\n=== mean across astronauts, by hold-out fraction ===")
    agg = df.groupby("fraction").agg(
        kept=("n_retained", "mean"),
        rmse_null=("rmse_null", "mean"),
        rmse_pooled=("rmse_pooled", "mean"),
        rmse_individual=("rmse_individual", "mean"),
        indiv_vs_pooled_pct=("indiv_vs_pooled_pct", "mean"),
        cov_individual=("cov_individual", "mean"),
    ).round(3)
    print(agg.to_string())

    # ---- figure -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(agg.index, agg["rmse_null"], "o--", color="#b0b0b0", label="own baseline only")
    ax.plot(agg.index, agg["rmse_pooled"], "s-", color="#dd8452", label="crew average (pooled)")
    ax.plot(agg.index, agg["rmse_individual"], "o-", color="#2b6cb0", label="per-astronaut (partial pooling)")
    ax.set_xlabel("fraction of the astronaut's mission data withheld")
    ax.set_ylabel("RMSE on held-out data (SD units)")
    ax.set_title("More of their own data retained (left) →\nbetter individual prediction?")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    for held, g in df.groupby("astronaut"):
        ax.plot(g["fraction"], g["indiv_vs_pooled_pct"], "o-", label=held, alpha=0.85)
    ax.axhline(0, color="k", lw=1, ls="--", alpha=0.6)
    ax.set_xlabel("fraction withheld")
    ax.set_ylabel("individual vs pooled, % RMSE reduction")
    ax.set_title("Does modelling the individual beat the crew average?")
    ax.legend(frameon=False, fontsize=8.5, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_fig = FIGURES / "partial_holdout_inspiration4.png"
    fig.savefig(out_fig, dpi=160, bbox_inches="tight")
    print(f"\nfigure -> {out_fig}")

    out = PROCESSED / "results_partial_holdout.json"
    out.write_text(json.dumps({
        "source": data.source,
        "design": "partial hold-out of mission observations; null / pooled / individual from one fit",
        "by_fraction": agg.reset_index().to_dict("records"),
        "per_run": df.to_dict("records"),
    }, indent=2, default=str))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
