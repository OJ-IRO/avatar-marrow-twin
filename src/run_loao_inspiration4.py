"""Leave-one-astronaut-out prediction on the Inspiration4 crew.

The operational question this answers
-------------------------------------
Before a mission you have every crew member's pre-flight baseline. During the
mission you observe some of them. **Can you predict how the remaining crew
member responds, from their own baseline plus their crewmates' in-flight
response?**

That is exactly the Artemis II / AVATAR situation: four individuals, and a need
to say something about each one specifically rather than about the crew average.

Design
------
For each astronaut in turn:

  * hold out **all of that astronaut's mission-phase observations**
  * keep their baseline and recovery observations (realistic -- you always have
    pre-flight data on everyone)
  * fit the hierarchical model on what remains
  * predict the held-out mission observations and score against truth

Two predictors are compared on identical held-out data:

  * **null**  -- no crew information. Predicts the held-out astronaut's mission
    level from their own baseline alone (mission effect = 0).
  * **borrowed** -- the hierarchical model. The held-out astronaut has no mission
    data, so their mission effect is informed entirely by the other three crew
    through the crew-level effect and the between-subject spread.

If borrowing works, the borrowed predictor beats the null. If the crew carries
no transferable information, it does not -- and the test says so. That is the
point: it can fail.

Usage
-----
    python src/run_loao_inspiration4.py [--quick]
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

PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"


def max_rhat(idata) -> float:
    """Largest R-hat across all posterior variables.

    ArviZ changed its return type between 0.x (xarray Dataset) and 1.x
    (DataTree), so this handles both rather than pinning a version.
    """
    import arviz as az

    try:
        r = az.rhat(idata)
    except Exception:
        return float("nan")
    worst = 0.0
    found = False

    def _scan(ds):
        nonlocal worst, found
        for v in getattr(ds, "data_vars", {}).values():
            arr = np.asarray(v.values, dtype=float)
            if arr.size and not np.all(np.isnan(arr)):
                worst = max(worst, float(np.nanmax(arr)))
                found = True

    if hasattr(r, "data_vars"):              # xarray Dataset (arviz 0.x)
        _scan(r)
    else:                                     # DataTree (arviz 1.x)
        for node in getattr(r, "subtree", [r]):
            ds = getattr(node, "dataset", None)
            if ds is None:
                ds = getattr(node, "ds", None)
            if ds is not None:
                _scan(ds)
    return worst if found else float("nan")


def predict_heldout(idata, md, held_subject, test_rows, train_time_mean):
    """Posterior predictive mean level for held-out mission rows.

    level = intercept[s,b] + effect[s,b]*1 + drift[s,b]*time_c
    (mission phase, so the recovery term is off).

    Returns an array of shape (n_samples, n_test_rows).
    """
    post = idata.posterior
    s_pos = md.subjects.index(held_subject)

    intercept = post["intercept"].stack(sample=("chain", "draw")).values  # (subj, bm, S)
    effect = post["effect"].stack(sample=("chain", "draw")).values
    has_drift = "drift" in post
    drift = post["drift"].stack(sample=("chain", "draw")).values if has_drift else None
    sigma = post["sigma"].stack(sample=("chain", "draw")).values  # (cohort, bm, S)

    n_samples = intercept.shape[-1]
    preds = np.empty((n_samples, len(test_rows)))
    preds_null = np.empty((n_samples, len(test_rows)))
    sds = np.empty((n_samples, len(test_rows)))

    for j, (_, row) in enumerate(test_rows.iterrows()):
        b_pos = md.biomarkers.index(row["biomarker"])
        tc = row["time_index"] - train_time_mean
        base = intercept[s_pos, b_pos, :]
        lvl = base + effect[s_pos, b_pos, :]
        if has_drift:
            lvl = lvl + drift[s_pos, b_pos, :] * tc
            base = base + drift[s_pos, b_pos, :] * tc
        preds[:, j] = lvl
        preds_null[:, j] = base          # same model, mission effect forced to zero
        sds[:, j] = sigma[0, b_pos, :]
    return preds, preds_null, sds


def score(preds, sds, truth):
    """RMSE of the posterior mean, and 90% predictive interval coverage."""
    mean = preds.mean(axis=0)
    rmse = float(np.sqrt(np.mean((mean - truth) ** 2)))
    mae = float(np.mean(np.abs(mean - truth)))
    # Predictive draws including observation noise
    rng = np.random.default_rng(20260605)
    draws = preds + rng.normal(0.0, sds)
    lo = np.quantile(draws, 0.05, axis=0)
    hi = np.quantile(draws, 0.95, axis=0)
    cover = float(np.mean((truth >= lo) & (truth <= hi)))
    return {"rmse": rmse, "mae": mae, "coverage90": cover}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    kw = (dict(draws=500, tune=1000, chains=4, seed=20260605)
          if args.quick else
          dict(draws=1500, tune=2000, chains=4, seed=20260605))

    FIGURES.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    data = load_inspiration4()
    obs = data.observations
    subjects = sorted(obs["subject_id"].unique())
    print(f"=== Leave-one-astronaut-out | {data.source} ===")
    print(f"  {len(obs):,} observations | {len(subjects)} astronauts | "
          f"{obs['biomarker'].nunique()} biomarkers")
    print(f"  holding out each astronaut's mission-phase data in turn\n")

    results = []
    per_astronaut = {}

    for held in subjects:
        is_held_mission = (obs["subject_id"] == held) & (obs["phase"] == "mission")
        train = obs[~is_held_mission].copy()
        test = obs[is_held_mission].copy()
        if test.empty:
            print(f"  {held}: no mission observations, skipped")
            continue

        # Time centring must match what the model learned on the training set.
        train_time_mean = train.loc[train["subject_id"] == held, "time_index"].mean()

        print(f"  --- holding out {held}: {len(test)} mission observations "
              f"({test['biomarker'].nunique()} biomarkers), training on {len(train):,}")
        t0 = time.time()
        model, md = build_nof1_model(train, borrowing="none")
        idata = sample_model(model, **kw)
        rhat = max_rhat(idata)
        try:
            div = int(np.asarray(idata.sample_stats["diverging"]).sum())
        except Exception:
            div = -1

        preds, preds_null, sds = predict_heldout(
            idata, md, held, test, train_time_mean
        )
        truth = test["value"].to_numpy(dtype=float)

        s_borrow = score(preds, sds, truth)
        s_null = score(preds_null, sds, truth)
        improvement = 100.0 * (s_null["rmse"] - s_borrow["rmse"]) / s_null["rmse"]

        print(f"      fitted in {time.time()-t0:.0f}s | max R-hat {rhat:.3f} | "
              f"{div} divergences")
        print(f"      null  RMSE {s_null['rmse']:.3f}  coverage {s_null['coverage90']:.2f}")
        print(f"      crew  RMSE {s_borrow['rmse']:.3f}  coverage {s_borrow['coverage90']:.2f}"
              f"   -> {improvement:+.1f}% vs null\n")

        per_astronaut[held] = {
            "n_test": int(len(test)),
            "max_rhat": rhat,
            "divergences": div,
            "null": s_null,
            "borrowed": s_borrow,
            "rmse_improvement_pct": improvement,
            "pred_mean": preds.mean(axis=0).tolist(),
            "pred_lo": np.quantile(preds, 0.05, axis=0).tolist(),
            "pred_hi": np.quantile(preds, 0.95, axis=0).tolist(),
            "truth": truth.tolist(),
            "biomarkers": test["biomarker"].tolist(),
        }
        results.append({
            "astronaut": held,
            "rmse_null": s_null["rmse"],
            "rmse_borrowed": s_borrow["rmse"],
            "improvement_pct": improvement,
            "coverage90": s_borrow["coverage90"],
        })

    summary = pd.DataFrame(results)
    print("=== summary ===")
    print(summary.round(3).to_string(index=False))
    overall = {
        "mean_rmse_null": float(summary["rmse_null"].mean()),
        "mean_rmse_borrowed": float(summary["rmse_borrowed"].mean()),
        "mean_improvement_pct": float(summary["improvement_pct"].mean()),
        "mean_coverage90": float(summary["coverage90"].mean()),
        "n_astronauts_improved": int((summary["improvement_pct"] > 0).sum()),
    }
    print(f"\n  mean RMSE  null {overall['mean_rmse_null']:.3f} -> "
          f"crew-informed {overall['mean_rmse_borrowed']:.3f} "
          f"({overall['mean_improvement_pct']:+.1f}%)")
    print(f"  improved for {overall['n_astronauts_improved']}/{len(summary)} astronauts")
    print(f"  mean 90% interval coverage: {overall['mean_coverage90']:.2f}")

    # ---- figure -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    x = np.arange(len(summary))
    ax.bar(x - 0.2, summary["rmse_null"], 0.4, label="own baseline only",
           color="#b0b0b0")
    ax.bar(x + 0.2, summary["rmse_borrowed"], 0.4, label="informed by crewmates",
           color="#2b6cb0")
    ax.set_xticks(x); ax.set_xticklabels(summary["astronaut"])
    ax.set_ylabel("RMSE on held-out mission data (SD units)")
    ax.set_title("Predicting the held-out astronaut")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    allt, allp, alllo, allhi = [], [], [], []
    for h, d in per_astronaut.items():
        allt += d["truth"]; allp += d["pred_mean"]
        alllo += d["pred_lo"]; allhi += d["pred_hi"]
    allt, allp = np.array(allt), np.array(allp)
    ax.errorbar(allt, allp,
                yerr=[allp - np.array(alllo), np.array(allhi) - allp],
                fmt="o", ms=4, alpha=0.55, lw=0.8, color="#2b6cb0")
    lim = [min(allt.min(), allp.min()) - 0.3, max(allt.max(), allp.max()) + 0.3]
    ax.plot(lim, lim, "k--", lw=1, alpha=0.6)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("observed (SD units)"); ax.set_ylabel("predicted (SD units)")
    ax.set_title("Held-out mission observations, all four astronauts")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_fig = FIGURES / "loao_inspiration4.png"
    fig.savefig(out_fig, dpi=160, bbox_inches="tight")
    print(f"\nfigure -> {out_fig}")

    out = PROCESSED / "results_loao_inspiration4.json"
    out.write_text(json.dumps({
        "source": data.source,
        "design": "leave-one-astronaut-out on mission-phase observations",
        "overall": overall,
        "per_astronaut": per_astronaut,
    }, indent=2, default=str))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
