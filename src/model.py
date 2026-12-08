"""Bayesian hierarchical N-of-1 model with dynamic borrowing.

The model treats every subject as a single-case longitudinal unit (an N-of-1
design) with a baseline / mission / recovery phase structure. The estimand of
interest is each subject's **mission effect** for each biomarker -- the shift in
level during the mission (or intervention) phase relative to that subject's own
baseline.

With only a handful of subjects per group, group-level estimates are weak on
their own. The model therefore *borrows strength*: each group's population
effect is tied to a study-level **pooled** effect through a **commensurate
prior** (Hobbs et al., 2011). The commensurability scale is itself estimated
from the data -- when a group agrees with the pooled estimate it is small and
borrowing is strong; when a group conflicts it inflates and that group's
estimate falls back on its own data. This is the "dynamic" in dynamic
borrowing: it pre-empts the criticism that the result is an artefact of the
prior.

This structure is general. With two groups (e.g. a small "crew" and a large
"analog" cohort) the small group is pulled toward the pooled mean -- which the
large group dominates -- so it recovers the "borrow from an external cohort"
case. With several countermeasure arms (e.g. the bed rest proxy data) each arm
borrows from the study-level pool.

Three borrowing modes are provided so the demonstration can contrast them:

  * ``"none"``     - every group modelled independently (no borrowing)
  * ``"dynamic"``  - commensurate prior, borrowing scale estimated (recommended)
  * ``"full"``     - every group pooled tightly onto the study-level effect
                     (naive borrowing)

The model adapts to the data it is given: the recovery-phase term is included
only when recovery-phase observations exist, and the within-subject drift term
only when subjects have enough timepoints to identify it (a pre/post design
cannot separate drift from the effect, so drift is dropped there).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pymc as pm

BORROWING_MODES = ("none", "dynamic", "full")

# Minimum median timepoints-per-subject for the within-subject drift term to be
# identifiable. A pre/post (2-timepoint) design cannot separate drift from the
# mission effect, so drift is dropped below this threshold.
_DRIFT_MIN_TIMEPOINTS = 3


@dataclass
class ModelData:
    """Index arrays and coordinates derived from a tidy observation table.

    Two designs are supported (see :func:`prepare_model_data`):

      * ``"longitudinal"`` -- multiple timepoints per phase; the model estimates
        a per-subject intercept, mission effect, recovery offset, and drift.
      * ``"paired"`` -- a pre/post design with one observation per phase; the
        model works directly on the within-subject difference (post - pre), so
        no intercept is needed and the geometry is well-conditioned.
    """

    observations: pd.DataFrame
    subjects: list[str]
    biomarkers: list[str]
    cohorts: list[str]
    design: str                      # "longitudinal" or "paired"
    subject_cohort_idx: np.ndarray    # per-subject cohort index

    # --- longitudinal-design arrays (per raw observation) ------------------
    subject_idx: np.ndarray
    biomarker_idx: np.ndarray
    cohort_idx: np.ndarray
    is_mission: np.ndarray
    is_recovery: np.ndarray
    time_c: np.ndarray
    value: np.ndarray
    has_recovery: bool
    has_drift: bool

    # --- paired-design arrays (per subject x biomarker difference) ---------
    delta_value: np.ndarray | None = None
    delta_subject_idx: np.ndarray | None = None
    delta_biomarker_idx: np.ndarray | None = None
    delta_cohort_idx: np.ndarray | None = None

    def cohort_index(self, name: str) -> int:
        """Position of a named cohort in ``cohorts`` (raises if absent)."""
        return self.cohorts.index(name)


def prepare_model_data(observations: pd.DataFrame) -> ModelData:
    """Turn a tidy observation table into the index arrays the model needs.

    Expects columns: subject_id, cohort, biomarker, phase, time_index, value.
    """
    required = {"subject_id", "cohort", "biomarker", "phase", "time_index", "value"}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError(f"observations is missing columns: {sorted(missing)}")

    obs = observations.copy()
    obs["phase"] = obs["phase"].astype(str)

    subjects = sorted(obs["subject_id"].unique().tolist())
    biomarkers = sorted(obs["biomarker"].unique().tolist())
    cohorts = sorted(obs["cohort"].unique().tolist())

    subject_pos = {s: i for i, s in enumerate(subjects)}
    biomarker_pos = {b: i for i, b in enumerate(biomarkers)}
    cohort_pos = {c: i for i, c in enumerate(cohorts)}

    subject_idx = obs["subject_id"].map(subject_pos).to_numpy()
    biomarker_idx = obs["biomarker"].map(biomarker_pos).to_numpy()

    subject_cohort = (
        obs[["subject_id", "cohort"]]
        .drop_duplicates()
        .set_index("subject_id")
        .loc[subjects, "cohort"]
    )
    subject_cohort_idx = subject_cohort.map(cohort_pos).to_numpy()
    cohort_idx = subject_cohort_idx[subject_idx]

    is_mission = (obs["phase"] == "mission").to_numpy(dtype=float)
    is_recovery = (obs["phase"] == "recovery").to_numpy(dtype=float)

    # Centre time within each subject -- groups may be sampled at different
    # numbers of timepoints, so a global centring would conflate them.
    time_c = (
        obs.groupby("subject_id")["time_index"]
        .transform(lambda s: s - s.mean())
        .to_numpy(dtype=float)
    )

    has_recovery = bool(is_recovery.any())
    timepoints_per_subject = obs.groupby("subject_id")["time_index"].nunique()
    has_drift = bool(timepoints_per_subject.median() >= _DRIFT_MIN_TIMEPOINTS)

    # Detect the design. A paired (pre/post) design has no recovery phase and
    # at most one observation per (subject, biomarker, phase) -- which makes a
    # per-subject intercept saturate the likelihood. The difference model used
    # in that case sidesteps the intercept entirely.
    max_per_cell = (
        obs.groupby(["subject_id", "biomarker", "phase"], observed=True).size().max()
    )
    if not has_recovery and max_per_cell <= 1:
        design = "paired"
        # Compute within-subject differences (post - pre) where both phases exist.
        wide = (
            obs.pivot_table(
                index=["subject_id", "biomarker", "cohort"],
                columns="phase",
                values="value",
                aggfunc="mean",
            )
            .dropna(subset=["baseline", "mission"])
            .reset_index()
        )
        wide["delta"] = wide["mission"] - wide["baseline"]
        delta_value = wide["delta"].to_numpy(dtype=float)
        delta_subject_idx = wide["subject_id"].map(subject_pos).to_numpy()
        delta_biomarker_idx = wide["biomarker"].map(biomarker_pos).to_numpy()
        delta_cohort_idx = wide["cohort"].map(cohort_pos).to_numpy()
    else:
        design = "longitudinal"
        delta_value = delta_subject_idx = delta_biomarker_idx = delta_cohort_idx = None

    return ModelData(
        observations=obs,
        subjects=subjects,
        biomarkers=biomarkers,
        cohorts=cohorts,
        design=design,
        subject_idx=subject_idx,
        biomarker_idx=biomarker_idx,
        cohort_idx=cohort_idx,
        subject_cohort_idx=subject_cohort_idx,
        is_mission=is_mission,
        is_recovery=is_recovery,
        time_c=time_c,
        value=obs["value"].to_numpy(dtype=float),
        has_recovery=has_recovery,
        has_drift=has_drift,
        delta_value=delta_value,
        delta_subject_idx=delta_subject_idx,
        delta_biomarker_idx=delta_biomarker_idx,
        delta_cohort_idx=delta_cohort_idx,
    )


def build_nof1_model(
    observations: pd.DataFrame,
    borrowing: str = "dynamic",
    prior_overrides: dict | None = None,
) -> tuple[pm.Model, ModelData]:
    """Build the hierarchical N-of-1 PyMC model.

    Parameters
    ----------
    observations
        Tidy table (see :func:`prepare_model_data`).
    borrowing
        One of ``"none"``, ``"dynamic"``, ``"full"`` -- see module docstring.
    prior_overrides
        Optional dict overriding specific prior scales -- used by the prior
        sensitivity analysis. Supported keys: ``commensurate_sd_sigma`` (default
        2.0), ``tau_effect_sigma`` (default 0.5). All other priors are fixed.

    Returns
    -------
    (model, model_data)
        The PyMC model and the derived index bundle (needed to interpret the
        posterior).
    """
    if borrowing not in BORROWING_MODES:
        raise ValueError(f"borrowing must be one of {BORROWING_MODES}, got {borrowing!r}")

    p = prior_overrides or {}
    commensurate_sd_sigma = float(p.get("commensurate_sd_sigma", 2.0))
    tau_effect_sigma = float(p.get("tau_effect_sigma", 0.5))

    md = prepare_model_data(observations)
    coords = {
        "subject": md.subjects,
        "biomarker": md.biomarkers,
        "cohort": md.cohorts,
    }
    subject_cohort_of = np.asarray(md.subject_cohort_idx)

    with pm.Model(coords=coords) as model:
        # --- Group-level mission effect, with dynamic borrowing -----------------
        # Each group's population mission effect (theta_group) is, under dynamic
        # borrowing, tied to a study-level pooled effect via a commensurate
        # prior whose scale is estimated from the data.
        if borrowing == "none":
            # Every group modelled independently -- no borrowing.
            theta_group = pm.Normal(
                "theta_group", mu=0.0, sigma=5.0, dims=("cohort", "biomarker")
            )
            commensurate_sd = None
        else:
            theta_pooled = pm.Normal("theta_pooled", mu=0.0, sigma=5.0, dims="biomarker")
            # Non-centered so the scale/location pair does not form a funnel.
            theta_group_z = pm.Normal(
                "theta_group_z", 0.0, 1.0, dims=("cohort", "biomarker")
            )
            if borrowing == "full":
                # Every group pinned tightly onto the pooled effect (naive).
                theta_group = pm.Deterministic(
                    "theta_group",
                    theta_pooled[None, :] + 0.05 * theta_group_z,
                    dims=("cohort", "biomarker"),
                )
                commensurate_sd = None
            else:  # "dynamic" -- commensurate prior
                # Small commensurate_sd -> strong borrowing; large -> the group
                # estimate ignores the pool.
                commensurate_sd = pm.HalfNormal(
                    "commensurate_sd", sigma=commensurate_sd_sigma, dims="biomarker"
                )
                theta_group = pm.Deterministic(
                    "theta_group",
                    theta_pooled[None, :] + commensurate_sd[None, :] * theta_group_z,
                    dims=("cohort", "biomarker"),
                )

        # --- Likelihood branches by design --------------------------------------
        if md.design == "paired":
            # Pre/post design with one observation per (subject, biomarker).
            # Baseline imbalance is handled by differencing within each subject
            # -- mathematically equivalent to a per-subject intercept being
            # absorbed into the difference. With one delta per subject the true
            # between-subject effect spread and observation noise are not
            # separately identifiable, so a single tau_effect[cohort, biomarker]
            # plays both roles: the residual SD of differences within a group.
            tau_effect = pm.HalfNormal(
                "tau_effect", sigma=tau_effect_sigma, dims=("cohort", "biomarker")
            )
            d_subj = md.delta_subject_idx
            d_bm = md.delta_biomarker_idx
            d_cohort = md.delta_cohort_idx
            mu_delta = theta_group[d_cohort, d_bm]
            pm.Normal(
                "delta", mu=mu_delta, sigma=tau_effect[d_cohort, d_bm],
                observed=md.delta_value,
            )
        else:
            # --- Subject-level mission effects (non-centered, longitudinal) -----
            # Groups have few subjects each, so the between-subject spread of
            # the mission effect cannot be estimated from a group's data alone.
            # An informative HalfNormal prior on tau_effect regularises it.
            tau_effect = pm.HalfNormal("tau_effect", sigma=tau_effect_sigma, dims="cohort")
            effect_z = pm.Normal(
                "effect_z", mu=0.0, sigma=1.0, dims=("subject", "biomarker")
            )
            effect = pm.Deterministic(
                "effect",
                theta_group[subject_cohort_of, :]
                + tau_effect[subject_cohort_of][:, None] * effect_z,
                dims=("subject", "biomarker"),
            )

            # Measurement noise (only meaningful in the longitudinal design where
            # within-phase replicates separate noise from effect variability).
            sigma = pm.HalfNormal("sigma", sigma=2.0, dims=("cohort", "biomarker"))
            # Longitudinal design: per-subject intercept (centered), optional
            # recovery offset, optional drift. The centered subject intercept
            # is what de-confounds the group comparison from baseline imbalance.
            subj = pm.Data("subject_idx", md.subject_idx)
            bm = pm.Data("biomarker_idx", md.biomarker_idx)
            cohort = pm.Data("cohort_idx", md.cohort_idx)
            is_mission = pm.Data("is_mission", md.is_mission)
            is_recovery = pm.Data("is_recovery", md.is_recovery)
            time_c = pm.Data("time_c", md.time_c)

            mu_intercept = pm.Normal("mu_intercept", mu=0.0, sigma=5.0, dims="biomarker")
            tau_intercept = pm.HalfNormal("tau_intercept", sigma=2.0)
            intercept = pm.Normal(
                "intercept", mu=mu_intercept, sigma=tau_intercept,
                dims=("subject", "biomarker"),
            )

            level = intercept[subj, bm] + effect[subj, bm] * is_mission

            if md.has_recovery:
                rho = pm.Normal("rho", mu=0.0, sigma=2.0, dims="biomarker")
                tau_recovery = pm.HalfNormal("tau_recovery", sigma=0.5)
                recovery_z = pm.Normal(
                    "recovery_z", 0.0, 1.0, dims=("subject", "biomarker")
                )
                recovery = pm.Deterministic(
                    "recovery", rho[None, :] + tau_recovery * recovery_z,
                    dims=("subject", "biomarker"),
                )
                level = level + recovery[subj, bm] * is_recovery

            if md.has_drift:
                tau_drift = pm.HalfNormal("tau_drift", sigma=0.5)
                drift_z = pm.Normal("drift_z", 0.0, 1.0, dims=("subject", "biomarker"))
                drift = pm.Deterministic(
                    "drift", tau_drift * drift_z, dims=("subject", "biomarker")
                )
                level = level + drift[subj, bm] * time_c

            pm.Normal("value", mu=level, sigma=sigma[cohort, bm], observed=md.value)

    return model, md


def sample_model(
    model: pm.Model,
    draws: int = 1500,
    tune: int = 2000,
    chains: int = 4,
    seed: int = 20260605,
    target_accept: float = 0.99,
):
    """Sample the posterior with NUTS and sensible defaults for this model."""
    with model:
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            random_seed=seed,
            target_accept=target_accept,
            progressbar=False,
        )
        pm.sample_posterior_predictive(
            idata, extend_inferencedata=True, random_seed=seed, progressbar=False
        )
    return idata


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from synthetic_data import CohortConfig, generate_cohort

    print("=== synthetic data (crew + analog) ===")
    cohort = generate_cohort(CohortConfig(regime="concordant"))
    for mode in BORROWING_MODES:
        model, md = build_nof1_model(cohort.observations, borrowing=mode)
        print(f"[{mode}] {len(model.free_RVs)} free RVs | "
              f"{len(md.cohorts)} cohorts, {len(md.subjects)} subjects | "
              f"has_recovery={md.has_recovery} has_drift={md.has_drift}")

    try:
        from bedrest_data import load_bedrest

        print("\n=== bed rest data (3 countermeasure arms) ===")
        bed = load_bedrest()
        for mode in BORROWING_MODES:
            model, md = build_nof1_model(bed.observations, borrowing=mode)
            print(f"[{mode}] {len(model.free_RVs)} free RVs | "
                  f"cohorts={md.cohorts} | "
                  f"has_recovery={md.has_recovery} has_drift={md.has_drift}")
    except FileNotFoundError as exc:
        print(f"\n(bed rest data not available: {exc})")
