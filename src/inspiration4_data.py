"""Loader for the Inspiration4 (SOMA) serum dataset — NASA OSDR OSD-575.

This is the most structurally relevant proxy that exists for Artemis II:
**a real four-person civilian spaceflight crew** (Inspiration4, SpaceX, 2021)
with multi-modal serum measurements at three pre-flight and four post-flight
timepoints. Same n. Same baseline / mission / recovery phase structure.
Same kind of biomarkers Artemis II's Standard Measures study will collect.

OSDR study: https://osdr.nasa.gov/bio/repo/data/studies/OSD-575
SOMA paper: Kim et al., Nature 632 (2024) 1145–1154

Four panels across two sample types (serum + urine) are loaded and combined:
  * **CMP** — serum Comprehensive Metabolic Panel (clinical chemistry, 19 analytes)
  * **Cardiovascular** — serum Eve Technologies HDCVD9 panel (9 inflammation markers)
  * **Immune** — serum Eve Technologies HD71 cytokine/chemokine panel (71 markers)
  * **Urine immune** — urinary Alamar NULISA inflammation panel (OSD-656, ~200 markers)

The multi-fluid framing demonstrates the model handles multi-modal data: the
same biomarker (e.g. IL-6) appears in two compartments with different
trajectories, and each enters the hierarchy as a distinct outcome.

The four crew members are coded C001-C004. Timepoints are encoded as
days-relative-to-launch (L-92 = 92 days before, R+1 = 1 day after return).
Phases follow the Artemis II convention:

  * **baseline** = L-92, L-44, L-3 (3 pre-flight timepoints)
  * **mission**  = R+1 (immediate post-return)
  * **recovery** = R+45, R+82, R+194 (longer post-flight follow-up)

The longitudinal branch of the model is the natural fit (multiple
timepoints per phase). The loader returns a focused panel of biomarkers
across the three assay types; the full ~100-biomarker output is available
via ``full_panel=True``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
I4_DIR = ROOT / "data" / "raw" / "inspiration4"
CMP_FILE = I4_DIR / "LSDS-8_Comprehensive_Metabolic_Panel_CMP.upload_SUBMITTED.csv"
CV_FILE = I4_DIR / "LSDS-8_Multiplex_serum_cardiovascular_EvePanel_TRANSFORMED.csv"
IM_FILE = I4_DIR / "LSDS-8_Multiplex_serum_immune_EvePanel_TRANSFORMED.csv"
URINE_FILE = I4_DIR / "LSDS-64_Multiplex_urine.immune.AlamarPanel_TRANSFORMED.csv"

# Timepoint -> (day relative to launch, phase, time_index)
_PHASE_OF_TIMEPOINT = {
    "L-92":   (-92, "baseline", 0),
    "L-44":   (-44, "baseline", 1),
    "L-3":     (-3, "baseline", 2),
    "R+1":     (1,  "mission",  3),
    "R+45":   (45,  "recovery", 4),
    "R+82":   (82,  "recovery", 5),
    "R+194": (194,  "recovery", 6),
}

# Focused panel: a small representative subset across the three assay types,
# chosen for biological relevance to spaceflight stress (rather than maximizing
# count). Keeps the demonstration interpretable and fast to fit.
_FOCUSED_PANEL = {
    "cmp": [
        "GLUCOSE", "CHOLESTEROL", "CREATININE", "BUN/CREATININE RATIO",
        "ALBUMIN", "PROTEIN; TOTAL", "ALT", "CALCIUM",
    ],
    "cardiovascular": [
        "crp_concentration_picogram_per_milliliter",        # C-reactive protein -- key inflammation marker
        "fibrinogen_concentration_nanogram_per_milliliter",  # coagulation / acute-phase
        "haptoglobin_concentration_nanogram_per_milliliter", # iron + acute-phase
    ],
    "immune": [
        "il_6_concentration_picogram_per_milliliter",   # canonical inflammatory cytokine
        "tnfα_concentration_picogram_per_milliliter",   # canonical inflammatory cytokine
        "ifnγ_concentration_picogram_per_milliliter",   # T-cell response
        "il_10_concentration_picogram_per_milliliter",  # anti-inflammatory counterpart
    ],
    "urine_immune": [
        "il6_concentration_npq",     # urinary IL-6 -- systemic inflammation reflected in urine
        "il10_concentration_npq",    # urinary IL-10 -- anti-inflammatory counterpart
        "tnf_concentration_npq",     # urinary TNF-alpha
        "cxcl10_concentration_npq",  # IP-10 -- interferon-induced chemokine, T-cell trafficking
        "ccl2_concentration_npq",    # MCP-1 -- monocyte recruitment, kidney stress
    ],
}


@dataclass
class InspirationData:
    """Tidy Inspiration4 observations + per-subject metadata."""

    observations: pd.DataFrame      # subject_id, cohort, biomarker, phase, time_index, value
    subject_metadata: pd.DataFrame  # subject_id, sex, days_to_launch metadata
    source: str = field(default="NASA OSDR OSD-575 (Inspiration4 serum, n=4 civilian crew)")


def _parse_sample_name(name: str) -> tuple[str, str] | tuple[None, None]:
    """'C001_serum_L-3' or 'C001_urine_R+1' -> ('C001', 'L-3' | 'R+1')."""
    m = re.match(r"^(C00\d)_(?:serum|urine)_(L-\d+|R\+\d+)$", name)
    return (m.group(1), m.group(2)) if m else (None, None)


def _load_cmp(path: Path) -> pd.DataFrame:
    """Tidy the CMP file: rows already long-form."""
    cmp = pd.read_csv(path)
    cmp = cmp.rename(columns={"SUBJECT_ID": "subject_id", "VALUE": "value"})
    cmp["biomarker"] = cmp["ANALYTE"].astype(str)
    cmp["assay"] = "cmp"
    cmp["value"] = pd.to_numeric(cmp["value"], errors="coerce")
    return cmp[["subject_id", "biomarker", "timepoint", "value", "assay"]].dropna(subset=["value"])


def _load_wide_panel(path: Path, assay_name: str) -> pd.DataFrame:
    """Tidy one of the Eve Tech wide panels (cardiovascular / immune).

    Picks only the ``_concentration_`` columns (skipping the ``_percent`` columns
    which are normalised duplicates).
    """
    df = pd.read_csv(path)
    sample_col = df.columns[0]
    biomarker_cols = [c for c in df.columns[1:] if "_concentration_" in c]
    long = df.melt(id_vars=[sample_col], value_vars=biomarker_cols,
                   var_name="biomarker", value_name="value")
    parsed = long[sample_col].apply(_parse_sample_name)
    long["subject_id"] = parsed.apply(lambda x: x[0])
    long["timepoint"] = parsed.apply(lambda x: x[1])
    long["assay"] = assay_name
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    return long[["subject_id", "biomarker", "timepoint", "value", "assay"]].dropna(subset=["subject_id", "value"])


def load_inspiration4(
    cmp_path: Path = CMP_FILE,
    cv_path: Path = CV_FILE,
    im_path: Path = IM_FILE,
    urine_path: Path = URINE_FILE,
    full_panel: bool = False,
    standardise: bool = True,
) -> InspirationData:
    """Load Inspiration4 serum into the model's tidy schema.

    Parameters
    ----------
    full_panel
        If False (default), keep only a focused, biologically-relevant subset
        of biomarkers (15 total across the three assays). If True, return all
        ~99 biomarkers.
    standardise
        If True (default), z-score each biomarker across all observations.
        Necessary because the three panels have wildly different units
        (mg/dL vs ng/mL vs pg/mL).
    """
    for p in (cmp_path, cv_path, im_path, urine_path):
        if not p.exists():
            raise FileNotFoundError(
                f"{p.name} not found in data/raw/inspiration4/ — see SETUP_CHECKLIST.md"
            )
    cmp_long = _load_cmp(cmp_path)
    cv_long = _load_wide_panel(cv_path, "cardiovascular")
    im_long = _load_wide_panel(im_path, "immune")
    urine_long = _load_wide_panel(urine_path, "urine_immune")

    if not full_panel:
        cmp_long = cmp_long[cmp_long["biomarker"].isin(_FOCUSED_PANEL["cmp"])]
        cv_long = cv_long[cv_long["biomarker"].isin(_FOCUSED_PANEL["cardiovascular"])]
        im_long = im_long[im_long["biomarker"].isin(_FOCUSED_PANEL["immune"])]
        urine_long = urine_long[urine_long["biomarker"].isin(_FOCUSED_PANEL["urine_immune"])]

    combined = pd.concat([cmp_long, cv_long, im_long, urine_long], ignore_index=True)
    # Prefix biomarker name with assay so panels don't collide.
    combined["biomarker"] = combined["assay"] + ":" + combined["biomarker"]

    phase_info = combined["timepoint"].map(_PHASE_OF_TIMEPOINT)
    combined = combined.assign(
        day_to_launch=phase_info.map(lambda x: x[0] if x else np.nan),
        phase=phase_info.map(lambda x: x[1] if x else None),
        time_index=phase_info.map(lambda x: x[2] if x else None),
    ).dropna(subset=["phase"])
    combined["phase"] = pd.Categorical(
        combined["phase"], categories=["baseline", "mission", "recovery"], ordered=True
    )

    # Single-cohort framing: the four Inspiration4 crew are the focus group.
    # (Sex-stratified borrowing was considered but with n=2/sex it doesn't
    # provide meaningful borrowing leverage.)
    combined["cohort"] = "crew"

    if standardise:
        stats = combined.groupby("biomarker", observed=True)["value"].agg(["mean", "std"])
        combined = combined.merge(stats, on="biomarker", how="left")
        combined["value"] = (combined["value"] - combined["mean"]) / combined["std"].replace(0, np.nan)
        combined = combined.drop(columns=["mean", "std"]).dropna(subset=["value"])

    cmp_subjects = pd.read_csv(cmp_path)[["SUBJECT_ID", "SEX"]].drop_duplicates()
    subject_metadata = cmp_subjects.rename(
        columns={"SUBJECT_ID": "subject_id", "SEX": "sex"}
    ).sort_values("subject_id").reset_index(drop=True)

    obs = combined[
        ["subject_id", "cohort", "biomarker", "phase", "time_index", "value"]
    ].copy()
    obs["time_index"] = obs["time_index"].astype(int)

    return InspirationData(observations=obs, subject_metadata=subject_metadata)


if __name__ == "__main__":
    d = load_inspiration4()
    obs = d.observations
    print(f"source: {d.source}")
    print(f"tidy observations: {len(obs):,} rows")
    print(f"subjects: {sorted(obs['subject_id'].unique())}")
    print(f"phases: {obs['phase'].value_counts().to_dict()}")
    print(f"biomarkers ({obs['biomarker'].nunique()}):")
    for b in sorted(obs['biomarker'].unique()):
        print(f"  {b}")
    pairs = obs.groupby(['subject_id','biomarker'], observed=True)['phase'].nunique()
    print(f"\n(subject, biomarker) coverage: "
          f"{(pairs == 3).sum()} have all 3 phases of {len(pairs)} total")
