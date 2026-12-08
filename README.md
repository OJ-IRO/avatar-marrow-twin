# AVATAR bone marrow chip digital twin

A hybrid mechanistic–Bayesian digital twin of the bone marrow chip flown on
Artemis II (NASA BPS Digital AVATAR Challenge). A compartmental model of
blood-cell production on the chip (Chou et al., *Nat Biomed Eng* 4:394–406,
2020), with radiation injury, a hierarchical layer that personalises the
model's mechanistic parameters per astronaut, and scRNA-seq observation
equations.

Everything runs on a laptop from public data.

## Headline results

| Stage | What it tests | Result |
|---|---|---|
| 1. Kinetics | Untreated chip, 9 published anchors | worst anchor 1.31×; 28-day expansion 266× (published ~270×) |
| 2. Radiation | Fit 10 observations, predict 8 withheld | kill-only 1.71×; two mechanisms fit (1.27× and 1.15×); 1.26–1.37× held out, 1.39–1.49× on new donors |
| 2b. scRNA-seq | Which measurement separates the two mechanisms | correct identification 73% (counts) → 98% (with RNA velocity) |
| 3. Recovery | Drug experiment, one parameter set from one number | 1.31× across three held-out observations |
| 0. Hierarchy | Simulated crew at known truth | separates shared from individual properties, P = 0.99 at n = 4 |
| Inspiration4 | Real four-person crew, leave-one-out | prediction improved for all four; mean error down 8.2% |

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The extracted calibration data are already in `results/`, so the model
scripts run straight away. Run in this order from the repository root:

```bash
python src/run_chip_calibration.py    # stage 1: kinetics, untreated data only
python src/run_chip_radiation.py      # stage 2: radiation fit + held-out test
python src/run_chip_recovery.py       # stage 3: recovery after the drug
python src/run_chip_hierarchy.py      # stage 0: hierarchy on mechanistic parameters
python src/run_chip_power.py          # design analysis: chips per astronaut
python src/run_chip_multimodal.py     # stage 2b: scRNA-seq discrimination (~5 min)
python src/check_mechanisms.py        # odds, combined model, day-28 predictions
python src/plot_chip_twin.py          # paper figure
python src/plot_slides.py             # slide figures
```

Each writes its numbers to `results/` and figures to `figures/`.

### Re-extracting the calibration data (optional)

The published figure values were read from the paper's vector graphics and
by pixel measurement, not by eye. To redo that, place the Chou et al. 2020
main PDF at `source-papers/chou-2020.pdf` and its supplementary PDF at
`source-papers/chou-supplementary.pdf` (not redistributed here; available from
the journal), install `pdftoppm` (poppler), then:

```bash
python src/extract_chou_figures.py
python src/digitise_supplementary.py
```

### Inspiration4 crew test (optional)

Download the four CSV files listed in `src/inspiration4_data.py` from NASA
OSDR ([OSD-575](https://osdr.nasa.gov/bio/repo/data/studies/OSD-575) and
OSD-656) into `data/raw/inspiration4/`, then:

```bash
python src/run_loao_inspiration4.py
python src/run_partial_holdout.py
```

## Files

- `src/chip_twin.py` — the model: eight compartments, dynamics, radiation survival
- `src/run_chip_*.py` — calibration and validation stages
- `src/model.py`, `src/inspiration4_data.py` — hierarchical model and loader for the crew test
- `results/` — every number reported in the white paper
- `figures/` — every figure in the white paper and slides

## Licence

Code: MIT. Calibration values are measurements derived from Chou et al. 2020;
cite that paper when using them.
