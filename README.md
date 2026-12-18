# AVATAR bone marrow chip digital twin

A computer model of the bone marrow chips flown on Artemis II, built for the
NASA BPS Digital AVATAR Challenge.

In plain terms: the model follows how stem cells on the chip divide and grow
into white and red blood cells, and what radiation does to them. It is based
on the published chip (Chou et al., *Nat Biomed Eng* 4:394–406, 2020). A
second layer gives each astronaut their own version of the model while letting
the crew share information. A third layer connects single-cell RNA data to the
same model.

Everything runs on a laptop from public data.

## Headline results

| Stage | What it checks | Result |
|---|---|---|
| 1. Growth | Untreated chip, 9 published values | worst value off by 1.31×; 28-day growth 266× (published ~270×) |
| 2. Radiation | Fit 10 results, predict 8 hidden ones | killing alone: 1.71× off; two explanations fit (1.27× and 1.15×); 1.26–1.37× on hidden data, 1.39–1.49× on new donors |
| 2b. Single-cell RNA | Which measurement tells the two explanations apart | correct identification 73% (counts) → 98% (with RNA velocity) |
| 3. Recovery | Drug experiment, one setting taken from one number | 1.31× across three hidden results |
| 0. Personalisation | Simulated crew with known answers | tells shared traits from individual ones, 99% sure with 4 astronauts |
| Inspiration4 | Real four-person crew, each astronaut hidden in turn | prediction improved for all four; mean error down 8.2% |

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The published values the model is fitted to are already in `results/`, so the
scripts run straight away. Run in this order from the repository root:

```bash
python src/run_chip_calibration.py    # stage 1: growth, untreated data only
python src/run_chip_radiation.py      # stage 2: radiation fit + hidden-data test
python src/run_chip_recovery.py       # stage 3: recovery after the drug
python src/run_chip_hierarchy.py      # stage 0: personalisation test
python src/run_chip_power.py          # design analysis: chips per astronaut
python src/run_chip_multimodal.py     # stage 2b: single-cell test (~5 min)
python src/check_mechanisms.py        # odds, combined model, day-28 predictions
python src/plot_chip_twin.py          # paper figure
python src/plot_slides.py             # slide figures
```

Each writes its numbers to `results/` and figures to `figures/`.

### Re-extracting the calibration data (optional)

The published values were taken from the paper's exact drawing data and by
measuring pixels, not by eye. To redo that, place the Chou et al. 2020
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

## Flight surgeon view (interactive demo)

**Live: https://oj-iro.github.io/avatar-marrow-twin/**

`docs/index.html` is a single web page that runs the fitted model in the
browser. Pick a crew member, set a radiation dose, and see the forecast with
its uncertainty. Open the file in any browser; it needs no server.

The crew in the demo is simulated, because real AVATAR results are not public
yet. To check the page's model against the Python results:

```bash
node tests/check_page_model.js docs/index.html results/chip_mechanism_checks.json
```

## Files

- `src/chip_twin.py`: the model: eight compartments, dynamics, radiation survival
- `src/run_chip_*.py`: calibration and validation stages
- `src/model.py`, `src/inspiration4_data.py`: hierarchical model and loader for the crew test
- `results/`: every number reported in the white paper
- `figures/`: every figure in the white paper and slides

## Licence

Code: MIT. Calibration values are measurements derived from Chou et al. 2020;
cite that paper when using them.
