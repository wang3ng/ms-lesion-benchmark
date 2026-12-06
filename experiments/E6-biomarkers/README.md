# E6 — Lesion count / volume agreement

Score frozen prediction masks against reference lesion masks for laboratory-style
biomarkers: lesion count, total volume (mL), and the punctate subset
(ESD < 3 mm ≈ 14.1 mm³).

This experiment does **not** retrain. It consumes predictions from E1–E5 (or the
group MedSAM / nnU-Net exports) and reports Pearson / Spearman, MAE, ICC(A,1),
and Bland–Altman bias ± 1.96 SD.

## Input CSV

Required columns:

| column | meaning |
| --- | --- |
| `case_id` | unique case key |
| `reference` | path to GT NIfTI mask |
| `prediction` | path to predicted NIfTI mask |

Optional: `cohort`, `spacing_x`, `spacing_y`, `spacing_z` (mm). If spacing
columns are absent, zooms are read from the reference NIfTI header.

See `pairs.example.csv` for the schema. Copy it and fill in real paths once
group or local prediction directories are available, for example:

```text
data/predictions/nnunet_msseg/
data/predictions/medsam_msseg/
```

## Status

See [`RESULTS.md`](RESULTS.md).

- Experts vs Consensus: **train (105)** and **test (266, incl. GE)** scored.
- Bring-up 2D nnU-Net, MSLesSeg fold-0 val (**n=3**, not the report's E1), scored under `out_nnunet_e1/`.
- Frozen test predictions of E1, E2a, E2b, E2c and E8 (MSSEG ID, GE, ISBI) scored by
  `scripts/e6_frozen_agreement.py` → `results/test/tables/agreement_icc.csv`.

## How to cite / reproduce

Submission copies:

- Group report: [`proposal/final_report.pdf`](../../proposal/final_report.pdf)
  (Aim~3 is §3.6 / Table 4).
- Short Aim~3 note: [`proposal/aim3_biomarkers_report.pdf`](../../proposal/aim3_biomarkers_report.pdf).
- Talk figure: [`figures/aim3_icc_e1_e2c_e8.png`](figures/aim3_icc_e1_e2c_e8.png)
  (regenerate with `python scripts/make_aim3_presentation_assets.py`).

Two scorers, two small-lesion definitions (do not mix them):

| Arm | Script | Lesion rule | Small-lesion rule | Tables |
| --- | --- | --- | --- | --- |
| Experts / bring-up masks | `scripts/score_biomarkers.py` | 26-connected | ESD &lt; 3 mm | `tables/`, BA figures |
| Frozen model test preds | `scripts/e6_frozen_agreement.py` | Anima port (6-connected, &gt; 3 mm³) | &lt; 20 mm³ bin | `results/test/tables/agreement_icc.csv` |

Frozen-model arm needs the already-scored per-scan CSVs from
`scripts/score_test.py` under `results/test/tables/cases_*.csv` (committed).
It does not re-read NIfTIs.

```bash
python scripts/e6_frozen_agreement.py
# → results/test/tables/agreement_icc.csv
```

## Run (expert / NIfTI arm)

Prefer the project venv (NumPy &lt; 2):

```bash
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
.\.venv\Scripts\python scripts/score_biomarkers.py experiments/E6-biomarkers/pairs.csv \
  --out experiments/E6-biomarkers/out
```

Outputs under `--out`:

- `per_case_biomarkers.csv` — count / volume / punctate / Dice per case
- `agreement_summary.csv` — correlation, MAE, ICC, LoA by quantity and cohort
- `bland_altman_count.png`, `bland_altman_volume.png`
- `run_meta.json`

## Locked constants (expert / NIfTI arm)

- Connectivity: 26-connected components
- Punctate: ESD < 3 mm
- Detection F1 (related WP): min overlap 0.10, max pred/ref volume ratio 5
