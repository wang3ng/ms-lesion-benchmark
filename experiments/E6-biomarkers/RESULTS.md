# E6 results — Aim 3 count / volume agreement

## Status

| Arm | Status |
| --- | --- |
| Experts vs Consensus — **Training** (15×7=105) | **Done** |
| Experts vs Consensus — **Testing** (38×7=266), incl. **8 GE** | **Done** |
| Bring-up 2D nnU-Net (MSLesSeg fold-0 val, **n=3**; not the report's E1) | **Done** — pulled from william |
| Frozen test predictions: E1, E2a, E2b, E2c, E8 on MSSEG ID, GE, ISBI | **Done** — `scripts/e6_frozen_agreement.py` |

## Headline

Across both splits, **lesion volume** agrees with Consensus (ICC ≈ 0.95–0.96), while **punctate count** (ESD &lt; 3 mm) does not (ICC ≈ 0.29 train / 0.44 test). Same masks; clinical count is the fragile quantity.

Bias = expert − consensus. Mean Dice: train 0.734, test 0.702. Test has 7 empty-reference pairs (`msseg_ts_07_08` × experts).

## Training (n = 105)

| Quantity | Pearson r | Spearman ρ | MAE | Bias | ICC(A,1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| count | 0.791 | 0.887 | 17.57 | +13.74 | 0.670 |
| volume_ml | 0.958 | 0.965 | 4.19 | +1.27 | **0.954** |
| punctate_count | 0.532 | 0.664 | 14.73 | +9.82 | **0.290** |
| punctate_volume_ml | 0.529 | 0.630 | 0.062 | +0.030 | 0.385 |

### By expert (train) — volume vs punctate count

| Expert | Vol ICC | Vol MAE | Punct. count ICC | Punct. count MAE |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.955 | 3.84 | 0.625 | 5.87 |
| 2 | 0.954 | 4.26 | 0.593 | 6.87 |
| 3 | 0.970 | 3.24 | 0.274 | 26.27 |
| 4 | 0.957 | 5.19 | 0.622 | 5.67 |
| 5 | 0.964 | 4.77 | 0.345 | 7.20 |
| 6 | 0.977 | 2.84 | 0.652 | 9.60 |
| 7 | 0.912 | 5.19 | 0.213 | 41.67 |

### By scanner (train; no GE)

| Scanner | n | Vol ICC | Count ICC | Punct. count ICC |
| --- | ---: | ---: | ---: | ---: |
| siemens_verio_3t | 35 | 0.954 | 0.612 | 0.253 |
| siemens_aera_1p5t | 35 | 0.929 | 0.648 | 0.251 |
| philips_ingenia_3t | 35 | 0.952 | 0.561 | 0.108 |

## Testing (n = 266), including GE

| Quantity | Pearson r | Spearman ρ | MAE | Bias | ICC(A,1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| count | 0.872 | 0.933 | 13.38 | +8.63 | 0.838 |
| volume_ml | 0.970 | 0.969 | 2.53 | +1.27 | **0.965** |
| punctate_count | 0.555 | 0.685 | 12.59 | +5.97 | **0.437** |
| punctate_volume_ml | 0.713 | 0.714 | 0.054 | +0.015 | 0.666 |

### By scanner (test) — GE hold-out

| Scanner | n | Vol ICC | Count ICC | Punct. count ICC |
| --- | ---: | ---: | ---: | ---: |
| **ge_discovery_3t** | **56** | **0.979** | **0.818** | **0.342** |
| siemens_verio_3t | 70 | 0.948 | 0.784 | 0.362 |
| siemens_aera_1p5t | 70 | 0.867 | 0.849 | 0.506 |
| philips_ingenia_3t | 70 | 0.936 | 0.838 | 0.372 |

On GE, volume agreement among experts vs Consensus remains excellent; punctate count ICC stays poor (~0.34).

## Artifacts

- `out_experts_train_by_rater/`, `out_experts_train_by_scanner/`
- `out_experts_test_by_rater/`, `out_experts_test_by_scanner/`
- Bland–Altman PNGs under the `*_by_rater` dirs

## Bring-up 2D nnU-Net (MSLesSeg small, fold 0 val) — not the report's E1

Source: william `Dataset501_MSLesSegSmall` / `nnUNetTrainer_20epochs` / fold_0 validation
preds vs `labelsTr`. Cases: `mslesseg_001`, `_004`, `_009` only (**n=3** — correlations
are unstable; treat as a bring-up clinical table, not a final claim). This is the
20-epoch 2D bring-up model, not the 3D 5-fold E1 of the final report; for that model,
see the frozen test predictions below.

| Case | Dice | ref_count | pred_count | ref_vol_mL | pred_vol_mL | ref_punct | pred_punct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mslesseg_001 | 0.824 | 13 | 53 | 15.46 | 20.10 | 3 | 35 |
| mslesseg_004 | 0.661 | 36 | 61 | 34.88 | 18.71 | 10 | 26 |
| mslesseg_009 | 0.282 | 11 | 48 | 1.69 | 3.82 | 1 | 22 |

Pooled agreement (`out_nnunet_e1/agreement_summary.csv`):

| Quantity | Pearson r | MAE | Bias (pred−ref) | ICC(A,1) |
| --- | ---: | ---: | ---: | ---: |
| count | 0.95 | 34.0 | **+34.0** | 0.13 |
| volume_ml | 0.77 | 7.65 | −3.14 | 0.71 |
| punctate_count | ≈0 | 23.0 | **+23.0** | ≈0 |
| punctate_volume_ml | 0.22 | 0.077 | +0.077 | 0.07 |

Same story as the expert table, sharper: the bring-up model **over-counts** (esp. punctate)
while volume ICC is moderate. The 3D 5-fold E1 does the opposite on MSSEG (count bias
−10.0 in-distribution), so this table should not be read as E1's behaviour. Artifacts:
`pairs_nnunet_e1.csv`, `out_nnunet_e1/`, preds under `data/predictions/nnunet_e1_mslesseg/`.

## Frozen test predictions (E1, E2a, E2b, E2c, E8)

`python scripts/e6_frozen_agreement.py` reads the per-scan tables of `scripts/score_test.py`
(`results/test/tables/cases_<model>_<set>.csv`), so it uses the report's lesion rule (Anima
port, 6-connected, > 3 mm³) rather than the 26-connected rule above, and counts small lesions
with the < 20 mm³ bin rather than ESD < 3 mm. The empty-consensus MSSEG scan is left out. ICC
CIs resample patients (ISBI: 21 scans from 5 patients). Full output, with Pearson, Spearman,
MAE, bias and CIs for ISBI too: `results/test/tables/agreement_icc.csv`.

ICC(A,1):

| Model | ID count | ID volume | ID small count | GE count | GE volume | GE small count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 nnU-Net | 0.848 | 0.951 | 0.794 | 0.901 | 0.940 | 0.592 |
| E2a oracle boxes (upper bound) | 0.984 | 0.982 | 0.849 | 0.896 | 0.956 | 0.399 |
| E2b E1 boxes | 0.876 | 0.937 | 0.799 | 0.980 | 0.875 | 0.439 |
| E2c brain box + tiles | 0.113 | 0.815 | 0.006 | 0.314 | 0.390 | 0.035 |
| E8 zoomed tiles | 0.602 | 0.759 | 0.292 | 0.452 | 0.448 | 0.046 |

MedSAM without lesion locations (E2c) keeps a volume ICC of 0.815 in-distribution while its
count ICC is 0.113 and its small-count ICC 0.006 (+58.4 small lesions per scan): its false
positives are small fragments that barely change volume.
