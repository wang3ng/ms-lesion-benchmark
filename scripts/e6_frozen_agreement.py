"""Aim 3 / E6 on the frozen test predictions: lesion count, volume and small-lesion count agreement.

    python scripts/e6_frozen_agreement.py      # writes results/test/tables/agreement_icc.csv

Reads the per-scan tables written by scripts/score_test.py (results/test/tables/cases_<model>_<set>.csv), so no
mask is re-read and no model is re-run. Lesions follow the same rule as every other test result (Anima port,
6-connected, > 3 mm³); the small-lesion count uses the < 20 mm³ bin fixed from the MSSEG training counts. The
empty-consensus MSSEG scan is left out, as in the rest of the test results.

Statistics come from msbench.metrics.agreement (ICC(A,1), Pearson, Spearman, MAE, bias), the same code as the
expert-vs-consensus arm of E6. ICC CIs are percentile bootstraps over patients (10,000 resamples, seed from
configs/experiment.yaml); ISBI's 21 scans come from 5 patients, so its point estimates are over scans but its
CIs resample whole patients.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msbench.config import load_config  # noqa: E402
from msbench.metrics.agreement import icc_two_way_absolute, summarize_agreement  # noqa: E402

TABLES = ROOT / "results" / "test" / "tables"
OUT = TABLES / "agreement_icc.csv"
MODELS = ["E1", "E2a", "E2b", "E2c", "E8"]
SETS = ["msseg_id", "msseg_ge", "isbi_r1", "isbi_r2"]
QUANTITIES = {
    "lesion count": ("n_ref_lesions", "n_pred_lesions"),
    "volume (mL)": ("ref_volume_ml", "pred_volume_ml"),
    "lesion count <20 mm3": ("n_ref_<20", "n_pred_<20"),
}
N_BOOT = 10_000


def patient_id(case_id: str) -> str:
    # ISBI scans are <subject>_<timepoint>; every MSSEG scan is its own patient.
    m = re.match(r"(isbi_\w+?\d+)_\d+$", case_id)
    return m.group(1) if m else case_id


def patient_bootstrap_icc(ref: np.ndarray, pred: np.ndarray, patients: np.ndarray, rng) -> tuple[float, float]:
    groups = [np.flatnonzero(patients == p) for p in np.unique(patients)]
    stats = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        stats[b] = icc_two_way_absolute(ref[idx], pred[idx])
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    rng = np.random.default_rng(load_config()["seed"])
    rows = []
    for test_set in SETS:
        for model in MODELS:
            df = pd.read_csv(TABLES / f"cases_{model}_{test_set}.csv")
            df = df[df["n_ref_lesions"] > 0].reset_index(drop=True)
            patients = df["case_id"].map(patient_id).to_numpy()
            for quantity, (ref_col, pred_col) in QUANTITIES.items():
                ref = df[ref_col].to_numpy(dtype=float)
                pred = df[pred_col].to_numpy(dtype=float)
                summary = summarize_agreement(ref, pred)
                lo, hi = patient_bootstrap_icc(ref, pred, patients, rng)
                rows.append({
                    "set": test_set, "model": model, "quantity": quantity,
                    "n_scans": summary.n, "n_patients": len(np.unique(patients)),
                    "icc": summary.icc, "icc_ci_low": lo, "icc_ci_high": hi,
                    "pearson_r": summary.pearson_r, "spearman_rho": summary.spearman_rho,
                    "mae": summary.mae, "bias": summary.bias,
                })
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(out)} rows)")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
