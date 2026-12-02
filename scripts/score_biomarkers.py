#!/usr/bin/env python3
"""Score lesion count/volume agreement between reference and prediction masks.

Input CSV columns (required):
  case_id, reference, prediction

Optional columns:
  spacing_x, spacing_y, spacing_z   # mm; default: read from reference NIfTI zooms
  cohort                          # e.g. msseg_id, msseg_ge, isbi_r1

Example:
  python scripts/score_biomarkers.py pairs.csv --out experiments/E6-biomarkers/out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from msbench.metrics.agreement import bland_altman, summarize_agreement
from msbench.metrics.biomarkers import lesion_volumes_mm3, summarize_volumes
from msbench.metrics.overlap import dice as dice_coefficient


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _load_mask(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    spacing = tuple(float(x) for x in img.header.get_zooms()[:3])
    return data, spacing


def _bland_altman_figure(
    reference: np.ndarray,
    prediction: np.ndarray,
    title: str,
    ylabel: str,
    out_path: Path,
) -> None:
    plt = _plt()
    ba = bland_altman(reference, prediction)
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.scatter(ba.means, ba.diffs, c="0.2", s=28)
    ax.axhline(ba.mean_diff, color="C0", lw=1.5, label=f"bias={ba.mean_diff:.3g}")
    ax.axhline(ba.loa_low, color="C3", ls="--", lw=1.2, label=f"LoA [{ba.loa_low:.3g}, {ba.loa_high:.3g}]")
    ax.axhline(ba.loa_high, color="C3", ls="--", lw=1.2)
    ax.set_xlabel("Mean of reference and prediction")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _mask_summary_cached(
    path: Path,
    spacing: tuple[float, float, float],
    cache: dict[str, dict],
) -> tuple[dict, np.ndarray]:
    key = str(path.resolve())
    if key in cache:
        return cache[key]["summary"], cache[key]["data"]
    data, _ = _load_mask(path)
    summary = summarize_volumes(lesion_volumes_mm3(data, spacing))
    summary["empty"] = not np.asarray(data).astype(bool).any()
    cache[key] = {"summary": summary, "data": data}
    return summary, data


def score_pairs(pairs: pd.DataFrame, checkpoint_csv: Path | None = None) -> pd.DataFrame:
    done: dict[str, dict] = {}
    if checkpoint_csv and checkpoint_csv.exists():
        prev = pd.read_csv(checkpoint_csv)
        done = {str(r["case_id"]): r.to_dict() for _, r in prev.iterrows()}
        print(f"resume: {len(done)} cases already scored", flush=True)

    rows = list(done.values())
    cache: dict[str, dict] = {}
    n = len(pairs)
    for i, (_, row) in enumerate(pairs.iterrows(), start=1):
        case_id = str(row["case_id"])
        if case_id in done:
            continue
        ref_path = Path(row["reference"])
        pred_path = Path(row["prediction"])
        print(f"[{i}/{n}] {case_id}", flush=True)
        # Spacing from reference header (or optional CSV columns).
        _, spacing_nifti = _load_mask(ref_path)
        if {"spacing_x", "spacing_y", "spacing_z"}.issubset(row.index) and not pd.isna(
            row.get("spacing_x")
        ):
            spacing = (
                float(row["spacing_x"]),
                float(row["spacing_y"]),
                float(row["spacing_z"]),
            )
        else:
            spacing = spacing_nifti

        ref_sum, ref = _mask_summary_cached(ref_path, spacing, cache)
        pred_sum, pred = _mask_summary_cached(pred_path, spacing, cache)
        if ref.shape != pred.shape:
            raise SystemExit(
                f"{case_id}: shape mismatch {ref.shape} vs {pred.shape}"
            )
        bio = {
            "ref_count": ref_sum["count"],
            "pred_count": pred_sum["count"],
            "ref_volume_ml": ref_sum["volume_ml"],
            "pred_volume_ml": pred_sum["volume_ml"],
            "ref_punctate_count": ref_sum["punctate_count"],
            "pred_punctate_count": pred_sum["punctate_count"],
            "ref_punctate_volume_ml": ref_sum["punctate_volume_ml"],
            "pred_punctate_volume_ml": pred_sum["punctate_volume_ml"],
            "ref_empty": ref_sum["empty"],
            "pred_empty": pred_sum["empty"],
            "case_id": case_id,
            "cohort": row.get("cohort", "all"),
            "dice": dice_coefficient(ref, pred),
            "reference": str(ref_path),
            "prediction": str(pred_path),
        }
        rows.append(bio)
        done[case_id] = bio
        if checkpoint_csv is not None:
            pd.DataFrame(rows).to_csv(checkpoint_csv, index=False)
    return pd.DataFrame(rows)


def agreement_tables(per_case: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        ("count", "ref_count", "pred_count"),
        ("volume_ml", "ref_volume_ml", "pred_volume_ml"),
        ("punctate_count", "ref_punctate_count", "pred_punctate_count"),
        ("punctate_volume_ml", "ref_punctate_volume_ml", "pred_punctate_volume_ml"),
    ]
    out_rows = []
    cohorts = ["all", *sorted({c for c in per_case["cohort"].unique() if c != "all"})]
    for cohort in cohorts:
        subset = per_case if cohort == "all" else per_case[per_case["cohort"] == cohort]
        for name, ref_col, pred_col in metrics:
            summary = summarize_agreement(
                subset[ref_col].to_numpy(dtype=float),
                subset[pred_col].to_numpy(dtype=float),
            )
            d = summary.as_dict()
            d["cohort"] = cohort
            d["quantity"] = name
            out_rows.append(d)
    return pd.DataFrame(out_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs_csv", type=Path, help="CSV of case_id,reference,prediction")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/E6-biomarkers/out"),
        help="output directory",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(args.pairs_csv)
    required = {"case_id", "reference", "prediction"}
    missing = required - set(pairs.columns)
    if missing:
        raise SystemExit(f"pairs CSV missing columns: {sorted(missing)}")

    checkpoint = args.out / "per_case_biomarkers.csv"
    per_case = score_pairs(pairs, checkpoint_csv=checkpoint)
    per_case.to_csv(checkpoint, index=False)

    agreement = agreement_tables(per_case)
    agreement.to_csv(args.out / "agreement_summary.csv", index=False)

    # Primary Bland–Altman on all cases.
    _bland_altman_figure(
        per_case["ref_count"].to_numpy(float),
        per_case["pred_count"].to_numpy(float),
        "Lesion count agreement",
        "Prediction − reference (count)",
        args.out / "bland_altman_count.png",
    )
    _bland_altman_figure(
        per_case["ref_volume_ml"].to_numpy(float),
        per_case["pred_volume_ml"].to_numpy(float),
        "Lesion volume agreement",
        "Prediction − reference (mL)",
        args.out / "bland_altman_volume.png",
    )

    meta = {
        "n_cases": int(len(per_case)),
        "n_empty_reference": int(per_case["ref_empty"].sum()),
        "pairs_csv": str(args.pairs_csv),
        "mean_dice": float(per_case["dice"].mean()),
    }
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {args.out / 'per_case_biomarkers.csv'}")
    print(f"Wrote {args.out / 'agreement_summary.csv'}")
    print(agreement.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
