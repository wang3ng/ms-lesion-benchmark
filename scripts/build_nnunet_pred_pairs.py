#!/usr/bin/env python3
"""Build E6 pairs CSV from nnU-Net prediction folder vs Consensus labels.

Expects:
  preds_dir/<case_id>.nii.gz
  labels_dir/<case_id>.nii.gz   (or --labels-from-nnunet-raw Dataset503)

Example (after william E1 / MSSEG predict):
  python scripts/build_nnunet_pred_pairs.py \\
    --preds data/predictions/nnunet_msseg \\
    --labels data/nnUNet_raw/Dataset503_MSSEG2016Test/labelsTr \\
    --index data/raw/msseg/msseg_test_index.csv \\
    --out experiments/E6-biomarkers/pairs_nnunet.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preds", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--index", type=Path, default=None, help="optional index for cohort/scanner")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cohort-prefix", default="nnunet")
    args = p.parse_args()

    meta: dict[str, dict[str, str]] = {}
    if args.index and args.index.exists():
        with args.index.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                meta[row["case_id"]] = row

    rows = []
    for pred in sorted(args.preds.glob("*.nii*")):
        case_id = pred.name.replace(".nii.gz", "").replace(".nii", "")
        label = args.labels / f"{case_id}.nii.gz"
        if not label.exists():
            label = args.labels / f"{case_id}.nii"
        if not label.exists():
            print(f"skip {case_id}: no label")
            continue
        m = meta.get(case_id, {})
        scanner = m.get("scanner", "unknown")
        split = m.get("split", "unknown")
        rows.append(
            {
                "case_id": case_id,
                "cohort": f"{args.cohort_prefix}|{scanner}|{split}",
                "reference": str(label.resolve()),
                "prediction": str(pred.resolve()),
            }
        )

    if not rows:
        raise SystemExit(f"no pairs under {args.preds}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["case_id", "cohort", "reference", "prediction"]
        )
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} pairs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
