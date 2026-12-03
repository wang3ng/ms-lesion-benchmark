#!/usr/bin/env python3
"""Build E6 pairs CSV: each expert mask vs Consensus (Aim 3 human reference).

Example:
  python scripts/build_msseg_expert_pairs.py \\
    --root data/raw/msseg/extracted \\
    --splits Training Testing \\
    --out experiments/E6-biomarkers/pairs_experts.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

CENTER_SCANNER = {
    "Center_01": "siemens_verio_3t",
    "Center_03": "ge_discovery_3t",
    "Center_07": "siemens_aera_1p5t",
    "Center_08": "philips_ingenia_3t",
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/raw/msseg/extracted"))
    p.add_argument("--splits", nargs="+", default=["Training", "Testing"])
    p.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/E6-biomarkers/pairs_experts.csv"),
    )
    p.add_argument(
        "--experts",
        nargs="+",
        type=int,
        default=list(range(1, 8)),
        help="expert indices 1..7",
    )
    p.add_argument(
        "--cohort-mode",
        choices=["expert", "scanner", "split", "expert_scanner"],
        default="expert",
        help="value written to the cohort column for stratified agreement",
    )
    args = p.parse_args()

    rows: list[dict[str, str]] = []
    for split in args.splits:
        split_dir = args.root / split
        if not split_dir.is_dir():
            raise SystemExit(f"missing {split_dir}")
        for patient_dir in sorted(split_dir.glob("Center_*/Patient_*")):
            if not patient_dir.is_dir():
                continue
            center = patient_dir.parent.name
            patient = patient_dir.name
            cons = patient_dir / "Masks" / "Consensus.nii.gz"
            if not cons.exists():
                raise SystemExit(f"missing consensus: {cons}")
            scanner = CENTER_SCANNER.get(center, "unknown")
            for e in args.experts:
                pred = patient_dir / "Masks" / f"ManualSegmentation_{e}.nii.gz"
                if not pred.exists():
                    raise SystemExit(f"missing expert mask: {pred}")
                case_id = f"{split.lower()}_{center}_{patient}_expert{e}"
                if args.cohort_mode == "expert":
                    cohort = f"expert_{e}"
                elif args.cohort_mode == "scanner":
                    cohort = scanner
                elif args.cohort_mode == "split":
                    cohort = split.lower()
                else:
                    cohort = f"expert_{e}|{scanner}"
                rows.append(
                    {
                        "case_id": case_id,
                        "cohort": cohort,
                        "reference": str(cons.resolve()),
                        "prediction": str(pred.resolve()),
                    }
                )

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
