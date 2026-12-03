#!/usr/bin/env python3
"""Convert MSSEG-2016 preprocessed cases to nnU-Net raw format.

Channel order (DEVELOPMENT_PLAN / experiment.yaml):
  0 FLAIR, 1 T1, 2 T2, 3 PD, 4 T1-Gd (GADO)

Labels: Consensus.nii.gz (LOP STAPLE), binarized to {0,1}.

Examples:
  python scripts/convert_msseg_nnunet.py \\
    --src data/raw/msseg/extracted/Training \\
    --out data/nnUNet_raw --dataset-id 502 --split train

  python scripts/convert_msseg_nnunet.py \\
    --src data/raw/msseg/extracted/Testing \\
    --out data/nnUNet_raw --dataset-id 503 --name MSSEG2016Test \\
    --split test --index-csv data/raw/msseg/msseg_test_index.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

CENTER_META = {
    "Center_01": {
        "scanner": "siemens_verio_3t",
        "site": "Rennes",
        "code": "01",
    },
    "Center_07": {
        "scanner": "siemens_aera_1p5t",
        "site": "Lyon",
        "code": "07",
    },
    "Center_08": {
        "scanner": "philips_ingenia_3t",
        "site": "Lyon",
        "code": "08",
    },
    "Center_03": {
        "scanner": "ge_discovery_3t",
        "site": "Bordeaux",
        "code": "03",
    },
}

CHANNEL_FILES = [
    ("FLAIR_preprocessed.nii.gz", "FLAIR"),
    ("T1_preprocessed.nii.gz", "T1"),
    ("T2_preprocessed.nii.gz", "T2"),
    ("DP_preprocessed.nii.gz", "PD"),
    ("GADO_preprocessed.nii.gz", "T1Gd"),
]


def _load3d(path: Path) -> tuple[np.ndarray, np.ndarray]:
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"{path}: expected 3D, got {data.shape}")
    return data, img.affine


def discover_patients(root: Path) -> list[Path]:
    patients = sorted(root.glob("Center_*/Patient_*"))
    return [p for p in patients if p.is_dir()]


def case_id_for(center: str, patient: str, split: str) -> str:
    meta = CENTER_META[center]
    pid = patient.split("_")[-1]
    # Keep train IDs stable for Dataset502; prefix test to avoid train/test collisions in indexes.
    if split == "train":
        return f"msseg_{meta['code']}_{pid}"
    return f"msseg_ts_{meta['code']}_{pid}"


def convert_case(
    patient_dir: Path,
    images_tr: Path,
    labels_tr: Path,
    *,
    split: str,
) -> dict:
    center = patient_dir.parent.name
    patient = patient_dir.name
    meta = CENTER_META.get(center)
    if meta is None:
        raise SystemExit(f"unknown center folder: {center}")

    case_id = case_id_for(center, patient, split)
    pre = patient_dir / "Preprocessed_Data"
    mask_path = patient_dir / "Masks" / "Consensus.nii.gz"
    if not mask_path.exists():
        raise SystemExit(f"missing consensus: {mask_path}")

    channel_names: dict[str, str] = {}
    ref_shape = None
    ref_affine = None
    for ch_idx, (fname, ch_name) in enumerate(CHANNEL_FILES):
        path = pre / fname
        if not path.exists():
            raise SystemExit(f"{case_id}: missing {path}")
        data, affine = _load3d(path)
        if ref_shape is None:
            ref_shape = data.shape
            ref_affine = affine
        elif data.shape != ref_shape:
            raise SystemExit(
                f"{case_id}: shape mismatch {fname} {data.shape} vs {ref_shape}"
            )
        out = images_tr / f"{case_id}_{ch_idx:04d}.nii.gz"
        nib.save(nib.Nifti1Image(data.astype(np.float32), affine), out)
        channel_names[str(ch_idx)] = ch_name

    seg, seg_affine = _load3d(mask_path)
    if seg.shape != ref_shape:
        raise SystemExit(
            f"{case_id}: consensus shape {seg.shape} != image {ref_shape}"
        )
    if not np.allclose(seg_affine, ref_affine, atol=1e-3):
        print(f"WARN {case_id}: consensus affine differs; writing with image affine")
    seg_bin = (seg > 0).astype(np.uint8)
    nib.save(nib.Nifti1Image(seg_bin, ref_affine), labels_tr / f"{case_id}.nii.gz")

    zooms = nib.load(str(pre / CHANNEL_FILES[0][0])).header.get_zooms()[:3]
    return {
        "case_id": case_id,
        "dataset": "msseg2016",
        "subject_id": f"{center}_{patient}",
        "timepoint": "1",
        "scanner": meta["scanner"],
        "site": meta["site"],
        "spacing_mm": f"{zooms[0]:.4f}x{zooms[1]:.4f}x{zooms[2]:.4f}",
        "split": split,
        "shape": "x".join(str(s) for s in ref_shape),
        "fg_voxels": int(seg_bin.sum()),
        "channel_names": channel_names,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("data/raw/msseg/extracted/Training"),
        help="MSSEG Training or Testing folder (contains Center_*)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/nnUNet_raw"),
        help="nnUNet_raw root",
    )
    parser.add_argument("--dataset-id", type=int, default=502)
    parser.add_argument(
        "--name",
        default="MSSEG2016Train",
        help="dataset name suffix after DatasetXXX_",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="train",
        help="recorded in index CSV; also affects test case_id prefix",
    )
    parser.add_argument(
        "--index-csv",
        type=Path,
        default=Path("data/raw/msseg/msseg_train_index.csv"),
    )
    args = parser.parse_args()

    if not args.src.is_dir():
        raise SystemExit(f"missing source: {args.src}")

    ds_name = f"Dataset{args.dataset_id:03d}_{args.name}"
    ds = args.out / ds_name
    images_tr = ds / "imagesTr"
    labels_tr = ds / "labelsTr"
    if ds.exists():
        shutil.rmtree(ds)
    images_tr.mkdir(parents=True)
    labels_tr.mkdir(parents=True)

    patients = discover_patients(args.src)
    if not patients:
        raise SystemExit(f"no Center_*/Patient_* under {args.src}")

    rows = []
    channel_names = None
    for patient_dir in patients:
        row = convert_case(patient_dir, images_tr, labels_tr, split=args.split)
        channel_names = row.pop("channel_names")
        rows.append(row)
        print(
            f"converted {row['case_id']}: {row['shape']} "
            f"fg={row['fg_voxels']} scanner={row['scanner']}"
        )

    dataset_json = {
        "channel_names": channel_names,
        "labels": {"background": 0, "lesion": 1},
        "numTraining": len(rows),
        "file_ending": ".nii.gz",
        "name": ds_name,
        "description": (
            f"MSSEG-2016 {args.split} (preprocessed, Consensus labels)"
        ),
    }
    (ds / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n")

    args.index_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "dataset",
        "subject_id",
        "timepoint",
        "scanner",
        "site",
        "spacing_mm",
        "split",
        "shape",
        "fg_voxels",
    ]
    with args.index_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Scanner tallies for QC.
    by_scanner: dict[str, int] = {}
    for r in rows:
        by_scanner[r["scanner"]] = by_scanner.get(r["scanner"], 0) + 1
    print(f"wrote {ds} ({len(rows)} cases)")
    print(f"wrote {args.index_csv}")
    print("by scanner:", by_scanner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
