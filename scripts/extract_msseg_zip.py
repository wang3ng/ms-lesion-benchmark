#!/usr/bin/env python3
"""Extract an MSSEG protocol zip into data/raw/msseg/extracted."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("zip_path", type=Path)
    p.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw/msseg/extracted"),
    )
    p.add_argument(
        "--marker",
        type=str,
        default=".extracted_ok",
        help="marker filename under --out",
    )
    args = p.parse_args()
    if not args.zip_path.is_file():
        raise SystemExit(f"missing zip: {args.zip_path}")

    marker = args.out / args.marker
    if marker.exists():
        print(f"skip extract ({marker.name} exists)")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        print(f"extracting {args.zip_path} -> {args.out}")
        with zipfile.ZipFile(args.zip_path) as zf:
            members = [
                m
                for m in zf.namelist()
                if not m.startswith("__MACOSX")
                and not m.rstrip("/").endswith(".DS_Store")
            ]
            print(f"members={len(members)}")
            zf.extractall(args.out, members)
        marker.write_text("ok\n", encoding="utf-8")
        print("extract ok")

    testing = args.out / "Testing"
    training = args.out / "Training"
    if testing.is_dir():
        centers = sorted(x.name for x in testing.iterdir() if x.is_dir())
        print("Testing centers:", centers)
    if training.is_dir():
        centers = sorted(x.name for x in training.iterdir() if x.is_dir())
        print("Training centers:", centers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
