#!/usr/bin/env python3
"""Score expert-vs-consensus pairs in small batches (resume-safe)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=7)
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()

    pairs = pd.read_csv(args.pairs)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "per_case_biomarkers.csv"
    done = set()
    if checkpoint.exists():
        done = set(pd.read_csv(checkpoint)["case_id"].astype(str))
        print(f"already done: {len(done)}/{len(pairs)}")

    pending = pairs[~pairs["case_id"].astype(str).isin(done)].reset_index(drop=True)
    if pending.empty:
        print("nothing pending; finalizing")
        return subprocess.call(
            [args.python, "-u", "scripts/score_biomarkers.py", str(args.pairs), "--out", str(args.out)]
        )

    batch_dir = args.out / "_batches"
    batch_dir.mkdir(exist_ok=True)
    for start in range(0, len(pending), args.batch_size):
        batch = pending.iloc[start : start + args.batch_size]
        batch_csv = batch_dir / f"batch_{start:04d}.csv"
        batch.to_csv(batch_csv, index=False)
        print(f"=== batch {start}-{start+len(batch)-1} ({len(batch)} cases) ===", flush=True)
        rc = subprocess.call(
            [
                args.python,
                "-u",
                "scripts/score_biomarkers.py",
                str(batch_csv),
                "--out",
                str(args.out),
            ]
        )
        if rc != 0:
            return rc
        done = set(pd.read_csv(checkpoint)["case_id"].astype(str))
        print(f"progress: {len(done)}/{len(pairs)}", flush=True)

    # One more pass over full pairs CSV rebuilds agreement tables/plots with all rows.
    return subprocess.call(
        [args.python, "-u", "scripts/score_biomarkers.py", str(args.pairs), "--out", str(args.out)]
    )


if __name__ == "__main__":
    raise SystemExit(main())
