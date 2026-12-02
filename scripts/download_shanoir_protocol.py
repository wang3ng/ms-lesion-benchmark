#!/usr/bin/env python3
"""Download MSSEG protocol zips from Shanoir using a bearer token file.

Usage:
  python scripts/download_shanoir_protocol.py --token-file PATH --out data/raw/msseg \\
      --name MSSEG-Training.zip
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import urllib.request


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--token-file", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", default="MSSEG-Training.zip")
    p.add_argument("--study-id", default="209")
    args = p.parse_args()

    token = args.token_file.read_text(encoding="utf-8").strip()
    if token.lower().startswith("bearer "):
        auth = token
    else:
        auth = f"Bearer {token}"

    url = (
        f"https://shanoir.irisa.fr/shanoir-ng/studies/studies/"
        f"protocol-file-download/{args.study_id}/{args.name}/"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / args.name
    partial = dest.with_suffix(dest.suffix + ".partial")

    req = urllib.request.Request(url, headers={"Authorization": auth})
    with urllib.request.urlopen(req, timeout=600) as resp:
        total = resp.headers.get("Content-Length")
        total_n = int(total) if total else None
        done = 0
        with partial.open("wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total_n:
                    pct = 100.0 * done / total_n
                    print(f"\r{args.name}: {done/1e6:.1f}/{total_n/1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
                else:
                    print(f"\r{args.name}: {done/1e6:.1f} MB", end="", flush=True)
    print()
    partial.replace(dest)
    print(f"Wrote {dest} ({dest.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
