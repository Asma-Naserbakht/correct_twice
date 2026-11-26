#!/usr/bin/env python3
"""Refresh data/ from a finished campaign and build the archive of per-run files.

    python analysis/package_results.py [--root results/qem_campaign]

Copies the aggregated CSV into data/, and writes a tar.gz of the per-run JSON
files with machine-specific absolute paths replaced by paths relative to the
repository, so that the archive can be published.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Where inputs and outputs live. The repository holds code only: aggregated
# data, per-run results and the manuscript are kept outside it and located
# through these variables (defaults: ignored folders next to the code).
DATA = Path(os.environ.get("QEM_DATA_DIR", REPO / "data"))
RESULTS = Path(os.environ.get("QEM_RESULTS_DIR", REPO / "results"))
PAPER = Path(os.environ.get("QEM_PAPER_DIR", REPO / "paper"))


def scrub(obj, root: str):
    """Replace the absolute repository path wherever it occurs in strings."""
    if isinstance(obj, dict):
        return {k: scrub(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v, root) for v in obj]
    if isinstance(obj, str) and root in obj:
        return obj.replace(root, ".")
    return obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(RESULTS / "qem_campaign"))
    ap.add_argument("--archive", default=str(RESULTS / "qem_campaign_runs.tar.gz"))
    args = ap.parse_args()
    root = Path(args.root)
    files = sorted((root / "results").glob("*.json"))
    if not files:
        raise SystemExit(f"no result files under {root}/results")

    shutil.copyfile(root / "qem_rows.csv", DATA / "qem_rows.csv")
    with tarfile.open(args.archive, "w:gz") as tar:
        for f in files:
            payload = scrub(json.loads(f.read_text()), str(REPO))
            data = json.dumps(payload, indent=1).encode()
            assert str(REPO).encode() not in data
            info = tarfile.TarInfo(f"runs/{f.name}")
            info.size = len(data)
            info.mtime = int(f.stat().st_mtime)
            tar.addfile(info, io.BytesIO(data))
    print(f"copied qem_rows.csv -> data/; archived {len(files)} runs -> {args.archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
