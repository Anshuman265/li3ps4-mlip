"""Sparse checkout of LiPS-25 (data/ and benchmarking/ only; models/ is ~6 GB and skipped).

Runs inside Modal (writes into the Volume) via `modal run modal_app.py::download_data`,
or locally for small smoke tests:  python data/download_lips25.py data/lips-25-repo

Result: <dest>/data/lips-25/{train,val,test}.extxyz and <dest>/benchmarking/.
Phase 2 can add the MACE models with `git -C <dest> sparse-checkout add /models/mace-models/`.
"""
from __future__ import annotations

import os
import subprocess
import sys

REPO = "https://github.com/nfragapane/lips-25"
SPARSE = ["/data/", "/benchmarking/"]
SPLITS = ("train", "val", "test")


def _git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def download(dest: str) -> str:
    """Clone into `dest` if needed; return the commit hash."""
    data_dir = os.path.join(dest, "data", "lips-25")
    if not all(os.path.exists(os.path.join(data_dir, f"{s}.extxyz")) for s in SPLITS):
        if not os.path.isdir(os.path.join(dest, ".git")):
            _git("clone", "--filter=blob:none", "--no-checkout", "--depth", "1", REPO, dest)
        _git("sparse-checkout", "set", "--no-cone", *SPARSE, cwd=dest)
        _git("checkout", cwd=dest)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=dest, check=True, capture_output=True, text=True).stdout.strip()
    for s in SPLITS:
        path = os.path.join(data_dir, f"{s}.extxyz")
        n = sum(1 for line in open(path) if line.startswith("Lattice="))
        print(f"{s}: {n} frames ({path})")
    print(f"lips-25 commit {commit}")
    return commit


def add_paths(dest: str, *paths: str) -> None:
    """Add single repo files (e.g. one MACE model) to the sparse checkout; blobs fetched on demand."""
    missing = [p for p in paths if not os.path.exists(os.path.join(dest, p.lstrip("/")))]
    if missing:
        _git("sparse-checkout", "add", *["/" + p.lstrip("/") for p in missing], cwd=dest)
    for p in paths:
        print(f"{p}: {os.path.getsize(os.path.join(dest, p.lstrip('/')))} bytes")


if __name__ == "__main__":
    download(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "lips-25-repo"))
