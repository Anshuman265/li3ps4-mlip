"""Per-atom Li force error vs Li-S coordination number on test-split AIMD + iter frames.

Coordination number (CN) of a Li atom = number of S atoms within `r_cut` (3.0 A, periodic).
Under-coordinated Li (low CN) is a proxy for Li caught mid-hop between sites.
Force MAE per bin is the mean absolute error over the Cartesian components of the Li atoms in
that bin (the same definition as the test-set force MAE); the per-atom error-vector norm is also given.

    python -m mlip.analysis.coordination   (reads results/<run>/pred_test.npz and the local test.extxyz)
"""
from __future__ import annotations

import json
import os

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list

GROUPS = ("AIMD", "iter")
BINS = [(None, 2, "<=2"), (3, 3, "3"), (4, 4, "4"), (5, 5, "5"), (6, None, ">=6")]


def li_s_coordination(atoms, r_cut: float = 3.0) -> np.ndarray:
    """CN for every atom (meaningful for Li): number of S neighbours within r_cut."""
    i, j = neighbor_list("ij", atoms, r_cut)
    is_s = atoms.numbers[j] == 16
    return np.bincount(i[is_s], minlength=len(atoms))


def bin_label(cn: int) -> str:
    for lo, hi, lab in BINS:
        if (lo is None or cn >= lo) and (hi is None or cn <= hi):
            return lab
    raise ValueError(cn)


def li_errors(test_extxyz: str, pred_npz: str, r_cut: float = 3.0, groups=GROUPS) -> dict:
    frames = read(test_extxyz, index=":")
    p = np.load(pred_npz, allow_pickle=True)
    natoms = p["natoms"]
    assert len(frames) == len(natoms) and all(len(a) == n for a, n in zip(frames, natoms))
    offs = np.concatenate([[0], np.cumsum(natoms)])
    cn_all, err_all = [], []
    for k, a in enumerate(frames):
        if str(p["group"][k]) not in groups:
            continue
        sl = slice(offs[k], offs[k + 1])
        fr, fp = p["forces_ref"][sl], p["forces_pred"][sl]
        assert np.allclose(fr, a.get_forces(), atol=1e-4), f"frame {k}: reference forces differ"
        li = a.numbers == 3
        cn_all.append(li_s_coordination(a, r_cut)[li])
        err_all.append((fp - fr)[li])
    return {"cn": np.concatenate(cn_all), "err": np.concatenate(err_all)}


def table(cn: np.ndarray, err: np.ndarray) -> list[dict]:
    rows = []
    labels = np.array([bin_label(int(c)) for c in cn])
    for _, _, lab in BINS:
        m = labels == lab
        if not m.any():
            rows.append({"bin": lab, "n_Li": 0, "f_mae_meV_A": None, "f_norm_mae_meV_A": None})
            continue
        e = err[m]
        rows.append({"bin": lab, "n_Li": int(m.sum()), "f_mae_meV_A": 1e3 * float(np.abs(e).mean()),
                     "f_norm_mae_meV_A": 1e3 * float(np.linalg.norm(e, axis=1).mean())})
    rows.append({"bin": "all", "n_Li": int(len(cn)), "f_mae_meV_A": 1e3 * float(np.abs(err).mean()),
                 "f_norm_mae_meV_A": 1e3 * float(np.linalg.norm(err, axis=1).mean())})
    return rows


def run(test_extxyz: str, runs: dict, out_json: str, r_cut: float = 3.0) -> dict:
    out = {"r_cut_A": r_cut, "groups": list(GROUPS), "models": {}}
    for name, pred in runs.items():
        d = li_errors(test_extxyz, pred, r_cut)
        out["models"][name] = table(d["cn"], d["err"])
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--test-extxyz", default="data/lips-25-repo/data/lips-25/test.extxyz")
    ap.add_argument("--runs", default="schnet,nequip,mace_ref")
    ap.add_argument("--out", default="results/coordination/li_force_error_vs_cn.json")
    a = ap.parse_args()
    runs = {r: f"results/{r}/pred_test.npz" for r in a.runs.split(",")}
    print(json.dumps(run(a.test_extxyz, runs, a.out), indent=1))


if __name__ == "__main__":
    main()
