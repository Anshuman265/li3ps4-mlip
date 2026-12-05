"""LiPS-25 benchmark tasks 1-2, static versions (no MLIP relaxation), following the repo notebooks.

Task 1: formation energies of 10 DFT-relaxed crystals along xLi2S-(1-x)P2S5, referenced to the
        model's own Li2S and P2S5 energies; RMSE(E_f) vs DFT in meV/atom.
Task 2: energy and force errors along a DFT-labelled melt-quench trajectory of Li7P3S11
        (mq_errors.extxyz): overall force RMSE (meV/A), per-snapshot energy error and force RMSE.

    python -m mlip.analysis.benchmarks --config configs/schnet.yaml --runs-dir runs \
        --bench-dir data/lips-25-repo/benchmarking --out results/schnet/tasks12.json
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import torch
from ase.io import read

from ..calculator import MLIPCalculator

TASK1_LABELS = ["P2S5", "Li2P2S6", "Li4P2S7", "Li7P3S11", "alpha-Li3PS4", "beta-Li3PS4", "gamma-Li3PS4",
                "HT-Li7PS6", "LT-Li7PS6", "Li2S"]
TASK1_X = [0, 0.5, 0.67, 0.7, 0.75, 0.75, 0.75, 0.875, 0.875, 1]


def _per_fu(E, natoms, x):
    return E / (natoms / (7 - 4 * x))  # energy per xLi2S-(1-x)P2S5 formula unit


def formation_energies(energies, natoms):
    li2s = _per_fu(energies[9], natoms[9], TASK1_X[9])
    p2s5 = _per_fu(energies[0], natoms[0], TASK1_X[0])
    return np.array([
        (_per_fu(E, n, x) - x * li2s - (1 - x) * p2s5) / (7 - 4 * x)
        for E, n, x in zip(energies, natoms, TASK1_X)
    ])


def task1(calc, bench_dir: str) -> dict:
    crystals = read(os.path.join(bench_dir, "task_1", "crystals_relaxed.extxyz"), index=":")
    natoms = [len(a) for a in crystals]
    ref = formation_energies([a.info["dft_energy"] for a in crystals], natoms)
    pred_E = []
    for a in crystals:
        a = a.copy()
        a.calc = calc
        pred_E.append(a.get_potential_energy())
    pred = formation_energies(pred_E, natoms)
    return {
        "rmse_Ef_meV_atom": 1e3 * float(np.sqrt(np.mean((pred - ref) ** 2))),
        "labels": TASK1_LABELS, "x": TASK1_X,
        "Ef_dft_eV_atom": ref.tolist(), "Ef_pred_eV_atom": pred.tolist(),
    }


def task2(calc, bench_dir: str) -> dict:
    frames = read(os.path.join(bench_dir, "task_2", "mq_errors.extxyz"), index=":")
    idx = [int(re.search(r"mq_(\d+)", a.info["label"]).group(1)) for a in frames]
    frames = [frames[k] for k in np.argsort(idx)]
    e_err, f_rmse, f_sq, n_comp = [], [], 0.0, 0
    for a in frames:
        ref_e = float(a.info["dft_energy_per_at"])
        ref_f = a.get_array("dft_forces")
        b = a.copy()
        b.calc = calc
        e = b.get_potential_energy() / len(b)
        f = b.get_forces()
        e_err.append(1e3 * abs(e - ref_e))
        f_rmse.append(1e3 * float(np.sqrt(np.mean((f - ref_f) ** 2))))
        f_sq += float(((f - ref_f) ** 2).sum())
        n_comp += f.size
    return {
        "force_rmse_meV_A": 1e3 * float(np.sqrt(f_sq / n_comp)),
        "energy_mae_meV_atom": float(np.mean(e_err)),
        "snapshot_index": sorted(idx),
        "snapshot_time_ps": [5.0 * k for k in range(len(frames))],
        "energy_abs_err_meV_atom": e_err,
        "force_rmse_per_snapshot_meV_A": f_rmse,
    }


def run_tasks(model, cutoff, bench_dir, device=None, dtype=torch.float32) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    calc = MLIPCalculator(model, cutoff, device=device, dtype=dtype, skin=0.0)
    return {"task1": task1(calc, bench_dir), "task2": task2(calc, bench_dir)}


def markdown(name: str, res: dict) -> str:
    t1, t2 = res["task1"], res["task2"]
    return (
        f"| {name} | {t1['rmse_Ef_meV_atom']:.2f} | {t2['energy_mae_meV_atom']:.2f} | {t2['force_rmse_meV_A']:.1f} |\n"
    )


MD_HEADER = (
    "| model | Task 1 RMSE(E_f) (meV/atom) | Task 2 E MAE (meV/atom) | Task 2 F RMSE (meV/Å) |\n"
    "|---|---:|---:|---:|\n"
)


def main():
    import yaml

    from ..evaluate import resolve_model
    from ..train import DTYPES

    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--bench-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    dtype = DTYPES[cfg.get("train", {}).get("dtype", "float32")]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = resolve_model(cfg, a.runs_dir, device, dtype)
    res = {"meta": meta, **run_tasks(model, meta["cutoff"], a.bench_dir, device, dtype)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(MD_HEADER + markdown(meta["run_name"], res))


if __name__ == "__main__":
    main()
