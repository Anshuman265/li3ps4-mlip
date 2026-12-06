"""Fine-tuning sets for MACE-MP-0 (v3), written in mace-torch's extxyz convention (REF_energy, REF_forces).

    ft100   100 Li3PS4 train frames, random with a fixed seed     val: Li3PS4 val frames
    ft480   all Li3PS4 train frames                                val: Li3PS4 val frames

Li3PS4 frames are those of `dataset.is_li3ps4` (the same subset as the test-set tables:
AIMD/iter li3ps4 frames plus crystalline frames of Li3PS4 stoichiometry or the same cell).

    python -m mlip.finetune_data --lips-dir data/lips-25-repo/data/lips-25 --out-dir data/ft
"""
from __future__ import annotations

import json
import os

import numpy as np
from ase.io import read, write

from .dataset import is_li3ps4

N_SMALL = 100
SEED = 2026


def _mace_frames(frames):
    out = []
    for a in frames:
        b = a.copy()
        b.calc = None
        b.info = {"REF_energy": float(a.get_potential_energy()), "label": str(a.info.get("label", ""))}
        b.arrays["REF_forces"] = np.asarray(a.get_forces(), dtype=float)
        out.append(b)
    return out


def build(lips_dir: str, out_dir: str, n_small: int = N_SMALL, seed: int = SEED) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    train = read(os.path.join(lips_dir, "train.extxyz"), index=":")
    val = read(os.path.join(lips_dir, "val.extxyz"), index=":")
    li_tr = [i for i, a in enumerate(train) if is_li3ps4(a.numbers, str(a.info.get("label", "")))]
    li_va = [i for i, a in enumerate(val) if is_li3ps4(a.numbers, str(a.info.get("label", "")))]
    small = sorted(np.random.default_rng(seed).choice(li_tr, size=n_small, replace=False).tolist())
    sets = {
        "ft100_train": [train[i] for i in small],
        "ft480_train": [train[i] for i in li_tr],
        "li3ps4_val": [val[i] for i in li_va],
        "full_train": train,
        "full_val": val,
    }
    info = {"seed": seed, "n": {k: len(v) for k, v in sets.items()}, "ft100_train_indices": small}
    for name, frames in sets.items():
        write(os.path.join(out_dir, f"{name}.extxyz"), _mace_frames(frames), format="extxyz")
    labels = [str(train[i].info.get("label", "")).split("_")[0] for i in li_tr]
    info["li3ps4_train_label_prefixes"] = {k: labels.count(k) for k in sorted(set(labels))}
    with open(os.path.join(out_dir, "sets.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


def summarize_log(log_path: str) -> dict:
    """Best epoch, its validation errors, epochs run and refit E0s from a mace_run_train log."""
    import re

    txt = open(log_path).read()
    ep = [(int(m[0]), float(m[1]), float(m[2]), float(m[3])) for m in re.findall(
        r"Epoch (\d+): head: \S+ loss=([\d.]+), MAE_E_per_atom=\s*([\d.]+) meV, MAE_F=\s*([\d.]+)", txt)]
    init = re.search(r"Initial: head: \S+ loss=([\d.]+), MAE_E_per_atom=\s*([\d.]+) meV, MAE_F=\s*([\d.]+)", txt)
    best = re.findall(r"Loading checkpoint: \S+_epoch-(\d+)\.pt", txt)
    e0 = {int(z): float(v) for z, v in re.findall(r"Element (\d+): foundation E0 = \S+ eV, correction = \S+ eV, new E0 = (\S+) eV", txt)}
    b = int(best[-1]) if best else None
    row = next((r for r in ep if r[0] == b), None)
    return {"epochs_run": len(ep), "best_epoch": b, "val_at_best": row and {"loss": row[1], "e_mae_meV_atom": row[2],
            "f_mae_meV_A": row[3]}, "val_initial": init and {"loss": float(init[1]), "e_mae_meV_atom": float(init[2]),
            "f_mae_meV_A": float(init[3])}, "E0s_refit_eV": e0}


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--lips-dir", default="data/lips-25-repo/data/lips-25")
    ap.add_argument("--out-dir", default="data/ft")
    ap.add_argument("--summarize-log", nargs=2, metavar=("LOG", "OUT_JSON"))
    a = ap.parse_args()
    if a.summarize_log:
        res = summarize_log(a.summarize_log[0])
        with open(a.summarize_log[1], "w") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res, indent=1))
        return
    info = build(a.lips_dir, a.out_dir)
    print(json.dumps({k: v for k, v in info.items() if k != "ft100_train_indices"}, indent=1))


if __name__ == "__main__":
    main()
