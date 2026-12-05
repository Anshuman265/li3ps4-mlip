"""Model-agnostic test-set evaluation: energy/force errors overall, per label group, Li3PS4 subset.

Works for any model built by `mlip.models.build_model` from a checkpoint's `model_config`.

    python -m mlip.evaluate --checkpoint runs/schnet_smoke/best.pt \
        --data-dir data/lips-25-repo/data/lips-25 --cache-dir data/cache --out-dir results/schnet_smoke
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch

from .dataset import collate, load_split, subsample
from .models import build_model
from .train import DTYPES

GROUP_ORDER = ["overall", "Crystalline", "AIMD", "iter", "RHS", "Supercell", "dimers", "Li3PS4"]


def load_model(checkpoint: str, device="cpu", dtype=torch.float32):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model(ck["model_config"])
    model.load_state_dict(ck["model"])
    model.to(device=device, dtype=dtype).eval()
    return model, ck


def predict(model, records, device, dtype, batch_size=16):
    """Per-frame predictions: list of dicts with energy (eV) and forces (eV/A) as numpy."""
    out = []
    for k in range(0, len(records), batch_size):
        recs = records[k : k + batch_size]
        batch = collate(recs).to(device, dtype)
        res = model(batch, compute_forces=True)
        e = res["energy"].detach().double().cpu().numpy()
        f = res["forces"].detach().double().cpu().numpy()
        splits = np.cumsum([r["natoms"] for r in recs])[:-1]
        for r, ei, fi in zip(recs, e, np.split(f, splits)):
            out.append({"energy": float(ei), "forces": fi})
    return out


def _metrics(e_err_per_atom, f_err):
    e = np.asarray(e_err_per_atom)
    f = np.concatenate(f_err).ravel() if f_err else np.zeros(0)
    return {
        "n_frames": int(e.size),
        "n_atoms": int(f.size // 3),
        "e_mae_meV_atom": 1e3 * float(np.abs(e).mean()),
        "e_rmse_meV_atom": 1e3 * float(np.sqrt((e**2).mean())),
        "f_mae_meV_A": 1e3 * float(np.abs(f).mean()),
        "f_rmse_meV_A": 1e3 * float(np.sqrt((f**2).mean())),
    }


def compute_metrics(records, preds) -> dict:
    """Energy errors per atom (meV/atom) and force-component errors (meV/A) by subset."""
    e_err, f_err = defaultdict(list), defaultdict(list)
    for r, p in zip(records, preds):
        de = (p["energy"] - r["energy"]) / r["natoms"]
        df = p["forces"] - r["forces"].numpy()
        keys = ["overall", r["group"]] + (["Li3PS4"] if r["li3ps4"] else [])
        for key in keys:
            e_err[key].append(de)
            f_err[key].append(df)
    order = [g for g in GROUP_ORDER if g in e_err] + sorted(set(e_err) - set(GROUP_ORDER))
    return {g: _metrics(e_err[g], f_err[g]) for g in order}


def markdown_table(metrics: dict, title: str = "") -> str:
    lines = [f"### {title}", ""] if title else []
    lines += [
        "| subset | frames | E MAE (meV/atom) | E RMSE (meV/atom) | F MAE (meV/Å) | F RMSE (meV/Å) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for g, m in metrics.items():
        lines.append(
            f"| {g} | {m['n_frames']} | {m['e_mae_meV_atom']:.2f} | {m['e_rmse_meV_atom']:.2f} "
            f"| {m['f_mae_meV_A']:.1f} | {m['f_rmse_meV_A']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def run_evaluation(
    checkpoint: str,
    data_dir: str,
    out_dir: str,
    split: str = "test",
    cache_dir: str | None = None,
    dtype: str | None = None,
    device: str | None = None,
    batch_size: int = 16,
    max_frames: int | None = None,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck_meta = torch.load(checkpoint, map_location="cpu", weights_only=False)
    dtype = dtype or ck_meta.get("config", {}).get("train", {}).get("dtype", "float32")
    model, ck = load_model(checkpoint, device, DTYPES[dtype])
    cutoff = float(ck["model_config"]["cutoff"])
    records = subsample(load_split(data_dir, split, cutoff, cache_dir), max_frames)
    preds = predict(model, records, device, DTYPES[dtype], batch_size)
    metrics = compute_metrics(records, preds)
    run_name = ck.get("config", {}).get("run_name", os.path.basename(os.path.dirname(checkpoint)))
    result = {
        "run_name": run_name,
        "model": ck["model_config"]["name"],
        "checkpoint": checkpoint,
        "checkpoint_epoch": ck.get("epoch"),
        "split": split,
        "dtype": dtype,
        "metrics": metrics,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"eval_{split}.json"), "w") as f:
        json.dump(result, f, indent=2)
    np.savez_compressed(
        os.path.join(out_dir, f"pred_{split}.npz"),
        energy_pred=np.array([p["energy"] for p in preds]),
        energy_ref=np.array([r["energy"] for r in records]),
        natoms=np.array([r["natoms"] for r in records]),
        forces_pred=np.concatenate([p["forces"] for p in preds]),
        forces_ref=np.concatenate([r["forces"].numpy() for r in records]),
        group=np.array([r["group"] for r in records]),
        label=np.array([r["label"] for r in records]),
        li3ps4=np.array([r["li3ps4"] for r in records]),
    )
    result["markdown"] = markdown_table(
        metrics, f"{run_name} ({result['model']}, epoch {result['checkpoint_epoch']}) — {split} split"
    )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--dtype", default=None)
    p.add_argument("--max-frames", type=int, default=None)
    a = p.parse_args()
    res = run_evaluation(a.checkpoint, a.data_dir, a.out_dir, a.split, a.cache_dir, a.dtype, max_frames=a.max_frames)
    with open(os.path.join(a.out_dir, f"eval_{a.split}.md"), "w") as f:
        f.write(res["markdown"])
    print(res["markdown"])


if __name__ == "__main__":
    main()
