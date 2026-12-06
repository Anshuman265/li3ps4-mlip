"""Training loop: energy-per-atom + force MSE loss, checkpoints to <out_dir>/<run_name>/.

Usage (local):  python -m mlip.train --config configs/schnet_smoke.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import yaml

from .dataset import GraphDataset, build_records, collate, fit_energy_reference, force_rms, load_split, subsample
from .models import build_model

DTYPES = {"float32": torch.float32, "float64": torch.float64}


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def loss_terms(out, batch):
    n = batch.natoms.to(out["energy"].dtype)
    e_err = (out["energy"] - batch.energy) / n
    f_err = out["forces"] - batch.forces
    return e_err.pow(2).mean(), f_err.pow(2).mean()


@torch.no_grad()
def _accumulate(acc, out, batch):
    n = batch.natoms.to(out["energy"].dtype)
    e_err = ((out["energy"] - batch.energy) / n).detach()
    f_err = (out["forces"] - batch.forces).detach()
    acc["e_abs"] += e_err.abs().sum().item()
    acc["e_sq"] += e_err.pow(2).sum().item()
    acc["n_graphs"] += e_err.numel()
    acc["f_abs"] += f_err.abs().sum().item()
    acc["f_sq"] += f_err.pow(2).sum().item()
    acc["n_comp"] += f_err.numel()


def evaluate(model, loader, device, dtype, w_e, w_f) -> dict:
    model.eval()
    acc = dict(e_abs=0.0, e_sq=0.0, n_graphs=0, f_abs=0.0, f_sq=0.0, n_comp=0)
    for batch in loader:
        batch = batch.to(device, dtype)
        out = model(batch, compute_forces=True, create_graph=False)
        _accumulate(acc, out, batch)
    e_mse, f_mse = acc["e_sq"] / acc["n_graphs"], acc["f_sq"] / acc["n_comp"]
    return {
        "loss": w_e * e_mse + w_f * f_mse,
        "e_mae_meV_atom": 1e3 * acc["e_abs"] / acc["n_graphs"],
        "e_rmse_meV_atom": 1e3 * math.sqrt(e_mse),
        "f_mae_meV_A": 1e3 * acc["f_abs"] / acc["n_comp"],
        "f_rmse_meV_A": 1e3 * math.sqrt(f_mse),
    }


def train(cfg: dict, on_checkpoint=None) -> dict:
    """Run training. `on_checkpoint()` is called after each checkpoint write (e.g. volume.commit)."""
    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["train"]
    torch.manual_seed(cfg.get("seed", 0))
    np.random.seed(cfg.get("seed", 0))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device(tcfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = DTYPES[tcfg.get("dtype", "float32")]
    run_dir = os.path.join(tcfg["out_dir"], cfg["run_name"])
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    cutoff = float(mcfg["cutoff"])
    t0 = time.time()
    train_recs = subsample(load_split(dcfg["data_dir"], "train", cutoff, dcfg.get("cache_dir")), dcfg.get("max_train"))
    val_recs = subsample(load_split(dcfg["data_dir"], "val", cutoff, dcfg.get("cache_dir")), dcfg.get("max_val"))
    print(f"data: {len(train_recs)} train / {len(val_recs)} val frames ({time.time() - t0:.0f}s)", flush=True)

    e_ref = fit_energy_reference(train_recs)
    scale = force_rms(train_recs)
    print(f"energy reference (eV) Li/P/S = {e_ref.tolist()}, force RMS scale = {scale:.4f} eV/A", flush=True)

    # Extra labelled frames (active learning): appended to train, each repeated `extra_repeat` times per epoch.
    extra = []
    for path in dcfg.get("extra_extxyz") or []:
        extra += build_records(path, cutoff)
    if extra:
        rep = int(dcfg.get("extra_repeat", 1))
        print(f"extra: {len(extra)} frames x {rep} from {dcfg['extra_extxyz']}", flush=True)
        train_recs = train_recs + extra * rep

    model = build_model(mcfg)
    model.set_normalization(e_ref, scale)
    if tcfg.get("init_from"):  # fine-tune: weights and normalisation buffers from a checkpoint
        ck0 = torch.load(tcfg["init_from"], map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["model"])
        print(f"initialised from {tcfg['init_from']} (epoch {ck0.get('epoch')})", flush=True)
    model.to(device=device, dtype=dtype)
    print(f"model: {mcfg['name']}, {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)

    g = torch.Generator().manual_seed(cfg.get("seed", 0))
    nw = int(tcfg.get("num_workers", 0))
    train_loader = torch.utils.data.DataLoader(
        GraphDataset(train_recs), batch_size=tcfg["batch_size"], shuffle=True, collate_fn=collate,
        generator=g, num_workers=nw, persistent_workers=nw > 0,
    )
    val_loader = torch.utils.data.DataLoader(
        GraphDataset(val_recs), batch_size=tcfg.get("val_batch_size", tcfg["batch_size"]), shuffle=False,
        collate_fn=collate, num_workers=nw, persistent_workers=nw > 0,
    )

    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 0.0)))
    sch_cfg = tcfg.get("scheduler", {})
    min_lr = float(sch_cfg.get("min_lr", 1e-6))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=float(sch_cfg.get("factor", 0.5)), patience=int(sch_cfg.get("patience", 10)), min_lr=min_lr
    )
    w_e, w_f = float(tcfg["energy_weight"]), float(tcfg["forces_weight"])
    clip = tcfg.get("grad_clip")

    start_epoch, best, best_epoch = 0, float("inf"), -1
    last_path, best_path = os.path.join(run_dir, "last.pt"), os.path.join(run_dir, "best.pt")
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_epoch, best = ck["epoch"] + 1, ck["best_val_loss"]
        best_epoch = ck.get("best_epoch", -1)
        if best_epoch < 0 and os.path.exists(best_path):
            best_epoch = torch.load(best_path, map_location="cpu", weights_only=False)["epoch"]
        g.set_state(ck["rng"].cpu())
        print(f"resumed from epoch {ck['epoch']} (best val loss {best:.4g})", flush=True)

    def save(path, epoch, val):
        ck = {
            "model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "epoch": epoch, "best_val_loss": best, "best_epoch": best_epoch, "val": val, "rng": g.get_state(),
            "model_config": mcfg, "config": cfg,
        }
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)

    log_path = os.path.join(run_dir, "metrics.jsonl")
    log_every = int(tcfg.get("log_every", 100))
    time_limit = float(tcfg.get("time_limit_hours", 0) or 0) * 3600
    # Optional early stop: lr at its floor and no val improvement for `early_stop_patience` epochs.
    es_patience = tcfg.get("early_stop_patience")
    val, epoch = {}, start_epoch - 1
    for epoch in range(start_epoch, int(tcfg["max_epochs"])):
        model.train()
        te = time.time()
        tr = dict(e_abs=0.0, e_sq=0.0, n_graphs=0, f_abs=0.0, f_sq=0.0, n_comp=0)
        for step, batch in enumerate(train_loader):
            batch = batch.to(device, dtype)
            out = model(batch, compute_forces=True, create_graph=True)
            e_mse, f_mse = loss_terms(out, batch)
            loss = w_e * e_mse + w_f * f_mse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            opt.step()
            _accumulate(tr, out, batch)
            if log_every and step % log_every == 0:
                print(f"  ep {epoch} step {step}/{len(train_loader)} loss {loss.item():.4g}", flush=True)

        val = evaluate(model, val_loader, device, dtype, w_e, w_f)
        sched.step(val["loss"])
        lr = opt.param_groups[0]["lr"]
        rec = {
            "epoch": epoch, "lr": lr, "time_s": time.time() - te,
            "train_e_mae_meV_atom": 1e3 * tr["e_abs"] / tr["n_graphs"],
            "train_f_mae_meV_A": 1e3 * tr["f_abs"] / tr["n_comp"],
            **{f"val_{k}": v for k, v in val.items()},
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"epoch {epoch} lr {lr:.2e} | train E {rec['train_e_mae_meV_atom']:.2f} meV/at F {rec['train_f_mae_meV_A']:.1f} meV/A"
            f" | val E {val['e_mae_meV_atom']:.2f} meV/at F {val['f_mae_meV_A']:.1f} meV/A | {rec['time_s']:.0f}s",
            flush=True,
        )
        if val["loss"] < best:
            best, best_epoch = val["loss"], epoch
            save(best_path, epoch, val)
        save(last_path, epoch, val)
        if on_checkpoint:
            on_checkpoint()
        if es_patience is not None:
            if lr <= min_lr * 1.0001 and epoch - best_epoch >= int(es_patience):
                print(f"stopping: lr at floor and no val improvement for {epoch - best_epoch} epochs", flush=True)
                break
        elif lr <= min_lr * 1.0001 and sched.num_bad_epochs >= sched.patience:
            print("stopping: learning rate reached minimum and val loss plateaued", flush=True)
            break
        if time_limit and time.time() - t0 > time_limit:
            print("stopping: time limit reached; rerun the same command to resume from last.pt", flush=True)
            break
    if tcfg.get("keep") == "last" and os.path.exists(last_path):
        # fixed-length fine-tunes: the model used downstream is the final one, not the best on LiPS-25 val
        import shutil

        shutil.copyfile(last_path, best_path)
    return {"run_dir": run_dir, "best_val_loss": best, "best_epoch": best_epoch, "last_epoch": epoch, "last_val": val}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    print(json.dumps(train(load_config(args.config)), indent=2, default=str))


if __name__ == "__main__":
    main()
