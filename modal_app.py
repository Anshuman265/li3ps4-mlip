"""Modal entry points.

    modal run modal_app.py::download_data
    modal run --detach modal_app.py::train --config configs/schnet.yaml

Volume layout (`lips-mlip`, mounted at /vol):
    /vol/lips-25-repo/data/lips-25/{train,val,test}.extxyz   sparse checkout of LiPS-25
    /vol/lips-25-repo/benchmarking/                          benchmark tasks 1-4
    /vol/cache/                                              graph caches (<split>_rc<cutoff>.pt)
    /vol/runs/<run_name>/                                    config.yaml, metrics.jsonl, last.pt, best.pt
"""
from __future__ import annotations

import modal

APP_NAME = "li3ps4-mlip"
VOL_PATH = "/vol"
REPO_DIR = f"{VOL_PATH}/lips-25-repo"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("lips-mlip", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.15.0",
        "e3nn==0.6.0",
        "ase==3.30.0",
        "numpy",
        "scipy",
        "pyyaml",
    )
    .add_local_file("data/download_lips25.py", "/root/download_lips25.py")
    .add_local_dir("src/mlip", "/root/mlip")
)


@app.function(image=image, volumes={VOL_PATH: volume}, timeout=3600)
def download_data():
    """Sparse-checkout LiPS-25 data/ + benchmarking/ straight into the Volume."""
    from download_lips25 import download

    volume.reload()
    commit = download(REPO_DIR)
    volume.commit()
    return commit


# Hard caps: default 1 h on A100-40GB; the config may set modal.gpu / modal.timeout_hours (max 3 h).
@app.function(image=image, volumes={VOL_PATH: volume}, gpu="A100-40GB", timeout=3600)
def train_remote(cfg: dict):
    import torch
    from download_lips25 import download

    from mlip.train import train as run_train

    volume.reload()
    download(REPO_DIR)  # no-op if already present
    volume.commit()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in the container; refusing to train on CPU")
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}", flush=True)
    return run_train(cfg, on_checkpoint=volume.commit)


@app.local_entrypoint()
def train(config: str):
    """Reads the YAML locally and launches training on the GPU named in its `modal.gpu` field."""
    import yaml

    with open(config) as f:
        cfg = yaml.safe_load(f)
    mcfg = cfg.get("modal", {})
    gpu = mcfg.get("gpu", "A100-40GB")
    timeout_h = float(mcfg.get("timeout_hours", 1.0))
    if timeout_h > 3.0:
        raise ValueError("timeout_hours above the 3 h budget cap")
    print(f"launching {cfg['run_name']} on {gpu}, hard timeout {timeout_h} h")
    result = train_remote.with_options(gpu=gpu, timeout=int(timeout_h * 3600)).remote(cfg)
    print(result)


@app.function(image=image, volumes={VOL_PATH: volume}, gpu="T4", timeout=1800)
def evaluate_remote(run_name: str, split: str = "test"):
    """Evaluate /vol/runs/<run_name>/best.pt; writes /vol/results/<run_name>/eval_<split>.{json,md} + pred npz."""
    from mlip.evaluate import run_evaluation

    volume.reload()
    out_dir = f"{VOL_PATH}/results/{run_name}"
    res = run_evaluation(
        checkpoint=f"{VOL_PATH}/runs/{run_name}/best.pt",
        data_dir=f"{REPO_DIR}/data/lips-25",
        out_dir=out_dir,
        split=split,
        cache_dir=f"{VOL_PATH}/cache",
    )
    with open(f"{out_dir}/eval_{split}.md", "w") as f:
        f.write(res["markdown"])
    volume.commit()
    return res


@app.local_entrypoint()
def evaluate(config: str, split: str = "test"):
    """modal run modal_app.py::evaluate --config configs/<run>.yaml  (T4, 30 min cap)."""
    import json
    import os

    import yaml

    with open(config) as f:
        run_name = yaml.safe_load(f)["run_name"]
    res = evaluate_remote.remote(run_name, split)
    os.makedirs(f"results/{run_name}", exist_ok=True)
    with open(f"results/{run_name}/eval_{split}.md", "w") as f:
        f.write(res["markdown"])
    with open(f"results/{run_name}/eval_{split}.json", "w") as f:
        json.dump({k: v for k, v in res.items() if k != "markdown"}, f, indent=2)
    print(res["markdown"])
