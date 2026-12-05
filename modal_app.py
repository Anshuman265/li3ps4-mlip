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


@app.function(image=image, volumes={VOL_PATH: volume}, gpu="A10G", timeout=24 * 3600)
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
    gpu = cfg.get("modal", {}).get("gpu", "A10G")
    print(f"launching {cfg['run_name']} on {gpu}")
    result = train_remote.with_options(gpu=gpu).remote(cfg)
    print(result)
