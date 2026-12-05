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

# graph-pes pins e3nn==0.4.4, so the published MACE reference gets its own image.
mace_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.15.0", "graph-pes==1.0.2", "ase==3.30.0", "numpy", "scipy", "pyyaml")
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


def _prepare_model_files(cfg: dict):
    """Fetch a published model file into the Volume's sparse checkout if the config points at one."""
    path = cfg["model"].get("path")
    if path and path.startswith(REPO_DIR + "/"):
        from download_lips25 import add_paths

        add_paths(REPO_DIR, path[len(REPO_DIR) + 1 :])
        volume.commit()


def _evaluate(cfg: dict, split: str):
    from mlip.evaluate import run_evaluation

    volume.reload()
    _prepare_model_files(cfg)
    out_dir = f"{VOL_PATH}/results/{cfg['run_name']}"
    res = run_evaluation(
        cfg, data_dir=f"{REPO_DIR}/data/lips-25", out_dir=out_dir, split=split,
        cache_dir=f"{VOL_PATH}/cache", runs_dir=f"{VOL_PATH}/runs",
    )
    with open(f"{out_dir}/eval_{split}.md", "w") as f:
        f.write(res["markdown"])
    volume.commit()
    return res


@app.function(image=image, volumes={VOL_PATH: volume}, gpu="T4", timeout=1800)
def evaluate_remote(cfg: dict, split: str = "test"):
    """Our models: /vol/runs/<run_name>/best.pt -> /vol/results/<run_name>/eval_<split>.{json,md} + npz."""
    return _evaluate(cfg, split)


@app.function(image=mace_image, volumes={VOL_PATH: volume}, gpu="T4", timeout=1800)
def evaluate_remote_mace(cfg: dict, split: str = "test"):
    """Published graph-pes MACE models (e3nn==0.4.4 image)."""
    return _evaluate(cfg, split)


def _pick(cfg, fn, fn_mace):
    return fn_mace if cfg.get("modal", {}).get("image") == "mace" else fn


@app.local_entrypoint()
def evaluate(config: str, split: str = "test"):
    """modal run modal_app.py::evaluate --config configs/<run>.yaml  (T4, 30 min cap)."""
    import json
    import os

    import yaml

    with open(config) as f:
        cfg = yaml.safe_load(f)
    run_name = cfg["run_name"]
    res = _pick(cfg, evaluate_remote, evaluate_remote_mace).remote(cfg, split)
    os.makedirs(f"results/{run_name}", exist_ok=True)
    with open(f"results/{run_name}/eval_{split}.md", "w") as f:
        f.write(res["markdown"])
    with open(f"results/{run_name}/eval_{split}.json", "w") as f:
        json.dump({k: v for k, v in res.items() if k != "markdown"}, f, indent=2)
    print(res["markdown"])


# ----------------------------------------------------------------------------- MD (T4)
TRAIN_XYZ = f"{REPO_DIR}/data/lips-25/train.extxyz"
MD_ROOT = f"{VOL_PATH}/md"
MD_TIMEOUT_S = 3 * 3600  # hard cap per (model, temperature) run


def _md(cfg: dict, temperature: float, equil_ps: float, prod_ps: float, nve_ps):
    import torch

    from mlip.md import md_for_config

    volume.reload()
    _prepare_model_files(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; refusing to run MD on CPU")
    s = md_for_config(cfg, temperature, TRAIN_XYZ, MD_ROOT, f"{VOL_PATH}/runs", equil_ps, prod_ps,
                      None if nve_ps is None or nve_ps < 0 else nve_ps)
    volume.commit()
    return s


@app.function(image=image, volumes={VOL_PATH: volume}, gpu="T4", timeout=MD_TIMEOUT_S)
def md_remote(cfg: dict, temperature: float, equil_ps: float, prod_ps: float, nve_ps: float):
    return _md(cfg, temperature, equil_ps, prod_ps, nve_ps)


@app.function(image=mace_image, volumes={VOL_PATH: volume}, gpu="T4", timeout=MD_TIMEOUT_S)
def md_remote_mace(cfg: dict, temperature: float, equil_ps: float, prod_ps: float, nve_ps: float):
    return _md(cfg, temperature, equil_ps, prod_ps, nve_ps)


@app.function(image=image, volumes={VOL_PATH: volume}, cpu=2.0, timeout=1800)
def analyse_md_remote(run_name: str):
    from mlip.analysis.report import analyse_md_dir

    volume.reload()
    out = analyse_md_dir(f"{MD_ROOT}/{run_name}")
    volume.commit()
    return out


@app.local_entrypoint()
def md(config: str, temps: str = "600,700,800", equil_ps: float = 5.0, prod_ps: float = 50.0,
       nve_ps: float = -1.0, analyse: bool = True):
    """All temperatures in parallel on T4s. nve_ps < 0: 10 ps NVE at 700 K only.

    modal run --detach modal_app.py::md --config configs/schnet.yaml
    """
    import json

    import yaml

    with open(config) as f:
        cfg = yaml.safe_load(f)
    fn = _pick(cfg, md_remote, md_remote_mace)
    args = [(cfg, float(T), equil_ps, prod_ps, nve_ps) for T in temps.split(",")]
    for s in fn.starmap(args):
        brief = {k: s.get(k) for k in ("temperature_K", "status")}
        for stage in ("equil", "nve", "prod"):
            if stage in s:
                brief[stage] = {k: s[stage].get(k) for k in
                                ("status", "reason", "simulated_ps", "steps_per_s", "wall_s", "drift_meV_atom_per_ps")
                                if s[stage].get(k) is not None}
        print(json.dumps(brief, indent=1))
    if analyse:
        a = analyse_md_remote.remote(cfg["run_name"])
        print(json.dumps({"arrhenius": a["arrhenius"]}, indent=1))


@app.function(image=image, volumes={VOL_PATH: volume}, gpu="T4", timeout=1800)
def tasks_remote(cfg: dict):
    return _tasks(cfg)


@app.function(image=mace_image, volumes={VOL_PATH: volume}, gpu="T4", timeout=1800)
def tasks_remote_mace(cfg: dict):
    return _tasks(cfg)


def _tasks(cfg: dict):
    import json

    import torch

    from mlip.analysis.benchmarks import run_tasks
    from mlip.evaluate import resolve_model
    from mlip.train import DTYPES

    volume.reload()
    _prepare_model_files(cfg)
    dtype = DTYPES[cfg.get("train", {}).get("dtype", "float32")]
    model, meta = resolve_model(cfg, f"{VOL_PATH}/runs", "cuda", dtype)
    res = {"meta": meta, **run_tasks(model, meta["cutoff"], f"{REPO_DIR}/benchmarking", "cuda", dtype)}
    out = f"{VOL_PATH}/results/{cfg['run_name']}/tasks12.json"
    import os

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    volume.commit()
    return res


@app.local_entrypoint()
def tasks(config: str):
    """LiPS-25 tasks 1-2 (static) on a T4: modal run modal_app.py::tasks --config configs/<run>.yaml"""
    import json
    import os

    import yaml

    from mlip.analysis.benchmarks import MD_HEADER, markdown

    with open(config) as f:
        cfg = yaml.safe_load(f)
    res = _pick(cfg, tasks_remote, tasks_remote_mace).remote(cfg)
    os.makedirs(f"results/{cfg['run_name']}", exist_ok=True)
    with open(f"results/{cfg['run_name']}/tasks12.json", "w") as f:
        json.dump(res, f, indent=2)
    print(MD_HEADER + markdown(cfg["run_name"], res))


# ----------------------------------------------------------------------------- DFT reference (CPU)
GIGLI_URL = ("https://archive.materialscloud.org/records/pkn2d-h8190/files/"
             "MaterialsCloudArchive-ChemMat2024.zip?download=1")  # doi:10.24435/materialscloud:qy-gv
REF_DIR = f"{VOL_PATH}/reference/gigli2024"


@app.function(image=image, volumes={VOL_PATH: volume}, cpu=1.0, timeout=20 * 60)
def fetch_reference():
    """Download Gigli et al. (Chem. Mater. 2024) archive into the Volume, unzip, list files."""
    import os
    import urllib.request
    import zipfile

    volume.reload()
    os.makedirs(REF_DIR, exist_ok=True)
    zpath = f"{REF_DIR}/MaterialsCloudArchive-ChemMat2024.zip"
    if not os.path.exists(zpath):
        urllib.request.urlretrieve(GIGLI_URL, zpath + ".part")
        os.replace(zpath + ".part", zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(f"{REF_DIR}/unzipped")
        listing = [(i.filename, i.file_size) for i in z.infolist()]
    volume.commit()
    return {"zip_bytes": os.path.getsize(zpath), "files": listing}


@app.local_entrypoint()
def reference():
    """modal run modal_app.py::reference  -> lists the archive contents."""
    res = fetch_reference.remote()
    print(f"zip: {res['zip_bytes'] / 2**20:.1f} MiB, {len(res['files'])} entries")
    for name, size in res["files"]:
        print(f"{size:>12d}  {name}")
