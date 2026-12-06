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


# mace-torch (MACE-MP-0 and its fine-tunes, v3) pins its own e3nn too: a third image.
mp_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.15.0", "mace-torch==0.3.17", "ase==3.30.0", "numpy", "scipy", "pyyaml")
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


@app.function(image=mp_image, volumes={VOL_PATH: volume}, gpu="T4", timeout=1800)
def evaluate_remote_mp(cfg: dict, split: str = "test"):
    """mace-torch models (MACE-MP-0 and fine-tunes)."""
    return _evaluate(cfg, split)


def _pick(cfg, fn, fn_mace, fn_mp=None):
    img = cfg.get("modal", {}).get("image")
    if img == "mp":
        return fn_mp
    return fn_mace if img == "mace" else fn


@app.local_entrypoint()
def evaluate(config: str, split: str = "test"):
    """modal run modal_app.py::evaluate --config configs/<run>.yaml  (T4, 30 min cap)."""
    import json
    import os

    import yaml

    with open(config) as f:
        cfg = yaml.safe_load(f)
    run_name = cfg["run_name"]
    res = _pick(cfg, evaluate_remote, evaluate_remote_mace, evaluate_remote_mp).remote(cfg, split)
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


def _md(cfg: dict, temperature: float, equil_ps: float, prod_ps: float, nve_ps, replica: int = 1):
    import torch

    from mlip.md import md_for_config

    volume.reload()
    _prepare_model_files(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; refusing to run MD on CPU")
    s = md_for_config(cfg, temperature, TRAIN_XYZ, MD_ROOT, f"{VOL_PATH}/runs", equil_ps, prod_ps,
                      None if nve_ps is None or nve_ps < 0 else nve_ps, replica=replica)
    volume.commit()
    return s


@app.function(image=image, volumes={VOL_PATH: volume}, gpu="T4", timeout=MD_TIMEOUT_S)
def md_remote(cfg: dict, temperature: float, equil_ps: float, prod_ps: float, nve_ps: float, replica: int = 1):
    return _md(cfg, temperature, equil_ps, prod_ps, nve_ps, replica)


@app.function(image=mace_image, volumes={VOL_PATH: volume}, gpu="T4", timeout=MD_TIMEOUT_S)
def md_remote_mace(cfg: dict, temperature: float, equil_ps: float, prod_ps: float, nve_ps: float,
                   replica: int = 1):
    return _md(cfg, temperature, equil_ps, prod_ps, nve_ps, replica)


@app.function(image=mp_image, volumes={VOL_PATH: volume}, gpu="T4", timeout=MD_TIMEOUT_S)
def md_remote_mp(cfg: dict, temperature: float, equil_ps: float, prod_ps: float, nve_ps: float, replica: int = 1):
    return _md(cfg, temperature, equil_ps, prod_ps, nve_ps, replica)


@app.function(image=image, volumes={VOL_PATH: volume}, cpu=2.0, timeout=3600)
def analyse_md_remote(run_name: str, replicas: list[int] | None = None):
    """Analyse each replica directory of a run (writes analysis.json + curves.npz in each)."""
    from mlip.analysis.report import analyse_md_dir
    from mlip.md import replica_dir

    volume.reload()
    out = {r: analyse_md_dir(replica_dir(MD_ROOT, run_name, r)) for r in (replicas or [1])}
    volume.commit()
    return out


@app.local_entrypoint()
def md(config: str, temps: str = "600,700,800", equil_ps: float = 5.0, prod_ps: float = 50.0,
       nve_ps: float = -1.0, seeds: str = "1", analyse: bool = True):
    """All (seed, temperature) pairs in parallel on T4s. nve_ps < 0: 10 ps NVE at 700 K only.

    modal run --detach modal_app.py::md --config configs/schnet.yaml --seeds 2,3
    Replica 1 -> /vol/md/<run>/<T>K (the v1 runs), replica k -> /vol/md/<run>/seed<k>/<T>K.
    """
    import json

    import yaml

    with open(config) as f:
        cfg = yaml.safe_load(f)
    fn = _pick(cfg, md_remote, md_remote_mace, md_remote_mp)
    reps = [int(r) for r in seeds.split(",")]
    args = [(cfg, float(T), equil_ps, prod_ps, nve_ps, r) for r in reps for T in temps.split(",")]
    for s in fn.starmap(args):
        brief = {k: s.get(k) for k in ("replica", "temperature_K", "status")}
        for stage in ("equil", "nve", "prod"):
            if stage in s:
                brief[stage] = {k: s[stage].get(k) for k in
                                ("status", "reason", "simulated_ps", "steps_per_s", "wall_s", "drift_meV_atom_per_ps")
                                if s[stage].get(k) is not None}
        print(json.dumps(brief, indent=1))
    if analyse:
        a = analyse_md_remote.remote(cfg["run_name"], reps)
        print(json.dumps({r: v["arrhenius"] for r, v in a.items()}, indent=1, default=str))


@app.function(image=image, volumes={VOL_PATH: volume}, gpu="T4", timeout=1800)
def tasks_remote(cfg: dict):
    return _tasks(cfg)


@app.function(image=mace_image, volumes={VOL_PATH: volume}, gpu="T4", timeout=1800)
def tasks_remote_mace(cfg: dict):
    return _tasks(cfg)


@app.function(image=mp_image, volumes={VOL_PATH: volume}, gpu="T4", timeout=1800)
def tasks_remote_mp(cfg: dict):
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
    res = _pick(cfg, tasks_remote, tasks_remote_mace, tasks_remote_mp).remote(cfg)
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


# ----------------------------------------------------------------------------- v2 Step 3: active learning
# Student: SchNet ensemble (3 members) fine-tuned from v1 best.pt; oracle: published MACE (mace_image).
# Everything lives under /vol/al/, /vol/runs/al_*, /vol/md/al_*; the loop runs in a CPU orchestrator.
AL_DIR = f"{VOL_PATH}/al"
AL_ROUNDS, AL_N_PER_ROUND, AL_MEMBERS = 3, 50, 3
AL_EXPLORE_PS, AL_EXPLORE_T = 20.0, 700.0
AL_FT = {"lr": 1.0e-4, "epochs": 20, "extra_repeat": 10}


def _al_ckpt(name: str) -> str:
    return f"{VOL_PATH}/runs/{name}/best.pt"


def _al_members(round_: int) -> list[str]:
    return [f"al_r{round_}_m{i}" for i in range(AL_MEMBERS)]


@app.function(image=image, volumes={VOL_PATH: volume}, gpu="T4", timeout=3600)
def al_explore_remote(member_runs: list[str], round_: int):
    """20 ps NVT at 700 K with the ensemble mean; score every saved frame by the ensemble force spread."""
    import os

    import numpy as np
    import torch

    from mlip.al import EnsembleModel, force_sigma, frames_to_atoms, member_forces
    from mlip.evaluate import load_model
    from mlip.md import beta_li3ps4_supercell, run_md

    volume.reload()
    out = f"{AL_DIR}/explore_r{round_}"
    pool = f"{out}/pool.npz"
    if os.path.exists(pool):
        with np.load(pool) as d:
            return {"round": round_, "n_frames": int(len(d["time_ps"])), "cached": True}
    members = [load_model(_al_ckpt(r), "cuda", torch.float32)[0] for r in member_runs]
    s = run_md(EnsembleModel(members), 6.0, beta_li3ps4_supercell(TRAIN_XYZ), AL_EXPLORE_T, out, equil_ps=0.0,
               prod_ps=AL_EXPLORE_PS, nve_ps=0.0, device="cuda", seed=100 + round_,
               meta={"members": member_runs, "round": round_})
    with np.load(f"{out}/traj.npz") as f:
        traj = {k: f[k] for k in f.files}
    atoms = frames_to_atoms(traj["positions"], traj["numbers"], traj["cell"])
    sig = force_sigma(member_forces(members, 6.0, atoms, "cuda"))  # [frames, N]
    np.savez_compressed(pool, positions=traj["positions"], numbers=traj["numbers"], cell=traj["cell"],
                        time_ps=traj["time_ps"], sigma_max=sig.max(1), sigma_mean=sig.mean(1))
    volume.commit()
    return {"round": round_, "n_frames": int(len(traj["time_ps"])), "md_status": s["status"],
            "sigma_max_median": float(np.median(sig.max(1))), "sigma_max_max": float(sig.max())}


@app.function(image=mace_image, volumes={VOL_PATH: volume}, gpu="T4", timeout=1800)
def al_label_remote_mace(mace_cfg: dict, positions, numbers, cell, out_extxyz: str, info: dict | None = None):
    """MACE oracle labels for the given frames -> extxyz with energy/forces (label AL-MACE)."""
    import os

    import numpy as np
    import torch

    from mlip.al import frames_to_atoms, label_frames, write_labelled
    from mlip.evaluate import resolve_model

    volume.reload()
    _prepare_model_files(mace_cfg)
    model, meta = resolve_model(mace_cfg, f"{VOL_PATH}/runs", "cuda", torch.float32)
    atoms = frames_to_atoms(np.asarray(positions), np.asarray(numbers), np.asarray(cell))
    E, F = label_frames(model, meta["cutoff"], atoms, "cuda")
    os.makedirs(os.path.dirname(out_extxyz), exist_ok=True)
    write_labelled(out_extxyz, atoms, E, F, extra_info={k: np.asarray(v) for k, v in (info or {}).items()})
    volume.commit()
    return {"path": out_extxyz, "n": len(atoms), "E_per_atom_mean": float(np.mean(E) / len(numbers))}


@app.function(image=image, volumes={VOL_PATH: volume}, gpu="T4", timeout=1800)
def al_heldout_remote(member_runs: list[str], heldout_extxyz: str):
    """Ensemble spread and errors vs MACE on held-out MACE-labelled frames."""
    import numpy as np
    import torch
    from ase.io import read

    from mlip.al import force_sigma, member_forces
    from mlip.evaluate import load_model

    volume.reload()
    frames = read(heldout_extxyz, index=":")
    Fref = np.stack([a.get_forces() for a in frames])
    members = [load_model(_al_ckpt(r), "cuda", torch.float32)[0] for r in member_runs]
    F = member_forces(members, 6.0, frames, "cuda")
    sig = force_sigma(F)
    return {"members": member_runs, "n_frames": len(frames),
            "sigma_mean_meV_A": 1e3 * float(sig.mean()), "sigma_max_mean_meV_A": 1e3 * float(sig.max(1).mean()),
            "ens_mean_f_mae_meV_A": 1e3 * float(np.abs(F.mean(0) - Fref).mean()),
            "member_f_mae_meV_A": [1e3 * float(np.abs(Fk - Fref).mean()) for Fk in F]}



def _al_ft_cfg(base: dict, run_name: str, seed: int, init_from: str, extra: list[str], epochs: int) -> dict:
    import copy

    cfg = copy.deepcopy(base)
    cfg["run_name"], cfg["seed"] = run_name, seed
    cfg["data"]["extra_extxyz"] = extra
    cfg["data"]["extra_repeat"] = AL_FT["extra_repeat"]
    t = cfg["train"]
    t.update(init_from=init_from, lr=AL_FT["lr"], max_epochs=epochs, keep="last", time_limit_hours=0.9)
    t.pop("early_stop_patience", None)
    return cfg


def _al_md_cfg(base: dict, run_name: str) -> dict:
    return {"run_name": run_name, "model": base["model"], "train": {"dtype": base["train"].get("dtype", "float32")}}


@app.function(image=image, volumes={VOL_PATH: volume}, cpu=1.0, timeout=12 * 3600)
def al_run_remote(schnet_cfg: dict, mace_cfg: dict):
    """The whole loop (idempotent: finished pieces are reused on a rerun). Writes /vol/al/al_summary.json."""
    import json
    import os

    import numpy as np

    from mlip.al import select_random, select_spaced

    def npz(path):  # read fully and close, so volume.reload() sees no open files
        with np.load(path) as f:
            return {k: f[k] for k in f.files}

    def log(*a):
        print(*a, flush=True)

    volume.reload()
    os.makedirs(AL_DIR, exist_ok=True)
    summary = {"settings": {"rounds": AL_ROUNDS, "n_per_round": AL_N_PER_ROUND, "members": AL_MEMBERS,
                            "explore_ps": AL_EXPLORE_PS, "explore_T": AL_EXPLORE_T, **AL_FT,
                            "min_sep_ps": 0.1, "init_from": _al_ckpt("schnet")}, "rounds": {}}
    ft = lambda cfg: train_remote.with_options(gpu="A100-40GB", timeout=3600).spawn(cfg)  # noqa: E731
    md_calls = {}

    def launch_md(run_name):
        cfg = _al_md_cfg(schnet_cfg, run_name)
        md_calls[run_name] = [md_remote.spawn(cfg, T, 5.0, 50.0, -1.0, 1) for T in (600.0, 700.0, 800.0)]

    # held-out MACE-labelled frames: 50 per temperature from the MACE seed-1 production trajectories
    heldout = f"{AL_DIR}/heldout_mace.extxyz"
    if not os.path.exists(heldout):
        pos, num, cell = [], None, None
        for T in (600, 700, 800):
            tr = npz(f"{MD_ROOT}/mace_ref/{T}K/traj.npz")
            idx = np.linspace(0, len(tr["time_ps"]) - 1, 50).astype(int)
            pos.append(tr["positions"][idx]); num, cell = tr["numbers"], tr["cell"]
        al_label_remote_mace.remote(mace_cfg, np.concatenate(pos), num, cell, heldout)
        volume.reload()

    # round 0: fine-tune 3 members from v1 best.pt, no new data
    calls = [ft(_al_ft_cfg(schnet_cfg, r, i + 1, _al_ckpt("schnet"), [], AL_FT["epochs"]))
             for i, r in enumerate(_al_members(0))]
    [c.get() for c in calls]
    volume.reload()
    launch_md("al_r0_m0")
    summary["rounds"]["0"] = {"n_added": 0, "heldout": al_heldout_remote.remote(_al_members(0), heldout)}
    log("round 0", summary["rounds"]["0"])

    added = []
    for k in range(1, AL_ROUNDS + 1):
        ex = al_explore_remote.remote(_al_members(k - 1), k)
        volume.reload()
        pool = npz(f"{AL_DIR}/explore_r{k}/pool.npz")
        pick = select_spaced(pool["sigma_max"], pool["time_ps"], AL_N_PER_ROUND, 0.1)
        path = f"{AL_DIR}/al/round{k}.extxyz"
        if not os.path.exists(path):
            al_label_remote_mace.remote(mace_cfg, pool["positions"][pick], pool["numbers"], pool["cell"], path,
                                        {"al_round": np.full(len(pick), k), "time_ps": pool["time_ps"][pick],
                                         "sigma_max": pool["sigma_max"][pick]})
            volume.reload()
        added.append(path)
        calls = [ft(_al_ft_cfg(schnet_cfg, r, i + 1, _al_ckpt(f"al_r{k - 1}_m{i}"), list(added), AL_FT["epochs"]))
                 for i, r in enumerate(_al_members(k))]
        [c.get() for c in calls]
        volume.reload()
        launch_md(f"al_r{k}_m0")
        summary["rounds"][str(k)] = {
            "n_added": k * AL_N_PER_ROUND, "explore": ex,
            "picked_sigma_max_meV_A": [1e3 * float(pool["sigma_max"][pick].min()), 1e3 * float(pool["sigma_max"][pick].max())],
            "pool_sigma_max_median_meV_A": 1e3 * float(np.median(pool["sigma_max"])),
            "heldout": al_heldout_remote.remote(_al_members(k), heldout)}
        log(f"round {k}", summary["rounds"][str(k)])
        with open(f"{AL_DIR}/al_summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=float)
        volume.commit()

    # random control: 150 frames from the same exploration pools (rounds 1-3), one long fine-tune of member 0
    rpath = f"{AL_DIR}/random/random150.extxyz"
    if not os.path.exists(rpath):
        P, T, R = [], [], []
        for k in range(1, AL_ROUNDS + 1):
            pool = npz(f"{AL_DIR}/explore_r{k}/pool.npz")
            P.append(pool["positions"]); T.append(pool["time_ps"] + 1000.0 * k); R.append(np.full(len(pool["time_ps"]), k))
            num, cell = pool["numbers"], pool["cell"]
        P, T, R = np.concatenate(P), np.concatenate(T), np.concatenate(R)
        pick = select_random(T, AL_ROUNDS * AL_N_PER_ROUND, seed=12345, min_sep_ps=0.1)
        al_label_remote_mace.remote(mace_cfg, P[pick], num, cell, rpath,
                                    {"explore_round": R[pick], "time_ps": T[pick] - 1000.0 * R[pick]})
        volume.reload()
    ft(_al_ft_cfg(schnet_cfg, "al_rand_m0", 1, _al_ckpt("al_r0_m0"), [rpath], AL_ROUNDS * AL_FT["epochs"])).get()
    volume.reload()
    launch_md("al_rand_m0")
    summary["random"] = {"n_added": AL_ROUNDS * AL_N_PER_ROUND,
                         "heldout": al_heldout_remote.remote(["al_rand_m0"], heldout)}
    log("random", summary["random"])

    for run_name, cs in md_calls.items():
        for c in cs:
            c.get()
        volume.reload()
        summary.setdefault("md", {})[run_name] = analyse_md_remote.remote(run_name, [1])[1]["arrhenius"]
        log("md", run_name, summary["md"][run_name])
    with open(f"{AL_DIR}/al_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    volume.commit()
    return summary


@app.local_entrypoint()
def al(schnet_config: str = "configs/schnet.yaml", mace_config: str = "configs/mace_ref.yaml"):
    """modal run --detach modal_app.py::al   (CPU orchestrator; A100 fine-tunes, T4 MD/labelling)."""
    import json

    import yaml

    with open(schnet_config) as f:
        s = yaml.safe_load(f)
    with open(mace_config) as f:
        m = yaml.safe_load(f)
    print(json.dumps(al_run_remote.remote(s, m), indent=1, default=str)[:4000])


# ----------------------------------------------------------------------------- v3: MACE-MP-0 fine-tuning (A100)
FT_DIR = f"{VOL_PATH}/ft"  # fine-tuning extxyz sets (mlip.finetune_data) + the foundation model file
MP_MODEL = f"{VOL_PATH}/models/mace-mp-0-medium.model"
# Naive fine-tuning as documented by mace-torch (no MP replay), identical for every variant except epochs.
FT_ARGS = [
    "--multiheads_finetuning=False", "--E0s=estimated", "--energy_key=REF_energy", "--forces_key=REF_forces",
    "--energy_weight=1.0", "--forces_weight=1.0", "--lr=0.01", "--scaling=rms_forces_scaling",
    "--batch_size=4", "--valid_batch_size=8", "--ema", "--ema_decay=0.99", "--amsgrad",
    "--default_dtype=float64", "--device=cuda", "--seed=3", "--eval_interval=1", "--error_table=PerAtomMAE",
    "--patience=30",  # early stop: 30 epochs without a new best Li3PS4 validation loss
]
# Inference (evaluate, tasks, MD) runs the fine-tuned float64 models in float32 (configs: train.dtype float32).
FT_VARIANTS = {  # run_name: (train set, val set, max epochs). FT-full dropped for budget (v3 scope).
    "mp_ft100": ("ft100_train", "li3ps4_val", 400),
    "mp_ft480": ("ft480_train", "li3ps4_val", 200),
}


@app.function(image=mp_image, volumes={VOL_PATH: volume}, gpu="A100-40GB", timeout=3 * 3600)
def finetune_mp_remote(run_name: str, epochs: int | None = None, extra: list[str] | None = None):
    """mace_run_train in /vol/runs/<run_name>; the final <run_name>.model is the best-validation checkpoint."""
    import os
    import subprocess
    import time

    volume.reload()
    tr, va, max_epochs = FT_VARIANTS[run_name]
    epochs = epochs or max_epochs
    work = f"{VOL_PATH}/runs/{run_name}"
    os.makedirs(work, exist_ok=True)
    cmd = ["mace_run_train", f"--name={run_name}", f"--foundation_model={MP_MODEL}",
           f"--train_file={FT_DIR}/{tr}.extxyz", f"--valid_file={FT_DIR}/{va}.extxyz",
           f"--max_num_epochs={epochs}", *FT_ARGS, *(extra or [])]
    t0 = time.time()
    with open(f"{work}/train_stdout.log", "w") as log:
        p = subprocess.Popen(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
        p.wait()
    volume.commit()
    if p.returncode:
        raise RuntimeError(f"mace_run_train exited {p.returncode}")
    return {"run_name": run_name, "epochs": epochs, "wall_s": time.time() - t0, "cmd": cmd,
            "files": sorted(os.listdir(work))}


@app.local_entrypoint()
def finetune(run_name: str, epochs: int = 0, extra: str = ""):
    """modal run --detach modal_app.py::finetune --run-name mp_ft480   (epochs: FT_VARIANTS max unless given)"""
    import json

    res = finetune_mp_remote.remote(run_name, epochs or None, extra.split() if extra else None)
    print(json.dumps(res, indent=1))
