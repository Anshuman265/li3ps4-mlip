"""Li vacancy-hop barrier in beta-Li3PS4 by climbing-image NEB (ASE), one model at a time.

Setup (the same for every model): the 128-atom beta-Li3PS4 MD cell (mlip.md.beta_li3ps4_supercell).
The hop is between the closest Li-Li pair in that cell (ties -> lowest indices). Li `a` is
removed (vacancy at site A), and Li `b` hops from site B into A. Initial state: Li at B, vacancy at A.
Final state: Li at A, vacancy at B. 127 atoms, neutral Li vacancy, no charge compensation,
fixed cell. Each model relaxes its own endpoints (BFGS, fmax `endpoint_fmax`), then runs
climbing-image NEB with `n_images` interior images (IDPP interpolation, FIRE, fmax 0.05 eV/A).

    python -m mlip.analysis.neb --config configs/schnet.yaml --runs-dir runs
    .venv-mace/bin/python -m mlip.analysis.neb --config configs/mace_ref.yaml \
        --model-path models_local/model_mace_cutoff_6_1.pt
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
from ase.mep import NEB
from ase.optimize import BFGS, FIRE

from ..calculator import MLIPCalculator
from ..md import beta_li3ps4_supercell


def hop_endpoints(train_extxyz: str):
    """Return (initial, final, info) for the closest Li-Li pair hop."""
    sc = beta_li3ps4_supercell(train_extxyz)
    li = np.where(sc.numbers == 3)[0]
    D = sc.get_all_distances(mic=True)[np.ix_(li, li)]
    np.fill_diagonal(D, np.inf)
    k = np.unravel_index(np.argmin(D), D.shape)
    a, b = int(li[min(k)]), int(li[max(k)])
    pos_a, pos_b = sc.positions[a].copy(), sc.positions[b].copy()
    # vector B -> A with minimum image
    vec = sc.get_distance(b, a, mic=True, vector=True)
    keep = [i for i in range(len(sc)) if i != a]
    init = sc[keep]
    final = init.copy()
    jb = keep.index(b)
    final.positions[jb] = pos_b + vec
    final.wrap()
    info = {"removed_Li_index": a, "hopping_Li_index": b, "hop_distance_A": float(np.linalg.norm(vec)),
            "site_A": pos_a.tolist(), "site_B": pos_b.tolist(), "n_atoms": len(init)}
    return init, final, info


def run_neb(model, cutoff: float, train_extxyz: str, out_dir: str, n_images: int = 7, fmax: float = 0.05,
            endpoint_fmax: float = 0.01, max_steps: int = 2000, device="cpu", dtype=torch.float32, meta=None):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    init, final, info = hop_endpoints(train_extxyz)
    calc = lambda: MLIPCalculator(model, cutoff, device=device, dtype=dtype)  # noqa: E731
    relax = {}
    for name, at in (("initial", init), ("final", final)):
        at.calc = calc()
        opt = BFGS(at, logfile=os.path.join(out_dir, f"relax_{name}.log"))
        conv = opt.run(fmax=endpoint_fmax, steps=max_steps)
        relax[name] = {"converged": bool(conv), "steps": opt.nsteps, "energy_eV": float(at.get_potential_energy())}
    images = [init] + [init.copy() for _ in range(n_images)] + [final]
    for im in images[1:-1]:
        im.calc = calc()
    neb = NEB(images, climb=True, allow_shared_calculator=False)
    neb.interpolate("idpp", mic=True)
    opt = FIRE(neb, logfile=os.path.join(out_dir, "neb.log"))
    conv = opt.run(fmax=fmax, steps=max_steps)
    E = np.array([im.get_potential_energy() for im in images])
    # reaction coordinate: cumulative minimum-image path length over all atoms
    s = [0.0]
    for p, q in zip(images[:-1], images[1:]):
        d = q.positions - p.positions
        d -= np.round(d @ np.linalg.inv(p.cell.array)) @ p.cell.array
        s.append(s[-1] + float(np.linalg.norm(d)))
    res = {
        **(meta or {}), **info, "n_images_interior": n_images, "fmax": fmax, "endpoint_fmax": endpoint_fmax,
        "endpoint_relax": relax, "neb_converged": bool(conv), "neb_steps": opt.nsteps,
        "path_A": s, "energy_rel_eV": (E - E[0]).tolist(),
        "barrier_forward_eV": float(E.max() - E[0]), "barrier_reverse_eV": float(E.max() - E[-1]),
        "delta_E_eV": float(E[-1] - E[0]), "climbing_image": int(np.argmax(E)), "wall_s": time.time() - t0,
    }
    with open(os.path.join(out_dir, "neb.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res


def main():
    import argparse

    import yaml

    from ..evaluate import resolve_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--model-path", default=None, help="override model.path for published models")
    ap.add_argument("--train-extxyz", default="data/lips-25-repo/data/lips-25/train.extxyz")
    ap.add_argument("--out-root", default="results/neb")
    ap.add_argument("--n-images", type=int, default=7)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.model_path:
        cfg["model"]["path"] = a.model_path
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    model, meta = resolve_model(cfg, a.runs_dir, "cpu", torch.float32)
    res = run_neb(model, meta["cutoff"], a.train_extxyz, os.path.join(a.out_root, cfg["run_name"]),
                  n_images=a.n_images, meta=meta)
    print(json.dumps({k: v for k, v in res.items() if k not in ("path_A", "energy_rel_eV")}, indent=1, default=str))


if __name__ == "__main__":
    main()
