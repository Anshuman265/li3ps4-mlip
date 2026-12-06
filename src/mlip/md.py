"""Li3PS4 MD with any registered model (ASE).

Protocol per temperature T:
    NVT Langevin, 1 fs, `equil_ps` equilibration, then `prod_ps` production (frames every `save_fs`).
    If `nve_ps` > 0: from the equilibrated state, an NVE (velocity Verlet) run of `nve_ps` for the
    energy drift, after which production restarts from the same equilibrated state.
Stability: stop (and record the time) if any interatomic distance < `min_dist` (1.0 A) or the
instantaneous temperature exceeds `max_temp_factor` (3) x target.

Starting structure: beta-Li3PS4 (Pnma). LiPS-25 train has no 128-atom beta cell, so we take the
lowest-energy 32-atom Pnma Li12P4S16 train frame (index BETA_TRAIN_INDEX) and replicate 2x2x1
-> 128 atoms, 12.2 x 16.0 x 13.1 A (every height > 2 x 6 A cutoff).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
from ase import units
from ase.io import read
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

from .calculator import MLIPCalculator

BETA_TRAIN_INDEX = 3410
BETA_REPEAT = (2, 2, 1)


def beta_li3ps4_supercell(train_extxyz: str):
    atoms = read(train_extxyz, index=BETA_TRAIN_INDEX)
    assert atoms.get_chemical_formula() == "Li12P4S16", atoms.get_chemical_formula()
    a, b, c = atoms.cell.cellpar()[:3]
    assert abs(a - 6.10) < 0.05 and abs(b - 8.01) < 0.05 and abs(c - 13.06) < 0.05, atoms.cell.cellpar()
    sc = atoms.repeat(BETA_REPEAT)
    sc.calc = None
    sc.info = {"source": f"LiPS-25 train[{BETA_TRAIN_INDEX}] x {BETA_REPEAT}", "label": "beta-Li3PS4"}
    return sc


class Unstable(Exception):
    pass


class _Recorder:
    """Per-step stability check; saves frames every `save_every` steps."""

    def __init__(self, atoms, target_T, save_every, min_dist, max_temp_factor, t_offset_ps=0.0):
        self.atoms, self.T, self.save_every = atoms, target_T, save_every
        self.min_dist, self.max_T = min_dist, max_temp_factor * target_T
        self.step = 0
        self.t0 = t_offset_ps
        self.pos, self.times, self.temps, self.epot, self.ekin = [], [], [], [], []

    def __call__(self, dt_fs):
        self.step += 1
        a = self.atoms
        T = a.get_temperature()
        dmin = a.calc.results.get("min_dist", np.inf)
        t_ps = self.t0 + self.step * dt_fs / 1000.0
        if dmin < self.min_dist:
            raise Unstable(f"min distance {dmin:.3f} A < {self.min_dist} A at t = {t_ps:.3f} ps")
        if T > self.max_T:
            raise Unstable(f"temperature {T:.0f} K > {self.max_T:.0f} K at t = {t_ps:.3f} ps")
        if self.step % self.save_every == 0:
            self.pos.append(a.positions.astype(np.float32))
            self.times.append(t_ps)
            self.temps.append(T)
            ep = a.get_potential_energy()
            self.epot.append(ep)
            self.ekin.append(a.get_kinetic_energy())

    def arrays(self):
        return {
            "positions": np.array(self.pos, dtype=np.float32).reshape(-1, len(self.atoms), 3),
            "time_ps": np.array(self.times),
            "temperature": np.array(self.temps),
            "epot": np.array(self.epot),
            "ekin": np.array(self.ekin),
        }


def _run(dyn, atoms, rec, n_steps, dt_fs):
    # ASE also calls observers once before the first step (nsteps == 0); skip that call.
    dyn.attach(lambda: rec(dt_fs) if dyn.nsteps > 0 else None, interval=1)
    t = time.time()
    status, reason = "ok", None
    try:
        dyn.run(n_steps)
    except Unstable as e:
        status, reason = "unstable", str(e)
    wall = time.time() - t
    return {
        "status": status,
        "reason": reason,
        "steps_done": rec.step,
        "simulated_ps": rec.step * dt_fs / 1000.0,
        "stop_time_ps": rec.t0 + rec.step * dt_fs / 1000.0 if status != "ok" else None,
        "wall_s": wall,
        "steps_per_s": rec.step / wall if wall > 0 else None,
    }


def run_md(
    model,
    cutoff: float,
    atoms,
    temperature: float,
    out_dir: str,
    equil_ps: float = 5.0,
    prod_ps: float = 50.0,
    nve_ps: float = 0.0,
    dt_fs: float = 1.0,
    friction_per_ps: float = 1.0,
    save_fs: float = 10.0,
    min_dist: float = 1.0,
    max_temp_factor: float = 3.0,
    device: str | None = None,
    dtype=torch.float32,
    seed: int = 0,
    meta: dict | None = None,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    atoms = atoms.copy()
    atoms.calc = MLIPCalculator(model, cutoff, device=device, dtype=dtype)
    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature, rng=rng)
    Stationary(atoms)
    dt = dt_fs * units.fs
    friction = friction_per_ps / (1000.0 * units.fs)
    save_every = max(1, int(round(save_fs / dt_fs)))
    common = dict(min_dist=min_dist, max_temp_factor=max_temp_factor)
    summary = {
        "temperature_K": temperature, "n_atoms": len(atoms), "dt_fs": dt_fs, "friction_per_ps": friction_per_ps,
        "equil_ps": equil_ps, "prod_ps": prod_ps, "nve_ps": nve_ps, "save_fs": save_fs,
        "structure": atoms.info.get("source"), "device": str(device), **(meta or {}),
    }

    def finish(status):
        summary["status"] = status
        summary["n_nl_rebuilds"] = atoms.calc.n_rebuilds
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        return summary

    # 1) NVT equilibration
    n_eq = int(round(equil_ps * 1000 / dt_fs))
    if n_eq:
        rec = _Recorder(atoms, temperature, save_every, **common)
        dyn = Langevin(atoms, dt, temperature_K=temperature, friction=friction, rng=rng, fixcm=False)
        summary["equil"] = _run(dyn, atoms, rec, n_eq, dt_fs)
        if summary["equil"]["status"] != "ok":
            return finish("unstable_equil")
    eq_pos, eq_mom = atoms.positions.copy(), atoms.get_momenta().copy()

    # 2) NVE drift run from the equilibrated state
    n_nve = int(round(nve_ps * 1000 / dt_fs))
    if n_nve:
        rec = _Recorder(atoms, temperature, save_every, **common)
        summary["nve"] = _run(VelocityVerlet(atoms, dt), atoms, rec, n_nve, dt_fs)
        arr = rec.arrays()
        np.savez_compressed(os.path.join(out_dir, "nve.npz"), **{k: v for k, v in arr.items() if k != "positions"})
        if len(arr["time_ps"]) > 2:
            etot = (arr["epot"] + arr["ekin"]) / len(atoms)
            slope = np.polyfit(arr["time_ps"], etot, 1)[0]
            summary["nve"].update(
                drift_meV_atom_per_ps=1e3 * float(slope),
                etot_std_meV_atom=1e3 * float(etot.std()),
                etot_range_meV_atom=1e3 * float(etot.max() - etot.min()),
            )
        atoms.positions = eq_pos
        atoms.set_momenta(eq_mom)

    # 3) NVT production
    n_prod = int(round(prod_ps * 1000 / dt_fs))
    rec = _Recorder(atoms, temperature, save_every, **common)
    dyn = Langevin(atoms, dt, temperature_K=temperature, friction=friction, rng=rng, fixcm=False)
    summary["prod"] = _run(dyn, atoms, rec, n_prod, dt_fs)
    arr = rec.arrays()
    np.savez_compressed(
        os.path.join(out_dir, "traj.npz"),
        numbers=atoms.numbers, cell=atoms.cell.array, **arr,
    )
    return finish("ok" if summary["prod"]["status"] == "ok" else "unstable_prod")


def replica_dir(out_root: str, run_name: str, replica: int = 1) -> str:
    """Replica 1 (the v1 runs, rng seed 0) lives in <out_root>/<run>/; replica k > 1 in <out_root>/<run>/seed<k>/."""
    return os.path.join(out_root, run_name, *([f"seed{replica}"] if replica > 1 else []))


def md_for_config(cfg: dict, temperature: float, train_extxyz: str, out_root: str, runs_dir: str,
                  equil_ps=5.0, prod_ps=50.0, nve_ps=None, nve_temperature=700.0, replica=1, device=None) -> dict:
    """Run the protocol for one model (run config) at one temperature -> <replica_dir>/<T>K/.

    `replica` k uses rng seed k - 1 for the initial velocities and the Langevin noise.
    """
    from .evaluate import resolve_model
    from .train import DTYPES

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = DTYPES[cfg.get("train", {}).get("dtype", "float32")]
    model, meta = resolve_model(cfg, runs_dir, device, dtype)
    if nve_ps is None:
        nve_ps = 10.0 if abs(temperature - nve_temperature) < 1e-6 else 0.0
    seed = int(replica) - 1
    out_dir = os.path.join(replica_dir(out_root, cfg["run_name"], replica), f"{int(temperature)}K")
    return run_md(model, meta["cutoff"], beta_li3ps4_supercell(train_extxyz), temperature, out_dir,
                  equil_ps=equil_ps, prod_ps=prod_ps, nve_ps=nve_ps, device=device, dtype=dtype, seed=seed,
                  meta={"run_name": cfg["run_name"], "model": meta["model"], "checkpoint": meta["checkpoint"],
                        "checkpoint_epoch": meta["checkpoint_epoch"], "replica": int(replica), "seed": seed})


def main():
    import argparse

    import yaml

    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--train-extxyz", required=True)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out-root", default="md")
    p.add_argument("--temps", default="600,700,800")
    p.add_argument("--equil-ps", type=float, default=5.0)
    p.add_argument("--prod-ps", type=float, default=50.0)
    p.add_argument("--nve-ps", type=float, default=None, help="default: 10 ps at 700 K only")
    p.add_argument("--replica", type=int, default=1)
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for T in [float(t) for t in a.temps.split(",")]:
        s = md_for_config(cfg, T, a.train_extxyz, a.out_root, a.runs_dir, a.equil_ps, a.prod_ps, a.nve_ps,
                          replica=a.replica)
        print(json.dumps(s, indent=2, default=str))


if __name__ == "__main__":
    main()
