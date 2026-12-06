"""Active learning for the SchNet student with the published MACE model as the labelling oracle.

Round 0: three SchNets fine-tuned from the v1 best.pt with seeds 1, 2, 3 (no new data).
Round k = 1..3:
  1. 20 ps exploration MD at 700 K with the ensemble-mean model (frames every 10 fs);
  2. score each frame by the ensemble force spread, max over atoms of sigma_i, where
     sigma_i = sqrt(sum_xyz Var_members(F_i)); pick the 50 highest, at least 100 fs apart;
  3. label them with MACE (energy, forces) and add them to the training set;
  4. fine-tune all three SchNets from their previous-round weights on LiPS-25 train + all added frames;
  5. MD at 600/700/800 K (one seed, the v1 protocol) with member 0 -> D(T), Ea.
Random control: 150 frames drawn uniformly at random (>= 100 fs apart) from the same pool of
exploration frames (rounds 1-3), MACE-labelled, one fine-tune of member 0 from round 0
for as many epochs as three rounds together, then the same MD.

Labels are MACE, not DFT: this measures the loop and its data efficiency against the oracle.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .calculator import MLIPCalculator

AL_LABEL = "AL-MACE"


class EnsembleModel(nn.Module):
    """Mean energy (and hence mean forces) of several models with the same interface."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, batch, compute_forces=True, compute_stress=False, create_graph=False):
        outs = [m(batch, compute_forces=compute_forces, compute_stress=compute_stress) for m in self.members]
        res = {k: torch.stack([o[k].detach() for o in outs]).mean(0) for k in outs[0] if torch.is_tensor(outs[0][k])}
        if compute_forces:
            F = torch.stack([o["forces"].detach() for o in outs])  # [M, N, 3]
            res["forces_sigma"] = F.var(0, unbiased=False).sum(-1).sqrt()  # [N]
        return res


def frames_to_atoms(positions, numbers, cell):
    from ase import Atoms

    return [Atoms(numbers=numbers, positions=p, cell=cell, pbc=True) for p in positions]


def member_forces(models, cutoff, atoms_list, device, dtype=torch.float32):
    """Forces [M, F, N, 3] of every member on every frame (one shared neighbour list per frame)."""
    out = np.zeros((len(models), len(atoms_list), len(atoms_list[0]), 3))
    calcs = [MLIPCalculator(m, cutoff, device=device, dtype=dtype, skin=0.0) for m in models]
    for f, at in enumerate(atoms_list):
        for k, c in enumerate(calcs):
            a = at.copy()
            a.calc = c
            out[k, f] = a.get_forces()
    return out


def force_sigma(F: np.ndarray) -> np.ndarray:
    """F [M, frames, N, 3] -> per-atom sigma [frames, N]."""
    return np.sqrt(F.var(axis=0).sum(-1))


def select_spaced(scores: np.ndarray, times_ps: np.ndarray, n: int, min_sep_ps: float = 0.1,
                  order: np.ndarray | None = None) -> list[int]:
    """Greedy pick in `order` (default: descending score), skipping frames within min_sep_ps of a pick."""
    order = np.argsort(-scores) if order is None else order
    picked: list[int] = []
    for i in order:
        if all(abs(times_ps[i] - times_ps[j]) >= min_sep_ps - 1e-9 for j in picked):
            picked.append(int(i))
            if len(picked) == n:
                break
    return picked


def select_random(times_ps: np.ndarray, n: int, seed: int, min_sep_ps: float = 0.1) -> list[int]:
    rng = np.random.default_rng(seed)
    return select_spaced(np.zeros(len(times_ps)), times_ps, n, min_sep_ps, order=rng.permutation(len(times_ps)))


def label_frames(model, cutoff, atoms_list, device, dtype=torch.float32):
    """Oracle labels: energy (eV) and forces (eV/A) for each frame."""
    E, F = [], []
    for at in atoms_list:
        a = at.copy()
        a.calc = MLIPCalculator(model, cutoff, device=device, dtype=dtype, skin=0.0)
        E.append(a.get_potential_energy())
        F.append(a.get_forces().copy())
    return np.array(E), np.array(F)


def write_labelled(path, atoms_list, energies, forces, label=AL_LABEL, extra_info=None):
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    out = []
    for k, (at, e, f) in enumerate(zip(atoms_list, energies, forces)):
        a = at.copy()
        a.info = {"label": label, **({kk: v[k] for kk, v in extra_info.items()} if extra_info else {})}
        a.calc = SinglePointCalculator(a, energy=float(e), forces=f)
        out.append(a)
    write(path, out, format="extxyz")
