"""LiPS-25 extxyz -> graph tensors, batching and per-species energy referencing."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import reduce
from math import gcd

import numpy as np
import torch
from ase.io import read

from .graph import neighbor_list

# Li, P, S -> 0, 1, 2
ATOMIC_NUMBERS = (3, 15, 16)
Z_TO_INDEX = {z: k for k, z in enumerate(ATOMIC_NUMBERS)}
NUM_SPECIES = len(ATOMIC_NUMBERS)

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------- labels
def label_group(label: str) -> str:
    """Coarse group of a LiPS-25 label: Crystalline, AIMD, iter, RHS, Supercell, dimers."""
    if label.startswith("AIMD"):
        return "AIMD"
    if label.startswith("iter"):
        return "iter"
    return label.split("_")[0]


def _reduced(counts):
    nz = [c for c in counts if c]
    g = reduce(gcd, nz) if nz else 1
    return tuple(c // g for c in counts)


def is_li3ps4(numbers: np.ndarray, label: str) -> bool:
    """Li3PS4 subset.

    * every frame whose label names li3ps4 (AIMD_li3ps4, iter*_li3ps4): these are a
      Li48P16S63 supercell, i.e. Li3PS4 with one S vacancy;
    * crystalline frames with the same Li48P16S63 cell or exact Li3PS4 stoichiometry.
    """
    if "li3ps4" in label.lower():
        return True
    counts = tuple(int((numbers == z).sum()) for z in ATOMIC_NUMBERS)
    return _reduced(counts) == (3, 1, 4) or counts == (48, 16, 63)


# ---------------------------------------------------------------- records
def atoms_to_record(atoms, cutoff: float) -> dict:
    numbers = atoms.get_atomic_numbers()
    edge_index, shifts = neighbor_list(atoms.positions, atoms.cell.array, atoms.pbc, cutoff)
    label = str(atoms.info.get("label", ""))
    rec = {
        "pos": torch.tensor(atoms.positions, dtype=torch.float64),
        "species": torch.tensor([Z_TO_INDEX[int(z)] for z in numbers], dtype=torch.long),
        "cell": torch.tensor(atoms.cell.array, dtype=torch.float64),
        "edge_index": torch.from_numpy(edge_index.astype(np.int32)),
        "shifts": torch.from_numpy(shifts.astype(np.int8)),
        "natoms": len(atoms),
        "label": label,
        "group": label_group(label),
        "li3ps4": is_li3ps4(numbers, label),
    }
    calc = atoms.calc
    if calc is not None and "energy" in calc.results:
        rec["energy"] = float(calc.results["energy"])
        rec["forces"] = torch.tensor(calc.results["forces"], dtype=torch.float64)
    if "virial" in atoms.info:
        rec["virial"] = torch.tensor(np.asarray(atoms.info["virial"]).reshape(3, 3), dtype=torch.float64)
    return rec


def build_records(extxyz_path: str, cutoff: float) -> list[dict]:
    frames = read(extxyz_path, index=":")
    return [atoms_to_record(a, cutoff) for a in frames]


def load_split(data_dir: str, split: str, cutoff: float, cache_dir: str | None = None) -> list[dict]:
    """Read <data_dir>/<split>.extxyz into graph records, caching to <cache_dir>."""
    path = os.path.join(data_dir, f"{split}.extxyz")
    cache = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(cache_dir, f"{split}_rc{cutoff:g}.pt")
        if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
            return torch.load(cache, weights_only=False)
    records = build_records(path, cutoff)
    if cache:
        tmp = cache + ".tmp"
        torch.save(records, tmp)
        os.replace(tmp, cache)
    return records


def subsample(records: list[dict], n: int | None, seed: int = 0) -> list[dict]:
    if not n or n >= len(records):
        return records
    idx = np.random.default_rng(seed).permutation(len(records))[:n]
    return [records[k] for k in sorted(idx)]


class GraphDataset(torch.utils.data.Dataset):
    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, k):
        return self.records[k]


# ---------------------------------------------------------------- energy reference
def composition_matrix(records: list[dict]) -> np.ndarray:
    return np.stack([np.bincount(r["species"].numpy(), minlength=NUM_SPECIES) for r in records]).astype(np.float64)


def fit_energy_reference(train_records: list[dict]) -> torch.Tensor:
    """Least-squares per-species energies e_s with E ~ sum_s n_s e_s (train split only)."""
    A = composition_matrix(train_records)
    y = np.array([r["energy"] for r in train_records])
    e, *_ = np.linalg.lstsq(A, y, rcond=None)
    return torch.tensor(e, dtype=torch.float64)


def force_rms(train_records: list[dict]) -> float:
    f = torch.cat([r["forces"] for r in train_records])
    return float(f.pow(2).mean().sqrt())


# ---------------------------------------------------------------- batching
@dataclass
class Batch:
    pos: torch.Tensor  # [N,3]
    species: torch.Tensor  # [N]
    cell: torch.Tensor  # [B,3,3]
    edge_index: torch.Tensor  # [2,E]
    shifts: torch.Tensor  # [E,3]
    batch: torch.Tensor  # [N]
    natoms: torch.Tensor  # [B]
    energy: torch.Tensor | None = None  # [B]
    forces: torch.Tensor | None = None  # [N,3]
    virial: torch.Tensor | None = None  # [B,3,3]
    labels: list | None = None
    groups: list | None = None
    li3ps4: torch.Tensor | None = None  # [B] bool

    @property
    def num_graphs(self) -> int:
        return int(self.natoms.shape[0])

    def to(self, device, dtype=torch.float32) -> "Batch":
        def mv(x):
            if x is None or not torch.is_tensor(x):
                return x
            if x.is_floating_point():
                return x.to(device=device, dtype=dtype)
            return x.to(device)

        return Batch(**{k: mv(v) for k, v in self.__dict__.items()})


def collate(records: list[dict]) -> Batch:
    natoms = torch.tensor([r["natoms"] for r in records], dtype=torch.long)
    offsets = torch.cumsum(natoms, 0) - natoms
    edge_index = torch.cat([r["edge_index"].long() + o for r, o in zip(records, offsets)], dim=1)
    has_y = all("energy" in r for r in records)
    has_v = all("virial" in r for r in records)
    return Batch(
        pos=torch.cat([r["pos"] for r in records]),
        species=torch.cat([r["species"] for r in records]),
        cell=torch.stack([r["cell"] for r in records]),
        edge_index=edge_index,
        shifts=torch.cat([r["shifts"].long() for r in records]),
        batch=torch.repeat_interleave(torch.arange(len(records)), natoms),
        natoms=natoms,
        energy=torch.tensor([r["energy"] for r in records], dtype=torch.float64) if has_y else None,
        forces=torch.cat([r["forces"] for r in records]) if has_y else None,
        virial=torch.stack([r["virial"] for r in records]) if has_v else None,
        labels=[r["label"] for r in records],
        groups=[r["group"] for r in records],
        li3ps4=torch.tensor([r["li3ps4"] for r in records], dtype=torch.bool),
    )
