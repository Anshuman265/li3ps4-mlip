"""ASE calculator for any registered model (forward(batch) -> energy, forces[, stress]).

Uses a Verlet skin: the neighbour list is built with cutoff + skin and reused until some atom
has moved more than skin/2. Edges beyond the cutoff contribute exactly zero in our models
(cutoff envelopes multiply every filter), so reusing the padded list is exact.
"""
from __future__ import annotations

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes

from .dataset import Z_TO_INDEX, collate
from .graph import neighbor_list


class MLIPCalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, model, cutoff: float, device="cpu", dtype=torch.float32, skin: float = 1.0, **kw):
        super().__init__(**kw)
        self.model = model.eval()
        self.cutoff = float(cutoff)
        self.device = torch.device(device)
        self.dtype = dtype
        self.skin = float(skin)
        self._ref_pos = None
        self._ref_cell = None
        self._graph = None
        self.n_rebuilds = 0

    def _needs_rebuild(self, atoms) -> bool:
        if self._graph is None or len(atoms) != len(self._ref_pos):
            return True
        if not np.allclose(atoms.cell.array, self._ref_cell):
            return True
        disp = np.linalg.norm(atoms.positions - self._ref_pos, axis=1).max()
        return disp > 0.5 * self.skin

    def _build(self, atoms):
        ei, S = neighbor_list(atoms.positions, atoms.cell.array, atoms.pbc, self.cutoff + self.skin)
        self._graph = (ei, S)
        self._ref_pos = atoms.positions.copy()
        self._ref_cell = atoms.cell.array.copy()
        self._species = torch.tensor([Z_TO_INDEX[int(z)] for z in atoms.numbers], dtype=torch.long)
        self.n_rebuilds += 1

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        if self._needs_rebuild(atoms):
            self._build(atoms)
        ei, S = self._graph
        pos, cell = atoms.positions, atoms.cell.array
        vec = pos[ei[1]] - pos[ei[0]] + S @ cell
        d = np.linalg.norm(vec, axis=1)
        rec = {
            "pos": torch.tensor(pos, dtype=torch.float64),
            "species": self._species,
            "cell": torch.tensor(cell, dtype=torch.float64),
            "edge_index": torch.from_numpy(ei),
            "shifts": torch.from_numpy(S),
            "natoms": len(atoms),
            "label": "",
            "group": "",
            "li3ps4": False,
        }
        batch = collate([rec]).to(self.device, self.dtype)
        want_stress = "stress" in properties
        out = self.model(batch, compute_forces=True, compute_stress=want_stress)
        e = float(out["energy"].detach().double().cpu()[0])
        self.results["energy"] = e
        self.results["free_energy"] = e
        self.results["forces"] = out["forces"].detach().double().cpu().numpy()
        if want_stress:
            s = out["stress"].detach().double().cpu().numpy()[0]
            self.results["stress"] = s.flat[[0, 4, 8, 5, 2, 1]]  # Voigt xx yy zz yz xz xy
        self.results["min_dist"] = float(d.min()) if d.size else np.inf
