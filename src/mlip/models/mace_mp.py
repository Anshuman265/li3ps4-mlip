"""mace-torch models (MACE-MP-0 medium and fine-tunes of it) behind the same forward(batch) interface.

mace-torch pins its own e3nn, so this runs in its own environment (`.venv-mp` locally, `mp_image`
on Modal); mace is imported lazily. The batch's own neighbour list is passed straight to MACE, so
MLIPCalculator's Verlet list (cutoff + skin) is reused between rebuilds. This is exact because MACE's
radial envelope is multiplied by (r < r_max): padded edges contribute zero.
"""
from __future__ import annotations

import torch
from torch import nn

from ..dataset import ATOMIC_NUMBERS


class MACEMPModel(nn.Module):
    def __init__(self, path: str, cutoff: float = 6.0, num_species: int = 3):
        super().__init__()
        import mace  # noqa: F401  (registers the classes needed to unpickle)

        self.path = path
        # Models saved on a GPU embed e3nn TorchScript blobs whose torch.jit.load ignores torch.load's
        # map_location; force CPU for those too, so a GPU-trained model also loads on a CPU-only machine.
        jit_load = torch.jit.load
        torch.jit.load = lambda f, map_location=None, **kw: jit_load(f, map_location="cpu", **kw)
        try:
            self.inner = torch.load(path, map_location="cpu", weights_only=False)
        finally:
            torch.jit.load = jit_load
        self.cutoff = float(self.inner.r_max)
        if abs(self.cutoff - cutoff) > 1e-6:
            raise ValueError(f"{path}: model r_max {self.cutoff} != configured {cutoff}")
        self.num_species = num_species
        zs = [int(z) for z in self.inner.atomic_numbers]
        # our species index -> column of MACE's one-hot node attributes
        self.register_buffer("col", torch.tensor([zs.index(z) for z in ATOMIC_NUMBERS], dtype=torch.long))
        self.n_elements = len(zs)
        for p in self.inner.parameters():
            p.requires_grad_(False)

    def forward(self, batch, compute_forces: bool = True, compute_stress: bool = False, create_graph: bool = False):
        dt = batch.pos.dtype
        n_graphs = int(batch.natoms.numel())
        node_attrs = torch.nn.functional.one_hot(self.col[batch.species], self.n_elements).to(dt)
        ei = batch.edge_index.long()
        unit = batch.shifts.to(dt)
        cell = batch.cell.to(dt)  # [B, 3, 3]
        shifts = torch.einsum("ek,ekl->el", unit, cell[batch.batch[ei[0]]])
        ptr = torch.zeros(n_graphs + 1, dtype=torch.long, device=batch.pos.device)
        ptr[1:] = torch.cumsum(batch.natoms.long(), 0)
        data = {
            "positions": batch.pos.detach().clone(),
            "node_attrs": node_attrs,
            "edge_index": ei,
            "shifts": shifts,
            "unit_shifts": unit,
            "cell": cell.reshape(-1, 3),
            "batch": batch.batch.long(),
            "ptr": ptr,
            "head": torch.zeros(n_graphs, dtype=torch.long, device=batch.pos.device),
            "weight": torch.ones(n_graphs, dtype=dt, device=batch.pos.device),
        }
        out = self.inner(data, training=False, compute_force=compute_forces, compute_stress=compute_stress,
                         compute_virials=compute_stress)
        res = {"energy": out["energy"].reshape(-1).detach()}
        if compute_forces:
            res["forces"] = out["forces"].detach()
        if compute_stress:
            res["stress"] = out["stress"].reshape(-1, 3, 3).detach()
            res["virial"] = out["virials"].reshape(-1, 3, 3).detach()
        return res
