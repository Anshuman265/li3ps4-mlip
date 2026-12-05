"""Common interface: (positions, species, cell) -> energy; forces = -dE/dr and stress via autograd."""
from __future__ import annotations

import torch
from torch import nn

from ..graph import edge_vectors


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = torch.zeros((dim_size,) + src.shape[1:], dtype=src.dtype, device=src.device)
    return out.index_add_(0, index, src)


class PotentialModel(nn.Module):
    """Subclasses implement `atomic_outputs` (one scalar per atom, in normalised units).

    E = sum_i [ scale * y_i + e_ref[Z_i] ]
    """

    def __init__(self, num_species: int, cutoff: float):
        super().__init__()
        self.num_species = num_species
        self.cutoff = cutoff
        self.register_buffer("atomic_energies", torch.zeros(num_species, dtype=torch.float64))
        self.register_buffer("scale", torch.tensor(1.0, dtype=torch.float64))

    def set_normalization(self, atomic_energies: torch.Tensor, scale: float):
        self.atomic_energies.copy_(atomic_energies.to(self.atomic_energies))
        self.scale.fill_(float(scale))

    def atomic_outputs(self, species, edge_index, edge_vec, num_atoms) -> torch.Tensor:  # [N]
        raise NotImplementedError

    def forward(self, batch, compute_forces: bool = True, compute_stress: bool = False, create_graph: bool = False):
        pos = batch.pos
        cell = batch.cell
        B = batch.num_graphs
        dtype = pos.dtype

        wrt = []
        if compute_forces:
            pos = pos.detach().requires_grad_(True)
            wrt.append(pos)
        if compute_stress:
            # Symmetric strain eps applied as x -> x (I + eps), cell -> cell (I + eps).
            strain = torch.zeros((B, 3, 3), dtype=dtype, device=pos.device, requires_grad=True)
            wrt.append(strain)
            eps = 0.5 * (strain + strain.transpose(1, 2))
            pos_eff = pos + torch.einsum("ni,nij->nj", pos, eps[batch.batch])
            cell = cell + torch.bmm(cell, eps)
        else:
            pos_eff = pos

        vec = edge_vectors(pos_eff, cell, batch.edge_index, batch.shifts, batch.batch)
        y = self.atomic_outputs(batch.species, batch.edge_index, vec, pos.shape[0])
        e_atom = self.scale.to(dtype) * y + self.atomic_energies.to(dtype)[batch.species]
        energy = scatter_sum(e_atom, batch.batch, B)
        out = {"energy": energy}

        if wrt:
            grads = torch.autograd.grad(energy.sum(), wrt, create_graph=create_graph)
            if compute_forces:
                out["forces"] = -grads[0]
            if compute_stress:
                virial = -grads[-1]  # W = -dE/d eps
                volume = torch.linalg.det(batch.cell).abs()
                out["virial"] = virial
                out["stress"] = -virial / volume[:, None, None]  # ASE sign convention
        return out
