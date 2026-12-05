"""Periodic radius graphs.

Neighbour search runs in numpy (ASE's binned neighbour list) and returns
integer cell shifts.  Edge vectors are then rebuilt in torch from positions,
cell and shifts, so that autograd can differentiate the energy with respect to
both positions (forces) and cell/strain (stress).

Convention: edge (i -> j) with shift S has vector  r_ij = x_j - x_i + S @ cell.
edge_index[0] = i (centre / receiver), edge_index[1] = j (neighbour / sender).
"""
from __future__ import annotations

import numpy as np
import torch
from ase.neighborlist import primitive_neighbor_list


def neighbor_list(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc,
    cutoff: float,
    self_interaction: bool = False,
):
    """Return (edge_index [2, E] int64, shifts [E, 3] int64) for all pairs within cutoff.

    Includes periodic images of an atom itself (i == i with S != 0) when they are
    inside the cutoff, which matters for small cells.
    """
    positions = np.asarray(positions, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64)
    pbc = np.broadcast_to(np.asarray(pbc, dtype=bool), (3,))
    if len(positions) == 0:
        return np.zeros((2, 0), np.int64), np.zeros((0, 3), np.int64)
    i, j, S = primitive_neighbor_list(
        "ijS",
        pbc,
        cell,
        positions,
        cutoff,
        self_interaction=self_interaction,
        use_scaled_positions=False,
    )
    edge_index = np.stack([i, j]).astype(np.int64)
    return edge_index, S.astype(np.int64)


def edge_vectors(
    pos: torch.Tensor,
    cell: torch.Tensor,
    edge_index: torch.Tensor,
    shifts: torch.Tensor,
    batch: torch.Tensor,
) -> torch.Tensor:
    """r_ij = x_j - x_i + S @ cell[graph(i)].

    pos [N,3]; cell [B,3,3] (rows are lattice vectors); edge_index [2,E];
    shifts [E,3]; batch [N] graph id per atom.
    """
    i, j = edge_index[0], edge_index[1]
    edge_cell = cell[batch[i]]  # [E,3,3]
    offset = torch.einsum("ek,ekl->el", shifts.to(pos.dtype), edge_cell)
    return pos[j] - pos[i] + offset
