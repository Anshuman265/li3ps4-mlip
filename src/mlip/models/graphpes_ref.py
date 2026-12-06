"""Published LiPS-25 MACE models (graph-pes format) behind the same forward(batch) interface.

Reference bar only (not trained here). graph-pes pins e3nn==0.4.4, so this runs in its own
environment (`.venv-mace` locally, `mace_image` on Modal); graph_pes is imported lazily.
"""
from __future__ import annotations

import torch
from torch import nn

from ..dataset import ATOMIC_NUMBERS


class GraphPESModel(nn.Module):
    def __init__(self, path: str, cutoff: float = 6.0, num_species: int = 3, neighbours: str = "batch"):
        super().__init__()
        # "batch": reuse the batch's own neighbour list (e.g. MLIPCalculator's cutoff + skin Verlet list);
        # graph-pes trims edges to the model cutoff inside predict(), so this is exact.
        # "ase": rebuild the list with graph-pes/vesin at the model cutoff on every call (v1 behaviour).
        self.neighbours = neighbours
        from graph_pes.models import load_model

        self.path = path
        self.inner = load_model(path)
        self.cutoff = float(self.inner.cutoff)
        if abs(self.cutoff - cutoff) > 1e-6:
            raise ValueError(f"{path}: model cutoff {self.cutoff} != configured {cutoff}")
        self.num_species = num_species
        self.register_buffer("z_table", torch.tensor(ATOMIC_NUMBERS, dtype=torch.long))

    def _graph(self, batch):
        if self.neighbours == "ase":
            return self._graph_ase(batch)
        from graph_pes.atomic_graph import AtomicGraph, to_batch

        fdt = torch.get_default_dtype()
        Z = self.z_table[batch.species].cpu()
        pos, cell = batch.pos.detach().cpu().to(fdt), batch.cell.detach().cpu().to(fdt)
        ei, S = batch.edge_index.cpu(), batch.shifts.cpu()
        eb = batch.batch.cpu()[ei[0]]
        graphs, start = [], 0
        for b, nb in enumerate(batch.natoms.tolist()):
            m = eb == b
            e, s_ = ei[:, m] - start, S[m].to(fdt)
            R = pos[start : start + nb]
            d = (R[e[1]] + s_ @ cell[b] - R[e[0]]).norm(dim=-1)
            list_cutoff = max(self.cutoff, float(d.max()) + 1e-4) if d.numel() else self.cutoff
            graphs.append(AtomicGraph(
                Z=Z[start : start + nb], R=R, cell=cell[b], neighbour_list=e.long(), neighbour_cell_offsets=s_,
                properties={}, other={}, cutoff=list_cutoff, pbc=torch.ones(3, dtype=torch.bool),
            ))
            start += nb
        g = graphs[0] if len(graphs) == 1 else to_batch(graphs)
        return g.to(batch.pos.device)

    def _graph_ase(self, batch):
        from ase import Atoms
        from graph_pes.atomic_graph import AtomicGraph, to_batch

        Z = self.z_table[batch.species].cpu().numpy()
        pos = batch.pos.detach().cpu().double().numpy()
        cell = batch.cell.detach().cpu().double().numpy()
        n = batch.natoms.tolist()
        graphs, start = [], 0
        for b, nb in enumerate(n):
            atoms = Atoms(numbers=Z[start : start + nb], positions=pos[start : start + nb], cell=cell[b], pbc=True)
            graphs.append(AtomicGraph.from_ase(atoms, cutoff=self.cutoff))
            start += nb
        g = graphs[0] if len(graphs) == 1 else to_batch(graphs)
        return g.to(batch.pos.device)

    def forward(self, batch, compute_forces: bool = True, compute_stress: bool = False, create_graph: bool = False):
        g = self._graph(batch)
        props = ["energy"] + (["forces"] if compute_forces else []) + (["stress", "virial"] if compute_stress else [])
        pred = self.inner.predict(g, properties=props)
        dt = batch.pos.dtype
        out = {"energy": pred["energy"].reshape(-1).to(dt)}
        if compute_forces:
            out["forces"] = pred["forces"].to(dt)
        if compute_stress:
            out["stress"] = pred["stress"].reshape(-1, 3, 3).to(dt)
            out["virial"] = pred["virial"].reshape(-1, 3, 3).to(dt)
        return {k: v.detach() for k, v in out.items()}
