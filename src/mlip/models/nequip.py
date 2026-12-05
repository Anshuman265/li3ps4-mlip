"""NequIP-style E(3)-equivariant potential built on e3nn (Batzner et al. 2022).

Node features are Cx0e + Cx1o (l_max = 1). Each interaction layer:
    self-connection  = FCTP(h_i, onehot(Z_i))
    message_ij       = TP_uvu(Linear(h_j), Y(r_ij); w = MLP(Bessel(r_ij) * u(r_ij)))
    h_i'             = Gate(Linear(sum_j message_ij / sqrt(avg_num_neighbors))) + self-connection
Readout: Linear -> 16x0e -> Linear -> 1x0e per atom.
"""
from __future__ import annotations

import math

import torch
from e3nn import nn as enn
from e3nn import o3
from torch import nn

from .base import PotentialModel, scatter_sum


class BesselBasis(nn.Module):
    def __init__(self, cutoff: float, num_basis: int = 8):
        super().__init__()
        self.cutoff = cutoff
        self.register_buffer("freqs", torch.arange(1, num_basis + 1) * math.pi / cutoff)
        self.prefactor = 2.0 / cutoff

    def forward(self, r):
        return self.prefactor * torch.sin(self.freqs.to(r.dtype) * r[:, None]) / r[:, None]


def polynomial_cutoff(r, cutoff: float, p: int = 6):
    x = r / cutoff
    out = (
        1.0
        - 0.5 * (p + 1) * (p + 2) * x**p
        + p * (p + 2) * x ** (p + 1)
        - 0.5 * p * (p + 1) * x ** (p + 2)
    )
    return out * (x < 1.0).to(r.dtype)


class Interaction(nn.Module):
    def __init__(self, irreps_in, irreps_hidden, irreps_sh, irreps_species, num_basis, radial_hidden, avg_num_neighbors):
        super().__init__()
        self.avg_num_neighbors = avg_num_neighbors
        irreps_in, irreps_hidden = o3.Irreps(irreps_in), o3.Irreps(irreps_hidden)

        # Gate: scalars (silu) + gates (sigmoid) acting on the l>0 irreps of the hidden space.
        scalars = o3.Irreps([(m, ir) for m, ir in irreps_hidden if ir.l == 0])
        gated = o3.Irreps([(m, ir) for m, ir in irreps_hidden if ir.l > 0])
        gates = o3.Irreps([(m, "0e") for m, _ in gated])
        self.gate = enn.Gate(scalars, [torch.nn.functional.silu], gates, [torch.sigmoid], gated)
        irreps_out = self.gate.irreps_out

        self.self_connection = o3.FullyConnectedTensorProduct(irreps_in, irreps_species, irreps_out)
        self.linear_1 = o3.Linear(irreps_in, irreps_in)

        # uvu tensor product restricted to outputs present in the gate input.
        targets = {ir for _, ir in self.gate.irreps_in}
        mid, instr = [], []
        for i, (mul, ir_in) in enumerate(irreps_in):
            for j, (_, ir_sh) in enumerate(irreps_sh):
                for ir_out in ir_in * ir_sh:
                    if ir_out in targets:
                        instr.append((i, j, len(mid), "uvu", True))
                        mid.append((mul, ir_out))
        mid = o3.Irreps(mid)
        mid_sorted, perm, _ = mid.sort()
        instr = [(a, b, perm[c], m, t) for a, b, c, m, t in instr]
        self.tp = o3.TensorProduct(irreps_in, irreps_sh, mid_sorted, instr, shared_weights=False, internal_weights=False)
        self.radial = enn.FullyConnectedNet([num_basis, radial_hidden, radial_hidden, self.tp.weight_numel], torch.nn.functional.silu)
        self.linear_2 = o3.Linear(mid_sorted.simplify(), self.gate.irreps_in)
        self.irreps_out = irreps_out

    def forward(self, h, species_onehot, sh, edge_feats, edge_index):
        i, j = edge_index[0], edge_index[1]
        sc = self.self_connection(h, species_onehot)
        w = self.radial(edge_feats)
        msg = self.tp(self.linear_1(h)[j], sh, w)
        agg = scatter_sum(msg, i, h.shape[0]) / math.sqrt(self.avg_num_neighbors)
        return self.gate(self.linear_2(agg)) + sc


class NequIP(PotentialModel):
    def __init__(
        self,
        num_species: int = 3,
        cutoff: float = 6.0,
        channels: int = 32,
        lmax: int = 1,
        num_layers: int = 2,
        num_basis: int = 8,
        radial_hidden: int = 64,
        avg_num_neighbors: float = 50.0,
    ):
        super().__init__(num_species, cutoff)
        self.irreps_species = o3.Irreps(f"{num_species}x0e")
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax)
        hidden = o3.Irreps(
            "+".join(f"{channels}x{l}{'e' if l % 2 == 0 else 'o'}" for l in range(lmax + 1))
        )
        self.sh = o3.SphericalHarmonics(self.irreps_sh, normalize=True, normalization="component")
        self.basis = BesselBasis(cutoff, num_basis)
        self.embed = o3.Linear(self.irreps_species, o3.Irreps(f"{channels}x0e"))

        layers, irreps = [], o3.Irreps(f"{channels}x0e")
        for _ in range(num_layers):
            layer = Interaction(irreps, hidden, self.irreps_sh, self.irreps_species, num_basis, radial_hidden, avg_num_neighbors)
            layers.append(layer)
            irreps = layer.irreps_out
        self.layers = nn.ModuleList(layers)
        self.readout = nn.Sequential(o3.Linear(irreps, "16x0e"), o3.Linear("16x0e", "1x0e"))

    def node_features(self, species, edge_index, edge_vec):
        """Equivariant node features after the last layer (irreps self.layers[-1].irreps_out)."""
        r = edge_vec.norm(dim=-1)
        sh = self.sh(edge_vec)
        edge_feats = self.basis(r) * polynomial_cutoff(r, self.cutoff)[:, None]
        onehot = torch.nn.functional.one_hot(species, self.num_species).to(edge_vec.dtype)
        h = self.embed(onehot)
        for layer in self.layers:
            h = layer(h, onehot, sh, edge_feats, edge_index)
        return h

    def atomic_outputs(self, species, edge_index, edge_vec, num_atoms):
        return self.readout(self.node_features(species, edge_index, edge_vec)).squeeze(-1)
