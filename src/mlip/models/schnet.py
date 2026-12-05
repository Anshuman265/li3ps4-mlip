"""SchNet-style invariant potential (Schuett et al. 2018), written from scratch."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .base import PotentialModel, scatter_sum


class ShiftedSoftplus(nn.Module):
    def forward(self, x):
        return F.softplus(x) - math.log(2.0)


class GaussianRBF(nn.Module):
    def __init__(self, cutoff: float, num_rbf: int):
        super().__init__()
        centers = torch.linspace(0.0, cutoff, num_rbf)
        self.register_buffer("centers", centers)
        self.coeff = -0.5 / float(centers[1] - centers[0]) ** 2

    def forward(self, d):
        return torch.exp(self.coeff * (d[:, None] - self.centers.to(d.dtype)) ** 2)


def cosine_cutoff(d, cutoff: float):
    return 0.5 * (torch.cos(math.pi * d / cutoff) + 1.0) * (d < cutoff).to(d.dtype)


class Interaction(nn.Module):
    """Continuous-filter convolution + atom-wise update with residual."""

    def __init__(self, hidden: int, num_rbf: int, num_filters: int):
        super().__init__()
        self.filter_net = nn.Sequential(
            nn.Linear(num_rbf, num_filters), ShiftedSoftplus(), nn.Linear(num_filters, num_filters)
        )
        self.in2f = nn.Linear(hidden, num_filters, bias=False)
        self.f2out = nn.Sequential(nn.Linear(num_filters, hidden), ShiftedSoftplus(), nn.Linear(hidden, hidden))

    def forward(self, x, rbf, fcut, edge_index):
        i, j = edge_index[0], edge_index[1]
        W = self.filter_net(rbf) * fcut[:, None]
        msg = self.in2f(x)[j] * W
        agg = scatter_sum(msg, i, x.shape[0])
        return x + self.f2out(agg)


class SchNet(PotentialModel):
    def __init__(
        self,
        num_species: int = 3,
        cutoff: float = 6.0,
        hidden: int = 128,
        num_filters: int = 128,
        num_rbf: int = 50,
        num_interactions: int = 3,
    ):
        super().__init__(num_species, cutoff)
        self.embedding = nn.Embedding(num_species, hidden)
        self.rbf = GaussianRBF(cutoff, num_rbf)
        self.interactions = nn.ModuleList(
            [Interaction(hidden, num_rbf, num_filters) for _ in range(num_interactions)]
        )
        self.readout = nn.Sequential(nn.Linear(hidden, hidden // 2), ShiftedSoftplus(), nn.Linear(hidden // 2, 1))

    def atomic_outputs(self, species, edge_index, edge_vec, num_atoms):
        d = edge_vec.norm(dim=-1)
        rbf = self.rbf(d)
        fcut = cosine_cutoff(d, self.cutoff)
        x = self.embedding(species).to(edge_vec.dtype)
        for block in self.interactions:
            x = block(x, rbf, fcut, edge_index)
        return self.readout(x).squeeze(-1)
