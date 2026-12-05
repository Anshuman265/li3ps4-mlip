"""Partial radial distribution functions from a saved trajectory (traj.npz)."""
from __future__ import annotations

import numpy as np

from ..graph import neighbor_list

PAIRS = (("Li", "S"), ("P", "S"), ("Li", "Li"))
SYMBOL_Z = {"Li": 3, "P": 15, "S": 16}


def max_rdf_radius(cell: np.ndarray) -> float:
    vol = abs(np.linalg.det(cell))
    heights = [vol / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])) for k in range(3)]
    return 0.5 * min(heights)


def partial_rdfs(positions, numbers, cell, pairs=PAIRS, r_max=None, dr=0.02, stride=1) -> dict:
    """g_ab(r) averaged over frames[::stride].

    g_ab(r) = V / (N_a N_b) * <sum_{i in a, j in b, j != i} delta(r - r_ij)> / (4 pi r^2 dr)
    """
    cell = np.asarray(cell)
    r_max = r_max or max_rdf_radius(cell)
    edges = np.arange(0.0, r_max + dr, dr)
    centres = 0.5 * (edges[1:] + edges[:-1])
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    vol = abs(np.linalg.det(cell))
    frames = positions[::stride]
    hist = {p: np.zeros(len(centres)) for p in pairs}
    for pos in frames:
        ei, S = neighbor_list(pos.astype(np.float64), cell, True, r_max)
        d = np.linalg.norm(pos[ei[1]] - pos[ei[0]] + S @ cell, axis=1)
        zi, zj = numbers[ei[0]], numbers[ei[1]]
        for a, b in pairs:
            m = (zi == SYMBOL_Z[a]) & (zj == SYMBOL_Z[b])
            hist[(a, b)] += np.histogram(d[m], bins=edges)[0]
    out = {"r": centres}
    for a, b in pairs:
        na, nb = (numbers == SYMBOL_Z[a]).sum(), (numbers == SYMBOL_Z[b]).sum()
        out[f"{a}-{b}"] = hist[(a, b)] / (len(frames) * na * nb / vol * shell)
    return out


def first_peak(r, g, r_lo=1.0):
    m = r > r_lo
    k = np.argmax(g[m])
    return float(r[m][k]), float(g[m][k])
