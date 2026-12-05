import itertools
import math

import numpy as np
import pytest

from mlip.graph import neighbor_list


def brute_force(pos, cell, cutoff):
    """Reference: enumerate enough image shifts explicitly."""
    vol = abs(np.linalg.det(cell))
    heights = [vol / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])) for k in range(3)]
    n = [math.ceil(cutoff / h) + 1 for h in heights]
    out = set()
    for S in itertools.product(*[range(-m, m + 1) for m in n]):
        off = np.array(S) @ cell
        for i in range(len(pos)):
            for j in range(len(pos)):
                d = np.linalg.norm(pos[j] - pos[i] + off)
                if 1e-8 < d < cutoff:
                    out.add((i, j) + tuple(S))
    return out


def as_set(edge_index, shifts):
    return {(int(i), int(j)) + tuple(int(s) for s in S) for (i, j), S in zip(edge_index.T, shifts)}


def test_simple_cubic_single_atom():
    # One atom, a = 3 A, cutoff 3.5 A: exactly the 6 face neighbours, all periodic self-images.
    ei, S = neighbor_list(np.zeros((1, 3)), 3.0 * np.eye(3), True, 3.5)
    assert ei.shape[1] == 6
    assert (ei == 0).all()
    assert sorted(map(tuple, S)) == sorted(
        [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    )


def test_pair_across_boundary():
    pos = np.array([[0.1, 5.0, 5.0], [9.9, 5.0, 5.0]])
    ei, S = neighbor_list(pos, 10.0 * np.eye(3), True, 1.0)
    edges = as_set(ei, S)
    assert edges == {(0, 1, -1, 0, 0), (1, 0, 1, 0, 0)}
    # Without PBC the two atoms are 9.8 A apart: no edges.
    ei, _ = neighbor_list(pos, 10.0 * np.eye(3), False, 1.0)
    assert ei.shape[1] == 0


@pytest.mark.parametrize("seed,scale", [(0, 7.0), (1, 4.0), (2, 2.5)])
def test_triclinic_matches_brute_force(seed, scale):
    # scale 2.5 gives cell heights well below the 6 A cutoff -> many images, incl. self-images.
    rng = np.random.default_rng(seed)
    cell = scale * (np.eye(3) + 0.3 * rng.uniform(-1, 1, (3, 3)))
    pos = rng.uniform(0, 1, (5, 3)) @ cell
    ei, S = neighbor_list(pos, cell, True, 6.0)
    ref = brute_force(pos, cell, 6.0)
    assert as_set(ei, S) == ref
    assert ei.shape[1] == len(ref)  # no duplicates
    # every edge length below cutoff
    d = np.linalg.norm(pos[ei[1]] - pos[ei[0]] + S @ cell, axis=1)
    assert (d < 6.0).all()
