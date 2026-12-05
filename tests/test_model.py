import numpy as np
import pytest
import torch

from mlip.dataset import collate
from mlip.graph import neighbor_list
from mlip.models import SchNet

CUTOFF = 6.0


def make_model():
    torch.manual_seed(0)
    m = SchNet(cutoff=CUTOFF, hidden=32, num_filters=32, num_rbf=20, num_interactions=3).double()
    m.set_normalization(torch.tensor([-1.9, -5.4, -4.1]), 0.5)
    return m.eval()


def make_structure(seed=0, n=8):
    rng = np.random.default_rng(seed)
    cell = 6.5 * (np.eye(3) + 0.15 * rng.uniform(-1, 1, (3, 3)))
    frac = rng.uniform(0, 1, (n, 3))
    species = rng.integers(0, 3, n)
    return frac @ cell, species, cell


def batch_of(pos, species, cell):
    ei, S = neighbor_list(pos, cell, True, CUTOFF)
    rec = {
        "pos": torch.tensor(pos, dtype=torch.float64),
        "species": torch.tensor(species, dtype=torch.long),
        "cell": torch.tensor(cell, dtype=torch.float64),
        "edge_index": torch.tensor(ei),
        "shifts": torch.tensor(S),
        "natoms": len(pos),
        "label": "",
        "group": "",
        "li3ps4": False,
    }
    return collate([rec])


def predict(model, pos, species, cell, stress=False):
    out = model(batch_of(pos, species, cell), compute_forces=True, compute_stress=stress)
    return {k: v.detach().numpy() for k, v in out.items()}


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rotation_invariance(seed):
    model = make_model()
    pos, species, cell = make_structure(seed)
    R = random_rotation(np.random.default_rng(100 + seed))
    a = predict(model, pos, species, cell)
    b = predict(model, pos @ R.T, species, cell @ R.T)
    np.testing.assert_allclose(b["energy"], a["energy"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(b["forces"], a["forces"] @ R.T, rtol=0, atol=1e-10)


@pytest.mark.parametrize("seed", [0, 1])
def test_translation_invariance(seed):
    model = make_model()
    pos, species, cell = make_structure(seed)
    a = predict(model, pos, species, cell)
    t = np.array([1.3, -2.7, 0.45])
    b = predict(model, pos + t, species, cell)
    np.testing.assert_allclose(b["energy"], a["energy"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(b["forces"], a["forces"], rtol=0, atol=1e-10)
    # Wrapping atoms back into the cell is also a symmetry under PBC.
    frac = np.linalg.solve(cell.T, (pos + t).T).T % 1.0
    c = predict(model, frac @ cell, species, cell)
    np.testing.assert_allclose(c["energy"], a["energy"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(c["forces"], a["forces"], rtol=0, atol=1e-10)


def test_forces_match_finite_differences():
    model = make_model()
    pos, species, cell = make_structure(3)
    F = predict(model, pos, species, cell)["forces"]
    h = 1e-5
    F_fd = np.zeros_like(pos)
    for i in range(len(pos)):
        for k in range(3):
            p, m = pos.copy(), pos.copy()
            p[i, k] += h
            m[i, k] -= h
            Ep = predict(model, p, species, cell)["energy"][0]
            Em = predict(model, m, species, cell)["energy"][0]
            F_fd[i, k] = -(Ep - Em) / (2 * h)
    assert np.abs(F).max() > 1e-3  # non-trivial forces
    np.testing.assert_allclose(F, F_fd, rtol=1e-6, atol=1e-7)


def test_stress_matches_finite_differences():
    model = make_model()
    pos, species, cell = make_structure(4)
    stress = predict(model, pos, species, cell, stress=True)["stress"][0]
    vol = abs(np.linalg.det(cell))
    h = 1e-5
    s_fd = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            eps = np.zeros((3, 3))
            eps[a, b] = eps[b, a] = h if a == b else h / 2  # symmetric strain
            Ep = predict(model, pos @ (np.eye(3) + eps), species, cell @ (np.eye(3) + eps))["energy"][0]
            Em = predict(model, pos @ (np.eye(3) - eps), species, cell @ (np.eye(3) - eps))["energy"][0]
            s_fd[a, b] = (Ep - Em) / (2 * h) / vol
    np.testing.assert_allclose(stress, s_fd, rtol=1e-6, atol=1e-8)
