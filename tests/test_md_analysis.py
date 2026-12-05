import numpy as np
import pytest
import torch
from ase import Atoms

from mlip.analysis.benchmarks import formation_energies
from mlip.analysis.dynamics import KB_EV, arrhenius, diffusion_coefficient, msd, orientation_acf, ps4_vectors
from mlip.analysis.structure import partial_rdfs
from mlip.calculator import MLIPCalculator
from mlip.models import SchNet


def test_calculator_skin_matches_fresh_neighbour_list():
    torch.manual_seed(0)
    model = SchNet(hidden=16, num_filters=16, num_rbf=10).double()
    rng = np.random.default_rng(0)
    cell = 7.0 * np.eye(3)
    atoms = Atoms(numbers=rng.choice([3, 15, 16], 12), positions=rng.uniform(0, 7, (12, 3)), cell=cell, pbc=True)
    calc_skin = MLIPCalculator(model, 6.0, dtype=torch.float64, skin=1.0)
    atoms.calc = calc_skin
    atoms.get_forces()
    atoms.positions += rng.normal(scale=0.15, size=atoms.positions.shape)  # < skin/2 -> list reused
    f_skin = atoms.get_forces().copy()
    assert calc_skin.n_rebuilds == 1
    fresh = atoms.copy()
    fresh.calc = MLIPCalculator(model, 6.0, dtype=torch.float64, skin=0.0)
    np.testing.assert_allclose(f_skin, fresh.get_forces(), atol=1e-10)
    np.testing.assert_allclose(atoms.get_potential_energy(), fresh.get_potential_energy(), atol=1e-10)


def test_msd_and_diffusion_of_random_walk():
    rng = np.random.default_rng(1)
    D_true, dt = 0.05, 0.01  # A^2/ps, ps
    steps = rng.normal(scale=np.sqrt(2 * D_true * dt), size=(4000, 200, 3))
    x = np.cumsum(steps, axis=0)
    m = msd(x, np.ones(200, bool), max_lag=400, origin_stride=5, remove_com=False)
    D = diffusion_coefficient(dt * np.arange(401), m)
    assert D["D_A2_ps"] == pytest.approx(D_true, rel=0.1)
    assert D["D_cm2_s"] == pytest.approx(D["D_A2_ps"] * 1e-4)


def test_arrhenius_recovers_activation_energy():
    T = np.array([600.0, 700.0, 800.0])
    D = 1e-3 * np.exp(-0.3 / (KB_EV * T))
    fit = arrhenius(T, D)
    assert fit["Ea_eV"] == pytest.approx(0.3, rel=1e-8)
    assert fit["D0_cm2_s"] == pytest.approx(1e-3, rel=1e-6)


def test_orientation_acf_static_and_random():
    rng = np.random.default_rng(2)
    u = rng.normal(size=(1, 50, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    c1, c2 = orientation_acf(np.repeat(u, 20, axis=0))
    np.testing.assert_allclose(c1, 1.0)
    np.testing.assert_allclose(c2, 1.0)
    v = rng.normal(size=(200, 2000, 3))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    c1, c2 = orientation_acf(v, max_lag=5)
    assert abs(c1[1:]).max() < 0.02 and abs(c2[1:]).max() < 0.02


def test_ps4_vectors_follow_rigid_unit_across_boundary():
    cell = 10.0 * np.eye(3)
    tet = 2.05 / np.sqrt(3) * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    p = np.array([0.5, 5.0, 5.0])  # S atoms of this unit wrap across x = 0
    pos0 = np.vstack([p, (p + tet) % 10.0])
    numbers = np.array([15, 16, 16, 16, 16])
    traj = np.stack([pos0 + np.array([0.01 * k, 0, 0]) for k in range(5)])
    u, rmax = ps4_vectors(traj, numbers, cell)
    assert rmax == pytest.approx(2.05, abs=1e-6)
    np.testing.assert_allclose(u[-1], u[0], atol=1e-12)


def test_rdf_of_ideal_gas_is_one():
    rng = np.random.default_rng(3)
    cell = 20.0 * np.eye(3)
    n = 600
    numbers = rng.choice([3, 15, 16], n)
    pos = rng.uniform(0, 20.0, (3, n, 3))
    g = partial_rdfs(pos, numbers, cell, pairs=(("Li", "S"),), r_max=8.0, dr=0.5)
    assert np.mean(g["Li-S"][6:]) == pytest.approx(1.0, abs=0.05)


def test_formation_energies_end_members_zero():
    natoms = [28, 20, 26, 42, 16, 32, 16, 28, 56, 12]
    E = [-4.0 * n for n in natoms]
    ef = formation_energies(E, natoms)
    assert ef[0] == pytest.approx(0.0) and ef[9] == pytest.approx(0.0)
