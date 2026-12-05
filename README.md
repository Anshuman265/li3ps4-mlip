# li3ps4-mlip

Does lower force error make a machine-learned interatomic potential (MLIP) better at molecular dynamics?
This project trains two graph-network potentials from scratch on the LiPS-25 Li–P–S dataset (PBEsol DFT),
a SchNet-style invariant model and a NequIP-style E(3)-equivariant model (e3nn, l_max = 1). It compares
them with a published LiPS-25 MACE model on static errors and on β-Li3PS4 MD: stability, energy
conservation, structure, Li diffusion and activation energy, and PS4 rotation. The Li activation energy is
checked against a PBEsol reference (Gigli et al., Chem. Mater. 2024, 36, 1482).

## Headline

For these three models, lower force error did **not** give better MD. On the Li3PS4 test frames the force
MAE ranks MACE (74) < NequIP (139) < SchNet (162 meV/Å), but the error in the β-Li3PS4 Li activation energy
against the PBEsol reference (0.29 eV) ranks SchNet (−0.14 eV) ≈ MACE (+0.16 eV) ≪ NequIP (+0.66 eV).
All three ran stably for 55 ps at 600–800 K with negligible NVE drift and near-identical RDFs; they differ in the
barrier-controlled dynamics (Li hopping, PS4 rotation), which the static errors did not predict. With three models
and one seed each, this is a counter-example to "lower force MAE ⇒ better MD", not a measured trend.

## Results

Test-set errors (LiPS-25 test split), LiPS-25 tasks 1–2, and β-Li3PS4 MD. Ea is fitted on the measured
mean temperature; the PBEsol reference is Gigli et al. 2024 (Nernst–Einstein, 600–800 K).

| model | Li3PS4 F MAE (meV/Å) | overall F MAE (meV/Å) | Task 1 RMSE(E_f) (meV/atom) | Task 2 F RMSE (meV/Å) | D_Li 700 K (cm²/s) | Ea (eV) | Ea − ref (eV) | PS4 C2(max lag), 700 K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SchNet | 162.0 | 133.1 | 33.5 | 303.9 | 3.54e-05 | 0.154 ± 0.037 | -0.140 | 0.37 |
| NequIP (l=1) | 139.2 | 121.1 | 23.7 | 235.5 | 9.92e-06 | 0.953 ± 0.066 | +0.660 | 0.89 |
| MACE (published, ref.) | 74.0 | 70.9 | 13.3 | 146.6 | 1.68e-05 | 0.457 ± 0.027 | +0.163 | 0.88 |
| **PBEsol reference** (Gigli et al. 2024) | – | – | – | – | 2.33e-05 | 0.294 ± 0.003 | 0 | – |

LiPS-25 tasks 1–2 (static: formation energies of 10 DFT-relaxed crystals; errors along the Li7P3S11
melt-quench trajectory):

| model | Task 1 RMSE(E_f) (meV/atom) | Task 2 E MAE (meV/atom) | Task 2 F RMSE (meV/Å) |
|---|---:|---:|---:|
| SchNet | 33.50 | 28.94 | 303.9 |
| NequIP (l=1) | 23.73 | 17.63 | 235.5 |
| MACE (published, ref.) | 13.28 | 3.27 | 146.6 |

Ea robustness: NequIP's Li barely moves at 600 K (MSD 2.1 Å² over 25 ps, less than one hop), so its
600 K point is poorly sampled; without it NequIP's Ea is still 0.77 eV.

| model | Ea, 3 points (eV) | Ea, 700-800 K only (eV) | Li MSD at max lag, 600 K (Å²) |
|---|---:|---:|---:|
| SchNet | 0.154 | 0.234 | 41.8 |
| NequIP (l=1) | 0.953 | 0.771 | 2.1 |
| MACE (published, ref.) | 0.457 | 0.394 | 8.7 |

Full per-model tables: [results/summary.md](results/summary.md). Raw outputs: `results/<run>/` (test-set
metrics and predictions, tasks 1–2, MD analysis and curves) and `results/reference/`.

| | |
|---|---|
| ![force MAE vs Ea error](results/figures/a_force_mae_vs_ea_error.png) | ![Arrhenius](results/figures/b_arrhenius.png) |
| ![RDFs](results/figures/c_rdf_LiS_PS_700K.png) | ![PS4 C2](results/figures/d_ps4_C2_700K.png) |

## What is in the repo

```
src/mlip/
  graph.py, dataset.py        periodic 6 Å radius graphs, LiPS-25 extxyz -> tensors, per-species energy reference (train only)
  models/                     base.py (E -> forces = -dE/dr, stress via strain), schnet.py, nequip.py,
                              graphpes_ref.py (published MACE via graph-pes)
  train.py                    energy-per-atom + force MSE, ReduceLROnPlateau, best.pt by validation loss
  evaluate.py                 test-set E/F MAE/RMSE overall, per label group, Li3PS4 subset
  calculator.py, md.py        ASE calculator (Verlet skin) and the MD protocol with stability stop
  analysis/                   RDFs, MSD -> D(T) -> Ea, PS4 C1/C2, tasks 1-2, PBEsol reference, summary + figures
configs/                      schnet.yaml, nequip.yaml, mace_ref.yaml (+ schnet_smoke.yaml for CPU tests)
modal_app.py                  Modal image(s), Volume `lips-mlip`, GPU functions with hard timeouts
tests/                        invariance/equivariance, finite-difference forces and stress, PBC neighbours, MD/analysis
```

## Reproduce

Local (CPU) setup and tests:
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt matplotlib && .venv/bin/pip install -e .
.venv/bin/python -m pytest -q
```
The published MACE model needs graph-pes, which pins `e3nn==0.4.4`, so it has its own environment
(`.venv-mace` locally with `torch graph-pes ase pyyaml` and `pip install -e .`, and `mace_image` on Modal).

Modal (everything reads and writes Volume `lips-mlip`):
```
modal run modal_app.py::download_data                                   # LiPS-25 data/ + benchmarking/ (sparse checkout)
modal run --detach modal_app.py::train --config configs/schnet.yaml     # A100-40GB, 1 h hard cap
modal run --detach modal_app.py::train --config configs/nequip.yaml     # A100-40GB, 3 h hard cap
modal run modal_app.py::evaluate --config configs/<run>.yaml            # T4: test-set tables -> results/<run>/
modal run modal_app.py::tasks --config configs/<run>.yaml               # T4: LiPS-25 tasks 1-2 (static)
modal run --detach modal_app.py::md --config configs/<run>.yaml         # T4 x3: 600/700/800 K in parallel + analysis
modal run modal_app.py::reference                                       # CPU: Gigli et al. archive -> Volume
```
`<run>` is `schnet`, `nequip` or `mace_ref`. Then copy `md/<run>/{analysis.json,curves.npz}` from the
Volume into `results/<run>/md/` (`modal volume get lips-mlip md/<run>/analysis.json results/<run>/md/`)
and rebuild the summary and figures with `.venv/bin/python -m mlip.analysis.summarize`.

## Methods in brief

- **Data:** LiPS-25 train/val/test 10,018 / 1,251 / 1,256 frames. Errors are reported per label group
  (Crystalline, AIMD, iter, RHS, Supercell, dimers) and for the Li3PS4 subset: frames labelled
  `*li3ps4*` (a Li48P16S63 cell, i.e. Li3PS4 with one S vacancy) plus crystalline frames with Li3PS4
  stoichiometry or the same cell.
- **Models:** SchNet (128 features, 3 interactions, 50 Gaussians, cosine cutoff) and NequIP-style
  (64 × 0e + 64 × 1o, 2 layers, Bessel basis with polynomial envelope), both 6 Å, one seed each.
  MACE: the published LiPS-25 cutoff-sweep model at 6 Å, repeat 1 (`model_mace_cutoff_6_1.pt`).
- **MD:** β-Li3PS4. LiPS-25 train has no 128-atom β cell, so the lowest-energy 32-atom Pnma
  Li12P4S16 train frame (index 3410) is replicated 2 × 2 × 1 → 128 atoms, 12.2 × 16.0 × 13.1 Å.
  Langevin NVT (friction 1 ps⁻¹), 1 fs, 5 ps equilibration + 50 ps production at 600, 700 and 800 K.
  10 ps NVE at 700 K from the equilibrated state for drift. Runs stop if any distance < 1.0 Å or
  T > 3 × target.
- **Diffusion:** multiple-origin Li MSD (centre of mass removed), D from a linear fit over 20–80 % of
  the lag window (max lag 25 ps). Ea from an Arrhenius fit on the *measured* mean production temperature.
- **PS4 rotation:** P→S unit vectors, C2(t) = ⟨P2(u(0)·u(t))⟩; C2 at the maximum lag (25 ps) is reported,
  because C2 has not decayed to zero within the window for every model.
- **PBEsol reference:** Gigli et al. 2024, Materials Cloud doi:10.24435/materialscloud:qy-gv, Fig. 8 data
  for MD started in β-Li3PS4 with their PBEsol-trained potential. The Nernst–Einstein conductivity
  σ_NE = n e² D / (k_B T) gives Ea from ln(σT) vs 1/T over 600–800 K (9 points) independently of n.
  D(T) uses n_Li of our cell. Green–Kubo Ea is listed for comparison.

## Limits

- 128-atom cell, 50 ps production, 3 temperatures, one training seed per model: Ea carries a fit
  error of ±0.03–0.04 eV, and finite-size and sampling effects are not quantified.
- MACE here is the from-scratch 6 Å model of the LiPS-25 cutoff sweep, used as a reference bar,
  not a tuned production model. It runs under graph-pes 1.0.2 though it was saved with 0.0.25.
- The PBEsol reference is itself MLIP-driven MD (Gigli et al.'s PBEsol potential, larger cells), not
  direct DFT-MD. Its β runs may partly transform at higher T; the fit uses 600–800 K only.
- MACE production runs sat 10–20 K below target temperature (SchNet within 1 K, NequIP within 15 K). The
  Arrhenius fits use measured temperatures for that reason; the cause was not investigated.
- NequIP's 600 K diffusion coefficient rests on less than one Li hop per atom in 25 ps; D at the lowest
  temperature is the least certain point for every model (see the robustness table).
- NequIP stopped at its 2.8 h time limit (epoch 446, learning rate 1.6e-5), and SchNet stopped when its
  learning rate reached 1e-6 (epoch 184); neither was tuned, and one seed cannot separate architecture from training.
- LiPS-25 tasks 3–4 and the α/γ phases were dropped for budget; tasks 1–2 are static (no MLIP relaxation).
