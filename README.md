# li3ps4-mlip

Does lower force error make a machine-learned interatomic potential (MLIP) better at molecular dynamics?
This project trains two graph-network potentials from scratch on the LiPS-25 Li–P–S dataset (PBEsol DFT),
a SchNet-style invariant model and a NequIP-style E(3)-equivariant model (e3nn, l_max = 1). It compares
them with a published LiPS-25 MACE model on static errors and on β-Li3PS4 MD: stability, energy
conservation, structure, Li diffusion and activation energy, and PS4 rotation. The Li activation energy is
checked against a PBEsol reference (Gigli et al., Chem. Mater. 2024, 36, 1482).

## Headline (v2: converged NequIP, 3 MD seeds per model and temperature)

**Lower force error did not order the MD results among the two from-scratch models, and one MD seed was not
enough to rank any of them.** On the Li3PS4 test frames the force MAE ranks MACE (74) < NequIP (139) <
SchNet (162 meV/Å). Against the PBEsol reference activation energy (0.294 eV) the three-seed Ea gives:

- MACE: +0.03 ± 0.12 eV, agreeing within its seed spread.
- SchNet: −0.11 ± 0.03 eV.
- NequIP: +0.32 ± 0.15 eV.

NequIP is clearly worse than SchNet despite the lower force MAE (Welch t ≈ 4.9). SchNet and MACE cannot be
separated with three seeds (t ≈ 2.0).

Two v1 conclusions did not survive in their v1 form:
- MACE's single-seed error (+0.16 eV) came from a high seed. Across seeds MACE is the model closest to the
  reference.
- NequIP's error fell from +0.66 to +0.32 eV. Training to convergence changed almost nothing (val F MAE
  115.3 → 115.1 meV/Å), so the drop comes from adding seeds.

The MD seed-to-seed spread in Ea is 0.03–0.15 eV, as large as most of the v1 differences.

Why the force error does not track Ea remains open: neither analysis in this project explains it.
- **Coordination:** every model is least accurate for under-coordinated Li (Li–S CN ≤ 2), and NequIP's
  advantage over SchNet is smallest there. But that bin holds only 30 Li atoms, and 29 of them are in test
  frames that are not Li3PS4. It measures under-coordinated Li across Li–P–S compositions, not Li3PS4
  hopping, so it does not explain the Ea differences.
- **NEB:** the single-hop NEB does **not** explain the Ea ranking either: SchNet has the highest NEB barrier
  (0.128 eV) but the lowest Ea, so this hop is not the rate-limiting mechanism in the MD.

Active learning with MACE as the oracle (Step 3): over three rounds of 50 uncertainty-selected MACE-labelled
frames, the student's held-out force error fell from 139.5 to 130.9 meV/Å, and its Ea moved from −0.14 to
+0.09 eV relative to MACE, overshooting the target. Each point is a single MD seed with a fit error of up to
±0.12 eV, so no individual step is significant. The ensemble force std on held-out frames did not shrink
(25 → 33 meV/Å), so the uncertainty signal was weak. Labels are MACE, not DFT.

## Results

### MD and static errors (Step 1)

D, Ea and C2 are mean ± std over 3 MD seeds. Ea is fitted per seed on the measured mean temperature.
The PBEsol reference is Gigli et al. 2024 (Nernst–Einstein, 600–800 K). All 27 production runs (3 models ×
3 T × 3 seeds) were stable for 55 ps.

| model | Li3PS4 F MAE (meV/Å) | overall F MAE (meV/Å) | Task 1 RMSE(E_f) (meV/atom) | Task 2 F RMSE (meV/Å) | D_Li 700 K (cm²/s) | Ea (eV) | Ea − ref (eV) | Ea 700–800 K (eV) | PS4 C2(25 ps), 700 K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SchNet | 162.0 | 133.1 | 33.5 | 303.9 | 3.66e-05 ± 0.20e-05 | 0.181 ± 0.026 | −0.113 | 0.243 ± 0.059 | 0.24 ± 0.12 |
| NequIP (l=1, converged) | 139.1 | 120.9 | 23.6 | 235.2 | 1.06e-05 ± 0.24e-05 | 0.618 ± 0.153 | +0.324 | 0.721 ± 0.183 | 0.88 ± 0.05 |
| MACE (published, ref.) | 74.0 | 70.9 | 13.3 | 146.6 | 2.02e-05 ± 0.49e-05 | 0.327 ± 0.123 | +0.033 | 0.276 ± 0.199 | 0.86 ± 0.05 |
| **PBEsol reference** (Gigli et al. 2024) | – | – | – | – | 2.33e-05 | 0.294 ± 0.003 | 0 | – | – |

Per-seed Ea (eV):
- SchNet: 0.154 / 0.184 / 0.205
- NequIP: 0.686 / 0.443 / 0.725
- MACE: 0.457 / 0.214 / 0.309

The per-seed D(T), temperatures and NVE drift are in [results/summary.md](results/summary.md).

### Li force error vs. Li–S coordination (Step 2)

Li force MAE (meV/Å) on the test-split AIMD + iter frames. CN is the number of S atoms within 3.0 Å.
The frames span several Li–P–S compositions: 29 of the 30 Li in the CN ≤ 2 bin are in non-Li3PS4 frames, so
that bin measures under-coordinated Li across compositions, not Li3PS4 hopping.

| Li–S CN | n Li | SchNet | NequIP | MACE |
|---|---:|---:|---:|---:|
| ≤2 | 30 | 124.7 | 118.1 | 61.7 |
| 3 | 406 | 96.4 | 95.5 | 51.1 |
| 4 | 2567 | 74.1 | 68.3 | 38.3 |
| 5 | 1597 | 88.9 | 79.0 | 43.5 |
| ≥6 | 1996 | 108.4 | 96.8 | 57.5 |
| all | 6596 | 89.7 | 81.4 | 46.2 |

### Li vacancy-hop NEB (Step 2)

**Setup:** 128-atom β cell. One Li is removed; its nearest Li neighbour (3.19 Å away) hops into the vacancy.
This is a neutral vacancy with no charge compensation, in a fixed cell. Each model relaxes its own
endpoints, then runs CI-NEB with 7 images at fmax 0.05 eV/Å.

**Read MACE as the best available estimate, not DFT.** MACE's profile has an intermediate minimum at
−0.11 eV, so its relevant barrier is the 0.14 eV energy span.

The NEB barriers do not match the MD Ea ranking: SchNet has the highest barrier here but the lowest Ea
(and NequIP a low barrier but the highest Ea). This single hop is therefore not the rate-limiting mechanism
in the MD, and the NEB is not an explanation of the Ea differences.

| model | E_max − E_i (eV) | E_max − E_f (eV) | ΔE (eV) | energy span (eV) |
|---|---:|---:|---:|---:|
| SchNet | 0.128 | 0.042 | +0.086 | 0.128 |
| NequIP | 0.039 | 0.121 | −0.082 | 0.121 |
| MACE | 0.027 | 0.076 | −0.049 | 0.138 |

### Active learning, SchNet student with MACE oracle (Step 3)

**Setup:**
- Round 0: three SchNets, each fine-tuned from the v1 SchNet with a different seed.
- Each round: 20 ps of 700 K MD with the ensemble mean; pick the top 50 frames by max-atom ensemble force σ
  (at least 100 fs apart); label them with MACE; fine-tune all three members.
- After each round, member 0 runs 600/700/800 K MD (1 seed).
- Control: 150 random frames from the same exploration pools, used in a single fine-tune.

The target is MACE's Ea of 0.327 ± 0.123 eV. The held-out set is 150 MACE-labelled frames from MACE's own
MD (50 at each T).

| branch | frames added | student Ea (eV) | Ea − Ea(MACE) (eV) | D 600/700/800 K (cm²/s) | held-out σ_F mean (meV/Å) | held-out F MAE vs MACE, member 0 (meV/Å) |
|---|---:|---:|---:|---|---:|---:|
| uncertainty | 0 | 0.184 ± 0.024 | −0.143 | 2.40e-05 / 3.37e-05 / 5.89e-05 | 25.5 | 139.5 |
| uncertainty | 50 | 0.181 ± 0.030 | −0.146 | 1.69e-05 / 2.69e-05 / 4.27e-05 | 32.0 | 139.0 |
| uncertainty | 100 | 0.330 ± 0.005 | +0.003 | 8.17e-06 / 2.31e-05 / 4.54e-05 | 27.1 | 134.3 |
| uncertainty | 150 | 0.416 ± 0.118 | +0.089 | 4.68e-06 / 2.32e-05 / 3.41e-05 | 33.1 | 130.9 |
| random | 150 | 0.212 ± 0.140 | −0.115 | 1.58e-05 / 1.62e-05 / 4.69e-05 | – | 128.8 |

The ± on the student Ea is the fit standard error of a single MD seed. For comparison, SchNet's seed-to-seed
std is 0.026 eV.

**Reading:**
- Held-out force error (member 0 vs MACE) fell 139.5 → 130.9 meV/Å over the three rounds.
- Ea moved from −0.14 to +0.09 eV relative to MACE, overshooting the target rather than converging on it.
- Every point is a single MD seed with a fit error of up to ±0.12 eV, so no step, including the
  apparent hit at 100 frames, is significant.
- The held-out ensemble std did not shrink (25.5 → 33.1 meV/Å), so the uncertainty signal was weak.
- The random control reached a similar force error (128.8 meV/Å) with Ea −0.12 eV; given the fit errors this
  does not separate the two selection strategies.

Full tables are in [results/summary.md](results/summary.md).

| | |
|---|---|
| ![force MAE vs Ea error](results/figures/a_force_mae_vs_ea_error.png) | ![Arrhenius](results/figures/b_arrhenius.png) |
| ![RDFs](results/figures/c_rdf_LiS_PS_700K.png) | ![PS4 C2](results/figures/d_ps4_C2_700K.png) |
| ![Li force error vs CN](results/figures/e_li_force_error_vs_cn.png) | ![NEB](results/figures/f_neb_profiles.png) |
| ![active learning](results/figures/g_active_learning.png) | |

Figure notes:
- (a) and (b) error bars are the std over 3 MD seeds. (c) is the seed-mean RDF. (d) is the seed mean with
  a band spanning the seed range.
- In (g), the grey band is MACE's seed std around its mean Ea, and the error bars are single-seed fit errors.

## v3: fine-tuning a foundation model (MACE-MP-0), static only

**Question:** how many Li3PS4 frames does a pretrained foundation model need to match the from-scratch models?
v3 answers this for Li3PS4 force accuracy only. MD was dropped from v3 for budget, so Li transport (D, Ea) is
not measured for these models.

**Headline:**
- **100 Li3PS4 frames** bring MACE-MP-0 medium's Li3PS4 test-frame force MAE from 203 (zero-shot) to
  110 meV/Å. That is already better than SchNet (162) and NequIP (139), which were trained on all 10,018 LiPS-25
  frames.
- **480 frames** bring it to 77 meV/Å, on par with the from-scratch MACE (74).
- **The cost is everything outside Li3PS4.** Naive fine-tuning on one composition, with no replay of MP data,
  wrecks the other compositions:
  - overall force MAE rises from 465 to 3,012 (FT-100) and 6,146 meV/Å (FT-480);
  - Task 1 formation-energy RMSE rises from 25 to 328–359 meV/atom.
- **NEB:** for the single Li hop, the zero-shot and both fine-tuned models all give a nearly barrierless
  downhill hop, with the same sign of ΔE as the from-scratch MACE. FT-480's profile is the closest to MACE's.

| model | Li3PS4 fine-tuning frames | Li3PS4 F MAE (meV/Å) | overall F MAE (meV/Å) | Task 1 RMSE(E_f) (meV/atom) | Task 2 E MAE (meV/atom) | Task 2 F RMSE (meV/Å) | Li F MAE, CN ≤ 2 (meV/Å) | NEB E_max − E_i / span (eV) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| MACE-MP-0 zero-shot | 0 | 203.4 | 465.3 | 24.6 | 143.9 | 278.5 | 99.7 | 0.010 / 0.106 |
| MACE-MP-0 FT-100 | 100 | 110.5 | 3011.8 | 327.7 | 359.6 | 239.8 | 87.2 | 0.006 / 0.125 |
| MACE-MP-0 FT-480 | 480 | 77.4 | 6145.9 | 358.8 | 454.6 | 211.9 | 92.3 | 0.020 / 0.152 |
| SchNet (v2) | – (full train) | 162.0 | 133.1 | 33.5 | 28.9 | 303.9 | 124.7 | 0.128 / 0.128 |
| NequIP (v2) | – (full train) | 139.1 | 120.9 | 23.6 | 18.9 | 235.2 | 118.1 | 0.039 / 0.121 |
| MACE from scratch (v2) | – (full train) | 74.0 | 70.9 | 13.3 | 3.3 | 146.6 | 61.7 | 0.027 / 0.138 |

![MACE-MP-0 fine-tuning](results/figures/h_foundation_finetune.png)

**Setup:**
- **Model:** MACE-MP-0 medium, through mace-torch 0.3.17 in its own environment (`.venv-mp` locally,
  `mp_image` on Modal).
- **Fine-tuning:** mace-torch's documented naive fine-tuning (no MP replay), float64 on an A100:
  - lr 0.01, batch 4, EMA 0.99, amsgrad, energy and force weights 1:1;
  - E0s refit on each fine-tuning set;
  - validation on the 57 Li3PS4 val frames, keeping the best checkpoint (patience 30);
  - FT-100 trained on 100 Li3PS4 train frames drawn with seed 2026, FT-480 on all 480.
- **Training actually run:** mace-torch 0.3.17 logs the patience stop but keeps training on a single GPU, so
  the fine-tunes ran their full 400 and 200 epochs. The kept checkpoints are the best ones (epochs 144 and
  165), the same ones early stopping would have kept.
- **Inference** runs in float32. Its forces match float64 to ~1e-5 eV/Å, and to ~1e-5 relative on
  extreme-force frames.
- **Neighbour lists:** the wrapper passes our Verlet neighbour list straight to MACE and reproduces
  mace-torch's own calculator to 3e-15 eV/Å in float64.
- **Per-variant files:** full per-group errors are in `results/mp_*/eval_test.md`, and the fine-tune logs
  are summarised in `results/mp_*/finetune.json`.

**Limits:**
- **Fine-tuning method:** naive fine-tuning only, one foundation model (MACE-MP-0 medium), one training seed
  per variant. Multi-head fine-tuning with MP replay is designed to prevent the forgetting seen here, and was
  not tried.
- **PBE → PBEsol:** MACE-MP-0 is trained on PBE and LiPS-25 is PBEsol. The zero-shot model keeps its PBE E0s,
  so its absolute energies (energy MAE, Task 2 energies) are not comparable. Task 1 formation energies cancel
  most of the offset.
- **E0 caveat:** all Li3PS4 frames have nearly the same composition, so the E0 refit is not determined by
  them. It gives Li E0 = +2.25 eV (FT-100) and +4.48 eV (FT-480), against −3.48 eV in MACE-MP-0. FT-100 and
  FT-480 energies on any other composition (overall energy MAE, Tasks 1–2) are therefore not meaningful.
  Their forces are unaffected.
- **CN ≤ 2 column:** 29 of the bin's 30 Li atoms are in test frames that are not Li3PS4. This column measures
  under-coordinated Li across Li–P–S compositions, not Li3PS4 hopping (the v2 coordination table is read the
  same way).
- **No MD for the v3 models:** whether 100 or 480 frames are enough to reproduce Li transport (D, Ea) is
  still open. The static Li3PS4 force MAE did not predict Ea in v2.

## What is in the repo

```
src/mlip/
  graph.py, dataset.py        periodic 6 Å radius graphs, LiPS-25 extxyz -> tensors, per-species energy reference (train only)
  models/                     base.py (E -> forces = -dE/dr, stress via strain), schnet.py, nequip.py,
                              graphpes_ref.py (published MACE via graph-pes)
  train.py                    energy-per-atom + force MSE, ReduceLROnPlateau, best.pt by validation loss
  evaluate.py                 test-set E/F MAE/RMSE overall, per label group, Li3PS4 subset
  calculator.py, md.py        ASE calculator (Verlet skin) and the MD protocol with stability stop
  finetune_data.py            v3: MACE-MP-0 fine-tuning sets (100 / 480 Li3PS4 frames) + fine-tune log summary
  models/mace_mp.py           v3: mace-torch models (MACE-MP-0 and fine-tunes) behind the same interface
  al.py                       active learning: ensemble model, force-sigma selection, MACE labelling
  analysis/                   RDFs, MSD -> D(T) -> Ea, PS4 C1/C2, tasks 1-2, PBEsol reference,
                              coordination.py (Li force error vs CN), neb.py (vacancy-hop CI-NEB), summary + figures
scripts/fetch_md.sh           copy per-seed MD analysis from the Volume into results/<run>/md/seed<k>/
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
modal run --detach modal_app.py::train --config configs/nequip.yaml     # A100-40GB, 3 h cap; resumes from last.pt, early stop
modal run modal_app.py::evaluate --config configs/<run>.yaml            # T4: test-set tables -> results/<run>/
modal run modal_app.py::tasks --config configs/<run>.yaml               # T4: LiPS-25 tasks 1-2 (static)
modal run --detach modal_app.py::md --config configs/<run>.yaml --seeds 1,2,3   # T4: 3 seeds x 600/700/800 K + analysis
modal run modal_app.py::reference                                       # CPU: Gigli et al. archive -> Volume
modal run --detach modal_app.py::al                                     # Step 3: active learning (orchestrator on CPU, GPU workers)
```
`<run>` is `schnet`, `nequip` or `mace_ref`. Then fetch the results and rebuild the tables and figures:
```
sh scripts/fetch_md.sh <run> 1 2 3
modal volume get --force lips-mlip al/al_summary.json results/al/
.venv/bin/python -m mlip.analysis.coordination
.venv/bin/python -m mlip.analysis.neb --config configs/schnet.yaml --runs-dir runs     # likewise nequip
.venv-mace/bin/python -m mlip.analysis.neb --config configs/mace_ref.yaml --model-path models_local/model_mace_cutoff_6_1.pt
.venv/bin/python -m mlip.analysis.summarize
```
v3 (MACE-MP-0, mace-torch in `.venv-mp`: `pip install mace-torch==0.3.17 pyyaml && pip install -e .`):
```
.venv/bin/python -m mlip.finetune_data                                   # data/ft/*.extxyz; upload to the Volume's ft/
modal volume put lips-mlip <mace-mp-0-medium.model> models/mace-mp-0-medium.model
modal run --detach modal_app.py::finetune --run-name mp_ft100           # A100, max 400 epochs
modal run --detach modal_app.py::finetune --run-name mp_ft480           # A100, max 200 epochs
modal run modal_app.py::evaluate --config configs/mp_<variant>.yaml      # zeroshot | ft100 | ft480 (T4)
modal run modal_app.py::tasks --config configs/mp_<variant>.yaml
.venv-mp/bin/python -m mlip.analysis.neb --config configs/mp_ft480.yaml --model-path <local copy of mp_ft480.model>
.venv/bin/python -m mlip.analysis.coordination --runs schnet,nequip,mace_ref,mp_zeroshot,mp_ft100,mp_ft480
```
The AL student MD analyses go in `results/al/md/al_r{0..3}_m0/` and `results/al/md/al_rand_m0/`
(`modal volume get lips-mlip md/<name>/analysis.json ...`).

## Methods in brief

- **Data:** LiPS-25 train/val/test 10,018 / 1,251 / 1,256 frames. Errors are reported per label group
  (Crystalline, AIMD, iter, RHS, Supercell, dimers) and for the Li3PS4 subset: frames labelled
  `*li3ps4*` (a Li48P16S63 cell, i.e. Li3PS4 with one S vacancy) plus crystalline frames with Li3PS4
  stoichiometry or the same cell.
- **Models:** SchNet (128 features, 3 interactions, 50 Gaussians, cosine cutoff) and NequIP-style
  (64 × 0e + 64 × 1o, 2 layers, Bessel basis with polynomial envelope), both 6 Å, one training seed each.
  SchNet stopped when its learning rate reached 1e-6 (epoch 184). NequIP was resumed in v2 and stopped at
  epoch 559, once its learning rate was at the 1e-6 floor with no validation improvement for 15 epochs;
  best.pt is epoch 544.
  MACE: the published LiPS-25 cutoff-sweep model at 6 Å, repeat 1 (`model_mace_cutoff_6_1.pt`).
- **MD:** β-Li3PS4. LiPS-25 train has no 128-atom β cell, so the lowest-energy 32-atom Pnma
  Li12P4S16 train frame (index 3410) is replicated 2 × 2 × 1 → 128 atoms, 12.2 × 16.0 × 13.1 Å.
  Langevin NVT (friction 1 ps⁻¹), 1 fs, 5 ps equilibration + 50 ps production at 600, 700 and 800 K.
  10 ps NVE at 700 K from the equilibrated state for drift. Runs stop if any distance < 1.0 Å or
  T > 3 × target. Three MD seeds per model and temperature (seed = initial velocities + Langevin noise);
  the v1 runs are seed 1 for SchNet and MACE.
- **Diffusion:** multiple-origin Li MSD (centre of mass removed), D from a linear fit over 20–80 % of
  the lag window (max lag 25 ps). Ea from an Arrhenius fit on the *measured* mean production temperature.
- **PS4 rotation:** P→S unit vectors, C2(t) = ⟨P2(u(0)·u(t))⟩; C2 at the maximum lag (25 ps) is reported,
  because C2 has not decayed to zero within the window for every model.
- **PBEsol reference:** Gigli et al. 2024, Materials Cloud doi:10.24435/materialscloud:qy-gv, Fig. 8 data
  for MD started in β-Li3PS4 with their PBEsol-trained potential. The Nernst–Einstein conductivity
  σ_NE = n e² D / (k_B T) gives Ea from ln(σT) vs 1/T over 600–800 K (9 points) independently of n.
  D(T) uses n_Li of our cell. Green–Kubo Ea is listed for comparison.

## Limits

- **Seeds.** There is one training seed per model, so architecture is not separated from training. There
  are only three MD seeds; the seed std of Ea (0.03–0.15 eV) is itself uncertain, and the SchNet–MACE
  difference is not significant at n = 3.
- **Cell and sampling.** The cell has 128 atoms and production runs are 50 ps at 3 temperatures. Finite-size
  effects are not quantified. D at 600 K is the least certain point (NequIP's Li hops less than once in 25 ps).
- **MACE model.** MACE here is the from-scratch 6 Å model of the LiPS-25 cutoff sweep, used as a reference
  bar, not a tuned production model. It runs under graph-pes 1.0.2 though it was saved with 0.0.25.
  - Its production runs sat up to 20 K below target. The fits use the measured temperatures for that reason;
    the cause was not investigated.
  - The new neighbour-list reuse in the wrapper (the model's own radius graph passed straight to graph-pes)
    matches the old wrapper to float32 noise: dE ≤ 1e-6 eV/atom, dF ≤ 4e-6 eV/Å, which equals the effect of
    shuffling the edge order alone. It gave no measurable speed-up (CPU or T4), so MACE MD stays at about
    17 steps/s.
- **PBEsol reference.** The reference is itself MLIP-driven MD (Gigli et al.'s PBEsol potential, larger
  cells), not direct DFT-MD.
- **NEB.** This is a single hop with a neutral vacancy, no charge compensation and a fixed cell. MACE is the
  best available estimate, not DFT. The barriers are not comparable to the MD Ea, which averages over all
  hop types and includes correlated motion.
- **Active learning: labels.** The labels are MACE, not DFT. The loop measures how well SchNet learns
  MACE's behaviour, not physical accuracy.
- **Active learning: statistics.** Each point is one MD seed. The 150-frame point's fit error (±0.12 eV) is
  as large as the change it measures, and the loop's trajectory is not monotonic.
- **Active learning: design choices** (not tuned):
  - fine-tuning uses lr 1e-4 for 20 epochs per round on LiPS-25 train plus the added frames repeated
    10 times;
  - the random control is a single 60-epoch fine-tune from round-0 member 0, with its frames drawn from the
    same exploration pools as the uncertainty rounds;
  - the uncertainty branch fine-tunes from the previous round, so it has three times the fine-tuning steps
    on its newest data.
- **Not done.** LiPS-25 tasks 3–4 and the α/γ phases were dropped in v1. Tasks 1–2 are static (no MLIP
  relaxation).
