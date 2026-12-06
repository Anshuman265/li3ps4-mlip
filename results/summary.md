# Results summary (v2 + v3)

β-Li3PS4, 128-atom cell; NVT Langevin 1 fs, 5 ps equilibration + 50 ps production at 600/700/800 K; 10 ps NVE at 700 K; 3 MD seeds per model and temperature (seed = initial velocities + Langevin noise). Ea is fitted per seed on the measured mean production temperature and reported as mean ± std (ddof = 1) across seeds. PBEsol reference: Gigli et al., Chem. Mater. 2024, 36, 1482; Materials Cloud Archive doi:10.24435/materialscloud:qy-gv, Fig. 8 data (NEcond_beta_PBEsol.txt), Nernst–Einstein, fit 600–800 K (9 points); Green–Kubo gives 0.266 ± 0.012 eV.

NequIP (v2) was resumed from v1's epoch 446 and trained to convergence: stopped at epoch 559 when the learning rate had reached its floor (1e-6) and the validation loss had not improved for 15 epochs; best.pt is epoch 544 (validation loss 0.3793 -> 0.3785, val F MAE 115.3 -> 115.1 meV/Å, val E MAE ~36 meV/atom). The v1 model was therefore already essentially converged.

## Comparison

| model | Li3PS4 F MAE (meV/Å) | overall F MAE (meV/Å) | Task 1 RMSE(E_f) (meV/atom) | Task 2 F RMSE (meV/Å) | D_Li 700 K (cm²/s) | Ea (eV) | Ea − ref (eV) | Ea 700–800 K (eV) | PS4 C2(25 ps), 700 K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SchNet | 162.0 | 133.1 | 33.5 | 303.9 | 3.66e-05 ± 1.95e-06 | 0.181 ± 0.026 | -0.113 | 0.243 ± 0.059 | 0.24 ± 0.12 |
| NequIP (l=1) | 139.1 | 120.9 | 23.6 | 235.2 | 1.06e-05 ± 2.42e-06 | 0.618 ± 0.153 | +0.324 | 0.721 ± 0.183 | 0.88 ± 0.05 |
| MACE (published, ref.) | 74.0 | 70.9 | 13.3 | 146.6 | 2.02e-05 ± 4.87e-06 | 0.327 ± 0.123 | +0.033 | 0.276 ± 0.199 | 0.86 ± 0.05 |
| **PBEsol reference** (Gigli et al. 2024) | – | – | – | – | 2.33e-05 | 0.294 ± 0.003 (fit) | 0 | – | – |


## Per-seed MD results

| model | seed | Ea (eV) | D 600 K | D 700 K | D 800 K (cm²/s) | T̄ 600/700/800 K | NVE drift 700 K (meV/atom/ps) |
|---|---:|---:|---:|---:|---:|---|---:|
| SchNet | 1 | 0.154 | 2.66e-05 | 3.54e-05 | 5.72e-05 | 599/701/801 | -1.5e-05 |
| SchNet | 2 | 0.184 | 2.43e-05 | 3.89e-05 | 6.12e-05 | 601/696/813 | +2.1e-04 |
| SchNet | 3 | 0.205 | 2.83e-05 | 3.56e-05 | 7.53e-05 | 609/693/813 | +4.3e-05 |
| NequIP (l=1) | 1 | 0.686 | 2.34e-06 | 1.33e-05 | 5.26e-05 | 612/702/805 | +1.3e-04 |
| NequIP (l=1) | 2 | 0.443 | 4.95e-06 | 9.95e-06 | 3.48e-05 | 619/704/809 | -4.2e-05 |
| NequIP (l=1) | 3 | 0.725 | 1.20e-06 | 8.57e-06 | 3.86e-05 | 603/718/798 | +2.0e-04 |
| MACE (published, ref.) | 1 | 0.457 | 4.08e-06 | 1.68e-05 | 3.58e-05 | 590/691/780 | +3.2e-04 |
| MACE (published, ref.) | 2 | 0.214 | 1.00e-05 | 2.58e-05 | 2.83e-05 | 598/706/808 | +2.0e-04 |
| MACE (published, ref.) | 3 | 0.309 | 1.01e-05 | 1.80e-05 | 4.14e-05 | 609/697/800 | -7.3e-04 |


## LiPS-25 tasks 1–2 (static)

Task 1: formation energies of 10 DFT-relaxed crystals (no MLIP relaxation). Task 2: errors along the DFT-labelled Li7P3S11 melt-quench trajectory (35 snapshots).

| model | Task 1 RMSE(E_f) (meV/atom) | Task 2 E MAE (meV/atom) | Task 2 F RMSE (meV/Å) |
|---|---:|---:|---:|
| SchNet | 33.50 | 28.94 | 303.9 |
| NequIP (l=1) | 23.65 | 18.87 | 235.2 |
| MACE (published, ref.) | 13.28 | 3.27 | 146.6 |


## Li force error vs. Li–S coordination

Per-atom Li force errors on the test-split AIMD and iter frames, binned by the number of S atoms within 3.0 Å (periodic). Force MAE over Cartesian components, as in the test-set tables.

| Li–S CN (S within 3.0 Å) | n Li atoms | SchNet F MAE (meV/Å) | NequIP (l=1) F MAE (meV/Å) | MACE (published, ref.) F MAE (meV/Å) |
|---|---:|---:|---:|---:|
| <=2 | 30 | 124.7 | 118.1 | 61.7 |
| 3 | 406 | 96.4 | 95.5 | 51.1 |
| 4 | 2567 | 74.1 | 68.3 | 38.3 |
| 5 | 1597 | 88.9 | 79.0 | 43.5 |
| >=6 | 1996 | 108.4 | 96.8 | 57.5 |
| all | 6596 | 89.7 | 81.4 | 46.2 |


All three models are least accurate for under-coordinated Li (CN <= 2), and NequIP's advantage over SchNet is smallest there. The CN <= 2 bin holds only 30 Li atoms, and 29 of them are in test frames that are not Li3PS4, so it measures under-coordinated Li across Li–P–S compositions, not Li3PS4 hopping. It does not explain why force MAE does not track Ea; that cause stays open.

## Li vacancy-hop NEB

128-atom β-Li3PS4 cell, one Li removed (neutral vacancy, no charge compensation), the nearest Li (3.19 Å) hops into it; endpoints relaxed with each model (BFGS, fmax 0.01 eV/Å), climbing-image NEB with 7 interior images (IDPP, FIRE, fmax 0.05 eV/Å), fixed cell. MACE is the best available estimate here, not DFT. Endpoints are inequivalent sites, so forward and reverse barriers differ; where a profile has an interior minimum below both endpoints, the hop goes through an intermediate site and the energy span is the more meaningful barrier.

| model | E_max − E_initial (eV) | E_max − E_final (eV) | ΔE final − initial (eV) | energy span max − min (eV) | largest forward / reverse climb (eV) | lowest interior image (eV) | converged (steps) |
|---|---:|---:|---:|---:|---|---:|---|
| SchNet | 0.128 | 0.042 | +0.086 | 0.128 | 0.128 / 0.042 | +0.015 | yes (62) |
| NequIP (l=1) | 0.039 | 0.121 | -0.082 | 0.121 | 0.039 / 0.121 | -0.073 | yes (19) |
| MACE (published, ref.) | 0.027 | 0.076 | -0.049 | 0.138 | 0.063 / 0.138 | -0.112 | yes (45) |


The NEB barriers do not match the MD Ea ranking: SchNet has the highest barrier here but the lowest Ea (NequIP a low barrier but the highest Ea). This single hop is therefore not the rate-limiting mechanism in the MD, and the NEB does not explain the Ea differences.

## Active learning (SchNet student, MACE oracle)

Target: MACE Ea = 0.327 ± 0.123 eV (3 seeds, Step 1). Student MD: member 0, one seed, v1 protocol.

| branch | MACE-labelled frames added | student Ea (eV) | Ea − Ea(MACE) (eV) | D 600/700/800 K (cm²/s) | held-out ensemble σ_F, mean (meV/Å) | held-out F MAE vs MACE, member 0 (meV/Å) |
|---|---:|---:|---:|---|---:|---:|
| uncertainty | 0 | 0.184 ± 0.024 | -0.143 | 2.40e-05/3.37e-05/5.89e-05 | 25.5 | 139.5 |
| uncertainty | 50 | 0.181 ± 0.030 | -0.146 | 1.69e-05/2.69e-05/4.27e-05 | 32.0 | 139.0 |
| uncertainty | 100 | 0.330 ± 0.005 | +0.003 | 8.17e-06/2.31e-05/4.54e-05 | 27.1 | 134.3 |
| uncertainty | 150 | 0.416 ± 0.118 | +0.089 | 4.68e-06/2.32e-05/3.41e-05 | 33.1 | 130.9 |
| random | 150 | 0.212 ± 0.140 | -0.115 | 1.58e-05/1.62e-05/4.69e-05 | – (1 model) | 128.8 |


Held-out force error (member 0 vs MACE) fell 139.5 -> 130.9 meV/Å over three rounds; Ea moved from -0.14 to +0.09 eV relative to MACE, overshooting the target. Each point is a single MD seed with a fit error of up to ±0.12 eV, so no step is significant. The held-out ensemble std did not shrink (25.5 -> 33.1 meV/Å), so the uncertainty signal was weak. Labels come from MACE, not DFT.

## v3: MACE-MP-0 fine-tuning (static, no MD)

MACE-MP-0 medium (PBE, mace-torch 0.3.17) used zero-shot and naively fine-tuned (no MP replay) on 100 or all 480 Li3PS4 train frames, with E0s refit on each fine-tuning set, early stopping on the Li3PS4 val loss (patience 30), best checkpoint kept. Inference in float32. The v2 models (trained on the full LiPS-25 train split) are listed for comparison. NEB: the same single Li hop as v2, relaxed and run with each model.

| model | fine-tuning frames | Li3PS4 F MAE (meV/Å) | overall F MAE (meV/Å) | overall E MAE (meV/atom) | Task 1 RMSE(E_f) (meV/atom) | Task 2 E MAE (meV/atom) | Task 2 F RMSE (meV/Å) | Li F MAE, CN ≤ 2 (meV/Å) | NEB E_max − E_i (eV) | NEB energy span (eV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MACE-MP-0 zero-shot | 0 | 203.4 | 465.3 | 266.4 | 24.64 | 143.90 | 278.5 | 99.7 | 0.010 | 0.106 |
| MACE-MP-0 FT-100 | 100 | 110.5 | 3011.8 | 2632.5 | 327.65 | 359.64 | 239.8 | 87.2 | 0.006 | 0.125 |
| MACE-MP-0 FT-480 | 480 | 77.4 | 6145.9 | 3381.0 | 358.75 | 454.64 | 211.9 | 92.3 | 0.020 | 0.152 |
| SchNet | – | 162.0 | 133.1 | 28.7 | 33.50 | 28.94 | 303.9 | 124.7 | 0.128 | 0.128 |
| NequIP (l=1) | – | 139.1 | 120.9 | 37.9 | 23.65 | 18.87 | 235.2 | 118.1 | 0.039 | 0.121 |
| MACE (published, ref.) | – | 74.0 | 70.9 | 5.8 | 13.28 | 3.27 | 146.6 | 61.7 | 0.027 | 0.138 |


Reading the v3 table:

- Li3PS4 test frames (55 frames): fine-tuning lowers the force MAE from 203 (zero-shot) to 110 (FT-100) and 77 meV/Å (FT-480), below SchNet and NequIP and close to the from-scratch MACE (74).
- Everything outside Li3PS4 degrades after fine-tuning (overall E and F MAE, task 1, the RHS and dimer frames, non-Li3PS4 AIMD frames): naive fine-tuning on a single composition, with no MP replay, forgets the rest of LiPS-25. The E0s refit on Li3PS4-only data are not determined by it (all frames have nearly the same composition): the fits give Li E0 = +2.25 eV (FT-100) and +4.48 eV (FT-480) against -3.48 eV in MACE-MP-0, so FT-100/FT-480 energies on other compositions (overall E MAE, task 1, task 2 energies) are not meaningful.
- Zero-shot energies carry the PBE→PBEsol offset and MACE-MP-0's own E0s (no refit), so its energy columns are not comparable either; task 1 (formation energies) cancels most of that offset.
- The CN ≤ 2 bin has 30 Li atoms, and 29 of them are in test frames that are not Li3PS4 (other Li–P–S compositions in the AIMD and iter groups); only one is in a Li3PS4 frame. This column therefore measures under-coordinated Li across compositions, not Li3PS4 hopping specifically. The same holds for this bin in the v2 coordination table.
- NEB: zero-shot and both fine-tunes give a nearly barrierless downhill hop with the same sign of ΔE as the from-scratch MACE; FT-480's profile (intermediate minimum −0.13 eV, span 0.15 eV) is closest to MACE's (−0.11 eV, 0.14 eV). No MD was run for the v3 models, so their Li transport (D, Ea) is not measured.

## Per model

### SchNet

| quantity | value |
|---|---|
| Test E MAE, overall (meV/atom) | 28.70 |
| Test F MAE, overall (meV/Å) | 133.1 |
| Test E MAE, Li3PS4 (meV/atom) | 16.73 |
| Test F MAE, Li3PS4 (meV/Å) | 162.0 |
| Task 1 RMSE(E_f) (meV/atom) | 33.50 |
| Task 2 E MAE (meV/atom) | 28.94 |
| Task 2 F RMSE (meV/Å) | 303.9 |
| MD runs stable for 55 ps | 9 / 9 |
| NVE drift, 700 K (meV/atom/ps) | +7.9e-05 ± +1.2e-04 |
| D_Li, 600K (cm²/s) [PBEsol ref.] | 2.64e-05 ± 2.02e-06 (T̄ = 603 K) [9.98e-06] |
| D_Li, 700K (cm²/s) [PBEsol ref.] | 3.66e-05 ± 1.95e-06 (T̄ = 697 K) [2.33e-05] |
| D_Li, 800K (cm²/s) [PBEsol ref.] | 6.46e-05 ± 9.49e-06 (T̄ = 809 K) [4.12e-05] |
| Ea, per-seed fit on measured T (eV) [PBEsol ref.] | 0.181 ± 0.026 [0.294] |
| Ea, 700–800 K only (eV) | 0.243 ± 0.059 |
| Ea − Ea(ref) (eV) | -0.113 |
| PS4 C2 at max lag (25 ps), 700 K | 0.24 ± 0.12 |
| Li MSD at max lag, 600 K (Å²) | 40.1 ± 3.5 |

### NequIP (l=1)

| quantity | value |
|---|---|
| Test E MAE, overall (meV/atom) | 37.87 |
| Test F MAE, overall (meV/Å) | 120.9 |
| Test E MAE, Li3PS4 (meV/atom) | 18.68 |
| Test F MAE, Li3PS4 (meV/Å) | 139.1 |
| Task 1 RMSE(E_f) (meV/atom) | 23.65 |
| Task 2 E MAE (meV/atom) | 18.87 |
| Task 2 F RMSE (meV/Å) | 235.2 |
| MD runs stable for 55 ps | 9 / 9 |
| NVE drift, 700 K (meV/atom/ps) | +9.6e-05 ± +1.2e-04 |
| D_Li, 600K (cm²/s) [PBEsol ref.] | 2.83e-06 ± 1.92e-06 (T̄ = 612 K) [9.98e-06] |
| D_Li, 700K (cm²/s) [PBEsol ref.] | 1.06e-05 ± 2.42e-06 (T̄ = 708 K) [2.33e-05] |
| D_Li, 800K (cm²/s) [PBEsol ref.] | 4.20e-05 ± 9.38e-06 (T̄ = 804 K) [4.12e-05] |
| Ea, per-seed fit on measured T (eV) [PBEsol ref.] | 0.618 ± 0.153 [0.294] |
| Ea, 700–800 K only (eV) | 0.721 ± 0.183 |
| Ea − Ea(ref) (eV) | +0.324 |
| PS4 C2 at max lag (25 ps), 700 K | 0.88 ± 0.05 |
| Li MSD at max lag, 600 K (Å²) | 5.5 ± 2.7 |

### MACE (published, ref.)

| quantity | value |
|---|---|
| Test E MAE, overall (meV/atom) | 5.79 |
| Test F MAE, overall (meV/Å) | 70.9 |
| Test E MAE, Li3PS4 (meV/atom) | 4.72 |
| Test F MAE, Li3PS4 (meV/Å) | 74.0 |
| Task 1 RMSE(E_f) (meV/atom) | 13.28 |
| Task 2 E MAE (meV/atom) | 3.27 |
| Task 2 F RMSE (meV/Å) | 146.6 |
| MD runs stable for 55 ps | 9 / 9 |
| NVE drift, 700 K (meV/atom/ps) | -6.9e-05 ± +5.8e-04 |
| D_Li, 600K (cm²/s) [PBEsol ref.] | 8.08e-06 ± 3.46e-06 (T̄ = 599 K) [9.98e-06] |
| D_Li, 700K (cm²/s) [PBEsol ref.] | 2.02e-05 ± 4.87e-06 (T̄ = 698 K) [2.33e-05] |
| D_Li, 800K (cm²/s) [PBEsol ref.] | 3.52e-05 ± 6.55e-06 (T̄ = 796 K) [4.12e-05] |
| Ea, per-seed fit on measured T (eV) [PBEsol ref.] | 0.327 ± 0.123 [0.294] |
| Ea, 700–800 K only (eV) | 0.276 ± 0.199 |
| Ea − Ea(ref) (eV) | +0.033 |
| PS4 C2 at max lag (25 ps), 700 K | 0.86 ± 0.05 |
| Li MSD at max lag, 600 K (Å²) | 14.1 ± 4.6 |
