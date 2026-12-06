# Results summary (v2)

β-Li3PS4, 128-atom cell; NVT Langevin 1 fs, 5 ps equilibration + 50 ps production at 600/700/800 K; 10 ps NVE at 700 K; 3 MD seeds per model and temperature (seed = initial velocities + Langevin noise). Ea is fitted per seed on the measured mean production temperature and reported as mean ± std (ddof = 1) across seeds. PBEsol reference: Gigli et al., Chem. Mater. 2024, 36, 1482; Materials Cloud Archive doi:10.24435/materialscloud:qy-gv, Fig. 8 data (NEcond_beta_PBEsol.txt), Nernst–Einstein, fit 600–800 K (9 points); Green–Kubo gives 0.266 ± 0.012 eV.

## Comparison

| model | Li3PS4 F MAE (meV/Å) | overall F MAE (meV/Å) | Task 1 RMSE(E_f) (meV/atom) | Task 2 F RMSE (meV/Å) | D_Li 700 K (cm²/s) | Ea (eV) | Ea − ref (eV) | Ea 700–800 K (eV) | PS4 C2(25 ps), 700 K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SchNet | 162.0 | 133.1 | 33.5 | 303.9 | 3.54e-05 ± 0.00e+00 (n=1) | 0.154 ± 0.000 (n=1) | -0.140 | 0.234 ± 0.000 (n=1) | 0.37 ± 0.00 (n=1) |
| NequIP (l=1) | 139.2 | 121.1 | 23.7 | 235.5 | 9.92e-06 ± 0.00e+00 (n=1) | 0.953 ± 0.000 (n=1) | +0.660 | 0.771 ± 0.000 (n=1) | 0.89 ± 0.00 (n=1) |
| MACE (published, ref.) | 74.0 | 70.9 | 13.3 | 146.6 | 1.68e-05 ± 0.00e+00 (n=1) | 0.457 ± 0.000 (n=1) | +0.163 | 0.394 ± 0.000 (n=1) | 0.88 ± 0.00 (n=1) |
| **PBEsol reference** (Gigli et al. 2024) | – | – | – | – | 2.33e-05 | 0.294 ± 0.003 (fit) | 0 | – | – |


## Per-seed MD results

| model | seed | Ea (eV) | D 600 K | D 700 K | D 800 K (cm²/s) | T̄ 600/700/800 K | NVE drift 700 K (meV/atom/ps) |
|---|---:|---:|---:|---:|---:|---|---:|
| SchNet | 1 | 0.154 | 2.66e-05 | 3.54e-05 | 5.72e-05 | 599/701/801 | -1.5e-05 |
| NequIP (l=1) | 1 | 0.953 | 4.04e-07 | 9.92e-06 | 3.54e-05 | 594/706/785 | -8.9e-05 |
| MACE (published, ref.) | 1 | 0.457 | 4.08e-06 | 1.68e-05 | 3.58e-05 | 590/691/780 | +3.2e-04 |


## LiPS-25 tasks 1–2 (static)

Task 1: formation energies of 10 DFT-relaxed crystals (no MLIP relaxation). Task 2: errors along the DFT-labelled Li7P3S11 melt-quench trajectory (35 snapshots).

| model | Task 1 RMSE(E_f) (meV/atom) | Task 2 E MAE (meV/atom) | Task 2 F RMSE (meV/Å) |
|---|---:|---:|---:|
| SchNet | 33.50 | 28.94 | 303.9 |
| NequIP (l=1) | 23.73 | 17.63 | 235.5 |
| MACE (published, ref.) | 13.28 | 3.27 | 146.6 |


## Li force error vs. Li–S coordination

Per-atom Li force errors on the test-split AIMD and iter frames, binned by the number of S atoms within 3.0 Å (periodic). Force MAE over Cartesian components, as in the test-set tables.

| Li–S CN (S within 3.0 Å) | n Li atoms | SchNet F MAE (meV/Å) | MACE (published, ref.) F MAE (meV/Å) |
|---|---:|---:|---:|
| <=2 | 30 | 124.7 | 61.7 |
| 3 | 406 | 96.4 | 51.1 |
| 4 | 2567 | 74.1 | 38.3 |
| 5 | 1597 | 88.9 | 43.5 |
| >=6 | 1996 | 108.4 | 57.5 |
| all | 6596 | 89.7 | 46.2 |


## Li vacancy-hop NEB

128-atom β-Li3PS4 cell, one Li removed (neutral vacancy, no charge compensation), the nearest Li (3.19 Å) hops into it; endpoints relaxed with each model (BFGS, fmax 0.01 eV/Å), climbing-image NEB with 7 interior images (IDPP, FIRE, fmax 0.05 eV/Å), fixed cell. MACE is the best available estimate here, not DFT. Endpoints are inequivalent sites, so forward and reverse barriers differ; where a profile has an interior minimum below both endpoints, the hop goes through an intermediate site and the energy span is the more meaningful barrier.

| model | E_max − E_initial (eV) | E_max − E_final (eV) | ΔE final − initial (eV) | energy span max − min (eV) | largest forward / reverse climb (eV) | lowest interior image (eV) | converged (steps) |
|---|---:|---:|---:|---:|---|---:|---|
| SchNet | 0.128 | 0.042 | +0.086 | 0.128 | 0.128 / 0.042 | +0.015 | yes (62) |
| NequIP (l=1) | pending | | | | | | |
| MACE (published, ref.) | 0.027 | 0.076 | -0.049 | 0.138 | 0.063 / 0.138 | -0.112 | yes (45) |


## Active learning (SchNet student, MACE oracle)

pending


Labels come from MACE, not DFT: this shows the active-learning loop and its data efficiency against the oracle, not DFT accuracy.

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
| MD runs stable for 55 ps | 3 / 3 |
| NVE drift, 700 K (meV/atom/ps) | -1.5e-05 ± +0.0e+00 (n=1) |
| D_Li, 600K (cm²/s) [PBEsol ref.] | 2.66e-05 ± 0.00e+00 (n=1) (T̄ = 599 K) [9.98e-06] |
| D_Li, 700K (cm²/s) [PBEsol ref.] | 3.54e-05 ± 0.00e+00 (n=1) (T̄ = 701 K) [2.33e-05] |
| D_Li, 800K (cm²/s) [PBEsol ref.] | 5.72e-05 ± 0.00e+00 (n=1) (T̄ = 801 K) [4.12e-05] |
| Ea, per-seed fit on measured T (eV) [PBEsol ref.] | 0.154 ± 0.000 (n=1) [0.294] |
| Ea, 700–800 K only (eV) | 0.234 ± 0.000 (n=1) |
| Ea − Ea(ref) (eV) | -0.140 |
| PS4 C2 at max lag (25 ps), 700 K | 0.37 ± 0.00 (n=1) |
| Li MSD at max lag, 600 K (Å²) | 41.8 ± 0.0 (n=1) |

### NequIP (l=1)

| quantity | value |
|---|---|
| Test E MAE, overall (meV/atom) | 38.30 |
| Test F MAE, overall (meV/Å) | 121.1 |
| Test E MAE, Li3PS4 (meV/atom) | 19.48 |
| Test F MAE, Li3PS4 (meV/Å) | 139.2 |
| Task 1 RMSE(E_f) (meV/atom) | 23.73 |
| Task 2 E MAE (meV/atom) | 17.63 |
| Task 2 F RMSE (meV/Å) | 235.5 |
| MD runs stable for 55 ps | 3 / 3 |
| NVE drift, 700 K (meV/atom/ps) | -8.9e-05 ± +0.0e+00 (n=1) |
| D_Li, 600K (cm²/s) [PBEsol ref.] | 4.04e-07 ± 0.00e+00 (n=1) (T̄ = 594 K) [9.98e-06] |
| D_Li, 700K (cm²/s) [PBEsol ref.] | 9.92e-06 ± 0.00e+00 (n=1) (T̄ = 706 K) [2.33e-05] |
| D_Li, 800K (cm²/s) [PBEsol ref.] | 3.54e-05 ± 0.00e+00 (n=1) (T̄ = 785 K) [4.12e-05] |
| Ea, per-seed fit on measured T (eV) [PBEsol ref.] | 0.953 ± 0.000 (n=1) [0.294] |
| Ea, 700–800 K only (eV) | 0.771 ± 0.000 (n=1) |
| Ea − Ea(ref) (eV) | +0.660 |
| PS4 C2 at max lag (25 ps), 700 K | 0.89 ± 0.00 (n=1) |
| Li MSD at max lag, 600 K (Å²) | 2.1 ± 0.0 (n=1) |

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
| MD runs stable for 55 ps | 3 / 3 |
| NVE drift, 700 K (meV/atom/ps) | +3.2e-04 ± +0.0e+00 (n=1) |
| D_Li, 600K (cm²/s) [PBEsol ref.] | 4.08e-06 ± 0.00e+00 (n=1) (T̄ = 590 K) [9.98e-06] |
| D_Li, 700K (cm²/s) [PBEsol ref.] | 1.68e-05 ± 0.00e+00 (n=1) (T̄ = 691 K) [2.33e-05] |
| D_Li, 800K (cm²/s) [PBEsol ref.] | 3.58e-05 ± 0.00e+00 (n=1) (T̄ = 780 K) [4.12e-05] |
| Ea, per-seed fit on measured T (eV) [PBEsol ref.] | 0.457 ± 0.000 (n=1) [0.294] |
| Ea, 700–800 K only (eV) | 0.394 ± 0.000 (n=1) |
| Ea − Ea(ref) (eV) | +0.163 |
| PS4 C2 at max lag (25 ps), 700 K | 0.88 ± 0.00 (n=1) |
| Li MSD at max lag, 600 K (Å²) | 8.7 ± 0.0 (n=1) |
