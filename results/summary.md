# Results summary

β-Li3PS4, 128-atom cell; NVT Langevin 1 fs, 5 ps equilibration + 50 ps production at 600/700/800 K; 10 ps NVE at 700 K. Ea from Arrhenius fits on the measured mean production temperature. PBEsol reference: Gigli et al., Chem. Mater. 2024, 36, 1482; Materials Cloud Archive doi:10.24435/materialscloud:qy-gv, Fig. 8 data (NEcond_beta_PBEsol.txt), Nernst–Einstein, fit 600–800 K (9 points); Green–Kubo gives 0.266 ± 0.012 eV.

## Comparison

| model | Li3PS4 F MAE (meV/Å) | overall F MAE (meV/Å) | Task 1 RMSE(E_f) (meV/atom) | Task 2 F RMSE (meV/Å) | D_Li 700 K (cm²/s) | Ea (eV) | Ea − ref (eV) | PS4 C2(max lag), 700 K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SchNet | 162.0 | 133.1 | 33.5 | 303.9 | 3.54e-05 | 0.154 ± 0.037 | -0.140 | 0.37 |
| NequIP (l=1) | 139.2 | 121.1 | 23.7 | 235.5 | 9.92e-06 | 0.953 ± 0.066 | +0.660 | 0.89 |
| MACE (published, ref.) | 74.0 | 70.9 | 13.3 | 146.6 | 1.68e-05 | 0.457 ± 0.027 | +0.163 | 0.88 |
| **PBEsol reference** (Gigli et al. 2024) | – | – | – | – | 2.33e-05 | 0.294 ± 0.003 | 0 | – |


## LiPS-25 tasks 1–2 (static)

Task 1: formation energies of 10 DFT-relaxed crystals (no MLIP relaxation). Task 2: errors along the DFT-labelled Li7P3S11 melt-quench trajectory (35 snapshots).

| model | Task 1 RMSE(E_f) (meV/atom) | Task 2 E MAE (meV/atom) | Task 2 F RMSE (meV/Å) |
|---|---:|---:|---:|
| SchNet | 33.50 | 28.94 | 303.9 |
| NequIP (l=1) | 23.73 | 17.63 | 235.5 |
| MACE (published, ref.) | 13.28 | 3.27 | 146.6 |


## Robustness of Ea

Sensitivity of Ea to the low-temperature point (fit on 700 and 800 K only), and the Li MSD reached at
the maximum lag at 600 K (one Li-Li hop is about 12 Å²; below that, D(600 K) is poorly sampled):

| model | Ea, 3 points (eV) | Ea, 700-800 K only (eV) | Li MSD at max lag, 600 K (Å²) |
|---|---:|---:|---:|
| SchNet | 0.154 | 0.234 | 41.8 |
| NequIP (l=1) | 0.953 | 0.771 | 2.1 |
| MACE (published, ref.) | 0.457 | 0.394 | 8.7 |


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
| MD stability (β-Li3PS4, 128 atoms) | 600K: stable 55 ps; 700K: stable 55 ps; 800K: stable 55 ps |
| NVE drift, 700 K (meV/atom/ps) | -1.5e-05 |
| D_Li, 600K (cm²/s) [PBEsol ref.] | 2.66e-05 (T̄ = 599 K) [9.98e-06] |
| D_Li, 700K (cm²/s) [PBEsol ref.] | 3.54e-05 (T̄ = 701 K) [2.33e-05] |
| D_Li, 800K (cm²/s) [PBEsol ref.] | 5.72e-05 (T̄ = 801 K) [4.12e-05] |
| Ea, fit on measured T (eV) [PBEsol ref.] | 0.154 ± 0.037 [0.294] |
| Ea − Ea(ref) (eV) | -0.140 |
| PS4 C2 at max lag (25 ps) | 600K: 0.75; 700K: 0.37; 800K: 0.02 |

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
| MD stability (β-Li3PS4, 128 atoms) | 600K: stable 55 ps; 700K: stable 55 ps; 800K: stable 55 ps |
| NVE drift, 700 K (meV/atom/ps) | -8.9e-05 |
| D_Li, 600K (cm²/s) [PBEsol ref.] | 4.04e-07 (T̄ = 594 K) [9.98e-06] |
| D_Li, 700K (cm²/s) [PBEsol ref.] | 9.92e-06 (T̄ = 706 K) [2.33e-05] |
| D_Li, 800K (cm²/s) [PBEsol ref.] | 3.54e-05 (T̄ = 785 K) [4.12e-05] |
| Ea, fit on measured T (eV) [PBEsol ref.] | 0.953 ± 0.066 [0.294] |
| Ea − Ea(ref) (eV) | +0.660 |
| PS4 C2 at max lag (25 ps) | 600K: 0.93; 700K: 0.89; 800K: 0.34 |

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
| MD stability (β-Li3PS4, 128 atoms) | 600K: stable 55 ps; 700K: stable 55 ps; 800K: stable 55 ps |
| NVE drift, 700 K (meV/atom/ps) | +3.2e-04 |
| D_Li, 600K (cm²/s) [PBEsol ref.] | 4.08e-06 (T̄ = 590 K) [9.98e-06] |
| D_Li, 700K (cm²/s) [PBEsol ref.] | 1.68e-05 (T̄ = 691 K) [2.33e-05] |
| D_Li, 800K (cm²/s) [PBEsol ref.] | 3.58e-05 (T̄ = 780 K) [4.12e-05] |
| Ea, fit on measured T (eV) [PBEsol ref.] | 0.457 ± 0.027 [0.294] |
| Ea − Ea(ref) (eV) | +0.163 |
| PS4 C2 at max lag (25 ps) | 600K: 0.93; 700K: 0.88; 800K: 0.76 |
