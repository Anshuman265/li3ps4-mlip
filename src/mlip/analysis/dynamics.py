"""Li MSD -> D(T) -> Arrhenius Ea, and PS4 orientational autocorrelation.

Positions in traj.npz are unwrapped (ASE never wraps during MD), so displacements are direct.
"""
from __future__ import annotations

import numpy as np

KB_EV = 8.617333262e-5


def msd(positions: np.ndarray, atom_mask: np.ndarray, max_lag: int | None = None, origin_stride: int = 1,
        remove_com: bool = True):
    """Multiple-time-origin MSD (A^2) of the selected atoms vs lag index.

    The system centre of mass (all atoms, equal weights) is removed to cancel thermostat drift.
    """
    x = positions.astype(np.float64)
    if remove_com:
        x = x - x.mean(axis=1, keepdims=True)
    x = x[:, atom_mask]
    n = len(x)
    max_lag = max_lag or n // 2
    out = np.zeros(max_lag + 1)
    for lag in range(1, max_lag + 1):
        d = x[lag::origin_stride] - x[: n - lag : origin_stride][: len(x[lag::origin_stride])]
        out[lag] = (d**2).sum(-1).mean()
    return out


def diffusion_coefficient(time_ps: np.ndarray, msd_A2: np.ndarray, fit=(0.2, 0.8)):
    """D in cm^2/s from a linear fit MSD = 6 D t over the lag window fit[0]..fit[1] of the range."""
    n = len(msd_A2)
    lo, hi = max(1, int(fit[0] * (n - 1))), int(fit[1] * (n - 1))
    t = time_ps[lo : hi + 1]
    slope, intercept = np.polyfit(t, msd_A2[lo : hi + 1], 1)
    D_A2_ps = slope / 6.0
    return {"D_cm2_s": D_A2_ps * 1e-4, "D_A2_ps": D_A2_ps, "fit_window_ps": [float(t[0]), float(t[-1])],
            "intercept_A2": float(intercept)}


def arrhenius(temps_K, D_cm2_s):
    """Fit ln D = ln D0 - Ea / (kB T). Returns Ea (eV), D0 and the fit's standard error on Ea."""
    T = np.asarray(temps_K, dtype=float)
    D = np.asarray(D_cm2_s, dtype=float)
    ok = D > 0
    if ok.sum() < 2:
        return {"Ea_eV": None, "D0_cm2_s": None, "Ea_stderr_eV": None, "n_points": int(ok.sum())}
    x, y = 1.0 / (KB_EV * T[ok]), np.log(D[ok])
    (m, b), cov = np.polyfit(x, y, 1, cov=True) if ok.sum() > 2 else (np.polyfit(x, y, 1), None)
    err = float(np.sqrt(cov[0, 0])) if cov is not None else None
    return {"Ea_eV": float(-m), "D0_cm2_s": float(np.exp(b)), "Ea_stderr_eV": err, "n_points": int(ok.sum())}


def ps4_vectors(positions, numbers, cell, ps_cut: float = 2.5):
    """Unit P->S vectors [frames, n_P*4, 3]; S partners assigned at frame 0 (minimum image).

    Also returns the max P-S distance seen, to flag broken PS4 units.
    """
    from ..graph import neighbor_list

    cell = np.asarray(cell)
    p_idx = np.where(numbers == 15)[0]
    s_idx = np.where(numbers == 16)[0]
    x0 = positions[0].astype(np.float64)
    ei, S = neighbor_list(x0, cell, True, ps_cut)
    pairs, shifts = [], []
    for p in p_idx:
        m = (ei[0] == p) & np.isin(ei[1], s_idx)
        js, sh = ei[1][m], S[m]
        d = np.linalg.norm(x0[js] - x0[p] + sh @ cell, axis=1)
        order = np.argsort(d)[:4]
        if len(order) != 4:
            raise ValueError(f"P {p} has {len(order)} S within {ps_cut} A at frame 0")
        pairs += [(p, js[k]) for k in order]
        shifts += [sh[k] @ cell for k in order]
    pairs, shifts = np.array(pairs), np.array(shifts)
    v = positions[:, pairs[:, 1]].astype(np.float64) - positions[:, pairs[:, 0]] + shifts[None]
    r = np.linalg.norm(v, axis=-1)
    return v / r[..., None], float(r.max())


def orientation_acf(u: np.ndarray, max_lag: int | None = None, origin_stride: int = 1):
    """C1(t) = <u(0).u(t)>, C2(t) = <P2(u(0).u(t))>, averaged over vectors and time origins."""
    n = len(u)
    max_lag = max_lag or n // 2
    c1, c2 = np.ones(max_lag + 1), np.ones(max_lag + 1)
    for lag in range(1, max_lag + 1):
        a, b = u[: n - lag : origin_stride], u[lag::origin_stride]
        k = min(len(a), len(b))
        cos = (a[:k] * b[:k]).sum(-1)
        c1[lag] = cos.mean()
        c2[lag] = (1.5 * cos**2 - 0.5).mean()
    return c1, c2


def integral_time(time_ps, c):
    """Correlation time = integral of C(t) up to its first zero crossing (or the end)."""
    neg = np.where(c <= 0)[0]
    end = neg[0] if len(neg) else len(c)
    return float(np.trapezoid(c[:end], time_ps[:end])) if end > 1 else 0.0


def analyse_trajectory(traj: dict, msd_max_frac: float = 0.5) -> dict:
    """All per-temperature dynamics observables from a loaded traj.npz dict."""
    pos, num, cell = traj["positions"], traj["numbers"], traj["cell"]
    t = traj["time_ps"] - traj["time_ps"][0]
    max_lag = max(2, int(msd_max_frac * len(t)))
    li = num == 3
    m = msd(pos, li, max_lag=max_lag)
    lag_t = t[: max_lag + 1]
    D = diffusion_coefficient(lag_t, m)
    u, r_ps_max = ps4_vectors(pos, num, cell)
    c1, c2 = orientation_acf(u, max_lag=max_lag)
    return {
        "lag_ps": lag_t, "msd_Li_A2": m, "C1": c1, "C2": c2,
        "summary": {
            **D,
            "msd_Li_final_A2": float(m[-1]),
            "tau_C1_ps": integral_time(lag_t, c1),
            "tau_C2_ps": integral_time(lag_t, c2),
            "C2_at_max_lag": float(c2[-1]),
            "max_P_S_distance_A": r_ps_max,
            "mean_T_K": float(np.mean(traj["temperature"])),
        },
    }
