"""PBEsol reference for beta-Li3PS4 Li diffusion from Gigli et al., Chem. Mater. 2024, 36, 1482.

Source: Materials Cloud Archive doi:10.24435/materialscloud:qy-gv, MaterialsCloudArchive-ChemMat2024.zip,
raw-data-4-figures/Fig8-elec-conductivity/NEcond_beta_PBEsol.txt (and GKcond_beta_PBEsol.txt):
columns T [K], sigma [S/m], error [S/m] (block analysis), for MD initialised in the beta phase.
These are MD results from their PBEsol-trained ML potential (not direct DFT-MD).

The Nernst-Einstein conductivity is built from Li self-diffusion (Haven ratio 1):
    sigma_NE = n_Li e^2 D / (kB T)  ->  D = sigma_NE kB T / (n_Li e^2)
Ea from ln(sigma_NE T) vs 1/(kB T) is independent of n_Li; D(T) needs n_Li, for which we use our own
beta cell (48 Li in 12.2 x 16.0 x 13.1 A, the same PBEsol-relaxed lattice). That is an assumption at
the few-% level in D only, not in Ea.
"""
from __future__ import annotations

import numpy as np

from .dynamics import KB_EV

E_CHARGE = 1.602176634e-19  # C
KB_J = 1.380649e-23  # J/K
NE_FILE = "raw-data-4-figures/Fig8-elec-conductivity/NEcond_beta_PBEsol.txt"
GK_FILE = "raw-data-4-figures/Fig8-elec-conductivity/GKcond_beta_PBEsol.txt"
CITATION = ("Gigli et al., Chem. Mater. 2024, 36, 1482; Materials Cloud Archive doi:10.24435/materialscloud:qy-gv, "
            "Fig. 8 data (NEcond_beta_PBEsol.txt)")


def load(path):
    a = np.loadtxt(path)
    return a[:, 0], a[:, 1], a[:, 2]


def fit_sigma_T(T, sigma, err=None):
    """Arrhenius fit of sigma*T: ln(sigma T) = ln A - Ea/(kB T). Weighted by relative errors if given."""
    x, y = 1.0 / (KB_EV * T), np.log(sigma * T)
    w = None if err is None else sigma / np.maximum(err, 1e-12)  # 1 / sigma_lny
    (m, b), cov = np.polyfit(x, y, 1, w=w, cov="unscaled" if w is not None else True)
    return {"Ea_eV": float(-m), "Ea_stderr_eV": float(np.sqrt(cov[0, 0])), "lnA": float(b)}


def diffusion_from_ne(T, sigma, n_li_per_A3):
    n = n_li_per_A3 * 1e30  # m^-3
    D_m2_s = sigma * KB_J * T / (n * E_CHARGE**2)
    return D_m2_s * 1e4  # cm^2/s


def beta_reference(archive_root: str, n_li_per_A3: float, t_range=(600.0, 800.0)) -> dict:
    T, s, e = load(f"{archive_root}/{NE_FILE}")
    Tg, sg, eg = load(f"{archive_root}/{GK_FILE}")
    m = (T >= t_range[0] - 1) & (T <= t_range[1] + 1)
    mg = (Tg >= t_range[0] - 1) & (Tg <= t_range[1] + 1)
    ne = fit_sigma_T(T[m], s[m], e[m])
    gk = fit_sigma_T(Tg[mg], sg[mg], eg[mg])
    D = diffusion_from_ne(T[m], s[m], n_li_per_A3)
    D_err = D * e[m] / s[m]
    return {
        "source": CITATION,
        "fit_range_K": list(t_range),
        "n_points": int(m.sum()),
        "Ea_NE_eV": ne["Ea_eV"], "Ea_NE_stderr_eV": ne["Ea_stderr_eV"],
        "Ea_GK_eV": gk["Ea_eV"], "Ea_GK_stderr_eV": gk["Ea_stderr_eV"],
        "n_Li_per_A3_assumed": n_li_per_A3,
        "T_K": T[m].tolist(), "sigma_NE_S_m": s[m].tolist(), "sigma_NE_err_S_m": e[m].tolist(),
        "D_cm2_s": D.tolist(), "D_err_cm2_s": D_err.tolist(),
    }
