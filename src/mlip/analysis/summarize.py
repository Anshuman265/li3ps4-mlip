"""Final results: results/summary.md + results/figures/*.png from the per-run result files.

    python -m mlip.analysis.summarize            # missing runs are shown as pending

Reads, per run: results/<run>/eval_test.json, results/<run>/tasks12.json, results/<run>/md/analysis.json,
results/<run>/md/curves.npz; and results/reference/beta_li3ps4_pbesol_gigli2024.json.
"""
from __future__ import annotations

import json
import os

import numpy as np

RUNS = [("schnet", "SchNet"), ("nequip", "NequIP (l=1)"), ("mace_ref", "MACE (published, ref.)")]
# Validated categorical slots 1-3 (all-pairs pass, light surface); fixed per model, never by rank.
COLORS = {"schnet": "#257de0", "nequip": "#f47230", "mace_ref": "#00b894"}
MARKERS = {"schnet": "o", "nequip": "s", "mace_ref": "D"}
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#191919"
TEMPS = ["600K", "700K", "800K"]


def _load(path):
    if not os.path.exists(path):
        return None
    if path.endswith(".npz"):
        return dict(np.load(path))
    with open(path) as f:
        return json.load(f)


def collect(root="results"):
    data = {}
    for run, name in RUNS:
        data[run] = {
            "name": name,
            "eval": _load(f"{root}/{run}/eval_test.json"),
            "tasks": _load(f"{root}/{run}/tasks12.json"),
            "md": _load(f"{root}/{run}/md/analysis.json"),
            "curves": _load(f"{root}/{run}/md/curves.npz"),
        }
    ref = _load(f"{root}/reference/beta_li3ps4_pbesol_gigli2024.json")
    return data, ref


def _f(x, fmt="{:.1f}"):
    return "pending" if x is None else fmt.format(x)


def _stability(md):
    if md is None:
        return "pending"
    out = []
    for T in TEMPS:
        e = md["per_temperature"].get(T)
        if e is None:
            out.append(f"{T}: –")
            continue
        s = e["md"]
        if s["status"] == "ok":
            out.append(f"{T}: stable {s['equil_ps'] + s['prod_ps']:.0f} ps")
        else:
            st = s.get("prod", s.get("equil", {}))
            out.append(f"{T}: unstable at {st.get('stop_time_ps')} ps")
    return "; ".join(out)


def model_table(run, d, ref) -> str:
    ev = d["eval"]["metrics"] if d["eval"] else None
    tk = d["tasks"]
    md = d["md"]
    ea_ref = ref["Ea_NE_eV"] if ref else None
    rows = [
        ("Test E MAE, overall (meV/atom)", _f(ev and ev["overall"]["e_mae_meV_atom"], "{:.2f}")),
        ("Test F MAE, overall (meV/Å)", _f(ev and ev["overall"]["f_mae_meV_A"])),
        ("Test E MAE, Li3PS4 (meV/atom)", _f(ev and ev["Li3PS4"]["e_mae_meV_atom"], "{:.2f}")),
        ("Test F MAE, Li3PS4 (meV/Å)", _f(ev and ev["Li3PS4"]["f_mae_meV_A"])),
        ("Task 1 RMSE(E_f) (meV/atom)", _f(tk and tk["task1"]["rmse_Ef_meV_atom"], "{:.2f}")),
        ("Task 2 E MAE (meV/atom)", _f(tk and tk["task2"]["energy_mae_meV_atom"], "{:.2f}")),
        ("Task 2 F RMSE (meV/Å)", _f(tk and tk["task2"]["force_rmse_meV_A"])),
        ("MD stability (β-Li3PS4, 128 atoms)", _stability(md)),
        ("NVE drift, 700 K (meV/atom/ps)",
         _f(md and md["per_temperature"]["700K"].get("nve", {}).get("drift_meV_atom_per_ps"), "{:+.1e}")),
    ]
    ref_D = dict(zip([f"{round(t)}K" for t in ref["T_K"]], ref["D_cm2_s"])) if ref else {}
    for T in TEMPS:
        dyn = md and md["per_temperature"].get(T, {}).get("dynamics")
        val = "pending" if not dyn else f"{dyn['D_cm2_s']:.2e} (T̄ = {dyn['mean_T_K']:.0f} K)"
        rows.append((f"D_Li, {T} (cm²/s) [PBEsol ref.]", f"{val} [{ref_D.get(T, float('nan')):.2e}]"))
    arr = md and md.get("arrhenius")
    ea = arr and arr["Ea_eV"]
    rows.append(("Ea, fit on measured T (eV) [PBEsol ref.]",
                 f"{_f(ea, '{:.3f}')} ± {_f(arr and arr['Ea_stderr_eV'], '{:.3f}')} [{_f(ea_ref, '{:.3f}')}]"))
    rows.append(("Ea − Ea(ref) (eV)", _f(None if ea is None or ea_ref is None else ea - ea_ref, "{:+.3f}")))
    c2 = []
    for T in TEMPS:
        dyn = md and md["per_temperature"].get(T, {}).get("dynamics")
        c2.append(f"{T}: {dyn['C2_at_max_lag']:.2f}" if dyn else f"{T}: pending")
    lag = d["curves"]["700K_lag_ps"][-1] if d["curves"] is not None and "700K_lag_ps" in d["curves"] else None
    rows.append((f"PS4 C2 at max lag ({_f(lag, '{:.0f}')} ps)", "; ".join(c2)))
    lines = [f"### {d['name']}", "", "| quantity | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines) + "\n"


def comparison_table(data, ref) -> str:
    lines = [
        "| model | Li3PS4 F MAE (meV/Å) | overall F MAE (meV/Å) | Task 1 RMSE(E_f) (meV/atom) | Task 2 F RMSE (meV/Å) "
        "| D_Li 700 K (cm²/s) | Ea (eV) | Ea − ref (eV) | PS4 C2(max lag), 700 K |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run, d in data.items():
        ev = d["eval"]["metrics"] if d["eval"] else None
        md, tk = d["md"], d["tasks"]
        arr = md and md.get("arrhenius")
        dyn = md and md["per_temperature"].get("700K", {}).get("dynamics")
        ea = arr and arr["Ea_eV"]
        lines.append(
            f"| {d['name']} | {_f(ev and ev['Li3PS4']['f_mae_meV_A'])} | {_f(ev and ev['overall']['f_mae_meV_A'])} "
            f"| {_f(tk and tk['task1']['rmse_Ef_meV_atom'], '{:.1f}')} | {_f(tk and tk['task2']['force_rmse_meV_A'])} "
            f"| {_f(dyn and dyn['D_cm2_s'], '{:.2e}')} | {_f(ea, '{:.3f}')} ± {_f(arr and arr['Ea_stderr_eV'], '{:.3f}')} "
            f"| {_f(None if ea is None else ea - ref['Ea_NE_eV'], '{:+.3f}')} | {_f(dyn and dyn['C2_at_max_lag'], '{:.2f}')} |"
        )
    D700 = dict(zip([round(t) for t in ref["T_K"]], ref["D_cm2_s"]))[700]
    lines.append(f"| **PBEsol reference** (Gigli et al. 2024) | – | – | – | – | {D700:.2e} "
                 f"| {ref['Ea_NE_eV']:.3f} ± {ref['Ea_NE_stderr_eV']:.3f} | 0 | – |")
    return "\n".join(lines) + "\n"


def tasks_table(data) -> str:
    lines = [
        "| model | Task 1 RMSE(E_f) (meV/atom) | Task 2 E MAE (meV/atom) | Task 2 F RMSE (meV/Å) |",
        "|---|---:|---:|---:|",
    ]
    for run, d in data.items():
        tk = d["tasks"]
        lines.append(f"| {d['name']} | {_f(tk and tk['task1']['rmse_Ef_meV_atom'], '{:.2f}')} "
                     f"| {_f(tk and tk['task2']['energy_mae_meV_atom'], '{:.2f}')} "
                     f"| {_f(tk and tk['task2']['force_rmse_meV_A'])} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figures(data, ref, out_dir="results/figures"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.labelcolor": TEXT, "text.color": TEXT, "axes.titlesize": 12})
    os.makedirs(out_dir, exist_ok=True)
    have_md = {r: d for r, d in data.items() if d["md"] is not None and d["md"].get("arrhenius")}

    # (a) headline: Li3PS4 force MAE vs Ea error
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    _style(ax)
    ax.axhline(0, color=REF, lw=1.5, ls="--", zorder=1)
    ax.text(0.99, 0.0, " PBEsol reference Ea", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            color=TEXT2, fontsize=9)
    for run, d in have_md.items():
        if d["eval"] is None:
            continue
        x = d["eval"]["metrics"]["Li3PS4"]["f_mae_meV_A"]
        a = d["md"]["arrhenius"]
        y = a["Ea_eV"] - ref["Ea_NE_eV"]
        ax.errorbar(x, y, yerr=a["Ea_stderr_eV"], fmt=MARKERS[run], ms=9, color=COLORS[run], mec="white",
                    mew=1.5, ecolor=COLORS[run], elinewidth=2, capsize=0, zorder=3, label=d["name"])
        ax.annotate(d["name"], (x, y), xytext=(8, 6), textcoords="offset points", fontsize=10, color=TEXT)
    ax.set_xlabel("Li3PS4 test force MAE (meV/Å)")
    ax.set_ylabel("Ea(model) − Ea(PBEsol ref.) (eV)")
    ax.set_title("Force error vs. activation-energy error, β-Li3PS4", loc="left")
    ax.legend(frameon=False, loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/a_force_mae_vs_ea_error.png", dpi=200)
    plt.close(fig)

    # (b) Arrhenius
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    _style(ax)
    Tr, Dr, Er = np.array(ref["T_K"]), np.array(ref["D_cm2_s"]), np.array(ref["D_err_cm2_s"])
    ax.errorbar(1000 / Tr, Dr, yerr=Er, fmt="x", ms=7, color=REF, lw=1.5, label="PBEsol ref. (Gigli 2024, NE)")
    xr = np.linspace(1000 / 820, 1000 / 580, 50)
    kB = 8.617333262e-5
    D700 = Dr[np.argmin(abs(Tr - 700))]  # reference fit line, anchored at 700 K
    ax.plot(xr, D700 * np.exp(-ref["Ea_NE_eV"] / kB * (xr / 1000 - 1 / 700.0)), color=REF, lw=1.5, ls="--")
    for run, d in have_md.items():
        T = np.array([d["md"]["per_temperature"][t]["dynamics"]["mean_T_K"] for t in TEMPS
                      if "dynamics" in d["md"]["per_temperature"].get(t, {})])
        D = np.array([d["md"]["per_temperature"][t]["dynamics"]["D_cm2_s"] for t in TEMPS
                      if "dynamics" in d["md"]["per_temperature"].get(t, {})])
        a = d["md"]["arrhenius"]
        ax.plot(1000 / T, D, MARKERS[run], ms=9, color=COLORS[run], mec="white", mew=1.5,
                label=f"{d['name']}: Ea = {a['Ea_eV']:.2f} eV")
        ax.plot(xr, a["D0_cm2_s"] * np.exp(-a["Ea_eV"] / (kB * 1000 / xr)), color=COLORS[run], lw=2)
    ax.set_yscale("log")
    ax.set_xlabel("1000 / T (K⁻¹), measured mean T")
    ax.set_ylabel("Li self-diffusion D (cm²/s)")
    ax.set_title(f"Arrhenius, β-Li3PS4 (PBEsol ref. Ea = {ref['Ea_NE_eV']:.2f} eV)", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/b_arrhenius.png", dpi=200)
    plt.close(fig)

    # (c) RDF overlay, 700 K, small multiples
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, pair in zip(axes, ["Li-S", "P-S"]):
        _style(ax)
        for run, d in have_md.items():
            c = d["curves"]
            if c is None or f"700K_rdf_{pair}" not in c:
                continue
            ax.plot(c["700K_rdf_r"], c[f"700K_rdf_{pair}"], color=COLORS[run], lw=2, label=d["name"])
        ax.set_xlabel("r (Å)")
        ax.set_ylabel(f"g {pair}(r)")
        ax.set_title(f"{pair} RDF, 700 K", loc="left")
        ax.set_xlim(1.5, 6.0)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/c_rdf_LiS_PS_700K.png", dpi=200)
    plt.close(fig)

    # (d) PS4 C2(t), 700 K
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    _style(ax)
    ax.axhline(0, color=TEXT2, lw=1)
    for run, d in have_md.items():
        c = d["curves"]
        if c is None or "700K_C2" not in c:
            continue
        ax.plot(c["700K_lag_ps"], c["700K_C2"], color=COLORS[run], lw=2, label=d["name"])
        ax.annotate(d["name"], (c["700K_lag_ps"][-1], c["700K_C2"][-1]), xytext=(-4, -14 if c["700K_C2"][-1] < 0.6 else 6),
                    textcoords="offset points", ha="right", fontsize=9, color=TEXT)
    ax.set_xlabel("lag time (ps)")
    ax.set_ylabel("C2(t) = ⟨P2(u(0)·u(t))⟩, P→S vectors")
    ax.set_title("PS4 orientational autocorrelation, 700 K", loc="left")
    ax.set_ylim(-0.1, 1.02)
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.0, 0.12))
    fig.tight_layout()
    fig.savefig(f"{out_dir}/d_ps4_C2_700K.png", dpi=200)
    plt.close(fig)


def robustness_notes(data, ref) -> str:
    from .dynamics import arrhenius

    lines = ["Sensitivity of Ea to the low-temperature point (fit on 700 and 800 K only), and the Li MSD reached at",
             "the maximum lag at 600 K (one Li-Li hop is about 12 Å²; below that, D(600 K) is poorly sampled):", "",
             "| model | Ea, 3 points (eV) | Ea, 700-800 K only (eV) | Li MSD at max lag, 600 K (Å²) |",
             "|---|---:|---:|---:|"]
    for run, d in data.items():
        md = d["md"]
        if md is None or not md.get("arrhenius"):
            lines.append(f"| {d['name']} | pending | pending | pending |")
            continue
        dd = [md["per_temperature"][t]["dynamics"] for t in TEMPS]
        two = arrhenius([x["mean_T_K"] for x in dd[1:]], [x["D_cm2_s"] for x in dd[1:]])["Ea_eV"]
        lines.append(f"| {d['name']} | {md['arrhenius']['Ea_eV']:.3f} | {two:.3f} | {dd[0]['msd_Li_final_A2']:.1f} |")
    return "\n".join(lines) + "\n"


def write_summary(root="results"):
    data, ref = collect(root)
    parts = [
        "# Results summary", "",
        "β-Li3PS4, 128-atom cell; NVT Langevin 1 fs, 5 ps equilibration + 50 ps production at 600/700/800 K; "
        "10 ps NVE at 700 K. Ea from Arrhenius fits on the measured mean production temperature. "
        f"PBEsol reference: {ref['source']}, Nernst–Einstein, fit {ref['fit_range_K'][0]:.0f}–{ref['fit_range_K'][1]:.0f} K "
        f"({ref['n_points']} points); Green–Kubo gives {ref['Ea_GK_eV']:.3f} ± {ref['Ea_GK_stderr_eV']:.3f} eV.", "",
        "## Comparison", "", comparison_table(data, ref), "",
        "## LiPS-25 tasks 1–2 (static)", "",
        "Task 1: formation energies of 10 DFT-relaxed crystals (no MLIP relaxation). "
        "Task 2: errors along the DFT-labelled Li7P3S11 melt-quench trajectory (35 snapshots).", "",
        tasks_table(data), "",
        "## Robustness of Ea", "", robustness_notes(data, ref), "",
        "## Per model", "",
    ]
    parts += [model_table(run, d, ref) for run, d in data.items()]
    with open(f"{root}/summary.md", "w") as f:
        f.write("\n".join(parts))
    figures(data, ref, f"{root}/figures")
    return data, ref


if __name__ == "__main__":
    write_summary()
    print(open("results/summary.md").read())
