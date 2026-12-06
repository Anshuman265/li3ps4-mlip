"""Final results: results/summary.md + results/figures/*.png from the per-run result files.

    python -m mlip.analysis.summarize            # missing runs are shown as pending

Reads, per run: results/<run>/eval_test.json, results/<run>/tasks12.json,
results/<run>/md/seed<k>/{analysis.json,curves.npz} (k = 1..3); results/reference/beta_li3ps4_pbesol_gigli2024.json;
results/coordination/li_force_error_vs_cn.json; results/neb/<run>/neb.json; results/al/al_summary.json.
MD quantities are mean ± std (ddof=1) across seeds; Ea is fitted per seed on the measured mean temperature.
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


SEEDS = (1, 2, 3)


def _ms(x):
    """mean, std (ddof=1; 0 for one value), n of the non-None values."""
    x = np.array([v for v in x if v is not None], dtype=float)
    if not len(x):
        return None, None, 0
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0, len(x)


def aggregate_seeds(seeds: dict) -> dict | None:
    """seeds: {k: analysis.json dict} -> per-T and Ea statistics across seeds."""
    from .dynamics import arrhenius

    ok = {k: a for k, a in seeds.items() if a and a.get("arrhenius")}
    if not ok:
        return None
    agg = {"n_seeds": len(ok), "seeds": sorted(ok), "per_T": {}}
    for T in TEMPS:
        dyn = [a["per_temperature"].get(T, {}).get("dynamics") for a in ok.values()]
        dyn = [d for d in dyn if d]
        agg["per_T"][T] = {
            "D": _ms([d["D_cm2_s"] for d in dyn]), "T": _ms([d["mean_T_K"] for d in dyn]),
            "C2": _ms([d["C2_at_max_lag"] for d in dyn]), "msd": _ms([d["msd_Li_final_A2"] for d in dyn]),
            "D_seeds": [d["D_cm2_s"] for d in dyn], "T_seeds": [d["mean_T_K"] for d in dyn],
        }
    agg["Ea"] = _ms([a["arrhenius"]["Ea_eV"] for a in ok.values()])
    agg["Ea_seeds"] = [a["arrhenius"]["Ea_eV"] for a in ok.values()]
    two = []
    for a in ok.values():
        dd = [a["per_temperature"][t]["dynamics"] for t in TEMPS[1:]]
        two.append(arrhenius([x["mean_T_K"] for x in dd], [x["D_cm2_s"] for x in dd])["Ea_eV"])
    agg["Ea_700_800"] = _ms(two)
    agg["drift"] = _ms([a["per_temperature"]["700K"].get("nve", {}).get("drift_meV_atom_per_ps") for a in ok.values()])
    n_runs = n_stable = 0
    for a in seeds.values():
        for T in TEMPS:
            e = a and a["per_temperature"].get(T)
            if e:
                n_runs += 1
                n_stable += e["md"]["status"] == "ok"
    agg["stable"] = (n_stable, n_runs)
    # arrhenius line through the seed-mean ln D at the seed-mean T (for plotting)
    Tm = [agg["per_T"][t]["T"][0] for t in TEMPS]
    lnD = [float(np.mean(np.log(agg["per_T"][t]["D_seeds"]))) for t in TEMPS]
    agg["line"] = arrhenius(Tm, np.exp(lnD))
    return agg


def collect(root="results"):
    data = {}
    for run, name in RUNS:
        seeds = {k: _load(f"{root}/{run}/md/seed{k}/analysis.json") for k in SEEDS}
        curves = {k: _load(f"{root}/{run}/md/seed{k}/curves.npz") for k in SEEDS}
        data[run] = {
            "name": name,
            "eval": _load(f"{root}/{run}/eval_test.json"),
            "tasks": _load(f"{root}/{run}/tasks12.json"),
            "seeds": {k: v for k, v in seeds.items() if v},
            "curves": {k: v for k, v in curves.items() if v is not None},
            "agg": aggregate_seeds({k: v for k, v in seeds.items() if v}),
            "neb": _load(f"{root}/neb/{run}/neb.json"),
        }
    ref = _load(f"{root}/reference/beta_li3ps4_pbesol_gigli2024.json")
    extra = {"cn": _load(f"{root}/coordination/li_force_error_vs_cn.json"), "al": _load(f"{root}/al/al_summary.json"),
             "train": {r: _load(f"{root}/{r}/training.json") for r, _ in RUNS}}
    return data, ref, extra


def _f(x, fmt="{:.1f}"):
    return "pending" if x is None else fmt.format(x)


def _pm(ms, fmt="{:.3f}"):
    m, sd, n = ms if ms else (None, None, 0)
    if m is None:
        return "pending"
    return f"{fmt.format(m)} ± {fmt.format(sd)}" + ("" if n == 3 else f" (n={n})")


def _ea_err(agg, ref):
    if agg is None or agg["Ea"][0] is None:
        return None
    return agg["Ea"][0] - ref["Ea_NE_eV"]


# ------------------------------------------------------------------ tables
def model_table(run, d, ref) -> str:
    ev = d["eval"]["metrics"] if d["eval"] else None
    tk, agg = d["tasks"], d["agg"]
    rows = [
        ("Test E MAE, overall (meV/atom)", _f(ev and ev["overall"]["e_mae_meV_atom"], "{:.2f}")),
        ("Test F MAE, overall (meV/Å)", _f(ev and ev["overall"]["f_mae_meV_A"])),
        ("Test E MAE, Li3PS4 (meV/atom)", _f(ev and ev["Li3PS4"]["e_mae_meV_atom"], "{:.2f}")),
        ("Test F MAE, Li3PS4 (meV/Å)", _f(ev and ev["Li3PS4"]["f_mae_meV_A"])),
        ("Task 1 RMSE(E_f) (meV/atom)", _f(tk and tk["task1"]["rmse_Ef_meV_atom"], "{:.2f}")),
        ("Task 2 E MAE (meV/atom)", _f(tk and tk["task2"]["energy_mae_meV_atom"], "{:.2f}")),
        ("Task 2 F RMSE (meV/Å)", _f(tk and tk["task2"]["force_rmse_meV_A"])),
        ("MD runs stable for 55 ps", "pending" if agg is None else f"{agg['stable'][0]} / {agg['stable'][1]}"),
        ("NVE drift, 700 K (meV/atom/ps)", "pending" if agg is None else _pm(agg["drift"], "{:+.1e}")),
    ]
    ref_D = dict(zip([f"{round(t)}K" for t in ref["T_K"]], ref["D_cm2_s"]))
    for T in TEMPS:
        p = agg and agg["per_T"][T]
        val = "pending" if not p or p["D"][0] is None else f"{_pm(p['D'], '{:.2e}')} (T̄ = {p['T'][0]:.0f} K)"
        rows.append((f"D_Li, {T} (cm²/s) [PBEsol ref.]", f"{val} [{ref_D.get(T, float('nan')):.2e}]"))
    rows.append(("Ea, per-seed fit on measured T (eV) [PBEsol ref.]",
                 f"{_pm(agg and agg['Ea'])} [{ref['Ea_NE_eV']:.3f}]"))
    rows.append(("Ea, 700–800 K only (eV)", _pm(agg and agg["Ea_700_800"])))
    e = _ea_err(agg, ref)
    rows.append(("Ea − Ea(ref) (eV)", _f(e, "{:+.3f}")))
    rows.append(("PS4 C2 at max lag (25 ps), 700 K", _pm(agg and agg["per_T"]["700K"]["C2"], "{:.2f}")))
    rows.append(("Li MSD at max lag, 600 K (Å²)", _pm(agg and agg["per_T"]["600K"]["msd"], "{:.1f}")))
    lines = [f"### {d['name']}", "", "| quantity | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines) + "\n"


def comparison_table(data, ref) -> str:
    lines = [
        "| model | Li3PS4 F MAE (meV/Å) | overall F MAE (meV/Å) | Task 1 RMSE(E_f) (meV/atom) | Task 2 F RMSE (meV/Å) "
        "| D_Li 700 K (cm²/s) | Ea (eV) | Ea − ref (eV) | Ea 700–800 K (eV) | PS4 C2(25 ps), 700 K |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run, d in data.items():
        ev = d["eval"]["metrics"] if d["eval"] else None
        tk, agg = d["tasks"], d["agg"]
        lines.append(
            f"| {d['name']} | {_f(ev and ev['Li3PS4']['f_mae_meV_A'])} | {_f(ev and ev['overall']['f_mae_meV_A'])} "
            f"| {_f(tk and tk['task1']['rmse_Ef_meV_atom'], '{:.1f}')} | {_f(tk and tk['task2']['force_rmse_meV_A'])} "
            f"| {_pm(agg and agg['per_T']['700K']['D'], '{:.2e}')} | {_pm(agg and agg['Ea'])} "
            f"| {_f(_ea_err(agg, ref), '{:+.3f}')} | {_pm(agg and agg['Ea_700_800'])} "
            f"| {_pm(agg and agg['per_T']['700K']['C2'], '{:.2f}')} |"
        )
    D700 = dict(zip([round(t) for t in ref["T_K"]], ref["D_cm2_s"]))[700]
    lines.append(f"| **PBEsol reference** (Gigli et al. 2024) | – | – | – | – | {D700:.2e} "
                 f"| {ref['Ea_NE_eV']:.3f} ± {ref['Ea_NE_stderr_eV']:.3f} (fit) | 0 | – | – |")
    return "\n".join(lines) + "\n"


def seeds_table(data) -> str:
    lines = ["| model | seed | Ea (eV) | D 600 K | D 700 K | D 800 K (cm²/s) | T̄ 600/700/800 K | NVE drift 700 K (meV/atom/ps) |",
             "|---|---:|---:|---:|---:|---:|---|---:|"]
    for run, d in data.items():
        for k, a in sorted(d["seeds"].items()):
            if not a.get("arrhenius"):
                continue
            dyn = [a["per_temperature"][t]["dynamics"] for t in TEMPS]
            drift = a["per_temperature"]["700K"].get("nve", {}).get("drift_meV_atom_per_ps")
            lines.append(f"| {d['name']} | {k} | {a['arrhenius']['Ea_eV']:.3f} | "
                         + " | ".join(f"{x['D_cm2_s']:.2e}" for x in dyn)
                         + f" | {'/'.join(f'{x['mean_T_K']:.0f}' for x in dyn)} | {_f(drift, '{:+.1e}')} |")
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


def cn_table(data, cn) -> str:
    if not cn:
        return "pending\n"
    cn = {**cn, "models": {r: v for r, v in cn["models"].items() if r in data}}
    bins = [r["bin"] for r in next(iter(cn["models"].values()))]
    lines = ["| Li–S CN (S within 3.0 Å) | n Li atoms | " + " | ".join(f"{data[r]['name']} F MAE (meV/Å)" for r in cn["models"]) + " |",
             "|---|---:|" + "---:|" * len(cn["models"])]
    for i, b in enumerate(bins):
        n = next(iter(cn["models"].values()))[i]["n_Li"]
        lines.append(f"| {b} | {n} | " + " | ".join(_f(cn["models"][r][i]["f_mae_meV_A"]) for r in cn["models"]) + " |")
    return "\n".join(lines) + "\n"


def neb_profile_stats(neb: dict) -> dict:
    E = np.array(neb["energy_rel_eV"])
    up_f = max(E[i] - E[: i + 1].min() for i in range(len(E)))       # largest climb walking forward
    up_r = max(E[i] - E[i:].min() for i in range(len(E)))            # largest climb walking backward
    return {"forward": neb["barrier_forward_eV"], "reverse": neb["barrier_reverse_eV"], "dE": neb["delta_E_eV"],
            "span": float(E.max() - E.min()), "climb_f": float(up_f), "climb_r": float(up_r),
            "intermediate_min": float(E[1:-1].min()) < min(E[0], E[-1]) - 1e-3, "min_interior": float(E[1:-1].min())}


def neb_table(data) -> str:
    lines = ["| model | E_max − E_initial (eV) | E_max − E_final (eV) | ΔE final − initial (eV) | energy span max − min (eV) "
             "| largest forward / reverse climb (eV) | lowest interior image (eV) | converged (steps) |",
             "|---|---:|---:|---:|---:|---|---:|---|"]
    for run, d in data.items():
        n = d["neb"]
        if not n:
            lines.append(f"| {d['name']} | pending | | | | | | |")
            continue
        st = neb_profile_stats(n)
        lines.append(f"| {d['name']} | {st['forward']:.3f} | {st['reverse']:.3f} | {st['dE']:+.3f} | {st['span']:.3f} "
                     f"| {st['climb_f']:.3f} / {st['climb_r']:.3f} | {st['min_interior']:+.3f} "
                     f"| {'yes' if n['neb_converged'] else 'no'} ({n['neb_steps']}) |")
    return "\n".join(lines) + "\n"


def al_rows(al: dict, mace_agg: dict | None):
    """[(branch, n_added, Ea, Ea-err vs MACE, D600, D700, D800, heldout dict)]"""
    if not al:
        return []
    ea_m = mace_agg["Ea"][0] if mace_agg else None
    rows = []
    for k, r in sorted(al.get("rounds", {}).items(), key=lambda kv: int(kv[0])):
        md = al.get("md", {}).get(f"al_r{k}_m0")
        rows.append(("uncertainty", r["n_added"], md, r.get("heldout"), r))
    if "random" in al:
        rows.append(("random", al["random"]["n_added"], al.get("md", {}).get("al_rand_m0"), al["random"].get("heldout"),
                     al["random"]))
    out = []
    for br, n, md, ho, raw in rows:
        run = "al_rand_m0" if br == "random" else f"al_r{raw.get('round', len(out))}_m0"
        path = os.path.join("results", "al", "md", run, "analysis.json")
        if md and os.path.exists(path):
            pt = json.load(open(path))["per_temperature"]
            md = {**md, "D_cm2_s": [pt[T]["dynamics"]["D_cm2_s"] for T in TEMPS]}
        ea = md["Ea_eV"] if md else None
        out.append({"branch": br, "n_added": n, "Ea": ea, "Ea_err": None if ea is None or ea_m is None else ea - ea_m,
                    "Ea_se": md["Ea_stderr_eV"] if md else None, "heldout": ho, "D": md.get("D_cm2_s") if md else None,
                    "raw": raw})
    return out


def al_table(al, mace_agg) -> str:
    rows = al_rows(al, mace_agg)
    if not rows:
        return "pending\n"
    tgt = mace_agg["Ea"] if mace_agg else (None, None, 0)
    lines = [f"Target: MACE Ea = {_pm(tgt)} eV (3 seeds, Step 1). Student MD: member 0, one seed, v1 protocol.", "",
             "| branch | MACE-labelled frames added | student Ea (eV) | Ea − Ea(MACE) (eV) | D 600/700/800 K (cm²/s) "
             "| held-out ensemble σ_F, mean (meV/Å) | held-out F MAE vs MACE, member 0 (meV/Å) |",
             "|---|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        ho = r["heldout"] or {}
        D = "/".join(f"{x:.2e}" for x in r["D"]) if r["D"] else "pending"
        sig = _f(ho.get("sigma_mean_meV_A")) if r["branch"] == "uncertainty" else "– (1 model)"
        lines.append(f"| {r['branch']} | {r['n_added']} | {_f(r['Ea'], '{:.3f}')} ± {_f(r['Ea_se'], '{:.3f}')} "
                     f"| {_f(r['Ea_err'], '{:+.3f}')} | {D} | {sig} "
                     f"| {_f((ho.get('member_f_mae_meV_A') or [None])[0])} |")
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


def _seed_curve(d, key):
    cs = [c[key] for c in d["curves"].values() if key in c]
    if not cs:
        return None
    n = min(len(c) for c in cs)
    return np.array([c[:n] for c in cs])


def figures(data, ref, extra, out_dir="results/figures"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.labelcolor": TEXT, "text.color": TEXT, "axes.titlesize": 12})
    os.makedirs(out_dir, exist_ok=True)
    have = {r: d for r, d in data.items() if d["agg"] is not None}
    kB = 8.617333262e-5

    # (a) Li3PS4 force MAE vs Ea error, error bars = std across seeds
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    _style(ax)
    ax.axhline(0, color=REF, lw=1.5, ls="--", zorder=1)
    ax.text(0.99, 0.0, " PBEsol reference Ea", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            color=TEXT2, fontsize=9)
    for run, d in have.items():
        if d["eval"] is None:
            continue
        x = d["eval"]["metrics"]["Li3PS4"]["f_mae_meV_A"]
        m, sd, n = d["agg"]["Ea"]
        y = m - ref["Ea_NE_eV"]
        ax.errorbar(x, y, yerr=sd, fmt=MARKERS[run], ms=9, color=COLORS[run], mec="white", mew=1.5,
                    ecolor=COLORS[run], elinewidth=2, capsize=4, zorder=3, label=f"{d['name']} (n={n} seeds)")
        ax.annotate(d["name"], (x, y), xytext=(8, 6), textcoords="offset points", fontsize=10, color=TEXT)
    ax.set_xlabel("Li3PS4 test force MAE (meV/Å)")
    ax.set_ylabel("Ea(model) − Ea(PBEsol ref.) (eV)")
    ax.set_title("Force error vs. activation-energy error (mean ± std, seeds)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/a_force_mae_vs_ea_error.png", dpi=200)
    plt.close(fig)

    # (b) Arrhenius, seed mean ± std
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    _style(ax)
    Tr, Dr, Er = np.array(ref["T_K"]), np.array(ref["D_cm2_s"]), np.array(ref["D_err_cm2_s"])
    ax.errorbar(1000 / Tr, Dr, yerr=Er, fmt="x", ms=7, color=REF, lw=1.5, label="PBEsol ref. (Gigli 2024, NE)")
    xr = np.linspace(1000 / 820, 1000 / 570, 50)
    D700 = Dr[np.argmin(abs(Tr - 700))]
    ax.plot(xr, D700 * np.exp(-ref["Ea_NE_eV"] / kB * (xr / 1000 - 1 / 700.0)), color=REF, lw=1.5, ls="--")
    for run, d in have.items():
        a = d["agg"]
        T = np.array([a["per_T"][t]["T"][0] for t in TEMPS])
        D = np.array([a["per_T"][t]["D"][0] for t in TEMPS])
        Dsd = np.array([a["per_T"][t]["D"][1] for t in TEMPS])
        ax.errorbar(1000 / T, D, yerr=Dsd, fmt=MARKERS[run], ms=9, color=COLORS[run], mec="white", mew=1.5,
                    ecolor=COLORS[run], elinewidth=2, capsize=4,
                    label=f"{d['name']}: Ea = {a['Ea'][0]:.2f} ± {a['Ea'][1]:.2f} eV")
        ln = a["line"]
        ax.plot(xr, ln["D0_cm2_s"] * np.exp(-ln["Ea_eV"] / (kB * 1000 / xr)), color=COLORS[run], lw=2)
    ax.set_yscale("log")
    ax.set_xlabel("1000 / T (K⁻¹), measured mean T")
    ax.set_ylabel("Li self-diffusion D (cm²/s)")
    ax.set_title(f"Arrhenius, β-Li3PS4, mean ± std over seeds (ref. Ea = {ref['Ea_NE_eV']:.2f} eV)", loc="left",
                 fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/b_arrhenius.png", dpi=200)
    plt.close(fig)

    # (c) RDF overlay, 700 K, seed mean
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, pair in zip(axes, ["Li-S", "P-S"]):
        _style(ax)
        for run, d in have.items():
            g, r = _seed_curve(d, f"700K_rdf_{pair}"), _seed_curve(d, "700K_rdf_r")
            if g is None:
                continue
            ax.plot(r[0], g.mean(0), color=COLORS[run], lw=2, label=d["name"])
        ax.set_xlabel("r (Å)")
        ax.set_ylabel(f"g {pair}(r)")
        ax.set_title(f"{pair} RDF, 700 K (mean over seeds)", loc="left")
        ax.set_xlim(1.5, 6.0)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/c_rdf_LiS_PS_700K.png", dpi=200)
    plt.close(fig)

    # (d) PS4 C2(t), 700 K, seed mean with min-max band
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    _style(ax)
    ax.axhline(0, color=TEXT2, lw=1)
    for run, d in have.items():
        c2, lag = _seed_curve(d, "700K_C2"), _seed_curve(d, "700K_lag_ps")
        if c2 is None:
            continue
        ax.fill_between(lag[0], c2.min(0), c2.max(0), color=COLORS[run], alpha=0.18, lw=0)
        ax.plot(lag[0], c2.mean(0), color=COLORS[run], lw=2, label=f"{d['name']} (n={len(c2)})")
    ax.set_xlabel("lag time (ps)")
    ax.set_ylabel("C2(t) = ⟨P2(u(0)·u(t))⟩, P→S vectors")
    ax.set_title("PS4 orientational autocorrelation, 700 K (band: seed range)", loc="left", fontsize=11)
    ax.set_ylim(-0.1, 1.02)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/d_ps4_C2_700K.png", dpi=200)
    plt.close(fig)

    # (e) Li force MAE vs Li-S coordination
    cn = extra.get("cn")
    if cn:
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        _style(ax)
        first = next(iter(cn["models"].values()))
        bins = [r for r in first if r["bin"] != "all"]
        x = np.arange(len(bins))
        for run, rows in cn["models"].items():
            if run not in data:
                continue
            rows = [r for r in rows if r["bin"] != "all"]
            ax.plot(x, [r["f_mae_meV_A"] for r in rows], marker=MARKERS[run], ms=8, lw=2, color=COLORS[run],
                    mec="white", mew=1.5, label=data[run]["name"])
        ax.set_xticks(x, [f"{r['bin']}\n(n={r['n_Li']})" for r in bins])
        ax.set_xlabel("Li–S coordination number (S within 3.0 Å), test AIMD + iter frames")
        ax.set_ylabel("Li force MAE (meV/Å)")
        ax.set_ylim(bottom=0)
        ax.set_title("Li force error vs. coordination (all Li–P–S compositions)", loc="left")
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/e_li_force_error_vs_cn.png", dpi=200)
        plt.close(fig)

    # (f) NEB profiles
    if any(d["neb"] for d in data.values()):
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        _style(ax)
        ax.axhline(0, color=TEXT2, lw=1)
        for run, d in data.items():
            n = d["neb"]
            if not n:
                continue
            s = np.array(n["path_A"])
            ax.plot(s / s[-1], n["energy_rel_eV"], marker=MARKERS[run], ms=7, lw=2, color=COLORS[run], mec="white",
                    mew=1.2, label=f"{d['name']}: E_max − E_i = {n['barrier_forward_eV']:.2f}, "
                                   f"span = {neb_profile_stats(n)['span']:.2f} eV")
        ax.set_xlabel("normalised reaction coordinate")
        ax.set_ylabel("E − E(initial) (eV)")
        ax.set_title("Li vacancy hop (3.19 Å), β-Li3PS4, CI-NEB", loc="left")
        ax.legend(frameon=False, fontsize=9, loc="lower left")
        fig.tight_layout()
        fig.savefig(f"{out_dir}/f_neb_profiles.png", dpi=200)
        plt.close(fig)

    # (g) active learning: Ea error vs MACE and held-out ensemble spread vs frames added (small multiples)
    rows = al_rows(extra.get("al"), data["mace_ref"]["agg"])
    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        ax = axes[0]
        _style(ax)
        ax.axhline(0, color=REF, lw=1.5, ls="--")
        ax.text(0.99, 0.0, " MACE Ea (target)", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                color=TEXT2, fontsize=9)
        mace_sd = data["mace_ref"]["agg"]["Ea"][1] if data["mace_ref"]["agg"] else 0
        ax.axhspan(-mace_sd, mace_sd, color=GRID, alpha=0.6, lw=0)
        u = [r for r in rows if r["branch"] == "uncertainty" and r["Ea_err"] is not None]
        rnd = [r for r in rows if r["branch"] == "random" and r["Ea_err"] is not None]
        if u:
            ax.errorbar([r["n_added"] for r in u], [r["Ea_err"] for r in u], yerr=[r["Ea_se"] for r in u], fmt="-o",
                        color=AL_COLORS["uncertainty"], ms=8, mec="white", mew=1.5, lw=2, capsize=4,
                        label="uncertainty selection (3 rounds × 50)")
        if rnd:
            x0 = [r for r in u if r["n_added"] == 0]
            xs = ([0] if x0 else []) + [r["n_added"] for r in rnd]
            ys = ([x0[0]["Ea_err"]] if x0 else []) + [r["Ea_err"] for r in rnd]
            ax.plot(xs, ys, ls=":", color=AL_COLORS["random"], lw=2)
            ax.errorbar([r["n_added"] for r in rnd], [r["Ea_err"] for r in rnd], yerr=[r["Ea_se"] for r in rnd],
                        fmt="s", color=AL_COLORS["random"], ms=8, mec="white", mew=1.5, capsize=4,
                        label="random selection (150, one fine-tune)")
        ax.set_xlabel("MACE-labelled frames added")
        ax.set_ylabel("Ea(SchNet student) − Ea(MACE) (eV)")
        ax.set_title("Student Ea error vs. oracle", loc="left")
        ax.set_xticks([0, 50, 100, 150])
        ax.legend(frameon=False, fontsize=8.5)
        ax = axes[1]
        _style(ax)
        hu = [r for r in rows if r["branch"] == "uncertainty" and r["heldout"]]
        if hu:
            ax.plot([r["n_added"] for r in hu], [r["heldout"]["sigma_mean_meV_A"] for r in hu], "-o",
                    color=AL_COLORS["uncertainty"], ms=8, mec="white", mew=1.5, lw=2)
        ax.set_xlabel("MACE-labelled frames added")
        ax.set_ylabel("mean ensemble σ_F on held-out frames (meV/Å)")
        ax.set_title("Ensemble spread, held-out MACE frames", loc="left")
        ax.set_xticks([0, 50, 100, 150])
        ax.set_ylim(bottom=0)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/g_active_learning.png", dpi=200)
        plt.close(fig)


AL_COLORS = {"uncertainty": "#257de0", "random": "#f47230"}


# ----------------------------------------------------------------------------- v3: MACE-MP-0 fine-tuning
V3_RUNS = [("mp_zeroshot", "MACE-MP-0 zero-shot", 0), ("mp_ft100", "MACE-MP-0 FT-100", 100),
           ("mp_ft480", "MACE-MP-0 FT-480", 480)]
MP_COLOR = TEXT  # one series (frames added), drawn in ink; the v2 models keep their colours as reference lines


def _li3ps4(ev, key):
    return ev and ev["metrics"].get("Li3PS4", {}).get(key)


def _overall(ev, key):
    return ev and ev["metrics"].get("overall", {}).get(key)


def _cn_low(cn, run):
    rows = cn and cn["models"].get(run)
    return rows and next(r for r in rows if r["bin"] == "<=2")["f_mae_meV_A"]


def v3_rows(root, data, cn):
    rows = []
    for run, name, n in V3_RUNS:
        rows.append({"run": run, "name": name, "frames": n, "eval": _load(f"{root}/{run}/eval_test.json"),
                     "tasks": _load(f"{root}/{run}/tasks12.json"), "neb": _load(f"{root}/neb/{run}/neb.json"),
                     "train": _load(f"{root}/{run}/finetune.json")})
    for run, d in data.items():
        rows.append({"run": run, "name": d["name"], "frames": None, "eval": d["eval"], "tasks": d["tasks"],
                     "neb": d["neb"], "train": None})
    for r in rows:
        r["cn_low"] = _cn_low(cn, r["run"])
    return rows


def v3_table(rows) -> str:
    lines = ["| model | fine-tuning frames | Li3PS4 F MAE (meV/Å) | overall F MAE (meV/Å) | overall E MAE (meV/atom) "
             "| Task 1 RMSE(E_f) (meV/atom) | Task 2 E MAE (meV/atom) | Task 2 F RMSE (meV/Å) | Li F MAE, CN ≤ 2 (meV/Å) "
             "| NEB E_max − E_i (eV) | NEB energy span (eV) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        ev, tk, nb = r["eval"], r["tasks"], r["neb"]
        st = neb_profile_stats(nb) if nb else None
        fr = "–" if r["frames"] is None else str(r["frames"])
        lines.append(
            f"| {r['name']} | {fr} | {_f(_li3ps4(ev, 'f_mae_meV_A'))} | {_f(_overall(ev, 'f_mae_meV_A'))} "
            f"| {_f(_overall(ev, 'e_mae_meV_atom'))} | {_f(tk and tk['task1']['rmse_Ef_meV_atom'], '{:.2f}')} "
            f"| {_f(tk and tk['task2']['energy_mae_meV_atom'], '{:.2f}')} | {_f(tk and tk['task2']['force_rmse_meV_A'])} "
            f"| {_f(r['cn_low'])} | {_f(st and st['forward'], '{:.3f}')} | {_f(st and st['span'], '{:.3f}')} |")
    return "\n".join(lines) + "\n"


def v3_figure(rows, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mp = [r for r in rows if r["frames"] is not None]
    ref = [r for r in rows if r["frames"] is None]
    panels = [("Li3PS4 test-frame force MAE", lambda r: _li3ps4(r["eval"], "f_mae_meV_A")),
              ("Li force MAE, Li–S CN ≤ 2 (30 Li; 29 in non-Li3PS4 frames)", lambda r: r["cn_low"])]
    if not any(g(r) is not None for r in mp for _, g in panels):
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (title, get) in zip(axes, panels):
        _style(ax)
        xs = [r["frames"] for r in mp if get(r) is not None]
        ys = [get(r) for r in mp if get(r) is not None]
        ax.plot(xs, ys, color=MP_COLOR, lw=2, marker="o", ms=8, mec="white", mew=1.5,
                label="MACE-MP-0 (0 = zero-shot)")
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9, color=TEXT2)
        for r in ref:
            y = get(r)
            if y is None:
                continue
            ax.axhline(y, color=COLORS[r["run"]], lw=1.5, ls="--", label=f"{r['name']}, full LiPS-25 train")
        ax.set_xticks([0, 100, 480])
        ax.set_xlim(-25, 520)
        ax.set_xlabel("Li3PS4 fine-tuning frames")
        ax.set_ylabel("force MAE (meV/Å)")
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/h_foundation_finetune.png", dpi=200)
    plt.close(fig)


def write_summary(root="results"):
    data, ref, extra = collect(root)
    tr = extra["train"]
    nq = tr.get("nequip")
    parts = [
        "# Results summary (v2 + v3)", "",
        "β-Li3PS4, 128-atom cell; NVT Langevin 1 fs, 5 ps equilibration + 50 ps production at 600/700/800 K; "
        "10 ps NVE at 700 K; 3 MD seeds per model and temperature (seed = initial velocities + Langevin noise). "
        "Ea is fitted per seed on the measured mean production temperature and reported as mean ± std (ddof = 1) "
        "across seeds. "
        f"PBEsol reference: {ref['source']}, Nernst–Einstein, fit {ref['fit_range_K'][0]:.0f}–{ref['fit_range_K'][1]:.0f} K "
        f"({ref['n_points']} points); Green–Kubo gives {ref['Ea_GK_eV']:.3f} ± {ref['Ea_GK_stderr_eV']:.3f} eV.", "",
    ]
    if nq:
        parts += [f"NequIP (v2) was resumed from v1's epoch {nq['resumed_from_epoch']} and trained to convergence: "
                  f"{nq['note']}", ""]
    parts += [
        "## Comparison", "", comparison_table(data, ref), "",
        "## Per-seed MD results", "", seeds_table(data), "",
        "## LiPS-25 tasks 1–2 (static)", "",
        "Task 1: formation energies of 10 DFT-relaxed crystals (no MLIP relaxation). "
        "Task 2: errors along the DFT-labelled Li7P3S11 melt-quench trajectory (35 snapshots).", "",
        tasks_table(data), "",
        "## Li force error vs. Li–S coordination", "",
        "Per-atom Li force errors on the test-split AIMD and iter frames, binned by the number of S atoms within 3.0 Å "
        "(periodic). Force MAE over Cartesian components, as in the test-set tables.", "",
        cn_table(data, extra.get("cn")), "",
        "All three models are least accurate for under-coordinated Li (CN <= 2), and NequIP's advantage over SchNet "
        "is smallest there. The CN <= 2 bin holds only 30 Li atoms, and 29 of them are in test frames that are not "
        "Li3PS4, so it measures under-coordinated Li across Li–P–S compositions, not Li3PS4 hopping. It does not "
        "explain why force MAE does not track Ea; that cause stays open.", "",
        "## Li vacancy-hop NEB", "",
        "128-atom β-Li3PS4 cell, one Li removed (neutral vacancy, no charge compensation), the nearest Li (3.19 Å) hops "
        "into it; endpoints relaxed with each model (BFGS, fmax 0.01 eV/Å), climbing-image NEB with 7 interior images "
        "(IDPP, FIRE, fmax 0.05 eV/Å), fixed cell. MACE is the best available estimate here, not DFT. "
        "Endpoints are inequivalent sites, so forward and reverse barriers differ; where a profile has an interior "
        "minimum below both endpoints, the hop goes through an intermediate site and the energy span is the more "
        "meaningful barrier.", "",
        neb_table(data), "",
        "The NEB barriers do not match the MD Ea ranking: SchNet has the highest barrier here but the lowest Ea "
        "(NequIP a low barrier but the highest Ea). This single hop is therefore not the rate-limiting mechanism in "
        "the MD, and the NEB does not explain the Ea differences.", "",
        "## Active learning (SchNet student, MACE oracle)", "",
        al_table(extra.get("al"), data["mace_ref"]["agg"]), "",
        "Held-out force error (member 0 vs MACE) fell 139.5 -> 130.9 meV/Å over three rounds; Ea moved from -0.14 to "
        "+0.09 eV relative to MACE, overshooting the target. Each point is a single MD seed with a fit error of up to "
        "±0.12 eV, so no step is significant. The held-out ensemble std did not shrink (25.5 -> 33.1 meV/Å), so the "
        "uncertainty signal was weak. Labels come from MACE, not DFT.", "",
        "## v3: MACE-MP-0 fine-tuning (static, no MD)", "",
        "MACE-MP-0 medium (PBE, mace-torch 0.3.17) used zero-shot and naively fine-tuned (no MP replay) on 100 or all 480 "
        "Li3PS4 train frames, with E0s refit on each fine-tuning set, early stopping on the Li3PS4 val loss (patience 30), "
        "best checkpoint kept. Inference in float32. The v2 models (trained on the full LiPS-25 train split) are listed "
        "for comparison. NEB: the same single Li hop as v2, relaxed and run with each model.", "",
        v3_table(v3_rows(root, data, extra.get("cn"))), "",
        "Reading the v3 table:", "",
        "- Li3PS4 test frames (55 frames): fine-tuning lowers the force MAE from 203 (zero-shot) to 110 (FT-100) and "
        "77 meV/Å (FT-480), below SchNet and NequIP and close to the from-scratch MACE (74).",
        "- Everything outside Li3PS4 degrades after fine-tuning (overall E and F MAE, task 1, the RHS and dimer frames, "
        "non-Li3PS4 AIMD frames): naive fine-tuning on a single composition, with no MP replay, forgets the rest of "
        "LiPS-25. The E0s refit on Li3PS4-only data are not determined by it (all frames have nearly the same "
        "composition): the fits give Li E0 = +2.25 eV (FT-100) and +4.48 eV (FT-480) against -3.48 eV in MACE-MP-0, "
        "so FT-100/FT-480 energies on other compositions (overall E MAE, task 1, task 2 energies) are not meaningful.",
        "- Zero-shot energies carry the PBE→PBEsol offset and MACE-MP-0's own E0s (no refit), so its energy columns "
        "are not comparable either; task 1 (formation energies) cancels most of that offset.",
        "- The CN ≤ 2 bin has 30 Li atoms, and 29 of them are in test frames that are not Li3PS4 (other Li–P–S "
        "compositions in the AIMD and iter groups); only one is in a Li3PS4 frame. This column therefore measures "
        "under-coordinated Li across compositions, not Li3PS4 hopping specifically. The same holds for this bin in the "
        "v2 coordination table.",
        "- NEB: zero-shot and both fine-tunes give a nearly barrierless downhill hop with the same sign of ΔE as the "
        "from-scratch MACE; FT-480's profile (intermediate minimum −0.13 eV, span 0.15 eV) is closest to MACE's "
        "(−0.11 eV, 0.14 eV). No MD was run for the v3 models, so their Li transport (D, Ea) is not measured.", "",
        "## Per model", "",
    ]
    parts += [model_table(run, d, ref) for run, d in data.items()]
    with open(f"{root}/summary.md", "w") as f:
        f.write("\n".join(parts))
    figures(data, ref, extra, f"{root}/figures")
    v3_figure(v3_rows(root, data, extra.get("cn")), f"{root}/figures")
    return data, ref, extra


if __name__ == "__main__":
    write_summary()
    print(open("results/summary.md").read())
