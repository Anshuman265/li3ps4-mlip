"""Aggregate one model's MD runs: <md_root>/<run>/<T>K/traj.npz -> analysis.json + curves.npz.

    python -m mlip.analysis.report --md-dir md/schnet
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from .dynamics import analyse_trajectory, arrhenius
from .structure import first_peak, partial_rdfs


def analyse_md_dir(md_dir: str, rdf_stride: int = 10) -> dict:
    temps, per_T, curves = [], {}, {}
    for d in sorted(glob.glob(os.path.join(md_dir, "*K"))):
        T = float(os.path.basename(d)[:-1])
        with open(os.path.join(d, "summary.json")) as f:
            summ = json.load(f)
        entry = {"md": summ}
        tp = os.path.join(d, "traj.npz")
        if os.path.exists(tp):
            traj = dict(np.load(tp))
            if len(traj["time_ps"]) >= 4:
                dyn = analyse_trajectory(traj)
                rdf = partial_rdfs(traj["positions"], traj["numbers"], traj["cell"], stride=rdf_stride)
                entry["dynamics"] = dyn["summary"]
                entry["rdf_first_peak"] = {k: first_peak(rdf["r"], v) for k, v in rdf.items() if k != "r"}
                key = f"{int(T)}K"
                curves.update({f"{key}_lag_ps": dyn["lag_ps"], f"{key}_msd_Li": dyn["msd_Li_A2"],
                               f"{key}_C1": dyn["C1"], f"{key}_C2": dyn["C2"], f"{key}_rdf_r": rdf["r"]})
                curves.update({f"{key}_rdf_{k}": v for k, v in rdf.items() if k != "r"})
        if "nve" in summ:
            entry["nve"] = summ["nve"]
        per_T[f"{int(T)}K"] = entry
        temps.append(T)
    usable = [per_T[f"{int(T)}K"] | {"T_target": T} for T in temps
              if "dynamics" in per_T[f"{int(T)}K"] and per_T[f"{int(T)}K"]["md"]["status"] == "ok"]
    arr = arr_target = None
    if usable:
        D = [u["dynamics"]["D_cm2_s"] for u in usable]
        # Fit on the measured mean production temperature (primary), target T kept for reference.
        arr = arrhenius([u["dynamics"]["mean_T_K"] for u in usable], D)
        arr["T_used"] = "measured mean production temperature"
        arr_target = arrhenius([u["T_target"] for u in usable], D)
    out = {"md_dir": md_dir, "per_temperature": per_T, "arrhenius": arr, "arrhenius_target_T": arr_target}
    with open(os.path.join(md_dir, "analysis.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    np.savez_compressed(os.path.join(md_dir, "curves.npz"), **curves)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--md-dir", required=True)
    p.add_argument("--rdf-stride", type=int, default=10)
    a = p.parse_args()
    print(json.dumps(analyse_md_dir(a.md_dir, a.rdf_stride), indent=2, default=float))


if __name__ == "__main__":
    main()
