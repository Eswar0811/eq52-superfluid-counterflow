"""NEXT-STEPS Step 6 — combine PINN (Kaggle) and baseline results, apply the pre-registered criterion, plot.

usage (from src/): python step6_analyse.py <dir with step6_pinn_*.json>
writes ../results/step6_summary.json and ../figures/step6_real_data.png
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import step6_common as s6

RES = os.path.join(s6.HERE, "..", "results")
FIG = os.path.join(s6.HERE, "..", "figures")


def evaluate(T_grid, G_grid, P, truth=None, n=None):
    Td = s6.data_temperatures(P)
    out = {}
    ds = s6.data_space(P, lambda T: np.interp(T, T_grid, G_grid), n) if n is not None else {}
    for k, T in Td.items():
        G = np.interp(T, T_grid, G_grid)
        row = dict(dev_vs_nist_mean=float(np.mean(G / s6.G_nist(T) - 1)), dev_vs_nist_max=float(np.max(np.abs(G / s6.G_nist(T) - 1))),
                   dev_vs_dimotakis_mean=float(np.mean(G / s6.G_dimotakis(T) - 1)))
        if truth is not None:
            row["err_vs_truth_max"] = float(np.max(np.abs(G / truth(T) - 1)))
        if k in ds:
            row["data_rms_frac"], row["data_max_frac"] = ds[k]["rms_frac"], ds[k]["max_frac"]
        out[k] = row
    return out


def main(pinn_dir):
    P = s6.load()
    Pset = dict(real=P, replay=P, realcut=s6.load(exit_cut=True))
    rows = []
    for f in sorted(glob.glob(f"{pinn_dir}/step6_pinn_*.json")):
        r = json.load(open(f))
        Pd = Pset[r["dataset"]]
        ev = evaluate(np.array(r["T_grid"]), np.array(r["G_grid"]), Pd, s6.G_nist if r["dataset"] == "replay" else None,
                      n=r["n"] if r["dataset"] != "replay" else None)
        rows.append(dict(method="PINN", dataset=r["dataset"], n_mode=r["n_mode"], seed=r["seed"], n=r["n"],
                         data_loss=r["final"]["data"], profiles=ev, T_grid=r["T_grid"], G_grid=r["G_grid"]))
    B = json.load(open(f"{RES}/step6_baseline.json"))
    summ = {}
    for ds in ("real", "realcut", "replay"):
        for m in ("3.4", "3.0", "free"):
            g = [r for r in rows if r["dataset"] == ds and r["n_mode"] == m]
            if not g:
                continue
            key = "err_vs_truth_max" if ds == "replay" else "dev_vs_nist_max"
            prof = {k: dict(mean_dev_vs_nist=float(np.mean([r["profiles"][k]["dev_vs_nist_mean"] for r in g])),
                            max_abs=float(np.max([r["profiles"][k][key] for r in g])),
                            mean_dev_vs_dimotakis=float(np.mean([r["profiles"][k]["dev_vs_dimotakis_mean"] for r in g])))
                    for k in g[0]["profiles"]}
            if ds != "replay":   # fix guide 6.2: primary criterion in data space (max misfit / measured rise)
                for k in prof:
                    prof[k]["data_rms_frac_mean"] = float(np.mean([r["profiles"][k]["data_rms_frac"] for r in g]))
                    prof[k]["data_max_frac_max"] = float(np.max([r["profiles"][k]["data_max_frac"] for r in g]))
                ndata = sum(all(r["profiles"][k]["data_max_frac"] < 0.10 for k in r["profiles"]) for r in g)
                ratio = [s6.ratio_at_flux(lambda T, r=r: np.interp(T, r["T_grid"], r["G_grid"]), r["n"], Pset[ds]) for r in g]
            npass = sum(all(r["profiles"][k][key] < 0.10 for k in r["profiles"]) for r in g)
            summ[f"PINN_{ds}_n{m}"] = dict(runs=len(g), n_mean=float(np.mean([r["n"] for r in g])), n_std=float(np.std([r["n"] for r in g])),
                                         profiles=prof, pass_10pct=f"{npass}/{len(g)}", criterion=key)
            if ds != "replay":
                summ[f"PINN_{ds}_n{m}"].update(pass_10pct_data_space=f"{ndata}/{len(g)}",
                                              ratio_at_qgm_mean=float(np.mean([q["ratio_at_qgm"] for q in ratio])),
                                              ratio_range_mean=[float(np.mean([q["ratio_range"][i] for q in ratio])) for i in (0, 1)])
    json.dump(dict(pinn=summ, baseline=dict(real=B["real"], realcut=B.get("realcut"), replay_modes=sorted({r["n_mode"] for r in B["replay"]}))),
              open(f"{RES}/step6_summary.json", "w"), indent=1, default=float)

    print(f"{'run':24} | runs | n          | 4_1 (1.30 K)        | 4_2 (1.41 K)        | 4_3 (1.61 K)        | <10%")
    for k, v in summ.items():
        cells = " | ".join(f"{100 * p['mean_dev_vs_nist']:+5.0f}% (|max| {100 * p['max_abs']:4.0f}%)" for p in v["profiles"].values())
        print(f"{k:24} | {v['runs']:4} | {v['n_mean']:.3f}±{v['n_std']:.3f} | {cells} | {v['pass_10pct']}")
        if "pass_10pct_data_space" in v:
            print(f"{'':24}   data space rms/max of measured rise: " + " | ".join(
                f"{kk} {100 * p['data_rms_frac_mean']:.1f}/{100 * p['data_max_frac_max']:.1f}%" for kk, p in v["profiles"].items())
                  + f" | <10%: {v['pass_10pct_data_space']} | G/G_nist at q_gm {v['ratio_at_qgm_mean']:.3f} (range {v['ratio_range_mean'][0]:.3f}-{v['ratio_range_mean'][1]:.3f})")

    # figure: G(T) real-data fits vs references, at q_ref = 1 W/cm^2
    T = np.linspace(1.27, 1.66, 300)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax[0].semilogy(T, s6.G_nist(T), "k-", lw=2, label="NIST TN 1334 (n = 3 law)")
    ax[0].semilogy(T, s6.G_dimotakis(T), "k--", lw=1.5, label="Dimotakis A(T) fit (n = 3)")
    for m, col in (("3.4", "C0"), ("3.0", "C1"), ("free", "C2")):
        for r in [r for r in rows if r["dataset"] == "real" and r["n_mode"] == m]:
            ax[0].semilogy(r["T_grid"], r["G_grid"], color=col, lw=0.8, alpha=0.6, label=f"PINN, n = {m}" if r["seed"] == 0 else None)
    for b, col in zip(B["real"], ("C0", "C1", "C2")):
        c = np.array(b["logG_knots"])
        ax[0].semilogy(T, np.exp(s6.logG_spline(c)(T)), color=col, ls=":", lw=2, label=f"baseline, n = {b['n_mode']}")
    for k, p in P.items():
        ax[0].axvspan(p["T"].min(), p["T"].max(), color="gray", alpha=0.2)
    ax[0].set_xlabel("T [K]"); ax[0].set_ylabel("G(T) = gradient at 1 W/cm² [K/m]"); ax[0].legend(fontsize=7)
    ax[0].set_title("Real data (grey = temperatures covered by data)", fontsize=9)
    for k, p in P.items():
        ax[1].plot(p["x"], 1e3 * (p["T"] - p["T"].min()), ".", ms=3, label=f"Fig {k.replace('_', '.')}: q = {p['q']} W/cm²")
    ax[1].set_xlabel("x [cm] (0 = channel exit)"); ax[1].set_ylabel("T − T_min [mK]"); ax[1].legend(fontsize=7)
    ax[1].set_title("Digitised Dimotakis (1972) Model II profiles", fontsize=9)
    plt.tight_layout(); os.makedirs(FIG, exist_ok=True); plt.savefig(f"{FIG}/step6_real_data.png", dpi=150)
    print("figure ->", f"{FIG}/step6_real_data.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else RES)
