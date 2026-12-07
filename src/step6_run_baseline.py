"""NEXT-STEPS Step 6 — classical baseline for Experiment 1 (real data) and Experiment 2 (synthetic replay).

Writes ../results/step6_baseline.json and step6_replay_data.json (the replay datasets, reused by the PINN job).
usage (from src/): python step6_run_baseline.py
"""
import json
import os

import numpy as np

import step6_common as s6

RES = os.path.join(s6.HERE, "..", "results")
MODES = [3.4, 3.0, "free"]


def summarise(fit, P, truth=None):
    Td = s6.data_temperatures(P)
    out = dict(method=fit["method"], n_mode=fit["n_mode"], n=fit["n"], T0=fit["T0"], chi2_red=fit["chi2_red"],
               logG_knots=fit["logG_knots"], profiles={})
    for k, T in Td.items():
        G = fit["G"](T)
        row = dict(T_range=[float(T.min()), float(T.max())], G_mean=float(G.mean()),
                   dev_vs_nist_max=float(np.max(np.abs(G / s6.G_nist(T) - 1))),
                   dev_vs_nist_mean=float(np.mean(G / s6.G_nist(T) - 1)),
                   dev_vs_dimotakis_mean=float(np.mean(G / s6.G_dimotakis(T) - 1)))
        if truth is not None:
            row["err_vs_truth_max"] = float(np.max(np.abs(G / truth(T) - 1)))
        out["profiles"][k] = row
    out["data_space"] = s6.data_space(P, fit["G"], fit["n"])
    out["data_space_nist_n3"] = s6.data_space(P, s6.G_nist, 3.0)
    out["ratio_vs_nist"] = s6.ratio_at_flux(fit["G"], fit["n"], P)
    out["pass_10pct_data_space"] = all(r["max_frac"] < 0.10 for r in out["data_space"].values())
    out["pass_10pct_vs_nist"] = all(r["dev_vs_nist_max"] < 0.10 for r in out["profiles"].values())
    if truth is not None:
        out["pass_10pct_vs_truth"] = all(r["err_vs_truth_max"] < 0.10 for r in out["profiles"].values())
    return out


def main():
    P = s6.load()
    real = [summarise(s6.fit_baseline(P, m), P) for m in MODES]
    bump = summarise(s6.fit_baseline(s6.load(include_bump=True), 3.4), s6.load(include_bump=True))
    Pc = s6.load(exit_cut=True)
    realcut = [summarise(s6.fit_baseline(Pc, m), Pc) for m in MODES]
    T0 = real[0]["T0"]                                   # replay uses the n = 3.4 fit's T(0) per profile
    replay_sets, replay = {}, []
    for seed in range(5):
        Q = s6.replay(P, T0, seed)
        replay_sets[seed] = {k: dict(q=v["q"], sigma=v["sigma"], x=v["x"].tolist(), T=v["T"].tolist()) for k, v in Q.items()}
        for m in MODES:
            r = summarise(s6.fit_baseline(Q, m, seed=seed), Q, truth=s6.G_nist)
            r["seed"] = seed
            replay.append(r)
    json.dump(dict(real=real, realcut=realcut, real_with_bump_n3p4=bump, replay=replay, replay_truth=dict(G="G_nist", n=3.4, T0=T0)),
              open(f"{RES}/step6_baseline.json", "w"), indent=1)
    json.dump(dict(T0=T0, sets=replay_sets), open(f"{RES}/step6_replay_data.json", "w"))

    print("EXPERIMENT 1 - real data, classical baseline (G at q_ref = 1 W/cm^2; deviation from NIST, mean over each profile's T range)")
    for r in real + [dict(bump, n_mode="3.4 (bump incl.)")]:
        print(f"  n {r['n_mode']:>16}: n={r['n']:.3f} chi2_red={r['chi2_red']:.2f} | " + " | ".join(
            f"{k} {100 * v['dev_vs_nist_mean']:+.0f}% (max {100 * v['dev_vs_nist_max']:.0f}%), vs Dimotakis {100 * v['dev_vs_dimotakis_mean']:+.0f}%"
            for k, v in r["profiles"].items()) + f" | pass10 vs NIST: {r['pass_10pct_vs_nist']}")
    print("DATA SPACE (fix guide 6.2): misfit of predicted T(x) as % of measured rise, rms / max; NIST = n 3 law")
    for lab, rs in (("all points", real), (f"exit cut x<-{s6.D_CM}", realcut)):
        r0 = rs[0]
        print(f"  [{lab}] NIST n=3: " + " | ".join(f"{k} {100*v['rms_frac']:.1f}/{100*v['max_frac']:.1f}%" for k, v in r0["data_space_nist_n3"].items()))
        for r in rs:
            rq = r["ratio_vs_nist"]
            print(f"  [{lab}] fit n {r['n_mode']:>5} (n={r['n']:.3f}): " + " | ".join(f"{k} {100*v['rms_frac']:.1f}/{100*v['max_frac']:.1f}%" for k, v in r["data_space"].items())
                  + f" | G/G_nist at q_gm={rq['q_geo_mean']:.2f} W/cm2: {rq['ratio_at_qgm']:.3f} (range {rq['ratio_range'][0]:.3f}-{rq['ratio_range'][1]:.3f})")
    print("EXPERIMENT 2 - synthetic replay (truth = NIST, n = 3.4), classical baseline, max error vs truth per profile")
    for m in MODES:
        rs = [r for r in replay if r["n_mode"] == str(m)]
        errs = {k: [r["profiles"][k]["err_vs_truth_max"] for r in rs] for k in rs[0]["profiles"]}
        print(f"  n {str(m):>5}: " + " | ".join(f"{k} {100 * np.mean(e):.1f}% (max {100 * np.max(e):.1f}%)" for k, e in errs.items())
              + f" | n {np.mean([r['n'] for r in rs]):.3f}±{np.std([r['n'] for r in rs]):.3f} | pass10: {sum(r['pass_10pct_vs_truth'] for r in rs)}/5")


if __name__ == "__main__":
    main()
