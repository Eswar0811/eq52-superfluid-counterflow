"""Tables for the paper: PINN vs regularised baseline (CV and oracle), and transient results.

Usage (from src/):  python compare_methods.py            -> prints markdown tables, writes ../results/compare_summary.json
Reads: ../results/inv_*_seed*.json (PINN), ../results/basereg/*.json, ../results/basereg_oracle/*.json,
       ../results/transient/*.json, ../results/phase1ramp_*.json  (whatever exists)
"""
import collections
import glob
import json
import os

import numpy as np

S = {}


def group(paths, key):
    g = collections.defaultdict(list)
    for p in paths:
        r = json.load(open(p))
        g[key(p, r)].append(r)
    return g


def ms(v):
    v = np.array(v, dtype=float) * 100
    return f"{v.mean():.1f} ± {v.std():.1f}"


# ---- steady: PINN vs baseline ---------------------------------------------------------------
cv = group(glob.glob("../results/basereg/*.json"), lambda p, r: r["file"].rsplit("_seed", 1)[0])
orc = group(glob.glob("../results/basereg_oracle/*.json"), lambda p, r: r["file"].rsplit("_seed", 1)[0])
fixed = {os.path.basename(d).replace("basereg_lam", ""): group(glob.glob(f"{d}/*.json"), lambda p, r: r["file"].rsplit("_seed", 1)[0])
         for d in sorted(glob.glob("../results/basereg_lam*"))}
if cv:
    print("\n### Steady inverse: max f(T) error over 1.7-2.1 K (mean ± std over seeds, %)\n")
    fx = list(fixed)
    print("| dataset | PINN | baseline, lambda by CV | " + "".join(f"baseline, lambda = {L} | " for L in fx) +
          "baseline, oracle lambda (upper bound) | PINN rms | baseline-CV rms |")
    print("|---|---|---|" + "---|" * len(fx) + "---|---|---|")
    rows = {}
    for k in sorted(cv):
        pinn = [r["pinn_F_maxrel_band"] for r in cv[k]]
        prms = []
        for r in cv[k]:
            f = f"../results/{r['file']}.json"
            if os.path.exists(f):
                prms.append(json.load(open(f))["F_rmsrel_band"])
        o = ms([r["F_maxrel_band"] for r in orc[k]]) if k in orc else "-"
        fxs = "".join((ms([r["F_maxrel_band"] for r in fixed[L][k]]) if k in fixed[L] else "-") + " | " for L in fx)
        print(f"| {k.replace('inv_', '')} | {ms(pinn)} | {ms([r['F_maxrel_band'] for r in cv[k]])} | {fxs}{o} | "
              f"{ms(prms) if prms else '-'} | {ms([r['F_rmsrel_band'] for r in cv[k]])} |")
        rows[k] = dict(pinn=pinn, cv=[r["F_maxrel_band"] for r in cv[k]],
                       oracle=[r["F_maxrel_band"] for r in orc.get(k, [])])
    S["steady"] = rows

# ---- transient ---------------------------------------------------------------------------------
tr = group(glob.glob("../results/transient/*.json"),
           lambda p, r: (r["design"], r["t_end"], r["noise"], r["m"], r["n_mode"], r["method"]))
if tr:
    print("\n### Transient sweep inverse (max f error over 1.7-2.1 K %, recovered n)\n")
    print("| design | t_end | noise | method | f max err | f max err (covered band) | n | seeds |")
    print("|---|---|---|---|---|---|---|---|")
    for k in sorted(tr):
        rs = tr[k]
        n = np.array([r["n_recovered"] for r in rs])
        print(f"| {k[0]} | {k[1]:g} | {100*k[2]:g}% | {k[5]} | {ms([r['F_maxrel_band'] for r in rs])} | "
              f"{ms([r['F_maxrel_covered'] for r in rs])} | {n.mean():.3f} ± {n.std():.3f} | {len(rs)} |")
    S["transient"] = {str(k): [r["F_maxrel_band"] for r in v] for k, v in tr.items()}

# ---- phase 1 ramp ------------------------------------------------------------------------------
p1 = group(glob.glob("../results/phase1ramp_*.json"), lambda p, r: r["mode"])
if p1:
    print("\n### Phase 1 Tb1.70_high (target < 1e-4)\n")
    print("| mode | seed: rel L2 | passed |")
    print("|---|---|---|")
    for k, rs in sorted(p1.items()):
        rs = sorted(rs, key=lambda r: r["seed"])
        print(f"| {k} | " + ", ".join(f"{r['seed']}: {r['relL2_rise']:.1e}" for r in rs) +
              f" | {sum(r['passed'] for r in rs)}/{len(rs)} |")
    S["phase1"] = {k: [(r["seed"], r["relL2_rise"]) for r in v] for k, v in p1.items()}

json.dump(S, open("../results/compare_summary.json", "w"), indent=1)
