"""Is the PDE-constrained baseline of transient_inverse.py under-smoothed? (1 bath, t_end = 30, 1 % noise, m = 8)

In the pre-registered runs the PDE fit chose lambda by 2-fold sensor CV and took the lowest grid value (1e-6) on
all three seeds. Here lambda is tuned the way the steady baseline was (PREREG.md): lowest mean rms f error on
seeds 100-102, then evaluated on seeds 0-2. POST HOC: added after the H4 result was known.

Usage (from src/):  python pde_lambda_check.py [workers]
Output: ../results/transient_lambda/pde_1bath_te30_lam<lam>_seed<seed>.json, plus a summary table.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import transient_inverse as ti

OUT = "../results/transient_lambda"
LAMS, TUNE, REPORT = (1e-4, 1e-2, 1.0), (100, 101, 102), (0, 1, 2)


def job(a):
    lam, seed = a
    t0 = time.time()
    rows, peak = ti.make_data("1bath", 30.0, 0.01, 8, seed)
    F_fn, n, _ = ti.run_pde(rows, np.full(len(rows), 0.01), 30.0, "scalar", seed, lams=(lam,))
    r, _ = ti.score(F_fn, n, peak, {})
    r.update(method="pde", design="1bath", t_end=30.0, noise=0.01, m=8, lam=lam, seed=seed, n_true=ti.N_TRUE,
             time_s=time.time() - t0)
    json.dump(r, open(f"{OUT}/pde_1bath_te30_lam{lam:g}_seed{seed}.json", "w"), indent=2)
    return r


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(lam, s) for lam in LAMS for s in TUNE + REPORT]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        R = list(ex.map(job, jobs))
    print("lambda  seeds    f rms   f max   |n err|  time_s")
    for lam in LAMS:
        for name, S in (("tune", TUNE), ("report", REPORT)):
            r = [x for x in R if x["lam"] == lam and x["seed"] in S]
            print(f"{lam:<7g} {name:7s} {np.mean([x['F_rmsrel_band'] for x in r]):.4f}  "
                  f"{np.mean([x['F_maxrel_band'] for x in r]):.4f}  "
                  f"{np.mean([abs(x['n_recovered'] - ti.N_TRUE) for x in r]):.4f}  "
                  f"{np.mean([x['time_s'] for x in r]):.0f}")
