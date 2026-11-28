"""Phase 1 near-miss fix test: staged load ramp with warm start (NEXT-STEPS Step 1).

Same network, loss and pass criterion as phase1_steady.py, but the stiff high-load case is reached
in stages  frac = 0.25 -> 0.5 -> 0.75 -> 1.0  of the target load, re-using the trained weights at
each stage (the output scale s = q0^3 is updated per stage, so the networks start close).

Usage (from src/):
    python phase1_ramp.py <seed> [mode]
      mode = ramp      (default)  4 stages, L-BFGS budget split 4k / 4k / 4k / 18k  (= 30k total, same as baseline)
      mode = long                 no ramp, L-BFGS budget doubled to 60k (the "just train longer" control)
      mode = base                 exactly phase1_steady's setting (30k, no ramp) - reruns the original on this machine
Only the failing case Tb1.70_high is run. Output: ../results/phase1ramp_<mode>_seed<seed>.json
"""
import pinn  # noqa: F401

import json
import os
import sys
import time

import numpy as np
import torch

import he2
from pinn import MLP, d, sobol, train

TOP = he2.theta_of_T(2.12)
SCALE = float(os.environ.get("ITER_SCALE", "1"))   # e.g. 0.01 for a smoke test
TB, FRAC = 1.70, 1.0


def run(seed, mode="ramp", verbose=True):
    torch.manual_seed(seed)
    th_b = he2.theta_of_T(TB)
    q_target = FRAC * he2.qhat_max(th_b, TOP)
    net_T, net_q = MLP(1, 1, 64, 4), MLP(1, 1, 32, 3)
    X = torch.cat([sobol(512, 1, seed), torch.tensor([[0.0], [1.0]])]).requires_grad_(True)
    params = list(net_T.parameters()) + list(net_q.parameters())

    if mode == "ramp":
        stages = [(0.25, 3000, 4000), (0.5, 0, 4000), (0.75, 0, 4000), (1.0, 0, 18000)]
    elif mode == "long":
        stages = [(1.0, 3000, 60000)]
    else:
        stages = [(1.0, 3000, 30000)]

    t0 = time.time()
    hist = []
    for frac, adam, lbfgs in stages:
        q0 = frac * q_target
        s = q0 ** 3
        theta = lambda x, q0=q0, s=s: th_b + (1 - x) * s * net_T(x)
        flux = lambda x, q0=q0: q0 * (1 + x * net_q(x))

        def loss_fn(theta=theta, flux=flux, q0=q0, s=s):
            th, q = theta(X), flux(X)
            r1 = d(q, X) / q0
            r2 = (d(th, X) + he2.F_true(th.clamp(0.0, 0.98)) * q ** 3) / s
            l1, l2 = (r1 ** 2).mean(), (r2 ** 2).mean()
            return 100.0 * l1 + l2, dict(R1=l1.item(), R2=l2.item())

        train(params, loss_fn, adam_iters=int(adam * SCALE), lr=2e-3, lbfgs_iters=max(int(lbfgs * SCALE), 1), log_every=5000,
              verbose=verbose, tag=f"{mode}/s{seed}/frac{frac}")
        xe = np.linspace(0, 1, 2001)
        ex = he2.steady_profile(xe, th_b, q0)
        with torch.no_grad():
            pr = theta(torch.tensor(xe[:, None])).numpy()[:, 0]
        err = float(np.linalg.norm(pr - ex) / np.linalg.norm(ex - th_b))
        hist.append(dict(frac=frac, relL2_rise=err, time_s=time.time() - t0))
        print(json.dumps(hist[-1]), flush=True)

    res = dict(case="Tb1.70_high", seed=seed, mode=mode, stages=hist, relL2_rise=hist[-1]["relL2_rise"],
               passed=bool(hist[-1]["relL2_rise"] < 1e-4), torch=torch.__version__, time_s=time.time() - t0)
    json.dump(res, open(f"../results/phase1ramp_{mode}_seed{seed}.json", "w"), indent=2)
    return res


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 0, sys.argv[2] if len(sys.argv) > 2 else "ramp")
