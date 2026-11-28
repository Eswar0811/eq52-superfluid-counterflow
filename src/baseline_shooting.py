"""NEXT-STEPS Step 3 — classical baseline: fit f(T) (and n) by regression, no neural network.

Recipe (NEXT-STEPS-eq52.md, Step 3):
  1. log F(theta) = cubic spline through K knots (K = 6, 8, 12), plus scalar n.
  2. Each steady 1D profile is a one-dimensional integral of dtheta/dx = -F(theta) q^n. For constant n
     this is solved exactly through the conductivity integral G(theta) = int dtheta / F(theta):
     G(theta(x)) = G(theta_b) + q^n (1 - x), with G from fine-grid quadrature of the spline
     (identical to integrating the ODE, he2.steady_profile uses the same identity; checked in --selftest).
  3. scipy.optimize.least_squares on sensor residuals weighted by 1/sigma (noise-free: the PINN's own
     per-profile rise scale q^3), multi-start (10 starts).
  4. Exactly the same datasets and seeds as the PINN: the data are read from the PINN's saved
     results/inv_<config>_seed<s>.npz ("data" = x, theta_b, q, observed theta, profile index).
  5. Same metrics: (a) max and (b) rms relative error of F over 1.7-2.1 K, (c) max over the interior
     band 1.75-2.05 K; the PINN's values for the same dataset are stored alongside.
Outputs: results/baseline_<config>_K<K>_seed<s>.json and results/baseline_summary.json.

usage (from src/):  python baseline_shooting.py [config ...]      default: p3_full p4_full p5_noise{1,3,5}_m{4,8,16}
                    python baseline_shooting.py --selftest
"""
import json
import os
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

import he2

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
KS = (6, 8, 12)
N_STARTS = 10
SEEDS = range(5)
KNOT_LO, KNOT_HI = 0.12, 0.97                 # data span theta 0.17 (1.70 K) .. 0.95 (2.15 K)
TH = np.linspace(KNOT_LO, KNOT_HI, 6000)      # quadrature grid for G
BAND = np.linspace(he2.theta_of_T(1.7), he2.theta_of_T(2.1), 401)   # same grid as inverse.py
T_BAND = he2.T_of_theta(BAND)
INNER = (T_BAND >= 1.75) & (T_BAND <= 2.05)
DEFAULT = ["p3_full", "p4_full"] + [f"p5_noise{p}_m{m}" for p in (1, 3, 5) for m in (4, 8, 16)]


def logF_spline(c):
    return CubicSpline(np.linspace(KNOT_LO, KNOT_HI, len(c)), c, bc_type="natural")


def predict(c, n, x, thb, q):
    invF = np.exp(-logF_spline(c)(TH))
    Gc = np.concatenate([[0.0], np.cumsum(0.5 * (invF[1:] + invF[:-1]) * np.diff(TH))])
    target = np.interp(thb, TH, Gc) + q ** n * (1.0 - x)
    return np.interp(target, Gc, TH)          # beyond the grid -> clamped, i.e. a large residual


def fit(D, sigma, K, n_fixed=None, seed=0):
    x, thb, q, obs = D[:, 0], D[:, 1], D[:, 2], D[:, 3]
    w = np.full_like(q, sigma) if sigma > 0 else q ** 3
    free_n = n_fixed is None

    def res(p):
        n = p[-1] if free_n else n_fixed
        return (predict(p[:K], n, x, thb, q) - obs) / w

    rng = np.random.default_rng(1000 + seed)
    lo = np.r_[np.full(K, -10.0), [2.0] if free_n else []]
    hi = np.r_[np.full(K, 20.0), [5.0] if free_n else []]
    best, starts = None, []
    for k in range(N_STARTS):
        c0 = np.full(K, np.log(2.0)) if k == 0 else np.log(2.0) + rng.normal(0.0, 1.0, K)
        p0 = np.r_[c0, ([3.0] if k == 0 else [rng.uniform(2.8, 3.6)]) if free_n else []]
        r = least_squares(res, np.clip(p0, lo, hi), bounds=(lo, hi), x_scale="jac", max_nfev=3000)
        starts.append(dict(cost=float(r.cost), n=float(r.x[-1]) if free_n else None, nfev=int(r.nfev)))
        if best is None or r.cost < best.cost:
            best = r
    return best, starts


def metrics(c):
    Fp = np.exp(logF_spline(c)(BAND))
    Ft = he2.F_true(BAND)
    rel = np.abs(Fp - Ft) / Ft
    return dict(F_maxrel_band=float(rel.max()), F_rmsrel_band=float(np.sqrt((rel ** 2).mean())),
                F_maxrel_inner=float(rel[INNER].max()), F_pass_10pct=bool(rel.max() < 0.10)), Fp


def pinn_metrics(cfg, s):
    r = json.load(open(f"{RES}/inv_{cfg}_seed{s}.json"))
    z = np.load(f"{RES}/inv_{cfg}_seed{s}.npz")
    rel = np.abs(z["F_pred"] - z["F_true"]) / z["F_true"]
    inner = (z["T"] >= 1.75) & (z["T"] <= 2.05)
    return r, dict(F_maxrel_band=r["F_maxrel_band"], F_rmsrel_band=r["F_rmsrel_band"],
                   F_maxrel_inner=float(rel[inner].max()), n_recovered=r.get("n_recovered"))


def run(cfg):
    out = []
    for s in SEEDS:
        if not os.path.exists(f"{RES}/inv_{cfg}_seed{s}.npz"):
            print(f"skip {cfg} seed {s}: no PINN dataset", flush=True)
            continue
        D = np.load(f"{RES}/inv_{cfg}_seed{s}.npz")["data"]
        r_pinn, pm = pinn_metrics(cfg, s)
        sigma = float(r_pinn["noise"])
        n_fixed = r_pinn["n_fixed"] if r_pinn["n_mode"] == "fixed" else None
        for K in KS:
            t0 = time.time()
            best, starts = fit(D, sigma, K, n_fixed, s)
            m, Fp = metrics(best.x[:K])
            n_rec = float(best.x[-1]) if n_fixed is None else n_fixed
            row = dict(config=cfg, seed=s, K=K, n_starts=N_STARTS, noise=sigma, n_mode=r_pinn["n_mode"],
                       n_true=r_pinn["n_true"], n_recovered=n_rec, cost=float(best.cost), **m,
                       starts=starts, seconds=round(time.time() - t0, 1), pinn=pm)
            json.dump(row, open(f"{RES}/baseline_{cfg}_K{K}_seed{s}.json", "w"), indent=1)
            out.append(row)
            print(f"{cfg} s{s} K{K}: Fmax {100 * m['F_maxrel_band']:.1f}% (PINN {100 * pm['F_maxrel_band']:.1f}%)"
                  f"  rms {100 * m['F_rmsrel_band']:.1f}%  inner {100 * m['F_maxrel_inner']:.1f}%"
                  f"  n {n_rec:.4f}  [{row['seconds']}s]", flush=True)
    return out


def summarise(rows):
    S = {}
    for cfg in dict.fromkeys(r["config"] for r in rows):
        S[cfg] = {}
        for K in KS:
            g = [r for r in rows if r["config"] == cfg and r["K"] == K]
            if not g:
                continue
            mean = lambda key, src=None: float(np.mean([(r[src] if src else r)[key] for r in g]))
            S[cfg][f"K{K}"] = dict(
                n=len(g), Fmax=mean("F_maxrel_band"), Frms=mean("F_rmsrel_band"), Finner=mean("F_maxrel_inner"),
                pass10=sum(r["F_pass_10pct"] for r in g),
                n_mean=mean("n_recovered"), n_std=float(np.std([r["n_recovered"] for r in g])),
                pinn=dict(Fmax=mean("F_maxrel_band", "pinn"), Frms=mean("F_rmsrel_band", "pinn"),
                          Finner=mean("F_maxrel_inner", "pinn"),
                          pass10=sum(r["pinn"]["F_maxrel_band"] < 0.10 for r in g)))
    json.dump(S, open(f"{RES}/baseline_summary.json", "w"), indent=1)
    return S


def selftest():
    """Quadrature solution vs he2's exact/ODE solutions for the true F; and a noise-free self-fit."""
    thb, q, n = he2.theta_of_T(1.7), 0.3, 3.4
    x = np.linspace(0, 1, 9)
    exact = he2.steady_profile(x, thb, q, n)
    ode = he2.steady_profile_ode(x, thb, q, lambda th: n)
    knots = np.linspace(KNOT_LO, KNOT_HI, 40)
    quad = predict(np.log(he2.F_true(knots)), n, x, np.full_like(x, thb), np.full_like(x, q))
    print("max |quadrature - exact| =", float(np.abs(quad - exact).max()),
          " max |exact - ODE| =", float(np.abs(exact - ode).max()))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit()
    rows = [row for cfg in (sys.argv[1:] or DEFAULT) for row in run(cfg)]
    if not sys.argv[1:]:
        print(json.dumps(summarise(rows), indent=1))
