"""Regularised classical baseline for the steady inverse problem (fix for the unfair Step 3 comparison).

Reads the EXACT datasets the PINN was trained on (the `data` array saved in every inv_*.npz:
columns x, theta_b, qhat, observed theta, profile index) and fits

    log F(theta) = natural cubic spline with K knots,   n = scalar (or fixed, as in the PINN config)

through the closed-form steady solution  G(theta(x)) = G(theta_b) + qhat^n (1 - x),  G = int dtheta / F.

Differences from the old baseline_shooting.py:
  * a curvature penalty  lambda * int (log F'')^2 dtheta  (the PINN has one, so the baseline must too);
  * lambda is chosen from the DATA ONLY by 2-fold sensor cross-validation (even / odd sensors);
  * K is fixed (default 12, P-spline style: many knots + penalty), never picked by looking at the true f(T);
  * multi-start (9 starts) to avoid local minima.
No torch needed. Usage (from src/):

    python baseline_reg.py "../results/inv_p5_noise*_m*_seed?.npz"
    python baseline_reg.py "../results/inv_p3_full_seed?.npz" --K 12
    python baseline_reg.py "../results/inv_p5_noise*_seed?.npz" --oracle    # baseline upper bound (uses truth)
    python baseline_reg.py "../results/inv_p5_noise*_seed?.npz" --lam 1e-2  # one fixed lambda for all cells
    HE2-backend is picked per file: names containing "_nist" use NIST TN 1334 truth for scoring.

Writes ../results/basereg/<npz stem>.json and prints one line per file.
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

import he2

GRID = np.linspace(0.0, 0.99, 4001)
BAND = (he2.theta_of_T(1.7), he2.theta_of_T(2.1))
LAMBDAS = np.logspace(-8, 4, 13)


class Model:
    def __init__(self, knots, n_fixed):
        self.knots = knots
        self.n_fixed = n_fixed
        self.K = len(knots)
        lo, hi = knots[0], knots[-1]
        self.pen_grid = np.linspace(lo, hi, 200)
        self.dpen = self.pen_grid[1] - self.pen_grid[0]

    def split(self, p):
        return p[:self.K], (self.n_fixed if self.n_fixed is not None else p[self.K])

    def spline(self, c):
        return CubicSpline(self.knots, c, bc_type="natural")

    def logF(self, c, th):
        return self.spline(c)(np.clip(th, self.knots[0], self.knots[-1]))  # flat outside the knot range

    def predict(self, p, x, tb, q):
        c, n = self.split(p)
        Fg = np.exp(self.logF(c, GRID))
        Gg = np.concatenate([[0.0], np.cumsum(0.5 * (1 / Fg[1:] + 1 / Fg[:-1]) * np.diff(GRID))])
        target = np.interp(tb, GRID, Gg) + q ** n * (1 - x)
        over = np.maximum(target - Gg[-1], 0.0)          # profile would pass the top of the grid
        return np.interp(target, Gg, GRID) + over          # keeps the residual informative, not flat

    def penalty_rows(self, p, lam):
        c, _ = self.split(p)
        return np.sqrt(lam * self.dpen) * self.spline(c)(self.pen_grid, 2)


def fit(model, rows, sig, lam, starts):
    x, tb, q, obs = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    fun = lambda p: np.concatenate([(model.predict(p, x, tb, q) - obs) / sig, model.penalty_rows(p, lam)])
    best = None
    for p0 in starts:
        try:
            r = least_squares(fun, p0, method="trf", x_scale="jac", max_nfev=400)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return best


def make_starts(model, rng):
    starts = []
    for f0 in (1.0, 2.0, 5.0):
        for n0 in (2.9, 3.2, 3.5):
            c0 = np.full(model.K, np.log(f0)) + 0.05 * rng.standard_normal(model.K)
            starts.append(c0 if model.n_fixed is not None else np.append(c0, n0))
        if model.n_fixed is not None:
            starts = starts[:3]
    return starts


def run_file(path, K, oracle=False, lam_fixed=None):
    stem = os.path.basename(path)[:-4]
    meta = json.load(open(path[:-4] + ".json"))
    he2.set_backend("nist" if "_nist" in stem else "correlation")
    rows = np.load(path)["data"]
    noise = float(meta.get("noise", 0.0))
    n_fixed = meta.get("n_fixed") if meta.get("n_mode") == "fixed" else None
    if meta.get("n_mode") not in ("fixed", "scalar"):
        return None                                        # n(T) configs are out of scope here
    m = int(meta.get("m", 8))
    sig = np.full(len(rows), noise) if noise > 0 else 1e-3 * rows[:, 2] ** 3   # noise-free: rise scale
    knots = np.linspace(rows[:, 1].min(), min(max(rows[:, 3].max(), rows[:, 1].max()) + 0.02, 0.98), K)
    model = Model(knots, n_fixed)
    rng = np.random.default_rng(int(meta.get("seed", 0)))
    starts = make_starts(model, rng)

    # ---- choose lambda by 2-fold sensor cross-validation (data only) ----
    sens = np.rint(rows[:, 0] * m).astype(int)
    folds = [sens % 2 == 0, sens % 2 == 1]
    cv = []
    for lam in ([] if lam_fixed is not None else LAMBDAS):
        score = 0.0
        for tr in folds:
            r = fit(model, rows[tr], sig[tr], lam, starts[:3])
            te = ~tr
            pred = model.predict(r.x, rows[te, 0], rows[te, 1], rows[te, 2])
            score += float((((pred - rows[te, 3]) / sig[te]) ** 2).sum())
        cv.append(score)
    lam = float(lam_fixed) if lam_fixed is not None else float(LAMBDAS[int(np.argmin(cv))])
    best = fit(model, rows, sig, lam, starts)
    thb = np.linspace(*BAND, 401)
    if oracle:   # UPPER BOUND for the baseline: lambda picked with the TRUE f(T). Never a deployable method.
        errs = []
        for lm in LAMBDAS:
            r = fit(model, rows, sig, lm, starts)
            cc, _ = model.split(r.x)
            errs.append((float(np.max(np.abs(np.exp(model.logF(cc, thb)) - he2.F_true(thb)) / he2.F_true(thb))), lm, r))
        _, lam, best = min(errs, key=lambda e: e[0])

    c, n = model.split(best.x)
    Fp = np.exp(model.logF(c, thb))
    Ft = he2.F_true(thb)
    rel = np.abs(Fp - Ft) / Ft
    res = dict(file=stem, method="spline+curvature, lambda by " + ("ORACLE (true f)" if oracle else
               (f"FIXED {lam_fixed} (chosen on held-out tuning seeds)" if lam_fixed is not None else "2-fold sensor CV")), K=K, lam=lam,
               cv_scores=cv, noise=noise, m=m, n_mode=meta.get("n_mode"), n_recovered=float(n),
               F_maxrel_band=float(rel.max()), F_rmsrel_band=float(np.sqrt((rel ** 2).mean())),
               F_pass_10pct=bool(rel.max() < 0.10), pinn_F_maxrel_band=meta.get("F_maxrel_band"),
               pinn_n_recovered=meta.get("n_recovered"))
    out = "../results/basereg_oracle" if oracle else (f"../results/basereg_lam{lam_fixed:g}" if lam_fixed is not None
                                                      else "../results/basereg")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/{stem}.json", "w"), indent=2)
    np.savez(f"{out}/{stem}.npz", T=he2.T_of_theta(thb), F_pred=Fp, F_true=Ft)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--oracle", action="store_true", help="pick lambda with the true f(T): baseline upper bound")
    ap.add_argument("--lam", type=float, default=None, help="fixed lambda (pick it on tuning seeds 100-102)")
    a = ap.parse_args()
    for f in sorted(glob.glob(a.pattern)):
        r = run_file(f, a.K, a.oracle, a.lam)
        if r:
            pinn = r["pinn_F_maxrel_band"]
            print(f"{r['file']:40s} lam={r['lam']:.0e} baseline max={100*r['F_maxrel_band']:5.1f}% "
                  f"rms={100*r['F_rmsrel_band']:4.1f}% n={r['n_recovered']:.3f} | PINN max="
                  f"{100*pinn:5.1f}%" if pinn is not None else "", flush=True)
