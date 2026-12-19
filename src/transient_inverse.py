"""Transient inverse problem: recover F(theta) and n from ONE heater sweep per bath (new experiment).

Question this answers: can a single transient heater sweep replace the multi-load steady campaign
that steady identifiability requires (one steady load: f and n confounded, Phase 4 ablation)?
In a sweep, every sensor sees many heat fluxes over time, so (theta, q) is sampled over a range.

Truth: transient_ref.py finite-volume solver (N = 400 cells), heater q(0,t) = Q(t) rise-hold-fall
from 0.1 q_max to q_max (q_max = steady load that puts the heater end at 2.15 K), bath theta(1,t) = theta_b,
start from the steady state at Q(0). Sensors x_i = i/m, nt time samples, Gaussian noise
sigma = noise * (T_lambda - 1.6 K) as in inverse.py.

Methods (all on the same data):
  pinn       mixed formulation, networks theta(x,t,theta_b) and q(x,t,theta_b) with hard BCs,
             R1 = theta_t + q_x, R2 = theta_x + F(theta)|q|^(n-1) q, steady start theta_t(x,0) = 0,
             F = exp(MLP) (log-parameterised), n scalar trainable (init 3.0) or fixed.
  qs         classical QUASI-STEADY regression: every time snapshot treated as a steady profile at
             q = Q(t) (baseline_reg.py model + penalty + CV). Cheap; biased when the sweep is fast.
  pde        classical PDE-constrained regression: spline log F + n, fitted through the FV solver
             (N = 200, a different grid from the truth to avoid an inverse crime), penalty lambda by
             2-fold sensor CV over a short grid. Slow (~0.5-2 h per run on Kaggle CPU).

Usage (from src/):
    python transient_inverse.py <method> <design> <t_end> <noise_pct> <m> <seed> [n_mode]
      method  pinn | qs | pde ;  design  1bath | 4bath ;  t_end  3 | 10 | 30 ;  n_mode  scalar (default) | fixed
    e.g.  python transient_inverse.py pinn 1bath 30 1 8 0
    ITER_SCALE=0.01 shrinks PINN iterations for smoke tests.
Output: ../results/transient/<method>_<design>_te<t_end>_p<noise>_m<m>_<n_mode>_seed<seed>.json/.npz
"""
import json
import os
import sys
import time

import numpy as np

import he2
import transient_ref as tr

N_TRUE = 3.4
TOP = he2.theta_of_T(2.15)
BAND = (he2.theta_of_T(1.7), he2.theta_of_T(2.1))
DESIGNS = {"1bath": [1.70], "4bath": [1.70, 1.80, 1.90, 2.00]}
NT = 41
SCALE = float(os.environ.get("ITER_SCALE", "1"))
OUT = "../results/transient"


def q_hi_for(th_b):
    return he2.qhat_max(th_b, TOP, N_TRUE)


def make_data(design, t_end, noise, m, seed):
    rng = np.random.default_rng(seed)
    xs = np.arange(m) / m
    ts = np.linspace(0, t_end, NT)
    rows, peak = [], []
    for k, Tb in enumerate(DESIGNS[design]):
        tb = he2.theta_of_T(Tb)
        qh = q_hi_for(tb)
        Q = tr.pulse(0.1 * qh, qh, t_end)
        xc, t, TH = tr.solve(tb, Q, N_TRUE, N=400, t_eval=ts, t_end=t_end)
        peak.append(float(TH.max()))
        for j, tt in enumerate(ts):
            prof = np.interp(xs, xc, TH[j])
            prof[xs < xc[0]] = TH[j, 0] + (TH[j, 0] - TH[j, 1]) * (xc[0] - xs[xs < xc[0]]) / (xc[1] - xc[0])
            obs = prof + noise * rng.standard_normal(m)
            rows += [(x, tt, tb, float(Q(tt)), o, k, qh) for x, o in zip(xs, obs)]
    return np.array(rows), peak


def score(F_fn, n_val, peak, tag_extra):
    thb = np.linspace(*BAND, 401)
    Fp, Ft = F_fn(thb), he2.F_true(thb)
    rel = np.abs(Fp - Ft) / Ft
    cov_hi = min(BAND[1], max(peak) - 0.02 / he2.DT_BAND)   # 20 mK below the hottest measured point
    inb = thb <= cov_hi
    return dict(F_maxrel_band=float(rel.max()), F_rmsrel_band=float(np.sqrt((rel ** 2).mean())),
                F_pass_10pct=bool(rel.max() < 0.10), F_maxrel_covered=float(rel[inb].max()),
                covered_band_K=[1.7, float(he2.T_of_theta(cov_hi))], n_recovered=float(n_val), **tag_extra), \
        (he2.T_of_theta(thb), Fp, Ft)


# ------------------------------------------------------------------------------------------------
def run_pinn(rows, sig, t_end, n_mode, seed, noisy):
    import pinn  # noqa: F401
    import torch
    from pinn import MLP, d, sobol, train
    torch.manual_seed(seed)
    D = torch.tensor(rows)
    xd, td, tbd, od, qhd = D[:, 0:1], D[:, 1:2] / t_end, D[:, 2:3], D[:, 4:5], D[:, 6:7]
    sd = torch.tensor(sig)[:, None]
    baths = sorted(set(rows[:, 2]))
    qh_of = {tb: q_hi_for(tb) for tb in baths}

    def Q_torch(t, qh):  # same smoothstep pulse as transient_ref.pulse, torch version, t in [0,1]
        a = 0.4
        r = torch.minimum((t / a).clamp(0, 1), ((1 - t) / a).clamp(0, 1))
        return 0.1 * qh + 0.9 * qh * 0.5 * (1 - torch.cos(np.pi * r))

    nc, nh = 1500, 500
    xc_list, tc_list, tbc_list = [], [], []
    for i, tb in enumerate(baths):
        P = sobol(nc, 2, seed + 10 * i)
        H = sobol(nh, 2, seed + 10 * i + 1)
        H[:, 0] = 0.15 * H[:, 0] ** 2
        P = torch.cat([P, H])
        xc_list.append(P[:, :1]); tc_list.append(P[:, 1:]); tbc_list.append(torch.full((nc + nh, 1), tb))
    xc = torch.cat(xc_list).requires_grad_(True)
    tc = torch.cat(tc_list).requires_grad_(True)
    tbc = torch.cat(tbc_list)
    qhc = torch.tensor([[qh_of[float(b)]] for b in tbc[:, 0].tolist()])
    x0 = torch.cat([sobol(400, 1, seed + 99)] * len(baths)).requires_grad_(True)   # steady-start residual
    t0 = torch.zeros_like(x0).requires_grad_(True)
    tb0 = torch.cat([torch.full((400, 1), tb) for tb in baths])
    qh0 = torch.cat([torch.full((400, 1), qh_of[tb]) for tb in baths])
    thg = torch.linspace(0.05, 0.95, 181)[:, None].requires_grad_(True)

    net_T, net_q, net_F = MLP(3, 1, 64, 4), MLP(3, 1, 64, 4), MLP(1, 1, 32, 3)
    with torch.no_grad():
        net_F.net[-1].bias.fill_(float(np.log(2.0)))
    params = list(net_T.parameters()) + list(net_q.parameters()) + list(net_F.parameters())
    if n_mode == "scalar":
        n_par = torch.nn.Parameter(torch.tensor(3.0)); params.append(n_par)
    else:
        n_par = torch.tensor(N_TRUE)

    def z(x, t, tb):
        return torch.cat([2 * x - 1, 2 * t - 1, 2 * tb - 1], 1)

    theta = lambda x, t, tb, qh: tb + (1 - x) * qh ** 3 * net_T(z(x, t, tb))
    flux = lambda x, t, tb, qh: Q_torch(t, qh) + x * qh * net_q(z(x, t, tb))
    logF = lambda th: net_F(2 * th.clamp(0.0, 0.98) - 1)
    w_res = float(os.environ.get("W_RES", 300.0 if noisy else 10.0))   # repo defaults; override with W_RES
    w_curv = 1e-4 if noisy else 1e-6

    def loss_fn():
        ld = (((theta(xd, td, tbd, qhd) - od) / sd) ** 2).mean()
        th = theta(xc, tc, tbc, qhc)
        q = flux(xc, tc, tbc, qhc)
        r1 = (d(th, tc) / t_end + d(q, xc)) / qhc
        r2 = (d(th, xc) + torch.exp(logF(th)) * q.abs() ** (n_par - 1) * q) / qhc ** 3
        th0 = theta(x0, t0, tb0, qh0)
        r0 = d(th0, t0) / t_end / qh0
        lc = (d(d(logF(thg), thg), thg) ** 2).mean()
        lr = (r1 ** 2).mean() + (r2 ** 2).mean() + (r0 ** 2).mean()
        return ld + w_res * lr + w_curv * lc, dict(data=ld.item(), res=lr.item(), n=float(n_par))

    train(params, loss_fn, adam_iters=int(6000 * SCALE), lr=2e-3, lr_final=1e-4,
          lbfgs_iters=max(int(15000 * SCALE), 1), log_every=2000, verbose=True, tag=f"transient/s{seed}")
    def F_fn(th):
        with torch.no_grad():
            return torch.exp(logF(torch.tensor(th[:, None]))).numpy()[:, 0]
    return F_fn, float(n_par), dict(w_res=w_res, w_curv=w_curv)


def run_qs(rows, sig, n_mode, seed):
    """Quasi-steady classical regression on snapshots (q = Q(t) assumed uniform along the channel)."""
    import baseline_reg as br
    R = np.stack([rows[:, 0], rows[:, 2], rows[:, 3], rows[:, 4]], 1)   # x, theta_b, q, obs
    knots = np.linspace(R[:, 1].min(), min(R[:, 3].max() + 0.02, 0.98), 12)
    model = br.Model(knots, None if n_mode == "scalar" else N_TRUE)
    starts = br.make_starts(model, np.random.default_rng(seed))
    m = int(round(1 / np.diff(np.unique(rows[:, 0]))[0]))
    sens = np.rint(rows[:, 0] * m).astype(int)
    folds = [sens % 2 == 0, sens % 2 == 1]
    cv = []
    for lam in br.LAMBDAS:
        s = 0.0
        for f in folds:
            r = br.fit(model, R[f], sig[f], lam, starts[:3])
            p = model.predict(r.x, R[~f, 0], R[~f, 1], R[~f, 2])
            s += float((((p - R[~f, 3]) / sig[~f]) ** 2).sum())
        cv.append(s)
    lam = float(br.LAMBDAS[int(np.argmin(cv))])
    best = br.fit(model, R, sig, lam, starts)
    c, n = model.split(best.x)
    return (lambda th: np.exp(model.logF(c, th))), float(n), dict(lam=lam)


def run_pde(rows, sig, t_end, n_mode, seed, lams=(1e-6, 1e-4, 1e-2)):
    """PDE-constrained classical regression through the FV solver (N = 200)."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import least_squares
    baths = sorted(set(rows[:, 2]))
    ts = np.unique(rows[:, 1])
    xs = np.unique(rows[:, 0])
    knots = np.linspace(min(baths), min(rows[:, 4].max() + 0.02, 0.98), 10)
    K = len(knots)
    pen = np.linspace(knots[0], knots[-1], 200)

    def unpack(p):
        return p[:K], (p[K] if n_mode == "scalar" else N_TRUE)

    def predict(p):
        c, n = unpack(p)
        sp = CubicSpline(knots, c, bc_type="natural")
        F = lambda th: np.exp(sp(np.clip(th, knots[0], knots[-1])))
        out = []
        for tb in baths:
            qh = q_hi_for(tb)
            try:
                xc, t, TH = tr.solve(tb, tr.pulse(0.1 * qh, qh, t_end), n, F=F, N=200, t_eval=ts,
                                     t_end=t_end, rtol=1e-6, atol=1e-9)
            except Exception:
                return None
            for j in range(len(ts)):
                prof = np.interp(xs, xc, TH[j])
                prof[xs < xc[0]] = TH[j, 0] + (TH[j, 0] - TH[j, 1]) * (xc[0] - xs[xs < xc[0]]) / (xc[1] - xc[0])
                out.append(prof)
        return np.concatenate(out)

    obs = rows[:, 4]   # rows are ordered bath -> time -> sensor, same as predict()

    def fit(mask, lam, p0):
        def fun(p):
            pr = predict(p)
            if pr is None:
                return np.full(mask.sum() + len(pen), 1e3)
            c, _ = unpack(p)
            sp = CubicSpline(knots, c, bc_type="natural")
            return np.concatenate([((pr - obs) / sig)[mask], np.sqrt(lam * (pen[1] - pen[0])) * sp(pen, 2)])
        return least_squares(fun, p0, method="trf", x_scale="jac", diff_step=1e-4, max_nfev=150)

    p0 = np.full(K, np.log(2.0))
    if n_mode == "scalar":
        p0 = np.append(p0, 3.0)
    m = len(xs)
    sens = np.rint(rows[:, 0] * m).astype(int)
    folds = [sens % 2 == 0, sens % 2 == 1]
    cv = []
    for lam in (lams if len(lams) > 1 else ()):   # one lambda given: nothing to cross-validate
        s = 0.0
        for f in folds:
            r = fit(f, lam, p0)
            pr = predict(r.x)
            s += float((((pr - obs) / sig)[~f] ** 2).sum()) if pr is not None else 1e30
        cv.append(s)
    lam = float(lams[int(np.argmin(cv))]) if cv else float(lams[0])
    best = fit(np.ones(len(rows), bool), lam, p0)
    c, n = unpack(best.x)
    sp = CubicSpline(knots, c, bc_type="natural")
    return (lambda th: np.exp(sp(np.clip(th, knots[0], knots[-1])))), float(n), dict(lam=lam, cv=cv)


if __name__ == "__main__":
    method, design, t_end, noise_pct, m, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), \
        float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    n_mode = sys.argv[7] if len(sys.argv) > 7 else "scalar"
    noise = noise_pct / 100
    os.makedirs(OUT, exist_ok=True)
    name = f"{method}_{design}_te{t_end:g}_p{noise_pct:g}_m{m}_{n_mode}_seed{seed}"
    t0 = time.time()
    rows, peak = make_data(design, t_end, noise, m, seed)
    sig = np.full(len(rows), noise) if noise > 0 else 1e-3 * rows[:, 6] ** 3
    if method == "pinn":
        F_fn, n_val, extra = run_pinn(rows, sig, t_end, n_mode, seed, noise > 0)
    elif method == "qs":
        F_fn, n_val, extra = run_qs(rows, sig, n_mode, seed)
    else:
        F_fn, n_val, extra = run_pde(rows, sig, t_end, n_mode, seed)
    res, (T, Fp, Ft) = score(F_fn, n_val, peak, extra)
    res.update(method=method, design=design, t_end=t_end, noise=noise, m=m, n_mode=n_mode, seed=seed,
               n_true=N_TRUE, peak_T_K=[float(he2.T_of_theta(p)) for p in peak], n_data=len(rows),
               time_s=time.time() - t0, iter_scale=SCALE)
    print(json.dumps(res), flush=True)
    json.dump(res, open(f"{OUT}/{name}.json", "w"), indent=2)
    np.savez(f"{OUT}/{name}.npz", T=T, F_pred=Fp, F_true=Ft, data=rows)
