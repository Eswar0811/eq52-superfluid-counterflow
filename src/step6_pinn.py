"""NEXT-STEPS Step 6 — PINN fit of channel temperature profiles (real Dimotakis data or synthetic replay).

Model:  dT/dx = -G(T) (q/q_ref)^n,  q_ref = 1 W/cm^2,  G = f q_ref^n [K/m]   (unit-safe, Step 6.2).
Normalisation: theta = (T - 1.25 K)/0.45 K,  xh = 1 + x/L  (xh = 1 at the channel exit/bath, 0 at -L).
Per profile k:  theta_k(xh) = theta0_k + (1 - xh) s_k (1 + N_T(2xh-1, k, log q_k)),  theta0_k trainable
(the bath-end temperature nuisance of Step 6.3), s_k = data rise scale (fixed).
log G(theta) = a + b T + N_F(2 theta - 1), with a, b from the data-implied G at the profile means (an
informative but truth-free start); n fixed (3.4 / 3.0) or a trainable scalar (init 3.0).
Loss = mean(((theta - obs)/sigma)^2) + w_res mean(r^2) + w_curv mean((logG'')^2),
       r = [dtheta/dxh + (L/0.45) G (q/q_ref)^n] / s_k at collocation points.

usage: python step6_pinn.py <real|realcut|replay> <n_mode: 3.4|3.0|free> <seed> [json overrides]
data:  ../data/dimotakis_1972/model2_profiles.csv (real), ../results/step6_replay_data.json (replay, set = seed)
out:   ../results/step6_pinn_<dataset>_n<mode>_seed<seed>.json
"""
import pinn  # noqa: F401  (float64, threads)

import csv
import json
import os
import sys

import numpy as np
import torch

from pinn import MLP, d, sobol, train

HERE = os.path.dirname(os.path.abspath(__file__))
T_A, T_S, L_CM = 1.25, 0.45, 0.9525
SIGMA_MK = {"4_1": 0.064, "4_2": 0.130, "4_3": 0.125}
BUMP = (-0.40, -0.33)
CFG = dict(adam_iters=4000, lbfgs_iters=8000, w_res=1e4, w_curv=1e-3, n_col=96, width=48, depth=3)


D_CM = 0.3175   # channel I.D.; "realcut" drops points within one diameter of the exit (fix guide 6.3)


def load_real(exit_cut=False):
    P = {}
    for r in csv.DictReader(open(os.path.join(HERE, "..", "data", "dimotakis_1972", "model2_profiles.csv"))):
        x = float(r["x_cm"])
        if r["profile"] == "4_1" and BUMP[0] <= x <= BUMP[1]:
            continue
        if exit_cut and x > -D_CM:
            continue
        p = P.setdefault(r["profile"], dict(q=float(r["q_W_cm2"]), sigma=SIGMA_MK[r["profile"]] * 1e-3, x=[], T=[]))
        p["x"].append(x)
        p["T"].append(float(r["T_K"]))
    return P


def load_replay(seed):
    S = json.load(open(os.path.join(HERE, "..", "results", "step6_replay_data.json")))["sets"][str(seed)]
    return {k: dict(q=v["q"], sigma=v["sigma"], x=v["x"], T=v["T"]) for k, v in S.items()}


def run(dataset, n_mode, seed, cfg):
    torch.manual_seed(seed)
    P = load_real(dataset == "realcut") if dataset in ("real", "realcut") else load_replay(seed)
    names = sorted(P)
    K = len(names)
    th0_init, rise, Tmean, Gimpl = [], [], [], []
    rows = []
    for k, nm in enumerate(names):
        x, T = np.array(P[nm]["x"]), np.array(P[nm]["T"])
        c = np.polyfit(x, T, 2)
        th0_init.append((np.polyval(c, 0.0) - T_A) / T_S)
        rise.append((np.polyval(c, -L_CM) - np.polyval(c, 0.0)) / T_S)
        slope = -np.polyfit(x * 1e-2, T, 1)[0]
        Tmean.append(T.mean())
        Gimpl.append(slope / P[nm]["q"] ** 3.2)
        rows += [((1 + xi / L_CM), (Ti - T_A) / T_S, P[nm]["sigma"] / T_S, k) for xi, Ti in zip(x, T)]
    b, a = map(float, np.polyfit(Tmean, np.log(Gimpl), 1))         # log G ~ a + b T  (start only)
    D = torch.tensor(np.array(rows))
    xd, od, sd, kd = D[:, 0:1], D[:, 1:2], D[:, 2:3], D[:, 3].long()
    q = torch.tensor([P[nm]["q"] for nm in names])
    s = torch.tensor(rise)
    th0 = torch.nn.Parameter(torch.tensor(th0_init))

    nc = cfg["n_col"]
    xc = sobol(nc, 1, seed).repeat(K, 1).requires_grad_(True)
    kc = torch.arange(K).repeat_interleave(nc)
    net_T = MLP(3, 1, cfg["width"], cfg["depth"])
    net_F = MLP(1, 1, 32, 3)
    with torch.no_grad():
        net_T.net[-1].weight.mul_(0.01)
        net_F.net[-1].weight.mul_(0.01)
    params = list(net_T.parameters()) + list(net_F.parameters()) + [th0]
    if n_mode == "free":
        n_par = torch.nn.Parameter(torch.tensor(3.0))
        params.append(n_par)
        n_of = lambda: n_par
    else:
        n_of = lambda: torch.tensor(float(n_mode))

    def theta(x, k):
        z = torch.cat([2 * x - 1, (k.double()[:, None] - (K - 1) / 2), torch.log(q[k])[:, None]], 1)
        return th0[k][:, None] + (1 - x) * s[k][:, None] * (1 + net_T(z))

    def logG(th):
        return a + b * (T_A + T_S * th) + net_F(2 * th - 1)

    thg = torch.linspace((1.29 - T_A) / T_S, (1.64 - T_A) / T_S, 141)[:, None].requires_grad_(True)

    def loss_fn():
        ld = (((theta(xd, kd) - od) / sd) ** 2).mean()
        th = theta(xc, kc)
        r = (d(th, xc) + (L_CM * 1e-2 / T_S) * torch.exp(logG(th)) * q[kc][:, None] ** n_of()) / s[kc][:, None]
        lr_ = (r ** 2).mean()
        lc = (d(d(logG(thg), thg), thg) ** 2).mean()
        parts = dict(data=ld.item(), res=lr_.item(), curv=lc.item())
        if n_mode == "free":
            parts["n"] = float(n_of())
        return ld + cfg["w_res"] * lr_ + cfg["w_curv"] * lc, parts

    train(params, loss_fn, adam_iters=cfg["adam_iters"], lr=2e-3, lr_final=1e-4, lbfgs_iters=cfg["lbfgs_iters"],
          log_every=2000, verbose=True, tag=f"{dataset}/n{n_mode}/s{seed}")
    _, fin = loss_fn()
    Tg = np.linspace(1.29, 1.64, 351)
    with torch.no_grad():
        G = torch.exp(logG(torch.tensor((Tg - T_A) / T_S)[:, None])).numpy()[:, 0]
    out = dict(dataset=dataset, n_mode=n_mode, seed=seed, cfg=cfg, n=float(n_of()),
               T0={nm: float(T_A + T_S * th0[k]) for k, nm in enumerate(names)},
               final=fin, n_data=len(rows), T_grid=Tg.tolist(), G_grid=G.tolist())
    tag = n_mode.replace(".", "p")
    json.dump(out, open(os.path.join(HERE, "..", "results", f"step6_pinn_{dataset}_n{tag}_seed{seed}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("T_grid", "G_grid")}), flush=True)
    return out


if __name__ == "__main__":
    cfg = dict(CFG)
    if len(sys.argv) > 4:
        cfg.update(json.loads(sys.argv[4]))
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), cfg)
