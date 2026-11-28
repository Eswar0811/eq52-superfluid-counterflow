"""Diagnostic for the PINN's ~9 % noise-free floor (the regularised baseline reaches 0.4 % on the same data).
Part A (seconds): can the PINN's F network (MLP 1-32x3-1, tanh, log-parameterised, input clamp [0, 0.98])
represent log F_true at all? Supervised fit, Adam + L-BFGS, no physics. If this error is well below 9 %,
the floor comes from the inverse optimisation / loss weighting, not from network capacity.
Usage: python pinn_floor_diag.py
"""
import pinn  # noqa: F401
import numpy as np
import torch
import he2
from pinn import MLP, train

BAND = (he2.theta_of_T(1.7), he2.theta_of_T(2.1))
for backend in ("correlation", "nist"):
    he2.set_backend(backend)
    torch.manual_seed(0)
    th = torch.linspace(he2.theta_of_T(1.7), he2.theta_of_T(2.15), 400)[:, None]
    target = torch.tensor(np.log(he2.F_true(th.numpy())))
    net = MLP(1, 1, 32, 3)
    lf = lambda t: net(2 * t.clamp(0.0, 0.98) - 1)
    train(net.parameters(), lambda: (((lf(th) - target) ** 2).mean(), {}), adam_iters=3000, lr=2e-3,
          lbfgs_iters=5000, verbose=False)
    thb = torch.linspace(*BAND, 401)[:, None]
    with torch.no_grad():
        Fp = torch.exp(lf(thb)).numpy()[:, 0]
    Ft = he2.F_true(thb.numpy()[:, 0])
    print(f"{backend:12s} supervised representation error of the F network: max {100*np.max(np.abs(Fp-Ft)/Ft):.3f} %")
