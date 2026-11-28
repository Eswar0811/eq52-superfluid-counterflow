"""Reference forward solver for transient 1D He-II counterflow (finite volume, method of lines).

Normalised system (same scaling as the rest of the repo, rho*c = 1):
    theta_t + q_x = 0,          theta_x + F(theta) |q|^(n-1) q = 0,       x in [0,1], t in [0, t_end]
    q(0,t) = Q(t)  (heater),    theta(1,t) = theta_b  (bath),             theta(x,0) = steady profile at Q(0)
Face fluxes invert the constitutive law:  q = -sign(g) (|g| / F)^(1/n),  g = theta_x at the face.
|g| is regularised as sqrt(g^2 + eps^2) (eps = 1e-9) only inside this reference solver, so the stiff
zero-gradient point cannot stall the integrator; the heater keeps q > 0, so gradients stay negative and
eps has no measurable effect (checked by `python transient_ref.py check`).
"""
import sys

import numpy as np
from scipy.integrate import solve_ivp

import he2

EPS = 1e-9


def pulse(q_lo, q_hi, t_end=1.0, hold=0.2):
    """Smooth heater sweep q_lo -> q_hi (hold) -> q_lo over [0, t_end]; ramps use a cosine smoothstep.
    hold = fraction of t_end spent at q_hi (centred). q_hi should not exceed the steady limit for the
    hottest allowed heater temperature, otherwise a long hold drives the channel through T_lambda."""
    a = 0.5 * (1 - hold)
    def Q(t):
        s = np.clip(np.asarray(t, dtype=float) / t_end, 0, 1)
        up = np.clip(s / a, 0, 1)
        dn = np.clip((1 - s) / a, 0, 1)
        r = np.minimum(up, dn)
        return q_lo + (q_hi - q_lo) * 0.5 * (1 - np.cos(np.pi * r))
    return Q


def solve(theta_b, Q, n, F=None, N=200, t_eval=None, t_end=1.0, eps=EPS, rtol=1e-8, atol=1e-11):
    """Returns (x_cells, t, theta[t, x]) ; F defaults to he2.F_true; n may be a float or callable n(theta)."""
    F = he2.F_true if F is None else F
    nf = n if callable(n) else (lambda th: n)
    dx = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    # initial state: steady profile for the load Q(0)
    if callable(n):
        th0 = he2.steady_profile_ode(xc, theta_b, Q(0.0), n) if F is he2.F_true else None
    else:
        th0 = he2.steady_profile(xc, theta_b, Q(0.0), n) if F is he2.F_true else None
    if th0 is None:
        th0 = steady_general(xc, theta_b, Q(0.0), nf, F)

    def face_q(th):
        g = np.empty(N)                     # faces 1..N (face N is the bath at x = 1)
        g[:-1] = np.diff(th) / dx
        g[-1] = (theta_b - th[-1]) / (0.5 * dx)
        thf = np.empty(N)
        thf[:-1] = 0.5 * (th[1:] + th[:-1])
        thf[-1] = 0.5 * (th[-1] + theta_b)
        thf = np.clip(thf, 0.0, 0.99)
        mag = np.sqrt(g ** 2 + eps ** 2)
        nn = nf(thf)
        return -np.sign(g) * (mag / F(thf)) ** (1.0 / nn)

    def rhs(t, th):
        qf = face_q(th)
        qin = np.concatenate([[Q(t)], qf[:-1]])   # flux entering each cell from the left
        return -(qf - qin) / dx

    t_eval = np.linspace(0, t_end, 101) if t_eval is None else t_eval
    sol = solve_ivp(rhs, (0, t_end), th0, method="BDF", t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return xc, sol.t, sol.y.T


def steady_general(x, theta_b, q, nf, F):
    rhs = lambda s, th: [-F(np.clip(th[0], 0, 0.99)) * q ** nf(th[0])]
    sol = solve_ivp(rhs, (1.0, 0.0), [theta_b], rtol=1e-11, atol=1e-13, dense_output=True, method="DOP853")
    return sol.sol(x)[0]


def sample(xc, t, TH, xs, ts):
    """Interpolate the FV solution to sensor positions xs (in [0,1]) and times ts (subset of t)."""
    ti = [int(np.argmin(np.abs(t - tt))) for tt in ts]
    xg = np.concatenate([xc, [1.0]])
    out = []
    for k in ti:
        row = np.concatenate([TH[k], [TH[k, -1] * 0 + np.nan]])
        row[-1] = np.nan
        out.append(np.interp(xs, xc, TH[k], left=None))
    return np.array(out)


if __name__ == "__main__":
    import time
    tb = he2.theta_of_T(1.70)
    n = 3.4
    qmax = he2.qhat_max(tb, he2.theta_of_T(2.15), n)
    Q = pulse(0.1 * qmax, qmax)
    for N in (100, 200, 400):
        t0 = time.time()
        xc, t, TH = solve(tb, Q, n, N=N)
        print(f"N={N}: {time.time()-t0:.1f}s  peak heater-cell T={he2.T_of_theta(TH[:,0].max()):.4f} K  "
              f"theta(x=0.5,t=0.5)={np.interp(0.5, xc, TH[50]):.6f}")
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        _, _, A = solve(tb, Q, n, N=200, eps=1e-9)
        _, _, B = solve(tb, Q, n, N=200, eps=1e-7)
        print("eps sensitivity (max |dtheta|):", np.abs(A - B).max())
        # steady check: constant Q must stay at the steady profile
        xc, t, C = solve(tb, lambda t: 0.5 * qmax, n, N=400)
        ex = he2.steady_profile(xc, tb, 0.5 * qmax, n)
        print("steady-state drift (max |dtheta|), N=400:", np.abs(C[-1] - ex).max())
