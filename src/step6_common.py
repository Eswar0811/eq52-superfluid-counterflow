"""NEXT-STEPS Step 6 — shared code (numpy/scipy only): real data, reference laws, classical baseline, replay data.

Model (unit-safe, Step 6.2):  dT/dx = -G(T) (q/q_ref)^n,  q_ref = 1 W/cm^2,  G(T) = f(T) q_ref^n  [K/m].
Data: Dimotakis (1972) Model II, Figs. 4.1-4.3, digitised -> ../data/dimotakis_1972/model2_profiles.csv.
x [cm] is measured from the channel exit (x = 0, bath end) into the channel (x < 0); the constant-area section
is L = 0.9525 cm long, so the heater side is at x = -L.
"""
import csv
import os

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "dimotakis_1972", "model2_profiles.csv")
L_CM = 0.9525
Q_REF = 1.0                                   # W/cm^2  (= 1e4 W/m^2)
T_LAMBDA = 2.1768
SIGMA_MK = {"4_1": 0.064, "4_2": 0.130, "4_3": 0.125}   # scatter about a quadratic (plan section 2)
BUMP = (-0.40, -0.33)                          # Fig 4.1 local disturbance, excluded in the primary fit
T_GRID = np.linspace(1.27, 1.66, 4000)         # quadrature grid for the conductivity integral
D_CM = 0.3175                                  # Model II channel I.D. (1/8 in)
# Fix guide 6.3: optionally drop points within one channel diameter of the exit (x > -D). Dimotakis puts the
# vanishing gradient in the free jet outside the channel (x > 0), where no digitised point lies; the cut is a
# sensitivity check. Selected by load(exit_cut=True) or the dataset name "realcut".


# ---------------------------------------------------------------- data
def load(include_bump=False, exit_cut=False):
    """dict profile -> dict(q, x [cm], T [K], sigma [K]); exit_cut drops points with x > -D_CM"""
    P = {}
    for r in csv.DictReader(open(DATA)):
        p = P.setdefault(r["profile"], dict(q=float(r["q_W_cm2"]), run=int(r["run"]), x=[], T=[]))
        x = float(r["x_cm"])
        if r["profile"] == "4_1" and not include_bump and BUMP[0] <= x <= BUMP[1]:
            continue
        if exit_cut and x > -D_CM:
            continue
        p["x"].append(x)
        p["T"].append(float(r["T_K"]))
    for k, p in P.items():
        p["x"], p["T"] = np.array(p["x"]), np.array(p["T"])
        p["sigma"] = SIGMA_MK[k] * 1e-3
    return P


# ---------------------------------------------------------------- reference laws
# NIST TN 1334 saturated-liquid rows (density kg/m3, entropy J/(g K)); 1.20-1.55 K read from Appendix A
# (data/nist_tn1334/tn1334.txt, lines 891-913), 1.60-2.15 K as parsed by nist_props.
_T_LOW = np.array([1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50, 1.55])
_RHO_LOW = np.array([145.2, 145.2, 145.2, 145.2, 145.2, 145.2, 145.2, 145.3])
_S_LOW = np.array([0.05096, 0.06566, 0.08357, 0.1051, 0.1308, 0.1610, 0.1962, 0.2370])


def _props():
    import nist_props as npp
    T = np.r_[_T_LOW, npp._T]
    return CubicSpline(T, np.r_[_RHO_LOW, npp._RHO]), CubicSpline(T, np.r_[_S_LOW, npp._S] * 1e3)


_rho, _S = None, None


def two_fluid(T):
    global _rho, _S
    if _rho is None:
        _rho, _S = _props()
    import nist_props as npp
    T = np.asarray(T, dtype=float)
    rho, S, fs = _rho(T), _S(T), npp.rho_s_frac(T)
    return rho, S, rho * fs, rho * (1 - fs)


def f_from_A(T, A):
    """f = A rho_n / (rho_s^3 S^4 T^3)  [K m^-1 (W/m^2)^-3], A in m s/kg."""
    rho, S, rs, rn = two_fluid(T)
    return A * rn / (rs ** 3 * S ** 4 * np.asarray(T) ** 3)


def G_nist(T, n=3.0):
    """NIST TN 1334 (Eq. 16-20): f = 1/k, G = f q_ref^n with q_ref = 1e4 W/m^2 (n = 3 law)."""
    rho, S, rs, rn = two_fluid(T)
    A = 383.7 + 10.649 * rn
    A = np.where(A > 1413 + 12.4 * (rho - 160), 558.9 * rho / rs, A)
    return f_from_A(T, A) * (1e4) ** n


def G_dimotakis(T, n=3.0):
    """Dimotakis' measured fit (thesis p. 47): log10 A = 1.10 + 3.12 log10 T + 0.0076/(1 - T/T_lambda), cgs."""
    T = np.asarray(T, dtype=float)
    A_cgs = 10 ** (1.10 + 3.12 * np.log10(T) + 0.0076 / (1 - T / T_LAMBDA))   # cm s/g
    return f_from_A(T, 10.0 * A_cgs) * (1e4) ** n                                # 1 cm s/g = 10 m s/kg


# ---------------------------------------------------------------- forward model (exact for constant q)
def profile(x_cm, T0, G_fun, q, n):
    """Integrate dT/dx = -G(T) (q/q_ref)^n from T(0) = T0 into the channel (x < 0), via H(T) = int dT/G."""
    invG = 1.0 / G_fun(T_GRID)
    H = np.concatenate([[0.0], np.cumsum(0.5 * (invG[1:] + invG[:-1]) * np.diff(T_GRID))])
    target = np.interp(T0, T_GRID, H) + (q / Q_REF) ** n * (-np.asarray(x_cm) * 1e-2)
    return np.interp(target, H, T_GRID)


# ---------------------------------------------------------------- classical baseline
KNOTS = np.array([1.29, 1.45, 1.64])


def logG_spline(c):
    return CubicSpline(KNOTS, c, bc_type="natural")


def fit_baseline(P, n_mode=3.4, n_starts=10, seed=0):
    """n_mode: float (fixed) or 'free'. Returns dict with G at the data temperatures, n, T0 per profile."""
    names = sorted(P)
    free = n_mode == "free"
    T0_init = np.array([np.polyval(np.polyfit(P[k]["x"], P[k]["T"], 2), 0.0) for k in names])

    def unpack(p):
        c, T0 = p[:3], p[3:6]
        n = p[6] if free else float(n_mode)
        return c, T0, n

    def res(p):
        c, T0, n = unpack(p)
        s = logG_spline(c)
        G = lambda T: np.exp(s(T))
        return np.concatenate([(profile(P[k]["x"], T0[i], G, P[k]["q"], n) - P[k]["T"]) / P[k]["sigma"]
                               for i, k in enumerate(names)])

    rng = np.random.default_rng(1000 + seed)
    lo = np.r_[np.full(3, -12.0), T0_init - 0.005, [2.0] if free else []]
    hi = np.r_[np.full(3, 12.0), T0_init + 0.005, [5.0] if free else []]
    best = None
    for s in range(n_starts):
        c0 = np.log([5.0, 1.0, 0.3]) + (0 if s == 0 else rng.normal(0, 1.0, 3))
        p0 = np.r_[c0, T0_init, ([3.0] if s == 0 else [rng.uniform(2.8, 3.6)]) if free else []]
        r = least_squares(res, np.clip(p0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), x_scale="jac", max_nfev=4000)
        if best is None or r.cost < best.cost:
            best = r
    c, T0, n = unpack(best.x)
    chi2 = float(2 * best.cost / (len(best.fun) - len(best.x)))
    return dict(method="baseline", n_mode=str(n_mode), n=float(n), T0=dict(zip(names, map(float, T0))),
                logG_knots=list(map(float, c)), chi2_red=chi2, G=lambda T, c=c: np.exp(logG_spline(c)(T)))


# ---------------------------------------------------------------- synthetic replay data (Experiment 2)
def replay(P, T0, seed, n_true=3.4, G_true=G_nist):
    """Same x, q, sigma and T(0) as the real profiles; truth G_true(T) (NIST at q_ref) and n_true."""
    rng = np.random.default_rng(seed)
    Q = {}
    for k in sorted(P):
        clean = profile(P[k]["x"], T0[k], G_true, P[k]["q"], n_true)
        Q[k] = dict(P[k], T=clean + P[k]["sigma"] * rng.standard_normal(len(clean)))
    return Q


def data_space(P, G_fun, n):
    """Fix guide 6.2 (1): misfit in data space, independent of q_ref. For each profile, predict T(x) with the
    law (G_fun, n) at that run's measured q, fitting only the bath-end temperature T(0); report rms and max
    residual as a fraction of the measured temperature rise across the profile."""
    from scipy.optimize import minimize_scalar
    out = {}
    for k in sorted(P):
        x, T = np.asarray(P[k]["x"]), np.asarray(P[k]["T"])
        r = lambda T0: profile(x, T0, G_fun, P[k]["q"], n) - T
        T0 = minimize_scalar(lambda T0: np.sum(r(T0) ** 2), bounds=(T.min() - 0.05, T.min() + 0.01), method="bounded").x
        e, dT = r(T0), T.max() - T.min()
        out[k] = dict(T0=float(T0), rms_frac=float(np.sqrt(np.mean(e ** 2)) / dT), max_frac=float(np.max(np.abs(e)) / dT),
                      dT_meas_mK=float(1e3 * dT))
    return out


def ratio_at_flux(G_fun, n, P):
    """Fix guide 6.2 (3): r(q) = G_fit(T) q^n / (G_nist(T) q^3) with q in W/cm^2 (q_ref = 1), at the geometric
    mean of the measured fluxes and its range over the measured span, averaged over each profile's T range."""
    qs = np.array([P[k]["q"] for k in sorted(P)])
    qg = float(np.exp(np.mean(np.log(qs))))
    Tall = np.concatenate([np.linspace(P[k]["T"].min(), P[k]["T"].max(), 60) for k in sorted(P)])
    base = float(np.mean(G_fun(Tall) / G_nist(Tall)))
    r = lambda q: base * q ** (n - 3.0)
    return dict(q_geo_mean=qg, ratio_at_qgm=r(qg), ratio_range=[r(qs.min()), r(qs.max())])


def data_temperatures(P, n=60):
    """Evaluation temperatures: the T range covered by each profile (plan section 4)."""
    return {k: np.linspace(P[k]["T"].min(), P[k]["T"].max(), n) for k in sorted(P)}
