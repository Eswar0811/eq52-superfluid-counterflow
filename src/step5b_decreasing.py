"""Step 5b: rerun the n(T) study with a temperature-DECREASING exponent, as measured by
Sato et al., AIP Conf. Proc. 823, 387 (2006): m ~ 3.4 well below T_lambda, falling to ~3.3 near it.
The original Step 5 truth rose 3.25 -> 3.55, i.e. the opposite trend.

Two truths (T in K, linear in T over 1.7-2.1 K, held constant outside):
    dec_sato    3.40 -> 3.30   (the measured trend and size, delta = 0.10)
    dec_mirror  3.55 -> 3.25   (same 0.30 swing as the original test, mirrored; keeps difficulty comparable)

It wraps src/inverse.py without editing it: the truth is injected by replacing inverse.n_fun_true
(the function inverse.run() uses for data generation AND scoring when the config has n_true="function").
If your modified inverse.py keeps a truth table instead, the script also registers the truths there
when it finds a module-level dict that already holds the "dip" truth.

Usage (from src/):
    python step5b_decreasing.py <config> <seed> <truth> ['{"json":"overrides"}']
      config: any config whose n_true is the temperature-dependent truth (e.g. the Step 5 linear / spline4
              configs from kaggle/step5_job.py, or the original p4_nfun_full)
      truth:  dec_sato | dec_mirror
Output: ../results/inv_<config>_<truth>_seed<seed>.json/.npz  (tag added by the wrapper)
"""
import json
import sys

import numpy as np

import inverse
import he2

TRUTHS = {
    "dec_sato": (3.40, 3.30),
    "dec_mirror": (3.55, 3.25),
}


def make_truth(n_lo, n_hi):
    def n_fun(th):
        T = he2.T_of_theta(th)
        s = (T - 1.7) / 0.4
        s = np.clip(s, 0.0, 1.0) if isinstance(s, np.ndarray) or np.isscalar(s) else s.clamp(0.0, 1.0)
        return n_lo + (n_hi - n_lo) * s
    return n_fun


def main():
    cfg, seed, truth = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if len(sys.argv) > 4:
        inverse.OVERRIDES = json.loads(sys.argv[4])
        inverse.DEFAULTS.update(inverse.OVERRIDES)
    fn = make_truth(*TRUTHS[truth])
    inverse.n_fun_true = fn                                  # original code path
    registered = False
    for name, obj in vars(inverse).items():                  # modified code path (truth table)
        if isinstance(obj, dict) and "dip" in obj:
            obj[truth] = fn
            registered = True
            print(f"registered truth '{truth}' in inverse.{name}", flush=True)
    if hasattr(inverse, "TRUTH_LABEL"):                      # the loop above also put fn in TRUTH_LABEL; JSON needs a string
        inverse.TRUTH_LABEL[truth] = f"{truth}: {TRUTHS[truth][0]} -> {TRUTHS[truth][1]} linear in T"
    th = he2.theta_of_T(np.array([1.7, 1.9, 2.1]))
    print("truth n(T) at 1.7/1.9/2.1 K:", np.round(fn(th), 3), flush=True)
    if registered and "n_true" in inverse.CONFIGS.get(cfg, {}):
        inverse.CONFIGS[cfg] = {**inverse.CONFIGS[cfg], "n_true": truth}
    res = inverse.run(cfg, seed, tag=f"_{truth}")
    # the stock JSON labels every function truth "3.25->3.55"; fix the label and keep a check value
    path = f"../results/inv_{cfg}_{truth}_seed{seed}.json"
    r = json.load(open(path))
    r["n_true"] = f"{truth}: {TRUTHS[truth][0]} at 1.7 K -> {TRUTHS[truth][1]} at 2.1 K (linear in T)"
    json.dump(r, open(path, "w"), indent=2)
    print("saved", path, "F_max", r.get("F_maxrel_band"), "n rms", r.get("n_fun_rms_err"), flush=True)


if __name__ == "__main__":
    main()
