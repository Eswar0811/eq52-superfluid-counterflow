"""NEXT-STEPS Step 5 — n(T) as a function (runs on Kaggle, repo clone at /kaggle/working/eq52).

Installs the Step-5 version of src/inverse.py (adds n_mode linear / spline4, the non-monotone 'dip' truth,
and the 4 baths x 8 loads sweep via n_loads), smoke-tests the 4 new configs with a few iterations, then runs
  s5_{ramp,dip}_{linear,spline4}  x  seeds 0-4   (20 runs, noise-free, one at a time, seed-major)
and stops starting runs at 10.5 h. Results + logs -> /kaggle/working/eq52_step5_results.zip.
INVERSE_B64 is filled in by the packing step (zlib + base64 of src/inverse.py).
"""
import base64
import hashlib
import json
import os
import shutil
import subprocess
import time
import zlib

INVERSE_B64 = "__INVERSE_B64__"
R = os.environ.get("EQ52_ROOT", "/kaggle/working/eq52")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
BUDGET = float(os.environ.get("BUDGET_H", "10.5")) * 3600
PY = os.environ.get("PYTHON", "python")
CONFIGS = ["s5_ramp_linear", "s5_ramp_spline4", "s5_dip_linear", "s5_dip_spline4"]
os.makedirs(f"{R}/logs", exist_ok=True)

src = zlib.decompress(base64.b64decode(INVERSE_B64))
open(f"{R}/src/inverse.py", "wb").write(src)
print("installed Step-5 inverse.py, md5", hashlib.md5(src).hexdigest(), flush=True)


def job(cfg, seed, extra=(), log=None):
    with open(log, "w") as fh:
        return subprocess.run([PY, "inverse.py", cfg, str(seed), *extra], cwd=f"{R}/src",
                              env={**os.environ, "PINN_THREADS": "2"}, stdout=fh, stderr=subprocess.STDOUT).returncode


# smoke test: every new config end to end with a tiny budget, so a crash shows in minutes, not hours
quick = json.dumps({"adam_iters": 20, "lbfgs_iters": 20})
for cfg in CONFIGS:
    log = f"{R}/logs/smoke_{cfg}.log"
    rc = job(cfg, 0, (quick, "_smoke"), log)
    ok = rc == 0 and os.path.exists(f"{R}/results/inv_{cfg}_smoke_seed0.json")
    print("smoke", cfg, "OK" if ok else "FAILED", flush=True)
    if not ok:
        print(open(log).read()[-3000:], flush=True)
        raise SystemExit("smoke test failed; not starting the real runs")
for f in os.listdir(f"{R}/results"):
    if "_smoke_" in f:
        os.remove(f"{R}/results/{f}")

T0, durations = time.time(), []
stop = False
for s in range(5):
    for cfg in CONFIGS:
        if durations and time.time() - T0 + 1.15 * max(durations) > BUDGET:
            print("time limit reached, stopping", flush=True)
            stop = True
            break
        t = time.time()
        rc = job(cfg, s, (), f"{R}/logs/{cfg}_s{s}.log")
        durations.append(time.time() - t)
        p = f"{R}/results/inv_{cfg}_seed{s}.json"
        r = json.load(open(p)) if os.path.exists(p) else {}
        print((cfg, s), "rc", rc, "Fmax %.3f" % r.get("F_maxrel_band", float("nan")),
              "n_rms %.4f" % r.get("n_fun_rms_err", float("nan")), "%.1f min" % (durations[-1] / 60), flush=True)
    if stop:
        break

stage = f"{R}/results_step5"
os.makedirs(stage, exist_ok=True)
for d in ("results", "logs"):
    for f in os.listdir(f"{R}/{d}"):
        if f.startswith(("inv_s5_", "s5_", "smoke_")):
            shutil.copy(f"{R}/{d}/{f}", stage)
print(shutil.make_archive(f"{OUT}/eq52_step5_results", "zip", stage), flush=True)
print(sorted(os.listdir(stage)), flush=True)
