"""NEXT-STEPS Step 4.3 — exponent grid with noise (runs on Kaggle, repo clone at /kaggle/working/eq52).

n_true in {2.8, 3.0, 3.2, 3.4, 3.6} x seeds 0-4, p4_full (trainable n, init 3.0), at one noise level per
session (NOISE env: 0.01 or 0.03). w_res is the code default for noisy runs (NOISY_W_RES = 300).
One run at a time (parallel runs slow each other down on Kaggle's 4 vCPU); seed-major order so every
exponent gets seeds early; stops starting runs at 10.5 h; then zips results + logs.
"""
import json
import os
import shutil
import subprocess
import time

NOISE = float(os.environ.get("NOISE", "0.01"))
R = os.environ.get("EQ52_ROOT", "/kaggle/working/eq52")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
BUDGET = float(os.environ.get("BUDGET_H", "10.5")) * 3600
pct = int(round(NOISE * 100))
os.makedirs(f"{R}/logs", exist_ok=True)
T0, durations = time.time(), []
print(f"Step 4.3: noise {pct}%, w_res default (300), 25 runs", flush=True)
for s in range(5):
    for v in (2.8, 3.0, 3.2, 3.4, 3.6):
        if durations and time.time() - T0 + 1.15 * max(durations) > BUDGET:
            print("time limit reached, stopping", flush=True)
            break
        tag, t = f"_ntrue{v}_noise{pct}", time.time()
        with open(f"{R}/logs/ntrue{v}_noise{pct}_s{s}.log", "w") as fh:
            rc = subprocess.run([os.environ.get("PYTHON", "python"), "inverse.py", "p4_full", str(s),
                                 json.dumps({"n_true": v, "noise": NOISE}), tag],
                                cwd=f"{R}/src", env={**os.environ, "PINN_THREADS": "2"},
                                stdout=fh, stderr=subprocess.STDOUT).returncode
        durations.append(time.time() - t)
        res = f"{R}/results/inv_p4_full{tag}_seed{s}.json"
        n = json.load(open(res))["n_recovered"] if os.path.exists(res) else float("nan")
        print((v, s), "rc", rc, "n_recovered", round(n, 4), round(durations[-1] / 60, 1), "min", flush=True)
    else:
        continue
    break

stage = f"{R}/results_noise{pct}"
os.makedirs(stage, exist_ok=True)
for d in ("results", "logs"):
    for f in os.listdir(f"{R}/{d}"):
        if f"_noise{pct}" in f:
            shutil.copy(f"{R}/{d}/{f}", stage)
print(shutil.make_archive(f"{OUT}/eq52_noise{pct}_results", "zip", stage), flush=True)
print(sorted(os.listdir(stage)), flush=True)
