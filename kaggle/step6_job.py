"""NEXT-STEPS Step 6 — Kaggle job: PINN for Experiment 1 (real Dimotakis data) and Experiment 2 (replay).

Installs src/step6_pinn.py, data/dimotakis_1972/model2_profiles.csv and results/step6_replay_data.json
(embedded below by the packing step), smoke-tests every mode with a tiny budget, then runs
  {real, replay} x n_mode {3.4, 3.0, free} x seeds 0-4   (30 runs, one at a time, seed-major)
with a 10.5 h limit, and zips results + logs -> /kaggle/working/eq52_step6_results.zip.
"""
import base64
import json
import os
import shutil
import subprocess
import time
import zlib

FILES = {"src/step6_pinn.py": "__PINN__", "src/step6_common.py": "__COMMON__",
         "data/dimotakis_1972/model2_profiles.csv": "__CSV__"}
REPLAY_T0 = {"4_1": 1.2979286620905437, "4_2": 1.392401171169617, "4_3": 1.5746084986877484}   # T(0) per profile from the local n = 3.4 baseline fit (results/step6_baseline.json)
R = os.environ.get("EQ52_ROOT", "/kaggle/working/eq52")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
BUDGET = float(os.environ.get("BUDGET_H", "10.5")) * 3600
PY = os.environ.get("PYTHON", "python")
MODES = ["3.4", "3.0", "free"]
os.makedirs(f"{R}/logs", exist_ok=True)
for rel, b64 in FILES.items():
    os.makedirs(os.path.dirname(f"{R}/{rel}"), exist_ok=True)
    open(f"{R}/{rel}", "wb").write(zlib.decompress(base64.b64decode(b64)))
    print("installed", rel, flush=True)
# Experiment 2 datasets: regenerated here exactly as step6_run_baseline.py does (same seeds, same T(0))
gen = ("import json, step6_common as s6; P = s6.load(); T0 = " + json.dumps(REPLAY_T0) + "; "
       "S = {s: {k: dict(q=v['q'], sigma=v['sigma'], x=v['x'].tolist(), T=v['T'].tolist()) for k, v in s6.replay(P, T0, s).items()} for s in range(5)}; "
       "json.dump(dict(T0=T0, sets=S), open('../results/step6_replay_data.json', 'w')); print('replay datasets written')")
os.makedirs(f"{R}/results", exist_ok=True)
print(subprocess.run([PY, "-c", gen], cwd=f"{R}/src", capture_output=True, text=True).stdout.strip(), flush=True)


def job(args, log):
    with open(log, "w") as fh:
        return subprocess.run([PY, "step6_pinn.py", *args], cwd=f"{R}/src", env={**os.environ, "PINN_THREADS": "2"},
                              stdout=fh, stderr=subprocess.STDOUT).returncode


quick = json.dumps({"adam_iters": 20, "lbfgs_iters": 20})
for ds in ("real", "replay"):
    for m in MODES:
        log = f"{R}/logs/smoke_{ds}_{m}.log"
        rc = job([ds, m, "0", quick], log)
        ok = rc == 0 and os.path.exists(f"{R}/results/step6_pinn_{ds}_n{m.replace('.', 'p')}_seed0.json")
        print("smoke", ds, m, "OK" if ok else "FAILED", flush=True)
        if not ok:
            print(open(log).read()[-3000:], flush=True)
            raise SystemExit("smoke test failed; not starting the real runs")
for f in os.listdir(f"{R}/results"):
    if f.startswith("step6_pinn_"):
        os.remove(f"{R}/results/{f}")

T0, durations, stop = time.time(), [], False
for seed in range(5):
    for ds in ("real", "replay"):
        for m in MODES:
            if durations and time.time() - T0 + 1.15 * max(durations) > BUDGET:
                print("time limit reached, stopping", flush=True)
                stop = True
                break
            t = time.time()
            rc = job([ds, m, str(seed)], f"{R}/logs/step6_{ds}_n{m}_s{seed}.log")
            durations.append(time.time() - t)
            p = f"{R}/results/step6_pinn_{ds}_n{m.replace('.', 'p')}_seed{seed}.json"
            r = json.load(open(p)) if os.path.exists(p) else {}
            print((ds, m, seed), "rc", rc, "n %.3f" % r.get("n", float("nan")),
                  "data %.3g" % r.get("final", {}).get("data", float("nan")), "%.1f min" % (durations[-1] / 60), flush=True)
        if stop:
            break
    if stop:
        break

stage = f"{R}/results_step6"
os.makedirs(stage, exist_ok=True)
for d_ in ("results", "logs"):
    for f in os.listdir(f"{R}/{d_}"):
        if f.startswith(("step6_", "smoke_")):
            shutil.copy(f"{R}/{d_}/{f}", stage)
print(shutil.make_archive(f"{OUT}/eq52_step6_results", "zip", stage), flush=True)
print(sorted(os.listdir(stage)), flush=True)
