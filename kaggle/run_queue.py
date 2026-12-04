"""Sequential Kaggle job queue with a time budget (one job at a time: parallel jobs ran ~4x slower each).

jobs file: one job per line,  <expected output file> | <shell command run from src/>
  lines starting with # are ignored. A job is skipped if its expected output already exists, so a
  killed session can be resumed by re-running the same cell (copy previous results back first).

Usage (Kaggle cell):
  !cd /kaggle/working/eq52 && python kaggle/run_queue.py kaggle/jobs_S1.txt --budget-h 11.0 --est-min 25
    --budget-h   stop launching new jobs once (elapsed + est) would pass this (Kaggle hard limit is 12 h)
    --est-min    your measured minutes per job (from the smoke test); used only for the stop decision
    --smoke      start the FIRST job for 3 minutes (ITER_SCALE=0.01 for scripts that read it) and stop:
               passes if it is still running or finished cleanly, fails if it crashed. Delete any output it made.
Results are zipped to /kaggle/working/<jobs-name>_results.zip after EVERY job, so nothing is lost at the cutoff.
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("jobs")
ap.add_argument("--budget-h", type=float, default=11.0)
ap.add_argument("--est-min", type=float, default=30.0)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--threads", default="4")
a = ap.parse_args()

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = os.path.join(root, "src")
os.makedirs(os.path.join(root, "logs"), exist_ok=True)
name = os.path.splitext(os.path.basename(a.jobs))[0]
zip_base = f"/kaggle/working/{name}_results" if os.path.isdir("/kaggle/working") else os.path.join(root, f"{name}_results")
jobs = []
for ln in open(a.jobs):
    ln = ln.strip()
    if not ln or ln.startswith("#"):
        continue
    out, cmd = [s.strip() for s in ln.split("|", 1)]
    jobs.append((out, cmd))

env = {**os.environ, "PINN_THREADS": a.threads, "OMP_NUM_THREADS": a.threads}
if a.smoke:
    out, cmd = jobs[0]
    print("SMOKE:", cmd, flush=True)
    # own process group, so the kill below also stops the python job, not just the shell
    p = subprocess.Popen(cmd, shell=True, cwd=src, env={**env, "ITER_SCALE": "0.01"},
                         start_new_session=hasattr(os, "killpg"))
    try:
        rc = p.wait(timeout=180)
        print(f"smoke: job finished, exit={rc}" + ("" if rc else f"  -> now DELETE {out} before the real run"), flush=True)
    except subprocess.TimeoutExpired:
        if hasattr(os, "killpg"):
            os.killpg(p.pid, signal.SIGKILL)
        else:
            p.kill()
        p.wait()
        rc = 0
        print("smoke: job ran 3 min without crashing -> pipeline OK", flush=True)
    sys.exit(rc)

t0 = time.time()
done = skipped = failed = 0
for i, (out, cmd) in enumerate(jobs):
    if os.path.exists(os.path.join(src, out)):
        skipped += 1
        continue
    el = (time.time() - t0) / 3600
    if el + a.est_min / 60 > a.budget_h:
        print(f"budget reached at {el:.2f} h; {len(jobs) - i} jobs left for the next session", flush=True)
        break
    log = os.path.join(root, "logs", f"{name}_{i:03d}.log")
    print(f"[{el:5.2f} h] job {i}: {cmd}", flush=True)
    t = time.time()
    with open(log, "w") as fh:
        r = subprocess.run(cmd, shell=True, cwd=src, env=env, stdout=fh, stderr=subprocess.STDOUT)
    ok = r.returncode == 0 and os.path.exists(os.path.join(src, out))
    done += ok
    failed += not ok
    print(f"   -> {'ok' if ok else 'FAILED (see ' + log + ')'} in {(time.time()-t)/60:.1f} min", flush=True)
    shutil.make_archive(zip_base, "zip", root, "results")       # results so far, every job
print(f"finished: {done} ok, {failed} failed, {skipped} skipped, {(time.time()-t0)/3600:.2f} h", flush=True)
shutil.make_archive(zip_base, "zip", root, "results")
print("zip:", zip_base + ".zip", flush=True)
