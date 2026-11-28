"""Eq. 52 Kaggle driver: runs all remaining experiments end to end in one session.

Place at the repo root (the notebook does this) and run:  python kaggle_driver.py
Env knobs: BUDGET_H (default 11.0 h of compute before wrap-up), PAR (parallel jobs, 2),
           THREADS (torch threads per job, 2), STRICT (1 = abort if the smoke check drifts), DRY_RUN (1 = fake jobs).

Stages, in priority order (NEXT-STEPS-eq52.md / KAGGLE-RUNBOOK-eq52.md):
  smoke   p3_full seed 0 re-run, compared with the repo's saved result (drift check + timing)
  tune    held-out tuning of w_res in {30,100,300,1000} on p5_noise3_m8, seeds 100-104
  reeval  best w_res re-evaluated on reporting seeds 0-4 (queued automatically once tune finishes)
  nist    full NIST Phase-5 grid noise{1,3,5} x m{4,8,16} x seeds 0-4 (cells already in the repo are skipped)
  ntrue   exponent grid n_true in {2.8,3.0,3.2,3.4,3.6}, p4_full (trainable n, init 3.0), seeds 0-4
  phase1  Phase-1 near-miss case Tb1.70_high, seeds 0-19 (failure rate); last, ~3.9 h per seed

Finished jobs are skipped (result JSON exists), so re-running resumes. Results from a previous session
attached under /kaggle/input are restored first. A job is only started if it is expected to finish before
the budget (timed per stage, PRIOR until measured); a job that does not fit is skipped and shorter ones are
still started. Anything still running at the hard limit is stopped. Outputs: results/, logs/,
results/kaggle_summary.json and /kaggle/working/eq52_results.zip (refreshed every 30 min and at the end).
"""
import glob
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC, RES, LOGS = f"{ROOT}/src", f"{ROOT}/results", f"{ROOT}/logs"
OUT_ZIP = os.environ.get("OUT_ZIP", "/kaggle/working/eq52_results.zip" if os.path.isdir("/kaggle/working") else f"{ROOT}/eq52_results.zip")
BUDGET = float(os.environ.get("BUDGET_H", "11.0")) * 3600
HARD = BUDGET + 0.4 * 3600
PAR = int(os.environ.get("PAR", "2"))
THREADS = os.environ.get("THREADS", "2")
STRICT = os.environ.get("STRICT", "1") == "1"
DRY = os.environ.get("DRY_RUN", "0") == "1"
T0 = time.time()
os.makedirs(LOGS, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def log(*a):
    print(f"[{(time.time() - T0) / 3600:5.2f}h]", *a, flush=True)


# ---------------------------------------------------------------- helper script for Phase-1 near-miss
PHASE1_HELPER = '''import json, sys
import phase1_steady as P
s = int(sys.argv[1])
r, _ = P.solve_case(1.70, 1.0, seed=s, verbose=False, tag=f"Tb1.70_high/s{s}")
r.update(seed=s, case="Tb1.70_high")
json.dump(r, open(f"../results/phase1_nearmiss_seed{s}.json", "w"), indent=2)
print(json.dumps(r), flush=True)
'''
with open(f"{SRC}/phase1_nearmiss.py", "w") as fh:
    fh.write(PHASE1_HELPER)


# ---------------------------------------------------------------- restore results from an earlier session
def restore():
    n = 0
    for z in glob.glob("/kaggle/input/**/eq52_results.zip", recursive=True):
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if name.startswith("results/") and not name.endswith("/") and not os.path.exists(f"{ROOT}/{name}"):
                    zf.extract(name, ROOT); n += 1
    for d in glob.glob("/kaggle/input/**/results", recursive=True):
        for f in glob.glob(f"{d}/*"):
            dst = f"{RES}/{os.path.basename(f)}"
            if os.path.isfile(f) and not os.path.exists(dst):
                shutil.copy2(f, dst); n += 1
    if n:
        log(f"restored {n} result files from /kaggle/input")


# ---------------------------------------------------------------- job definitions
def inv(stage, cfg, seed, over=None, tag="", nist=False):
    t = tag or ("_nist" if nist else "")
    args = [cfg, str(seed)] + ([json.dumps(over), t] if over is not None else [])
    return dict(stage=stage, id=f"inv_{cfg}{t}_s{seed}", script="inverse.py", args=args,
                env={"HE2_PROPS": "nist"} if nist else {}, out=f"{RES}/inv_{cfg}{t}_seed{seed}.json")


W_GRID = [30, 100, 300, 1000]
N_GRID = [2.8, 3.0, 3.2, 3.4, 3.6]
JOBS = [inv("smoke", "p3_full", 0, {}, "_kcheck")]
JOBS += [inv("tune", "p5_noise3_m8", s, {"w_res": w}, f"_tune_w{w}") for w in W_GRID for s in range(100, 105)]
JOBS += [inv("nist", f"p5_noise{p}_m{m}", s, nist=True) for p in (1, 3, 5) for m in (4, 8, 16) for s in range(5)]
JOBS += [inv("ntrue", "p4_full", s, {"n_true": v}, f"_ntrue{v}") for v in N_GRID for s in range(5)]
# Phase-1 last: ~3.9 h per seed on Kaggle (session 1), so it only fills time the short jobs leave
JOBS += [dict(stage="phase1", id=f"phase1_nearmiss_s{s}", script="phase1_nearmiss.py", args=[str(s)], env={},
              out=f"{RES}/phase1_nearmiss_seed{s}.json") for s in range(20)]
# duration priors (s) used until a stage has been timed in this session (session-1 Kaggle measurements)
PRIOR = {"smoke": 26 * 60, "tune": 30 * 60, "reeval": 30 * 60, "nist": 30 * 60, "ntrue": 30 * 60, "phase1": 235 * 60}


def load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def best_w():
    scores = {}
    for w in W_GRID:
        rs = [load(f"{RES}/inv_p5_noise3_m8_tune_w{w}_seed{s}.json") for s in range(100, 105)]
        rs = [r for r in rs if r]
        if len(rs) == 5:
            scores[w] = statistics.mean(r["F_rmsrel_band"] for r in rs)
    return (min(scores, key=scores.get) if len(scores) == len(W_GRID) else None), scores


# ---------------------------------------------------------------- fake job for DRY_RUN tests
FAKE = '''import json, random, sys, time
out, stage = sys.argv[1], sys.argv[2]
time.sleep(float(sys.argv[3]))
random.seed(out)
r = dict(F_maxrel_band=random.uniform(.05, .3), F_rmsrel_band=random.uniform(.02, .1), relL2_rise=10 ** random.uniform(-6, -2.5))
r["F_pass_10pct"] = r["F_maxrel_band"] < .1
if "ntrue" in out: r["n_true"] = float(out.split("ntrue")[1].split("_")[0]); r["n_recovered"] = r["n_true"] + random.gauss(0, .01)
elif "p5_" in out or "p4_" in out: r["n_recovered"] = 3.4 + random.gauss(0, .02)
json.dump(r, open(out, "w"))
'''


def launch(j):
    env = {**os.environ, "PINN_THREADS": THREADS, **j["env"]}
    if DRY:
        cmd = [sys.executable, "-c", FAKE, j["out"], j["stage"], os.environ.get("DRY_SLEEP", "0.2")]
    else:
        cmd = [sys.executable, j["script"]] + j["args"]
    fh = open(f"{LOGS}/{j['id']}.log", "w")
    p = subprocess.Popen(cmd, cwd=SRC, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return dict(job=j, p=p, t=time.time(), fh=fh)


# ---------------------------------------------------------------- outputs
def summarise(state):
    S = dict(elapsed_h=(time.time() - T0) / 3600, budget_h=BUDGET / 3600, parallel=PAR, threads=THREADS,
             dry_run=DRY, durations_min={k: [round(x / 60, 1) for x in v] for k, v in state["dur"].items()},
             unfinished=[j["id"] for j in JOBS if not os.path.exists(j["out"])], failed=state["failed"],
             notes=state["notes"])
    k = load(f"{RES}/inv_p3_full_kcheck_seed0.json"); ref = load(f"{RES}/inv_p3_full_seed0.json")
    if k and ref:
        S["smoke"] = dict(kaggle=k["F_maxrel_band"], repo=ref["F_maxrel_band"], drift=k["F_maxrel_band"] - ref["F_maxrel_band"])
    p1 = [r for r in (load(f"{RES}/phase1_nearmiss_seed{s}.json") for s in range(20)) if r]
    if p1:
        e = [r["relL2_rise"] for r in p1]
        S["phase1_nearmiss_Tb1.70_high"] = dict(n=len(e), target=1e-4, fail=sum(x >= 1e-4 for x in e),
                                               fail_rate=sum(x >= 1e-4 for x in e) / len(e), relL2_rise=e)

    def cell(pat):
        rs = [r for r in (load(f) for f in sorted(glob.glob(f"{RES}/{pat}"))) if r]
        if not rs:
            return None
        o = dict(n=len(rs), Fmax_mean=statistics.mean(r["F_maxrel_band"] for r in rs),
                 Frms_mean=statistics.mean(r["F_rmsrel_band"] for r in rs), pass10=sum(r["F_pass_10pct"] for r in rs))
        if "n_recovered" in rs[0]:
            n = [r["n_recovered"] for r in rs]
            o.update(n_mean=statistics.mean(n), n_std=statistics.pstdev(n))
        return o

    S["phase5_nist"] = {f"noise{p}_m{m}": cell(f"inv_p5_noise{p}_m{m}_nist_seed?.json") for p in (1, 3, 5) for m in (4, 8, 16)}
    bw, scores = best_w()
    S["tune_p5_noise3_m8"] = dict(seeds="100-104", metric="mean F_rmsrel_band", scores=scores, best_w_res=bw,
                                  cells={w: cell(f"inv_p5_noise3_m8_tune_w{w}_seed1??.json") for w in W_GRID})
    if bw is not None:
        S["reeval_p5_noise3_m8"] = dict(w_res=bw, seeds="0-4", tuned=cell(f"inv_p5_noise3_m8_eval_w{bw}_seed?.json"),
                                        old_default_w300_repo=cell("inv_p5_noise3_m8_seed?.json"))
    g = {v: cell(f"inv_p4_full_ntrue{v}_seed?.json") for v in N_GRID}
    S["ntrue_grid"] = g
    pts = [(v, c["n_mean"]) for v, c in g.items() if c and "n_mean" in c]
    if len(pts) >= 2:
        xs, ys = zip(*pts); mx, my = statistics.mean(xs), statistics.mean(ys)
        slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x in xs)
        S["ntrue_fit"] = dict(slope=slope, intercept=my - slope * mx, points=len(pts))
    json.dump(S, open(f"{RES}/kaggle_summary.json", "w"), indent=2, default=float)
    return S


def make_zip():
    tmp = OUT_ZIP + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for d in ("results", "figures", "logs"):
            for f in glob.glob(f"{ROOT}/{d}/**/*", recursive=True):
                if os.path.isfile(f):
                    z.write(f, os.path.relpath(f, ROOT))
    os.replace(tmp, OUT_ZIP)


# ---------------------------------------------------------------- scheduler
def main():
    restore()
    state = dict(dur={}, failed=[], notes=[])
    queue = [j for j in JOBS if not os.path.exists(j["out"])]
    log(f"{len(JOBS)} jobs defined, {len(queue)} to run, parallel={PAR}, threads={THREADS}, budget={BUDGET / 3600:.1f}h")
    running, reeval_done, last_zip, aborted = [], False, time.time(), False

    def est(stage):
        d = state["dur"].get(stage)
        return statistics.median(d) if d else (0.0 if DRY else PRIOR.get(stage, 30 * 60))

    while queue or running:
        now = time.time() - T0
        for r in list(running):
            if r["p"].poll() is None:
                if now > HARD:
                    r["p"].kill(); r["fh"].close(); running.remove(r)
                    state["notes"].append(f"killed at hard limit: {r['job']['id']}")
                continue
            r["fh"].close(); running.remove(r)
            j = r["job"]
            if r["p"].returncode == 0 and os.path.exists(j["out"]):
                state["dur"].setdefault(j["stage"], []).append(time.time() - r["t"])
                log(f"done {j['id']} in {(time.time() - r['t']) / 60:.1f} min ({len(queue)} queued)")
                if j["stage"] == "smoke":
                    k, ref = load(j["out"]), load(f"{RES}/inv_p3_full_seed0.json")
                    if k and ref:
                        drift = k["F_maxrel_band"] - ref["F_maxrel_band"]
                        log(f"smoke check: F_maxrel_band kaggle={k['F_maxrel_band']:.4f} repo={ref['F_maxrel_band']:.4f} drift={drift:+.4f}")
                        if abs(drift) > 0.02 and STRICT and not DRY:
                            state["notes"].append(f"ABORTED: smoke drift {drift:+.4f} > 0.02; investigate before trusting runs")
                            log("!!! smoke drift too large, stopping (set STRICT=0 to override)")
                            queue.clear(); aborted = True
            else:
                state["failed"].append(j["id"])
                log(f"FAILED {j['id']} (rc={r['p'].returncode}), see logs/{j['id']}.log")
        if not reeval_done and not aborted:
            bw, _ = best_w()
            if bw is not None:
                reeval_done = True
                new = [inv("reeval", "p5_noise3_m8", s, {"w_res": bw}, f"_eval_w{bw}") for s in range(5)]
                JOBS.extend(new)
                queue[:0] = [j for j in new if not os.path.exists(j["out"])]
                log(f"tuning done: best w_res={bw}; queued re-evaluation on seeds 0-4")
        while queue and len(running) < PAR:
            if any(r["job"]["stage"] == "smoke" for r in running):
                break  # wait for the smoke check before spending the budget
            # first queued job expected to finish within the budget; longer ones are skipped, not blocking
            fit = next((j for j in queue if now + 1.15 * est(j["stage"]) <= BUDGET), None)
            if fit is None:  # time only moves forward, so nothing queued will fit later either
                state["notes"].append(f"budget reached at {now / 3600:.2f}h; {len(queue)} jobs not started")
                log(f"budget reached: no remaining job fits; {len(queue)} not started")
                queue.clear(); break
            queue.remove(fit); running.append(launch(fit)); log(f"start {fit['id']}")
        if time.time() - last_zip > 1800:
            summarise(state); make_zip(); last_zip = time.time()
        time.sleep(0.2 if DRY else 5)

    S = summarise(state)
    if not DRY:
        rc = subprocess.run([sys.executable, "make_report.py"], cwd=SRC, env={**os.environ, "PINN_THREADS": THREADS},
                            stdout=open(f"{LOGS}/make_report.log", "w"), stderr=subprocess.STDOUT).returncode
        log(f"make_report.py rc={rc}")
    make_zip()
    log(f"finished; unfinished={len(S['unfinished'])} failed={len(S['failed'])}; zip -> {OUT_ZIP}")
    print(json.dumps({k: v for k, v in S.items() if k not in ("durations_min",)}, indent=1, default=float))


if __name__ == "__main__":
    main()
