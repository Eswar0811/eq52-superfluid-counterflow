"""NEXT-STEPS Step 4.2 — blind test (runs on Kaggle, from the repo clone at /kaggle/working/eq52).

A script picks the true exponent n_true (uniform 2.8-3.6) and a noise level (0, 1% or 3%) with an
OS random source, and seals them: the truth is written base64-encoded to results/blind_sealed.txt and
its SHA-256 is printed in the log as a commitment. The inverse problem (p4_full: trainable n, init 3.0)
is then solved on reporting seeds 0-4 without anyone seeing the truth. Everything that would reveal it
(full result JSONs, NPZ data, training logs) goes into /kaggle/working/blind_sealed_runs.zip; only the
recovered exponent and f(T) errors are written to results/blind_public.json. Reveal afterwards with
kaggle/blind_reveal.py.
"""
import base64
import hashlib
import json
import os
import secrets
import subprocess
import time
import zipfile

R = os.environ.get("EQ52_ROOT", "/kaggle/working/eq52")
RES, LOGS = f"{R}/results", f"{R}/logs"
SEALED_ZIP = os.environ.get("SEALED_ZIP", "/kaggle/working/blind_sealed_runs.zip")
os.makedirs(LOGS, exist_ok=True)

rng = secrets.SystemRandom()
truth = {"n_true": round(rng.uniform(2.8, 3.6), 3), "noise": rng.choice([0.0, 0.01, 0.03]),
         "nonce": secrets.token_hex(16)}
sealed = base64.b64encode(json.dumps(truth).encode()).decode()
open(f"{RES}/blind_sealed.txt", "w").write(sealed)
print("truth sealed in results/blind_sealed.txt; sha256 =", hashlib.sha256(sealed.encode()).hexdigest(), flush=True)

over = json.dumps({"n_true": truth["n_true"], "noise": truth["noise"]})
pub = []
with zipfile.ZipFile(SEALED_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for s in range(5):
        t0, log = time.time(), f"{LOGS}/blind_s{s}.log"
        with open(log, "w") as fh:
            rc = subprocess.run([os.environ.get("PYTHON", "python"), "inverse.py", "p4_full", str(s), over, "_blind"],
                                cwd=f"{R}/src", env={**os.environ, "PINN_THREADS": "2"},
                                stdout=fh, stderr=subprocess.STDOUT).returncode
        base = f"{RES}/inv_p4_full_blind_seed{s}"
        row = dict(seed=s, returncode=rc, minutes=round((time.time() - t0) / 60, 1))
        if os.path.exists(base + ".json"):
            r = json.load(open(base + ".json"))
            row.update(n_recovered=r["n_recovered"], F_maxrel_band=r["F_maxrel_band"],
                       F_rmsrel_band=r["F_rmsrel_band"], F_pass_10pct=r["F_pass_10pct"])
        for f in (base + ".json", base + ".npz", log):
            if os.path.exists(f):
                z.write(f, os.path.basename(f))
                os.remove(f)
        pub.append(row)
        print("seed", s, "rc", rc, "n_recovered", round(row.get("n_recovered", float("nan")), 4),
              "minutes", row["minutes"], flush=True)

json.dump(pub, open(f"{RES}/blind_public.json", "w"), indent=1)
print(json.dumps(pub, indent=1), flush=True)
with zipfile.ZipFile(os.path.join(os.path.dirname(SEALED_ZIP), "blind_results.zip"), "w") as z:
    for f in ("blind_public.json", "blind_sealed.txt"):
        z.write(f"{RES}/{f}", f)
z.close()
z = zipfile.ZipFile(SEALED_ZIP, "a")  # bundle the sealed truth with the sealed runs too
z.write(f"{RES}/blind_sealed.txt", "blind_sealed.txt"); z.close()
