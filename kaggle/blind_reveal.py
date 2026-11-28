"""NEXT-STEPS Step 4.2 — reveal the blind test. Run only after recording the recovered exponent.

usage: python blind_reveal.py <folder containing blind_public.json and blind_sealed.txt> [expected sha256]
"""
import base64
import hashlib
import json
import statistics
import sys

d = sys.argv[1]
sealed = open(f"{d}/blind_sealed.txt").read().strip()
sha = hashlib.sha256(sealed.encode()).hexdigest()
print("sha256 of sealed file:", sha)
if len(sys.argv) > 2:
    print("matches the commitment printed in the Kaggle log:", sha == sys.argv[2])
truth = json.loads(base64.b64decode(sealed))
pub = json.load(open(f"{d}/blind_public.json"))
n = [r["n_recovered"] for r in pub if "n_recovered" in r]
print(f"recovered n (seeds 0-4): {statistics.mean(n):.4f} ± {statistics.pstdev(n):.4f}  {['%.4f' % x for x in n]}")
print(f"TRUE n = {truth['n_true']}, noise = {100 * truth['noise']:.0f}%")
print(f"error = {statistics.mean(n) - truth['n_true']:+.4f}")
print("f(T) max error per seed:", ["%.1f%%" % (100 * r["F_maxrel_band"]) for r in pub if "F_maxrel_band" in r])
