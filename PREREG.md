# Pre-registration — Eq. 52 fix-and-strengthen round

Commit this file BEFORE starting session K1. Do not edit after results come in; add dated amendments at the end.

## Seeds
- Reporting seeds: 0–4. Tuning seeds: 100–102. Nothing is tuned on seeds 0–4.

## Metrics (all reported, in this order)
1. rms relative error of f over 1.7–2.1 K (primary for tuning decisions)
2. max relative error of f over 1.7–2.1 K (the guide's 10 % criterion)
3. max relative error over the band actually covered by data (transient runs)
4. recovered n: bias and seed spread

## Tuning rules
- PINN: w_res from {30, 100, 300, 1000} by lowest mean rms on cells (1 %, m=8) and (3 %, m=8), seeds 100–102.
  Then w_curv from {1e-5, 1e-4, 1e-3} at that w_res, same rule. Ties (< 0.2 pp) -> keep the repo default.
- Baseline: lambda from {1e-4, 1e-3, 1e-2, 1e-1, 1} by the same rule on the same tuning datasets.
- Both methods get the same tuning budget and the same data.

## Hypotheses for the transient sweep experiment (1 % noise, 8 sensors, seeds 0–2)
- H1: 4 baths x one sweep, t_end = 30: PINN n within ±0.05 of 3.4 and f max error <= 15 %.
- H2: 1 bath x one sweep, t_end = 30: PINN n within ±0.10 (steady single profile gives 2.7 ± 0.2).
- H3: quasi-steady regression error grows as t_end decreases (30 -> 10 -> 3); PINN error grows less.
- H4: PINN accuracy within 1.5x of the PDE-constrained classical fit, at lower or equal compute.
Outcome rule: H1 and H2 true -> transient result becomes the headline. Otherwise the paper is framed on
steady identifiability, with "classical regression is sufficient for steady data" stated plainly.

## Phase 1 rule
- Load ramp adopted if it passes on both failing seeds (2 and 4) on Kaggle; then run it on seeds 0–9 and
  report the pass rate. If not, the near-miss stays a stated limitation.

## Step 6 rule
- Primary comparison is data-space (predicted vs measured temperature differences); criterion unchanged
  (±10 %). The NIST table is used only down to 1.35 K; data below 1.35 K are reported separately.

## Amendment 2026-12-19: outcomes (added after all runs; the rules above are unchanged)
Transient sweep, 1 % noise, 8 sensors, seeds 0–2 (`results/transient/`, `compare_methods.py`):
- H1 holds: 4 baths, t_end = 30: n = 3.404 ± 0.013, f max error 8.9 ± 1.3 %.
- H2 holds: 1 bath, t_end = 30: n = 3.375 ± 0.021.
- H3 holds where tested: quasi-steady n falls 3.20 -> 2.51 -> 1.24 (1 bath) and 3.34 -> 2.84 -> 1.53
  (4 baths) as t_end goes 30 -> 10 -> 3; PINN n stays 3.34–3.40. No 4-bath PINN run at t_end = 3.
- H4 split (1 bath vs PDE-constrained fit): holds at t_end = 30 (f rms 4.3 vs 21.9 %, n error 1.4x,
  time 0.90x); fails at t_end = 10 (n error 2.3x, time 1.35x, though f rms 8.7 vs 12.9 %).
- Outcome rule: H1 and H2 true -> the transient result is the headline.
Phase 1 rule: the ramp passed both failing seeds (2: 1.5e-5, 4: 1.6e-6), so it was adopted and run on
seeds 0–9: 9/10 pass (seed 0: 1.11e-4, a narrow miss).

## Amendment 2 (2026-12-19): post hoc check of the H4 baseline
The PDE-constrained fit took the lowest lambda on its grid (1e-6) on all three t_end = 30 seeds, and seed 2
diverged (f rms 52 %). With lambda tuned on seeds 100-102 (lambda = 0.01, `pde_lambda_check.py`), its f rms on
seeds 0-2 is 4.6 % (PINN 4.3 %) and its n error 0.022 (PINN 0.028). The H4 outcome at t_end = 30 stands as run, but
it is not evidence of a PINN advantage. H1, H2 and the outcome rule are unaffected.
