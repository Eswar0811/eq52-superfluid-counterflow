# Eq 52 — PINN for He II Counterflow: Results After the Fix Round

Every number below comes from committed files in `results/` and is reproduced by `src/compare_methods.py`
(steady, transient and Phase 1 tables) and `src/step6_analyse.py` (real data). Tuning rules, metrics and the
transient hypotheses H1–H4 were fixed in `PREREG.md` before the runs. Unless stated, results are the mean
over seeds 0–4, and "f error" is the max relative error of f(T) over 1.7–2.1 K.

## 1. Claims and evidence

| Claim | Evidence | Section |
|---|---|---|
| The mixed-formulation PINN solves forward He II counterflow accurately | Phases 0–2 pass; the one Phase 1 miss is fixed by a load ramp on 9 of 10 seeds | §2 |
| f and n are confounded at one steady load; 4 baths × 5 loads separate them | Single-load designs give n = 1.9–2.7 and f errors of 31–64%; the full design recovers n from 2.8 to 3.6 | §3 |
| Assuming n = 3 biases f by about 50% | 52% f error with n fixed at 3.0 (true 3.4) | §3 |
| Steady data: the PINN and a penalised classical fit perform about the same under noise; the classical fit wins on clean data | Clean: 0.4% vs 9.2%. Noisy, both tuned on held-out seeds: 6.07% vs 6.19% rms | §4 |
| One transient sweep per bath identifies f and n; quasi-steady analysis is biased | H1 and H2 hold; quasi-steady n falls to 1.2–2.8 on short sweeps | §5 |
| PINN vs PDE-constrained classical regression | **No PINN accuracy advantage shown.** At t_end = 30 s the original PDE fit was under-smoothed; with tuned smoothing the two tie (f rms 4.3% vs 4.6%). H4 fails at 10 s | §5 |
| n(T) is recoverable as a low-order function for rising and falling trends | Linear n(T): 0.010–0.012 rms error for both trends | §6 |
| Real data: Dimotakis (1972) compared with NIST in data space | Fitted laws reproduce the measured rise within 4.3%; NIST with n = 3 misses by up to 38% | §7 |
| To our knowledge, no prior PINN has recovered f(T) and n of the Gorter–Mellink law jointly from He II temperature profiles (classical joint fits to steady data exist: Sato 2004) | None found in OpenAlex, arXiv, SciSpace or web searches; the Scopus and Google Scholar checks are **still to do** | §9 |

**Claims dropped:** "the PINN is far more robust to noise than classical regression" on steady data (§4 shows it
is not), "the PINN is more accurate than a PDE-constrained fit" on 30 s sweeps (§5), and anything that implies general validation against real He II data (§7 covers one data set).

## 2. Forward solves (Phases 0–2)

Mixed formulation: networks for θ and flux q, residuals R₁ = θ_t + q_x − Q and R₂ = θ_x + F(θ)|q|^(n−1)q, so no
fractional power appears. Adam, then L-BFGS-B, in float64.

| Test | Criterion | Result |
|---|---|---|
| Phase 0: linear limit vs FEM | < 1% | 0.0084–0.019% |
| Phase 1: steady 1D vs analytic integral | rel. L2 < 1e-4 | 14 of 15 original runs pass; the hot case (1.70 → 2.12 K) needs a load ramp, see below |
| Phase 2: manufactured transient | < 1e-3 | θ 3.2–4.6e-6, q 1.0–3.0e-5 |

**Phase 1 hot case (1.70 K bath, `phase1_ramp.py`).** Without the ramp, seed 4 reaches 8.2e-4. Training longer
passes seed 2 (1.3e-6) but still fails seed 4 (7.7e-4). With the load ramp, 9 of 10 seeds pass:

| Seeds | rel. L2 | Result |
|---|---|---|
| 1–7 | 1.0e-6 to 1.5e-5 | pass |
| 8, 9 | 7.8e-5, 9.95e-5 | pass, narrowly |
| 0 | 1.11e-4 | narrow miss |

The ramp is the reported method for this case. Seed 0 is reported, not reseeded.

## 3. Identifiability of f and n (Phases 3–4)

The synthetic data use n = 3.4, so recovering n = 3.403 checks the code; it does not confirm the Gorter–Mellink
exponent. The informative result is the comparison across designs:

| Design (n trainable, starting at 3.0) | f error | recovered n |
|---|---|---|
| Full: 4 baths × 5 loads over a decade | 9.4% | 3.403 ± 0.001 |
| One load, 4 baths | 63.5 ± 8.0% | 1.92 ± 0.33 |
| One high-load profile | 31.2 ± 2.8% | 2.73 ± 0.22 |
| Full design, n **fixed at 3.0** | 52% | — |

**Exponent grid.** With the full design and true n = 2.8, 3.0, 3.2, 3.4 or 3.6, the PINN recovers n to within
0.02–0.03 at 1% noise and 0.08–0.12 at 3% noise (5 seeds each, at the tuned weights of §4). So the recovery is
not tied to n = 3.4.

The same outcomes hold with f(T) built from NIST TN 1334 instead of the analytic correlation (Phase 3: 9.4%;
Phase 4: n = 3.404 ± 0.001). With n fixed at its true value, one profile sweeping 1.7 → 2.15 K gives 20% error,
so the identifiability claim is for f and n **jointly**.

## 4. Steady data: PINN vs penalised classical regression

`baseline_reg.py` fits a penalised spline for f(T) and n to the PINN's own data sets. Both methods' weights were
tuned on seeds 100–102 and evaluated on seeds 0–4 (PREREG.md):

- PINN: physics weight w_res = 1000 (best of 30, 100, 300, 1000); curvature weight w_curv = 1e-4 (best of 1e-5,
  1e-4, 1e-3).
- Baseline: smoothing λ = 0.01 (best of 1e-4 to 1).

On the tuning cells, the mean rms f error is **6.19% for the PINN and 6.07% for the baseline**: a tie.

| Data set | PINN | Baseline, λ by CV | Baseline, λ = 0.01 | Baseline, oracle λ |
|---|---|---|---|---|
| Clean, full design | 9.2% | **0.4%** | — | — |
| 1% noise, 8 sensors | 11.7% | 20.6% | 13.3% | 11.9% |
| 1% noise, 16 sensors | 12.8% | 14.0% | 12.8% | 9.7% |
| 3% noise, 8 sensors | 22.8% | 36.8% | 20.0% | 20.0% |
| 5% noise, 8 sensors | 33.1% | 45.3% | 32.6% | — |

(f max error. Cross-validated λ is unstable on sparse, noisy cells; a fixed λ is not.)

On clean data the classical fit is far better. Under noise, the tuned classical fit and the PINN are within a
few points of each other. No noisy cell meets the 10% max-error target. Rerunning the noise grid at the tuned
PINN weights changed f rms by under 0.4 points at 1–3% noise; only the 5%-noise, 4-sensor cell got worse
(12.2% vs 11.2%).

**Hot-edge error floor (limitation).** The largest errors sit at the hot edge of the band, where the data are
thinnest. Changing w_curv or w_res, or adding hot-edge collocation points, did not remove it. This is reported
as a limitation of the data coverage.

## 5. Transient sweeps (H1–H4)

`transient_inverse.py` fits one heater sweep per bath with three methods:
- `pinn`: the PINN.
- `qs`: a quasi-steady classical regression that treats each instant as steady.
- `pde`: a PDE-constrained classical regression on the finite-volume solver.

The table uses 1% noise, 8 sensors and 3 seeds per row.

| Design | t_end | Method | f error | f error, covered band | n |
|---|---|---|---|---|---|
| 4 baths | 30 s | pinn | 8.9 ± 1.3% | 8.9% | 3.404 ± 0.013 |
| 4 baths | 30 s | qs | 12.7 ± 5.7% | 12.7% | 3.340 ± 0.008 |
| 4 baths | 10 s | pinn | 14.9 ± 3.7% | 14.9% | 3.394 ± 0.008 |
| 4 baths | 10 s | qs | 41.4 ± 2.4% | 41.4% | 2.841 ± 0.012 |
| 4 baths | 3 s | qs | 80.2 ± 2.3% | 78.3% | 1.528 ± 0.011 |
| 1 bath | 30 s | pinn | 17.9 ± 3.9% | 17.9% | 3.375 ± 0.021 |
| 1 bath | 30 s | qs | 20.0 ± 5.0% | 20.0% | 3.197 ± 0.017 |
| 1 bath | 30 s | pde | 92.2 ± 106.2% | 92.2% | 3.385 ± 0.017 |
| 1 bath | 10 s | pinn | 42.0 ± 7.9% | 14.4% | 3.361 ± 0.028 |
| 1 bath | 10 s | qs | 46.8 ± 2.6% | 37.1% | 2.512 ± 0.011 |
| 1 bath | 10 s | pde | 68.3 ± 44.4% | 19.1% | 3.385 ± 0.013 |
| 1 bath | 3 s | pinn | 74.8 ± 5.6% | 8.1% | 3.336 ± 0.064 |
| 1 bath | 3 s | qs | 76.2 ± 5.5% | 68.4% | 1.235 ± 0.012 |

"Covered band" restricts the error to the temperatures the sweep actually reaches.

**Verdicts** (also added to PREREG.md as a dated amendment):
- **H1 holds.** With 4 baths at t_end = 30 s, n = 3.404 ± 0.013 (limit ±0.05) and f error 8.9% (limit 15%).
- **H2 holds.** With 1 bath at t_end = 30 s, n = 3.375 ± 0.021 (limit ±0.10). The steady single profile gives
  2.73 ± 0.22.
- **H3 holds where tested.** As t_end falls from 30 to 10 to 3 s, the quasi-steady n drops from 3.20 to 2.51 to
  1.24 (1 bath), while the PINN's stays at 3.34–3.38. No 4-bath PINN run was made at 3 s.
- **H4 is split** (1 bath, PINN vs PDE-constrained fit, mean of 3 seeds):

| t_end | f rms, PINN / PDE | n error, PINN / PDE | time, PINN / PDE |
|---|---|---|---|
| 30 s | 4.3% / 21.9% | 0.028 / 0.020 (1.4×) | 3457 / 3823 s (0.90×) |
| 10 s | 8.7% / 12.9% | 0.039 / 0.017 (2.3×) | 3479 / 2572 s (1.35×) |

As run, the H4 criterion is met at 30 s. At 10 s the PINN is still better on f, but its n error is 2.3× the PDE
fit's and it is 1.35× slower, so H4 fails there.

**The 30 s win does not survive a fairly tuned baseline (post hoc check, `pde_lambda_check.py`).** The PDE fit
chose its smoothing λ by sensor cross-validation and took the lowest value on its grid (1e-6) for all three seeds.
One seed then blew up (f rms 52%, against 9% and 4% for the others), which produced most of the 21.9% mean. Tuning
λ on seeds 100–102, as was done for the steady baseline, selects λ = 0.01. On seeds 0–2:

| 1 bath, t_end = 30 s | f rms | f max | n error |
|---|---|---|---|
| PINN | 4.3% | 17.9% | 0.028 |
| PDE fit, λ by CV (as run) | 21.9% | 92.2% | 0.020 |
| PDE fit, λ = 0.01 (tuned on seeds 100–102) | 4.6% | 13.6% | 0.022 |

The two methods are therefore comparable in accuracy, and no PINN advantage over PDE-constrained regression is
claimed. One PDE fit at fixed λ took about 3 minutes on a desktop CPU, against about 58 minutes for the PINN on
Kaggle. The machines differ and the tuning runs are excluded, so this is not a controlled timing, but it gives no
support to a PINN compute advantage. The 10 s case was not rerun with tuned λ; its CV choices (1e-4, 1e-4, 1e-2)
suggest that the PDE fit's 12.9% there may also be pessimistic.

Since H1 and H2 hold, the pre-registered rule makes the **transient result the headline** of the paper. That result
is about the experiment (one sweep per bath identifies f and n), not about the PINN outperforming other solvers.

## 6. n(T) as a function of temperature

`step5b_decreasing.py` injects two decreasing truths without editing `inverse.py`:
- `dec_sato`: 3.40 → 3.30 over 1.7–2.1 K, the trend Sato et al. (2006) measured.
- `dec_mirror`: 3.55 → 3.25, the original rising test mirrored.

The injection was checked before the runs (3.40 → 3.30).

| Model | Truth | n rms error | f max error |
|---|---|---|---|
| Linear n(T) | rising (3.25 → 3.55) | 0.0119 | 10.6% |
| Linear n(T) | dec_sato | 0.0098 | 10.3% |
| Linear n(T) | dec_mirror | 0.0112 | — |
| 4-knot spline | rising | 0.119 | 30.4% |
| 4-knot spline | dec_sato | 0.121 | 30.8% |

A linear n(T) is recoverable for both trends. The spline fails the same way for both, and its pointwise n and
f errors are strongly correlated (0.93–0.95, vs 0.58–0.62 for the linear model): f and n errors move together.

## 7. Real data: Dimotakis (1972)

Three measured steady profiles from Dimotakis' thesis, at bath temperatures of about 1.30, 1.41 and 1.61 K
(profiles 4_1, 4_2 and 4_3). The NIST TN 1334 table is used only from 1.35 K, its stated range, with no clamping.
Profile 4_1 lies below that range, so results are reported per profile.

**Data space.** Each law is judged by how well it reproduces the **measured temperature rise**, with the bath
temperature fitted per profile.

| Model | 4_1 | 4_2 | 4_3 |
|---|---|---|---|
| NIST, n = 3, rms / max misfit | 21% / 38% | 7% / 14% | 1% / 2% |
| Fitted laws (classical and PINN), max misfit | ≤ 4.3% | ≤ 3.0% | ≤ 1.7% |

The PINN reproduces every profile within 10% in all 30 real-data runs.

**Comparison with NIST.** At the data's geometric-mean heat flux, the fitted law is 0.79–0.81 of NIST's. The
range across fluxes is 0.55–1.12 for n = 3.4, so the gap depends on where it is measured.

**Exit-region cut.** Dropping the data near the channel exit leaves the fixed-n fits unchanged, but free n
drifts to 3.97 ± 0.01 (classical fit: 3.96). **n is not identifiable from these profiles without the exit
region.** On the full data, free n comes out at 2.98 ± 0.01.

This is one data set, at temperatures partly outside NIST's range, so it is a consistency check, not general
validation.

## 8. Process notes, disclosed

- The first Phase 5 sweep weighted data by signal size instead of the noise σ. It gave 57–71% errors that grew
  with more sensors. It is archived in `results/p5_v1_rise_weighting/`; all reported runs use σ-weighting.
- The heater-end limit was raised from 2.12 to 2.15 K (T_λ = 2.1768 K), because the 2.08–2.10 K sub-band was not
  constrained otherwise. This is an experimental-design requirement and is stated as such.
- `step5b_decreasing.py` first crashed while saving results (a JSON serialisation bug in the wrapper, not a
  numerical one). It was fixed before the n(T) runs, and all 15 runs completed.

## 9. Literature review and gap

### Sources searched

| Source | Status |
|---|---|
| OpenAlex | Done (28 Nov and 19 Dec 2026), title/abstract and indexed full text |
| arXiv | Done (28 Nov 2026), title/abstract |
| SciSpace and general web search | Done (19 Dec 2026) |
| Semantic Scholar | Rate-limited; not used |
| Scopus | **Not done**: subscription only |
| Google Scholar | **Not done**: refused the automated query; the five queries need to be run by hand |

Works were screened from abstracts and index records. The exception is Garceau et al. (2021), where the passages
on the exponent were read in the text.

### Closest work

| Work | Why it matches | What it leaves open |
|---|---|---|
| Sato 2004, [10.1063/1.1774782](https://doi.org/10.1063/1.1774782) | **Closest classical joint fit**: least-squares f(T), with the exponent chosen to minimise the deviation (about 3.4) | Steady state only; no transient data |
| Sato et al. 2006, [10.1063/1.2202439](https://doi.org/10.1063/1.2202439) | Measures the exponent: 3.4 well below T_λ, falling to 3.3 near it | Steady state, direct fit |
| Sato et al. 2005, [10.1016/b978-008044559-5/50204-0](https://doi.org/10.1016/b978-008044559-5/50204-0) | Obtains the conductivity function using m = 3.4 | Steady state; exponent already set |
| Garceau, Bao & Guo 2021, [10.1016/j.ijheatmasstransfer.2021.121885](https://doi.org/10.1016/j.ijheatmasstransfer.2021.121885) | **Closest in He II**: tunes the exponent to transient data (3.05–3.26, depending on tank pressure) | f(T) taken from tables; one scalar |
| Zhang et al. 2006, [10.1109/tasc.2005.869682](https://doi.org/10.1109/tasc.2005.869682) | Compares Gorter–Mellink with two-fluid + Vinen models for transients | Forward modelling only |
| Stoklasa et al. 2024, [10.1088/1757-899x/1301/1/012157](https://doi.org/10.1088/1757-899x/1301/1/012157) | Physics-bounded graph network for the LHC He II heat exchanger | System model, not the transport law |
| Wang & Ren 2022, [10.1016/j.ijheatmasstransfer.2021.122444](https://doi.org/10.1016/j.ijheatmasstransfer.2021.122444) | Recovers a temperature-dependent conductivity | Ordinary heat conduction, no exponent |
| Wang, Lai, Prior & Cowen-Breen 2025, [10.1126/science.adp3300](https://doi.org/10.1126/science.adp3300) | **Closest in method**: physics-informed learning of the ice flow law, including a stress exponent | Ice, not He II |
| N'guessan & Kim 2026, [arXiv:2601.22751](https://arxiv.org/abs/2601.22751) | Trainable power-law exponents with an identifiability proof | Generic problems, no unknown f(T) |
| Jekic et al. 2025, [arXiv:2509.20191](https://arxiv.org/abs/2509.20191) | A finite-element fit beats PINNs on noisy inverse problems; in line with the absence of a PINN advantage in §4 and §5 | Not He II |
| Zhang, Alla & Karniadakis 2026, [10.1016/j.cma.2026.119472](https://doi.org/10.1016/j.cma.2026.119472) | Compares adjoint inversion and PINNs under matched settings | Not He II |

### Gap

Joint estimation of f(T) and the exponent is not new in itself: Sato (2004) did it classically from **steady**
gradient-versus-flux data. Work on **transient** He II data was found to tune the exponent with f(T) taken from
tables (Garceau et al. 2021) or to run forward models. Physics-informed recovery of power-law constitutive
equations exists in other fields, such as ice flow.

No work was found that recovers f(T) **and** n together from **transient** He II temperature profiles, by any
method, or that shows one heater sweep per bath is enough to separate them (§5). No work was found that uses a PINN
for the joint problem, steady or transient. The contribution is mainly one of experiment design: it holds for the
PINN and, in the 1-bath design where it was tested, for the classical PDE-constrained fit.

Not claimed: the first fit of the Gorter–Mellink exponent, the first joint fit of f(T) and the exponent,
the first finding that n differs from 3, the first PINN to learn a power-law exponent, or a general PINN advantage over classical methods.

**Model limit:** Ghini et al. 2022 ([arXiv:2203.04701](https://arxiv.org/abs/2203.04701)) report that a model built
on the steady Gorter–Mellink and Kapitza expressions does not explain their fast-pulse (sub-millisecond) response.
The transient results in §5 should not be extended to that regime.

The novelty claim stays conditional until the Scopus and Google Scholar checks are recorded.

## 10. Bottom line

The PINN solves forward He II counterflow accurately, with the Phase 1 hot case fixed by a load ramp on 9 of
10 seeds. On steady data it identifies f and n jointly from multi-load designs, but a tuned classical fit is
just as good under noise and much better on clean data. The distinct result is **transient**: one sweep per bath
identifies both f and n (H1, H2), where quasi-steady analysis is biased (H3). This is a property of the experiment,
not of the PINN: a PDE-constrained classical fit with tuned smoothing is equally accurate at t_end = 30 s, and H4
fails at 10 s. On Dimotakis' measured profiles, fitted laws reproduce the data where NIST with n = 3 does not, but n cannot be identified without the exit region.

**Limitations:** the hot-edge error floor; no noisy steady cell meets the 10% target; no PINN advantage over a tuned
classical fit was shown; the transient study is synthetic with 3 seeds per case; the real-data check uses one data set; the Scopus and Google Scholar searches are still open.
