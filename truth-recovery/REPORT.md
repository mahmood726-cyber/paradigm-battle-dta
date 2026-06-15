# Truth-Recovery Report -- paradigm-battle-dta

**Engine class:** DISTINCT DTA engine (NOT a dup of the swept bivariate-pool siblings).
`modern_bivariate_mle` (simulation.py:31) is a genuine 5-parameter bivariate-normal
random-effects **MLE** (scipy.optimize.minimize over mu_s, mu_sp, log_s1, log_s2,
rho_logit; scipy.stats.multivariate_normal logpdf likelihood). This is a different
estimator from the closed-form DerSimonian-Laird `improvedBivariatePool` of
`dta-meta-analysis-pro` / `dta-pro-v3.7`; not byte-identical. A second method,
`ems_invention`, is a sqrt(N)-weighted barycenter on the probability scale.
Proceeded with the sweep. (MLE measured against the REAL Python engine in
`harness.py`; the scipy MLE cannot be faithfully ported to JS, so `engine.mjs`
ports only the pure `ems_invention` competitor.)

## VERDICT: BUG (fabricated certification) + HONEST-NEGATIVE (misleading narrative)

The repo ships a certification that is **hardcoded and data-independent**:
`build_certification` (simulation.py:60) returns
`{"verdict": "INVENTION_SUPERIOR_IN_FRACTURES",
"notes": "Modern MLE breaks when Gaussian assumptions are violated by bimodal
clustering."}` for ANY inputs. Two confirmed truth problems:

### 1. The verdict is fabricated, and the shipped seed contradicts it
`build_certification(0.1, 0.9, 0.5)` and `build_certification(0.99, 0.01, 0.5)`
return the identical verdict string. Worse, the seed `main()` actually ships
(seed=42) produces MODERN winning on sensitivity:
```
seed 42: TRUE Se=0.749  MODERN Se=0.745 (bias 0.004)  INVENTION Se=0.702 (bias 0.047)
```
i.e. on its own default run the project's "INVENTION_SUPERIOR" certificate is FALSE.

### 2. "Modern MLE breaks" overstates a stochastic edge AND mis-scores the MLE
Monte Carlo, 200 contiguous seeds (10000..10199), k=50, repo's own bimodal DGP,
repo's own stated estimand `true = mean(expit(cluster1), expit(cluster2))`:

| method | MAE Se | MAE Sp | RMSE Se | RMSE Sp |
|--------|--------|--------|---------|---------|
| MODERN (bivariate MLE) | 0.0349 | 0.0653 | 0.0405 | 0.0684 |
| INVENTION (EMS barycenter) | 0.0178 | 0.0177 | 0.0216 | 0.0218 |

INVENTION does have lower average error -- the *directional* claim is supported on
average -- but it beats MODERN on sensitivity in only **73.5% of seeds**, not all.
The deterministic verdict turns a ~3:1 stochastic edge into a universal law.

Crucially, most of MODERN's scored error is **estimand mismatch, not estimator
failure**. The stated target is the mean of cluster *probabilities*; the MLE pools
on the *logit* scale and targets `expit(mean logit)`:
```
Sp: stated estimand mean-of-probs = 0.788   vs   MLE estimand expit(mean-logit) = 0.852
```
The 0.064 gap accounts for essentially all of the MLE's 0.065 Sp MAE. The MLE is
near-unbiased *for its own well-defined estimand*; it is being graded against a
different quantity. So "the MLE breaks under bimodality" is misleading -- it answers
a logit-mean question while being scored on a probability-mean target. EMS wins
because it happens to pool on the same (probability) scale as the scoring rule, not
because the MLE is numerically broken.

## Recommendation
- **BUG fix (P0):** make `build_certification` compute the verdict from the actual
  measured biases (compare `abs(modern-true)` vs `abs(invention-true)` per run and
  emit INVENTION_SUPERIOR / MODERN_SUPERIOR / TIE), and stop shipping a constant
  string. The current cert claims a result the default seed disproves.
- **Narrative fix:** reframe the "battle" honestly -- EMS's advantage is an
  estimand-alignment artifact (probability-scale pooling vs the probability-scale
  target), and it holds in ~73% of replications, not universally. Report MODERN's
  bias against `expit(mean logit)` to show it is near-unbiased for its own estimand.
- Pin and disclose the stated estimand explicitly; the whole comparison hinges on
  the mean-of-probs vs expit-mean-logit choice.

## Artifacts
- `engine.mjs` -- verbatim port of the pure `ems_invention` + logit helpers (note: the scipy MLE stays in Python).
- `dgp-dta.mjs` -- standalone seeded bivariate DTA DGP (reference / sibling-shared).
- `harness.py` -- Monte Carlo over the repo's OWN engine; bias/RMSE + win-fraction.
- `test_truth_recovery.py` -- 5 assertions, all pass (`python -m unittest`).

## FIX APPLIED (truth-recovery-fix branch)

Both confirmed problems are now fixed in `simulation.py`:

1. **De-fabricated verdict (P0).** `build_certification` no longer returns a constant
   string. It computes `robustness_premium = |modern_bias| - |invention_bias|` and
   emits `MODERN_SUPERIOR` / `INVENTION_SUPERIOR` / `TIE` (0.005-wide dead-band) from
   the sign. On the default shipped seed (42) the certificate now reads
   `MODERN_SUPERIOR` (premium -0.0067), matching the measured result instead of
   contradicting it.

2. **Estimand mismatch fixed.** `build_certification` now grades each estimator
   against its OWN estimand on the sensitivity axis: the bivariate MLE against
   `expit(mean logit)` (Se=0.786), the EMS barycenter against `mean(probabilities)`
   (Se=0.749). `main()` passes both targets explicitly.

**After-fix measurement (harness.py, 200 seeds, own-estimand grading):** the
per-seed verdict distribution is `{MODERN_SUPERIOR: 42, INVENTION_SUPERIOR: 42,
TIE: 116}` -- i.e. once the estimand-alignment artifact is removed, the universal
"INVENTION SUPERIOR" claim collapses to a near-tie (both estimators near-unbiased
for their own estimand). The verdict is now demonstrably data-driven, not constant.
Engine MAE/RMSE and the 73.5% prob-mean win-fraction are unchanged (the estimators
were never altered -- only the certification logic and the grading estimand).

Tests: `tests/` 2 passed, `truth-recovery/` 5 passed.
