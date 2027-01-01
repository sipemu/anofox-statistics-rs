# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `pearson` returns NaN for constant decimal inputs even when rounding the
  mean gives a small nonzero standard deviation (#14).
- `semi_partial_cor` rejects non-finite control variables with an error, as
  `partial_cor` does, instead of silently dropping the control (#67).
- `partial_cor` and `semi_partial_cor` return NaN for estimate, statistic and
  p-value when `x` or `y` is constant, as `ppcor` and `cor.test` do, instead of
  values such as r = 0, p = 1 or r = 1, p = 0 (#68).

## [0.10.1] - 2026-11-21

### Fixed

- **Exact one-sided `Greater` p-values lost small upper tails (#64).** The exact upper
  tail `P(S >= q)` was formed as `1 - (1 - tail)` and rounded away: exactly `0.0` from
  about n = 60 in `wilcoxon_signed_rank(.., Alternative::Greater, .., exact = true, ..)`
  while the two-sided p-value was correct. The shorter tail is now summed directly
  (as R's `psignrank` / `pwilcox`), which also fixes the exact `Greater` (and
  above-the-mean two-sided) Mann-Whitney p-values and the exact AUC null p-value.
  Validated against R 4.6.1 `wilcox.test(..., exact = TRUE)`.

## [0.10.0] - 2026-11-06

### Added

Model monitoring as NannyML, and a metric pack, upstream of
DataZooDE/anofox-statistics#365-#369.

- **Probability calibrators.** `classification::IsotonicCalibrator` (PAVA with tied
  scores merged, linear interpolation, clipped outside the fitted range: scikit-learn's
  `IsotonicRegression(out_of_bounds = "clip")`) and `classification::PlattCalibrator`
  (Platt's sigmoid on smoothed targets, Newton to convergence:
  `_sigmoid_calibration`). Both rebuildable from their fields / `from_parts`.
- **CBPE (#365).** `monitoring::cbpe`: `fit_reference(scores, labels, &CbpeOptions {
  calibration, threshold })` / `fit_reference_with_predictions` -> `CbpeModel`
  (calibrator, threshold, sampling-error components; public fields and `from_parts`),
  `CbpeModel::estimate(scores)` / `estimate_with_predictions` -> `CbpeEstimate` with
  the expected confusion matrix, accuracy, precision, recall, F1, specificity and ROC
  AUC, each a `MetricEstimate { value, sampling_error, lower_confidence,
  upper_confidence }` (NannyML's sampling errors and `± 3 SE` bands), and
  `realized_performance` / `CbpeModel::realized` with NannyML's NaN rules. Validated
  against NannyML 0.13.1 `CBPE` on its synthetic binary dataset and simulated scores.
  NannyML's randomised "needs calibration" check is not reproduced: the caller picks
  `CbpeCalibration::{Isotonic (default), Platt, None}`.
- **PCA reconstruction-error drift (#366).** `Pca::reconstruct`,
  `Pca::reconstruction_error`, `Pca::n_components_for_variance` (scikit-learn's
  variance-share rule), and `monitoring::reconstruction`: `fit_reconstruction(reference,
  &ReconstructionOptions { n_components, scale, impute_nan })` -> `ReconstructionModel`
  with `row_errors` and `chunk_error` (mean, sd, sampling error, confidence band) and
  `reconstruction_thresholds`. Population-sd standardisation, variance share 0.65 and
  mean imputation by default, as NannyML's `DataReconstructionDriftCalculator`
  (validated on its car-loan dataset) and `prcomp` (reconstruction).
- **Reference-band thresholds (#367).** `monitoring::threshold_band(values,
  &ThresholdMethod::{StandardDeviation, Constant, Relative}, &ValueLimits)` ->
  `ThresholdBand { lower, upper }` with `alert(value)`: NannyML's
  `StandardDeviationThreshold` / `ConstantThreshold` and `calculate_threshold_values`
  (limit clamping or `override_using_none`), plus relative limits around the reference
  mean.
- **Metric pack (#368).** `metrics::classification_metrics(y_true, y_pred,
  &ClassificationOptions { average, zero_division })` for any ordered label type:
  accuracy, precision, recall, F1, specificity, balanced accuracy, MCC, Cohen's kappa
  and the confusion matrix, with `Average::{Binary(pos), Macro, Micro, Weighted}`;
  `metrics::confusion_matrix`; `metrics::regression_metrics` (MAE, MSE, RMSE, MAPE,
  sMAPE, median AE, R², explained variance, max error). scikit-learn definitions,
  including `zero_division` and `force_finite`; validated against scikit-learn and R
  yardstick.
- **Ranking metrics (#369).** `metrics::ranking_metrics(query, relevance, score,
  &RankingOptions { k, min_relevance, include_no_feedback })`: NDCG@k (scikit-learn's
  `ndcg_score`, ties averaged; also `metrics::ndcg_at_k` for one query), MAP@k, MRR@k,
  precision@k, recall@k and hit rate@k (evidently's definitions). Validated against
  scikit-learn and evidently 0.7.23.

## [0.9.1] - 2026-11-06

### Fixed

- **32-bit overflow in pair-count order statistics.** The selection of order statistics
  over all pairs (the median-heuristic bandwidth of `mmd_test_1d` /
  `median_heuristic_bandwidth_1d`, `empirical_mmd_bandwidth`, the Hodges-Lehmann
  estimates and intervals of `tost_wilcoxon_paired` / `tost_wilcoxon_two_sample`)
  counted the `~N^2 / 2` pairs in `usize`, which overflows on 32-bit targets (wasm32,
  i686) beyond ~65 000 values (a panic in debug builds, wrong ranks in release). Pair
  counts and ranks are now `u64`. No change on 64-bit targets. Covered by
  `tests/large_sample_32bit.rs` (70 000 values, 4.9e9 pairs), which CI runs on
  i686-unknown-linux-gnu.

## [0.9.0] - 2026-11-06

### Added

- **Scaled PCA.** `multivariate::pca_with_options(data, &PcaOptions { scale: true })`
  standardises the columns by their standard deviations (divisor `n - 1`), as R's
  `prcomp(scale. = TRUE)`; the sds are stored in the new field `Pca::scale:
  Option<Vec<f64>>` and `Pca::transform` applies them (`predict.prcomp`). `pca(data)`
  is unchanged (`scale: None`). A constant column with `scale` is an error, as in R.
  Validated against `prcomp(scale. = TRUE)` / `predict` (tall and wide designs).
- **Public MMD median-heuristic bandwidths.** `modern::median_heuristic_bandwidth(x, y)`
  (median pairwise euclidean distance of the pooled rows, floored at 0.01; for 1-D rows
  the bandwidth of `mmd_test_1d`), `modern::median_heuristic_bandwidth_1d(x, y)` (the
  bandwidth `mmd_test_1d` uses) and `drift::embedding_mmd_bandwidth(reference, current)`
  (the kernel bandwidth of `embedding_mmd_drift`, evidently's convention). New
  `Kernel::GaussianMedianHeuristic` lets `mmd_test` pick the bandwidth from the data;
  the existing kernels and defaults (`Kernel::default()` is still
  `Gaussian { bandwidth: 1.0 }`) are unchanged. Validated against R.
- **evidently defaults as constants.** `drift::defaults` (`P_VALUE_THRESHOLD`,
  `DISTANCE_THRESHOLD`, `SMALL_REFERENCE_ROWS`, the default tests per column type and
  regime, `N_PERMUTATIONS`, `DATASET_DRIFT_SHARE`, `EMBEDDING_DISTANCE_THRESHOLD` = 0.2,
  `EMBEDDING_MMD_THRESHOLD` = 0.015, `EMBEDDING_DISTANCE_QUANTILE` = 0.95,
  `EMBEDDING_MMD_QUANTILE` = 0.05, `EMBEDDING_BOOTSTRAP_RESAMPLES` = 100, the ratio
  method's component test / thresholds, ...), and `EmbeddingThreshold::EVIDENTLY_DISTANCE`,
  `EVIDENTLY_MMD`, `evidently_distance_bootstrap(seed)`, `evidently_mmd_bootstrap(seed)`.
  The drift functions use these constants (no behaviour change).
- JS: `JsKernel.GaussianMedianHeuristic` for `mmdTest`, `medianHeuristicBandwidth1d`.

### Changed

- `Pca` has a new public field `scale` and `Kernel` a new variant (breaking for struct
  literals / exhaustive matches).

## [0.8.3] - 2026-11-06

### Fixed

- **Seeded resampling is now identical on 32- and 64-bit targets (wasm32).** `rand`'s
  `gen_range` over `usize` samples with the pointer width, so seeded bootstrap index
  draws differed between x86_64 and wasm32 (e.g. `model_confidence_set_with_method`
  MCS p-values). All index draws now sample a `u64` (stationary / circular / moving
  block / IID bootstrap, `bootstrap_mean_ci` / `bootstrap_ci`, MCS, SPA, embedding-drift
  bootstrap thresholds), and `distance_cor_test`'s permutation shuffle reduces its
  64-bit draw before converting to `usize`. **Seeded results on 64-bit targets are
  unchanged**; on 32-bit targets (wasm32, i686) they change and now equal the 64-bit
  ones. Permutation tests using `shuffle` were already portable. Pinned seeded outputs
  in `tests/rng_portability.rs`; CI now runs the test suite on i686-unknown-linux-gnu.
- **32-bit overflow in rank tests.** `mann_whitney_u`, `tost_wilcoxon_two_sample`,
  `auc_null_quantile` / `auc_null_p_value` and the distance-correlation permutation
  computed `n1 * n2`-type products in `usize`, which overflows on 32-bit targets for
  large samples (e.g. 100 000 per group); they are now computed in `f64`.

## [0.8.2] - 2026-11-05

### Fixed

- **SPA p-values when no model beats the benchmark.** `spa_test` / `mspe_adjusted_spa`
  computed `p = #{T* > T_SPA} / B`; with `T_SPA = 0` (all t-ratios <= 0) the bootstrap
  statistics, floored at 0 too, tie with it, so `p_value_lower` and
  `p_value_consistent` came out ~0, a spurious rejection. The p-values are now
  `#{T* >= T_SPA} / B` = `P(T* >= T_SPA)`: all three are 1 when `T_SPA = 0`, and
  unchanged (ties have probability zero) when `T_SPA > 0`. Python's `arch` does not
  floor the statistic and reports a p-value in (0, 1] in that case; neither rejects.
  Validated against the base-R Hansen (2005) implementation, incl. a case with two
  clearly worse models. No API change.

## [0.8.1] - 2026-11-05

### Fixed

- **`semi_partial_cor` with more than one control (behaviour change).** `y` was
  residualized on the controls one at a time, which equals the regression residual only
  for uncorrelated controls. It is now residualized on all controls jointly (least
  squares with intercept), as `ppcor::spcor.test`; results change whenever two or more
  correlated controls are given. `partial_cor` now uses the same joint residualization
  (its previous recursive formula was algebraically equivalent; the estimate is unchanged
  up to rounding, but no longer falls back to 0 for near-collinear controls). Validated
  against `ppcor::pcor.test` / `spcor.test` with 1, 2 and 3 correlated controls, Pearson
  and Spearman (ranks), estimate, statistic, p-value and df.
- **`auc_null_quantile` at `p = 1`.** For e.g. `(50, 40)` it returned 0.93 instead of 1:
  `p = 0` and `p = 1` are now exact boundaries (0 and 1), as R's `qwilcox`; this also
  applies to the internal Wilcoxon / Mann-Whitney quantile used by the Hodges-Lehmann
  intervals. Validated against `qwilcox` over a grid of `p` (incl. `1e-12`, `1 - 1e-12`)
  and sizes up to `(50, 40)`.
- **Huynh-Feldt epsilon of `repeated_measures_anova` (behaviour change).** It used
  `n - 1` instead of `n` in the numerator; it is now the Lecoutre-corrected
  Huynh-Feldt epsilon `(n p ε_GG - 2) / (p (n - 1 - p ε_GG))`, `p = k - 1`, reported by
  car / afex / ez, capped at 1 (no longer floored at the GG epsilon). The HF-corrected
  p-values change accordingly.
- **Mauchly's test p-value.** It now includes the second-order term of the chi-square
  approximation, as `stats::mauchly.test` (unchanged for `k = 3`, where the term
  vanishes). Validated against `afex::aov_ez` and `stats::mauchly.test` with `k = 3`
  and `k = 4` (W, p-value, GG / HF epsilons and corrected p-values).

## [0.8.0] - 2026-11-05

### Fixed

- **SPA / MSPE-adjusted SPA follow Hansen (2005).** `spa_test` and `mspe_adjusted_spa`
  now (a) draw one stationary-bootstrap index vector per replication and apply it to
  all models jointly (before, every model was resampled independently, destroying the
  cross-model dependence); (b) report `T_SPA = max(0, max_k sqrt(n) d̄_k / ω̂_k)` with
  Hansen's stationary-bootstrap variance `ω̂_k` (before, the statistic was `sqrt(n)`
  times too large and used the IID variance); (c) compute the p-values with Hansen's
  re-centrings, `p = #{T* > T_SPA} / B` (`>=` since 0.8.2). The previous `p_value_consistent` was in fact
  the upper p-value and `p_value_upper` the lower one; both fields now carry the
  standard definitions and the new `p_value_lower` is added (`p_l <= p_c <= p_u`).
  Validated against a base-R implementation of Hansen (2005) (exact with shared
  bootstrap indices, and within Monte-Carlo error). `n_bootstrap == 0`, fewer than two
  observations and a non-positive block length are now errors.
- **Model Confidence Set is reproducible and follows Hansen, Lunde & Nason (2011).**
  `model_confidence_set` no longer iterates model pairs in `HashMap` order (a fixed seed
  gave different results with three or more models). It now draws one bootstrap index
  vector per replication for all models, standardises with bootstrap variances, and
  computes the MCS p-values as the running maximum of the step p-values
  (`#{T* >= T} / B`), as R's `MCS::MCSprocedure`. Validated against `MCSprocedure`
  (T_max and T_R; exact with shared indices and within Monte-Carlo error).
- **ICC(2,1) / ICC(2,k) confidence intervals.** They used the ICC(3) interval; they now
  use the Shrout-Fleiss / McGraw-Wong absolute-agreement interval with Satterthwaite
  degrees of freedom, as `psych::ICC`. All six types validated against `psych::ICC` on
  the Shrout & Fleiss (1979) data and two more designs.

### Added

- `t_test_one_sample(x, alternative, mu, conf_level)`: one-sample t-test (R
  `t.test(x, mu = )`); pairs with the existing `cohens_d_one_sample`. `TTestConfInt` is
  now re-exported.
- `bootstrap_mean_ci_with_options` / `bootstrap_ci_with_options` with
  `BootstrapCIOptions { n_bootstrap, conf_level, method, seed }` and
  `BootstrapMethod::{Iid, Stationary { expected_block_length }, CircularBlock
  { block_length }, MovingBlock { block_length }}`: choose the resampling scheme and the
  (expected) block length (R `boot::tsboot(sim = "geom")` / `"fixed"`). `bootstrap_mean_ci`
  keeps its behaviour (`BootstrapMethod::from_block_length`).
- `MovingBlockBootstrap`, and `sample_indices` on all bootstrap engines (joint resampling
  of several series).
- `model_confidence_set_with_method(losses, alpha, statistic, n_bootstrap, method, seed)`;
  `BootstrapMethod::MovingBlock { block_length: k }` reproduces `MCSprocedure(k = k)`.
- `MCSResult::elimination_order` (full order, best model last) and
  `MCSResult::mcs_p_values` (per model); `MCSEliminationStep::mcs_p_value`.

### Changed (behaviour)

- **One-sided t-test confidence intervals.** For `Alternative::Less` / `Greater`,
  `t_test` (paired, Welch, Student) and `t_test_one_sample` now return R's one-sided
  interval, `(-inf, est + t_{1-a} se]` / `[est - t_{1-a} se, inf)`, instead of the
  two-sided one.
- SPA / MSPE-adjusted SPA statistics and p-values and MCS p-values change (see Fixed);
  MCS p-values no longer use the `(count + 1) / (B + 1)` correction.

## [0.7.0] - 2026-11-03

### Added

Everything needed to reproduce evidently's data-drift and embedding-drift reports
(statistics only; the TF-IDF / SGD domain classifiers stay out of scope, #55):

- **Two-proportion z test on labels (#47).** `drift::z_test` / `z_test_numeric`:
  evidently's `"z"` test (label vs. the smallest category, no continuity correction).
  Validated against `prop.test(correct = FALSE)`.
- **Goodness-of-fit drift tests (#48).** `drift::chisq_drift` / `g_drift` (+ `_numeric`):
  current counts against the reference proportions, evidently's `"chisquare"` and
  `"g_test"`. Validated against `chisq.test(o, p = )`.
- **Column drift dispatcher (#49).** `drift::DriftTest` (evidently's names, default
  thresholds and drift rules), `default_drift_test_numeric` / `_categorical`,
  `column_drift_numeric` / `_categorical` with `DriftOptions`, `dataset_drift`,
  `energy_distance_1d` (scipy's `energy_distance`) and `empirical_mmd_bandwidth`.
- **Embedding drift (#50, #51, #52).** `drift::embedding_distance_drift`
  (euclidean / cosine / cityblock / chebyshev between mean embeddings),
  `embedding_ratio_drift` (share of drifted components) and `embedding_mmd_drift`,
  with `EmbeddingThreshold::Fixed` or `::Bootstrap`.
- **PCA (#53).** `multivariate::pca` and `Pca::transform`, validated against `prcomp`.
- **AUC of a random classifier (#54).** `classification::auc_null_quantile` /
  `auc_null_p_value`, exact from the Mann-Whitney distribution (`qwilcox`, `pwilcox`).

## [0.6.0] - 2026-10-28

### Added

- **Jensen-Shannon divergence (#44).** `drift::jensen_shannon_divergence_from_proportions`
  returns the divergence (R `philentropy::JSD`, any log base), and `jensen_shannon` /
  `jensen_shannon_categorical` fill the new `DivergenceResult::divergence` (`None` for
  the other measures). `TestResult` reports it as the effect size `"divergence"`.

### Changed

- **Configurable zero fill for PSI and KL (#42, breaking).** `psi`, `psi_categorical`,
  `psi_from_proportions`, `kl_divergence`, `kl_divergence_categorical` and
  `kl_divergence_from_proportions` take a final `drift::ZeroFill` argument:
  `ZeroFill::Evidently` (the default, the previous behaviour) or
  `ZeroFill::Constant(eps)`, which replaces zero proportions by `eps` (KL still
  renormalizes). Validated against `philentropy` on manually filled proportions.
- **`wasserstein_test_1d(reference, current, p, n_permutations, seed)` takes the order
  `p` (#43, breaking: callers add `1.0` for the old behaviour).** `distance` is `W_p`,
  `distance_normed = W_p / max(population sd(reference), 0.001)`, and the permutation
  p-value is on `W_p`; `WassersteinResult` gains `p`. Validated against
  `transport::wasserstein1d(p = 2)` and an R permutation of it (`twosamples::wass_test`
  with `p != 1` permutes `int |F - G|^p dt`, which is not `W_p`).
- **`drift::hellinger(.., Binning::Auto)` follows the shared `Auto` rule (#45).**
  Data with at most 20 distinct reference values (e.g. integer category codes) now get
  one bin per value, as `psi`, `kl_divergence` and `jensen_shannon` do; above 20,
  `Auto` still uses evidently's numeric Hellinger bins (Sturges count from the
  distinct pooled values). The real-valued reference (0.262287362723) is unchanged;
  integer codes now give the categorical 0.325194993744.

## [0.5.0] - 2026-10-28

### Added

evidently's data-drift tests (#40), upstream of DataZooDE/anofox-statistics#255.
Validated against R (`R/generate_drift_refs.R`, `tests/tdd_drift.rs`).

- **New `drift` module with shared binning (#35).** `drift::binned_proportions(reference,
  current, Binning)` bins two samples on common bins: `Binning::Auto` is evidently's
  rule (equal-width Sturges bins over the pooled sample, as numpy
  `histogram_bin_edges(..., "sturges")`, when the reference has more than 20 distinct
  values; one bin per distinct value otherwise), plus `Sturges`, `Quantile(n)`
  (reference-quantile bins, R type 7, open outer edges) and `Categorical`.
  `category_proportions` does the same for labels of any `Ord` type; `zero_fill` is
  evidently's zero replacement.
- **`drift::psi` (#35)**, the Population Stability Index `sum (p - q) ln(p / q)` on
  zero-filled proportions (R `philentropy` Jeffreys divergence), with
  `psi_categorical` and `psi_from_proportions`. Returns the new `DivergenceResult`,
  which converts to `TestResult`.
- **`drift::kl_divergence` (#36)**, `KL(p || q)` of the current bin proportions from
  the reference ones, zero-filled and renormalized as `scipy.stats.entropy`, optional
  log base (R `philentropy::KL`), with `kl_divergence_categorical` and
  `kl_divergence_from_proportions`.
- **`drift::jensen_shannon` (#37)**, the Jensen-Shannon *distance* (square root of the
  divergence, as `scipy.spatial.distance.jensenshannon`; no zero fill), optional log
  base (R `sqrt(philentropy::JSD(...))`), with `jensen_shannon_categorical` and
  `jensen_shannon_from_proportions`.
- **`drift::hellinger` (#38)**, `sqrt(1 - sum sqrt(p q))` in `[0, 1]` (R
  `philentropy` Hellinger / 2), with `hellinger_categorical` and
  `hellinger_from_proportions`. `Binning::Auto` copies evidently's numeric rule:
  Sturges bins whose count comes from the number of distinct pooled values.
- **`ks_test_2sample(x, y, alternative, exact)` (#30)**, the two-sample
  Kolmogorov-Smirnov test as R `ks.test`: exact p-value from R's `psmirnov` recursion
  (also with ties, as R >= 4.2) when `n_x * n_y < 10000`, otherwise the limiting
  Kolmogorov distribution (R's `exact = FALSE` value, not scipy's finite-n
  approximation). Returns `KsTestResult`.
- **`ad_test_ksamp(groups, midrank)` (#31)**, the k-sample Anderson-Darling test
  (Scholz and Stephens, 1987) as `kSamples::ad.test(method = "asymptotic")`: version 2
  (midranks) or 1, standardized statistic `T.AD`, and kSamples' asymptotic p-value
  (critical-value table interpolated with smoothing splines, through a port of R's
  `smooth.spline`; not capped to `[0.001, 0.25]` like scipy). Returns
  `AndersonDarlingKResult`.
- **`cvm_test_2sample(x, y, CvmMethod)` (#32)**, the two-sample Cramér-von Mises test
  (Anderson's T with midranks): exact permutation p-value by dynamic programming over
  the lattice paths (Xiao, Gordon and Yakovlev, 2006) in integer arithmetic, which
  with ties is the exact distribution given the tie pattern (R full enumeration;
  scipy's `cramervonmises_2samp` uses the no-ties distribution there), or the limiting
  distribution as `goftest::pCvM`; `CvmMethod::Auto` is exact when
  `max(n_x, n_y) <= 20`. Returns `CvmTestResult`.
- **`epps_singleton_test(x, y, t)` (#33)**, the Epps-Singleton test based on the
  empirical characteristic function, as `scipy.stats.epps_singleton_2samp`
  (default `t = [0.4, 0.8]` scaled by the pooled semi-IQR, small-sample correction,
  chi-squared p-value with `df` = rank of the covariance matrix). The pseudo-inverse
  uses a Jacobi eigen-decomposition (new `utils::math::symmetric_eigen`, crate
  private) with numpy's cutoff. Returns `EppsSingletonResult`.
- **`wasserstein_distance_1d(x, y, p)` and `wasserstein_test_1d(reference, current,
  n_permutations, seed)` (#34)**: the 1-D Wasserstein-`p` distance over the empirical
  quantile functions (R `transport::wasserstein1d`), evidently's normed score
  `W1 / max(population sd(reference), 0.001)`, and an optional seeded permutation
  p-value (O(N) per permutation). Returns `WassersteinResult`.
- **`drift::tvd_test(reference, current, n_permutations, seed)` (#39)**, the total
  variation distance between category distributions with a seeded permutation
  p-value `(1 + #) / (1 + B)`, for labels of any `Ord` type; `tvd_test_numeric` for
  numeric codes. Returns `TvdResult`.
- Every new result type converts to `TestResult`.

## [0.4.11] - 2026-10-22

### Added

Upstream of DataZooDE/anofox-statistics#219. Validated against R
(`R/generate_p_adjust_n_refs.R`, `tests/posthoc_reference.rs`).

- **`p_adjust_n(p, method, n)`** is R's `p.adjust(p, method, n)`: the number of
  hypotheses `n` can exceed the number of (non-NaN) p-values, for when not every
  test is available. Hommel pads the missing p-values with 1, BY sums `1/k` to `n`,
  and with `n <= 1` the input is returned unchanged, all as in R. Returns
  `StatError::InvalidParameter` when `n` is smaller than the number of non-NaN
  p-values. `p_adjust` is `p_adjust_n` with that number and is unchanged.

## [0.4.10] - 2026-10-14

### Added

Upstream of DataZooDE/anofox-statistics#198. Validated against R
(`R/generate_posthoc_refs.R`, `tests/posthoc_reference.rs`).

- **`pairwise_t_test` confidence intervals.** `conf_low` / `conf_high` of each
  comparison are now the confidence interval for `group2 - group1` (previously
  `None`), from the comparison's own standard error and degrees of freedom (pooled
  SD with `N - k` df, or Welch), one-sided for a one-sided alternative. With
  `PAdjustMethod::None` the interval is per-comparison; with any other adjustment
  it is the Bonferroni simultaneous interval at `1 - (1 - conf_level) / m`, as
  `emmeans::confint(pairs(...), adjust = )` (which substitutes Bonferroni for the
  step-wise and FDR methods). `PairwiseResult::conf_level` is `Some(conf_level)`.
  Matches `emmeans` (pooled SD) and `t.test` (Welch) to 1e-9.
- **`pairwise_t_test_with_conf_level(values, groups, pooled_sd, p_adjust_method,
  alternative, conf_level)`** sets the level; `pairwise_t_test` uses 0.95.

## [0.4.9] - 2026-10-14

### Added

Upstream of DataZooDE/anofox-statistics#177 (part 2). Validated against R
(`R/generate_dwtest_refs.R`, `tests/dwtest_reference.rs`).

- **`timeseries::durbin_watson_test(residuals, x, alternative, exact) -> TestResult`**,
  as R `lmtest::dwtest`. `x` is the design matrix as columns, including the intercept
  column when the model has one. `exact = None` uses R's default `n < 100`: the exact
  p-value `P(sum (lambda_j - d) z_j^2 < 0)` over the eigenvalues of `M A` (Durbin and
  Watson, 1971), integrated numerically from Imhof's (1961) formula to ~1e-11;
  otherwise dwtest's normal approximation with the exact null mean and variance.
  `alternative` is `Greater` (positive autocorrelation, R's default), `Less` or
  `TwoSided`. The result has method `"Durbin-Watson test"`. `durbin_watson` is unchanged.
  Exact p-values agree with dwtest's 15-term Pan series to 6e-8 and with a
  high-precision reference to 3e-12. Where dwtest's series breaks down (it reports
  a value outside `[0, 1]` and falls back to the normal approximation), this
  function returns the exact p-value instead.

## [0.4.8] - 2026-10-12

### Added

Upstream of DataZooDE/anofox-statistics#153, #155 and #156. Validated against R
(`R/generate_curves_ts_surv_refs.R`, `tests/curves_ts_surv_reference.rs`).

- **`classification` module**:
  - `roc_curve(scores, labels, drop_intermediate) -> RocCurve {fpr, tpr, thresholds}`,
    as scikit-learn `roc_curve` (tied scores form one point, first threshold `+inf`).
    It matches `pROC::coords(roc, "all")`.
  - `pr_curve(scores, labels) -> PrCurve {precision, recall, thresholds}`, as sklearn
    `precision_recall_curve` (final point `(1, 0)` without a threshold).
  - `calibration_curve(probs, labels, n_bins)` and
    `calibration_curve_with_conf_level(...)` return `CalibrationCurve` with one
    `CalibrationBin {bin, mean_pred, frac_pos, n, conf_low, conf_high}` per non-empty
    bin. Binning is sklearn's `strategy = "uniform"`; the interval is Wilson's
    (R `prop.test(correct = FALSE)`).
  - `auc` (trapezoidal ROC AUC, ties count 1/2), `brier_score` and `log_loss`
    (probabilities clipped to `[eps, 1 - eps]`, as sklearn).
- **`timeseries` module**:
  - `acf(x, max_lag)` and `pacf(x, max_lag)` (Durbin-Levinson) return
    `AcfResult {lags, values, conf_bound, n}`, as R `acf` / `pacf`. `conf_bound` is
    `qnorm(0.975) / sqrt(n)`.
  - `ljung_box(x, lag, fitdf)` and `box_pierce(x, lag, fitdf)` return
    `PortmanteauResult`, as R `Box.test`.
  - `durbin_watson(residuals)`: the statistic of `lmtest::dwtest`. It has no p-value,
    because `dwtest`'s exact p-value needs the design matrix.
- **`survival` module**:
  - `kaplan_meier(time, event, conf_type, conf_level) -> KaplanMeierResult` with
    `time, n_risk, n_event, n_censor, survival, std_err` (Greenwood, S scale),
    `std_err_log` (survfit's `std.err`), `conf_low, conf_high`. `KmConfType` is `Log`
    (default, as R), `LogLog` or `Plain`, and parses R's names.
  - `log_rank(time, event, group) -> LogRankResult<G>` for k groups, as R `survdiff`:
    `chisq, df, p_value`, plus `n, observed, expected` per group.
- `TestResult` conversions for `PortmanteauResult` and `LogRankResult<G>`.

## [0.4.7] - 2026-10-09

### Added

All additions are backwards compatible: existing result types and functions are
unchanged (#23, upstream of DataZooDE/anofox-statistics#159).

- **`TestResult`**: one result shape for every hypothesis test, with the fields
  `method, alternative, statistic, df1, df2, p_value, estimate, conf_low, conf_high,
  conf_level, effect_size, effect_name, n`. All fields except `method` are `Option`,
  `None` where a field does not apply. Every existing result type converts with
  `From<&T>` / `From<T>`, and `TwoWayAnovaResult` / `RmAnovaResult` gain
  `to_test_results()`. Facts that a source result does not store, such as a t-test's
  alternative or `n`, are set with the `with_alternative`, `with_n`, `with_method`,
  `with_conf_level` and `with_effect_size` builders. `alternative_name()` returns R's
  spelling of the alternative.
- **`p_adjust(p, PAdjustMethod)`**: Holm, Hochberg, Hommel, Bonferroni, BH (`"fdr"`),
  BY and none. It matches R's `p.adjust` exactly, including NaN (NA) handling: NaN
  values are kept and not counted in `n`. `PAdjustMethod` parses R's names via
  `FromStr`.
- **`ptukey` / `qtukey`**: ports of R's studentized range distribution (`ptukey.c`,
  `qtukey.c`). They agree with R to < 1e-10 (`ptukey`) and < 1e-8 (`qtukey`).
- **Post-hoc tests** returning `PairwiseResult<G>` with one `PairwiseComparison`
  `{group1, group2, estimate, statistic, df, p_value, p_adj, conf_low, conf_high}` per
  pair of groups. Groups can be any `Ord + Clone` label. Pairs are ordered as
  `TukeyHSD` rows, and `estimate` is `group2 - group1`.
  - `pairwise_t_test(values, groups, pooled_sd, p_adjust_method, alternative)`,
    matching R's `pairwise.t.test` (pooled SD or Welch).
  - `tukey_hsd(values, groups, conf_level)`, matching R's `TukeyHSD(aov(...))`
    (Tukey-Kramer for unequal sizes).
  - `dunn_test(values, groups, p_adjust_method)`, matching
    `dunn.test(..., altp = TRUE)` / `FSA::dunnTest`. `statistic` is z for
    `group2 - group1`; `dunn.test` reports `group1 - group2`.

  Memory is O(n + k²) for n observations in k groups: k(k-1)/2 output rows and no
  O(n²) structure.
- Reference tests against R 4.6.1 and dunn.test 1.4.2, generated by
  `R/generate_posthoc_refs.R`.

## [0.4.6] - 2026-10-08

### Fixed

- **`mcnemar_exact` no longer returns NaN for more than ~1,074 discordant pairs** (#20):
  binomial probabilities were computed as `exp(log C(n, k)) * 0.5^n`, where `0.5^n`
  underflows to 0 and `exp(log C(n, k))` overflows to infinity once `n = b + c`
  exceeds ~1074 (0 * inf = NaN); the log-factorials also used Stirling's approximation
  above 20 without correction terms. The two-sided p-value is now
  `min(1, 2 * P(X <= min(b, c)))`, `X ~ Binomial(b + c, 0.5)`, via the regularized
  incomplete beta function (statrs `Binomial::cdf`), matching R's
  `binom.test(b, b + c, 0.5)$p.value` (= `exact2x2::mcnemar.exact`) to < 1e-9 relative
  error from `b + c = 1` up to `b + c = 10^6`.
- Audited the other exact tests for the same failure: `binom_test` (statrs
  Binomial), `fisher_exact` (log-space hypergeometric with `ln_factorial`) and the
  exact Mann-Whitney / signed-rank distributions (`f64` counts, gated to small
  samples) were already safe; regression tests against R at `n = 10^6` / ~200,000
  now guard them.

## [0.4.5] - 2026-10-08

### Fixed

- **Wilcoxon / Mann-Whitney confidence intervals no longer need O(n²) memory** (#19):
  `mann_whitney_u` and `wilcoxon_signed_rank` with `conf_level` materialised all
  `n1 * n2` pairwise differences (all `n(n+1)/2` Walsh averages) and sorted them —
  a 31 GB allocation (process abort / OOM kill) at 62,500 observations per group,
  even with `exact = false`. The estimate and interval now follow R's
  `wilcox.test(..., conf.int = TRUE)` algorithm: on the normal-approximation path the
  shift is root-found with a port of R's `zeroin` (`uniroot`, tolerance 1e-4) on the
  standardised rank statistic, each evaluation an O(n) merge of the presorted
  samples — **O(n log n) time, O(n) memory** (100,000 per group: ~60 ms, 13 MB peak
  RSS in release; 0.4.4 needed ~80 GB). The exact path (no ties, small samples) keeps
  the order statistics with R's quantile rule.
- **Intervals now match R** (126 reference cases, agreement < 1e-10): the asymptotic
  estimate/limits are R's root-finding values (0.4.4 used order statistics with a
  normal-approximation index, off by ~1e-4); one-sided alternatives give one-sided
  intervals (`(-Inf, u]`, `[l, Inf)`); the continuity correction is applied to the
  interval as in R; the signed-rank interval is computed on `x - y` (not shifted by
  `mu`, zeros kept) as R does. With an infinite observation the asymptotic
  estimate/interval is NaN (R's root finder cannot search an infinite bracket).
- **Exact null distributions no longer overflow**: the `u64` counts overflowed for
  `n1 + n2 > ~62` / `n ≥ 64`; the pmf is now computed in `f64` with additions only.
  `exact = true` is honoured for `n1 * n2 ≤ 10,000` (rank sum) and `n ≤ 300` non-zero
  differences (signed rank); larger samples use the normal approximation, so an
  explicit `exact = true` on database-sized input never runs the exact DP.
- **No O(n²) memory anywhere on a single sample** (crate-wide audit for #19); results
  are unchanged (exact integer counts / identical order statistics, otherwise within
  1e-10), and every touched function documents its time and memory complexity:
  - `kendall`: Knight's merge-sort algorithm, O(n log n) time (was O(n²)), exact
    tie counts for tau-b/tau-c and the variance (100k: 0.03 s).
  - `distance_cor` / `distance_cor_test`: Huo & Székely (2016) O(n log n) algorithm
    with O(n) memory; 0.4.4 built four n×n matrices (~80 GB each at n = 100,000).
  - `tost_wilcoxon_paired` / `tost_wilcoxon_two_sample`: Hodges-Lehmann order
    statistics are selected without materialising all Walsh averages / pairwise
    differences (new `utils::select`, O(n) memory); out-of-range CI indices for
    `alpha > 0.5` no longer panic.
  - `mmd_test_1d`: median-heuristic bandwidth by selection, O(n) memory (was n²/2
    stored distances).
  - `energy_distance_test_1d` (and d = 1 inputs): O(N log N + B·N) via sorted
    prefix sums instead of O(B·N²).
  - Inherently quadratic-time statistics (MMD, multivariate energy distance) stream
    their pairwise sums with O(N·d) memory; documented.

## [0.4.4] - 2026-10-08

### Fixed

- **No panics on non-finite input** (#17): `wilcoxon_signed_rank` panicked on data
  containing `±Inf` (`Inf - Inf = NaN` reached `partial_cmp(..).unwrap()` in the
  ranking sort), and about 20 other sort sites, plus several `statrs` calls, could
  panic in the same way on NaN. The crate was audited, and every public function
  now returns a result or an error for NaN/`±Inf` data and scalar parameters:
  - All sorts use `f64::total_cmp`. `statrs` survival functions and quantiles go
    through NaN-safe wrappers, so a NaN statistic gives a NaN p-value instead of a
    panic. This covers ANOVA (including sphericity corrections), TOST t/Yuen,
    partial/Pearson/Spearman correlation, ICC, Brunner-Munzel and Kruskal-Wallis.
  - **Rank-based tests match R:** `wilcoxon_signed_rank`, `mann_whitney_u`,
    `kruskal_wallis`, `brunner_munzel`, `rank` and the rank-biserial helpers rank
    `±Inf` as the largest/smallest value, as R's `wilcox.test`/`kruskal.test` do.
    Paired `Inf - Inf` differences are dropped, as R does. `NaN` input returns the
    `non-finite value` error. A Hodges-Lehmann estimate/CI made undefined by
    `Inf - Inf` is NaN.
  - Non-finite data now returns the `non-finite value` error instead of a
    meaningless finite p-value in `permutation_t_test`, the energy-distance and MMD
    tests, `clark_west`, `diebold_mariano`, `spa_test`, `mspe_adjusted_spa`,
    `model_confidence_set` and the Wilcoxon TOSTs. `yuen_test`, `tost_yuen`,
    `utils::math::median` and `trimmed_mean` reject NaN (`±Inf` can be trimmed).
  - NaN parameters are rejected: equivalence bounds, MMD kernel parameters, MCS
    `alpha`, Wilcoxon/Mann-Whitney `mu`, and `chisq_goodness_of_fit` expected
    proportions (which also must be non-negative). A bootstrap percentile interval
    is NaN when a replicate is NaN.
- Added a property-style regression test that feeds NaN/`±Inf` (fixed patterns,
  random fuzzing and constant data) to every public function and asserts that none
  of them panic.

## [0.4.3] - 2026-10-07

### Fixed

- **Shapiro-Wilk p-value for n <= 11** (#7): `shapiro_wilk` now ports R's `swilk.c`
  (Royston 1995, AS R94) line for line, including the small-sample (4 <= n <= 11)
  gamma transform and the exact n <= 5 coefficient path. W and p agree with
  `shapiro.test()` to ~1e-12 (previously p = 0.070 vs R's 0.161 for an n = 10 sample).
- **Kendall tau test with ties** (#8): the variance of S now uses the full tie-corrected
  formula (R `cor.test(method = "kendall", exact = FALSE)`); previously an ad-hoc
  scaling was used, giving wrong z / p-values whenever either variable had ties.
- **Mann-Whitney / Wilcoxon continuity correction at z = 0** (#13): like R
  (`CORRECTION = sign(z) * 0.5`) no correction is applied when the statistic equals
  its null expectation, so p = 1 instead of < 1. Mann-Whitney with every observation
  tied (Var(U) = 0) now returns p = 1 instead of p = 0.
- **Binomial test** (#9): the Clopper-Pearson interval now uses the exact beta quantile
  (the previous approximation was off by ~5e-3 and clamped to [0.001, 0.999]); the
  two-sided p-value uses R's relative tolerance instead of an absolute 1e-10, which
  floored p-values for large n. Intervals for one-sided alternatives are one-sided,
  as in R `binom.test`.
- **Proportion tests** (#10): `prop_test_two` interval uses `qnorm` instead of the rounded
  1.96 and includes R's continuity correction when `correction = true`;
  one-sided alternatives give one-sided intervals (R `prop.test`). Same for the
  Wilson interval of `prop_test_one`.
- **Fisher's exact test** (#11): Woolf interval uses `qnorm` instead of 1.96; the two-sided
  p-value uses R's relative tolerance; log-factorials are exact (statrs) instead of a
  Stirling approximation. Cohen's kappa CI uses `qnorm(0.975)`.
- **Exact two-sided Mann-Whitney p-value** (#12): `mann_whitney_u(.., exact = true)`
  returned p = 1 whenever U was above its mean n1*n2/2 (the "upper" tail mirrored back
  onto the lower one). It now follows R `wilcox.test`: the tail on the side of the
  observed U, doubled and capped at 1 (W = 58: p = 0.3153781203 instead of 1).
- **Pearson correlation on a constant variable** (#14): `pearson` panicked inside
  statrs (`XOutOfRange`); it now returns NaN estimate / statistic / p-value and no
  interval (R: `NA`, scipy: `nan`). `t_test`, `one_way_anova` (Fisher),
  `brown_forsythe` and `yuen_test` likewise return a NaN p-value instead of panicking
  when the statistic is 0/0 (constant samples).

### Added

- `binom_test_with_conf_level`, `prop_test_one_with_conf_level`,
  `prop_test_two_with_conf_level`, `fisher_exact_with_conf_level`: variants taking the
  confidence level of the reported interval (the existing functions use 0.95).
- `fisher_exact_conditional(table, alternative, conf_level)` (#11): R `fisher.test`
  semantics, i.e. the conditional maximum-likelihood odds ratio and the exact
  conditional confidence interval (one-sided for one-sided alternatives).
  `fisher_exact` keeps reporting the sample odds ratio with a Woolf interval
  (now documented as such).
- Effect sizes (#15): `cohens_d(x, y, kind, mu)` (Student: pooled SD; Welch:
  average-variance standardiser; Paired: d_z) and `cohens_d_one_sample(x, mu)`;
  `rank_biserial(x, y, mu)` / `rank_biserial_from_u(u1, n1, n2)` for Mann-Whitney
  (`r = 1 - 2 U1 / (n1 n2)`, positive when `y` tends to be larger) and
  `matched_pairs_rank_biserial(x, y, mu)` for the signed-rank test.
- `jarque_bera(data)`: Jarque-Bera normality test (R `tseries::jarque.bera.test`).
- `bootstrap_ci(data, statistic, n_bootstrap, conf_level, seed)` and
  `bootstrap_mean_ci(data, n_bootstrap, conf_level, block_length, seed)`: percentile
  bootstrap confidence intervals (IID, or stationary / circular block bootstrap for the
  mean).

These additions move method code out of the DuckDB extension
[anofox-statistics](https://github.com/DataZooDE/anofox-statistics), which now only
needs to delegate to the crate.

## [0.4.2] - 2026-06-01

### Fixed

- **Numerical stability for extreme p-values** (#6): Replaced `1.0 - cdf(x)` with the
  distribution's survival function (`sf`) throughout the library. The old form lost
  all precision once `cdf` saturated at 1.0 (around |z| > 8.3 for the normal
  distribution), causing p-values smaller than ~1.4e-14 to underflow to exactly 0.0.
  Affected tests include Mann-Whitney U, Wilcoxon signed-rank, t-tests (one/two
  sample, Welch, paired), Yuen's trimmed-mean test, ANOVA (one-way, two-way,
  repeated-measures, Mauchly, Greenhouse-Geisser, Huynh-Feldt), Levene, Brunner-
  Munzel, Kruskal-Wallis, chi-square (Pearson, G-test, McNemar's), Shapiro-Wilk,
  D'Agostino, Pearson/Spearman/Kendall/partial correlation, ICC, one-/two-proportion
  tests, Cohen's kappa, Diebold-Mariano, Clark-West, and all TOST variants.

## [0.4.0] - 2025-12-17

### Added

- **Equivalence Testing Module**: New `equivalence` module providing TOST (Two One-Sided Tests) procedures for establishing practical equivalence

- **TOST for T-Tests**:
  - `tost_t_test_one_sample()`: One-sample equivalence test
  - `tost_t_test_two_sample()`: Two-sample equivalence test (Welch/Student)
  - `tost_t_test_paired()`: Paired samples equivalence test

- **TOST for Correlations**:
  - `tost_correlation()`: Test if correlation is practically equivalent to zero (or other value)
  - Supports Pearson and Spearman methods via `CorrelationTostMethod` enum
  - Uses Fisher's z-transformation for inference

- **TOST for Proportions**:
  - `tost_prop_one()`: Single proportion equivalence test
  - `tost_prop_two()`: Two proportions equivalence test

- **Non-parametric TOST**:
  - `tost_wilcoxon_paired()`: Paired Wilcoxon signed-rank equivalence test
  - `tost_wilcoxon_two_sample()`: Two-sample Wilcoxon rank-sum equivalence test
  - Uses Hodges-Lehmann estimator for location

- **Robust and Resampling TOST**:
  - `tost_bootstrap()`: Bootstrap-based equivalence test with percentile CI
  - `tost_yuen()`: Robust trimmed means equivalence test

- **New Types**:
  - `TostResult`: Comprehensive result struct with estimates, CIs, bounds, and test statistics
  - `OneSidedTestResult`: Result for each one-sided test within TOST
  - `EquivalenceBounds`: Enum supporting Raw, Symmetric, and Cohen's d bounds
  - `CorrelationTostMethod`: Enum for Pearson/Spearman correlation methods

- **Documentation**:
  - Full API documentation for all 10 TOST functions
  - R validation reference (TOSTER package)
  - Usage examples in README and API reference

### R Equivalents

All TOST functions are designed to match the TOSTER package in R:
- `TOSTER::TOSTone()`, `TOSTtwo()`, `TOSTpaired()` for t-tests
- `TOSTER::TOSTr()` for correlations
- `TOSTER::TOSTtwo.prop()` for proportions
- `TOSTER::wilcox_TOST()` for Wilcoxon tests
- `TOSTER::boot_t_TOST()` for bootstrap

## [0.3.0] - 2025-12-12

### Added

- **Full R Output Parity**: All statistical test result structs now include all fields returned by R's `htest` objects (except `method` and `data.name`)
  - `DMResult`: Added `horizon`, `loss_function`, `varestimator`, `alternative` fields
  - `TTestResult`: Added `null_value` field
  - `MannWhitneyResult`: Added `null_value` field
  - `WilcoxonResult`: Added `null_value` field
  - `YuenResult`: Added `conf_int` field with `YuenConfInt` struct

- **Full R Input Parameter Parity**: All statistical tests now support the same parameters as their R equivalents
  - `mann_whitney_u()`: Added `alternative`, `continuity_correction`, `exact`, `conf_level`, `mu` parameters
  - `wilcoxon_signed_rank()`: Added `alternative`, `continuity_correction`, `exact`, `conf_level`, `mu` parameters
  - `diebold_mariano()`: Added `alternative`, `varestimator` parameters
  - `yuen_test()`: Added `alternative`, `conf_level` parameters
  - `t_test()`: Added `mu`, `conf_level` parameters
  - `brunner_munzel()`: Added `alternative`, `alpha` parameters

- **Exact P-Values**: Mann-Whitney U and Wilcoxon signed-rank tests now support exact p-value computation for small samples without ties

- **Confidence Intervals**: Added Hodges-Lehmann confidence intervals for Mann-Whitney U and Wilcoxon signed-rank tests

- **Numerically Stable Algorithms**: Added `stable_mean()` and `stable_variance()` using Welford's online algorithm

- **CI/CD**: Added automatic cargo publish to crates.io on GitHub release

- **Documentation**:
  - Comprehensive API reference in `doc/API_REFERENCE.md`
  - Scientific references for all statistical tests
  - Runnable examples for all test categories
  - R validation documentation in `R/VALIDATION.md`

### Changed

- Refactored complex modules to improve code maintainability
- Consolidated documentation structure

## [0.2.0] - 2025-12-09

### Added

- **Complete R Validation Coverage**: All 31 statistical tests now have comprehensive R validation
- **New Test Modules**:
  - `tdd_modern.rs` - Tests for Energy Distance and MMD
  - `tdd_resampling.rs` - Tests for Permutation T-Test and Bootstrap methods

### Validated Against R

The following tests now have R reference validation:

#### Distributional Tests
- D'Agostino's K-squared test (validated against `moments::agostino.test()`)

#### Nonparametric Tests
- Brunner-Munzel test (validated against `lawstat::brunner.munzel.test()`)

#### Forecast Evaluation
- Clark-West test for nested model comparison
- Superior Predictive Ability (SPA) test
- Model Confidence Set (MCS) with Range and Semi-Quadratic statistics

#### Modern Distribution Tests
- Energy Distance test (validated against `energy::eqdist.etest()`)
- Maximum Mean Discrepancy (MMD) test

#### Resampling Methods
- Permutation T-test (validated against `coin::independence_test()`)
- Stationary Bootstrap
- Circular Block Bootstrap

### Test Coverage

- Total tests: 194 (all passing)
- R validation coverage: 100% of statistical tests

## [0.1.0] - 2025-01-XX

### Added

- Initial release
- **Parametric Tests**: T-tests (Welch, Student, Paired), Yuen's test, Brown-Forsythe
- **Nonparametric Tests**: Mann-Whitney U, Wilcoxon signed-rank, Kruskal-Wallis
- **Distributional Tests**: Shapiro-Wilk normality test
- **Forecast Evaluation**: Diebold-Mariano test
- **Math Primitives**: Mean, variance, std_dev, median, trimmed_mean, skewness, kurtosis
- R validation framework with CSV-based reference data
