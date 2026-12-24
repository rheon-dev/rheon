# The finding, from the review of 2026-12-23
#### CLS-02: `ew_class` serves from row `k + 1` of the whole stream, before any class has a usable covariance, and gives a declared class probability exactly 0 until its first row

- **Kind:** theory, accumulated decision
- **Severity:** High. At the default gate the first tens to hundreds of rows carry probabilities far worse than the running class shares (mean log loss 4 to 66 against 1.06 in the first 50 rows; 3.8 against 1.03 in rows 50 to 200 with 12 features), with a quarter of the early rows giving the realised class under one in a million, and the first row of every late class is scored at probability 0.
- **Where:** `crates/rheon-core/src/ewclass.rs:145-146` (`min_weight`, one floor on all labelled rows; the default floor observed in the runs is `k + 1` rows); `python/rheon/_spec_class.py:181-182` ("0.0 for any class not yet seen"), `:189-191`; every `covariance_type`, worst for `"full"`.
- **What happens:** the default floor is the regression family's: the number of coefficients a linear fit of `k` features needs. A quadratic discriminant has `C (k + k(k+1)/2)` moments to place and needs more than `k` rows **in each class** before that class's covariance has full rank; until then the class's Gaussian is the fading ridge on a rank-deficient matrix, its log-determinant is very negative, and the plug-in density is confident to tens of nats. The floor counts all labelled rows together, so it passes at row `k + 1` when a class may hold two rows. Nothing replaces the plug-in density by a predictive one (a Student-t with the class's own degrees of freedom) that would widen with few rows. Separately, a class that is declared but has not yet been seen is given probability exactly 0 rather than a prior share, so the row on which it first appears has infinite log loss.
- **Evidence:** `e3.py` (newest build; `e2.py` gives the same picture with a covariance per class). Gaussian classes with one covariance, shares 0.5, 0.3, 0.2, class means 0.8 apart in each coordinate, 20 streams of 3,000 rows, `half_life=inf`, `precision_prior=0.1` (the value of the builder's own example; the keyword is required), all else default. Mean log loss over rows where the realised class had a positive probability:

  | features | rows | `"full"` | `"tied"` | `"diag"` | running class shares | truth | rows with `p(realised) < 1e-6`, `"full"` |
  |---|---|---|---|---|---|---|---|
  | 3 | 0-50 | 4.48 | 1.31 | 3.31 | 1.06 | 0.55 | 68 of 920 |
  | 3 | 50-200 | 0.68 | 0.59 | 0.76 | 1.03 | 0.56 | 4 of 3,000 |
  | 6 | 0-50 | 18.5 | 1.32 | 5.66 | 1.06 | 0.24 | 155 of 860 |
  | 6 | 50-200 | 0.45 | 0.26 | 0.61 | 1.04 | 0.23 | 10 of 3,000 |
  | 12 | 0-50 | 66.3 | 1.02 | 6.11 | 1.06 | 0.04 | 200 of 740 |
  | 12 | 50-200 | 3.80 | 0.06 | 0.63 | 1.03 | 0.04 | 84 of 3,000 |
  | 12 | 200-1000 | 0.059 | 0.045 | 0.47 | 1.03 | 0.042 | 0 of 16,000 |

  The first served row comes after `k + 1` labelled rows in every case (0-based rows 4, 7 and 13). In addition 5 to 20 of the rows served in the first 50 (and 3 in rows 50 to 200 at 12 features) gave the realised class probability exactly 0: the first row of a class not seen before. "Running class shares" is the out-of-sample Laplace estimate `(count + 1) / (rows + 3)`, which needs no features. The quadratic and diagonal shapes are worse than it throughout the first 50 rows, and the quadratic shape with 12 features through row 200. Relative to the yardstick this is a categorical failure (a served probability of under 1e-6 for the class that occurs) at the default gate.
- **How it got here:** the model was written on 2026-09-05 with the shared `min_weight` gate; the default floor of `k + 1` is the one the regressions use and was never restated for a model that fits a covariance per class. The repository's later rule that a row count is not an answer to early-data problems left the floor as it was, and no standard-error or rank test took its place here, while the two classifiers added on 2026-12-20 received a strict gate ([CLS-01](#cls-01)). The same area therefore holds the loosest and the strictest serving rules in the library.
- **Since:** the 2.2.0 build at least (`e2.py` gives identical output under it and the newest build); older builds not run.
- **A better answer:** score each class by its posterior predictive density (multivariate Student-t with the class's Kish size as degrees of freedom), which is the plug-in Gaussian's small-sample form and widens by itself; serve a class's Gaussian term only once its own Kish size exceeds its rank requirement (`k + 1` for `"full"`, 2 for `"diag"`, the pooled size for `"tied"`), falling back to the pooled or diagonal shape before; and give an unseen declared class a prior share (the `R/C` of a row that `multinomial` uses) with a wide density instead of 0.
- **Checked:** run (newest build and 2.2.0 build)
- **The lead's note:** The second run: [confirmed, smaller](VERIFICATION.md#v-cls-02). The second run's figures are smaller than the entry's (25.6 against 66.3 for 12 features in rows 0 to 50, 1.60 against 3.80 in rows 50 to 200), with the same ranking of the shapes. The finding is mainly about the `"full"` and `"diag"` shapes, and about many short groups; on one long stream it would be Medium. In the released 2.2.0.


# Its second, independent run
#### CLS-02: confirmed, smaller

- **Claim tested:** `ew_class` serves from row `k + 1` of the stream with class densities that
  are confidently wrong, and gives a declared class that has not yet arrived probability 0.
- **My run:** `cls02.py early`. Three Gaussian classes (shares 0.45, 0.35, 0.20) with one
  correlated covariance of mean variance 1 and means 0.7 apart in each coordinate, 16 streams
  of 2,000 rows (seeds 700 to 715), `half_life=inf`, `precision_prior=0.1`, all else default.
  Mean log loss over served rows where the realised class had a positive probability; the
  count of served rows with `p(realised) < 1e-6`; "shares" is the out-of-sample Laplace
  estimate from class counts alone. Identical under the newest build, the 2.2.0 build and the
  build of 2026-12-13.

  | features | rows | `"full"` | `"tied"` | `"diag"` | shares | truth | `p(realised) < 1e-6`, full / tied / diag |
  |---|---|---|---|---|---|---|---|
  | 3 | 0-50 | 4.72 | 1.54 | 3.00 | 1.08 | 0.62 | 68 / 21 / 41 of 736 |
  | 3 | 50-200 | 0.76 | 0.70 | 0.83 | 1.05 | 0.67 | 0 of 2,400 |
  | 6 | 0-50 | 9.72 | 1.17 | 3.33 | 1.08 | 0.31 | 111 / 16 / 39 of 688 |
  | 6 | 50-200 | 0.59 | 0.33 | 0.70 | 1.06 | 0.28 | 10 / 0 / 1 of 2,400 |
  | 12 | 0-50 | 25.6 | 1.08 | 2.95 | 1.10 | 0.04 | 153 / 13 / 25 of 592 |
  | 12 | 50-200 | 1.60 | 0.06 | 0.56 | 1.05 | 0.03 | 43 / 1 / 1 of 2,400 |
  | 12 | 200-1000 | 0.043 | 0.034 | 0.39 | 1.05 | 0.031 | 0 of 12,800 |

  First served row (0-based) 4, 7 and 13, that is, after `k + 1` labelled rows, in all 16
  streams. In the first 50 rows 7 (3 features) and 6 (6 features) served rows gave the realised
  class a probability of exactly 0.
- **Variation:** a declared class made to arrive only from row 300 (3 features, `"full"`, three
  seeds): `p_c` is exactly 0 on every row before it and on its first row (infinite log loss
  there), and on its second row 1e-3, 3e-6 and 3e-15: a class of one row is scored by a
  density made of the ridge alone, which the entry does not mention.
- **Mechanism:** the builder's text read ("0.0 for any class not yet seen"; `below_min_weight`
  "until the labeled rows meet `min_weight`"), and the configuration's single `min_weight` on
  all labelled rows; the default floor of `k + 1` is observed, not read.
- **Severity:** High, as filed, at the margin: the failure is categorical (the realised class
  at under one in a million on a tenth to a quarter of the first rows served, exactly 0 for a
  new class) and silent, but it is confined to the first 50 rows a group for `"tied"` and
  `"diag"` and to about the first 200 for `"full"` with 12 features. With one long stream I
  would call it Medium; with many short groups it is High.
- **Note:** on my streams the sizes are smaller than the entry's (25.6 against 66.3 for 12
  features in rows 0 to 50, 1.60 against 3.80 in rows 50 to 200), same order and same ranking
  of the shapes. The `"tied"` shape is already close to the class-share baseline in the first
  50 rows and far better after; the finding is mainly about `"full"` and `"diag"`.

