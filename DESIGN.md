# Design: `ew_class`'s first rows

## The density

Each class is scored by its posterior predictive density, a multivariate Student t, in place of the Gaussian at its running moments.
`n_c = W_c² / Q_c` is class `c`'s Kish size and `N` that of all labelled rows; `M_c = C_c + r_c I` and `M = Σ π_c M_c` are the matrices of
today, ridge included; `h = k + 2`.

    pooled      P   = (N M + h diag(M)) / (N + h),    g = Σ π_c μ_c, the grand mean
    centre      m_c = (n_c μ_c + g) / (n_c + 1)
    full        ν   = n_c + h − k + 1 = n_c + 3,   Σ_c = (n_c M_c + h P) / ν · (1 + 1/(n_c + 1))
    tied        ν   = N + 3,                       Σ_c = (N + h) P / ν · (1 + 1/(n_c + 1))
    diag        a product of univariate t's: the `full` line at k = 1 (h = 3) in each feature, P = diag(M)
    score       ℓ_c = ln π̃_c + ln t_ν(x; m_c, Σ_c)
    share       π̃_c = (N W_c/W + 1/C) / (N + 1)
    not seen    the same lines at n_c = 0

This is the conjugate posterior's predictive (Murphy 2007, *Conjugate Bayesian analysis of the Gaussian distribution*, §8-9; Gelman et
al., BDA3, §3.6) with one row of prior on the class's mean, at `g`, and a Wishart prior on the class's precision of `h = k + 2` degrees of freedom and mean `P⁻¹`: the
fewest whole degrees at which the predictive of the prior alone has a finite variance (`ν = 3`). It is the empirical-Bayes form of
regularized discriminant analysis (Friedman 1989). `h` is a prior's size, not a guard: nothing switches at a row. As rows come the
t tends to today's Gaussian and `π̃_c` to today's share. No state is added: `W_c`, `Q_c`, `C_c`, `r_c` are all kept today.

## What was weighed (numpy, 3 Gaussian classes, mean log loss; out of sample; `k = 12`, one covariance)

| form | none: rows 0-50 | 50-200 | half-life 20: 0-50 | 50-200 | 200-700 |
|---|---|---|---|---|---|
| today | 31.1 | 2.38 | 67.1 | 8.13 | 2.48 |
| (a) the class's own t alone | 1.95 | 0.63 | 3.02 | 1.06 | 0.78 |
| (b) own Gaussian past a size, the pooled t before | 0.50 | 0.31 | 0.60 | 0.32 | 0.32 |
| pooled matrix as `k + 2` prior rows | 0.44 | 0.21 | 0.47 | 0.26 | 0.28 |
| **the same, pooled matrix toward its diagonal** | **0.29** | **0.20** | | | |
| running class shares | 1.10 | 1.05 | 1.12 | 1.06 | 1.05 |

(The first and second blocks are 6 and 5 streams; the last form was run at 300 rows: 0.31 and 0.24 at a half-life of 20.)

- (a) alone still gives the class that occurs under 1e-6 on 2 to 5% of the first rows at 12 features, and never recovers at a short
  half-life, where a class's size stays small: its own matrix is the wrong centre.
- (b) needs a cut on a class's size, which is a row count, and jumps at it.
- The last form gave no row under 1e-6 in any run, and the same loss with features 1,000 times larger (today 283, the form above it 1.09).
- Where the classes' covariances truly differ, the prior costs a little once settled at a half-life of 100 and 12 features
  (0.031 against today's 0.027) and gains everywhere before.

- The mean's prior row came after the first draft, which had a flat one. With 16 streams of 12 features, `full`, rows 0-50 / 50-200:

  | streams | flat mean | one row at `g` | the joint conjugate prior | class shares |
  |---|---|---|---|---|
  | means apart along the features' common factor alone | 1.130 / 0.923 | 1.066 / 0.921 | 1.046 / 0.919 | 1.088 / 1.042 |
  | means in one feature of 12 | 1.113 / 0.841 | 1.042 / 0.840 | 1.031 / 0.839 | 1.088 / 1.042 |
  | means 4 apart | 0.008 / 0.004 | 0.016 / 0.005 | 0.078 / 0.025 | 1.088 / 1.042 |
  | features that say nothing | 1.635 / 1.373 | 1.535 / 1.367 | 1.507 / 1.365 | 1.088 / 1.042 |

  The joint prior adds the class's distance from `g` to its scatter, which costs most where classes are far apart, so that term is
  left out. The last line is a limit: with features of no use, no form here is better than the shares within 200 rows.
- On the Rust test's generator with the first line's kind of means (20 streams, 12 features, `full`, no decay) the first 50 rows
  read 1.108 against the shares' 1.076. The committed test's means alternate in sign, a separation like the review's streams.

## Cost

`full` factorizes one matrix a class a row where it kept the factors of the classes a row did not move: the pooled matrix moves on
every labelled row. Measured by `EwClass::step_into`, release build, x86-64, the least of 15 passes of 4,000 rows, two alternating
runs on a machine with other work, ns a row (today, then this):

| features, classes | `full` | `tied` | `diag` |
|---|---|---|---|
| 20, 3 | 3,100 → 6,500 | 2,950 → 3,100 | 440 → 870 |
| 20, 8 | 6,200 → 16,700 | 4,250 → 4,360 | 780 → 2,100 |
| 5, 3 | 915 → 1,650 | 770 → 890 | 256 → 480 |

The state does not grow.

## Left as they are

- `reg_param` and `var_smoothing`: documented as scikit-learn's estimators, which are plug-in Gaussians.
- The discrete likelihoods (`naive_bayes`), whose counts carry their own smoothing.
- `min_weight` and its default; `precision_prior`'s units.

## Questions for the reviewer

1. Is the cost of `full` worth it, against the class's own t (a), which keeps the cached factors?
2. Should `reg_param` and `var_smoothing` take the predictive density too, and part from scikit-learn's probabilities?
