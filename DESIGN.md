# Design: `ew_class`'s first rows

## The density

Each class is scored by its posterior predictive density, a multivariate Student t, in place of the Gaussian at its running moments.
`n_c = W_c² / Q_c` is class `c`'s Kish size and `N` that of all labelled rows; `M_c = C_c + r_c I` and `M = Σ π_c M_c` are the matrices of
today, ridge included; `h = k + 2`.

    pooled      P   = (N M + h diag(M)) / (N + h)
    full        ν   = n_c + h − k + 1 = n_c + 3,   Σ_c = (n_c M_c + h P) / ν · (1 + 1/n_c)
    tied        ν   = N + 3,                       Σ_c = (N + h) P / ν · (1 + 1/n_c)
    diag        a product of univariate t's: the `full` line at k = 1 (h = 3) in each feature, P = diag(M)
    score       ℓ_c = ln π̃_c + ln t_ν(x; μ_c, Σ_c)
    share       π̃_c = (N W_c/W + 1/C) / (N + 1)
    not seen    t_{N+3}(x; μ, (N + h)/(N + 3) · (P + B)(1 + 1/N)),  μ and B the seen classes' grand mean and spread of means

This is the conjugate posterior's predictive (Murphy 2007, *Conjugate Bayesian analysis of the Gaussian distribution*, §8-9; Gelman et
al., BDA3, §3.6) with a flat mean and a Wishart prior on the class's precision of `h = k + 2` degrees of freedom and mean `P⁻¹`: the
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

## Cost

`full` factorizes one matrix a class a row where it kept the factors of the classes a row did not move: the pooled matrix moves on
every labelled row. That is `C` factorizations for 1, to be measured. `tied` stays at one, `diag` at `O(Ck)`.

## Left as they are

- `reg_param` and `var_smoothing`: documented as scikit-learn's estimators, which are plug-in Gaussians.
- The discrete likelihoods (`naive_bayes`), whose counts carry their own smoothing.
- `min_weight` and its default; `precision_prior`'s units.

## Questions for the reviewer

1. Is the cost of `full` worth it, against the class's own t (a), which keeps the cached factors?
2. Should `reg_param` and `var_smoothing` take the predictive density too, and part from scikit-learn's probabilities?
