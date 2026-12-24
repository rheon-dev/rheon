# The coordinator adopts all three changes below, change 3 included (2026-12-24): the default may not be less accurate than 2.2.0 for ever.
# State its cost on heavy-tailed and skewed data in the CHANGELOG and the model page. Not for merging: delete this file in the last commit.

# ew_class first rows: verdict on the design at 4798549f7

Build the design, with the three changes below. Everything else stands: Kish's size in
the degrees of freedom and in `1 + 1/n`, the pooled matrix pulled to its own diagonal as
the centre, `h = k + 2`, the shares, the raw-unit ridge, no change to the state.

All numbers are mean log loss (nats) from numpy simulations of rheon's recursion
(`sim.py` here), 5 to 40 seeded streams a cell, 3 classes. "Tiny" is a row whose realised
class got p < 1e-6. Nothing was run in Rust.

## Notation (all from the state as it is today)

- Per class `c`: weight `W_c`, sum of squared weights `Q_c`, mean `mu_c`, biased
  covariance `C_c`, ridge `r_c = precision_prior * s_c`, `M_c = C_c + r_c I`.
- Seen: `W_c > 0`. `W = sum W_c`, `Q = sum Q_c`, `pi_c = W_c / W`.
- `n_c = W_c^2 / Q_c`, `N = W^2 / Q` (under a window: the view's sums).
- `M = sum over seen of pi_c M_c`, `D = diag(M)`, `h = k + 2`,
  `P = (N M + h D) / (N + h)`.
- Shares (the design's, unchanged): `sh_c = (N pi_c + 1/C) / (N + 1)`; the given
  `priors` where the spec gives them.
- `t_nu(x; m, S)`: the multivariate t density, `nu` degrees of freedom, scale matrix `S`.

## Change 1 (required): a declared class no row has shown gets its share, no density

Drop the "not seen" t density. For each class `u` with `W_u = 0`:

    l_u = ln sh_u + logsumexp over seen (l_c) - ln( sum over seen of sh_c )

so its probability is exactly `sh_u` whatever the features (its density is the seen
classes' mixture). No factorisation, no between-class matrix `B`.

Why: the design's density is a guess at where an unknown class lies, and it is confidently
wrong. A new class's first row, k = 12: with one class seen before, 11 to 16 nats mean on
all three shapes, worst 26, p down to 1e-18; `diag` 10.7 to 16.3 with two classes seen.
With the share alone the row costs exactly `ln(C (N + 1))` (5.2 at a half-life of 20, 6.8
at N = 300), never tiny, and the other classes' rows lose less. The design's density wins
only where the new class lies on the line through the seen ones (1.07 against 6.82).

## Change 2 (required): the degrees of freedom count the estimated means

A class with one row has no scatter, so its predictive must be the prior's alone
(`h - k + 1 = 3` degrees of freedom). The design gives it 4.

    full:  nu_c = n_c + 2
           S_c  = (n_c M_c + h tau_c P) / (n_c + 2) * (1 + 1/n_c)
    diag:  nu_c = n_c + 2, feature by feature
           s2_ci = (n_c [M_c]_ii + 3 tau_c D_ii) / (n_c + 2) * (1 + 1/n_c)
    tied:  m    = N * sum over seen of (pi_c / n_c)      # the means estimated, in rows
           nu   = N - m + 3                              # 3 <= nu <= N + 2 always
           S_c  = (N M + h D) / nu * (1 + 1/n_c)         # one factor serves every class

(`tau_c` is change 3; with `tau_c = 1` and `+3` for `+2` these are the design's.) `m` is
the number of seen classes when weights are equal, and `full` at k = 1 is still `diag`.

Measured on the builder's own acceptance stream (rows 0-50, 30 seeds): tied k = 6 1.056
-> 1.020 and its least p 9e-7 -> 6e-6 (the test's floor is 1e-6); tied k = 12 1.021 ->
0.992; diag k = 3 1.078 -> 1.035 (shares 1.084), k = 6 1.178 -> 1.123; full k = 3 1.066
-> 1.047, k = 12 1.089 -> 1.089. Elsewhere within 0.01 for `full`, never worse for `tied`.

## Change 3 (recommended; the one real trade-off): the centre at the class's own size

    v_i   = sum over seen of pi_c [C_c]_ii           # co-moments only, the ridge left out
    F     = { i : v_i > 0 }
    t_c   = mean over i in F of [C_c]_ii / v_i
    tau_c = (n_c t_c + 3) / (n_c + 2)                # 1 where F is empty

used in `full` and `diag` as written above; `tied` has one matrix and does not change.
It is the `diag` shape's own variance rule applied to one number, the class's size against
the pool: 3 prior rows at size 1. At `n_c = 1` it is 1. O(Ck) a row, no state.

Why: an inverse-Wishart prior adds its centre, so a class much tighter than the pool is
swamped at any `h`. Class covariances x0.1 / x1 / x10, half-life 20, settled rows
(loss, accuracy):

| | 2.2.0 | design | with tau |
|---|---|---|---|
| k = 3 full | 0.166, .950 | 0.182, .934 | 0.134, .954 |
| k = 3 diag | 0.139, .954 | 0.159, .944 | 0.129, .956 |
| k = 12 full | 0.81 (tiny rows) | 0.195, .925 | 0.049, .984 |
| k = 12, rare classes too | 13.6 | 0.116, .966 | 0.082, .978 |

Without it the design is for ever less accurate than 2.2.0 on such classes at small k
(k = 2: .876 against .906). It already pays at variances x0.5 / x1 / x2 (k = 12: 0.253 ->
0.204). Where classes are alike it changes nothing (within 0.01).

What it costs: on heavy-tailed or skewed data the class's own size is a noisier estimate
than the pool's. Half-life 20, settled: lognormal k = 12 0.569 -> 0.658, k = 3 0.810 ->
0.841; t3 k = 12 0.258 -> 0.275, k = 3 0.521 -> 0.530; accuracy within a point. 2.2.0 is
2.8, 1.2, 3.1 and 0.83 on those. A heavier prior on the size (10 or 30 rows in place of
3) gives back the cost and the gain in proportion; there is no value that keeps both.
If this is to wait for the user, ship changes 1 and 2 and file it as a task.

## The questions asked of the design

- **Kish's size for n**: right, in both places. Coverage of a class's 50/90/99% predictive
  regions at a half-life of 20, k = 3: 0.486 / 0.902 / 0.991 with Kish's size; with the
  weight sum at k = 12, 0.818 / 0.995 / 1.000 (far too wide). At k = 12 and a half-life of
  20 `full` is conservative (0.55 to 0.76 at 50%), never overconfident.
- **h = k + 2**: a convention (the weakest proper prior), not tuned, and the surface is
  flat. `2k + 2` is better early and where classes share a shape (k = 12, half-life 20,
  settled 0.856 against 0.924), worse where shapes differ or tails are heavy (0.286 against
  0.277). Keep `k + 2`; an `h` fitted from the classes' own spread is a task.
- **The pooled diagonal as centre**: holds. No pull: rows 0-50 1.50 against 1.09. A trace
  centre fails on mixed feature scales (0.742 against 0.536). Rotation moves `full` by at
  most 0.035. Collinear columns: fine (0.56 to 0.59; 2.2.0 0.93 to 1.37 with 30 tiny rows).
  Every feature x1000: unchanged. Features x1e-3: the raw ridge swamps them for 2.2.0 and
  the design alike (both about 1.5 against the shares' 1.03); that is the ridge's units, a
  separate finding, neither fixed nor made worse.
- **Shares**: right. Against Laplace's and Krichevsky-Trofimov's, `1/C` spread over one
  row is best at a finite half-life (0.6423 against 0.6468), because a class never seen
  costs every row for ever. A faded class keeps `n_c` under pure decay and its share falls
  to `(1/C)/(N + 1)`; its return costs 3.2 to 3.4 nats (2.2.0: 13.6).
- **One class, one feature, k >> n**: k = 1 and 2 fine; k = 30 over rows 0-600 0.51 to
  0.78 against the shares' 1.03 (2.2.0: 127 down to 2.1), no tiny row.
- **Zero-weight rows, chunks**: the prediction is a function of the state alone, and the
  state does not change, so both hold by construction. Weights x1e6 move a probability by
  3e-15. Windows were not simulated: read the view's `W_c`, `Q_c`, `C_c`.
- **Log loss, Brier, accuracy against 2.2.0**: every stream, every range of rows, the loss
  falls (k = 12, one covariance, half-life 20, settled: 4.7 with 251 tiny rows -> 0.92,
  none) and accuracy is equal or higher, with change 3. Not all Gaussian: t3 tails,
  lognormal, drifting means, a break (0.18 against 1.58 after it), rare classes
  (.9/.08/.02: 13.6 -> 0.03).
- **scikit-learn on the same rows** (no decay, refit every row, rows 0-200): the design
  beats LDA (lsqr, and Ledoit-Wolf), QDA (unfit on 66 to 260 of 276 early rows),
  QDA `reg_param` 0.1 and 0.5, and GaussianNB on every stream. k = 12, covariances differ,
  rows 0-50: Ledoit-Wolf LDA 1.12 (3 tiny), GaussianNB 4.9 (11 tiny), design 0.735 (none),
  the true posterior 0.096.

## Its two questions

**1. The cost of `full`.** Pay it: every class's factor is rebuilt at the first prediction
after each row that teaches (C factorisations where 2.2.0 does one, about `C k^3 / 3`
flops: 1.7 thousand at k = 12 and C = 3, 0.42 million at k = 50 and C = 10). Rows that
teach nothing keep the cache; `tied` stays at one factor; `diag` has none. The form that
keeps cached factors, the class's own diagonal as centre, fails: a rare class at a
half-life of 20 gets 0.076 against 0.030 for ever, with tiny rows; features x1000, rows
0-50, 1.99 with 8 tiny rows against 0.91. No rank-one form exists, because the weight of
own against pooled and the diagonal pull both change with every row. A prior refreshed
only at solves makes the output depend on when predictions were asked for, unless the
pooled matrix is saved a class (a layout change that doubles the state) and it is stalest
for a rare class early. Measure it in Rust, and raise the budget with a CHANGELOG
*Performance* entry.

**2. `reg_param` and `var_smoothing`.** No. Leave both wholly as scikit-learn's plug-in
estimators, density and shares: they are opt-in, scikit-learn is their oracle, and at 0.0
they give 2.2.0's numbers back. Say in their docstrings that they keep the first-rows
fault (scikit-learn's own QDA at `reg_param` 0.1 gave 1 to 6 tiny rows in 276).

## A saved 2.2.0 state

The layout does not change (`W_c`, `Q_c`, `mu_c`, `C_c`, `s_c` are all there; the factor
cache is not saved), so it loads and re-saves the same bytes. Learning is untouched and a
prediction is a function of the state alone, so from its first row a 2.2.0 state predicts
exactly what a model run on the new build from row 0 would: nothing restarts. Its
predictions move by definition (rule 5, tier c): by about `k^2 / n_c` in a log density and
`1/N` in a share for a settled model, by a lot for a young one, a short half-life or a
rare class. The frozen fixtures' prediction checks and the default path's scikit-learn
oracles (`tests/test_ew_class.py`, `tests/test_second_opinion.py`) fail by definition;
`reg_param=0.0` / `var_smoothing=0.0` keep those oracles. Reasoned, not run.

## The builder's acceptance test cannot pass as written

`the_first_rows_are_better_than_the_running_shares`, with all three changes, 30 seeds:

| k | shares | full | tied | diag |
|---|---|---|---|---|
| 3 | 1.084 | 1.047 | 1.005 | 1.035 |
| 6 | 1.081 | 1.091 | 1.020 | 1.123 (least p 6e-7) |
| 12 | 1.053 | 1.089 | 0.992 | 1.446 (least p 2e-9) |

`diag` cannot beat the shares on features that share a factor, under any density: the
shape is wrong for the stream, and 2.2.0's settled `diag` is 1.29 against 1.04 there for
ever. `full` at k = 6 and 12 has about 17 rows a class and overlapping classes; it sits
within 0.04 of the shares. On independent features (`rho = 0`) every shape passes with
room (k = 12: full 0.541, tied 0.489, diag 0.508, shares 1.053, no row under 1e-4). Use
that stream for all shapes, and the correlated one for `tied` at every k and `full` at
k = 3.

## What is left

- A class's second row can still get about 1e-6: a late class wider than the pool, k = 12,
  once in 5 streams, the design and these changes alike (`tied` 4e-9). Its prior is all
  it has.
- `diag` on correlated features stays overconfident for ever (2.2.0's fault, halved).
- Not checked: any Rust build, timing or budget; windows; the `shrinkage` option; a
  constant feature in Rust (the ridge's fade); real data; a 2.2.0 wheel's own states;
  more than 5 to 40 seeds a cell.
