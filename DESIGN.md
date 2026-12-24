# PLAN 904 (with 919 and 924): which rows `multinomial` and `ordinal` serve

Settled by simulation against the built library (slot 4's wheel, never rebuilt). Nothing here is
built. Every number below is from a command's output unless the sentence says "reasoned".
Scripts and outputs: this directory (`run_mn.py`, `run_ord.py`, `final.py`, `only.py`, `ana*.py`,
`flicker.py`, `glm919*.py`, `out/*.npz`, `tab_*.txt`).

How it was measured. A grouped bank of 10 streams (200 for the first rows), each with its own true
coefficients, is fed in chunks; before about 120 scheduled rows the bank's state is saved
(`save_bytes`) and read in numpy, and each rule is evaluated at 24 fresh rows `x ~ N(0, I)` a
stream, with the excess log loss `KL(p_true || p_fit)` known exactly. The numpy reading of the
state reproduces the library's own verdict on every row tried: 17,600 multinomial rows, 21,400
ordinal rows and 35,000 consecutive multinomial rows, 0 differences; served probabilities equal to
3e-16. "Rows from T/5" is every table's window unless it says otherwise. `max_se = 1` throughout,
so the limit is `1/8` nat.

## 1. The answer in short

1. The covariance the code holds is right. The plug-in weight of the candidate is not.
   `tr(V (diag p − pp'))/2` evaluated at the fitted `p` opens on the overconfident rows of an
   overfitted fit: at 4 classes, 10 features, half-life 20 it serves 5.6% of rows at a realised
   0.459 nat (every row: 0.286; today's gate: 0.5% at 0.084); at half-life 5, 3.7% at 1.56.
2. The same quantity with each pair's weight read one standard error nearer to even odds, and
   held to the pair's share of the stream where the row's own reading is thin, is honest in every
   regime tried and needs no state (section 2, `E_row`).
3. That gate serves the rows whose probabilities are sound and whose log-odds are not: a rare
   class, a vanished class, a sharply separated row. The last kind is what `glm` calls
   `se_gate="probability"`, and it has the cost `glm`'s has: for about one half-life after a strong
   signal dies those rows are confidently wrong. A second statistic from the same pair variances
   (`E_share`) keeps today's behaviour on such rows and still cures the rare class. Which of the
   two is the default is the one question of taste (section 3).
4. `coef` stays under today's tests. The reason stays `not_identified`.
5. 919 is not this rule. It is a start test that waits on what rows cannot cure; section 9 says
   what to build.
6. 924 is not settled by this gate; section 10.

## 2. The rule

### 2.1 `multinomial`

At a row `x`, once a batch fit is installed (`start.installed`), with what today's gate already
computes:

```text
p          the row's probabilities, softmax of the scores z (as served)
s²_ab      the variance of the contrast z_a − z_b at the row, every pair a < b of the C classes,
           from V = u (ρ Q + (1 − ρ) B'PB) exactly as today's gate forms it (it takes their max)
π_c        the class's share of the weight the fit holds:
           π_c = max(class_w[c], R m / C) / Σ_c max(class_w[c], R m / C)
           (R the ridge's rows, m the prior's own mean weight: the pseudo-row the prior gives each
           class at the mean row is the floor, so a class never seen has a share above 0)
```

For each pair:

```text
m_ab = p_a + p_b
ℓ_ab = |z_a − z_b|                         (from the scores, never ln p, which underflows)
t_ab = max(ℓ_ab − s_ab, 0)                 one standard error nearer to even odds
r_ab = m_ab² e^(−t_ab) / (1 + e^(−t_ab))²  the pair's weight there
c_ab = max(p_a p_b, min(π_a, π_b) m_ab)    the plug-in weight, or the share's
w_ab = min(r_ab, c_ab)
```

`p_a p_b = m_ab² σ'(ℓ_ab) ≤ r_ab` always, so `w_ab` lies between the candidate's weight and the
robust one. The two statistics:

```text
E_row   = ½ Σ_{a<b} w_ab s²_ab             the row's expected excess log loss
E_share = ½ Σ_{a<b} π_a π_b s²_ab          the same with each pair at its share of the stream
```

The row's probabilities and class are served iff

```text
installed
and no feature of zero spread departs from its mean at the row     (today's test, kept)
and E_row ≤ max_se² / 8
and, under se_gate = "log_odds",  E_share ≤ max_se² / 8
```

written as `stat <= cut` so that a NaN or an infinity withholds. `max_se = ∞` serves every row of
an installed fit, as today. `levels_placed` leaves the serving test.

Where each piece comes from.

- `½ Σ p_a p_b s²_ab` is the candidate itself: `tr(V_z (diag p − pp'))/2` equals it identically
  (checked to 1e-7 on the ordinal's cut form). At two classes at even odds it is `s²/8`, so the
  limit `max_se²/8` is today's `s ≤ max_se` there.
- One standard error toward even. For two classes `KL(σ(ℓ+δ) || σ(ℓ)) = ∫_0^δ t σ'(ℓ+t) dt`, so
  under `δ ~ N(0, s²)` the expectation is `∫ σ'(ℓ+t) |t| Q(|t|/s) dt`: a kernel of mass `s²/2`
  whose mean distance from `ℓ` is 1.06 `s`. Reading `σ'` at `ℓ − s` is that kernel's centre on
  the side where the weight is larger. `exact_bin.py`: the form is at or above the exact normal
  expectation for `|ℓ| ≤ 6` or `s ≤ 1.5` (ratio 0.2 to 1.0) and under it by at most 2 times only
  at `ℓ ≥ 8` with `s ≥ 2`. Not a tuned constant: two standard errors (`B2` in the tables) serves
  fewer rows at no gain in honesty.
- The share cap. With a rare class the robust weight alone reads `m²/4` on a pair whose rare
  member is known, from the counts, to be rare; it then serves 1% to 30% of rows where every row
  is sound (`Br` in `ana8.py`: 4 classes, 10 features, a 0.1% class, half-life 100: 28.6%, against
  96.3%). `p_a p_b ≤ min(p_a, p_b) (p_a + p_b)`, and over the stream's rows the lesser
  probability averages at most the lesser share, which the counts know when the row's own
  reading does not. Summed over the pairs of a rare class the cap is `π_a (1 + (C − 2) p_a)`, its
  true mass. The cap `min(π_a, π_b)` without `m_ab` counts a rare class `C − 1` times (it serves
  18% where this serves 30% at 8 classes, 10 features, a 0.1% class, half-life 100); the cap
  `π_a π_b` is not honest in overfitted fits (0.147 realised in the bin `[0.09, 0.125)`).
- `E_share` is the log-odds test weighted by how much of the stream each contrast touches. At
  two classes of even share it is `s²/8`: today's contrast test exactly. A class at 1% may have
  a log-odds 25 times as uncertain (`π (1 − π) s² / 2 ≤ 1/8`).

### 2.2 `ordinal`

The same two statistics on the classes' log probabilities. With the cut values
`c_j = θ_j − η` (`j = 1 … C − 1`), their covariance at the row

```text
V_cut = u (ρ Q_cut + (1 − ρ) Bias_cut)     (C − 1) x (C − 1), from the gradients (1_{0..=j}, −x)
                                           in the gap coordinates today's gate uses; today reads
                                           only its diagonal
```

and `A_c = f(lower cut)/p_c`, `B_c = f(upper cut)/p_c` (`Cats::eval`'s ratios; `f` the link's
density), the gradient of `ln p_c` over the cut values is `g_c = B_c e_c − A_c e_{c−1}` (a
missing end drops its term). Then

```text
s²_ab = (g_a − g_b)' V_cut (g_a − g_b)     at most 4 nonzeros in g_a − g_b
ℓ_ab  = |ln p_a − ln p_b|
```

and `m_ab`, `t_ab`, `r_ab`, `c_ab`, `w_ab`, `π_c`, `E_row`, `E_share` and the serving test are
2.1's, with `κ`'s pseudo-row (`R m / C`) as the share's floor. The share and threshold level
tests and the cut values' own test leave the serving test.

### 2.3 What the gate does not do

It reads sampling error under the model the half-life assumes. It does not see a change of
regime, and neither does today's: section 6.

## 3. The one question for the user

`se_gate` for the two classifiers, with `glm`'s two names: `"probability"` serves by `E_row`
alone; `"log_odds"` also holds `E_share`. **Recommended default: `"log_odds"`**, because it cures
everything CLS-01 lists, serves after a dying signal almost no row today's gate does not (at most
1.4% of rows in `multinomial`, 5.6% in `ordinal`), and is the reading `glm` defaults to and the one task 864 closed
`multinomial`'s other form over. By 907's principle alone the default would be `"probability"`:
on sharply separated classes under a short half-life it serves 20 to 70 points more rows at 0.01
to 0.03 nat, and for one half-life after such a signal dies it serves 25% to 38% of rows at 2.4 to
4.3 nats where today's served rows err 0.17 to 0.26.

## 4. Outputs and the reason

- `class` and every `p_<class>` open and shut together, under section 2's test. The class is
  read from the probabilities and has no test of its own.
- `coef` stays under today's full test (`levels_placed`, the zero-spread test, every contrast's
  standard error at the row at most `max_se`; for `ordinal` its share, threshold and cut tests):
  a coefficient is a log-odds, and a class the rows do not place has none. So a row may carry
  probabilities and a null `coef`. `bank.coef()` likewise.
- `weight_sum`, `settled_frac`: unchanged. There are no score or standard error fields in either
  model, and `bank.coef()` has no standard error column for them.
- `withheld_reason`: `not_identified` when the probabilities are null, as today and as `glm`
  names the same test. It names why the predictions are null, so a row whose probabilities are
  served and whose `coef` is null has no reason; `coef`'s own docs say when it is null.

## 5. State and cost beside today's

State: none new. `se_gate` is a config field (`#[serde(default)]`, skipped when default, as
`glm`'s is), so no layout changes; both models are in no release.

Cost per row, reasoned from the operation counts and **not measured** (no build was allowed):

| | today | new |
|---|---|---|
| `multinomial` solves | `C − 1` triangular solves of size `f` | the same |
| pair variances | all `C(C−1)/2`, max taken | all, each kept |
| per pair | a compare | a square root, an exponential, about 10 flops |
| shares | `levels_placed`, `O(C)` | `π`, `O(C)`; `levels_placed` still runs for `coef` |
| `ordinal` | `C − 1` solves, `C − 1` diagonal quadratic forms (`Prior::quad`) | the same solves; the full `(C−1)²` cut covariance (`U'U`, and `Prior::bilinear` under a decay): about `(C−1)² f` flops more; then the pairs as above |

At 8 classes: 28 pairs. The probabilities must be formed before the gate. The builder measures
both models' per-row cost against `budgets.toml` and raises it if it moves.

## 6. The tables that decide it

Share of rows served, then the realised excess of those served. `E0` is the plug-in candidate,
`R` is `E_row` alone (`"probability"`), `RL` is both (`"log_odds"`).

### 6.1 `multinomial`, rows from T/5

| case (classes, features, class mix, half-life) | today | every row | E0 | R | RL |
|---|---|---|---|---|---|
| 4, 2, one class 0.1%, 100 | 0.015 | 0.0116 | 0.999 / 0.0115 | 0.999 / 0.0115 | 0.996 / 0.0115 |
| 4, 2, one class 1%, 20 | 0.022 / 0.065 | 0.0552 | 0.904 / 0.048 | 0.783 / 0.045 | 0.634 / 0.045 |
| 2, 2, one class 1%, 20 | 0.043 / 0.031 | 0.0127 | 0.980 / 0.011 | 0.978 / 0.011 | 0.975 / 0.011 |
| 2, 2, one class 1%, 5 | 0.001 | 0.0494 | 0.775 / 0.043 | 0.694 / 0.045 | 0.691 / 0.045 |
| 4, 10, one class 0.1%, none | 0.180 / 0.002 | 0.0039 | 1.000 / 0.004 | 1.000 / 0.004 | 1.000 / 0.004 |
| 8, 10, one class 0.1%, 100 | 0.000 | 0.1126 | 0.537 / 0.091 | 0.304 / 0.075 | 0.272 / 0.071 |
| 4, 10, even, 100 | 0.968 / 0.058 | 0.0592 | 0.981 / 0.058 | 0.924 / 0.056 | 0.860 / 0.055 |
| 4, 10, even, 20 | 0.005 / 0.084 | 0.2856 | **0.056 / 0.459** | 0.003 / 0.256 | 0.001 / 0.068 |
| 4, 10, even, 5 | 0.000 | 0.7001 | **0.037 / 1.56** | 0.000 | 0.000 |
| 8, 10, even, 100 | 0.487 / 0.097 | 0.1299 | 0.43 / 0.099 | 0.222 / 0.080 | 0.199 / 0.076 |
| 2, 10, even, 20 | 0.196 / 0.063 | 0.1011 | 0.61 / 0.100 | 0.340 / 0.084 | 0.199 / 0.064 |
| 4, 2, even, slopes x5, 20 | 0.065 / 0.064 | 0.0462 | 0.863 / 0.035 | 0.729 / 0.029 | 0.049 / 0.067 |
| 4, 10, even, slopes x5, 100 | 0.101 / 0.075 | 0.0565 | 0.843 / 0.042 | 0.688 / 0.032 | 0.053 / 0.072 |
| 4, 2, one class 1%, slopes x5, 100 | 0.115 / 0.054 | 0.0259 | 0.996 / 0.025 | 0.994 / 0.025 | 0.666 / 0.030 |

At every half-life of 1000 and with no half-life, `R` and `RL` serve 99.8% to 100% of rows in
every case of both grids, where today serves 0.5% to 100% (`tab_RL_mn.txt`, `tab_RL_ord.txt`).

### 6.2 `ordinal`, rows from T/5 (the rare class is the top one unless "middle")

| case | today | every row | E0 | R | RL |
|---|---|---|---|---|---|
| 4, 2, one class 0.1%, 100 | 0.026 | 0.0082 | 1.000 | 1.000 / 0.008 | 1.000 / 0.008 |
| 4, 2, one class 1%, 20 | 0.082 / 0.046 | 0.0355 | 0.992 / 0.035 | 0.978 / 0.034 | 0.976 / 0.034 |
| 2, 2, one class 1%, 20 | 0.046 / 0.024 | 0.0090 | 0.989 / 0.008 | 0.989 / 0.008 | 0.988 / 0.008 |
| 8, 2, middle class 1%, 20 | 0.139 / 0.077 | 0.0790 | 0.974 / 0.077 | 0.857 / 0.074 | 0.854 / 0.074 |
| 4, 10, even, 20 | 0.634 / 0.088 | 0.1080 | 0.520 / 0.103 | 0.294 / 0.078 | 0.281 / 0.073 |
| 8, 10, even, 20 | 0.648 / **0.131** | 0.1501 | 0.209 / 0.132 | 0.075 / 0.089 | 0.074 / 0.088 |
| 2, 10, even, 5 | 0.000 | 0.2567 | **0.159 / 0.58** | 0.007 / 0.72 | 0.000 |
| 4, 10, even, slopes x5, 20 | 0.029 / 0.061 | 0.0888 | 0.496 / 0.053 | 0.280 / 0.032 | 0.001 / 0.076 |

Today's `ordinal` gate serves rows averaging 0.131 nat at 8 classes: its test is one cut value's
standard error, and the excess adds over the classes.

### 6.3 Is the statistic honest where it opens?

Realised excess in the bin of `E_row` next to the limit, `[0.09, 0.125)`, by how overfitted the
fit is (`f / (2 Kish)`, the mean excess a fit of `f` coefficients has; `ana8.py`, column `Bm`):

| `f/(2 Kish)` | multinomial, a rare class | multinomial, even | multinomial, slopes x5 | ordinal |
|---|---|---|---|---|
| under 0.03 | 0.047 | 0.062 | 0.076 | 0.046 |
| 0.03 to 0.06 | 0.065 | 0.074 | 0.068 | 0.063 |
| 0.06 to 0.125 | 0.038 | 0.073 | 0.044 | 0.073 |
| 0.125 to 0.25 | 0.090 | 0.096 | 0.060 | 0.091 |
| over 0.25 | 0.120 | no cell | 0.027 | 0.079 (and 0.123 in the bin below it) |

All under 1/8. The plug-in candidate in the same regimes: rows with `E0 < 0.01` realise 0.36 nat
where `f/(2 Kish) > 0.25` (`ana2.py`).

Rows a gate adds to today's, pooled over each grid (`ana9.py`; share of all rows / excess):

| grid | R serves, `E_share` would withhold | RL serves, today does not | today serves, RL does not |
|---|---|---|---|
| multinomial, even | 0.022 / 0.083 | 0.001 / 0.134 | 0.019 / 0.095 |
| multinomial, a rare class | 0.011 / 0.062 | 0.403 / 0.018 | 0.000 |
| multinomial, slopes x5 | 0.264 / 0.020 | 0.014 / 0.073 | 0.006 / 0.051 |
| multinomial, rare and slopes x5 | 0.128 / 0.020 | 0.538 / 0.009 | 0.000 |
| ordinal, even | 0.006 / **0.191** | 0.003 / **0.154** | 0.044 / 0.117 |
| ordinal, a rare class | 0.001 / 0.131 | 0.376 / 0.024 | 0.001 / 0.132 |
| ordinal, slopes x5 | 0.168 / 0.031 | 0.012 / 0.006 | 0.019 / 0.057 |

The two bold cells are 0.3% to 0.6%
of rows, in the half-life 5 cases.

### 6.4 Is `V` right for a decayed fit?

`ana7.py`, multinomial grid: the realised squared error of each contrast over the gate's `s²`
(1 = exact).

| half-life | 2 features, common pairs | 10 features, common pairs | 2 features, rare pairs | 10 features, rare pairs |
|---|---|---|---|---|
| 5 | 0.67 | 0.40 | 1.39 | 0.53 |
| 20 | 0.82 | 0.64 | 1.19 | 0.41 |
| 100 | 0.93 | 0.89 | 0.91 | 0.32 |
| 1000 | 0.98 | 0.99 | 0.96 | 0.49 |
| none | 1.01 | 1.01 | 0.85 | 0.83 |

So the sandwich the code holds, `u (ρ Q + (1 − ρ) B'PB)`, is the error's own variance at long
memories and overstates it at short ones (conservative), understating by at most 1.4 times on a
rare class's contrasts at 2 features and half-life 5. The information alone (`u Q`, no `ρ`) reads
0.50 to 0.54 under a decay: twice too large. The exact normal expectation of the excess under
this `V` is honest in every regime (`ana5.py`); what failed in the candidate is the weight
`p_a p_b` read at a fitted `p` that is overconfident exactly where the error is largest.

### 6.5 Against batch maximum likelihood on the same rows (same prior, decayed weights)

Excess of every row: the one-pass fit / the batch fit. 4 classes, 10 features, even:
half-life 100, 0.065 / 0.063; 20, 0.301 / 0.243; 5, 0.72 / 0.41; none, 0.0034 / 0.0034. Slopes x5,
half-life 20: 0.14 / 0.285 (the batch fit is the worse one under separation). `ordinal`, 4
classes, 10 features, half-life 20: 0.091 / 0.098; 5: 0.31 / 0.23. So at short half-lives the
one-pass fit is not the decayed likelihood's maximum (CLS-04): the docs must not say it is.

## 7. What is worse than today

1. **A class's first rows.** Today serves nothing until every class has come, which is the defect;
   it also means nothing is served when one first comes. `multinomial`, 4 classes, the fourth
   first seen at row 2,000, half-life 100: rows 0 to 10 after, today 4.1% at 0.086, `R` 79.7% at
   0.568, `RL` 79.4% at 0.566; rows 10 to 30, today 42.9% at 0.061, `R` 86.8% at 0.169; from row
   30 the same. With no half-life: 96.5% at 1.39 in the first 10 rows. `ordinal` the same
   (97.9% at 0.78). Before the class comes: today 0, `R` 79% at 0.020. A change of regime, which
   no test of sampling error sees; today's cover exists only in this direction (a class that
   vanishes shuts today's gate for good: 0 from 100 rows on at half-life 20, where `R` serves
   82% at 0.052 and `RL` 67% at 0.052).
2. **A signal that dies, under `"probability"` only.** Slopes five times the default set to 0 at
   row 2,000; the first half-life after (`only.py`):

   | case | today | R | rows only R serves | rows only RL serves |
   |---|---|---|---|---|
   | multinomial 2 classes, 2 features, half-life 20 | 0.534 / 0.169 | 0.833 / 1.42 | 0.299 / 3.65 | 0.003 / 0.87 |
   | multinomial 4, 10, 100 | 0.168 / 0.210 | 0.356 / 2.68 | 0.252 / 3.69 | 0.000 |
   | multinomial 2, 10, 20 | 0.002 | 0.332 / 4.24 | 0.330 / 4.26 | 0.000 |
   | multinomial 4, 2, none (100 rows) | 0.979 / 2.46 | 1.000 / 2.60 | 0.021 / 9.3 | 0.002 / 6.9 |
   | ordinal 4, 2, 20 | 0.546 / 0.262 | 0.887 / 1.12 | 0.356 / 2.41 | 0.028 / 0.82 |
   | ordinal 4, 10, 100 | 0.936 / 0.789 | 0.999 / 1.085 | 0.064 / 5.41 | 0.056 / 4.92 |

   Before the death the rows only `R` serves erred 0.0001 to 0.04. With default slopes the rows
   only `R` serves are at most 9.3% at 1.15. With no half-life, or a long one, today's gate gives
   no cover either. From one to three half-lives after, at most 8% of rows at 0.3 to 2.6.
3. **Borderline fits of many even classes serve fewer rows**, because the limit is one tolerance
   in nats and the excess adds over the classes (at 8 even classes it binds at every `s² = 4/7`,
   where today's binds at 1): `multinomial` 8 classes, 10 features, half-life 100, 48.7% to 22.2%
   (`RL` 19.9%); `ordinal` 8, 10, 20, 64.8% to 7.5%; `ordinal` 4, 10, 20, 63.4% to 29.4%. The rows
   dropped erred 0.095 to 0.117 on average, and today's `ordinal` served set averaged over the
   limit. A larger `max_se` serves them.
4. **`ordinal`'s first rows at many classes.** 200 streams, 8 classes, a 0.1% class, rows 16 to
   32: `R` and `RL` serve 3.3% at 0.218 (every row 0.270; today 0). At 4 classes, 10 features,
   rows 32 to 64: `R` 14.5% at 0.113, `RL` 12.7% at 0.087 (today 35.8% at 0.103). `multinomial`,
   4 classes, 10 features, rows 64 to 128: `R` 4.1% at 0.120, `RL` 2.9% at 0.078.
5. Uneven weights with zeros, 4 classes, 10 features, half-life 100: today 54.5% at 0.081, `R`
   37.9% at 0.077, `RL` 30.3% at 0.069 (item 3's kind).

## 8. Flicker

`flicker.py`, the state before each of 500 consecutive rows, 10 streams.

| case | rule | open | switches per 100 rows | open run | shut run | at one fixed row: switches per 100 | open run |
|---|---|---|---|---|---|---|---|
| 4, 2, even, half-life 20 | today | 0.656 | 43.1 | 3.0 | 1.6 | 0.6 | 159 |
| | R | 0.731 | 39.6 | 3.7 | 1.4 | 1.9 | 72 |
| | RL | 0.599 | 46.6 | 2.6 | 1.7 | 0.8 | 121 |
| 4, 2, a 1% class, 20 | today | 0.011 | 1.6 | 1.4 | 101 | 0.3 | 11 |
| | R | 0.788 | 32.8 | 4.8 | 1.3 | 3.2 | 47 |
| | RL | 0.669 | 42.9 | 3.1 | 1.5 | 2.1 | 64 |
| 4, 10, even, 100 | today | 0.970 | 5.8 | 31.5 | 1.0 | 0.0 | 500 |
| | R | 0.926 | 13.7 | 13.2 | 1.1 | 0.0 | 500 |
| 4, 10, even, none | today / R / RL | 0.79 / 0.74 / 0.71 | 11.2 / 14.6 / 16.0 | 13.9 / 10.0 / 8.8 | | 0.2 | 430 to 460 |

A gate by the row switches by the row wherever a stream sits at its limit, today's included: the
switching is the rows' own positions (a row far from the mean is less sure). At one fixed row the
verdict moves at most 3.4 times in 100 rows under any rule, with open runs of 42 to 500 rows. No
hysteresis is proposed: it would be state, and it would serve rows the test says are past the
limit. Readers: neither spec takes `prior_from` (the two spec files have no such argument), so no
spec inside a bank reads these outputs; a second bank or a stack reading `p_<class>` meets nulls
by the row, as it does today, and `withheld_reason` names them (reasoned, not run).

## 9. PLAN 919: `glm`'s level under a short half-life

Measured (`glm919.py`, binomial, 2 features, 20 streams, rows 1,000 to 6,000; share served /
excess):

| rate | half-life | default | `refit_rows=0` |
|---|---|---|---|
| 0.5 | 5 / 10 / 20 | 0.553 / 0.881 / 0.992 at 0.056 / 0.041 / 0.025 | 0 / 0 / 0 |
| 0.5 | 50 and up | 1.000 | 1.000 |
| 0.1 | 5 / 10 / 20 | 0.088 / 0.375 / 0.765 | 0 / 0 / 0 |
| 0.01 | 10 / 20 / 100 / 1000 | 0.004 / 0.028 / 0.478 / 0.995 | 0 / 0 / 0 / 0.852 |
| 0.01, `se_gate="probability"` | 10 / 20 / 100 | 0.025 / 0.145 / 0.881 | 0 / 0 / 0 |

The same rule does not cure it. The gate of section 2 reads a fit's covariance; the level's wait
comes before there is a fit, and is a start test. What they share is the clause "a gate withholds
only what more rows cure". The wait's cut of 1/4 exists because, with no refit, the recursion
starts from the level and with no decay keeps that start's bias. Under a decay the level's Kish
size has a ceiling (about `2.9 h` rows), so the cut is never met below a half-life of about 23
rows at even odds, and the bias it guards against fades by the decay anyway.

Build (reasoned; the wait cannot be changed in the built library, so none of it was run):

```text
on the no-refit path (no refit pending), on a row that teaches the target:
    plateau  iff  λ < 1  and  (1 − λ) W ≥ (1 − DECAY_PLATEAU_KEPT) m̄
    (se_cut, confidence) = (max_se, dispersion_confidence)   if plateau      (the pending-refit pair)
                         = (LEVEL_SE_CUT, LEVEL_CONFIDENCE)  otherwise       (today)
W  = the level's weight Σw before the row's decay (gram[j][0]),  m̄ = Σw²/Σw of its rows (lv.w2 / W),
λ  = the row's decay.
```

The decay removes `(1 − λ) W` and a row adds about `m̄`; when the first is within 7.5% of the
second the sums hold all they will. On a regular clock at weights of 1 it is `λ^t ≤ 0.075`,
`refit_rule`'s plateau (3.74 half-lives). No state. After that the row's own gate decides each
row, as it does on the default path.

Tests, both sides: (a) rate 0.5, `refit_rows=0`, half-lives 5, 10, 20: served from row 1,000
within a few points of the default's 0.553, 0.881, 0.992 and at most 0.0937 nat (today 0). (b) No
half-life, and half-life 1,000 at rate 0.5: output identical to today's to the bit (`λ = 1` never
plateaus; 1/4 is met near row 65, long before row 5,400). (c) Rate 0.01, half-life 100: today 0
for good; the level starts at the first row after the plateau with two events in memory; measure
the share (the default path's is 0.478). (d) A gap of many half-lives satisfies the inequality at
once; the level then starts at `max_se` on rows the gap faded alike. Measure it; if it starts
worse than the default path does after the same gap, add `refit_rule::plateaued`'s second
condition, which costs two numbers a waiting target. (e) Gamma and Tweedie, whose level reads a
dispersion bound: the same switch, measured the same way.

A second finding for its own task: at a 1% rate and half-life 20 `glm` serves 2.8% of rows, and
14.5% under `se_gate="probability"`, where `multinomial` at two classes under section 2 serves
97.8% at 0.011 nat on streams of the same kind (not the same streams). The level's wait while a
refit is pending is a log-odds test too (two events in memory at `max_se = 1`). Not diagnosed.

## 10. PLAN 924: starting again after a history of less than one row

Not settled by this gate, and not run: the restart cannot be switched off in the built library.
Measured with it on (`gapsana.py`, a gap of 12 half-lives every `max(4h, 40)` rows): the first row
after the gap is served from the old fit under every rule (multinomial 4 classes, 2 features,
half-life 100: 99.5% at 0.017; 10 features: 94% at 0.064); then nothing is installed until the
first try (18 learned rows at 9 coefficients, 66 at 33); in rows 20 to 40 after the gap, today
27.5% at 0.063, `R` 28.1% at 0.073.

Reasoned: the gate decides what is served; the restart decides what the recursion steps from.
After such a gap `G` is nearly nothing and `H ≈ P`, a prior of one row, so `V`'s bias term is the
prior's whole and the gate would shut on every row whose pairs are not already settled by the old
scores; it would open on the old fit's confident rows, which is item 2 of section 7 again. So the
gate neither replaces the restart nor makes dropping it safe. What changes is the price: once
rare and vanished classes are served, the 18 to 66 learned rows a burst loses are the largest
block of nulls left on a bursty stream. Run 924's comparison (no restart, a floor on `spread`)
after this gate is built, scored as here (share served and excess, by rows since the gap).

## 11. Tests

### 11.1 The statistic alone (Rust, pure function of `p`, `π`, `s²`; `testnums.py`)

| case | `p` | `π` | `s²` | `E_row` | `E_share` | `"probability"` | `"log_odds"` | today |
|---|---|---|---|---|---|---|---|---|
| T1 | (.5, .5) | (.5, .5) | 0.99 | 0.123750 | 0.123750 | serve | serve | serve |
| T2 | (.5, .5) | (.5, .5) | 1.01 | 0.126250 | 0.126250 | withhold | withhold | withhold |
| T4 | (.99, .01) | (.99, .01) | 24 | 0.120000 | 0.118800 | serve | serve | withhold |
| T5 | (.99, .01) | (.99, .01) | 26 | 0.130000 | 0.128700 | withhold | withhold | withhold |
| T6 | (.999, .001) | (.5, .5) | 16 | 0.393082 | 2.000000 | withhold | withhold | withhold |
| T7 | (.999, .001) | (.5, .5) | 2.25 | 0.005002 | 0.281250 | serve | withhold | withhold |
| T8 | (.999, .001) | (.5, .5) | 0.9 | 0.001157 | 0.112500 | serve | serve | serve |
| T9 | (.6, .4) | (.99, .01) | 9 | 1.080000 | 0.044550 | withhold | withhold | withhold |
| T10 | (.7, .25, .05) | (.5, .3, .2) | 0.5, 4, 5 (pairs 01, 02, 12) | 0.365596 | 0.387500 | withhold | withhold | withhold |
| T11 | (.6, .399, .001) | (.6 − 1/360, .4 − 1/360, 1/180) | 0.2, 30, 30 | 0.108367 | 0.106593 | serve | serve | withhold |
| T13 | 8 at 1/8 | 8 at 1/8 | every 0.5 | 0.109375 | 0.109375 | serve | serve | serve |
| T14 | 8 at 1/8 | 8 at 1/8 | every 0.6 | 0.131250 | 0.131250 | withhold | withhold | serve |

T6 is the candidate's failure: its plug-in value is 0.007992 and it would serve. T9 is why
`E_share` alone is not the test: the rare class is likely at the row. T6's weight is 0.049135,
T7's 0.004446, T10's (0.219858, 0.127191, 0.022500), T11's (0.249500, 0.003339, 0.002222). Also:
`s² = NaN` or `∞` on any pair withholds; `max_se = ∞` serves; a score gap of 800 (where `ln p`
would be `−∞`) gives a finite statistic.

### 11.2 Streams (Python, seeded, own data; the truth is the simulation's parameters)

Each holds a share served and the realised excess of the served against the true probabilities,
10 streams, rows from T/5, fresh rows `N(0, I)`; bounds leave room around the measured value.

| stream | holds | measured |
|---|---|---|
| `multinomial`, 4 classes, 2 features, one class 0.1%, half-life 100 | served ≥ 0.98, excess ≤ 0.02; today's was 0.015 | 0.996 to 0.999 at 0.0115 |
| `multinomial`, 4 classes, 10 features, even, half-life 5 (the other side) | served ≤ 0.01 | 0.000 (the candidate: 0.037 at 1.56) |
| `multinomial`, 4, 10, even, half-life 20 | served ≤ 0.02; no served set over 1/8 of 200 rows or more | 0.001 to 0.003 |
| `multinomial`, a class that vanishes at T/2, 4, 2, half-life 20, rows 300 on after | served ≥ 0.6, excess ≤ 0.07; today's was 0 | 0.667 to 0.823 at 0.052 |
| `multinomial`, 2 classes of even share (`"log_odds"`) | the share served is within 0.02 of today's contrast test's (with shares of exactly 1/2 the two tests are one) | 0.199 against 0.196 at 2, 10, half-life 20 |
| `multinomial`, slopes x5, 4, 2, half-life 20 | `"probability"` ≥ 0.6 at ≤ 0.05; `"log_odds"` ≤ 0.1 | 0.729 at 0.029; 0.049 |
| the same, slopes to 0 at T/2, first half-life after | `"log_odds"` serves at most 0.02 of rows today's does not | 0.003 |
| `ordinal`, 4, 2, top class 0.1%, half-life 100 | served ≥ 0.98, excess ≤ 0.02; today's was 0.026 | 1.000 at 0.0082 |
| `ordinal`, 2, 10, even, half-life 5 | served ≤ 0.02 | 0.007 (`R`), 0.000 (`RL`) |
| `coef` | null on every row today's gate withholds, present on every row it serves, whatever the probabilities do | by construction |
| chunk invariance, the out-of-sample check, zero-weight rows | unchanged tests, with a rare-class stream added to each | not run |

Known numbers a test records without passing on them: section 7's items 1 and 4.

The docstring tables of served shares by half-life (3 classes, 3 features) are regenerated; under
`R`: half-life 5, 1.9% (today 3.0%); 10, 27.7% (29.1%); 20, 75.2% (71.3%); 50, 99.7% (98.5%); 100,
100%.

## 12. What the docs must say

`multinomial` and `ordinal` docstrings, *Serving*, and `docs/OUTPUTS.md`'s `not_identified`:

- A row's probabilities are served where their expected excess log loss, in nats, is at most
  `max_se² / 8`: what a two-class row at even odds has when its log-odds' standard error is
  `max_se`. State `E_row`'s equations, the one standard error toward even and why (the fitted
  probabilities of a thin fit are overconfident exactly where its error is largest), and the
  share cap and why (a rare class is known to be rare from the counts).
- `se_gate`: `"log_odds"` also holds each contrast's error at its share of the stream, so a row
  the features place sharply is withheld while its log-odds are unsure; `"probability"` serves
  it, and serves many such rows wrongly for about one half-life after a signal dies (the numbers
  of section 7, item 2). Same names and meaning as `glm`'s.
- The limit is one tolerance in nats whatever the number of classes: with more classes each
  contrast must be surer (8 even classes: `s² ≤ 4/7`), and a larger `max_se` serves more.
- A declared class that has not come is served at the share the prior's own row gives it; its
  first rows are then badly predicted, as after any change of regime, which the gate does not
  see.
- `coef` is null until every class's share and every contrast at the row is placed to `max_se`
  on the log-odds scale, so a row can carry probabilities and no `coef`.
- CLS-04: the fit is one pass and is not the decayed likelihood's maximum. State the measured
  gap (section 6.5), and that under separation the one-pass fit was the better of the two.
- `docs/explanation/warm-up-and-readiness.md`: the same two paragraphs in its words.

## 13. Not checked

- Rust cost and memory: nothing was built or timed.
- `probit` and `cloglog` links of `ordinal` (logit only); offsets; `fit_intercept=False`;
  `min_weight`, `window_size`, `label_clock`, `embargo` beside the new gate.
- `max_se` other than 1.
- The ordinal under uneven weights and gaps beyond the cases of `gapsana.py`; the ordinal's
  late and vanishing classes at 4 classes only.
- Correlated or heavy-tailed features: every row was `N(0, I)`.
- The share's floor under uneven weights was simulated as `1/C` of a row, not `R m / C`.
- No restart (924), and every part of 919's build.
- Ten streams a case: a cell of a few hundred rows has a standard error near a third of its
  value (the 10-stream figure for `ordinal`'s first rows read 0.141 where 200 streams read 0.067).
- More than 8 classes, more than 10 features.
