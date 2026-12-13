# REVIEW P7: the Python package's second half (eval and its three helper modules, `_bank.py`, `_check.py`, the spec builders' shared plumbing) at 3d174eac1

Read in full: `polars/_eval_intervals.py` (646 lines), `_eval_classification.py` (534), `_eval_compare.py`
(1,335), every line of the diffs of `polars/eval.py` (809 changed), `_bank.py` (780) and `_check.py` (185)
with the functions they call, `_spec_fields.py`, and the shared plumbing of `_spec.py` (`_json`, `to_json`,
`_matches`, `_describe`, `_keyword_problem`, `_checked`, `_common`), `_kwargs.py` and `_spec_words.py`. The
thirty `_spec_*.py` builders were read as code with the docstrings folded away
(`P7-evidence/strip_docstrings.py`): every signature and body, not their prose, which the model parts read.
`spec.py`'s diff was read for the shared parameters. Tests read: `test_scores.py`'s eval half,
`test_forecast_comparison_ext.py`, the diffs of `test_eval_inference.py` and `test_check.py`;
`test_classification_metrics.py` by its test names. Rust read where a Python claim rests on it:
`special.rs`'s CM-EB kernel, `class_metrics.rs`'s row rules, `lasso.rs`'s solve schedule and failure count,
`scores.rs`'s un-crossing, `spec.rs`'s formula-target refusals.

Nothing was built. The checkout's environment has no `rheon` extension, so nothing below ran the package
itself. What ran is each pure-Python piece taken from the file's own text at 3d174eac1 with the two or
three `rheon` imports stubbed (`P7-evidence/load_intervals.py`, `load_compare.py`), plain Polars 2.0.0, and
numpy/scipy simulations. Each finding says which of the three it rests on, or "by reading".

## Verdict

The 2.0.0 half of `rp.eval` is careful: sums that merge, a stated null for every test, a measured
false-alarm rate beside every threshold. The calls added since do not keep that standard, and the gap is the
same in each: **the arithmetic was held to a library on independent, in-memory, well-named toy input, and the
conditions the call meets in use were not tried.** `giacomini_white`'s default instrument rejects an exact
null on every stream once the target looks more than one row ahead. `mean_seqtest` says "valid under
optional stopping" with no condition and rejects 99.8% of mean-zero streams whose differentials persist.
`interval_metrics` drops or mis-scores a target named `close_px`. `metrics(quantiles=...)` raises on a
`Categorical` key or a nanosecond clock, and with `interval_metrics` collects a query whole where the
module's first page says every call reads a chunk at a time. Under `half_life` the tests' new gate counts
Kish's size of the mean, where the statistic's degrees of freedom are those of its variance, about half.
`check()`'s new lasso rate divides by rows where the model solves every `half_life / 50` rows, so past a
half-life of 1,000 rows it cannot fire. The builders' plumbing, `_bank.py`'s wiring and `skip_learned`'s
new verdicts are sound; two lists there are kept by hand with no test tying them to the Rust side.

M18-17 is settled as adopt: the scores stream, with the means exact and the two order statistics from the
digests `classification_metrics` already keeps (P7-5). M17-9 is settled as adopt, with the level's silent
move from 1% to 5% added to it (P7-8).

Counts: BUG 6, PRINCIPLE 7, TEST 2, DOC 2, USER 0.

## Findings

### P7-1 BUG: `interval_metrics` finds a `lo` field's prediction by a regex that reads a target named `c…_…` as a coverage level

`python/rheon/polars/_eval_intervals.py:43-44` (`_MULTI_LO_RE = ^lo_c([^_]+)_(.+)$`), `:346-353` (spec
dict), `:358-368` (name alone). Run: `P7-evidence/conformal_slots_names.py` (the file's own
`_conformal_slots`, `output_index` stubbed with the rows the bank's index gives a single-level spec).

What is wrong. The multi-level form `lo_c<level>_<slot>` is tried first on every `lo` field. A
single-level spec's field for a target that begins with `c`, then at least one character, then an
underscore (`close_px`, `cpi_yoy`, `cum_ret`, `corn_price`) matches it: `lo_close_px` is read as level
`lose` of slot `px`. With the spec dict the level is taken from `output_index` and only the slot from the
regex, so the field is looked up as `pred_px`.

Failure.

```
targets=['close_px']        spec dict -> ValueError: output column 'm' has no conformal interval fields
targets=['close_px', 'y']   spec dict -> one row, for y; close_px dropped with nothing said
targets=['close_px', 'px']  spec dict -> [('pred_px','px','lo_close_px', col("px")), ('pred_px','px','lo_px', col("px"))]
targets=['close_px', 'px']  name      -> one row, for px; close_px dropped
```

The third case scores `close_px`'s interval against `px`'s values and writes it under `px`'s keys, a
second row with the same `(slot, target, nominal_coverage)`.

First principles. `output_index` already gives each field's `target`, `instance`, `ridge`,
`feature_set`, `penalty` and `coverage` ("made by the Rust code that writes the names, so it cannot drift
from them", `_spec_fields.py:220-221`). A name is parsed only where nothing better exists.

Fix. With the spec dict, join the `lo`, `hi` and `pred` rows of `output_index` on those columns and use no
regex. With the name alone, try the single-level reading (`hi_<s>` and `pred_<s>` both fields) before the
multi-level one, and refuse a field both readings fit, asking for the spec dict. Test: targets `close_px`,
`c0.9_y` and `c_ret`, alone and beside `px`.

### P7-2 BUG: `giacomini_white`'s lagged-differential instrument starts at lag 1 whatever the horizon, and rejects an exact null on every stream of a look-ahead target

`python/rheon/polars/_eval_compare.py:400-413` (`z[idx] = prev * d`, `prev` the last complete rows),
`:581, 603, 625, 647` (`instrument_lags: int = 1`), docstring `:654-700`; `docs/DIAGNOSTICS.md:1223-1228`
("testing `E[h_t · d_{t+1}] = 0`"). Run: `P7-evidence/gw_horizon.py` (the file's own `_GwState`, fed as
the summary mode feeds it).

What is wrong. Giacomini and White's instruments `h_t` are what is known when the forecast is made. For a
target that looks `h` rows ahead, the newest differential known at row `t` is `d_{t−h}`; `d_{t−1}` shares
`h − 1` shocks with `d_t`, so `E[d_{t−1} d_t] ≠ 0` under equal conditional accuracy. `lags` widens the
variance and does nothing for that mean. The docstring gives `lags` as "Newey-West Bartlett lag truncation
order" and says nothing of the horizon; `diebold_mariano`'s docstring sends the reader of a look-ahead
target to `lags ≈ 2h`. This is P3-2's class (a test that takes no horizon).

Failure. `y_t` the sum of the next `h` shocks, forecasts `+δ` and `−δ`, so `d_t = 4δ y_t` and
`E[d_t | F_t] = 0` exactly. Share rejected at 5% over 400 streams:

```
n     h   lags   default (instrument_lags=1)   instrument_lags=0   d lagged h, given as a column
500   1   0      0.058                         0.045               0.058
500   5   4      1.000                         0.100               0.108
500   5   10     1.000                         0.070               0.083
2000  5   10     1.000                         0.070               0.075
2000  20  40     1.000                         0.068               0.085
```

First principles. The instrument's lag is the horizon's, not 1; it belongs to the mechanism (the row whose
label is known), which the call must be told.

Fix. A `horizon` (rows the target looks ahead, default 1): the lagged differentials are
`d_{t−horizon}, …, d_{t−horizon−instrument_lags+1}`. State in the docstring that every column in
`instruments` must be known at the row's forecast time (a feature of the row is; a column made from the
target is not), and that `lags` is the variance's. Test: the table above, each side.

### P7-3 BUG: `metrics` and `window_metrics` with `quantiles` rebuild the keys from Python objects and join on them: a `Categorical` key or a nanosecond clock raises, and a null key reads null

`python/rheon/polars/eval.py:1049-1062`, `:1425-1437` (`res.join(qdf, on=keys, how="left")`);
`python/rheon/polars/_eval_intervals.py:203-244` (`dict(zip(keys, key_vals))`, then
`pl.DataFrame(rows_out, ...)`), `:235-241` (the empty frame, `window_start` as `Float64`). Run:
`P7-evidence/pinball_join_keys.py` (the file's own `pinball_and_d2_frame`, joined as `metrics` joins it).

Failure.

```
Categorical, Enum          SchemaError: datatypes of join keys don't match - `g`: cat on left ... str on right
Datetime(ns), Datetime(ms) SchemaError: ... datetime[ns] on left does not match `g`: datetime[μs] on right
Duration(ns)               SchemaError: ... duration[ns] on left ... duration[μs] on right
String with a null key     [(None, 30, None), ('a', 30, 1.0667)]      # the null group's pinball is null
String, Int64/32, UInt8, Float32, Boolean, Date, Datetime(us), Datetime(us, UTC): joined
```

`window_start` is a key, so `rp.eval.window_metrics(out, spec, clock="t", every="1d", quantiles=[0.5])`
raises on a `Datetime("ns")` or `("ms")` clock, the dtype pandas and most parquet writers give. A
nanosecond key that did join would have lost its sub-microsecond digits in Python's `datetime`. A frame
with no scored row raises too where `window_start` is not `Float64`. The tests use a `String` group and a
`Float64` clock (`tests/test_scores.py:539-586`).

First principles. A key leaves Polars only if it must; these never need to.

Fix. Aggregate in Polars (`group_by(keys).agg(...)`, the pinball mean as an expression), which keeps each
key's dtype and makes the join unnecessary; P7-5's streaming form does this anyway. Until then:
`schema_overrides` from the long frame's key dtypes and `nulls_equal=True`. Tests: each row of the table.

### P7-4 BUG: `check()`'s lasso `solve_failures` rate divides by learned rows, and a lasso solves once every `half_life / 50` rows

`python/rheon/polars/_check.py:702-725` (`n_solves = learned * n_targets * n_penalties * n_instances`).
Against `crates/rheon-core/src/lasso.rs:1149-1218` (a failure is counted per target and penalty of a
solve that ran) and `python/rheon/_spec.py:1586-1595` ("a solve once the weight learned since the last
reaches `ln 2 / 50` of the weight the fit holds, which in steady state is every `half_life / 50` of
clock"). By reading; the test at `tests/test_check.py:705-727` uses `half_life=50.0`, one solve a row.

What is wrong. The rule added in task 587 (B12) reads `solve_failures / (rows × targets × penalties ×
instances) > 5%`. The numerator counts solves that failed; the denominator counts rows, and under the
default schedule the solves are `50 / half_life` of the rows.

Failure, on a stream long beside its half-life (early on the schedule solves more often, and those rows
are the warm-up, whose cap hits are not counted). At `half_life = 500` a lasso whose every second solve
runs out of sweeps reads 5% → not told; one whose every solve fails reads 10%. At `half_life ≥ 1,000` a
lasso whose **every** solve fails tends to at most `1/20 = 5%`, which is not above 5%: the finding goes
quiet as the stream grows, whatever the count. 2.0.0's rule (more than 10 failures) told both.
`solve_every` and `max_rows_between_solves` move the ceiling the same way.

First principles. A rate's denominator is the trials the numerator was drawn from.

Fix. The model counts its solves beside `solve_failures` (one `u64` in the state, the same in every
schedule), `ModelBank.solve_failures()` reports it, and the rate is failures over solves. Test: a failing
lasso at `half_life` 50, 500 and 5,000 is told at each.

### P7-5 PRINCIPLE: `interval_metrics` and `metrics`/`window_metrics` with `quantiles` collect a query whole, where the module says every call reads a chunk at a time (settles M18-17: they should stream)

`python/rheon/polars/_eval_intervals.py:539-544` (`df.select(...).collect()`), `:179-184` (the same for
the pinball frame), `:203-233` and `:573-612` (a Python loop over every row). Against
`python/rheon/polars/eval.py:16-41` (the table of what each kind holds "given a query", which lists none of
the five new calls), `:42-62` ("every call that reads a bank's output reads a query's result one chunk at
a time"), and `docs/DIAGNOSTICS.md:1253-1255` ("For an output too large to hold, each takes a query of it
... and reads it a chunk at a time, reducing each chunk to bounded state per slot and group"). By reading.

What is wrong. Three things at once. The query is held whole, as a frame and again as Python lists per
key. With `quantiles` the query runs twice (the sums, then the pinball frame). And the scores are computed
in a Python loop over rows, per slot and per level, beside a `metrics` whose docstring times 20 slots over
a million rows at 560 ms.

Failure. `rp.eval.metrics(pl.scan_parquet("out.parquet"), spec, quantiles=[0.5])` on an output larger than
memory: without `quantiles` it holds one chunk and ten numbers a key; with it, the file.

First principles, quantity by quantity:

- `coverage`, `mean_width`, `winkler`, `mae` and the pinball mean are weighted means. They are four more
  sums in the chunk aggregation `_query_sums` already merges, exact and chunk-invariant as the ten are.
- `ssc` needs the widths' order. `classification_metrics` already keeps the answer: two merging digests,
  one per class. Feed a digest of the widths of the rows that hit and one of the rows that missed; a
  stratum's coverage is the hit digest's weight between two width quantiles over the pooled weight
  between them. One pass, bounded state, exact while a key's rows sit in the digests uncompressed.
- `d2_pinball` needs the weighted `τ`-quantile `c` of `y` and `Σ w ρ_τ(y − c)`. `ρ_τ` is linear on each
  side of `c`, so a digest of `y` gives that sum exactly from every centroid but the one holding `c`:
  `τ(Σwy − cW) + Σ_{y<c} w (c − y)`, the second term a tail sum (`tdigest_tail_means` exists).
- `window_rows` needs each key's count of scored rows carried chunk to chunk, as `seqtest` carries its
  sums.

Fix. As above; the docstrings then state the digests' rank error as `classification_metrics` does. Add the
five calls to the module's table. Until it lands, each docstring and the DIAGNOSTICS sentence say the
query is collected.

### P7-6 PRINCIPLE: under `half_life` the tests gate on Kish's size of the mean; the statistic's degrees of freedom are its variance's, about half, and a call whose gate can never open returns null on every row

`python/rheon/polars/eval.py:4817-4840` (`n_eff = w1² / w2`, `live = ... (n_eff >= min_samples) &
(df_nw >= 4)`), `:4548-4553`; `python/rheon/polars/_eval_compare.py:323-330` (Harvey's factor at the same
`n`). Decision re-derived: task 587, A11 ("gate HAC degrees of freedom and `min_samples` on Kish `n_eff`
under `half_life`"). Run: `P7-evidence/ew_df.py` (200,000 noise streams a row), `ew_gate_reach.py`.

What is wrong, first. `dm = m W₁ / √S` with `m` the mean at weights `ω` and `S = Σ ω² (d − m)²`. The
mean's size is Kish's `n₁ = (Σω)² / Σω²`. `S` is a sum at weights `ω²`, so its own size is
`n₂ = (Σω²)² / Σω⁴ → (1 + λ²)/(1 − λ²)`, about `n₁ / 2`, and that is the degrees of freedom of the ratio:

```
half_life   n1 (Kish)   n2 (of S)   P(|dm| > 1.96): simulated | t(n1−1) | t(n2−1)
5.0         14.45       7.26        0.0972                    | 0.0710  | 0.0957
10.5        30.31       15.17       0.0716                    | 0.0596  | 0.0700
20.0        57.71       28.87       0.0610                    | 0.0549  | 0.0601
50.0        143.15      72.14       0.0543                    | 0.0520  | 0.0539
```

So `min_samples = 30` under `half_life` admits a statistic worth 15 unweighted rows (7.2% at 1.96, where
30 rows read 6.0%). The docstring's "It rests on about `2.9 · half_life` rows" (`eval.py:5109`) is the
mean's count; the variance rests on `1.44 · half_life`.

Second. `n₁` never passes `(1 + λ)/(1 − λ)`, known at the call. At the default `min_samples = 30` every
`half_life` below 10.39 rows is null on every row of any stream (below 20.8 once the gate reads `n₂`);
`half_life = 20, lags = 14` likewise by the lag rule. 2.0.0 read from row 30. The docstring still measures
`half_life = 5` ("8% of rows ... 17% at `lags=4`", `:5112-5114`), which the default can no longer reach,
and `tests/test_eval_inference.py`'s `test_tiny_half_life_long_stream_is_withheld...` asserts the
all-null result as intended. The library's rule elsewhere is that an output null on every row is refused
at the call unless asked for (`emit_feature_health`, `break_wald`).

First principles. A gate on "enough rows" is a gate on the reference law's degrees of freedom, and those
are the variance estimate's. A setting that cannot produce a value is an error in the call, not a result.

Fix. Gate `min_samples`, the lag rule and Harvey's `n` on `n₂` for `diebold_mariano` and `clark_west`
(`giacomini_white`'s `Ω` is summed at weights `ω`, so Kish's size is its own). Refuse at the call a
`(half_life, min_samples, lags)` whose supremum is below the gate, naming the supremum and the least
`half_life` that passes. Rewrite `:5078-5083`, `:5100-5103` and `:5109` to the size used. Test: both sides
of the bound (10.39 and 10.5 today).

### P7-7 PRINCIPLE: `harvey_correction` names Harvey, Leybourne and Newbold's test and computes another, which rejects twice as often at the paper's lag choice

`python/rheon/polars/_eval_compare.py:277-295` (`h = lags + 1`), `python/rheon/polars/eval.py:5061-5066`
("which the `dieboldmariano` package applies by default and R's `dm.test` always applies ... Read with
`reference="t"`, as that paper does"). Run: `P7-evidence/hln_bartlett.py` (40,000 mean-zero MA(h−1)
streams a row, against `t(n−1)`).

What is wrong. The factor `√((n + 1 − 2h + h(h−1)/n) / n)` corrects the bias of the truncated variance at
`h − 1` lags of an `h`-step forecast. `diebold_mariano`'s variance is Bartlett's, whose weights count the
overlap's correlations at less than their size (its own docstring says so, `:5038-5048`), a bias the
factor was not derived for. Both packages the docstring names default to the truncated form
(`variance_estimator="acf"`, `varestimator="acf"`); the test passes `variance_estimator="bartlett"`
(`tests/test_forecast_comparison_ext.py:163-172`). And where the reader follows this docstring's own
`lags ≈ 2h`, `h = lags + 1` is `2h + 1`, not the horizon.

```
n    h  | truncated h−1 + factor(h) [the paper] | Bartlett h−1 + factor(h) | Bartlett 2h + factor(2h+1) | Bartlett 2h, no factor
50   5  | 0.085                                 | 0.126                    | 0.094                      | 0.165
100  5  | 0.066                                 | 0.116                    | 0.083                      | 0.115
200  5  | 0.056                                 | 0.109                    | 0.074                      | 0.090
100  10 | 0.093                                 | 0.132                    | 0.097                      | 0.169
400  20 | 0.070                                 | 0.119                    | 0.085                      | 0.118
```

A reader who sets `lags = h − 1` as the paper does gets 11-13% where the paper's test gives 6-9%. At
`lags = 2h` the factor is not the paper's but a larger shrink that happens to help.

First principles. A correction belongs to the estimator it was derived for; the horizon and the bandwidth
are two quantities.

Fix. A `variance_estimator` of `"bartlett"` (default, 2.0.0's) or `"acf"`, the two both packages take, null
where the truncated sum is not positive; and a `horizon` for the factor, default `lags + 1`. Or, at the
least, the docstring says the factor is taken at `h = lags + 1` over a Bartlett variance and is the paper's
test only at `lags = 0`, with the table above.

### P7-8 PRINCIPLE (552): the row counts in `rp.eval` and `check()`, each with the condition it stands for (settles M17-9: adopt, and restore or state the level)

- `python/rheon/polars/eval.py:4286-4297` (`_ROWS_PER_LAG = 4`, "a rule of thumb"), `:4836`;
  `_eval_compare.py:443-444` (`df_nw < max(q + 1, 4)`, `n_eff < q`).
- `python/rheon/polars/_check.py:98` (`LASSO_MIN_SOLVED_ROWS = 20`, new), `:153`
  (`RANDOM_WALK_MIN_ROWS = 25`, new), `:149` (`FEW_VALUES_ROWS = 100`, 2.0.0's).

Run: `P7-evidence/hac_reference.py` (100,000 noise streams a row).

(a) The HAC `t`. The count stands for "the Bartlett variance has few degrees of freedom when `lags + 1` is
not small beside `n`". Its equivalent degrees of freedom are `ν = 1.5 n / (lags + 1)`. Read against
`t(ν)` in place of `N(0, 1)`:

```
n    lags  rule now | N(0,1) | t(ν)
10   4     null     | 0.217  | 0.074
21   4     read     | 0.129  | 0.072
40   10    null     | 0.142  | 0.072
45   10    read     | 0.132  | 0.071
40   19    null     | 0.210  | 0.066
200  10    read     | 0.068  | 0.056
1000 10    read     | 0.053  | 0.051
```

The count does not deliver its level just above itself (12.9% at 21 rows, 13.2% at 45), and the reference
that knows the variance's size holds 5 to 7.4% at every `n`, with no count. Fix: `p_value` from `t(ν)`
(`reference="normal"` keeps 2.0.0's number where asked; the default is a decision for the fix's author to
state in the CHANGELOG as a move), and null only where `S ≤ 0`. For `giacomini_white` the same idea is
Hotelling's: `q ν / (ν − q + 1) · F(q, ν − q + 1)` in place of `χ²(q)` and `max(q + 1, 4)`.

(b) `LASSO_MIN_SOLVED_ROWS`. It stands for "the rate is told from 5%". With `f` failures in `s` solves
(P7-4), tell where the exact binomial tail `P(X ≥ f | s, 0.05)` is below 5%: 2 of 20 (p = 0.26) is not
told, 2 of 2 (p = 0.0025) is, with no floor.

(c) `RANDOM_WALK_MIN_ROWS`, M17-9. I checked M17's proposal against its evidence
(`M17-evidence/random_walk_check.out`) and concur: "told from 0 and not told from 1" is the condition, it
flags white noise at most 1.1% at every `n`, and both numbers come from columns the audit reports. One
addition. The same change moved the level: 2.0.0 flagged above −3.5 (the 1% value is −3.43) and this
flags above the 5% value. The check's alarm is a failure to reject, so its miss rate on a true random walk
is the level: 1 in 100 before, 1 in 20 now (0.945 to 0.957 flagged in M17's table). The CHANGELOG gives
the finite-sample values and the floor and not the level. MacKinnon's surface has the 1% row (−3.43035,
−6.5393, −16.786, −79.433). Fix: the two-sided condition at the 1% value, or the 5% value with the miss
rate stated in `check`'s table and the CHANGELOG. `FEW_VALUES_ROWS` as M17 says.

### P7-9 DOC: `mean_seqtest` says "valid under optional stopping at every row" and states no condition; on persistent differentials it rejects nearly always

`python/rheon/polars/_eval_compare.py:1138-1205`; `docs/DIAGNOSTICS.md:1229-1233`. Run:
`P7-evidence/mean_seqtest_dependence.py` (the betting recursion of `:1037-1053`, line for line).

What is wrong. Both methods need each `d_t` to have the tested mean given the rows before it. `seqtest`'s
docstring spends two paragraphs on its version of this and measures it (`eval.py:3122-3136`);
`mean_seqtest`'s says nothing. A loss differential of two specs whose errors persist, or of a target that
looks ahead, is the common case:

```
independent    : reject_<t> true on some row of 5000 on  2.5% of 400 mean-zero streams (alpha = 0.05)
AR(1) at 0.9   :                                        99.8%
h = 5 overlap  :                                        75.2%
```

The betting rule follows the running mean, which under persistence predicts the next value. `cm_eb` was
not run (its kernel is compiled); Howard et al.'s bound takes the same conditional mean.

Also unstated: `clip=True` changes what is tested, the mean of the clipped differential, and the example
uses it; `v_opt` is in the units of `r = (d / bound + 1) / 2`, squared, not `d`'s; `reject_<t>` is the
row's own reading and can go back to false, where the test's rejection is the first time it is true;
`alpha` is split in two, each side at `alpha / 2`; and no update equation is given for either method.

Fix. The null in `seqtest`'s words with the table; "test one row in each block longer than the errors'
memory" as `seqtest` advises; the four points above; the two recursions.

### P7-10 DOC: the new calls' docstrings, and the stale lines the changes left

- `eval.py:5013-5092`, `diebold_mariano`: `loss`, `quantile`, `linex_a`, `reference` and `alternative`
  have no entry (`giacomini_white` and `mean_seqtest` say "as in `diebold_mariano`"). Which side
  `"greater"` favours is nowhere. *Update equation* (`:5134`) gives `d = resid_b² − resid_a²` alone, and
  Notes (`:5177`) "asks which spec has the smaller mean squared error", under any `loss`.
- `eval.py:5078-5083`, `:5100-5103`: "null on its rows before its `min_samples`-th row with a
  differential" and "while it has at most `4 (lags + 1)` of them" describe 2.0.0's gate; `clark_west`'s
  text was moved to the new one and this was not.
- `_eval_compare.py:654-719`, `giacomini_white`: no Raises, Notes, See also or update equation; "regresses
  the loss differential on a vector of instruments" describes no step of the code; `Ω`'s form (uncentred,
  Bartlett) and what is held given a query are not stated.
- `eval.py:851-892`, `metrics`' Returns lists neither `mae` nor `pinball_q<τ>` / `d2_pinball_q<τ>`; the
  parameter text says "null when fewer than 2 rows or constant `y`" and not that the null model is the
  weighted `τ`-quantile that minimizes the loss (scikit-learn's `average=True` form).
- `eval.py:16-41`: the table of kinds lists none of `interval_metrics`, `classification_metrics`,
  `reliability_bins`, `giacomini_white`, `mean_seqtest`.
- `_bank.py:1281-1282`: "`WrongTypeError` ... is both a `TypeError` and a `ValueError`", the one such line
  the pass that corrected the others missed.
- `_bank.py:2838-2840`, `ModelBank.dependence`: "`ValueError` if `spec` is not a spec of the bank";
  `_spec_index` raises `KeyError` or `IndexError`, as `smoothed_tail` beside it says.
- `CHANGELOG.md:177-180`: "`metrics`, `interval_metrics`, and `pinball` exclude zero-weight rows from
  `min_samples`". The public number that moved is `rp.eval.sums(weight=...)`'s `n` (and so `from_sums`'
  `min_samples`); `metrics` takes no weight. Neither that nor the tests' rows gone null under `half_life`
  is marked as a move of 2.0.0 outputs.
- `spec.py`'s `max_state_bytes` text and the drift entries write "256 KB" for 262,144 bytes beside
  "64 MiB" (for X4).

### P7-11 PRINCIPLE (low): `interval_metrics` windows by a count of scored rows under `window_metrics`' column name, and splits tied widths by row order

`python/rheon/polars/eval.py:1483-1486`, `_eval_intervals.py:579-585` (`window_rows`, `window_start`);
`:470-495` (`ssc`). Run: `P7-evidence/ssc_ties.py`.

(a) `window_metrics` windows on the clock (`clock`, `every`) and its `window_start` is the window's left
edge. `interval_metrics` takes `window_rows`, counts the rows left after the unusable and zero-weight ones
are dropped, and writes that count as `window_start`. Two meanings of one column, and interval scores
cannot be read per day. Fix: `clock` and `every` as `window_metrics` takes them, through the same
`_windowing` (P7-5 needs it); a row count is a clock of row numbers.

(b) Equal-count bins over a stable sort put rows of one width in different strata by their place in the
frame. With every width equal there is one stratum and `ssc` is the coverage:

```
as drawn      : coverage 0.880  ssc 0.870
sorted by |y| : coverage 0.880  ssc 0.640
two widths, 150 rows each, ssc_bins = 3: ssc 0.720; coverage by width 0.693, 0.960
```

MAPIE does the same, which the test holds it to. First principles: a stratum is a set of sizes, so equal
sizes share one. Fix: bin edges at the widths' quantiles with ties kept together (fewer strata where widths
repeat), which is also what the digest form of P7-5 gives.

### P7-12 PRINCIPLE (low): `classification_metrics` scores `brier` on the prediction as given and `ece`/`mce` on it clipped to [0, 1]

`crates/rheon-core/src/class_metrics.rs:154` (`pred.clamp(0.0, 1.0)` into the bins) against `:435-436`
(`diff = pred − y`); `python/rheon/polars/eval.py:1669-1677`. By reading.

A `pred` column of scores that are not probabilities (a margin, a linear-probability fit reading 1.3) gives
a ranking, so `roc_auc` and `pr_auc` stand. `ece` and `mce` then score a different forecast (the clipped
one) from `brier` (the raw one), and neither says the input was not a probability. Fix: where a usable
`pred` falls outside [0, 1], null `ece`, `mce` and `brier` for the key and count the rows (`n_outside`), or
refuse as `metrics(binary=True)` refuses a target that is not 0/1; one rule for the three.

### P7-13 BUG (low): a NaN group key opens a new state on every batch (or every row)

`python/rheon/polars/_eval_classification.py:307-311`, `_eval_compare.py:556-560`, `:829-834`, `:960`,
`:1032-1036`. Run: `P7-evidence/nan_keys.py`.

The per-key state sits in a Python dict keyed by a tuple of the key columns' values. A NaN is a new float
on each read and equals nothing, so `classification_metrics` and `reliability_bins` return one row per
batch for a NaN key (3 batches → 3 accumulators), which breaks "bit-for-bit identical across chunk sizes",
and `giacomini_white` and `mean_seqtest` give each NaN row a state of its own, so their fields stay null.
Polars' own `group_by`, which `metrics` uses, reads NaN as one key. Fix: key the dict by the group's index
from a Polars `group_by` over the batch joined to a running key frame, or map NaN to one sentinel.

### P7-14 BUG (low): `dependence(target_bin_edges=...)` cannot name a target given as a window expression

`python/rheon/_spec_dependence.py:17-26` (`_target_names` reads a `str` or a mapping), `:276-283`. By
reading; `spec.rs:4255-4300` does not refuse a formula target on `dependence`.

A target written as `rp.ops.ewm_mean(..., reverse=True).alias("y_ahead")` reaches the builder's body as
the expression (`_checked` turns tuples to lists and nothing else), and `_target_names` skips it. So
`target_bin_edges={"y_ahead": [...]}` is refused as naming "`y_ahead`, which is not a target", and the list
form as "must hold one list of edges for each target, 0 in all". Fix: the expression's output name
(`expr.meta.output_name()`), as `formula_target` reads it.

### P7-15 PRINCIPLE (low): `giacomini_white` under `half_life` weighs every lag as lag 0, and its state cap counts 8 bytes a number for boxed floats

`python/rheon/polars/_eval_compare.py:446-456` (`wt = (1 − lag/(L+1)) / w`), `:338-339`
(`_gw_state_bytes`), `:542-563` (a Python loop a row). By reading.

(a) With weights `ω`, `ω_t ω_{t−l} = λ^l ω_t²`, so lag `l`'s term in the variance of the weighted mean
carries `λ^l`. `_ew_chunk` keeps it (`eval.py`'s Notes, "`λ^l W_l`"); `_GwState.stat` does not, so `Ω` is
too large on positively correlated `Z`, by `1/λ^l` on lag `l` (41% on lag 5 at `half_life = 10`). The two
tests in one module should not differ here. (b) The 256 KiB refusal multiplies the count of numbers by 8;
the state is nested Python lists of boxed floats, about 32 bytes a number, so the true size at the cap is
near 1 MiB a group. (c) `stat()` runs a `q³ + L q²` Python loop on every row under `half_life`, in a
module whose other per-row tests are expressions and whose CM-EB bound went to Rust for speed. Fix: the
`λ^l` factor; the kernel in Rust beside `special_cm_eb_chunk`, which makes (b) true.

### P7-16 TEST: two hand-kept lists tie the builders to the Rust spec, and neither is held to it

`python/rheon/_spec_words.py:261-531` (`_SKIPPED_WHEN_ABSENT`); the "written only when it differs from its
default" literals: `_spec_cluster.py:648-657` (`gmm`: `1e-6`, `10.0`, `1`, `100`, `1e-3`),
`_spec_tree.py:260-269`, `:442-448` (`200.0`, `1e-7`, `0.05`, `0.25`, `32`, `5.0`, ...),
`_spec_tdigest.py:177` (`100.0`), `_spec_krls.py:253-257`, `_spec_realized.py:244` (`0.01`),
`_spec_ddsketch.py:219-221`. Tests: `tests/test_model_registry.py:496-515`. By reading.

(a) A builder omits a key at its signature default and the Rust side fills its own. Nothing equates the
two literals: `tests/api_surface.txt` pins the signature (`compression = 100.0`) and, in another section,
some resolved defaults (`model.relative_accuracy`), and no test reads one against the other. A Rust default
that moves leaves every default call fitting at a value its signature and docstring do not state. Missing
test: for every builder parameter with a default other than `None`, `resolved_defaults` of the minimal spec
reports that value (which needs `resolved_defaults` to carry each such key).

(b) `test_every_kind_reports_back_the_dict_its_builder_made` builds each kind's minimal spec, and only
`marginal`'s optional keys given. Every other key in `_SKIPPED_WHEN_ABSENT` (166 in that file, and the
sets `_spec_moments.py`, `_spec_dcc.py` and `_spec_tree.py` add) is never checked
with a value: a key the Rust side writes back in another shape, or fills beside it (`evidence=True` with
no `evidence_prior`), would make `bank.specs[0] != spec` unseen. Missing test: per kind, one spec with
each optional key given, compared to `bank.specs[0]`.

### P7-17 TEST: the cases the findings above would have met

- `metrics` / `window_metrics` with `quantiles`: a `Categorical` and an `Enum` group, a null key, a
  `Datetime("ns")` clock, a frame with no scored row (P7-3).
- `interval_metrics`: targets `close_px` and `px` together; a multi-level spec by name with a target
  holding an underscore; every interval of one width (P7-1, P7-11).
- `giacomini_white` and `mean_seqtest`: a look-ahead target's differentials, and persistent ones, with the
  measured rejection rate asserted on both sides of the horizon (P7-2, P7-9). Every case in
  `test_forecast_comparison_ext.py` is independent draws in a struct built by hand; none is a bank's output.
- `diebold_mariano` with `half_life` on both sides of the bound a call can reach (P7-6).
- `check()`'s lasso finding at a half-life that solves less often than every row (P7-4).
- `classification_metrics` with a float key holding NaN, in chunks (P7-13).

## Decisions re-derived that stand

- **`d2_pinball`'s null model is the weighted `τ`-quantile in scikit-learn's averaged-inverted-CDF form**
  (`_eval_intervals.py:123-143`). It is a minimizer of the pinball loss at every `n` and `τ`; linear
  interpolation is not (at `y = 0, 1, 2, 3, 10`, `τ = 0.1` it gives 0.4 at a loss of 0.36, where the
  least is 0.32 at 0). So `1 − loss/loss₀` is the share of the best constant's loss. The function equals
  scikit-learn 1.9.1's `_weighted_percentile(average=True)` exactly on 4,000 draws with ties and weights
  (`P7-evidence/d2_null_quantile.py`), which that release reads with and without weights.
- **`sums`' `n` counts rows of positive weight** (task 587). Rule 9: a row of weight 0 counts in nothing.
  2.0.0 counted it, so 30 rows of which 28 weighed 0 passed `min_samples = 30`. The move is right; its
  CHANGELOG line is P7-10's.
- **The interval scores un-cross the bounds**, as the bank's own (`scores.rs:48-59`). M18-14 has the
  mismatch with the written bounds; `interval_metrics` follows the bank.
- **`skip_learned` refuses under `session` or `restart_after_step_back` unless `clock_runs_on=True`**, and
  its four verdicts (`_bank.py:4568-4691`): the last clock is a place in the stream only where the clock
  never goes back, and nothing in the frame tells the two streams apart. A tie at weight 0 is kept because
  the row moved no clock.
- **`WrongTypeError` for a wrong type, `ValueError` for a wrong value** across the new checks, and every
  problem of a builder call raised at once (`_checked`).
- **The uncentred limits added to `check()`** (`glm`, `expectile`, the no-intercept forms) each carry the
  measurement that set them, and the message names the remedy the model takes.

## Checked and found sound

- `_eval_intervals.py`: `num_label` against the labels the tests build; `check_quantiles` (bool, NaN,
  bounds, repeats); the Winkler score's formula; `_weighted_percentile_avg` (above); `min_samples` on
  positive-weight rows; the coverage filter's tolerance.
- `_eval_compare.py`: the pinball and LinEx losses' sign (`resid = y − pred`, `docs/OUTPUTS.md:181`);
  squared loss returns 2.0.0's expression unchanged; the default `p_value` path is 2.0.0's to the bit;
  `t(n − 1)` and the three alternatives; `_cholesky_quad_form`; `_GwState.step`'s ring order and the
  uncentred `Ω`, which statsmodels' `S_hac_simple` confirms in the test; the betting bets are predictable
  and in `[0, 0.5]`, so the wealth stays positive; the two-sided threshold `ln(2/α)`.
- `special.rs:190-345` (read because `mean_seqtest` rests on it and no part lists it): the
  gamma-exponential mixture with `c = 1`, term by term against Howard et al.'s form; the predictable
  mean; each side at `α/2`. `ρ`'s tuning was read against the source's own account of MAPIE's call, which
  the in-tree test holds it to; I did not derive it.
- `eval.py`'s diff: `_floor_edge` on an `Int64` clock at both ends and across 0
  (`P7-evidence/floor_edge.py`); the `Duration` branch in the clock's own unit; `_binary`'s refusal of a
  string; `every=None`/`True`; `seqtest`'s `targets` and `min_weight` checks; `_sum_aggs`' `n`, `_mae_sum`,
  `_scores`' `mae` gated on `w`; `_merge`'s text against its code.
- `_eval_classification.py`: mode resolution, each refusal's wording, the accumulator built once before the
  query runs, per-key order within a batch, the output schema from the probe.
- `_bank.py`'s diff: `_refuse_nul_names`; `drop_groups`' `None`; the `batches` type check;
  `last_row`'s `Enum` stacking; `save` to a text file; `load_bytes` of a `bytearray`; the formula target's
  warning removed with its stable form; `vector_ar`'s one-spec default.
- `_check.py`'s diff: `mackinnon_tau_c`'s four coefficients against statsmodels' `tau_2010s` table (and
  the 1% row P7-8 quotes); the `fit_intercept`
  branches of `_uncentred` and the two messages; `expectile` in `_RIDGED` with its own remedy.
- Builders: `CommonKwargs` and `_common` name the same parameters with the same annotations (compared by
  parsing both); `_matches` and `_finite` on arrays, mappings and tuples; `_drift_option_problem`; the
  floors and ceilings added; `to_json`; each `_spec_*.py` body writes its optional keys only when given.
  `tests/test_no_plan_references.py` covers every rendered docstring and message, and none of this part's
  cites the plan.
- 537: `giacomini_white`'s state is named and capped at the call (P7-15 has its unit);
  `classification_metrics` takes `max_state_bytes` per key. Every keyed call holds one state a key with no
  cap on keys, as `metrics` does.

Not run here: anything that needs the extension. `classification_metrics`' agreement with scikit-learn,
`cm_eb`'s with MAPIE and the lasso finding rest on reading and the in-tree tests.

## Pointers for other parts

- X2: `_check.py`'s three row counts and `rp.eval`'s `4 (lags + 1)` are P7-8; X2 reads the Rust crates only.
- P5 / the M7 fixer: P7-4's fix adds a solve count to `lasso`'s state (a layout change under rule 5).
- X3: every keyed `rp.eval` call holds one state per key with no cap on keys (P2 raised the same for the
  window operators); `giacomini_white`'s 256 KiB counts 8 bytes a number for boxed floats (P7-15).
- X4: the CHANGELOG's line for the eval moves (P7-10); "256 KB" beside "64 MiB" in `spec.py`;
  `ModelBank.vector_ar(se=True)` adds a column named `stderr` where every other standard error is `se_*`.
- M18 fixer: after M18-14 writes the bounds un-crossed, `interval_metrics`' un-crossing is a no-op on a
  bank's output and still applies to a frame built by hand.
- P3: `dependence`, `tdigest`, `isotonic` and the other new kinds with targets are not in the list that
  refuses a formula target (`spec.rs:4255-4300`); P7-14 assumes `dependence` takes one.
