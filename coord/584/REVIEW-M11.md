# REVIEW M11: `ewm_moments`, `ewcov` (`ew_cov`, `ew_lag_cov`), `ewclass` (`ew_class`), `rcov`, `window_moments`

Code read at `rheon/main` 3d174eac1 (scratch worktree, removed). Read in full: `crates/rheon-core/src/ewm_moments.rs`
and `ewm_moments/layout.rs` (both new, every line); every changed line of `ewcov.rs`, `ewcov/diag.rs`, `ewclass.rs`,
`rcov.rs` and `window_moments.rs` (`git diff v2.0.0 3d174eac1`), with the code around each change (`ewlagcov.rs` and
`ewcov/{held,lower,par,merge_bound,rounding}.rs` have no diff); `comp.rs` and the parts of `shrink.rs` and `model.rs`
these call; the wiring (`rheon-polars/src/spec/moments.rs`, `stream/build.rs`'s `ew_cov` / `ew_class` / `ewm_moments`
arms, `bank/fields.rs`'s moments fields, `stream.rs`'s accept / skip / zero-weight / `clear_lags` paths,
`windows/moments.rs`'s `learn_one`); `python/rheon/_spec_moments.py` (all), `_spec_class.py`'s diff and `ew_cov`'s
docstring; the MODELS / OUTPUTS / CHANGELOG / STATE-CONTINUATION text for the part (exceptions 32 and 33). Tests: the new
Rust test modules outlined and their deciding tests read (`ewm_moments/tests*.rs`, `layout_tests.rs`, `ewcov/shrink_tests.rs`,
`ewclass/shrink_tests.rs`, the tests in the `ewclass.rs` / `rcov.rs` / `ewcov` diffs, `model_contract/generated.rs`'s
`ewm_moments`, the fixture and case lists), and `tests/test_ewm_moments.py`, `test_reference_ewm_moments.py`,
`test_second_opinion_ewm_moments_lags.py`, `test_second_opinion_shrinkage.py`, `test_smaller_options_oracles.py`'s
`ew_class` grid, `test_window_cadence.py`'s `ew_class` case; not every line of the 2.4k lines of `ewm_moments` tests and
the generated literals. No build was run. Numbers marked *replica* come from numpy ports of the formulas, numbers marked
*simulation* from numpy / scikit-learn (`.claude/coord/584/M11-evidence/`: `unbiased_check.py`, `window_ridge_decay.py`,
`tied_shrink.py`, `lag_over_skipped.py`, `se_dependence.py`, `high_order.py`; run with `uv run python -I`), not from
the Rust build.

## Verdict

The arithmetic of this part is sound. `ewm_moments`' update is Pébay's merge term for term, its cumulant recursion and
its influence functions are the textbook ones, and its unbiased forms are exact: the four expectations in the module
docs hold to 1e-15 by enumeration under unequal weights, and at equal weights the inversions are scipy's `kstat`,
`skew(bias=False)` and `kurtosis(bias=False)` (`unbiased_check.py`). The two-stack window, the lag buffers' eviction
and the scale that holds moments past a double's range each survive a line-by-line trace, and every withholding is a
condition read from the weights, never a row count. `rcov`'s fused return is the right linear form
(`min(i, 2m − i)/m`), and `ew_cov`'s `loglik`, `raw_cov`, Kish sum and PCA refresh are as documented. What is weak is
at the edges of three decisions. The window's ridge (rule 5's 32nd exception) is right only without decay: with a
half-life the ridge is the whole stream's age, and a windowed `ew_class` again reads 1.00 where a model of the
window's rows reads 0.46. `ew_class`'s `tied` shape shrinks each class and then pools, which is scikit-learn's
arithmetic and 14% to 90% further from the true matrix than shrinking the pooled one. And `ewm_moments`, whose core
keeps each term over its own rows and carries nine reasons for a withheld term, is driven through a stream that drops
a row for every term when any column is null (so a row lag pairs across the dropped row) and reports none of the nine
reasons. `rcov` keeps one row-count guard that the 33rd exception's fix made inconsistent, and `TargetMoments` was
left out of REG-12's fix to the squared-weight sum (M9's pointer, confirmed as M11-15). The rest are documentation
and tests.

## Findings

### M11-1 PRINCIPLE: under decay a window's ridge is the stream's age, not the window's (rule 5's 32nd exception)
`crates/rheon-core/src/ewcov.rs:36-56` (`window_precision_scale`), `:886-892` (`commit_scalars`), `:1587`;
`ewcov/diag.rs:436`, `:469`; `ewclass.rs:1022` (`class_ridge`), `:3802` (the test).

What is wrong. `commit_scalars` sets `s = 1` at an accumulator's first row and multiplies it by `a = λW/W'` after, and
`decay()` multiplies `W` by `λ` and leaves `s`. So `s·W = w_1 · Π λ` over every row since the first: the prior in sum
form is one row of the first row's weight, decayed by the whole stream. `window_precision_scale` gives the window
`s·W / W_R`, which keeps that product: the window's ridge is `prior · w_1 · λ^(rows since the stream began) / W_R`.
The comment and the exception both give the criterion a window is held to, "a model of the window's rows", and say it
is met "with no decay". With decay it is not: a fresh model fed the window's rows has `prior · λ^(rows since the
window's first row of the class) / W_R`. The windowed ridge is smaller by `λ^(stream age − window age)` and tends to 0
as the stream runs, so the output of a windowed model depends on how long the stream ran before the window.

Failure (*replica*, `window_ridge_decay.py`: the repo test's stream shape, `full`, two classes, `k = 2`, window of 6
rows, `precision_prior = 1`, 400 rows):

| `half_life` | fresh model on the window's 6 rows | windowed model |
|---|---|---|
| inf | p = [0.467, 0.533], ridge 0.333 | the same |
| 200 | p = [0.466, 0.534], ridge 0.331 | p = [0.408, 0.592], ridge 0.084 |
| 50 | p = [0.463, 0.537], ridge 0.324 | p = [1.000, 0.000], ridge 0.0014 |
| 10 | p = [0.448, 0.552], ridge 0.288 | p = [1.000, 0.000], ridge 4e-13 |

This is COV-3's own failure ("read 0.99 for a class a model of the window's rows reads at 0.50"), back under a
half-life of 50 after 400 rows, and worse with every row. A class with fewer rows in the window than features then has
a singular matrix and no ridge: `solve_failures` and null rows. `ew_cov`'s windowed `mahal`, `partial_corr` and
`loglik` take the same ridge.

First principles. A hard window's fit is a function of the window's rows; the prior is "one row at the start that
decays as the rows do", and for a window the start is the window's. The decay product over the window is already in
hand where the window is cut (`f`, the factor `truncated_into` carries the snapshot forward by).

Fix. Give the window the prior's sum-form weight over the window alone: `prior · f / W_R` with `f` the decay from the
cut to now (a unit row at the window's start; it is the fresh model's ridge at unit weights without decay, as today),
in `set_window_of` for `EwCov` and `EwCovDiag`. Extend `a_window_reads_the_ridge_its_own_rows_give` to
`Halflife(50)` and `Halflife(10)` and to a first row of weight other than 1; it moves windowed `ew_class.p_*`,
`ew_cov.mahal*`, `partial_corr*`, `loglik` under decay, so it is a further line under exception 32.

### M11-2 PRINCIPLE: in `ewm_moments` a null in one column drops the row from every term, and a row lag pairs across it
`crates/rheon-polars/src/stream.rs:1530` (`accepts`), `:2403`, `:4321-4346` (`if !plan.accept { … continue; }`);
`crates/rheon-core/src/model.rs:711-722` (`refused_step`); `crates/rheon-core/src/ewm_moments.rs:1281-1312`
(the per-group weight), `:1346-1356` (`partner`); `python/rheon/_spec_moments.py:172` ("A term is computed over the
rows at which every one of its legs has a value"); `docs/MODELS.md:98` ("a lag ... counts learned rows").

What is wrong. The core keeps one summary per set of legs and gives a group weight 0 on a row where one of its legs
has no value (`w_g`), and it pushes the row's value, NaN included, into the lag buffer, so a missing value breaks a
pair. Neither is reachable from a spec. The stream accepts a row only if every feature of the spec is usable, and a
row it does not accept never reaches the model; `step` itself turns a row with any unusable `x` into a row of weight
0. So (a) a term over column `a` loses every row at which some other term's column `b` is null, and (b) the skipped
row is not in the lag buffer, so `x@1` pairs each learned row with the last learned row, whatever lies between.

Failure (*simulation*, `lag_over_skipped.py`). `terms={"ac1": {"ar": 1, "ar@1": 1}, "skew": {"g": 3}}`,
`kind="standardized"`, `ar` an AR(1) at 0.6 with no nulls, `g` null on half the rows at random: `ac1` tends to
`(1 − q)φ / (1 − qφ) = 0.4286` (0.4285 over 200,000 rows), not 0.60; pairs of adjacent rows that both have a value,
what pandas' `shift` and statsmodels' `missing="conservative"` give, read 0.597. The same spec without the `skew`
term reads 0.60. A null in `ar` itself does the same to a one-column spec.

First principles. A term is a statistic of its own legs: another term's column should not enter it, and the docstring
says so. A lag of `k` rows is a distance in the stream; a missing value should leave no pair, not shorten the
distance. The core already does both.

Fix. Hand `ewm_moments` every row of usable weight, unusable features as NaN (as `audit` is handed every row), and
let `learn_admitted` decide per group; a row with every leg missing still counts in the row lag. If the uniform rule
(an unusable row is no row, for every model) is to stand instead, say it in the docstring in place of line 172's
sentence, and state that a row lag then spans skipped rows. Either way add the bank test (M11-11b). `ew_cov`'s `lags`
and `marginal`'s lags pair across skipped rows by the same rule: a pointer for X1 and P4.

### M11-3 PRINCIPLE: `tied` with `shrinkage` shrinks each class at its own size, then pools
`crates/rheon-core/src/ewclass.rs:1031-1054` (`shrunk_class`), `:1193-1250` (the pooled matrix);
`python/rheon/_spec_class.py:145`.

What is wrong. Under `tied` the model's one matrix is `Σ_c π_c C_c`. The code shrinks each `C_c` at the intensity its
own Kish size gives and pools the results, which is scikit-learn's `_class_cov`, and the tests hold it to that. But
Ledoit and Wolf's and OAS's intensities minimise the squared error of the matrix being shrunk at its own sample
size; the matrix `tied` uses has the pooled rows behind it, so each class is shrunk about `C` times too hard.

Evidence (*simulation*, `tied_shrink.py`, 200 draws each, squared Frobenius error to the true common covariance):

| | each class, then pool (now) | pool, then shrink once |
|---|---|---|
| OAS, p=10, 3 classes of 20 | 3.51 (s = 0.48) | 2.45 (s = 0.22) |
| OAS, p=10, 5 classes of 15 | 4.14 (s = 0.56) | 2.18 (s = 0.19) |
| OAS, p=20, 4 classes of 30 | 6.90 (s = 0.51) | 4.35 (s = 0.21) |
| Ledoit-Wolf, p=10, 5 classes of 15 | 3.66 (s = 0.50) | 2.25 (s = 0.18) |
| Ledoit-Wolf, p=5, 2 classes of 50 | 0.60 (s = 0.19) | 0.53 (s = 0.10) |

First principles. Estimate the intensity for the matrix the model uses. The state has what it needs: the pooled
co-moments, the pooled Kish size `(Σ W_c)² / Σ Q_c`, and for Ledoit and Wolf's the pooled fourth moment
`Σ π_c F_c` (each class's is about its own mean, as the pooled residuals are).

Fix. Under `tied`, form the pooled matrix, then one intensity and one shrink; hold it to scikit-learn's `OAS` and
`LedoitWolf` on the class-centred rows (`assume_centered=True`) in place of `LinearDiscriminantAnalysis
(covariance_estimator=)`. `full` is right as it is. It moves `ew_class.p_*` under `tied` with shrinkage, a feature not
yet released.

### M11-4 BUG: `rcov`'s kernel still refuses a block by `n < 2m`, which the fused return made the wrong condition
`crates/rheon-core/src/rcov.rs:1065` (`if self.n < 2 * m || (self.emitted == 0 && !closes && !fuses)`), `:1056-1058`
(the comment "`n >= 2m` is exactly a full tail").

What is wrong. Since COV-5 a stretch of `2m − 1` returns has one jittered return. `estimate` computes `fuses` and
then returns `short(0)` on the first clause whenever the block's returns number fewer than `2m`, so the second
clause's `!fuses` is never reached for a block that is one such stretch. `self.n` counts the block's returns over
every stretch, so the clause is not a statement about any stretch either.

Failure. `jitter = 2`. A block of one stretch of 3 returns: `fuses` is true, `n = 3 < 4`, the estimate is null and
`n` reads 0. Add a break and one more return (a stretch of 1, which has no jittered return): now `n = 4`,
`emitted = 1`, and the block reports the first stretch's fused return. A return that contributes nothing turns the
block's estimate from null to a value. The docstring's "a stretch of one fewer closes with the one jittered return"
does not hold for a block that is that stretch.

First principles (552). The condition is "the block has a jittered return", which the second clause states; `n < 2m`
is the row count that stood for it before a stretch of `2m − 1` had one.

Fix. Drop `self.n < 2 * m ||` and correct the comment above it; test a one-stretch block at `2m − 2`, `2m − 1` and
`2m` returns (M11-11d).

### M11-5 PRINCIPLE: `ewm_moments` computes why each term is withheld and the bank reports none of it
`crates/rheon-core/src/ewm_moments.rs:805-846` (`Withheld`, nine reasons), `:1692-1709` (`read_into` maps every `Err`
to NaN); `crates/rheon-polars/src/bank/fields.rs:1800-1830` (terms, `se_*`, `weight_sum`; no reason);
`crates/rheon-core/src/lib.rs:252` (`Withheld` exported, used by nothing outside the core); `docs/OUTPUTS.md:454-470`.

What is wrong. A term can be null on a row for zero spread, no lagged pair, an unbiased form whose weights identify
nothing (three reasons), a moment past a double's range, or a standard error that keeps no digit. The row's
`withheld_reason` is the stream's enum and is null in each of these cases ("where nothing was withheld"). The
library's rule is to withhold with a reason; `dist_fit` writes its own (`DistWithheld`, interleaved per target), and
`pca` has `not_separated`.

Failure. `rp.spec.ewm_moments("m", terms={"k": {"x": 4}}, kind="standardized", bias=False)`: `k` is null on the
first three learned rows (the determinant at `r_2 = 1/3` is 0) and on a column that goes constant, with
`withheld_reason` null on all of them; the user cannot tell "too few rows for the unbiased form" from "the column has
no spread" from "overflowed".

Fix. A `<term>_withheld` enum beside each term (the nine words), as `dist_fit` writes its reasons; or, at the least,
the row's `withheld_reason` set where every term shares one. Then `se_of` should give a lagged group
`NoLaggedPair` where it now gives `NoWeight` (`ewm_moments.rs:1907`), as `gate` does for the term.

### M11-6 PRINCIPLE: under `shrinkage`, `ew_cov`'s `raw_cov` and `lag_corr` read the shrunk matrix, against their definitions
`crates/rheon-core/src/ewcov.rs:3382-3390` and `:3460-3468` (`RawCov` reads `cov.raw(i, j)` of the shrunk copy),
`:3395-3406` and `:3505-3516` (`LagCorr` divides the unshrunk lagged co-moments by the shrunk standard deviations),
`:2945-2948` (`loglik()` reads the unshrunk view where `mahal()` at `:2893` shrinks); `python/rheon/_spec.py:3230-3232`,
`:3352-3353`, `:3485`; `ewcov/shrink_tests.rs:40-49` (`ALL` has neither `RawCov`, `Loglik` nor `LagCorr`).

What is wrong. `predict_into` hands `read_into` the shrunk copy for every statistic. So `raw_cov_ij` is
`(1 − s) C_ij + s T_ij + m_i m_j`, which is not the `E_w[x_i x_j]` both the parameter text and the Output text give
it as (`ModelBank.gram` returns the unshrunk one), and `lag_corr` is an unshrunk `C_l[a,b]` over shrunk
`√(C_s[a,a] C_s[b,b])`, neither the sample lag correlation nor a shrunk one. The docstring lists what reads the
shrunk matrix twice and differently: the parameter text names `var`, `std`, `cov`, `corr`, `partial_corr`, `mahal`
and the components; the update text says "every second moment above", which takes in `raw_cov` and `loglik`. The
emitted `loglik` is shrunk; the public accessor `EwCovModel::loglik` is not.

Failure. `ew_cov(stats=["raw_cov", "var"], shrinkage=0.5, bias=True)` on two columns of variance 1 and 9:
`raw_cov_x0_x0 − mean_x0²` reads 3, the shrunk variance, where the weighted mean of `x0²` less the squared mean is 1.

First principles. `raw_cov` is a summary of the data (a regression is fitted from it); shrinkage is a property of an
estimate of the covariance. `lag_corr` has no shrunk lagged matrix beside it, so it should be the plain ratio.
`loglik` is a function of the regularized covariance, so it reads the shrunk one, as `mahal` does.

Fix. Read `raw_cov` and `lag_corr`'s denominators from the unshrunk view; shrink in the `loglik` accessor; name the
exact list once in the docstring and the CHANGELOG entry; add the three statistics to
`every_second_moment_reads_the_shrunk_matrix` (M11-11c).

### M11-7 DOC: `se_<term>` assumes independent rows, and nothing says so
`python/rheon/_spec_moments.py:111-112`, `:233-236`; `crates/rheon-core/src/ewm_moments.rs:176-186`;
`docs/OUTPUTS.md` (`se_var` row).

What is wrong. `sqrt(r_2 · E[IF²])` is the delta-method error for independent rows. The docstring states independence
for the unbiased forms and not for the standard error, and its own example is an AR(1) with a lagged term.

Evidence (*simulation*, `se_dependence.py`, AR(1) at 0.6, 4,000 rows, 600 draws): the lag-1 autocorrelation's spread
is 0.01175 against a mean `se` of 0.01012 (Bartlett's 0.01265), and the mean's spread is 1.97 times its `se`
(`√((1+φ)/(1−φ)) = 2`).

Fix. One sentence in the docstring, the module docs and OUTPUTS: the error is for rows drawn independently, and on a
serially dependent stream it is too small, by `√((1+φ)/(1−φ))` for the mean of an AR(1). (A long-run variance over
the influence values would be the principled extension; it needs lagged products of `IF`, new state, so it is a
feature to raise, not a fix.)

### M11-8 BUG (low): a term past order 1000 is NaN for good, and the module docs describe a fallback the code does not have
`crates/rheon-core/src/ewm_moments/layout.rs:208-212` (`MAX_HELD_ORDER`), `:290-304` (`held`, `finite`),
`:550-569` (`row_at_scale`); `crates/rheon-core/src/ewm_moments.rs:93-96`, `:703-777` (`validate_term`, no cap);
`python/rheon/_spec_moments.py:89` ("No order is capped").

What is wrong. The scale's checks cover moments to order 1000. Past about 1030 the binomial coefficients themselves
are `inf` (`C(1030, 515) > 2^1024`), every row's update is `inf · 0` or `inf − inf`, and the moment is NaN from its
second row for ever, whatever the data (*replica*, `high_order.py`: order 1040 on deviations below 1 is NaN after
four rows; order 1000 is finite). The module docs say such a row "is learned as a row with no value is, the decay
alone"; `row_at_scale` has no such branch. Under `emit_se` the limit is half that: `{"x": 600}` keeps `c_1200`, and
`se_x` reads "the standard error keeps no digit" on every row.

Failure. `terms={"t": {"x": 1040}}` (8 KB of state, under the cap) builds and is null on every row with the reason
"the moment overflowed a double", on data of spread 0.2.

Fix. Refuse at `validate` an order above `MAX_HELD_ORDER` (twice the order under `emit_se`), naming the term, and
remove the sentence at `ewm_moments.rs:93-96`; say the cap in the docstring where it says none exists.

### M11-9 BUG (low, core API only): a windowed `ewm_moments` does not decay its weight over rows of weight 0
`crates/rheon-core/src/ewm_moments.rs:1323-1333` (`zero_row`: `r.pending *= lam`), `:1111-1117` (`n_eff`),
`:1692-1702` (`read_into` returns the window's `weight.w`); module docs `:67-74`.

What is wrong. Without a window a row of weight 0 decays `W` at once (`w_sum *= lam`), as the module docs say and as
`a_zero_weight_row_decays_as_ew_cov_and_counts_in_no_row_span` holds to `EwCov`. Under a window the decay is parked
in `pending` and applied to the next learned row's entry, so until that row the emitted weight and the `min_weight`
gate read the undecayed weight. The moments are ratios and do not move. The stream never steps a row of weight 0
(rule 9 as revised 2026-11-21), so no bank output is affected; a direct user of the core sees two behaviours.

Failure. `Halflife(4)`, `window_rows = 8`: one row of weight 1, then a row of weight 0 at `d_clock = 4`: `n_eff()`
reads 1.0 windowed and 0.5 unwindowed.

Fix. Multiply the window's weight by `pending` where it is read (`read_into`, `n_eff`), or, since rule 9 now says a
row of weight 0 is in no clock, take no decay on it in either form and correct `:67-74`. Add decay to the windowed
modes of the contract test (M11-11a).

### M11-15 BUG (low; M9's pointer, confirmed): a target's `Σw²` is kept plain, so its Kish size is lost at weights whose squares leave the doubles
`crates/rheon-core/src/ewcov.rs:1724` (`q: Vec<f64>`), `:1763-1769` (`n_kish`: `(q > 0.0).then_some(w * w / q)`),
`:1786` (`learn`: `lam * lam * q + w * w`), `:1916` (`age`: `q *= lam * lam`), and `decayed` / `truncated` beside
them; readers `crates/rheon-core/src/ar.rs:517`, `vector_ar.rs:652`, `vector_ar/reads.rs:170`, `ewridge.rs:3448`.

What is wrong. REG-12 moved `EwCov::q_sum` to `sqsum::KishSum`, a sum beside a power of two of its own, because
`w²` is 0 below `2^-537` (about `1.5e-162`) and subnormal below `2^-511`. `TargetMoments`, in the same file, still
squares the weight in the doubles (line 1786 is unchanged context in the hunk that changed the line above it). So a
target's own Kish size is `None` at weights where the Gram's is exact, and `ar`, `vector_ar` and `ewridge` under
`target_gaps="pairwise"` read the target's.

Failure. Every weight `1e-200` (the stream `ewridge_tiny_weights`, `rls_tiny_weights` and `sgd_tiny_weights` freeze):
`q[t]` is 0 on every row, `n_kish` is `None` for good. `ar` under `select` chooses no order (`ar.rs:517` returns
false), `vector_ar`'s `refresh` reads nothing (identification, tests and coefficient variances all withheld), and
`ewridge("pairwise")` reports no per-target size, while the same rows at weight 1 give all three. Between `2^-537`
and `2^-511` the square is a subnormal and the size is silently coarse (at `1e-161` a square is about 20 units of
the last place). The decay-only step (`age`, a target absent across 538 half-lives) zeroes `q` beside a weight of
`1e-162`, COV-4's case; there the next present row restores a size of 1, so it is withheld only in between.

First principles. Kish's size is the same at every scale of the weights; the fix REG-12 gave the Gram's sum is the
answer for the target's.

Fix. Keep each target's sum as a `KishSum` (`sqsum::add` in `learn` and `age`, `sqsum::count` in `n_kish`, the
scale carried through `decayed`, `write_decayed` and `truncated`), the exponents a trailing vector written only
where one is not 0, so a state at ordinary weights keeps its bytes. Test both sides of `2^-511` and `2^-537`
against the unit-weight stream, as `kish_size_holds_at_weights_too_small_to_square` does for `EwCov`, and add `ar`
and `vector_ar` to the tiny-weights fixtures.

### M11-10 PRINCIPLE (low): `ewm_moments` builds its whole layout before it checks the cap, and the build is quadratic under `emit_se`
`crates/rheon-core/src/ewm_moments.rs:459-503` (`derive`: `need.push(idx_add(x, y))` for every pair of the support),
`layout.rs:74-88` (`Group::new` inserts `below(a)` for every `a` of `need`), `ewm_moments.rs:596`, `:634` (`derive`
runs in `state_bytes`, in `validate`, again in `new`, and again in `checked`, once a group).

What is wrong. The refusal "the state takes N bytes, over max_state_bytes" is reached only after the layout is
materialised, and under `emit_se` the work is `Π_j (Σ_{x,y ≤ a_j} (x + y + 1))` set insertions for a kept set of
`Π_j (2a_j + 1)`. For `{"a": 8, "b": 8, "c": 8}` that is `729³ = 3.9e8` insertions, each an allocation, for a state
of 4,913 doubles (39 KB, accepted), paid at the spec's check and twice more for every group built; a power typed as
`4000000000` allocates four billion indices before any refusal.

Fix. Before `derive`, bound the count from the powers alone (`Π (a_j + 1)`, or `Π (2a_j + 1)` under `emit_se`) and
refuse past the cap; in `derive` push only the support's maximal sums (`below` of the largest covers the rest), and
keep the layout the spec check built instead of deriving it again.

### M11-11 TEST: cases missing from the part
- (a) `crates/rheon-core/tests/model_contract/generated.rs:1845-1868`: both windowed modes of `ewm_moments` run at
  `Halflife(INFINITY)`, so the contract (the `n_eff` recursion, a saved state, a row of weight 0) is never held for a
  window under decay, which is where M11-9 lives. Give modes 1 and 2 a finite half-life.
- (b) No test feeds `ewm_moments` a null or non-finite feature through the bank (`tests/test_ewm_moments.py`,
  `test_second_opinion_ewm_moments_lags.py`): neither what a term over another column reads on that row nor what a
  row lag pairs across it (M11-2). Hold both to pandas' `shift` on the same frame.
- (c) `ewcov/shrink_tests.rs:40-49` and `tests/test_second_opinion_shrinkage.py` read `raw_cov`, `loglik` and
  `lag_corr` under no shrinkage only (M11-6).
- (d) `rcov.rs`'s `a_short_stretch_reads_the_same_backwards` counts fused returns over 40 stretches; no test reads a
  block that is one stretch of `2m − 2`, `2m − 1` and `2m` returns (M11-4), the threshold's two sides and the point.
- (e) `ewclass.rs:3802` and `tests/test_window_cadence.py:567` hold the windowed posterior at `half_life = inf` only,
  the second at a prior of `1e-12`: a window with decay and a prior that matters is held by nothing (M11-1).
- (f) `ewcov.rs:595` and `ewcov/diag.rs:95` (`at_moments`) leave `q_sum = Some(0)` beside a positive weight, the
  state COV-2 removed from `from_parts` (`moments_given_at_a_weight_have_no_kish_size` covers that one alone). `gmm`
  reads no Kish size today, so nothing is wrong yet; set it to unknown there too, or hold it by a test. Pointer for
  M19 and X3.

### M11-12 PRINCIPLE (low): `bias` is one switch for every term where `kind` is a table, and the refusal's remedy cannot be followed
`crates/rheon-polars/src/spec/moments.rs:338` (`bias.unwrap_or_else(...)` for every term),
`crates/rheon-core/src/ewm_moments.rs:770-774` ("Give bias=True for it"), `python/rheon/_spec_moments.py:49-50`.

`bias=False` on a spec with a term past order 4 is refused, and "it" cannot be given `bias=True` alone. An unbiased
skew beside a sixth moment needs two specs, two states and two passes over the lags. Take `bias` as a bool or a table
from a term's name to its bool, as `kind` is taken, and word the refusal for whichever was given.

### M11-13 DOC: smaller text against the code
- `CHANGELOG.md:583-584`: "`assume_centered=True` emits uncentered `raw_cov`" and "`emit_loglik=True` emits Gaussian
  log-likelihood" name two `ew_cov` parameters that do not exist; the statistics are `stats=["raw_cov", "loglik"]`.
- `CHANGELOG.md:1241`: `ewm_moments`' standard error "under `se=True`"; the parameter is `emit_se`, and line 179's
  "`rp.spec.ewm_moments(se -> emit_se)`" lists as a rename a name no release had.
- `crates/rheon-core/src/ewcov.rs:36-47`: "With no decay it is a fresh accumulator's scale on the window's rows"
  holds at a first row of weight 1 only: the scale carries the stream's first row's weight, not the window's
  (folds into M11-1's fix).
- `crates/rheon-core/src/rcov.rs:1056-1058`: the comment "`n >= 2m` is exactly a full tail" predates the fused
  return (M11-4).
- `crates/rheon-core/src/ewm_moments.rs:67-74`: "A row of weight 0 decays `W` ... on a clock its time passes"
  describes the core's `step` and reads as the model's behaviour, against rule 9 as revised and the builder's own
  docstring ("it is in no sum, no lag and no window"); say that the stream never steps such a row.
- `crates/rheon-core/src/ewm_moments.rs:590`: "Name at least one, such as a third central moment of order 3."

### M11-14 pointers (no finding in this part)
- `ewm_moments.rs:1346-1395` (`partner`, `lag_drops`) and `:1418` (`rows_with`) scan a clock lag's buffer from its
  newest row on every learned row, three times a row a buffer; the stamps are in order, so `partition_point` finds
  the same index. At the default cap a buffer holds about 10,900 rows. Not measured (no build): for the profiling
  pass after the release.
- `ewcov/diag.rs`: `EwCovDiag` keeps `q_sum` as a plain double where `EwCov` took `KishSum` (REG-12), so
  `ew_class("diag")` and a diagonal `gmm` lose Kish's size at weights near `1e-160` where `full` keeps it. X3.
- Row lags counting learned rows (M11-2) is one rule across `ew_cov`'s `lags`, `marginal`'s lags and `ewm_moments`:
  X1 and P4.

## Checked and found sound
- `ewm_moments`' row update and summary merge against Pébay's formulas, the reverse-order in-place update, order 2 as
  `EwDiag`'s expression, `r_k' = a^k r_k + b^k`, the first row (`a = 0`), a weight left at 0 (rule 9, no division).
- The cumulant recursion and `cumulant_poly` (`κ_4 = μ_4 − 3μ_2²`, `κ_5 = μ_5 − 10 μ_2 μ_3`).
- The four expectations behind the unbiased forms, exact by enumeration under unequal weights; `M_3`, `M_4`, `k_4`,
  `G_1` and `G_2 + 3` against scipy at equal weights; the `NO_DIGIT` conditions at 1, 2 and 3 equal rows
  (`unbiased_check.py`). No row count decides a withholding.
- The influence functions (central, standardized by the chain rule, raw, cumulant) and `se = sqrt(r_2 E[IF²])`; the
  textbook form at order 2.
- Lags: `partner` on rows and as-of on a clock with the tolerance from both sides; `lag_drops` never drops a row a
  later as-of point can reach; `clear_lags`; a pair weighed by its closing row.
- Windows: the ring, the eviction edge `(t − window, t]` on raw stamps, `prepare` / `read_stacks` / `rebuild_back`
  traced through first fill, a flip, a block change, a clock gap that skips blocks, `w = 1` and a window inside one
  block; every summary a function of the rows and `F`; `predict` (a clone) reads what `step` (the slide) reads; the
  stream always steps or `learn_at`s, so `F` moves the same way however rows are chunked.
- The scale: `fits`, `rise`, `fall`, the copy-and-retry, the merge at the larger scale, `unscale` by degree, `scalbn`
  from the `libm` crate (no platform math in the state). Reads use `powf` and `sqrt`; the state holds no libm result
  beyond the decay factor.
- 537: summaries, row lags and a row window fixed by the settings and checked at `validate`; clock lag buffers and a
  clock ring checked each row through `HeldCap` (warn at half, refuse at the cap); the stacks counted as working bytes.
- `spec/moments.rs`: ordered maps, `x@k` parsing with a feature named whole, kinds per term, Polars' default `bias`
  per statistic; duplicate output names are refused by the bank's `duplicate_field`.
- `ew_cov`: `loglik`'s formula and its shared factorization, `raw_cov` without shrinkage, `KishSum` wiring and
  `unbiased_factor` at a scale, `from_parts` with unknown `Q`, the PCA refresh while the scale is undefined (a
  condition, not a count), `mixing` / `learn_fourth` ahead of the update, the trailing-field serializers,
  `update_mean_only` / `update_cov_only`, `has_valid_weights`, the kept Mahalanobis working space.
- `ew_class`: `priors` (the log prior alone; the pooled matrix stays empirical), `reg_param` against scikit-learn
  1.9.1's `S²/n` form, `var_smoothing` as the law of total variance, the factor cache under shrinkage (invalidated by
  the one class that learns; all under a window), the diagonal jitter after the ridge fades,
  `target_n_eff_into` with the window's cut, the tail serializer and `restore`'s checks.
- `rcov`: `fused` is `mean(X_m..X_{2m−1}) − mean(X_0..X_{m−1})` in returns; the lead is emitted before the first
  interior return; the schema-71 load rule; the ring-depth checks on load; the stream-level PSD repair test.
- `window_moments::pair_corr`: the product's root where it is a normal double, the two roots apart otherwise.
- Docs: no plan, task or record reference in `_spec_moments.py`, `_spec_class.py`'s additions, or the MODELS and
  OUTPUTS rows read; the docstrings state the update equations.
