# REVIEW M19: `cluster` (kmeans, micro, gmm), `krls`, `streampca`, `robust`, `huber_refit`

Code at `rheon/main` 3d174eac1. Read: every changed line of `crates/rheon-core/src/cluster/{gmm,kmeans,micro,mod}.rs`,
`krls.rs`, `krls/{ald,window,kernel}.rs`, `streampca.rs`, `robust.rs` (diff), `robust/norms.rs`, `huber_refit.rs`
(diff); the wiring in `rheon-polars` (`spec/gmm.rs`, `spec/krls.rs`, `stream/model_cfgs.rs`, `stream/build.rs`,
`stream.rs`'s reasons, `stream/state_cap.rs`, `spec/diagnostics.rs`); the builders `_spec_cluster.py`, `_spec_krls.py`,
`_spec_pca.py`, `_spec_robust.py` (diff); the Rust and Python tests by name and the oracle tests in full; fixtures'
case list and held forms; MODELS, OUTPUTS and CHANGELOG entries. Evidence scripts and their output are in
`.claude/coord/584/M19-evidence/`. Nothing was built; the gmm numbers come from a numpy replay of the rules as read,
and are marked so.

## Verdict

`krls`'s linear algebra, `streampca`'s three recursions and gate, the redescending norms and `kmeans`' and `micro`'s
changes are correct as written and well held by third-party oracles; I found no arithmetic error in them. The part's
weak point is `gmm`'s start. It is tested only on two features, and from about five features up the rule that keeps
the best of the warm and the seeded fit by in-sample likelihood prefers the likelihood's singularity, so the start
loses doublings it cannot afford: at the default `max_state_bytes` a replay never starts on three or four clusters four
spreads apart in ten features. Around it the buffer's bound is not checked against what the start needs, is not tried
at its last rows, and is final. Second: a span refit (`huber`, `quantile`, and `sgd`'s shares the buffer) keeps one
run for each row that only ages a target, so a sparse target on an irregular clock refuses the whole run, where the
count refit gives up gracefully. Third, two concept gaps: `krls` has no answer to the features' scale (its default
`gamma` degenerates to the mean at a scale of 1e-3 or 1e3, measured) nor to a full dictionary under decay, and
`pca`'s gate holds its 1% level only for normal rows (4.6% at t(8), 13 to 17% at t(5), measured). The 552 and 537
lenses each turn up items: `huber_refit_rows`' 500, the span refit's `k` rows, `gmm`'s uncapped fixed state and
missing 64 MiB ceiling, `kmeans`' 256 MiB span warm-up with no setting.

Counts: BUG 3, PRINCIPLE 8, TEST 3, DOC 3, USER 0.

## Findings

### M19-1 (BUG) `gmm`'s start ranks fits by in-sample likelihood, singular fits included, and warm-starts from them

`crates/rheon-core/src/cluster/gmm.rs:1003-1027` (`best_fit`: `keep` at 1010-1015, the warm start at 1016-1020),
`:696-705` (`try_start` stores every fit as the next try's warm start before `identified` is read at 712).

A component holding fewer rows than it has dimensions has a covariance of deficient rank, floored by `reg_covar =
1e-6`, and a log-density about `6.9` nats higher for each missing dimension on each of its rows. `best_fit` keeps
whichever of the warm fit and the seeded fit has the larger mean log-likelihood, so the pinned fit wins; it is stored
as `last_fit` although `identified` refuses it, and the next try's EM starts from it and keeps the pin. The held-out
test (the fix for seed 11 in two features) only stops such a fit from starting; it does not stop it from being
carried.

Scenario (numpy replay of `try_start`, `best_fit`, `em`, `kmeanspp`, `identified` at unit weights, `full`, the
defaults; `gmm_start_sim.py`, `gmm_start_debug.py`): ten features, three clusters four spreads apart, 2,978 rows fit
the default buffer. The try at 64 rows carries a fit with Kish counts `[47, 10, 7]`; the tries at 128, 256 and 512
carry the same two pinned components (`[495, 10, 7]` at 512, BIC against two components −270). A sound fit first
appears at 2,048 rows (`[755, 683, 696]`), where the held-out test reads the last try's pinned fit (−119 against
+10) and the next try, at 4,096, is past the buffer: `above_max_state_bytes`, for good. Over six seeds 4 of 6 never
start with three clusters and 6 of 6 with four; in two features at six spreads apart every seed starts by 128 rows, and two features are all the
tests run. The replay is not the Rust build (numpy's generator, not `SplitMix64`), so the rows are indicative; the mechanism
is the code's.

First principles: a likelihood is unbounded at a component that its rows do not identify, so it cannot rank a fit
that fails condition 1 against one that passes it. Fix: in `best_fit` rank by (identified, likelihood), and hand the
next try a warm start only from an identified fit; write the Rust test first (ten features, three components, the
default cap, expect a start) and report if it passes today. In the replay this change alone starts 4 of 6 seeds at
three clusters (`gmm_start_fix.py`); the rest is M19-3.

### M19-2 (BUG) A span refit keeps a run for every row that only ages a target, so a sparse target refuses the run

`crates/rheon-core/src/huber_refit.rs:605-617` (`age_bytes`), `:619-648` (`age`: under `OPEN` the give-up at
`REFIT_RUNS_PER_ROW · cap` never fires), `:654-663` (`span_due`); `crates/rheon-core/src/robust.rs:1951-1996`
(`span_row_delta`), `:2039-2063` (`buffer_row`, the only caller of `span_due`), `:3058-3083` (the cap). `sgd`'s span
refit uses the same buffer.

Under `huber_refit_rows` a target that goes quiet gives its refit up after four ageing runs a learned row, "so a
buffer is bounded however sparse its target" (`huber_refit.rs:21-24`). Under `huber_refit_span` nothing gives up: a
row with the target null adds a 32-byte run unless it repeats the last run's factors to the bit, and the span is
looked at only on a learned row. Scenario: `huber(huber_refit_span="1d", half_life="2h")` on a clock of irregular
stamps, five features, a target labelled on one row in a hundred. After the target's first learned row, each
unlabelled row has its own decay factor and adds 32 bytes; 8,187 of them reach the default 256 KB and the bank stops
the run with an error, although the learned rows themselves (120 bytes each) would have fitted a hundred times over.
A target that is never labelled again after its first row does the same with no refit ever due.

First principles: what the replay needs between two learned rows is the decay across the gap, one pair of factors,
so a span's buffer should grow with its learned rows and not with the rows between them; and a span is a statement
about the clock, so it closes on the first row whose stamp is past it, learned or not. Fix: fold consecutive ageing
rows into the open run's product (taken in stream order, so the replay stays a function of the rows), and at an
ageing row past the span run the refit if the buffer holds its least rows, else give it up as the count refit does.

### M19-3 (PRINCIPLE, lenses 6 and 7) `gmm`'s buffer: no check that the start can fit, no try at its last rows, and a bound that is final

`gmm.rs:677-689` (`learn_read`), `:163-226` (`GmmCfg::check`), `:1102-1133` (`identified`),
`python/rheon/_spec_cluster.py` (`gmm`, *The start* and `max_state_bytes`).

1. Condition 1 needs each component's Kish count above `k + k(k+1)/2` under `full`, and BIC charges `(1 + k +
   k(k+1)/2) ln n` for the last component. The default buffer holds `32768 / (k + 1)` rows. At 20 features and two
   components six spreads apart, BIC needs about 1,930 rows (`2n · 0.46 ≥ 231 ln n + 10`), the buffer holds 1,560 and
   the replay never starts on 6 of 6 seeds; at 50 features condition 1 needs 2,652 rows and the buffer holds 642, so
   the spec cannot start whatever its data. The builder accepts both and the run reports nulls. Fix: at `check`,
   refuse a buffer whose rows cannot pass condition 1 (`rows ≤ K · need`), naming the `max_state_bytes` that can; on
   the row clock under a decay, refuse likewise where Kish's ceiling `(1 + λ)/(1 − λ)` cannot pass it; and give the
   docstring the rows the start needs as `k` grows in place of the two-feature figure alone.
2. Tries fall at 1, 2, 4, ... rows, so the rows between the last power of two and the bound are buffered and never
   fitted: 2,730 of 10,922 at two features. Fix: try once more on the row that fills the buffer.
3. `OverCap` is final, under a decay too, where the buffer's old rows weigh nothing and `n` (line 667) goes on
   growing, so the restart at line 656 never comes. A stream that becomes a mixture after its first 11,000 rows is
   never fitted. First principles: under a decay a row whose weight is below the rounding of the buffer's total is
   in no sum, so it can leave the buffer; the buffer then holds a bounded stretch of the clock and the start keeps
   being tried. Without a decay, keeping the newest rows (a ring) and trying on a schedule of new weight is the same
   rule. Either is a layout change inside unreleased schema 72.

### M19-4 (PRINCIPLE) `krls` has no answer to the features' scale: the default `gamma` gives the mean at 1e-3 and at 1e3

`crates/rheon-core/src/krls.rs:161-168` (`gamma` defaults to `1 / n_features`), `krls/ald.rs:352-354` (admission),
`python/rheon/_spec_krls.py` (`features`, `gamma`).

`1 / n_features` is scikit-learn's default and presumes features of unit spread, which a pipeline's `StandardScaler`
gives there. Here nothing does, and the docstring asks only for "comparable scales". Measured with the admission
rule written out (`krls_scale.py`: `y = sin(x0) + 0.5 x1²`, 400 rows, defaults): at unit scale 53 atoms and a
held-out R² of 1.000; with both features times 1e-3, one atom and R² −0.01 (every kernel value is 1, no row passes
`ald_threshold`); times 1e3, 100 atoms and R² −0.00 (every kernel value is 0, each of the first 100 rows is an
atom, no later row is near one). Both are silent: `pred` is a number, `withheld_reason` null. Returns and prices are
the two cases.

First principles: a kernel's length scale is a statement in the features' units, so a default has to come from the
data, as `kmeans`, `ewridge` and `sgd` take theirs under `standardize`. The dictionary fixes the kernel once it holds
an atom, so the scales must be set before the first admission and held: learn rows into each feature's variance
until its relative error at Kish's count is small (the condition, not a row count), withhold with a reason until
then, then freeze the scales in the state. At the least, say in the docstring that `gamma` should be about `1 / (k ·
var)`, and that `n_atoms` at 1 or at `max_atoms` with a flat fit is this failure.

### M19-5 (PRINCIPLE) Under a decay the ALD dictionary never frees an atom, and total forgetting keeps it

`krls/ald.rs:327-525` (`learn`: an atom is only ever appended), `:420-426` (`eff_lam`), `krls.rs:788-829`.

With a finite half-life the sums `S`, `c` forget and the dictionary does not. Once it holds `max_atoms` (100 by
default) no row is admitted, so a stream that drifts into a region with no atom is fitted there by its projection on
the old atoms: under an RBF kernel `z ≈ 0` and the prediction is the intercept. Decay is asked for because the
stream moves, and this is the case where the model stops learning. A gap that takes `lam · W` to 0 leaves `S = w ψ
ψᵀ` fresh but the old dictionary whole, where `gmm` (`gmm.rs:652-666`) and `robust` forget everything, so a model
after such a gap is not the model a fresh one would be on the same rows.

First principles: the dictionary is part of what the rows taught, so it decays with them. Fix: when the history is
forgotten (the `gaps::decay_into` rule) clear the dictionary with the sums; and under a decay, when a row passes the
ALD test with the dictionary full, drop the atom whose decayed evidence `S_jj` is least (or the oldest, which is row
0 of `L_D` and the same Givens move `window.rs:138-190` already makes) and admit the row. Until then, state the
limit in the docstring and count the rows refused admission for want of room beside `n_atoms`.

### M19-6 (PRINCIPLE) `pca`'s gate holds its 1% level for normal rows only

`crates/rheon-core/src/streampca.rs:625-650` (`separated`), the module docs at `:66-94`.

Anderson's statistic is chi-squared with 2 degrees of freedom when the rows are normal. For an elliptical law it is
`1 + κ` times that, `κ` a third of the excess kurtosis. Measured at a true tie on batch eigenvalues
(`svd_decay_and_tails.py`, 4,000 draws, `N` = 200 and 2,000): normal rows pass 9.21 on 1.1 to 1.3% of draws,
multivariate t(8) on 4.5 to 4.7% (the correction predicts 4.64%), t(5) on 13 to 17%. So on heavy-tailed columns a
component that is not identified is written on about one evaluation in six, and the gate is read on every row. The
same script shows the documented truncation effect at its size: 50 features, half-life 100, the kept neighbor's
variance 1.25 where the exact decayed covariance has 1.93, so component 1 passes (statistic 21.5) where the exact
eigenvalues read 2.5.

First principles: the test's reference law has to be the rows' own. Fix: keep one more sum a direction, the decayed
mean of `(e_j · d)⁴`, read `κ̂` from the kept directions' standardized fourth moments, and compare `statistic / (1 +
κ̂)` with 9.21 (Muirhead and Waternaux 1980); `q` more doubles of state. Hold it by the size of the gate at a tie
under t(5) rows, by scipy's draws.

### M19-7 (PRINCIPLE, lens 7) Three states the data or the shape sizes with no cap, or a cap no setting reaches

1. `gmm`: `max_state_bytes` bounds the buffer alone. The started components (`K` accumulators of `k²` under
   `full`), the two fits kept between tries (`last_fit`, `last_fewer`, `gmm.rs:427-430`, each `K · k²`) and the
   start's working space (`resp` and `logp`, `n × K` each, twice a try) are checked against nothing, and
   `MAX_COMPONENTS` is 65,536. `pca` and `krls` check their fixed bytes at the build. `GmmCfg::check`
   (`gmm.rs:211-217`) refuses only 0 and never calls `clock_span::check_max_state_bytes`, so `max_state_bytes =
   2**40` is taken where the constant's own doc says 64 MiB is every model's ceiling, and a try then runs batch EM
   over that buffer inside one row's step. Fix: the ceiling, and a build-time check of components plus fits against
   the cap as `StreamPcaCfg::validate` makes.
2. `kmeans(warm_span=)`: the rows of the span are held to 256 MiB a group (`kmeans.rs:682`, `:781-785`), a thousand
   times every other model's default and four times their ceiling, with the first warning at 128 MiB, and
   `takes_model_max_state_bytes` (`spec/diagnostics.rs:108-143`) leaves `kmeans` out, so `max_state_bytes` is
   refused as "does not apply". Five hundred groups of a day's ticks at 64 MiB each hold 32 GB without a warning.
   Fix: `kmeans` takes `max_state_bytes` for its span warm-up at the common default, as `hmm` and `bocpd` do.
3. `krls`: the accounted bytes start from `size_of::<Krls>()` (`krls.rs:171-173`), which counts the scratch vectors'
   headers and moves with any added field or compiler layout. A spec set to the `max_atoms` the refusal names
   ("Lower max_atoms to at most N") can be refused by the next release, and a state saved at the cap fails
   `has_shape` (`krls.rs:738`) as damaged. Fix: a constant for the header, so the cap's verdict is a function of the
   settings.

### M19-8 (PRINCIPLE, lens 6) `huber_refit_rows`' 500 and the span refit's `k` rows are counts where a condition exists

`huber_refit.rs:103-122` (`DEFAULT_REFIT_ROWS`, `default_refit_rows`), `robust.rs:2068-2074` (`span_refit_least`).
M6-9's pointer.

The constant's own measurement says the count is not the answer: at 20% one-sided outliers 200 rows left 18 of 40
streams more than 0.05 in slope from statsmodels, 500 left 10 and 1,000 left 3. So the default trades memory for a
failure rate of one stream in four on that case and would move again on another. The condition it stands for is
that the buffered rows determine the robust fit. `gmm`'s start already has the pattern: refit at each doubling of
the buffer and stop when the fit has stopped moving, here when no coefficient moved between two tries by more than
its own standard error at the newer try (the Huber sandwich the diagnostics already form), with `refit_budget` the
bound and a give-up at it. Easy streams then free their buffer early and captured ones keep it until the fit
settles. The cost is memory and passes on hard streams, to be measured beside today's before it lands. The switch
to off past 100 features is a cost rule and can stay, but it is silent: say so in the readiness warning that
`refit_given_up` already has.

`span_refit_least` lets a span close on `k` rows, which the refit interpolates: residuals at rounding, a scale near
`1e-16`, and every later row's Huber weight `δ s / |e|` near 0 until the MAD's sketch has taken about `k` more
residuals. Fix: the span closes when it has run and the refit's scale is identified, more rows than coefficients
and a residual scale above the rounding of the fitted values (`REFIT_ROUNDING`'s measure).

### M19-9 (BUG, low) `pca` and `gmm` load sums no stream writes

`streampca.rs:815-835` (`restore_owned` checks three lengths), `gmm.rs:1219-1273` (`has_shape`).

`pca` takes any `q_sum`, `vals` and `rows`: a NaN or negative `q_sum` gives Kish's count 0 or NaN and every
component is withheld for the rest of the run with `not_separated`; a `vals` entry of `inf` is skipped by
`separated`, and at the next row the rotation spreads its NaN to every row of the stack, so every direction is reset. `gmm` checks `n` and lengths, not that a component's weight is finite
and at least 0 (`EwCov::has_valid_weights` exists and is not called), nor the buffer's weights, nor `next_try ≥
1`. `krls` checks all of this (`ald.rs:557-581`, `window.rs:286-300`); M6-4 is the same class. Fix: finite,
non-negative weights and sums, unit or zero rows in `pca`, and `has_valid_weights` on each component. With it, set
`at_moments`' Kish sum to unknown (`ewcov.rs:595`, `ewcov/diag.rs:95`; M11-11(f)): `gmm` reads no Kish size from an
accumulator today (`Comps::mass` reads the weight alone), so nothing is wrong yet, and a later reader would get `W²
/ w²`.

### M19-10 (PRINCIPLE, low) Two of `gmm`'s conditions pass on a missing answer

`gmm.rs:721` (`fewer.is_none_or(...)`), `:735` (the held-out test runs only if the last `K − 1` fit exists),
`:1074-1098` (`em`).

Where the fit with `K − 1` components gives none, condition 2 is passed in sample and skipped out of sample, so `K`
starts with no evidence it beats `K − 1`; a missing fit is not evidence. And `em` returns the fit of its last
iteration at `max_iter` without saying it did not converge, so `max_iter = 1` starts from one EM step if two tries
happen to agree. Fix: no `K − 1` fit is `NotSeparated` (or one more seed is tried), and a fit that ran to `max_iter`
is `Moving`.

### M19-11 (PRINCIPLE, low) A redescending norm with no decay ignores a level shift for as long as its history

`robust.rs:1672-1690` (`row_update`), `:3241-3258` (the rejected row still enters the scale and the buffer),
`python/rheon/_spec_robust.py` (`norm`).

A row past the cut has weight 0, so after a shift larger than the cut every row is rejected until the scale has
grown to meet it. Under the MAD that is when the rows after the shift hold half the decayed weight: with `half_life
= inf` and a million rows behind, a million more. Huber's cut never gives 0 and adapts from the first row. The code's
choice (rejected rows feed the scale) is what makes recovery possible at all and is right. What is missing is the
statement and a default that fits it. Fix: the docstring says so and gives the four weight functions (it gives
only `ramsay`'s); consider refusing a redescending norm beside `half_life = inf` unless `huber_scale_half_life` is
finite, since that pair has no way back in bounded time.

### M19-12 (DOC) `kmeans`' `inertia` is prequential, in the active metric, and named as scikit-learn's

`kmeans.rs:509-517`, `:956-990`, `_spec_cluster.py:79-82`.

`inertia` sums each row's squared distance to the nearest center as the centers stood before that row. That equals
`-KMeans.score(X, sample_weight=w)` only with fixed `centers`, no decay and `standardize=False`; while centers
learn it is above the inertia against the final centers, and under `standardize` it is in a metric that moves. The
value is the honest out-of-sample one. Fix: the docstring states the three conditions for the equality and names the
learning case a prequential sum.

### M19-13 (TEST) `gmm` is tested in two features only, and three of its start's five thresholds on neither side

`crates/rheon-core/src/cluster/gmm_tests.rs`, `tests/test_gmm.py`, `tests/test_second_opinion_gmm.py`.

- Every stream is two features, two (once three) components, five or six spreads apart. No test has `k ≥ 3`, where
  `strictly_pd`, the triangle packing of `coefficients` and M19-1 live, nor overlapping components.
- Both sides are held for the held-out margin alone. Condition 1's two parts (`eff > need`, covariance above
  `reg_covar`), the in-sample BIC margin and condition 3's `3p/n` have no test on either side.
- The restart after total decay (`gmm.rs:652-666`), unequal weights in the start (the Kish sizes), and `spherical`
  and `tied` under a decay (the longhand test runs `full` and `diag`; `tied`'s read is the one with a cancellation
  to avoid) are not run.
- The Rust oracle for the online fit is `best_fit`, the model's own EM and scorer; the read's oracle is a 2 × 2
  inverse by hand. scikit-learn computes both: `GaussianMixture` with the parameters set and `score_samples` /
  `predict_proba` for `loglik` and `p_<j>`.

### M19-14 (TEST) Fixtures: a missing form, and new forms no test holds non-empty

`crates/rheon-core/tests/cases/mod.rs`, `crates/rheon-core/tests/state_fixtures.rs:2573-2591`.

- `gmm` has `full`, `spherical`, `tied` and the buffer; no fixture holds `Comps::Diag`.
- `krls_decayed` runs on `Targets::Linear`, with no null target, so `pending_decay` (`ald.rs:199-203`, written only
  when not 1) is in no fixture.
- No held-non-empty assertion names any `Krls` or `StreamPca` field, `KMeans`' `inertia` or `cfg.centers`, or
  `Robust`'s `cfg.norm`; the files freeze the bytes, but the rule's second half (a test decodes each file and holds
  the new forms non-empty) is not applied to them, so a case edited to stop producing a form would still pass.

### M19-15 (TEST) Cases for the findings above

- M19-2: a span refit with a target labelled one row in a hundred on an irregular clock under a half-life, held to
  finish and to refit; and a target never labelled after its first row.
- M19-4: `krls` at feature scales 1e-3 and 1e3 against `KernelRidge` at the scale-matched `gamma`.
- M19-5: a decayed `krls` with a full dictionary whose features move to a new region, against `KernelRidge` on the
  decay-weighted recent rows.
- M19-6: the gate's size at a tie under t(5) rows.
- M19-8: a span that closes on exactly `k` rows.

### M19-16 (DOC) CHANGELOG and docstrings against the code

- `CHANGELOG.md` has no entry that adds `gmm`: only its renamed fields (`:138-147`) and the start's fix (`:1711`).
- `CHANGELOG.md:655-670` (`krls`): "exact Givens updates when `lam == 1` and `fit_intercept=False`"; the code
  rotates under both settings of the intercept (`ald.rs:450-468`, `:487-504`).
- `_spec_krls.py` (*The update*) and `docs/MODELS.md:2833`: "the upper Cholesky factor"; it is lower. The docstring
  writes `S = Σ w ψ ψᵀ` as exact and never says that a row learned before an atom joined has a 0 in that atom's
  coordinate (Engel's approximation, bounded by `√(ald_threshold · k(x, x))` a coordinate), which the Rust module
  docs do say; it does not say what a full dictionary does; `ald_threshold = 0` is floored at `1e-12`
  (`ald.rs:34`) and the docstring says "with `delta > 0`"; the sentence on the window's factor ("`W^{-1} (r I) +
  K_WW` (scaled as ... in weighted form ...)") says one thing three ways.
- `gmm.rs:1029-1031`: the start is called scikit-learn's `init_params="k-means++"`. scikit-learn 1.9.1 gives
  responsibility 1 to the `K` seed rows alone; here every row goes to its nearest seed, the better start. Say what
  it is.
- `gmm.rs:142-144`: `GmmCfg::new`'s doc line sits on `MAX_COMPONENTS`. `:641-643` ("A row of weight 0 decays the
  weights") reads as the model's behaviour in a stream, which hands it no such row (M11-13's class). `:468-470`:
  "once started it is the components' weight" does not hold after a row no component could score (`:669-672`).
- `robust/norms.rs:62-63`: "the standard 95%-efficiency Gaussian default ... under each norm". Computed
  (`norm_efficiency.py`): Huber, Tukey and Andrews 0.950, Hampel (2, 4, 8) 0.990, Ramsay 0.3 0.964.
- `_spec_cluster.py` (`gmm`): `reg_covar` is in the features' squared units, so a feature whose variance is below
  1e-6 (returns) can never pass condition 1 and the run reads `not_identified` throughout; the docstring gives the
  default as scikit-learn's and not this. *The start* gives start rows for two features only (M19-3), and
  *Forgetting* does not say that under a half-life the start has Kish's ceiling to pass.

### M19-17 (DOC) `krls`'s silent zero fit

`krls/ald.rs:271-294`: under a decay, if the factorization of `S + ridge·I` fails, `theta` stays at the zeros it was
cleared to and the prediction is the intercept, with no reason. A positive ridge makes that an overflow case only,
so it is a comment and a `not_identified` rather than a number, not a numerical risk.

## Checked and found sound

- `gmm`: the read (log-sum-exp about the largest term, so a far row has a finite read), the mean-form step against
  the M-step for all four types, `tied`'s identity `C − Σ π_j (μ_j − m)(μ_j − m)ᵀ` under decay and at the start,
  `spherical` as the mean of `k` variances, the fixed order, hard rules 2, 8 and 9, the restart rule, BIC with Kish's
  size, condition 3's `3p/(2n)` expectation (`p/n` out-of-sample loss from half the rows plus `p/(2n)` optimism).
- `kmeans`: the custom serializers' field counts (20 and 26; states are written named, so skipped trailing fields
  do not slide), `centers`/`learn` validation and restore, `split`'s CLUST-2 fix, the span warm-up through
  `start_due`, the cadences' clocks restarting at the seeding, the atomic cap refusal ahead of every mutation, the
  inertia's mean form with no division at a first zero-weight row.
- `micro`: `mean_weight`'s share form (neither term cancels), `unit()`'s guard, `Tp` unrounded with `ξ(∞) =
  beta_mu`, the restore's label count.
- `krls` ALD: whitened Nyström coordinates, the admission's extension of `L_D`, the zero padding of `L_s`, `u`,
  `ψ̄`, the Welford rank-one factor `W_old w / W_new` with and without decay, the deferred decay (`pending_decay`)
  against `w_target`'s ageing, `givens_rank1_update` on factor and right-hand side, the intercept `ȳ − ψ̄ᵀθ`, the
  restore's re-solve giving the live cache's bits.
- `krls` window: `K + r·diag(1/w)` is scikit-learn's weighted system, the intercept's saddle solution (`1ᵀα = 0`),
  `drop_oldest`'s compaction and positive rank-one update (its error leaves with the rows, so no drift), `push_row`'s
  Schur pivot, `n_eff` as the window's weight before the row, the atomic cap, `predict` trimming a clone.
- `krls` kernels: scikit-learn's forms and default `gamma`, `coef0 ≥ 0`, `libm::exp` and integer powers only.
- `streampca`: the mean-form covariance, the stacked SVD update, CCIPCA's `a b` coefficient (the deviation is from
  the old mean), Oja's rate and variances, the Hestenes rotation, Anderson's statistic and its 2 degrees of freedom,
  the rank rule `N > i + 1`, the unbiased factor `W²/(W² − Q)`, the first row and total forgetting (`a = 0`), sign
  continuity; truncated `svd` with no decay within 0.5% of the batch eigenvalues at 20 and 50 features
  (`svd_truncation.py`).
- `robust`: the four weight functions against `statsmodels.robust.norms`, the Huber warm start of a redescending
  refit and its all-rejected guard, rejected rows entering the scale and the buffer, `spread`/`spread_scale`
  (exception 29) through `band_scales_into` and the restore, `span_row_delta` agreeing with the step on which rows
  buffer, `held_bytes` against `per`, the custom `RobustCfg` serializer's counts.
- Reader-facing text: no plan, task or record reference in the four builders' docstrings or in the new error
  messages.

## Pointers for later parts

- X2: `kmeans`' `warm_rows` default of 500 and `BUF_CAP` 1,000; `huber_refit_rows` (M19-8); the redescending
  refit's warm stage of `REFIT_PASSES / 2` passes, which is not counted in `ran_to_cap`.
- X3: M19-7; `Isotonic`'s byte accounting if it also starts from `size_of`.
- P3: `takes_model_max_state_bytes` leaves out `kmeans` (M19-7.2).
- M20, M22: `krls` under `window_size` on the row clock keeps its own count (`krls.rs:587-612`) and ignores the
  handed stamp; a row `refused_step` turns into a zero-weight row is not counted by it, so its window and the
  stream's row clock can differ by such rows. Stated as `Isotonic`'s rule; check it there.
- X4: the missing `gmm` entry (M19-16).
