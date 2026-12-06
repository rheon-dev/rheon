# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses
[semantic versioning](https://semver.org/). From 1.0, a breaking change to the
stable API takes a major version, and a minor version may also correct numbers
that were wrong, or move their last bits within rounding (a sum in another
order, another kernel), each declared with its size. Before 1.0, the minor
version carried breaking changes, and any change to the numbers a model
returns.

**An entry that moves an output's numbers ends with `Moves:` and the
fields it moves**, each backticked as `model.field`: the model by its
builder's name, the field as the output names it, `*` and `?` as
wildcards. The rest of the entry is the reason, which says what moved the
numbers and by how much:

```text
- **`ewridge` adds its Gram in another order**, which moves its predictions
  and coefficients by at most 2 ulps. Moves: `ewridge.pred_*`, `ewridge.coef`.
```

On every push and pull request, CI compares every output field of a
workload that reaches every model with the newest release's, bit for bit,
on Linux, macOS and Windows (`scripts/compare_release.py`). It reads the
`Moves:` clauses of the entries above that release's section, and fails
on a field that moved, or went, that none of them names. A field or a
model that only the new build has is listed as an addition and passes. The
comparison runs no helper function, so a helper's move (`rheon.gram`,
`rp.eval`, `rheon.corr`, `rp.ops`) is stated in its entry as `Helpers move:` and the
functions or window operators, outside the `Moves:` grammar.

## [Unreleased]

### Fixed

- **`pca`'s gap test reads its rows' tails past `1e77`** (PLAN 680). The
  test that tells a component from its neighbors scales its critical value
  by `1 + kappa`, the rows' pooled standardized fourth moment along the
  kept directions, `Σ m4_j / (3 Σ l_j²)`. A fourth power passes the largest
  double from a deviation of about `1e77` along a direction, inside the
  inputs' range: `m4_j` was then held at the largest double and, once the
  variances' squares passed it too, the ratio read 0 and the factor 1, the
  normal rows' value, whatever the tails, on every method; the code's own
  comment said such rows withheld the gate. The `m4_j` are now kept at a
  power of two of their own, moved by an exact power of two before a step
  would leave the doubles (each projection of the row at most `2^200` and
  each moment at most `2^900` there) and back to 0 once they fit, and the
  ratio is read with its numerator and denominator taken by one power of
  two. Rows `2^260` and `2^328` times a t(10) stream read the factor of the
  stream itself, to the bit under `svd` and `oja`, and within `1e-12` under
  `ccipca`, whose own step takes its norm at the vector's largest entry
  there (2.1.0: 1 where the stream's is about 1.4); a row `1e30` times its
  neighbors, at `2^170`, moves the power and brings it home as the decay
  forgets it, every row's factor and gate the plain stream's to the bit.
  Ordinary streams are untouched: the plain step is the one 2.1.0 ran
  wherever its moments stayed inside the doubles. State: schema 73 (shared
  with the entries above); the power is written only when it is not 0, so
  every other state writes the bytes it did, and a 2.1.0 state loads at 0,
  its moments exactly; one whose moments were held at the largest double
  goes on from that moment, a tail as heavy as one can be written. Speed,
  arm64, release, best of 7 runs of 200,000 rows, interleaved with an
  identical-binary control (load 4-8): `ccipca` at `k = 3, 10` 128.1,
  184.3 ns a row before and 130.7, 185.3 after (control 127.7, 183.8);
  `svd` at `k = 10` 486.4 and 511.8 (control 486.6), but 504.9 and 496.4
  (control 504.2) with every function aligned to 64 bytes, so a layout
  effect: no change that holds across both layouts. Moves: `pca.*` after a
  row whose projection on a kept direction passes about `1e77`.

- **`ew_cov(shrinkage="ledoit_wolf")` and `pca(method="ccipca")` read
  rows past `1e77`** (PLAN 646; review 2026-12-05, THY-14). Inputs up to
  `1e100` are legal, but a fourth power of a deviation passes the largest
  double from about `1e77`. Ledoit and Wolf's fourth moment `F` (in
  `ew_cov` and `ew_class`) then became infinite or not a number for good,
  and the intensity read 0, silently, on every later row: after two rows at
  `±1e80` among 198 near 1 with no decay, 0 on every row where the
  definition, in exact rationals, gives 0.83 to 0.99. `F` and `E[|z|² z]`
  are now kept at a power of two of their own, moved by an exact power of
  two before a row would take a term past `2^702` (while `|d|²` and `tr C`
  are at most `2^300` and `F` at most `2^700` the step is the plain one)
  and back to 0 once they fit; the intensity is read from `C` at the same
  power, so it is the same at every scale: the exact definition to `1e-12`
  on that stream, and on rows `2^160` and `2^260` times an ordinary stream
  the bits of the ordinary one. A state whose `F` had already left the
  doubles restarts its fourth moments at the next row. `pca(method=
  "ccipca")`'s update is a variance times a unit vector, whose squared norm
  passed the largest double from variances of about `1e154`: every
  component was zeroed and withheld as `not_separated`, at scales of `1e77`
  and up. Where the plain `|v|²` is not finite or is 0, the norm is now taken
  at the vector's largest entry, `m √(Σ (v_i / m)²)`: rows `2^256` to `2^328`
  times an ordinary stream give its variances times `4^e` and its loadings
  to `1e-12`. (The gap test's tail factor read 1 at such scales, its
  fourth moments held at the largest double; the entry above reads it at
  every scale.)
  Ordinary streams are untouched: against 2.1.0, 90 streams (`ew_cov` with
  `ledoit_wolf`, weighted and not, `ew_class` with it, `pca` under `ccipca`
  and `svd`, at no decay, half-lives of 50 and 3, about 0, at `1e3`, and
  with two rows at `1e40`, `1e70` and `1e76`) give every output to the bit.
  State: schema 73 (shared with the entries above); the power of two is
  written only when it is not 0, so every other state writes the bytes it
  did and a 2.1.0 state loads at 0. Speed, arm64, release, best of 7 runs of
  200,000 rows, interleaved with an identical-binary control (load 5-7):
  `ledoit_wolf` at `p = 2, 5, 20` 69.1, 95.4, 301.9 ns a row before and
  68.3, 93.0, 306.0 after (control 68.3, 93.6, 301.6); `ccipca` at `k = 3,
  10` 120.4, 183.2 and 121.0, 182.3 (control 122.0, 182.3): no measurable
  change. Moves: `ew_cov.shrinkage`, `ew_cov.var_*`, `ew_cov.cov_*`,
  `ew_cov.corr_*`, `ew_class.*` under `shrinkage="ledoit_wolf"` after a
  row whose fourth power passes the largest double; `pca.*` under
  `method="ccipca"` at variances past about `1e154` or below about
  `1e-162`.

- **A `gmm` whose covariance no longer factorizes says so, and starts
  over** (PLAN 641; review 2026-12-05, THY-23). Where a covariance with
  `reg_covar` failed its Cholesky factor, every row from there was null
  with no `withheld_reason`, for good: the read failed for every row, each
  row only aged the components, which moves no ratio between them, and the
  weight kept growing, so the restart after a long gap never came. Under
  `covariance_type="tied"` this happened on two components past about
  `1e7` noise scales apart: 3,968 of 4,000 rows scored at `1e7`, 2 at
  `1e8`, none at `3e9`. Such a row now reads `ill_conditioned`, and a row
  of weight there sends the model back to its start, the first row of a
  new buffer, with its weight from that row; the rows after it are
  withheld for the start's own reasons until a fit starts again. A row of
  weight 0 is named and learns nothing. A model whose covariances
  factorize, as every ordinary stream's do, is untouched. Moves:
  `gmm.*` on the rows from a covariance that does not factorize.

- **`gmm(covariance_type="tied")` keeps its shared covariance at any
  separation** (PLAN 641; review 2026-12-05, THY-23). The shared covariance
  was read as every row's moments less the components' spread about the
  overall mean: two numbers the size of that spread, which kept about
  `(separation / σ)² ε` of it, so two components `1e8` noise scales apart
  were scored on 2 rows of 8,000. It is now kept as the components'
  covariances summed at their weights, `C_W = Σ_j W_j C_j / W`: each row
  adds each component's step, `(λ W_j / W_j') (w r_j / W') d_j d_jᵀ`, on
  the decay `λ W / W'` of what is held, the sum of their West updates, in
  which nothing cancels. Against the pooled within-component scatter at
  hard responsibilities (scikit-learn's `LinearDiscriminantAnalysis
  .covariance_` from the labels, and the exact co-moments in Rust), one
  pass of 8,000 rows with no decay is off by `3e-15` at `1e4` noise scales
  (2.1.0: `3e-8`), `1e-12` at `1e8` (2.1.0: `0.49`, every row from the start
  null) and `9e-8` at `1e12`, the input's own resolution at that level
  (2.1.0: `8e6`); scikit-learn's `GaussianMixture(covariance_type="tied")`,
  whose M-step itself cancels as `(separation / σ)² ε`, agrees within that
  at `10` and `1e4`. On ordinary streams of two or three components 7 noise
  scales apart, every output moves by at most `8e-12` relative, the
  clusters not at all; one component, and every other covariance type,
  give every output to the bit of 2.1.0. State: schema 73 (shared with the
  entries above); the shared covariance is `k (k + 1) / 2` numbers where the
  total's moments were `k² + 2k` and a few counts, so a tied state is
  `8 (K 2k + k (k + 1) / 2)` bytes. A 2.1.0 state loads with the shared
  covariance it read, to the bit, and goes on in the new form; of one
  component it continues to the bit. Speed, arm64, release, best of 7 runs
  of 200,000 rows, 2.1.0's form and this one interleaved with an
  identical-binary control (load 4.5-6): `k = 2, K = 2` 853 ns a row
  before, 835 after (control 826); `k = 5, K = 4` 1,581 and 1,581 (control
  1,543); `k = 10, K = 3` 1,712 and 1,632 (control 1,620); `k = 20, K = 2`
  2,534 and 2,165 (control 2,169). Moves: `gmm.loglik`, `gmm.dist`,
  `gmm.p_*`, `gmm.cluster`, `gmm.withheld_reason`, `gmm.coef` under
  `covariance_type="tied"` with two or more components.

- **A windowed `hawkes` forgets a large mark once it has left** (PLAN 640;
  review 2026-12-05, THY-27 (2)). Dropping the window's oldest row takes
  back what it added by subtraction, which rounds at about `ε` times the
  mark's products: a mark of `1e8` among marks near 1, leaving a window of
  50 rows, left `Q` off by about 1 against a diagonal of 50, and the
  intensities of the rows after it off by up to 6.9 times (23 of them
  withheld as `not_identified`), until the window's older block was next
  formed, up to one window later; at `1e10` all 46 were withheld. Where a
  leaving mark's square is past `2^25 = 1/(2√ε)` times what its node's
  diagonal `Q_jj` keeps, past which the subtraction's bound `2ε m²` would
  exceed `√ε` of it, `R`, `b` and `Q` are now formed afresh from the rows
  the window holds, in both blocks, at once. The system after it is the
  definition's over the window's events (`hawkes_system`, double sums in
  closed form) to `1e-9`, under `window_events` and `window_size`, for
  marks of `1e6` to `1e10`, and a stream's intensities after the mark has
  left equal, to `1e-9` of the largest, those of the same stream with that
  mark at 1. Marks within a factor of about 5,800 of the rest never reach
  it: against 2.1.0, windowed streams of unit marks, of log-normal sizes
  (a spread of 1.5) and with one mark of `1e3` give every output to the
  bit. No state changes. Speed, arm64, release, best of 7 runs of 200,000
  rows, two nodes, two decays, 2.1.0's code and this one interleaved with
  an identical-binary control (load 2-4): a window of 50 events 263-265 ns
  a row before, 267-272 after (control 264-265); of 500, 261-262 before,
  265-269 after (control 267), about 2%, the test of each dropped row's
  marks. Moves: `hawkes.*` under `window_events` or `window_size` on the
  rows after a mark whose square is past `2^25` times its node's remaining
  sum of squared marks leaves the window.

- **`spectral(method="lomb_scargle")` reads a series at a level, and a
  window's total goes with a large value as it leaves** (PLAN 639; review
  2026-12-05, THY-27 (1)). Under `detrend` the power does not see a
  series' level, but its sums did: the spread is `S − B²/A`, two numbers
  the size of the level squared, which keeps about `ε (L/σ)²` of it. A
  cycle with noise on an uneven clock read `3e-7` off the definition at a
  level of `1e5` on its 40th row, and a series at a level of `1e5` spreads
  or more was null on every row (`not_identified`), where the guard
  against a target with no spread found too few digits. Each target's sums are now kept about an anchor, which
  stays 0 until the raw sum of squares passes `2^26 = 1/√ε` times the
  spread, where the subtraction would keep less than half a double's
  digits: on the row that first departs from rows of one value, past it,
  the anchor moves to that value and the sums to 0, exactly; sums that have
  a spread and pass it (a series that reaches a level after a decay forgets
  its start) are moved to their mean, under a window where the total is
  written afresh. At `1e5` and `1e8`, with and without a decay and a
  window, the power is scipy's `lombscargle(normalize=True, weights=a,
  floating_mean=True)` of the rows less their mean (the centring
  `precenter=True` did) to `1e-9`, and the definition over the rows, by
  faer's LU, to `2e-11`; at `1e12` within `ε·L` of it, the first row held
  to its mean's rounding, an ulp of the level, as the input itself is.
  Also, under `window_size`, taking a leaving block out of the running
  total rounds at a few `ε` of the block's sums, which a value far above
  the rest made larger than the window that remained until the total was
  next written afresh, up to two windows later: a value of `1e9` among
  values near 3 left the power at `0.0014` against `0.0032`. A block whose
  `Σ a`, `Σ a²` or, under Lomb-Scargle, `Σ a x²` is past `2^25 = 1/(2√ε)`
  times the window's (the last against the window's spread where it has
  one) now has the total written afresh at once, where the subtraction's
  bound would exceed `√ε` of what remains: within `1e-12` of the
  definition after a value of `1e9` or a weight of `1e12` leaves. The
  periodogram keeps no `Σ a x²`, so a value far above the rest is not
  tested there; what it leaves is linear in it, `ε` of its size. Ordinary
  streams do not reach either multiple and are untouched: against 2.1.0,
  108 streams (Lomb-Scargle and the periodogram, two targets, with and
  without `detrend`, a decay and a window, at levels of 0, 3 and `1e3`, a
  random walk at 100, a run of one value before the series varies, and a
  value of `1e4` among values near 3) give every output to the bit. State:
  schema 73 (shared with the entries above); `anchors`, one number a
  target, is written only once one is not 0, so a state at no level writes
  the bytes it did, and a 2.1.0 state loads with every anchor 0, its sums
  exactly, and goes on as it did until its sums reach a level;
  `max_state_bytes` counts the anchor, `8 (6F + 5)` a target under
  Lomb-Scargle with `detrend` where it counted `8 (6F + 4)`. In memory, an
  empty list (24 bytes) a model. Speed, arm64, release, best of 7 runs of
  200,000 rows, two targets, 2.1.0's code and this one interleaved with an
  identical-binary control (load 2-4): four frequencies 91-95 ns a row
  before, 93-96 after (control 95-98), no measurable change; one frequency
  47-49 before, 49-50 after (control 50), about 1 ns a target; a window of
  100 clock units 1,501-1,506 before, 1,512-1,516 after (control
  1,515-1,519), 0.7%. Moves: `spectral.power_*` and
  `spectral.withheld_reason` under `method="lomb_scargle"` with `detrend`
  for a series whose raw sum of squares passes `2^26` times its spread;
  `spectral.power_*` under `window_size` after a block past `2^25` times
  the window leaves it.

- **A row held for its label under a column `coef_prior` is learned with
  its own row's prior** (PLAN 626, which replaces 625 (1)'s interim refusal;
  review 2026-12-05, IMP-01). A row's column value is the prior after that
  row, and may hold its target, as an upstream spec's `coef` does. Under
  `embargo`, `label_clock` or a formula target, 2.1.0 learned the rows a row
  released with the releasing row's value, before that row was scored, so
  its own target reached its prediction (`pred_y` at row 5 went from 0.0 to
  999.998 under `embargo=5` when only that row's column changed). Each held
  row now keeps its own value after its features and is learned with it at
  its release, so a row's value reaches no prediction before the row is
  learned. The oracle: the delayed bank's coefficients after each row equal,
  to the bit, an undelayed bank's over the same rows (a formula target
  written out first) after the row released last. Moves: `ewridge.*` with a
  column `coef_prior` beside a delay, from the first row released.
  Schema 73: under a column prior, a held row is `8 x width` bytes larger,
  `width` the targets times the features and intercept (256 to 280 bytes
  for one target over two features, 280 to 328 for two), in its existing
  allocation, and the held rows' bound and `max_held_rows`'s part count it;
  no other state moved, and every other 72 file loads and re-saves to the
  bit. A 2.1.0 state holding such rows loads with each row it holds given
  no prior (NaN, a null in the column): its own value was never saved, and
  the releasing row's is the leak. The model goes on as saved; those rows
  alone are learned with no prior, and every row after them with its own.
  A file 2.1.0 wrote is frozen and held to this (rule 5's forty-fifth
  exception): it goes on to the bit as the same state with NaN priors.
  Cost (arm64, load 7-9, ABBA against 2.1.0, an `embargo` of 20 rows over
  200,000 rows in chunks of 10,000, best of five): the same allocations a
  row (3.03 without a prior, 6.53 with one), and medians 2% slower (495 to
  508 ns a row without a prior, 653 to 668 with one), inside each build's
  own spread across runs (3% without a prior, 7% with one). The build
  measured holds PLAN 625 too. Not measured on x86-64.
  The docstring now says to give an upstream spec `coef_every=0`, whose
  `coef` is otherwise written only on each group's last row of a chunk, so
  a prior read from it moved with the chunking.
- **A `prior_from` parent read at a row behind its own clock hands its
  child no prior** (PLAN 625 (2); review 2026-12-05, THY-01). A pooled
  parent that skipped a stale row (`on_step_back="skip"`), or scored a row
  of weight 0 the clock would refuse as a step back, gave a grouped child
  the fit it held there, which had learned another group's label from a
  later clock: a child's first prediction for a symbol read 100.0, a label
  released only at ts=10, at ts=2. The parent now captures nothing on such
  a row, so the child takes no prior there and commits none from it; its
  prediction equals that of a twin whose parent never saw the later rows.
  The plan a row is scheduled by keeps its size (144 bytes). Moves:
  `ewridge.*` with `prior_from`, on a child's rows behind its parent's
  clock and on the child's next row of that group.
- **A `seqtest` whose side has a formula target is refused by a new
  bank** (PLAN 625 (3); review 2026-12-05, THY-01): a formula target is
  known only once its window closes, so the side writes no residual on the
  row it scores, and the test counted nothing on any row, with no warning.
  Write the formula out with `rp.stream.with_windows` and compare on that
  column. A state saved with the combination still loads, re-saves byte
  for byte and runs as before, and says so in a notice; a run of the
  command line that resumes such a state is not refused either.
- **A `prior_from` pair whose targets are formulas over window operators
  needs one clock policy** (PLAN 625 (4); review 2026-12-05, IMP-02): each
  spec resolves its formulas over its own groups on its own clock, so a
  pooled parent of a grouped child resolved a per-symbol markout across the
  symbols, another quantity under the same text. A new bank refuses a
  parent whose `group`, `clock`, `gap_cap`, `session`, `session_gap`,
  `restart_after_step_back` or `on_step_back` differs, naming each
  difference. A saved state loads and is told, as the `seqtest`'s is.
- **`rp.stream.embargo` on a float clock** (PLAN 627; review 2026-12-05,
  THY-02). Where `clock + delay` rounds back to `clock`, as a delay of 100
  does on epoch nanoseconds in a `Float64` (steps of 256 at today's dates),
  the merge put each row's learn copy before its own predict copy, and a
  bank learned the row before predicting it. The query now refuses such a
  row when it runs, as the integer clock's strict cast does, and so a sum
  past the largest double or a clock that is not finite. A `Float32` clock
  is added in `Float64`, and both copies' clocks come back as `Float64`:
  its epoch seconds have steps of 128, which a delay of 30 vanished into.
  On the predict copy a weight a bank cannot use (null, NaN, infinite, past
  `1e100`, below 0) is kept rather than made 0, so the bank skips or
  refuses the row as under a spec's own `embargo`, where a `2e100` or a
  `-1.0` was served. No stream that held its delay moves, but the `Float32`
  clock's dtype.
- **`kalman` reads one row's noise for a row's readouts, not the summed
  weight of the rows at its clock instant** (PLAN 633; review 2026-12-05,
  THY-10; a regression in 2.1.0). 2.1.0 measured the drift and `p0` at the
  EW mean weight of the clock instants, an instant's rows summed, and read
  `error_inflation`, its gate and the forecasts' variances at the same
  scale: with `K` rows an instant a row's noise read `K` times too small.
  100 unit-weight rows at one instant, then a row at `x = 3`: 2.0.0 read an
  `error_inflation` of 1.0498, 2.1.0 3.3472 and withheld the row under
  `max_error_inflation = 2`; it reads 1.04978 now, 2.0.0's to 7.5e-6 (the
  drift keeps 2.1.0's scale, so not to the bit). At 50 rows an instant for
  40 instants: 1.00252 (2.0.0 1.00252, 2.1.0 1.11915). One unit-weight row
  an instant moves nothing. The drift and the prior keep the instants'
  scale. A row being scored reads its own weight (`error_inflation` and
  the gate); a row of weight 0, `pred_var` and the forecasts' variances
  read the EW mean weight of a row. Against statsmodels' univariate
  filter at 1, 4 and 25 weighted rows an instant, a row's innovation
  variance read from `error_inflation` agrees to 7e-16 (2.1.0's was up to
  8.1 times off; under a weight column 53% off at one row an instant), and
  against a longhand recursion to 1e-10; calibrated: the mean squared
  innovation over that variance is 1.00 at 1, 5 and 20 rows an instant
  (within 0.015), where 2.1.0's was 0.94 at 5 and 0.92 at 20. `pred_var`
  of a nonlinear filter whose level waits for its start is NaN, as its
  prediction is. A state saved by 2.1.0 has no count of rows: it loads
  with it seeded from its count of instants, so its readouts at the load
  are 2.1.0's, and the rows' count takes over as the rows decay in; its
  coefficients, `P` and noise go on to the bit (schema 73; rule 5's
  forty-sixth exception holds the kept files to this). Moves:
  `kalman.error_inflation_*` under a weight column or with rows sharing an
  instant, `kalman.forecast_var_*` with rows sharing an instant, and
  `kalman.*` on those streams under `max_error_inflation` or a diagnostic
  that reads a row's inflation (the breaks' recursive residual, the tails,
  `influence`).

- **The robust standard errors' bread folds every row the fit learns; their
  meat, from readiness, is read over its share of the squared weight**
  (PLAN 622). The sandwich folded bread and meat alike only once the stream
  was 95% of the way to its steady state, so its bread was a fit's of the
  rows since then, not the fit's, which had learned every row: on 1,000
  streams at a half-life of 50 rows, `se_coef_hc0²` read 39 times the
  slope's variance 3 rows after readiness, 9.3 times 12 rows after and 1.12
  times 182 rows after (the 15-30% excess the how-to pass found at 400
  rows). Now `B` folds every learned row (a row whose target is missing is
  not learned), `M` folds a row with a residual from readiness as before (a
  residual before it carries the fit's warm-up: on `rls` far from its prior,
  folded from the first row it read 87 times the variance), and each meat is
  read times `Σ ω²` over the bread's rows over `Σ ω²` over its own: 0.96 to
  1.10 from 3 rows after readiness, statsmodels' weighted HC0 on the same
  decayed rows 1.07 to 1.20 of it (the out-of-sample residuals read above
  the in-sample ones). `huber` folds a row into its bread once the row is
  scored with a cut, its `ψ'` read from the residual; a `quantile` fit's
  density folds every residual, before readiness too: folded from
  readiness alone, its first rows after it read 4.1 times its settled
  level, and now 1.2 times. No
  member is written before readiness, as before; from it, each is written
  from its first ready row. State: schema 73 (shared with the entries
  above); a sandwich keeps three numbers more, `cover` (24 bytes a slot).
  A state of 2.1.0 or earlier loads with them at 0, a scale of 1: its
  standard errors at the load are the ones it was saved with, its bread
  folds every learned row from the load, and while each row after the load
  folds into both bread and meat it goes on to the bit as 2.1.0 would (rule
  5's forty-seventh exception). The calibration's and the specification
  tests' sandwiches are untouched. Moves: `ewridge.se_coef_h*`,
  `ewridge.se_coef_cluster*`, `rls.se_coef_h*`, `rls.se_coef_cluster*`,
  `huber.se_coef_hc0*`, `quantile.se_coef_hc0*`, `quantile.se_coef_cluster*`.

- **A multi-target `glm` fits each target from its own rows: a row with a
  target null moves nothing of that target** (PLAN 635; review 2026-12-05,
  THY-08). Each slope's penalty is `ridge` times its feature's mean square,
  and that mean square was one for all the targets, taken from every row
  that carried any target; the fit of each target was re-solved at the new
  penalty on every such row. So a target's fit moved on rows where it was
  null, at a penalty its own rows had not set. Two Poisson targets, the
  second null while the feature was `±100`, then both present at `±1` up to
  the refit at 25 rows: on the next rows, the second null again, its slope
  went `0.4790` (its own rows' fit), `0.4885`, `0.4980`, `0.5075`, 2% a
  row, past the truth of 0.5. Each target now keeps its own mean squares,
  read from the rows that carry it, and is re-solved only on those rows: on
  that stream the slope stays at `0.4790`. Each target of a model equals,
  to the bit, a model of that target alone over the same rows (row by row,
  predictions and coefficients, under the refit by count, by span and
  adaptive, with and without decay, under each link), and its refit is
  statsmodels' `GLM` fit of its own rows (within `1e-4` of its standard
  errors at a negligible ridge; at `ridge = 1` statsmodels' penalized score
  vanishes at the coefficients after the refit and on every null row after
  it, where 2.1.0's Newton step there was `3e-3` to `5e-3` on the first
  null row). Also, the
  fixed-count refit handed over its curvature with every buffered row's
  Fisher weight, a row past the log or logit link's clip (`|η| > 30`, a
  Poisson mean past `1.07e13`) at its clipped `e³⁰`, where the fit it
  hands over gives such a row none: `G` now leaves it out, as the refit's
  own objective and the adaptive refit's check do. A model of one target
  moves only by the latter, and only on a stream with such a row. State:
  schema 73 (shared with the entries above); `n_features + 1` numbers more
  a target past the first, `m` targets over `n_features` features: a fresh
  state of 4 targets over 8 features writes 2,876 bytes where it wrote
  2,630. In memory, `(m − 1) n_features` doubles more, and the weights are
  a list (24 bytes in the model where one number took 8, and `m` doubles
  on the heap). A model of one target writes the bytes it did. A multi-target state of 2.1.0 loads with
  its shared set copied to each target, so each target's penalty at the
  load is the one it was saved with; it goes on to the bit while its
  targets are null on the same rows, and each target takes only its own
  rows from the first row where they part. Speed, arm64, release, best of
  5 runs of 200,000 rows, 8 features, interleaved with an identical-binary
  control (load 5-6): one target 685-696 ns a row before, 693-718 after,
  the control 690-701, no measurable change; four targets all present
  2,764-2,771 before, 2,662-2,750 after (control 2,657-2,759); four
  targets each null on 30% of rows 2,285-2,341 before, 1,933-1,980 after
  (15% faster: the re-solve runs only on a target's own rows). Moves:
  `glm.*` with two or more targets where a row carries one target and not
  another; `glm.*` under `refit_rows` where a buffered row's `η` at the fit
  is past the link's clip.

- **`dist_fit`'s docs said a fit withheld as `not_converged` after a change
  of regime reports again in about one half-life; it takes several** (PLAN
  623). One half-life holds after a far move on a stream whose law has not
  changed. After the law changes, the rows the guard vouches for are all of
  the new law, and at the whole sample's maximum their mean score pulls
  against the older rows', so the verdict returns only once the older rows
  have decayed out of the pull: 3.5 half-lives on t(4) returns whose scale
  doubled at a half-life of 1,000, while scipy's maximum of the same decayed
  likelihood stayed within 4% of the bound of the fit. The guard is
  unchanged; the docstring, MODELS.md's t and GED sections, and a test
  holding the mechanism say so.

## [2.1.0] — 2026-12-02

### Changed

- **`withheld_reason` is a `Categorical`, one list of reasons with fixed
  codes** (PLAN 584 P4a-6, X1-5): each spec's `Enum` of the reasons it could
  name was another dtype at each release that added one, and outputs of two
  releases raised on `pl.concat`, a join or a comparison; `gmm`'s, `glm`'s
  and `sarima`'s codes collided. A `dist_fit` target's reason, the `kalman`
  smoother's and `invert`'s (a `String`) are `Categorical` too. Every value
  as it was. Moves: `*.withheld_reason` (dtype), `dist_fit.withheld_reason_*`
  (dtype).
- **A window of clock units is read, gated and weighed at the row's own
  stamp** (PLAN 584 CC1, M16-5, M22-3): the weight a row reports and every
  floor it is held to is that of the rows its fit is read from. `hawkes` and
  `expectile` reported and gated on the window before the rows that left at
  the row, and served the fit of the rows left; `realized` and
  `power_variation` read the window as the row before left it, so after a
  halt longer than the window a row reported the stale variance with a full
  weight. Moves: `hawkes.*`, `expectile.*`, `realized.*`,
  `power_variation.*`, each under `window_size`, on rows where a row of the
  window has left by the row's stamp.
- **A model names its own reason for a null** (PLAN 584 CC5, P4a-5,
  M12-10, M21-2, M22-3 (c)): the step reports the reason and the per-target
  weights its read gated on, in place of the bank reading the state before
  or after it. A clock-windowed `ddsketch` level its read does not identify
  is `level_beyond_sample` (it had no reason); `isotonic`, `krls`,
  `dependence` and `ddsketch` under a window of clock units are gated by
  the bank on the weight they read, so such a null is `below_min_weight`,
  not `not_identified`; `ewm_moments`' terms withheld by their own
  condition are `not_identified`; `ar`, `vector_ar`, `sarima`, `spectral`,
  `dependence` and the Hoeffding trees name every null (`below_warm_rows`
  before a row is learned, `not_identified` after). Moves: `*.withheld_reason`, `*.weight_sum_<t>` under a window of
  clock units.
- **A row of weight 0 moves no formula target** (PLAN 584 CC1, X5-6): no
  window core is fed it, so its value is in no other row's target and it is
  no row of a row clock (hard rule 9). Every formula target's value moves,
  and every output after it, on a stream with rows of weight 0. Moves:
  `*.pred_*`, `*.resid_*`, `*.coef`, `*.weight_sum`, on such a stream.
- **A model state is serialized by name** (PLAN 584 CC3, M22-6): named
  msgpack, as every file the library writes, or JSON. The positional form
  (`rmp_serde::to_vec`) is not supported: a field skipped while empty
  slides a later one into its slot, which 31 structs could do, the clock in
  every bank file among them. 2.0.0's own fixtures in that form still load
  but for `deco` and `lasso`: **a `deco` or `lasso` core state that a
  Rust caller of 2.0.0 wrote positionally does not load.** No file the
  library writes is affected: a bank file, `ModelBank.save` and
  `save_bytes`, the command line's state and every Python path write the
  named form, which loads. `sgd` writes its rules as a field, `rules`.
- **One span clock** (PLAN 584 CC2, M22-4, M22-5, P3-12): every window
  over the clock keys a row by its own stamp, on the row clock too, where
  a skipped row takes its row number (`isotonic`, `expectile`, `ddsketch`,
  `krls` and `corrchange` keyed it by their own count of the rows that
  counted); `realized` and `power_variation` read `(T − window_size, T]` at
  the row's stamp, not the window the row before left. No 2.0.0 output
  moves: these windows are new since.
- **`max_state_bytes` is one cap a group's state is held to, read one way,
  and a setting of the run** (PLAN 584 CC4, CC9, P5-1): the model, the
  conformal p and calibration clock rings, the robust SE, the feature KS
  (at load too), a `hmm` grid's smoothers, ARCH LM and White all read the
  spec's key; a cap given for a diagnostic no longer reaches an `sgd`,
  `kalman` or `corrchange` model that refuses it. A load takes the caller's
  cap: a state past it is refused in the cap's words, one under it goes on.
  A chunk whose rows would take a clock window, a span's refit or warm-up,
  or the rows held for their labels past the cap is refused whole, the bank
  as it was, where it used to stop the bank for good. `kmeans`', `hmm`'s and
  `bocpd`'s `warm_span` take the key, 256 KiB by default (was 256 MiB);
  `random_cut_forest` defaults to the larger of 256 KiB and its default
  forest (was 9 MiB). Every default is derived from the bank's total.
- **The bank's total, `max_total_bytes`** (PLAN 584 P5-4): 1 GiB by
  default, said at half and at it; set, a chunk opening groups past it is
  refused whole. `ModelBank(max_total_bytes=)`, `total_bytes()`, the
  command line's `max_total_bytes`. Rows held under `embargo` are counted,
  and said past 256 KiB a group where no cap is given (P4a-8).
  `refresh_time(max_total_bytes=)` bounds its groups the same way (P4b-7).
  `bars` holds a loaded state to the caller's caps (P4b-15). No output moves at
  the defaults.
- **A group's `max_state_bytes` is the group's in all** (PLAN 584 X3-2):
  where a spec gives it, its robust SE, feature KS (now every instance's),
  ARCH LM and White are summed against it, and what they leave is shared by
  the model instances (one a half-life), the conformal p and calibration
  clock rings and the held rows; a grid of eight held eight caps. No cap
  given keeps each part's default. `hmm`'s states are held to their bytes,
  `ewm_moments`' cap to the 64 MiB ceiling, a restored `micro` to
  `max_clusters`, and nine kinds' byte checks saturate instead of wrapping
  (X3-3, X3-4). No output moves; specs that give `max_state_bytes` beside a
  grid or a second part refuse at the share.
- **Totals and closes for the stream operators** (PLAN 584 P2-9, P6-10,
  P4b-15): `merge` and `with_windows` take `max_total_bytes` (1 GiB, said;
  refused where set; `with_windows` refuses the chunk whole);
  `refresh_time` takes `group_close="monotone"`; `lf.rheon.fit_predict`,
  `df.rheon.fit_predict` and `rp.fit_predict` take `max_total_bytes`. The
  step-back notice says the state's total of skipped rows, a monotone
  close's closed groups kept. `window_budget` and `refit_budget` are
  settings of the run, left out of a load's comparison. The state-cap
  pre-pass replays a session-closing spec span by span. No output moves;
  the skip notice's text does.
- **`ddsketch` collapses at its cap** (PLAN 584 X3-7): DDSketch's bounded
  form merges the smallest magnitudes of the sketch with the most buckets
  where a row would pass `max_state_bytes`, and the run goes on; a level
  read from the merged bucket, or whose tail takes in its weight, is null
  as `level_collapsed` (code 17). A clock window's rows past the cap are
  still refused.
- **2.0.0's count-held settings are held to the group's bytes** (PLAN 584
  X3-3): `ew_cov`'s and `marginal`'s `lags`, `rcov`'s rings and strides,
  `horizon_rows`, `ljung_box_lags`, `resid_autocorr_lag`, a ridge grid's
  and feature sets' systems, `lasso`'s `penalties` and `micro`'s
  `max_clusters`: past 256 KiB (and their default's bytes) a notice says
  so where no `max_state_bytes` is given; where one is, a setting past it
  is refused. No output moves.
- **A start retried until it passes holds its level over all its tries**
  (PLAN 584 CC7): `garch`'s and `dcc`'s likelihood-ratio test and
  `sarima`'s factor-pair test read the `j`-th try at `0.001 / (j (j +
  1))` (cut 15.2 at the first try for two restrictions, 23.2 at the tenth,
  where 13.8 held every try), and `gmm`'s held-out test needs `delta_bic +
  2 ln (j (j + 1))`, so a stream with nothing to find starts with chance
  at most the level however long it waits (it was 0.07 for one `garch`
  target and 0.31 for ten `dcc` series by a million rows). Past their
  cap, `garch`'s and `dcc`'s tries come at each doubling of the rows seen,
  not once a buffer, so a stream that never starts no longer pays a fit
  every buffer. Starts near their cut open later. Moves: `garch.*`,
  `dcc.*`, `sarima.*`, `gmm.*`.
- **`quantile` leaves its least-squares warm-up when its predictions are
  known to within the noise** (PLAN 584 X2-1): the expected estimation
  variance of a new row, `σ² (1/n + (k − 1)/(n − k − 1))` over the decayed
  count of rows, at most `σ²`, about two rows a coefficient, where three
  rows a coefficient of a decaying count was never reached under a
  half-life of about `2.1 k` rows and the fit stayed least squares for
  good (ten features at `half_life=20`: the conditional mean reported as
  the 0.9 quantile). Its refit of the first rows runs to its fit's
  rounding at any level, where it stopped at the first move inside a
  band a few hundred ulps of the level wide: under a level of `1e9` the
  MAD's anchor moved 31 ulps of the level and the band by a bucket.
  Moves: `quantile.*`.
- **`check()` reads a young Gram and a short column by their own
  uncertainty, not a count of rows** (PLAN 584 X2-9, P7-8): `collinear`
  and `leakage` where the VIF's exact `F` or the correlation's `t` at the
  Kish size is past five standard errors' level, where they waited for ten
  Kish rows a coefficient; `few_values` once Good and Turing's bound on the
  chance of an unseen value, distinct values over rows, is at most 5%, where
  it waited for 100 rows. The random-walk check no longer divides by zero
  on a column alternating at a lag-1 correlation of −1.
- **`kalman`'s noise estimate is the model's noise, and a weight is a
  precision at the stream's own scale** (PLAN 584 M1-2, M1-4): `σ²` is the
  EW mean of `e² / (z'P⁻z + 1/w)`, a row counting once, not of `w e²`, which
  read the noise too large by the mean leverage (1.85 times at 20
  coefficients and `coef_half_life` 20) and put the mean squared `mahal` at
  50.7 under weights of 1 or 100 (1.00 now). The drift and `p0` are measured
  at the EW mean weight of the clock instants, an instant's rows summed,
  so a weight column times a constant moves no prediction and weight `k`
  is `k` copies at one instant. Moves: `kalman.se_coef`, `kalman.forecast_var_*`,
  `kalman.loglik_*`, `kalman.mahal_*`, `kalman.smoothed_se_coef`,
  `kalman.error_inflation_*`; every `kalman` field under a weight column
  whose mean is not 1, rows sharing an instant, or an explicit `q`.
- **`kalman`'s EKF and UKF start the level from the first observation and
  take the iterated step** (PLAN 584 M1-1): from a start of 0 with one
  linearized step, counts of mean 50 first predicted 4.4e10 and the inverse
  link died on a first Gamma target above 3. A row whose index has no mean
  is `not_identified`. `filter="ekf"`/`"ukf"` with a Gaussian identity
  observation is refused (M1-9). Every nonlinear `kalman` field moves; none
  was in a release.
- **`kalman`'s `coef_prior` under `standardize` is the caller's prior**
  (PLAN 584 M1-3); it was 17.2 off at the first row on a feature of mean 10.
  Moves: `kalman.*` with `coef_prior`. A huge `p0` in the covariance form
  warns at the call (M1-10).

- **`garch`'s start tests no bound its set holds, reaches an optimum on a
  face, and says when it waits on convergence; EGARCH's variance bound and
  its set are the condition's** (PLAN 584, M3). A start's relative test of
  `1 − P` is not read on the persistence margin `1 − 10⁻⁴`, nor its test of
  `ω` on `ω`'s floor: the set holds both bounds at every step, and on them
  no number of rows passes such a test, so a GARCH whose optimum is on the
  margin (the repo's BTCUSDT one-minute returns) was withheld for good as
  `not_identified`. The start's optimizer now reaches an optimum on a face
  (it stopped up to 0.5 nats short on the persistence margin, and so never
  started there either): on a face it tries the Newton step projected in
  the curvature's metric, then Newton on the face. The constant-variance
  fit with a t is held to the same optimum rule as the fit. A start
  waiting on a fit short of its optimum is withheld as `not_converged` (a
  reason of the one `withheld_reason` list, the word `gmm` names), no
  longer `below_warm_rows`. A waiting start's
  buffer that grew again after a ring is put back in order first; it
  fitted its rows out of order. EGARCH's upper variance bound reads the
  running mean square beside the 0.94-weighted one and grows as `hi (1 +
  ln(s/hi))`: about 250 zero returns took the variance up five orders of
  magnitude, in units that depended on the returns'. EGARCH's set drops
  `α ≥ |γ|`, a proxy for the contraction its guard holds, so a
  leverage-dominated series is fitted as `arch` fits it. A FIGARCH try
  reads at most `2²⁴ / M` rows (`FIGARCH_TRY_WORK`): each evaluation of its
  likelihood reads every row's `M` lags, and a try at that bound took 2.7
  s (16,000 rows at `M = 1000`, one Apple M-series core); at the 64 MiB
  ceiling's four million rows it would have taken about eleven minutes on
  the row that triggers it. A series far from unit scale (`v²` or `1/v²`
  past the normal doubles, as at `10⁻⁸⁰` or `10⁸⁰`) is read from its start
  in a power of two that brings its mean square near 1, so it starts and
  reports as at 1; it never started. The default start keeps its tighter handoff
  cuts: with every cut at one level, as an explicit `warm_rows` reads
  them, starts came at 128 to 2,048 rows and the online estimate was two
  to seven times as far from `arch`'s batch fit at 10,000 and 100,000
  rows. Moves: `garch.var_*`, `garch.zscore_*`, `garch.var_h*_*`,
  `garch.var_sum_h*_*`, `garch.withheld_reason`, `garch.coef`,
  `dcc.corr_*`, `dcc.loglik`, `dcc.var_*`, `dcc.withheld_reason`,
  `dcc.coef`.

- **`dcc`: a margin with no variance process standardizes by its
  constant variance** (PLAN 584, M4). A series whose margin finds no
  variance process on all the rows its cap holds is read over the root of
  its mean square before the row, its variance still null, so its pairs
  report: one such series silenced every pair. If that margin later finds
  its process, the stage starts afresh. The two localization gates, the
  default start's and a given `warm_rows`', are stated where `warm_rows`
  is. A try reads its buffer in place; a learned row factors `R` once.
  Moves: `dcc.corr_*`, `dcc.loglik`, `dcc.coef`, `dcc.withheld_reason`.

- **`realized`'s jump flag keeps its size from the first rows; a
  session's edge drops both models' lags; a centered kernel term keeps
  its digits** (PLAN 584, M4). `lm_jump` reads `√(2/π)·lm` against
  Student's t of `2m/(π²/4 + π − 3)` degrees of freedom, `m` Kish's count
  of the products behind `σ`: 400 quiet returns were flagged one stream in
  four or five, now one in a hundred. A session's edge or capped gap drops
  the returns the next products, `K`-step returns and lags reach to; sums
  stay. A centered kernel sum's expansion is read in double-double (off by
  4e-4 at a mean of `10⁶ σ`, now 2e-5, the products' rounding). Moves:
  `realized.*`, `power_variation.*`.

- **`sgd` caps each row's shared rate so its step cannot overshoot its own
  row**, in place of the `unstable_rate` gate, which a saved state keeps. A
  feature whose spread starts after the warm-up no longer throws the fit
  (slope 11.8 for a truth of 1 at a half-life of 1,000; capped, within
  1.21), and a rate past the stability bound converges. Moves: `sgd.*`.
- **`sgd`, `pa` and `ftrl` under `standardize` take one row's weight as the
  scaler's mean weight, `W / N`, and hold the fit in the caller's units
  once each feature's variance is known to 0.3**, read from the rows' own
  terms, where both rested on Kish's count (22 rows); `sgd`'s level compares
  its two gains as gains, and its refit's ridge is relative to each
  column's spread. Moves: `sgd.*`, `pa.*`, `ftrl.*`.
- **`glm` under the inverse and power links: one far target no longer owns
  the fit after its refit** (review 584). The exact step's pull to the fit
  before was a quadratic in `η`, the expansion of the rows' deviance at
  the fit, and the Gamma's curvature `μ²` has no bound as `η` falls: one
  target 1,000 times its mean at row 1,500 took the fit to the domain's
  edge for good on 5 of 20 seeds (predictions 51 to 891 times the
  targets). The rows' share of the pull is now `n = ρ/(q W(η))` rows at the
  fit's mean under the family's deviance (the pooled mean `(w y + n μ₀)/(w
  + n)` where no penalty holds), the penalty's share the quadratic, where
  the row's leverage in that pooled mean, `w/(w + n)`, is at most 1/16; past
  it the fit does not know the row's mean (a rare category's row, `n` 0.001)
  and the step stays the quadratic's. An adaptive check under these links
  commits only while no row owns its fit: the most influential row's
  one-step deletion moves no row's `ln μ` by more than 1/4 (a far first
  target's lag behind the batch fit, 14.4 at worst over 20 seeds, now
  0.21). The canonical grid records each stream's predictions against the
  batch fit's (`_prediction_drift`), and a far first target past a cap of
  512 rows. Moves: `glm.*` (inverse and power links).
- **`gmm`'s components entered at a start's fit keep no Kish size**, as
  moments given at a weight do elsewhere (review 584); `ewm_moments`' lagged
  term's standard error is withheld as `no_lagged_pair`, as the term is.

- **A target's Kish size holds at weights whose squares leave the
  doubles** (review 584): its `Σw²` is kept at a power of 4 of its own, as
  the Gram's is, so `ar`'s `select`, `vector_ar`'s reads and `ewridge`'s
  pairwise sizes at weights of `1e-200` read as at 1. `ewm_moments` takes
  `bias` as a table from each term to its own.
- **`rcov`'s kernel estimates a block that is one stretch of `2m − 1`
  returns** (review 584): its condition is the block's jittered return,
  where `n < 2m` refused it and a later one-return stretch then read its
  fused return. `ewm_moments` refuses an order past 1,000 (500 beside
  `emit_se`), which no summary holds, and a windowed model decays its weight
  over a row of weight 0 as an unwindowed one does. `ew_cov`'s `raw_cov` and
  `lag_corr` read the unshrunk moments. Moves: `rcov.*`.
- **A windowed `ew_cov` or `ew_class` reads its precision prior as a model
  of the window's rows does: its first row in the window, at that row's
  weight, decayed as the rows are** (review 584). It kept the stream's
  decay, so the window's ridge tended to 0 as the stream ran (at a
  half-life of 50 after 400 rows a class read 1.00 where a model of the
  window's rows reads 0.46), and a weight column times a constant moved
  it. A state saved before reads one unit row at the window's start. `oas` is the paper's Eq. 23 (scikit-learn's
  `OAS` drops its `2/p` terms, which at two features shrink more than no
  shrinkage), and `ew_class`'s `tied` shrinks the pooled matrix once. Moves: `ew_class.p_*`, `ew_class.loglik*`, `ew_cov.mahal*`,
  `ew_cov.partial_corr*`, `ew_cov.loglik*`.
- **`ewridge`'s influence reads the fit's own system, `evidence` defaults
  to no hyperprior, and the gate under `pairwise` stops truncating every
  Gram** (review 584). Cook's distance and DFBETAS read the projected
  system under `constraints` (both paths now agree; `k − q` free
  coefficients) and the pooled intercept's share under `prior_weight`;
  both are refused beside `evidence`. `evidence_prior` defaults to 0, the
  same fit in every unit of the target, and its fixed point stops on the
  coefficients' relative move, counting a pass cap in `solve_failures`; a
  centred fit counts its level's degree of freedom and variance, which
  scikit-learn's form leaves out (a 90% interval covered 0.72 of next rows
  at 8 rows, now 0.78). A child with no weight reports its prior's row
  inflation, `sqrt(1 + z̃'z̃/τ)`, and one whose parent gives no prior reads
  the plain floor of a row per unknown. A bounded fit is gated by the
  unbounded fit's `error_inflation` on the same moments, not a row per
  unknown; a constant column takes its box's point nearest 0, and a
  singular one is solved from the projection of zero, so `rheon.gram.solve`
  agrees on every Gram. Moves: `ewridge.pred_std_*`, `ewridge.pred_*`,
  `ewridge.coef`, `ewridge.withheld_reason`, `ewridge.resid_*`.
- **`glm` penalizes each slope in its feature's units and not the
  intercept, takes the exact step on every upward log-link row, and its
  adaptive refit commits only once the rows determine the fit** (review
  584). The ridge is `R` times each feature's mean square over the rows
  that teach a target (a null target's row moves it no more than a row of
  weight 0), so `x` and `1000 x` fit alike; the unpenalized intercept no longer pulls a 0.1% rate
  to 1.6 times itself. A refit check needs no penalty pseudo-row to hold
  more than 1/16 of its coefficient and, under the log and logit links,
  each row's `η` to a quarter of a unit (16 rows of zeros committed and
  stayed 5 to 7 SEs off); its plateau is read from the decay, and a check
  that does not commit installs its fit. Before a row is scored under the
  log and logit links, the fit is re-solved at the penalty its features
  set, so a slope fitted on a
  feature's small first draws is not carried onto its first draw of
  ordinary size (no refit and no cap: 138 SEs off on a 300-row stream).
  With no refit a target's level waits, withheld as `not_identified`, until
  its mean's standard error on the log (log-odds) scale is at most 1/4, and
  the fit starts from it by one Fisher pass of those rows: a start on zeros
  or one far draw sat up to 34 SEs off at 300 rows, now under 4. While an adaptive refit waits, a row its installed fit gives a
  mean at takes the inverse and power links' exact step, which keeps `η`
  above 0 where the Fisher step left null predictions. A log-link mean past
  the clip of `±30` is withheld as `outside_link_range` where it read
  `e^30`. Score and binomial weight are
  in closed form. Moves: `glm.*`.
- **`expectile` keeps centred moments, penalizes each slope by its
  feature's spread, and reads its refit check at the fit's weights**
  (review 584). A feature at 1e6 with a spread of 1e-3 is fitted; the Kish
  count and leverages are of `w a`, so at 0.99 the check waits for the
  heavy side; the plateau is the decay's; no default refit at `tau = 0.5`.
  Moves: `expectile.*`.
- **`hmm` under `"full"` forgets each state toward the pooled within-state
  covariance, and every shape tracks the prior's scale by a winsorized
  step** (review 584). The diagonal target shrank every correlation by the
  prior's share: on two regimes in 8 features correlated at 0.8 a learning
  filter put 0.51 of the rows in their true state at a half-life of 30, now
  0.93; with the features independent nothing changes. Each row's squared
  deviation enters the scale clipped at 5.646 times it (95% Gaussian
  efficiency), so one row at `(1000, 1000)` no longer takes it from 0.9 to
  500 for ten half-lives. The factor form moves its prior where the
  coordinates' ratios spread past `2τ/√κ(R)` as well. A state saved before
  keeps the old target and step. Moves: `hmm.filtered_state*`, `hmm.predicted_state*`, `hmm.state`,
  `hmm.loglik`, `hmm.coef`.
- **`hmm` refuses `means_weight = 0`, a `warm_rows` whose buffer passes 256
  MiB, and `max_state_bytes` without `smooth_lag`**: a weight of 0 put
  every state's mean on the first learned row, the buffer had no cap, and
  one cap over a smoother of 256 KB and a warm-up of 256 MiB cut the
  warm-up a thousandfold. `max_state_bytes` now caps the smoother alone
  (review 584).
- **PLAN 584 B4** (windows, formulas, profiles, bars; every surface here is
  new since 2.0.0, so no 2.0.0 output changes). `ewm_profile`'s harmonic variance is
  the fit of the squared residuals about the curve over its noise share
  `c_B` (`bias=True` reads it uncorrected), unbiased whatever the curve's
  shape; the harmonic mean and variance are null at a phase past the rows;
  a gap or a session change keeps a profile; a windowed bin and the
  harmonic fit read where their sums are anchored. Formulas: `UInt64`
  literals exact, `not` and `is_nan` nodes, a row operator may feed a window
  operator, `rp.ops.norm_cdf` in `invert` (Black-76), inverts may run alone,
  `since` is held to a boolean always, a respelled duration resumes a state
  holding a row operator's column. A capped rolling window warns at half
  its cap. Bars: `nan_min`/`nan_max`, `time_known`, a cut bar's `carry`,
  weight-0 rows move no clock, load checks. `fourier`/`calendar_fourier`
  take `harmonics`, `every`, `prefix`. `cross_std` is null, not 0.0, where
  its weights have no spread. Outputs that change: the profile's harmonic
  variance (all), its windowed bins' last bits; bars (a new column, a cut
  bar's carry, NaN-propagating extrema, signed zeros, sums past 2^1020);
  cross_std where V1² <= V2.

- **A window over null rows keeps its values' proportions** (PLAN 584
  B4b, WIN-8). A row with no value of an operator moves no anchor of its
  sums (each operator of a kernel with no window keeps its own), and a
  mean, variance or standard deviation is read where its sums are anchored:
  after 1,074 half-lives of null rows the mean of 42 and 50 read 33 then
  null, and a `"left"` window 540 half-lives past its values a null
  variance; both now read the definition (46, 32). On streams with null
  runs every build sits as near the 80-digit definition (median 0.09 ulps
  of the largest value, worst 13.6 against 13.8). A windowed kernel keeps
  an anchor per operator on each held row too (B4c), so a column null for
  2,600 half-lives beside one valued on every row no longer reads null
  once its rows turn over. Moves by at most 3.6e-15
  absolute on ordinary streams (O(1) values; more ulps only beside 0);
  none with no decay. A capped rolling window refuses a row before it is
  taken. STL components of one call share one fit (two: 1.8 to 0.9 ms a
  row). Moves: `*.pred_*`, `*.resid_*`, `*.coef` of a model whose target
  is a decayed window formula over null rows or under `"left"`/`"none"`;
  B4c's by at most 5.3e-15 absolute, only where operators of one window
  read columns null on different rows. *Performance*: a windowed kernel's
  held row takes 8 bytes more per operator past the first (8 (4 + 9n),
  narrow: 104, 320 and 616 bytes at 1, 4 and 8 operators, from 104, 296
  and 552), and a three-operator window 14 ns more a row (219 to 233, 6%);
  one operator's window is unchanged.
- **A row learned late is one condition**: `embargo`, `label_clock` and a
  formula target are refused alike on `ar`, `vector_ar`, `sarima`, `garch`
  and `dcc`; ARCH LM, White and Spiegelhalter under a horizon above 1;
  the constant-variance tests where the variance follows the mean.
- **`coef_sum` alone is one linear equality**, as `constraints`: its
  readers and default `min_weight` too. Moves: `ewridge.*`.
- **`label_clock` dates a row by its arrival**: a row older than the newest
  learned weighs `λ^age`; a scored row's step is its distance from the
  newest row learned. Equal delays still give `embargo`'s numbers. Moves:
  `*.pred_*`, `*.weight_sum`, `*.settled_frac`, `*.sigma_*`, `*.lo_*`,
  `*.hi_*`.
- **A zero-weight row is scored as `predict` scores it** across a capped
  gap (lags cleared) and behind the watermark under `on_step_back="skip"`.
  Moves: `*.pred_*`, `*.resid_*`.
- **The command line writes a zoned instant in its zone's wall time** in
  CSV and NDJSON, as Polars' writers do, where it wrote UTC: the same instant.
- **`rp.eval` tests under `half_life` gate on their variance's size**,
  about half Kish's; an unreachable gate is refused. `check()`'s lasso
  rate counts descents; `random_walk` reads its condition at 1%.

- **A Huber refit over a span holds more rows than coefficients** (PLAN 584
  M19-8), and waits, trying again at twice the rows, while its fit leaves
  no residual scale; it closed on `k` rows, fit them exactly, and read a
  scale near `1e-16`. A refit the default turns off past 100 features is
  said once. Moves: `huber.*`, `sgd.*` under `huber_refit_span`.

- **`pca`'s eigengap gate is scaled by the rows' own kurtosis** (PLAN 584
  M19-6): Anderson's statistic is `1 + κ` times a chi-squared on an
  elliptical law, so at a tie multivariate t(5) rows passed 9.21 on 13 to
  15% of draws. The critical value is now `(1 + κ̂) · 9.21`, `κ̂` from the
  kept directions' fourth moments (never below normal's): 1% at t(5), as on
  normal rows. Moves: `pca.pc*`, `pca.withheld_reason`.

- **`dist_fit`'s start reads a coordinate held on a bound by its profile
  likelihood** (PLAN 584 B3c): the skewed t's information grows as `1/(1 −
  |λ|)` to its skew's edge, where it read a standard error a seventh of an
  interior one's. A stream at `λ = 0.3` that started there on 30 rows was
  not converged 6,000 rows on; it now starts at row 48 and converges by row
  96. Over 60 streams each of nine skewed-t cases, those not converged at
  3,000 rows fell from 57 to 18. Moves: `dist_fit.*`.

- **`bandit` reads each arm through the Cholesky factor of `ridge·I + g·D`**
  at the row's decay, where it took an eigendecomposition of the logged
  arm's `D` each row (PLAN 584 M7b): 2.7x to 4.4x faster at 4 to 21 terms
  and three arms (217 against 584, 2,819 against 12,453 ns a row), and
  closer to an LU solve. LinUCB's and the greedy scores move by up to about
  5e-10 relative; LinTS's draws change, from the same posterior. Moves:
  `bandit.arm`, `bandit.score*`, `bandit.p_arm`, `bandit.coef`.

- **Diagnostics, clusters, trees and the clock, from review (PLAN 584 B3).**
  `audit`'s clock window is on the clock as fed and pools on one clock
  (a row window pools to a null estimate); its bytes count its heap;
  `approx_n_unique` is `Int64`; a step at `gap_cap` is no gap. The conformal
  p-value enters at the row's weight; its default window on a clock is ten
  half-lives. A quantile fit's coverage test under a horizon reads the
  null's lag 0 times the indicators' own factor. ADWIN's `range` is
  `"window"` by default; DDM's minimum and EDDM's maximum move only past the
  floor their flag reads; DDM/EDDM take `error_above_sigma`. `gmm` ranks
  fits identified first and its full buffer keeps trying; `krls` forgets its
  dictionary at total forgetting; the trees no longer kill leaves, gini is a
  reduction, the regressor tests a split against none. `clock_drift`, the
  residual autocorrelation (own lagged mean), Ljung-Box and RESET (moving
  origins); a state saved before keeps its form. Moves:
  `audit.approx_n_unique_*`, `*.conformal_p_*`, `*.calibration_wald_*`,
  `*.drift_*`, `*.ks_p_*`, `*.lo_*`, `*.hi_*`, `gmm.*`, `krls.*`,
  `hoeffding_tree_classifier.*`, `hoeffding_tree_regressor.*`,
  `*.autocorr_*`, `*.ljung_box_*`, `*.ramsey_reset_*`, `dist_fit.*`.

- **`dist_fit`'s likelihood families start at the maximum of their buffered
  rows** (bounded by `max_state_bytes`), once it pins `ln scale` and its 95%
  region fits the trust radius; Johnson's SU steps in mean and sd and both
  it and the NIG test the normal first; `shape_unidentified` rows report the
  normal's `loc`, `scale`; the GED's shortfall above ½ (PLAN 584 M5). Moves:
  `dist_fit.*`.

- **`lasso`'s floor reads the fit's Kish size, not a count of rows ever
  learned** (PLAN 584 M7-6, M7-8): the selection scores a target, and its
  first solve falls, once its Gram's `(Σw)²/Σw²` reaches a row per
  coefficient. Under a decay that is a row or two later; where the size
  settles below the coefficients (20 features at a half-life of 5) never; on
  unit weights with no decay, as before. A path point whose prediction is not
  a number is left out of that row's choice and the others are scored (one
  such point stopped every point's scoring), and under a window a target
  that joins after rows aged out keeps its warm-up's cap hits out of
  `solve_failures`. Moves: `lasso.pred_*`, `lasso.resid_*`,
  `lasso.penalty_selected_*`, `lasso.coef`, `lasso.withheld_reason`.

- **`tdigest` and `ddsketch` read what their settings resolve** (PLAN 584
  M21): both take the level 0.5 (its tail the upper, by convention); a
  `tdigest` level nearer 0 or 1 than `sin²(π/δ)/2` is refused, naming the
  compression that resolves it, its tail mean's split centroid is held to
  its side of the quantile, and its rows are read as themselves until the
  first merge; a `ddsketch` row window too short to identify a level is
  refused, and a row leaving that outweighs what stays has the window's sums
  taken again from its ring. A level's upper edge reads `p (n + 1) <= n`.

- **`dist_fit`'s t and skewed t judge convergence by the trusted-share
  decrement**, the guard the GED, Johnson's SU and the normal inverse
  Gaussian already use (PLAN 584-pre), with the GED's two fixes: the trusted
  rows' curvature moves with the fit, and a row whose update stalls takes the
  location score of its first-order condition. Their old check, a surrogate
  that carried every row's score to the fit by the curvature at the fit the
  row was learned at, called a fit converged where the exact decrement of
  every learned row was beyond three times the noise bound: on Cauchy
  streams, 9 checks of 1,428 for the t and 19 for the skewed t, where the
  new guard calls none (over 15 scenarios and 10,710 checks a family, it is
  beyond the bound on 1 and 6). The price is rows withheld on the way in:
  the start trusts no row, so a fit reports once the rows learned since it
  hold half the weight, and again after each far move. Over the same checks
  the share converged went from 92.1% to 90.2% (t) and 82.8% to 78.7%
  (skewed t), the exact decrement at or under the bound on 98.9% and 88.2%.
  Near the skewed t's bound of the skew the share withheld about doubles
  (df 5, half-life 1,500: 11.5% at `lambda` 0.9, 42.2% at 0.98, against
  6.1% and 26.0%), and a fit in a slowly moving tail can wait a long time
  after a re-anchor (one test stream: rows 650 to 1,096 withheld at an exact
  decrement 0.19 to 0.30 of the bound).
  Only rows' withheld status moves, and with it every field of the rows
  that change status; the fit itself does not move. The state of each t
  target grows from 120 to 152 bytes, of each skewed-t target from 168 to
  208. Under the other families nothing moves. Moves: `dist_fit.loc_*`,
  `dist_fit.scale_*`, `dist_fit.df_*`, `dist_fit.lambda_*`, `dist_fit.q*`,
  `dist_fit.es*`, `dist_fit.pit_*`, `dist_fit.log_score_*`,
  `dist_fit.withheld_reason_*`.

- **`dist_fit`'s convergence check seeks the sample's maximum inside the
  parameters' bounds** (WAVE-19). A shape parameter was held only when it
  sat exactly on its bound with its score pushing out; a row that left it a
  hair inside (the t's `df` at 1.0015 on a tail past Cauchy's) had the
  decrement count the unbounded step far past the bound, 94 times the noise
  bound where scipy's bounded maximum gained 0.98 of it. Now a step that
  would cross a bound is held there and the rest re-solved; inside the box
  the check is the old one to the bit. Over 11,424 checks a family against
  the exact decrement in the box, the t converges on 10,235 (10,204 before)
  and the skewed t on 10,089 (9,285), none beyond three times the bound
  either way; the skewed t gains most on Cauchy streams (163 of 714 checks
  converged to 531). Johnson's SU moved on 147 of 143,541 checks in the
  tests, the GED and the NIG on none. Only rows' withheld status moves, and
  with it every field of the rows that change status. Moves:
  `dist_fit.loc_*`, `dist_fit.scale_*`, `dist_fit.df_*`,
  `dist_fit.lambda_*`, `dist_fit.nu_*`, `dist_fit.gamma_*`,
  `dist_fit.delta_*`, `dist_fit.a_*`, `dist_fit.b_*`, `dist_fit.q*`,
  `dist_fit.es*`, `dist_fit.pit_*`, `dist_fit.log_score_*`,
  `dist_fit.withheld_reason*`, `dist_fit.settled_frac`.

- **`emit_breaks` takes an explicit `breaks_half_life=inf` beside a kind
  that decays nothing** (PLAN 584; review 2026-11-29, §3). `break_wald`
  compares a fit at the breaks' memory with one at four times it; at an
  infinite memory the two are one fit and the statistic is 0/0, so it is
  null, as it already was under `half_life=inf` on a kind that decays. Beside
  `sarima` or `garch` an explicit `inf` was refused too, which left the
  CUSUMs run once (Brown, Durbin and Evans' test) unreachable there. One
  rule now holds for every kind: an infinite memory the spec wrote keeps a
  null `break_wald` beside its CUSUMs; an infinite memory that is only the
  kind's nature (no `breaks_half_life` given) is still refused, and the
  refusal names both ways out. Held by `cusum · sqrt(r)` equal to the running
  sum of the studentized residuals before each row on `sarima`.

- **`rp.ops.ewm_profile`'s harmonic variance is null where the fit has no
  freedom left at the row's phase** (PLAN 584-tr; the trade-off review of
  2026-11-29, item 4). With as many rows as terms, or with a phase held by
  one row while the others' weight has decayed away, the fit passes through
  the rows that weigh at the phase, and the variance there is 0 whatever the
  noise: rounding decided between a read of about `1e-19` and a null, and
  13 of 40 reads of a state fixture's stream differed between macOS and
  Windows. The fit keeps `G₂ = Σ (w d)² z zᵀ` beside its Gram, and the
  variance and standard deviation are null where `c(φ) = 1 − zᵀ G⁻¹ G₂ G⁻¹
  z`, the share of the rows' noise variance the variance keeps (its mean
  is `c(φ) σ²` under rows of equal noise: 0.6266 against `c = 0.6270` over
  20,000 draws), is within `1e-12` of 0. On a bin's indicator basis `c` is
  `(V1² − V2) / V1²`, so this is the bucket form's rule that a bin one row's
  weight fills reads no variance. A rule on the row count reads two of the
  review's four cases: four rows a third of the period apart, read at a
  phase one of them holds, and a fourth row of weight `1e-30`, whose read
  was `5.6e-16`. `c(φ)` is `1 − Σ aᵢ²` for the fit's weights at the phase,
  which sum to 1, so it is below 0 where the fit reaches across a gap
  between its rows; such a read is not 0 by construction and is kept. A
  mean, and the bucket form, do not move. Helpers move: `rp.ops.ewm_profile`'s
  variance or standard deviation with `harmonics`, null at a phase whose
  fit has no freedom (none was in a release).

- **The names added since 2.0.0 follow one grammar** (PLAN 589; the user,
  2026-11-29). None of them was in a release, so none is read under its old
  name. Parameters: `ops.invert`'s `xtol`/`rtol` are `abs_tol`/`rel_tol`
  (Polars' `is_close` words); `ddsketch`'s `alpha` is `relative_accuracy`;
  `realized`'s `lm_confidence=0.99` is `lm_alpha=0.01`, the test's
  significance; `garch` and `dcc`'s `start_rows`/`start_span` are
  `warm_rows`/`warm_span`, and `dcc`'s `margin_start_*` are `margin_warm_*`
  (the withheld reason was already `below_warm_rows`); `dcc`'s `a`, `b`, `g`
  are `alpha`, `beta`, `gamma`, and its `coef` fields `coef_alpha`,
  `coef_beta`, `coef_gamma`; `garch`'s `max_horizon_work` is
  `max_forecast_work`; `glm`'s `step_cap` is `max_step`;
  `ModelBank.vector_ar`'s `periods` is `steps`; `bandit`'s `l2` is `ridge`
  and its policy `"eps_greedy"` is `"epsilon_greedy"`;
  `hoeffding_tree_classifier`'s `leaf_prediction` words are `"majority"`,
  `"naive_bayes"` and `"adaptive"` (default), where they were `"majority"`,
  `"nb"` and `"nba"`; `ops.bspline`'s `extrapolate` is `extrapolation`;
  `ops.interactions`'s `cols` is `inputs`; `eval.diebold_mariano`'s `hln` is
  `harvey_correction`. Output fields: `garch` and `dcc`'s `variance_<t>`,
  `variance_h<h>_<t>` and `variance_sum_h<h>_<t>` are `var_<t>`,
  `var_h<h>_<t>` and `var_sum_h<h>_<t>`; `garch`'s `std_resid_<t>` is
  `zscore_<t>`; `gmm`'s `log_density` is `loglik` and its `membership_<j>`
  `p_<j>`; `bandit`'s `prob` is `p_arm`; `spectral`'s `power_<t>_p<i>` is
  `power_p<i>_<t>`; `emit_target_weight`'s `weight_<t>` is
  `weight_sum_<t>`; `power_variation`'s `n_<t>` is `n_kish_<t>` (Kish's
  effective count, which a term may not be named); the withheld reason
  `input_negative` is `feature_negative`. Defaults: `bandit`,
  `half_space_trees` and `random_cut_forest` take `seed=None`, which is 0,
  as `kmeans`, `hmm` and `gmm` do; `gmm` writes `reg_covar=1e-6`,
  `delta_bic=10.0`, `n_init=1`, `max_iter=100` and `tol=1e-3` in its
  signature; the resolved `gmm` covariance reads `"full"`. `ar(select=)`
  gains `"hqic"`, as `vector_ar`'s. The API snapshot lists each
  `drift_options` key by `drift_kind`. A state a kept schema holds names a
  renamed `garch` or `glm` setting by its old key and loads under the new one.

- **Adaptive first-principles start and refit gates replace fixed row windows in
  `garch`, `dcc`, `glm`, and `expectile`, alongside principled warmups, Kish
  `df_NW`, and zero-weight gating across binning, changepoints, trees,
  conformal, and `rp.eval`** (PLAN 587):
  - **`garch`, `gjr`, `egarch`, `figarch`, and `dcc`**: lowered the minimum
    start floor from 50 to 1, extended α = 0.001 expected Fisher-information
    standard-error localization (including exact Student-t Fisher information
    and variance-targeting ARMA(1,1) SE) alongside LR and Newton decrement, and
    replaced the fixed 2,000-row (`garch`) and 500-row (`dcc`) defaults with
    adaptive doubling gated on quadratic-basin RPEM handoff Fisher/Bollerslev–Wooldridge
    sandwich SEs bounded by `max_state_bytes` (explicit `warm_rows` and
    `warm_span` unchanged).
  - **`glm` and `expectile`**: removed the fixed `max(200, 10*k)` refit
    default and the hard `k > 100` cliff in favour of adaptive doubling batch
    IRLS refits gated on Kish effective sample size / leverage
    (`max_i h_i <= 1/16`) and `max_state_bytes` (improving `glum_twenty` by
    30–52% across all 24 metrics and `canonical_links.twenty_features` by 56%).
  - **Bin warmups, `bocpd`, trees, conformal, `rp.eval`, and `ModelBank.check()`**:
    `dependence` derives `bin_warm_rows = max(ceil(125 * max(B_x, B_y)^2 / 32), 5 * B_x * B_y)`;
    `marginal` derives `bin_warm_rows = ceil(125 * B^2 / 32)`, every edge's rank
    standard error within a quarter of a bin (bit-identical `1,000` at default
    `bins = 16`; a default `bin_budget` cuts is said in a warning); `bocpd` `KnownVariance` warms in 2 rows independent
    of dimension `d`; `hoeffding_tree_classifier` and `hoeffding_tree_regressor`
    skip cap rechecks when 0 leaves are capped and scale cadence by
    `ceil(grace_period) * max(1, n_active_leaves)`; `conformal_p_window_rows`
    scales to `ceil(10 * h)` under finite row-clock `half_life`;
    `diebold_mariano`, `clark_west`, and `giacomini_white` gate HAC degrees of
    freedom and `min_samples` on Kish `n_eff` under `half_life`; `metrics`
    (its `pinball` loss too) and `interval_metrics` exclude zero-weight rows from
    `min_samples` and `ssc`; and `ModelBank.check()` uses MacKinnon finite-sample
    critical values down to `n = 25` and a 5% Lasso solve-failure rate.
    At a `bins` other than 16 `marginal`'s edges move, and with them every
    column of `ModelBank.marginal()`; `bin_warm_rows=1000` restores 2.0.0's.
    Helpers move: `rp.eval.metrics`, `rp.eval.diebold_mariano`,
    `rp.eval.clark_west`, on rows of weight 0 or under `half_life`. Moves: `marginal.*`, `bocpd.*`.

- **Pre-release parameter naming consistency across unreleased post-2.0.0
  APIs** (PLAN 588): renamed 15 unreleased parameter surfaces for cross-library
  consistency without touching any stable 2.0.0 parameter (`rheon.corr` is
  unstable, so `epps_invert`'s `L`, which 2.0.0 had, is renamed, and `L=`
  now fails with a `TypeError`):
  `rp.stream.merge(by -> group)`; `rp.ops.stl`/`mstl(window -> window_rows)`;
  `CommonKwargs` `feature_ks_window`/`feature_ks_recent` →
  `feature_ks_window_rows`/`feature_ks_recent_rows`; `rp.spec.realized`
  `lm_window` → `lm_window_rows` and `lm_beta` → `lm_alpha` (the significance, one minus the old confidence);
  `rp.spec.kalman` `alpha`/`beta`/`kappa` → `ukf_alpha`/`ukf_beta`/`ukf_kappa`;
  `rp.spec.huber(huber_norm -> norm)`;
  `ModelBank.vector_ar(stderr -> se)`; `rp.ops.ewm_profile(buckets -> bins)`
  (its `offset`, Polars' word, kept); `rp.corr.epps_invert(L -> lags)`;
  `rp.eval.classification_metrics`/`reliability_bins(n_bins -> bins)`;
  `rp.ops.bspline`/`natural_spline`/`hinge(col -> input)` and
  `interactions(sep -> separator)`; `rp.spec.hmm`
  `covars_prior`/`covars_weight` → `covariance_prior`/`covariance_weight`;
  `rp.spec.hoeffding_tree_regressor(min_samples_split -> min_child_weight)`;
  and `rp.spec.spectral` splitting `scaling="lomb_scargle"` into
  `method: Literal["dft", "lomb_scargle"] = "dft"`.

- **The window operators live in `rheon.polars.ops` alone; the root names
  2.0.0 exported are deprecated** (PLAN 579; the user, 2026-11-24).
  `rp.ewm_mean`, `rp.ewm_quantile`, `rp.ewm_rate`, `rp.ewm_std`,
  `rp.ewm_sum`, `rp.ewm_var` and `rp.increment` still work, each issuing a
  `RheonDeprecationWarning` that names its new path, `rp.ops.ewm_mean` and
  the rest, and each gives the same expression as before; the next major
  release removes them. They leave `rheon.polars.__all__`, so
  `from rheon.polars import *` no longer brings them. `rp.rewm_mean`,
  `rp.rewm_sum` and `rp.rewm_rate` still refuse the call, now naming
  `rp.ops.ewm_mean(..., reverse=True)` and the rest. The operators added
  since 2.0.0 are in `rp.ops` only: `rp.ops.cross_mean`,
  `rp.ops.cross_quantile`, `rp.ops.cross_rank`, `rp.ops.cross_ref`,
  `rp.ops.cross_std`, `rp.ops.ewm_moments`, `rp.ops.ewm_profile`,
  `rp.ops.rolling_max` and `rp.ops.rolling_min`, as `rp.ops.tick_sign`,
  `rp.ops.run_length` and the clock operators already were. An operator's
  error message names it by its `rp.ops` path.

- **`deco`'s `rho` reads the equicorrelation: the ratio of the weighted
  means** (PLAN 551; the user, 2026-11-22: "Replace rho with the ratio").
  The row's estimate `u`, Engle and Kelly's eq. 20, is a ratio over one row
  and reads toward 0 whatever the half-life or the number of series (1/3 at
  a true 0.6 for two series, 0.41 for many). `rho` was its EW mean, or the
  linear recursion on it targeted at that mean with `alpha + beta < 1`, so
  it settled at `E[u]`: two-thirds of the truth, a bias of this library's
  two departures from the paper, whose maximum-likelihood fit of the
  intercept and of `alpha + beta` rescales `u`. `rho` is now `EW(A)/EW(V)`,
  `A` the row's mean off-diagonal product and `V` its mean square (between
  blocks `EW(C)/sqrt(EW(V_A) EW(V_B))`): the weighted Gaussian
  maximum-likelihood estimate over the window, held to scipy's to 6.6e-9.
  Under `"linear"` it is the DCC recursion of `Q` averaged to two scalars,
  `N` and `D`, held to the full `n x n` recursion to 1e-11 and within
  2.7e-3 on average of the paper's eq. 7 on it. On five series alternating
  0.2 / 0.6 it settles at 0.198 and 0.607 where it read 0.130 and 0.381; on
  ten series alternating every 1,200 rows its error falls from 0.171 to
  0.098 (`"ew"`) and from 0.162 to 0.074 (`"linear"`), and to 0.105 and
  0.089 under t-tails of 4 degrees of freedom. After a step it reaches the
  midpoint between the two levels in one half-life, as an EW mean does: a
  median of 99.5 rows at a half-life of 100, where the old level, settling
  short of the truth on both sides, read 95. The level learns from a row
  only once the standardizer's weights hold a Kish size above 5, where a
  standardized row's fourth moment exists, and while no level has a value
  `withheld_reason` reads `below_warm_rows`; a half-life under 1.71 rows
  never learns. `u` does not move. A state saved by 2.0.0 or earlier
  switches to the ratio on load with its level restarted, since the sums
  the ratio needs are not in it: its standardizer, `u` and `weight_sum` go
  on as saved, and the level starts empty and relearns from the next rows
  under the same warm-up, `rho` null and `withheld_reason` `below_warm_rows`
  until it has a value. Moves: `deco.rho*`, `deco.loglik`,
  `deco.coef`, `deco.withheld_reason`.

- **`corrchange`'s monitor and sequential tests hold their level at every
  span length and correlation** (PLAN 553). Both papers' statistics compare
  a correlation of a span's or a period's first few rows with a reference,
  and a correlation of two rows is `±1` whatever the data: Wied, Krämer and
  Dehling's monitor flagged 26% of stable spans of 100 rows at a
  correlation of 0.9 and 41% of spans of 8 rows at 0, and Wied and
  Galeano's detector 23% to 33% of stable cycles at `boundary_gamma = 0.45`
  and a correlation of 0.6, at every history up to 1,000 rows, each at a
  nominal 0.05. (1) `kind="monitor"` is the linear form of the same test,
  the CUSUM `max_j |Σ_{t≤j} ξ_t| / (√T·D̂)` of the delta-method series `ξ`
  their proof reduces the statistic to, against the Kolmogorov quantile
  less `0.5826/√T` (a maximum over `T` rows, where the quantile is of a
  supremum): measured at 0.006 to 0.046 of stable spans in every cell of 8
  to 1,000 rows, Gaussian, `t_5`, GARCH and both scales doubling, and power
  0.42 / 0.83 for a jump from 0.5 to 0.7 at 200 / 500 rows. The same CUSUM
  of `x̃² − ỹ²` is read beside it: where the two columns' scale ratio
  moved, which takes `ξ` off its null law (0.93 of spans of 1,000 rows
  flagged at 0.9 with one scale doubling, nothing else moving), the flag
  is withheld, null, and `withheld_reason` names it `scale_ratio_moved`, a
  new reason, named where no bank gate withheld the row. (2) `kind="sequential"` compares the
  monitored rows' correlation with the history's on Fisher's scale, each
  at its own variance: `((k − 3)/√(m − 3))·|atanh ρ̂_k − atanh ρ̂_h|·(1 −
  ρ̂_h²)/D̂` against Wied and Galeano's boundary at `b = (k − 3)/(m − 3)`,
  and their critical value at the period's information `(K − 3)/(m − 3)`
  (unchanged where `monitor_rows = window_rows`): 0.047 to 0.083 of stable
  cycles at every `boundary_gamma`, histories of 50 to 1,000 rows, Gaussian
  and GARCH; heavy tails at a short history are left, 0.121 at 50 rows of
  `t_5`. The first three monitored rows report nothing, as the first did;
  `monitor_rows` is at least 4 between pairs (2 under `scalar`), since a
  shorter period could report nothing. (3) No least count of rows is
  added: a span or history too short for a verdict is tested and cannot
  flag, by the statistic's own bound. Every number is held against its
  third-party pieces: statsmodels' `breaks_cusumolsresid` and
  `S_hac_simple`, numpy's `arctanh` and the information scipy's `pearsonr`
  puts on Fisher's `z`, and scipy's exact `permutation_test` for the window
  kind's `perm_block`. A state saved by an earlier build loads as it was
  and goes on under the new statistics; what it keeps of the old ones is
  where they flagged (the count since the last flag, and a sequential
  cycle's start). The new reason is a new word of the one `withheld_reason`
  `Categorical`, every value as it was. Moves: `corrchange.stat`,
  `corrchange.crit`, `corrchange.flag`, `corrchange.since_flag`,
  `corrchange.since_change`, `*.withheld_reason`.

- **`rp.stream.with_windows(..., save_state=...)` returns the newest
  stamp's rows** (PLAN 567). At the end of the whole input, the windows
  looking back that waited on the last stamp (under `closed="right"` or
  `"both"`) were held in the state and came out with the next run. A run
  resumed on an input whose row of a group so read is at that stamp, in the
  same session, is refused by row, so no row can join them: they are now
  read as they stand, and the rows whose windows
  have all resolved leave with this run, the last stamp's included. Only the
  rows with a window looking ahead still open are saved. One run equals any
  split into saved runs, to the bit, at every split point between stamps;
  each such group keeps the stamp it was read at. A run that the slice
  `head(n)` stopped holds its rows as before.
- **A zero-weight row leaves the clock where it was**, in the wording of
  the docs: the `weight` parameter's, `embargo`'s, `rows_zero_weight`'s and
  two Notes said it advanced the clock. The behavior is as it was.

- **`skip_learned` (and `--skip-learned`) keeps a row one spec has not
  learned** (PLAN 566). A row was kept only if every spec that reads a
  clock had it after its group's last clock, so one spec's tie at its last
  clock dropped a row that another spec, grouping differently, had not
  learned, though the bank takes that row. A row is now dropped when any
  spec has it strictly before its group's last clock, and kept when at
  least one spec has it after, in a group it has not seen, or on a null
  clock. A row of weight 0 at a last clock is kept too, unless a spec
  learned it at a positive weight there: it learns nothing and counts in no
  clock, so the predict rows of `rp.stream.embargo` survive a resume. A
  spec that has already learned a kept row learns it again, the cost of one
  list of rows for every spec. A row that was kept is still kept.

- **`bocpd` takes its hazard in rows or on the clock** (PLAN 547).
  `hazard_rows` is the expected rows between changepoints, `H =
  1/hazard_rows` the chance of a break after each row of positive weight on
  any clock: Adams and MacKay's hazard, per observation, and the default
  (250) where neither is given. `hazard` is now a clock parameter like every
  other: the expected clock time `τ` between changepoints, rows without a
  clock, the column's units on a numeric clock, a duration on a temporal
  one, the step of `dt` into each row carrying the chance `1 − exp(−dt/τ)`
  of a break before the row is read, a row of weight 0 in no step. A
  duration `hazard` reads as it did. A number `hazard` read as rows on
  every clock; for that reading, give `hazard_rows` (the builder's default
  now writes neither, so a spec that gave no hazard is unchanged). A number
  `hazard` without a clock or on a numeric one is now the clock form: on
  steps of one unit it is the per-row form at `hazard_rows = 1/(1 −
  e^{−1/τ})`, `run_mode` the same, `run_mean`, `loglik` and the predictive
  means to rounding (5e-14 measured), and `p_change` read without the mass
  the per-row form leaves at `r = 0`, `p_rows = H + (1 − H)·p_clock`; on
  irregular steps the gaps enter. A number `hazard` on a temporal clock is
  refused as every clock parameter's plain number is, and `hazard` beside
  `hazard_rows` or `hazard_col` is refused (a column falls back to
  `hazard_rows`). A state file a release wrote reads its number `hazard`
  as `hazard_rows`, which it meant, and loads beside the builder's default
  spec as before. Moves: `bocpd.p_change`, `bocpd.run_mode`,
  `bocpd.run_mean`, `bocpd.loglik`, `bocpd.pred_*`.

- **Every state file is written in one envelope** (PLAN 542). A bank's
  state, a window run's, a `rp.stream.refresh_time` run's and the new
  pipeline checkpoint are each a MessagePack map whose first three entries
  are `magic` (`"rheon-state"`), `kind` (`"bank"`, `"windows"`,
  `"refresh_time"` or `"checkpoint"`) and `version`, and whose last is the
  xxh3 checksum of every byte before it. A load reads the three from the
  file's first bytes before decoding anything, so a file of another kind is
  refused by name ("these bytes are a with_windows run's state, not a model
  bank's state") and a newer one by its number. The schema moves 71 -> 72
  (`rheon.schema_version()`; no model's state moved), a window run's state
  11 -> 12, and a `refresh_time` state 1 and 2 -> 3, which gains the
  checksum and names its clock's kind `clock_kind`. Every file saved before
  loads as it did, to the bit, and saves the new form: a bank file of schema
  61 to 71, a window run's state of version 9 to 11, and a `refresh_time`
  state of version 1 or 2. A bank's JSON export (`write_json`) carries the
  same head: its `magic` reads `rheon-state` where it read
  `polars-online-bank`, and `schema_version` is `version`.

- **A window run's state is no longer unstable** (PLAN 542). Its file loads
  in every later release, as a bank's does, with frozen states of every
  version held to their loaders; the formula tree inside a window run's
  state or a bank's is promised with it. `with_windows` with `load_state`
  or `save_state`, and `ModelBank.save`, `save_bytes`, `write_json`, `load`
  and `load_bytes` of a bank holding a formula target, no longer issue
  `UnstableWarning` under `RHEON_WARN_UNSTABLE=1`. A formula target's
  written form in a TOML config is stable too, so the command line gives no
  notice for it.

- **The build and development py-polars moves 2.0.0 -> 2.1.0** (task 540).
  The declared range `>=1.37.0,<3` is unchanged: rust `polars` 0.55.2 and
  `pyo3-polars` 0.28.0 are still the newest crates, and the wheel's own copy
  of Polars never meets the user's. `docs/VALIDATION.md` is regenerated on it.
- **A row of weight 0 counts in no clock, on every model** (hard rule 9;
  the user, 2026-11-21: "the next row should decay as if they were not
  present"). Such a row is still predicted, as `predict` predicts it from
  the rows before it, but no model sees it: the next row steps from the
  last row that weighed more than 0, so it is one step on a row clock, one
  gap under `gap_cap`, and one session change or step back for the session
  and step-back rules; no model, window, diagnostic, readiness wait, `coef`
  cadence or row held under `embargo` or `label_clock` counts it, and
  `weight_sum` does not decay over it. Before, the row was stepped at
  weight 0 and every memory decayed over its step, which moved every later
  row of every model that decays: on a row clock by a step of its own, on
  a time clock by the rounding of `λ^a·λ^b` against `λ^(a+b)` where no cap,
  session or window intervened, and by a whole capped step where one did.
  A zero-weight row that steps back is no longer refused or restarted on,
  and one at a session change takes no session's rule. Under `embargo` and
  `label_clock` it releases the held rows whose wait it has seen out before
  it is scored, and is held for nothing and counts in no `max_held_rows` or
  `labels_missing`, where it was held and learned as a step. Without
  `coef_every`, `coef` sits on the chunk's last row of positive weight. The
  data summary still counts the row (`rows_processed`, `rows_zero_weight`,
  the clock's range), and the window formula kinds, which take no weights,
  read every row as Polars' `ewm_mean_by` and `rolling_*_by` do. `audit`
  counts nothing of such a row, its clock step included, and `hawkes`
  keeps no carry of its own (its state is 8 bytes shorter). Measured by
  `scripts/compare_outputs.py` against the build before (arm64, polars
  2.0.0; 20 kinds, 8,000 rows, 3 groups, chunks of 700, gaps past the cap,
  a save and load): a stream with no row of weight 0 moves 0 ulps on every
  field; with 0.5% of the rows at weight 0, each fit field moves where it
  moves by a median 2 to 8 ulps and at most 5.8e-11 relative (`huber`), and
  `weight_sum` and `settled_frac` by up to 0.15 relative where a zero-weight
  row sat in a gap past the cap; `ewridge` and `rls` on the smoke stream by
  up to 1.1e-2 and 7.8e-2. On a row clock the moves are of the order of the
  weights themselves. A state saved by an earlier build after rows of
  weight 0 loads and goes on under the new rule, from the clock those rows
  left (rule 5's twenty-fifth exception: on a time clock its fits within
  3.4e-15 of a fresh run and `weight_sum` within 0.30, on a row clock its
  fits within 0.31). `seqtest` moves only through the residuals it
  compares: where two models' absolute residuals nearly tie, the moved
  residuals can change which is smaller, and the win then counts on the
  other side, so both win counts move by one and the leading side's
  e-value moves from that row on (in the release workload, `kalman`
  against `ridge`, whose residuals move from the zero-weight row 51 on:
  row 158's `|resid_b| - |resid_a|` was 8.5e-4 and is now -1.2e-3, and
  row 248's flips too). Moves: `bocpd.*`, `corrchange.*`, `deco.*`,
  `ew_class.*`, `ew_cov.*`, `ewridge.*`, `ftrl.*`, `glm.*`, `hawkes.*`,
  `hmm.*`, `holt.*`, `huber.*`, `kalman.*`, `kmeans.*`, `lasso.*`,
  `marginal.*`, `micro.*`, `pa.*`, `quantile.*`, `rcov.*`, `rls.*`,
  `seqtest.log_e_*`, `seqtest.wins_*`, `sgd.*`.
- **`hmm` under `covariance_type` `"full"` and `"diag"`, in a model that
  learns, forgets each state's covariance toward a prior,** where it kept a
  ridge that decayed with the state's data (stabilized forgetting, Kulhavý
  and Zarrop, 1993): a state reads `(W·M + P₀·diag(ψ))/(W + P₀)` after the
  row's decay, with `ψ` the features' pooled within-state variance and
  `P₀` the new spec option `prior_rows`, the number of features by default.
  A state that wins no rows for a while reads a broad density near
  `diag(ψ)`, where it collapsed onto its first row back: on simulated
  streams a regime absent 20 to 500 half-lives was recovered in 136 of 144
  `full` runs where 60 were (`diag`: 136 where 108), and three ways the
  ridge went NaN are gone (a constant feature, a feature that sticks, long
  gaps at 13 features or more). With no decay it is scikit-learn QDA's
  `reg_param = P₀/(W + P₀)` toward `diag(ψ)`. From 13 features the factor
  form moves its prior back by one factorization when it drifts 1/16 from
  its target (a posterior within 0.009 of the exact recursion). With
  `means` and `covs` given, each state's prior is the covariance it was
  given, rescaled as the rows' variances move: where the regimes differ in
  correlation alone a learning filter's share in the true state is 0.976,
  where it was 0.948.
  `precision_prior` stays required: the ridge under `"tied"` and with
  `learn = False`, and elsewhere only where every `ψ` is 0. Schema 70: a
  state saved earlier loads with a prior seeded from its moments and goes
  on under it, not as the old build would. Moves: `hmm.filtered_state*`,
  `hmm.predicted_state*`, `hmm.state`, `hmm.loglik`, `hmm.coef`.
- **`ModelBank.skip_learned` and the command line's `--skip-learned` refuse a
  spec with `session` or `restart_after_step_back` unless the caller
  declares that the clock runs on,** by `skip_learned(frame,
  clock_runs_on=True)`, `--clock-runs-on`, or the config key
  `clock_runs_on = true`. They keep a row whose clock is after its group's
  last one, which is right only where, within a group, the clock never goes
  back. Those two settings let it start again lower, at a session change or
  a large step back. On such a stream the rule dropped the next session's
  unlearned rows (0 kept of 300 on three days whose clock restarts daily)
  and kept learned ones, and the bank took them without a word. The input
  and the state cannot tell that stream from one whose clock runs on across
  sessions, where the rule is exactly right, so the caller says which. A
  call that was right before, under those settings, now needs the argument.

### Added

- **`max_held_rows` under `embargo`, the held rows a part of the cap of their
  own** (PLAN 585 H): beside `max_state_bytes` the rows held for their labels
  split what the settings leave with the model, so a model past its default
  beside a held queue past half the cap (32 MiB at the ceiling) could not be
  configured. Under `embargo` or `label_clock`, `max_held_rows` now counts
  the rows inside the cap as that many at the most bytes a held row takes,
  said at the call, and the model keeps the rest; under `embargo` a chunk
  past it is refused whole, and `held_overflow="drop_oldest"` is refused.
  A bound that refuses is a setting of the run, left out of a load's
  comparison. No output moves.
- **`Bank::is_broken`** in `rheon-polars` and `rheon-bank` (PLAN 585): whether
  a chunk was refused after the bank learned part of it, after which every
  call is refused until a saved state is loaded.
- **`dist_fit`: an online distribution fit per target** (PLAN 558). The
  family is `"normal"` (the weighted mean and variance), `"t"` (Student's t,
  with `df_<t>`) or `"skewt"` (Hansen's skewed t, with `df_<t>` and
  `lambda_<t>`), `"ged"` (the generalized error distribution, with
  `nu_<t>`), or `"johnsonsu"` (Johnson's SU, with the skew `gamma_<t>` and
  the tail `delta_<t>`, its shape identified by the one-sided score test of
  the normal on the target's weighted skewness and kurtosis), or `"nig"` (the
  normal inverse Gaussian, with scipy's `a_<t>` and `b_<t>`, its quantiles
  and shortfalls by quadrature, its checks Johnson's SU's). Each row reports `loc_<t>` and `scale_<t>`, the quantiles
  `q<level>_<t>`, the lower-tail expected shortfalls `es<level>_<t>`, and the
  row's own `pit_<t>` and `log_score_<t>`, all from the fit before the row. A
  target the fit cannot yet report names its reason in `withheld_reason_<t>`
  (`no_weight`, `min_weight`, `degenerate_variance`, `not_converged`,
  `shape_unidentified`). A value of a fit that reports but is past the float
  range (the t's shortfall at `df` 1, where the tail has no mean; a quantile
  at a level so near 0 or 1 that it overflows; the log score of a value so far
  out on a thin tail that it is below the most negative double) is null, the
  row's other values report, and the target's reason is `infinite`, so such a
  value is told from a fit withheld (PLAN 584-pre); the t's and Johnson's SU's
  log scores stay numbers where `z²` alone overflows. The t and skewed t are fitted by Newton steps on their
  weighted likelihood, with a convergence guard; the skewed t's `lambda` is
  released only where the joint Wald test of `(df, lambda)` against the normal
  identifies the skew. Checked against scipy's and arch's weighted fits, and
  against mpmath where scipy is inexact. `es_levels` names the shortfalls'
  levels, `floc` fixes the location as scipy's `fit(floc=)` does. Its limit:
  a short memory, where sampling noise alone moves a fit by its trust
  radius: at a half-life of 20 rows on t(4) streams the t withheld 8% to
  14% of its rows as `not_converged`, the skewed t 22% to 28%.

- **`sarima`, a seasonal ARIMA with exogenous features, estimated online**
  (task 487): for each target statsmodels' `SARIMAX(order, seasonal_order,
  trend="n")`, its `features` the `exog`. A start maximizes the conditional
  sum of squares on the buffered slots and is accepted where every
  coefficient's standard error, each feature's standardized, is at most
  `max_se` (0.1) and each factor pair passes a likelihood-ratio test at
  χ²₂'s 0.999 point; a recursive step a slot follows it. `params` filters
  at given parameters by the exact Kalman filter instead.
  `enforce_stationarity` and `enforce_invertibility` (on) hold the factors
  as `SARIMAX`'s transforms do; `spacing` is the clock units a slot (required
  on a temporal clock), a null target a slot not observed. No decay. Each
  row reports `pred_<t>` and `resid_<t>` before it is learned, `coef` the
  parameters. State before the start `9 (2 + k)` bytes a buffered slot, then
  `9 (n + 2 + n² + L (6 + 2k))` a target, held to `max_state_bytes`. Held to
  `SARIMAX.fit` within the accepted standard errors over fifty seeds, and to
  `SARIMAX.filter` at given parameters (schema 72; fixtures
  `sarima_buffering`, `sarima_filling`, `sarima_estimated`).
- **`gmm`, a Gaussian mixture learned one row at a time** (task 506):
  `n_components` components over `features`, `covariance_type` `"full"`,
  `"diag"`, `"spherical"` or `"tied"`, named as scikit-learn's
  `GaussianMixture` names them (`reg_covar`, `n_init`, `seed`, `max_iter`,
  `tol`). A start by batch EM from seeded k-means++ starts is taken once the
  fit with `n_components` beats the fit with one fewer by `delta_bic` (10)
  of BIC and its components are told apart; the mean form of online EM
  follows. Each row reports, before it is learned, `cluster`, `loglik`, the
  Mahalanobis `dist` and the responsibilities `p_<j>`; `coef` each
  component's weight, mean and covariance. State `24 (3K + Kk + c)` bytes
  and the start's buffer, `8 (k + 1)` a row, held to `max_state_bytes`.
  Held to scikit-learn's `GaussianMixture` for each covariance type
  (schema 72; fixtures `gmm`, `gmm_diag`, `gmm_spherical`, `gmm_tied`,
  `gmm_buffer`, `gmm_full_buffer`, `gmm_held_out`).
- **`rp.ops.invert` and `rp.ops.unknown`: an equation of the row solved for
  one unknown** (task 563): `rp.ops.invert(f, equals, lo, hi,
  increasing=...)` gives, row by row, the `x` in `[lo, hi]` where
  `f(x) = equals`, `f` a Polars expression in `rp.ops.unknown()` (or a
  function returning one) of `+ - * /`, `**`, `abs`, `exp`, `log`, `sqrt`,
  `rp.ops.norm_cdf` and columns, evaluated in Rust with no Python call a
  row. A root is given only where the function's own rounding fixes it to
  `abs_tol` and `rel_tol`, else null, never clipped to the bracket;
  `detail=True` gives the certified bracket, the evaluations and a
  `withheld_reason`. Computed by `rp.stream.with_windows`. Held to scipy's
  `brentq` on a seeded monotone closed form.

- **A supported Rust interface to the model bank: the `rheon-bank` crate**
  (PLAN 591), for a Rust program that runs the bank without Python, such as
  a live runner fed by its own parser. Two interfaces, each documented with
  what it is tied to:
  - **Plain Rust columns**, tied to no Polars version. A `Batch` of named
    columns (`f64`, every integer width, `bool`, `&str`, and the integers of
    a `Datetime` in its unit and zone, a `Date` or a `Duration`, with a
    mask for missing values) goes to `Bank::predict`, `fit_predict` or the
    learn-only `fit`; each spec's `Output` holds its fields as plain
    vectors with their type and validity. `Spec::from_json` reads the JSON
    `json.dumps` writes of a builder's dict, a bare `Infinity` included,
    and the text the new `rheon.spec.to_json(spec_or_list)` writes: the JSON
    `ModelBank` hands its native bank, an infinity as the string `"inf"`.
    `Bank::load_bytes` and `save_bytes` read and write the state files
    `ModelBank.save` and `load` use, byte for byte. `groups`,
    `drop_groups`, `rows_fed`, `solve_failures`, `set_threads` and
    `take_notices` complete it, under one `Error` with a `kind`. The batch
    goes through the same frame adapter and the same bank calls as the
    Python package's, so the outputs are the same to the bit: held so on a
    realistic stream of six model kinds, on every frozen bank state's
    continuation, and by a Python test that continues a state saved here in
    a Rust program and loads the state it saves back.
  - **Arrow**, in `rheon_bank::arrow`: an `ArrowChunk` of `polars-arrow`
    arrays and the `ArrowBank` calls `predict_arrow`, `fit_predict_arrow`
    and `fit_predict_arrow_with`, returning one `StructArray` a spec. Its
    types are `polars-arrow`'s at the version rheon pins, and they change
    when that pin moves.
  - The crate is not on crates.io; a program depends on it by git or path.
    It is an ordinary Rust library (an rlib), linked with the Polars it pins
    into the program; no new library is linked into the wheel or the
    command line. On one thread, 12 banks fed 50 to 200 rows a call (126
    on average) take 2.45 ms a poll through the plain columns, against 2.24
    ms through Arrow arrays built beforehand: about 18 us a call, of which
    the batch is 5, the chunk built from it 5 and the output's vectors 4
    (`cargo run --release -p rheon-bank --example facade_overhead`, the
    median of 600 polls, M4 Pro, load about 5).

- **Wave 6 feature additions: step-back policy, basis expansion, streaming
  classification metrics, hierarchical parent priors, bounded `ewridge` QP,
  stable `FormulaTarget` wire format, and embargoed fixed-lag smoothing**
  (PLAN 571, 572, 574–577, §27.5; all new options default off so existing
  outputs and saved-state layouts are unchanged):
  - **Per-group step-back skip policy** (PLAN 571): `on_step_back="error"|"skip"`
    across `ModelBank` specs, `with_windows`, `merge`, `refresh_time`, and
    `bars`, composable with `restart_after_step_back` (skips stale rows within
    the threshold, restarts beyond it), emitting one summary `ReadinessWarning`
    per chunk when rows are skipped and persisting skip counts across save/load.
  - **Stateless basis-expansion operators** (PLAN 572): `rp.ops.bspline`,
    `rp.ops.natural_spline` (pure-Python Householder QR, zero NumPy),
    `rp.ops.hinge`, and `rp.ops.interactions`, verified against `scipy` and
    `scikit-learn` across 6 × 50-seed oracle grids (`<= 7.15e-14`).
  - **Streaming classification metrics and clocked-embargo calibration HAC**
    (PLAN 574): `rp.eval.classification_metrics` and `rp.eval.reliability_bins`
    using per-class `TDigest` sketches for ROC-AUC and Average Precision PR-AUC
    plus exact uniform-bin ECE, MCE, and Brier (verified against `scikit-learn`
    across 2 × 50-seed oracle grids), plus clock-duration Bartlett HAC over
    `2 * embargo` in `emit_calibration` bounded by `max_state_bytes`.
  - **Hierarchical parent priors on `ewridge`** (PLAN 575): `prior_from`,
    `prior_weight`, `prior_include_intercept`, and dynamic `List(Float64)`
    `coef_prior` column with topological DAG execution, strictly causal
    pre/post capture (zero lookahead even on `W == 0` cold-start rows), exact
    sum-scale normal equations composing with standardization, windows, linear
    `constraints`, and QP bounds, `ModelBank.predict` cold-start borrowing, and
    a 50-seed `scipy` oracle grid (`<= 1.12e-13`).
  - **Box bounds and fixed slope sum on `ewridge` and `rheon.gram.solve`**
    (PLAN 576): `coef_min`, `coef_max`, and `coef_sum` solved by a pure-Rust
    warm-started primal active-set QP (`kkt_err <= 4.22e-15` across a 50-seed
    `scipy` SLSQP oracle grid), switching default readiness to `min_weight` and
    refusing incompatible least-squares uncertainty flags, `constraints`,
    `evidence`, and `feature_sets`.
  - **Stable `FormulaTarget` serialized wire format** (PLAN 577): removed the
    unstable-format CLI warning and locked all `FormulaTarget`, `Node`, and
    `OpKind` wire representations under an exhaustive Rust contract test.
  - **Fixed-lag smoothing under `embargo` and look-ahead formula targets**
    (PLAN 496 / §27.5): `kalman` and `hmm` specs with `smooth_lag` now run
    under `embargo` and look-ahead formula targets by emitting parallel
    list-typed smoothed fields (`List(List(Float64))` for `smoothed_coef` /
    `smoothed_se_coef`, `List(Float64)` for `smoothed_state<j>`, and
    `List(<clock>)` for `smoothed_for*`, `null` on zero-release rows) with full
    `LastRow` persistence and zero change to non-delayed flat outputs.

- **Wave 5 feature additions across covariance, window operators, Kalman,
  diagnostics, forecast comparison, regimes, changepoints, regressions, and
  clustering** (PLAN 517–525; all new options default off so existing outputs
  and schemas are unchanged):
  - **`ew_cov` uncentered covariance and Gaussian log-likelihood** (PLAN 517):
    `stats=["raw_cov"]` emits uncentered `raw_cov` (RiskMetrics EWMA) and
    `stats=["loglik"]` emits Gaussian log-likelihood beside `mahal`, verified
    against `scikit-learn` and `scipy.stats.multivariate_normal.logpdf`.
  - **Window operators** (PLAN 518): `rp.ops.rolling_quantile` (exact windowed
    quantile with Polars `interpolation=`), `rp.ops.rolling_rank`, and
    count-weighted `rp.ops.ewm_mean(adjust=True)`, verified exact against Polars.
  - **`kalman` prior and innovation diagnostics** (PLAN 519): `coef_prior` on
    linear, EKF, and UKF `kalman`, plus linear `emit_loglik` and `emit_mahal`,
    verified against `filterpy` across 12 × 50-seed oracle grids (`<= 2.1e-14`).
  - **Specification, calibration, and influence diagnostics** (PLAN 520):
    Engle's ARCH LM (`emit_arch_lm`, `arch_lm_lags`), White's test
    (`emit_white`, `white_interaction_terms`), Spiegelhalter's logistic
    calibration z-test (`emit_spiegelhalter`), Cook's distance
    (`emit_cooks_distance`), and per-coefficient DFBETAS (`emit_dfbetas`),
    verified against `statsmodels` and `mapie`.
  - **Forecast comparison tests** (PLAN 521): `rp.eval.diebold_mariano` gains
    Harvey-Leybourne-Newbold finite-sample scaling (`harvey_correction=True`), Student-t
    reference (`reference="t"`), custom `loss` (`"squared"`, `"absolute"`,
    `"pinball"`, `"linex"`, or callable), and one-sided `alternative`; new
    `rp.eval.giacomini_white` (pure-Python HAC Wald conditional predictive
    ability test) and `rp.eval.mean_seqtest` (anytime-valid bounded-mean CM-EB
    and betting tests), verified against `dieboldmariano` and `statsmodels`.
  - **`hmm` and `bocpd` extensions** (PLAN 522, 523): `hmm` adds fixed-lag
    smoothed probabilities (`smooth_lag`), `covariance_type="spherical"`,
    partial parameter learning (`params` `"t"`/`"m"`/`"c"`), and conjugate prior
    weights (`means_weight`, `covariance_prior`, `covariance_weight`); `bocpd` adds
    negative-binomial run-length hazard (`hazard_kind="neg_binomial"`,
    `hazard_k`, `hazard_p`), known-variance normal-normal conjugate emission
    (`obs_var`), and atomic runtime `HeldCap` under top-level `max_state_bytes`.
  - **Regression variants** (PLAN 524): MacKay empirical-Bayes
    `ewridge(evidence=True, evidence_prior=...)` with `pred_std_<t>`,
    `lasso(positive=True)`, redescending `huber` norms (`"tukey"`, `"andrews"`,
    `"hampel"`, `"ramsay"`), Polyak-Ruppert averaged `pa` and `sgd`
    (`average=True`), and `sgd` `l1` elastic-net, `schedule="optimal"`, and
    importance-invariant updates (`invariant=True`), verified against
    `scikit-learn` and `statsmodels`.
  - **Smaller options across existing models** (PLAN 525): `kmeans` fixed
    `centers`/`learn`/`emit_distances`/`emit_inertia` (`n_clusters` then
    optional, `len(centers)`), `ew_class` fixed
    `priors`/`reg_param`/`var_smoothing`, `holt` `start="known"` with
    `forecast_spans`, `corrchange` Holm-Bonferroni (`alpha_adjust="holm"`) and
    `emit_n_flagged`, and standalone rolling two-sample KS feature health
    (`feature_ks_window_rows`, `feature_ks_recent_rows`) bounded by top-level
    `max_state_bytes`.

- **Nonlinear observation filters (EKF and UKF) on `kalman`** (PLAN 497):
  `rp.spec.kalman` accepts GLM observation `family` (`"gaussian"`, `"poisson"`,
  `"gamma"`, `"binomial"`, `"tweedie"`), `link`, `dispersion`, `var_power`,
  `filter` (`"ekf"` or `"ukf"`), `ukf_rule` (`"scalar_index"` default — 4.07×
  faster than `"merwe"` at `k = 20` on arm64 and feature-order invariant — or
  `"merwe"` with `ukf_alpha`/`ukf_beta`/`ukf_kappa`), and `ukf_noise`
  (`"expected"` or `"plugin"`). Composes with fixed-lag RTS smoothing (`smooth_lag`), uses
  pure-Rust `libm` transcendentals, leaves linear `kalman` bit-identical, and
  matches `filterpy` within `1.32e-15` across 9 × 50-seed oracle grids
  (x86-64/aligned timings owed at task 583).

- **HyperLogLog++ and sliding-window distinct-count sketches in `audit`**
  (PLAN 509; the user, 2026-11-21 and 2026-11-27). `rp.spec.audit` gains
  optional `distinct_precision` (`8` to `16`, off by default),
  `distinct_window_rows`, `distinct_window_size`, `closed` (`"right"` or
  `"both"`), and `max_state_bytes` (default 256 KB, ceiling 64 MiB). When
  enabled, `ModelBank.audit(table="columns")` reports `approx_n_unique`
  (`Float64`) beside `n_unique` and `fit_predict` emits per-row out-of-sample
  `approx_n_unique_<col>`; when off, default schemas, outputs, and existing
  state fixtures are unchanged. Uses SplitMix64, HLL++ dense bias tables with
  `libm::log`, zero-weight skipping, atomic `HeldCap` checks, and `merge` /
  `pooled=True` for plain and clock-windowed sketches (`distinct_window_rows`
  pooling refused); held to `datasketch` `HyperLogLogPlusPlus` within `1e-12`
  relative across 50 seeds. Arm64 release (1 column, `p = 12`): off 94.1
  ns/row (unchanged), plain 109.7 ns/row (+15.6 ns, 13.4 KiB/col), sliding
  row window 136.1 ns/row, sliding clock window 202.6 ns/row (x86-64/aligned
  timings owed at task 583).

- **`rheon.spec.krls`, online kernel ridge regression** (PLAN 502):
  predicts one or more numeric targets with RBF, Laplacian, polynomial or
  linear kernels (`kernel`, `gamma`, `degree`, `coef0`, `ridge`,
  `fit_intercept=True`). In ALD mode (`max_atoms=100`,
  `ald_threshold=1e-3`, optional `half_life` / `lam`), admits dictionary
  atoms by approximate linear dependence in whitened Cholesky form with
  weighted centering and exact Givens updates when `lam == 1`, with or
  without the intercept. In sliding-window mode (`window_rows` or
  `window_size`, `closed="right"` or `"both"`, no decay), maintains the
  exact window kernel Cholesky factor by orthogonal Givens updates on row
  expiry and Schur-complement intercept elimination, matching
  `sklearn.kernel_ridge.KernelRidge` on the same rows. Optional
  `emit_n_atoms=True` writes the pre-row atom or window count as `n_atoms`.
  State is bounded by `max_state_bytes` (256 KB default, 64 MiB ceiling),
  with atomic admission on `window_size`; supports all residual
  diagnostics, `embargo`, `label_clock`, formula targets and `half_life`
  grids. Schema 72 (unreleased).
- **`dependence` (`rp.spec.dependence`) and `ModelBank.dependence()` for online
  nonlinear dependence** (PLAN 510; the user, 2026-11-27). Measures every
  `(feature, target)` pair before each row is learned using any subset of five
  measures: plug-in binned mutual information in nats (`"mi"`, default),
  Miller-Madow bias-corrected MI (`"mi_mm"`, unit weights without decay; null
  while any non-unit positive weight is active), Spearman's rho (`"spearman"`),
  Kendall's tau-b (`"kendall"`, maintained incrementally in `O(W)` per enter and
  leave), and Chatterjee's xi (`"xi"`, ties in `x` broken deterministically by
  arrival order). Ratio-form MI uses `libm::log` for cross-platform bit
  stability, with per-cell row counts and cancellation resumming under windows.
  The tables take `bins` and `target_bins` bins. Bin edges may be fixed upfront (`bin_edges`, `target_bin_edges`) or learned (`bin_rule`, `"quantile"` or `"fixed"`)
  once from `bin_warm_rows` (default
  `max(ceil(125 max(B_x, B_y)² / 32), 5 B_x B_y)`) or `bin_warm_span` clock units under `"quantile"`
  or `"fixed"`. Rank measures run over `window_rows` or `window_size`
  (`closed="right"` or `"both"`), with periodic per-row refresh for Spearman
  and xi via `rank_every_rows` / `rank_every`; `ModelBank.dependence(spec,
  group=None)` always returns fresh exact reads as a tidy DataFrame. State is
  bounded by `max_state_bytes` (default 256 KiB, ceiling 64 MiB) with atomic
  live enforcement and half-cap warnings under `window_size` or `bin_warm_span`
  (schema 72, unreleased; 5 new frozen state fixtures). Verified across 50
  seeds against `sklearn.metrics.mutual_info_score` (`< 5e-16`),
  `scipy.stats.spearmanr` (`< 6e-17`), `scipy.stats.kendalltau` (`< 3e-17`),
  `scipy.stats.chatterjeexi` (`0`), and `scipy.stats.entropy` (`< 1e-12`).
  Arm64 release (`k = 10, T = 1, 16 × 16, W = 1,000`, 0 steady-state allocs/row):
  9.5 µs/row (23.8 KiB) MI decayed, 9.3 µs/row (64.1 KiB) MI+MM windowed,
  45.0 µs/row (98.2 KiB) ranks at `rank_every_rows=10` (260.5 µs at 1), and
  54.5 µs/row (130.6 KiB) combined at `rank_every_rows=10` (269.3 µs at 1).
- **`hoeffding_tree_classifier` and `hoeffding_tree_regressor`: online Hoeffding trees under a per-group byte cap** (PLAN 503; the user, 2026-11-27).
  - `rp.spec.hoeffding_tree_classifier` fits Domingos and Hulten's Very Fast Decision Tree (VFDT) with per-feature per-class Gaussian observers (`n_splits = 10`), information-gain, Gini or Hellinger (2-class) splits (`split_criterion`; `min_branch_fraction` a side's least share, `max_share_to_split` the majority share past which a leaf does not try), and majority-class, naive Bayes or adaptive naive Bayes (`"adaptive"`, default) leaf predictions, naive Bayes from a leaf weight of `nb_threshold`; both trees take `max_depth`. Writes `ew_class`'s outputs (`class`, `p_<label>` per declared class, `weight_sum`, `settled_frac`, `withheld_reason`) with no `coef`. Uses null-split merit `0.0` under `merit_preprune = True`, leaves zero-weight rows out of every count and observer bound (hard rule 9), and keeps deactivated leaves permanently inactive.
  - `rp.spec.hoeffding_tree_regressor` fits an incremental mean-leaf regression tree per target with bounded Quantization Observers (`radius = 0.25`, `max_slots = 32`) and variance-reduction splits (`min_child_weight = 5.0`), scoring the exact symmetric partition `{slots <= i - 1} | {slots >= i}` via prefix/suffix merges with unaliased child statistics. Supports multiple targets, sparse nulls, formula targets, and all residual diagnostics (linear-only readings refused, no `coef`).
  - Both models enforce `max_state_bytes` (default 256 KiB, ceiling 64 MiB; multi-target regressors divide the group cap equally across targets; `hoeffding_tree_regressor` warns when `len(features) >= 20` and `max_state_bytes < 1 MiB`) by pausing splits and deactivating the lowest-promise leaves' observers (rechecked every `ceil(grace_period) * max(1, active leaves)` learned rows, persisted in state) rather than refusing rows. Both take frequency weights, refuse `half_life`, `lam`, `min_settled_frac` and hard windows, and route every transcendental through pure-Rust `libm` for cross-platform bit-identity. Two `ModelState` variants added in schema 72 (unreleased) with frozen fixtures (`hoeffding_tree_classifier`, `hoeffding_tree_classifier_capped`, `hoeffding_tree_regressor`, `hoeffding_tree_regressor_capped`, and `bank_hoeffding_tree`).
- **`bandit`, `half_space_trees` and `random_cut_forest`: contextual bandits and streaming anomaly detectors** (PLAN 504, 507; the user, 2026-11-27).
  - `rp.spec.bandit` fits disjoint per-arm exponentially weighted ridge models whose data decays and whose ridge prior does not (`arms` the arms it chooses among, `arm` the column of each row's logged arm, `reward` its logged reward's; `policy="linucb"` default, `"lints"`, `"epsilon_greedy"`), emitting out-of-sample `arm`, `score`, `score_<arm>` (and `p_arm` under `"epsilon_greedy"`), with counter-based Philox4x64-10 draws keyed by spec name, each decision of positive weight drawing afresh, for chunk-invariant reproducibility. Supports decay (`half_life`/`lam`), frequency weights, `fit_intercept`, and `max_state_bytes` (default 256 KiB, ceiling 64 MiB). Verified against `mabwiser` and longhand definitions across 50 seeds.
  - `rp.spec.half_space_trees` implements Tan, Ting and Liu's Half-Space Trees with fixed tumbling reference/working windows (`n_trees=10`, `height=8`, `window_rows=250`, optional per-feature `limits`, Philox4x64-10 seeding), emitting normalized anomaly `score` in `[0, 1]` after the first tumbling window (`below_warm_rows` until warm). Matches `river.anomaly.HalfSpaceTrees` to the bit on shared trees.
  - `rp.spec.random_cut_forest` implements Guha et al.'s Robust Random Cut Forest (`n_trees=40`, `tree_size=256`, `shingle_size=1`, Philox4x64-10 seeding) with the cut dimension drawn in proportion to its bounding-box span and incremental CoDisp scoring (`score >= 0`, `below_warm_rows` until `shingle_size` consecutive rows fill the buffer). Both anomaly models enforce `max_state_bytes` at spec validation (up to 64 MiB ceiling), ignore zero-weight rows (hard rule 9), and add schema-72 (unreleased) frozen fixtures (`bandit`, `half_space_trees`, `random_cut_forest`, and `bank_bandit_anomaly`).
- **A second robust standard error, the M-estimators' sandwiches, cluster-robust errors, linear equality constraints, and top-level `max_state_bytes`** (PLAN 512, 516; the user, 2026-11-27; review 584).
  - `robust_se_types` lists the members to write, from `"hc0"`, `"hc2"` and `"cluster"`. `se_coef_hc0` is 2.0.0's column on every spec, the out-of-sample residual's meat (HC3's numbers in MacKinnon and White's taxonomy); `se_coef_hc2` divides each residual by the row's own `error_inflation`, unbiased for the noise under the fit as it is: at a half-life of 20 rows it read 0.97 to 1.01 of the coefficients' true variance where `hc0` read 1.07 to 1.09. The in-sample HC0 to HC2 divide by a leverage that holds only where a row's weight is its noise's inverse, and read 0.77 to 0.92 under decay, so `"hc1"` and `"hc3"` are not offered.
  - `huber` (the Huber norm) takes `emit_robust_se`: its `se_coef_hc0` is the M-estimator's sandwich, the scores `clamp(e, ±c)` over the bread of `1{|e| <= c}` at the cut each row was scored at, held to statsmodels `RLM`'s. `quantile` takes it too: the scores `tau - 1{e <= 0}` over the Gram, over the errors' density at the quantile squared, a recursive Epanechnikov kernel estimate at Hall and Sheather's bandwidth (its quartiles from two sketches of `|e|`, about 10 KB a slot), within 3.4% of statsmodels `QuantReg`'s `vcov="robust"`.
  - `"cluster"` writes `se_coef_cluster`, the cluster-robust sandwich with each session a cluster (it needs `session`; a value that returns after another is a new cluster), `(k+1)^2 + k + 1` numbers a slot whatever the number of sessions, no small-sample factor: statsmodels `OLS`'s `cov_type="cluster"` with `use_correction=False` on sorted clusters, within 1.6%.
  - `constraints` on `rp.spec.ewridge`, `rp.spec.rls`, and `rheon.gram.solve` imposes exact linear equality constraints `C beta = d` via closed-form KKT / null-space projection on the Gram system (zero extra state bytes for the solver beyond the constraint matrix, compatible with decay, windows, and uncertainty outputs), verified against `statsmodels` `RecursiveLS(constraints=)` and `GLM.fit_constrained`.
  - `max_state_bytes` is promoted to top-level `Spec` / `CommonKwargs` so every model and diagnostic buffer shares one uniform per-group byte-cap parameter (schema 72, unreleased; new frozen fixtures `bank_robust_se_types` and `bank_constrained`).
- **Streaming and evaluation interval/loss scores, plus asymmetric, multi-level and p-value conformal variants** (PLAN 513, 515; the user, 2026-11-27).
  - `emit_metrics` now accepts either a boolean (`True` keeps the exact 2.0.0 `ic`/`r2`/`hit_rate` trio and state layout) or a list choosing from `["ic", "r2", "hit_rate", "mae", "pinball", "log_loss", "coverage", "width", "winkler"]`, with optional `metric_quantiles` (`pinball_q<tau>_<slot>`) and pure-Rust `libm::log` streaming `log_loss` on binary logistic models (clipped to `[eps, 1 - eps]` matching `scikit-learn`). `rp.eval.metrics()` and `rp.eval.window_metrics()` gain `mae`, `pinball`, and `d2_pinball` without changing default outputs, and `rp.eval.interval_metrics()` adds `coverage`, `mean_width`, `winkler`, and equal-count size-stratified coverage (`ssc`).
  - `conformal` accepts either a scalar float (2.0.0 bit-exact legacy outputs and state) or a sorted list of levels in `(0, 1)` emitting non-crossing `lo_c<lvl>_<slot>`, `hi_c<lvl>_<slot>`, and `coverage_c<lvl>_<slot>`. `conformal_symmetric=False` adds signed lower/upper tail multipliers compatible with `conformal_rate="auto"`, `embargo`, and `label_clock`. `emit_conformal_p=True` emits out-of-sample unsmoothed conformal p-values over a bounded row ring (`conformal_p_window_rows`, default 1,000) or clock span (`conformal_p_window_size`) enforcing `max_state_bytes` and hard rule 9. Verified across 50-seed oracle grids against `scikit-learn`, `river`, `mapie`, and `crepes` (schema 72, unreleased; new frozen fixture `bank_conformal_scores`).
- **`emit_target_weight` writes `weight_sum_<target>`, the weight that target's
  `min_weight` reads** (PLAN 568; the user, 2026-11-23, from a workload
  report on 2.0.0). A row whose target is null teaches that target nothing
  but still adds to the shared `weight_sum`, so a row could show
  `weight_sum` above `min_weight` and `withheld_reason = "below_min_weight"`
  together, with nothing in the output naming the number below the floor.
  The field sits beside `weight_sum`, per instance, with its meaning: the
  target's own weight where the model keeps one, and `weight_sum` itself in
  `seqtest`, `hawkes` and `dcc`, which gate every target on the shared
  weight. Refused, by name, for a model with no target and for `marginal`.
  Off by default; off, a spec and a state file are written byte for byte as
  before, and no output moves. A learn mask is the `weight` column, as
  before: a row of weight 0 is scored and teaches nothing.
- **`ftrl(standardize=True)`** (PLAN 569; off by default, so every output
  and state of a spec without it is unchanged to the bit): the FTRL update
  runs on the features standardized against their EW moments with the row
  admitted, `sgd`'s scaler and unit of weight, so `l1`, `l2`, `alpha` and
  `beta` act on each feature in units of its spread and `l1` zeroes a
  coefficient by that evidence rather than by its units. The fit stays in
  the standardized coordinates, where `l1` acts (it is not moved to the
  caller's units after a warm-up, as `sgd`'s and `pa`'s are); `coef` reads
  it out with the moments as they stand. Its state gains the scaler and
  its warm-up count, written only when on (schema 72, unreleased; fixtures
  `ftrl_standardized` and `ftrl_standardized_warming`): `2k + 1` doubles
  of moments and three of count, about `24·k` bytes. Per row on arm64
  (one thread, the model alone, min of 9, squared loss, half-life 100):
  off 53/112/488 ns at k = 5/20/100 against the base's 51-56/111-113/487;
  on 78/182/775 ns, 1.5-1.6 times off.
- **`isotonic`, isotonic regression kept online: the monotone calibrator**
  (PLAN 573; the user, 2026-11-23). Each target is fitted as the best
  non-decreasing (or, with `increasing=False`, non-increasing) function of
  one feature, on the rows before each row, and read at the row's feature:
  scikit-learn's `IsotonicRegression(increasing, y_min, y_max,
  out_of_bounds)` with the rows' weights. Ties in the feature are pooled,
  then scipy's pool-adjacent-violators (Busing 2022) runs over the distinct
  values line for line, and the fit is read as `numpy.interp` reads it;
  beyond the rows' range it is null (`out_of_bounds="nan"`, withheld as
  `not_identified`) or the nearer end (`"clip"`). Over every row, a
  `window_rows` or `window_size` window (with `closed`), or a decay, the
  last two together if wished: a decay keeps each row's weight scaled from
  an origin on the clock, so no weight is touched on a row. Its state, the
  distinct feature values without a window or a clock window's rows, is
  held to `max_state_bytes` as the rows go in (said past half, refused past
  it); round a continuous score in the query to bound it. Against
  scikit-learn: with no decay and no repeated value outside a window, and
  under every window, each prediction is a longhand transcription of what
  scikit-learn runs to the bit, and scikit-learn is that transcription to
  the bit, fused or not, so the only gap is the multiply-add the arm64
  wheels of scipy and numpy fuse (8.3e-16 at worst on targets of order 1);
  ties without a window and a decay agree within 2.1e-15. Each learned row
  refits in full: about 2 ns a distinct value held on arm64 (2.0 µs a row
  at 1,000 values, 16 µs at 8,000), 3.4 ns a row under a window, and no
  allocation a row. The design and its open questions are in
  `docs/records/ISOTONIC-DESIGN.md`.
- **`holt` fits a season, a damped trend and Holt-Winters' fixed forms**
  (PLAN 488, part 2). `seasonal="add"` or `"mul"` with `seasonal_periods`
  values over `period` clock units and a `seasonal_half_life`;
  `damping_half_life` damps the trend; `start="known"` takes the initial
  states (`initial_level`, `initial_trend`, `initial_seasonal`) and
  `start="heuristic"` fits them to a target's first rows as statsmodels'
  `initialization_method="heuristic"` does, withholding those rows as
  `below_warm_rows`. Under either start every gain is the fixed one, and on
  a row clock at weight 1 the predictions are statsmodels'
  `ExponentialSmoothing`'s with the same parameters to the bit on Linux
  x86-64 (nine forms: no, an additive or a multiplicative season, by no,
  an additive or a damped trend); `ETSModel`'s within 8 ulps for its forms
  without a multiplicative season, whose seasonal update it forms from
  the new level; each seasonal form is held over 50 seeds in the oracle
  ledger. A row's phase is read from its raw clock value, in
  integers on a temporal or integer clock. A multiplicative season's row
  whose target, or whose level or factor after the update, would be 0 or
  below is predicted and not learned, with the new `withheld_reason`
  `target_not_positive`, the one reason that stands beside a prediction, a
  word of the one `withheld_reason` `Categorical`, so no spec's dtype moves. `max_state_bytes`
  (256 KB) bounds the state, 16 bytes a seasonal value a target and the
  heuristic start's held rows, and refuses a spec past it with the bytes
  it needs. Multiplicative trends, learned parameters and the error type
  are not in this part. State schema 72, not yet released, carries them
  (`holt`'s cfg and state gain the new fields at their end; a state of 71
  or earlier loads as the warm, unseasoned form it was). A spec that gives
  none of the new keys is unchanged.
- **`vector_ar`, a vector autoregression with online Granger tests**: a
  VAR(p) of the targets together, by exponentially weighted least squares on
  lags the model keeps itself, with the features as exogenous regressors in
  every equation and the constant under `fit_intercept`. Its fit is one
  `ewridge` over the regressors and the targets, solved on the regressors on
  `ewridge`'s schedule and defaults (`solve_every`, `max_rows_between_solves`), so its running means hold the targets'
  co-moments beside the regressors'. Each declared test
  (`causality=[{"caused": ..., "causing": ...}]`) writes its statistic and
  p-value on every row, read at the last solve from one Cholesky factor
  with no restricted fit run, as `causality_kind` `"f"` (the default) or
  `"wald"` (statsmodels' `test_causality`) or the single-equation
  `"ssr_f"`, `"ssr_chi2"` and `"lr"` (`grangercausalitytests`); the F and
  χ² tails are written on the `libm` crate and read for output only.
  `select` chooses the order by AIC, BIC, HQIC or FPE at each solve, as
  `VAR.select_order` does, with Kish's count. `emit_se_coef` is
  statsmodels' `bse`. `ModelBank.vector_ar` reads the impulse responses and
  their standard errors (orthogonalized too, with `Σ_u`'s own estimation
  term), the forecast-error variance decomposition, the companion matrix's
  eigenvalues, the long-run mean, every order's criteria and a test of any
  two sets from the moments as they stand, with nothing kept for them. With
  no decay it is statsmodels' `VAR` on the same rows: coefficients within
  1e-12, standard errors within 1e-11, tests within 1e-11 and their
  p-values within 1e-10, the reads within 1e-10. A row of weight 0 or with
  a target null learns nothing and is not a lag (`missing="drop"`), the row
  with a target null still predicted; a session change or a capped gap
  empties the lags and keeps the fit; `embargo` is refused; the fit is read
  once its Gram is positive definite, withheld as `not_identified` before,
  with no count of rows; the tests need `df = n − (d + 1) > 0` at Kish's
  count `n`. Under decay the F test at 5% rejected 4.4% at an effective 199
  rows and 3.6% at 39. `window_size` is `ewridge`'s snapshot window. The
  state, `8kp` bytes of lags, the fit over `K = kp + e + k + 1` slots and
  the last solve's read, is held to `max_state_bytes` when the spec is
  built: ten series at ten lags (462,088 bytes) are refused by default.
  New in the state at schema 72 (unreleased): the `VectorAr` variant, with
  its frozen fixtures.
- **`kalman`'s fixed-lag smoother, `smooth_lag`** (task 496): on the row
  that completes `L` observations of a target after an earlier one, the
  coefficients at that earlier observation estimated from every row up to
  this one, by the Rauch-Tung-Striebel recursion run back `L` observations
  over a ring of each observation's gain `G_n = P_n Fᵀ (P⁻)⁻¹`, `F` the
  filter's own map between observations (its transitions and re-maps).
  Fields `smoothed_coef`, `smoothed_se_coef` (under `emit_smoothed_se`) and
  `smoothed_for_<t>`, the clock of the row described, written on the line
  of the row that completed the lag and never fed back: every prediction is
  the filter's, to the bit. A row of weight 0 or a null target takes no
  slot and counts in no lag; a value describing a row `min_weight` withheld
  is null. The ring's bytes are held to `max_state_bytes` (256 KB a group by
  default, 64 MiB at most) when the spec is built. Refused under
  `covariance_form="square_root"`; beside `embargo`, `label_clock` or a
  formula target, where a row can release several held rows, the smoothed
  fields are lists, one element a released row.
  `ModelBank.smoothed_tail` reads the last `L` observations from the state.
  Exact against the whole-prefix smoother written from the filter's pairs
  with LU gains: within 2.3e-15 on a random walk and 1.6e-13 under
  `share_p`. New state rides on schema 72 (written only when a spec sets
  `smooth_lag`).
- **Shrinkage covariance on `ew_cov`, and as `ew_class`'s shrinkage** (task
  511): `shrinkage="ledoit_wolf"` (Ledoit and Wolf 2004, §3.3), `"oas"`
  (Chen, Wiesel, Eldar and Hero 2010, Eq. 23, in scikit-learn's form, which
  drops the `2/p` terms) or a fixed intensity in `[0, 1]`, toward `μ I`
  (`μ = tr C / p`) or, for a fixed intensity, toward a symmetric positive
  semidefinite `shrinkage_target`. Every second moment `ew_cov` reports --
  `var`, `std`, `cov`, `corr`, `partial_corr`, `mahal`, the components --
  reads `(1 − s) C + s T`, and the new `shrinkage` statistic writes `s`.
  `ew_class` shrinks each class's covariance at its own intensity before the
  ridge, and `"tied"` pools the shrunk matrices by the priors
  (scikit-learn's `LinearDiscriminantAnalysis(covariance_estimator=...)`);
  `"diag"` refuses it. Both intensities read Kish's effective size `W² / Q`,
  the row count at unit weights, kept as of the last learned row so a row of
  weight 0 moves no shrunk output; `weight_sum` and `min_weight` are
  unchanged. At unit weights and no decay the outputs are scikit-learn's
  `LedoitWolf`, `OAS` and `ShrunkCovariance` on the rows read, unwindowed
  and in a hard window. Off by default, and off is the model before it to
  the bit (outputs and state bytes). `"ledoit_wolf"` under `window_size` is
  refused for now: the window does not yet cut the rows' fourth moments.
  The state adds 8 bytes (Kish's size), `8 (p + 1)` under `"ledoit_wolf"`,
  per accumulator or class, and a target's `8 p (p + 1) / 2` bytes in the
  configuration; nothing grows with the stream.

- **`dcc`, dynamic conditional correlation fitted one row at a time** (task
  493, with task 514's recursion): the full correlation matrix of `k` return
  series, Engle's (2002) DCC or, with `asymmetric=True`, Cappiello, Engle
  and Sheppard's (2006) ADCC, `Q_{t+1} = (1 − a − b) Q̄ − g N̄ + a z zᵀ + g n
  nᵀ + b Q_t`, its targets the running means of the rows learned. Each
  series is standardized by its own GARCH(1,1) margin, `garch`'s model
  unchanged (`vol`, `dist`, `truncation`, `variance_targeting`,
  `margin_warm_rows`, `margin_warm_span`), or taken as a standardized
  residual already (`margins="none"`). Each row reports, before it is
  learned, every series' variance, every pair's correlation `corr_<a>_<b>`
  and its Gaussian log-density; `coef` holds `alpha`, `beta` (and `gamma`). The
  parameters are given (`alpha`, `beta`, `gamma`) or learned by recursive
  quasi-likelihood, `θ ← Proj_H(θ + r H⁻¹ g)` with the expected information,
  after a start of `warm_rows` rows (from 64, doubling) or a `warm_span`
  fitted by the model's own projected Fisher scoring. Both are held at
  every row in `α, β, γ ≥ 0`, `α + β + δ γ ≤ 1 − 10⁻⁴`, `δ` the largest
  eigenvalue of `Q̄^{−1/2} N̄ Q̄^{−1/2}`, exactly where every `Q` is positive
  definite. A Student-t margin fitted at or below 4 degrees of freedom is
  said once, as a warning. A decay (`half_life` or `lam`, required, `"inf"`
  for none) acts on the targets, the weight and the gain; no rolling window,
  since the estimate's sensitivities cannot have a row taken back out.
  State: `32 k² + 96` bytes for DCC and `48 k² + 144` for ADCC, learned
  (`16 k² + 64` and `24 k² + 72` given), the margins' 168 a series, and
  each start's buffer until it is fitted (`8 (k + 2)` bytes a row of the
  correlation's, 16 a row a series of the margins'), held to
  `max_state_bytes` (256 KB; at most 64 MiB). Against the batch quasi-likelihood fit written from the definition
  and maximized by scipy, on 50 simulated
  series of each of six forms at 10,000 rows, every parameter was within two
  of its standard errors on all 50 (largest gap 1.17 SE under normal
  innovations, 1.95 under t(5)). The start reports only a recursion its rows
  identify, by the condition and no count of rows: its fit is withheld
  (`not_identified`) until its likelihood ratio against constant
  correlation reaches χ² at 0.999, and is stepped from only at its
  optimum; a start that fails keeps its buffer and tries on twice its
  rows, then on the latest the cap holds. Cost (arm64, one
  thread, best of three runs of 200,000 rows): 0.4 µs a learned row at two
  and three series, 1.0 to 1.3 µs at five, 5.0 to 6.5 µs at ten, half that
  given, 1.7 µs at three with GARCH margins; no allocation.

- **`corrchange` on the clock: `window_size` and `monitor_span`** (PLAN
  553), in place of `window_rows` and `monitor_rows`, a number of the
  clock's units or a duration. A `"monitor"` span and a `"sequential"`
  history run from their first row through the first at least
  `window_size` after it (on a clock of one unit a row, `window_size = n`
  is `window_rows = n + 1` to the bit); a period ends at the first of
  `monitor_span` and `⌊m·monitor_span/window_size⌋` rows, its critical
  value read at its own `m`; `"window"`'s two windows are `(t − 2D, t − D]`
  and `(t − D, t]`, its held permutation value rescaled to each report's
  counts by `√((1/n₁ + 1/n₂)/(1/n₁⁰ + 1/n₂⁰))`. Each is tested at the rows
  it holds, checked against `max_state_bytes` (256 KB by default) as they
  come. A clock window reads both windows whole, `p²` times its rows a
  report.

- **Polars' time-zone support is built in** (PLAN 556; the user,
  2026-11-23). The Rust side's Polars is built with its `timezones` and
  `dtype-date` features. Without them, a cast of a column to a zoned
  `Datetime` came back naive, and a zoned clock cast to its own dtype no
  longer subtracted from a column of nulls; a zoned clock now keeps its
  zone through every cast, as it already did through every path that
  returns a clock (`rp.stream.merge`, `rp.stream.refresh_time`, a bank's
  clocks, `with_windows`, a pipeline checkpoint), which
  `tests/test_zoned_clocks.py` holds on a clock across a daylight-saving
  change. No output moves. The zone data was already linked; on arm64 the
  CLI grows 1.55% and the wheel 1.65% (to 27.0 MB, 77.3 MB installed).

- **A stream's last value carried forward, with its age on the clock**
  (PLAN 556): `rp.stream.merge(..., carry=[...])` and
  `rp.stream.refresh_time(..., age=True)`, so that how stale a value may be
  is a threshold the user writes in Polars, such as
  `pl.col("bid_age") <= pl.duration(seconds=1)`. Under `carry`, each column
  named is filled forward over the merged rows of each `group`, as
  Polars' `forward_fill` fills it (a null is no value, so the value before
  it goes on), and a column `<c>_age` gives the row's clock less the clock
  of the row the value came from, by Polars' own subtraction of the clock's
  dtype (a `Duration` on a temporal clock); before a group's first value
  both are null. Under `restart_after_step_back` a value is carried within
  its day only. Held to the bit against the backward `join_asof` of each
  merged row onto the rows with a value (on the row's place in the merge,
  and on the clock where no two rows share one) and against
  `forward_fill(...).over(by)`, over Hypothesis-drawn streams, clock
  dtypes, ties, nulls, groups and chunkings (`tests/test_stream_carry.py`),
  and in Rust to the definition (`merge/carry_tests.rs`). Under `age=True`,
  each point of the refresh grid gains `<s>_age` (`a_age` and `b_age` under
  `pairs`): `time_refresh` less the clock of the tick `<s>_value` came from,
  held to the backward `join_asof` of each point's completing tick onto the
  series' ticks with a value; the grid's other columns do not move. Both
  are resumable: a merge's state keeps each group's last value of each
  column, with its clock, and a grid's the clock of each series' last tick
  since the last point, one value a column (or a series) a group, whatever
  the stream's length (the scaling cells `merge.carry_groups`,
  `merge.carry_history`, `refresh.age_groups` and `refresh.age_history`).
  The merge state's version does not move, and the refresh state's is 3
  at this release (2.0.0 wrote 1 and 2): a state without the option writes the
  bytes it did, and one saved with it loads only into a call with it (and
  the reverse), refused by name; frozen fixtures `merge_carry`,
  `refresh_time_age` and `refresh_time_age_held` hold each new form. The
  how-to [Merge streams by the clock](docs/how-to/merge-streams-by-the-clock.md)
  gains a staleness example. Its cost on arm64 (M4 Pro, best of 5, load 3,
  the dev-wheel build): carrying two columns of two streams of 2M rows each
  takes 45 ns a row against 25 without, and 60 against 38 under `group` over
  100 groups, about 10 ns a row a column; a merge state of 100 groups
  grows from 3.1 KB to 14 KB with two columns carried. `age=True` takes 51
  ns a tick against 46 on a joint grid of four series, and 182 against 155
  with `pairs`.

- **`rp.ops.fourier` and `rp.ops.calendar_fourier`: Fourier terms of the
  clock** (PLAN 489), the sine and cosine of each row's phase in a fixed
  period or a calendar hour, day, week, month, quarter or year, as plain
  Polars expressions with no state. The phase is reduced in whole numbers
  before it becomes an angle, so its rounding does not grow with the clock;
  the terms are statsmodels' `Fourier` and `CalendarFourier` to the last
  bit, a zoned clock read on its wall clock. They live in `rheon.polars.ops`
  alone.
- **`rp.ops.stl` and `rp.ops.mstl`: STL and MSTL read behind an embargo**
  (PLAN 490), in `rp.stream.with_windows`: on each row, the trend, a season
  or the remainder of statsmodels' `STL` or `MSTL` of the group's last `W`
  learned rows, read `lag` rows back. It runs the operations of
  statsmodels' compiled STL (the authors' Fortran) in their order, so each
  value is within the rounding of those operations of the exact
  decomposition, as statsmodels' is: the two agree to the bit on Linux
  x86-64, and in the last bits on macOS arm64, where statsmodels' build
  fuses some multiply-adds (W14-15: either side within 0.13 of the
  operations' rounding bound on the tests' windows). By default
  `W = 2h + 1` and the lag `h + 1`, `h = max p (s - 1) / 2` the seasonal
  smoother's reach; `closed="left"` by default, so a value reads no row at
  or after its own, where `"right"` reads the row's own value and leaks it
  as a feature of itself. A null learns nothing; a clock break, session
  change or reset empties the ring. A group's state is its ring, `8 W + 24`
  bytes, refused past `max_state_bytes` (256 KB) when the run is built.
  The windows state's version moves (15 at this release), and an older
  one loads as one without a ring. They live in `rheon.polars.ops` alone.
- **`rp.ops.ewm_profile`: a column's EW mean, variance, standard deviation or
  quantile by each row's phase of a period** (PLAN 560), read at the row's
  own phase, one profile per group, in `rp.stream.with_windows`. The
  phase is Polars' `t − t.dt.truncate(period)` less an `offset`, on the
  wall clock of the clock column's own time zone, so a rush hour keeps its
  phase across a daylight-saving change; a week starts on Monday; a
  calendar period (`"1mo"`) is refused. `bins=` keeps a weighted
  Welford mean and variance per phase, or `ewm_quantile`'s sketch for a
  quantile; `harmonics=` fits a Fourier series of `x` and `x²` by EW least
  squares, its variance the fit of `x²` less the fit of `x` squared,
  withheld where negative, where the rows do not pin the curve down, or
  where the fit has no freedom left at the phase (the entry above).
  The harmonic fit keeps its moments about the rows' weighted mean, which
  each row moves by Welford's step: of a level near 100 that moves by
  `1e-3` about its curve, moments of `x` itself kept six of the variance's
  digits (5e-9 relative against an mpmath fit at 60 digits), and Windows
  Server 2022's `exp2`, one ulp from Apple's in a decay, moved a state
  fixture's variance by as much; about the mean it is within 1.6e-15 of a
  fit on the level removed exactly. The shift is one number more in a
  Gram, so the fit holds `8 (p(p + 1)/2 + 2p + 3)` bytes, and a variance's
  `8 p(p + 1)/2` more for `G₂`.
  Each phase decays by the clock's age; `window_size` keeps each phase's
  rows in two stacks, so a row leaves without a subtraction. A phase is
  read once it holds `min_samples` rows. `closed="right"` by default, as
  `rp.ops.ewm_mean`; `"left"` for an adjustment from earlier rows alone. The
  state is bounded by the period's shape and the window and held to
  `max_state_bytes` (a warning at half, a refusal at the cap naming the
  row). Held to Polars' `group_by` over the phase, `zoneinfo` row by row
  across both daylight-saving changes, NumPy's weighted `inverted_cdf`,
  statsmodels' `WLS` on `CalendarFourier`'s basis, chunk invariance, and a
  save and load. `chrono-tz` and `libm`, already in the build through
  Polars and `rheon-core`, are named by `rheon-polars` for the zone and the
  harmonic basis.

- **`rp.ops.rolling_max` and `rp.ops.rolling_min`: the largest and smallest value
  of a window on the clock, or since an event** (PLAN 561, the min and max
  of PLAN 518's window operators). Polars' `rolling_max_by` and
  `rolling_min_by` over every `closed`, held to them bit for bit (on 400
  frames of `0.0`, `-0.0`, `1.0` and `-1.0` too: the earliest row of a
  window wins a tie, and looking ahead the latest), looking back and, under
  `reverse=True`, ahead. With no `window_size` the running form: every row
  since the stretch began, in a few doubles a group. `since=`, an
  element-wise boolean, starts the window over at the stamp of a true row,
  every row of that stamp in; under `closed="left"` or `"none"` the event's
  stamp is null. `since` with `reverse=True` is refused, saying why. A NaN
  or an infinity is read as missing, as for every operator, where Polars
  lets a NaN make the window NaN. A drawdown is the formula
  `pl.col("x") - rp.ops.rolling_max("x", since=...)`. A windowed extremum's
  queue is bounded by `max_state_bytes` (256 KB a group, at most 64 MiB):
  refused when the query is built on the row clock, at the row that passes
  it on a clock; a row costs 112 bytes for one extremum on its own window.
  The windows state's version moves (15 at this release), and an older one
  loads as one without an extremum; the bank's schema stays 72, which no release has written.
  A row of weight 0 in a spec's formula target still moves its window, as
  every operator's does (recorded by a test expected to fail).
- **`rp.stream.bars`: threshold-triggered bars** (PLAN 562). A stream
  operator, beside `refresh_time` and `merge`, that aggregates a stream into
  one row per run of rows whose count (`kind="count"`), sum (`"sum"`, the
  remainder carried as the multiples of the threshold on the running total)
  or signed sum (`"imbalance"`, reset at each bar) reaches `threshold`, a
  number or a column, with `>=`: tick, volume, dollar and imbalance bars.
  A row larger than the threshold stays whole, with `thresholds` counting
  what it crossed. The running total is kept exactly, as Shewchuk's
  expansion sums (`rheon_core::exact`), so the bars are those of exact
  arithmetic and the same bits on every system. Aggregates are Polars'
  `first`, `last`, `min`, `max`, `sum`, `count` and `pl.len()` over
  element-wise inputs, matched to Polars' dtypes and nulls, a float sum
  rounded once as `math.fsum` rounds it. `weight` takes 0 or 1 (a row of
  weight 0 in no bar and no clock), `group` gives each key its bars, bounded
  by `max_state_bytes` a group and `max_total_bytes` for the stream, and
  `session`, `gap_cap`, `max_span`, `restart_after_step_back` and
  `group_close="monotone"` cut a bar short, marked `complete = false`.
  `final=True` emits the bars still open at the end. It streams, resumes
  from a state file of a new kind, `bars`, version 1, and is held to Polars'
  `cum_sum` and `group_by` construction, to the definitions in
  `fractions.Fraction`, and to bar-forge's tick, volume, dollar and
  imbalance bars (a test-only dependency).

- **`rp.ops.tick_sign`: the tick rule, as a window operator** (PLAN 562). A
  row's sign is +1 on a price above its last one within the group and
  session, -1 below it, and over a step of 0 the sign of the last step that
  was not 0; null on a row with no step (a session's first, a missing
  price) and on the rows at the first price until it moves. It is a step,
  as `rp.ops.increment` is: `with_windows` computes it, a window operator's
  input may read it (signed flow, `rp.ops.ewm_sum(rp.ops.tick_sign("price") *
  pl.col("size"), ...)`), and it feeds `rp.stream.bars`' imbalance bars.
  Each tick sign carries its sign in the windows state's `prev`, past the
  increments' previous values, so the layout of a state file is unchanged
  and a state with no tick sign is the bytes it was; a state with one names
  `tick_sign` in its formulas, which an older build refuses by name. Held to
  bar-forge's `tick_rule_signs` (with its first trade's +1 filled in) and to
  Polars' `sign` of `diff` with the last nonzero sign filled forward, to the
  bit.

- **`rp.ops.run_length`, `rp.ops.clock_lag` and `rp.ops.clock_drift`: a stream's health
  as columns** (PLAN 564, part 2). `rp.ops.run_length(x, abs_tol=0.0)` gives each
  row its place in the run of unchanged values it ends, so a frozen feed
  shows as a run that keeps growing: Polars' `rle` read row by row, a run of
  nulls a run of its own, `0.0` and `-0.0` one value, and a NaN, an infinity
  or a value past 1e100 missing, as every operator reads it. `abs_tol` takes two
  adjacent rows within it as one value. `rp.ops.clock_lag(arrival, event,
  half_life=)` is the decayed mean of `arrival - event`, and
  `rp.ops.clock_drift(arrival, event, half_life=)` its weighted least-squares
  slope on the arrival time, null while the arrivals have no spread. Each is
  a group's own, computed a row at a time beside `rp.ops.increment` in
  `with_windows`, and costs 48 bytes (a run) or 88 (a drift) a group. Held
  to Polars' `rle`, numpy's weighted mean and statsmodels' `WLS`. A window
  run's state version moves (15 at this release); an older state loads as
  one without these.
- **`rp.ops.clock_step`: a decayed statistic of a time's steps** (PLAN 564,
  part 3). Each row's step is its time less the time before it in its
  group, and `rp.ops.clock_step(time, half_life=, stat=)` gives the steps'
  decayed mean (`"mean"`), variance (`"var"`) or standard deviation
  (`"std"`), corrected for the weights' count as Polars' `ewm_var` is unless
  `bias=True`, or the decayed weight of the steps of exactly 0 (`"zeros"`)
  or below 0 (`"backs"`). The statistics are `rp.ops.ewm_moments`' decayed
  moments (one term, order 1 or 2), a count the weight of a moments state
  that learns only the steps it counts, so no second running sum is kept.
  A row whose time is missing gives null and the next time takes no step
  across it; the steps start again at a clock break and a reset, as a
  drift's sums do. Held to Polars' `ewm_mean`, `ewm_var` and `ewm_std` of
  `diff()` on a clock of one unit a row, to statsmodels' `DescrStatsW` on a
  temporal clock, chunk invariance and a save at every row. A group's state
  holds the moments' settings and one summary beside the increment's
  previous value, written in the windows state's version (15 at this
  release).
- **`rp.stream.merge`: streams that each run in clock order, merged into one
  stream in clock order** (PLAN 541). It takes any number of frames or
  queries, by position or in a dict of name to frame, and gives every row
  once, at its own clock, with a `source` column naming its stream; columns
  are matched by name, and one a stream lacks is null on its rows. A tie goes
  to the stream given first, then to each stream's own order, so the output
  is `pl.concat(frames, how="diagonal").sort(clock, maintain_order=True)`,
  and eager `merge_sorted` chained from the first stream, to the bit
  (`tests/test_stream_merge.py`, over Hypothesis-drawn streams, clock dtypes
  and chunkings). Clocks must be of one dtype, unit and time zone, and are
  refused otherwise naming the two streams. It runs as an operator of the
  Rust core read as a lazy source, an N-way heap over the heads of one chunk
  of each stream, so its output is the same for any chunking. Each stream's
  clock is read as a bank reads a group's: a step back is refused naming the
  stream and its row, or, past `restart_after_step_back`, starts that stream
  again, its later rows sorting after every row before; with `by`, the
  merged rows of each group are checked as a bank grouped by it checks them.
  `save_state` and `load_state` resume it on the next part of every stream,
  cut at one clock, with the rows at the last clock held in the state; under
  a slice nothing is held, and each stream resumes after its rows the slice
  returned. The state is a new kind of the state envelope, `"merge"` version
  1, with frozen fixtures of each form it takes, and a stage of a pipeline
  checkpoint. A zero-weight row passes through like any row. Its cost on
  arm64 (M4 Pro, 4M rows of three float columns, best of 5, load 6-9): 20,
  28 and 42 ns a row for 2, 8 and 64 streams, against 6 to 10 ns for Polars'
  sort of the concatenation on 14 threads (13 to 34 ns on one) and 29, 90
  and 546 ns for chained `merge_sorted`. Its own memory was measured at its
  bound, one chunk of each stream and one of output (22, 65 and 468 MB at
  the default 100,000-row chunk over 8M rows of 72 bytes); the process's
  peak, with Polars' row-group prefetch at 1, was 142, 535 and 751 MB, where
  Polars' readers of the same streams alone, read in turn, peaked at 104,
  199 and 731 MB and Polars' sort of the concatenation at 949 to 1,148 MB.

- **Cross-group operators** (PLAN 557): `rp.ops.cross_mean`, `rp.ops.cross_std`,
  `rp.ops.cross_rank` and `rp.ops.cross_quantile` reduce every group's row at one
  stamp of the clock and give each row the result, and `rp.ops.cross_ref`
  reads one reference row's value (the row its `where=` predicate picks)
  at each stamp. They run in `rp.stream.with_windows` under a `clock`.
  Under `closed="right"`, the default, a row reads its own stamp and is
  held until the stamp closes: Polars' `over(clock)` on the whole frame,
  to the bit for the mean's, the rank's and the quantile's tests but
  `"linear"`'s, which Polars reads from an index offset by a group's
  nulls. Under `closed="left"` a row reads the stamp before, known as it
  arrives. `neighbors=` names a List column of group keys, and each row
  reads the rows of the groups its list names. A weight above 0 and a
  value make a row a member; a cross-section of fewer than two members is
  null; a stamp earlier than the open one is refused by row. A rank
  takes Polars' tie rules but `"random"` and no weight; a weighted
  quantile reads only `"equiprobable"`, NumPy's weighted `inverted_cdf`.
  The state is the open stamp's rows, held to `max_state_bytes` (256 KB
  by default, at most 64 MiB, a warning past half and a refusal at the
  cap naming the row), never the stream's length. A formula target
  refuses a cross operator, since a model learns each group apart. Held
  to Polars' `over`, `group_by` and joins, `join_asof`, SciPy's
  `rankdata` and NumPy's `quantile` on one chunk, and to chunk
  invariance and a save and load at every stamp.

- **`rheon.spec.ddsketch`: quantiles and tail means of each column within a
  relative accuracy** (PLAN 544). A spec of `type = "ddsketch"` takes its
  columns as `targets`, the levels as `quantiles=[...]` and a `relative_accuracy`
  (default `tanh(1/128)`, about 0.0078), and writes `q<level>_<column>` and
  `es<level>_<column>` for each level and column, read before the row is
  added, beside `weight_sum`, `settled_frac` and `withheld_reason`; no
  `pred` or `coef`. Each column has its own DDSketch in each group (Masson,
  Rim and Lee's sketch with the `ddsketch` package's logarithmic mapping,
  sparse stores), every quantile within `relative_accuracy` of the exact one and every
  tail mean (the partial-mass rule over the buckets) within `relative_accuracy` times
  the tail's mean magnitude; its buckets and quantiles are the `ddsketch`
  package's (3.0.1). `window_rows` or `window_size` (with `closed`) reads a
  window's rows alone, a ring taking each row out of its bucket exactly; a
  `half_life` or `lam` decays every bucket, each step rounded once, so a
  bucket formed `k` rows ago is its exact decayed sum within a relative
  `2k 2^-53` (refused beside a window). A level is null until
  its rows identify it (`level_beyond_sample`), and 0.5 is refused by name.
  The buckets are checked against `max_state_bytes` as the rows go in. The
  state file gains the variant `DdSketch`, with no schema change (72 is
  unreleased).

- **`rheon.spec.tdigest`: quantiles of each column from a merging
  t-digest** (PLAN 544). A spec of `type = "tdigest"` takes its columns as
  `targets`, the levels as `quantiles=[...]` and a `compression` (default
  100, at least 10 and no ceiling but `max_state_bytes`), and writes `q<level>_<column>` and
  `es<level>_<column>` for each level and column, read before the row is
  added, beside `weight_sum`, `settled_frac` and `withheld_reason`; no
  `pred` or `coef`. `es<level>_<column>` is the expected shortfall, the
  partial-mass mean of the digest's own centroids past the quantile (within
  4.3% of the exact tail mean at compression 100), the lower
  tail below a level of 0.5 and the upper above it (0.5 itself is refused
  by name), in the values' own sign; the quantile is the value at risk. Each column has its own digest in
  each group (Dunning and Ertl's merging digest on the `k_1` scale), its
  rank error measured at most 2.0e-3 at compression 100 and 9.3e-4 at 200
  against exact ranks, and read within those tolerances of the `tdigest`
  package. A level is null until its rows identify it, `p (n + 1) >= 1` and
  `p (n + 1) <= n` for Kish's effective size `n`, and
  `withheld_reason` names the new `level_beyond_sample` there. The state is
  bounded by the compression, refused at the call past `max_state_bytes`;
  a `half_life`, `lam` or window is refused, naming `rheon.spec.ddsketch`
  as the quantile that forgets. The
  state file gains the variant `TDigest`, with no schema change (72 is
  unreleased).

- **`ewm_moments`, moments to any order, and the window operator
  `rp.ops.ewm_moments`** (PLAN 554). A new spec kind,
  `rheon.spec.ewm_moments(name, terms=...)`, names its terms: each maps its
  legs, a column or a column lagged `k` back (`"x@1"`, `"x@5m"` on a
  temporal clock, paired within `lag_tolerance`), to a power, and reads it as a central, raw or
  standardized moment or a cumulant (`kind`), plug-in or unbiased to order
  4 (`bias`, each statistic's Polars default), with its standard error
  under `emit_se=True`, decayed or over `window_rows` or `window_size`. Skew,
  kurtosis, cumulants, co-skewness, autocovariances and autocorrelations
  are its terms, read before each row from one bounded state, merged a row
  at a time by Pebay's update. Its fields are each term, `se_<term>` after
  every term, `weight_sum`, `settled_frac` and `withheld_reason`. The window
  operator `rp.ops.ewm_moments(legs, half_life=..., kind=..., ...)` gives one
  term a call as a column of `with_windows`, read after its row, each value
  weighing the decayed time it is held over, as `rp.ops.ewm_var`'s does; fed
  those weights the spec gives the same bits. Held to scipy's `moment`,
  `skew`, `kurtosis` and `kstat`, numpy's weighted averages and `cov`,
  statsmodels' `acovf` and Polars' `rolling_skew` and `rolling_kurtosis`.
  Schema 72 gains `ewm_moments`' state and a window run's state the
  operator's, each absent from a file without them, so no file saved before
  moves a byte. No output of another model moves.

- **`spectral`, the power of each target at chosen periods** (task 491):
  an exponentially weighted Fourier transform on the clock (`spacing` the clock
  units between rows, scipy's `1/fs`; a row a clock unit without a clock column), read as scipy's `periodogram` with the
  decay's amplitudes as the window: `scaling` `"density"` (the default) or
  `"spectrum"`, the weighted mean removed under `detrend`. A direct
  transform at the periods given, `O(F)` a row, no FFT; its `sin` and
  `cos` from the `libm` crate, the same bits on every OS. A break empties
  the transform; the state is `8 (4F + 3)` bytes a target, held to
  `max_state_bytes`. `method="lomb_scargle"` reads the generalised
  Lomb-Scargle power instead (the share of the weighted variance a
  sinusoid explains, scipy's `lombscargle(normalize=True,
  floating_mean=detrend)` with the amplitudes as weights), which needs no
  even clock: two sums more, `8 (6F + 4)` bytes a target, its early rows
  guarded by the fit's spread, not a count. `window_size` (with `closed`,
  `snapshot_every`, `max_rows_between_snapshots` and `window_budget`)
  gives the sliding-window transform of the rows inside it: the rows in
  blocks, each block's sums at its own clock origin, a closed block turned
  once to a reference origin and added to a running total, written afresh
  when the reference moves; within 1e-12 of the direct sum over the
  window's rows from a thousand to ten million rows, with the clock near 0
  and near 2^40.
- **`ar`, an autoregression for each target** (task 486): AR(p), or any
  list of lags, by exponentially weighted least squares on lags the model
  keeps itself, with the features as exogenous regressors and the constant
  under `fit_intercept` (statsmodels' `trend="c"` or `"n"`). Each target is
  its own series: a ring of its last `max(lags)` learned values and a fit of
  its own, solved after every learned row. With no decay its coefficients are
  `AutoReg`'s on the same rows, within 1e-9; under decay, weighted least
  squares with the weights on the clock. A row of weight 0 or a null target
  is not a lag (`AutoReg(missing="drop")`), a session change or a capped gap
  empties the lags and keeps the fit, `embargo` is refused (a delay would
  make the lags older for the rows predicted than for the rows learned), a
  target predicts once its Gram is positive definite (no count of rows
  guards the early fits; `min_weight` defaults to 0), `emit_se_coef` is
  `ewridge`'s standard error of each target's fit, `select="aic"` or
  `"bic"` chooses the order after every learned row with Kish's effective
  count (`ar_select_order`'s choice with no decay), `window_size` cuts each
  target's fit at a span of the clock under one `window_budget` for the
  group (each target's fit a share), its definiteness checked on every row
  under a window,
  and the state, `8 max(lags)` plus at
  most `8 (4k² + 17k + 64)` bytes a target, is held to `max_state_bytes`
  when the spec is built. Spans: the half-life in rows or on the clock; the
  lags count learned rows only, since a value `ℓ` rows back has no meaning
  on a clock. New in the state at schema 72 (unreleased): the `Ar` variant,
  with its frozen fixtures.
- **Clock forms for the remaining counts of rows** (task 538, part 2), each
  beside its count and refused with it, each a number of the clock's units
  (rows without a clock) or a duration on a temporal clock, read off the
  rows' exact stamps, a row of weight 0 in none: `warm_span` for `kmeans`,
  `hmm` and `bocpd` (held to their 256 MiB warm-up limit as the rows come);
  `huber_refit_span` for `huber` and `sgd(loss="huber")` and
  `quantile_refit_span` for `quantile` (their buffers grow with the rows
  rather than being held at a count's full size, and are held to
  `max_state_bytes`, which `glm`, `huber`, `quantile` and `sgd` now take as
  every model with a state the data sizes does: 256 KB a group by default,
  at most 64 MiB, a warning past half and a refusal at the cap naming the
  group and the bytes; `glm`'s count is held to it too, its default
  unchanged); and the cadences `update_every` and `split_merge_every` for
  `kmeans` and `permute_every` for `corrchange`'s window, which fire every
  span since their last event as well as at their count. On a clock of one
  unit a row a start's span `D` is its count `D + 1`, and a cadence's `D`
  its count `D`, to the bit (`tests/test_rows_and_clock.py`, which also
  holds a start to the rows Polars' own datetime arithmetic gives on an
  irregular clock, a duration to its seconds on a number clock, zero-weight
  rows, chunking and a saved state for every entry). `update_every`,
  `split_merge_every` and `permute_every` were renamed to their `_rows`
  names before 1.0 so that the plain names could later take a clock form;
  they now do, and are no longer refused as old names. No output moves and
  no state file moves a byte where a spec gives what it gave before; per row
  `huber` and `sgd` with their default refit are level (arm64 release, best
  of 7, 20 features: 179.8 against 179.0 ns and 134.1 against 131.6 ns).
  `marginal`'s `bin_warm_rows` and `bin_refit_rows` take no clock form
  (`corrchange` takes `window_size` and `monitor_span`, below).

- **`refit_span` for `glm` and `expectile`: the first rows' refit over a span
  of the clock** (task 538), beside `refit_rows`' count, so a temporal
  clock takes `refit_span="1h"` as it takes `half_life="1h"`. A target's
  rows from its first learned row through the first row at least the span
  after it are refit once they hold a row per coefficient, the span read off
  the rows' exact stamps (integer nanoseconds on a temporal clock) and a row
  of weight 0 no row of it. On a clock of one unit a row a span of `D` is
  `refit_rows = D + 1`, to the bit; on an irregular clock it is the count
  Polars' own datetime arithmetic gives (`tests/test_refit_span.py`). How
  many rows a span holds the data decides, so its buffers are checked as
  they fill, as `hawkes`' and `expectile`'s clock windows and `garch`'s
  `warm_span` are: a warning past half of the cap, once a group, and an
  error naming the group and the bytes at the row that would pass it
  (`expectile`'s and `glm`'s `max_state_bytes`). Refused beside
  `refit_rows`, and in `expectile` beside a window. Every span of the clock
  that holds rows now decides its end and checks its cap in one place
  (`rheon_core`'s `clock_span`), `garch`'s start and the two clock windows
  included, to the bit. The audit of every span parameter in every kind,
  diagnostic and option, with the form each takes and why, is
  `docs/records/SPAN-INVENTORY.md`. No output moves where a spec gives what
  it gave before, and no state file moves a byte: the new fields are
  written only when set. Per row, `glm` and `expectile` at 20 features
  under the default refit run at the same speed (arm64, release, best of
  7: `glm` 1826 against 1821 ns, `expectile` 1838 against 1821 ns, load
  6-10).

- **Five more drift detectors for `emit_drift`** (task 508), chosen by
  `drift_kind` in place of Page-Hinkley, each still one flag a slot,
  `drift_<slot>`, and each honouring `drift_action = "reset"`:
  `"cusum"`, Page's (1954) tabular two-sided CUSUM on `resid / sigma`,
  `C± = max(0, C± + d(±z − k))` over the clock, `k` the `drift_delta` and
  `h` the `drift_threshold` (default 5 without a clock); `"adwin"`,
  Bifet and Gavaldà's adaptive window on `|resid|`; `"ddm"` and `"eddm"`,
  Gama's and Baena-García's error-rate detectors on `|resid| >
  error_above`, which they require (0.5 on a probability of a 0/1 target
  counts misclassifications); and `"kswin"`, Raab's windowed
  Kolmogorov-Smirnov test on `|resid|`, its older sample drawn from a
  seeded SplitMix64 by Floyd's algorithm so a stream draws the same in any
  chunks, flagging where the exact two-sided p-value is at most `alpha` and
  `D > 0.1`. Their settings go in `drift_options` by river's names and
  defaults. ADWIN gains `max_width` (default 1,000,000), so its window is
  bounded, and ADWIN and KSWIN take `restart = false`, the papers' form
  that keeps what a flag left; their state is checked at the call against
  `max_state_bytes` (256 KB a group, every slot together): ADWIN's
  `104 · levels + 104` bytes at `max_buckets = 5` (1,976 at a million
  rows), KSWIN's `8 · window_size + 48`. Held flag for flag to river 0.26.1
  (`drift.ADWIN`, `drift.binary.DDM`, `drift.binary.EDDM`) on a bank's
  residuals, KSWIN to `scipy.stats.ks_2samp(method="exact")` on the samples
  it draws, CUSUM to Page's recursion and, in Rust, to the published
  average run lengths at `k = 0.5` (168 rows at `h = 4`, 465 at `h = 5`).
  ADWIN, DDM, EDDM and KSWIN count rows of positive weight, not clock; a
  zero-weight row reaches none of them. A Page-Hinkley detector's state
  file is the bytes it was; the new kinds are written under their names
  (`Adwin`, `Ddm`, `Eddm`, `Kswin`, `Cusum`), frozen by the
  `bank_drift_kinds` fixture. *Performance*, a detector's own update per
  slot and row on arm64 (release, load 5): Page-Hinkley 11 ns (as before),
  CUSUM 4.5, DDM 8, EDDM 2, ADWIN 16 at `clock = 32` and 210 at
  `clock = 1`, KSWIN 0.7 µs at `window_size = 100, stat_size = 30` and
  2.5 µs at 1,000 and 100. Nothing moves for a spec without `drift_kind`.

- **A pipeline checkpoint: the states of a run's stages as one file,
  written in full or not at all** (PLAN 542).
  `rp.stream.save_checkpoint(path, {"grid": ..., "windows": ..., "bank":
  bank})` takes each stage's state as a `ModelBank`, a state's bytes or a
  state file's path, and `rp.stream.load_checkpoint(path)` gives each back
  as bytes, by name and in order, to load where it was saved; `with_windows`
  and `refresh_time` now take a state's bytes as `load_state` as well as a
  path. Each stage is its kind's own state file byte for byte, so it loads
  through that kind's loader at any version, and a kind added later is one
  more stage. The file is written to a temporary beside `path` through the
  hashing writer, flushed to the disk, renamed over `path`, and on macOS and
  Linux the folder is flushed after the rename, so once the call returns a
  stream processor can commit its offsets. On Windows a rename refused
  because another process holds the old file open (a virus scanner or an
  indexer, for a moment) is tried again for about 0.8 s before the save
  fails; the old file is never removed first, so a crash leaves the old
  checkpoint or the new one.

- **A weekly check for yanked locked versions** (task 540):
  `.github/workflows/yanks.yml` runs `scripts/yanks.py`, which looks every
  registry package of `Cargo.lock` up in crates.io's index and of `uv.lock`
  in PyPI's JSON API, and fails on a yanked version. Dependabot has no yank
  alerts, since GitHub's advisory database holds security advisories only.
  It runs on Thursdays and on a push that changes either lock.

- **`expectile`, expectile regression fitted one row at a time** (task
  501): the squared error with the rows above the fit weighed `tau` and
  those at or below it `1 - tau`, one level a spec. Each row's side is
  judged at the fit before it and the row enters mean-form sums at weight
  `w·a`: `S = λS + wa`, `G += (wa/S)(zzᵀ − G)`, `c += (wa/S)(zy − c)`,
  `β = (G + r·(W/S)·D)⁻¹c`, `r` the `ridge` on the slopes (default 1e-6,
  which keeps a constant or duplicated feature solvable from the first
  row; 0 the exact fit); a row's own update cannot move its residual
  across zero, so one solve a row is the whole step. Each target's first rows
  are refit exactly once (`refit_rows`; by default from `max(16, 2k)` rows,
  doubling until the fit is determined by them, under `refit_budget`), the
  sums rebuilt at the sides the exact fit gives them; or a window of the
  last `window_rows` rows, or of the last `window_size` of the clock (a
  number or a duration, its edge by `closed`), is refit exactly on every
  row, warm-started, by weighted least squares at the current sides until
  no side changes. Against statsmodels' `RLM` with `MQuantileNorm(tau,
  LeastSquares())` on the same rows the refit and the window agree to
  1e-12 relative (the study measured 2.3e-14 and 7.6e-15), a window of the
  constant alone `scipy.stats.expectile` within 4 ulps of the largest
  target, and the one pass at `tau = 0.5` the decayed weighted least
  squares to 1e-12; elsewhere the one pass stands within the batch fit's
  own sampling error of the exact decayed fit (1.2 of it at worst). Rows of
  weight 0 count in no clock: the next row decays from the last row that
  counted, its gap taken once from the two rows' stamps, and the weighted
  rows' outputs are those of the stream without them, to the bit. State:
  `k(k+1)/2 + 2k + 4` numbers a target, and a refit buffer of
  `refit_rows·(features + 2)` numbers or a window of `window_rows` rows of
  `8·(features + targets + 1) + targets` bytes, each checked against
  `max_state_bytes` (256 KB by default, at most 64 MiB) when the spec is
  built; a `window_size` window, which the data sizes, is warned of at half
  the cap and refused at it, naming the group and the bytes. Cost on an M-series Mac at a load of 14,
  native release build: 1.75 µs a row at 20 features (glm 1.83, quantile
  0.46), and 21.5 µs a row for a window of 500 rows at 5 features.

- **`glm`, generalized linear models fitted one row at a time** (task 500):
  Poisson, Gamma, binomial and Tweedie regression, each with its log or
  canonical link (the Poisson's log, the Gamma's log and inverse, the
  binomial's logit, the Tweedie's log and power `μ^(1−p)`). Each row takes
  one Fisher-scoring step on the penalized likelihood, `G = λG + wW·zzᵀ`,
  `β += (G + R·I)⁻¹·wW(z̃ − η)·z`, each row's weight frozen at the fit that
  scored it; the prediction is the mean, made before the row. Each target's
  first learned rows are refit to convergence by penalized IRLS
  (`refit_rows`; by default from `max(16, 2k)` rows, doubling until the fit
  is determined by them, under `refit_budget`), since without a start 23 and
  34 of 50 Poisson and Gamma streams at 20 coefficients stuck or ran away;
  while the buffer fills its rows are held to a step of 1 in their own
  linear predictor, and `max_step` is the alternative with no buffer, at
  1.5 to 2 times the refit's gap without decay. A row weight counts its row
  (statsmodels' `freq_weights`). A Poisson or binomial row is scored
  against `y − ½μ''(η)v`, `v` the fit's variance at the row (a
  second-order term, no new solve), which removes the frozen weights'
  `k ln(n/n₀)/(2μ̄n)` drift from the batch fit. Against statsmodels' `GLM`
  and glum over 5 seeds at 20 coefficients the largest gap was 0.10, 0.15
  and 0.11 standard errors at 10,000 rows (Poisson, Gamma, Tweedie at
  `p = 1.5`) and 0.023, 0.057 and 0.058 at 100,000. A target outside the family's range is
  refused, naming the row. Decay only, no window: an exact window needs
  each row in it. The family objects (variance, link, unit deviance,
  working weight and response) are written once in `rheon-core`'s
  `family.rs`, for the models that will reuse them. State: `k(k+1)/2 + k +
  1` numbers a target, and `refit_rows·(features + 2)` more until the
  refit runs, a group's buffers held to 256 KB when the spec is built.

- **`garch`, the GARCH family fitted one row at a time** (task 492): a
  conditional variance for each target, a zero-mean return series, from
  GARCH(1,1), GJR, EGARCH or FIGARCH (`vol`, truncated at `truncation`
  lags, 1,000 by default), with normal, Student-t or skewed-t innovations
  (`dist`; the t on `garch` and `gjr`, the skewed t on `garch`). Each row
  reports its variance before it is learned, its standardized residual and,
  at each of `forecast_rows`, the variance further ahead and its sum (below);
  `coef` holds the parameters.
  The parameters are learned by a recursive Gauss-Newton step on each row's
  score, `θ ← Proj_H(θ + a H⁻¹ g)`, projected onto the process's set in
  `H`'s own metric, after a start of `warm_rows` rows (by default
  `max(64, next_power_of_two(8 n_free))`, doubling) or a `warm_span` of the
  clock fitted by the model's own projected Newton; a start that did not
  converge or sits on a bound waits for as many new rows as it held, with
  no count of tries. A t's `ν` is stepped as `ln(ν − 2)`. Variance
  targeting is an option of `garch` with normal innovations, with a
  Huber-clipped score; it forecasts worse than the free `ω` on persistent
  series. EGARCH's guard keeps its filter contracting: `α ≥ |γ|`, `α ≤ 1`,
  `arch`'s variance bounds, and the mean of `ln |β − (α |z| + γ z)/2|` held
  below 0 by cutting the step back, never by refusing it. No decay: the
  recursion is per observation, and a row of weight 0 or a null return
  steps nothing. The state is `8 (2k + m + n(n + 1)/2 + 9)` bytes a target,
  plus EGARCH's 512 bytes of residual bins, the start's buffer (16 bytes a
  row until it is fitted) and FIGARCH's ring (`8 M`), held to
  `max_state_bytes` (256 KB, at most 64 MiB). Against `arch`'s batch fit of
  10,000 simulated rows, 50 series a form: every parameter within 2 of
  `arch`'s standard errors on all 50, the out-of-sample log-likelihood lost
  to `arch`'s path a median 0.9 of its expected size and at most 2.6 times
  it; at 100,000 rows the median gap 0.04 to 0.14 standard errors. GARCH(2,2)
  is left out: its two `β`s are not yet held to a tolerance.

- **`pca`, principal components learned one row at a time** (task 505):
  the top `n_components` directions of the decayed covariance of the
  features, in state of `8 (2 + 3k + qk + q)` bytes for `k` features and
  `q` kept directions (one more than written), checked against
  `max_state_bytes` when the spec is built. Three methods: `"svd"`, the
  incremental SVD (scikit-learn's `IncrementalPCA` update, a row at a time,
  under decay and weights; exact while the data's rank is at most `q`),
  `"ccipca"` and `"oja"` (a gain, `learning_rate`, default 4). Per
  component its variance, its share, its loadings and the row's score, read
  before the row; a component is withheld until the test of the equality of
  its eigenvalue with a neighbor's passes at 1% at Kish's effective size,
  with a new `withheld_reason`, `"not_separated"`, a word of the one
  `Categorical`, and no other value moves. Checked against
  `IncrementalPCA` (7.0e-13 rad), `PCA` and `eigh` on the weighted rows
  (1.4e-14 rad), and, for the stochastic two, their definitions and their
  convergence to `PCA`. No window: none of the three can remove a row.
- **`garch`'s forecasts at several horizons, with their sums** (task 559,
  in place of the single `horizon` and its `forecast_<t>`): `forecast_rows`, a
  list of row counts or a dict naming them, gives per target and horizon
  `h` the variance `h − 1` rows past the row, `var_h<h>_<t>`, and the
  sum of the variances over the `h` rows, `var_sum_h<h>_<t>`, the
  variance of the `h`-row return; horizon 1 is `var_<t>` itself. Every
  process takes them: GARCH and GJR by the recursion run ahead, FIGARCH by
  its weights over the forecasts and its ring, and EGARCH, which took one
  row only, by Nelson's closed form for normal innovations, the product of
  the news terms' moment generating function (`arch` simulates it; its
  simulation agrees within its sampling error). One pass makes every horizon
  and carries the sum, compensated; its work, the largest horizon times one
  step's (4, `truncation + 2` or 164 multiply-adds), is held under
  `max_forecast_work`, 2^20 a target a row by default, refused at the spec
  with the work it would take. Horizons count rows: the recursion steps once
  a learned row, so a span of the clock has no forecast. No state is added.
  The forecast's arithmetic is the single horizon's, `ω + P f` with `P = α
  + γ/2 + β`, so its values are unchanged to the bit; a state saved with
  `horizon = h` loads as `forecast_rows = [h]` and goes on to the bit.
- **`holt` and `kalman` forecast at horizons on the clock** (task 559):
  `forecast_spans`, spans of the clock past the row (numbers of clock units, rows
  without a clock, or durations such as `"30d"`; a dict names them), give per
  target and horizon the forecast `forecast_<h>_<t>` and its integral over
  the span `forecast_sum_<h>_<t>`, read before the row from the rows before
  it; at a span of 0 the forecast is `pred_<t>`, to the bit. `holt`'s is
  `l + b (s + Δ)` and `Δ (l + b (s + Δ/2))`, held to `statsmodels`' `Holt`
  forecast and scipy's integral of it; it has no forecast variance, since
  ETS's counts the innovations of the rows a span holds under fixed gains,
  which holds here only on evenly spaced rows of equal weight once the gains
  stop moving (it matched within 0.7% there). `kalman`'s is the prediction a
  row of this row's features would get `Δ` past the row with no row
  between, its integral, and its variance `forecast_var_<h>_<t>` from the
  covariance carried through the transition and the drift of the clock
  since the last observation plus `Δ`; against `filterpy`'s filter on the
  same rows the three agree to 1.4e-15. No state is added; a configuration
  without horizons is written as before. The Python `kalman` builder moves
  to a module of its own (`_spec.py` passed its 250 KB cap).
- **`garch` takes inputs in its variance equation, GARCH-X** (task 559):
  `features` are inputs `x` whose row's own value enters that row's
  variance, `π'x_t` added to GARCH's and GJR's `s_t` and to EGARCH's
  `ln s_t`, each `π` learned beside the process's parameters, by the start's
  likelihood and the online step, its sensitivity the filter's recursion
  driven by the input. The row's own input is read, as `rugarch`'s
  `external.regressors` read it (measured: its variance equation and the
  definition agree to 7.2e-16), so an input measured the row before is
  lagged by the caller. Under GARCH and GJR `π ≥ 0` and an input must be at
  least 0, so the variance stays positive: a row whose input is below 0
  reports nothing and is learned as a row of weight 0, named by a new
  `withheld_reason`, `feature_negative`. Under EGARCH
  `π` and the input take any sign. The start's test against constant
  variance takes one more restriction an input (`π = 0`; 16.3 for `garch`
  with one, χ² at 0.999), a `π` at 0 is no bound that makes a start wait,
  and a start waits (`not_identified`) while its information in the
  variance equation's parameters is singular to the rounding, as an input
  constant over its rows makes it. The forecasts at horizons past the row
  hold each input at its weighted mean over the rows learned. FIGARCH and
  variance targeting take no inputs; at most 8. A target's state is `8 (2k
  + q + m + n(n + 1)/2 + 9)` bytes, `k` parameters in the variance
  equation and `n` stepped coordinates each counting the `q` inputs' `π`,
  the `q` their running mean, and the start's buffer `16 + 8q` bytes a row:
  288 bytes for `garch` with two inputs, 168 with none. A spec with no
  inputs writes the state it wrote, to the byte, and its outputs do not
  move. `withheld_reason`'s new
  word is one of the one `Categorical`'s. Moves: `*.withheld_reason`.
- **`hawkes`, a self-exciting point process** (task 498): each target a
  node, a value above 0 on a row an event of that mark; exponential kernels
  at the given `kernel_decays`. Each row reports every node's
  `intensity_<t>` before the row's events, from the fit on the rows before;
  `coef` holds each node's `mu` and `alpha_<j>_beta<β>`. The fit is the
  least-squares contrast's minimiser exactly, read at each row from a state
  of `8 (k + D (1 + k) + D (D + 1) / 2 + 2)` bytes (`G` read from `b` and
  the node pairs' marks): tick's minimiser to 4e-14. Forgetting per unit of
  the clock (`half_life`), or a window of the last `window_events` rows
  with an event, removed exactly, the group's state held to
  `max_state_bytes` (256 KB by default) at the call. A fit the events
  cannot identify (a scaled pivot of `G` below `1e-10`) reports no
  intensity. A row's weight gates its events and scales none.
  Or a window of the last `window_size` clock units (task 538: every model
  works on rows and on the clock where it can), the events of the last that
  long, observed over the same span, agreeing with tick refit on them to
  5e-14; its edge is the window kinds', `closed="right"` (the default) or
  `"both"`, decided on the rows' exact stamps. The events a span holds are
  the data's, so its state is held to `max_state_bytes` as the rows go in: a
  warning past half of it, once for the group, and an error at it, each
  naming the group and the bytes. Under a window `weight_sum` and
  `min_weight` read the weight of the event rows inside it. On a temporal
  clock the span is a duration (`window_size="5m"`) and the kernels are
  given by their half-lives (`kernel_half_lives=["500ms", "2s"]`, `β = ln 2
  / half-life`, in place of `kernel_decays`), the intensity and `mu` in
  events per second. A row of weight 0 counts in no clock, is in no window
  and no `weight_sum`, and is still read (task 539).
- **`realized`, realized volatility and the jump tests on it** (task
  499): each target a series of returns; each row reports, from the returns
  before it, the realized variance `rv`, the bipower and tripower
  variations `bv` and `tv` (which leave jumps out), the tripower quarticity
  `tq` and Barndorff-Nielsen and Shephard's adjusted ratio test `bns`, and
  of its own return Lee and Mykland's statistic `lm` (the return over the
  volatility of the returns before it, `lm_window_rows = K` returns of its own or
  the measures') and its flag `lm_jump` at significance `lm_alpha` (0.01). No
  small-sample factor, as the papers: a window of `W` returns holds `W - 1`
  products and `W - 2` triples. The count of returns `n` both tests read is
  Kish's effective count of the returns' weights, decayed or in a window;
  the quarticity's factor is their weight. One pass, a decay (the default form), a window of rows
  (checked against `max_state_bytes` when the spec is built, refused naming
  the largest that fits) or of the clock (`window_size`, `closed`; checked
  as the rows go in, a warning past half of the cap and a refusal at it).
  The sums are TwoSum-compensated pairs: a day of 23,400 returns keeps the
  rounding of its terms, and a window takes a leaving jump back exactly.
  State `8 + 144 m` bytes for `m` targets; a window `32` and `16 + 56 m` a
  row; `lm_window_rows` `16 (K - 2) + 32` a target. Against R's `highfrequency`
  and `yuima` and Python's `hfvol` (test-only; R's through rpy2 in its own
  `r-oracles` group and CI job, the `r_oracle` marker), with their
  small-sample factors divided out: RV and BV to a few units in the last
  place, TV and TQ to 64, the ratio test to the rounding of its difference,
  `lm` to 8 ulps of `intradayJumpTest`'s (`dontIncludeLast = TRUE`), whose
  flags at `alpha = 0.05` are the rows past the paper's critical value.
- **`power_variation`, power variation and kernel-weighted autocovariance
  sums** (task 555): each target a series of returns; each row reports,
  from the returns before it, each named term (`<term>_<t>`) and the count
  of returns `n_kish_<t>`. A term is a multipower sum of consecutive absolute
  returns at any powers, oldest first (`normalize` gives Barndorff-Nielsen
  and Shephard's multipower variation, so `realized`'s `rv`, `bv` and `tq`
  are terms, the first two to the bit, under a decay too), or a kernel sum `Σ r_j² + 2 Σ_h c_h
  r_j r_{j-h}` up to a bandwidth `H` with the Bartlett, Parzen,
  Tukey-Hanning or rectangular kernel at `c_h = k(h/(H + 1))`; `flat_top`
  for the flat-top realized kernel's `k((h - 1)/H)`, `center` for the sum
  about the mean (the HAC long-run variance times `n`). A `scale` of `K`
  takes a term of the `K`-step returns, averaged over the `K` offsets, from
  which two-scale realized variance is composed in Polars. No small-sample
  factor. The forms are `realized`'s: one pass, a decay, a window of rows
  or of the clock, each checked against `max_state_bytes`; a term is in a
  window while every return in it is. State `8` bytes and, per target, `16`
  a sum and `8` a return a term reaches back over. Against R's `yuima`
  (`mpv`, any powers) and `highfrequency` (`rMPVar`, `rKernelCov`) to 9 ulps
  and 2.2 ε of a kernel sum's scale, `sandwich`'s `kernHAC` to 1.2 ε,
  Python's `arch` (its kernel long-run covariances) to 0.2 ε and `hfhd`
  (`krvm`, `tsrc`) to 3 ulps, test-only.
- **`kalman(covariance_form="square_root")`** (task 281 (3)): the filter
  holds its covariance as an upper-triangular factor, `P = C Cᵀ`, and
  updates the factor by Carlson's step, so a vague prior costs it no
  digits. The default, `"covariance"`, subtracts two numbers of `P`'s size
  on each row and rounds at `u·p0`: at `p0 = 1e12` it was 6.7e-5 off the
  posterior in a coefficient where the square root was 1.0e-13, and at
  `p0 = 1e15` its predictions were up to 0.78 off statsmodels' exact
  diffuse filter where the square root's agreed to 3.3e-13. Use it for
  `p0` of about 1e8 or more. On arm64 it costs 1.14 to 1.72 times the
  covariance form's time per row with no drift, and 2.4 to 16 times under
  `coef_half_life` or `q`, at 5 to 50 coefficients. The default is
  unchanged and moves no output bit. The state's schema is 68: a state of
  the square root says so in `covariance_form`, written only there, and a
  state of 67 or earlier loads as the covariance form it is, to the bit.
  It holds at any scale of the noise inside the input bound: Carlson's
  step took the root of a product of two numbers of the noise's order,
  which overflowed from a noise near 1e154 (the coefficients finite and
  wrong, 2.2 off statsmodels' exact diffuse filter at a target scale of
  1e80) and underflowed from one near 1e-154 (every prediction withheld);
  where that product is not a normal double the two roots are taken apart,
  and the filter is 4.1e-15 off statsmodels at every scale.

### Fixed

- **The state-cap pre-pass covers `prior_from` children** (PLAN 585):
  when a child that takes its prior from another spec could pass its
  `max_state_bytes`, its ancestors are replayed on copies first, so a chunk
  it would pass is refused whole with nothing learned, where the run used
  to refuse it after the parents had learned and leave the bank broken.
  Rows held for their labels are held to a given cap on the run path too,
  where the pre-pass does not replay the spec (a `compare` spec), not only
  on the pre-pass. No output moves.
- **A held-row refusal names a remedy the spec accepts** (PLAN 585): it
  said "give max_held_rows" whatever held the rows, a setting then refused
  beside `embargo` or a formula target. It now names the embargo and
  `max_held_rows`, the formula targets' look-ahead, or under `label_clock` label times nearer
  their rows or `max_held_rows` with `held_overflow="drop_oldest"`; it
  prints the `label_clock` column by name, and the notice past the default
  names the same remedies.
- **A refusal under a shared cap names the share as a share and the total
  that passes** (PLAN 585): a model's or a ring's refusal under a cap split
  between parts said "past max_state_bytes" of the share and asked for a
  raise to the share's need, which failed again when followed. It now says
  the share and the `max_state_bytes` at which that part fits, the same at a
  load; no value above the 64 MiB ceiling is ever prescribed.
- **`dist_fit` gives the same bits on every platform** (PLAN 585): its
  decay is the `libm` crate's `exp2`, and its squares and fourth powers
  are products, not `powi`, which on Windows is the C library's `pow`. A
  fit by likelihood starts where its optimizer stops at the rounding, so
  one Windows image's last bits had moved the GED's shape by 9·10⁻⁹. No
  bit moves on macOS or Linux. Moves: `dist_fit.*`.
- A `kalman` state with a smoother writes no smoother's pending row (PLAN
  584 M1-8).
- **`hmm`'s fixed-lag smoother reads each lagged row through the matrix it
  had**: under `tvtp_coef` its own `Π(z)`, where every step read the
  current row's and a smoothed posterior was off by up to 0.98. It anchors
  at the filter's own posterior, so a row 745 nats nearer a state the chain
  cannot reach no longer leaves a stale anchor and a label with no value
  (review 584).
- **584 B2, time series and change** (PLAN 584 M12-M16). `corrchange`:
  `sequential`'s critical value carries the history scale's degrees of
  freedom (16% of cycles flagged at ten features, `m = 100`); a monitored
  correlation is bounded by its rows' resolution (tied data read `∞`);
  `flag` is null where nothing was tested; 2.0.0 states with `monitor_rows`
  2 or 3 load. `deco` gates each level on its own weight
  (`below_warm_rows`). `ar`,
  `vector_ar`: the noise gate, `sqrt(2)` by default; reasons named.
  `sarima`: a break keeps the fit, a capped buffer is a window, `params=`,
  `spacing` required on a temporal clock; the start waits while a
  one-coefficient factor's `par ± 2 se` reaches the unit circle, or a factor
  pair fails a likelihood-ratio test. `holt`'s fixed forms: trend per
  clock unit, damped slope at any step, seasonal values as weighted means,
  phase anchored on a clock column. `bocpd` caps live runs as a count;
  `obs_var` prior `obs_var/mean_precision_prior`. `hawkes` strikes a node
  with no event. `dependence`: tie-averaged `xi`. `stl`: a null empties
  the ring. `spectral`'s thinned window pairs blocks from the newest, as
  every ring does. Moves: `corrchange.stat`, `corrchange.flag`,
  `corrchange.crit`, `corrchange.since_change`, `corrchange.n_flagged`,
  `deco.rho`; `ar.pred`, `vector_ar.pred` (withheld by the gate);
  `sarima.pred` (later starts); a thinned `spectral` window's fields.
  B2b: `sarima` with features, a null target and a zero-weight row are
  the same slot (an unobserved slot owes `beta` `dẑ/dbeta`, not its
  features); a start whose `par ± 2 se` reaches the unit circle is
  `on_bound` (a unit root: difference, or add a constant). `holt`'s fixed
  forms' level and trend gains are weighted means (rows sharing a clock
  count). `dependence`: `mi_mm` reads Kish's size (any weights, decay);
  default `bins` fit `window_rows` or a row-clock decay (`5B² ≤ N`); a
  margin in one occupied bin reads null, not MI 0.
  `corrchange`: a bandwidth past a span's rows reads no verdict. Moves:
  `sarima.pred`/`coef` with features and missing slots; fixed-form
  `holt.pred` off unit steps or weights; `dependence.mi`/`mi_mm` at default
  bins under a window or decay; `corrchange.flag` (null) there.
  B2c: `corrchange` monitor's `crit` is its statistic's own quantile at
  the span's rows and bandwidth (the limit's held Bonferroni shares near
  0x); a moved ratio reads the quadrant CUSUM; a `sequential` history
  failing its own test restarts. `hawkes`: noise gate `sqrt(2)`. `bocpd`
  warms until the scale's relative error is 1/2. `dependence`: margins
  freeze on their own values; held windows re-learn edges once a margin
  drifts half a bin. New: `deco(level="bounded")`, `ar(spacing=)`. Moves: `corrchange.*`,
  `hawkes.intensity_*`, `hawkes.withheld_reason`, `bocpd.*`,
  `dependence.mi*`.

- **The incomplete beta and gamma functions in the deep tail** (PLAN 558).
  `betainc`, `gammainc` and `gammaincc` now compute with the core's own
  series and continued fractions on `libm`, in place of the earlier ones,
  which lost many digits where the value is small: `gammainc` reached
  74.7 million ulps against mpmath at `a = 20`, `x ≈ 1.7e-6`; now 10. Max
  ulps against mpmath over the test grid: `gammaincc` 38,103 to 144; `betainc`
  1,492 to 512. `ln P(a, x)`, which `cm_eb` reads, is in log space below
  `x = a + 1`, so it stays finite where `P` underflows (at `a = 150`,
  `x = 10⁻⁶`). `ln Γ`, `ψ` and `ψ′` are one copy, unchanged to the bit.
  The callers' outputs move: `student_t_sf` 1,950 to 54 ulps (its
  p-values in `rheon.polars` evaluations, `special_student_t_sf`); `chi2_sf`
  189 to 9 ulps (`special_chi2_sf`); `special_betainc`, `special_gammainc`,
  `special_gammaincc`. Four points move away from mpmath, all in the tail:
  `betainc` at `a = b = 150`, `x ≈ 0.0085` (289 to 512 ulps, value 5e-223);
  `gammaincc` at `a = 150`, `x = 700` (121 to 144); `student_t_sf` at
  `df = 4`, `t = 30` (1 to 8); `gammainc` at `a = 0.43`, `x = 1.7e-6`
  (3 to 7). These are raw ulps on that grid; the tests hold each function to
  its gap scaled by the problem's condition number, at its measured worst.

- **A bank fed only Rust Arrow chunks writes a nanosecond clock's fields
  as instants** (PLAN 591). An `ArrowChunk` whose clock is
  `ArrowCol::Nanos` names no dtype, and its clock was read as no type at
  all, so the bank kept a number clock and wrote `scored_clock`,
  `learned_clock` and the other clock fields as nulls. The nanoseconds are
  now a naive `Datetime("ns")`, the fields and the state a `Datetime("ns")`
  column of a frame gives. Only a Rust caller building chunks by hand met
  it: the Python package and the command line read frames, whose clock
  carries its dtype, and a bank that had kept a clock type goes on in it.

- **`gmm`'s start also tells its components apart on rows its fits did not
  see** (PLAN 584; review 2026-11-29, §5). BIC and the convergence rule are
  asymptotic in rows over parameters; at 16 rows a two-component `full` fit
  (11 parameters) passed BIC by 16.6 with a component variance of 0.025. On
  seed 11 of the scikit-learn comparison that start let about 70 rows of the
  far cluster into the wide component's sums, where under `half_life=inf`
  they stay at `1/n` each: after 4,000 rows a covariance entry was 0.78 off
  scikit-learn's fit and the mean log-density −3.141 against −3.093, a point
  one pass of batch EM leaves at once. Condition 2 now also asks the last
  try's fits with `K` and `K − 1` components, scored on the rows added since,
  to differ by `delta_bic / 2` in summed log density (at the rows' Kish
  size): a prequential log Bayes factor on BIC's scale, valid at any count of
  rows. The `K − 1` fit is kept in the state until the next try (`gmm`'s
  layout within unreleased schema 72; fixtures regenerated). Seed 11 now
  starts at 128 rows and ends within 0.0015 of scikit-learn's covariance;
  over 50 seeds `full`'s worst covariance gap is 0.0057 (0.0094 over the 49
  others before), so its band in the test is back at the other types' size,
  `(0.0003, 0.0021, 0.0076)` from `(0.023, 0.2, 1.0)`. Starts move one or
  more doublings later on 18 of 50 seeds of `full`, 6 of `diag`, 2 of
  `spherical` and 19 of `tied`; no type's worst gap grew. Moves: `gmm.*`.

- **`garch`'s Euclidean fallback projection stops each parameter on its own
  scale** (PLAN 584; review 2026-11-29, §6). Dykstra's sweeps stopped when no
  coordinate moved by `1e-14` of the point's *largest* coordinate. `ω` is a
  variance and the other parameters are pure numbers, so they stopped
  `1e-14 ω` short of the projection: `1.7e-10` at `ω = 1e4`, `1.5e-6` at
  `1e8` and `1.5e-2` at `1e12` (a standard error of `α`), an accuracy that
  depended on the target's units although GARCH is equivariant to them. Each
  coordinate now stops at `1e-14` of its own size (at least 1); every set
  bounds `ω` alone, so the stop was the only place the units met. Held to
  the projection by its optimality conditions on the unit-free block at
  `ω` from `1e-6` to `1e12` (within `1e-12`; the old stop failed at `1e4`).
  Over every projection the state fixtures' runs make (29,023), none is
  further from that exact projection than before by more than `1e-12`, and
  27 come closer by up to `1e-11`. No emitted output moved: 8 forms, 3
  seeds and the series scaled by 1 to `1e6` (`ω` to `1e12`), 96 runs, are
  bit-identical. The withheld start fits of the `garch_skewt` fixture's
  state (`ν` at its floor of 2.05, `λ` at −0.99, where the optimizer's
  active set turns on residues of `1e-15`) took other paths: the 100-row
  fit to a higher maximum (log-likelihood 102.41 against 102.26; sweeps run
  until nothing moves reach 102.42), the 200-row fit to a lower one (198.18
  against 199.18, which those sweeps keep).

- **A refit that has run returns its group's reservation against
  `refit_budget`** (PLAN 584-tr, review item 2b (i)). Each new group of
  `huber`, `quantile`, `sgd(loss="huber")`, `marginal`'s bins, `glm` and
  `expectile` reserves the most its refit buffers can hold, and kept it for
  the bank's life, though the buffers are freed when the refit runs: once
  the first `budget / reservation` groups had arrived, every later group
  gave its refit up, however long ago the first ones finished (under
  `glm`'s default adaptive refit, about 1,280 groups in 320 MiB). The
  reservation now goes back on the row the refit runs, and a new group is
  admitted when, at its first row, the reservations of the refits still
  waiting leave room for its own, so the budget bounds the buffers held at
  once. Which groups refit still depends on the rows alone: a new group
  that the budget cannot take without a reservation its own chunk returns
  waits until the groups before it have run their rows, the ones whose
  refits are in doubt a row at a time, so a chunk of 1 row and one of the
  whole stream admit the same groups. Where a spec can start a group's
  model over (`restart_after_step_back`, `session_gap="reset"`,
  `group_close="session"`, `drift_action="reset"`), whose rebuilt model
  refits again, each reservation is kept for the bank's life, as before. A
  state of schema 71 or earlier loads with the reservations of its
  waiting refits. Only a bank whose budget binds moves: a group arriving
  after another's refit has run now refits where it gave its refit up.
  Moves: `huber.*`, `quantile.*`, `sgd.*`, `marginal.*`, `glm.*`,
  `expectile.*`.
- **A `prior_from` parent pooled over a grouped child's groups is refused
  under a row embargo** (PLAN 584-tr). Without a clock an embargo counts
  the rows of its spec's group, so a parent with no `group` released each
  label after that many rows of the whole bank, sooner than the child's
  group did, and its coefficients passed the label to the child before the
  child's own embargo had: with two groups alternating and an embargo of 3
  on both, a target moved at row 60 moved the child's predictions from row
  63, where its group releases it at row 66. The bank now refuses such a
  parent, or one grouped by another key, when it is built, as `seqtest`
  refuses a test pooled over a side's groups, naming the remedy: give the
  parent the child's `group`, or give both specs a clock and the embargo
  in its units. A grouped parent under a pooled child, the same grouping,
  and any grouping on a clock are accepted, and nothing they compute moves.
- **`seqtest(a=, b=)` refuses a comparison that would count a trial before
  its label is released** (PLAN 584-tr, review item 7). A side under an
  `embargo` or a `label_clock` writes its residual on the row it scores,
  from a label a live run has only later; the test counted that trial at
  the row, so a backtest crossed `log(1/alpha)` earlier than a live run
  could act on it, by the delay. The bank now refuses such a test when it
  is built, as it refuses a `prior_from` parent whose delay is shorter than
  its child's, naming the remedy: give the test an `embargo` at least the
  side's, on the side's clock (and, without a clock, its group), or the
  side's own `label_clock`. The test's own embargo already held each trial
  to its release: over 400 rows with sides at an embargo of 5, 188 trials
  were in the test at row 200 with it, the 188 labels released by then,
  and 192 without it. No number moves: a bank this refuses gave the early
  numbers, and one it accepts is unchanged.
- **`glm`'s adaptive refit no longer commits a fit that a few rows of high
  leverage determine by themselves.** Its rule for a fit with a row past the
  leverage cut, at most one row in 20 above half the cut, now also asks the
  rows under it to determine, by their own information beside the ridge, at
  least half of the fit's effective degrees of freedom. Under a Tweedie power
  of 3, a target of `2.7e-15` among 128 rows gave a penalized fit with `|β|`
  29 that met that row's `ln y` and sent every other row's mean far past its
  own; whether it was committed turned on whether its IRLS reached its
  rounding-floor stop within its passes, which the targets' last bits
  decided, and once committed the path stayed past 10 to the end. It now
  waits for the next doubling, whose fit is the stream's. No fit the rule
  committed over the 500 default streams of the GLM second-opinion tests, nor
  any of the canonical-link grid's, moved (in each the rows under the cut
  determine about all of the fit). Moves: `glm.*`.
- **Stage 1c review residue (`578c`/`578e`/`578j`) and hot-path instruction
  budgets:** closed `MERGE-2` (exact `i128` `restart_after_step_back` past 104
  days / `2^53`), `MERGE-4` (eager `by`-dtype validation, `restarts` overflow
  guard, damaged-state reporting, compound dtype names), `BANK-4` (typed empty
  chunks validate clock dtype conflicts), `BANK-11` (refused chunks forget
  fresh formula resolvers), `BANK-12` (`ArrowCol::Num` reaches formula targets),
  `PY-15 (5, 6)` (`gram.py` mapping and shape checks), `DIAG-10 (2, 3)`
  (scoring-clock late-row preservation and `HeldMedian::Tree::rescale`
  bottom-up sum recomputation), `PY-10` (`rp.sim.regimes` validation and
  boundary-PSD jitter), `PY-13 (1)` (`glm` uncentred limits), `TEST-3`
  (binomial refit parity), `TEST-6` (HMM docstring figure), `TEST-11`, and
  `TEST-10` proptests (fixing overflow bugs in `spectral.rs` and
  `realized`/`power_variation`). Outlined `Audit::step_with_hll` and checked
  window decay memos before the `MASS_SCALE_FROM` branch to recover
  `audit_continuous` and `window_ewm_*` instruction counts, and tightened
  `window_clock_step_running` by −44.02% (`3,107,954` to `1,739,908`).
  Of these, `DIAG-10 (2)` alone moves an output: the clock step of a scored
  row after a late scored row. Moves: `*.scored_clock`.

- **FIGARCH start identification uses `SE(d)` at `α = 0.001` instead of fixed
  row floors** (GARCH-8 (2); the user, 2026-11-27). Removed FIGARCH's
  2,000-row `warm_rows` floor (`warm_rows >= 1`) and 50-row `warm_span`
  wait (`warm_span` closes on the span directly); FIGARCH now gates start
  acceptance on `SE(d) <= 1 / (2 sqrt(chi2_1(0.999)))` (about `0.1520`) from
  Kish-scaled expected Gaussian Fisher information, reusing `garch`'s own
  `α = 0.001` level on `d`'s `[0, 1)` domain with 0 state bytes added and 0
  ulps moved on existing fixtures and goldens.

- **Row-only `with_windows` calls no longer carry a placeholder sum kernel**
  (`WINDOWS_VERSION` 14 to 15 within unreleased schema 72). Row-only calls
  (`increment`, `tick_sign`, `run_length`, `clock_lag`, `clock_drift`,
  `clock_step`) now run an empty 0-kernel clock-only core and skip dummy
  input evaluation (`queued == 0`, ~300 B/group smaller state; arm64 release
  default layout -31% to -60% ns/row, x86-64/aligned timings owed at task
  583), with bit-identical outputs and a v9–v14 loader that verifies and
  strips the legacy stand-in cleanly.

- **Atomic span and window state-cap enforcement across all twenty `HeldCap`
  models** (SPAN-2, SPAN-3, REG-11). Checking `max_state_bytes` now runs
  read-only across all targets and post-expiry window bytes before mutating
  any online state, clock, or earlier target buffer; once over cap, subsequent
  rows leave pre-cap state unchanged.

- **Stamp-gated `predict_with_floor` and clock-window scored reads**
  (PLAN 578f follow-up). Routed ungated `predict_with_floor` and scored
  reads through exact row stamps across `hawkes`, `ewm_moments`, `expectile`,
  `isotonic` (including pre-trim floor detection), `ddsketch`, and
  `corrchange`, and fixed temporal `label_clock` scored-row stamp origin so
  window edges match learned steps to the bit.

- **Import-time x86-64 CPU check verifies OS YMM support and enforces W^X on
  Windows** (PYO3-2 (1, 2)). Checks CPUID `OSXSAVE` and `XGETBV` XCR0 bits
  before reporting `avx`, `avx2`, or `fma`, and allocates Windows stub memory
  `PAGE_READWRITE` before `VirtualProtect` to `PAGE_EXECUTE_READ` (freeing
  on failure). Added the 50-seed `isotonic` oracle-ledger grid (PLAN 573).

- **Window operators hold finite means, variances and rates at extreme
  half-lives up to `f64::MAX`** (WIN-4, WIN-5, WIN-10 option (b)). Each
  kernel with finite `half_life >= 2^511` now scales its masses into a
  power-of-two unit `2^k` so `half_life * scale` stays in `[2^510, 2^511)`,
  preventing overflow in `h / ln 2`, `m * x`, and `V1^2` without adding
  state bytes or bumping `WINDOWS_VERSION`. Where `t * ln 2 / h < 2^-53`,
  mass reads the linear scaled interval `t * scale` directly, and
  `Stat::Rate` uses clock-unit `clock_mass` with an overflow guard. Below
  `half_life = 2^511` no bit moves. Helpers move: `rp.ops.ewm_mean`,
  `rp.ops.ewm_var`, `rp.ops.ewm_std`, `rp.ops.ewm_rate`, at those half-lives.

- **Remaining core state-file load checks** (STATE-3). State restoration
  now verifies span/window byte caps on load (`glm`, `expectile`, `sgd`,
  `robust`, `bocpd`, `hmm`), `rls` factor pivots and finiteness, `sgd`
  `StepGain` invariants on both serde and `State::restore`, and weight
  invariants in `glm`, `expectile`, `bocpd`, `hmm`, and `lasso`, with no
  schema bump and no change to valid saved states.

- **Resolved five RUSTSEC advisories in `Cargo.lock`** by updating `url`
  (2.5.8 to 2.5.9), `form_urlencoded` (1.2.2 to 1.2.3), and `zstd` /
  `zstd-safe` / `zstd-sys` (0.13.6 / 7.4.2 / 2.2.0) under MSRV 1.95.

- **`emit_breaks` no longer keeps a residual whose square overflows**
  (W14-15, found by a sweep of every kind with a row at the input bound
  and a save after it). A residual is not bounded by the inputs' bound: an
  `ar` or `vector_ar` fit whose lag was `1e100` predicted the row after it
  past `1e154`, and the recursive residuals' spread, `Σ ω v²`, became
  `inf` for good. Every later residual was then studentized to 0, and the
  state was refused at its load as "shaped for other features, lags or
  levels". Such a residual now only ages the sums, as one that is not a
  number does. Only the rows after such a residual move. Moves:
  `*.studentized_*`, `*.cusum_*`, `*.break_wald_*`.

- **A `garch` state saved after a row at the input bound loads again**
  (W14-15, from TEST-11's property test: 133 returns, `1e100` at row 123,
  saved after it). After a squared return of `1e200` the step's `ω` is near
  `1e195`, and the projection in the step's metric, whose tolerance its
  point's scale sets, left GARCH's and GJR's `α` and `β` at `ω`'s
  rounding, `1e167` to `1e180`: an explosive process, outside the set the
  load reads, so the load refused it as damaged. The step now holds the
  sum's bound, `α + β ≤ 1 − 1e-4` (GJR's `α + γ/2 + β`), as it holds the
  bounds at 0, cutting a sum past it back to the bound; a point the
  projection left inside its own tolerance keeps its bits, so no stream
  without such a row moves. Under variance targeting the same row took an
  entry of the information matrix past `1e308`, `inf` for good: no step
  was solved again and the state was refused too. A row whose update a
  running mean cannot hold is now not learned, as an absent residual is
  not. Each form and shape, after `±1e100` and the row past it, now loads
  and goes on to the bit (`a_state_after_a_row_at_the_input_bound_loads_and_goes_on_to_the_bit`),
  and a state outside the set is still refused. Only the rows after a row
  at the input bound move. Moves: `garch.*`.

- **`glm` under the log link no longer runs away on an upward step**
  (PLAN 581, GLM-4; from Rheon C's oracle work). The Fisher step moves the
  row's own `η` by `δ = q' w μ^(1−p) (y − μ)` (`q' = x̃'(G + R I)⁻¹x̃`, `p`
  the variance power, 1 for the Poisson and 2 for the Gamma): downward by
  less than 1, but upward by an amount that grows as `y μ^(1−p)` without
  bound as `μ` falls. With `refit_rows = 0` and `max_step = inf`, over 100
  seeded streams of 300 rows at 3 coefficients, the coefficients passed 10
  on 0, 17, 0, 1, 7, 35 and 64 of them (Poisson, Gamma, Tweedie at `p` 1.2,
  1.5, 1.8, 2.5, 3); under the default spec, whose cap is off after its
  refit, one target 1000 times its draw at row 250 sent them past 10 on 14,
  41, 17, 38 and 48 of 100 (Poisson, Gamma, Tweedie at 1.5, 2.5, 3). Now,
  on every learned row the start's cap does not hold (no refit, or once it
  has run), an upward step that would carry `η` past `ln y` is scaled, as
  `max_step` scales one, so that `η` lands on the root `u` in `(η, ln y]`
  of the row's own proximal problem, `u − η + w q e^((1−p)u)(e^u − y) = 0`,
  `q = x̃'(λG + R I)⁻¹x̃` before the row (by Sherman-Morrison from the step
  already solved: no second solve), the smaller of its scale and a cap's
  winning. The root is a bracketed Newton solve, run only on such rows.
  With it no seed of either set passes 10, against statsmodels' family
  objects and scipy's `brentq` row by row and statsmodels' `GLM` at the
  end (`tests/test_second_opinion_glm.py`, in the oracle ledger as
  `log_link_guard`), and over 100 seeds a family of the Rust tests' own
  streams, where the step without it ran away on 0 to 57 (no refit) and 23
  to 44 (default spec) (`glm/guard_tests.rs`). It is a floor, not a
  remedy: without a refit the first rows' curvature stays in `G`, and the
  refit or a cap of 1 makes the fit accurate. A row it does not fire on is
  the Fisher step's to the bit: over the 1,440 log- and logit-link runs of
  the grid that checked the exact step's change (refit waiting, run and
  given up, capped and not, decayed and weighted), the 1,321 with no firing
  row gave every output's bits as before, and the 119 with one moved (116
  of them without a refit, 3 of the 288 after a refit of 40). The start's
  cap still holds the rows before the refit, where the guard would have
  fired on 17 to 30 of 100 calm streams. The logit link takes no guard: its
  step moves `η` by `w (y − μ) q'`, at most `w |x̃|²/R` either way, and
  over 960 seeded streams (3 and 21 coefficients, means down to `e^−7`,
  0/1 and fractional targets) it passed 10 on none. No measurable cost on
  arm64: a calm stream and one with a target 1000 times its draw every
  100th row, at 3 and 21 coefficients, after a refit of 210, ran 0.98 to
  1.02 times the time before at the median of 6 ABBA rounds, an identical
  binary 0.98 to 1.02 (release, load 6 to 13); not timed on x86-64.
  Moves: `glm.*` on rows where the guard fires (the golden pipeline's
  `glm` at row 119, 41.87 to 3.87 against a target of 0.10; the current
  `glm_cap` and `glm_refit_done` state fixtures).

- **`glm` under the inverse and power links fits each row exactly after
  its refit** (PLAN 581; review 2026-11-23, GLM-3 (1)). These links give a
  mean only where `η > 0`, and the Fisher step scored a row at the fit
  before it: one Gamma target 1000 times its mean pushed `β` past the
  domain's edge, the rows after it had no mean and taught nothing, so none
  brought it back -- 197 to 998 null predictions after a refit that had
  run in 11 of the 18 seeded streams of `glm/prox_tests.rs`, and on the
  statsmodels grid's stream below, 58 standard errors off with 454 null
  in its first seed (measured on 8f43d614); a group whose refit was given up past
  `refit_budget` kept every coefficient at 0, no mean, null for good. Once
  a target's refit has run or been given up, each learned row now
  minimises its own penalized deviance, `w d(y, μ)/2 + (b − β)'(G + R I)(b
  − β)/2`: its `η` moves along `P x̃` to the one root `u > 0` of `u − η +
  (w q/(p − 1))(y − u^(−1/(p−1))) = 0` (`q = x̃'P x̃`, `P = (G + R I)⁻¹`;
  the Gamma's in closed form, the Tweedie's by Newton's passes), which lies
  between `η` and the link at `y`, and `G` takes the row at the smaller of
  its Fisher weights before and after. The start's cap of 1 no longer
  holds a given-up group's rows under these links; `max_step` still holds
  `|u − η|`. Against statsmodels' `GLM` (held to the link's domain:
  restarted from the in-domain minimum where its IRLS settles on negative
  means) on 16 adversarial streams of 3,000 rows, 20 seeds each
  (`tests/test_second_opinion_glm_canonical.py`, in the oracle ledger):
  the median seed 0.03 to 0.21 standard errors off without a far target
  (0.58 at 20 features), the worst 0.11 to 0.86; with a target 1000 times
  its mean, or a first target of 1e6, the median 0.8 to 1.6 and the worst
  6.2 (58 before), at most 16 null predictions after the refit (933
  before). The log and logit links keep every bit: the digests of 1,440
  runs over the Poisson, Gamma, binomial and Tweedie under them, with the
  refit waiting, run and given up, capped and not, decayed and weighted,
  were equal before and after, and `glm/prox_tests.rs` replays their rows
  through the Fisher step to the bit. With neither a refit nor a cap under
  the power link, over 100 seeded streams at each of five powers from 1.2
  to 3, the Fisher step ran more than 20 standard errors from the batch fit
  on 6% to 45% of them, the exact step on none. The ridge under these links is not
  free of the target's units (`β` is on the scale of `1/μ`), now said in
  the docstring and MODELS.md. Moves: `glm.*` (the Gamma's inverse link
  and the Tweedie's power link only).

- **`glm`'s refit at the log link's clip, a refit given up, and rows at
  the doubles' edges** (review 2026-11-23, GLM-1, GLM-3 (2), GLM-4, GLM-5).
  The refit of the first rows started at `ln ȳ` and read a row's score at
  the clipped mean `e^30` as if it were not clipped, while its objective,
  flat in `η` past the clip, read the clipped mean: at a Poisson target of
  1e14 the intercept went to 32.33, and at 1e25 to 1e6, reported as
  converged. A row past the clip now has no score or curvature in the
  refit, the start is held to the clip, and the fit stops at the clip's
  edge, the nearest mean the link gives. A line search that finds no step
  lowering the objective is convergence only where the full step's
  predicted fall is too small for the objective to show; otherwise the fit
  stands and counts in `solve_failures` (under the Gamma's inverse link a
  start `1e15` times worse than the fit in reach was reported converged).
  A group past `refit_budget` kept no step cap where the spec left
  `max_step` out (a row moved its own `η` by 2.6); it now keeps the
  start's cap of 1. A row whose score overflows (`x = 1e100` at `η = −30`)
  teaches nothing, as one whose Gram overflows does, where it left `1e298`
  in the Gram and froze that direction. The Tweedie deviance past the
  largest double is `+∞`, not NaN, and the Gamma's where `y/μ` underflows
  is finite; no family takes an infinite target; a negative weight handed
  to the model directly is a weight of 0. Every row inside the clip, with a
  refit that runs or no refit, keeps its bits. Moves: `glm.*` (the cases
  above only).
- **`expectile`'s windows and refits keep no fit of rows that left, and fit
  a constant, far-off or dead feature** (review 2026-11-23, EXP-1 to
  EXP-4). At `τ ≠ 1/2` a clock window emptied by a gap, or a row window
  with fewer rows carrying the target than coefficients, read the fit of
  the rows that had left; it now reads none, as `τ = 1/2` did, and the
  lost fit counts in `solve_failures` at every level. The exact refit, of a
  window or of the first rows, falls back, where its raw solve fails, to
  the solve about its rows' own weighted means: a feature constant at
  -1500 read NaN on every row of a window, and one at `1e6 + 1e-3 N(0,
  1)` too; each now reads the exact fit. The solves about the means read
  the pivot floor against each pivot's own diagonal, so a feature that is
  always 0 beside one of spread 1e7 is fitted under the ridge, where the
  one pass froze at an early row's fit. On the row clock, `predict` and a
  row of weight 0 read a window `d_clock` rows on, as a numeric clock reads
  it `d_clock` units on (the bank scores a row of weight 0 by `predict`,
  so this moves rows scored under `embargo`). A clock window's `min_weight`
  gate reads the weight the row reports, the window's before the rows
  that leave at the row, as `n_eff` and `hawkes` read it: a row reporting
  `weight_sum` 5 against a floor of 3 was withheld with no reason. Every
  stream whose solves passed their floors keeps its bits. Moves:
  `expectile.*` (the cases above only).
- **A spec is refused for what no stream can carry, and by its own key**
  (the 2026-11-23 review, batch i, PLAN 578i). A NUL character in a
  feature, a feature set, a `deco` block, an `ew_class` class or any column
  a spec names reached a field name of the Arrow export, which panicked
  after the bank had learned the chunk; each is refused when the spec is
  checked. `kmeans`' `update_every` and `split_merge_every` and
  `corrchange`'s `permute_every` at `inf` write `"inf"` in JSON, where
  `null` made `resolved_defaults` and the state's JSON export refuse. A
  refit's count given beside its span is refused at 0 too (the span ran and
  the 0 was ignored). A feature named `intercept` is refused only by the
  fourteen models whose fit names its own constant so (`audit`, `bocpd`,
  `corrchange`, `deco`, `rcov` and `marginal` refused it). `sgd` names
  `huber_refit_span` and `max_state_bytes` with its other Huber parameters
  under another loss, and a span refit at an infinite cut is named by its
  span. A repeated level of `resid_quantiles` or `mahal_quantiles`, and a
  repeated or overflowing half-life of `hawkes`' `kernel_half_lives`, are
  refused by their own key (they blamed the output's field names, or
  `kernel_decays`). A `refit_budget` with no refit is refused on `glm` and
  `expectile`. A `glm`'s formula target resolved outside its family's
  support is refused naming the row, as a column target is, where the model
  skipped the row and still counted its weight. A bank file of another
  model is told by its `type`, and a formula target with no operator
  looking ahead is told all eight that do. No output moves.
- **State files and checkpoints** (the same review). `save_checkpoint`
  refuses a stage whose checksum is missing (a state cut short, or damaged
  in its last bytes), which replaced the good checkpoint on disk, and a
  stage from a file written before the envelope. Damaged Arrow IPC in a
  `refresh_time` state or a window run's last row is refused, not a panic;
  a length a damaged file claims reserves at most 1 MiB ahead of the
  bytes. A checkpoint's save holds no second copy of a stage. Every saved
  file's temporary is created new (`O_EXCL`), never through a file or a
  link already at its name, and with the destination's permission bits
  from its first byte; setuid, setgid and sticky are not copied. A path
  ending in a separator names no file and is refused before a run, in the
  command line and in every Python plan form that saves. `audit`, `micro`,
  `rcov`, `ftrl` and every model's diagnostic moments refuse a restored
  state that no stream writes (a minimum above the maximum, a cluster count
  that is not the labels', a ring past its depth, a negative sum). The
  bank's save and load run without the GIL.
- **The command line and Python** (the same review). The NDJSON output
  writes a list or an array of zoned instants in UTC, as a column is
  written. The closing lines keep a group whose last row was skipped among
  the withheld. A required model key left out of a TOML file is said as
  missing, without blaming a key given. `drift_options` is checked as any
  mapping, and each key by its type; six counts added since 2.0 are told
  their floor of 1. `hawkes` warns of a window past half its cap only once
  the spec passes its checks. `ModelBank.threads` read during a
  `fit_predict` on another thread says the bank is busy. Docstrings that
  said `WrongTypeError` and `RefusedValueError` were each both a
  `TypeError` and a `ValueError` say the one class each is. The build
  records the features a `target-cpu` psABI level and a `-feature` imply.
- **The window operators far from their rows, and their state** (review
  2026-11-23, PLAN 578d). An `ewm_quantile` window's sketch, made when its
  rows turn over, was anchored at its end row whether that row held a
  value or not, and its weights are discounts from the anchor: past 1074
  half-lives from a null end row the rows with values weighed 0 and the
  quantile was null (WIN-2). It is anchored at the nearest row with a
  value, and a window looking ahead whose anchor row has left, leaving
  rows weighing less than `2^-64` of it, is made again from the oldest of
  them. A number clock whose every step is finite but whose distance from
  its windows' first row passes the largest double is refused at that row
  by name; its windows read nothing from there and the state it saved was
  refused as damaged (WIN-9). A window run's state whose increment lists do
  not fit its call, or that holds two states for one group, is refused as
  damaged at its load; a short list panicked at the next row (WIN-11). A
  quantile's state is checked for the weights a row's removal puts back
  and for a weight with no anchor (WIN-7). On the suite's long-window and
  definition streams no output moves by a bit. Helpers move:
  `rp.ops.ewm_quantile`, past 1074 half-lives from a null end row.

- **A window read far from its values weighs them by their own masses**
  (review 2026-11-23, PLAN 578d, WIN-1 and WIN-2 (3)). The decayed mass of
  an interval `[a, b]` seen from a row at `T` was the difference of two
  masses from the row, `M(T − a) − M(T − b)`, which loses a bit of the mass
  for every half-life between the row and the interval and is 0 from 54,
  where both round to `h / ln 2`. So a window whose newest values are
  followed by null rows, or looking ahead one whose values come long after
  the row, read a mean, a variance and a standard deviation that drifted,
  then dropped the older values, then went null. Against the definition in
  80-digit decimal (`tests/reference_windows.py`), the mean of 100 and 200
  a unit apart, read `T` half-lives later over a window of 200, was 1.2e-14
  of 200 off at 10 half-lives, 8.7e-9 at 30, 1.5e-5 at 40, 4.0e-4 at 45 and
  a quarter of it from 54; on a stream with runs of 40 null rows, a window
  of 120 half-lives read a mean a quarter of the largest value off, and
  null on 20 rows with a value in the window, and a window of 15 half-lives
  read 4e-13 off. Under a finite half-life the mass is now taken with no
  subtraction of near-equal numbers. Looking back it is taken from the
  interval's far end: `λ^(T − a) (h / ln 2) expm1(u)`, `u = (b − a) ln 2 /
  h`, for an interval shorter than a half-life, and `(h / ln 2)(λ^(T − b) −
  λ^(T − a))`, where the first term is at least twice the second, for a
  longer one. A window's cut reads its oldest value's interval at the
  window's far edge, whose distance from the row is the window up to
  rounding and is kept between rows, so a row makes one libm call, as it
  did before the fix. Looking ahead the mass is the interval's own,
  discounted from its near end, `λ^(a − T) M(b − a)`. With no decay it is
  the length, as it was. A
  mean looking ahead is read where its sums are anchored, at the first row
  in the window with a value: discounted to the row at its close, values
  more than 1074 half-lives ahead weighed 0 and the mean was null. The two
  forms against 120-digit decimal, over half-lives from `1e-3` to `1e9`,
  intervals from `1e-12` to `1e4` half-lives long and from 0 to 1,000
  half-lives away: the difference is 4 ulps off at one half-life, 2,400 at
  10, 2.5e6 at 20 and all of the mass from 54; the product is 2 ulps off to
  one half-life, 20 at 54 and 430 at 1,000 (its exponent `d / h` is rounded
  once), and in no draw more than 4 ulps further off than the difference.
  The form from the far end against 60-digit arithmetic, over half-lives
  from `1e-3` to `1e6`, windows from `1e-6` to 1,000 half-lives and
  intervals from `1e-9` of the window to all of it (4,000 draws a window
  length): a relative error of at most 4.5e-16 to one half-life, 1.6e-15 at
  10, 6.0e-15 at 54, 1.2e-14 at 100, 7.3e-14 at 500 and 8.2e-14 at 1,000,
  where the product from the near end is 4.6e-16, 1.4e-15, 6.0e-15,
  9.4e-15, 5.3e-14 and 8.2e-14: at most 1.4 times its error, the
  exponent's own rounding in both. Through `with_windows`, over eight operators, half-lives of 0.5, 4, 50 and
  none, windows of 7, 60 and 400 clock units and every `closed`: the
  largest error was 0.31 of the largest value and is 9.5e-15, one cell of
  the 96 is further off than before (9.0e-16 to 1.8e-15), and 104 rows null
  on one side alone are 8. The `ewm_mean`, `ewm_var` and `ewm_std` of every
  window with a finite half-life move, by rounding where the window is read
  at its values and by the errors above where it is read past them; a sum,
  a rate, a quantile, an extremum, a window with no decay and an operator
  with no window do not. Moves: `*.pred_*`, `*.resid_*` and `*.coef` of a
  model whose target is a window formula with a half-life (the release
  probe's has none, and none of its fields moves).

- **A running product of decays keeps a normal factor below `2^-512`**
  (review 2026-11-23, CWIN-1). Taken by a product just above `2^-512`, one
  exact scaling by `2^512` left it under `2^-512`, and the product forgot
  everything before it: a window's snapshot then read a factor of 0 for
  one of `2^-513`, and an emptied window kept its history. Two scalings
  keep it; a subnormal factor still forgets. Moves: `*.pred_*`, `*.resid_*`,
  `*.coef`, for a windowed spec whose product of decays passes `2^-512`.

- **A correlation of columns near `1e80` or `1e-85` is read** (review
  2026-11-23, CWIN-2). `corrchange`'s statistic, its critical value and its
  window sums formed `√(S_aa S_bb)` as the root of the product, which
  overflowed (every correlation 0, so 0 against a critical value of 0) or
  underflowed (NaN). Where the product is not a normal double the two
  roots are taken apart; elsewhere the bits are as before. Moves:
  `corrchange.stat`, `corrchange.crit`, `corrchange.flag`, `corrchange.since_*`.
- **`garch` at its edges: the start's line search, EGARCH's guard and
  bounds, the t's score far out, the bounds that keep a variance positive,
  the projection in an ill-conditioned metric, and a damaged state**
  (review 2026-11-23, GARCH-1, 3, 4, 5, 6, 10, 11, 12; PLAN 578a). The
  start's line search read a step from the slopes at its two ends whenever
  the quadratic model's gain was under `f`'s rounding, so a projected step
  that overshot, its model predicting a loss, was taken while `f` fell (3.5
  nats on a test objective; the review's 22 on a GARCH-t start): such a
  step is now read from `f` and taken only uphill, the slopes deciding only
  a step whose two terms are both under the rounding. Where a step left
  EGARCH's filter explosive from a point that already was, the guard
  lowered `β` alone, which raises `|β − (α|z| + γz)/2|` where it is
  negative, down to `β = 0`, more explosive than the step (0.72 against
  0.12): it now shrinks `(α, γ, β)` together, along which the guard's mean
  falls as `ln t`, to the guard's edge. The t's and skewed t's density and
  scores at `|z|` past `1.34·10¹⁵⁴` (a return of `10¹⁰⁰` on a series at
  `10⁻⁵⁵`) read `∞/∞` and poisoned the information matrix with NaN for
  good; their ratios are read in `1/z` there. EGARCH's upper bound formed
  `s/hi`, which overflowed to an infinite variance at `hi = 10⁻⁶`; it is now
  `hi + ln s − ln hi`, `arch`'s own order, and its sensitivity there is the
  bounded variance's slope, not 0 (a central difference of the two-row
  run; it was 0 where the difference reads `9.6·10⁻⁷`). An EGARCH whose
  first 75 rows were 0 had a backcast of 0 and never started; its
  backcast is then the rows' mean square. A projection leaves a bound
  `10⁻¹²` of its size short, and a shock's weight a hair below 0 times a
  return of `10⁸` reported a variance of −38.7 (GJR) and −9·10⁵ (FIGARCH),
  and a GJR with a t learned NaN from it: every bound that keeps a weight
  at 0 or above is now made exact after each projection and at the
  start's fit, FIGARCH's weights read at 0 or above, and a variance that is
  not a positive number is neither reported nor learned. Where Dykstra's
  sweeps in a metric of condition `10⁸` or more did not reach their stop,
  their point was up to 1.5 (in the metric) off the minimizer, and the
  caller took its Euclidean projection; the projection is then solved
  exactly from its optimality conditions (within `5·10⁻¹²` of the
  minimizer found in exact rational arithmetic, on every such call in the
  tests' runs; a few in 20,000 rows, and at a t's start's decrement). A
  state with `ν = −10¹⁷` sent `ln Γ` into a loop that never ended; `ln Γ`
  and `ψ` return NaN off their domain, and a state whose parameters are out
  of their set, whose shape is out of its range, whose weights are below 0
  or not numbers, or whose buffer is past `max_state_bytes`, is refused as
  damaged. A start whose rows are all 0 waits as `not_identified`, not
  `below_warm_rows`: its rows tell no process from a constant variance. The
  goldens and every state fixture's continuation are unchanged; two
  degenerate fixtures' withheld fits (never reported) moved with the line
  search. Each case's test fails on the build before. Moves: `garch.*`.

- **A broken bank says so first at the Arrow entry points**, as the frame
  pair does (review 2026-11-23, BANK-10): `fit_predict_arrow` and
  `predict_arrow` named a clock column of another type before the refusal
  that the bank cannot go on. `garch`'s next row's stamp and its pending
  warning are no longer written to its state, as no other model's are.

- **A `hawkes` window keeps the gaps after a long quiet stretch** (review
  2026-11-23, HAWKES-7, both of its paths). The window held a newer row's
  time from its block's start, so after a quiet stretch of `1e16` a gap of
  0.25 was held in `1e16 + 0.25`, which a double rounds to `1e16`. Whether
  the stretch fell before the newer block's first row or after it, the
  block formed from those times read the events after the stretch as at
  one clock: the observation `G₀₀` read 0 and every intensity was null, or
  the fit was off. Each newer row now holds its gap to the row before it,
  read from the clock since the newest row, which the window keeps beside
  the clock since the block's start (8 bytes a group, none a row). Held to
  the windowed least-squares fit of the window's events at 60 digits
  (Python `decimal`, on tick's simulated streams of one node and one decay
  and of two nodes and two decays, every row): on an integer clock under
  `window_events=8`, the worst coefficient error after a stretch of `1e16`
  went from 1.6e-2 of the largest coefficient to 1.2e-15 (one node) and
  from 1.3e-2 to 2.2e-13 (two), and after `1e18` from 2.5 to 1.2e-15 and
  from 0.81 to 2.2e-13. On ordinary streams, `window_events` 3 to 150 and
  `window_size` 3 to 80, the fits move by rounding alone, at most 1.1e-11
  of the largest coefficient (`window_size=3`, two nodes, where the system
  is near singular), and neither build is the nearer: the moved rows split
  between them, and each case's worst error against the 60-digit fit is
  the same to two digits, smaller in eleven cases, larger in the five of
  one stream (1.3e-14 to 1.4e-14). On a clock whose sums are exact nothing
  moves. A saved window loads into the new form, exactly
  where the clock's sums were exact, as in the kept fixtures. Moves:
  `hawkes.intensity_*`, `hawkes.coef`.
- **`hawkes` reports no fit where a node has no excitation over the
  observation, and names the reason.** A window that held no event of a
  node before the read still reported a fit: taking the node's events back
  left rounding in its sums, and the scaling to a unit diagonal hid that
  column from the pivot test, so the coefficients were a fit of the
  rounding. Against the 60-digit fit, 52 rows of the streams above whose
  system is singular reported one (18 of 158 under `window_size=3` with
  one node; 1 to 4 a case elsewhere); none does now, and no row whose fit
  exists lost it. The window counts each node's rows with an event and
  withholds the fit while a node has none before the read's clock, and a
  node's sums are set to 0 as its last event leaves. Every `hawkes` row
  whose intensities are null with its weight at `min_weight` now names
  `not_identified` in `withheld_reason`, where it named nothing: before
  every node's first event, a window without a node's events, and two
  nodes whose events fall on the same rows.
  Moves: `hawkes.intensity_*`, `hawkes.coef`, `hawkes.withheld_reason`.
- **`ewm_moments`, `realized` and `power_variation` recover from a value at
  the input bound.** A moment or a power of a value near `1e100` passes
  the largest double (a fourth power is `1e400`) and overflowed to `inf`,
  which no decay washes out: 29,000 rows later `ewm_moments`' kurtosis and
  `realized`'s `tq` were still NaN, and a window's next take-back of the
  term, `inf − inf`, left `realized`'s and `power_variation`'s window sums
  NaN for as long as the window held a row. `ewm_moments` now holds each
  summary's moments at a scale of a power of two once they would pass the
  largest double, so they are kept exactly however large, a skew or a
  kurtosis is read while its moments are past a double's range, and a
  central moment or a cumulant past it is withheld as overflowed; they
  wash out as the stream's own do (a fifth moment of a row at the bound,
  of weight at the bound, takes about 2,000 half-lives). `realized` and
  `power_variation` hold a term and a sum past the largest double at it,
  a bound that each output reads alone, and a window sums its terms again
  where one leaving would leave it only rounding (a return near the bound
  leaving a window of ordinary ones, whose compensated sum kept nothing of
  what was left); `realized`'s Lee and Mykland window does the same, and
  `power_variation` forms a product of powers that passes the largest
  double from each factor's fraction and power of two, so `0 · inf` is 0.
  Below the bound nothing moves, to the bit: every output and state on
  heavy-tailed GARCH returns, row by row, is the build's before.

- **`drift_kind="adwin"` keeps a state that loads after a residual whose
  square passes the largest double.** ADWIN sums each row's absolute
  residual and its squared deviation; a residual past about 1.3e154 (an
  `expectile` fit after a target at the input bound) made the spread
  infinite, and the bank refused its own saved state as damaged. The sums
  now stop at the largest double, the most a double holds; below that
  residual nothing changes, to the bit.
- **`ModelBank.write_json` exports every state, NaN and infinities
  included, wherever they sit** (JSON-NaN). The export tagged a non-finite
  float only in a field annotated by hand; any other reached JSON as
  `null`, so the export's read-back refused the bank. On main 31 of the 35
  kinds refused under an embargo with withheld rows (a held `score_pred`
  is NaN on a withheld row), and `deco` (`rho`), `garch` (`theta`) and
  `tdigest` (an empty digest's `lo`, `inf`) refused without one. The JSON
  export now passes every float through a wrapper around `serde_json`'s
  serializer and deserializer (`rheon_core::tagged`), so a new field or
  kind needs nothing. A NaN keeps its bits: `"nan"` is the usual one,
  `"-nan"` one with the sign bit set (what `0.0 / 0.0` gives on x86-64),
  and `"nan:0x"` with 16 hex digits any other, where every NaN was
  `"nan"` and an x86-64 NaN would not have read back to the state's bytes.
  The state file's msgpack is unchanged byte for byte: the frozen state
  fixtures pass untouched. `tests/test_state_json_every_kind.py` exports
  and resumes every kind of the registry with an embargo, withheld rows,
  null and zero-weight rows and every output switch, at four points of
  the stream.

- **`power_variation`'s normalized terms scale by the returns' weight, and
  `n` is Kish's count under a window too** (Fable's W13 review, B1 and B2,
  as `realized` was fixed). `normalize` multiplied a term of powers `p` by
  `n^(Σp/2 − 1)` with `n` Kish's count, so the tripower quarticity over
  the bipower variation squared was `W/V`, not 1, at a constant volatility
  under unequal or decayed weights: bipower's statistic made of the terms,
  `√n (1 − BV/RV)/√(ϑ max(1, TQ/BV²))`, had a standard deviation of 0.70
  under a half-life of 100 rows, 0.5 at a weight of 0.25 (simulated, 2,000
  streams a case). The factor is now the weight `W`, which is `n` at unit
  weights without a decay, and `n` under a window is Kish's count of its
  weights where it was the count of returns: the statistic's sd is 0.96 to
  0.99 and its size at 2.326 0.009 to 0.014 in each case (2,000 and 20,000
  streams), and the normalized quarticity is `realized`'s `tq` under a
  decay too.
  Terms whose powers sum to 2 (`[2]`, `[1, 1]`) do not move. Moves:
  `power_variation.*`.
- **`huber` and `quantile` under `standardize=True` take their scales
  from every row** (review 2026-11-23, REG-18; the user's decision,
  "Scales from every row"). The scales came from the moments of the rows
  the fit's own Gram holds. Under `quantile` that Gram holds only the rows
  inside the smoothing band, near the fit, so a 0/1 feature that is
  constant on them had no variance there. It was dropped, and its
  coefficient held at 0: `y = 2x₀ + 20x₁` with two outliers fit
  `[16.67, 0.29, 0.0]`. Each target now keeps its features' moments over
  every row it is learned on with a positive weight, decayed as the
  model's own, and its scales are read from them, refreshed at each row
  that moves its band. The case above fits as the unstandardized fit and
  statsmodels' `QuantReg` do, within the band's half-width. A feature is
  dropped only where it has no spread over those rows (and none in the
  band). Under `huber` the scales move from the Huber-weighted rows' to
  every row's, which moves its fit by the ridge's share. A state of schema
  71 or earlier loads and starts the moments at its first row after the
  load, reading the band's scales until they give one (rule 5's
  twenty-ninth exception). Moves: `huber.*`, `quantile.*`.

- **Weights too small to square in a double count as rows** (review
  2026-11-23, REG-12). Kish's count `(Σw)² / Σw²` is the same at every
  scale of the weights, but below about `1.5·10^-154` each `w²` was
  subnormal, and below about `2·10^-162` it was 0.
  `sgd`'s and `pa`'s warm-up then never switched, `sgd`'s level never
  warmed, `rls`'s Kish ratio (and with it `se_coef` and the error
  inflation) was absent, and every accumulator's Kish size, which
  standard errors divide by, was absent too. Each sum of squared weights
  is now kept beside a power of two of its own, and a row's weight enters
  it at that scale. While the weights square to doubles the exponent is 0
  and every operation is the plain one, to the bit. A state writes no
  exponent then, so its bytes are as before; one at such weights writes
  `w2_scale` or `s2_scale` beside its sum, or an accumulator's `q_sum` as
  `[q, s]`. Moves: `sgd.*`,
  `pa.*`, `rls.*`, `ewridge.*`, `lasso.*`, `ew_cov.*`.

- **A mean takes a row after a gap that forgot its history as the row
  itself** (review 2026-11-23, REG-7). A mean steps toward each row by `b·(x
  − m)`, and where the history keeps almost none of the weight (`b`
  within a rounding of 1) that step is rounded at the mean's level: a
  mean at `1e18` took a row at 1, after a gap of ten thousand half-lives,
  to 0, and `ewridge` predicted 0 where its rows read 1. Below a history's
  share of `2^-52` the step is taken from the row back, `x − a·(x − m)`,
  the same number exactly, rounded at the result's level; after a gap
  that forgot everything the mean is the row's, to the bit. A row whose
  history keeps more than `2^-52` of the weight moves no bit. Moves:
  `ewridge.*`, `lasso.*`, `ew_cov.*`, `ew_class.*`, `sgd.*`, `huber.*`,
  `quantile.*`, `kalman.*`, `hmm.*`, `deco.*`, `corrchange.*`, `*.autocorr_*`.
- **Kish's size holds across a long decay** (review 2026-11-23, COV-4). A
  step of no weight decays the weight by `λ` and the squared weights by
  `λ²`, which across 538 half-lives is below the doubles: `Σw²` faded to 0
  first, and `ew_cov(bias=False)`'s variances, covariances and distances
  went NaN, `rls`, `ewridge` and `lasso` read an infinite error inflation
  and no standard errors, though no decay moves Kish's size. The sum's
  power of two now takes such a decay, to the scale of the least normal
  weight, and a weight decayed past the normal doubles counts as no rows.
  Moves: `ew_cov.*`, `rls.*`, `ewridge.*`, `lasso.*`.
- **`ew_cov`'s components wait for a defined scale** (review 2026-11-23,
  COV-1). Under `bias=False`, components refreshed while one row was read
  (a first row whose weight alone reaches `min_weight`, or a window just
  emptied by a gap) have NaN variances, and stood for the whole
  `pca_every` cadence; they are refreshed again on the next row. Moves:
  `ew_cov.pc*`.
- **`deco` learns nothing from a row of weight 0 at its standardiser's
  mean** (review 2026-11-23, DECO-1). Such a row has no estimate, `0/0`,
  and skipped the decay of its level's weight that a row of weight 0 away
  from the mean took, so the row's values moved `rho` after it. A row
  whose squared standardised values pass the doubles now has an estimate
  `u`, read at a power of two of each block's sums, where it was NaN, in
  `deco` and in `corrchange`'s `scalar` CUSUM (COV-5). Moves: `deco.*`,
  `corrchange.*`.
- **`ew_class("diag")` scores a class with a constant feature after its
  ridge has faded** (review 2026-11-23, COV-3). Past about 1,075
  half-lives the decaying ridge is 0, and a feature constant within a
  class read `0/0` on every row after: the class and its probabilities
  were null for good. Such a class takes the jitter `"full"`'s and
  `"tied"`'s factorization takes. Moves: `ew_class.class`, `ew_class.p_*`.
- **A window's ridge is the window's** (review 2026-11-23, COV-3; rule 5's
  thirty-second exception). A windowed `ew_class` and `ew_cov` read their
  precision prior's scale off the whole history, its share of the
  history's weight, against the window's co-moments: after 394 rows had
  left a window of 6, `ew_class` read 0.99 for a class a model of the
  window's rows reads at 0.50, and `ew_cov`'s distance was 7.3 times off.
  The window's scale is the prior's weight over the window's weight, which
  with no decay is a fresh model's on the window's rows; `"tied"` and
  `"diag"` read it off the window's accumulators, as `"full"` did. A
  saved windowed state goes on with the window's ridge. Moves:
  `ew_class.class`, `ew_class.p_*`, `ew_cov.mahal*`, `ew_cov.partial_corr*`.
- **`marginal`'s windowed lag correlations are re-centred over the rows
  they are taken on** (review 2026-11-23, MARG-1). Under a window the lag
  moments are taken about the series' first values and re-centred at the
  window's means when read, which is exact only where every row in the
  window has its partner `ℓ` rows back. A target absent the row before, or
  the first rows after a session break, left a term that grows with the
  series' drift from its first value: a series at 1000 after a first row
  at 0, one target missing, read a lag correlation of 20.6 where the
  definition reads -0.12. The lag moments now keep, beside each lag, the
  rows' sums now over the rows a lagged one was taken on and those rows'
  weights, `6·L·T + 3·(L + C)·p·T` doubles a snapshot in place of `2·L·T +
  2·(L + C)·p·T` (`window_lags`' table), and a windowed step costs 1.13
  times what it did (arm64, 20 features, three lags, every lag crossed;
  no window, unchanged). A state saved before them starts
  them where it loads and reads them once its window's boundary is a
  snapshot taken after the load. Moves: `marginal.lag_corr*`,
  `marginal.n_serial`, `marginal.t_stat_serial`, `marginal.phi*`,
  `marginal.split_gain_t`.
- **`rcov`'s kernel estimate on stretches shorter than `2m` returns**
  (review 2026-11-23, COV-5; rule 5's thirty-third exception). A stretch
  emitted its leading jittered return at its `m`-th return and could not
  then close its trailing one, so a stretch shorter than `2m` returns,
  cut short by a break, read otherwise backwards. The lead is held until
  the stretch has `2m` returns; a stretch of `2m − 1` closes with its one
  jittered return, both jitters meeting, and a shorter one has none, as
  `n − 2m + 2` counts. Moves: `rcov.*`.
- **`marginal`'s Kish size is null where its squared weights faded**
  (review 2026-11-23, MARG-3). A missing target across 538 half-lives
  left `Σw²` at 0 beside a weight above 0: `n_kish` read `inf`, and `t`
  an infinity on noise. Moves: `marginal.n_kish`, `marginal.t_stat*`,
  `marginal.n_serial`, `marginal.split_gain_t`.
- **`micro`'s prune horizon is in the clock's own unit** (review
  2026-11-23, CLUST-1). DenStream rounds `Tp` up to a whole timestamp; a
  clock here is any unit, and rounded up, a half-life of 1 at `beta_mu =
  72` held an old outlier summary to 2 rows where it is 72. Moves:
  `micro.*`.
- **`kmeans` re-places a dead cluster on its own far rows with their
  weight** (review 2026-11-23, CLUST-2): it took half the weight it was
  dead at, and came back dead. Moves: `kmeans.*`.
- **`rheon.corr`** (review 2026-11-23, MATH-1, MATH-2, MATH-5): `nearest`
  reads each change relative to the new iterate, as Higham's test does,
  so a negative definite input no longer stops at its second iteration
  with the identity; `epps_invert` is `nan` for a column whose long-run
  variance is not above 0, where two negative ones read a correlation;
  `loss` refuses a `z_mse` `n` that is not a number above 3 and a `mu` of
  the wrong length, and is `nan` for a `qlike` pair not both positive
  definite and a `minvar` forecast that is not. Helpers move:
  `rheon.corr.nearest` on a negative definite input.
- **Refusals** (review 2026-11-23, REFRESH-1, REFRESH-2, REGIME-1, MARG-2,
  COV-2): `rp.stream.refresh_time` resumed on a clock of the other kind is
  refused before the points a state held come out (they came out cast to
  the input's clock), refuses a state whose last clock is not a number or
  of the other kind, warns of an order hazard and of a spent single-use
  source, and is not pure where it saves a state; `corrchange` refuses
  `permute_every` outside `kind="window"`, and a state whose clock since
  the last draw does not match its cadence; `marginal` refuses a state
  whose runs do not match its window; `EwCov::from_moments` and
  `EwCovDiag::from_moments` at a weight above 0 know no squared weights.

- **Five edge cases of `rheon.corr` and `rheon.gram`** (review 2026-11-23,
  MATH-6). `corr.mp_edge` and `corr.mp_density` refuse a count `n` or `m`
  that is not finite; NaN passed the check and gave NaN edges.
  `corr.absorption` and `corr.spectral` read a matrix's symmetric part:
  the eigensolvers read the lower triangle alone, so the upper half of a
  matrix whose halves differ went unread. `corr.from_blocks` names the
  pair that fails its symmetry check where one side is NaN; it named
  another pair that matched. `gram.subset` of a Gram with no targets gives
  `cross_moments` the subset's width. `gram.solve_subsets` refuses a
  position that is not a whole number, where `True` read as 1 and `0.5`
  as 0. Helpers move: `rheon.corr.absorption` and `rheon.corr.spectral` of
  a matrix whose halves differ.

- **`ewridge` under `target_gaps="pairwise"` reads each target's errors at
  its own rows** (review 2026-11-23, REG-13). Its slopes solve the Gram
  of every row against the target's cross-moments over the rows it is
  present on, so their variance is the noise over those rows' Kish size,
  and its intercept is centred at those rows' column means. `se_coef`, the
  error inflation and the row's leverage read the Gram's size and means
  instead. A target present on a quarter of the rows had standard errors
  half the size of least squares' on its rows (statsmodels' WLS on the
  pairwise-complete rows); they now agree within the sampling gap between
  the two Grams. `"own_rows"` does not move. Moves: `ewridge.*`.

- **`rheon.gram.merge` takes nothing from a part with no weight on a
  target** (review 2026-11-23, MATH-3). The merge weights each part's
  target moments by its share of the target's weight, so a part with none
  entered at a share of 0. A Gram built elsewhere may hold NaN for a target
  it has no rows of, and `0 · NaN` made the pooled moments NaN, under
  `within=True` too. A part's moments for a target it has no weight on are
  now read as 0, and the merge with it is the other parts alone for that
  target. The Grams `ModelBank.gram()` returns hold 0 there and merge as
  before. Helpers move: `rheon.gram.merge` of such a Gram.

- **`rheon.gram.coef_stats` counts an intercept off the fit in the
  residuals** (review 2026-11-23, MATH-4). Its residual variance was the
  residuals' variance about their own mean, so coefficients whose
  intercept was not least squares' `ȳ − m'b` read as fitting better than
  they do: `[100, 2]` on `y = 2x` gave `r2` 1 and `sigma2` 0. It is now
  their mean square, with the intercept's error squared added, which is 0
  to a rounding for the coefficients `rheon.gram.solve` returns. Helpers
  move: `rheon.gram.coef_stats`'s `r2`, `sigma2` and standard errors, at
  ordinary inputs, by that rounding and more for other coefficients.

- **`huber` and `quantile` refuse a state whose refit span has no place on
  the clock** (review 2026-11-23, REG-16). A refit over a span of the
  clock keeps where the span began, and `sgd`'s load checked that a state
  has that place exactly when its configuration has a span, but
  `huber`'s and `quantile`'s did not. A damaged state without its place
  loaded and never closed its span, holding rows until `max_state_bytes`
  stopped them. It is now refused as damaged, as `sgd`'s is.

- **`lasso` reads the size a decayed stream grows to with its first row at
  no clock** (review 2026-11-23, LASSO-2). A descent that runs out of
  sweeps is not counted in `solve_failures` while the Gram's rows are too
  few for its features and more rows would cure it. Whether they would is
  read from the Kish size the stream settles at under its decay, from the
  product of the decays the Gram has taken. The first row has no clock
  before it and decays by 1, so that product is `λ^{t−1}` after `t` rows,
  where it was read as `λᵗ`. The settled size came out up to twice the
  true one, so at 50 features a half-life of 30, which settles at 87 rows
  against a bound of 115, was excused on its first rows. The decay per row
  is now solved from the size and the product together. Moves: `lasso.*`.

- **A positive definite system whose trace is past the largest double
  solves** (review 2026-11-23, SOLVE-1). The factorization's jitters are
  multiples of the mean diagonal, the trace over `k`. At `diag(1e308,
  1e308)` the trace was infinite, the first rung's jitter `0 · ∞` NaN, and
  every rung failed, so the fit was counted a failure. The first rung now
  adds nothing whatever the base, and the base is the sum of each entry
  over `k` where the trace is infinite. A finite trace keeps its bits.
  Moves: `*.coef`, `*.pred_*`, `*.resid_*`, at such a trace.

- **The weighted LARS path holds at penalty weights near the ends of the
  doubles** (review 2026-11-23, MATH-8). The path with a penalty weight
  per column runs on the correlations over `w_i w_j`, which were 0 at
  weights of `1e200`, so every column read as collinear and every slope
  stayed 0, and infinite at `1e-160`. The weights are now taken to a power
  of two near 1 first, which moves no bit of the path and multiplies its
  penalties back. Weights more than `2^256` (about `1.2e77`) apart, past
  what those correlations can hold, are refused with a message that says
  so.

- **`sgd`'s and `pa`'s coefficient constraints project soundly at any
  feature scales** (review 2026-11-23, REG-8 and REG-19). Under
  `standardize=True` the projection onto `coef_min`, `coef_max` and
  `coef_sum` takes steps of `1/s_i²` per unit of its multiplier, `s_i` each
  feature's scale. At a spread near `1e-155` that step is infinite, and the
  fit was NaN for good from the row the warm-up ended. Near `1e-154` the
  sum of the steps was infinite and the point was left off the sum. At
  scales `10^156` apart a breakpoint left the doubles and was dropped from
  the search, and the point was off the sum by a third; at `10^85` apart
  the steps cancelled and a coefficient read `-3.6·10^121`. Where a step is
  not a normal double, a breakpoint of a finite bound is lost, or the point
  is off the sum, the projection is now made again in the caller's units
  by scale groups. It solves the coordinates within `2^53` of the smallest
  scale with steps normalized to at most 1, holding the stiffer ones where
  they are while the others can meet the sum, and then meets the sum from
  itself. A projection that was sound keeps its bits. A coordinate whose
  value in the standardized coordinates is not a double, such as
  `coef_min = 1e-220` at a scale of `1e-110`, still rounds there.
  Moves: `sgd.*`, `pa.*`.

- **`lasso`'s warm start begins at 0 where the last fit is not a number in
  the new scale** (review 2026-11-23, LASSO-3). Each solve starts from the
  last one's coefficients times the features' new spreads. A coefficient
  near `1e229`, fitted while a feature's spread was `1e-130` beside a
  target near `1e99`, is finite, but times a spread widened to `1e99` it
  is not: the descent started at `±inf` and the fit was counted a failure
  and withheld. Such a coordinate now starts at 0, and the solve converges.
  Moves: `lasso.*`.

- **`ftrl`'s and `sgd`'s AdaGrad sums never pass the largest double**
  (review 2026-11-23, REG-9). A row whose squared gradient would overflow
  was skipped, but not one whose square fits while the sum it joins does
  not: two gradients of `1.2·10^154` left the sum infinite. Under `ftrl`
  the step from it made the coefficient NaN for good; under
  `sgd(schedule="adagrad")` with an infinite `clip_gradient` the
  slot's steps were 0 for good, and NaN after a gap past the decay's
  underflow. Such a row is now skipped as the square's check skips one:
  under `ftrl` by a bound on the largest sum, which also refuses a step
  past the largest double at a small `alpha`, and under `sgd` slot by slot.
  `ftrl` forms the largest gradient in the update's own order, so a row
  whose gradient overflowed while the check's did not is refused too.
  Rows of ordinary size move nothing. Moves: `ftrl.*`, `sgd.*`.

- **`sgd`'s Huber refit on the row its scaler's warm-up completes is
  projected with the scaler's means** (review 2026-11-23, REG-6). Under
  `standardize=True` and a constraint, a refit projects its fit in the
  metric of the standardized coordinates, and the intercept takes
  `Σ m_i (β_i − β'_i)` of the slopes' move. The map of means and scales it
  reads is formed only on a row that starts in the caller's units, so on
  the switching row it was still `m = 0`, `s = 1`: the intercept kept the
  unprojected value (off by 1.46 on a 60-row test stream). It is now the
  scaler's on that row. Moves: `sgd.*`.

- **`ewridge`'s residual variance stays finite where a weighted square of
  a residual is past the largest double** (review 2026-11-23, REG-10). At
  a weight of `1e100` and a residual of `2·10^104` the square is in range
  but `w·r·r` overflowed, so `σ²` was infinite, and at the next gap past
  the decay's underflow `0·∞` made it NaN for good, with `sigma2`,
  `se_coef` and `pred_se`. Such a mean is now formed as the mean of shares,
  and a square past the largest double ages `σ²`'s weight as a row without
  a prediction does. A finite mean keeps its bits. Moves: `ewridge.*`.

- **`holt` keeps a finite level and trend across a clock step too small
  for its slope** (review 2026-11-23, REG-4). A step was read as clock
  wherever its reciprocal is finite, so at `y = 0, 10` a step of `1e-308`
  apart measured a slope of `5·10^308`, past the largest double. The trend
  was infinite, and the level NaN for good from the next row. Such a step
  is now read as one of no clock, as a step whose reciprocal is infinite
  already was: the level moves and the trend holds. A trend or a level
  whose weighted mean is in range while `w·slope` or `held·pred` is not
  (a step of `1e-200`, a rise of `1e50`, a weight of `1e100`) is formed as
  the mean of shares. A finite trend and level keep their bits.
  Moves: `holt.*`.

- **`holt`'s line fit keeps its slope at weights near the ends of the
  doubles** (review 2026-11-23, REG-5). The spread of the ages took the
  term `S0·w·ā²/S0'` in that order, so `S0·w` underflowed to 0 at weights
  near `2^-512` and overflowed near `2^512` beside a long clock step. The
  slope's gain was then lost: a straight line at every weight `1e-200`
  forecast 41% short. Where `S0·w·ā²` is not a normal double the term is
  now formed from `S0/S0'` first; a term formed in range keeps its bits.
  Only streams at such weights move. Moves: `holt.*`.

- **A coordinate descent that runs to infinities is not converged**
  (review 2026-11-23, LASSO-1). `lasso`'s and the Gram path's descent end
  when a sweep's largest move is under the tolerance. On a correlation
  matrix that is not positive semidefinite, which a window's subtraction
  can leave, the moves grow until the coefficients are `±inf`. There
  `|inf − inf|` is NaN, which `f64::max` drops, so the sweep read as one
  that moved nothing and the fit counted as converged. A descent that
  settles now converges only at finite coefficients; one that does not is
  counted in `solve_failures`, and its prediction is withheld as before.

- **A gap past the decay's underflow while a refit buffer is open forgets
  the rows before it, and the state saves and loads** (review 2026-11-23,
  REG-1). At a half-life `h`, a gap of `1075 h` or more decays by exactly
  0. Under `huber`, `quantile` or `sgd(loss="huber")` with a refit still
  filling and the MAD scale, a row whose target was null across such a gap
  took `frexp(0)` in the held median: a debug build panicked, and a release
  build read `2^-1087` for the 0, so the rows before the gap kept their
  weight in the scale. A row learned across the gap stored its factor of 0
  in the buffer, and the load refused it as damaged. The held median now
  lets every row go on a run of decays of 0, as on one decay of 0, and a
  buffer's factors may be 0. Only streams with such a gap move.
  Moves: `huber.*`, `quantile.*`, `sgd.*`.

- **A `kswin` detector's state holding a value that is not finite is
  refused on load, and a value that is not finite is no row for it**
  (review 2026-11-23, DRIFT-4). `KSWIN` sorts each sample with NaN at an
  end, where its scan reads the gap between the two samples' counts, so a
  damaged file whose ring held a NaN loaded and read a wrong statistic on
  every row the NaN stayed in the ring. The bank feeds it only finite
  residuals, so no output moves.
- **A pooled audit whose counters pass `distinct_cap` drops the counters
  below the cut** (review 2026-11-23, AUDIT-1). Merging two columns' counts
  past the cap takes the `(cap + 1)`-th largest count from every counter;
  a counter below it was taken below zero, which wrapped to nearly `2^64`
  in a release build (a debug build panicked). Two groups pooled under a
  cap of 2, counts 10, 8, 6 and 2, read a `top_count` of `2^63 - 1` and an
  `equal_by_chance` of `5e35`, and the merged state no longer loaded. That
  counter now goes, as Misra-Gries' merge drops each one at the cut.
  `ModelBank.audit()`'s `top_count` and `equal_by_chance` move after such a
  merge; no output field does.
- **An `adwin` detector takes its window's sum and spread again from the
  buckets left when it drops one** (review 2026-11-23, DRIFT-2). It took
  the dropped bucket's share out of them, as river does, and that
  subtraction cancels when the bucket held most of the window's spread:
  two outliers of `1e20` and `3.3e19` leaving a `max_width` of 25 left a
  window of zeros with a sum of squared deviations of `1.2e24`, whose
  bound no later shift could pass, and other values left it below 0, where
  the bound is NaN and nothing is cut again. The flags under the default
  `restart` are river's as before, since a row's first cut flags it and
  empties the window; under `restart=False`, or once `max_width` drops a
  bucket, a flag can come where it did not.
- **A `kswin` ring or a `hawkes` window too large for its bytes to be
  counted is refused** (review 2026-11-23, HAWKES-1). Their bytes were
  multiplied out in a `u64` that wrapped: `window_size = 2^61` read 48
  bytes and passed `max_state_bytes`, then asked for the ring at the first
  row; `stat_size = 2^63` doubled to 0 and passed the check that the ring
  holds two samples; and `hawkes`' `window_events = 2^59` read 72 bytes. A
  debug build panicked on each. The bytes now stop at the largest `u64`,
  which no cap takes.
- **Every drift detector in a loaded state is held to a shape its rows run
  on** (review 2026-11-23, DRIFT-5). Only `adwin` and `kswin` were checked,
  so a damaged file loaded an `eddm` whose last error came after its last
  row, where the next distance wrapped to `1.8e19` (a debug build
  panicked), and `ddm`, `page_hinkley` and `cusum` numbers out of their
  range or not finite. Each kind is checked against the bounds a spec
  takes and the invariants its rows keep. `adwin`'s check also refuses an
  empty top level, a window wider than `max_width`, a `min_window_length`
  of 0, and sums that are not finite or a spread below 0. The review's
  endless loop on an empty top level was gone before this change, which
  bounded that loop; the window stayed past its cap instead.
- **A fit whose residuals' variance follows its mean refuses
  `emit_specification` and `emit_tails`, and an `expectile` at a level
  other than 0.5 refuses `emit_calibration` and `emit_breaks`** (review
  2026-11-23, DIAG-11; PLAN 584 P3-3). Each test's null fails on such a fit
  by construction. The loss decides it, not the builder: `glm`, a
  non-Gaussian `kalman`, a logistic fit (`ftrl`'s default loss,
  `sgd(loss="logistic")`) and `sgd(loss="poisson")`. Their residuals have
  the family's variance and shape: on a stream a Poisson fit fits exactly,
  Breusch-Pagan and Jarque-Bera rejected on every row and RESET on a
  quarter. An expectile off the mean has residuals whose mean is not 0: at
  0.9 the calibration's Wald and the CUSUM rejected on every row. **2.0.0
  accepted `emit_specification=True` or `emit_tails=True` on `ftrl` and on
  a logistic or Poisson `sgd`; such a spec is now refused, naming the
  switch**: leave it out, since every row it wrote rejected. `glm`,
  `expectile` and the `kalman` families are new in this release.
- **`emit_tails` reads null where the doubles cannot hold its moments, and
  a residual whose fourth power overflows no longer breaks the saved state**
  (review 2026-11-23, DIAG-4). After a gap of about 538 half-lives `Σω²`
  underflowed to 0 while `W` did not, and `jarque_bera` read infinite;
  residuals near `1e-90` underflowed `m_2²` and `m_4`, and `kurtosis` read
  NaN; and a residual past about `1.2e77`, inside the input bound, made
  `m_4` infinite, after which the saved state no longer loaded. Each of
  the three reads null there, and such a residual only ages the sums. No
  output in the doubles' normal range moves. Moves: `*.jarque_bera_*`,
  `*.skew_*`, `*.kurtosis_*`, at such residuals.
- **`rp.eval.window_metrics` windows an `Int64` or `Duration` clock without
  wrapping** (review 2026-11-23, PY-1). An `Int64` clock near its least
  value, windowed by 10, had its window start wrap to near its greatest;
  a `Duration("ms")` or `Duration("us")` clock past 292 years was read
  through its nanoseconds, which wrapped, and a clock of `1e13` ms windowed
  by a second started at -267.7 years. The window's edge is now the clock
  less its floor remainder, in the clock's own units where `every` is a
  whole number of them, and a window that would start before the least
  value the clock's type holds is refused by name. Helpers move:
  `rp.eval.window_metrics`' window starts on such clocks.
- **`micro`'s and the conformal band's mean weight no longer cancel**
  (review 2026-11-23, CLUST-3; the user, 2026-11-23: "Exception 30, full
  fix"). After a row of weight `1e16`, a gap of 60 half-lives and a row of
  weight 1, the Welford step `1e16 + (1 − 1e16) / 1` read 0, and a `micro`
  summary scaled by it admitted a point `1.4e6` away at `eps = 1`; at a
  share of `2^-30` it read `8e-8` off, and the band's read 0 after total
  forgetting. Each is now taken at the old mean's and the row's shares,
  `(R/R')·w̄ + (1/R')·w`, so neither term cancels, and a `micro` mean at 0
  or below reads a row of weight 1. A constant weight is its own mean to
  the bit; uneven weights move the mean weight in its last bits, and a
  saved state goes on by the new step (rule 5's thirtieth exception).
  Moves: `micro.*`, `*.lo_*`, `*.hi_*`, `*.coverage_*`.
- **`calibration_wald` under a horizon is read about the predictions' own
  mean** (review 2026-11-23, DIAG-2). Its Newey-West covariance was moved
  from the frame its sums are kept in to the predictions' own units before
  it was solved, which multiplied its condition by the square of the
  predictions' level over their spread: a target at `1e6` read the test
  `3.9e-5` off statsmodels', and one at `1e8` read 0.722 where the test is
  0.593 (or null, where the covariance did not factorize). A test of every
  coefficient, as the calibration's is, now reads the distance in that
  frame, where it is statsmodels' HAC kernel to `1e-6` at both levels.
  Elsewhere it moves the test by rounding. Moves: `*.calibration_wald_*`.
- **`emit_specification` keeps its saved state loadable after a row whose
  powers overflow** (review 2026-11-23, DIAG-3, in part). Inside the input
  bound, a prediction past about `1e51` from the first one made RESET's
  sums of `q⁶` infinite, and a residual past about `1e77` Breusch-Pagan's
  sums of `e⁴`, after which the saved state no longer loaded. Such a row
  now only ages the sums. RESET read about a first prediction far from
  where the predictions settle (`1e4` to `1e6` away) still reads null:
  its powers' moments lose the curvature in rounding there, which a
  change of origin, not of the solve, would fix. Moves: `*.breusch_pagan_*`,
  `*.ramsey_reset_*`, after such a row.
- **`page_hinkley` and `cusum` read a residual whose ratio to its scale
  overflows as a drift, and keep reading past an overflow** (review
  2026-11-23, DRIFT-6). A finite residual over a scale near `1e-250` read
  infinite and was dropped as no row; on a step of 0 such a ratio made
  CUSUM's sums `0 · ∞ = NaN`, which `max(0, ·)` read as 0, wiping both; and
  a Page-Hinkley excess that overflowed below left its statistic NaN for
  good. The ratio is now the largest double, which flags; a step of 0 adds
  nothing to CUSUM; and Page-Hinkley starts its sums again at such a low,
  where its statistic is 0. No finite path moves. Moves: `*.drift_*`, at
  such a residual.
- **`drift_kind="ddm"` refuses a `drift_threshold` of 1 or under**
  (review 2026-11-23, DRIFT-7). DDM flags where `p + s` passes `p_min +
  drift_threshold · s_min`, and the row that sets the minimum has `p + s =
  p_min + s_min`, so at 1 or under a stream whose error rate never moved
  flagged on the first row past each warm start: 10 flags in 310 rows at
  0.5. `drift_kind` is new in this release, so no released spec is
  refused.
- **A standardizing `kalman` holds its history up after a gap no further
  than the weight it had** (review 2026-11-23, REG-15). More than a
  half-life after a target was last learned, the feature moments read
  their history at no less than the row's own weight, and so a history
  lighter than the row was lifted past what it held: a row of weight
  `1e-6`, then a row of weight 1 a little past a half-life later, read the
  light row at half the share. The history is now read at `max(lam·W,
  min(W, w))`, `W` its weight before the gap, as `sgd`'s scaler reads it,
  and the same however rows of weight 0 split the gap. Moves:
  `kalman.pred_*`, `kalman.coef`.
- **A `conformal` level within `2^-53` of 1 starts its band** (review
  2026-11-23, DIAG-6). `1 − α/2` rounds to 1 there, and `Φ⁻¹(1)` made the
  band's starting multiplier and its gain NaN for good. The upper quantile
  is read from the lower tail where that rounding happens, and every other
  level keeps its bits. A weight that is not a finite number above 0 only
  ages the band, as a weight of 0 does, for a caller of the Rust type.
  Moves: `*.lo_*`, `*.hi_*`, `*.coverage_*`, at such a level.
- **`emit_metrics` and `emit_influence` keep a saved state loadable after a
  prediction far past its target** (review 2026-11-23, DIAG-12). No bound
  holds a prediction, and one near `1e160` squared past the largest double
  in the metrics' moments and the influence's spread, after which `r2` read
  null and the saved state no longer loaded. Such a row is aged and not
  scored. And an error inflation past `1.34e154`, whose square overflowed,
  read the influence infinite; it is read as `e·sqrt(1 − 1/infl²)` there.
  Moves: `*.r2_*`, `*.ic_*`, `*.influence_*`, after such a row.
- **An audit's `unit_root_t` reads a lagged spread near the smallest or
  the largest doubles** (review 2026-11-23, AUDIT-3, in part). On `[0,
  1e-155, 0, 1]` the Dickey-Fuller standard error's denominator underflowed
  and the ratio overflowed, `se` read infinite and the statistic `-0.0`
  where it is `-0.577`. Where either leaves the normal doubles the ratio is
  taken in its square roots; elsewhere it keeps its bits (`ModelBank.audit()`'s
  `unit_root_t` moves at such a spread; no output field does). The moments'
  scale for values near `1e-81`, which still corrupts `kurtosis` there, is
  not changed in this release.
- **`drift_kind="adwin"` takes a `range`** (review 2026-11-23, DRIFT-1;
  the user, 2026-11-23: "Allow both by parameter"). ADWIN's bound has the
  values' range `R` in its second term, which river, and so this detector,
  writes as 1, so its flags depend on the residuals' unit: a threefold rise
  in their spread was found in 15 rows at a spread of 1, in 655 at 0.01
  and not in 8,000 at 0.001. `drift_options={"range": ...}` takes a number,
  the residuals' range in the target's units (1, river's, by default, its
  flags river's to the bit), or `"window"`, the range the window holds
  now, under which the flags are the same in any unit, to the bit at a
  power of two. Each bucket then keeps its least and greatest value, two
  numbers more. No default moves.
- **`emit_feature_health` reads an `expectile` window as its memory, and
  `garch` is not told to set a finite `half_life`** (review 2026-11-23,
  SPEC-8). Beside `expectile(window_size=...)`, or `window_rows=...` with
  no clock column, feature health was refused as "half_life is inf, with
  no window_size", and the diagnostics read the infinite half-life, not the
  window's; `window_rows` on a clock now says its rows are no span of the
  clock. And `min_settled_frac` on `garch`, which refuses a finite
  `half_life`, advised setting one; it now says `garch` does not decay.
- **`kswin`'s critical count is found in about `r ln r` operations**
  (review 2026-11-23, DRIFT-8). The search for the least `h` whose exact
  tail is at most `alpha` built the binomial ratios again for each `h`,
  `r^{3/2}` operations and a vector of `r + 1` numbers a step, about 219 MB
  allocated in all at `stat_size = 50,000`. They are built once; the
  numbers and their order are the same, so `h*` is the same to the bit.
- **`rp.eval`'s tests and windows refuse arguments of the wrong type by
  name** (review 2026-11-23, PY-6). `diebold_mariano` and `clark_west`
  scored with a `min_samples` of -5, `True` or `None`, and raised Polars'
  or Python's own error on `"30"` or 2.5; a `half_life` of `True` read as
  one row; `window_metrics(every=True)` read one clock unit and
  `every=None` raised Python's own comparison error; and
  `seqtest(targets="ret")` read the columns `r`, `e` and `t`. Each is now a
  `WrongTypeError` or `ValueError` naming the argument.
- **`rp.eval.seqtest` checks `min_weight`, and the scores refuse `binary`
  given as a string** (review 2026-11-23, PY-15). `min_weight=nan` nulled
  every output and -5 or `True` were taken; `binary="false"`, a non-empty
  string, read as true and scored a regression as a classifier. Each is
  refused by name.
- **`emit_breaks` studentizes no row by a spread a step has forgotten, and
  keeps its saved state loadable** (review 2026-11-23, DIAG-8). A row after
  a step whose decay is 0 (a gap past about 1,075 half-lives) was
  studentized by the rows the step had forgotten; it now joins the sums as
  a fresh stream's first row does. A studentized residual whose fourth
  power overflows (a residual near `1e100` against a spread near `1e-80`),
  and a row whose twin-fit products overflow (a weight and a feature near
  the input bound), only age the sums, where they left them infinite.
  Moves: `*.studentized_*`, `*.cusum_*`, `*.break_wald_*`, after such a row.
- **A loaded state's conformal bands are held to a shape their rows run
  on** (review 2026-11-23, DIAG-10). A damaged file whose band held a
  negative multiplier, a coverage past 1 or a weight that is not a number
  loaded and ran; it is refused as damaged, as the other diagnostics' are.
- **Two audits merge only under the same clock settings** (review
  2026-11-23, AUDIT-2). A merge of an audit with a clock column and one
  without, or under two `gap_cap`s, was taken, and the merged clock's gaps
  read as neither stream's; it is refused as other settings that differ
  are.
- **Under a horizon, `cusum`, `break_wald` and a quantile fit's
  `calibration_wald` read a statistic where their long-run variance read
  none** (review 2026-11-23, DIAG-1; the user, 2026-11-23). The variance
  pairs the null's lag 0 with the residuals' Bartlett-weighted lag
  products, which shocks alternating in sign can cancel to 0 or below, and
  there each read null. Where that happens it now takes the terms' own lag
  0, Newey and West's estimate, statsmodels' `S_hac_simple` at the same
  lags; everywhere else every number is as it was. Size and power on
  simulated streams are the old form's. A saved state starts the new sum
  at the null's value and goes on (rule 5's thirty-first exception).
  Moves: `*.cusum_*`, `*.break_wald_*`, `*.calibration_wald_*`.
- **A window looking ahead whose far edge is the input's last row is whole
  at the end of the input** (PLAN 565). Under `closed="right"` or `"both"`,
  `rp.ops.ewm_sum`, `rp.ops.ewm_mean`, `rp.ops.ewm_rate` and `rp.ops.ewm_quantile` with
  `reverse=True` gave null for a row whose window's far edge fell on its
  group's last row, where the same window before a gap or a reset was
  whole. Nothing later can join it, so it now gives its value. A window
  reaching past the last row stays null. A formula target of a spec learns
  those rows' targets, which it did not. Only those windows' values move.
  Helpers move: `rp.ops.ewm_sum`, `rp.ops.ewm_mean`, `rp.ops.ewm_rate`,
  `rp.ops.ewm_quantile` with `reverse=True`. Moves: `*.pred_*`, `*.resid_*`,
  `*.coef`, `*.weight_sum`, for a spec whose formula target looks ahead, from
  its group's last rows on.

- **`pca` under `"oja"` writes a component only where its rate has found
  it** (Fable's W13 review, C1). The eigengap test is of two eigenvalue
  estimates; `oja`'s variances are running means along directions that
  still move, and its rate `c/t`, `c = learning_rate / tr` per unit of
  variance, turns a direction toward an eigenvector faster than its
  sampling error shrinks only where `c · gap > 1/2`. Below that the test read
  the directions' convergence error as a gap: at 20 features with
  variances 4, 4 and then 1, one component and the default gain (0.46),
  the component the tie leaves unidentified was written on every row of
  the second half of 20,000 on 3 of 8 seeds (58% on one, reproduced in
  Rust). `oja` now also needs `learning_rate · gap / tr > 1/2` against each
  neighbor and is withheld otherwise, as a component its rows have not
  told apart; a tie is now
  tested under all three methods, and an isotropic stream too. `svd` and
  `ccipca` do not move. Moves: `pca.pc*`, `pca.withheld_reason`.

- **`dcc`'s start judges `Q̄` by its conditioning and waits on its evidence
  with no count of tries** (Fable's W13 review, A1 to A3). `Q̄` was passed
  or refused by a Cholesky pivot `> 0`, the rounding of an exact 0 when
  short of rank; it now refuses a condition number past `1 / (k ε)`. A try
  that does not start keeps its buffer, up to what `max_state_bytes`
  holds, then its latest rows; it was dropped after two doublings. A fit
  short of its optimum is never stepped from, and waits as
  `below_warm_rows`.
  Moves: `dcc.corr_*`, `dcc.loglik`, `dcc.coef`, `dcc.withheld_reason`.

- **`garch`'s start waits on its evidence with no count of tries, and
  steps only from a fit at its optimum** (Fable's W13 review, A2, which
  found `dcc`'s start's count of tries and named `garch`'s as the same).
  A start that did not start waited for twice its rows and fitted again,
  at most twice, then let every row go and buffered afresh, or, for a fit
  short of its optimum, stepped from it; so a FIGARCH whose cap could not
  hold twice its start stepped at once from whatever its first fit gave.
  Now a try that does not start keeps its rows, and the next comes once as
  many new rows have come as it held: twice its rows while
  `max_state_bytes` holds them (each target's share of it), then the
  latest rows the share holds, the oldest leaving as each new one comes.
  No count of tries ends the wait, nothing is cleared, and a fit short of
  its optimum is never stepped from: the wait after it is
  `below_warm_rows`, after one its rows did not identify
  `not_identified`, the last try's reason alone. A fit is at its optimum
  when the gain its Newton step predicts inside the process's set is at
  most `10⁻⁶` nats, the step projected onto the set (a t's shape held to
  its range beside it) in the curvature's metric: an optimum on a face of
  the set, a GJR whose `α` is 0 or a t whose `ν` reaches its ceiling, is
  one, where before a fit on any bound was not, so without the count it
  would never have started. On the tests' series every form starts at its
  first or second try. Where a start fires earlier, later or not at all
  moves every output of the rows around it. Moves: `garch.*`.

- **`realized`'s `bns` is a standard normal without jumps under a decay
  and under weights** (Fable's W13 review, B1 and B2). It read one count
  `n`, Kish's `(Σw)²/Σw²`, both in front (`√n`) and inside the tripower
  quarticity (`TQ = n μ⁻³ Σ`). The two stand for different things once the
  weights are unequal: `1 - BV/RV` has the variance `ϑ Σw²/(Σw)² = ϑ/n`, so
  `√n` is Kish's, but `TQ/BV²` is 1 at a constant volatility only with
  `TQ`'s factor the weight `W = Σw`. With Kish's count there `max(1,
  TQ/BV²)` read `W/V`, about `1 + λ` under any decay, and `bns` was
  N(0, 1/(1 + λ)): a simulated null under a half-life of 100 rows gave an
  sd of 0.70 and a size of 0.0009 at a nominal 0.01; at a constant weight
  of 0.25 the sd was 0.5. `TQ` is now `W μ⁻³ Σ`, and under a window `n` is
  Kish's count of its weights too (it was the count of returns whatever
  their weights): the simulated null gives an sd within 0.035 of 1 and a
  size between 0.008 and 0.016 over 20,000 streams under the decay, a
  weight of 0.25 and a window of weights from 0.1 to 1.9, and `bns` no
  longer moves with the weights' scale. Without a decay at unit weights `W`
  and `n` are both the count of returns, so the papers' forms, and the
  R `highfrequency` and `yuima` oracles, are unmoved. Moves: `realized.tq_*`,
  `realized.bns_*`, `realized.lm_jump_*`.

- **`ModelBank.write_json` of a `bocpd` with its hazard on the clock**
  (PLAN 547). Under a clock hazard the empty run's log joint is `-inf`
  after every row, which JSON has no number for: the export wrote it as
  null, failed its own read-back and raised, for a duration `hazard` too.
  It is now written `"-inf"`, as every other non-finite value in a state's
  JSON is. The state file's bytes are unchanged.
- **`predict` scores a row after a break as `fit_predict` reads it**
  (PLAN 491). A row after a gap past `gap_cap`, or in a new session, breaks
  the rows behind it: a learning stream clears what is lagged by rows
  before it reads the row. `predict` scored such a row with the lags it
  had, so `ar` predicted from lags `fit_predict` had dropped, and
  `spectral`'s power read across the break. Such a row is now scored with
  a copy whose lags are cleared, as a row in a new session is scored with
  a blended copy.

- **A window's refusal names the row and the bytes** (PLAN 491). A chunk
  that would take a hard window past a refusing `window_budget` is refused
  before any row is learned, as it was; the message now says which of the
  chunk's rows would take it there, counted from 0, and the MiB the window
  would then hold, and that the bank learned none of the chunk.

- **`output_index` tells `spectral`'s periods apart** (PLAN 491). Each
  `power_p<k>_<t>` field's `component` is its period's place in
  `periods`; the fields of one target matched apart from their names.

- **`garch` gives the same numbers on every platform** (W10's CI on
  f1aa0fe0, run 44991677911: the `garch_egarch` and `garch_skewt` goldens
  failed on Linux x86-64 and Windows, `garch_gjr_t` on Windows, and the
  committed `garch_skewt` and `garch_egarch` state fixtures on both, a
  skewed t's fitted `ω` 29.6 on Linux and 20.5 on Windows against macOS's
  28.3). The start's optimizer compares likelihoods and step sizes, and
  where the likelihood is flat along a ridge (a short start with no GARCH
  effect, or a t's shape the rows barely tell) those comparisons sit at the
  rounding, so the last bits of the platform's `ln` and `exp` chose the
  path the fit took, and its stop. That is not confined to short starts:
  with the `libm` crate's functions in place of Apple's, 3 to 6 of 50
  series of 10,000 rows with t innovations, started on 2,000 rows, fitted
  another start. No ordering of the comparisons fixes a climb whose end
  the rounding decides, and the step after the start then carries a
  difference through a nearly singular information matrix (5e-12 within
  20 rows with only the fit made the same). `garch` now reads `ln`, `exp`
  and `ln_1p` from the `libm` crate, compiled from source and the same
  bits everywhere, in its fit and its step alike, and calls no platform
  math library, so every output and state is the same bits on every
  platform; its goldens and state fixtures are now held to the bit on all
  three. Against `arch` over 50 seeds a form at 10,000 rows the agreement
  holds: the same 50 of 50 within 2 SE, the same worst excess, gap and
  90th-percentile D in every form; the means of D move with the series
  that took another path (`garch` t 0.0968 to 0.0977, skewed t 0.1069 to
  0.1059, `gjr` t 0.1121 to 0.1137) and the normal forms' by under 2e-6
  relative. On macOS the golden signatures move by up to 1.8e-7 of `1 +
  |value|` (`egarch`), 3.0e-8 (skewed t) and 2.8e-14 (`gjr` t), and not at
  all for `garch`, the targeted form and `figarch`; the two fixtures' fits
  move as far as the platforms' did. A row's step costs the same for
  `garch` and `gjr` under the normal or the t and for `figarch`, which call
  neither function on a row or too few to show; the skewed t's is 4% to
  13% slower and `egarch`'s 14%, on arm64, where the crate's `ln` is 1.4
  times Apple's and its `exp` 1.8 times. Moves: `garch.*`.

- **`garch` reports only a process its start's rows identify, and its
  start is judged by where it is, not by how it stopped** (PLAN 548, from
  the study of PLAN 549). Three changes to the start. (1) A start's fit is
  at its optimum when its Newton decrement `½ gᵀ M⁻¹ g` is at most 1e-6
  nats (the weights at Kish's count). Before, a fit was sound only if the
  iteration stopped by its step-size test; at an optimum it could as well
  stop for want of an ascent, its decrement at most 1.6e-12 nats, and that
  coin, tossed by `ln`'s last bits, doubled the start in 25 of 25 path
  switches between two math libraries on realistic series. Where such a
  stop was not an optimum its decrement was 0.07 nats or more, so the cut
  sits six orders above the one and five below the other. (2) The Newton
  runs to its rounding: a step whose gain is under the likelihood's own
  rounding (`1e-10 (1 + |f|)`) stands when the slopes at its two ends say
  the likelihood did not fall, as `glm`'s refit does, and the fit stops
  once a step is at the parameters' rounding. (3) **A start waits for a
  real GARCH effect**: its fit is withheld until its likelihood-ratio
  statistic against constant variance, `2 (f − f₀) Σw/Σw²`, reaches
  chi-squared at 0.999 for the restrictions constant variance puts on the
  process, 13.8 for `garch` and the targeted form (2) and 16.3 for `gjr`,
  `egarch` and `figarch` (3); a t's shape is fitted in both. A withheld
  start waits for more rows, as an unsound one does (with no count of
  tries, as a later entry says); its rows report nothing, named `not_identified`, a new
  `withheld_reason`, and the start's own rows are
  now named `below_warm_rows`, where they were named nothing. On returns
  with no conditional variance it withheld every first start of 500, 1,000
  and 2,000 rows (900 series) and 899 of 900 series for all 10,000 of
  their rows; on realistic series (persistence 0.97 to 0.985, and 0.90) no
  start of 2,000 rows, 15 of 650 of 1,000 rows and 122 of 650 of 500 rows,
  each of which started on twice or four times the rows. Against `arch`
  on each start's own rows (50 seeds of 13 truths): no start of 1,000 or
  2,000 rows short of `arch`'s fit by more than 9.1e-13 nats (1.8e-12
  before), and of 500 rows 2 short by more than 0.01 (4 before), local
  maxima the grid's best point chose; starting from the three best grid
  points as well fixed one of the two at 2.5 times the start's cost, and
  was not taken. At 10,000 rows against `arch`'s batch fit, every form
  holds 50 of 50 within 2 SE and the same 90th-percentile D and excess;
  one skewed-t series took another start (D 0.002 to 0.061), and every
  other number moved by under 1e-4. The degenerate goldens and state
  fixtures, whose start's rows are a linear target, now withhold; goldens
  and fixtures of every form on its `arch` truth are added beside them. A
  start's fit costs 1.13 to 1.20 times what it did under the normal, and
  1.9 to 2.6 times with a t, which fits the constant-variance null's shape
  too (2,000 rows: 2.2 ms for `garch`, 70 ms with a t, 144 with a skewed
  t, once a start, on arm64); a row after the start costs what it did. The
  new reason is a word of the one `withheld_reason` `Categorical`, every
  value of the other models as it was. Moves: `garch.*`,
  `*.withheld_reason`.

- **`glm`'s refit gives the same fit on every platform** (W9's CI on
  1819e678: the committed `glm_refit_done` state fixture failed on Windows
  and the golden pipeline's `glm.pred_y0_sq` on Linux x86-64, 2.1e-8 from
  macOS's). The refit's Fisher scoring converges only linearly where the
  link is not the family's canonical one (0.6 a pass for the Gamma's log
  link in the fixture), and its last passes compared objectives below
  their own rounding: which step halving stood, and which pass first met
  the stop at a step of 1e-11, were decided by the last bit of `exp` and
  `ln`, which differ between macOS, glibc and Windows. A change the
  objective cannot show is now read from the slopes at the step's two ends
  (the trapezoid rule, exact for a quadratic), and the refit runs on until
  its step stops shrinking at its rounding, so a last-bit difference moves
  the fit by rounding only. Measured on macOS arm64 with the `libm` crate's
  `exp`, `ln` and `pow` in the family's place, as another platform's: the
  refit moved by up to 1.05e-9 before and 1.1e-16 after (one ulp in every
  target: 7.7e-9 and 2.2e-16); the state fixtures then pass the
  cross-platform comparison, the Rust golden differs in one value by 1 ulp
  and the golden pipeline's `glm` fields not at all (3.0e-9 before). The fit itself
  moves on every platform by up to 4e-9 (a Tweedie fit of order 1; 9e-11
  for the Gamma, 5e-12 for the Poisson); the golden pipeline's `glm`
  predictions by 2.4e-11 relative. A refit under a non-canonical link takes
  about 1.7 times the passes (at most 75 of its 100 for the Gamma's log
  link at 20 features over 50 seeds, 41 before); the Poisson's are
  unchanged. Moves: `glm.pred_*`, `glm.resid_*`, `glm.coef`.

- **Under `label_clock`, a row of weight 0 steps the clock as under
  `embargo`** (review P1; the step itself was taken away again by the
  entry above, under which such a row counts in no clock under either).
  `embargo = d` and a label time of `clock + d` now give the same numbers
  with zero weights, as they are documented to. Likewise a stream whose
  first row is skipped (a null feature) starts the clock of the labels
  learned at that row's label time,
  as it starts `embargo`'s at its clock, so the first label learned steps
  from it as under `embargo` (`rls`'s prior decayed over no step).
  Measured by `scripts/compare_outputs.py`
  against the build before (arm64, polars 2.0.0; 12 models, 1 to 200
  groups, chunks of 7 to a whole stream, gaps, nulls, a save and load):
  outputs move only for weighted specs under `label_clock` whose stream has
  rows of weight 0, by up to the whole value (nulls appear and vanish where
  `min_weight` reads the new weight), and for unweighted ones whose group's
  first row is skipped (`rls`, `sgd`, `pa`); every spec under `embargo` or
  no delay moves 0 ulps. A state saved by an earlier build loads and
  continues by the new rule from the rows it holds, not to the bit of a
  fresh run. Moves: `ewridge.pred_*`, `ewridge.resid_*`, `ewridge.coef`,
  `ewridge.support_coef`, `ewridge.sigma_*`, `ewridge.lo_*`,
  `ewridge.hi_*`, `ewridge.coverage_*`, `ewridge.hit_rate_*`,
  `ewridge.ic_*`, `ewridge.r2_*`, `ewridge.drift_*`, `ewridge.weight_sum`,
  `ewridge.withheld_reason`, `rls.pred_*`, `rls.resid_*`, `rls.coef`,
  `rls.weight_sum`, `rls.withheld_reason`, `lasso.pred_*`,
  `lasso.resid_*`, `lasso.coef`, `lasso.weight_sum`,
  `lasso.withheld_reason`, `huber.pred_*`, `huber.resid_*`, `huber.coef`,
  `huber.support_coef`, `huber.weight_sum`, `huber.withheld_reason`,
  `quantile.pred_*`, `quantile.resid_*`, `quantile.coef`,
  `quantile.support_coef`, `quantile.weight_sum`,
  `quantile.withheld_reason`, `sgd.pred_*`, `sgd.resid_*`, `sgd.coef`,
  `sgd.weight_sum`, `sgd.withheld_reason`, `pa.pred_*`, `pa.resid_*`,
  `pa.coef`, `pa.weight_sum`, `pa.withheld_reason`, `ftrl.pred_*`,
  `ftrl.resid_*`, `ftrl.coef`, `ftrl.weight_sum`, `ftrl.withheld_reason`,
  `ew_cov.mean_*`, `ew_cov.std_*`, `ew_cov.corr_*`, `ew_cov.weight_sum`,
  `ew_cov.withheld_reason`, `kmeans.dist`, `kmeans.dist_second`,
  `kmeans.coef`, `kmeans.weight_sum`, `kmeans.withheld_reason`,
  `ew_class.p_*`, `ew_class.class`, `ew_class.coef`,
  `ew_class.weight_sum`, `ew_class.withheld_reason`.
- **`audit` learns nothing from a row of weight 0** (hard rule 9; the
  user's decision of 2026-11-21). Such a row's values reach
  no count, moment, distinct-value counter, run, lag or pair, so every
  column and pair reads as the stream with that row left out; until now its
  values were counted like any other's. A bank's `audit` takes no `weight`
  column, so every row it reads weighs 1 and no output or `ModelBank.audit()`
  table moves (`scripts/compare_outputs.py` against 2875e1f9: 0 ulps on
  every field of four cases, two of them an `audit` with pairs beside a
  weighted `ewridge` on streams with zero-weight rows, and the three audit
  tables identical); the change is to the model's own counts, for a caller
  that steps it with weights. An audit state saved by an earlier build
  keeps what it counted, goes on to the bit, and counts no zero-weight row
  from its load.
- **A query under `group_close` with nowhere to put the closed groups
  keeps none of them** (review P8). `lf.rheon.fit_predict(specs)` with a
  spec that closes groups, and neither `closed_groups=` nor `save_state=`,
  kept every closed group's row, its Gram among it, in a bank nobody could
  read, to the end of the query: about 4 KB a group at 20 features, 2.2 GB
  at 400,000 groups. Each chunk's closed rows are now dropped after it.
- **Three more kinds of damaged state file are refused at load, and a
  fourth at the chunk that reads it** (review P7), where each loaded and
  panicked at the first chunk: a residual window's later snapshot of the
  wrong width (every snapshot is now checked, not the boundary alone); a
  Huber state whose saved model emits a scale its spec does not; a
  quantile window's row whose bucket its sketch does not hold; and a
  formula target's held rows damaged where Polars' IPC reader unwraps a
  field, now refused as damaged. Polars' reader trusts the lengths the
  held rows state, so some damage there still asked for an allocation that
  aborts the process; the checksum below refuses such a file first.
- **A bank's and a window run's state file end with a checksum, checked
  before anything is read** (review P7). The file's last entry, `checksum`,
  is the 64-bit xxh3 hash of every byte before it (the hash Polars already
  links; nothing new is linked), so a changed byte or a file cut short is
  refused as damaged. Without it, about one damage in fifty that still
  decoded loaded in silence and changed the output (28 of 1,500 random
  single-byte damages of a `with_windows` state), a few loaded into a state
  that failed at its next chunk, and a held row's Arrow IPC whose length
  byte read 0x7f made Polars ask for 3.6e16 bytes, which aborts the process
  before any error can be raised. Every byte of a saved bank file and
  window state, set to five other values, is now refused, and none panics
  or aborts. The bank's schema is 71 and the window state's version 11; a
  file of schema 70 or earlier (version 10 or earlier) has no checksum and
  loads as it did, to the bit, and saves the new form. The JSON export
  carries none. Cost, on arm64 (M4 Pro, a bank of 1,000 groups holding an
  `ewridge` and an `ew_cov` each, 4.2 MB, the median of 12 runs of 41 in
  an ABBA against 2875e1f9 at a load of 4 to 7): `save_bytes` 5.6 to 6.6
  ms (+1.0 ms, one pass of the hash over the encoded bytes), a save to a
  file 16.6 to 17.3 ms (+4%, hashed as it is written), `load_bytes` 16.4
  to 16.6 ms (+1.4%); a window run of 1,000 groups (1.7 MB) saves in 1.49
  to 1.55 ms (+4%) and loads in 4.31 to 4.34 ms (+0.7%). The base build's
  own runs spread by 5.5 to 6.5 ms in `save_bytes`, so only that figure is
  outside it. Not measured on x86-64.
- **Two text group keys whose hashes collide are two groups** (review
  P6). A chunk's rows were bucketed by a 64-bit FNV-1a hash of the key
  alone, so two keys with one hash, which can be made at will, were one
  group inside a chunk and two across chunks: one group's rows were learned
  into the other's model, and the answer depended on the chunking. A hash
  match is now confirmed by the keys' text, by their Arrow string views
  first, which for a key of up to 12 bytes are the text itself. The saved
  state is unchanged. Measured on arm64, `ew_cov` at k=4 over 400,000 rows
  of 50 text groups, one thread: about 1% slower for 6-byte keys and 2%
  for 23-byte ones; nothing measurable at 5,000 groups. Session values are
  still told apart by their hash.
- **A NUL character in a spec's name, a target's name or a `with_windows`
  output's name is refused** (review P11) when the spec or the call is
  checked, and so is a column so named in a frame handed to a bank or a
  `with_windows`, `refresh_time` or plan surface, before it crosses. Each
  panicked in the Arrow export, whose column names are C strings, the
  names after the bank had learned the chunk.
- **A feature named `intercept` beside `fit_intercept=True` is refused**
  (review P14). The fit's own constant term is named `intercept` in
  `coef`, the Gram and the bank's tables, so two coefficients shared one
  name, and `unnest` refused the output with advice that could not work.
  Rename the column, or set `fit_intercept=False`.
- **A chunk of no rows built without dtypes no longer pins a clock's
  type** (review P10). `pl.DataFrame({"t": [], ...})`, what a poll that
  found nothing builds, has `Null` columns, and fed first it pinned the
  clock to `Float64`, in the bank and in its saved state, so the first rows
  of an integer clock were refused; fed mid-stream, it was refused itself.
  A chunk that holds no value of the clock now says nothing of its type.
- **A clock field shown in a coarser unit floors an instant before 1970**
  (review P15). The clock fields keep the first chunk's unit, and a later
  chunk's finer instant before 1970 was truncated toward 1970, to a time
  after the row's own (`23:59:59.999` became `00:00:00.000`). It is
  floored, as Polars' cast to the coarser unit floors it. The fit reads
  nanoseconds and does not move. Moves: `*.learned_clock`, `*.scored_clock`,
  on such rows.
- **A command-line run under `group_close` keeps nothing of a closed
  group** (review P5). Its closing lines kept an entry for every group it
  ever saw, about 190 bytes each, so a `--no-output --closed-groups` run
  over a stream of many groups grew with the groups it closed: 886 MB at
  four million against 166 MB at a quarter million. A closed group's entry
  now goes, and the closing lines count the groups still open. A run with
  neither `closed_groups` nor `save_state` drops each closed group's row
  after its chunk, where the bank kept it to the end for nobody.
- **A `--skip-learned` error names the input's row** (review P12), where it
  named the row's place among the rows kept: a step back at input row 800,
  after 600 learned rows were skipped, was reported at row 200.
- **The command line refuses two paths that name one file** (review P4):
  of `input`, `output`, `load_state`, `save_state` and `closed_groups`,
  any two naming one file, however spelled, are refused before the run,
  where the run wrote one over the other (the state over the output or the
  input, the output over the state the next run resumes from). `load_state`
  and `save_state` may still be one file.
- **An unwritable `save_state` directory is refused before the run**
  (review P9), by the run and by `--dry-run`, which make and remove a
  temporary beside the file; it was found by the save, after the output had
  been published. The dry run checks the output's and `closed_groups`'
  directories the same way.
- **The command line's text and IPC outputs take every column Python's
  do** (review P2, P3). An IPC output of a Categorical column failed at the
  first chunk holding a category an earlier chunk did not, so the run
  depended on `chunk_size`: Arrow's IPC file holds one dictionary a column
  for all its batches. The IPC output now carries a Categorical column as
  String, at any chunk size. A CSV output refused every `Date`, `Time` and
  `Datetime` column, and a zoned `Datetime` failed as a group column and
  panicked the NDJSON writer: the command line carries no time zone
  database. Each is written as Polars writes it, a zoned instant in UTC
  with the offset that says so (`+0000` in a CSV, `+00:00` in NDJSON), and
  a zoned group column's key is its instant in UTC, as the bank's is.
- **`--dry-run` lays out the output** (review P13), so an input column
  named as a flattened field, such as `m.pred_y` beside spec `m`, is
  refused by the dry run of a flat or CSV output, as the run refuses it.
- `lasso`: under a `window_size`, `solve_failures` counts a coordinate
  descent that runs out of `max_iter` sweeps once rows have aged out of the
  window, where it excused one by the window's effective rows alone. A window
  that has started to drop rows holds its span's rows however long the
  stream, so one holding fewer than the warm-up bound (about 2.3 rows a
  feature at the defaults; 50 features in a window of 80 rows) is never out
  of its warm-up, and its cap hits are the settings', not the rows'. While the
  window still holds every row, the rule is the unwindowed one. The rebuild
  after a clock gap longer than the window is counted the same way. Only this
  count moves: predictions, coefficients and every emitted column are as
  before, and a state saved by an earlier build continues to the bit except
  for it: a `ModelBank.summary()` column, which no output field carries.
- **`sgd` and `pa` with `standardize` come back from a long clock gap.**
  The row is standardized against moments that include it, and after a gap
  of about 53 half-lives or more the history's share of those moments, `a`,
  is below `2⁻⁵³`. The row's deviation from their mean was formed as
  `x − (m + b·d)`, whose rounding, `2⁻⁵³·|d|`, is then larger than the
  deviation itself, `a·d`; divided by a scale of `sqrt(a)`, it made a step
  that left the slopes up to 1e151 for good. On a two-feature stream with
  one gap of 100 to 1,000 half-lives, 3 seeds in 20 ended 4e9 to 8e150 off
  under `sgd` and 3e11 to 6e15 off under `pa`; now none does. Where `a` is
  below `2⁻¹⁰` the deviation is `a·d`, held to a 2,048-bit longhand of the
  standardization to 1e-12; above it the arithmetic is as it was, so only
  rows after a gap of about 14 half-lives or more move (by up to 1.1e-12
  after one of 15, measured). Moves: `sgd.*`, `pa.*`.
- **`sgd` and `pa` with `standardize` read each row in the stream's own
  unit of weight, and keep one row's weight of history into it.** The
  scaler's unit is one row's weight of the stream, `ŵ = Σw²/Σw` over the
  rows it learned while it warmed up (Kish's weight per row; exactly 1
  when every weight is 1). While it warms up a row is read at `ŵ` and the
  history keeps at least `ŵ·n/(n + 1)`, `n` Kish's count; once the
  coefficients are held in the caller's units a row is read at its own
  weight, at most `ŵ`, and the history decays by `max(lam, min(1, ŵ/W))`,
  `W` its weight before the row. Two things were wrong. Every row was read
  at weight 1 against moments in the weights' units, so a row was a share
  of them that grew as the weights shrank: at weights of 1/8, AdaGrad on 8
  features had an error of 1,140 noise variances where weights of 1 give
  0.18, and `pa` 1,720; on weights falling 100-fold over the stream
  AdaGrad's was 4,176; with one row in 100 at 100 times the rest and a
  half-life of 5 rows, 444. And after a long gap the history's share `a`
  of the moments a row is read against was tiny: each step is divided by
  the row's scale, `sqrt(a)` times the feature's spread, so AdaGrad moved
  a slope by `lr / sqrt(a)` spreads (2e8 rates after 60 half-lives, slopes
  near 1e89 after two gaps of 600 in a row), and the next rows were read
  against a scaler of one or two rows. Over rows 6 to 100 after a gap of
  30 half-lives or more, a constant rate's error at the 99th percentile
  over seeds was up to 185 times that of the same stream with no gap and
  `pa`'s 6,000 times; after a gap of 60 half-lives at the warm-up's
  twenty-first row, 1e17 to 1e19 times. Now AdaGrad moves a slope by at
  most `sqrt(2)` rates of its feature's spread across any gap, at any
  scale of the weights (at most 1.414212 measured, to 2,000 half-lives,
  at weights times 2^-7 and 128); each learner's error after a gap is within 1.1
  (constant, `pa`) and about 3 (AdaGrad) times the no-gap stream's, and
  within 1.24, 1.22 and 3.7 after one at row 20 or 21; weights all scaled
  by a power of two are read as the unscaled ones, to the bit, and AdaGrad
  fits them within 4e-5 of the target's spread (its epsilon is in the
  target's units); the four weighted cases above score 0.184, 0.097, 0.174
  and 0.69. On streams whose weights are all 1 the floor binds only where
  the history's decayed weight is under one row, at a half-life of 20 rows
  after a gap of more than about 5 half-lives, and nothing else moves. On
  weighted streams every prediction and coefficient moves from the second
  learned row: at a half-life of 20 rows and weights of 0.5 to 1.5, by a
  median of 2e-3 to 5e-3 relative, the error the same. `weight_sum`,
  `min_weight` and the state's layout are unchanged; a weighted state saved
  before continues by the new read, not to the bit. Moves: `sgd.*`, `pa.*`.
- **`kalman` with `standardize` comes back from a long clock gap.** `b`
  and `P` are held in coordinates the features' moments define. After a
  gap that decayed the moments' history to a share `a` of the moments with
  the row in, the row alone moved them by a scale of `sqrt(a)` of the
  feature's spread, past what the re-map of `b` and `P` carries: on
  streams of 2 and 8 features at a half-life of 20 rows, the error after a
  gap of 30 half-lives was 3e9 times that of the same rows with no gap
  (2e8 to 3e60 over gaps of 30 to 200), and under a drifting truth 8e6
  times that of a filter started at the gap. Now, on a row more than one
  half-life after a target was last learned, the moments read their history
  at no less than the row's own weight. With no drift the rows after a gap
  of 30 to 1,100 half-lives are those with no gap to three digits, and
  under drift within 1.1 of a fresh filter. The weight kept is the plain
  recursion's, so `weight_sum` and `min_weight` do not move, and a row
  within a half-life of the last learned one is as it was, to the bit.
  Moves: `kalman.*`.
- `kalman` with `revert_half_life`: `predict` withholds the prediction
  where the step does, across a clock gap long enough to take the
  covariance to exactly 0 (about 540 reversion half-lives, 1,075 in the
  square root). It read the covariance before the transition and gave
  `z·b` at a `b` shrunk to nothing, where the step, which reads it after,
  withheld. Moves: `kalman.pred_*`, `kalman.resid_*`.
- `holt` reads a weight below the smallest normal double, `2⁻¹⁰²²`, as 0:
  the row advances the clock and learns nothing. Its gains multiply by kept
  reciprocals, and a first row of weight `1e-310` made the line fit's `1/Q`
  infinite and the level and trend NaN for good. A spread of the line
  fit's ages, or a clock step, too small to invert (below `2⁻¹⁰²⁴`) is read
  as none, as at 0, where it made the trend NaN with normal weights. Moves:
  `holt.*`.
- `lasso` withholds a prediction whose `β·x` is beyond the largest double,
  where it reported `±inf` (from 13 features, on rows inside the input
  bound, once rows at the bound had grown the coefficients), and its
  selection scores a row only where every path point's squared error is a
  number, so such a row cannot leave a point's error NaN or infinite for
  good. Moves: `lasso.*`.
- `lf.rheon.predict(bank)` runs from several threads at once on one bank, as
  `bank.predict` does. Building the plan peeks at the bank's closed groups,
  and the peek took the bank for itself, so it was refused with "the bank is
  in use on another thread" while another thread was scoring: 9 of 20 lazy
  predicts from four threads failed on py-polars 2.0, 16 of 20 on 1.37.
  `bank.closed_groups(drop=False)` now reads beside a `predict` too; a drain
  still needs the bank alone.
- Refusals that came as Python's or pyo3's own words now name the call and
  the argument, with what to pass: `ModelBank.drop_groups(None)` (pass
  `[None]` for the null group) or a key that is not a string;
  `ModelBank(None)`; a spec dict holding a set, by its key; `fit(None)`,
  `fit_predict_batches(None)` and a dict of columns given in place of a
  frame; `ModelBank.save` to a file opened for text. `ModelBank.load_bytes`
  takes a `bytearray` or a `memoryview`, as `ModelBank.load` does, and
  names anything else. A spec named as an input column is refused without
  Polars' `duplicate: ` in front of the sentence.
- `rheon.corr` checks three more arguments by name: `mp_edge` and
  `mp_density` refuse a `sigma2` that is not a finite number above 0 (a
  negative one gave a lower edge above the upper); `absorption` refuses a
  `k` that is not a whole number, as `spectral` does (`True` ran as 1, and
  `2.0` failed in numpy's slicing); `nearest` refuses a `tol` not above 0,
  which no run can meet.
- `rheon.gram`'s numpy functions (`merge`, `subset`, `correlation`,
  `solve`, `coef_stats`, `vif`, `condition`) check that a Gram's arrays are
  sized to its columns and targets, as `lars_path`, `lasso_path` and
  `solve_subsets` already did, and refuse with the same message. A `means`
  of one entry was broadcast by `merge` into a wrong fit with nothing said,
  and ignored by `solve` and `vif`; a `comoments` too small raised numpy's
  own errors. A Gram as `ModelBank.gram()` returns it, whole or packed, is
  unchanged.
- With only the old `POLARS_ONLINE_WARN_UNSTABLE=1` set, the
  `UnstableWarning` said to set or unset `RHEON_WARN_UNSTABLE`, which was
  not set; it names the variable the value was read from. And `bocpd`'s
  `hazard_col`, missing from the input, is called the hazard column, not a
  target column.
- `rp.stream.with_windows` checks `chunk_size` as `refresh_time` and
  `lf.rheon.fit_predict` do, while the plan is built: `True` ran in one-row
  chunks, `2.5` failed only when the plan ran, and `"a"` raised Python's own
  comparison error. Each is now a `WrongTypeError` naming `chunk_size`.

- **A `glm`'s `hit_rate` is its family's** (review 2026-11-23, GLM-METRICS).
  `emit_metrics` and `rp.eval` read every `glm` by the sign test about
  zero. A binomial `glm`'s mean is a probability against a 0/1 label, so
  every row with label 0 was a miss: its `hit_rate` is now the 0.5
  threshold's, as a logistic `sgd`'s, and `rp.eval` scores it as a
  classifier (`log_loss`, `brier_skill`, `accuracy`). A Poisson, Gamma or
  Tweedie mean is positive against a target never negative, so the sign
  test agreed on every row and read 1.0 whatever the fit: its `hit_rate` is
  null, as a Poisson `sgd`'s is. Moves: `glm.hit_rate_*`.
- **`rp.stream.merge(...).head(n)` reads no row past the slice** (review
  2026-11-23, MERGE-1). When the slice's last row ended a stream's chunk,
  the merge read that stream's next chunk before it stopped, so a clock
  past the slice that is not a number, or a step back there, refused a
  slice that never reaches it.
- **A number clock whose capped-off time passes the largest double is
  refused by row** (review 2026-11-23, CLOCK-1). Two finite steps,
  `-1e308` to 0 to `1e308` under a `gap_cap` of 10, took about `2e308` out
  of the decayed clock, and its removed time, infinite, made every later
  stamp less an older one `inf - inf`: every span, clock window and
  `coef_every` compared equal to any length from then on. The bank
  refuses the row whose step could take the removed time there, as it
  refuses a single step past the largest double; only a clock whose
  values span more than a double holds reaches it.
- **A row of weight 0 under `embargo` or `label_clock` releases nothing**
  (review 2026-11-23, STRM-1; the user, 2026-11-23: "Score as predict").
  Such a row released the held rows whose wait or label time its clock had
  seen out into the live models before it was scored. A row of weight 0
  counts in no step-back rule, so a later row of positive weight at an
  earlier clock was then scored by a model that had learned a label the
  embargo still held there, and a stream that ended on such a row saved a
  state that had learned what the stream without it still held. It is now
  scored as `predict` scores it, from the rows learned before it, over the
  held rows' clock and its own step, and moves no live state: the cost is
  that it does not see a label that matured at its own clock. The rows of
  positive weight move only after a row of weight 0 that stepped past
  them. Moves: `*.pred_*`, `*.resid_*`, `*.sigma_*`, `*.zscore_*`,
  `*.lo_*`, `*.hi_*`, `*.coverage_*`, `*.ic_*`, `*.r2_*`, `*.hit_rate_*`,
  `*.weight_sum`, `*.settled_frac`, `*.withheld_reason`, `*.coef`,
  `*.support_coef`, `*.learned_clock`.
- **A row of weight 0 that starts a fresh session reads a fresh stream's
  diagnostics** (review 2026-11-23, STRM-2). Under `session_gap = "reset"`
  (or a session that closes its group) such a row was scored by a fresh
  model beside the closed session's `settled_frac`, `sigma`, metrics,
  conformal band, checks and `learned_clock`, so its `min_settled_frac`
  gate opened on a model that had seen nothing. It now reads what `predict`
  reads for it, a fresh stream's, and `predict`'s `learned_clock` on such a
  row is null too. No row of positive weight moves. Moves:
  `*.settled_frac`, `*.sigma_*`, `*.learned_clock`, `*.ic_*`, `*.r2_*`,
  `*.hit_rate_*`, `*.lo_*`, `*.hi_*`, on such a row.
- **`summary()["weight_sum_settled"]` leaves out the rows of weight 0**
  (review 2026-11-23, STRM-3). The ceiling's first-row term took the
  rows' mean weight over every row processed, the rows of weight 0
  among them: with one after each row it read half the weight, 2% off
  after 20 rows at a half-life of 30. The mean is over the rows that
  carry weight.
- **`ew_class` holds `min_weight` to its labelled rows** (review
  2026-11-23, STRM-4). Its weight counted every row with its features, a
  row whose label is null among them, so four unlabelled rows opened the
  gate and the first labelled row's class was predicted with certainty.
  `min_weight` is checked against the label's own weight, the classes'
  weights summed (inside the window under one), as a regression checks
  each target's own; `weight_sum` stays the shared weight. And
  `learned_clock` moves only on a row with a target to learn: a row whose
  every target is null is only predicted, as the summary counts it.
  Moves: `ew_class.p_*`, `ew_class.class`, `ew_class.withheld_reason`,
  `*.learned_clock`.
- **`rheon.gram.solve_subsets` and the LARS paths pool a part with no
  weight for a target as nothing** (review 2026-11-23, MATH-7 and REG-14).
  A part whose target is null (`rheon.gram.from_row` writes its moments
  NaN at weight 0) was multiplied in at 0, and `0 · NaN` made every merged
  moment of the target, and every fit on it, NaN. The co-moments' spread
  weight `W_a W_b / W²` overflowed past `1.3e154` and underflowed below
  `1.5e-154`, so parts that light or heavy merged to NaN: it, the blends
  and each target's `Σ w²` are read in shares or over a power of two
  where the plain form leaves the doubles, and keep their bits where it
  does not. A weighted part with no Kish size added nothing to `Σ w²`, so
  beside 10 rows a part of weight 1000 made a size of 102,010: the merged
  size is now unknown (NaN), as it is where no part has one.
- **A refit over a span of the clock holds its ageing rows to
  `max_state_bytes`** (review 2026-11-23, REG-2). Under
  `huber_refit_span` or `quantile_refit_span` (`huber`, `quantile`,
  `sgd(loss="huber")`) a row whose target is null adds a run of 32 bytes
  to the open buffer wherever its decay is not the last run's, and no cap
  saw it: on an irregular clock a target that went quiet grew its buffer
  a run a row, with no warning or refusal. It is held to the cap as a
  learned row is.
- **`ModelBank.skip_learned` and `--skip-learned` drop a group a monotone
  close closed, and keep an infinite clock** (review 2026-11-23, BANK-1
  and BANK-2). Under `group_close = "monotone"` a closed group is gone from
  the bank's last clocks, so its rows were kept as a group the bank had not
  seen, and `fit_predict` refused them as below the largest group read; a
  group below that key is now dropped, in key order. A clock of `-inf`
  read as before the last clock and its row was dropped, where a NaN or a
  null is kept for the bank to refuse by row; so is `-inf`.
- The refit budget's notice names the setting each model sizes its refit
  by (review 2026-11-23, BANK-5): `refit_rows` for `glm` and `expectile`,
  which were told of `huber_refit_rows`, and `max_state_bytes` under a
  refit over a span of the clock. A notice or refusal for the null group of
  a grouped spec names `group null`, where it named no group (BANK-8).
  `rp.stream.embargo` takes an input that holds a column named
  `__embargo_key` or `__embargo_order` (PY-7), and `ModelBank.check()`'s
  `ridge_shrinks` tells an `expectile`, which takes no `standardize`, to
  lower its ridge (PY-11). A temporal step or span past 292 years is said
  at its length, where a cast to 64 bits said 292 years, and `audit`'s
  duration columns give such a span as null rather than the range's end
  (BANK-9).
- **`hawkes`' window holds nothing of the rows that have left it**
  (review 2026-11-23, HAWKES-2). A window of clock units emptied by its
  older block's last rows kept what their subtractions rounded to: marks
  of `1e8` and 1 left `Q = 1e16 + 1 − 1e16 − 1 = −1`, and a burst of ten
  events after it fitted from `Q = 9`, its `alpha` 8.5% off. An empty
  window's sums are now 0 exactly, and its clock runs only while it holds
  a row, so a quiet stretch of `1e16` no longer rounds the next gaps of
  0.25 away; a window of events starts its clock at its first event. The
  fit is the definition's on the events in the window, to `1e-12`, before
  and after the window empties. Moves: `hawkes.intensity_*`.
- **`hawkes` is held to the 64 MiB ceiling of `max_state_bytes`**, checks
  its default cap of 256 KB as a given one, and refuses a saved window of
  clock units that holds more than its cap takes (review 2026-11-23,
  HAWKES-3). It refuses a `half_life` whose rate `ln 2 / half_life` is
  past the largest double, where the first row's `G₀₀` was NaN, and
  `kernel_decays` two of which sum or multiply past it (HAWKES-4). A row
  of weight 0 reads a window of clock units at its own stamp, as its step
  would be handed it, where it read the last learned row's stamp moved on
  by the step, a sum that put a row exactly a span old on the other side
  of the edge on a clock in tenths (HAWKES-5). `MODELS.md`'s figures are
  64 and 200 bytes, and 6,551 and 3,273 rows (HAWKES-6). Moves:
  `hawkes.intensity_*`.
- **`hmm` refuses a `tvtp_coef` that is not finite in a Rust or TOML
  spec** (review 2026-11-23, SPEC-2), as Python's builder did; it made
  every transition row NaN. It refuses, in Rust, a
  `warm_span` beside given states (HMM-5), as the spec does. Under given
  states, a row whose squared deviation in units of a state's given
  variance passes the largest double (`1e80` from a state given `1e-150`)
  no longer leaves the prior's scale NaN or infinite, a state no load
  took: a state the row is not in adds nothing, and such a row ages the
  scale as a row of no weight does (HMM-1). Where every tracked scale is
  0, after a gap that leaves the scale no weight and a row exactly on the
  means, given states read the covariances they were given, not a
  thousandth of them (`precision_prior`; HMM-2). A failed move of the
  prior on a row of weight 0 handed to the core directly is not counted
  in `diagnostics`' failures (HMM-4). A saved state whose clock place does
  not match its `warm_span` is refused, and the row that seeds the states
  from a `warm_span` raises the half-cap warning when it is the row that
  passed half the cap (HMM-5). Rows within the doubles read as before, to
  the bit.
- **`hmm` reads given covariances that are the same diagonal in every
  state, with variances that differ, as given** (review 2026-11-23,
  HMM-3). Such covariances kept no shape, so the stabilized prior's scale
  `psi` was the variances themselves, and its floor, `2^-100` of the
  largest, lifted one more than `2^100` below another: `diag(1e-20, 1e20)`
  read `7.9e-11` on the first row, where the same covariances one ulp
  apart read `1e-20`. They now keep their shape, as covariances that
  differ between states do, and only the same multiple of the identity in
  every state keeps none. Under `"full"` and `"diag"` in a model that
  learns, with such covariances, every output moves: to the given
  variances where the floor bound, and elsewhere by rounding, at most
  5.7e-14 relative over 2,000 rows at `diag(1e-6, 1e6)` (`diag(0.25, 4)`:
  2.9e-14). A state saved before this change by such a model holds its
  scale as variances, and loads and goes on as it was saved, to the bit;
  a state saved now says it keeps the shape. Moves: `hmm.filtered_state*`,
  `hmm.predicted_state*`, `hmm.state`, `hmm.loglik`, `hmm.coef`.
- **`kalman`'s square-root form holds at every scale** (review 2026-11-23,
  KAL-2 and KAL-3). Its rank-one update rotated by `sqrt(l² + x²)`, which
  was NaN below `1.5e-154` and zeroed the factor's row above `1.3e154`, a
  finite factor no check refused; the pair is scaled first where the sum
  of squares is not a normal double. An exact observation (`R / w` of 0,
  a noise of `1e-250` at a weight of `1e100`) made Carlson's update NaN
  and lost the factor; it is the update's limit, as the covariance form's
  is. A form given and given back squares the diagonal again (KAL-4). The
  noise of a gap stays off a diffuse intercept in the readouts, as in the
  update (KAL-5), and the intercept's variance in the current coordinates
  and the prior quadratic form read a rounding below 0 as 0 (KAL-7).
  KAL-5 and KAL-7 reach the covariance form 2.0.0 had: a diffuse
  intercept's readouts after a gap, and a variance rounded below 0.
  Elsewhere, to the bit. Moves: `kalman.*`, in those cases.
- **`kalman` under `standardize` reads the moments' own gap** (review
  2026-11-23, KAL-6). On a row more than a half-life after the moments
  last moved, the moments read their history at no less than the row's
  own weight. That gap was read as the clock since a target was last
  observed, but a row that observes no target moves the moments all the
  same, so the floor opened on rows whose moments had moved one row
  before: on 16 of 20 such rows at a half-life of 5. It binds, and moves
  the moments from the plain recursion, where such a row weighs more
  than the history's decayed weight. The gap is now the moments' own, the
  clock since the last row of weight above 0, kept in the state where it
  is not the clock since a target was observed. Streams with a run of
  missing targets longer than a half-life move from the first such row
  the floor bound on; elsewhere, to the bit. A state saved before this
  change reads the clock since a target was observed until its next row
  of weight above 0. Moves: `kalman.pred_*`, `kalman.resid_*`, `kalman.coef`.
- **A window's mean keeps the digits of its spread at a level** (review
  2026-11-23, CWIN-3). A mean over a `window` is the running mean less a
  snapshot's, formed as `(w_now·m − f·w_old·m_old) / w`, whose rounding is
  that of the level: at a level of `1e8`, a window holding 1% of the
  weight read 1.5e-7 off the exact value of its doubles, and at `1e305`
  with a weight of `1e5` the product overflowed and read NaN. It is now
  centred, `m + r·(m − m_old)` with `r = f·w_old / w`, whose rounding is
  that of the window's distance from the running mean. Against exact
  rationals over 180,000 draws in 90 cells (levels 0 to `1e12`, spreads
  `1e-6` to `1e3`, windows holding a half to a millionth of the weight),
  its largest and median error are at or under the old form's in every
  cell, and it is exact where the two means are equal or nothing is
  subtracted. What reads it moves in its last bits under a `window`: the
  residual spread a bank keeps (and what reads it: `zscore`, the conformal
  band, the drift scale, `emit_selected` and `emit_averaged`), `ewridge`'s
  residual variance and `lasso`'s selection errors (the bank fixture's
  `sigma_y` by one ulp). Moves: `*.sigma_*`, `*.zscore_*`, `*.lo_*`,
  `*.hi_*`, `*.coverage_*`, `*.pred_*`, `*.drift_*`, `*.selected_*`,
  `ewridge.*`, `lasso.*`.
- **`bocpd` keeps its joint a number** (review 2026-11-23, BOCPD-1,
  BOCPD-3 and BOCPD-5). A run that cannot have produced a row has
  tempered likelihood `π⁰ = 1` under `robust` and at a row of no share,
  where `0·(−∞)` made the joint NaN for good; a second pass whose joint is
  not a number refuses the row. A clock step whose `d/τ` passes the
  largest double is a certain break, where it was refused. A run's
  predictive variance is taken in its share form where `ψ₀ = 1e308` or
  `κ₀ = 1e307` overflowed its first form, which read every row as
  impossible and fabricated breaks on constant data; the run posterior is
  the same at `ψ₀ = 1e308` as at `1e308 · 2⁻¹⁰⁰⁰`. The log of a product
  of `ψₙ` reads its partial products where a value is below `2⁻¹²⁷`: one
  that passed through the subnormals was 0.4 off (BOCPD-2). Elsewhere, to
  the bit. Moves: `bocpd.*`, at those priors and rows.

### Tests and documents

- `glm`'s docstring and the models guide say what `max_step=1` does after
  the refit, which by default caps nothing (PLAN 584-tr, review item 2a): it
  bounds each row's influence, binding only on a target about 17 or more
  times its mean, so it changed no prediction on 20 calm streams of 4,000
  rows and cut the error after a target 1000 times its draw by about two
  thirds. It moves the fit nearer the batch fit of the rows given for the
  Gamma and farther for the Poisson, with a best value that differs by
  family, so it stays an option, not the default. A test holds the calm
  rows unchanged and the far target bounded.
- The release comparison now starts `garch` and `dcc`, on returns
  whose variance and correlation move, where on the linear targets it fed
  them every output was null; it resets `garch` and `hawkes` after a step
  back, and reaches every drift detector, `kalman`'s square root, `hmm`'s
  factor form, `lasso` past 40 features, `glm`'s other families and links,
  the windows of `expectile` and `hawkes`, and the cadences given as spans.
  The heavy `garch` and `glm` oracle grids run in the oracle tier, held by
  its ledger, rather than in every full run. A timed-out mutant fails the
  mutation report as a survivor does. The x86-64 wheels the VM checks time
  are built as the release builds them, with AVX2 and FMA.
- The guides name the frame namespace `rheon` throughout, the output
  reference lists every `withheld_reason` and `garch`'s `var_h<h>_<t>`, and
  the model lists and counts in the guides and docstrings match the
  builders.

- Every output is compared with the newest release's, bit for bit, on every
  push and pull request, on Linux, macOS and Windows, and a field that moves
  without a `Moves:` declaration fails the run (the header above has the
  format). The comparison used to gate only a release, and ran on one
  platform between releases as a report. Its workload now also reaches the
  paths that could move numbers without a tolerance-held test seeing it,
  and counts each one so a path it stops reaching fails the run as well:
  `bocpd` dropping runs below `prune_below` and folding the runs at
  `max_run`, the low part of `kmeans`' and `micro`'s compensated means, a
  numeric and a temporal clock crossing a session, a temporal clock at a
  decade's age, a reset after a step back in each of the 23 kinds that read
  a clock, and every spec run again with each group's first row at weight 0,
  with it null, and saved mid-stream, loaded and continued: 6,158 fields of
  416 specs, against 1,296 of 74. Against 2.0.0 every field that moves is
  declared by an entry of this release.

### Performance

- **The wheels grew with the new models**: 33 to 40 MB to download and 92
  to 130 MB installed across the platforms' wheels (the release run's
  measurement), where the README's row for 2.0.0 said 25 to 32 MB and 71 to
  105 MB. The Windows wheel is the largest on both counts.

- **`glm` under the log and logit links factors its system twice a row**
  (review 584, B1b): before it scores a row it re-solves the fit at the
  penalty the row's features set, so a slope fitted while its feature had
  shown only small values is not carried at that size onto the feature's
  first value of its usual size (without it, a no-refit stream whose
  feature drew 0.009 and 0.04 first ended 138 standard errors from the
  batch fit at 300 rows). The penalty moves with the features' mean squares
  on every row, so the re-solve does too. At 21 coefficients (Poisson,
  adaptive refit) the instruction-count case runs 72.8 million
  instructions a 1,000-row block where it ran 38.5 million (CI's Linux
  count, +89%); on arm64 (retired instructions around the block, the
  least of five fresh setups, load 3 to 7) 37.1 to 70.9 million, of which
  the re-solve's commit 37.8 to 69.6.

- **The smallest peak-memory run, `bocpd` over 50,000 rows, reads 33 MiB
  on Linux where 2.0.0 read 27** (review 584): with the round's changes
  every bank run's peak on Linux rose 1.7 to 3.2 MiB (CI's runs at Python
  3.12), which on this run is +7%; on macOS it rose 0.3 MiB and on Windows
  not at all. `bocpd`'s new warm-up is not the cause: the run caps its live
  run lengths at 200 either way, and on arm64 the old warm-up and the new
  read the same peak.

- **`bocpd`'s default warm-up holds more rows, and the prior it sets keeps
  more run lengths live** (review 584, M16-6): the rows that set the
  prior's scale are held until its relative standard error is 1/2 (Kish's
  size of their weights at 9), where four features held 6. On the
  instruction-count cases' stream of blobs the wider prior finds fewer
  breaks, so each row carries about twice the live runs: 23.9
  million instructions a 1,000-row block where 10.2 million ran (CI's
  Linux count, +135%), 27.2 where 16.6 million with the full covariance
  (+64%); on arm64 9.0 to 20.4 and 15.3 to 24.8 million, the whole of it
  that one change.

- **The Hoeffding tree classifier's leaves go on learning after a split
  check that finds no split** (review 584, M20): a leaf no longer drops its
  observers for good, so every leaf keeps its naive Bayes scoring and its
  observers' updates. On arm64 the classifier's case went from 7.98 to
  12.63 million instructions a 1,000-row block (+58%) at that change; CI's
  Linux count, 9.8 to 16.6 million (+69%). The next entry takes it back
  below where it was.

- **The Hoeffding tree classifier scores naive Bayes once a row, where it
  scored the leaf twice, and asks once a row which features it scores.**
  The read before the row and the step that learns from it scored the same
  leaf for the same row, the second only for the class it picks; and each
  class's score asked every class whether it has a variance on each
  feature, which depends on the leaf alone (three classes asked nine times
  where three answer). The step takes the read's class, and the features
  are read once into a mask (the old way past 64 features). Outputs and
  states unchanged to the bit (a digest of every row's outputs and the
  final state, over the default, `naive_bayes`, river's rule, and 64 and 70
  features). On arm64 the case runs 6.55 million instructions a block
  where it ran 12.63 million (-48%), 7.98 million before the entry above.

- **`ddsketch` reads a sketch that never collapsed without marking its
  buckets.** The collapse at the cap (review 584, X3-7) marks the floor's
  bucket so a read from it is withheld, and every quantile's walk read each
  bucket's key to compare with the floor and carried the mark, which a
  sketch with no floor has no use for: such a sketch walks its buckets as
  it did before the collapse, every read the same. Outputs and states
  unchanged to the bit (a digest of every row's outputs and the final
  state, decayed, windowed, and collapsed with and without a window). On
  arm64 the case runs 15.6 million instructions a block where it ran 19.2
  million (-19%), 15.1 million before the collapse.

- **`holt` reads a target's weight without a power of two where the
  target was observed on the row before.** The step now reports each
  target's weight (below), the level's weight decayed over the clock since
  the target was last observed: `2^0` is 1 for every target of a stream
  with no gaps, and the trend's decay, which that weight does not read,
  was computed beside it. Outputs and states unchanged to the bit (the
  same digest, three targets with a tenth of their values missing, with
  and without decay). On arm64 the case runs 614,805 instructions a block
  where it ran 668,048 (-8%), 533,893 before the step reported weights.

- **A model's step reports why it withheld and each target's weight**
  (review 584, CC5): the weights the bank read before each row are now
  read by the step, so the model cases, which count the step alone, count
  that read too. In CI's Linux counts against 3d174eac1: `holt` +19%
  before its entry above (+14% after it), `spectral` +8% (each row's
  slots read for the null a reason names), `seqtest` +6%, `ewridge` +3% to
  +7%, `ew_cov`, `ftrl`, `marginal`, `deco`, `kalman`'s linear filter,
  `kmeans`, `audit` and the Hoeffding regressor +1% to +7%; the bank's
  cases, whose rows read the
  weights before as well, +2% to +3% with the reason column (a
  `Categorical`, above).

- **`ar` checks its fit's Gram for definiteness after every learned row**
  (review 584, M12), not only until it is first definite: decay can take
  a definite Gram back below the check's floor where new rows are
  collinear, and the fit then withholds rather than predict from a system
  that no longer determines it. A Cholesky factorization of the lags'
  moments a row, with the noise gate's read: 12.3 million instructions a
  block where 9.9 million ran (CI's Linux count, +24%, the step's report
  above about 5 points of it).

- **`dependence` learns a held window's bin edges again where a margin
  has drifted from them** (review 584, M14-9): checked at the ranks'
  cadence against the shares the edges were learned at, which took the
  first form's 13.4 microseconds a row to 5.2. With the Miller-Madow term
  read at Kish's size (M14-7) the case runs 455 million instructions a
  block where 380 million ran (CI's Linux count, +20%).

- **`hmm`'s prior under `full` targets the pooled within-state covariance,
  and each state's scale steps on a winsorized deviation** (review 584,
  M2): 9.2 million instructions a block where 8.0 million ran (CI's Linux
  count, +15%).

- **`realized` reads Lee and Mykland's flag against Student's t of the
  products behind sigma, and a clock window at the row's own stamp**
  (review 584, M4-1 and CC1): the products' squared weights kept beside
  their sums, 3.0 million instructions a block where 2.6 million ran (CI's
  Linux count, +14%); `power_variation`, which keeps the same sums, +4%.

- **The review's other fixes cost 2% to 8% a row** (review 584, CI's Linux
  counts against 3d174eac1): `expectile` reads its penalty from the
  features' mean squares as `glm` does (M8), +7%; `lasso` its floor from
  its Gram's Kish size (M7-6), +7%; `pca` its test's critical value from
  the kurtosis (M19-6), +6%; `vector_ar` and `hawkes` their noise gates
  (M12-5, M16-8), +5%; `sgd`'s Huber refit its capped step (M6), +3%; a
  windowed `ewm_mean`, `ewm_sum` or `ewm_quantile` its anchor for each
  operator (WIN-8), so a null in one column no longer drifts another's,
  +2% to +8%; `kalman`'s filters as the entry on its EKF says; `garch` its
  start's gates (M3, M4), +4.6%, which on arm64 measured +6.5% at their
  merge and +0.2% at the head.

- `withheld_reason` is a `Categorical`: 4 bytes a row of each reason field
  where its `Enum` held 1 (polars' global categorical codes are `u32`), the
  price of one dtype across releases (PLAN 584 P4a-6, X1-5); a named `u8`
  categorical compares unequal to `pl.Categorical`.

- `kalman`'s EKF takes 125 to 278 ns a row at 5 features, 391 to 553 at 20
  (arm64), the UKF 9% to 25% more, the linear filter 3% to 7% (PLAN 584 M1).
- **`glm` under the log link costs 8% to 44% more a row** (review 584):
  the exact step's root on every upward row and the slopes' penalty from
  the features' mean squares. Poisson, adaptive refit, arm64, best of 3:
  112 to 161 ns at 4 coefficients, 327 to 389 at 9, 1,780 to 1,921 at 21
  (load 4). It buys a step that rises with its target. `expectile`'s
  centred one pass is 0% to 8% faster.

- **`bandit` costs 1.6x to 2.6x a row what it did before its prior
  stopped decaying** (review 584 M7): the prior `ridge·I` no longer decays
  with the data, so a row reads each arm through a factor of `ridge·I +
  g·D` at its own `g`, `k³/6` an arm under a decay, where the old factor
  was decayed whole and updated by rotations. That fix is what bounds a
  forgotten arm's width; the factor is 2.7x to 4.4x cheaper than the
  eigendecomposition it replaced. On macOS arm64 (release, three arms,
  `half_life` 1,000, 20,000 rows, the least of five, two runs, load 5.7):
  LinUCB 138 to 217 ns a row at 4 terms, 325 to 569 at 8, 1,099 to 2,819
  at 21; LinTS 227 to 316, 482 to 747, 1,577 to 3,279.

- **Since 2.0.0, `ewridge` at 200 features, `corrchange`'s window kind and
  a windowed `ewm_mean` or `ewm_sum` take 9% to 31% fewer instructions a
  row.** `ewridge`'s solve keeps its rarer paths (the evidence, a prior,
  bounds) in functions of their own; `corrchange` permutes a window's row
  indices in place where a block is one row, and keeps its work buffers
  between windows; a one-operator windowed mean or sum runs a loop
  specialized to its kernel. Each output is unchanged to the bit. On macOS
  arm64 (release, each case's measured block of 1,000 rows after its
  warm-up, instructions retired from `proc_pid_rusage`, the minimum of
  three fresh setups, load 4 to 6), 2.0.0 against now: `ewridge` at 200
  features 291.3 to 265.5 million (0.91), `corrchange` window over 100 rows
  13.58 to 11.11 million (0.82), the windowed mean 1.92 to 1.54 million
  (0.80), the windowed sum 1.39 to 0.96 million (0.69).

- **`sarima` at estimated parameters allocates nothing a row after its
  start.** Each row formed the parameters and their Jacobian from the
  unconstrained coordinates twice (before the step and after it, each
  polynomial's transform with four vectors of its own), the lag
  polynomials and their two products twice, and the signals, the step's
  right-hand side and its Cholesky factor, all new vectors: 65.7
  allocations a row in the instruction-count case, an ARMA(1,1) with a
  seasonal ARMA(1,1) at a season of 24, and 42 at two regressors, where
  the row's differenced regressors were copied besides. They are written
  over in a working space the model keeps now, which is not state: the
  saved model and every output are as they were, to the bit. The
  allocator's work was most of the row, and how far it searched followed
  the heap's state, so the case's count moved from one build to the next
  under Linux's allocator. On macOS arm64 (release, the case's measured
  block of 1,000 rows after its 2,000-row warm-up, instructions retired
  and cycles from `proc_pid_rusage`, the minimum of five fresh setups,
  three before-after-after-before alternations, load 4 to 6): 62,474 to
  12,607 instructions a row (0.20), 2,085 to 503 ns a row (0.24).

- **`dist_fit`'s memory budget for `withheld_reason_z`** is 1.125 bytes a row, as a measuring run writes it: the 1.0 was an unmeasured placeholder; set from measurement.

- **`rp.ops.ewm_profile`'s harmonic variance keeps a second Gram** for
  its residual freedom (the entry in Changed), `p(p + 1)/2` numbers more a
  Gram, held in the vector of the first so a decay and a merge move both
  at once: one harmonic 120 to 168 bytes a group and 160 to 208 a row in a
  window, three harmonics 360 to 584 and 400 to 624, so a window under the
  same `max_state_bytes` holds 23% fewer rows at one harmonic and 36% at
  three. A mean keeps none. Measured on macOS arm64 (release, `winbench`
  with `WB_OPSET=profile`: a datetime clock with exponential steps of mean
  0.5 s, a period of 600 s, a half-life of 5 s, 200,000 rows; instructions
  retired from the difference of runs of one and three passes):
  a variance at one harmonic 22,526 to 22,309 a row (0.99), in a window of
  300 s 25,890 to 26,580 (1.03), at three harmonics 26,887 to 28,324
  (1.05), in a window of 60 s 31,789 to 33,974 (1.07), a standard
  deviation over 100 groups 21,684 to 21,994 (1.01); a mean 20,598 to
  19,854 and 24,634 to 24,452 in a window (layout). Time, four
  alternations, median of the best of five runs, load 12 to 15: 769 to 761
  ns a row at one harmonic (0.99), 958 to 971 in a window (1.01), 1,028 to
  1,090 at three harmonics (1.06). The same numbers in a vector of their
  own cost 1.18 to 1.24 times the instructions, from the vector's
  allocation at each decay and merge.

- **A grouped bank takes a group's last row with each empty output field
  tested inline.** The bank keeps the last row each group learned from,
  copied out of the chunk's buffers each time the group appears, and the
  fields most specs leave empty (the robust standard errors, the
  smoothers' lists, the scores) each cost a function's call to find
  nothing to copy. The test is now inlined at each field and only the
  copy is out of line. On arm64 `seqtest` at 1,000 groups runs 9,621
  instructions a row where it ran 9,751 (v2.0.0: 8,730), counted by the
  process's retired-instruction counter around a block of 1,000 rows, and
  times 0.98-0.99 of the build before in both code layouts (ABBA, 30
  rounds, two runs each, load 3-5; an identical binary's median 1.00).
  Outputs and states unchanged to the bit. x86-64 is not timed yet.

- **`hmm` keeps its factor cache's slots between rows, and tests a
  state's width first when it decides whether the states take up their
  factors.** Each learned row emptied the cache by draining it, so the
  next row's read sized it again before it could store a factor; it now
  empties each slot in place. The take-up's test, run every row, asked
  about the configuration's covariance prior and parameters before the
  width, which alone rules out the factor form below 13 features. On
  arm64 the standard case (two states, four features, `full`) runs 7,401
  instructions a row where it ran 7,480, counted by the process's
  retired-instruction counter around a block of 1,000 rows, and times 0.97
  of the build before in both code layouts (ABBA, 30 rounds, two runs
  each, load 3-5; an identical binary's median 1.00). Outputs and states
  unchanged to the bit. x86-64 is not timed yet. The rest of what `hmm`
  costs since v2.0.0 (6,223 instructions a row there) is the stabilized
  prior and the guards for a history the decay all but forgot, each
  entered below.

- **A regression's all-row mean forms its history's share only where the
  row's own share is a half or more.** The share decides whether the mean
  steps from the row back, which it does only once the history keeps less
  than a rounding of 1; a row whose share is under a half leaves the
  history more than a third, so the division a row is skipped there and
  the branch goes as before. Part of `ewridge`'s figure in the entry on
  its NaN slots, not timed apart. Outputs and states unchanged to the bit.
  x86-64 is not timed yet.

- **`ewridge` sets its prediction slots to NaN without a call into the C
  library.** On macOS, filling a slice with a pattern wider than a byte is
  a call to `memset_pattern16`, whatever its length, and a row of
  `ewridge` made that call for its one slot: 3% of the row's time in a
  sampled profile on arm64. The one to four slots a row usually has are
  now written one at a time, the same writes. Together with the entry on
  the all-row mean's share, on arm64 the standard case (5 features) runs
  2,068 instructions a row where it ran 2,131 (v2.0.0: 1,960), counted by
  the process's retired-instruction counter around a block of 1,000 rows,
  and times 0.95-0.96 of the build before in both code layouts (ABBA, 30
  rounds, two runs each, load 3-5; an identical binary's median 1.00);
  through the bank, 0.97-1.00 on one stream and 0.98-1.00 on 1,000
  groups. Outputs and states unchanged to the bit. x86-64 is not timed
  yet.

- **`ftrl` without `standardize` no longer reads its scaler's warm-up
  every row.** The read, one row's weight and Kish's count from sums of
  squares kept at a power of two of their own, fed only the scaler, which
  such a model does not have. On arm64 the standard case (20 features)
  runs 3,322 instructions a row where it ran 3,351 (v2.0.0: 3,236; the
  rest is the bound on each target's sum of squared gradients, which keeps
  a sum from overflowing), counted by the process's retired-instruction
  counter around a block of 1,000 rows; its time, 0.99 of the build before
  in both code layouts, is within an identical binary's spread. Outputs
  and states unchanged to the bit. x86-64 is not timed yet. Keeping each
  target's largest sum as the sums move, in place of the bound's pass over
  them, cost 12 instructions a row more than it saved, so the pass stays.

- **`holt` takes 4% fewer instructions a row: its forecasts at horizons
  are formed in a pass of their own, ahead of the loop that learns.** The
  loop held a branch for them on every target of every row, asked for or
  not. No target's update reads or moves another's, so the pass reads the
  same level, trend and clock each target's slots read before. On arm64
  the step of the standard case (one target, no horizons) runs 530
  instructions a row where it ran 551 (v2.0.0: 442), counted by the
  process's retired-instruction counter around a block of 1,000 rows, and
  the block times 0.96 of the build before in both code layouts (ABBA, 30
  rounds, two runs each, load 3-5; an identical binary's median 0.99-1.00,
  its rounds 0.90-1.12). Outputs and states unchanged to the bit. x86-64 is
  not timed yet. Moving the range fallbacks of the trend and the line fit
  out of line as well cut 7 instructions more but timed 3% slower in both
  layouts, so they stay where they are.

- **The per-group step-back policy costs the bank about 2% a row** of
  `seqtest`, the cheapest model, in CI's Linux instruction counts: +2.4% on
  one group, +2.3% on 1,000 (`bank_seqtest`, `bank_seqtest_groups`). The
  row plan carries whether a row is a stale step back, the clock's advance
  reports a skipped step back beside its reset, and the removed-time bound
  and a weight-0 row's plan each read the policy. `Bars::feed` paid 13%
  for the same policy, a second lookup of the row's group and the policy's
  checks on every row; it now looks its group up once and reaches the
  checks only on a step back, in a method of its own (on arm64 the block
  went from 2.01 to 1.67 million instructions, against 1.73 before the
  policy; 2.88 to 2.49 on 100 groups, against 2.54). The window
  operators' clock steps compare the clocks only where a policy acts on a
  step back, and the Hoeffding trees read their leaves for a capped one
  only on a row count the recheck interval can divide.

- **The Hoeffding trees take their recheck grace as a row count without a
  float `ceil` on every learned row.** A tree tests each learned row's
  count against `ceil(grace_period)` before it reads its leaves, and on the
  baseline x86-64 target a float `ceil` is a library call. The grace is now
  the truncation raised by one where it cut, in a few instructions, and
  equal to the float `ceil` for every input a test holds it to (fractions,
  exact integers, the edges at 2^53 and 4e18, infinities, a NaN). In CI's
  Linux instruction counts the regressor's block went from 1,970,514 to
  1,952,589, against 1,927,097 before a capped tree rechecked its leaves
  every `ceil(grace_period)` times its active leaves' rows (+1.3%, the
  recheck itself). The classifier's went from 9,793,547 to 9,821,637
  (+0.3%), inside the spread two builds of unchanged code show: `sarima`,
  whose own code did not change between them, counted 34.1, 35.7 and 33.7
  million for the same block, since a third of its block is `malloc`,
  `calloc` and `free` in its per-row polynomials and Jacobian, and the
  allocator's cost moves with the heap's state, which unrelated code shifts.

- **`vector_ar`'s `coef` and `se_coef` memory budgets rise from 8.125 to
  129.629 and 131.5275 bytes a row, a correction and no growth.** The
  memory workload's `z` target was a constant (the GARCH loop that builds the
  stream reassigned the name), which is collinear with the intercept, so the
  model's Gram was singular, every row was `not_identified` and both lists
  were null on every row, which a budget of 8.125 (the offsets and the
  validity) recorded. With `z` varying the model learns, and a row carries
  16 coefficients of 8 bytes, null only on the 5.1% of rows that are skipped
  or withheld. The workload now refuses a model whose `coef` is null on half
  its rows, so a budget cannot again measure an empty field.

- **Wave W14-15's per-row costs, each the price of a fix or a feature, in
  CI's Linux instruction counts against 13f5ffe4.** The review's guards for
  a history the decay all but forgot cost 1% to 5% a row (`ewridge` +4.3%
  at 5 features, `sgd` +3.8%, `deco` +2.3%, `hmm` +1.7%): each mean's step
  tests the history's share and a Kish sum tests its held value, so a long
  gap no longer loses the row or the sum. `bocpd`'s guards against overflow
  cost 3% to 5% a row. `holt`'s forecasts at horizons cost 11% of its small
  step, with none asked for. The bank pays under 1% a row for each of the
  target-weight field, `ets`, the `hawkes` window fix, `vector_ar` and the
  fixed-lag smoother (3.4% together on 10 groups of `seqtest`).

- **`glm`'s exact row step under the inverse and power links costs 1% to
  4% a row at 20 features, and 8% (Gamma) to 34% (Tweedie) at 2** (PLAN
  581), for a fit that a target far from its mean no longer pushes out of
  the link's domain (*Fixed*). The step takes the one solve the Fisher step
  took, and a root: the Gamma's a square root, the Tweedie's two or three
  Newton passes of one `powf` each in a steady stream. Measured on macOS
  arm64 (release, load 9 to 14, the 19,790 rows after a refit of 210 on a
  20,000-row stream, best of 20 passes in each of 6 runs alternated with
  the build before, ABBA): the Gamma's inverse link 78.7 to 85.3 ns a row at
  2 features (+8.4%) and 1,748 to 1,765 at 20 (+1.0%; +1.7% at the
  median); the Tweedie's power link at `p = 1.5` 119.7 to 160.7 (+34%) and
  1,793 to 1,844 (+2.9%; +4.0%), at `p = 3` 117.7 to 156.5 (+33%). The log
  and logit links take the same path as before, a test of the link aside:
  the Poisson 91.3 to 92.1 at 2 features and 1,776 to 1,777 at 20, within
  the runs' spread. No budget case runs these links (`glm_k20` is a
  Poisson). No state grows. Not timed on x86-64.

- **A windowed mean keeps its values' proportions however far it is read
  from them at the cost it had before** (review 2026-11-23, WIN-1; the
  trade-off review of 2026-11-29, item 1), where its first form was
  recorded as "A windowed mean costs one more `exp2` a row on an irregular
  clock". The oldest held value's mass
  inside the window was two masses, one of a distance that repeats (the
  window's length) and is kept between rows. The fix first took it as a
  discount and a mass, neither of which repeats unless the clock's steps
  do: one more libm call a row, 1.095 and 1.101 times the time of the
  build before on x86-64 for grouped windowed means over 100 groups, in two
  code layouts (a copy of the build before, 0.98 and 1.00). It is now taken
  from the window's far edge, whose discount is kept between rows in the
  four-entry table that held the window's mass, so a row makes one
  `expm1` or one `exp2`, as before the fix. Measured on macOS arm64
  (release, `winbench`: a datetime clock with exponential steps of mean
  0.5 s, a window of 60 s, a half-life of 5 s, one mean, 1,000,000 rows
  over 100 groups; six alternations of this build, the build before and a
  copy of the build before, median of the best of five runs each, load 5):
  75.3 to 74.3 ns a row, 0.987 (the copy 1.022); instructions retired, from
  the difference of runs of one and three passes, 1,913 to 1,864 a row
  (−49). On one group, an irregular clock 1,895 to 1,837, a standard
  deviation 2,547 to 2,492, 30% null rows 1,950 to 1,894, a regular clock
  1,458 to 1,462, and a mean looking ahead (unchanged) 1,799 to 1,797. The
  first form against the build before the fix, on macOS arm64 (release, load 5, 1,000,000 rows, half-life 5 over a window
  of 60, best of 12 runs alternated with the build before, and the same
  alternation of one binary with its copy beside each): a mean on an
  irregular clock 86.5 to 88.4 ns a row, 1.022 (identical binary 0.993); on
  a regular clock 1.002 (0.998), no measurable change; with 30% null rows
  1.027 (0.996); a standard deviation 1.008 (1.004); a mean, a deviation, a
  sum and a variance of one kernel 1.033 (1.016); a mean looking ahead
  1.020 (1.001) on an irregular clock and 1.015 (1.014) on a regular one;
  an operator with no window 0.989 (0.979). Instructions retired, from the
  difference of runs of one and two million rows: 2,471 to 2,525 a row for
  the mean on an irregular clock (+54), 2,045 to 2,050 on a regular one,
  2,759 to 2,810 for the deviation, and 2,640 to 2,623 for the mean looking
  ahead, which takes one `exp2` fewer at its close. No state grows: the two
  new memo slots (16 bytes a queue each) are not written to a state. The
  form from the far edge is not yet timed on x86-64.
- **A `hawkes` window's step costs about 1% to 3% more a row** for keeping
  its gaps and counting each node's events (the two fixes above), 8 bytes
  a group in the saved state and 4 bytes a node in memory. Measured on
  macOS arm64 (release, load 3.5, best of 15 passes over 20,000 rows, the
  median of 12 runs, beside a second copy of the old binary): two nodes and
  two decays under `window_events=10` 1.031 of the old build's time (the
  copy 1.009), under `window_events=100` 1.006 (0.991), under a clock
  window 1.011 (0.993); without a window 1.006 and 1.019 (1.001 and
  1.012), within the copy's spread.
- **`ew_cov` and `ew_class` with `shrinkage`** (task 511) cost per row, on
  one thread of a Linux x86-64 VM (release, `ew_cov` with `mean`, `std`
  and `corr`, the best of 8 alternating rounds, load about 1.5): at 5
  features 70.4 ns a row without it, 1.20 times that with a fixed
  intensity, 1.32 with `"oas"` and 1.84 with `"ledoit_wolf"`; at 20
  features 278.3 ns, and 1.28, 1.36 and 1.94 times it. The fourth moments'
  step is a pass over the packed co-moments beside the update's own; every
  estimator then reads the shrunk matrix from a kept copy. Without
  `shrinkage` the outputs and state bytes are those before it, to the bit,
  and the time is level with 13f5ffe4's (5 features 68.8 against 68.0 ns,
  20 features 274.7 against 274.9, 24 alternating runs of each; the
  instructions 1.5% more, a check and an argument a row, which the bench's
  control `ew_cov_k5` beside `ew_cov` counts in CI).

- **`huber`'s and `quantile`'s scales from every row cost 0.3% to 2.7%
  a row and `8(3k + 2)` bytes a target under `standardize=True`** (review
  2026-11-23, REG-18), for a feature that varies anywhere in the stream
  never dropped from the fit. Each target keeps its features' moments over
  every row it learns, an `O(k)` update a row, and the `k` scales its band
  last moved at. Measured on macOS arm64 (release, load 5, best of 3 over
  200,000 rows, the moments' update beside `quantile`'s step): 6.7 ns a row
  at 4 features against the step's 251 ns, 12.9 at 20 against 1,394, and
  18.8 at 50 against 6,783. The state grows by 112, 496 and 1,216 bytes a
  target for the moments, and by `8k` for the scales. Unstandardized,
  neither is kept.

- **A model bank row reads each model's kind once an instance, not once a
  row** (PLAN 548 to 553). The checks a few kinds add to a row (the start a
  `garch`, `dcc`, `deco`, `kmeans`, `hmm`, `bocpd` or `kalman` waits on, a
  `dcc` margin's heavy tail, a `corrchange` flag's scale ratio, a `pca`
  component's separation) each dispatched on the model's kind every row,
  about 20 instructions for the first of them and 30 for the four after,
  paid by every other kind. They are decided when an instance starts, and a
  row of any other kind pays a branch apiece. Measured as retired
  instructions of one 1,000-row chunk through the bank on macOS arm64
  (minimum of 20 runs, one thread): `seqtest` 2,127,009 before 548, 2,156,376
  with it and 2,189,619 with the rest of wave 13, 2,159,977 now;
  `ewridge` with 5 features 4,998,290, 5,034,588, 5,066,990 and 5,045,486.
  The rest of the rise since 548, about 33 to 47 instructions a row, is not
  in a check of this kind: with the wait read as a constant the count is as
  now.

- **A sum of squared weights kept at its own power of two costs a test a
  row** (review 2026-11-23, REG-12), for Kish's count, `rls`'s error
  inflation and `sgd`'s level and warm-up at weights whose squares are
  below the doubles, where they were 0 for good. Every row of `ew_cov`,
  the Grams of `ewridge`, `rls`, and `sgd`'s and `pa`'s level and warm-up
  tests the sum's power and the weight's range before the plain update; a
  row outside it, or a sum whose power has moved, takes the general update
  out of line. Retired instructions of one 1,000-row block on macOS arm64
  (bench profile, exact to a few instructions), before the review, with
  its first form, and now: `ewridge` with 5 features 1,977,682, 2,009,682
  and 1,987,685 (+0.51%); `sgd` 2,469,977, 2,555,852 and 2,500,726
  (+1.24%, about 20 instructions a row of it the level's sum); `rls`
  6,034,477 and 6,049,477 now (+0.25%); `ew_cov` 7,413,477 and 7,426,477
  (+0.18%). Outputs are unchanged.

- **`ftrl` bounds each target's sum of squared gradients before its
  step** (review 2026-11-23, REG-9), so a row that would take a sum past
  the largest double is skipped instead of leaving a coefficient NaN for
  good. The bound reads the largest feature and the largest sum of the
  target, a pass over its `k` slots a row: 3.4% more instructions a row in
  CI's count on Linux (20 features, logistic loss).

- **`holt` forms its trend and line fit in range at the ends of the
  doubles** (review 2026-11-23, REG-4 and REG-5): a row tests whether each
  product it forms is a normal double before using it, and forms the term
  another way where it is not, so a trend no longer goes infinite and a
  slope no longer drops out at tiny weights. 5.6% more instructions a row
  in CI's count on Linux (one column, half-life 1,000).

- **`corrchange`'s monitor and window kinds cost 4.7% and 2.3% more
  instructions a row** (PLAN 553, CI's count on Linux): the monitor keeps
  the CUSUM of `x̃² − ỹ²` beside each pair's, to withhold a flag where the
  two columns' scale ratio moved, and both kinds carry the clock's spans
  and the state's bound that a span of the clock needs, which a span of
  rows pays a branch apiece for.

- **The bank's step check bounds the time the clock's caps remove, a test
  a row** (review 2026-11-23, CLOCK-1 and STRM-1), so two finite steps can
  no longer take the removed time past the largest double and make every
  later span `inf - inf`. Each row's step adds its part past `gap_cap`, or
  its size and the session's gap across a session, to a bound on what the
  caps can remove, and the row is refused where the bound is no longer
  finite; a row of weight 0 adds nothing and releases nothing. In the
  Linux bisect of CI's count at the merge: `seqtest` through the bank
  1.63% more instructions a row, `ewridge` with 5 features 0.67%, the same
  over 1,000 groups 0.46%, and a formula target holding 1,000 rows 0.35%.

- **A window core that can hold cross-group operators costs a formula
  target 0.71% more instructions a row** (PLAN 557, the Linux bisect of
  CI's count at the merge, a formula target holding 1,000 rows), though
  the target has none: each row the core's push asks whether there are
  cross-group operators to check, step and hold the row for, and the feed
  hands each row its neighbor lists. The bisect placed the cost in the
  window core's push and flush path, not on one line; on macOS arm64 it is
  inside the run-to-run spread of the case's count.

- **`deco`'s ratio level costs 3-4% a row unblocked and 18-22% over four
  blocks** (PLAN 551), for a level that reads the equicorrelation where the
  EW mean of `u` read two-thirds of it. Each value keeps the EW means of the
  row's numerator and denominator, a pair keeps its second block's too, and
  `"linear"` its `N` and `D`, where it kept the mean of `u`. Measured on
  macOS arm64 (best of 7, 20,000 rows of 20 features, load 4-8): unblocked
  112.2 -> 116.7 ns a row (`"ew"`), 112.7 -> 116.3 (`"linear"`); four blocks
  of five, ten values, 240.5 -> 283.0 and 244.2 -> 297.7. The state grows
  by 127 and 145 bytes unblocked, 397 and 631 over four blocks (807 -> 934,
  827 -> 972, 1,156 -> 1,553, 1,176 -> 1,807), bounded by the blocks. Not
  measured on x86-64.

- **`corrchange(kind="sequential")` costs one `atanh` a pair a row more**
  (PLAN 553): the Fisher-`z` detector takes `atanh` of each pair's
  monitored correlation, from the `libm` crate so its bits are the same on
  every platform. Measured on arm64 (release, best of 7, 60,000 rows, a
  critical value no row reaches so both builds monitor the same rows, load
  5-8): one pair 87 to 99 ns a row, six pairs 121 to 150 ns. With the
  detector's own critical value the cycles differ (the old one flagged
  stable cycles in their first rows and spent more rows in history), 85 to
  111 and 119 to 160 ns. `kind="monitor"` is level (one pair 34 against 34
  ns, six pairs over spans of 2,500 rows 94 against 97 ns): the CUSUM forms
  no prefix correlations, where the check on the scale ratio adds one
  series a pair. `kind="window"` is unchanged.

- **`ewm_moments` reads a window through two stacks, 12.7 to 214 times as
  fast as merging the window's blocks on each read, at the same accuracy**
  (PLAN 554). The window's rows are cut into blocks; the back stack folds
  the rows from a block boundary on, one merge a row, and the front holds
  each block's merge to that boundary, formed once, so a read is one merge
  whatever the window's length, where merging the blocks took `w / b`
  merges and up to `2b` row folds a read. Measured on one release test
  binary holding both forms (the minimum of three rounds of 20,000 steps
  after three windows of warm-up; a skew, a kurtosis and a correlation):
  1,000 rows 4.25 against 53.7 µs a row (12.7), 1,000 clock units 4.35
  against 85.8 (19.7), 10,000 rows 4.23 against 178 (42.1), 10,000 clock
  units 4.23 against 907 (214). Both are within a few times 1e-15 of a
  fresh fold of the window's rows. The cost is the stacks' working memory,
  `rows / b + b + 2` summaries where merging the blocks kept `rows / b + 2`
  (one column to order 4 at 10,000 rows: 14.5 KB against 7.3 KB, beside the
  ring's 240 KB), and one number more in the saved ring, 8 bytes, the
  stacks' boundary, from which the stacks are rebuilt on loading.

- **`ewm_moments` keeps each mean as a compensated pair: 8 bytes more a
  column** (PLAN 554). One column to order `P` takes `8 (P + 4)` bytes (64
  at order 4), where its plain mean took `8 (P + 3)`: the pair's low part
  keeps the deviation `z - m` at the spread's scale under a large level, so
  a moment at a level decays with its history rather than settling on a
  stalled mean's rounding, as `ew_cov`'s and `rp.ops.ewm_var`'s means do. Order
  2 then runs `ew_cov`'s update operation for operation, and a variance here
  is `ew_cov`'s to the bit.
- **`ar` reads its fits' systems in place** (PLAN 491). Its order
  selection and, under a window, the definiteness check it makes on every
  row read each fit's own accumulators and a window view kept between
  rows, where they copied the Gram and its cross-moments and factored into
  new buffers a row. Outputs are unchanged to the bit. Allocations a row in
  a release build, `lags=6, select="bic"`: 22 -> 1; `lags=3,
  window_size=200`: 44.083 -> 1.083. Measured on an x86-64 Linux VM, one
  target and one feature over 60,000 rows (the best of 5): 1,491-1,605 ->
  1,063-1,132 ns a row under `select`, and 2,289-2,390 -> 1,080-1,139 ns a
  row under the window.

- **A state loads faster in the envelope, and its size moves by a few
  bytes** (PLAN 542). A load reads the file's kind and version from its
  first bytes, where it walked the whole MessagePack map once to find them
  before decoding it again. Measured on macOS arm64 with one binary loading
  the same state in both layouts (the median of 61 alternated runs, load
  5-6): a bank of 1,000 groups of `ewridge` over 4 features, 2.75 MB, 10.77
  -> 8.69 ms (0.81); a window run's state of 1,000 groups and 1,000 rows
  held, 0.96 MB, 3.03 -> 2.05 ms (0.68); a `refresh_time` state of 1,000
  groups, which was read in one pass already, 0.301 -> 0.305 ms (1.01, the
  checksum's hash). Sizes: the bank file 4 bytes smaller, the window run's
  3 bytes larger, the `refresh_time` state 28 bytes larger (its checksum
  entry and the head). Saving is the same encoding but for the head, and
  was not timed against the build before. A checkpoint of those three
  states adds 140 bytes to their 3.84 MB; `save_checkpoint` with the stages'
  bytes in hand took 10.1 ms, against 24.9 ms for the three stages' own
  saves to three files, and includes a second sync, of the folder, which
  took 4.0 ms (`F_FULLFSYNC`), as a file's does. No budget moved: none
  times a load or a save.

- **A row of weight 0 counting in no clock costs the bank's cheapest case
  about 2% to 4% a row.** The schedule that leaves such a row out of every
  clock adds a test of each row's weight to the stream's planning pass, a
  place for a model kept aside to be put back in its scoring pass, and,
  for every group of a chunk, a weight argument to the step and clock checks
  and the first-refused-row rule across them. On a stream with no zero
  weight none of it runs, but the code around the loops moved. Counted on
  Linux by CI (`bank_seqtest`, 1,000 rows of `seqtest` through the bank):
  2,031,959 to 2,119,655 instructions (+4.32%); `bank_seqtest_groups`, 1,000
  groups of one row: 9,608,553 to 9,901,589 (+3.05%). On arm64, retired
  instructions of the block (median of 15, one process): 1.902 to 1.949
  million (+2.4%) and 8.795 to 8.986 million (+2.2%), bisected to the
  commits that built the schedule (+2.2% and +0.65% of it) and the one
  that made the first refused row the same under every chunking (+0.7% of
  the groups'). Taking the plan's zero-weight branch out of line and boxing
  the model kept aside, which a row with no weight now meets as a null
  check, returns about 1% of the first case on arm64; the rest is the
  rule's price, which the two budgets rise by. Outputs are unchanged.

- **`sgd` and `pa` with `standardize` pay a division a row for reading each
  row in the stream's own unit of weight.** The read that bounds a step
  after a gap and reads each row alike at every scale of the weights costs
  2.4% to 5.3% more instructions a row (Linux, 20 features: `sgd` 4.5%,
  `sgd` with the Huber loss 2.4%, `pa` 5.3%); on arm64 the time is within
  the run-to-run spread.

- **`hmm`'s stabilized prior costs time under `"full"` below 13 features
  and under `"diag"`, and little or none in the factor form.** On arm64,
  two states, against the ridge it replaces: `"full"` at 13 to 32
  features 0.95 to 0.98 of its time at a half-life of 500 rows and 1.10 to
  1.20 at 50; `"full"` at 4 and 8 features 1.08 to 1.20; `"diag"` 1.19 to
  1.29. The instruction case (`hmm`, 4 features, `"full"`) retires 1.15
  times the instructions on arm64, and its budget rises with it. The
  state grows by `2d + 1` numbers a model in the factor form, `d + 1`
  elsewhere.
- **`lasso`'s coordinate descent sweeps without a chain of dependent
  subtractions from 40 features.** Each coordinate's update subtracted the
  terms of the coefficients after it one at a time, each waiting for the
  one before, and that chain was most of a row at wide widths (73% at 500
  features). Now every partial sum takes the sweep's starting coefficients
  off before the sweep begins, and each new coefficient's column comes off
  the coordinates after it as soon as it is set: the same descent, each
  update's terms in another order, all of it vector arithmetic. A zero
  coefficient's column is left out where the correlation matrix is finite,
  which is read only when a sweep first meets a zero coefficient, in one
  pass that runs as vectors; the sweep it replaces from 64 features, which
  left the zeros out too, read the matrix every solve. Against the build
  before this release (the matrix reuse below included), a row takes, with
  one penalty and with three (ranges over both function layouts), on arm64 (Apple M4 Pro): 0.83 to 0.84 and
  0.78 at 40 features, 0.78 to 0.80 and 0.71 at 48, 0.67 to 0.68 and 0.66
  at 64, 0.76 to 0.77 and 0.63 to 0.64 at 96, 0.78 to 0.81 and 0.61 to
  0.62 at 128, 0.68 to 0.70 and 0.48 at 200, 0.61 to 0.63 and 0.41 at 500.
  On x86-64 (AMD EPYC 9V74, a GitHub runner, measured on this change
  against the build before it): 0.97 to 0.98 and 0.95 to 0.96 at 40, 0.95
  to 0.96 and 0.90 at 48, 0.83 to 0.84 and 0.86 to 0.87 at 64, 0.83 to 0.86
  and 0.80 to 0.81 at 96, 0.83 to 0.85 and 0.76 to 0.77 at 128, 0.73 to
  0.75 and 0.61 to 0.62 at 200, 0.67 and 0.54 to 0.55 at 500. At 32
  features it was 1.00 to 1.01 with one penalty and 1.03 with three on
  x86, in both layouts, though faster on arm64 (0.83 to 0.89), so it
  starts at 40 on every platform. Below 40 features nothing changes, to
  the bit, and a row costs what it did. From 40 the order of each sum
  moves predictions by at most about 61,000 ulps (8e-12 relative; 1,500 to
  8,300 ulps at the 99.9th percentile) and coefficients by 1e-12 relative
  at the 99.9th percentile, more where a fit in its warm-up stops at
  `max_iter` before it settles (to 1e-6 relative at 500 features); every
  descent tested stopped on the same sweep as before, and against
  scikit-learn's coordinate descent on the same problem the fits are as
  close to the optimum as they were. The penalty selected did not change
  in any case measured, but a choice between two penalties that predict
  alike to the last bits can, and so can whether a descent settles within
  `max_iter`. Every field read from a fit or its residuals moves; the
  features' health, the weights and the clocks do not. Moves:
  `lasso.pred_*`, `lasso.resid_*`, `lasso.abs_resid_*`, `lasso.coef`,
  `lasso.sigma_*`, `lasso.zscore_*`, `lasso.studentized_*`, `lasso.lo_*`,
  `lasso.hi_*`, `lasso.coverage_*`, `lasso.hit_rate_*`, `lasso.ic_*`,
  `lasso.r2_*`, `lasso.autocorr_*`, `lasso.drift*`, `lasso.calibration_*`,
  `lasso.cusum*`, `lasso.break_wald_*`, `lasso.ljung_box_*`,
  `lasso.breusch_pagan_*`, `lasso.ramsey_reset_*`, `lasso.skew_*`,
  `lasso.kurtosis_*`, `lasso.jarque_bera_*`, `lasso.selected_*`,
  `lasso.penalty_selected_*`, `lasso.withheld_reason`,
  `lasso.solve_failures`.

- **`hmm` with a full covariance and 13 features or more keeps each state's
  Cholesky factor as the state**, `M = s·L·Lᵀ` with the scalar `s` held
  between 1/4 and 1, and a learned row moves it by plane rotations in time
  `d²`, where the state kept co-moments and factorized them after every
  learned row in time `d³`. A row of 2 states takes, against the build with
  the column loop below (both function layouts, each beside an
  identical-binary control within ±6.5%): on arm64 (Apple M4 Pro) 0.93 of
  the time at 13 features, 0.75 to 0.76 at 20 and 0.48 at 32, and against
  the build before that loop 0.84 to 0.85, 0.73 to 0.74 and 0.52 to 0.54; on
  x86-64 (AMD EPYC, the same arithmetic timed before landing) 0.91 at 13,
  0.79 at 20 and 0.535 at 32. Below 13 features the rotations
  are the slower (1.05 to 1.07 at 4 and 8 features on both platforms), so a
  narrower state, and every `tied` and `diag` one, keeps its co-moments and
  every output bit. The saved state is smaller: 2,621 bytes for 2 states of
  13 features against 4,180, 5,023 against 8,598 at 20, 11,179 against
  20,262 at 32. The two forms hold the same matrix in exact arithmetic and
  round differently: against 2.0.0 over 20,000 rows at 13, 20 and 32
  features (grouped, chunked, saved and loaded, with nulls, with no decay),
  a filtered or predicted state probability moved by at most 5.7e-12
  (99.9th percentile 2.8e-13), `loglik` by at most 9.0e-11 relative (99.9th
  percentile of its absolute movement 5.0e-11), a state mean in `coef` by
  at most 1.4e-11; no `state` and no argmax of the probabilities changed.
  Against the same recursion carried in 512 bits, the factor form's
  densities, probabilities and scores are as close as the co-moments' (its
  matrix within 680 units of rounding, theirs within 95, on 13 to 32
  features). A state saved by an earlier build at that width loads as the
  factor of its co-moments and goes on in the factor form within rounding
  of the earlier build; the schema is 69. Moves:
  `hmm.filtered_state*`, `hmm.predicted_state*`, `hmm.loglik`, `hmm.state`,
  `hmm.coef`.
- `lasso` writes each solve's correlation matrix over the one its thread's
  last solve left, where every solve made and zeroed a new one (2 MB at 500
  features): 0.97 of the time a row at 500 features on arm64 (Apple M4 Pro,
  both function layouts), level at 20 and 200. A thread keeps one matrix of
  up to 4 MiB (724 features); a wider one is made and dropped as before.
  Every output is unchanged to the bit.
- A Cholesky factorization of 13 to 64 features is computed by a loop of
  our own, a column at a time, where it went through faer's call: the
  same products in the same order, so every factor is faer's to the bit,
  without faer's dispatch and scratch. A column's rows are taken in vector
  lanes, up to 32 rows held in registers across every earlier column, on
  x86-64 with AVX2 and on arm64 from 16 features; on arm64 below 16, eight
  rows at a time. On arm64 (Apple M4 Pro, both function layouts, each
  against the build before these changes) a row takes 0.91 to 0.93 of the
  time at 13 and 16 features in `hmm` (two states, full covariance), 0.82
  to 0.83 at 20 and 32; `ew_class` full 0.94 to 0.95 at 13 and 0.88 at 20;
  `bocpd` with a full covariance 0.96 at 16 (`ew_cov`'s `mahal` below,
  with its working space). Every other model that factorizes a matrix of
  that size (`ewridge`, `deco` and the rest) takes the same loop,
  unmeasured here. Up to 12 features nothing changes, and an x86-64 CPU
  with AVX2 keeps faer's call from 9 to 12. Every output is unchanged to
  the bit.
- `ew_cov`'s `mahal` factorizes and solves in a working space its thread
  keeps, written over from row to row, where each row made a new matrix
  for the factor, another for the solve and two lists. On arm64 (Apple M4
  Pro, both function layouts) a row takes 0.35 to 0.42 of the time at 2 and
  4 features, 0.60 to 0.66 at 6 and 8, 0.90 at 20 and 0.92 at 32, and the
  same time at 10 to 16, where the factorization is most of a row; with
  the factorization's loop above as well, 0.65 to 0.66 at 13 and 32
  features and 0.70 at 16. The space is one factor a thread, of the order
  it last read, not one a model, so a bank of many groups holds no more
  memory. Every output is unchanged to the bit.

## [2.0.0] — 2026-11-19

### Changed (breaking)

Code that ran on 1.6.0 must change for these: the package's name, its
imports, the frame namespace, two warning classes, the environment
variables and the command. The models, their parameters, defaults and
output fields, the TOML keys, the command line's flags and the state file
format are unchanged. `docs/VERSIONS.md`, *The 2.0 rename*, has the table
of old and new names.

- **The package is renamed rheon** (task 395). The
  distribution is `rheon`, installed with Polars as
  `pip install "rheon[polars]"`; the build for every x86-64 CPU is
  `rheon-compat` (was `polars-online-compat`), and the NumPy extra is
  `rheon[numpy]`. The repository is `github.com/rheon-dev/rheon`, the API
  reference `rheon-dev.github.io/rheon`, and every link a message prints
  points there.
- **The import is `from rheon import polars as rp`**, where it was
  `import polars_online as po`. `rheon` holds the names that need no Polars
  and imports without it: `rheon.spec`, `rheon.target`, `Target`,
  `FormulaTarget`, `ArrowStruct`, the error classes, `RheonWarning`,
  `RheonDeprecationWarning`, `ReadinessWarning`, `UnstableWarning`,
  `rheon.gram`, `rheon.corr`, `schema_version()`, `native_version()` and
  `thread_pool_size()`. `rheon.polars` re-exports each of them and adds
  `ModelBank`, `fit_predict`, `predict`, `unnest`, the window operators
  (`ewm_mean` and the rest) and `increment`, the modules `eval`, `ops`,
  `stream` and `sim`, and `ConsumedSourceWarning` and
  `OrderNotGuaranteedWarning`. Without Polars, `from rheon import polars`
  raises an `ImportError` that names the extra.
- **Polars is an extra.** `pip install rheon` installs no Polars, and
  `rheon[polars]` installs `polars>=1.37.0,<3`, the range 1.6.0 required.
- **The frame namespace is `.rheon`** (`lf.rheon.fit_predict`,
  `df.rheon.with_windows`), registered when `rheon.polars` is imported. Its
  classes are `LazyFrameRheonNamespace` and `DataFrameRheonNamespace`. No
  `.online` is registered.
- **`PolarsOnlineWarning` and `PolarsOnlineDeprecationWarning` are
  `RheonWarning` and `RheonDeprecationWarning`**, with no alias under the
  old names. A filter on the old class names fails at its lookup.
- **The environment variables are `RHEON_MAX_THREADS`, `RHEON_TIMING`,
  `RHEON_WARN_UNSTABLE` and `RHEON_SKIP_CPU_CHECK`.** The old
  `POLARS_ONLINE_` names are still read, with a warning (Compatibility).
- **The command is `rheon`**, where it was `polars-online`, with the same
  flags, TOML keys, exit status and files. Its messages start `rheon:`.
- **`rp.ColumnNotFoundError`, `rp.OutputColumnNotFoundError` and
  `rp.UnstableWarning` keep Polars' classes as parents, and `rheon`'s
  classes of the same names have none.** Each `rp.` class is a subclass of
  the `rheon` one, and once `rheon.polars` is imported the library raises
  the `rp.` class, so a handler for Polars' `ColumnNotFoundError` catches
  what it caught in 1.6.0.
- The Rust crates are `rheon-core`, `rheon-polars`, `rheon-cli`,
  `rheon-py` and `rheon-bench` (were `online-*`), and the native module is
  `rheon._rheon`. None is published, and none is part of the API.

### Removed

- **`po.gbdt` is no longer public.** It was an internal helper for building
  XGBoost and LightGBM training inputs and never a stable interface, so 2.0
  keeps it out of the public names, where it can change without a major
  release (task 470).

- **Every deprecated forward of the 1.x series** (task 395, C0; the user,
  2026-11-19: "No keeping 1.x deprecations"). The names renamed since
  2026-10-11 were read under their old spelling with a
  `PolarsOnlineDeprecationWarning`. Each is now refused, and the error names
  the current spelling: a spec builder's keyword, a spec dict's key and a
  TOML file's key (`kmeans`' and `hmm`'s `k` and `seed_rule`, `covariance`,
  `window_every`, `max_rows_between_pca`, `lasso_path`, `bocpd`'s
  `emission` and `prior_*`, `corrchange`'s `span_rows` and `reset_on_flag`),
  and the words `"kmeanspp"`, `"shared"` and `"diagonal"`. The tables behind
  them, `_DEPRECATED`, `_DEPRECATED_IN` and `_DEPRECATED_WORDS_IN` in
  Python and `DEPRECATED`, `DEPRECATED_IN`, `DEPRECATED_WORDS_IN` and
  `forward_deprecated*` in `online-polars`, are gone, as is the command
  line's forwarding of a TOML config. Also refused, naming the replacement:
  `po.rewm_mean`, `po.rewm_sum` and `po.rewm_rate`; `po.corr.matrix`;
  `ModelBank.to_json` and `save_json`; `ModelBank.save(path=)` and
  `load(path=)`; the calls `bank.rows_fed()` and `bank.output_fields()`;
  `closed_groups` and `chunk_size` given by position to `fit` and
  `fit_predict_batches`; `po.eval`'s `spec_name` and `spec_names`, and a
  name beside `spec=`; `po.gram.subset(cols=)`, `lars_path`'s and
  `lars_paths`' `max_steps` and a `max_steps` in `solve_subsets`' `path`;
  `cross_centred` in `po.gram.from_row`. Two that were accepted and ignored
  are refused: a number or a duration as `po.stream.with_windows`'
  `session_gap`, and `theta` beside `preavg_rows` in `po.spec.rcov`, on every
  surface: the builder, a spec dict and a TOML file refuse `theta`, and the
  extension refuses a numeric `session_gap` in a windows call. A windows
  state saved with a number still loads under the call without one, and a
  spec's own `session_gap` is unchanged.
  `po.WrongTypeError`, `po.RefusedValueError` and
  `po.OutputColumnNotFoundError` lose their second parent: they are a
  `TypeError`, a `ValueError` and a `ColumnNotFoundError` only. No state
  layout changes, and no output of a call that uses the current names moves.

### Compatibility

- **A state file 1.x saved loads in 2.0 and goes on as it would in 1.6.0.**
  The rename keeps the file's format, its schema version (67), the bank's
  magic bytes and `ModelState`'s tags, so no loader is needed. A window
  run's state loads into `lf.rheon.with_windows(load_state=...)` the same
  way. `scripts/compare_release.py` against 1.6.0, on the current names:
  1,296 fields of 74 specs, identical to the bit.
- **The thin `polars-online` 2.0.0 keeps a 1.x program's imports working on
  rheon.** It holds no models, depends on `rheon[polars]>=2.0.0,<3`, and
  `polars-online-compat` 2.0.0 forwards to `rheon-compat` the same way.
  `import polars_online` gives `rheon.polars` with one `DeprecationWarning`
  a process, and `.online` gives one more the first time it is used. The
  warning classes are renamed, with no alias under the old names, so a filter
  on `PolarsOnlineWarning` fails through it too, and a name 2.0 removes is
  refused through it as well.
- **For users of rheon 1.5.0**, an earlier forwarder that pinned
  polars-online 1.5.0 (`import rheon.polars as po`, with `.online` and the
  `PolarsOnline*` warnings): `pip install -U rheon` gives 2.0.0, where
  `.online` and those warning names are gone. `docs/VERSIONS.md` names the
  changes.
- **A 1.x pickle loads with the thin package installed.** It maps
  `polars_online._bank` to `rheon.polars._bank` and
  `polars_online._polars_online` to `rheon._rheon` in `sys.modules`, so the
  pickle's class paths resolve to rheon's and the bank goes on as rheon's.
  Without it, unpickling raises `ModuleNotFoundError`: save the bank under
  1.x with `bank.save(...)` and load the file with `rp.ModelBank.load`.
- **The old environment names are read while the new ones are unset.**
  `POLARS_ONLINE_MAX_THREADS`, `POLARS_ONLINE_TIMING`,
  `POLARS_ONLINE_WARN_UNSTABLE` and `POLARS_ONLINE_SKIP_CPU_CHECK` each give
  one `RheonDeprecationWarning` at `import rheon`, and the command line
  prints one notice for each when it starts. An empty value counts as set,
  and when both names are set the new one wins and nothing is said. The old
  names are read until the next major release. `ONLINE_TIMING`, the name
  before 1.0, still turns nothing on, and gets one notice that names
  `RHEON_TIMING`.

## [1.6.0] — 2026-11-18

### Changed

- `po.ewm_sum` (and its look-ahead form) gives 0.0, not null, for a window
  that holds no row with a value, as Polars 2.0's `rolling_sum_by` does: a
  sum of nothing is zero. That is the window of a row under `closed="left"`
  or `"none"` with no row before it in range, a window of only nulls, the
  first row of a stream or stretch, a look-ahead window closed with nothing
  in it, and a cut window kept with `partial="keep"` that saw nothing. The
  parameter behind it is Polars' `min_samples`, which a sum now takes from 0
  (its default, as in Polars) where it took 1 and up: a window with fewer
  rows with a value than `min_samples` is null as before, so
  `min_samples=1` restores the null. Windows that are still open when the
  input ends, a cut window under `partial="null"` and a window after a reset
  stay null. The other operators need a value to say anything and still take
  `min_samples` from 1. A ratio of two sums over a window with no such row,
  such as one side's VWAP, is now 0.0 over 0.0, NaN, where it was null over
  null (the models read NaN as missing, as they read null); `min_samples=1`
  in both sums keeps the null, as the documented recipes now say. No saved
  layout changes, but a state saved by an earlier version under a `po.ewm_sum`
  with the default is the call with `min_samples=1`: `load_state` refuses it
  as another call unless the expression says `min_samples=1`, which resumes
  it with its nulls.
- `break_wald` (`emit_breaks`) forms the variance of the two fits'
  difference from the difference of their inverse Grams, `D = A_f - A_s`, as
  `D H_ff D' + A_s E_2 A_s + C + C'` with `C = D (H_ff - H_fs) A_s` and
  `E_2 = H_ff + H_ss - H_fs - H_fs'`, where it summed four terms that are 500
  times the variance or more over the first rows past the `2k` wait and cancel
  to it. The matrix is the same and each term is its size, so the distance is
  nearer the exact one: against the exact distance of the same sums (to a
  thousand bits), the 12 rows that moved most among 14,000 at 32 coefficients
  have a relative error whose geometric mean falls from 1.4e-5 to 2.3e-7 and
  whose largest falls from 2.5e-4 to 1.6e-5, and ordinary rows' from 3.4e-11
  to 2.7e-12 (after a long gap, and at 2 coefficients, it gains little). The
  products also run through faer's matrix multiply from 22 coefficients, which
  adds in blocks and fuses where the machine does, so from there the last
  digits depend on the platform's kernel. So `break_wald` moves at every
  order, and no other output does: over 42 cases (1 to 200 features, 1 to
  1,000 groups, a million rows, nulls, gaps, a save and load) the relative
  movement is at most 1.8e-11 to 6.8e-5 on one group of 10,000 rows to a
  million (k 4 to 200), a median of 5e-16 to 1.4e-13 over the rows, and up
  to 7.7e-4 on the first rows past the wait of 1,000 young groups, where the
  old form's own error is of that size; no `break_wald` threshold at `chi2(k+1)`'s 0.9,
  0.99, 0.999 and 0.9999 values, no `zscore`, `drift`, `cusum` or `cusum_sq`
  decision flips, and no value turns to or from null. Over designs whose
  features are collinear the old and new forms refuse different rows, each
  where its rounding breaks the factorization of a nearly singular variance,
  about as often one way as the other. A state saved by an earlier build
  continues to the bit except for the `break_wald` it emits and keeps for its
  last row.
- `lasso`: `solve_failures` no longer counts a coordinate descent that runs
  out of `max_iter` sweeps while the fit has too few effective rows for its
  features to settle in that many sweeps on any data (below about 2.3 rows
  a feature at the defaults of 100 sweeps and `tol` 1e-10) and its rows are
  still growing toward that many. The bound comes from the smallest
  eigenvalue that many rows can give, not from a measured data set. Under a
  decay the effective rows settle at about `(1 + lam) / (1 - lam)` however
  long the stream, read from the Gram itself; a stream that settles below the
  bound (50 features at a half-life of 30 rows settle near 87 against about
  115) is never out of its warm-up, and every cap hit on it is counted from
  its first row. So are the cap hits of the rebuild after a clock gap of many
  half-lives, whose Gram has forgotten its age. A `window`'s fit is excused by
  its rows alone, as before. A wide `lasso` no longer warns from its first rows when its
  rows can reach the bound; the fit is still where the descent stopped,
  predictions and coefficients are unchanged, and a descent that runs out
  past that point is counted as before. A state saved by an earlier build
  continues to the bit except for this count.
- `bocpd` with `covariance_type="diag"` and two features or more takes each
  row's log density from fewer logarithms, so its outputs differ from the
  last release's by rounding. It adds the features' `ln ψₙ` and
  `ln(1 + z²/νₙ)` as the logs of products of blocks of 8 values (one
  logarithm for the block, or one each where a product would leave the range
  of normal doubles) and holds `ln(π(κₙ+1)/κₙ)` once for each run length. The
  forms are equal in exact arithmetic; the second term's weight `(νₙ+1)/2`
  scales the rounding. On 16 streams of 2 to 200 features, 1 to 10,000
  groups and up to a million rows, the predictions moved at most 2.0e-6
  relative (on a changepoint row; 99.9% of values within 5e-10, the median
  within 6e-14), `loglik` at most 2.0e-10, `p_change` and `run_mean` at most
  9.3e-10, and with `robust_beta` the predictions at most 1.1e-7. No
  `run_mode`, `weight_sum` or withheld reason changed, and no row crossed
  `p_change` 0.5 or 0.1. A state saved by an earlier build loads and
  continues under the new arithmetic, not to the bit, and the state it
  saves is not the earlier build's. One feature, `covariance_type="full"`
  and every other model are unchanged to the bit.

- The window operators' `ewm_mean`, `ewm_std` and `ewm_var` (and a windowed
  mean or variance) move in the last digits where a row's gap is a hundredth
  of a half-life or more: a row's held mass now comes from the same `2^-x` as
  its discount, one `exp2` where it was an `exp2` and an `exp_m1`. Outputs
  move by at most about 1e-13 relative (a median of a few ulps over the rows
  that move, and the same accuracy against the exact value), where a gap is
  below a hundredth of a half-life they are as they were, and `ewm_sum`,
  `ewm_rate` and `ewm_quantile` do not move. A window run's state saved by an
  earlier build loads and re-saves the same bytes and continues within that
  bound, not to the bit.

- `corrchange(kind="window")` draws the swaps of its permutation critical
  value with an unbiased multiply-shift reduction (Lemire's) where it took a
  remainder, so **a given `seed` gives other critical values than earlier
  releases**: the generator is the same and is called once a draw, but each
  swap lands elsewhere. The distribution of the critical value over seeds is
  the same (two-sample Kolmogorov-Smirnov distance at most 0.044 over windows
  of 20, 100 and 400 rows, 2,000 seeds and 8 pools of rows each), and a
  given seed's value moves by a median of 4% (99th percentile 16%, at most
  32% in 16,000 draws per window). The test's size and power are the same:
  over 3,000 streams of 3,000 rows at a window of 100, the per-row flag rate
  is 0.0511 against 0.0512 under no change and 0.0935 against 0.0933 after a
  change in correlation, and the delay to the first flag after the change has
  the same median (33 rows). About 1.6% of rows carry another `flag` than an
  earlier release gave in the same stream, and no stream changes whether it
  ever flags. A window-kind state saved by an earlier release loads and
  continues to the bit until its next redraw of the critical value, then
  takes the new draws; the `"monitor"` and `"sequential"` kinds draw nothing
  and are unchanged.
- **The x86-64 wheels of `polars-online` need a CPU with AVX2 and FMA, and a
  second package, `polars-online-compat`, is the same source for every x86-64
  CPU.** The Linux (glibc and musl), Windows and macOS Intel wheels are built
  for the 14 features of Polars' default runtime (`sse3`, `ssse3`, `sse4.1`,
  `sse4.2`, `popcnt`, `cmpxchg16b`, `avx`, `avx2`, `fma`, `bmi1`, `bmi2`,
  `lzcnt`, `pclmulqdq`, `movbe`: x86-64-v3 less `f16c` and `xsave` and plus
  `pclmulqdq`), which Intel's Haswell (2013) and AMD's Excavator (2015) and Zen
  have, and which some low-end Intel parts and some virtual machines lack.
  `import polars_online` now reads the CPU's features before the extension
  module loads and, if one is missing, warns (a `RuntimeWarning`) which one,
  and to install `polars-online-compat`, where it used to be an illegal
  instruction at the first model that ran; `POLARS_ONLINE_SKIP_CPU_CHECK`
  skips the check. `polars-online-compat` is built from the same source at the
  same version as today's x86-64 wheels (baseline x86-64, no check), is
  imported as `polars_online`, and has wheels for every platform
  `polars-online` has, ARM ones included. The two packages conflict: uninstall
  one before installing the other. The ARM wheels, the source distribution
  (built for baseline x86-64) and the command-line binaries are unchanged;
  outputs and saved states are unchanged to the bit (see *Performance*).

### Fixed

- A bank running on two or more threads with two or more groups no longer
  panics ("RefCell already borrowed") with `emit_robust_se` or the breaks
  Wald distance at 256 or more coefficients, or with the specification tests
  (Breusch-Pagan and RESET with Newey-West lags) at 256 or more features: each
  held a per-thread scratch buffer across a parallel solve, and a job taken
  up on the same thread borrowed it again. Outputs unchanged to the bit.
- A call small enough to run on the calling thread keeps a model with 256 or
  more targets on that thread, as `threads=` asks, where its solves went to
  rayon's global pool (and could wait on it when that pool was busy). Outputs
  unchanged to the bit.
- A save that met a full disk or a permission error after a retried
  interruption reports that error, not `Interrupted`.
- A window operator's mean or variance whose only valued row was exactly one
  window old (under `closed="left"` or `"both"` looking back, `"right"` or
  `"both"` with `reverse=True`) gave that row's value or null by a rounding
  in the clock, depending on where the stream's stretch began: with
  `t = [0, 400, 1500, 1501] ms`, `x = [null, 5, null, null]`,
  `window_size="1100ms"` and `closed="both"`, row 3 was null, and `5.0` when
  the first row was at 3 ms. The row counts for `min_samples` and weighs
  nothing, so the mean is now null whatever the stretch's start, and
  `ewm_var(bias=True)` is null rather than 0.0. Where another value sat in the
  window the edge row's mass was about 1e-17 of the window's and is now 0,
  which moves the last bits of those means and variances. An integer clock
  and a row-count clock were exact already; a clock of floats had the same
  rounding. `ewm_var` and `ewm_std` are documented as Polars'
  `ewm_var(adjust=False)` only on an input with no nulls: with a null they
  follow `ewm_mean_by`, which holds the last value across the null's longer
  step.
- An `OSError` from `ModelBank.save`, `RefreshTime.save`, `Windows.save` or
  a `closed_groups` write now carries `errno`, `strerror` and `filename`, as
  one from Python's own `open` does, so `except OSError as e: e.errno ==
  errno.ENOENT` works; its text now reads `[Errno 2] No such file or
  directory: 'path'`. A save to a path with no file name names the path
  once in its message, as does the command line's.
- A bank with formula targets no longer aborts with a stack overflow in one
  of its threads when a chunk holds many groups (a few hundred in a debug
  build, a few thousand in a release build). Each of the bank's threads now
  takes the chunk's groups one at a time, rather than starting another
  group's work while it waits on Polars, so the stack it uses no longer
  grows with the groups. This came with the faster formula targets below,
  which no release has shipped.
- An I/O error raised while a save writes keeps its class and its errno
  (a `PermissionError` stays one).

### Performance

- `rls` keeps its square-root factor as the packed upper triangle it reads
  (it held the full `k x k` square): half the memory a model, 1.72 GB in
  place of 3.36 GB for 10,000 groups at 200 coefficients. The fold and the
  back-substitution walk each packed row by a slice taken once, so they run
  no more instructions than before. On x86-64 (an Intel Xeon, Callgrind) a row
  costs 5% to 11% fewer instructions at 4 to 200 coefficients, 6.1% at 21.
  Over 10,000 groups it is 1.58 times as fast at 40 coefficients and 1.34 at
  200, and within the run-to-run spread at 4 to 20. On arm64 it is 1.17 times
  as fast at 200 coefficients on one group. The file keeps the square, so a
  saved state is the same bytes, and every output is unchanged to the bit.
- On Windows the command line binary returns freed memory to the system at
  once (mimalloc's purge delay set to 0; the `MIMALLOC_PURGE_DELAY`
  environment variable still overrides it). Its committed memory over 3 to 24
  million rows is about 5% lower (0.63 to 0.69 GB, from 0.67 to 0.73 GB) at the
  same CPU time, measured on GitHub's 4-core Windows runner.
- A bank keeps the buffers of a run of up to 4 MiB between chunks (it
  kept those of up to 64 KiB), so the small tasks of a bank of many groups
  fill them again where they were allocated and freed. On arm64 (Apple M4
  Pro, through the wheel with jemalloc) an `ew_cov` at 100 groups takes 0.945
  of the time and the other cases 0.99 to 1.00, with the same peak memory; on
  x86-64 (a Linux VM, both function layouts) the time differs from before by
  no more than a repeated identical build does, and the peak memory is
  within 2%. The output is unchanged.

- `corrchange(kind="window")`'s permutation redraw is 2 to 6% faster on
  arm64 (Apple M4 Pro): the multiply-shift reduction above replaces a 64-bit
  division on each draw. A stream of rows at a window of 20 takes 0.95 of
  its time, 100 rows 0.96 (0.94 with every function aligned to 64 bytes),
  1,000 rows 0.96 to 0.97, and 2,500 rows 1.00 (few redraws in the
  stream); a second copy of the old binary run in the same rounds read
  within 0.3% of the first in the default layout and within 2.7% in the
  aligned one (the timer's resolution is 0.1 ms). An earlier measurement on an Intel Xeon (x86-64) read 0.87 to 0.89 of the
  time.
- The break-detection Wald distance (`emit_breaks`) forms the difference's
  variance from `D = A_f - A_s` (see Changed) as three full products and
  three on and below or on and above the diagonal, where it formed six full
  ones, of which the factorization read half; it picks the sums it differences
  in one pass, keeps one more buffer a thread (one `k x k` matrix of the
  orders under 64, 32 KB at most) and no longer allocates. From 22
  coefficients the three full products run through faer's matrix multiply.
  On arm64 one distance takes 0.91-0.99 of the time at 1 to 4 coefficients,
  0.91-0.97 at 5 to 16, 0.86-0.92 at 20 to 24, 0.83-0.85 at 32, 0.77-0.83 at
  48 to 64, 0.73-0.76 at 100 to 150 and 0.70-0.73 at 200, with and without an
  intercept, in the default layout and with functions aligned to 64 bytes
  alike (every order from 1 to 24 and 11 more to 200, the minimum of 9
  interleaved rounds; an identical build timed beside it reads 0.975-1.029,
  and no order is slower than before); a run of one group through the
  bank (4 threads, 5 ABBA rounds) takes 0.98 at 4 features, 0.90 at 20, 0.88
  at 32, 0.81 at 64 and 0.71 at 200 of its time (the same wheel against
  itself 1.00 at each). On x86-64 (an Intel Xeon, 9 interleaved
  rounds against an identical build) one distance takes 0.98 of the time at
  8 coefficients, 0.96 at 12, 0.93 at 16, 0.88 at 22, 0.72 at 32, 0.67 at 48
  and 64, 0.73 at 100 and 0.60 at 200, and 1 and 4 coefficients are within
  the identical build's spread; handing the products to faer from 32
  instead of 22 was 5-25% slower there at 22 to 31.

- The window operators take a row's held mass from the discount's own `exp2`
  from a hundredth of a half-life up, so a row's step and its mass cost one
  `exp2` between them. On arm64 a window operator on an irregular clock runs
  0.80 of the time with one operator (a float clock the same), 0.89 with four
  and 0.90 at 100 keys, and 0.97-0.99 with a window of 60 s or at 10,000 keys;
  a regular clock, where one `exp2` served already, is unchanged, and so are
  gaps below a hundredth of a half-life (within 4% either way). On x86 the time
  is 0.83-0.96 of before. An identical build timed beside them moved -2% to +1%.
- `bocpd` with `covariance_type="diag"` and two features or more takes fewer
  logarithms a row (see *Changed*: one for each block of 8 features and one
  held for each run length, where it took two for each feature of each run).
  On arm64 (measured) the bank takes 0.91 of the time at 2 features, 0.78 at
  4, 0.66 at 8, 0.51 at 20 and 0.53 at 200; with 100 groups at 4 features
  0.86, with 10,000 groups 0.95; with pruning off at 4 features 0.79 and at
  20 0.62. On x86-64 (the same change timed earlier on a Linux VM) 0.71 at 4
  features, 0.62 at 20 and 0.69 at 200. One feature is unchanged (a
  repeated identical build differs by up to 2% here), and so is
  `covariance_type="full"`.
- A model that factorizes a matrix of 12 or fewer features each row (`hmm`,
  `ew_class`, `ewridge`, `deco` and others that solve through the same
  factor) skips faer's scratch and dispatch for the small Cholesky factor,
  and for the triangular solves of 4 or fewer: the same arithmetic in the
  same order, written out, so every output and saved state is unchanged to
  the bit. `hmm` at 4 features and 2 states takes 0.86 of the time on arm64
  (358 to 308 ns a row); the factor alone at orders 4 to 12 takes 0.55 to
  0.77 of the time, and at 13 and above is unchanged. On an x86-64 CPU with
  AVX2 (detected when the library runs) the own loop is used to order 8 only,
  since faer's AVX2 kernel is faster from order 11 (built for `x86-64-v3`, the
  loop takes 0.65 to 0.89 of faer's time at orders 1 to 8, 0.99 to 1.00 at 9
  and 10, 1.11 and 1.14 at 11 and 12); in the default build it wins at every
  order to 12 (0.63 to 0.975). On x86-64, `hmm` takes
  0.843 of the time in the default build and 0.898 built for
  `x86-64-v3` (instructions down 16.0% and 12.5%); this also removes most of the
  slowdown `hmm` had under `x86-64-v3`. A CPU without AVX2 or FMA keeps
  faer's unfused arithmetic there too.
- `ew_class` with diagonal covariance keeps each class's sum of the log
  variances between that class's rows instead of taking a logarithm per
  feature per class on every row: a class's variances and ridge move only
  when it learns a row. At 20 features and 10 classes the bank takes about
  0.67 of the time, at 3 classes 0.87, at 2 classes 0.95 (on arm64); with
  100 groups the gain is 1% to 8%. Under a `window` the sum is not kept. Outputs and
  saved states unchanged to the bit.
- `emit_breaks` is about 1.75 times as fast at 4 and 20 features, and the
  model-selection highlight 1.8 times as fast at a million rows: the break
  test's Wald distance no longer allocates, keeps its factors, and forms
  its matrix products in registers. Outputs unchanged to the bit.
- `hmm` and `ew_class` with full covariance factorize each state or class
  straight from its packed co-moment triangle instead of laying a square
  out first: `hmm` at 20 features 7.8% faster per row on arm64, now faster
  than 1.4.0; `ew_class` at 20 features and 3 classes 5.8% faster. Outputs
  and saved states unchanged to the bit.
- Saving a bank no longer copies its state before encoding it: the memory
  a save adds above the bank falls from about the file's size to almost
  nothing, and a save of 10,000 `ewridge` groups at 20 features is twice
  as fast. Loading holds one copy of each group's state, not two (peak
  3.3 times the file, now 2.4). A held row's record under an `embargo` or
  `label_clock` is allocated once (about 5% faster for `ewridge` with an
  embargo and conformal intervals). Saved bytes unchanged.
- `bocpd` holds each run's gamma terms (and under `covariance_type`
  `"gaussian"`, `ln(dof·π)`) in a table with no collisions, and its
  hazard's logarithms by the hazard: 1.04 times as fast at the default
  pruning (4 features, diagonal), up to 1.24 times with `prune_below=0`.
  Outputs and saved states unchanged to the bit.
- A bank with formula targets resolves a chunk's groups on its pool's
  threads, and a formula that is a window operator over a column no longer
  plans a Polars query per group per chunk: 2.7 times as fast at 10 groups
  and 2.8 times at 1,000 (a million rows), up to 12 times with many groups
  in small chunks, and a single group's pass about 8% faster. Outputs
  unchanged to the bit.
- `emit_specification` costs about half as much a row once past its
  readiness gate (20 features: 3.06 to 1.64 µs a row, 27.0 to 12.9 µs under
  a horizon), and `emit_robust_se` 22% less (0.68 to 0.53 µs, 1.28 times as
  fast; 3.8 to 1.3 µs, about a third of the time, under a horizon).
  The statistics are read in buffers kept between rows, and the robust
  covariance's row folds its decay and its term in one pass. Outputs and
  saved states unchanged to the bit.
- A one-row `ModelBank.fit_predict` or `predict` call costs about a fifth
  less on the Python side (55 to 43 µs): the output columns are appended
  to the frame directly rather than through a query, and a frame check and
  an import that ran on every call now run only when needed. Outputs
  unchanged.
- `lasso` with 64 or more features sums only the nonzero coefficients in
  each coordinate-descent sweep, in the same order: 1.4 times as fast at
  200 features and 1.8 times at 500 with 3 to 10 penalties, 3 to 5 times
  with one. Outputs unchanged to the bit.
- The window operators (`with_windows`, `po.ewm_*`, rolling) cost 30-45%
  less a row on one thread: the stream's and each group's clock step in
  place rather than through copies, a datetime or row-count clock takes the
  float clock's direct step, and the gap and stamp tests compare integers
  rather than converting each step to seconds. Over 4 million rows a
  datetime `ewm_mean` is 1.85 times as fast, four operators 1.58 times,
  with a 60-second `window_size` 1.47 times. Outputs and saved states
  unchanged to the bit.
- `rcov` is up to 3.8 times as fast a row at 4 features and 1.5 times at
  20: its lagged-product update unrolls for the common feature counts.
  Outputs and saved state unchanged to the bit.
- A formula target whose inputs are computed (`ewm_sum(y * x)`) or whose
  formula does arithmetic around its operators (`ewm_mean(y) - y`, a cast,
  two operators combined) is evaluated once a chunk for all groups rather
  than once a group: 1,000 groups in 2,000-row chunks run 3.8 to 4.2 times
  as fast (1.8 times with a cast), and a group's rows are taken without
  waiting on Polars' threads. Outputs and saved states unchanged to the
  bit.
- `corrchange(kind="window")` redraws its permutation critical value about
  2.1 times as fast (a 500-row window over 4 columns with 200 draws: 15.6 to
  7.3 µs a row, averaged over a redraw every 100 rows): it reads the pooled
  rows from one flat copy and sums each window in unrolled loops up to 8
  columns, with the same random draws in the same order. Outputs and saved
  state unchanged to the bit.
- A call too small to gain from threads runs on the calling thread rather
  than being handed to the bank's thread pool: a one-row
  `ModelBank.fit_predict` takes 24 µs instead of 37, and a three-spec bank's
  one-row call 49 µs instead of 82; a large call is unchanged. Outputs
  unchanged to the bit.
- A bank with formula targets that can refuse a chunk (a cast, for one)
  copied every group's window state before each chunk; it now copies only
  the chunk's groups, and a spec's groups share one copy of its
  definitions: 1,000 groups in 2,000-row chunks run 1.8 times as fast with
  a cast, and each group's window state takes 15 to 25 KB less memory.
  Outputs and saved states unchanged to the bit.
- A formula target whose window operators read an increment (a column's
  step against its previous row: a difference, a rate over the clock)
  evaluates the increments' inputs and the operator inputs that read them
  once a chunk for all groups, rather than twice a group: 1,000 groups in
  2,000-row chunks run 1.8 to 2.6 times as fast, 100 groups 1.2 to 1.6
  times, one group level. Outputs and saved states unchanged to the bit.
- The window operators keep the last decay factor and the last two masses
  they computed, keyed by the exact bits of the time step, and answer a
  repeated step from them: a clock with a regular step costs 7 to 15% less
  a row, four operators with a `window_size` 15% less on an irregular
  clock, and an irregular clock without a window 1 to 4% less. Outputs
  unchanged to the bit.
- `lasso`'s coordinate descent takes each coordinate's terms from the
  coordinates before it off ahead of time, beside the previous
  coordinate's work, which halves the chain of dependent subtractions a
  sweep waits on; each sum takes the same subtractions in the same order.
  1.1 times as fast at 20 features, 1.4 at 100, 1.7 to 1.8 at 200 to 500
  (on arm64). Outputs and saved state unchanged to the bit.
- `ewridge`'s solves no longer allocate: the lists a solve formed and
  dropped (about 22 at five features) are kept and written over. `ewridge`
  at five features is 1.57 times as fast a row (1.2 at twenty), and a bank
  of 1,000 groups at five features twice as fast (on arm64). Outputs and
  saved state unchanged to the bit.
- `rls` keeps each rotation's working entry in a register, folds the
  decay into the rotations, and takes each coefficient's terms off as the
  coefficients arrive, with targets sharing each pass: 1.5 to 1.8 times as
  fast through `fit_predict` at 20 and 50 features (1.8 with 3 targets),
  on arm64.
  Outputs and saved state unchanged to the bit.
- `ew_cov`'s correlations, `lag_corr` and `partial_corr` divide two at a
  time (the zero-variance case is chosen after the division rather than
  branched around it): the 20-feature model 1.4 times as fast, 1.6 at 50,
  1.7 for `lag_corr` with 5 lags, about 1.2 through the bank (on arm64).
  Outputs unchanged to the bit.
- `kalman` forms `P z` as four independent sums at a time and updates
  each row of `P` along its own memory: 1.37 times as fast per row at 20
  features, 1.29 with a revert (on arm64). Outputs and saved state
  unchanged to the bit.
- `seqtest`, `kmeans` and `micro` choose with selects where they branched
  on data: `kmeans` 1.12 times as fast at k=4 and 1.15 at k=20, `micro`
  1.12, `seqtest` 1.06 (on arm64). Outputs and saved state unchanged to the
  bit.
- The bank's data summary copies a run of rows across its columns from
  runs of 8 rows rather than 32: `ew_cov` through the bank at 1,000 and
  10,000 groups about 5% faster on x86, level on arm64. Outputs and saved
  state unchanged to the bit.
- A grouped bank no longer allocates a list of rows and a key for each
  group of each chunk: a chunk's groups are one flat list of rows, and a
  group is looked up by its key's value. `seqtest` at 1,000 and 10,000
  groups makes 0.06 allocations a row rather than 0.57 and 2.06, and runs
  1.12 times as fast on arm64 (1.10 through the wheel); `ewridge` at five
  features 1.02-1.04 times and `ew_cov` 1.00-1.08 times at 1,000 groups.
  Outputs and saved state unchanged to the bit.
- The bank writes a run of an output column in one pass again: a run of
  16 or more processed, finite rows is one copy, and the column's unused
  tail is filled where it is completed rather than up front. A wide
  `ew_cov` row through the bank runs 25% fewer instructions (x86-64,
  Callgrind), and `ew_cov` at 1,000 and 10,000 groups is 3-12% faster on
  x86-64 and 6-13% faster on arm64. Outputs and saved state unchanged to
  the bit.
- Window operators: a rolling quantile on keys whose windows empty a side
  (a short window, 100 or 10,000 keys) runs 15-37% faster, an integer clock
  13-19% faster, and a window with one operator 5-6% faster (87 to 82 ns a
  row on arm64); the CI benchmark's window cases run 0.4-1.2% fewer
  instructions on x86-64. Outputs and saved state unchanged to the bit.
- Window operators: a rolling quantile reads an octave's buckets a row at a
  time and skips the empty ones, so it runs 10-47% faster (4,716 to 3,006
  instructions a row at 100 keys on arm64; 19% fewer on the CI benchmark's
  10,000-row window on x86-64), and a window fed in chunks of 100 rows no
  longer names its fields or slices its columns per chunk, so it runs
  13-26% faster. Outputs and saved state unchanged to the bit.
- Window operators: a chunk's formulas that are bare operators no longer
  run a lazy plan (a fixed cost of about 50 us a chunk), an input column
  without nulls is read where it lies, and an operator's values are handed
  to Polars as the list itself. The CI benchmark's window cases run 61-85%
  fewer instructions on x86-64; on arm64 one datetime operator goes from 26.6
  to 19.7 ns a row, 1,000-row chunks run 2.8 times as fast and 100-row chunks
  7.6 times, and through the wheel 1.10 times at the default chunk size.
  A windowed queue's turn-over and far-edge mass are cheaper (1.06-1.10
  times). Outputs and saved state unchanged to the bit.
- `corrchange` with `kind="window"` reads its permutation pool a row at a
  time and takes the means in the same loop nest as the moments: 10.6% fewer
  instructions on x86-64 and 16% fewer on arm64 for a windowed change test.
  Outputs and saved state unchanged to the bit.
- The window operators' block loop now also takes integer and row-count
  clocks, and rows that restart a group's windows: one operator over an
  integer clock runs 4 times as fast and over a row count 3.5 times (2.0-2.4
  and 1.1-1.6 times through the wheel), and restarts at 100 to 1,000 keys
  1.4-1.5 times. Outputs and saved state unchanged to the bit.
- The window operators run a plain stretch of one group's rows (stamps
  that step forward or tie, inside the gap cap and the session) through a
  block loop: `ewm_mean` 2.3 times as fast (64.7 to 28.5 ns a row), four
  operators 2.2 times, one key 1.8 times, with a `window_size` 1.1 to 1.2
  times. Outputs and saved state unchanged to the bit.
- The window operators read group and session columns from their values
  rather than casting them to text each chunk, and run interleaved groups
  through the same block loop: 100 keys 1.9 times as fast (96 to 50 ns a
  row), 10,000 keys up to 2.1 times, one key 1.45 times. Outputs and saved
  state unchanged to the bit.
- Forward windows (`reverse=True`) run through the window operators'
  block loop and keep their own cache of repeated decays: a forward
  `ewm_mean` 1.2 times as fast (125 to 104 ns a row), 1.34 times at 100
  keys, 1.21 at 10,000; backward windows unchanged. Outputs and saved
  state unchanged to the bit.
- `emit_breaks` forms its Wald products four rows at a time: 1.45 times as
  fast at 200 features, about 5% at 20. Outputs and saved state unchanged
  to the bit.
- `ewridge` writes its per-row shares and the predictions of rows it does
  not learn from into buffers the bank keeps: one allocation a row fewer;
  a held formula target 1.06 times as fast. Outputs and saved state
  unchanged to the bit.
- `bocpd` with the `gaussian` emission holds the empty run's Cholesky
  factor across rows while its prior is unchanged: 1.04-1.07 times as fast
  at 4 features, 1.22-1.24 at 20. Outputs and saved state unchanged to the
  bit.
- `rcov` and `corrchange`'s monitor keep the rows their rings let go and
  reuse them: `corrchange`'s monitor 1.25 times as fast, `rcov` 1.04, with
  near zero allocations a row. Outputs and saved state unchanged to the
  bit.
- `bocpd` at the default prune is about 5% faster (10% at one feature):
  it keeps the joint's log-sum-exp from the previous row's prune, and
  decides the prune without an `exp` where the answer cannot depend on it.
  Outputs and saved state unchanged to the bit.
- The bank's per-group cost fell: at 1,000 and 10,000 groups `seqtest`
  runs 1.09-1.11 times as fast, `ew_cov` 1.08 and `ewridge` 1.05-1.07,
  with 30-60% fewer allocations a row (row plans and buffers kept across
  chunks, one model's instance held inline, no NaN fill of columns every
  row writes). Ungrouped rows are unchanged. Outputs and saved state
  unchanged to the bit.
- `audit` on continuous columns is about 1.6 times as fast (1.54 through
  the bank at 20 columns): the digest's centroid join holds the centroid
  being grown in registers, and the counters' decrement pass runs once.
  Outputs and saved state unchanged to the bit.
- `corrchange(kind="window")`'s summaries at 1 to 8 columns are built at a
  fixed width: 1.16 times as fast on the benchmark case, up to 1.47 without
  a permutation redraw. Outputs and saved state unchanged to the bit.
- `audit`'s quantile digest sorts only the values buffered since its last
  fold and merges them into its sorted centroids, rather than re-sorting
  everything: about 5% faster over 20 columns. Outputs and saved state
  unchanged to the bit.
- The x86-64 wheels of `polars-online`, built for AVX2 and FMA, run several
  models faster than the baseline build. Measured on an Intel Xeon (a virtual
  machine) with one commit built both ways, nine rounds in each of two code
  layouts (as built, and with every function aligned to 64 bytes). The time of
  the benchmark bodies, the new wheels over the baseline: `ew_class` 0.85 and
  0.89, `hmm` at 20 features 0.86 and 0.92, `ewridge` at 200 features 0.86 and
  0.87 (at 20, 0.92 and 0.96), and `rcov` 0.92 and 0.90. `hmm` at 4 features,
  `bocpd`, `ew_cov` with lags, `ewridge` over 1,000 groups and the window
  operators are within the spread of two runs of one build (0.95 to 1.07), and
  no case is slower in both layouts. A build for x86-64-v3 ran a median 4.3%
  fewer instructions over the benchmark cases, from 39% fewer in `rcov` to 2.7%
  more in one case. The outputs and saved states of 18 cases match the baseline
  build's bit for bit, and the wheel is 0.16% larger. No AMD machine was
  measured. The Budgets run counts the baseline build, not these wheels.

### Tests and documents

- The timing tests of how the Python surfaces' cost grows with the specs
  hold it by three sizes (1, 4 and 16 times the smallest) and the ratio of
  the cost of the last increment to the first's, which is 4 for a cost
  linear in the specs whatever fixed cost a call pays, where the two-size
  ratio against 22.6 passed a cost quadratic in them from a fixed cost of
  5 specs. A reading under ten ticks of the clock's measured step fails by
  name, where a coarse clock (Windows' 15.6 ms CPU clock) divided by zero or
  passed on 0 against 0. Both checks are tested on busy loops of known cost
  and on a stepped clock.
- `bocpd`'s documentation says that one feature is the slow case: a row
  takes about 118 µs with one feature against 3.5 µs with two and 1.4 µs with
  four (60,000 independent standard normal rows, the defaults, one thread of an
  Apple M4 Pro), because a row's work is the number of live runs and with one
  feature the posterior stays spread over many run lengths. The default
  `prune_below` is not changed; a larger one or a smaller `max_run` brings a
  one-feature stream down, at the price of the runs it drops.
- The Rust oracle tests' allowance for the platform's `ln`, `exp`, `exp2`,
  `expm1` and `powf` is three ulps, up from two. Windows' `ucrtbase.dll`
  `expm1` was measured off by up to 3 ulps in 17.7% of calls (both builds of
  CI's Windows runners, 24 argument sets of 400,000 values against a
  correctly rounded reference), past the old bound. Apple's and glibc's stay
  within one ulp; the bounds on a library's output loosen, and none on the
  models' own rounding.

## [1.5.0] — 2026-11-10

### Added

- Every `po.eval` call that reads a bank's output (`metrics`, `sums`,
  `window_metrics`, `compare_specs`, `diebold_mariano`, `clark_west`,
  `seqtest`, `unpack`) now takes a `LazyFrame` as well as a `DataFrame`.
  Given a query, it reads it in one pass, a chunk at a time, so scoring a
  stream needs no loop over its chunks. Scoring a scan of a 20-slot output
  held about 200 MiB at 1, 4 and 16 million rows, where the collected
  frame's scores held 2.2 GiB at one million. The results are the frame's,
  within rounding. A call whose result has a row per row (`unpack`,
  `seqtest`, and the two tests with `half_life`) returns a `LazyFrame`. A
  query is refused as its frame would be, with the same message, before it
  runs.
- `conformal_rate="auto"`: under `embargo` or `label_clock`, the conformal
  interval's step is divided by the rows waiting for their labels:
  `0.05 / (1 + 0.1 · g · n̄)`, where `n̄` is the rows still waiting at each
  label's arrival, averaged over the model's half-life, and `g` is the
  density of `|Z|` at the asked quantile (0.21 for a 90% interval). With
  nothing waiting it is 0.05 to the bit. It keeps the interval from
  swinging under a long delay: on New York's 2013 flights under an 8-hour
  `embargo` (338 rows waiting) it held 90% at a half-width of 46.5 minutes,
  against the default's 189. The default stays 0.05. A state saved under it
  carries one more number per interval (schema 67).
- `po.eval.grid_search`, which scores every setting of a grid in one pass
  over a stream and chooses one from earlier rows only. It takes a spec, a
  list of specs, or a builder with a `param_grid` (scikit-learn's
  `ParameterGrid` order); cuts the rows as `TimeSeriesSplit(n_splits, gap)`;
  scores every setting on the rows they all predicted; and reports each
  setting's `mse` (or `loglik`, for `bocpd`, `hmm` and `deco`) with its
  `rank`, beside the error that choosing from the rows before each span
  earned, the number to report. Its first column, `kind`, says what each
  row is: `"candidate"`, `"selected"` or `"averaged"` (a spec's
  `emit_selected` or `emit_averaged` prediction, scored and never chosen),
  or `"choice"`. A stream whose first span leaves no row to choose from
  (too short for its spans, covered by `gap`, or inside a setting's
  warm-up) is refused with the rows it read and the remedy. Memory is the
  bank's state and one chunk (tasks 336 and 337).

- `label_clock=` on every spec, and the command line's key of the same
  name: a column of each row's label time, on the clock's type. Each row
  is scored where it sits, held until the first row whose clock reaches its
  label time, and learned at that time. Its label is scored against the
  prediction, interval and spread the row was served, so every residual
  diagnostic describes what was shown. A doubled stream scored them against
  a later prediction: its 90% interval covered 88.0% of the served delays
  on New York's 2013 flights while reporting 90.0%. `embargo=d` is the case
  `label_clock = clock + d`. `max_held_rows` and `held_overflow`
  (`"refuse"`, `"drop_oldest"`) bound the rows held, and `summary()` gains
  `labels_missing` and `labels_dropped`. Refused beside `embargo`, a
  window-expression target, `group_close`, a session column and
  `drift_action="reset"`, and for `holt`, `kalman`, `hmm` and `micro`
  (task 341).

- `po.gbdt.xgboost_matrix(base_margin=)` and
  `po.gbdt.lightgbm_dataset(init_score=)`: each row's margin, the raw score
  its prediction starts from, as a number per row or a `List`/`Array` of
  one per class. It is streamed with each batch through XGBoost's callback
  route and LightGBM's two-pass route, and the trees match each library's
  own in-memory route with the same margin. A validation set takes its own
  margin column. A null or non-finite margin, rows of differing widths, or
  a margin on only one of the training and validation sets is refused by
  name. A tree cannot predict outside the range it split on and a margin is
  added after it, so an online model's prediction as the margin carries a
  level the trees never saw. GBDT.md shows training trees around it and
  serving them with the margin added back: a model trained with a margin is
  off by the level when served without it, and neither library warns
  (task 343).

### Changed

- **A conformal interval is now `pred ± m · sigma`: the tracker keeps a
  multiplier of the residual spread rather than the radius itself.** `m`
  steps by `conformal_rate · (miss − α)` and starts at the Gaussian
  `Φ⁻¹(1 − α/2)` (1.645 at 90%) on the first row with a residual, so the
  interval narrows with `sigma` as the model learns, instead of stepping
  down from a width set by a barely trained model's first residuals. Under
  `label_clock` with labels 50 to 300 rows late, the radius started at five
  times its steady width and took about 7,000 rows to come down; the
  multiplier's interval covered 90.6% from row 1,000. Over 100 generated
  and flights streams at 90% (36 each at 50% and 99%), under `"auto"` the
  interval held its coverage within 0.005 and its width within 10% of the
  best fixed rate on 97, 36 and 34 streams, against 88, 36 and 27 before.
  Every conformal stream's `lo`, `hi` and `coverage` move. At the default
  0.05 with no delay the long-run coverage is the same and the start is
  shorter (over the first 10% of rows, mean half-width 1.84 against 2.91).
  Under a fixed rate the guarantee now holds the share of rows missed,
  weighted by `w/w̄`, to `α`; before, that share was weighted by `sigma`.
- **`conformal_rate="auto"` waits for its first interval until the targets
  it has seen outnumber the rows waiting for theirs.** With nothing waiting
  it starts on the first row, and is the fixed 0.05 to the bit.
- The inverse normal behind the start and `"auto"`'s gain reads its
  logarithm in basic arithmetic, so a coverage above 95.15% gives the same
  bits on every platform.
- A conformal tracker saved by 1.4.0 or earlier holds a radius. It loads,
  shows that radius on its next row, converts it there to a multiplier of
  that row's `sigma`, and goes on under the multiplier: its `lo`, `hi` and
  `coverage` from that row on are this release's; every other field goes
  on as before.
- `ewridge` under its default schedule (a finite half-life and no
  `solve_every`) no longer runs a solve that `max_rows_between_solves`
  brings due while its weight is more than about 1.4% below the floor, as
  it already ran none the weight brought due there: no row can read such a
  solve before the next one comes due. Every prediction, residual and
  spread is unchanged to the bit. Below the floor, `coef`, `support_coef`
  and `se_coef` are the last fit solved (null before the first), and
  `solve_failures` counts only the solves run. So
  `max_rows_between_solves=1` no longer keeps every solve below the floor;
  to keep them, give `min_weight=0` or `solve_every=0`. A given
  `solve_every`'s clock and row cap still run every solve they bring due.
- `po.eval.window_metrics` leaves a row whose clock is null out of every
  window, as Polars leaves a null key out of a group. Before, such rows were
  scored together in a row whose `window_start` was null.
- `po.eval.from_sums` gives null `r2`, `ic`, `mse` and `rmse`, as it gives
  `hit_rate`, for sums whose `w` is 0 (rows that all weigh 0). Before, these
  were NaN.
- `po.eval.merge_sums` returns the sums of a key found in only one part
  exactly as they were, a single frame included, sorted by the keys. Before,
  each mean was recomputed as `w * mean / w`, which moved about one mean in
  ten by its last bit.
- Every `po.corr` function that reads a Gram or a closed group's row now
  reads it without the intercept column, as `nearest` already did, and
  refuses a feature with no variance by name. Before, the intercept was a
  row and column of NaN: `shrink` returned NaN rows and an estimated
  intensity of 0, `spectral` and `absorption` raised numpy's `LinAlgError`,
  and `loss` gave NaN. `shrink`'s `x` now has one column per feature.
  `po.corr.matrix`, the deprecated name of `po.gram.correlation`, still
  includes the intercept.
- `po.corr.block_means` counts only the pairs behind each mean, so a NaN
  entry no longer adds to a count.
- `ModelBank.drop_groups("ab")` drops the group `"ab"`. A lone string is one
  key, as Polars reads a lone name where it takes a list, not the keys `"a"`
  and `"b"`.
- A column of a type its role cannot take, refused by the extension, now
  raises `po.WrongTypeError` (a `TypeError` and a `ValueError`) where it
  raised `ValueError`: a text target, feature, weight or clock; an `Int128`
  or time-of-day clock; a temporal column read as anything but the clock; a
  `label_clock` column whose type does not match the clock's; a key column
  with no text form; a group column `group_close="monotone"` cannot order;
  a window operator or increment input of the wrong type; and a `po.gbdt`
  column the libraries cannot read. Any `except ValueError` still catches
  them. The time-of-day clock refusal of `po.stream.embargo` and
  `po.eval.window_metrics` (once `ValueError`) and `window_metrics`'
  text-clock refusal (once `TypeError`) raise the same class, so every path
  that refuses one clock raises one class. Messages, and the command line's
  output and exit code, are unchanged, but for `po.stream.with_windows(like=...)`'s
  clash, which now begins `po.stream.with_windows:`.
- Refusals whose exception class did not fit their problem now raise one
  of three new classes, each inheriting from both the class the problem
  calls for and the class raised before, so existing `except` handlers keep
  working. `po.WrongTypeError` (a `TypeError` and a `ValueError`) is raised
  for a value or column of the wrong type: one spec or a str given to
  `ModelBank`, a `UInt128` column, a text clock or value in
  `po.stream.refresh_time`, a text or `Int128` clock in `po.stream.embargo`,
  a non-integer `min_samples`, `n_splits`, `gap`, `max_iter`, `max_active`,
  `max_bin`, `threads` or `sample_rows`, `po.gram.solve_subsets` jobs that
  are not a list of mappings, and `po.gbdt` columns of a type it cannot
  read. `po.RefusedValueError` (a `ValueError` and a `TypeError`) is raised
  for a refused combination or an empty value: `reverse=True` without
  `window_size`, `with_windows(like=)` beside a clock setting, and in
  `po.eval.grid_search` a `param_grid` with specs already built, an empty
  `param_grid` or an empty list of values. `po.OutputColumnNotFoundError`
  (a `po.ColumnNotFoundError`, so Polars' `ColumnNotFoundError` and
  `ValueError`, and a `KeyError`) is raised by `po.eval`'s scoring functions
  for a spec's output column the frame does not have. A non-integer
  `min_samples`, `n_splits` or `gap` is now a `TypeError`, while a whole
  number out of range stays a plain `ValueError`. Messages are unchanged.
  The older parent of each class will be dropped at the next major version:
  catch `TypeError`, `ValueError` and `ColumnNotFoundError` respectively.
- A saved state that a model refuses as it loads now says it is damaged and
  what to do: "state file: spec "m": ftrl: it is damaged, since its running
  sums have the wrong shape. Load an undamaged copy of the state file, or
  rebuild it from its input." The "invalid state:" prefix and the code's
  own names are gone. A saved setting a model refuses is named, without the
  remedy meant for a spec.
- A state file from a newer or older polars-online is refused in plain
  words, without its schema number.
- A target given `relative_to` or `relative` is refused naming the key,
  with a shorter remedy. From a TOML file, the remedy names the input file.
- A window formula holding something it cannot read now names it as
  written (`the method shift`, `the operator //`, `an aggregation`, the
  types a cast may take), and a target formula's refusal names its spec.
- A clock parameter given as a duration beside `lam` is told a way out that
  works, with or without a clock.
- A spec with several problems reports all of them in one refusal,
  `spec "m": 3 problems.` and then one line for each, where it reported
  only the first. Where one problem keeps the others from being checked (a
  model's `kind` or `n_components` outside what it takes, a block naming a
  column that is not a feature), the refusal says so: "Fix this, then run
  again to check the spec's other settings." This holds for the Python
  builders, `ModelBank` and the command line's TOML specs, and the
  exception types are unchanged. Every error from a spec's settings, and
  from a model's own settings, says what is wrong, the value given, why
  where the remedy needs it, and what to do as its own sentence: ranges in
  words ("finite and above 0"), no formulas or internal terms, computed
  figures to three significant figures rounded so the remedy holds, and a
  word parameter refused as `must be "a", "b" or "c", but it is "x". Use
  one of those words.` A model's message under a spec no longer repeats the
  model's name (`spec "m": sgd: ...` is now `spec "m": ...`). Code that
  matched the old texts must be updated (task 338, stage 2a).
- **Messages:** every error and warning of the bank, streams, windows,
  window operators and formula targets, refresh time, Gram fits, `po.gbdt`,
  `po.eval`, `po.corr`, `po.sim`, the command line and its TOML now follows
  one shape. Each says where it happened, what is wrong and the value
  received, then gives the remedy as its own sentence. Each message is at
  most three sentences, prints numbers to three significant figures, and
  contains no formula or internal word. Code that matched the old texts must
  be updated (task 338, stage 2b).
- **Readiness warnings:** the noise gate's warning no longer says the stream
  is "settled" or quotes Kish's formula. It gives the half-life to reach,
  rounded so the remedy holds, and links the guide's *Is it ready?* (task
  338, stage 2b).
- **Damaged state files:** loading one says what is damaged and how to
  recover, in plain words instead of the decoder's text (task 338, stage
  2b).
- **Dtypes in messages** print as Python Polars names (`String`, `Float64`,
  `Datetime("us")`) (task 338, stage 2b).
- **Missing columns:** a missing column given to `po.stream.embargo`,
  `po.stream.refresh_time`, `ModelBank.skip_learned`, `po.eval` or `po.gbdt`
  now raises `polars_online.ColumnNotFoundError`, which is a `ValueError`
  (task 338, stage 2b).
- The error for a clock that steps back says where it happened (the row,
  counted from 0), what the bank did, and one list of remedies for both
  forms: sort the rows, skip what a saved state has learned with
  `skip_learned` or `--skip-learned`, or set `restart_after_step_back`
  below the step. It links the new how-to *Put rows in clock order*, and a
  step on a number clock prints to three significant figures. A spec
  number that must be finite and at least 0 is refused in one shape across
  17 parameters, such as `ridge must be finite and at least 0, but it is
  -1. Set ridge to 0 for no shrinkage, or to a finite positive value.`, and
  a list reports every bad value. The readiness warning that `min_weight`
  has not been met names no group for a spec with no groups, gives its
  figure to three significant figures and the `half_life` that reaches the
  floor, names every unmet target (and the instance under a half-life
  grid), says what it does to the predictions, and links *Is it ready?*.
  MODELS.md's `ewridge` heading is "`ewridge` — exponentially weighted
  ridge regression" (task 338, stage 1).
- State schema 67, with three changes. A bank's stream saves the readiness
  notices a call raised that the bank has not yet taken: a saved stream
  holds some only after a call that learned rows and then returned an
  error, and a bank saved and loaded between such a call and its next now
  says them once, on its first call that completes, where it never said
  them. A `marginal` state converted from schema 64 or earlier no longer
  carries the mark of its old rule past the end of its warm-up, where the
  mark stops acting, so from then on it saves the current form. And a
  stream under `label_clock` saves each held row's label time, the clock
  of the label times it has learned at, and its counts of labels missing
  and dropped, each written only by such a stream. A schema-66 state loads
  and continues to the bit, `embargo` rows included; schema 66's fixtures
  are kept under `v66/` (tasks 340 and 341).
- `summary()` has two more columns, `labels_missing` and `labels_dropped`,
  which are 0 except under `label_clock` (task 341).
- Two 1.4.0 entries are corrected in place. The x86-64 lanes entry said
  other CPUs run the same machine code as before; an x86-64 CPU without
  AVX2 runs the new lanes one slot at a time, with the same bits, and only
  other architectures run the old code. The `ewridge` working-space entry
  said a model keeps one spare factor per system; one that keeps each
  solve's factor for the per-row leverage (`emit_se_coef` and the
  diagnostics that read a row's error inflation) keeps two.
- The README's install size names no release: one range for every
  platform's wheel, 25 to 30 MB to download and 71 to 99 MB installed, read
  from 1.4.0's wheels. A release now holds every wheel it builds to that
  range before the upload, and its GitHub release gives each wheel's exact
  sizes in its notes and carries the release's own budget measurements as
  `budgets-baseline.json`, which the next release's drift is read from
  (task 317).
- The MAD scale of `huber`, `quantile`, `sgd(loss="huber")` and
  `marginal(bin_stat="huber")` no longer takes its sketch's units from the
  first residual. A residual is rounded at the target's level, so a first
  residual small beside the noise (a quiet start) carried that rounding into
  every read, and the same stream in other units read a bucket apart, 1.2e-2
  in the scale, for the life of the sketch; no rule that picks the units
  from the first residuals survives such a start, and anchoring at the
  residual's level was measured and rejected, since a level shift then moved
  the scale. Now, while a refit waits (`huber_refit_rows`,
  `quantile_refit_rows`, `bin_refit_rows`, on by default), the scale is the
  exact weighted median of the residuals the refit's buffer holds; at the
  refit the sketch is built from the converged residuals in units of their
  median, as before, and a refit given up or abandoned builds it the same
  way from the residuals it held; with the refit off the sketch keeps fixed
  buckets, so two units can differ by up to a bucket (about 1.6%, and a
  quantile fit by more), and a power of two moves nothing. With the refit
  on, a stream times 3 or shifted gives the same scale and fit to the
  rounding of the target's level, measured at levels up to 1e9. Numbers
  move only in the rows before each refit: the golden pipeline's `huber`
  and `quantile` by at most 1.5e-4 of `1+|v|`, and 1.4.0's own files'
  continuations against this build's fresh run by 8e-4 to 5e-3. A state
  saved by 1.4.0 goes on to the bit (task 323).
- `corrchange(kind="window")` merges each window's correlations from
  summaries of blocks of `ceil(k/2) + 3` rows (a count, an anchor row, the
  mean's offset from it and the centred co-moments, combined by the pairwise
  update rule) instead of reading both windows' rows on every row. The
  statistic moves in its last bits: at most 3.6e-15 off the exact statistic,
  where reading the rows was up to 1.2e-14 off, at levels of 0 and 1e8
  alike. Windows of fewer than four blocks are still read whole and report
  the same bits. A state saved by 1.4.0 continues within that rounding
  (task 328).
- `corrchange(kind="window")`'s `permute_every_rows` defaults to
  `window_rows` (was 50): one critical value in force for one shift of the
  windows, so a redraw's cost per row no longer grows with the window. A
  spec or saved state with a value keeps it. The size measured 4.8% to 5.2%
  at windows of 50 to 400 rows (alpha 0.05, 200 draws) (task 328).
- A windowed `ew_class` under `covariance_type="diag"` counts each class's
  snapshot at the k variances it keeps against `window_budget`, where it
  counted a k-by-k matrix, so a budget that bound before now holds up to k
  times as many snapshots (task 327).
- State schema 66: `hmm` and `ew_class` under `covariance_type="diag"`
  keep only their variances, and a `corrchange` window keeps the count of
  rows its ring has taken. States saved at 65 or earlier load and go on
  (tasks 327, 328).
- `refit_budget`'s default is 320 MiB (was 256) for `huber`, `quantile`,
  `sgd(loss="huber")` and `marginal(bin_stat="huber")`. Each row a refit
  holds now also keeps its one-pass residual and that residual's place in
  the tree the warm-up's exact median is read from, 48 bytes a row (8 for
  the residual and 40 for its place in the tree), so a
  target's reservation at 5 features and 500 rows rose from 100 KB to
  124 KB, and 256 MiB covered about a fifth fewer groups (2,164 such
  targets where it had covered 2,684); 320 MiB covers 2,706. Where the
  budget binds, a bank holds up to 64 MiB more: at 5,000 groups of 150
  rows, two targets and 20 features, peak memory was 691 MiB against
  652 MiB, and the saved state 177 MiB against 167 MiB.
  `refit_budget=256` restores the old bound. A bank saved past the old
  default reads its reservation against the new one when loaded: the
  groups it gave up stay given up, every group it holds goes on to the
  bit, and groups it first sees after the load refit until 320 MiB is
  reserved (task 331).

- A readiness notice raised under `group_close="session"` names its
  session span: `spec "m" group "g" session "a": ...`, or `session null`
  for a span whose session value is null. The value is cast to text and
  quoted as the group key is. Each span is a stream of its own and says
  each notice once, so two spans of one group could say the same text,
  and Python's default warning filter showed only the first; now each
  span's notice is its own text and both are shown. Every other notice's
  text is unchanged, including under `session_gap="reset"`, which restarts
  the models in the same stream and repeats no notice (task 334).
- `po.eval.diebold_mariano` and `po.eval.clark_west` with `half_life` sum
  the long-run variance `S` about the weighted means (`ewm_mean` and `ewm_var`
  at the squared weights) rather than expanding it about 0. A small spread
  about a large level, or a key whose first differential lies far from the
  rest, is now read to the digits its means hold (1e-8 relative at a level of
  1e8; a spread of 1e-8 about 1), where it read noise or null before. The
  statistic is null where `S` is zero but for rounding: on a key's first row,
  on rows whose differentials have all been equal, and once a constant has run
  long enough that the rows before it weigh less than its rounding. The cut is
  derived from the rounding of each recursion at the weight its key has
  gathered, and a `DataFrame` and a query apply it alike. Those rows read a
  large, meaningless statistic before (about 1e8 to 1e12), on a `DataFrame`
  while a query of the same rows read null. Without `half_life`, both tests
  read null for a key whose differentials are all one value, where they read
  1e16 or more. The per-row form is about twice as fast at a million rows with
  `lags=2`.
- `po.eval.diebold_mariano` and `po.eval.clark_west` with `half_life` now
  apply `min_samples`: a key's statistic is null until it has `min_samples`
  rows with a differential, 30 by default, so a key's first 29 rows read
  null. On a key's first rows the statistic is a mean of a few rows over an
  estimate of its own spread; on noise it passed 1.96 on 32% of streams at a
  key's second row.
- Both tests, in both forms, read a null statistic for a key with at most
  `4 (lags + 1)` rows with a differential, whatever `min_samples` is. The
  deviations from the mean sum to zero, so the Newey-West sum over a short key
  shrinks toward zero as `lags` nears its rows; on 40 rows of noise, `lags=10`
  rejected at 5% on 15% of streams. `n` and `mean` are kept.
- Both tests without `group`, given a `LazyFrame`, return a target that no row
  has a differential for as a row with `n = 0` and null statistics, as they do
  for a frame. Before, they left it out.
- The guidance for `lags` is rewritten: 0, the default, holds only where the
  differentials are uncorrelated from row to row, which two specs that each
  leave out something persistent break (a true null was rejected at 5% on
  24-32% of such streams); for an `h`-step target give about `2 h`, not
  `h - 1`, under the Bartlett weights. `seqtest`'s guarantee now states its
  null, and the docs say the three tests ask different questions.
- `grid_search`: each choice after the first is read from the test spans'
  rows before it, the rows the rank reads, not from row 0. The first span is
  where every model starts up, and a model whose first errors were large was
  passed over on every span it was best on. The choice row changes on short
  streams; the first choice still reads the first span.
- `grid_search` refuses to rank slots that score different data: under
  `scoring="loglik"`, specs whose `features` differ (score each set in its
  own call); under `"mse"`, one target name that two specs read from
  different columns (name each target after what it reads with `po.target`).
  `chunk_size` is refused in `grid_search`'s own name.
- The scores refuse, by name and with the rename to make, a `group` column
  named like a column they make (`y`, `pred`, `slot`, `target`, a sum such as
  `n` or `w`, a score's name, `window_start`, and `spec` in `compare_specs`),
  and a `clock` or `weight` column named `y`, `pred`, `slot` or `target` (a
  clock `window_start` too): `group="y"` keyed the scores by the target's
  value, and `group="n"` raised Polars' `DuplicateError`. An `Object` key is
  refused on a frame and a query alike, by every call that takes `group`.
- `min_samples` must be a whole number of at least 0 (`None`, `True` and -5
  scored every key; 20.5 thinned a key of 20 rows); a bare string `targets`
  is one name.
- Under `binary`, a scored target other than 0 or 1 is refused (a regression
  target read a negative log loss).
- `merge_sums` and `from_sums` refuse a frame that is not a `sums` frame (such
  as the scores `metrics` returns) and parts whose key dtypes differ, by
  name, where they raised Polars' errors; `compare_specs` refuses in its own
  name.

### Fixed

- `po.eval.diebold_mariano(..., by=...)` now names its replacement,
  `group`, as every other call does, where it raised Python's generic
  "unexpected keyword" error.
- Refusals that came from Python or Polars without naming the parameter
  now name the call and the parameter. A `chunk_size` that is not a whole
  number (every surface that takes one), and `xgboost_matrix`'s `seed`,
  `diebold_mariano`/`clark_west`'s `lags` and `po.stream.embargo`'s `delay`
  of the wrong type, raise `po.WrongTypeError`. A `closed_groups` that is
  not a path, and a `skip_learned` frame that is not a frame, raise
  `TypeError` (the latter was `AttributeError`). A `seed` outside 0 to
  2**64-1 raises `ValueError` (was `OverflowError`).
- `ModelBank.skip_learned` raises `po.WrongTypeError`, not plain
  `ValueError`, for a clock column that is not a clock type or has changed
  between numeric and temporal.
- `po.eval`'s scores raise `po.ColumnNotFoundError`, which is also a
  `ValueError`, naming the role for a missing `group`, `clock` or `weight`
  column, where Polars' plain `ColumnNotFoundError` came from inside the
  query.
- `po.gbdt.xgboost_matrix` and `lightgbm_dataset` raise `FileNotFoundError`
  when called for a local Parquet glob that matches nothing, as for Arrow
  IPC, where Polars' `ComputeError` came when the files were read.
- `po.corr.spectral` refuses a `k` below 1. `po.corr.fisher_se` checks its
  arguments before returning NaN at `n <= 3`, and refuses a `rho` outside
  [-1, 1]. `po.corr.from_blocks` refuses a table that is not symmetric.
  `po.gram.subset` and `po.gram.condition` refuse a column named twice.
- A `threads` above 1024, or above the machine's core count where that is
  larger, is now a `ValueError`, raised before any thread starts: in
  `ModelBank`, `ModelBank.load`, `fit_predict` and `predict` (eager and
  lazy), `thread_pool_size`, `po.gram`, `po.gbdt`, the command line's
  `threads` and `--threads`, and `POLARS_ONLINE_MAX_THREADS`. A very large
  count used to start building a pool of up to 65,535 threads and overload
  the machine.
- `po.spec.marginal` refuses `bin_rule` or `bin_warm_rows` given without
  `bins`. They were accepted and had no effect.
- `po.stream.with_windows` refuses a text clock column as
  `po.WrongTypeError`, as every other path does. A String clock of digits
  used to run, read through a cast to numbers.
- `po.corr.nearest` repairs a Gram from `ModelBank.gram()`, or a row of
  `ModelBank.closed_groups()`, over its columns without the intercept, the
  way `po.gram.vif` reads it. It used to refuse every Gram with an
  intercept. A feature the stream found constant is refused by name.
- `po.corr.nearest` refuses a weight in `w` that is infinite or NaN. It
  used to return a matrix of NaNs.
- Whole-number arguments take NumPy integers: `max_iter` and `max_active`
  of `po.gram.lars_path` and `lars_paths`; `max_bin`, `threads` and
  `sample_rows` of `po.gbdt`; `n_splits` and `gap` of `po.eval.grid_search`;
  and a spec's index in `ModelBank.gram`, `summary`, `coef`, and the other
  methods that take a spec.
- `po.gbdt.lightgbm_dataset(engine="auto")` falls back to the Python
  engine, with its warning, when the installed LightGBM keeps its dataset
  handle where the native engine does not look. It used to raise.
- `po.eval.window_metrics` refuses a clock that is neither numeric nor
  temporal for what it is, before reading `every` against it.
- `with_windows` accepts an output column named like an old spec
  parameter, such as `window=`.
- `with_windows` accepts a duration expression such as
  `pl.duration(minutes=5)` for `gap_cap` and `restart_after_step_back`, as
  its annotation says.
- A TOML config's `reset_on_flag` that is not a boolean, and any `bocpd`
  `emission`, now get the same deprecation warning as in Python.
- The readiness warnings no longer read a falling weight as a ceiling. A
  target the rows stopped carrying, or one they do not all carry, was told
  its weight "tops out near" its current, decaying weight, with advice to
  lower `min_weight` below it; it is now told the model has not learned it
  from every row and that its weight falls on each row without it, and,
  where rows that each carried it could not reach the floor either, given
  their ceiling. The `max_error_inflation` warning for a model that has not
  fit at all no longer reads a falling `weight_sum` as a ceiling. On a row
  of weight 0, or rows too uneven to project, neither gives a figure. Both
  give their figures to three significant figures, the ceiling rounded
  down and the `half_life` up, and link the section that explains the
  gates. A target every row carries reads as before (task 350).
- Two `lf.online.fit_predict` calls in series in one query, joined by a
  `with_columns` or `.online.unnest`, no longer grow memory with the
  stream. Polars keeps about ten frames per thread in flight between a
  source and a node that runs on every thread, counting frames rather than
  bytes, and this library's sources handed it whole 100,000-row chunks, so
  a fast first stage ran the whole stream ahead of a slower second one:
  1,379 MB at 4M rows for three factor ridges feeding a windowed ridge.
  Every source (`fit_predict`, `predict`, `with_windows`, `refresh_time`)
  now hands Polars its output in slices of at most 1 MiB, without copying,
  and the same query holds 629 MB, flat in the stream's length. Output
  values are unchanged; a single stage's collected frame has more, smaller
  chunks (task 348).
- `.online.unnest` over specs whose fields share a name (fits of one kind
  each have `weight_sum`, `settled_frac` and `withheld_reason`), or a field
  named like a column of the frame, refuses while the query is built. It
  raises Polars' `DuplicateError` naming the shared fields, the specs and
  both remedies, `separator="."` or `pl.col(spec).struct.field(name)`,
  where it failed later with Polars' message naming one column and no spec.
  A spec with `window_size` and no `half_life` says to set `half_life` to
  `"inf"` (`float("inf")` in Python) for a window that weighs every row
  alike, and any other spec without a half-life gets the same remedy in a
  plain message (task 344).
- The refusal of a `huber_refit_rows` or `quantile_refit_rows` count above
  2^20, and `sgd`'s `refit_budget` docstring, give the per-row size under
  `huber_scale="rms"` as well as under the MAD, where they gave the MAD's
  alone (task 335).
- A refit buffer or a marginal Huber hold restored mid-refit reserves its
  full size again on its next row, where it grew by doubling past the
  bank's reservation; so does a hold a total gap wipes, and the deviations
  a learned-edge `marginal` replays at its freeze. A saved refit buffer
  builds its residual tree as the state is read, so no load path can leave
  it without one. Outputs and saved bytes are unchanged (task 335).
- A readiness notice raised in the same call that closes its group
  (`group_close="monotone"`) or its session span (`group_close="session"`)
  is now said. It was lost before, so whether it appeared depended on where
  a chunk ended: one call said nothing, and the same rows in two calls said
  it. Under sessions, a group says the closed span's notices before the
  next span's. `drop_groups` also no longer discards a notice still held
  after a call that learned and then raised an error. Outputs and saved
  states are unchanged (task 333).
- `po.stream.refresh_time(pairs=True)` resumed after a `head(n)` that
  ended among one tick's pairs lost that tick's remaining points: neither
  the slice nor the resumed run returned them. The slice now returns
  exactly `n` points and its state holds the rest of the tick, which the
  resumed run returns first, so the two give the one run's grid wherever
  the slice ends. A state holding such points is written as version 2 of
  the `refresh_time` state (an older build refuses it rather than dropping
  the points, and it is 71 bytes larger per point held); every other state
  is byte-identical to before (task 321).
- `po.eval.merge_sums`, `po.eval.sums(..., weight=)` over a query, and every
  score over a query, no longer turn a key's moments to NaN, and its `r2` and
  `ic` to NaN, where one part of the rows (a frame given to `merge_sums`, or a
  query's chunk) holds that key only at weight 0: such a part adds its rows to
  `n` and nothing else, and a key whose weight is in one part keeps that
  part's sums exactly.
- A target or a prediction that never varies reads the null `r2` and `ic` the
  docs promise, on a frame, from sums, weighted and merged, whatever the
  constant. The computed mean of a constant such as 0.35 is not the constant,
  so its spread was rounding: `r2` about -1e32, and an `ic` such as 0.14 for
  an intercept-only fit (one key in ten unweighted, a third weighted, three in
  four merged). A value every row that weighs shares is now its own mean, and
  parts whose means are one value pool to it.
- `ic` no longer reads 0.0, or null, where the product of the target's and
  the prediction's second moments overflows or underflows, at scales inside
  the input bound of 1e100 (from about 1e78, and 1e-90); the roots are taken
  first. It is clipped to [-1, 1], where two rows that agree read
  1.0000000000000002.
- A `Float32` target or prediction is scored in double precision by
  `metrics`, `window_metrics` and `compare_specs` on a frame, as it was from
  sums and over a query (1.7e-8 to 4.2e-7 relative before).
- A frame's `ic` is read from the same centered sums as a query's, not from
  Polars' `corr`, which lost the target's level over its spread times the
  rounding (4e-9 relative at a level of 1e9, against 6e-15). A frame's scores
  are now a one-chunk query's to the bit in every column.
- `window_metrics` leaves a row whose float clock is NaN or infinite out of
  every window, as it leaves a null clock; such rows were scored as windows
  labelled NaN, inf and -inf.
- `window_metrics` on an `Int8`, `Int16` or `Int32` clock no longer wraps a
  window's left edge past the dtype (`every=100` over an `Int8` clock labelled
  the window from -200 as 56), and refuses an edge the dtype cannot hold, or
  an `every` past it, by name, where it raised Polars' cast error.
- `po.eval.diebold_mariano` and `po.eval.clark_west` refuse by name a
  `half_life` so long that `0.5 ** (1 / half_life)` is 1.0 in a double (from
  about 1.25e16 rows), on a frame and a query. Before, Polars raised its own
  `alpha` error, which does not name the parameter.

### Performance

- `hmm` at 20 features and two states runs about 2% slower than in 1.4.0
  (−2.1% and −2.0% in two code layouts, seven runs each within 1.5%);
  `hmm` at four features is level. The likely cause is the packed
  co-moment triangle: `hmm`'s full covariance lays it into a square for its
  factorization each row. It is to be fixed in a later release.
- A windowed model's snapshots are written into and read back from their
  ring with fewer instructions: a snapshot's clock stamp and decay products
  move as one block of words, and the co-moment triangle's side is no
  longer found by a square root on every snapshot. Outputs and saved states
  are unchanged to the bit.
- A windowed model's ring holds its snapshots as runs of doubles, the
  co-moment triangle is kept packed in the model, and a windowed model keeps
  its view of the window between rows and writes over it, rather than
  rebuilding it: a windowed `ew_class` or `ew_cov` row now allocates nothing
  beyond its snapshot (23 and 11 allocations a row before, at four
  features). A windowed `ew_class` row takes 45% less time at 4 features and
  15% less at 30 on x86-64 (35% and 10% on arm64); a windowed `ew_cov` row
  50% less at 4 features and 24% less at 30; windowed `ewridge`, `lasso` and
  `marginal` 4-22% less. `ew_class` with `covariance_type="tied"` keeps its
  pooled matrix and factor between rows, windowed or not. `lasso` runs its
  coordinate descent out of line with no bounds check per term, and an
  unwindowed `ew_cov` reads the co-moments in the order they are stored, so
  neither is slower than before. The rank-one update of the packed triangle
  above 12 features takes about 3.7% more instructions in a 50-feature,
  10-target `ewridge` Gram than the square matrix did, with no change in its
  time past the runs' scatter. Outputs and saved states are unchanged to the
  bit.
- A blocked Gram's merge (`gram_block_rows`) lays each piece of the
  co-moment triangle out on the thread that multiplies it, rather than
  passing the whole triangle through a square on the calling thread, and
  `ew_cov`'s `mahal` factorizes straight from the triangle. With the
  triangle packed, a 1,000-feature `ewridge` blocked at 256 rows had run
  31% slower on arm64 and 40% slower on x86-64, a 500-feature one 15% and
  13-21% slower, and `mahal` at 20 features 4-8% slower; against 1.4.0 the
  blocked fits now run at its speed on arm64 and 7-20% faster on x86-64,
  and `mahal` is level. A wide blocked fit no longer keeps a square copy of
  its matrix beside the triangle. On arm64 the bank starts each model's
  step at a fixed place within a cache line, so the models' speed no longer
  moves with the size of the bank's own stack frame (`ewridge` at 20
  features had run 3-6% slower after an unrelated change there). Outputs
  and saved states are unchanged to the bit.
- A bank's per-call cost no longer includes building a table of every
  spec's column reads, which existed only to name the spec and role when a
  column's cast fails; that name is now found only when a cast fails. Calls
  of a few rows over many specs or groups run 2-4% fewer instructions, and
  every message is unchanged.
- `ewridge` with a short row cap under the default schedule no longer
  factorizes below the floor. At 1,000 features, a row cap of 1 and
  `min_weight` 1,001, 2,600 rows ran at 188 rows a second, from 117. At
  10,000 features and a row cap of 100, 10,300 rows took 117 s, from 308.
  A row cap of 1,000 is unchanged: below the floor the weight brings solves
  due more often than it does. (M4 Pro, two Polars threads, 2026-11-08.)
- The bank no longer builds a list on every row to name the targets whose
  `min_weight` has not been met; each such notice is raised as it is found.
  The cheapest bank case runs 2.0% fewer instructions (1,910k to 1,872k
  native for 1,000 rows), and every output is unchanged (task 353).

- A model under a hard window (`window_size`) holds each snapshot of its
  running sums in about the bytes `window_budget` counts of it, where it
  held several times that: an `ewridge` of three features held about
  2.6 KB a snapshot in a running query against the 376 bytes counted, so
  the default 256 MiB a ring let one group reach about 1.9 GB; it now holds
  about 424 bytes. A co-moment matrix is kept as its lower triangle, so a
  wide snapshot holds less than its count. Over 100 instruments with a
  two-hour window the query's peak fell from 2.7 GB to 1.8 GB, and with an
  eight-hour window from 8.5 GB to 4.9 GB. A row under a hard window got
  faster: `ewridge` and `lasso` by 10-30%, `marginal` by 9-19%. The budget
  counts as it did, so it thins or refuses at the same row; every output
  and saved state is unchanged to the bit, and states saved before load as
  they did. The bank no longer copies every window's ring on every chunk to
  ask whether a refusing budget could be reached (task 349).
- The slices of task 348 cost Polars about 30 µs each: the fastest single
  banks (a two-feature `ewridge`) run about 3% slower, and a realistic
  pipeline within noise. Bounded memory when stages are chained is what it
  buys (task 348).
- `sgd`'s step no longer copies each target's step-gain gate on every row
  and writes it back to keep a refused row from moving a resting gate: the
  gate is moved in place and put back only on the rare refused row. The
  20-feature squared-loss step counts 0.9% fewer instructions natively on
  arm64 (the copy was 1.9% of it under Valgrind on x86-64), and an
  unstandardized one 2.4% fewer. Outputs and saved states are unchanged to
  the bit (task 347).
- `corrchange`'s monitor and sequential kinds copy each row they keep at
  its exact length again: since the window kind stopped allocating a row,
  they had grown each copy from an empty vector, about 100 more
  instructions a row. A Huber or quantile refit buffer reserves its full
  size once, where it checked three reservations on every row it holds
  (about 70 instructions a row), and still reserves again after a load or
  a copy (task 345).
- `corrchange(kind="window")` allocates nothing a row (2 to 23 allocations
  a row before), about 6% faster at 4 columns; and a `marginal` Huber refit
  builds the held sketch only for the targets it does not refit, about 6%
  faster over its refit block (arm64; task 335).
- `hmm` with `covariance_type="tied"` allocates nothing a row (7 before),
  with the same bits: 1.4.0's "allocates nothing a row" now holds for every
  covariance type (task 316).
- `with_windows(group=...)` no longer costs time in proportion to the groups
  it has seen. Each row walked every group that `gap_cap` had not cut,
  though only the groups at the latest stamp had anything to resolve; now a
  row touches only those, and none at all under `closed="left"` or
  `"none"`. Measured on arm64, a release build, one `ewm_sum` over 100,000
  rows of randomly interleaved groups, best of three: 3,225 → 170 ns a row
  at 1,000 groups and 81,855 → 525 ns at 10,000. Outputs and saved states
  are unchanged to the bit (task 325).
- While a refit waits, the MAD scale is read from a tree of the held
  residuals: O(log n) a row and 40 bytes a held row, so a refit's
  reservation is `(features + 26)·8` bytes a target per row under the MAD.
  The blocks of the 2,500-row refit bench cases take 7-10% more time than
  the one-pass sketch on arm64 and 4-9% on x86-64, where `marginal`'s
  huber bins take about 1% more a row. A 10,000-group `huber` bank through its 500-row
  refits takes about 3% more on arm64; on x86-64, with every group
  refitting, 11-14% more, since each group's tree is out of cache by the
  time its next row arrives (task 323).
- `hmm` and `ew_class` with `covariance_type="diag"` keep each state's or
  class's variances alone, and a window's snapshots do too, where they kept
  and updated a whole co-moment matrix to read its diagonal: the state and a
  row's work grow with the features rather than their square. At 32
  features a two-state `hmm`'s state is 2.4 KB where it was 20 KB and its
  row 0.24 µs where it was 0.43 µs; a three-class `ew_class`'s state is
  3.3 KB where it was 30 KB (arm64). Every output is unchanged to the bit
  (task 327).
- `corrchange(kind="window")` costs the same a row whatever its window.
  Native arm64, 200 draws, the default cadence, at windows of 100 / 800 /
  2,500 rows: 6.6 / 5.0 / 5.6 µs a row at 4 features, against 12.5 / 72.0 /
  296.9 before; 27.8 / 28.0 / 29.2 µs at 20 features, against 61.5 / 494.0 /
  1,598.3. Its heap is about 1.8 times the old ring's (task 328).
- `ModelBank.fit_predict` no longer walks every group a spec has seen on
  every call. It built a map of every group's state to take the chunk's out
  of it, and took every group's readiness notices, so a call's fixed cost
  grew with the groups behind it: a call of four rows to one group took
  50 µs, 306 µs and 16.7 ms at 1,000, 10,000 and 100,000 groups seen. A call
  now reaches its own groups' states by key and takes only their notices:
  22-23 µs at all three sizes, with the same allocations (arm64). Outputs
  and saved states are unchanged. A call's readiness notices now come by
  spec and then in the order their groups' rows first arrive in the chunk,
  where they followed a hash map's order (task 332).
- The command line's runner adds a chunk's output columns in one pass, where
  it added them one spec at a time and each addition copied the columns
  before it: a call with 128 specs made about 24,770 allocations to join its
  columns; a call's cost now grows in proportion to its specs. The output is
  unchanged, column for column (task 326).
- `po.eval.metrics`, `window_metrics`, `compare_specs` and `sums` read a frame
  a slot at a time, as a query's chunk is read: `metrics` of a 20-slot,
  million-row frame held 345 MiB where it held 2,317, and took 580 ms where it
  took 651 (608 against 724 by a key of four values).

### Tests and documents

- A new page, `docs/HIGHLIGHTS.md`, runs five tasks end to end on data
  with a planted answer: automating a round of model selection, building
  and deploying a forward-looking signal, training XGBoost and LightGBM on
  files larger than memory, monitoring a live model, and measuring
  correlations and fitting curves on tick data. It ends with an index of
  the capabilities they use. The README gains a section, *What you can do
  with it*, that calls out the five tasks. The glossary names the *bounded
  EWMA*: `po.ewm_mean` with a `window_size`, an EWMA whose history has a
  maximum age.
- Four figures in the guides were measured again and dated, or corrected:
  the wide-row speeds against scikit-learn (`ewridge`'s update alone, and
  with solves every 1,000 rows); the Gaussian interval's coverage on a
  regime-shift stream (90.0%, not 94-95%); the reason for the 0.80
  calibration slope in *Check a two-stage fit*, now measured; and the
  `po.gram.solve_subsets` timings. The `ewridge` docstring and the
  solve-schedule how-to now say that an explicit cadence's first period
  solves by weight share under `half_life=inf` and `lam` too, and give its
  cost on a wide fit, with `solve_every=inf` beside
  `max_rows_between_solves` for solves by the row cap alone.
  `scripts/sklearn_comparison.py wide` no longer crashes when a contender
  scores no row, and measures what its label says.
- The documentation rewrite is finished. Every guide declares its kind and
  is held to the writing checks in the test gate, and the guides and records
  use American spelling. The command-line, saved-state, diagnostics,
  data-quality and regimes pages were finished: their how-to and tutorial
  sections are links to the pages that hold them. A final cold read of every
  guide corrected, among other things: `group_close="monotone"` refuses a
  Datetime key; `clark_west` takes `lags=`; `drift_threshold`'s table holds
  only without a clock column; which change detectors read their own row;
  and how `fit(closed_groups=)` holds closed groups until the pass ends.
  `scripts/validate.py` computes VALIDATION.md's verdicts from its own
  table.
- The contributor documents are rewritten as how-tos and references.
  EXTENDING.md is *Add a model*, and eleven pages under `docs/contributing/`
  cover iterating, merging a wave of branches, worktree slots, caches, the
  oracle ledger and its grids, outputs and parameters, the API, releases,
  the Polars range and the repository's settings. TESTING.md,
  RELEASE-READINESS.md and PERFORMANCE.md are references. Their dated
  measurements, findings and release history moved whole to three records,
  with their section numbers and entry IDs kept.
- The guide to wide fits (GRAM.md) and the window operators guide
  (WINDOWS.md) are now explanations, and their recipes are task pages of
  their own: fitting a ridge from a Gram, checking a fit is determined,
  selecting columns stably over weeks, per-block coefficients, reading Grams
  from saved files, storing a compact Gram, fitting hundreds of features,
  Huber on a Gram, resuming a window run, choosing when `ewridge` solves,
  starting from a prior fit, blending each session with the long run,
  testing a detector on known truth, and checking a two-stage fit. New
  explanations cover how the diagnostics work, how the data quality checks
  work, and why series that tick at their own times lose their correlation.
- Corrected on the way: a packed Gram is the full one bit for bit;
  `fit(closed_groups=)` writes its file, and frees the closed groups, only
  when the pass ends; a held refit row grew by 48 bytes, not 40, so the
  `refit_budget` entry above now says 48.
- **The README is now a landing page.** It says what polars-online is, how
  to install it, a first fit with its input and output, the example data
  the other pages read, what you can rely on, and a map from each task
  (run a bank, choose a model, follow time, make features and targets,
  save and serve, read a fit, track moments and regimes, check the data
  and the model, choose settings, speed and memory, trees, upgrading) to
  its tutorial, how-tos, reference and explanation. It went from about
  3,600 lines to about 480.
- **A feature index, `docs/FEATURES.md`,** lists every model, every public
  function and method, the frame namespaces, the window operators, the
  parameters every spec takes by family, the error and warning classes,
  the environment variables and the command line's flags and keys, one
  line each with a link to the page that shows it. The README's map links
  it first, and a test fails when a public name has no line in it.
- **The README's sections moved to pages of their kind:** twenty-two new
  pages (sixteen how-tos, four explanations, `docs/VERSIONS.md`, and the
  feature index), and a new section of `docs/MODELS.md`, *What every spec
  takes*, which holds the parameters every spec shares (columns, the clock
  and its units, the clock's policy, a hard window, the warm-up gates),
  what the bank refuses, and their recipes. `docs/MODELS.md` also gained
  *The models at a glance*, the table of all twenty-two models and how
  each learns from a row. `docs/PERFORMANCE.md` gained *The current
  figures* (rows a second per model and per thread count, peak memory, the
  window operators' cost).
- **`docs/README.md` lists every guide by its kind,** and the how-tos by
  task. `llms.txt` was rebuilt from the new pages.
- Facts corrected on the way: the defaults changed in a minor release are
  seven, not four (`bin_refit_rows` and `hmm`'s `warm_rows` were missing);
  which loaded states continue to the bit is stated by case; `summary()`
  lists `refit_given_up`, `labels_missing` and `labels_dropped`;
  `ModelBank.fit` and `fit_predict_batches` take a frame whole unless
  given `chunk_size`; four linear models, not all, take the noise gate; a
  row withheld by `min_weight` still carries its readiness fields.
- Three tutorials under `docs/tutorials/`, each a path to run step by step,
  with its data made in the code and the answer planted in it recovered:
  *Fit a model bank over parquet files in a query* fits two million rows
  across eight parquet files and writes the predictions to a file; *Follow
  a local fit through a day* follows a regression's coefficient along a
  clock through a trading day and starts it over at the next day's open with
  a session; *Fit, save and serve a model bank* saves a fit, loads it in a
  new Python process and predicts rows whose target is not yet known.
- Fifty-two how-to pages under `docs/how-to/`, each one task with its
  prerequisites, numbered steps, a recipe and a check. They cover running a
  bank (serve from a saved state, run from the command line, fit one model
  per group, learn targets known late, fit on factor residuals, bound
  memory, use more cores, forget rows past a window, reproduce an earlier
  version's fit), preparing a stream (window features, targets that look
  ahead, scaling by a spread, robust weights, data quality), each question
  of the diagnostics guide (the scale, breaks, standard errors, what a model
  misses, heavy tails, influential rows, feature health, choosing among a
  grid, comparing two models, evaluating an output frame, readiness,
  intervals), and choosing each model's settings. The task sections of the
  README, RUNNER.md, WINDOWS.md, DATA-QUALITY.md, DIAGNOSTICS.md and
  MODELS.md moved there; CALIBRATION.md and GBDT.md are now how-tos, and
  `po.gbdt`'s reasoning is an explanation page. Every old anchor a message
  links still lands.
- Facts corrected on the way: `ftrl`'s pace after a break is an estimate,
  not a bound (one step can move a coefficient by about `alpha`); the
  `refit_budget` that gives back 1.4.0's held groups is
  `256·(features + 26)/(features + 20)`; `with_windows`' output trails a
  window that looks back by one clock step; the calibration fields start
  near 4.3 half-lives; LightGBM's in-memory Arrow route needs 4.7.0.
  `po.spec.bocpd`'s `robust_beta` entry now says to make the z-score with
  `lf.online.with_windows`, since `with_columns` cannot run the window
  operators.
- Docstring facts corrected: `sgd`'s logistic link is the logit;
  `deco`'s `"ew"` update is the mean form the code runs; `marginal`'s Huber
  figures give the refit's and the one pass's; `corrchange`'s
  `boundary_gamma` sizes are given per γ from Wied and Galeano's Table 2;
  `ftrl`'s break table moved into its Notes and was re-measured, as was
  `sgd`'s refit table, each cell that did not reproduce replaced.
- Six explanation pages under `docs/explanation/`: *Time and decay* (how a
  model forgets along its clock, why a huge half-life is not infinity, how a
  hard window differs), *Chunk invariance and streaming* (why any chunking
  and any thread count give the same numbers, why memory stays bounded,
  which query steps hold the stream in memory, why you set the row order),
  *State and resuming* (what a saved state holds, why a resumed run matches
  one that never stopped, why it loads on every OS and in later 1.x
  versions, and the one gap), *Warm-up and readiness* (why a model
  withholds its first predictions, what each gate measures, why `min_weight`
  can be out of reach at one row rate and not another, how `kmeans` seeds),
  *The robust scale* (how `huber`, `quantile` and `sgd(loss="huber")` keep a
  median of their residuals, why each target's first rows are refit, what a
  robust scale gives up when the level shifts) and *Grids, instances and
  slots* (how one spec fits a grid in one pass, and why the best error over
  a grid is optimistic). The README, MODELS.md, STATE-WORKFLOW.md and
  CALIBRATION.md sections they draw from link them. Corrected on the way: a
  clock parameter's span, not the numbers, is independent of row density; a
  `Duration` clock's limit is about 292 years; CALIBRATION.md's figure for
  one spec with a grid against one spec per value, re-measured on one
  thread, is 13% to 28% less time, where it said 10% to 25%.
- `docs/MODELS.md` is a reference page: each model's entry gives its
  summary, when to use it, its update and one recipe, and links its
  docstring for the parameters and refusals and `OUTPUTS.md` for the
  fields. `huber` and `quantile` have entries of their own
  (`MODELS.md#huber--robust-regression`, `#quantile--robust-regression`).
  Several figures were corrected against the code, among them `micro`'s
  `eps`, `sgd`'s and `huber`'s refit measurements and `bocpd`'s
  `robust_beta`. `docs/OUTPUTS.md` now lists `huber`'s `huber_scale_<t>`,
  and gives where `since_change`, `kmeans`' `dist_second`, `deco`'s fields,
  `ew_class`'s fields and `coef` on an `ill_conditioned` row are null.
- Every model builder's docstring, and those of `ModelBank` and its
  methods, the `lf.online`/`df.online` namespaces, the warning and error
  classes, `po.target`, `po.stream`, `po.ops`, `po.sim`, `po.eval`,
  `po.gbdt`, `po.gram` and `po.corr`, follow one order: summary, when to use
  it, Parameters, Returns, Raises, an example with its output, See also,
  Notes. Raises sections list refusals they used to leave out, and stale
  statements are corrected against the code (among them `lasso`'s field
  suffix `__p<penalty>`, `marginal`'s moments equal to
  `ew_cov(bias=True)`'s, `micro`'s `eps`, and which specs count
  `refit_given_up`). `kmeans` and `micro` moved to `_spec_cluster.py`,
  `ew_class` to `_spec_class.py` and the field helpers to `_spec_fields.py`;
  every public name is unchanged.
- The API reference gives every function and class a page of its own,
  grouped by family on its module's page. Links to the old addresses (such
  as `.../spec.html#polars_online.spec.ewridge`) still land.
- The scaling tests judge a block's time by the process's CPU time where
  the platform reads it, and by the wall clock on Windows. On a loaded
  machine the wall clock stretches a long block more than a short one, so
  the ratio of two sizes' times grew with the load: at a load of about 50 on
  14 cores every run failed cells whose growth was right. Judged by CPU
  time, ten runs at loads of 35-61 passed, and a cell made to do O(n) work
  per row of history still fails idle and under load.
- Tests: the flat window ring's layout (blocks never grown, about a
  sixteenth spare, the oldest snapshot decoded into its own vectors), its
  equality and debug form, and the window shadow's accessors are now held by
  tests. Budgets: `rss.ewridge_window.darwin` tightened to 127.39 MB and
  `rss.streaming_5m.windows` to 128.46 MB (task 353).

- `conformal_rate` when labels arrive late: the guide now explains why the
  default step swings when many rows wait for their labels (the radius hears
  of each miss only when its label arrives, and the loop is stable only
  while `conformal_rate · g · n` stays below about π/2). It gives the rate
  to use, `0.05 / (1 + 0.1 · g · n)` with `n` the mean rows waiting (for a
  90% interval, `0.05 / (1 + n / 48)`). On New York's 2013 flights under an
  8-hour `embargo` the default covered 90.3% at a half-width of 189 minutes
  and the rule 89.9% at 46.6; at 50% the default covered 70%. The README's
  `label_clock` section and `po.spec`'s `conformal` entry give the same
  rule. The default is unchanged (task 342).

- The scaling test's allocation check counts a block's allocations on
  every thread but the test harness's: libtest's main thread and the other
  tests' threads, which allocate while one test measures, had moved a cell
  that allocates nothing from 0 to 4 allocations over its blocks and failed
  it at 1.27x on one CI leg. A count within 4 allocations a block past its
  declared growth now passes whatever its ratio; a growth the check is for
  adds one a row, at least 200 a block (task 351).
- The documentation rewrite's first pages: the how-tos *Resume from a
  saved state* and *Put rows in clock order*, and the explanation *Why
  every prediction is out of sample*. `ewridge`'s and
  `ModelBank.fit_predict`'s docstrings follow the reference order, and the
  README opens as a tutorial. New tests run every new page's recipes, check
  that every documentation link the package prints lands on a heading, and
  hold a docstring example to its printed output (task 338, stage 1).
- docs/PERFORMANCE.md §47 and `scripts/factor_residuals_bench.py` measure
  factor ridges whose out-of-sample residuals feed a windowed ridge with a
  forward target, in rows, groups, window length and snapshot cadence:
  about 2 µs a row for one instrument, 2.7 KB of memory a window snapshot
  (19 MB an instrument for two hours at a row a second), and a tenfold
  saving from `snapshot_every="10s"` (task 344).
- The writing rules are checked: `scripts/writing_checks.py` reports, for
  every error and warning, every public docstring and every guide, what
  breaks the message shape, the docstring section order, the glossary's
  vocabulary and American spelling, the sentence limits and the declared
  page kind. `writing_ratchet.toml` holds a per-file count of each that may
  only fall, a file whose rewrite has finished fails on any finding, and
  `tests/test_writing_checks.py` plants a violation for each check. Every
  documentation pass now reviews in rounds: the whole page first, then only
  what each round changed, then one final full read (task 338).
- The instruction counts are taken under a stopped wall clock, with
  libfaketime on the counting step alone. Polars' hash maps seed their
  hashing from the time once per process, and that seed moved a bank
  case's count by up to 2% between two runs of one binary; with the clock
  stopped they agree within 0.001%. The library keeps its random seeds. The
  counts moved once, inside their budgets' tolerance.
  In CI's test job and the oracle grids, which restore their datasets
  before the tests, a test skipped because its public dataset is offline
  now fails and names the dataset; locally, and in jobs that restore
  nothing, it still skips. The runner test that writes into a read-only
  directory skips, saying why, where the process can write there anyway,
  as root can (task 346).
- docs/GLOSSARY.md: one word for each concept, with the variants it
  replaces, the words kept out of messages and American spelling.
  docs/WRITING.md links it, adds the kinds of page, the reference and
  message shapes, and a review loop that every documentation pass runs
  until a round of fresh reviewers finds nothing wrong and no rule broken
  (task 338).
- CI keeps the public datasets the tests download through an outage at
  their source, with no copy in the repository. The cache is keyed on the
  list of datasets rather than the oracle ledger, so it no longer changes
  with every ledger update. On a cache miss, CI restores the copy the
  newest oracle run kept as its `oracle-datasets` artifact, which is not
  evicted under cache pressure, and then downloads only what is still
  missing. CI's test jobs now restore the datasets the suite reads before
  it runs; the clustering benchmark sets had been skipped as offline on
  nearly every leg. Under CI a download is tried five times, 5 to 40
  seconds apart. The weekly oracle sweep still downloads every dataset
  fresh, and falls back to the kept copy only for a set an outage
  withholds. `scripts/oracles.py` gains `datasets` and `fetch --suite`;
  docs/TESTING.md, "Downloaded data in CI", explains the setup (task 339).
- `docs/CALIBRATION.md`, a new guide: one pattern for choosing a setting
  from out-of-sample errors, why the best error over the rows you report is
  optimistic, recipes for the half-life, the ridge (what a ridge value
  means, with and without `standardize`), ridge with half-life, `kalman`'s
  drift speed, `sgd`'s learning rate, `holt`'s smoothing and `bocpd`'s
  hazard, and the settings it cannot choose (the number of `kmeans`
  clusters or `hmm` states, and `huber_delta`). A README section,
  *Calibrating a model*, leads to it. The README's factor-grid example no
  longer reports each spec's best R² on the rows that chose it: it chooses
  on the first half and reports the second (task 336).
- Each surface states how a row's work and its state grow with every size
  it has -- a model's features, targets and windows, the bank's groups and
  specs, the window operators' groups and kernels, the rows a stream has
  already seen -- and a test holds each statement by measuring two sizes,
  so a cost that grows the wrong way fails even if it has always been there.
  `docs/PERFORMANCE.md`, "How cost grows with size", gives the 111
  measurements and the reason for each; CI counts the instructions of 22 of
  them at both sizes on every push. The three it found are fixed above
  (task 326).
- A test regenerates every current saved-state fixture and compares it to
  the committed file, naming any that a fresh build would write
  differently, so a fixture can no longer go stale unnoticed (task 330).
- The test suite passes on the oldest Polars the package supports,
  py-polars 1.37.0. Four docstring examples call Polars where 1.37.0 has
  no such call or gives another result: `po.ewm_sum`'s compares with
  Polars' `ewm_sum_by` and `ConsumedSourceWarning`'s reads
  `pl.scan_arrow_c_stream`, both added in py-polars 1.43.0, and
  `po.ewm_var`'s and `po.ewm_std`'s compare with Polars' `ewm_var` and
  `ewm_std`, which give a window of one value 0 rather than null before
  1.44. Each docstring now says so, and their tests skip on an older
  Polars, naming the version. The test that holds two `fit_predict` calls
  in series to a flat peak skips before py-polars 2.0: it reads resident
  memory, and py-polars 1.x memory-maps the parquet file it scans, so the
  pages of the file it has read count there. The most memory the process
  held was the same on 1.37.0 and 2.0.0, 316 and 406 MiB at 1M and 4M rows
  against 318 and 405 (task 376).
- The example data has its own page, `docs/EXAMPLE-DATA.md`: the code that
  builds `df`, `today` and `trades` and writes their parquet files, what each
  frame is for, and the answers planted in `df`. The README now shows only
  code a reader runs on the README itself, and its *Install* section points
  to the page. Every guide and docstring that read the example data links
  the page. The tests that hold each example to saying where its data comes
  from read the page, and assert how many blocks they check.
- The highlights page's code says in comments what each dense line computes,
  what each column and field holds, and why a setting has its value.

## [1.4.0] — 2026-11-03

### Added

- The oracle ledger, `oracles.toml`: each oracle grid's error against its
  third-party oracle or known truth -- the worst seed's value and the 95th
  percentile's, with the oracle library's version (task 280). It only
  tightens, as `budgets.toml` does for speed: `scripts/oracles.py check`
  fails a case more than 2% past its number, fails one more than 2% under it
  naming the number to tighten to, and fails when an oracle's version moves;
  `raises` holds every increase in the file's history to a `[[raised]]`
  entry quoting this CHANGELOG. The Oracles workflow records every shard and
  checks the merged run in a final job, and runs weekly with the datasets
  downloaded afresh. It now holds every oracle grid: 59 groups and 755
  cases (task 280). The ledger's numbers are CI's, measured on Linux
  x86-64, where the check judges every push; a run on another platform,
  such as `rerun` on a Mac, is held to 5% and writes none of its numbers.
  A case whose oracle agrees to round-off has a floor of twice the larger
  of macOS arm64's and Linux's error, since Linux x86-64 rounds some of
  those cases up to 3.7 times differently; those floors are now about four
  times the largest error across two CI runs and macOS, since GitHub's
  runners vary in CPU and faer picks its SIMD kernel by the CPU at run time,
  so two Linux runs of the same code read such a case up to 7 times apart.
  A case that moves with the runner's CPU has its own tolerance: the
  standardized quantile fit's worst seed at the median, on mixed scales,
  reads 0.930 or 0.959 from one CI run of the same code to the next (a
  near-tie in the refit's pivot that the kernel's rounding decides), so it
  is held to 6%, twice that spread, not the file's 2%.
  CI fetches every dataset the
  ledger names in one job before the grids run, and fails naming any it
  cannot get, so no grid skips as offline (task 281).
  Every number a case carries now only tightens, not its worst and 95th
  percentile alone (task 282): the test's `floor=` is checked against the
  ledger's instead of widening it; a case tolerance added or widened, an
  `ideal` moved either way, and an `n` cut (a grid over fewer seeds, which
  `check` fails and `apply` will not write) each need a `[[raised]]`
  entry; a case or group dropped or renamed needs a `[[retired]]` entry;
  `raises` reads `main`'s versions in their merge order; and a `rerun` on
  another platform than the hashes' re-runs every group.
- A hash guard in the essentials gate (task 280): it hashes this library's
  outputs on each oracle group's inputs, rounded to 24 significant bits so
  another platform's last bits do not move it, or whole where the oracle
  agrees to round-off. A moved hash names the groups and
  `uv run python scripts/oracles.py rerun`, which re-runs only those groups'
  grids and records the ledger and the hash if they pass; `scripts/quick.sh`
  runs the guard for the groups a change can move. It runs the 59 groups
  in about 11 s.
- Every oracle grid is in the ledger (task 280). Counts are held exactly,
  not within the 2% tolerance; the NIST StRD and TCPD comparisons moved to
  the grids' CI job; and five second opinions that ran on a single seed
  gained seed-grid twins.
- `solve_every=float("inf")` means never solve (task 278). Any finite value
  from 1e18 means the same, since no stream reaches it on any clock (1e18
  seconds is 3.2e10 years), so code that wrote `1e18` keeps its behaviour
  and speed to the bit. The Gram guide, the README's hourly Grams and the
  models guide's wide example now write `inf`.
- `bin_refit_rows` and `refit_budget` on `marginal`, under
  `bin_stat="huber"` (task 278). `refit_budget` bounds the refit holds of a
  spec's groups, 256 MiB by default; past it a new group keeps the one pass,
  a notice says so, and `summary()`'s `refit_given_up` counts it.
- **`huber_refit_rows`, on `huber` and on `sgd(loss="huber")`**: the learned rows after which each target's first rows are refit to their converged Huber fit, once (task 277). The scale is rebuilt from the converged fit's residuals. The default is described under *Changed*, and `0` turns the refit off.
  - The refit runs after the row's own prediction, so predictions stay out of sample.
  - It moves only its own target's fit. `weight_sum` and `min_weight` do not move.
  - It costs 0.06 to 7.2 ms once, for 1 to 50 features and 200 to 1,000 rows.
  - A target present on fewer than about one row in five, under an irregular clock, gives its refit up and keeps its one-pass fit.
- **`refit_budget`, on `huber` and on `sgd(loss="huber")`**: a bound in MiB on the refit buffers of all of a spec's groups together. The default is 256, and `inf` means no bound (task 277).
  - **Reservation.** Each new group reserves `(features + 20) · 8` bytes a target of each model instance (a half-life grid reserves once per value) for each row of the count when it first appears. That is the most its buffers can hold.
  - **Past the bound.** The group that would cross the bound gives its refit up and keeps its one-pass fit, and so does every new group after it.
  - **Reporting.** A notice says so once, and `summary()`'s new `refit_given_up` column counts the targets of each instance.
  - **Deterministic.** A reservation lasts for the life of the bank and is saved with it. So which groups refit does not depend on the chunking, on the order the groups run in, or on a save and load.
  - **Cost.** Once the bound is reached, no later group refits, even after the first groups' buffers are freed.
  - **Example.** At 20 features and 500 rows a target reserves 160 KB, so 256 MiB refits the first 1,677 targets.
  - **Refused** at 0 or below, and beside an `sgd` loss other than `"huber"`.

### Changed

- **`ewridge` does not run a solve no row can read** (task 311). Below the
  floor described under *Performance*, `coef`, `support_coef` and `se_coef`
  -- on the rows that carry them, in `bank.coef()` and `bank.gram()` -- are
  the last fit solved, null before the first, where they were the schedule's
  latest due solve; a solve not run is not counted in `solve_failures`; and a
  state saved there holds that fit. A solve `max_rows_between_solves` brings
  due always runs, so `max_rows_between_solves = 1` still reports a fit on
  every row; under `window_size` every due solve runs. So a group whose
  weight never reaches the floor -- two rows over two features, say, under
  the default spec -- reports no `coef` on any row, in `bank.coef()` or as a
  closed group, where 1.3.0 reported a ridge fit of its few rows (task 313).
  `min_weight = 0` (the floor becomes 0) or `max_rows_between_solves = 1`
  keeps every solve, and that fit with it. Two corners can read
  the older fit in a prediction: a target whose weight has decayed to exactly
  0 while the stream is below the floor (more than about 1,074 half-lives
  without a row), whose next row was predicted from a ridge over no rows and
  is now withheld until the next solve; and a fit whose factorization fails
  at every rung of the jitter ladder, which keeps the last fit solved.
- `withheld_reason` no longer reads `ill_conditioned` on a row below
  `ewridge`'s own `min_weight` (a row per coefficient when none is given),
  where no fit is read; it read so only with the noise gate off
  (`max_error_inflation = inf`). The `support_coef < 0.5` notice is judged
  only on a row the model predicted (task 311).
- A spec with neither `half_life` nor `lam` is refused with a message that
  now also says how to ask for no decay: `half_life = inf`.
- **An explicit solve cadence's first period solves by weight** (task 278):
  until `solve_every` has passed, or `max_rows_between_solves` rows, the
  model solves on the default weight-share schedule, then on the cadence
  given. The first solve fell at the model's own floor and its few rows'
  fit was held for the whole first period: with `solve_every=500` and
  `min_weight=50`, the served error over the first 600 rows fell from
  5.6e-4 to 3.1e-6, and on the validation data `solve_every=500`'s r² went
  from −0.52 to −0.009. A state saved by 1.3.0 keeps the old rule.
- The robust standard errors' docs state "larger out of sample" as a
  tendency with its measured range: over 50 seeds the ratio was 0.990 to
  1.034 for HC0 and 0.985 to 1.059 for HAC (task 280).
- **`quantile` refits each target's first 500 learned rows to convergence
  by default (`quantile_refit_rows`; task 278, D-Q2), as `huber` does, under
  `refit_budget`.** Without decay its one pass kept the rows its warm-up
  took as least squares (three a coefficient), and those its first bands
  held, in its sums at full weight, where a batch fit reads wild ones as
  outliers whose pull the band bounds; they left only by dilution. The
  refit fits those rows to the minimum of the smoothed check loss at the
  band their own residuals' MAD draws (damped Newton passes; the
  majorizer's step where the band holds fewer rows than coefficients; at
  most 200 passes, a refit at the cap counted in `solve_failures`), then
  rebuilds the sums at that fit and the scale from its residuals. Over 50
  streams of 8,000 rows without decay, as the worst stream's gap to
  statsmodels' `QuantReg`: a fifth of the first 500 rows wild 0.038 ->
  0.0085, the first three targets 1e4 off 0.22 -> 0.0053, t(2) noise 0.0078
  -> 0.0058, Cauchy 0.0175 -> 0.0058; a shift of every one of the first 500
  rows, which no refit of those rows can see, 0.093 -> 0.061. The default
  count is `max(500, 10·features)`, off above 100 features; a count given is
  taken, and one below three rows a coefficient is refused. It costs 0.09 to 2.3 ms once for 1
  to 50 features and 500 to 1,000 rows, the rows after it cost what they
  did, and each target holds `(features + 4)·8` bytes a row until it runs.
  `quantile_refit_rows=0` turns it off. A state saved before it loads with
  it off and goes on to the bit.
- **`marginal(bin_stat="huber")` refits its first rows to convergence by
  default (`bin_refit_rows`; task 278).** One pass weighs each row against
  the location and scale before it, so a share of spikes in the first rows
  pulls the bins' locations, the target's scale learns the pulled
  deviations, and without decay the bins stay captured: on 16 bins with
  spikes of about 20 scales and no decay, the worst of 50 streams was 1.3
  and 3.5 target scales from statsmodels' M-location after 2,000 rows at 12%
  and 20% spikes, and 0.23 and 1.0 after 20,000; with the refit 0.015 and
  0.14, then 0.004 and 0.057. Once `bin_refit_rows` learned rows are in,
  each target's location and MAD scale are refit jointly, the scale is
  rebuilt, and each bin's location is solved exactly at the rebuilt cut. The
  default is `max(500, 30 · bins)` (a bin needs about 30 rows at the
  refit); `0` turns it off, and the bins then move from 1.3.0's only by
  this release's anchored MAD sketch (2.0e-3 in `bin_var_y`, 7.5e-5 in
  `bin_mean_y` on 3,000 rows with 12% spikes). `bin_n`, `weight_sum` and
  every pair moment do not move; `bin_mean_y`, `bin_var_y` and the split
  columns do (up to 3.5 scales in `bin_mean_y` on captured streams, 0.007 on
  clean ones). With learned edges the warm-up's held rows are refit when the
  edges are fixed, with no extra memory; with `bin_edges` the rows are held
  until the count, `R·(8·features + 16·targets + 64)` bytes a group. The
  refit costs about 1 ms at 10 features to 110 ms at 10,000, once. A state
  saved by 1.0-1.3 loads with the refit off and continues exactly.
- `kalman` and `lasso`: `min_weight` withholds the output only, as in every
  other model, so the fit is the same at any `min_weight` (task 278).
  `kalman`'s residual variance learns from the filter's own prediction on
  every row it predicts; it learned only from the predictions the gate let
  out, so `pred_var`, `se_coef` and a `q` given outright (read over that
  variance) moved with the gate -- a slope 0.0064 off the ungated fit at
  2,000 rows (`q=1e-6`, `min_weight=50`, worst of 50 seeds). `lasso`'s
  `penalty_selected_<t>` counts a target's errors once the fit holds
  `k + 1` of its rows of positive weight (a row per coefficient; `k` without
  an intercept), and a target's first solve falls on that row: with six
  penalties and t(4) noise the penalty chosen after 3,000 rows differed from
  `min_weight=0` on 6 of 50 seeds at the default and 13 at 50; it now
  differs on none, and the out-of-sample error equals the old default's. A
  state saved by 1.3.0 goes on as it was fitted.
- `quantile` draws its band in the MAD of its residuals (their
  exponentially weighted median of `|e|` over Φ⁻¹(3/4), the sketch `huber`
  reads), not their root mean square (task 278, D-Q). In the root mean
  square, wild rows widened the band drawn to bound their pull: at 5% of the
  rows lifted by a hundred noise deviations on one side of `x`, every one of
  50 streams of 20,000 rows ended more than 0.05 from statsmodels'
  `QuantReg` (worst 0.098 at 5%, 0.98 at 20%); in the MAD none did (worst
  0.006 at 5%, 0.026 at 20%; likewise 200 streams of 50,000 rows). For
  normal noise the band holds about a sixth of the rows at the median, as
  before, and a seventh at the 0.9 quantile, where it held a ninth. A
  `quantile` state saved by 1.3.0 loads in the root mean square and goes on
  to the bit.
- `min_weight` withholds the output alone in `huber`, `quantile` and
  `sgd(loss="huber")` (task 278, D10). A row it withheld had no prediction,
  so its residual taught the scale nothing, Huber weighed it at 1, and the
  first solve waited for `min_weight`; a `min_weight` of 50 moved `coef`
  from rows 5 to 13 on. The fit now learns from its own prediction and is
  the same at any `min_weight`. In `huber` and `quantile` a target's first
  prediction waits instead for its own first row per coefficient (of the
  largest feature set), counted again after its history is forgotten. At
  the default `min_weight` on unit weights the first prediction falls on
  the same row; otherwise the first rows move. A state saved by 1.3.0 loads
  with the old gate and goes on to the bit.
- `withheld_reason` has a sixth value, `unstable_rate`, appended after
  `ill_conditioned` (task 278, D8).
- Every `sgd` fit with an intercept under an identity link moves (the
  intercept's level rule); under `"rms"`, `sgd(loss="huber")` is no longer
  the squared loss at a level (median slope 2.557 against 3.751 on the
  documented stream). A state saved by 1.3.0 loads with the old rules and
  goes on to the bit (task 278).
- `corrchange(kind="window")` refuses an `n_perm` too small to ever flag at
  its `alpha` -- fewer than `ceil(1/alpha) − 1` draws (99 at alpha 0.01) --
  and names the smallest that can; a fixed `crit` is not affected (task
  278).
- `kmeans` refuses a `dead_frac` of 0.5 or more, which it took. From 1 it
  called a centre dead at every check; and a re-placed centre starts at half
  the weight of the cluster it is split from, so from 0.5 a centre split
  from a cluster at an equal share starts at the dead floor and each check
  re-places it again. Over 50
  streams with a check every 25 rows none cascaded at 0.45, 3 at 0.5, 29 at
  0.6 and all 50 at 0.9 (task 278).
- `kalman`'s numbers move wherever the noise is learned (task 278): a step
  in the truth is learned at `coef_half_life` (it was about 1.45 times
  slower); `share_p` predicts exactly as the per-target filters where every
  target is on every row; standardized, the first prediction comes on the
  second observed row, not the fourth, and `below_warm_rows` appears only
  without an intercept; `se_coef` and `pred_var` are null until a target has
  a residual variance; a target at the input bound is forgotten at
  `coef_half_life`. On the intraday returns of docs/VALIDATION.md, R² moved
  from −0.059 to −0.070 one minute ahead and from −0.075 to −0.101 five
  minutes ahead: the noise estimate in the gain had weighed each row by the
  inverse of the noise, an accidental volatility weighting those returns
  rewarded. `obs_var` is unchanged, and a state saved by an earlier release
  goes on as it was fitted.
- **`huber` and `sgd(loss="huber")` now refit each target's first 500 learned rows to convergence by default (`huber_refit_rows`; task 277).** Past 50 features the default is 10 rows a feature. Above 100 features it is off. A count you give is always used. This changes a default in a minor release, which the policy's row for a changed default does not allow. It was the maintainer's decision, as `huber_scale` was in 1.3.0.
  - **Why.** One pass weighs each row by the fit before it. The first fits are close to least squares, so a share of wild rows pulls them, and the scale learns the pulled fit's residuals. The cut is then drawn wide, and without decay the fit stays captured.
  - **Measured on `huber`.** The stream was `y = 1000 + 2x + 0.5ε`, with +50 on a share of the rows that have `x > 0`, no decay, and 40 seeds:
    - Over 20,000 rows at 10, 12.5, 15 and 20% outliers, 6, 13, 15 and 25 streams ended more than 0.05 in slope from statsmodels' converged `RLM`. The worst were 0.19, 0.43, 1.08 and 4.3 away. With the refit, 0, 0, 0 and 4 did (worst 0.004, 0.007, 0.012 and 0.14).
    - Over 2,000 rows at 20%, 10 streams ended more than 0.05 away with the default, 1 of them more than 0.25. That compares with 29 without the refit, 18 at 200 rows and 3 at `huber_refit_rows=1000`.
  - **Measured on `sgd`.** Over 2,000 rows at 10 to 20% outliers, all 40 streams ended more than 0.25 away. With the refit, none did. Over 20,000 rows at 20%, all 40 did, and with the refit none.
  - **Size of the move.** The test stream had 2,000 rows, two targets and 12.5% outliers. On it, 1,450 and 1,358 of 1,997 predictions move.
    - The largest move is 7.3 for `huber`, where a captured target is freed.
    - For `sgd` the largest moves are 4.1 and 1.0.
  - **The way back.** **`huber_refit_rows=0` turns the refit off.** It does not return `huber` to 1.3.0's numbers: they also move by this release's other `huber` changes, the anchored MAD sketch (by up to the sketch's resolution; see *Fixed*) and, away from the default `min_weight` on unit weights, its first rows under `min_weight`. Under `huber_scale="rms"`, which keeps no sketch, the test stream gave 1.3.0's numbers to the bit. `sgd(loss="huber")` also moves by this release's `sgd` fixes (its clip and epsilon in the target's spread, its level rule). A state saved by 1.3.0 continues to the bit.
  - **Old states and banks.** A state saved by 1.0 to 1.3 loads with the refit off and continues exactly as before. A bank saved then keeps its groups that way. A group it first sees after the load refits under the default, and so does a group a drift reset restarts.
  - **Where it is off.** The refit is off by default, and refused when asked for, under `ridge_scale="sum"` and under an infinite `huber_delta`.
  - **Memory.** Each target holds its rows until the refit runs: `(features + 4) · 8` bytes a learned row, about 20 KB a target at one feature. A group shorter than the count holds its rows to the end, bounded by `refit_budget` (below). Measured over 5,000 groups of 150 rows, with two targets and 20 features:
    - with no bound, peak resident memory was 87 KB a group more than with the refit off, and the saved state 63 KB more;
    - under the default bound only the first 838 groups refit, which cost 89 MiB more in all.
- `po.eval.window_metrics` on a `Datetime` or `Date` clock makes the windows
  Polars' `group_by_dynamic` makes of the same rows, reading `every` as
  Polars reads it: nanoseconds to hours are elapsed time, so across a
  change of a time zone's offset a `"5h"` window holds five hours and
  `"24h"` holds 24; days, weeks, months, quarters and years follow the wall
  calendar. Its windows' edges used to come from `dt.truncate` in local wall
  time, so a `"5h"` window across a change held four hours and `"24h"` was
  read as `"1d"`. A month, quarter or year (`"1mo"`, `"1q"`, `"1y"`) is now
  taken on these clocks; a `Duration` clock, which has no calendar, still
  refuses one. Naive `Datetime`, numeric and `Duration` clocks get the same
  windows as before (task 278).
- `withheld_reason` has a fifth value, `ill_conditioned`, appended after
  `below_warm_rows`, for a row predicted from a fit withheld because its
  normal equations kept no digit (task 278). Every existing name keeps its
  position, so a saved state's last row reads as it did. The noise gate
  reads such a fit's error inflation as not a number and does not name the
  row in its place.
- `po.gram.solve` with a grid of ridges rides one eigendecomposition only
  where the system's diagonal spreads by 4 or less (under `standardize`, or
  columns of like scale); elsewhere each ridge takes its own solve of the
  scaled system: on columns from 1e-3 to 1e3 a grid of fifty took 1.4 ms at
  50 columns and 8.4 ms at 200, against 0.45 and 2.7, and a single ridge
  above 0 takes less time than before (task 278).
- `init="k-means++"`, and the starts of `init="lloyd"`, are greedy
  k-means++, scikit-learn's rule: each centre after the first is the best of
  `2 + ⌊ln k⌋` candidates by the inertia it leaves (task 278). On Fränti's
  benchmark sets in 50 orders each, the worst order's inertia over the
  optimum fell from 2.19 to 1.001 on S1, from 1.29 to 1.001 on S2 and from
  1.56 / 1.51 / 1.71 to 1.30 / 1.24 / 1.50 on A1-A3 (median 1.26-1.35 to
  1.01-1.10); no S1 or S2 order now misses a cluster, where 10 and 13 did.
  Seeded centres move, and where they do not, their numbering may change.
- `hmm`'s `warm_rows` defaults to 1,000 rows (or `n_components` where that
  is more), where it was 50 (task 278): the seeding places states where the
  buffered rows are, and 50 rows hold one or two regimes. On three regimes
  lasting about 50 rows each, the worst of 50 seeds put 0.46 of the rows in
  their true state; it now puts 0.95. Each group's first 1,000 rows report
  null and the buffer holds them until seeding; a group with fewer rows never
  seeds and reports null throughout.
- Documentation: `ftrl` states how fast it follows a break under a
  half-life (task 278). AdaGrad's normalised step moves a settled
  coefficient at most about `2·alpha·√(1 − λ)` a row, however large the
  error, so a break that moves a coefficient by D takes about
  `D / (2·alpha·√(1 − λ))` rows (measured 0.011 a row against 0.012 at
  `alpha=0.1`, `half_life=200`). A larger `alpha` follows sooner and settles
  noisier: after a change of regime that moved the intercept by 46, the fit
  was 34.4, 18.4 and 2.6 off four half-lives later at `alpha` 0.1, 0.3 and 1,
  and the settled fit 0.17, 0.24 and 0.43 off. Under a half-life the fixed
  prior holds a logistic fit up to 0.41 from the decayed maximum likelihood at
  the defaults, against 0.17 at `beta=0.1, l2=0`.
- `marginal`'s `min_settled_frac` does what it says (task 278): while the
  stream is less settled than the fraction, `ModelBank.marginal()` and the
  `pair_*` columns of `closed_groups` report `corr`, `beta`, `t_stat`,
  `t_stat_serial` and the split columns as null, as `min_weight` does; the
  moments are reported either way. It was accepted and changed nothing;
  output changes only for specs that set it.
- `rcov`'s `min_weight` withholds a closed block's estimate (task 278):
  each row weighs 0 or 1, so the block's `weight_sum` counts its returns;
  below the floor `rcov` and `rcorr` are null, as for a block too short to
  estimate from, and the other fields are unchanged. It was accepted and
  changed nothing; output changes only for specs that set it.
- `ewridge(session_shrink=f)`'s blend no longer forces a solve and
  restarts the solve schedule at a session change (task 278): it moves the
  moments only, and the next scheduled solve reads them, as the docstring
  promised. The output is continuous in `f` and `f=0` is no `session_shrink`
  to the bit; before, `f=1e-12` differed from `f=0` by up to 0.48 in a
  prediction (1.43 under `solve_every=50`, 3,000 rows), now by 1.3e-12. The
  rows from a session's start to the next scheduled solve are predicted from
  the fit before the blend; `max_rows_between_solves=1` makes every row after
  the session's first read it.
- A number or a duration given as `session_gap` to `po.stream.with_windows`
  is deprecated, because it has no effect there: every window ends at a
  session change, so no window measures the clock's step across one (task
  278). A session no longer needs a `session_gap` in `with_windows`, and a
  number raises a `PolarsOnlineDeprecationWarning` until the next major
  version. `session_gap="reset"` is kept: it discards, rather than cuts, the
  windows looking ahead that a session change leaves open, and changes
  nothing else. A windows state saved with a numeric `session_gap` resumes
  the call with any other number or none. A spec's `session_gap`, which sets
  its decay across the change, is unchanged, and `like=spec` lends it without
  a warning.
- The weekly CPU-paths workflow's forced-Haswell oracle leg runs under
  Intel SDE posing as an Intel Haswell (task 273). OpenBLAS 0.3.34 resizes
  a forced core's blocking on AMD Zen 4 and 5 hosts with AVX-512, which
  overran the Haswell kernel's stack buffer on Windows
  (OpenMathLib/OpenBLAS#6013 and #6021); `OPENBLAS_L2_SIZE` cannot prevent
  it there, since OpenBLAS's Windows build reads any variable that is set as
  0. Under SDE the CPU reports Intel on every host, so the block never
  fires; proven on an AMD EPYC 9V74 runner, all 2,345 oracle tests passing
  with NumPy reporting no AVX-512. The `OPENBLAS_L2_SIZE` setting is
  removed.
- The co-moment matrix every `EwCov` keeps is now exactly symmetric: it is
  stored as its lower triangle, and an upper entry reads its mirror, where
  the update used to round the two apart (task 294). `ew_cov`'s
  covariances and correlations move by at most 3e-16 of `1 + |x|`, about
  4e-16 at the scale `√(var_i·var_j)`; a covariance near zero between
  independent features can move by up to 2.7e-8 of itself over 100,000
  rows. `lasso`'s predictions move by up to 2e-15 of `1 + |pred|`. The
  diagnostics read from a co-moment matrix's cross terms move by up to
  3.7e-13 (`calibration_*`), 3.9e-14 (`ramsey_reset_*`), 9.1e-14
  (`break_wald_*`), 9e-16 (`breusch_pagan_*`) and 3e-16 (`ic_*`) of
  `1 + |v|` (the release comparison's 400 rows; over every 1.x release's
  saved states, 1.1e-13 for `calibration_*` and 1.1e-14 for
  `break_wald_*`), and the exported Gram's `comoments` is now symmetric. A
  `marginal` pair's `cov` and `corr` now agree with a two-column `ew_cov`'s
  within a few roundings, where they were equal to the bit; its means and
  variances still are. Every other model's predictions are unchanged, bit
  for bit, and states saved by 1.x load and continue within these bounds.
- `holt` divides into each denominator on its row-to-row chain once and
  multiplies by the reciprocal, so its numbers move within rounding (task
  291a). Predictions differ by up to 5.2e-13 relative, on a prediction near
  zero, and by about 1e-15 at the median, a few units in the last place.
  The state moves by at most 8e-14 after 100,000 rows. A state saved
  before the line fit still goes on with the textbook gains, within 1e-14
  of its former values.
- `POLARS_ONLINE_TIMING` (and the old name's notice) is read once, when a
  process first needs it, so setting it later in that process has no
  effect: set it before the process starts (task 292).

### Deprecated

- `theta` given beside `preavg_rows` to `po.spec.rcov` is deprecated: it has
  no effect, because `preavg_rows` fixes the pre-averaging window, which is
  all `theta` sets. It raises a `PolarsOnlineDeprecationWarning` naming the
  caller's line and is accepted and ignored until the next major version
  (task 278).

### Fixed

- `huber` and `quantile`: a target that returns after its history is
  forgotten, under a floor of one coefficient (one feature, no intercept),
  solves on the row it reaches the floor again. It read and learned from
  its fit from before the gap until the cadence's next solve, and never
  solved again under `solve_every=inf` (task 282).
- `ewridge` judges a factorization that needed jitter as the `A + δI` it
  solves. A first-rung jittered solve past the digit limit, which a fit of
  about 30 coefficients or more can reach, was served unjudged; it is now
  withheld as `ill_conditioned` (task 282).
- `corrchange(kind="window")` lands a level that is a multiple of
  `1/(n_perm + 1)` on it. At 0.29 with 99 draws, and at 0.145 or 0.285 with
  199, the rounded product allowed one draw fewer than the level (sizes
  0.28, 0.14 and 0.28) (task 282).
- A `quantile` state's refusals name `quantile_refit_rows`, not
  `huber_refit_rows` (task 282).
- `huber_refit_rows` and `quantile_refit_rows` are refused past 2^20, with
  the reason (task 282, S1-3). A refit's buffer is held at its full size
  from a target's first learned row, so beside `refit_budget=inf`, which
  bounds nothing, `huber_refit_rows=2**32 - 1` reserved 172 GB at one
  feature and aborted the process.
- `sgd(loss="huber")`'s refit of the first rows puts its ridge of 1e-6 on
  the standardized slopes under `standardize`, the default, as `huber`'s
  does: `1e-6 · s_i²` in the features' own units, `s_i` a feature's
  spread (task 282, H1). It was 1e-6 in the features' own units, so a
  feature whose spread is near 1e-3 had its slope shrunk to about half in
  the refit, and one near 1e-4 to a hundredth (a slope of 2 in the
  spread's units read 0.022), and the steps after the refit started from
  there. The refit is now `huber(standardize=True)`'s converged fit of the
  same rows. Without `standardize` the ridge is 1e-6 in the features' own
  units, as before.
- `bocpd`'s prior from its first rows under `covariance="full"` is decided
  the same on every platform (task 281). From no more rows than features
  the scatter is singular in exact arithmetic, and whether it kept its
  off-diagonals was decided by whether a factorization of it as formed
  succeeded -- a rounding the platform's kernel decided: on x86, where the
  fused kernel rounded the last pivot to +2.1e-15, two rows of two features
  kept an off-diagonal of −4.05 that arm64 dropped. It now takes the
  diagonal from `d` rows or fewer, and beyond that checks the matrix with a
  plain Cholesky whose pivot floor is its own rounding (`γ_{d+1}·a_ii`), the
  same answer on every IEEE platform.
- The residuals' skewness (`emit_tails`, and everything derived from it)
  keeps its bits when the target is scaled by a power of two on every
  platform (task 281). It read `m_2^{3/2}` through the platform's `pow`,
  which glibc and Windows' runtime round to within an ulp but not exactly,
  so about one row in 1,700 moved by an ulp under a scale of `2^±20`; it is
  now `m_2·√m_2`, two correctly rounded operations, and cheaper.
- `huber` and `marginal`'s Huber location could land far from the root of
  its estimating equation when some rows lay many orders of magnitude beyond
  the cut: sums carried past those rows kept a rounding of their size. With
  a band 1e-3 wide and three rows at 1e16 to 1e17, the location sat 5e16
  from a cluster at 0.002. Each breakpoint's value is now read afresh, every
  term clipped to the cut, so such rows leave no rounding behind; elsewhere
  the location is unchanged to the bit (task 281).
- A `quantile` refit whose converged fit left fewer than one row a
  coefficient inside its band rebuilt the target's sums with no weight: the
  next row had no prediction and the stream started again from new rows, its
  buffered history lost (seen with targets of ±1 in pairs). Such a refit now
  rebuilds the sums from every buffered row at its weight, as the refit's
  own passes do with such a band (task 281).
- Under a `window_size`, `ewridge` with a `min_weight` above its own floor
  folds into its residual variance the prediction the model at that floor
  makes; it read the window's weight after the window had moved to the row's
  clock, so its `sig2` parted from that model's (task 281).
- Two `quantile` tests no longer fail on windows-2022, whose `exp2` differs
  in its last bits: the power-of-two claim for the plain solve at
  `ridge = 0` starts at the third row, since the second row's rank-1 system
  takes a jitter in the features' units, and the plain-against-correlation
  bound is 1e-12 (task 281).
- A readiness gate no longer moves the residual spread the bank keeps per
  slot, which `sigma`, `zscore`, the drift detector's scale, the ranking of
  `emit_selected`, the weights of `emit_averaged` and the `se_coef` of
  `ewridge` and `rls` (scaled by `sigma`) read (task 278). It
  folded only the residuals the bank reported, so `min_weight`,
  `min_settled_frac` or `max_error_inflation` changed which slot
  `pred_<t>__selected` took (on a half-life grid of 20 and 200,
  `min_weight=10` moved the selected prediction from row 53). It now folds
  each slot's own prediction on the rows a gate withholds as well -- read
  before the row's update and, under `embargo`, kept with the held row's
  score -- so with and without any gate the spread is the same to the bit
  (`ewridge` reads none below its own floor of a row per unknown unless
  `min_weight` sets that floor lower). `sigma` can therefore be a number on
  a row whose prediction is withheld, and the conformal interval starts a
  row sooner; over 3,000 rows `sigma` moves up to 19% (of 1+|v|) in the
  first rows and under 2e-4 after 1,000. A state saved before 1.4.0 keeps
  the old rule.
- `autocorr_<slot>` weighs each residual, and the lag pair it closes, by
  the row's weight, as `sigma`, the residual quantiles and the metrics
  already do; it gave every residual a weight of 1 (task 278). On a stream
  alternating weight-1 rows with residuals at AR(+0.8) and weight-0.02 rows
  at AR(−0.8), the field now ends at 0.75 where it read −0.08. At equal
  weights nothing moves. A state saved before 1.4.0 keeps the unit weights.
- `min_weight` withholds `ewridge`'s output alone, as it does in `huber`,
  `quantile`, `sgd`, `kalman` and `lasso` (task 278). Its residual variance
  learns from its own prediction at its own floor on the rows the gate
  withholds, and its first solve falls on that floor. Under `solve_every`
  or `max_rows_between_solves`, a `min_weight` of 30 had moved `coef` from
  row 3 to the end of a 200-row stream, by up to 0.68. An `ewridge` state is
  about 30 bytes larger. A state saved before 1.4.0 keeps the old rule.
- The drift detector reads the residuals of withheld predictions, as
  `sigma` does, so no readiness gate hides a break (task 278). Under
  `drift_action="reset"`, `min_weight=40` missed a break: the resets fell
  at rows 301, 450 and 601 where they belong at 301, 450, 520 and 600, and
  the fit moved from row 521. A detection can now be flagged on a row whose
  prediction is withheld. A state saved before 1.4.0 keeps the old rule.
- The refit of the first rows (`huber`, `sgd(loss="huber")`, `quantile` and
  `marginal(bin_stat="huber")`) stops by each coefficient's effect, against
  the residual scale, not by the largest coefficient (task 278). At a level
  of 1e3 the largest was the intercept, so the slopes stopped loosely: the
  fits at level 0 and at 1e3 were 2.4e-10 apart, and are now 7.8e-16. A
  power-of-two scale of a feature now gives the same fit after the refit,
  to the bit. `quantile`'s refit also stops when no step along Newton's
  direction lowers its loss. The cap of 200 passes is reached on 8 and 9 of
  3,000 streams (`huber`'s and `sgd`'s), all past 39% outliers, where it was
  5 and 6.
- `marginal`'s `lag_corr_*` are null below `min_weight` and while the stream
  is less settled than `min_settled_frac`, exactly where `corr` is (task
  278). They read 0.17 beside a null `corr`. `phi_x` and `phi_y`, which are
  fitted from them, are withheld on the same rows; `n_serial`, a count as
  `n_kish` is, stays. Learning and the state do not move.
- `quantile`'s refit and every rebuilt robust scale no longer read the
  target's level (task 278). The refit's descent test compared totals of
  the loss rounded at the level, and now compares the loss's change; the
  rebuilt MAD sketch was anchored at the first residual, and is now
  anchored at the residuals' median size. Over 50 streams a level of 1e3,
  1e6 or −1e9 moved `quantile`'s predictions by up to 4.5e7 times the
  rounding the level allows, and a shifted feature by up to 1.1e5 times;
  now at most 43 and 32. Fits after a refit move by up to 0.0066 of the
  target's spread for `quantile` and 0.0007 for the Huber fits, within the
  sketch's resolution.
- `marginal`'s windowed lag correlations are taken about the window's own
  means (task 280). They were up to 0.165 from statsmodels' `acf` of the
  window's rows, with a lag-1 of 1.016, and read 22 after a level move; now
  within 0.0068. A windowed snapshot with lags holds `2L·T + 2(L+C)·p·T`
  doubles, up from `L·T + (L+2C)·p·T`. A windowed state saved before keeps
  the old rule.
- A captured `marginal(bin_stat="huber")` bin is freed by the refit of its
  first rows (task 278; see *Changed*).
- `huber`, `sgd(loss="huber")`, `quantile` and `marginal(bin_stat="huber")`
  rescale with the target at any factor (task 278). A decimal factor, such
  as grams for kilograms, moved the robust scale by up to 1.6%: its sketch
  has fixed buckets, and only a power of two maps them onto themselves. The
  sketch now keeps each residual in units of the first one it takes. Over 50
  streams of 1,500 rows at scales of 1e±3 and 1e±6, the worst prediction
  moved by 3.9e-3 of the target's spread for `huber`, 4.3e-3 for `sgd` and up
  to 0.044 for `quantile`; now 1.6e-12, 3.0e-12 and 3.4e-12, where the fit's
  own rounding allows 2e-11. Powers of two stay exact to the bit, and the
  scale stays within 0.78% of the exact weighted median. A state saved
  before this change keeps its fixed buckets and continues to the bit;
  outputs at any scale move by up to the sketch's resolution.
- `huber` and `sgd(loss="huber")` count a refit of a target's first rows
  that takes every one of its IRLS passes in `solve_failures`, as `kmeans`
  and `hmm` count a seeding run stopped at its cap; before, nothing said so
  (task 278). The cap rises from 50 passes to 200: over 3,000 streams of 50
  to 500 rows with a level added to up to 45% of the rows with x > 0,
  `sgd`'s IRLS at a cut of 1.345 without decay ran out of 50 passes on 149
  streams (none below 20% of the rows) and of 200 on 9 (all past 39%); each
  converges if run on, the slowest after 897 passes (`huber`'s own: 127, 8
  and 428). Those are under the stopping rule by each coefficient's effect
  (its own entry); under the rule it replaced they were 142, 6 and 880. A
  refit that converges is unchanged. A spec with fewer rows than
  coefficients, whose refit is the ridge's fit and never meets the rule,
  now takes 200 passes once per target (8.7 s at 1,000 features and 200
  rows, where 50 passes took 1.9 s). `check()` names the refit when it
  reports such a count.
- `holt`'s level no longer drifts by its first observation's error (task
  278, D-H). Its level and trend each gained `1/n`, which pinned the trend
  to the first observation, `(l − y₁)/(t − t₁)`, and the level, adding the
  trend every row, carried that observation's error times `ln n`: without
  decay it was 11 off a flat series at 40,000 rows (the worst of 50 seeds,
  noise 0.5), and at `half_life=10000` 6.3 off at 10,000 rows. Each row now
  takes the larger of the textbook gains and the exact gains of the
  weighted least-squares line through every observation so far: without
  decay `holt` is that line, matching statsmodels' `WLS` to 1e-15 where
  1.3.0 was up to 3.4 off; under a half-life the warm-up is the line fit,
  and once the textbook gains are larger, after a few half-lives, the fit is
  statsmodels' `Holt` as before, to 1e-12. `trend_half_life=inf` is the line
  fit's slope. A state saved by an earlier version goes on with the textbook
  gains it was fitted under.
- Under an `embargo`, a row held for its label is scored over the clock
  since the newest row the model learned -- the held rows' steps and its
  own, capped at `gap_cap` as one gap -- as a bank fed only the matured rows
  scores it with `predict`; it was scored over its own clock step, as if it
  sat one step after the last learned row (task 278, D11). `predict` against
  a bank still holding rows reads the same clock. This moves `holt`'s
  forecast (it extrapolates the trend across the whole gap; up to 11 on a
  probe whose target spreads about 2.5), `hmm`'s `predicted_state` and
  `loglik` (up to 0.014 and 0.022), `micro`'s `micro_id` and `outlier` (15
  and 11 of 400 rows), `sgd`'s and `pa`'s predictions while their scaler
  warms up (19 rows, up to 0.18), and `kalman`'s `error_inflation` and its
  `max_error_inflation` gate (up to 0.086). Every other kind's score reads
  no clock step and is unchanged, as is every spec without an `embargo`.
- `corrchange(kind="window")`'s permutation test is the standard one, so its
  size is about `alpha` (task 278): a report flags when fewer than
  `floor(alpha·(n_perm+1))` draws reach its statistic, counting the
  observed statistic as one more draw, so a report tested against draws of
  its own windows has a size of that count over `n_perm + 1`, at most
  `alpha` (1/21 = 0.0476 at 20 draws and alpha 0.05, 0.0498 at the default
  200). The critical value is drawn after a report and held for
  `permute_every_rows` reports, so the size is near that, not held to it:
  5.1% measured at alpha 0.05 and 200 draws. The old critical value, the `ceil((1−alpha)·n_perm)`-th
  draw, had a size of 0.0952 at 20 draws and alpha 0.05, and 0.0476 at alpha
  0.01, nearly five times alpha. Over 200 iid streams the measured rate is
  within 1.4 standard errors of the new level at every alpha tested. A
  loaded state keeps its critical value until the next redraw. On
  REGIMES.md's break study the window detector's false alarms fall from
  53.67 to 44.70 per 1000 quiet rows, with a median delay of 30 rows
  instead of 25.
- `sgd`'s `clip_gradient` and AdaGrad's epsilon are in units of the
  target's own spread under the squared and Huber losses (`clip_gradient ×
  s_y`, no clip before the target has a spread; `1e-8 × s_y`), so a target
  scaled by a power of two fits as the unscaled one, scaled, to the bit. As
  constants in the target's units, the default clip bound every gradient of
  a target in the millions (its fit up to 8.25 of the target's spread off
  the unscaled one, scaled, over 50 streams), and AdaGrad's epsilon left a
  target near 1e-6 off by 6.4e-4 of its spread (task 278, D1, D2).
- `sgd` takes a target's level into its intercept: under an identity link
  with an intercept, the intercept takes the running mean's step in place
  of its gradient's while that gain is the larger (and over the first 22
  rows), and the first learned row's whole residual. A level now costs
  rounding: at a level of 1,000 the worst of 50 streams went from 2.49 off
  least squares after 8,000 rows to 0.0077, and the quantile loss at a level
  of 3 from 0.21 to 0.043; 200-row groups at a level of 10 scored R² 0.44
  where they scored −47,000 (task 278, D-S).
- `sgd` at a learning rate past its stability bound no longer diverges
  quietly: each target keeps its recent steps' gains `q = lr·(w·c·|z|² +
  l2)`, and while the mean of `q²` exceeds twice the mean of `q` its
  predictions are withheld as `unstable_rate`, with a notice. At a constant
  rate of 0.5 on five standardized features the last 1,000 of 20,000 rows
  had served an error 36,000 times the target's variance with nothing said
  (1.3.0's wheel, re-measured on that stream; task 278, D8). Each gain after a target's first enters the sums bounded
  at the larger of 2 and four times their running mean, so one wide row
  after the first cannot hold the output: whole, one row at 100 times a
  feature's spread withheld the next 1,075
  rows of a stable rate (3,736 at 10,000 times), and now withholds none; a
  rate whose every gain is high still trips the gate (task 282, M1). The
  sums' memory stays a half-life of 100 stepped rows, a count of rows
  because the verdict estimates an expectation from the rate's rows: the
  fit's own memory, a handful of rows near the bound, withheld 6-11% of a
  stable rate's rows and served a third to a half of a diverging one's.
  Under the squared and Huber losses a calm gate rests (task 314): once a
  target's sums hold two half-lives of rows and the gains' mean square is
  at most their mean, half the bound or less, it takes no gains but a
  probe's every 8th row, and wakes where the probe passes twice the resting
  mean or a row's residual passes 8 of the target's spreads; awake, it
  rests again only after 100 gains, once calm. On five standardized
  features over 10 streams, a rate raised after 2,000 rows from half the
  bound to 1.15 times it was first withheld within a row of where a gate
  kept awake withheld it, and from 0.3 to 1.5 times within 27 rows (65 to
  99 rows after the change, the awake gate's range). A rate near the bound
  is never calm and never rests.
- `hmm`'s `transition_prior` docs say the prior pulls harder than its
  pseudo-count (at 10 and 4,000 rows the matrix is 0.088 from the truth at
  the 95th percentile, against 0.006 from the pseudo-counts alone, because
  the counts are read through the matrix being learned; still consistent:
  0.035 / 0.016 / 0.0066 at 4,000 / 16,000 / 64,000 rows at the default),
  and that the lockout at 0 shows at only 3 sd separation (7 of 50
  streams). `bocpd`'s `robust_beta` states its trade over 50 streams with a
  four-sigma shift: all found within 6 rows at 0.1; all at 0.15, worst 16
  rows late; 38 of 50 at 0.2, worst 120 late; one at 0.3; none at 0.5
  (task 278).
- `kalman` with the noise learned (no `obs_var`) holds its covariance in
  units of the noise, so its gain never reads the noise estimate, and its
  intercept's prior is diffuse (task 278). The estimate in the gain weighed
  each row by the inverse of the noise as it stood before the row, so a
  burst of large residuals captured the fit: with no process noise, 20% of
  the first 500 rows 50 too high held the slopes at [−25.5, 33.6] against
  least squares' [4.1, −1.4] on the same rows (seed 31); after a change of
  regime the fit stayed 45.7 of a 46 gap away, and Cauchy noise in the first
  rows left it 658 off and growing. It is now Bayesian regression on the
  same rows: over 50 seeds at 8,000 rows within 0.0103 of least squares with
  outliers and 0.0284 with Cauchy noise. A level in the target also set the
  noise and the prior through the first innovations (predictions 0.019-0.032
  of the target's spread off the unshifted fit at a level of 1e4); every
  prediction now moves by the level, to rounding.
- A reverting `kalman` whose update at the input bound rounded a variance to
  exactly 0 beside covariances that were not 0 kept that invalid
  covariance, so `predict` withheld a row (NaN) that `step` predicted
  (−1.5e82, on features and weights of 1e100). Such a covariance is now
  sized again, as a negative variance is (task 278).
- The builders of the thirteen kinds that fit no regression say that
  `fit_intercept`, which they accept, has nothing to act on (task 278).
- **A captured `huber` or `sgd(loss="huber")` fit is freed by the refit of its first rows** (task 277). Before, a share of one-sided wild rows could hold a stream's one-pass fit far from the converged Huber fit for good (see *Changed*).
- A formula target's saved state is the same bytes whatever the layout of
  the input's text columns in memory (task 278). A session or text column
  read from parquet carried a data buffer its inline values did not need,
  and the held rows were written with it, so the command line, which reads
  parquet, saved a state of different bytes than `ModelBank.fit_predict` on
  the same rows; every value, prediction and continuation was already the
  same.
- `corrchange`'s `monitor` critical value keeps its precision in either
  tail (task 278). It was solved from `1 − alpha`, which a double holds only
  to about 1e-16 absolute, so it was off by 5.9e-7 relative at a per-pair
  level of 1e-12 and 2.8e-10 at 1e-8, stopped rising at 4.366 below about
  1e-16 (the true value is 4.835 at 1e-20 and 18.594 at 1e-300), and was off
  by 3.3e-12 at 1 − 1e-6. Below 0.01 it is now solved on the Kolmogorov
  survival series against `alpha`, above 0.99 on the theta-function series,
  and is within 1.2 ulps of a 50-digit reference from 1e-300 to 1 − 1e-12.
  From 0.01 to 0.99 it is unchanged to the bit, so saved states at the usual
  levels continue where they were; a Bonferroni share below 0.01 moves by a
  few ulps toward the true value.
- `po.stream.refresh_time`'s docstring lists the `group` and `keep`
  columns and their places in the `pairs=True` output (group first, keep
  last; `a` is the pair's series listed first in `names`), and says plainly
  that when a `.head(n)` ends among the points one tick completes for
  several pairs, the points it leaves out are returned neither by the slice
  nor by a run resumed after that tick (task 278).
- On a stream with no clock column, a cadence counted on the clock starts a
  row before the first row, as `coef_every` does, so `X_every=n` and its row
  cap `max_rows_between_X=n` give the same schedule (task 278, D13).
  `micro`'s `prune_every=n` checkpointed one row after
  `max_rows_between_prunes=n` for the whole stream -- with `prune_every=7`
  on rows 7, 14, 21 and 28 (from 0) where the cap checkpointed on 6, 13, 20
  and 27 -- so `prune_every=100` was not the default's every 100 learned
  rows. `ewridge`'s, `lasso`'s, `huber`'s and `quantile`'s `solve_every` had
  the same one-row offset
  until their first solve at `min_weight`, seen in `coef` and
  `support_coef`. Streams with a clock column are unchanged, and saved
  states load and continue as before.
- A weight or target of finite magnitude above `1e100` is read as missing,
  as the README says, instead of being refused (task 278, D-WB): a weight
  of `-1e101` was refused as "a negative value" on every model that takes a
  weight, `±1e101` by `rcov` as neither 0 nor 1, a target of `±1e101` under
  `strict_binary` and `-1e101` under `loss="poisson"`, and a `bocpd`
  `hazard_col` value of `-1e101` as not above 1 rather than falling back to
  `hazard`. Each check now reads only usable values; a usable value that
  breaks its rule is still refused by row, at `±1e100` itself too.
- `po.eval.diebold_mariano` and `po.eval.clark_west` with `half_life`, and
  `po.eval.seqtest`, refuse a `name` the frame already has, naming the
  column; Polars' `with_columns` used to replace that column -- the target,
  or a spec's output -- without a word. With `half_life`, a frame holding a
  column `dm_<target>` or `cw_<target>` had that column's values returned as
  the statistic and lost the column, and a `name` spelled like one of the
  functions' working columns returned no result column at all; both now give
  the right statistic and keep the frame's columns (task 278).
- `deco` with `blocks` reported a finite `loglik` on rows whose block
  levels no correlation matrix holds, or holds only to rounding -- warm-up
  rows where the levels rest on one or two rows. The value was meaningless
  (-4.9e5 to -8.8e18) and depended on the order the blocks were listed in
  (-2.3e8 in one order, -2.6e12 in the other on one stream). `loglik` is now
  null where the `K x K` system the density solves factorizes only with a
  shift on its diagonal, or where its condition passes the point at which
  the solve's forward-error bound reaches 1 (`3K·γ_{3K+1}·‖H⁻¹‖₁ ≥ 1`).
  Every other row's `loglik` is unchanged to the bit (218,872 rows over 183
  test streams); one block is unaffected (task 278).
- The refusal of an `ew_class` label listed among its features calls it the
  label, not the target.
- A negative `block_rows` or `preavg_rows` given to `po.spec.rcov` is
  refused with the real floor -- 1 for `block_rows`, 2 (3 under `psd=False`)
  for `preavg_rows` -- rather than ">= 0".
- `po.spec.corrchange`'s refusal of `n_perm` above 2^20 says why: the draws
  are held to take their quantile, and each is a pass over both blocks.
- The docs now state that `ew_cov`'s `lag_corr` reads null on a group's
  first two rows (one row has no variance, and `min_weight` is floored at
  2), then 0.0, not null, while the group has learned no more than `l` rows;
  that `audit` records the clock as fed, so a
  numeric `session_gap` changes nothing it counts; that `corrchange`'s window
  kind cannot flag on its first report after the windows fill or refill;
  that `hmm` with `transition_prior=0` and `learn=True` can lock out an
  extremely separated state; and, in `po.stream.with_windows`'s `like=`,
  that a skipped row is one whose feature or weight is null, NaN, infinite
  or past 1e100 (task 278).
- The windowed CUSUM and CUSUM of squares (`emit_breaks` with a memory)
  are divided by their null's share of the plain variance as far as their
  sums have filled, not by the filled share from the first row (task 278,
  D-B5). A young sum holds little of what the fit's mean spreads a level
  over, so its variance is nearly the plain sum's, and it read too wide
  until its sums had filled their memory. On clean Gaussian streams beside
  `ewridge` at a half-life of 200, the share of the first 150 rows after the
  diagnostics' readiness past 1.96 fell from 6.5%-34% (`cusum`, memories 50
  to 800) and 11%-16% (`cusum_sq`) to 6.1%-6.4% and 6.2%-6.7%; 300 to 600
  rows in, from up to 23% and 15% to 5.0%-5.9%; filled, it is about 5% as
  before. `sgd`'s CUSUM of squares read 15% there and now 6.1%. The share
  is read from the sums' own weights, so no saved state changes; values
  move only while the sums are young, by up to a factor of 0.71 on the
  first row at the default memory, and once filled equal the old values to
  the bit with unit weights and within 1e-6 under uneven weights.
- `ewridge` withholds a fit whose normal equations are too nearly singular
  to keep a digit, and says so (task 278). Past a condition of `1/u` a
  Cholesky factorization does not always fail -- rounding can leave the
  matrix positive definite -- and the coefficients then came out wrong by
  more than their own size with nothing said: two features equal to within
  `1e-11` of their spread gave slopes of -364.1 and 363.1 for a truth of 1
  and -2, silently on 19 of 40 seeds, and NIST's Filip kept no correct
  digit. Each factorization that needs no jitter now estimates `‖H⁻¹‖₁` of
  the system scaled by its diagonal (Hager and Higham's estimator, LAPACK's
  `dlacn2`, from the factor in `O(k²)`, behind a comparison-matrix bound
  that settles most systems at one solve's cost); where the solve's
  forward-error bound reaches 1, `3 k γ_{3k+1} ‖H⁻¹‖₁ ≥ 1`, the fit is
  withheld -- `coef`, `support_coef` and the predictions null -- and counted
  in `solve_failures`. NIST's solvable designs sit seven orders of magnitude
  inside the limit, and every other solve is unchanged to the bit.
- `po.gram.solve(standardize=False)` is accurate whatever the features'
  units (task 278): it diagonalized the raw Gram with `eigh`, whose
  eigenvalues are accurate only relative to the largest, so features from
  1e-10 to 1e10 put the coefficients off by up to 8.9 times their size and
  NIST's Longley kept 6.4 digits; the system is now scaled by its diagonal
  first (9.4e-14 at most, 12.0 digits on Longley).
- A negative `jitter`, `noise_stride` or `iv_stride` given to
  `po.spec.rcov` is refused as needing to be at least 1, the real floor; it
  was refused as needing to be at least 0, and then 0 was refused as well
  (task 278).
- `lasso`'s `tol` was in the target's units (task 278): the coordinate
  descent stopped when no standardized coefficient moved by `tol`, and those
  coefficients are in the target's units, so a target near 1e-9 met the
  default after a sweep with no descent counted unconverged (0.20 of the
  target's spread off at y×2^-30, 1e-3 at 2^-20) and a target in the
  millions could not meet it above its rounding. A sweep now ends the descent
  when no coefficient moves by `tol` times the target's spread (its standard
  deviation, or its root mean square without an intercept): a target and
  penalties scaled by a power of two give the same fit scaled, to the bit,
  with the same `solve_failures`. `po.gram.lasso_path` follows the same rule.
  Outputs move only where the target's spread is not 1, by at most 7.8e-10
  in a prediction or coefficient on the release probe. A `lasso` state saved
  by 1.0-1.3 loads and goes on within 1e-9 of this build's own, not to the
  bit.
- `po.gram.lasso_path` returned a penalty whose descent ran out of its
  `max_iter` sweeps with nothing to say so (at a condition of 4e8 and a
  penalty of 0.001, 5 and 1,000 sweeps both left a KKT violation of 7.8e-9
  against the rule's 2e-10); it now raises a `ReadinessWarning` naming each
  such penalty (task 278).
- `kmeans` and `hmm`: the default seeding, `init="lloyd"`, runs Lloyd's
  passes from each of its ten starts until no row changes centre, at most
  300 passes, where it stopped after ten wherever they had reached (task
  278). A start stopped at the cap is counted in `solve_failures`, which
  `kmeans` now reports. On eight overlapping blobs in two dimensions (500
  rows), 38 of 50 seeds kept centres that were not a fixed point, up to 0.12
  noise standard deviations off, and nothing said so. A model seeded from the
  same rows may now number its clusters or states differently even where it
  finds the same centres, so read labels by their centres, not their numbers.
  A `kmeans` state saved before it seeded seeds by the new rule after
  loading; one saved after seeding goes on exactly as before.
- These values are refused, each with the reason in the message (task
  278): `min_weight=inf`, which withheld every row for good while the model
  kept learning; a `marginal` `bin_edges` that gives no feature an edge, such
  as `[[]]` (one feature without edges beside others that have them is still
  taken, and reports a single bin); a `kmeans` `dead_frac` of 0.5 or more
  (its entry above has why); `emit_averaged` with one slot
  per target, as `emit_selected` already was; a `corrchange` `bandwidth`
  above `window_rows`, which adds no lag and drives the long-run variance
  toward 0 (on independent noise the statistic's median went from 1.8 at 20
  to 12.5 at 1,000). A state saved with any of these values still loads.
- `bocpd`'s refusal of `warm_rows` beside both priors names the keywords the
  builder takes, `mean_prior` and `covariance_prior` (task 278).
- `drift_action="reset"` starts the model over exactly (task 278): from
  the row after the one that fired, every output field equals what a fresh
  bank fed those rows returns. That row read the clock step since the row
  that fired, which a fresh stream's first row does not have, so the rebuilt
  model decayed by it: `rls`'s prior moved predictions by up to 2.5e-3 at
  `delta=1` and 8.0e-3 at `delta=100` (3,000 rows, `half_life=200`),
  `kalman` with a fixed process noise by up to 4.7e-3, every model's
  `settled_frac` counted the extra step, and the diagnostics began folding
  residuals a row early (`calibration_slope` up to 0.86 apart on `kalman`
  with a mean-reverting slot). `learned_clock` on that row showed the clock
  of the row that fired; it is null, as documented.
- `drift_action="reset"` under an `embargo` starts the model over exactly
  too (task 282). The detection fires as a held row is released,
  and the first held row behind it read its clock step from the row that
  fired, so the rebuilt model decayed by it: `rls` at `delta=100` predicted
  up to 1.1e-2 away from a fresh bank fed the rows after the one that fired
  (a slope break, `half_life=200`, an embargo of three steps). It reads 0
  now, and the rows scored before it is released read the held rows' clock
  without that step, so `pred`, `coef`, `weight_sum` and `settled_frac` are
  the fresh bank's. The residual diagnostics still read the scores the held
  rows were shown, which the model before the reset made. A row that
  releases the row that fired and the one after it shows the second's clock
  in `learned_clock`, where it was null.
- After a drift reset, a skipped row right after the one that fired left
  the next row at a clock step of 0; a fresh bank fed those rows steps it
  from the skipped row, and so does the stream now. The row after a clock
  reset on a skipped row read a step of 0 too, where it steps from that row
  (task 282).
- A chunk refused after one of its new groups crossed `refit_budget` took
  back the groups and their reservations but not the notice naming that
  group: `notices()` named a group the bank had forgotten, and the group
  that crossed the budget in the next chunk was never named (task 282).
- After a reset, the notices that a `min_weight` or `max_error_inflation`
  is not met bound the rounding of the weight they project from by the rows
  the rebuilt model has learned, not by every row of the stream (task 282).
- `po.stream.with_windows` refuses a `session_gap` without `session` and a
  `restart_after_step_back` without `clock`, as a spec does; each was
  accepted before and did nothing (task 278).

### Performance

- `ewridge` no longer runs a solve its weight schedule brings due while the
  fit's weight is below `(1 - ln 2 / 50)(1 - 2^-16)` of the floor, the least
  of a row per coefficient (`k + 1`, `k` without an intercept), `min_weight`
  and each target's own threshold (task 311; stated exactly in task 313):
  until the next solve comes due, the rows learn less than `ln 2 / 50` of
  the weight, so each stays below the floor, withholds its prediction and
  could not read the solve. The schedule moves on as after the solve, so
  every residual, spread, weight and Gram, and every prediction outside the
  two corners under *Changed*, is the same to the bit. At 1,000 features, on
  arm64 against the 1.3.0 wheel (p25, one thread): a default fit of 2,000
  rows runs 7.6 times as fast (1.02 before), and of 20,000 rows 1.37 (1.09);
  `solve_every = 256` with `gram_block_rows = 256` goes from 0.10 to 0.78 of
  1.3.0 on 2,000 rows, and from 0.48 to 0.96 on 20,000; on the whole pool,
  `scripts/wide_benchmark.py`'s 2,000-row stream reads 0.62 (task 314,
  below). The saving is in the stream's first solves, so a long stream
  gains little.
- `drift_action="reset"` restarting a stream as a fresh bank from the next
  row costs a few instructions a row in the bank's loop (task 278): counted
  with Valgrind, 6 a row on the cheapest model's bank path, +0.74% on a
  `seqtest` bank and +0.09% on a formula target.
- Scoring a held row over the clock since the newest learned row costs
  about 9 instructions a row in the bank's loop (task 278, D11): counted
  with Valgrind, +0.44% on a `seqtest` bank and +0.16% on a formula target.
- An explicit cadence's first period costs a wide model more solves in its
  first 256 rows (task 278): about 145 more at 1,000 features. Since the
  solves its weight cannot read are skipped (task 311, above),
  `scripts/wide_benchmark.py`'s "solve every 256" on its 2,000-row stream at
  1,000 features runs at 1.52 and 1.12 times 1.3.0's rate on one thread
  and the whole pool on arm64, where the first period alone had taken it
  from 11.0k to 1.5k rows a second. With `gram_block_rows = 256` beside it
  the first period's solves are still most of the stream: 0.93, 0.87 and
  0.79 of 1.3.0's rate at 200, 500 and 1,000 features on one thread, and
  0.94, 0.85 and 0.62 on the whole pool (best of three, interleaved with
  1.3.0 built on the same machine; the pool's 1.3.0 rate at 1,000 features
  is 3.0 times its one-thread rate, this build's 2.3). `solve_every=inf`
  pays none.
- **Rows that are slower than 1.3.0 on arm64, with their causes** (task
  314). Through the bank, against 1.3.0 built on the same Apple M4 Pro, by
  the best of four runs interleaved with it, in the default and an aligned
  code layout, each confirmed by a second set of four (`sgd` is above):
  - The bank's loop does more on every row: it keeps the clock a
    `drift_action="reset"` restart reads, scores a held row over the clock
    since the newest learned one, holds an embargo's rows, reads the
    ungated prediction the residual spread learns from while a model is
    below its floor, and checks each target against the input bound. Each
    is a few instructions (the entries above), and together, profiled on
    the thread that runs the rows, they take the bank's own loop from
    about 19 to 24 ns a row. A cheap row shows it: `seqtest` 3.4% and 2.4%
    slower (64 to 67 ns), `pa` at 20 features with `standardize=False`
    3.3% and 3.3% (113 to 117 ns), and `ewridge` at 20 features with 10
    targets 2.2% and 0.8%, whose loop does it for each target, beside
    `ewridge`'s own per-target readiness. Against x86-64's 1.3.0, by
    instructions and time, `seqtest` and `pa` are not slower.
  - `kmeans` is 3.1-3.7% slower on the benchmark's 200,000 rows at 4 and 20
    features, both layouts. The cost is its greedy k-means++ placement
    (*Changed*), once a stream: about 1 ms at 4 features and 2 ms at 20.
    A row after it steps about 1 ns faster than 1.3.0's, and the bank's
    loop adds its 2 ns.
- The bank's residual spread reads one extra prediction a row while a
  model's weight is below its `min_weight` floor, and each stream keeps
  about 16 more bytes (task 278).
- The anchored sketch adds one division a row per target (a sketch's add
  and read 9.6 to 11.6 ns; `huber` at 20 features within noise, 166.4 to
  166.8 ns a row) and 16 bytes per sketch (task 278).
- `quantile` keeps a sketch of `|e|` per target for its band's scale: about
  5% more time a row at 20 features (0.60 to 0.63 ms per 1,000 rows,
  measured natively), and about 9 KB more state per target (task 278).
- `sgd`'s step keeps each target's spread, step gains and level under the
  squared and Huber losses, on by default (task 278): the clip in the
  target's units, the level rule and the unstable-rate gate. It is work a
  row does, not a delay. Through the bank, against 1.3.0 built on the same
  machine, by the best of four runs (default and an aligned code layout):
  `sgd` at 20 features with `standardize=False` is 9.2% and 10.0% slower
  on arm64 (an Apple M4 Pro, 120 to 132 ns a row), and 11.2% and 11.7%
  on x86-64 (an Intel Xeon under Linux, the best of three in each of
  eight rounds); with `coef_min=0, coef_sum=1` 3.9% and 3.2% on arm64,
  and 5.1% and 5.1% on x86-64. Counted under Valgrind on x86-64, the raw
  row did 394 more instructions a row than 1.3.0 (1,133 to 1,527, +35%)
  before the gate rested: the step gain's `|z̃|²` about 100, indexing each
  target's state 50, the spread's update 45, the gains' and the level's
  sums 40 and 25, the curvature 30. A calm gate now rests (*Fixed*). On
  x86-64 that takes the raw row to 1,341 instructions (+18% on 1.3.0) and
  its native step from 97 to 89 ns (73 ns in 1.3.0). On arm64 the step
  itself takes about 5 ns more natively (31 to 36 ns), the gate about 2 of
  them, and resting takes 0.7 ns off. Through the bank, resting is within
  the runs' scatter on both (0.1-0.9% on arm64): what remains is the
  spread, the level and the bank's loop (below). The standardized default,
  which reaches the AVX2 lanes on x86-64, counts 20% fewer instructions
  than 1.3.0 there.
- `holt`'s step also updates the line fit's three sums, a few operations a
  row; no change measurable at the bank (task 278).
- **The refit's buffers, and the bound on them** (task 277). Measured with 150-row groups, two targets and 20 features, fed from parquet. Each cell gives peak resident memory after the fit, then the saved state:

| groups | refit off | default (256 MiB) | `refit_budget=inf` |
|---|---|---|---|
| 5,000 | 660 / 126 MiB | 749 / 178 MiB | 1,084 / 435 MiB |
| 20,000 | 1,625 / 502 MiB | 1,641 / 556 MiB | 3,161 / 1,741 MiB |

  - The 20,000-group figures are the median of three runs, which spread by up to 130 MiB.
  - A row after the refit costs what it did, within 2%.
- `deco`'s blocked `loglik` check costs about 500 to 1,100 instructions a
  row with 2 to 5 blocks, 3-5% of the row; one block pays nothing (task 278).
- Reading the windowed CUSUMs' young share costs about 60-90 ns a slot and
  row under `emit_breaks`, about 3% of such a row (task 278, D-B5).
- `ewridge`'s condition estimate costs 4.3% at 5 features (135.9 -> 141.7
  ns a row), 7.6% at 20 (288.9 -> 311.0) and 1.8% for the 50-feature,
  10-target blocked case solving every 400 rows (556.1 -> 565.9), measured
  natively, best of seven runs interleaved with the previous build (task
  278).
- A readiness gate that no longer holds learning back costs a little on
  each row (task 278): `huber`, `quantile` and `sgd(loss="huber")` count
  each target's first rows against the model's own floor of a row per
  coefficient, and forget a history aged below the smallest normal double;
  `ewridge` checks each target against its own floor beside `min_weight`.
  Counted natively in instructions, the change cost `huber` 1.0% a row at
  20 features and 2.0% with three feature sets, and `ewridge` 0.9% at 5
  features. Reading the floor once a row rather than up to three times
  takes back 0.3% and 0.9% of `huber`'s, and the gate's own work is now
  within 0.3% of the old path's for `huber`, `quantile` and
  `sgd(loss="huber")`, to the bit (task 281).
- Seeding with `init="lloyd"` at 500 rows, 8 centres and 400 features
  takes 56 ms on separated blobs (from 97) and 91 ms on overlapping ones
  (from 98). `init="k-means++"`, now greedy (four candidates a centre at 8
  centres), places its centres in 2.8 ms there, where plain k-means++ placed
  them in 0.8 ms, and its seeding row, the placement and the replay of the
  500 rows, takes 3.9 ms (medians of one native run, 2026-10-31; task 278,
  re-timed in task 282).
- Under `drift_action="reset"`, which rows show a null `learned_clock` is
  read from the rows the instances restarted at, one comparison a row; each
  learned row read every slot's drift flag at its output row, a pass over
  the slots of every instance (task 282). The step a fresh stream
  reads after skipped rows costs one more clock step on each skipped row
  under `drift_action="reset"`, and each row's plan in a chunk carries 8
  more bytes, 128 from 120, still the 16 doubles a learning run's length
  counts it as. Under an `embargo` a held row keeps 8 more bytes in memory
  (saved only when nonzero), and with `drift_action="reset"` a chunk keeps
  16 bytes a row more while it runs.
- The refit's weighted least squares, which `sgd(loss="huber")` runs at
  each IRLS pass, centres each row once before its Gram, not once per
  product (task 282): the same products to the bit, and 40% fewer
  instructions on the refit's benchmark under Valgrind on x86-64 (112.3M
  to 67.8M). The per-slope ridge had cost it 2.1%, all of it a pointer
  the centring loop spilled to the stack and reloaded on each element.
- `sgd` steps a row in fewer instructions, bit for bit (task 284): its
  per-feature loops index without bounds checks, a slope's gradient is no
  longer tested apart from the coefficient it makes at a shared rate (a
  gradient that is not finite makes that coefficient not finite, which is
  refused on the same slot), and the target spread's update and the dot
  product are inlined. On arm64, natively, over the 1,000-row budget
  block: 17% fewer instructions under the squared loss (98 to 83 µs) and
  15% fewer under Huber's. `pa`, which shares the spread's update, takes
  5% fewer.
- Every model steps a row into the bank's kept buffer, bit for bit
  (task 285). `OnlineModel::step_into` is now the method a model
  implements, with `step` provided from it, so no model allocates its
  answer a row. Fifteen did, a heap allocation and a free a row: `holt`,
  `ftrl`, `rls`, `kalman`, `micro`, `lasso` (its `lam_selected` too),
  `huber`/`quantile`, `bocpd`, `hmm`, `deco`, `corrchange`, `ew_class`,
  `audit`, `marginal` and `rcov`. On arm64, natively, over the 1,000-row
  budget block: `holt` takes 48% fewer instructions (32 to 22 µs),
  `micro` 19%, `ftrl` 11%, `deco` and `lasso` about 10%, and `huber`,
  `quantile`, `rls`, `bocpd` and `hmm` 6-7%. The costliest models move
  under 1%.
- The robust refits cost less, bit for bit (task 287). `sgd`'s Huber
  refit builds its weighted least-squares system in register blocks over
  its lower triangle, the only part the factorization reads. The refits'
  weighted median scale is found by selection, not a sort: the sort is
  kept for values within its rounding of half the weight. `huber`,
  `quantile` and `bocpd` (full covariance) build only the lower triangle
  of the systems they factorize. On arm64, natively: `sgd`'s refit takes
  52% fewer instructions and 42% less time at 20 features, `quantile`'s
  refit 10% and `huber`'s 5%, and a `huber` or `quantile` row 3-5%.
- `EwQuantile`, the sketch behind every MAD scale, the Huber cut of
  `huber` and `sgd`, `quantile` and `ewm_quantile`, reads a value's bucket
  off its float bits and a bucket's representative from a 64-entry table,
  bit for bit (task 288). Neither step uses `floor` (a library call on
  baseline x86-64) or a division, and both sat on the chain from the
  scale to the step. `sgd`'s per-feature step in the caller's units runs
  out of line, with no register spills. On arm64, natively: `sgd` with
  Huber loss is 16% faster, `marginal` with Huber bins 14%, and `sgd` 3%.
- `bocpd` reuses its per-row working space and the runs it prunes, bit for
  bit (task 292). A row allocates nothing under the diagonal emission (16
  allocations before) and one factor per run under
  `covariance_type="full"` (about 72 before): about 50% fewer instructions
  and 50% less time on both budget cases, on arm64, natively.
- `rcov`'s kernel estimator walks each lag's block once, adding the same
  products in the same order (task 292): 9% fewer instructions and 17% less
  time on arm64.
- Copying features into rows no longer zeroes an 8 KiB scratch on every
  copy (task 292). A grouped bank copies one row per group, so
  `bank_ewridge_k5_groups` takes 8% fewer instructions and 13% less time.
- `ew_cov` writes its covariances and correlations into slots sized once
  a row, bit for bit (task 293): 19% fewer instructions at 20 features, 8%
  with lags (11% less time), and 13% on the 20-feature wide bank, on arm64,
  natively. There the correlations' divisions bound the row's time.
- Every solve with fewer than 256 right-hand sides runs without building a
  list of one band, and `ew_class` keeps its scoring buffers between rows,
  bit for bit (task 293). `ew_class` allocates twice a row where it
  allocated 15, and is 23% faster at three classes and 20 features; `hmm`
  is 12% faster, `deco` 11%, `bocpd` with full covariance 6%, `quantile`
  4%, on arm64, natively.
- `holt` is faster: its divisions on the row-to-row chain are now
  multiplications by kept reciprocals, and the choice of trend gain is
  branch-free (task 291a). On x86-64 it is 19-23% faster where that choice
  is a coin flip from row to row, 4% faster once settled, 7% slower in a
  regular clock's warm-up, and 14% faster than 1.3.0. On an Apple M-series
  core the budget case runs 45% faster.
- `sgd` and `pa` standardize their features four at a time in AVX2 lanes,
  from 12 features on x86-64 CPUs that have it, with the same bits as
  before (task 290): 10.6% (`sgd`) and 10.9% (`pa`) faster, measured on
  x86-64. Other CPUs and narrower rows are unchanged.
- The co-moment update every `EwCov` makes does `k(k+1)/2` entries where it
  did `k²`, and `ew_cov` reads its pairs four columns at a time (task 294).
  On arm64, natively: `huber` at 20 features takes 8% fewer instructions
  and 7.6% less time, its refit 14.7% less time, `ewridge` at 20 features
  3.5% less, `ew_cov` with lags 5.6% less, and `ew_cov` 10% fewer
  instructions (its correlations' divisions bound its time).
- `ew_cov` sizes each row's output once and writes every statistic into
  its slots, where it zero-filled them first, with the same bits as before
  (task 295). On arm64, natively, `ew_cov` at 20 features takes 7.9% less
  time, `ew_cov` with lags 3.0% less, and the 20-feature wide bank 4.6%
  less; the zero-fill was a real memset on x86-64 too.
- On x86-64, the co-moment update every `EwCov` makes covers whole rows
  again below 10 features, where a lower-triangle row is too short to fill
  the vector loop, with the same bits as before (task 295). Other CPUs keep
  the lower-triangle rows, which measured as fast or faster at those widths
  on arm64.
- On x86-64 CPUs with AVX2, the exponentially weighted means and variances
  behind `sgd`'s and `pa`'s standardizing update four slots at a time from
  8 slots, and `sgd(loss="huber")`'s refit sums its Gram four entries at a
  time, both with the same bits as before (task 296). Measured on x86-64
  at the 25th percentile of time: the refit case is 16.6% faster, `pa`
  7.2% and `sgd` 4.6%; `sgd(loss="huber")` is 3.6% faster with each
  function's alignment held fixed, and within code-layout noise in the
  default build. Rows narrower than 8 slots run as before. Other
  architectures run the same machine code as before; an x86-64 CPU without
  AVX2 runs the new lanes one slot at a time from 8 slots, with the same
  bits.
- `huber` and `quantile` solves stop allocating their working space: the
  band system, the right-hand side, the factor's matrix, the
  factorization's scratch, the data shares' lists and the coefficient
  table are kept and reused from one solve to the next, and a quantile
  fit's nudges rebuild their band system in the same buffers, with the
  same bits as before (task 297). Allocations a row fall from 0.83 to 0 on
  a 20-feature `huber`, from 2.55 to 0 under three feature sets, and from
  1.48 to 0.08 on `quantile`. On arm64, natively, by best block in both
  the default and an aligned code layout: `huber` under three feature sets
  30% less time, `huber` at 20 features 7-10% less, `quantile` 6-14% less.
  The allocator's cost per call had varied with the heap's layout from one
  process to the next, which is why two runs of one binary differed by
  0.5% in instructions on the feature-set case; that spread is gone. A
  model keeps one spare factor of each order between solves, about
  `k² · 8` bytes each, and drops them when a chunk ends.
- `hmm`, `deco`, `ew_class` and `bocpd` under the full covariance keep the
  working space of the factorizations they run on every row: a factor a
  row has finished with is written over by the next one of its order, and
  the factorization's scratch (for `hmm` and `deco`, also the matrix it
  reads) is kept where it used to be made and dropped, with the same bits
  as before (task 298). Allocations a row: `hmm` 22 → 15, `deco` 12 → 9,
  `ew_class` 2 → 0, `bocpd` under the full covariance 21 → 0. On arm64,
  natively, by best block in both the default and an aligned code layout:
  `hmm` 29% less time, `deco` 27% less, `bocpd` under the full covariance
  30-33% less, `ew_class` 5-6% less. A factorization by a caller that
  keeps no working space (`ewridge`'s solves, the refits, the diagnostics'
  tests) costs what it did before `huber`'s solves kept theirs. `deco` and
  `bocpd` keep one extra factor each, about `k² · 8` bytes.
- `ewridge` keeps the working space of its solves: a factor the next solve
  replaces is written over by a later factorization of its order, and the
  factorization's scratch is kept where it used to be made and dropped,
  with the same bits as before (task 301). Two fewer allocations a solve:
  1.66 → 1.52 a row at the default cadence. On arm64, natively, by best
  block in both the default and an aligned code layout: `ewridge` at 5
  features about 6-9% less time, at 20 features about 3-5% less, and a bank
  over it 2-4% less. A factorization's matrix is no longer built out of
  line. A model keeps one spare factor per system while a chunk runs, and
  two where it keeps each solve's factor for the per-row leverage (a spec
  with `emit_se_coef`, `emit_error_inflation`, `emit_breaks`, `emit_tails`
  or `emit_influence`), about `k² · 8` bytes each, and drops them when the chunk ends; a model
  stepped directly, with no bank to end a chunk, keeps them.
- A `huber` or `quantile` model's refit of its first rows now rebuilds its
  co-moments at each pass in register blocks rather than one row at a time,
  with the same numbers to the bit (task 300). A 2,500-row refit at 20
  features ran 12-16% faster on an Apple M-series core, and a quantile
  fit's 3.5-5% faster. On x86-64 the blocks use AVX2 where the CPU has it,
  and otherwise the row-by-row update. Each pass also reuses the vector of
  the fit it replaced and walks the buffered history in place, which
  removes 15 allocations from a `huber` refit and 9 from a quantile fit's.
- `hmm` and `deco` keep their row's working vectors and allocate nothing a
  row (15 and 9 allocations before), `corrchange`'s monitor reads its
  span's rows where they are and copies a row once, the window operators
  keep each group's list of pending rows, and `ewridge`'s noise gate reads
  Kish's sizes without making a list, with the same bits as before (task
  304). Natively, by p25 in both the default and an aligned code layout:
  `hmm` 41% less time on arm64 and 32-36% less on x86-64, `deco` 54% and
  52% less, `corrchange`'s span-closing block 18% and 24-26% less, a
  bank over `ewridge` 3% and 2-3% less. The window operators feed 4-7%
  faster on arm64; on x86-64 they gain 5-6% in an aligned layout and are
  level in the default one. A window group keeps its pending list's
  capacity between rows, about 32 bytes.
- Wide `ewridge` fits run at 1.3.0's speed again (task 306). Every solve
  checks that its system still keeps a digit, and at 1,000 features the
  check's cheap screen never settled, so every solve also ran Hager's
  condition estimate: about five serial passes over a k² matrix, 19% of
  a default fit's time on one thread and 35% on four (2,000 rows, arm64).
  Where the system is a ridge over the live co-moments and the ridge
  alone keeps it inside the limit, the check is now decided from the
  diagonal, with a slack for the co-moments' rounding that grows with the
  rows learned, and gives the same answer the estimate would. A default
  1,000-feature fit runs at 1.04 and 1.01 times 1.3.0's rate on one and
  four threads on arm64 (it was 0.84 and 0.66), and 1.00 and 0.86 on
  x86-64 (it was 0.77 and 0.67); past its first 2,000 rows, 1.12 and 1.04
  on arm64, 1.05 and 0.96 on x86-64. On x86-64 the rest at four threads is
  the solve's own factorization, which runs on one thread as it did in
  1.3.0. Blocked co-moments (`gram_block_rows`), a window once a row has
  left it, `session_shrink`, `ridge_scale="sum"` and fits without an
  intercept keep the full check. `ewridge` at 5, 20 and 200 features takes
  4-9% less time a block on arm64, and 2-5% less on x86-64.
- The threaded rank-one update of wide co-moments (from 725 features, more
  than one thread) cuts its rows into bands of equal work, not equal
  rows: about 2% on a 1,000-feature fit at four threads (task 306).
- On x86-64 the whole-row rank-one update of narrow co-moments takes its
  rows as slices, without index checks: `ewridge` at 5 features 3.1% less
  time a block (task 306).
- `corrchange`'s window test runs each window's pairs over slices of the
  row, the means and the sums, in the same order: 6-9% less time a block
  on arm64 and 1-2% on x86-64 (task 306).
- A blocked `ewridge` fit (`gram_block_rows`) settles its condition check
  from the ridge in `k` reads, as a fit that updates its Gram row by row
  already did, where it ran the comparison bound and Hager's estimate on
  every solve (about five serial `k²` passes) (task 308). A blocked Gram's
  merge subtracts the residue of the block's rounded mean, a rounding no
  bound read from the matrix covers: a row of weight `1e-46` at `1e20`
  opening each block leaves the merged co-moments indefinite by `1.3e-7`
  where the row-by-row bound allows `1e-13`. So each merge now keeps, in
  `O(k)`, a bound on what its rounding left (per feature, beside the Gram,
  not in the state file), and the shortcut reads it. Every decision is the
  estimate's, and every output is unchanged to the bit. Ratio to 1.3.0's
  rate on one and four threads: a 4-block fit at 64 features 0.81 and 0.83
  → 0.95 and 0.93 on arm64, 0.75 and 0.69 → 0.85 and 0.91 on x86-64; a
  256-feature blocked fit past its first 2,000 rows 0.89 and 0.79 → 1.01
  and 1.03 on arm64, 0.91 and 0.82 → 0.96 and 1.01 on x86-64. The bound
  costs 0.4 µs a merge at 200 features and 2.2 µs at 1,000. A model loaded
  from a file rebuilds the bound at its first merge from the matrix itself
  and takes the long way until its decay has worn the loaded history below
  the ridge.
  The bound's merge forms no subnormal number. Its two underflow terms,
  near `2⁻¹⁰⁷⁴`, are absorbed into a `2⁻¹⁰⁰⁰` floor where they are
  negligible, and the choice between 0 and the term falls on one of its
  factors rather than on the product: compiled without a branch, a choice
  of the whole product formed a subnormal on every feature of every merge
  and discarded it, and on x86-64 each such operation takes a microcode
  assist of about 100 cycles. That had made a blocked fit with 10
  features about 4% slower on x86-64; it is now level with the fit
  before the bound (p25 −0.5% and −0.8% over ten heap layouts, in the
  default and an aligned code layout), and arm64, which runs subnormals
  at full speed, is unchanged.
- The bank's loop copies less a row, with the same bits as before (task
  309): a stream lends its fresh clock (kept for `drift_action="reset"`)
  to each chunk's schedule rather than copying it and storing it back,
  and copies it only where a drift detection restarts the models; and an
  instance keeps its row's output buffer in place rather than taking it
  out and putting it back each row. On arm64, by p25 in both the default
  and an aligned code layout: a grouped `seqtest` bank 1-3% less time, a
  grouped `ewridge` bank 0.4-3.6% less, an ungrouped `seqtest` or
  `ewridge` bank and a formula target 0.1-1.0% less. On x86-64 the
  grouped banks take 1-2% fewer instructions and an ungrouped `seqtest`
  bank 1.6% fewer.
- The instruction-count benchmarks build rayon's thread pool at the end of
  each model case's warm-up, outside the measured block, so a case's count
  no longer moves with the size of the process's environment (task 292).
  `corrchange` with a monitored span counts 1.7% more through glibc's
  multi-threaded allocator, its process now running threads as a
  production one does; the model's work is unchanged.
- Four rows that this release had made slower than 1.3.0 on arm64 are
  level with it again or faster, bit for bit (task 314). Measured through
  the bank against 1.3.0 built on the same Apple M4 Pro, by the best of
  four runs (three for the wide `ewridge` row) in the default and an
  aligned code layout:
  - `ew_class` with a tied covariance sums each class's lower triangle a
    row's run at a time, where it indexed every entry and checked both
    bounds on each (−8.9% and −3.6% before; +0.2% and +0.4% now).
  - `bocpd`'s prune moves only the runs it must, where it swapped every
    kept run with itself, and borrows its working space in place, where
    it made and dropped an empty one each row (4 features, `max_run=20`:
    −2.7% and −2.0% before; +2.5% and +2.3% now).
  - `ewridge` forms its solve's system on the co-moments' lower triangle
    and mirrors it, where it read each upper entry across the triangle's
    rows and divided it again (200 features, a solve every row: −2.2% and
    −3.5% before; +4.3% and +4.4% now).
  - `sgd` checks and takes a slope's step in one pass at a shared rate,
    where it formed each gradient twice (+0.9% and +2.2% against the build
    before).

### Known issues

- **At 20% one-sided wild rows, `huber` and `sgd(loss="huber")` stay
  captured in some streams.** That is the edge of Huber's breakdown: the
  wild rows, all on one side of `x`, are 40% of the rows there, and the
  refit of each target's first rows weighs every row by its residual from
  the one-pass fit those rows have already pulled. Over 50 streams of
  20,000 rows the default `huber_refit_rows=500` leaves 5 to 8 captured,
  the worst slope 0.85 off; at 15% none is. A longer first window,
  `huber_refit_rows=1000`, leaves fewer (task 282).
- **`quantile`'s refit can stop at its pass cap without settling.** Each
  pass re-reads the band's half-width from that pass's fit, and the pair
  can alternate between two values a few percent apart, the band trading
  a handful of rows. The fit stays within the span of that alternation and
  the refit is counted in `solve_failures`. Its fits match statsmodels'
  `QuantReg` on the same rows: 0.002 at τ = 0.5 and 0.008 at τ = 0.8 with
  wild first rows, against 0.16 and 1.6 without the refit. Of 5,760
  held-out streams, 15 reach the cap at the default ridge. At an explicit
  ridge the count is 85 at 1e-3, 695 at 1e-2, 2,522 at 1e-1 and 614 at 1,
  where the band's weight in the penalty moves with the band as well. The
  fit then wanders by up to 1.4 residual scales at 1e-1 (median 0.13).
  Holding the half-width at the stream's own scale settles every pass but
  fits wild first rows worse than no refit, so it was not taken (task 282).
- **On Windows on x86, each thread that runs one of faer's larger matrix
  products still commits memory of about twice the CPU's L3 cache**, as
  1.1.0's *Known issues* describes. faer's x86 product kernel stays on
  every x86 build, since it is the faster product, and keeps a packing
  buffer of that size on every thread that has multiplied; Windows commits
  all of it, where Linux and macOS back only the pages a product touches.
  A smaller pool bounds it: the commit is at most about twice the L3 times
  the bank's `threads=`. `docs/PERFORMANCE.md`, "faer's x86 kernel on
  every x86 build", has the measurements.

## [1.3.0] — 2026-10-24

### Added

- **`huber_scale` on `po.spec.huber` and `po.spec.sgd`** (`"mad"`, the
  default, or `"rms"`; on `sgd` it applies to the Huber loss alone and is
  refused by name beside another loss), and **`huber_scale_half_life`**,
  the scale's own memory, a number or a duration and a clock parameter,
  defaulting to the spec's `half_life` (task 271). A robust scale treats
  every row after a level shift as an outlier until its median has moved:
  with a fit half-life of 500 rows and a +20 shift, the mean absolute
  error over rows 200-400 after the shift is 19.5 at the fit's half-life
  and 14.6 at `huber_scale_half_life=100`, against least squares' 13.3.
- **`po.spec.huber(feature_sets=...)`**: named subsets of the features,
  each fitted from the same per-target sums and reported as
  `pred_<t>__<set>`, as `ewridge`'s are (task 272). A row's Huber weight and
  the residual scale come from the largest set's residual: the sets share
  one set of sums per target, which holds a row at one weight. The largest
  set is the plain Huber fit on its features to the bit when it holds every
  feature, or under the same explicit `min_weight` (the default counts the
  spec's whole feature list, so a narrower largest set starts predicting
  later, and the two fits part until the decay forgets the first rows: by
  up to 0.17 early and 1e-4 after 1,200 rows at `half_life=300` on the test
  stream); a smaller set is the weighted least squares fit at those
  weights. Sets of 5, 10 and 20 features cost about
  60% more a row than one fit (443 against 272 ns at 20 features). A
  `huber` with no sets fills its data shares only when they are read; its
  row is about 1.5% dearer than before sets and the emitted scale (252
  against 249 ns at 20 features, a solve every 20 rows).
- **`po.spec.huber(ridge_scale="sum")`**: the decaying prior on the sum
  scale, as for `ewridge`; at `huber_delta=inf` it gives `rls`'s
  predictions within 1e-9, so it is the Huber form of `rls` (task 272).
- **`po.spec.huber(emit_huber_scale=True)`** writes `huber_scale_<t>`, the
  scale each row's Huber cut is drawn in, read before the row's own
  residual enters it, so it can serve as a causal weight or scoring scale
  (task 272). It is null on a row the model does not read, one with a null
  or unusable feature.
- **`marginal(bin_stat="huber")`**: each bin's location is Huber's
  M-estimate of location, learned in one pass (task 272). A row counts for
  `w·min(1, c/|e|)` against the bin's location before it, with the cut
  `c = bin_huber_delta · σ_t` (default 1.345) and `σ_t` the target's
  exponentially weighted MAD about its own robust location, so one spike
  moves a thin bin by at most the cut times its share, where it moves the
  mean by its whole size times its share. Against statsmodels' converged
  M-location per bin on 20,000 rows in 16 bins it lands within 0.001,
  0.002 and 0.03 of the target's scale at 1%, 5% and 12% spikes, where the
  mean is off by 0.45, 1.5 and 3. `bin_n` stays the rows' weight;
  `bin_var_y` is the clipped mean square and `split_gain` reads both. The
  default `"mean"` is unchanged to the bit, as is `bin_huber_delta=inf`.
  Under `"huber"` a cell keeps 40 bytes instead of 32 and a row runs at
  0.75 to 0.9 times the mean's speed.
- **`po.ewm_quantile`**: the exponentially weighted quantile of a column
  over the window operators' windows, looking back or ahead with
  `reverse=True`, with or without a `window_size` (task 272). Each row is
  weighed as `po.ewm_sum` weighs it, and the result is within 0.78% of
  numpy's weighted `inverted_cdf` quantile. A hard window holds 24 bytes a
  row per operator: a row leaving restores the weights it kept, with no
  subtraction. The median of `|r|` over 0.6745 is a robust scale (the
  EW-MAD); WINDOWS.md gives the recipe and the rule for a scale of a target
  used as a weight (leave the label out until it matures). It costs 1.7 to
  1.9 times `ewm_mean` a row. The `with_windows` state is version 10 and
  still reads version 9.
- `docs/GRAM.md`, *Huber regression on a Gram*: Huber's algorithm H on one
  shared Gram, a Polars query each pass, reaching statsmodels'
  `RLM(scale_est="mad")` within 1.2e-6 on the slope in ten passes and
  3e-7 from twenty on (the 0.6745 the recipe rounds Φ⁻¹(3/4) to); why weighting only
  the cross-moments is not weighted least squares (slope −59.4 where the
  fit is 2.04), and why to start from a fit that has the target's level.
  GBDT.md names LightGBM's piecewise `huber` and XGBoost's smooth
  pseudo-Huber `reg:pseudohubererror`, with their slope set from the MAD
  (task 272).
- **`--output-layout flat`** on the command line (TOML
  `output_layout = "flat"`) writes each spec's output as `<spec>.<field>`
  columns, as a CSV already gets, in parquet, IPC and NDJSON; the default
  stays one struct column per spec (task 270). Polars' parquet writer
  encodes a struct's fields at several times the cost of plain columns: an
  `ew_cov` over 20 series (233 fields) ran through the command line at
  7,697 ns a row writing the struct to parquet and 1,274 flat. The frame
  `fit_predict` docstring, the README and RUNNER.md say to unnest a wide
  spec before `sink_parquet` (2,785 against 365 ns a row for the same 233
  fields).
- **`OnlineModel::step_into`**, a step that writes into a `Step` the caller
  keeps; its default goes through `step` (task 270).
- A weekly workflow checks `Cargo.lock` and `uv.lock` against OSV's
  published advisories, failing on a vulnerability in a crate the wheel or
  the command line links and reporting the rest (task 270).
- CI's test matrix runs every Windows leg on Windows Server 2022 as well
  as Server 2025, at Python 3.12 and 3.14: on Windows `exp`, `log` and
  `pow` come from `ucrtbase.dll`, which ships with the operating system, so
  a second Windows build holds each numeric bound to a second math library.
  Every CI job that can run on Windows, and every leg of the test matrix,
  first prints the machine it ran on (CPU model, L2 and L3, AVX2, AVX-512F
  and FMA, logical cores, OS build, and `ucrtbase.dll`'s or glibc's
  version), so a failure names its machine (task 273).
- A weekly workflow, `cpu-paths.yml`, tests the CPU paths one at a time
  rather than whichever machine the runner pool hands out: online-core's
  numeric tests (910 in the modules that run faer's products or compare
  with the oracle) under Intel SDE posing as Sandy Bridge, Haswell, Ice
  Lake server and Sapphire Rapids, and as Haswell and Ice Lake with a 2 MiB
  L3, the size at which `private-gemm-x86` 0.1.20 gave wrong products; and
  the Python tests marked `oracle` with OpenBLAS's kernels pinned to
  Prescott, SandyBridge and Haswell and NumPy's loops capped at its
  baseline or X86_V3. Each leg shows that the path it asked for took effect
  before its tests count (task 273). Its forced-OpenBLAS legs set
  `OPENBLAS_L2_SIZE=2048`: OpenBLAS 0.3.34 resizes a forced core's blocking
  on Zen 4 and 5 hosts with AVX-512, which overruns the Haswell kernel's
  stack buffer on Windows (OpenMathLib/OpenBLAS#6013 and #6021); a run
  without a forced core is unaffected.
  Its Prescott leg expects the name OpenBLAS reports for forced Prescott
  kernels, "Katmai": NumPy's and SciPy's Windows builds compile five cores
  and alias the rest, and OpenBLAS's name lookup reaches the Katmai alias
  first. On Windows the peak-memory budgets are held on `windows-latest`
  alone and reported on `windows-2022`, whose machines read the same build
  up to 8% apart (task 273).

### Changed

- **`huber` and `sgd(loss="huber")` draw their cut in a robust scale by
  default** (task 271). The scale `σ` in `w · min(1, δσ/|e|)` and in
  `clamp(p − y, ±δσ)` is now the exponentially weighted median of `|e|`
  over `Φ⁻¹(3/4) = 0.6745` (`huber_scale="mad"`), read per target from a
  quantile sketch within 0.78% of the exact weighted median. It was the
  exponentially weighted root mean square, which one wild row sets and
  which, without decay, a fit's first residuals (the target's level while
  the intercept is near 0) widen for good. On `y = 1000 + 2x + 0.5ε`,
  20,000 rows, no decay, +50 on a share of the rows with `x > 0` (median of
  five seeds), `huber`'s slope at 1% / 5% / 12.5% outliers is 2.008 / 2.040
  / 2.128, where it was 2.057 / 2.676 / 4.885; least squares gives 2.415 /
  4.050 / 6.975 and statsmodels' converged `RLM` with the MAD scale 2.008 /
  2.039 / 2.124. On MODELS.md's example the slope is 2.02 (it was 2.18;
  truth 2). On the release probe 376 of 384 `huber` predictions move, by
  at most 0.21, with a median relative move of 0.9%, and 378 of 384
  `sgd(loss="huber")` predictions, by at most 0.055, with a median
  relative move of 5.1%. **`huber_scale="rms"`
  restores 1.2.0's numbers to the bit**, and a state saved by 1.0 to 1.2
  loads as `"rms"`, the scale it was fitted under, and continues to the
  bit. `quantile` is unchanged. After a level shift the robust scale holds
  the fit back until its median has crossed, which costs `sgd` more than
  `huber`: with a fit half-life of 500 rows and a +20 shift, `sgd`'s mean
  absolute error over rows 200-400 after the shift is 17.3 under the new
  default against 2.45 under `"rms"` (`huber`: 19.5 against 15.1);
  `huber_scale_half_life` at a fifth of `half_life` brings `sgd` to 3.0.
  This changes a default in a minor release,
  by the maintainer's decision, against the policy's row for a changed
  default; the way back is the one setting above.
- `huber`'s docs state how a delayed label is weighed: under `embargo` or
  a look-ahead formula target a held row is weighed when it is learned, by
  the fit of every row before it, which is the undelayed run's fit (`coef`
  under an embargo of E rows is the undelayed `coef` from E rows earlier,
  to the bit); `ewridge`'s and `rls`' docs point to `huber` for a Huber
  loss (task 272).
- **The command line refuses a URL in any path** (input, output,
  `load_state`, `save_state`, `closed_groups`), from a flag or the TOML,
  naming it before anything is read, under `--dry-run` too (task 270). An
  `https://` input used to go to Polars' cloud reader, which retries an
  unreachable host ten times over up to three minutes. A `file://` URL is
  read as the local path it names, and a URL in the TOML is no longer
  joined under the config's directory.
- **`ewridge`'s `gram_block_rows` budget counts a block per target under
  `target_gaps="own_rows"`** (task 270): each pattern of missing rows holds
  its own block, so ten targets missing on different rows held 2.5 GiB
  where the refusal named 256 MiB. The refusal now says so and suggests
  `target_gaps="pairwise"`; a spec with many always-present targets is
  refused at a smaller block.
- `ew_cov` with both `partial_corr` and `mahal` reads `mahal` from the
  precision `partial_corr` already computed; on that path `mahal` moves
  within rounding, about 1e-15 relative (1.03e-15 on the test stream,
  which holds it to 4e-15) (task 270).
- **`sgd(schedule="inv_scaling")`'s rate is `learning_rate / (1 +
  λ·weight_sum)^power`**, with λ the row's decay (task 270). It read the
  weight before the row's decay, so a zero-weight row in between moved the
  next row's rate, by up to 1.6e-2 relative at a half-life of 1. Numbers
  move under any finite half-life and not without decay: on a 20,000-row
  stream the largest move in a prediction or coefficient, relative to 1 +
  its value, is 9.5e-2 at half-life 1 (median about 1e-3), 3.1e-3 at 50 and
  3.3e-4 at 500; the rate itself moves by 22%, 0.69% and 0.069% at the
  weight ceiling. No release-probe spec uses `inv_scaling`.
- `corrchange`'s `monitor` statistic is computed from one pass of running
  sums per pair instead of two passes per prefix; it moves in its last
  bits, by about 1e-13 relative over 60,000-row streams (5.3e-14 at a
  level of 1e4), and on the 400-row release probe by 1 to 4 ulp (at most
  6.3e-16 relative) on 6 of the 8 values it emits, with no flag or change
  date different (task 270).
- Dependencies: rustls 0.23.46, rustls-webpki 0.103.16 and tokio 1.54.1,
  which fix published advisories; the dev group's pillow 13.0.0 and the
  docs group's certifi 2026.10.23 (task 270).
- `kmeans`' refusal of `n_clusters` past 65,536 states the default
  seeding's cost, and the docs give its one-off cost per group (93 ms at
  400 features and 8 centres; 0.2 ms under `init="k-means++"`) (task 270).
- The state schema is 63 (the robust scale's sketch and settings, and a
  window's running products of its decay factors); 1.x states load and
  continue to the bit, except a windowed one's rows after a snapshot taken
  since its load, which continue within 1e-12.
- A window's saved state keeps the running products of its decay factors:
  12 bytes more per snapshot per decay (23 for `lasso`), and 48 bytes more
  per snapshot in memory; no measurable change in speed (task 275).
- `lasso`'s coordinate descent subtracts each row's terms in two runs
  either side of the coordinate, with no bound checked per term: 28% fewer
  instructions on a 20-feature `lasso` (Linux x86-64), the same bits. A
  bank's per-row copy of the predictions into its output columns no longer
  reloads the column on every slot: 2.3% fewer instructions on a
  230-statistic `ew_cov` bank (task 275).
- Tests: six Python tests whose results moved when the math library or a
  linear-algebra kernel changed in its last bits now hold derived bounds
  (the quantile fit's nudge ratio by the band system's condition number,
  the API snapshot's resolved defaults at 12 significant figures, `deco`'s
  density by the correlation matrix's condition number, the `bocpd` clock
  oracle summed with one `logsumexp`, `half_life` against `lam`, and the
  standardized Kalman's `coef·x = pred`). Found by running the whole suite
  with the extension's `exp`, `exp2`, `ln` and `powf`, and NumPy's, `math`'s
  and the linear algebra's results, moved by 1 or 2 ulp (task 273).

### Fixed

- **`sgd(loss="huber")` on a target with a level and no decay was the
  squared loss** (task 271): its scale held the first residuals, the
  level's size, for good, so no later row was clipped. At 5% outliers its
  slope was 3.751, the squared loss's to the bit; under the new default it
  is 2.016. The docs no longer say the cut "narrows as [the first
  residuals] leave the mean", which held only under decay.
- **`kalman` no longer predicts 0.0 before a target's prior is sized**
  (task 270). Standardized without `obs_var`, a row past `min_weight`
  before the first three observed rows had sized the prior was predicted
  as `0.0` whatever the target's level (with a weight column or a lowered
  `min_weight`), and that 0 seeded the residual variance with the level
  squared: `sigma` was 106 at row 2 for a noise of 0.5, and 1.84 at row
  1,000 where it is now 0.97. Those rows are withheld as
  `below_warm_rows`, and the residual variance starts at the first
  prediction of a sized filter.
- **`po.gram.coef_stats` and `po.gram.solve_subsets` no longer count a
  column of no variance as a degree of freedom** (task 270): `sigma2` was
  inflated by `(n−p)/(n−p−1)` (1.8% at 60 rows, 0.2% at 500) where
  `standardize` dropped a constant; `sigma2`, `se` and `t` are now
  statsmodels' OLS on the columns kept, to 1e-12.
- **The robust standard errors (`se_coef_hc0`, `se_coef_hac`) no longer
  read 0.0 after a row whose score overflows** (task 270): such a row now
  only ages the sums, and a variance that is not a number is NaN, not 0;
  `kalman`'s intercept variance keeps a NaN the same way.
- **The core clock refuses a NaN or infinite clock value, or a step past
  the largest double**, instead of taking it as a step of `gap_cap` on
  that row and the next and leaving every later exact stamp NaN (task
  270). The bank already refused these; `with_windows` now refuses an
  overflowing step by row, naming both values.
- **`sgd` under `standardize` with a constraint or `schedule="adagrad"`,
  and `pa` with a constraint and `standardize`, no longer turn NaN for good
  after a zero-weight row about 1,074 half-lives on** (task 270): the
  feature scaler kept a history of subnormal weight, the next row's scale
  came out near 1e-161 and every coefficient became NaN. A scaler history
  whose share of the weight after the row is below the smallest normal
  double is now forgotten, as one the decay takes to exactly 0 already was;
  no output moves anywhere else (112,320 probe cases over gaps of 0 to
  1,075 half-lives).
- **`break_wald` waits for twice as many learned rows as the coefficients
  it compares** (task 270), from a stream's first row and again after a
  gap that leaves the old rows below the rounding of the new ones (a
  history of W unit rows and a gap of 26.5 + log₂ W half-lives or more),
  where the distance was otherwise read off a variance of the new rows'
  rank alone. The variance of the difference between the
  fast and slow fits has rank at most `n − k` over `n` rows, so it is
  singular below `2k` rows; rounding used to decide whether that singular
  variance factorized, and what the distance was when it did, so
  multiplying every weight by one constant, even by 2, could turn
  `break_wald` on or off on a row. On the release probe's 400-row stream
  this turns 1-3 early rows per spec from a number into null and changes no
  other value; `break_wald` is now invariant to the weights' scale, as
  every other output of these models is.
- Documentation: `bocpd`'s full covariance costs `O(runs·d³)` a row, not
  `O(runs·d²)`; `predict` reads no `coef_every`/`max_rows_between_coefs`;
  a wide eager `predict` peaks at the width of its input (164 MiB at 1,000
  features × 20,000 rows, 23 MiB in 2,000-row chunks); the README's install
  size is 1.2.0's (24-30 MB download, 70-98 MB installed); the release policy records `huber_scale`'s default
  moving in a minor release, with the reason and the way back; the MAD
  scale costs 14-17 ns per target per row in `huber` and 20-32 in
  `sgd(loss="huber")`; IPC writes a struct at about the cost of flat
  columns; the suite's test counts are 2026-10-24's (task 270).
- Documentation: the README's throughput table is measured again (five
  runs of `scripts/benchmark.py`, each row the best of the five, at a load
  average of 2.8-3.6); it had been a run three releases old, and 19 of its
  35 rows had moved by more than its stated 11% noise (`corrchange`'s
  monitor 11× faster, its window kind 2.6×, `ftrl` +30%, `ew_cov` +26%,
  `bocpd`'s diagonal −21%, `micro` −16%, `ewridge` at 5 features −14%);
  `quantile`, `holt`, `marginal` and `audit` join it. Release step 2 now
  refreshes the table, and a test holds its date to no older than the
  previous release (task 270).
- Documentation: `docs/PERFORMANCE.md`'s headline gives the bank's share
  of a row by width in place of "a bank's row is the model's own
  arithmetic": one stream on one thread, the model's step against the
  bank, `seqtest` 13 → 70 ns; at 5 features `sgd` 41 → 130, `ewridge` 118
  → 235, `ew_cov` 57 → 153; at 50 features `sgd` 1.9×, `ewridge` 1.2×,
  `ew_cov` (1,328 fields) 3.1×; at 500 features `sgd` 1.7×, `ewridge`
  1.0-1.2×, `ew_cov` 4.8×. The bank adds about 60 to 170 ns a row, plus
  about 2 ns a feature read and 2 to 4 ns a field written (task 270).
- The "min_weight has not been met" notice no longer advises lowering
  `min_weight` below a figure such as 5.7e-17 (task 273). Where a stream's
  weight is still its first row's alone, the projected settled weight
  `(W − w₁(1 − s))/s` is 0, and the computed value was its rounding,
  positive or negative by the platform's math library (+5.7e-17 with
  `exp2` one ulp high, at or below 0 on macOS). A difference within
  `8·2⁻⁵³` times the rows read times `W + w₁` now reads exactly 0, so that
  notice gives no figure on any platform and `summary()`'s
  `weight_sum_settled` reads 0 there; a real ceiling as small as 7.7e-9
  keeps its figure, and on the release probe's workload no
  `weight_sum_settled` value or notice moved.
- `po.eval.merge_sums`' docstring quoted one random stream's accuracy
  ("within 3e-15"): over eight streams 2 chunks merge within 6e-15 and
  1,000 within 9e-15 of the exact sums, and the test holds them to a bound
  derived from the parts' rounding and any summation order (task 273).
- A windowed target or feature whose variance inside the window is within
  the subtraction's rounding now reads 0 also when the variance from before
  the window has decayed below the smallest normal double (task 273): the
  guard's `64 ε` of the terms underflowed to 0 there, so a held target over
  a long window read a variance of 5e-324.
- A window's snapshot is decayed forward by the product of the per-row
  decay factors the model's moments took, rather than by one factor of the
  summed clock (task 275). The two differed by the per-row factor's
  rounding times the rows in the window, so on a platform whose `exp2`
  rounds a half-life's per-row factor differently, a target held at one
  value over a window of a few hundred rows could read a variance near
  1e-15 instead of 0. Windowed outputs move in their last bits, by at most
  3.3e-13 relative on the release probe. A windowed state saved by 1.2.0
  loads and its first read is the one it saved; once a snapshot taken
  after the load is the window's edge it continues within 1e-12, not to
  the bit, since such a state never recorded the per-row factors.
- The memory budget for `marginal`'s Huber bins (`bin_huber_delta`) holds
  every target's scale sketch to what it counts (task 272). The sketch could
  allocate 11,168 bytes per target where the budget counted 8,488, its
  buckets growing by doubling past the 1,025 its band spans; and while half
  or more of a target's weight was on deviations of exactly 0 it kept no
  band at all, so deviations of `1e-300` and `1e300` spanned 127,563
  buckets, about a megabyte. A bounded sketch now allocates exactly the
  buckets it spans, and a median of 0 keeps the band reaching up from the
  smallest value, the bucket the median steps to when it leaves 0; the
  budget counts the 8,384 bytes a sketch takes at its most. The same bound
  holds for `huber`'s and `sgd`'s MAD scales in every state. No output
  changes.

- **A panic in the MAD scale's quantile sketch, introduced during this
  release's development and absent from 1.2.0**, in `po.spec.huber` under
  the default `huber_scale="mad"` and in `po.spec.marginal(bin_stat="huber")`
  (task 272 (p)): while half or more of the residual weight sat at exactly
  0, a residual arriving more than the sketch's band below every other one,
  as residuals near 1e-12 beside 1e100 weights do, raised `PanicException:
  range start index ... out of range`. The sketch now folds every bucket
  above the band into the band's end bucket: the weight is kept, the sketch
  stays within its 1,025 buckets, and no output on any other stream moves.
- Documentation: GRAM.md's comparison of Huber's Proposal 2 with the MAD
  scale measured Proposal 2 at statsmodels' default cut, `d = 2.5`, not
  the `c = 1.345` the text defines. At `HuberScale(d=1.345)` (statsmodels
  0.15.0, seeds 0-9) Proposal 2 holds nearly as well as the MAD to a fifth
  of the rows wild (2.129 against 2.124 at 12.4%, 2.392 against 2.317 at
  20%) and breaks between a fifth and a quarter (11.825 against 2.889 at
  25%) (task 273).
- Tests: the test-only oracle's rounding-error bounds hold as computed:
  `γ` is rounded up, each bound is lifted by its own evaluation's rounding,
  and `|A⁻¹|` is bounded through the inverse's residual rather than read as
  the computed inverse. A CPU without FMA made an LU error equal its old
  bound, which floating point then put 14 units of roundoff below the error
  (task 273).

### Performance

- **1.3.0 against 1.2.0, measured before the release**: on an Apple M4 Pro
  at a load of 1.8 to 4.5, 1.2.0's wheel from PyPI, 1.2.0 built here from
  its tag and this build, five interleaved rounds of `scripts/benchmark.py`
  at 200,000 rows: `corrchange`'s monitor 10.3 times as fast and its window
  kind 2.4 times, `deco` 24-34% faster, `audit` 25%, `kmeans` 18-19%,
  `seqtest` 11%, `pa` and the raw `sgd` 6-8%, and `huber` 6% slower, the
  robust scale's cost (`huber_scale="rms"` is 1.2.0's row). The cheapest
  rows read 2 to 5% slower: `marginal` 5%, `holt` and `ew_cov` with lags 4%,
  `ew_class` diagonal and `micro` 2%. For all but `ew_cov`'s lags, a
  bisection over the commits between the two puts it at the clock's refusal
  of a step that is not a number, about 3 ns a row. That cost is in wall
  time alone: a float clock's row counts 103 instructions on Linux x86-64
  against 1.2.0's 112. `scripts/wide_benchmark.py`'s `ewridge` at 200 to
  1,000 features is within 1.5% of 1.2.0 built here on every schedule, and
  `lasso` runs 14-21% faster there (task 275).

- **A bank of many small groups runs faster** (task 270): each spec keeps
  its run buffers between chunks, each stream builds its diagnostics'
  configuration once, a spec with no window skips the window pre-pass, and
  a run's buffers move between threads as one pointer. With one row per
  group per chunk on one thread, `seqtest` 1,219 → 779 ns a row at 1,000
  groups and 1,990 → 1,308 at 10,000; `ewridge` with 5 features 1,863 →
  1,298 and 2,556 → 1,800. Ten rows per group run 1.03-1.24× faster; a
  single stream is unchanged.
- **Paths whose cost grew with the rows they held now cost the same each
  row** (task 270), every value the same to the bit unless stated: a
  windowed `ewm_mean`, `ewm_var` or `ewm_std` during a stream's first
  window and after each restart, and on a sparse input, whose reads
  scanned the null rows between its values (one value in 5,000: 1,264 →
  184 ns a row) (at a window of 100,000 rows the mean
  39,317 → 172 ns a row, the variance 73,954 → 182); a target that is a
  window expression, or any `embargo` (10,000 rows held: 21,526 → 523 ns a
  row, the same rows learned in the same order and the same saved bytes);
  `emit_autocorr` with a long `resid_autocorr_lag` (lag 100,000: about
  9,000-12,000 → under 340 ns a row); `corrchange`'s `monitor`, which
  closed a span in time quadratic in the span (4 features, `window_rows =
  4000`: 17,206 → 269 ns a row; 10 features 179,744 → 944); and
  `corrchange`'s `window` kind, which copied its two windows every row and
  the pooled rows every permutation draw (286 → about 6 allocations a row,
  5,842 → 2,307 ns a row at `window_rows = 100`).
- **The model's step no longer allocates its prediction vector** in
  `seqtest`, `pa`, `sgd`, `ewridge`, `ew_cov` and `kmeans` (task 270): the bank
  keeps one output buffer per model instance. Through the wheel, ns a row:
  `seqtest` 79 → 70, `pa` (20 features) 131 → 121, `ewridge` 5 features
  209 → 199, 20 features 343 → 334, `kmeans` (20 features, 8 clusters)
  323 → 309, `sgd` (20 features) 135 → 126 (standardized 190 → 179,
  Huber loss 153 → 144). Outputs unchanged to the bit.
- **The command line has its own allocator**, jemalloc off Windows and
  mimalloc on it, as py-polars uses; the wheel is unchanged (task 270). On
  the system allocator the binary ran 1.23-1.25× slower a row on one
  `ewridge` stream, 1.89-1.93× slower with 1,000 one-row groups a chunk and
  1.77-1.80× slower at 10,000 groups. Its jemalloc runs on one arena
  (`narenas:1`), so the peak memory stays bounded: on jemalloc's default
  of four arenas a core each arena kept the pages freed in it for its own
  threads, and the peak grew with the rows, 0.94 / 1.36 / 1.48 GB at 3M /
  12M / 24M rows of the memory benchmark's file, where it is now 0.75 /
  0.85 / 0.86 GB (0.42 / 0.43 / 0.44 GB with
  `POLARS_ROW_GROUP_PREFETCH_SIZE=1`), at the same wall and CPU time;
  `_RJEM_MALLOC_CONF` still overrides it. Windows' mimalloc was not
  measured (task 270 (o)).
- A bank decides whether to keep a finished run's output buffers for the
  next chunk from its flat buffers' sizes alone, without walking every
  row's coefficient lists: 99.5 µs a 100,000-row run before, 2 ns now
  (task 270).
- `audit`'s distinct-value counters are a hash table, so a column of mostly
  new values costs the same at any `distinct_cap`: 75 / 214 / 3,183 ns a
  row became 59 / 52 / 58 at caps 256 / 4,096 / 65,536; a saved state's
  bytes are unchanged; the counters take about 14 KiB a column at the
  defaults, against 10 (task 270).
- The robust Huber scale's sketch keeps its buckets within 16 octaves of
  the median: at most 9.3 KB per target (13.9 before the bound; one
  residual of `1e200` stretched an unbounded sketch to about 680 KB), its
  outputs unchanged on every probe and test stream (task 271). Every
  exponentially weighted quantile sketch (the Huber scale,
  `resid_quantiles`, `ew_cov`'s `mahal_quantiles`) updates a level's
  weight without a data-dependent branch: 10-12 → 7-9.5 ns a row for the
  sketch, answers bit-identical. The MAD scale costs about 14-32 ns per
  target per row over `"rms"` (17 for `huber` and 32 for
  `sgd(loss="huber")` at 20 features and 10 targets, where `sgd`'s row
  is cheap enough for that to be 52% of it).
- `kmeans` searches for a learned row's nearest centre once instead of
  twice (163 → 124 ns a row at 8 centres and 4 features, 629 → 409 at 20
  and 20); `marginal` skips the pair work on a row of weight 0 (5,167 →
  991 ns per such row at 10,000 features); `refresh_time` with `group` no
  longer builds a string per row (10.8 → 12.3 M rows/s); `po.eval`'s scores
  carry only the columns they read (peak 2.0 → 0.7 GiB on a 290 MiB frame
  with 43 columns and 8 slots); fewer allocations per row in `ew_cov` with
  lags (5 → 0 through the bank's kept step), `deco` (19 → 14), `hmm` (29 → 26), `lasso` (6 → 2) and the
  feature-health and specification diagnostics (1.86 → 0) (task 270).
- `po.gbdt.lightgbm_dataset`'s streamed route hands LightGBM each batch's
  labels and weights with its rows rather than holding the whole dataset's
  until the end: 16M weighted rows peaked 125 MB lower; the trees are
  bit-identical (task 270).
- **A clock's row costs less** (task 270): the check that refuses a clock
  value that is not a number took the clock's difference a second time on
  every row; it now takes it once, and a temporal clock's step forward
  within its session takes a short cut held to the general step to the
  bit. On Linux x86-64, counted under Valgrind, a float clock's row is 103
  instructions (112 before the check, 120 with its first form) and a
  temporal clock's 218 (394 before); on aarch64 96 and 167 (117 and 275
  before). In wall time on an M-series Mac a float clock's row is 3.3 ns
  where it was 5.0, and a temporal clock's 5.3 ns where it was 10.5.

## [1.2.0] — 2026-10-17

### Fixed

- **`closed_groups="….csv"` now works from `df.online.fit_predict`,
  `lf.online.fit_predict` and `ModelBank.fit_predict_batches` / `fit`**
  (task 269). Every closed row carries a list column (`coef` at least,
  twelve for a Gram kind), which Polars' CSV writer refuses, so the call
  failed after the whole fit, and the plan form then saved no
  `save_state`. The CSV now goes through the command line's own writer,
  each list as JSON text that `str.json_decode` reads back, so the file is
  the command line's byte for byte. A CSV that cannot carry a column is
  refused before the fit, and a sidecar that cannot be written still
  leaves the state saved before its error is raised.
- **A column named twice in `features=` or in a job's `features` is
  refused by name** (task 269) by `po.gram.solve_subsets`, `solve`,
  `lasso_path`, `lars_path`, `lars_paths`, `coef_stats`, `vif` and the
  native fits. It used to be solved as two regressors, a singular system,
  with one coefficient written over the other: `solve_subsets` reported 0
  for the column beside the fit's own `r2`, and `lars_path` reported 0
  for a column it listed as active. `po.gram.subset` still takes a column
  twice.
- **The command line no longer refuses a config holding a TOML float `inf`
  or `nan` beside a deprecated model key** ("invalid type: null"; task
  269). Deprecated names are now forwarded over the parsed TOML document
  rather than through JSON, which has no infinity, and an error after a
  forwarded key names and quotes the file's own line.
- **`threads=` takes numpy's integers** (anything `operator.index` reads)
  on `ModelBank`, the frame and query surfaces, `po.gram` and
  `po.thread_pool_size` (not yet `po.gbdt`), and a hand-built job's `target` and `features` take
  them too, as its `subset` and `draw` already did (task 269). A bool is
  refused, and a bool given as a column or target position, once read as
  0 or 1, is now refused as well. The command line refuses a `threads`
  that is not a positive integer (`-1`, `2.5`, `"auto"`, `true`) with the
  same message `0` and the Python surfaces give.
- **A blocked `pairwise` fit now forms each target's feature means over
  a block from that target's own rows** (task 269). Under
  `target_gaps="pairwise"` and `gram_block_rows`, it took the block's
  whole sum and subtracted the rows the target missed. That difference
  carried the whole block's rounding, magnified by the block's weight over
  the target's: for a target present on one light row of a 256-row block
  it was 300 to 500,000 last-place units off, where a row at a time is
  exact. Blocked `pairwise` fits move by at most 3e-16 of a target's
  largest cross-moment, and feature means by at most 1.8e-14 relative.
  `own_rows`, the default, is unchanged to the bit, as is every fit a row
  at a time. With ten targets that each have gaps, a blocked fit takes 1.0%
  to 4.6% longer at 100 to 400 features (one thread, measured
  interleaved); without gaps it takes no longer.
- **A blocked Gram, and the targets folded into it, no longer turn NaN for
  good** when the accumulated weight's square overflows (weights past
  about 1.3e154) or leaves the normal range (below about 1.5e-154), or
  when the weight is subnormal (task 269). Each now merges as a row at a
  time does; every other merge keeps its bits.
- **`po.gram.solve_subsets` (and `jobs=`) and `po.gram.coef_stats` give
  the other columns their standard errors when one fitted column has no
  variance** (task 269), such as a constant that `standardize` drops, or a
  constant in a Gram pooled within parts and fitted through the origin.
  Before, every `se` and `t` was NaN. The constant's own stay NaN; the
  others are least squares' on the columns kept.
- **A query with a formula target, or a `with_windows` state, writes the
  same state bytes however its input was chunked** (task 269). The rows
  held for an open window were written as one record batch per chunk fed.
  No file written before changes how it loads.
- **The tooling around the tests and the budgets** (task 269):
  `scripts/budgets.py raises` holds each budget to the last number the
  file's history gave it, so a budget deleted and written back higher
  needs a `[[raised]]` entry like any other raise; a `[[signoff]]` must
  name a budget that exists, and on a push only a sign-off for a release
  after the last one silences the drift warning; the peak-memory
  measurements are written out only by the CI leg that holds their
  budget; `scripts/slot.sh take` refuses a branch another worktree has
  checked out; `scripts/clear_caches.sh --worktrees` run from inside a
  slot keeps the other slots' builds and the main checkout's; `scripts/gate.sh` builds with
  `--locked`, as CI does, and in the extended tier treats an empty
  `serial` selection as a failure; and every `subprocess` call in the
  tests and scripts that decodes a child's output names UTF-8 rather than
  the locale's encoding (cp1252 on Windows).

### Changed

- **The peak-memory (RSS) budgets tighten whenever a run reads more than
  7.5% under them**, a quarter of their 30% tolerance, instead of only
  past the whole 30% (task 269). Before, a budget could sit 43% above the
  run that set it and a later run could pass 86% above that run; now the
  most is 41%. All nine RSS budgets were tightened: eight to the 1.1.0
  release run's measurements at the oldest supported Python (Linux
  streaming 218.9 to 154.2 MiB, Windows ten-target `ewridge` 110.9 to
  80.1 MiB, the wide `ew_cov` on macOS and Windows about 7%), and the
  wide `ew_cov` on Linux to 416.8 MiB, which the first 1.2.0 release run
  read 7.5% under its budget of 450.7; none was raised.
- **The `gram_threads` docstring says it caps the update of the `k x k`
  matrix alone** (task 269): a solve's factorization can use every thread
  of the pool, so only `threads=` bounds how many threads multiply. The
  corrections to 1.1.0's, 1.0.1's and 1.0.0's notes are made in place
  (the Windows commit's remedy, a four-thread instruction case, the
  Polars floor of 1.0.0, a pair of transposed figures).

### Performance

- **1.2.0 against 1.1.0, measured before the release**: every one of
  `scripts/compare_release.py`'s 297 output fields over 31 specs is
  identical to 1.1.0's, bit for bit (the number moves under *Fixed* are in
  a blocked `pairwise` fit with gaps and in `po.gram`, which it does not
  run; each entry states its own size). On an Apple M4 Pro at a load of
  3.5 to 7.7, both builds compiled here, six interleaved rounds of
  `scripts/benchmark.py` at 200,000 rows: 37 of its 38 configurations
  have a median within 2% of 1.1.0's, and `scripts/wide_benchmark.py`'s
  twelve, `ewridge` and `lasso` at 200 to 1,000 features, have medians
  from 0.98 to 1.01. `rcov`'s kernel estimator over groups of 1,000 rows
  read 0.91 of 1.1.0 in every round, though none of its code changed. It
  comes from where the compiler lays out code in the binary: with the
  symbols kept, everything else unchanged, this build runs it at 0.99 of a
  build without the numeric fixes above, inside the runs' scatter.

## [1.1.0] — 2026-10-15

### Added

- **`po.gram.solve_subsets(..., jobs=...)`: each fit on columns of its
  own, in one call.** A job is a mapping of `"subset"`, `"target"`,
  `"draw"` (a column of `target_signs`), `"features"` and, for a path,
  `"penalty_weights"`; `jobs` is a list of them or a polars DataFrame of
  them, and the call returns one fit per job, in order. A screen per
  subset, per target and per draw, as complementary-pairs stability
  selection runs, no longer needs a `merge`, a `subset` and a `lars_path`
  per job from Python: each subset is still merged once, on every column
  its jobs read, each draw re-pools its cross-moments once, and every job
  runs on the pool. A job's path is `lars_path`'s on its columns of its
  merged subset, to the bit, and a ridge job the call's on its own columns
  and target. Measured on an M4 Pro at a load near 7: 100 subsets of 19 of
  38 Grams, 11 draws and 10 targets, 11,000 paths each to 10 active
  columns on its own 400 of 1,500 columns, took 11 ms a subset, against
  115 ms for the loop (409 ms on 1.0.1, see *Performance*); at 150 of 500
  columns, 3.3 ms against 24 ms (65 ms on 1.0.1). `docs/GRAM.md`, *A
  screen of its own for each path*, has a recipe.

### Fixed

- **On x86, wide fits could be wrong in 1.0.0 and 1.0.1, at widths set
  by the CPU's L3 cache: upgrade if you fit hundreds of features or more
  on x86** (tasks 266 to 268). Apple Silicon is not affected. faer's x86
  product kernel, `private-gemm-x86` 0.1.20 (since yanked by its author),
  sizes its blocks from the L3 cache, and once a chunk was clamped to fit
  that cache it could stop being a multiple of the chunk inside it, so the
  blocks no longer covered the product; three tests of a triangular
  product compared against the wrong size as well. Version 0.1.22, which
  this release builds with and requires, fixes both. Measured with a
  ridge solve against an LU solve of the same system, the kernel's L3
  forced on one Intel Linux machine: with an L3 of 8 MiB, a common
  desktop size, solves at 3,700 and 3,900 columns were wrong by 3e-4 to
  1e-3 relative, where rounding allows 4e-5; at 4 MiB, at 1,800 to 1,920
  and 2,600 to 2,650 columns; at 2 MiB, at 700 and 1,350 to 1,540 columns,
  by up to 1e-2. The failures come in bands of width, not past one size,
  and larger caches move them wider: at the machine's own 33 MiB nothing
  failed at the widths tried, up to 4,097. Every one of those 29 cases
  passes with 0.1.22. On GitHub's Windows runners with an AMD EPYC 7763,
  whose CPUID reports no L3 (the kernel then takes 4 x L2 = 2 MiB), the
  1,500-column solve failed on four runners of four with 0.1.20 and passes
  on all of them with 0.1.22, as on every other runner tried, Windows and
  Linux, AMD and Intel. The products in question are those of the wide
  models (`ewridge`, `ew_cov` and the rest of the Gram's users, blocked or
  not) and of the `po.gram` functions: the factorizations, solves and
  Gram products past 16 x 16 x 16. Where the block sizes changed, an x86
  result's last bits can move against 1.0.1.

### Known issues

- **On Windows on x86, each thread that runs one of faer's larger matrix
  products commits memory of about twice the CPU's L3 cache**, as in 1.0.0
  and 1.0.1 (tasks 258, 260, 263 and 264). faer's x86 product kernel keeps
  a packing buffer of that size on every thread that has multiplied, made
  at the thread's first product and held until it exits, and Windows
  commits all of it: a wide Gram (`ewridge`, `ew_cov` and the `po.gram`
  functions) fitted on many threads can exhaust the commit limit. Measured
  on a GitHub Windows runner (Intel Xeon, 260 MiB of L3), one 1,000-feature
  `ewridge` fit with `gram_block_rows=256` on four `gram_threads` peaked at
  2,382 MiB of commit (1.0.1's wheel, the same kernel). Fewer threads
  bound it: `threads=` sizes the pool, and every thread of the pool can
  multiply, because a solve's factorization spreads over the whole pool
  and in a bank of many groups every thread runs a group. So the commit is
  at most about twice the L3 times `threads`. `gram_threads=` caps the
  update of the `k x k` matrix alone, and bounds nothing here. The kernel
  stays on every x86 build because it is the faster product:
  a build without it held that fit to 374 MiB, but ran wide `ewridge`
  12-26% slower there on the default solve schedule and 29-63% slower with
  `gram_block_rows`. On Linux and macOS the buffer is address space
  reserved, of which only the pages a product touches are backed; a host
  that refuses to overcommit memory (`vm.overcommit_memory=2`) counts the
  whole reservation.

### Changed

- **A blocked `ewridge`'s target cross-moments move in their last bits**
  (task 257), and so do its coefficients, predictions and the Gram
  export's `cross_moments`, `cross_centered` and (under `pairwise`)
  `means_by_target`, by the merge above: each target's sums are now taken
  over the block at once, in another order. Measured over three specs of
  40 features and four targets, 3,000 rows, against the build before: the
  outputs within `2e-12` relative, `cross_moments` within `2e-16` of their
  largest entry and `cross_centered` within `6e-15`. The weights, the
  target means and variances and every model without `gram_block_rows` are
  the same bits. Each entry is held to an exactly rounded oracle of its
  definition, within the rounding bound of a sum in any order, at every
  block size and thread count, with gaps, zero weights and decays; and a
  target's sums are the same bits at every `gram_threads`, on every
  platform, and whichever other targets share the block. Under `own_rows`
  a target's feature means are its Gram's to the bit again. The state
  file's schema is 62: a blocked fit saved mid-block holds each target's
  values on the held rows. A file from 1.0 loads and goes on; a blocked one
  saved mid-block takes the rows after it into the merge, its targets
  having taken the held rows already.
- **A ridge fit of `po.gram.solve_subsets` may move in its last bits, on
  one target or several, and is its own whichever targets share the call**
  (task 256 (b)). faer's blocked solve of every target at once let one
  target's last bits depend on the others beside it. The targets are now
  solved together by forward and back substitution in which each target's
  arithmetic is the textbook recurrence's, one rounded product and one
  rounded difference per term in index order, whatever targets run beside
  it: the factor is read once for a tile of targets, and the targets share
  its loads without sharing a sum. A fit's `coef`, `se`, `t`, `resid_var`,
  `sigma2` and `r2` are the same bits alone or beside any set of targets,
  in any order, at any thread count. Measured against 1.0.1 on three Grams
  of 12 to 300 columns, ridge 0 and 0.5, with and without `standardize`:
  `coef` within `6e-15` of its largest entry and `se` within `6e-14`. Each
  target's `b' A b` and the intercept's `m' A⁻¹ m` are summed beside the
  other targets' the same way, the bits of the sums they replace. **Faster
  on several targets:** measured on an Apple M4 Pro at a load of 6 to 20
  (other work on the machine), one subset of a Gram fitted on 2,000 rows,
  ridge 1, best of 1 to 15 calls in 2 or 3 interleaved rounds of each
  build, 50 targets took 1.00 ms against 1.88 on 1.0.1 at 200 columns, 6.8
  against 13.6 ms at 500, 109 against 195 ms at 1,500, 309 against 513 ms
  at 3,000, 1.21 against 1.77 s at 5,000 and 7.6 against 9.6 s at 10,000;
  10 targets 0.62 against 0.78 ms at 200 and 7.0 against 7.4 s at 10,000;
  one target the same as 1.0.1 (0.52 against 0.53 ms at 200, 6.85 against
  6.91 s at 10,000), its time the factorizations'. The same at `threads=1`
  and on the default pool. From 3,000 columns those 2,000 rows leave no
  degrees of freedom, so no standard errors; with them, in one process
  (`examples/ridge_solve_bench.rs`, which CI's Benchmark runs), 50 targets
  took 0.46 to 0.67 of 1.0.1's time at 500 to 5,000 columns, 10 targets
  0.77 to 0.92, one target 0.99 to 1.00.

### Performance

- **1.1.0 against 1.0.1, measured before the release**: every one of
  `scripts/compare_release.py`'s 297 output fields over 31 specs is
  identical to 1.0.1's, bit for bit (the changes under *Changed* are in
  models and calls it does not run, and it runs on Apple Silicon, which
  the x86 kernel's fix does not reach). On an Apple M4 Pro at a load of
  2.1 to 4.8, both builds compiled here, five interleaved rounds of
  `scripts/benchmark.py` at 200,000 rows: 18 of its 38 configurations are
  faster beyond the runs' scatter, by 1-8% (`sgd` 7.8%, `pa` 6.8%,
  `ew_cov` with lags 5.9%, `ewridge` at 20 features about 3%), and
  `corrchange`'s monitor at four features is 3.1% slower (464 against 479
  thousand rows a second); the rest are within the scatter. Three rounds
  of `scripts/wide_benchmark.py`, the wide specs `benchmark.py` does not
  reach: `ewridge` at 200 features 1-3% faster, at 500 features 1-3%
  slower, at 1,000 features the same (blocked 38.7-39.1 against
  38.5-39.4 thousand rows a second), `lasso` at 200 and 500 features
  0.99.

- **A blocked `ewridge`'s targets wait for the block's merge with the Gram**
  (task 257). Under `gram_block_rows`, each target's cross-moments with the
  features were updated row by row beside the blocked product, about
  0.35 ns per feature and row each at 200 features; they are now merged
  once per block, from the same pass over the block's rows as the Gram's
  product. Measured on an Apple M4 Pro at a load of 3 to 4, one fit of
  200 features, a 256-row block, never solved, ns per feature and row on
  one core, three rounds of each build in turn: 1, 2, 5 and 10 targets took
  7.1-7.4, 7.4-7.7, 8.5-8.7 and 10.2-10.6 before and 6.9-7.1, 7.1-7.3,
  7.4-7.6 and 8.1-8.3 after; with each target null on one row in ten,
  10.0-10.3 and 8.5-8.8 at 10 targets. A target now costs about 0.13 ns
  (0.18 with gaps), beside the product's 5. Nothing changes without
  `gram_block_rows`.
- **A bank of several specs transposes each spec's chunk on its own
  thread** (task 257). Each spec's features are copied from columns into
  rows once a chunk, and that copy ran on every thread of the pool for
  every spec at once, waiting on memory: CPU time that bought no wall time.
  A lone spec keeps the parallel copy. Together with the entry above,
  measured on the same machine over five specs of 200 float32 features
  each, 20,000 rows, ten targets null on one row in ten, never solved:
  13.4-13.7 ns of CPU per feature and row against 17.0-20.4 before, at
  2.9-3.2 ns of wall time against 3.3-3.8; one target 11.1-12.5 against
  13.9-17.5. The outputs are the same bits.
- **A stream copies its features into rows a run at a time, in cache**
  (task 257 (b)). The bank used to transpose each chunk's feature columns
  into one block of rows before any stream read them: 160 MB at 20,000
  rows of 1,000 features, written to memory and read back. Each stream now
  copies only the rows of the run it is about to learn (about a thousand
  rows at 200 features) into a buffer of its own, reused run after run,
  and reads them back from cache; a float64 column with no nulls is read
  in place. Measured on an Apple M4 Pro at a load of 2 to 4, three rounds
  of each build in turn, five specs of 200 float32 features over 20,000
  rows, ten targets, never solved: 11.1-11.6 ns of CPU per feature and row
  on one thread against 11.7-12.4, and 12.8-13.4 on the default pool
  against 13.9-14.5, at 2.9-3.2 ns of wall time against 3.1-3.5. One spec
  of 1,000 features: the same wall time, 1 to 7 ns of CPU less on the
  default pool. Peak memory of an eager fit falls by the block: those five
  specs 395 -> 231 MiB, one `sgd` of 1,000 float64 features over 20,000
  rows 165 -> 14 MiB, ten-target `ewridge` over 200,000 rows 145-152 ->
  122 MiB. `scripts/benchmark.py`'s rows are the same within their scatter
  (median ratio 1.002), and every output and saved state is the same bits.
- **A float32 or integer feature column is no longer cast to float64 when
  a chunk is read** (task 257 (c)). A column only features read stays in
  the type the frame holds it in (float32, or an integer of 8 to 64 bits),
  and a float64 column's nulls stay in its validity rather than in a filled
  copy. The copy of a run's rows widens each value as it writes it, with
  the conversion polars' own cast makes, so every value a model reads is
  the same bits. That cast was the last copy of a whole chunk's features:
  160 MB a chunk at 20,000 rows of 1,000 float32 features. Measured on an
  Apple M4 Pro, three runs of each build in turn: the peak memory of five
  specs of 200 float32 features over 20,000 rows, `fit`, falls from 230 MiB
  to 67, and one `sgd` of 1,000 float32 features from 179 MiB to 14, as on
  float64. At a load of 4 to 6 the same five specs take 2.08-2.14 ns of
  wall time per feature and row on the default pool against 2.44-2.54 at
  one target, and 2.55-2.66 against 2.89-3.01 at ten, with 0.1-0.4 ns less
  CPU; one spec of 1,000 features is the same within its scatter. The copy
  of a run now reads up to 448 features eight columns at a time through a
  small buffer: 0.31-0.67 ns a value at 4 to 200 features, where the copy
  row by row took 0.32-0.95. Past that width it copies plain float64 or
  float32 columns row by row, as before. A column another role also reads
  as a number, and a boolean, decimal or 128-bit integer column, is still
  cast once. `scripts/benchmark.py`'s rows are the same within their
  scatter (median ratio 1.001).
- **A Gram's columns are looked up by name in a table**, where each name
  was a scan of the column list: `po.gram.subset` of 400 of 1,500 columns
  took 3.2 ms and takes 0.56 ms, and every `features=` resolves likewise.


## [1.0.1] — 2026-10-13

### Known issues

- **On Windows on x86, each thread that runs one of faer's larger matrix
  products commits memory of about twice the CPU's L3 cache.** faer's x86
  product keeps a packing buffer of that size per thread, made the first
  time a thread multiplies; on GitHub's Windows runners it is 960 MiB a
  thread. Linux backs only the pages touched, and Apple Silicon takes
  another path, so it shows only on Windows: a wide Gram (`ewridge`,
  `ew_cov` and the `po.gram` functions) fitted on many threads can exhaust
  the commit limit. Present since 1.0.0. Until a release fixes it, a
  smaller pool (`threads=`) bounds it: a solve's factorization spreads over
  every thread of the pool, whatever `gram_threads=` says, so that option,
  which caps the update of the `k x k` matrix alone, does not bound it.

### Performance

- **1.0.1 against 1.0.0, measured before the release**: every one of
  `scripts/compare_release.py`'s 297 output fields over 31 specs is
  identical to 1.0.0's, bit for bit. `scripts/benchmark.py` at 200,000
  rows, seven rounds of each build in turn on an Apple M4 Pro at load 3.4
  to 5.1, both builds compiled here from their tags: `ew_cov` at twenty
  features is 6.8% faster and `corrchange`'s monitor 3.3%, and every other
  configuration is within the runs' scatter. Against 1.0.0's wheel from
  PyPI, built on another machine, a few configurations read 2-7% slower,
  which the two builds of one place did not: the difference is the build,
  not the code.
- **A wide eager `fit_predict` holds its output once, not twice, for a
  spec with no group or a single group.** Each run of rows is copied into
  the output as it ends, on another thread while the next run is learned,
  rather than every run waiting for the end of the call. A 230-statistic
  `ew_cov` over 200,000 rows returns 393 MiB and now peaks at 443-446 MiB
  above where it started, against 803-831 before, and runs 8% faster. A
  spec of many groups is unchanged. The output is the same to the bit.
  At every `threads` count from 1 to 8 it is as fast as before or faster:
  that `ew_cov` 16-29% faster, narrow models over a million rows 2-13%
  faster, with their peak down 29-63% (`seqtest` 277-297
  MiB to 98-118). A test holds every field to the bit at each count.
- **The peak-memory (RSS) budgets are recorded, at a 30% tolerance.** Two
  runs of one build on one CI runner read 14-18% apart, so 15% failed one
  of them either way. They are held on CI at each OS's oldest supported
  Python, where they are measured.
- **The streaming memory budget measures this library, not Polars'
  read-ahead.** It streams a million rows with Polars reading one row group
  ahead on four threads. With Polars' default read-ahead, a plain scan to a
  sink with no model peaked at 227 MiB for a million rows and 473 for three
  million, and at 95 and 110 with the read-ahead at one row group.

### Fixed

- **`po.gbdt.lightgbm_dataset(engine="python", in_memory=False)` refuses
  a source that gives more rows on its second pass than it was counted
  at.** LightGBM reads only the counted rows of the dataset's row
  sequence, so the extra rows went unseen. The native engine already
  refused them, and so did every other pass.
- **`ModelBank(spec)` and `ModelBank("name")` say to pass a list.** A dict
  or a string was read as a list of its keys or its characters, and refused
  as `invalid type: string "name", expected struct Spec`. It is still a
  `ValueError`.
- **A closed-groups file written as CSV no longer fails partway through a
  run.** For a model that keeps a Gram (`ewridge`, `lasso`, `ew_cov`), its
  `columns` field is a list of names, which CSV refused only after rows
  had been learned. It is written as JSON text now, as a numeric list such
  as `coef` already was, and `str.json_decode(pl.List(pl.String))` reads
  it back.

### Removed

- **`Windows.held()` and `Windows.queued()` on the native extension's window class.**
  Nothing in the package called them; they were not part of the public API.

### Tests and documents

- **The FFI leak checks each run in a fresh interpreter.** One failed on
  both Ubuntu legs of a CI run and passed on their re-run. A Linux
  measurement found no leak: the same loop in a plain script held within
  0.5 MB over 3,120 iterations, from a baseline near 73 MB, where the check
  inside the suite read a process near 615 MB. Each check now runs as its
  own pytest process, and fails if that process runs anything but the one
  test.
- **A test for every path no test reached.** Coverage of the Rust crates
  under their own tests and the whole Python suite together, and of the
  package with child interpreters traced, found 1,583 Rust lines and 157
  package statements that nothing ran. Tests now reach every one that can
  be reached, each asserting what the path produces; what is left is
  listed with the reason it cannot run.
- **Exact where nothing excuses a tolerance.** In the clock, `bocpd`'s run
  structure and the clustering models' compensated sums, 33 comparisons
  that tolerated a difference are now exact, each shown to fail on a value
  one bit off; every tolerance kept says why (libm in the path, an oracle
  computed another way, or a summation order the code does not promise).
- **Mutation testing of the new output assembly.** A scoped
  `cargo mutants` run over it left 43 mutants; tests holding each field to
  the same spec run as its parts now catch 34, and the other 9 change no
  output (each with its reason). The output is held to the bit at 1, 2, 4
  and 8 threads, and an instruction-count budget covers it at one thread
  (a four-thread count did not repeat within its tolerance, and was
  dropped).

## [1.0.0] — 2026-10-12

**Upgrading from 0.13.0.** Refit every saved bank: a bank file from 0.13.0
or any earlier release is refused by its schema version, naming the way
out. Many public names now follow Polars', and an old name is refused,
naming the new one. A target computed from its own row's columns, which
`po.target(relative_to=)` built, is now a column made with `with_columns`
before the bank, or upstream of the command line. Some models' numbers move,
and some defaults: `sgd` and `pa` standardize their features, and a model
window drops a row exactly `window_size` old. Each is under *Changed*.

### Added

- **`threads=`: the bank's thread count through the API** (task 253). On
  `ModelBank(...)`, `ModelBank.load(...)`/`load_bytes`, `po.fit_predict`
  and `po.predict`, the frame namespaces' `fit_predict` and `predict`, and
  `po.gram.lars_path`, `lars_paths` and `solve_subsets`; on the command
  line as `--threads N` or a `threads` key in the TOML, the flag overriding
  the key. An integer is a pool of that many threads, shared by every bank
  given the same count and released with the last of them; `None` is the
  process pool, which `POLARS_ONLINE_MAX_THREADS` still sizes and which a
  count never reads. Not state: a save carries no count, `load` takes its
  own, and pickle and `deepcopy` keep it beside the state. The output and
  the saved state are the same to the bit at every count. A count below 1,
  a float or a bool is refused naming `threads` (`TypeError` or
  `ValueError`); 0 is not "one per core" here. `po.thread_pool_size(threads=)`
  reports the size a count names without building anything, and
  `ModelBank.threads` the count a bank was given. `with_windows` runs no
  bank and takes none.
- **`gram_threads="auto"`** on `ewridge` and `ew_cov` (task 253), as
  `shards` takes it, and now the default (*Changed*). A count is now capped
  at the pool's size. The output is the same to the bit at every setting.
- **Added with the API's standardization** (task 244):
  `po.ColumnNotFoundError` (both Polars' `ColumnNotFoundError` and
  `ValueError`) for a missing spec column; `po.PolarsOnlineWarning`, the
  base of every warning (`UnstableWarning` also derives from Polars' own);
  `Literal` annotations on every word-valued parameter; `rmse` in every
  `po.eval` metric frame; `chunk_size` on the eager frame forms;
  `load_state=` takes a `ModelBank`; `save`/`load` take file objects and
  `load` takes bytes; `ewm_mean`/`ewm_sum`/`ewm_rate` take `reverse=True`;
  `pl.col(c).alias(n)` accepted as a target; `po.gram.Gram`, a TypedDict;
  `solve_subsets` takes a ridge grid; `unnest(separator=)`, as Polars 2.0's;
  a leading `spec` column on `marginal()` and `audit()`; `half_life`/`lam`
  on `coef()`, `marginal()` and `closed_groups()`; `instance` and
  `component` in `output_index`; `cluster`/`state`/`class` in the coef
  tables; `solve_failures` in `summary()`; `polars-online --version` names
  the state schema and the Rust Polars; the runner guide shows a TOML
  file's `[[specs]]` building the same bank in Python. The exit status and
  the files written are the command line's contract; its printed text may
  be reworded in a minor release. The test suite treats a deprecation
  warning as an error, so no recipe or test uses an old name.
- **The README's versioning is written for 1.x** (task 238 follow-up,
  review 7). 1.0 starts the API promise: pin `~=1.0` or `>=1,<2`, and the
  minor too to hold the numbers; 0.x code needs the *Changed (breaking)*
  entries, and a 0.x state is refused by its schema. GRAM says a target
  with gaps is fitted pairwise within parts (the co-moments over every
  row of a part, the target's cross-moments over its own rows), so it is
  not the fixed-effects regression on that target's rows alone (2.2e-02
  on slopes of 0.2-0.5; a target on every row is that regression to
  1.7e-14), held by a test.
- **Every capability in the docs is shown by a recipe whose printed output
  a test holds** (task 238): the README (57 recipes), a recipe per model in
  `docs/MODELS.md`, and the WINDOWS, RUNNER, STATE-WORKFLOW, GBDT and
  PERFORMANCE pages. Every guide has a README section that leads to it, and
  no reader-facing doc, docstring or error message cites the plan, a task, a
  review or a record. The model entries moved to `docs/MODELS.md`, the
  window operators to `docs/WINDOWS.md`, and `po.gbdt`'s guide is
  `docs/GBDT.md`.
- **`po.gbdt` (unstable): XGBoost and LightGBM inputs built from Arrow, as
  fast as they go** (task 242). `xgboost_matrix` returns an
  `xgboost.QuantileDMatrix` and `lightgbm_dataset` a constructed
  `lightgbm.Dataset`, built in Rust from Arrow IPC or Parquet files or a
  `LazyFrame`, streamed, through the libraries' C APIs loaded from the
  user's installed packages (nothing linked); `xgb.train` and `lgb.train`
  run unchanged, evaluation sets and callbacks included. XGBoost's cuts
  come from a 200,000-row sample (`sample_rows=None` for its own sketch).
  At 1e7 rows x 50 features XGBoost reaches its first round in 4.0 s
  against 7.0 s from numpy, and LightGBM builds in 1.45 s at 2.9 GB
  against 1.54 s at 8.9 GB from a collected frame.
  A `ref=`/`reference=` built by `po.gbdt` records each feature's
  `pl.Enum` categories, and a later frame whose Enum lists other
  categories, or (LightGBM, as XGBoost already) other features in order,
  is refused by name; a reference built elsewhere is checked by its
  feature names alone. `in_memory=1` is refused, as the docstring says.
  The native engine's XGBoost floor is 2.1, the first whose C API takes
  Arrow columns (`XGProxyDMatrixSetDataColumnar`); 2.0.x fell back to the
  Python engine with a message that did not name the floor.
- **`po.gram.merge(..., within=True)` and `solve_subsets(..., within=True)`:
  pooling within parts** (task 240). Each part's moments are pooled about
  its own means, without the between-part term: the Gram of the rows
  demeaned part by part, the within (fixed-effects) estimator. Fits give
  their slopes and a `nan` intercept, and `coef_stats` takes one degree of
  freedom per part. Held to the demeaned rows (1e-12) and to statsmodels
  with a dummy per part.
- **`solve_subsets(..., within=True, target_signs=signs)`** (task 241): a
  sign per Gram on its targets, one column per draw, so a selection's null
  runs by sign flips go through the native path; each draw gives the same
  bits as negating each block's target rows. 100 null runs of 100 halves at
  200 columns take 0.08 s.
- **Online diagnostics: calibration, breaks, robust standard errors,
  specification, tails, influence and feature health** (task 221), each a
  spec switch with its own memory (`*_half_life`; `inf` is the run-once
  form, read at Kish's size): `emit_calibration` (Mincer-Zarnowitz slope,
  intercept and Wald; default memory four times the model's half-life),
  `emit_breaks` (the recursive residual over its own spread, its CUSUM and
  CUSUM of squares, and the Wald distance between fits at one and four
  memories), `emit_robust_se` (`se_coef_hc0`, `se_coef_hac` beside
  `se_coef`; `ewridge` and `rls`), `emit_specification` (Ljung-Box, past a
  look-ahead horizon by Bartlett's covariance; Breusch-Pagan; RESET),
  `emit_tails` (skew, kurtosis, Jarque-Bera; the README sets
  `drift_threshold` by the kurtosis), `emit_influence` (an online DFFITS),
  `emit_feature_health` (each feature's spread ratio and mean shift), and
  `po.eval.diebold_mariano` and `po.eval.clark_west` with Newey-West
  variance. Each measured on planted streams and held to statsmodels or
  scipy.
- **`ModelBank.check()`** (task 223): findings about what each stream was
  fed, with severity, value, threshold and a link to its section of
  `docs/DATA-QUALITY.md`; free, the same from a state file and at any
  chunking; no error or warning on 750 clean runs, every planted problem
  found.
- **`po.spec.audit`** (task 223): what a stream's columns hold, in one pass
  and constant memory per column -- nulls, NaN, ±inf and out-of-bound
  values apart, moments, distinct values and the most repeated one, runs,
  lag-1 autocorrelation and Dickey-Fuller, median/MAD/robust z, optional
  pair correlations, and the clock's duplicate stamps, gaps and spacing;
  read with `ModelBank.audit()`, and by `check()` for nine more codes.
- **`gram_threads` on `ewridge` and `ew_cov`** (task 225): the Gram's
  update on up to n threads of the bank's pool, the same bits at every
  count; 6-7 times the merge on 8 threads at 2,000-10,000 features.
- **`po.gram.lars_path`, `po.gram.lars_paths` and `po.gram.solve_subsets`**
  (tasks 226 and 227): the exact lasso path by least angle regression,
  stopped early, many Grams at once; and many subsets of Grams merged and
  fitted in one call (3.0 s against 76 s at 2,000 columns). `lasso_path`
  runs in Rust, about 70 times faster.
- **`ModelBank.gram(dtype="float32", layout="packed")`** (task 229): half
  or a quarter of the bytes; every `po.gram` function reads every form.
- **`po.ewm_var` and `po.ewm_std`, streaming on the clock** (task 212),
  beside `po.ewm_mean`, taking Polars' parameters with `bias` (default
  False). On a clock that steps by 1 they equal Polars' `ewm_var` and
  `ewm_std(adjust=False)` to 4e-14; a window that holds one value gives
  null, a constant input exactly 0 at any level. They make a feature in
  units of its own spread a column in a stream: the README's *Features in
  units of their spread* shows the recipe, and `docs/VALIDATION.md` §6
  measures it (every model there loses less on z-scored features;
  `ewridge`'s R² on the five-row target -0.052 to -0.026).
- **`po.eval` reads a target through the spec that wrote it** (task 188;
  review round 4, YB1). `metrics`, `window_metrics` and `sums` take
  `spec=`, and `compare_specs` takes `specs=`. With it, a target renamed by
  `po.target(name=)` reads its column. Without `spec=` nothing changes,
  except that a slot naming no column now asks for it. (Task 188 also scored
  a relative target on the bank's own difference or ratio; task 201 removed
  relative targets.)
- **The release checks more before it publishes** (task 191; review round
  4, CI5, CI7, CI12, CI13). It installs the sdist into a fresh environment
  and runs it, as it does each wheel, and builds with `--locked`. It refuses
  a README pin on another minor, and publishing with entries left under
  `[Unreleased]`. A tag's annotation keeps the CHANGELOG section's `###`
  headings.
- **`bocpd`'s hazard can be a duration** (task 179): on a temporal clock,
  `hazard="1h"` is the expected time between changepoints. The step `d`
  into each row carries the chance `1 − exp(−d/τ)` of a break, computed as
  `-expm1(-d/τ)` and applied before the row is read, on the decayed clock
  (a gap past `gap_cap` counts as the cap). Under it `p_change` is the
  chance that the row began a run, a row whose step is 0 reports 0, and a
  row of weight 0 applies its step's chance and learns nothing: two steps
  with nothing learned between them give the posterior one step of their
  sum. A duration is refused without a temporal clock, beside plain-number
  clock parameters, at 0 or below, and beside `hazard_col`. A number keeps
  its per-row meaning on any spec, bit for bit. `hazard_col`'s value at a
  row is the chance of a break after that row, as its docs now say.
- **Window operators, as Polars expressions** (tasks 78, 143 and 144):
  `po.ewm_mean`, `po.rewm_mean`, `po.ewm_sum`, `po.rewm_sum`, `po.ewm_rate`,
  `po.rewm_rate` and `po.increment` each return a `pl.Expr`. The
  time-weighted mean is Polars' `ewm_mean_by`, each value held from the
  operator's last valued row, as Polars skips a null; the first of a
  stretch is held from before it. The sum is `ewm_sum_by` on distinct
  stamps (at a repeated stamp every row carries the stamp's total), and the rate is
  the sum over the decayed time the window covers. The `rewm_` forms are
  their mirrors, looking ahead. A formula around them composes with
  `pl.col`, literals, arithmetic, negation, comparisons,
  `log`/`exp`/`abs`/`sqrt`/`pow`/`clip`/`fill_null`/`is_null`/`is_not_null`,
  `when/then/otherwise`, `cast` and `alias`. A node that is not
  element-wise (`shift`, `cum_sum`, a rolling function, `over`, an
  aggregation) is refused by name. A `cast` is strict unless written
  `strict=False`, as in Polars, and a wrapping cast has no form. A formula
  is kept as a compact tree of this library's own, rebuilt through Polars'
  public builders on both sides, so a spec and a saved state carry it. The
  tree writes a null literal as `["lit"]`, a form TOML can carry, and still
  reads `["lit", null]`.
- **Which rows a window holds follows Polars' `rolling_*_by`** (task 144,
  review rounds R1 and R3): `closed` (`"right"` by default), `min_samples`,
  and every row at one stamp sharing one window. So a backward output under
  `"right"` or `"both"` waits for the next distinct stamp, and a forward
  window counts a row exactly `window_size` later. Looking ahead, `"left"`
  and `"both"` hold every row at the row's own stamp, the row included: the
  mirror of a backward `"right"` window. A window's edge between two rows is
  decided from the two rows' clocks, compared as integers in nanoseconds on
  a temporal clock and with the window's own nanoseconds. So a row exactly
  one window from another lands where Polars puts it, where a difference of
  two rounded times could put it on either side: 0.4 − 0.1 is not 0.3 in a
  double. `partial="keep"` ends a cut window at the last row the group saw.
- **`po.stream.with_windows` runs them over a stream in one pass** (tasks 78
  and 143): `po.stream.with_windows(lf, *exprs, **named, clock=..., ...)`
  reads like `with_columns`, and `lf.online.with_windows` is the same for a
  chain. Each distinct operator is computed once, operators with one
  direction, half-life, window and `closed` share a queue, and the formula
  is evaluated by Polars on each chunk it emits. A row costs the same
  however long the window, the memory is about one window of rows, and the
  rows a look-ahead holds are the input's own chunks, not copies. The clock
  policy is a spec's, in the same words: a gap past `gap_cap` or a session
  change ends every window open across it, under the operator's `partial`,
  and a reset discards them. With `group`, a session is each group's. The
  call's own keywords are not output names. Each operator is held to a
  brute-force loop from its definition, to the time-reversal identity, and
  to Polars' own functions. `tests/data.py` downloads and caches one
  symbol-day of Binance USD-M futures quotes and trades for the tests.
- **A window run saves and resumes** (review rounds R3 to R9): `save_state=`
  and `load_state=` on `with_windows`. A run on the next file goes on where
  the last one ended, and first returns the rows the state held. Under a
  slice (`head(n)`) the state records how many rows of the input were
  consumed so far, and a run resumed with `load_state` on the same input,
  unsliced, skips them. So any chain of sliced runs gives one run's output,
  whatever `chunk_rows`. The state knows its input by the input's first
  row's clock and session, and by the last rows it read. Another input, the
  same input sliced by hand, or one shorter than the rows consumed is
  refused by name (`another input`), with and without a clock column. Any
  resumed run, sliced or not, refuses an input whose first row is at the
  last stamp the state read, unless that row starts a new session: a file
  boundary inside a tied stamp cannot be told from an input that repeats
  rows the state read, which would come out twice (task 158). A group or
  session column of another dtype than the state was saved with is refused
  too, since a key is its value's text (task 159). A refusal
  while a query runs surfaces as `polars.exceptions.ComputeError` under
  py-polars 1.x and as `ValueError` under 2.0.
  Windows state version 7; a state file that cannot be read is reported as
  damaged. Nine review rounds of the window operators, each finding pinned
  by a test, are in docs/PLAN.md §14.
- **Window expressions as model targets** (task 104): a spec's `targets`
  may hold a window expression looking ahead -- `po.rewm_mean("mid",
  half_life="10s", window_size="1m") - pl.col("mid")`, or a VWAP as a
  ratio of two `po.rewm_sum`s -- named by its `.alias()`. The bank keeps a
  window core per group under the spec's own clock policy. It resolves the
  target when the row's window closes, or when a gap past `gap_cap`, a
  session change or a reset cuts it, under the operator's `partial`. It
  learns the row from it once its `embargo` has passed too, and every row is
  scored where it sits, as under any embargo. `fit_predict` refuses an embargo
  shorter than the longest forward `window_size` (none included), since a
  state that learned a row before its window closed would score the rows
  that window covers in sample. `fit` and the command line's `--no-output`
  keep no prediction, so they take any embargo, and learn each row once its
  window closes; that is a property of each call, not a flag on the bank.
  The spec, the saved state and the CLI's TOML carry the formula as the
  compact tree (`{ name = "fwd", formula = [...] }`), and a loaded bank
  resumes with the windows still open. `resid_<name>` is null on the scored
  row, where the target is not yet known. Held to the column form -- the
  same expression through `with_windows(..., like=spec)` fed back as a
  plain target under the same embargo -- prediction for prediction through
  every clock event. `po.FormulaTarget` is the table's type. `ModelBank.fit`
  over such a spec is never exempt from `OrderNotGuaranteedWarning`, since
  the target reads the rows ahead. And:
  - a boolean column reaches a formula as a boolean, where a feature also
    reads it as a number;
  - `partial="drop"` on one target leaves the row's other targets;
  - `rows_learned` counts a row when its target is released with a value;
  - `drop_groups` drops a group's window core with it;
  - a refusal leaves every spec's core as it was;
  - a window expression in a hand-written spec dict is taken on every
    surface.
- **`emit_clocks`: the clock a row was scored at, and the clock of the last
  row learned** (task 152). Two fields on every scored row, `scored_clock`
  and `learned_clock`, show an `embargo` row by row: the difference is at
  least the delay everywhere. Both are in the clock column's own type: a
  `Datetime` in its unit and zone, exact to the nanosecond, and the row's
  index in its group with no clock. `learned_clock` is null before the first row
  learned and after a reset; a zero-weight row is never the learned row.
  Kept in the state and in `last_row()`.
- `po.ops`, the operators' module, in the API reference.
- **A release is tested on the newest NumPy and on its next release
  candidate** (task 142). NumPy is the optional extra (`polars-online[numpy]`),
  and every other run used the locked version. The newest NumPy now blocks
  a publish, as the newest Polars in range does, and NumPy's next release
  candidate is an early warning, at the release and in the weekly canary.
- **Every wheel is installed and run before a release publishes** (task
  160). Three of the six wheels (Intel macOS, aarch64 Linux and musl) were
  built and uploaded without ever being imported. Each build now installs
  its wheel into a fresh environment, with its dependencies from PyPI, and
  runs a fit, a saved and resumed state, and the streaming plan on it; the
  musl wheel runs in Alpine.

- **A raw spec dict takes a duration under a clock parameter, and a formula
  keeps a date's dtype** (task 160). A `pl.duration(...)` expression or a
  `timedelta` under `half_life`, `gap_cap` or another clock parameter of a
  raw dict is converted as the builders convert it; an expression anywhere
  but `targets` is refused by name. In a window formula a `Date` or `Time`
  literal keeps its dtype, and a formula may cast to `Date` or `Time`. A
  builder's `targets` is typed as a `Sequence`, so mypy accepts a list of
  `po.target` tables, of window expressions, or a mix.

- **`PolarsOnlineDeprecationWarning` and its forwarding table** (task 198;
  review round 4, D2). From 1.0 a renamed parameter keeps working under its
  old name, with this warning, until the next major version refuses it. The
  table is empty: every rename before 1.0 stays refused by name. A spec dict,
  a builder's keyword and a TOML file (on the command line's stderr) are
  forwarded alike, at any depth. The table carries spec parameters only:
  another function's keyword, a function, a word a parameter takes, a flag,
  an environment variable, an output field or a frame column renamed after
  1.0 ships its own forwarding (a check at the function's top, a stub, an
  alias or a second column) with the same warning, in the release that
  renames it (review round 5, D4).
- **`UnstableWarning`, opt-in with `POLARS_ONLINE_WARN_UNSTABLE=1`** (task
  198; review round 4, D5, N23), as Polars' `POLARS_WARN_UNSTABLE`. It and a
  docstring label mark what 1.0 does not promise: the `with_windows` state
  file, a formula target's written form, `fit_predict_arrow`,
  `predict_arrow` and `ArrowStruct`, and the modules `po.sim` and `po.corr`.
- **`summary()` gains `weight_sum_settled`, the weight the stream settles
  at** (task 198; review round 4, D8): `(W − w₁(1 − s))/s`, with `w₁` a
  row's weight and `s` the settled fraction, null on the first row, with no
  decay and under a window. A `ReadinessWarning` says when a `min_weight`
  has gone unmet for a half-life since the stream settled, with the weight
  the row rate so far implies, and the noise gate's notice names the
  half-life that would open it (task 208). The readiness floors are final
  for 1.0.
- **`max_error_inflation` and `emit_error_inflation` work on `rls` and
  `kalman`, and `max_error_inflation` on `lasso`** (task 116, A;
  WARMUP-AND-CONVERGENCE §5.8). Each is off unless set, and `ewridge`'s
  numbers do not move. `rls` reads the gate as `ewridge` does, in sum form:
  `sqrt(1 + k / n_kish)`, Kish's sample size `s₁² / s₂` from a second weight
  sum `s₂ = Σ λ^(2i) w_i²` the state now keeps; its row field is
  `sqrt(1 + ‖R⁻ᵀz‖² s₂ / s₁)` from the factor it keeps. `kalman` reads each
  row's own `sqrt(1 + z'P⁻z / R)`, exact, `P⁻` the prior covariance after
  the row's transition and process noise and `R` its `obs_var` or the
  residual variance it holds; the gate withholds row by row, and the summary
  reports the mean field. `lasso` reads `sqrt(1 + df / n_kish)` per path
  point, `df` the active coefficients plus the intercept, which bounds the
  elastic net's degrees of freedom from above; `emit_error_inflation` stays
  refused on it, since it keeps no factor. The scalar EW models keep their
  refusal, which now says why: `1 / n_kish` is a mean's variance, not a
  standard deviation's or a correlation's, and their `min_weight` of `k + 1`
  holds the gate's point. Held to filterpy's prior predictive variance,
  padasip's inverse Gram, and a calibration on data the filter is exact for:
  the mean of `e² / (R (1 + h))` is 1 within 0.089.
- **`huber` and `quantile` report `support_coef` beside `coef`** (task 116,
  B): the share of each coefficient the data determined rather than the
  ridge, as the loss weighs the rows, `1 − λ (A⁻¹)_jj` on the band system
  each solve inverts, the formula `ewridge` reads (WARMUP-AND-CONVERGENCE
  §2.2). A new column in the output struct, on `coef`'s rows, with
  `min_support_coef` and its feature in `summary()`, and the once-only
  warning under its rule (*Fixed*). Persisted per target (schema 45). Held
  to numpy's and faer's inverse: a duplicated pair reads 0.5 under both
  losses.
- **`emit_se_coef` writes `se_coef`, each coefficient's standard error in
  `coef`'s units** (task 116, F), the intercept's included, on `coef`'s rows
  and laid out like it: `diag(T Cov Tᵀ)`, `T` the map `coef` is read out by.
  `ewridge`: `Cov = σ̂² M`, `M = Σ̂⁻¹ / n_kish`, which leaves out the
  ridge's sandwich and so errs large; `rls`: `σ̂² (s₂ / s₁) A⁻¹`, `O(k³)` on
  the `coef` schedule; `kalman`: `P`, its posterior, exact. `σ̂` is the
  row's EW out-of-sample residual spread (`sigma`), `sqrt(1 + h)` larger
  than the noise in warm-up, so the error errs large there; null until a
  spread exists. A report, not a gate. Refused by name on `lasso`
  (post-selection), `huber` and `quantile` (an M-estimator's covariance is a
  sandwich) and the gradient models (no second moment). Unnests as
  `se_coef_<target>_<term>`. Held to statsmodels' WLS `cov_params()`,
  filterpy's `P` and padasip.
- **The command line closes a run with a readiness line per spec** (task
  116, H; WARMUP-AND-CONVERGENCE §7.9). After `wrote N rows`, one line per
  spec whose groups ended withheld, counted by `withheld_reason`, or whose
  `min_support_coef` is below 0.5:
  `spec "m": 2 groups whose last row was withheld (below_min_weight 2); 1 group with min_support_coef < 0.5`.
  Nothing for a spec with neither.
- **The command line takes `--skip-learned`**, and the TOML key
  `skip_learned` (task 196; review round 4, N26, AP22), as Python's
  `ModelBank.skip_learned` does: a resumed run drops the rows each group's
  saved clock has passed. It needs `load_state` and a spec that reads a
  clock.
- **New parameters, each with an entry under *Changed (breaking)*:**
  `closed` on the windowed models (task 196), `pa`'s `standardize` and
  `bocpd`'s `warm_rows` (task 195), and `sgd`'s `strict_binary`, which
  refuses a chunk holding a logistic label outside 0 and 1 (task 195, S4).
- **`gram.INTERCEPT`, `eval.SUM_FIELDS`, `eval.RESERVED`, `stream.ROLE` and
  `corr.Z_CLIP` are exported and in the reference** (task 197; review round
  4, N24), where the docs linked them.

### Changed (breaking)

Code that ran on 0.13.0 must change for these: a name, a refusal, a
reinterpreted parameter, an output's dtype or a file to refit.

- **py-polars 1.37.0 or newer is required, up from 1.34.0**
  (`polars>=1.37.0,<3`; task 247). Every surface that reads a query in
  chunks reads with `LazyFrame.collect_batches`, which before 1.37.0 runs
  the query ahead of a slower reader without limit. Draining a 1 GB parquet
  scan held 1,586 MB on 1.34.0 and 1,591 MB on 1.36.1, against 329 MB on
  1.37.0; `lf.online.fit_predict` over it peaked at 1,768 MB on 1.34.0 and
  920 MB on 1.37.1, and `po.gbdt`'s parquet build at 2.3 GB. On those
  versions a source larger than memory was held whole. The release's floor
  leg found it, and the whole suite passes on 1.37.0. `ModelBank` on frames
  still works from 1.28.1, outside the declared range.

- **The API standardized before 1.0** (task 244). A renamed *parameter*
  is read under its old name with a `PolarsOnlineDeprecationWarning` until
  2.0; a renamed *output field or frame column* cannot be, so these are
  breaking now, and the field grammar is declared stable from 1.0.
  - **Output fields** follow one grammar: kind, qualifier, columns,
    `__`grid point, `@`instance. `lag_corr_<a>_<b>_l<l>` ->
    `lag_corr_l<l>_<a>_<b>`; `filtered_<j>`/`predicted_<j>` ->
    `filtered_state<j>`/`predicted_state<j>`; a lasso's `__l<penalty>` ->
    `__p<penalty>`, and a one-point path writes none; `reset_<t>` ->
    `ramsey_reset_<t>`.
  - **Dtypes:** every count is `Int64` in every frame and field.
    `ew_class`'s `class`, `selected_<t>`, `describe().role` and
    `closed_groups().rcov_kind` are `Enum`s.
  - **Frame columns:** `groups()` `rows_processed` -> `rows_fed` (now the
    rows fed, skipped ones included, as `summary()` counts them) and
    `last_clock` -> `clock_last`; `summary()` `last_clock` -> `clock_last`,
    `min_support_coef(_feature)` -> `support_coef_min(_feature)`;
    `describe()` `null_count` (every unusable value) -> `unusable_count`;
    `audit()` `rows` -> `rows_fed`, `null` -> `null_count`, `nan` ->
    `nan_count`, `pos_inf`/`neg_inf`/`beyond_bound` -> `*_count`,
    `distinct` -> `n_unique`, and its clock table's `max_step` -> `step_max`;
    `marginal()` `t_serial` -> `t_stat_serial`; `closed_groups()`
    `pair_t_serial` -> `pair_t_stat_serial`; the `gram()` key and closed
    column `cross_centred` -> `cross_centered` (`po.gram.from_row` still
    reads the old key). `solve_failures()` returns a frame;
    `output_index`'s `half_life` is `inf`, not null, for an infinite one;
    `coef_index` returns an empty frame for a spec with no named
    coefficient, as `coef_fields` does.
  - **`po.eval`:** under `binary` (now read from a logistic spec by
    default) the columns are `brier_skill` and `accuracy`, not `r2` and
    `hit_rate`; a key below `min_samples` keeps its row with null metrics.
    The LARS paths' `stop` value is `"max_iter"`, not `"max_steps"`.
  - **`ew_cov`'s variances are unbiased by default, as Polars'**:
    `ew_cov(bias=False)` is Polars' name and default; `var`, `std`, `cov`
    and `pc<j>_var` carry `W²/(W² - Σw²)`, Kish's `n/(n-1)` (1.018 in
    steady state at a half-life of 20 rows, 1.207 at 2), matching Polars'
    `ewm_var(bias=False)` to 2.8e-15; `mahal` is divided by its square
    root; no correlation moves; with one row of weight the variance is
    null. `bias=True` keeps the old numbers. `gram()` and closed groups
    report the moments as kept, with `n_kish` beside them.
  - **The command line is `polars-online`**, not `online` (release assets
    `polars-online-<target>[.exe]`, messages prefixed `polars-online:`).
    `ONLINE_TIMING` is `POLARS_ONLINE_TIMING`, on at `1` only; the old name
    turns nothing on and prints a notice. A relative path in a TOML config
    is read from the config file's directory; a flag's path still from the
    working directory. The progress line is drawn only on a terminal.
  - **Spec keywords renamed (forwarded):** `kmeans(k=)` -> `n_clusters`,
    `hmm(k=)` -> `n_components`; `seed_rule` -> `init` (`"kmeanspp"` ->
    `"k-means++"`); `hmm`/`ew_class` `covariance` -> `covariance_type`
    (`"shared"` -> `"tied"`, `"diagonal"` -> `"diag"`; `ew_class` defaults to
    `"full"`); `bocpd` `emission` -> `covariance_type` (`"gaussian"` ->
    `"full"`; `"robust"` -> giving `robust_beta`, defaults unchanged);
    `bocpd`'s `prior_mean`/`prior_kappa`/`prior_nu`/`prior_scale` ->
    `mean_prior`/`mean_precision_prior`/`degrees_of_freedom_prior`/
    `covariance_prior` (scikit-learn's names); `window_every` ->
    `snapshot_every`; `max_rows_between_pca` -> `max_rows_between_pcas`;
    `lasso(lasso_path=)` -> `penalties=`; `corrchange` `span_rows` ->
    `window_rows`, `reset_on_flag` -> `change_action` (`"flag"`/`"reset"`).
    Spec dicts, `ModelBank.specs`, saved states and the resolved defaults
    write only the new names. `holt`/`seqtest` lose `features=`;
    `kmeans`/`micro` show `standardize=True`, and `scale_floor` beside
    `standardize=False` is refused. Every refusal of a word outside a list
    reads `spec "m": <param> must be one of ...; got "x"`.
  - **Methods and helpers renamed (forwarded):** `fit`/`fit_predict_batches`
    take their options by keyword; `save(path=)` -> `file`, `load(path=)`
    -> `source`; `to_json`/`save_json` -> `write_json(file=None)`;
    `rows_fed()`/`output_fields()` -> properties; `po.rewm_*` ->
    `po.ewm_*(..., reverse=True)`; `po.eval` `spec_name` -> `spec` (a str
    or the spec dict), `spec_names` -> `specs`; `po.gram.subset(cols=)` ->
    `columns`; `lars_path`/`lars_paths(max_steps=)` -> `max_iter`;
    `po.corr.matrix` -> `po.gram.correlation`. `po.gram.lasso_path`'s
    `tol` is the `lasso` model's 1e-10 (was 1e-7). Saved banks are refused
    (schema 61).
- **Every integer output is `Int64`** (task 238): `kmeans`' `cluster`,
  `micro`'s `n_clusters` and `n_micro`, and `hmm`'s `state` were `Int32`,
  while `micro`'s `cluster` and every id, count and run length was `Int64`,
  so code reading `cluster` from one model broke on the other's.
  `output_index` no longer names an `i32`.
- **The window formula refusal lists everything a formula reads**, in
  Python and on the command line (negation, `&`/`|`, `pow`, `is_null` and
  `is_not_null` were missing), from one list both check.

- **A Poisson `sgd` fit refuses a chunk with a negative target, naming the
  row** (task 209), as scikit-learn's `PoissonRegressor` does and as
  `strict_binary` refuses a logistic label. A count is never negative, and
  the gradient `p - y` drove the prediction to the link's floor, e^-30.
- **Every saved bank must be refit.** A bank file now carries schema 60,
  and one saved by 0.13.0 (schema 20) or any earlier release is refused by
  its version, naming the way out: refit from the input. Ten changes
  moved the layout: the stream's diagnostics (task 146), the names the
  specs a file stores carry (task 144), the window core a formula target
  keeps (task 104, then review rounds R4 and R6), the PCA, pruning and
  window cadences of `ew_cov`, `micro` and the windowed models (tasks 161,
  163 and 162), `lasso`'s threshold per target (task 174), the stamps a
  model window keys its snapshots by (task 175), `quantile`'s band factor
  (task 170), the elapsed clock an embargo's held rows are measured on
  (task 176), and where each stream's `coef` cadence stands (task 178). An
  `ew_cov` state with `mahal_quantiles` is refused too. Schema 37 keeps
  the stamp of the last solve, PCA refresh and checkpoint (task 180).
  Schema 38 drops a Gram index nothing read from the systems `ewridge` keeps
  for its readiness statistics, and lets a closed `rcov` row's
  `psd_repaired` be null (task 186). Schema 44 follows tasks 194 to 202:
  the stream's state as one value, the clock range as clock values and the
  key columns' types (194); the residual scales, `pa`'s scaler, `bocpd`'s
  warm-up and the per-target thresholds (195); the window's edge and the
  renamed counts (196); an integer clock held as one (200, windows state
  8); relative targets removed (201); and the target's own spread (202).
  Schema 45 adds `rls`'s second weight sum `s₂` and the data shares
  `huber` and `quantile` keep per target (task 116). Schema 46 keeps the
  readiness notices' wait (task 208). Schema 47 adds the standardized
  models' warm-up count and holds `sgd`'s and `pa`'s coefficients in the
  caller's units after it (task 206). Schema 48 is a `with_windows`
  state's version 9 (task 212: the variance operators). Schema 49 adds
  `kalman`'s anchor and the clock since each covariance last observed its
  target (task 211). Schema 50 sizes `kalman`'s prior from a median of its
  first innovations (task 214). Schema 51 drops `ftrl`'s penalty scale and
  keeps `kmeans`'s and `micro`'s centres as compensated pairs (task 215).
  Schema 52 counts each target's rows of positive weight, and all rows, in
  a windowed model's state and in each of its snapshots, and each slot's
  residuals in the residual spread's window (task 217). Schema 54 adds
  `audit` (task 223), schema 56 the diagnostics' accumulators (task 221),
  schema 57 the error inflation a held row was scored with (review
  round 6), schema 59 the audit's smallest change and schema 60 the
  diagnostics' sums under a horizon and the twin fits' cross sums (tasks
  233 and 232). It refuses 59 and older, and so do the models' own states.
- **A state is loaded whole or refused, never mended** (task 198; review
  round 4, D1, CC8). A state missing a field written since an older layout,
  or holding a vector of the wrong length, such as a mean's low part, is
  refused where it was filled in. Every schema this build loads is frozen
  in the tests: each loads, goes on to the bit and saves its bytes again.

- **A fit nobody solved predicts nothing** (task 186; review round 4, CC1).
  `ewridge`, `lasso`, `huber` and `quantile` predicted a target no solve had
  fit, such as a late target or one whose first solve failed, from zero
  coefficients. That gave exactly 0.0 until the next scheduled solve: on 56
  of 80 rows under `solve_every=1000`, and 4 under the default cadence. Such
  a target now predicts null, and its `coef` entries are null, until a solve
  sees its rows. A fitted target whose weight a gap takes to exactly 0 keeps
  its fit, and so does `ewridge`'s `coef_prior` under a ridge.

- **A spec value that sizes memory before the first row has a ceiling**
  (task 193 and its merge; review round 4, CD10, CF2, CE9). A lag,
  `resid_autocorr_lag` and `n_perm` are refused past 2^20, `kmeans`' `k`
  past 2^16 and its warm-up buffer past 256 MiB, and `hmm`'s `k` past 1024.
  An `rcov` ring whose lagged products would pass 256 MiB is refused too.
  Each refusal names the value. `marginal(lags=[2**62])` panicked in the
  builder, `lags=[10**11]` reserved 2.4 TB, and `hmm(k=2**62)` grew memory
  without bound. One legitimate spec is hit: an automatic `rcov` ring at 100
  features over a block of 10^6 returns, about 1.1 GB.

- **A parameter its mode does not read is refused** (task 193; review round
  4, CF6, CE4, PC6, PC8). `kmeans` refuses `dead_frac > 0` beside
  `split_merge = 0`, and a `warm_rows` below `k`, as `hmm` does; its default
  `warm_rows` is now the larger of 500 and `k`. `hmm` refuses `transition`
  beside `tvtp_coef`, and its warm-up parameters beside given states.
  `rcov` refuses `jitter`, `max_bandwidth` and `theta` under a kind that
  does not read them, and the builder's `jitter` and `theta` default to
  `None`. `kalman` takes `coef_half_life` or `q`, exactly one: `q` alone was
  refused for a missing half-life, and the two together ignored the
  half-life.

- **The builders refuse the empties a raw dict is refused for** (task 193;
  review round 4, YA5, PC10). `feature_sets={}`, `blocks={}`,
  `mahal_quantiles=[]` and an empty target name are refused. A grid listing
  0 and -0 is refused as a duplicate, and a field named for -0 is named for
  0: `__r0`, where it was `__r-0`. A tuple comes back from the bank as the
  list it went in as.

- **A number-clock step past the largest double is refused by row** (task
  193; review round 4, PB7), before anything is touched. A clock from
  −1e308 to 1e308 was taken, and `coef_every=100` then wrote `coef` on
  every row.

- **`corrchange(kind="sequential")` refuses an `alpha` too small for its
  pairs** (task 186; review round 4, CD12). A share of `alpha` per pair
  below 2^-52 is refused by name, where the test ran unable to flag.

- **`refresh_time` refuses a value column that is not numeric** (task 187;
  review round 4, PC7), as the bank refuses such a feature. A `String`
  column gave an empty grid, day counts or epoch numbers. A value that is
  NaN, infinite or past 1e100 is now a tick that observed nothing, so a
  point that waits on such a series completes later.

- **`po.gram.solve` and `po.gram.lasso_path` refuse numbers outside their
  ranges** (task 188; review round 4, YB12). A ridge, penalty or weight must
  be finite and at least 0, `l1_ratio` within [0, 1], `max_iter` at least 1,
  and `tol` finite and above 0. `max_iter=0` returned all-zero slopes.

- **Four frames keep the columns and dtypes their inputs give** (tasks 187
  and 188; review round 4, SF3, YB2, YB14). `coef()` on a bank with no
  coefficient spec has every other `coef()`'s columns, so the frames
  concatenate. `po.stream.embargo(weight=)` takes an integer or Boolean
  weight, which died in the merge with a `SchemaError`, and the weight
  comes back `Float64`. `sim.regimes`' `activity` is `Float64` with or
  without activity. `rolling_metrics`' `window_start` keeps an integer
  clock's dtype, and refuses a `window_size` that is not whole on such a
  clock.

- **`ew_cov`'s principal components refresh on the clock** (task 161), as a
  regression's solve does. `pca_every` counts the clock's units, as
  `solve_every` does: a number of the clock column's units, a duration on a
  temporal clock (`"5m"`), or `0` for every row. `max_rows_between_pca`
  caps the rows between refreshes, as `max_rows_between_solves` does, and
  whichever comes first refreshes. With neither, the components refresh
  every row, as before. A spec without a clock column is unchanged, its
  clock being the row's number; a clocked spec that gave `pca_every=N` now
  refreshes every `N` clock units, not every `N` rows. A spec with
  `max_rows_between_pca` alone exports to JSON again; `to_json()` refused
  it while it was unreleased.

- **`micro` prunes on the clock** (task 163), as a regression's solve is
  scheduled. `prune_every` counts the clock's units: a number of the clock
  column's units, a duration on a temporal clock (`"10m"`), or `0` for
  every row. `max_rows_between_prunes` caps the learned rows between
  checkpoints, and whichever comes first checkpoints. With neither, every
  100 learned rows, as before. A row of weight zero advances the clock, so a
  quiet spell prunes faded summaries on time, where the learned rows alone
  waited for the next learned row. DenStream checks every `Tp` clock units,
  which `prune_every` can now follow. A spec that gave `prune_every=N`
  counts clock units now: without a clock column the first checkpoint comes
  a row later (the first row is at clock 0) and rows of weight zero count;
  `max_rows_between_prunes=N` is the old cadence exactly.

- **A window's snapshots are spaced on the clock** (task 162), in
  `ewridge`, `lasso`, `ew_cov`, `ew_class` and `marginal`, as a regression's
  solve is scheduled. `window_every` counts the clock's units: a number of
  the clock column's units, a duration on a temporal clock (`"1m"`), or `0`
  for every row. `max_rows_between_snapshots` caps the rows between
  snapshots, and whichever comes first takes one; with neither, every row,
  as before. Under a clock spacing the effective window is within
  `window_every` of `window_size`, in clock units, and a burst of rows inside
  one spacing takes no snapshot of its own, so the ring holds about
  `window_size / window_every` snapshots whatever the row rate. A thinning
  `window_budget` doubles whichever cadence is in force, and the refusal
  past a budget names it. A spec without a clock column is unchanged; a
  clocked spec that gave `window_every=N` now means `N` clock units, and
  `max_rows_between_snapshots=N` is the old cadence exactly.

- **`drift_threshold` is a clock parameter, required with a clock** (task
  168; review 2026-10-05, CC1). The drift detector sums each row's excess,
  in `sigma`, times the row's clock step, so its threshold is `sigma` times
  clock time: a number of the clock column's units, or a duration on a
  temporal clock (`"20m"` is one `sigma` of excess held for twenty
  minutes). The default of 20 stays only without a clock column, where a
  row is one unit and it is the classic Page-Hinkley test. A spec with a
  clock and `emit_drift` and no threshold is refused, naming the fix, as one
  without `gap_cap` is. A temporal clock refuses a plain number, and a
  numeric clock a duration. Before, every temporal clock was read in
  seconds whatever the column's own unit, so the default was 20
  `sigma`-seconds there. At a row a minute it flagged 244 of 3,000 rows of
  noise, where `"20m"` flags none. To keep a spec's old numbers, give
  `drift_threshold=20.0` on a numeric clock and `"20s"` on a temporal one.

- **A window looking ahead under `group` needs a clock column** (task 173;
  review 2026-10-05, PC1). `with_windows` refuses `po.rewm_mean`,
  `po.rewm_sum` or `po.rewm_rate` under `group` with no clock column,
  through `po.stream.with_windows`, `lf.online`, `df.online` and `like=`,
  and a spec refuses a window target under `group` with no `clock`, both
  with one message naming the fix. On a row count, a group that fell
  silent never closed its windows, and `with_windows` held every later row
  of every group to the end of the input: 500,001 rows and 117 MiB more
  over 2M rows, where about one window was promised. Without a clock there
  is no `gap_cap`, which bounds a silent group on a clock.

- **`coef_every` counts the clock, as `solve_every` does** (task 178). A
  number of the clock column's units, or a duration on a temporal clock
  (`"5m"`), writes `coef` once the clock has moved that far since the
  group's last `coef` row, measured on the exact decayed clock (task 175);
  `max_rows_between_coefs` writes it after that many accepted rows, counted
  as `coef_every` counted them; whichever comes first. **`coef_every=0`,
  which meant the default, now means every row**; leave it unset (`None`)
  for the default, each group's last row in each chunk. A spec with a clock
  that gave `coef_every=N` now means N clock units: write
  `max_rows_between_coefs=N` for N rows. Without a clock column the clock
  is the row's number, so `coef_every=N` still writes every N-th row,
  skipped rows counted. Under a cadence the `coef` rows no longer include
  each chunk's last row, so they no longer depend on the chunking; a clock
  reset starts the cadence over. Both are refused on a model without
  coefficients, `coef_every=0` included. No model's numbers move: only
  which rows carry `coef` and `support_coef`.

- **The public names follow Polars, and say what they do** (task 144; the
  user, 2026-10-02: "Add all", and no backward compatibility for outputs).
  No aliases: an old parameter is refused naming the new one, from a spec
  builder, a spec dict, `with_windows` and a TOML file; an old output name
  is simply gone. The two tables after this list name each one.
  - **One clock rule in place of two**: `on_clock_reset` and
    `min_backwards_jump` are `restart_after_step_back`. Unset, every step
    back is refused (what `"error"` did); given a clock amount, a step back
    larger than it starts the model over and one no larger is still refused
    as a late row (what `"reset_state"` with `min_backwards_jump` did; the
    comparison is inclusive). In the specs and in `with_windows`.
  - The spec builders refuse two outputs that would render to one field
    name, naming the inputs that collided.

The parameters task 144 renamed:

| was | is |
|---|---|
| `halflife`, alone and in every name that spells it | `half_life`: `long_half_life`, `coef_half_life`, `revert_half_life`, `select_half_life`, `level_half_life`, `trend_half_life` |
| `label_delay` | `embargo` |
| `max_dclock` | `gap_cap` |
| a model's `window`, and `po.eval.rolling_metrics`'s | `window_size` |
| `min_periods` | `min_weight` |
| `emit_resid_z` | `emit_zscore` |
| `sgd`'s `scale_features` | `standardize` |
| `add_intercept` | `fit_intercept` |
| `lasso`'s `max_cd_iters` and `cd_tol` | `max_iter` and `tol` |
| `corrchange`'s `reset` | `reset_on_flag` |
| `ridge_decay`, a bool | `ridge_scale = "mean"`, the default, or `"sum"`, checked by value in the builder |
| `on_clock_reset` and `min_backwards_jump` | `restart_after_step_back`, the one clock rule above |

The output names task 144 renamed:

| was | is |
|---|---|
| `n_eff`, in every field, in `closed_groups`, `coef()`, `last_row()`, `marginal()` and `gram()`, and in `po.eval`'s sums | `weight_sum`, as `summary()` already called it: `weight_sum@h10`, `pair_weight_sum` |
| `withheld_reason`'s value for the weight gate | `below_min_weight` |
| `coef()`'s `lambda` column | `penalty` |
| `resid_z_<t>` | `zscore_<t>`: a target named `z_y` collided with `resid_z_y` |
| `lam_selected_<t>` | `penalty_selected_<t>` |
| `pcorr_<a>_<b>` | `partial_corr_<a>_<b>` |
| `absresid_q<p>` | `abs_resid_q<p>` |
| the PCA loadings, `pc<j>_<feature>` | `pc<j>_loading_<feature>`: a feature named `var`, `share` or `score` collided with the component's fields |
| `bocpd`'s `logscore` | `loglik` |
| `hmm`'s `p_<k>` and `p1_<k>` | `filtered_<k>` and `predicted_<k>` |
| `micro`'s field `micro` | `micro_id` |

- **`po.corr.signal_share` takes a Kish size** (task 148): its second
  argument is `n_kish_blocks`, was `n_eff_blocks`. The sampling variance of
  a correlation's Fisher-z is `1 / (n - 3)` at Kish's `n`; `weight_sum` is
  a weight, about half of it, and doubled the noise floor.

- **Builders and helpers refuse what they ignored or crashed on** (task
  160). The eight builders of models with no target (`ew_cov`, `kmeans`,
  `micro`, `deco`, `bocpd`, `corrchange`, `hmm` and `rcov`) refuse
  `features=[]` by name, where it raised `IndexError`, and the five that took
  `targets=` refuse it as `ew_cov` does. `po.spec.sgd` refuses `huber_delta`,
  `quantile` or `eps` beside a loss that does not read it, and `power` beside
  a schedule other than `"inv_scaling"`. `po.spec.lasso` refuses
  `max_iter=0`. A window operator refuses `partial` without a `window_size`,
  and a formula refuses a cast to a parametrized dtype, such as `Datetime`
  or `List`, by name. A `save_state` that is a directory is refused when the
  plan is built, not after the stream.

- **A broken bank refuses every export** (task 160). `save(path)` raises
  `ValueError`, as `save_bytes` does, and leaves the file untouched, where it
  raised `OSError`; `to_json()` and `save_json()` refuse it too.

- **`po.spec.marginal` writes its optional keys only when they are given**
  (task 160): `lags`, `cross_lags`, `serial_rule`, `bins`, `bin_rule`,
  `bin_warm_rows`, `bin_edges`, `bin_budget`, `shards`, `window_lags` and
  `feature_moments`, as the saved spec does, so `ModelBank([s]).specs[0] ==
  s`. Code that indexed one of them in a marginal spec reads it with `.get`.

- **More of what crashed, hung or did nothing is refused by name** (task
  160). `corrchange` refuses a `boundary_gamma` above 0.49, whose critical
  value took minutes to hours to solve, and a non-default `alpha_adjust`
  under `kind="window"`, where it did nothing. `rcov` refuses a
  `bandwidth`, `max_bandwidth` or `preavg_rows` above `block_rows`, a
  `theta` whose window is longer than `block_rows`, and a ring, window,
  jitter or stride above 2^20, which panicked or aborted the process; and
  `preavg_rows=2` without `psd`, where the estimate is the zero matrix. A
  spec refuses `gap_cap` without a clock (so does `with_windows`),
  `half_life=[]`, and a `coef_min`/`coef_max` list of the wrong length even
  when every bound is infinite. A dict or TOML spec now meets the builders'
  refusals of a formula target named after its own column and of an `sgd`
  parameter its loss or schedule does not read. In Rust, every model's
  `new` refuses a half-life of 0 or below, or NaN, and a `lam` outside
  (0, 1].

- **`refresh_time` returns its columns in their own dtypes** (task 160).
  `time_refresh` is the completing tick's clock in the clock column's own
  dtype, exactly, where it was a `Float64` of the clock's physical integer.
  The group column is the input's own value at each completing tick, so
  `Datetime`, `Time`, `Struct`, `Boolean` and zoned keys round-trip.

- **Names that follow Polars and the library's own words** (tasks 194, 196
  and 197; review round 4, N1-N10, N14-N16). Each old name is refused,
  naming the new one:

  | was | is |
  |---|---|
  | a spec's `type = "ew_ridge"` | `type = "ewridge"`, the builder's spelling; core messages say `huber:` or `quantile:` where they said `robust:` |
  | `chunk_rows`, the TOML key and `--chunk-rows` | `chunk_size` and `--chunk-size`, Polars' name |
  | the command line's `--resume` | `--load-state` |
  | `kmeans`' `update_every` and `split_merge_every`; `corrchange`'s `permute_every` | `update_every_rows`, `split_merge_every_rows`; `permute_every_rows` |
  | `rls`'s `ridge` | `delta`, the prior's strength |
  | `ew_cov`'s statistic `lagcorr`, its fields `lagcorr_<a>_<b>_l<ℓ>`, and `marginal()`'s and `closed_groups()`' `lagcorr_*` | `lag_corr`, `lag_corr_<a>_<b>_l<ℓ>`, `lag_corr_xx` and the rest |
  | `kmeans`' field `dist2` | `dist_second`, the distance to the second-nearest centre |
  | `marginal()`'s `t` and `closed_groups()`' `pair_t` | `t_stat` and `pair_t_stat` |
  | `closed_groups()`' rcov block `bandwidth_used`, `omega2`, `iv_sparse`, `iq`, `psd_repaired` | `rcov_bandwidth_used`, `rcov_omega2`, `rcov_iv_sparse`, `rcov_iq`, `rcov_psd_repaired` |
  | `ModelBank.rows_seen()` | `rows_fed()` |
  | `po.eval`'s `min_obs` and `by=` | `min_samples` and `group=`, which takes one key as a bare string |
  | `po.eval.rolling_metrics(window_size=)` | `window_metrics(every=)`: its windows do not overlap, as Polars' `group_by_dynamic(every=)` |
  | `po.corr.shift` | `po.corr.absorption_shift`; Polars' `shift` is a lag |
  | `po.gram.lasso_path(lambdas=)` | `penalties=`, the name `coef()` reports them under |

- **`holt`'s `level_half_life` is removed** (task 196; review round 4,
  N16): the level takes the spec's `half_life`, and the old key is refused
  naming it.
- **Relative targets are removed** (task 201). `po.target(relative_to=,
  relative=)` and a target table's `relative_to` and `relative` keys are
  refused by name. Compute such a target as a column with `with_columns`,
  upstream for the command line, preferring a log ratio or a difference for
  a return: a plain ratio sits about 1, where every row is a hit. Every
  target's `hit_rate` is taken about 0. `po.target` keeps `name=`, and
  formula targets stay.
- **The windowed models take Polars' `closed`, default `"right"`** (task
  196; review round 4, N17): a row exactly `window_size` old leaves the
  window, as in Polars' `rolling_*_by`, where it stayed. On a 1 ms clock
  with a 1 s window `weight_sum` is 1000 where it was 1001. `closed="both"`
  keeps the old edge, to the bit; `"left"` and `"none"` are refused.
- **`sgd` and `pa` standardize their features by default** (task 195; review
  round 4, U2): `standardize=True`, and `pa` gains the parameter. A fit is
  then free of the features' units. Standardizing costs about 23% of `sgd`'s
  throughput and 21% of `pa`'s.
- **`huber_delta` defaults to 1.345, the 95%-efficiency constant** (task 195;
  review round 4, U1, U3), on `huber` (from 1.5) and on `sgd`'s `huber` loss
  (from 1.0), whose cut is now in units of each target's residual standard
  deviation, as `huber`'s is.
- **An insensitivity band is in units of the target's own spread** (tasks
  195 and 202; review round 4, U1). `pa`'s `eps`, and `sgd`'s under
  `loss="epsilon_insensitive"`, are multiples of the EW standard deviation
  of the target around its EW mean, where they were in the target's units.
  A fit from zero coefficients on a target far from zero no longer stalls:
  at a level of 1,000 without decay, `pa`'s R² goes from −52.6 to +0.965.
  The default `eps` is 0.01, where it was 0.1 (task 203): the band does not
  shrink as the fit improves, so it must sit below a good fit's errors. On
  a target predicted to within 1% of its spread, 0.1 stopped the fit about
  0.08 off the truth. On a target predicted less well (R² 0.98), `pa` at
  `c = 1` fits about a third worse out of sample at 0.01 than at 0.1 (2.2
  against 1.6 times the noise), and `c=0.1` damps best there (1.3): the
  tube is its only damping against noise. Above about R² 0.99 the wider
  tube is the smaller loss (at R² 0.9975: 2.0, 1.2 and 1.7).
- **`bocpd` sets a left-out prior from its first rows** (task 195; review
  round 4, U4, U5). Without `prior_mean` or `prior_scale`, the first
  `warm_rows` learned rows (default the feature count plus 2) set it from
  their mean and covariance, and report null. The identity prior made a
  stream at 1e-4 a changepoint on every row and one at 1e4 never break.
  `prior_nu` defaults to `d + 2` under `gaussian` and 3 under `diag` and
  `robust`. In the REGIMES benchmark false alarms fall from 0.68 to 0.53
  per 1000 rows and the median delay rises from 98 to 121.
- **Clock columns in the frames keep the clock's own type** (tasks 194 and
  200; review round 4, N18). `summary()`, `groups()` and `closed_groups()`
  give the clock range in the clock column's dtype, exactly, where a
  temporal clock read as Float64 seconds (64 ns off at 2024). An integer
  clock is held as an integer: its fields, `scored_clock` and
  `learned_clock` included, are its own integer dtype. Over specs whose
  clocks differ in type, these frames ask for `spec=`.
- **`closed_groups()`' `rows_fed` and `rows_learned` are UInt64**, as in
  `summary()` (task 194; review round 4, N19).
- **`group=` on the readers takes a list of keys, `None` for the null
  group, and integer keys list in numeric order** (task 194; review round
  4, N21): `coef`, `gram`, `last_row`, `summary`, `describe` and `marginal`.
  Another element type raises `TypeError`.
- **A key or clock column that changes type is refused by name** (tasks 194
  and 200; review round 4, N22). A group or session column keeps the type
  of its first chunk, in the state too: an Int64 key then a Float64 one
  started every group over. A clock that turns from integer to float, or to
  an integer of another width, is refused, and so is a `UInt64` clock value
  past the largest `Int64`.
- **More values are refused by name** (tasks 195, 196 and 197): a row cap
  of 0 (`max_rows_between_solves` and the rest) and `pca = 0` (U7);
  `refresh_time`'s clock column of any type but a number or a time, where
  text of digits was read as a clock; and `corrchange(kind="sequential")`
  with a share of `alpha` per pair below 5e-11, where the floor was 2^-52:
  past it the critical value's error grows from 2% to 29% at 1e-11.

### Changed

Numbers move in most of these, each saying by how much; under this
project's versioning that is carried by the minor version before 1.0.

- **`gram_threads` defaults to `"auto"`, which splits only into idle
  threads** (task 253; it was 1). On each chunk the bank counts the
  (spec, group) tasks it runs side by side, `T`, on its pool of `P`; when
  `2T <= P` each task's `k x k` update may use `2P // T` threads, at most
  `P`, and otherwise one. A function of the two counts, not of timing.
  Outputs and saved states are unchanged to the bit, at every count and
  chunking, and a state saved under the old default loads and continues
  bit-identically (the setting is not state; a spec that left the key out
  still writes none, and now runs `"auto"`). Measured on 14 cores against
  1, two runs of 11 interleaved rounds: one group at 2,000 features
  2.93x/3.00x (3.56x/3.51x with `gram_block_rows=256`), four groups at 800
  1.66x/1.58x, seven 1.09x/1.00x, and 14, 28 (`ewridge` and `ew_cov`), 56
  and 64 groups 0.98x to 1.05x, where they run the one-thread path. Taking
  the whole pool, as `"auto"` did before, was 0.89x/0.91x at 28 groups.

- **The online diagnostics' nulls, after review round 7** (A-1, A-2, A-3,
  E-1). Beside a `kalman` with a `coef_half_life` list, the windowed
  `cusum`'s null share reads the intercept's memory, which is what absorbs
  a level (`[inf, 30, 30]`: spread 1.40 -> about 1.0); on a quantile fit
  under a horizon, `break_wald` scales by the residuals' long-run variance,
  not the indicators' (10.8% of quiet streams past 7.815 -> near the
  least-squares fits' 5.9%; schema 61, a second long-run accumulator);
  beside a `window_size`, `cusum` divides by the window's own share, a
  closed form exact at both ends (0.703 with no decay at the default
  memory, where it read 1/2: spread 1.08-1.20 -> 1.00-1.02 on windows of
  100 and 400 rows, with no decay and at half-lives 50 and 200; `cusum_sq`
  unmoved). The diagnostics page states the two readiness clocks: the
  notices and `settled_frac` read the model's own half-life, a diagnostic
  waits for the longest memory the model keeps.
- **`po.gbdt.xgboost_matrix` (unstable): with `weight=`, the cuts follow
  the weights, as XGBoost's own sketch does** (review 7, C-4). The sample
  is drawn in proportion to the weights (priority sampling, Duffield, Lund
  and Thorup 2007) and the cuts are its weighted quantiles; a row of
  weight 0 places no cut. On 50,000 normal rows with weight 50 above 1.0
  at `max_bin=16`, 14 of 15 cuts fall above 1.0, as 14 of XGBoost's own do
  (2 before), and the heaviest bin holds 6.3% of the weight (35% before).
  Unweighted cuts, and cuts under equal weights, are unchanged to the bit.
  `lightgbm_dataset`'s bins still ignore weights, as LightGBM's own do.
- **`bocpd`'s capped runs fold into the oldest, scaled back to the cap**
  (task 243): the runs that reach `max_run - 1` rows fold into the oldest
  of them, whose weight and scatter shrink to `max_run - 1` rows' worth
  while its mean stays, instead of into the youngest. Under heavy pruning
  the dominant run keeps its memory: at `max_run=20`, `prune_below=1e-2`, a
  quiet stream's summed `p_change` falls from 34.8 to 7.1, and REGIMES §5's
  false alarms from 1.00 to 0.53 per 1,000 quiet rows. Nothing moves at the
  defaults below 10,000 rows. Among the runs at the cap, the one carrying
  the most mass is kept (the oldest among equals): after a break the
  post-break run keeps its statistics there, where folding into the oldest
  put its mass on the row-0 run's and raised a second alarm about
  `max_run` rows after the break when nothing was pruned (`prune_below=0`,
  `max_run=200`: 17 of 20 streams, none now). The capped run is an
  exponentially weighted run scaled by `(max_run - 1)/max_run` each row,
  half-life about `0.69 (max_run - 1)` rows.
- **Diagnostics wait for the longest finite memory a model keeps** (task
  234): `holt`'s trend, `kalman`'s longest, `ewridge`'s
  `long_half_life`, `lasso`'s `select_half_life`. Settled on its level
  alone, `holt`'s CUSUM spread 2.7 and passed 3 on 28% of the rows after
  its diagnostics started; now 0.74 and on none.
- **The diagnostics, after review round 6** (tasks 232 and 233): each
  folds a row only once its instance is settled on the fit's memory; its
  default memory follows the fit's (a window's Kish half-life, `kalman`'s
  `coef_half_life`); a new `horizon_rows` puts the calibration,
  Breusch-Pagan and RESET under a Newey-West variance and the CUSUMs and
  `break_wald` under the long-run variance; `cusum_sq` reads the measured
  fourth moment and the windowed CUSUMs their derived null, so a threshold
  means what the docs say; `break_wald` uses the exact variance of the two
  fits' difference; quantile fits report `calibration_coverage` and a
  CUSUM over indicators. `check()`: `frozen` is a zero-change atom test,
  `collinear` reads the centred index for the centring models, `leakage`
  is a warning, `rls`'s level limit follows the prior it still holds;
  `audit` refuses `group_close`, and its clock reports uncapped steps in
  Durations; `gram(dtype="float32")` refuses an entry out of range.
- **A `kalman` state with a damaged noise basis is refused with a message
  that says what the basis must hold** (task 218): at most 3 rows, as many
  weights as squared innovations, each finite and above 0; a bad clock
  since an observation has a message of its own.
- **Under a half-life `ftrl`'s penalties no longer carry the per-target
  scale `W/W*`** (task 215; task 115(d)'s scale). A zero-weight row is now
  clock alone for `ftrl` as for every model (hard rule 9 holds for every
  model, with no exemption left), predict-only rows still read the fit as
  the last row that taught it left it, and the row that ends a gap meets
  the aged sums against the full penalties, as FTRL's objective (a fixed
  regularizer against losses aged on the clock) implies: a constant 5 at a
  half-life of 100 is 0.75 of itself after a gap of one half-life.
  `GOLDEN_FTRL` moves by up to 0.18% where a target is null.
- **A reverting `kalman` slot's process noise over a gap is bounded**,
  `q·((1 - 2^(-D/r))/θ)²` with `θ = ln2/r` (task 214): it grows as `q·D²`
  for a short gap and saturates for a long one, so the slot's uncertainty
  no longer grows without limit across a run of null targets. A random-walk
  slot is unchanged to the bit.
- **A standardized `sgd`, `pa` or `kalman` fit no longer moves because its
  scaler did** (task 206; review round 5, G1). Under a finite half-life the
  EW moments wander, and a fit held in standardized coordinates and read
  through them moved its predictions with them: at R² 0.99998 and a
  half-life of 50, `sgd` paid 237 noise variances of excess error where an
  unstandardized fit paid 0.010; at a half-life of 10 it reported a slope
  of 3.03 for a truth of 2. Each now runs as before for its first 22 rows
  (Kish's count of the rows its scaler has learned; the bits are 0.13's),
  then `sgd` and `pa` hold their coefficients in the caller's units, each
  step still formed in standardized coordinates, and `kalman` re-maps its
  coefficients and covariance exactly through every move of the scaler. A
  re-map a row of data cannot make -- a scale moving by more than 1,024
  times in one row, or a mean by more than 1,024 of its scale -- is refused
  whole, as a non-finite update is. G1's worst cell goes from 1.8e5 times
  the unstandardized error to 1.05; short histories are unchanged; a ×10
  change of a feature's scale goes from 7.5e4 noise variances to 0.12.
  Holding the fit in the caller's units from the first row was built
  first and wrecked short histories (R² at rows 25-50 of 200-row groups
  from 0.43 to -207), which is why the warm-up exists. On
  `docs/VALIDATION.md`'s real BTCUSDT data `kalman` reads lower (R²
  -0.109 to -0.123 and -0.005 to -0.059): reading the fit through the
  moving moments had shrunk its coefficients in volatility bursts, which
  on those near-noise targets happened to help. Schema 47.
- The windowed models' `closed` is a two-word type: `left` and `none` are
  refused with their reason as the spec is read, where `validate` refused
  them a step later (review 5, E2). `resolved_defaults` renders the clock
  policy as `restart_after_step_back`, the name a spec takes, where it
  rendered the two names task 144 merged (C5).
- **The noise gate's "cannot be met" notice is off on `kalman`** (task 116;
  WARMUP-AND-CONVERGENCE §7.11). Its gate reads each row's own
  `sqrt(1 + z'P⁻z / R)`, and `P` settles on `coef_half_life`'s clock, not
  the spec's decay, so neither the notice's trigger nor its projection to
  steady state, which is Kish's, applies to it. At `coef_half_life=50` and
  ten features the rows spread from 1.02 to 1.11 around an average of 1.07;
  at a limit of 1.06, below that average, 40% of rows still pass. One
  withheld row says nothing of the rows after it, and a notice cannot be
  retracted. The other models' notice is unchanged.

- **`kalman(share_p=True)` reads the shared noise once a row** (task 186;
  review round 4, CC3), so no target's noise holds another target's
  residual from the same row. On the review's stream, 394 or 395 of 396
  rows move per target, by a median of 0.004 to 0.066 and at most 3.06.
  Mean squared error falls for both targets: 0.5723 to 0.5494 for one, and
  3.4501 to 3.2305 for the other. The targets still update the shared
  covariance in turn, so their order still matters, as in filterpy's
  sequential form, which now holds it as a second opinion.

- **A windowed `ew_class` reports the class means inside the window**
  (task 186; review round 4, CE1), in `coef` and `ModelBank.coef()`, as its
  docstring said, and null for a class with no row in it. They were the
  whole history's: on the review's stream, a class mean at row 599 moves
  from 2.460 to 4.828.

- **A break inside an `rcov` block restarts its subsampled grids** (task
  186; review round 4, CE8). They feed `omega2`, `iv_sparse`, `iq` and the
  automatic bandwidth, and carried returns across the break. On the
  review's blocks, `iv_sparse` moves from [3.403, 5.561] to [3.085, 5.295]
  and `iq` from [12.10, 27.32] to [9.62, 25.21]; `omega2` at stride 1 does
  not move.

- **`settled_frac` after a drift reset under an embargo counts the held
  rows' clock** (task 187; review round 4, PB1). `drift_action="reset"`
  zeroed it while rows were still held. The first row after a reset read
  0.034 where the definition gives 0.875, and `min_settled_frac=0.95`
  opened 87 rows after the reset instead of 28.

- **`po.corr.shrink(target="identity")` takes Ledoit and Wolf's (2004)
  intensity** (task 188; review round 4, YB4), as
  `sklearn.covariance.ledoit_wolf` does. A constant-correlation term made it
  shrink 16-36% too little: an intensity of 0.0754 is now 0.1051, and a
  shrunk matrix moves by up to 0.063.

- **`po.corr.nearest` stops on Higham's infinity-norm test** (task 188;
  review round 4, YB7): 19 iterations on his 4×4, as published, where it
  took 20. The result moves by 2.4e-9, inside `tol`.

- **`po.eval.sums(weight=)` drops a row whose weight the bank would not
  learn from** (task 188; review round 4, YB21): null, NaN, infinite, past
  the input bound or negative. A null weight was counted in `n`.

- **`po.stream.embargo` warns when its input is a Python scan** (task 188;
  review round 4, YB3). It reads its input twice, once for each copy. A
  source that can be read once, such as `pl.scan_arrow_c_stream` over a
  DuckDB relation, gave the second copy nothing, and half the stream went
  missing in silence. `ConsumedSourceWarning` now says so as the plan is
  built. This package's own plan forms, `with_windows` and
  `lf.online.fit_predict`, are Python scans too and are warned about,
  though over a file they read twice correctly.

- **Every refusal names its spec, key and value** (task 193; review round
  4, PC11, YA4, YA6, PA6, CD16). A refusal of a value gives the value, and
  every one starts `spec "m":`. A type error names the model's key, as
  `[0].model.eps`, where it said `[0].model`. A count past its Rust width
  is refused by name, where `seed=2**64` was blamed on `model`. Loading a
  file of other specs names the spec and the first key that differs. The
  bin budget is given in MiB, `hmm`'s covariance refusal names `hmm`, not
  `ew_class`, and no message cites a document a wheel lacks.

- **The `numpy` extra needs numpy 1.26 or later** (task 191; review round
  4, CI10), the first release with wheels for Python 3.12.

- **`rcov`'s pre-averaged estimate is rescaled as its paper does** (task
  171; review 2026-10-05, CE1). Under `kind="preavg"` and `psd=False` the
  bias-corrected estimate is now divided by `1 − ψ₁/(2ψ₂kₙ²)`, from
  footnote 1 of Christensen, Kinnebrock and Podolskij (2010): `Σxxᵀ` holds
  the integrated covariance beside the noise, so subtracting the bias term
  took a share of the covariance with it. The estimate averaged 0.50 of
  the block's integrated covariance at a window `kₙ` of 3, 0.84 at 6, 0.94
  at 10 and 0.985 at 20; it now averages the covariance itself. Every such
  `rcov` entry moves up by `(kₙ² + 2)/(kₙ² − 4)` at an even window: 19/16
  at 6, 17/16 at 10, 67/66 at 20. `rcorr`, `rcov_n`, `omega2`, `iv_sparse`,
  `iq` and `psd_repaired` do not move, and `psd=True`, `"kernel"` and
  `"plain"` are bit-identical. The paper's authors apply the rescaling in
  their own simulations and data work and leave it out of the text "to
  simplify notation".

- **A reset keeps a window looking ahead whole when its far edge is the
  last row before the reset** (task 173; review 2026-10-05, PC2), as a gap
  or a session change has since task 160. A reset is a step back past
  `restart_after_step_back`, or a session change under
  `session_gap="reset"`. `with_windows` now gives that row its value where
  it gave null, under every `partial`; every other window a reset meets is
  still discarded, null and never dropped. A bank's predictions do not
  move: a reset clears the rows waiting for their labels before any window
  resolves, so the row is not learned, as before.

- **`lasso` counts each target's selection errors from its own `min_weight`**
  (task 174; review 2026-10-05, CA3). `penalty_selected_<t>` adds a row's
  error once the target's own weight has reached its own `min_weight`, so
  one target's choice no longer depends on another target's threshold:
  `min_weight=[0, 60]` and `[60, 60]` chose differently for the second
  target on 84 of the 240 rows from row 60, and now agree. A target that is
  null on some rows counts from where its own weight, not the shared one,
  reaches the threshold, under a scalar `min_weight` too (11 to 26 rows of
  240 moved in the measured cases). Only `penalty_selected` moves; a
  target present on every row under a scalar or an equal list is unchanged.

- **A model window's edge is exact** (task 175; review 2026-10-05, CB1), in
  `ewridge`, `lasso`, `ew_cov`, `ew_class` and `marginal`. The edge and the
  `window_every` spacing are decided on each row's decayed clock held
  exactly -- integer nanoseconds on a temporal clock, the raw value beside
  the time the caps removed on a number clock, the row count without a
  clock column -- where they were decided on a clock the model summed from
  rounded steps. A thousand steps of 1 ms summed to 1.0000000000000004 s,
  so a row exactly `window_size` old was dropped on some rows and kept on
  others: rows 1001 to 1007 of a 1 ms stream under `window_size="1s"` now
  hold 1001 rows where they held 1000. On a number clock the edge is one
  subtraction of the raw values, as the window operators and Polars'
  `rolling_*_by` decide it: on a clock of tenths under `window_size=0.3`, a
  row 0.30000000000000004 back is outside, and 186 of 400 rows hold 3 rows
  where they held 4. `window_every`'s snapshots fall on the exact spacing,
  and `sigma` and `zscore` under a window move with the model's window.
  Decay is unchanged bit for bit; only rows at an edge or a spacing move.
  The window operators decide their edges with the same comparison.

- **`kalman`'s warm-up no longer depends on the target's units** (task
  172; review 2026-10-05, CC4). Before a target has a residual variance,
  its observation noise, and the `σ²` its process noise is derived from,
  are the row's own innovation squared, computed before the update, where
  they were the literal 1.0 in the target's units. `p0` is now a ratio: the
  prior variance is `p0` times that first noise estimate, set on the
  target's first row with a noise, so `p0 = 1` is a prior as uncertain as
  one observation. Before that row a target's `P` is unsized and takes no
  process noise; a row whose innovation is exactly 0, a null target or a
  row of weight 0 sizes nothing and corrects nothing. Scaling every target
  by `c` now scales every prediction by `c`, bit for bit at powers of two,
  at any `p0`: targets at 1e-6 and at 1e6 differed by 0.8 to 1.2 target
  standard deviations in the warm-up and now agree to 1.4e-15. With
  `obs_var` given the prior is `p0·obs_var·I`, so with no process noise the
  filter is the ridge regression with penalty `1/p0`; to keep an absolute
  prior `v`, give `p0 = v/obs_var`. Under `share_p`, before any target has
  a residual variance, the shared noise is the mean of the squared
  innovations of the targets the row observes. Warm-up predictions move,
  and so do the comparisons that read them, such as `seqtest`.

- **`huber` and `quantile` warm up without the target's units** (task 177).
  Before a target has a residual scale (its residual variance above 0),
  `huber` down-weights no row, and `quantile` draws no band but takes
  least-squares rows, as in its warm-up. Both read the scale `s` as a
  literal 1 in the target's units there: `huber`'s cut `huber_delta·s`
  down-weighted every early row of a target in millions as an outlier and
  none of one in millionths (predictions up to 35 times apart), and
  `quantile`'s band put a target in millionths up to 2e5 of its own units
  off. Scaling every target by `c` now scales every prediction by `c`, bit
  for bit at powers of two. Outputs move only from a row judged without a
  scale whose residual exceeded the old cut; no pinned value moved.

- **`session_shrink` is the long run's share of the data, as documented**
  (task 145). At a session boundary `ewridge` mixed its fit with the slow
  twin by accumulated weight, and the twin's weight is many times the fast
  sums'. So every value above 0 reverted almost fully: `0.25` took a slope
  96% of the way back and multiplied `weight_sum` by 20, which also delayed
  the next solve (32 rows against 3). The moments now mix `1 - f` of
  today's data and `f` of the long run's, at today's weight, Kish size and
  prior scale. Numbers move for any `session_shrink` above 0: below 1 the
  fit, and at 1 `weight_sum`, the warm-up gates, the solve schedule and a
  `ridge_scale` fit.

- **The stream's diagnostics run on the clock** (task 146), so their
  numbers do not change with the rows' density, and their fields move:
  - `resid_quantiles` and `ew_cov`'s `mahal_quantiles` are the
    exponentially weighted quantiles at the model's half-life, each value at
    its row's weight, from one decaying DDSketch per slot within 0.78%
    (`tanh(1/128)`) of the exact one. The P² estimator never forgot: at a
    half-life of 10 rows, 3,000 rows after the noise fell tenfold, its 0.9
    quantile read 1.55 where the recent one is 0.166. A quantile now
    reports from the first residual, where P² needed five.
  - `emit_drift` integrates the excess over the clock against a mean that
    decays at the model's half-life, so `drift_threshold` is in `sigma`
    times clock units: the same 30-unit burst was flagged at four rows a
    unit and not at one. With rows one unit apart only the mean's decay is
    new.
  - `emit_autocorr` pairs no residual across a gap capped by `gap_cap` or
    a session change, and a residual with no partner adds nothing to the
    cross moment.
  - A row with no residual, or of weight 0, now ages all three.
  - The docs say what still counts rows: `sgd`'s coefficients under a
    constant rate, `deco`'s linear dynamics, `hmm`'s transitions and the
    conformal step.

- **A row weight scales evidence, not counts** (task 147): where a weight
  entered a count it now enters against the stream's mean weight, so a
  constant multiple of every weight changes nothing, and a stream of one
  constant weight is unchanged.
  - The conformal step reads `w / w̄` over the scored rows: at weight 100
    the same rows swung the band (width sd 3.10 against 0.21).
  - `bocpd` teaches at `w / w̄`, in its run's statistics and in the
    likelihood it passes, and reports a row as one of the mean weight; it
    entered the statistics at its raw weight and the recursion not at all.
  - `quantile`'s warm-up and band floor count rows: rows at weight 100 left
    the warm-up on their first row and the fit reached 1e51.
  - `micro`'s `beta_mu`, `ξ` and the row a summary admits take the mean
    weight; the docs' `ξ` is corrected to what the code computes.
  - `rls`, `kalman`, `sgd`, `ftrl`, `pa` and `hmm` keep a weight on the sum
    scale, as their docs say, and `tests/test_weight_scale.py` names each.

- **`kalman`'s `coef_half_life` is a clock half-life at any row spacing**
  (task 150). The process noise a row adds is `sigma^2 (ln 2 * d / h)^2`
  for a row `d` clock units after the last: `q_i * d^2`. It was `q_i * d`,
  a random walk whose gain grew with the root of the spacing, so a
  coefficient adapted in `h * sqrt(d)` clock units rather than `h`. With
  `coef_half_life=50` on one stream it took 74, 38 and 13 clock units at
  rows 1, 0.25 and 0.04 apart, where `ewridge` took 44 to 59; on the new
  test's stream the Kalman now takes 165 to 176 at every spacing. The
  numbers are unchanged at unit spacing. At every other spacing they move,
  and so do those of a `seqtest` that compares a Kalman among them. An
  explicit `q` is added as `q_i * d^2` too: the noise a row one clock unit
  after the last adds.

- **The docs say what the code does** (tasks 148 and 151). `ridge_scale`
  penalizes the intercept, as RLS does, and reads `coef_prior`'s intercept
  slot; `po.gram.solve` does not reproduce a `ridge_scale` or `coef_prior`
  fit. `weight_sum` is the weight behind the state and settles at
  `1 / (1 - λ^d)` for rows `d` clock units apart, not `1 / (1 - λ)`; the
  Kish size likewise. `emit_selected` and `emit_averaged` rank each slot at
  its own half-life. `embargo` without a clock counts every row of the
  group, a skipped one included. The README's account of the doubled
  stream is the current one: every residual diagnostic parts from it.
  `hmm`'s `transition` is the prior's mean, not seeded counts. `ftrl`'s
  `l1`, `l2` and `beta` are a prior of fixed mass against evidence that
  grows with weight and density, and `lasso` is the penalty on the mean
  scale. `micro`'s thresholds stay in points: a summary meant to hold a
  share `s` of a stream of `v` rows per clock unit needs
  `beta_mu ≈ 1.44·s·v·h`. No numbers move.

- **`po.stream.embargo` keeps an integer clock's dtype** (task 160). A whole
  delay, `5.0` as well as `5`, is added in the clock's dtype, where merging
  the two copies died in a `SchemaError`. A fractional delay on an integer
  clock is refused, and so is a frame that already holds the
  `role + "_weight"` column.

- **`po.eval` reads as missing what the bank reads as missing** (task 160).
  `metrics`, `rolling_metrics` and `sums` drop rows whose target or
  prediction is NaN, infinite or beyond 1e100, where `r2`, `ic` and `mse`
  came out NaN. `metrics` reports `r2`, `ic` and `hit_rate` as null where they
  are undefined, as `from_sums` does, not as an infinity or a NaN.
  `rolling_metrics` refuses a window that is not finite.

- **Durations compare by their length** (task 160). `"5s"` is `"5000ms"`:
  a `with_windows` state resumes under another spelling of the same
  length, and a bank loads under a half-life grid spelled another way,
  labelling its outputs the caller's way and keeping `ew_cov`'s PCA sign
  continuity.

- **Under an embargo, drift is flagged on the row that released the label
  that tripped it** (task 160). The flag was never written under an
  embargo, and `drift_action="reset"` restarted the model without one. The
  restart now takes effect before the releasing row is scored.

- **A window counts every row with a weight for its held-value rule**
  (task 160). In `marginal`, `ew_cov`, `ewridge`, `lasso` and `ew_class`, a
  row lighter than `1e-12` of the history did not count, so a window made
  of such rows read each value as held at the last heavy row's. It now
  reads their moments, and a light row with another value ends a held run.

- **`ewridge` reports no fit where its first solve fails** (task 160): a
  NaN `coef` and a null prediction, where it reported zeros. A combination
  skipped for having no weight at `ridge=0` reports no readiness shares,
  where it reported the previous solve's.

- **The command line checks its paths before it reads any input** (task
  160). A `save_state`, output or `closed_groups` path that is a directory
  is refused before the run. `--dry-run` opens the input, and names one
  that is not there, where it said "config OK". `--no-output --predict` is
  refused, naming `--predict`.

- **A `quantile` row outside the band moves the fit at most to its own
  target** (task 160). Its nudge was bounded by the row's leverage under the
  band Gram's diagonal alone, and on correlated features the next solve
  moved the fit at that row by 6 to 127 times its residual. The bound is
  now the full leverage against the band's own system. Predictions move
  where the bound binds, and the speed it costs is under *Performance*.

- **A zoned `Datetime` group or session column works** (task 160), in the
  bank, `with_windows`, `refresh_time` and `skip_learned`, where it was
  refused with polars' inner message. Its key is its instant, written as
  the UTC wall time, so the same instants shown in two zones are one group,
  and two instants a zone shows at one wall time are two. `with_windows`
  and `refresh_time` return the column's own values.

- **`hit_rate` leaves out a prediction of exactly zero** (task 195; review
  round 4, S6), in the bank's `emit_metrics` and in `po.eval`, as it leaves
  out a target of zero. The bank's sign test called a prediction of 0 "up",
  a hit on every rising row, where `po.eval` scored it a miss.
- **A Poisson `sgd` fit's `hit_rate` is null** (task 195; review round 4,
  S5): a rate and a count have no sign to hit, and it read 1.0 whatever the
  fit.
- **`sgd(loss="logistic")` clamps a label into [0, 1]**, as `ftrl` does
  (task 195; review round 4, S4); `strict_binary=True` refuses the chunk
  instead.
- **A late target is solved on the row its own weight reaches its
  `min_weight`** (task 195; review round 4, S9b), in `ewridge`, `lasso`,
  `huber` and `quantile`, where it waited for the next scheduled solve: on
  the review's stream it predicts from row 24, where 56 rows were null.

### Performance

- **1.0 against 0.13.0, measured before the release**:
  `scripts/benchmark.py` at 200,000 rows, seven rounds of each build in
  turn, run twice on an Apple M4 Pro, at load 4.0 to 9.0 and then 3.0 to
  4.7. The two runs agree within 2% on every configuration, with 1-13%
  scatter within a build. Most configurations run at 0.94 to 1.20 of
  0.13.0's rows a second. Thirteen are as fast or faster: `bocpd` with a
  full covariance at 1.20, `ftrl` at 1.10, `ew_cov` with
  lags or `mahal` at 1.08, `kmeans` at twenty features at 1.07, `hmm` at
  twenty features at 1.05, and `ewridge` at fifty features, `ew_class`
  with a full or shared covariance, `corrchange`, `deco` in blocks and
  `hmm` at four features at 0.99 to 1.04. These run slower, most of them
  light configurations where a row costs a few hundred nanoseconds and
  the bank's per-row work weighs most:

  | configuration | of 0.13.0 |
  |---|---:|
  | `bocpd`, four features, `diag` | 0.74-0.76 |
  | `micro`, four features | 0.80 |
  | `ewridge`, five features | 0.81 |
  | `seqtest` | 0.83-0.84 |
  | `sgd`, without standardizing | 0.85 |
  | `kalman`, twenty features, with or without `revert_half_life` | 0.87-0.89 |
  | `pa`, without standardizing | 0.88-0.89 |
  | `ewridge`, ten targets or five half-lives | 0.90-0.91 |
  | `deco` (within its 10-13% scatter) | 0.91-0.92 |

  The first measurement, before the fixes below, read 0.72 to 0.98 for
  most configurations, `sgd` and `pa` 0.63 and 0.64, and `bocpd` 0.25.
  Each step down was bisected to the commit that made it, and each is the
  cost of a correction listed in this release's entries:
  - Every row's place on the clock held exactly (task 175, beside tasks
    153, 176 and 200): `seqtest` went from 0.97 to 0.84 of 0.13.0 at that
    commit, `sgd` from 0.98 to 0.87, and `ewridge` at five features from
    0.95 to 0.89. Every stream stamps every row, with a window or without
    one, and the stamps are saved with its state, so skipping them where
    nothing reads them would change the state file.
  - `sgd` checks that every gradient of a row is finite before any
    coefficient moves (task 186): `sgd` went from 0.83 to 0.76.
  - `kmeans`' and `micro`'s centres are compensated pairs (task 215): 0.89
    to 0.81 and 0.81 to 0.76.
  - `bocpd` sets its prior from its first rows, with
    `degrees_of_freedom_prior` 3 under `diag` (task 195). Before the fixes
    below, 921,000 rows a second became 234,000 at four features, at
    `max_run` 20 or 200; given 0.13.0's prior (`mean_prior` of zeros,
    `covariance_prior=[1.0]`, `degrees_of_freedom_prior=6`), 1.0 ran at
    879,000. The cost follows the prior, not the code.
  - The rest comes a few percent at a time from the corrections between
    0.13.0 and 1.0, the value checks of task 183 among them.
- **Eleven fixes took back most of that, every output and state
  byte-identical** (task 250), each found by sampling a symbol build and
  each held to `scripts/release_probe.py`'s 297 columns and 31 states:
  - The clock: the check of a row's step shares one refusal path, and a
    float clock's forward step takes a short cut. `seqtest` runs about
    1.18x faster.
  - `bocpd` allocates nothing per run, and caches its gamma terms keyed on
    the degrees of freedom and the density's dimension: 2.8 to 2.9x
    faster: 0.75 of 0.13.0 under the default prior, and 1.8 times
    0.13.0's speed when given 0.13.0's prior.
  - `kmeans` and `micro`: inlining, a clean flag per batch, `micro` reuses
    the squared distances its search found, and a step factor is cached on
    the step's bits. `kmeans` at four features runs 16% faster.
  - `sgd`, `pa`, `ew_cov` and `kalman`: the gradient check folded into the
    step, `pa` reads its features in place, the rank-one loop moved out of
    line, and the noise median kept on the stack. Each runs about 15%
    faster a row.
  - The bank: the run budget counts the plans, the embargo's stamp sits
    beside the plans (128 bytes a plan, from 160), and the summary's
    Welford step runs across columns at eight features or more.
  Two release builds of the same source differ by up to 19% in wall time
  from inlining alone, so a whole-build ratio within about 15% can be the
  layout rather than the change. The instruction-count budgets in
  `budgets.toml` measure the change itself.
- **A sharded `marginal` (`shards=`) steps each target through a held
  batch in turn, and cuts its feature ranges on even features** (task
  127): on one thread up to 24% faster at thirty targets, and 9-16% where
  the equal shares fell on odd features; the numbers are unchanged to the
  bit. E74's pair-major run was measured and not built (PERFORMANCE §39).
- **A standardizing `kalman` holds its state at an anchor and re-maps it
  only when the moments drift past a factor of 2 in scale or one scale in
  mean** (task 211): the same filter to rounding, 277 to 221 ns a row at
  ten features.
- **`kalman` with `standardize` costs about +85% per row** (task 206: the
  exact re-map through each move of the scaler; 142 to 270 ns at k = 10).
  A re-map only past a 10% move was measured at 141 against the exact
  195 ns in a replica, within 0.046 of a noise std of it, and not shipped.
  `sgd` and `pa` are 2-3% faster after the warm-up.
- **The core checks every value a model is handed** (task 183; *Fixed*
  says what it buys). The inlined check costs `sgd` and `pa` 6-16% of a
  core `step`, 1.4 to 4.5 ns a row, and `kalman` 3-6%. Through the bank,
  which checks first, `sgd` and `pa` run 3.4% and 4.7% slower at two
  features, and other models 0.8-2.3%, inside the measurement's spread.
  The cost was accepted.
- **`micro`'s linkage holds at most 128 MiB** (task 193 and its merge;
  review round 4, CF2). Up to 4,096 potential summaries it keeps their
  squared distances in a matrix, as before. Past that it takes each pair's
  distance when it needs it, in memory linear in their count, where the
  matrix was `max_clusters²` doubles: 8 TB at a cap of 10^6. That path,
  measured at 200 summaries, is 14-18% slower a checkpoint. Labels, counts
  and the threshold are bit-identical on either path.
- **`RefreshTime.feed`, `Windows.feed` and `Windows.finish` release the
  GIL** (task 187; review round 4, SF12), as the bank's calls do, so other
  Python threads run while they work.
- The nanosecond clock's conversion to seconds takes a 64-bit road when the
  difference fits one, as it does for any two stamps less than 292 years
  apart (task 143). It runs the same two Euclidean operations, so every
  clock in the library gets the same bits. The 128-bit division it skips
  took a tenth of each row of the window core.
- **`quantile` on its default solve schedule runs at about half its former
  speed** (task 160): 2.6M rows a second against 5.0M at 10 features, the
  cost of bounding each nudge by the full leverage (above). Solving every
  row it is 8% slower. A way back that keeps the results to the bit, by
  skipping the leverage where the bound provably cannot bind, is a
  follow-up.
- **`quantile` takes back about a sixth of that, every output bit
  unchanged** (task 170). A nudge reads its leverage from a kept column
  without allocating, the band system reads the Gram in place, and each
  Cholesky factorization allocates one matrix where it allocated two.
  Through the bank at ten features: 2.83M rows a second against 2.44M on
  the default schedule, and 1.17M against 1.01M solving every row, measured
  side by side. The core's `SpdFactor` can now be moved in place to the
  factor of `c·A + v vᵀ` or of `E·A·E` in O(k²), held to faer's fresh
  factorization. At `ridge=0` a `quantile` fit uses it: a row inside the
  band moves the kept band factor instead of refactorizing it at the next
  nudge, about 4% more through the bank (2.97M rows a second against
  2.85M), and the factor is saved with the state, so a resumed fit goes on
  to the bit (about 670 bytes more per target at ten features). A moved
  factor holds its matrix to rounding, not to the bit, so at `ridge=0`
  predictions move at that level where a nudge's bound binds: 1,357 of
  3,000 on a stream with features correlated at 0.999, by at most
  3.4e-13 relative. Under a ridge the factor is rebuilt as before, since
  forgetting shifts a ridge off a rank-one step, and `huber` keeps no band
  system.
- **`huber` and `quantile` pay for `support_coef` by default** (task 116,
  B): at ten features a `huber` row goes from 205 to 215 ns, about 5%, and a
  `quantile` row from 340 to 354, about 4%, the last solve's factor held
  until the shares are read, as `ewridge` holds its systems; an eager copy
  cost about 10%. The rest of task 116 costs nothing unless set: the
  `kalman` gate or row field 115-120 ns a row; `rls`'s second weight sum
  within the noise, its gate 1 ns and its row field 70 ns; `lasso`'s gate
  15-20 ns; `se_coef` at the default `coef` cadence 10 ns on `ewridge` and
  within the noise on `rls` and `kalman`, and with `coef` on every row
  `ewridge` 445 to 950 ns, `rls` 440 to 1,315 and `kalman` 330 to 465.

### Fixed

- **The API review's fixes** (task 239): `coef_stats` and `solve_subsets`
  read least squares through the origin when a fit has no intercept (the
  old centred reading put a standard error at 3.7 times statsmodels') and
  give an intercept its standard error; `bocpd`'s `max_run` caps a run's
  length (with pruning the oldest run grew past it); `withheld_reason`
  gains `below_warm_rows` for the rows `kmeans`, `hmm` and `bocpd` hold to
  seed themselves, and `ew_cov`'s floor reads `below_min_weight`;
  `se_coef_hac`'s default lags follow the shared rule, `2·ceil(embargo)`;
  `po.sim`'s smooth design blends the ramp its `mix` reports;
  `output_index` gains `lag`, `state` and `class`; `pa` refuses `c` under
  `mode="pa"` and `marginal` empty `lags`, by name.
- **`po.gram.lars_path`: columns that tie are settled at one knot** (task
  236). A column whose correlation tied the active set's never entered, so
  an identity Gram with `d = [1, 1]` ended at `[1, 0]` rather than least
  squares `[1, 1]`. Steps within 64 ulps of `λ_max` of the smallest are now
  one knot, entering or leaving as the lasso admits; `max_steps` counts
  knots, and `max_active` can be passed at a tie. A non-finite `d_j` never
  enters (an infinite one hung the walk). Paths without ties are unchanged
  to the bit.
- **`audit`'s MAD past `distinct_cap` reaches the median absolute
  deviation however far the column's range** (task 234): its bisection
  stopped after 200 halvings, so one value at 1e70 beside a spread of 1
  read a MAD of 6.2e9 (true 0.7), and the robust z meant for that outlier
  read nothing. `po.gram.lasso_path` gives +0.0 where numpy and `lasso` do,
  not -0.0.
- **A wide fit is the same to the bit whatever the thread count** (task
  231): from 512 columns, `ewridge`'s one-column solves and the
  eigendecomposition behind `ew_cov`'s `pca` and `rcov`'s repair followed
  the pool's size in their last bits. One-column solves moved once, by at
  most 1.5e-11 relative at 4,000 columns.
- **Review round 6** (PLAN §20): the windowed `ljung_box` is Box-Pierce at
  Kish's size (Ljung-Box's factor passed 15.8% of clean streams at
  half-life 10); the tails keep central moments (a far first residual read
  a kurtosis of -129,065); under `embargo` a row is folded with the error
  inflation it was scored with; `po.gram.vif` reports `inf` only for a
  constant column, and an exact duplicate no longer reads 0.25;
  `solve_subsets` reports NaN, not 0, standard errors where the system is
  not positive definite; `po.corr.epps_invert` reads packed and float32
  Grams; `lars_paths` takes Grams whose targets differ; a column LARS sets
  aside makes no knot; `audit`'s Dickey-Fuller is ±inf for an exact trend;
  a bank saved under one `gram_threads` resumes under another;
  `online.unnest` expands the robust standard errors; `check()` reports
  steps back for an audit-only bank and the statistic that fired for
  `heavy_tails`.
- **A windowed `lasso` or `ewridge` at a level of ±1,000 or more no longer
  reads the means' rounding as spread once a dominant row leaves the
  window** (task 217, D4). A `lasso` diverged to `inf` and an `ewridge`
  held slopes of -6.6e41 where the rows inside give 4.5e-49. The
  truncation's bound now includes the rounding the subtraction of two
  means at a level leaves, `64ε·(g·C + ratio·C_u + ratio·g·|d|·(|m| +
  |m_u|))`, and such a window reads what it reads at level 0, to the bit;
  ordinary windowed streams do not move.
- **A windowed `marginal` pair no longer reads a truncation's rounding as
  moments** (task 217). With a dominant row leaving the window, `var_y`
  read 6.1e82 where the rows inside give 4e-4, and `beta` and `corr` had
  the wrong sign, at level 0 as well. `cut` takes the same bound.
- **A windowed `ewridge` or `lasso` fit has no slope on a target with no
  spread in the window** (task 217): the slope came from the target's mean
  rounded at its level, 6.6e-4 at a level of 1e8.
- **A window holding none of a target's rows reads nothing for it, as for
  a target never seen** (task 217; `ewridge`, `lasso`, `marginal`,
  `ew_cov`, `ew_class`, and the residual spread behind `sigma`, `zscore`
  and the conformal band). A target absent for some 1,060 half-lives, or a
  window of zero-weight rows, read a weight of 5e-324 that per-row decay
  never takes to 0, predicted from it on its return, and read a `sigma` of
  0 or 1; two such returns parted under `pairwise`. The window now counts
  each target's rows of positive weight, and all rows (schema 52).
- **A target absent for some 1,060 half-lives while the others go on no
  longer keeps its own history at a subnormal weight** (task 217;
  `ewridge` and `lasso`, `target_gaps="own_rows"`): the solve on its return
  read the old fit back from it, and two returns parted by up to 7.6e-2.
  Such a history is forgotten, as a decay that underflows forgets it.
- **An `ewridge` fit whose every feature the standardizer dropped reads as
  the intercept alone** (task 218), with `emit_error_inflation` or
  `emit_se_coef` on: the documented `error_inflation`, `sqrt(1 +
  1/n_kish)`, and the intercept's standard error, where it read `inf` and
  null live and other values after a save and load until the next solve.
  A resumed stream now matches the uninterrupted one.
- **`kmeans` and `micro` centres are compensated pairs** (task 215): a
  value held at 1e12 is reached to the bit, where the centres stalled
  short of it and mis-assigned rows 40-60 half-lives later.
- **`bocpd`'s predictive mean mixes deviations from the most probable
  run's mean** (task 215): at a feature level of 1e12 it carried the
  posterior's rounding times the level (2.3e-13 of it); now within one
  rounding step of the level.
- **A `lasso` whose history the decay leaves in the subnormal range
  forgets it** before the row it meets (task 215), where it read its old
  fit back from it and parted by up to 4.66 from the stream whose decay
  underflowed.
- **`hmm` reads its transition matrix from counts aged by the row's
  clock**, so a zero-weight row is clock alone (hard rule 9); after a gap
  that takes the counts to nothing it reads the prior's mean (task 214).
- **`ewridge`, `lasso`, `huber` and `quantile` never solve on a zero-weight
  row, nor count one toward `max_rows_between_solves`** (task 214): a solve
  due on such a row falls on the next row with weight, so the solves fall
  where they would without it.
- **A standardizing `kalman` sizes its prior from the median of its first
  three squared innovations** (scaled to keep `p0` meaning `p0` times the
  noise variance) **and re-sizes a covariance that loses its positive
  diagonal** (task 214): a target at the input bound among the first rows
  no longer leaves the filter stuck.
- **`kalman` keeps hard rule 9: a zero-weight or null-target row inside a
  clock gap no longer moves later predictions** (task 211). The process
  noise `Q·d²` was charged per row, and a square is not additive over a
  split gap, so such a row shrank the gap's noise (0.197 at a
  `coef_half_life` of 20). Each covariance now keeps the clock since it
  last took a row that observed its target, and is charged for all of it
  then. `po.stream.embargo`'s doubled stream equals the native embargo
  where no gap is capped, and a target seen on one row in 25 forgets on
  its clock like a dense one (100 clock units, where it took 462).
- **A standardizing `kalman` sizes each coefficient's prior once its
  feature's scale is usable**, from the mean squared innovation over at
  least three rows, and follows the moments from its first row with no
  warm-up (task 211). The prior was sized on row 0 against empty moments
  from one squared innovation: short histories' R² goes from 0.72 to
  0.95, and a feature level of 1e8 no longer moves a prediction.
- **Under `share_p`, `kalman`'s `se_coef` and `pred_var` read each
  target's own noise** (task 211); they read the mean, 7.3 times too wide
  for a quiet target.
- **Under `share_p`, `kalman`'s shared noise is the mean residual variance
  over the targets that have one** (task 208, A1). A target with none yet
  counted as a noise of 0: a copy null for its first 300 rows moved its
  twin's predictions by up to 0.45. The order of the targets moves no bit,
  and a copy present on the same rows moves nothing.
- **The "has not been met" notices' wait is kept in the state file**
  (task 208; schema 46). A stream saved and loaded inside the wait gives
  its notice on the row an unbroken stream would; one saved and loaded
  each day with a long half-life never gave it.
- **A frame with a `UInt128` column is refused by name**, whether a spec
  reads it or not, on every surface a frame crosses to the extension on,
  with a cast to make (task 208). It panicked inside Polars' conversion.
- **A `min_weight` notice gives no projected ceiling it cannot stand
  behind** (task 208). A target no row has given a value with a positive
  weight is named as such; a projection that is not a positive weight --
  a target present on one row in 50, a heavy row where the notice comes --
  is said to be unprojectable, where they read "tops out near -0.0256 ...
  Lower min_weight below -0.0256" or a ninety-digit negative. A figure
  prints with four significant figures outside 0.001 to 1,000,000.
- **The `min_weight` and noise-gate `ReadinessWarning`s no longer tell a
  stream whose rows then come faster that its floor "cannot be met ... for
  good"** (task 208; review round 5, F3). The README's own kernel example
  met its floor on 381 of 400 rows after the notice. Each now fires only
  after its gate has withheld every row for a further half-life of the
  learned clock past 95% settled; a row that meets it restarts the wait.
  The notice says what the row rate so far implies, not what can never
  happen.
- **`summary()`'s `settled_frac` counts the clock covered by the rows held
  under `embargo`, as each row's field does** (task 208, C4), so it reads
  what the next row will: 0.97632 became 0.98325 at `half_life=10`,
  `embargo=5`. `weight_sum_settled` is unchanged.
- **An `Int128` clock is refused by name** by the bank, the command line,
  `with_windows`, `refresh_time` and `po.stream.embargo` (task 208, B3). It
  was read as a double and lost its steps of 1 past 2^53. `po.increment`
  takes an `Int128` input's step in integers, exact past 2^63.
- **Review round 5 (2026-10-08): the changes since round 4, read by seven
  reviewers** (PLAN §19). The fixes with a plain shape:
  - Under `embargo` the two "cannot be met" readiness notices read how far
    the rows the model has learned from have settled, as `weight_sum_settled`
    does. Paired with the row's held-inclusive `settled_frac`, the ceiling
    read negative before anything was learned, and a floor the stream then
    met was called unreachable (C1).
  - A state file whose `emit_metrics` accumulators are a value short is
    refused at load, naming them, where it loaded and the next scored row
    panicked (C2). A `decay_time` of the wrong length is refused rather
    than replaced with zeros, which restarted `settled_frac` and
    `weight_sum_settled` from the load (C7).
  - `--skip-learned` keeps a row whose clock is NaN for the bank to refuse
    by row, as `ModelBank.skip_learned` does, instead of dropping it in
    silence (C3).
  - `po.stream.embargo` on an integer clock within `delay` of its dtype's
    top raises `InvalidOperationError` when the plan runs, where Polars'
    wrapping add put the learn copy before the stream, a silent look-ahead
    (B2).
  - `po.eval.metrics`, `window_metrics` and `sums` null a Poisson `sgd`
    fit's `hit_rate` when `spec=` names the loss, as the bank does (E1).
  - `sgd`, `holt` and `ew_cov` refuse a NaN or negative `min_weight`, and
    `ewridge`, `lasso`, `huber` and `quantile` a NaN `solve_every`, through
    the Rust API and a state file, as the spec layer does (C6).
  - A `lam` decay factor at a step of one clock unit is `lam` by
    construction, no longer the platform's `pow(lam, 1)` (A4).
  - `ModelBank.to_json` raises `UnstableWarning` for a formula target's
    written form under `POLARS_ONLINE_WARN_UNSTABLE=1`, as `save` does (D7).
- **The once-only warning that a coefficient is more ridge than data waits
  until the stream is 95% settled** (task 116, G), the rule the other two
  readiness notices keep. It fired on the first row the gates let through,
  where the first rows' noisy feature variances under a mean-form ridge read
  a share below 0.5 that later settled above it: `ewridge` on two correlated
  features with `half_life=200`, `standardize=True` and `ridge=0.7` settles
  at `support_coef` 0.51-0.53, and 8 seeds of 12 warned at row 4. A stream
  without decay never settles, so it never warns; `support_coef` and
  `summary()`'s `min_support_coef` carry what it reads.
- **`kalman`'s `share_p` takes each row once, so neither the order nor the
  number of targets moves a prediction** (task 204). The shared `P` took
  each row once per target, as if the targets shared their coefficients.
  A target beside an exact copy of itself moved by up to 0.92 on a spread
  of 1.1, and swapping two targets moved predictions by up to 0.36. Every
  target observed on a row now takes its gain from `P` as the row finds
  it, and `P` takes the row once. The mean noise is summed in ascending
  order. A target beside a copy now predicts as it would alone, to the
  bit, and every order gives the same bits. On `docs/VALIDATION.md`'s two
  targets, `share_p`'s R² moves from −0.054 to −0.079 and from +0.003 to
  −0.006; a `P` per target gives −0.109 and −0.005. `share_p` is off by
  default, and the state's layout is unchanged.
- **Every model refuses a value that is not a usable number, as the bank
  always has** (task 183; Rust API only). A feature, target or weight that
  is NaN, infinite or past the input bound of 1e100 reached the core
  through the Rust API. Most models learned it into their state, and the
  rest reported it or counted it. A target that is not usable is now
  absent. A feature or weight that is not usable makes the row a row of
  weight 0 that keeps and counts nothing, with NaN predictions for a
  feature. One contract test holds all 20 models to it, and
  `online_core::usable` is public. Through the bank nothing changes.
- **A damaged state is refused by name at load** (task 185; review round 4,
  CF4, CA2, CA3, CA4, CB2, CB8, CE3, PD1, PB4, PA8, PA2, CF11). Every
  model's restore checks the configuration a state carries, as its `new`
  checks a fresh one, and every shape the next row reads: window snapshots,
  kept leverage systems, a factor's order, a quantile sketch, a lag ring,
  the `with_windows` core, held embargo rows and a bank file's per-spec
  entries. Each panicked, at load or at a later row, or ran on NaN. A file
  from a newer version is told to upgrade, not to refit, and the core's
  refusal names the schemas it loads.
- **`sgd` skips a row whose gradient is not finite** (task 186; review
  round 4, CC2), or under AdaGrad a row whose squared gradient is not, so
  `clip_gradient=inf` no longer kills the stream: every prediction after
  such a row was null.
- **Four crashes, fixed** (tasks 187 and 188; review round 4, PA1, SF2,
  YB13, PD3). A Boolean group column that a formula target also reads no
  longer panics. Neither does `predict` on a fresh bank or on unseen
  groups, nor `fit_predict` on an empty grouped frame, in a bank with a
  `seqtest` comparison. `po.corr.loss` of a singular forecast is NaN, as
  documented, where it raised `LinAlgError`. A hand-built `@po:` column is
  refused as a reserved name, where it raised `IndexError`.
- **`online --dry-run` refuses what the run refuses at its first step**
  (task 187; review round 4, SF2): a missing or mismatched `--resume`
  state, and an input or `keep_columns` without a column a spec reads. It
  said "config OK".
- **`describe()` reports a formula target's values** (task 187; review
  round 4, PA9): the statistics of the values the target was learned from,
  where every row read null.
- **Saving over a state file keeps its permissions on Unix** (task 187;
  review round 4, PA4): a `chmod 600` file stays 600.
- **The JSON export refuses a broken bank in Rust, as in Python** (task
  187; review round 4, PA12), and the Python wrapper no longer encodes the
  whole state twice to check.
- **A spec with `half_life=inf` is order-free, as one with `lam=1.0` is**
  (task 187; review round 4, TB2), written as a float or as `"inf"`, so
  `fit` no longer warns `OrderNotGuaranteedWarning` for it.
- **The chunked runs name the method the caller used** (task 187; review
  round 4, SF11) when they refuse a chunk that is not a frame.
- **Four edge cases read their numbers right** (task 186; review round 4,
  CA1, CB7, CE10, CE9). An `ewridge` window emptied by a gap reports a null
  `support_coef` beside its null fit. A windowed variance whose co-moment
  is not a number stays NaN, where it read 0. `bocpd` keeps a row whose
  predictive fails out of `weight_sum` and the weight mean, and still
  counts it as a failure. `rcov`'s `psd_repaired` is null where the repair
  could not run, where it read `false`.
- **`po.gram.merge` keeps `n_kish` across a part that learned nothing**
  (task 188; review round 4, YB6), where it reported `None`.
- **`po.stream.embargo` refuses a clock that is neither numeric nor
  temporal** (task 188; review round 4, YB15), by name and with a
  `TypeError`, where polars failed when the plan ran.
- **`min_samples` takes any integer up to 4,294,967,295** (task 188; review
  round 4, PD4), numpy's included, and both sides name that ceiling.
- **`po.increment` of a `Time` column gives the step in seconds since
  midnight** (task 188; review round 4, PD5), negative across midnight, as
  its docstring says, where it was refused.
- **A window operator refuses a word or duration where it is written**
  (task 188; review round 4, PD9): `"nan"`, `"-inf"`, `"reset"`, an infinite
  `window_size` word, and a duration at or below 0. Each failed later,
  under a serde path.
- **The Rust API is held to the spec's rules** (task 193; review round 4,
  CA6, CC7). A NaN or infinite value that made a model learn nothing is
  refused by name, as a spec refuses it.
- **Four more ways a NaN feature reached a state, closed** (task 182;
  Rust API only, the bank passes no NaN feature). `hmm` refuses a row that
  is not finite before its states are seeded, where it buffered the row and
  seeding replayed it into a state, after which every row failed; `deco`
  learns such a row as a row of no weight, where its standardiser learned
  the NaN and `loglik` was NaN ever after; `huber` and `quantile` do not
  learn one (it still counts in `n_eff` and the target's present weight),
  where it froze the fit and failed every later solve; and a NaN variance
  in `EwCov` and `EwDiag` reads NaN where it read 0, so `ew_cov` emits NaN
  `var` and `std` for such a column. Finite inputs move nothing.
- **`solve_every`, `pca_every` and `prune_every` are decided on the exact
  clock** (task 180), as `window_every` and `coef_every` are. Each summed
  its clock in doubles, so on a temporal clock `"2s"` on rows 1 ms apart
  fired each solve, PCA refresh or `micro` checkpoint a row late, and the
  lateness built up (2,001 rows apart). They are now decided in integer
  nanoseconds from the last event on a temporal clock, and by one
  subtraction of the raw values on a number clock. Where an event moves,
  the fit, the components or the clusters change on another row, with
  every field read from them between. Default cadences, whole-second and
  row-count cadences, and a model stepped through the core without stamps
  do not move.
- **A quadratic form of a NaN is NaN, not 0** (task 181). The clamp that
  lifts a rounding below zero to 0 used `max(0.0)`, which also turned a NaN
  into 0: a vector holding a NaN read as sitting on every mean. It keeps
  NaN now; every finite form keeps its exact bits. Through the Rust API,
  where a NaN feature can arrive (the bank passes none): `hmm` refuses such
  a row in every shape (it reports nulls, counts a failure if it carries
  weight, ages the clock) where `full` and `shared` learned it and any
  shape at weight 0 wrote NaN into every co-moment; `ew_class` withholds a
  row whose class score is NaN instead of classing it; a `quantile` nudge
  whose leverage is NaN takes no step instead of an unbounded one;
  `ewridge`'s row error inflation and `deco`'s `loglik` are NaN where they
  read a NaN form.
- **`bocpd`'s `gaussian` emission refuses a row whose feature is NaN**
  (task 179), as its other emission does. It learned such a row, read
  through a quadratic form that clamps with `max(0.0)` -- which turns NaN
  into 0, as on every run's mean -- and every learned row after it was a
  solve failure. Reachable only through the Rust API: the bank passes no
  NaN feature.
- **An `embargo` is decided on the elapsed clock held exactly** (task 176;
  found by task 175's worker). The countdown subtracted each row's elapsed
  time from the embargo in doubles, so it drifted both ways: on rows 1 ms
  apart under `embargo="2s"` every row was learned 2.001 s after it arrived,
  a row late; on a clock of tenths under `embargo=2.0` the row at 0.3 was
  learned at 2.3, though `2.3 − 0.3` is 1.9999999999999998, a row early; and
  under `"100d2ns"` a row was learned a nanosecond early. The release now
  compares two rows' places on the elapsed clock: integer nanoseconds on a
  temporal clock, one subtraction of raw values on a number clock, the
  row's place without a clock column, inclusive at exactly the embargo as
  before. What counts as elapsed (a gap in full, task 153), a break
  releasing nothing early, a reset clearing what is held and a formula
  target's release are unchanged. Where the countdown drifted, every output
  from the release on moves by one row's learning; a clock with no column,
  or with whole-number steps, releases where it did.
- **`rcov`'s pre-averaged estimate forms every one of CKP's terms** (task
  159). It never formed the first, `Ȳ₀`, over a stretch's first `k_n − 1`
  returns, so each stretch summed one term fewer than its scale counted:
  0.2% to 14% of a block's diagonal in the review's streams. The scale is
  now `n` over the terms summed, the paper's "true number of summands",
  which across a break inside a block is fewer than `n − k_n + 2`, and
  `rcov_n` counts them. The numbers of `kind="preavg"` move.
- **`ewridge(ridge_scale="sum")` ages its prior across a zero-weight row at
  the head of a stream** (task 159), as `rls`, the same estimator, does;
  after two such rows a clock unit apart the two were 6.8e-2 apart.
- **A step back of exactly `restart_after_step_back` on a `Datetime` clock
  is a late row at every scale** (task 159). A negative delta under a
  second read a last bit large (`−1 ms` as `−1 + 0.999`), so at 1 to 3 ms
  the inclusive edge restarted the model instead.
- **`bocpd`'s `prior_nu` floor message says what the floor buys** (task
  159): a finite mean under `diag` and `robust` (`> 1`), a finite variance
  under `gaussian` (`> d + 1`).
- **`rls` keeps its precision on rows near `1e-155`** (task 158). Its
  rotation took the plain root of `r² + z²` whenever that root was positive
  and finite, including where the squares are subnormal and have lost most
  of their bits: rows scaled by `2^-530`, inside the input bound, gave a
  slope 1.4e-5 off the same rows at scale 1. It now takes `hypot` wherever
  the sum of the squares is below the smallest normal double.
- **An `hmm` given a `transition` matrix with `transition_prior=0` uses it**
  (task 158). A row of the matrix with no counts fell back to uniform,
  where the row is the given matrix at every positive prior; under
  `learn=False` the filter never used the matrix it was given. Such a row
  is now the prior's mean: the given matrix, or uniform when none is given.
- **A list `min_weight` in `sgd`, `pa`, `ftrl` and `rls` checks each
  target's threshold against that target's own weight** (task 158). Each
  model held a target on its own weight, but against the smallest
  threshold of the list, and the bank checked the list against the shared
  weight. So under `min_weight=[5, 30]`, a target present on one row in ten
  first predicted at row 30, where the other regression models wait for its
  thirtieth row. A single threshold, or a list of equal ones, gives the
  numbers it gave.
- **`rcov`'s pre-averaged estimate under `psd=False` subtracts the bias at
  the window actually run** (task 158). Its bias term read the configured
  `theta`, where Christensen, Kinnebrock and Podolskij define θ by the
  window, `k_n / sqrt(n)`. The two part when `preavg_rows` is given, or a
  block's length differs from `block_rows`, and too little noise was
  subtracted: 195 on pure noise whose true value is 0 under
  `preavg_rows=20` and the default `theta`. The numbers of `kind="preavg"`
  with `psd=False` move wherever they parted.

- **`embargo` no longer learns a label before its delay has passed**
  (task 153). A break -- a gap past `gap_cap`, or a session change --
  released every held row at once. So a forward label was learned before it
  was known wherever the break was shorter than the delay. With a 10-unit
  delay and a 5-unit cap, an 8-unit gap learned two labels early, and a
  session change with no gap at all learned nine. The delay now counts the
  time that passed on the clock column, skipped rows included, and
  `session_gap` where a session change restarts the clock. A break's events,
  the lag rings' clear and `session_shrink`'s blend, wait with the row after
  it and run when that row is learned. So the models run one delay behind,
  events included. Where a break is longer than the delay, as overnight,
  the release is where it was.
- `--predict` drops the configuration's `closed_groups` with its
  `save_state`, where the scoring run refused it (review round R2).
- `po.eval.rolling_metrics` names a missing clock column before it reads
  the window (review round R2).
- **`online --dry-run` refuses what the run's first chunk would** (task 154).
  A window target whose embargo is shorter than its window passed the dry
  run, and the run then refused it. A run with `--no-output`, and a scoring
  run, still take any embargo. A dry run whose one product is the closed
  groups now names them, where it said the run's product was nothing.
- **Refusals name what the reader can act on** (task 154). `rcov`'s
  refusals name `preavg_rows`, where they named a `window` parameter it has
  not got. A step back tells the command line to filter its input, since it
  has no `skip_learned`. And `group_close="monotone"` no longer says a
  `Categorical` sorts by first seen: Polars sorts it as text from 1.34.0,
  the floor.
- `ModelBank.to_json`'s docstring said the export refuses a NaN or an
  infinity. It writes each as a string, `"nan"`, `"inf"` or `"-inf"`, and
  the docstring now says so (task 154).
- **An infinity word in a clock parameter is kept as the number** (task
  160). `half_life="inf"`, `"+INF"` or `"infinity"` is held as
  `float("inf")`, so a bank's `specs` equal the dicts it was built from.
- `ModelBank.fit` and `fit_predict_batches` over this package's own plan form
  on an empty input no longer warn `ConsumedSourceWarning`, and
  `po.gram.merge([g])` returns `g` with its group, instance and lags, which
  it dropped (task 160).
- Every example in the API reference builds the spec, bank and output it
  reads, or reads only the README's example data (task 160).
  `ModelBank.skip_learned`'s read a bank it never built.
- **A damaged state file is refused, not a panic** (task 160). A bank file
  whose group states do not match its specs, or whose queued closed rows
  do not fit their spec, is refused at load, where it panicked at load or
  at the first drain; so is an `ewridge` state whose coefficients,
  readiness statistics or session twin do not match its configuration, and
  a `refresh_time` state whose grids do not fit its series. Row counts in
  the bank, its streams and its summaries saturate rather than wrap, and a
  summary whose counts wrap is refused.
- **`ftrl` keeps learning after a row too light or too heavy to square**
  (task 160). With `beta = l2 = 0` and no decay, a row whose squared
  gradient underflows made a coefficient infinite and every later row
  null. A row skipped because its squared gradient would overflow moved the
  next prediction 2.2% before; it now teaches nothing, as a null target.
- **Windowed Kish sizes are null where the window keeps no digit of them**
  (task 160). `marginal`'s and `ew_cov`'s windowed `n_kish`, the
  regressions' readiness Kish size and the Gram's `target_n_kish` were
  rounding, or `inf`, for a window of rows far lighter than the history:
  10.75 against 11 at `1e-6`.
- **A target held at one value over a window has no spread there** (task
  160): `ewridge`'s and `lasso`'s exported `target_vars` read `2.5e-9` at a
  level of `1e8`.
- **`marginal`'s bins hold a target spread up to the input bound** (task
  160): the scale folds at `1e-50`, where the bin variances overflowed above
  a spread of about `1e79` and the split gain read 0.
- **A forward window whose far edge is the last row before a break is
  whole** (task 160). Under `closed="right"` or `"both"`, a window ending
  exactly at the last row before a capped gap, a session change or a
  silent-group cut was null, or dropped under `partial="drop"`.
- An `Int128` group key past the `Int64` range is its own group, where it
  was a null key, and `group_close="monotone"` orders such keys as numbers.
  `drop_groups` drops a group's PCA sign continuity with it, so a state no
  longer grows by an entry for every key ever seen. A
  `POLARS_ONLINE_MAX_THREADS` the system cannot start threads for raises
  the documented `ComputeError`, where it panicked. A `quantile` row of
  weight 0 outside the band no longer moves `sigma`'s last bit. `bocpd`
  names `prune_below` in its refusal, where it said `truncate` (task 160).
- **A source build names the Rust it needs: 1.95** (task 160). The
  declared `rust-version` said 1.85 while the locked dependencies needed
  1.95, so installing the sdist with Rust 1.85 to 1.94 failed inside a
  dependency's build. Cargo now refuses an older Rust up front, by name.
- `coef_every`'s doc says what it counts: each group's accepted rows, rows
  of weight zero and rows with a null target included, where it said
  learned rows (task 164).
- **`kalman` withholds a prediction that overflows** (task 158). A feature
  at the input bound, standardized against a scale earlier rows set, made
  `z · β` infinite, and `step` and `predict` reported `inf` for that
  target; both now report it as missing (a null in the output). Through
  the bank the output already read as null.
- **A subnormal half-life is refused by the window operators** (task 159,
  W5). One below `f64::MIN_POSITIVE` passed the check, and its mass
  underflowed: a mean of 0 and an infinite rate.

- **An integer clock is exact at any size** (task 200). Its steps, stamps,
  window edges, cadences and embargo releases are taken in integers, where
  an `Int64` of epoch nanoseconds was rounded to 256. `po.increment` of an
  integer column takes its step in integers too, so a running count past
  2^53 keeps its steps of 1.
- **Without a cadence, `coef` is written on each group's last accepted row
  of a chunk** (task 194; review round 4, S2). A chunk ending in a skipped
  row carried none.
- **`corrchange`'s permutation critical value is redrawn every
  `permute_every_rows` reports**, as documented, not one more (task 196;
  review round 4, S1). In the REGIMES benchmark the window test's false
  alarms go from 51.33 to 53.67 per 1000 rows and its median delay from 29
  to 25 rows.
- **The noise gate's notice no longer says "cannot be met" of a gate that
  opens later** (task 198). It read the ratio at 95% settled, which is still
  falling there; it now projects it to steady state.

### Tests and documents

- **Performance and memory budgets that only tighten** (task 251).
  `budgets.toml` holds a fixed number for each hot path and output field,
  and every push is measured against it, never against the previous run.
  The 14 instruction-count cases are `crates/online-bench`, counted by
  Callgrind through Gungraun (iai-callgrind's new name), a test-only
  dependency of a crate that ships in nothing. They run twice a push in
  the new `Budgets` workflow on Linux, with the compiler, the image and
  the harness pinned. The memory budgets are the bytes per row of 890
  output fields, every model with every output on, and the peak resident
  memory of three standard runs per platform, held by pytest on every CI
  leg. Over a budget by more than its tolerance fails (2% for counts and
  bytes, 15% for resident memory). So does under it, naming the number to
  tighten to. A raise needs a `[[raised]]` entry with its reason and a
  quoted *Performance* entry here, held over the file's git history. Each
  run reports every case's drift since the last release, and a release
  fails on one past 10% without a `[[signoff]]`.
- **The mutation runs test each mutant under cargo-nextest, inside a
  memory scope.** A process per test, as the gate's tests run: the full
  Rust suite took 84 s under nextest against `cargo test`'s 182 s. The
  extended tier stays in every mutant's run (`--run-ignored=all`). Each
  shard's run is in one systemd scope whose cgroup the kernel holds to 12
  GiB, so a runaway mutant's test is killed alone and counted caught. The
  per-binary `prlimit --data` cap it replaces counted virtual memory, which
  glibc keeps after a free, and failed the baseline of 4 of 32 shards with
  far less resident. A job proves the scope on every run: a runaway is
  killed near the cap, and its parent goes on.
- **Every long example names its steps** (task 249): 326 one-line step
  comments across the README and the guides, as WRITING's rule asks ("a
  long example names its steps in brief comments"); the code and its
  printed output are unchanged. `tests/test_example_steps.py` holds it: a
  block of ten statements or more has no run of more than eight without a
  comment.
- **`scripts/compare_release.py` names a dtype change** where every
  value is equal: an integer widened, or an Enum's categories renamed, as
  `dtype Int32 -> Int64, every value equal` or `Enum categories: gone
  [...], new [...]`. It said "bits differ (e.g. -0.0 against 0.0)" for
  these, which sent a reader after a sign of zero that was not there. A
  row that differs is reported with the dtype change beside it.
  `scripts/release_probe.py`'s table of old names gains the ones
  `scripts/benchmark.py` uses, so the benchmark runs under 0.13.0's wheel
  too: `ew_class`'s `covariance_type` and its words, `bocpd`'s
  `covariance_type` as the `emission` word, `rls`'s `delta`, the
  row-count names of task 196, and `pa`'s `standardize=False`.
- **Faster dev iterations** (task 245). The gate runs tests in parallel:
  cargo-nextest where installed (with `cargo test --doc` beside it) and
  pytest-xdist, in as many processes as the machine has cores free (2 to
  8; `--serial`, `GATE_WORKERS`); the tests that read their process's
  memory run afterwards, alone, and still fail on a planted leak. The full
  gate fell from 501 s to about 230 s, the essentials from 139-191 s to
  48 s, with the same tests and results both ways. A `dev-wheel` Cargo
  profile rebuilds the extension in 4.5-37 s after an edit, against
  release's 189 s, with bit-identical outputs; the gate, CI and the
  shipped wheel keep `release`. `scripts/quick.sh` runs the tests for a
  branch's changed paths; `scripts/clear_caches.sh` clears the build
  caches (dry-run first), and TESTING has "Iterating" and "Caches and when
  to clear them". `.cache` downloads and the release comparison's venvs
  are written atomically, so parallel workers never read a half-written
  file; the gbdt leak check measures after the allocator's ramp. sccache
  was measured and left opt-in: from a new worktree path a third of the
  crates miss its cache (their build scripts' absolute paths enter its
  hash), so a fresh worktree built slower with it (92 s against 66 s for
  the tests, 519 s against 241 s for the wheel).
- Every public docstring was read against the code (task 239): about 120
  wrong facts corrected, about 150 refusals the code made now stated, no
  docstring cites the plan, a task or a record
  (`tests/test_no_plan_references.py`), and figures no source backed are
  re-measured with how they were made.
- `docs/GBDT-ADAPTER.md`: how to train LightGBM and XGBoost from Arrow
  files as fast as they go, five options measured (task 235);
  `scripts/gbdt_adapter.py` and `scripts/gbdt_driver` are the measurement
  tools, not part of the package.
- **`docs/GRAM.md`, wide fits from Grams** (task 237): the offline Gram
  tools with the theory and twelve runnable recipes, from one pass's
  weekly Grams to stability selection, per-week coefficients, compact
  exports and `gram_threads`.
- The memory checks (`tests/test_ffi_memory.py`) fail only when both the
  median gap between blocks and Theil and Sen's slope over every pair pass
  the limit: under load the machine compresses or swaps memory and RSS
  swings both ways, which read as growth to the median gap alone (two flakes,
  6.33 KB/iter where the net was about 1).
- Every mutant that survived the push to `5cb8f7e` is caught by a test or
  listed with its reason (task 234): 342 survivors, 297 caught by tests,
  39 equivalent and 2 tolerated, 4 in `lars.rs` left for a decision; the cut Cholesky factor and the threaded
  Gram merge are held to faer's on every architecture, not only aarch64.
  The diagnostics page gives each model's CUSUM spread and the share of
  breaks it finds.
- The changed-lines mutation job takes a shard for every thirty mutants,
  not forty, and stops each at 160 minutes, not 100: the slowest shard of
  the last push took 83 of its 100, and the suite every mutant runs grew
  from 146 s to 209 s.
- **`docs/DIAGNOSTICS.md` and `docs/DATA-QUALITY.md`** (tasks 222 and 224):
  is the model working, and can the data be learned from -- each ordered
  by question or by `check()` code, with the theory in prose and its
  sources, and runnable recipes (18 and 12) whose printed output a test
  holds. Task 228's result is in the second: a pairwise-complete Gram was
  measured and not built (biased by 0.6-19 standard errors where listwise
  deletion is not).
- **`rls` winds up on a feature held at one value other than 0** (task
  217, documented): its slope wanders to ±3e13 from about 43-54
  half-lives held, after the feature has moved or from its first row, and
  predictions are off by up to 4.4e12 once it moves. `ewridge`, whose
  ridge does not fade, does not; use it for a long stream whose features
  can go quiet. A research round measured two level-free fixes for `rls`;
  neither passed every regime without a cost, so none was built.
- Every mutant that survived the push to `103d721` is caught by a test or
  listed with its reason (tasks 218 and 220): 105 on its changed lines (86
  caught by ten new tests, 19 equivalent) and the 698 its Mutants job left
  untested (71 survived the first pass: 55 caught by 21 new tests, 14
  equivalent, 2 tolerated as rounding). One equivalent entry was wrong, and
  a test now catches it.
- The changed-lines mutation job lists its mutants first and takes a shard
  for every forty (at least one, at most 256), so it tests every mutant a
  push lists, however large (task 219). Each push to `main` runs that pass
  in a concurrency group of its own, so no later push cancels it or
  replaces it while it waits; a pull request's newer commit still cancels
  its older.
- `ftrl` does not centre a feature: its error at a feature level `L` is
  about 0.018·L, so standardize or z-score the feature upstream (task 215;
  `ftrl` takes no `standardize`, since its `l1` zeroes a coefficient in the
  feature's own units). `pa` on a level that moves: a PA-I cap of 1 moves
  the intercept about one unit a row; raise `c` (10 settled the test
  stream from row 467 instead of 2,795) or difference the target (task
  216).
- **Two tiers of tests** (task 210). The essentials -- a fast test of
  every hard rule, the goldens, the contract, the refusals, each module's
  unit tests -- gate the commits of a task in progress, in 74 s of pytest
  and 29 s of `cargo test` where the whole suite took 196 s and 146 s; the
  full suite runs before every push, in CI on all three OSes and before a
  release (`scripts/gate.sh --extended`, `cargo test -- --include-ignored`;
  a plain `pytest` runs everything). Every test module declares its tier,
  every `extended` mark gives its reason, and `tests/test_tiers.py` holds
  the rules. Every model is tested on all-positive, all-negative and mixed
  streams, and every regression on a level crossing zero against its
  oracle (task 209). `kalman`'s `share_p` is documented: the default stays
  one `P` per target, the exact filter per target, and sharing helps
  related targets with noisy noise estimates (task 214; `docs/VALIDATION.md`
  §4: shared -0.0110 against -0.0168 on the one-row target, -0.0880
  against -0.0746 on the five-row one).
- `scripts/validate.py` learns each target only once it is known -- the
  next row's return after one row, the five-row sum after five -- where it
  learned both at their own rows, and compares the models at matched
  memory (half-life 500; `ewridge` solved every row beside its default
  cadence); `docs/VALIDATION.md` is regenerated (task 212). Its §4 now
  reads differently: one shared `P` beats one per target on both targets.
  A pre-registered sweep kept the insensitivity band at 0.01 of the
  target's spread for `pa` and `sgd` (task 207): the residual-scaled
  alternative left a target at a level of 1,000 at R² 0.76. The docs give
  the band's width in noise units (`eps/sqrt(1 - R²)`), the measured
  trade-off at R² 0.978 and 0.99998, and say that PA-I's `c` is in the
  target's units while PA-II's is not; at its documented rates `sgd`'s
  sign-valued step cannot carry a fit to a target at 1,000 within 30,000
  rows. A relative `c` was measured with a clipped spread and a unit-free
  seed for the first rows and passed no pre-registered regime set (task
  213): `c` stays in the target's units.
- Review round 5 (PLAN §19): the frozen state fixtures hold every layout
  the pre-1.0 bumps moved -- `sgd`'s per-loss state, `ewridge`'s kept
  systems, `bocpd`'s warm-up rows, and the integer clock's forms in a bank
  file, a `with_windows` state and a `refresh_time` state -- each held
  non-empty by a test that decodes the file, and the cross-OS hand-off
  carries the same specs (B1, D3). The fixture harnesses run the from-1.0
  loop: each kept schema's set is included from `state_fixtures/v<N>/`,
  loaded through its loader, continued to the bit and held to convert into
  the current schema's fixture bytes, with the coverage check proven on a
  temporary directory while the list is empty (D2); the state promise
  states that third check so, in README, RELEASE-READINESS and CLAUDE.md
  (D1). The API snapshot pins the words a parameter accepts, each probed
  to be taken, and labels unstable names (`sim`, `corr`, `ArrowStruct`,
  `fit_predict_arrow`, `predict_arrow`) (E2, E7). The rule-2 property
  perturbs a target the bank reads (E3). The floor-leg workflow test is
  marked `pins`, since the canary unpins the line it reads (F4b). `pa`'s
  documented eps/c trade-off is stated at the R² it was measured, 0.98,
  with the regime above about R² 0.99 where the wider tube loses less than
  `c=0.1` (F2, E5, A3, G4); the eps review's worst case for `eps=0.1` is a
  range, 0.6× to 280× over 20 seeds with a median of 35×, not 54× (G2); the
  `sgd` docstring and the README no longer claim the same slopes at
  half-life 10 and 10,000, false under `standardize=True` (G1's sentence).
  `bocpd`'s docstring says the warm-up prior is set once from `warm_rows`
  rows and kept, and that a break accepted a row or two late shows as a
  fall in `run_mode` (A5, A6). Stale counts, names and readings corrected
  in the records (F1, F5, F6, F8, D5, D6, E6, B4, A2).
- The 23 survivors and one timeout of the mutation run over tasks 168-182
  are each killed by a test or listed with the reason no test can (task 184).
- Library oracles for `kalman` (filterpy), `sgd` (scikit-learn), `hmm`
  (hmmlearn) and `rls` (padasip), generators that reach the input bound, a
  second golden bank, and a cross-OS hand-off over every kind (task 189).
- The API snapshot pins every resolved default, helper signature, frame
  column, TOML key, CLI flag, environment variable and allowed word (task
  190).
- OUTPUTS.md gives each field's dtype and where else it is null, and
  RUNNER.md the exit statuses (task 191).
- Every dated record under `docs/` points to one table of renamed names,
  PERFORMANCE.md's "Names that changed" (task 192).
- One state of every model kind, a bank file, a `with_windows` state and a
  `refresh_time` state are frozen at the schema shipped, each held to
  loading, going on to the bit and saving its bytes again, and the variant
  names are frozen (task 198). `tests/test_released_state.py` holds a 1.x
  release's files to loading from 1.0.
- The README and RELEASE-READINESS state what is stable, unstable and not
  stable at 1.0, and which release each kind of change needs from 1.0
  (task 199; review round 4, D3).
- Every release, and the canary each month, run the suite on the Polars
  floor (1.34.0 then; 1.37.0 since this release, under *Changed
  (breaking)*); a test that needs a newer Polars skips there by version,
  naming it (task 199, D4). The changed-lines mutation job runs in
  shards with one report (D10), a shard for every forty mutants since
  task 219, a weekly job checks the declared rust-version, 1.95 (D11), and
  SECURITY.md says which release receives fixes (D12).
- Records nothing outside `docs/` cites moved to `docs/records/`, and every
  document has an index row, held by a test (task 199, D13).
- Documented: under an embargo `predict` releases nothing (task 194, S3);
  every unit-bearing default states its unit (task 195, U6);
  `ModelBank.load` checks no checksum (task 198, D14); `bocpd`'s `robust`
  emission is not free of the data's units, so centre and scale its
  features (task 202).
- The development environment is built and tested against polars 2.0.0,
  where it was 1.44.2; the declared range `>=1.34.0,<3` (raised to
  `>=1.37.0,<3` by this release, under *Changed (breaking)*) and the Rust
  crate pin were unchanged by this move (D9).

## [0.13.0] — 2026-09-30

### Added

- **`corrchange(kind="sequential")`: Wied and Galeano's (2013) detector.**
  A cycle is `span_rows` rows of history, taken as stable, then up to
  `monitor_rows` rows (default `span_rows`), each tested against the
  history as it arrives: `|V_k| / w(k/m)`, the monitored rows' correlation
  against the history's in units of its long-run standard deviation, over
  the boundary `w(b) = (1 + b)(b/(1 + b))^boundary_gamma`. A flag, or the
  period's last row, ends the cycle. The critical value is the paper's: at
  `boundary_gamma=0` from the series of `sup|W|`, and above 0 solved as a
  diffusion with an absorbing boundary, within 0.03 of the paper's Table 1.
  On the paper's GARCH design the size is within two standard errors of its
  Table 2 in every cell (`docs/REGIMES.md` §9). `scalar=True` monitors the
  equicorrelation's mean instead of every pair.

- **`marginal(serial_rule="bartlett")`.** Newey and West's weights on the
  kept lags, `1 − l/(L + 1)` with `L` the longest, in the serial
  correction behind `n_serial` and `t_serial`. The long lags, whose
  estimates are noisiest, count less, and the bracket stays positive on a
  pair where `"truncated"`'s goes below zero (two series whose
  autocorrelations have opposite signs, at lag 1: 0.36 where
  `"truncated"` has none).

- **`marginal(window_lags=True)`: lags under a window.** `window` with
  `lags` was refused, since the snapshots held no lag moments. They can
  now, at a price the parameter documents: a snapshot gains `L·T + (L +
  2C)·p·T` doubles beside its `(3p + 5)·T`, twice the size at one lag and
  six times at five with the default cross lags. Without the parameter the
  pair is still refused, and the message gives the spec's own numbers.
  Under the window, `lagcorr`, `n_serial` and `t_serial` describe the rows
  inside it.

- **The Gram's target moments under a `window`.** `bank.gram()` and a
  closed row reported `target_means`, `target_vars` and `target_n_kish` as
  null for a windowed `ewridge` or `lasso`, since the window's snapshots
  held no target moments. They carry them now, at three doubles a target
  a snapshot (under 6 % of it from five features up), and the Gram reports
  the window's.

- **`since_change`, a new `corrchange` output.** On a flag it dates the
  change: the rows from the first changed one through the flag's. It uses
  the paper's Eq. 8 under `"sequential"`, the CUSUM's maximum under
  `"monitor"`, and the second window under `"window"`. It is null
  otherwise.
- **Vowpal Wabbit is a second opinion for `ftrl` in the tests.** Its
  `--ftrl` holds `pred` and `coef` on every row, to its single precision,
  under both losses, with the intercept, row weights and null targets.
  river's comparison checks the logistic state recursion alone. The package
  still depends on polars alone.
- **`holt(trend=False)`, the level alone.** The trend is held at zero and
  the forecast is flat: simple exponential smoothing, whose level is the
  target's exponentially weighted mean. It is held to pandas' `ewm(times=)`
  and statsmodels' `DescrStatsW`. Since an infinite `trend_halflife` became
  the whole history's drift, this is the way to ask for no trend.
  `trend_halflife` is refused beside it.
- **`marginal(feature_moments="shared")`: many targets for less.** Each
  feature keeps one mean and variance over every learned row, and each pair
  only its covariance. Where every target is on every row the pairs are the
  default's, to the bit. At 20,000 pairs it runs 2.7 times as fast at ten
  targets and 3.2 times at thirty, and a ten-target state is under half the
  size. Where a target is absent on some rows it is a different estimator,
  as the docstring says. It takes `lags`, 4.6 times as fast with them at
  ten targets, and no `window`.

### Changed

- **`ftrl`'s fit holds still on rows that teach it nothing.** Under a
  halflife its penalties were constants against sums that decay, so a row
  with no target, or at weight 0, shrank every coefficient toward zero: to
  0.748 of itself over one halflife at `halflife = 100`. The penalties now
  take a per-target scale that ages with the sums on such rows and comes
  back as the target's rows return, so the fit does not move without data,
  as `ewridge`'s does not. The steady state is unchanged, and without a
  halflife the fit is river's and Vowpal Wabbit's as before. Every `ftrl`
  under a halflife reports new numbers, since it no longer shrinks between
  rows either.
- **A chunk past a refusing `window_budget` is refused whole.** The bank
  replays each chunk's clock schedule on its window rings before it learns
  a row, so it refuses such a chunk untouched and goes on as it was. It
  used to find the overrun with the chunk half learned, and then refused
  every later call. Under `drift_action="reset"`, whose resets depend on
  the residuals, the old path remains.
- **`deco` goes on learning past a column with no spread.** A column that
  has been constant from its first row has no standardised value. It is
  now left out of its block's sums, so its block reads the correlation
  among its other columns, and every other value learns as before. Each
  correlation value keeps its own weight, and `loglik` is null on such a
  row. Before, a row with any such column taught no value anything. A
  saved state loads with its one weight on every value.
- **`corrchange`'s long-run variance uses its paper's kernel.** Lag `l` is
  weighted `1 − l/γ`, as Wied, Krämer and Dehling (2012, Appendix A.1)
  write it, where it was Newey–West's `1 − l/(γ+1)`. The `"monitor"`
  statistic and the `scalar` one move with it. Their size moved by at most
  0.001 a cell and their power by 0.009 at the paper's settings
  (`docs/REGIMES.md` §2–3). At `bandwidth=1` only lag 0 is left.

- **`corrchange` refuses a parameter that belongs to another kind.**
  `crit`, `reset`, `seed`, `norm` and the permutation settings under
  `"monitor"`, and `bandwidth` under `"window"`, were accepted and
  ignored. A `crit` given to the monitor changed nothing, and `reset`
  under it did not raise, though its documentation said it would. Each is
  now refused, naming the kinds it applies to.

- **The window budget's refusal says how to raise it.** When a spec sets
  no `window_budget`, the refusal names the default of 256 MiB it ran
  under, and it spells each way out: a larger `{"refuse": MiB}`, or
  `{"refuse": inf}` for no bound, a larger `window_every`, or `{"thin":
  MiB}`.

- **The default solve cadence goes by weight.** `ewridge`, `lasso`, `huber`
  and `quantile` with no `solve_every` solved every `halflife / 50` of
  clock, so a halflife much longer than the stream solved once, at
  `min_periods`, and never again: under `halflife=1e6` the fit after 4,000
  rows was the first rows' slope, 0.99, where the stream said 2.95. They
  now solve once the weight learned since the last solve reaches `ln 2 /
  50` of the weight the fit holds. On evenly spaced rows in steady state
  that is the same `halflife / 50` of clock, one row later at most, and
  from the start of a stream it solves more often, while the fit holds
  little weight. Numbers change for these four models whenever
  `solve_every` is left out under a finite halflife; an explicit
  `solve_every` keeps its clock, and `lam` or `halflife=inf` still solve
  every row. On the validation data every cadence from 9 to 11 rows scores
  within 1.2% of the others, the new default among them
  (`docs/VALIDATION.md` §1).

- **`pa`, `sgd`, `ftrl` and `rls` check a target's `min_periods` against
  that target's own weight.** They checked the weight of every row, so rows
  with a null target counted toward a fit they never moved. After ten such
  rows, `min_periods=10` was met with every coefficient at zero: `ftrl`
  predicted 0.5, and `pa` and `sgd` predicted 0. Each target now waits for
  the weight of the rows that carried it, as the other regression models
  already did. For `rls`, which learns a row only when every target is
  present, that is the weight of the rows it learned from. The `n_eff`
  field does not change: it is still the weight of every row. Outputs
  change only on rows where a target's own weight is below `min_periods`,
  which now report null.

- **State schema 20.** The four solving models keep the weight learned
  since their last solve, `pa`, `sgd`, `ftrl` and `rls` each target's own
  weight, and `corrchange` its sequential monitoring period. A schema-19 file loads: the first count starts at 0, and each
  target's weight at the shared one its gate read. A 0.12.0 build refuses a
  schema-20 file by its version.

### Performance

- **`ewridge` takes its readiness shares only when they are read.** Since
  0.9.0 every solve formed the diagonal of `A⁻¹`, `O(k³)`, for each
  coefficient's data share and the noise gate's `edf`. A solve now keeps its
  factor, and the shares are computed when a `coef` row, `summary()` or a
  save reads them, or at the end of the chunk. The gate reads them only
  where `edf`'s bound, one per coefficient, cannot decide. Every output and
  every saved state is the same to the bit. `ewridge` learns 16% more rows a
  second at k=20, 41% at k=50, and 42% where every row solves; with
  `coef_every=1`, which reads the shares on every row, it is 1 to 3% slower.

- **`ewridge`'s solve copies and divides less.** Without `standardize` it
  reads its system straight from the feature sums, where it copied them
  and divided every entry by a scale of 1; with it, it reads only their
  diagonal for the scales. The Cholesky factor solves in place. Every output
  is the same to the bit. Where every row solves, `ewridge` is 8% faster at
  k=5, 14% at k=20 and 19% at k=50; at the default cadence, 3 to 10%.

- **`ftrl` takes a target's penalties once a row, not once a coefficient.**
  Its penalties now take the target's scale (Changed, above), and computed
  per coefficient that cost `ftrl` 18% of its rows a second. Taken once per
  target, the same operations in the same order, the outputs are the same to
  the bit. Against 0.12.0 `ftrl` is still 11% slower under a halflife and 6%
  without one: the scale's division and the per-target weights, once a row.

- **The CLI writes NDJSON from one thread.** It serialized a slice per
  thread, which on macOS's system allocator once ran from 4.8 s to 54 s on
  3M rows. Measured again, one thread is the faster: 4.7 s against 5.0 s on
  the example bank over 3M rows, with half the system time, and within
  0.05 s of the same run to parquet.

### Fixed

- **`ModelBank.fit` warns about row order for `huber` and `lasso`.** A fit
  whose query does not fix its row order raises `OrderNotGuaranteedWarning`,
  except where the state it leaves cannot depend on the order. `huber` and
  `lasso` at `lam=1.0` were exempt, and neither qualifies. `huber` weighs
  each row by the fit before it, so once it down-weights a row its sums
  depend on the order: with one row in ten lifted by 5, a shuffle moved its
  coefficients by 1.05e-02. The exemption had been measured on rows it never
  down-weighted. `lasso`'s path points commute, but it selects its penalty
  by out-of-sample error, and shuffles moved the penalty it selected from
  0.01 to 0.1 and to 0.001. Both now warn, as the other models already did;
  `ewridge` and `rls` stay exempt.

- **`to_json` exports a bank with a column that never held a value.** The
  data summary starts each column's `min` and `max` at infinity, and a
  column no row gave a value keeps them: a target null on every row, or
  every row skipped for its weight. The export refused such a bank as a
  dropped value. It now writes them as `"inf"` and `"-inf"`, as it writes
  every other non-finite float; the binary state is unchanged.

- **A `scalar` `corrchange` monitor saved in the middle of a span loads.**
  Its ring holds one value a row, the equicorrelation `u`, and the load
  held those rows to the feature count and refused the state as the wrong
  shape.

- **`po.stream.refresh_time` under `.head(n)` saves the state behind the
  rows returned.** With `save_state`, it read the whole input and saved
  that, so the points after the slice were computed and thrown away, and a
  run resumed on the rest of the input refused every row. It now stops at
  the tick that completed the n-th point and saves the state after that
  tick, the same whatever the chunk size, as a bank saves the state after
  the rows a `head(n)` pulled: a run resumed on the input after that tick
  goes on with point n + 1. With `pairs=True`, a tick that completes several
  pairs' points at once is taken whole.

- **`deco` with `dynamics="linear"` holds `rho` still on a zero-weight
  row.** The linear recursion took the row's `u` at full strength in its
  `alpha * u` term whatever the row's weight, so a row meant to advance the
  clock and learn nothing -- an `embargo` predict copy, a row masked by a
  weight column -- moved the level: one such row moved it from 0.0525 to
  0.0392 in the test. Numbers change only for `"linear"` streams with
  zero-weight rows. A positive weight still reaches `rho` only through
  `rho_bar`, as the paper's recursion has no row weights; the docstring
  says so.

## [0.12.0] — 2026-09-28

### Changed (breaking)

- **A clock that steps back is refused by default.** `on_clock_reset`
  keeps `"error"`, now the default, and `"reset_state"`. `"max"` and
  `"zero"` are gone. `"max"`, the old default, took the cap as the step, so
  under an infinite cap a step back handed the models an infinite step, and
  `holt` predicted null from there on. A spec that names either is refused.

- **What a late row is, the caller says.** `min_backwards_jump` no longer
  defaults to `max_dclock`. It is required with `"reset_state"`, where a step
  back no larger than it is refused as a late row and a larger one starts
  the model over, and refused with `"error"`, which refuses every step back.
  A step back equal to the minimum is now late: a `Date` clock's one-day
  step passed a one-day minimum before.

- **`max_dclock` is finite and above 0, and `session_gap` is finite or
  `"reset"`.** A cap of 0 froze the clock, and every gap then read as a
  break, so `label_delay` released each held label on the next row: for no
  decay, set `halflife="inf"`. An infinite cap took the break away; an
  infinite session gap is `"reset"`.

- **`predict` scores a row before the last learned clock against the state
  as it stands**, as a step of 0, under either policy. `"error"` refused
  such a row, `"reset_state"` scored it as a fresh stream, and `"max"`
  scored it a whole cap on.

- **`po.prep` is `po.stream`, and `refresh_time` speaks the specs'
  vocabulary.** The module is renamed with no alias, and
  `refresh_time`'s `time=` and `by=` are `clock=` and `group=`.
  `po.stream.embargo` and `po.stream.refresh_time` give back the kind of
  frame they are given: a `DataFrame` for a `DataFrame`, where both
  returned a `LazyFrame` before. Chain them with
  `lf.pipe(po.stream.embargo, ...)`.

- **A bank file from before this release is refused, by its version.**
  Every one names an `on_clock_reset` that no longer exists (`"max"` was
  written whether or not a spec had a clock). The bank now loads schema 19
  only; refit from the input. A model's own state from schema 14 on still
  loads.

### Added

- **`po.stream.refresh_time` resumes.** `save_state=` writes the sampler's
  state once the input's last row is fed, every group's grid part-way
  through an interval included, and `load_state=` goes on from it, so a
  stream fed in two runs gives the grid one run gives. A temporal state
  resumes on any unit.

- **`ModelBank.skip_learned(frame)`, for resuming on input that overlaps a
  saved state.** It keeps each row after its group's last clock, in every
  spec with a clock, and every row of a group the bank has not seen, so a
  rerun learns each row once. It takes a `LazyFrame` too, and compares a
  temporal clock in exact nanoseconds. docs/STATE-WORKFLOW.md has the
  recipe.

### Fixed

- **A zero-weight row forgets what its decay forgets.** Where the decay
  factor underflows to 0, from 1075 halflives on, the update is 0/0, and
  the guard used to keep the history whole, so the next row saw the old
  weight. The row is now the decay alone, as one halflife short of it all
  but is. Five models kept the history (`ewridge`, `lasso`, `kalman`,
  `ew_cov`, `deco`) and `sgd` a scale; a contract test now holds every
  model to it.

- **An error names the row of the input, not of the chunk.** Fed in
  chunks, by `fit`, `fit_predict_batches`, a plan or the CLI, a refused row
  was counted from the start of its chunk. `refresh_time` counted the same
  way.

- **`refresh_time` compares a temporal clock exactly.** It read the clock
  as a double, which on a `Datetime` in nanoseconds resolves 256 ns, so a
  step back smaller than that passed as a tie. It reads the column's
  integer now, in nanoseconds, so an instant nanoseconds cannot hold
  (before 1677 or after 2262) is refused by row, as a bank refuses it; the
  output column is unchanged.

- **The plan check warns about a sort by several keys without
  `maintain_order=True`.** It took any sort as settling the order, but such
  a sort leaves rows with equal keys in no particular order: 2,109 of
  10,000 rows moved when measured. A sort by one key was stable, and still
  passes.

- **`po.prep.embargo` says it needs the clock order across all rows.** It
  merges by the clock alone, so a frame sorted only within its groups came
  back with a group out of order. The docs said "as a stream must be",
  which is each group's order; they name the remedy now.

- **`coverage_<slot>` under `label_delay` counts the intervals the frame
  showed.** A held row was scored, when its label arrived, against the
  conformal radius reached by then rather than the radius its interval was
  shown with, so the coverage described intervals nobody was shown (the
  residuals had the same fault, fixed in 0.8.0 as C21). The row is now
  scored against the radius it was shown, and the radius steps on that
  error -- adaptive conformal inference with delayed feedback -- so `lo_`
  and `hi_` move too under a delay. A row shown no interval, because the
  radius had not started yet, counts for neither. Without a delay nothing
  changes. Found by a test of the coverage against the frame's own
  columns.

- **`po.eval.seqtest` with `by` works on Polars 1.34.0, the declared
  floor.** Its log wealth was a running sum over the groups of a bet sized
  by running sums over the groups, a window inside a window, which Polars
  1.34.0 refuses and 1.44.2 accepts. It is computed in two passes now, with the same
  numbers. Found by running the suite at the floor.

### Changed

- **The Linux CLI binaries run on glibc 2.17 and later.** 0.11.1's were
  built on the release runner and needed its glibc, 2.39, so they did not
  start on Ubuntu 22.04, Debian 12 or RHEL 9. They are built in the
  manylinux2014 image the wheels come from now, and the release refuses a
  binary that needs more than 2.17.

- **State schema 19.** Under `label_delay` with a conformal interval, each
  held row keeps the radius it was shown (schema 18), and the clock settings
  changed (19, above).

### Performance

- **`ew_cov(lags=...)` and a multi-target `ewridge` run at 0.10.0's speed
  again.** 0.11.0's compensated means put a two-part deviation inside the
  lagged co-moments' innermost loop, `k * k` times a lag where `k` would
  do, and the own means that 0.11.0's review gave each target checked their
  low parts' length once a feature. Each is now taken once. At k = 20,
  `ew_cov` with lags 1 to 5 runs 1.14M rows a second, against 0.58M in
  0.11.1 and 1.06M in 0.10.0, and `ewridge` with 10 targets 1.49M, against
  1.02M and 1.59M. Outputs are unchanged to the bit.

### Documentation

- **`marginal`'s lead/follow reading is limited to series of the same
  moment.** The docs read a feature whose `lagcorr_xy[0]` exceeds its
  `corr` as one that follows its target, a late-sampled column. Against a
  forward-looking target, one built from the rows after its own, every
  timely feature built from the same news shows that, since the target one
  row back starts with the return the feature already holds. The README,
  both docstrings and MARGINAL-LAGS-AND-BINS say so now, and a test holds
  the terms to their closed form on such a target. The terms themselves
  are unchanged. Reported by a caller whose late-sampling screen flagged
  527 correctly sampled pairs on the old reading (E75).

## [0.11.1] — 2026-09-27

0.11.0 was tagged (`v0.11.0`) and never published: its release run failed
in CI, and a release tag cannot be moved. 0.11.1 is everything below. From
this release on, the release workflow creates the tag itself, after every
job has passed and the upload is done (docs/RELEASE-READINESS.md, "Cutting a
release").

### Added

- **Python 3.14 is declared, and CI tests every supported version on
  purpose.** The package metadata lists 3.12, 3.13 and 3.14; one `abi3`
  wheel per platform already installed on all three. CI runs the suite on
  each version on Linux, and on the oldest and newest on macOS and Windows,
  choosing the interpreter where it used to take whatever the runner had.
- **The README says how a bank detects rows out of order**, in "Row order
  and the two guarantees": the query check and what it can miss, the clock
  checked group by group, what a backwards step of each size means, why a
  refused chunk leaves the bank as it was, what scoring and the summary do,
  and the group-key check under `group_close="monotone"`.
- **`scripts/compare_release.py` compares every output with a release's,
  bit for bit**: the new first step of a release
  (docs/RELEASE-READINESS.md), and a report on every CI push.
- **pyarrow is tested as a reader of the Arrow output, and as a source.**
  On pyarrow 25.0.1, `pa.array`, `pa.chunked_array`, `pa.record_batch` and
  `pa.table` each take a struct from `fit_predict_arrow`, with
  `fit_predict`'s values. A `RecordBatchReader` streams into a bank with
  the whole frame's numbers. pyarrow is a test-only dependency: the
  package still depends on polars alone.

- **`kmeans` and `micro` take `scale_floor`**, default 0.1: the metric's
  variance is floored at that fraction of the feature's long-run variance.
  `1 / var` alone grew as `2^Q` over `Q` halflives of a flag that stops
  firing or a sensor at rest, a million at twenty, and the row on which the
  feature moved again was infinitely far from every centre: `kmeans`'s
  split–merge move ended at ARI 0.22 after such a spell and now recovers to
  0.73; floored, the weight grows as `2^(Q/8) / scale_floor`, 58 at
  twenty. `0` is the metric as it was, and what a state saved before the
  floor loads with. On a static, drifting, rescaled or growing-noise stream
  the floor binds on no row. The long-run variance is tracked at eight times
  the halflife, a feature at a time, each row's weight and deviation clipped
  against it, its start the medians of the feature's first five rows, and
  started over by a first move from no spread, so a row at the input bound
  moves it by a factor of 26 at most, which a few of its halflives undo.
- **`marginal` takes `cross_lags`**: the lags at which `lagcorr_xy` and
  `lagcorr_yx` are kept, each one of `lags`, `[]` for none. The default
  keeps them at every lag, as before. `n_serial` reads the
  autocorrelations alone, which every lag keeps, and they are the same to
  the bit. At `lags=[1, 2, 5, 10, 20, 50]` and nine targets, one cross
  lag takes 30% off the lags' cost and 22% off the row
  (docs/PERFORMANCE.md §23).
- **A target can be taken against another column of its own row.**
  `po.target("price_5m", relative_to="mid")` in a spec's `targets` has the
  model learn and predict `price_5m - mid`; `relative="ratio"` and
  `"log_ratio"` take `y / r` and `ln(y / r)`. The reference is read at the
  target's own row, so nothing looks ahead, and a value either side cannot
  use makes the target null on that row. In the CLI's TOML the target is a
  table. A spec with plain targets writes the bytes it always did.
- **`marginal(bin_budget=...)` sets the bins' memory limit.** The warm-up
  hold and the histogram are each refused past 256 MiB per group when the
  bank is built; `bin_budget` moves that limit, in MiB, and
  `float("inf")` removes it. The CLI's TOML takes it as `bin_budget = 512`
  or `"inf"`.
- **A wide `marginal` can use every thread: `marginal(shards=...)`.** The
  bank runs groups and specs in parallel, so one wide spec on one group
  was one thread's work. `shards` splits its pairs into ranges of features,
  each run on a thread of its own a batch of rows at a time; `"auto"` sizes
  the split to the width and the pool. Every number is the same to the bit
  whatever the count, and a saved bank resumes under any count. At 10,000
  features through the bank: 1.2 times as fast at one target, 2.0 at
  nine, 4.9 with lags and bins on 14 threads (docs/PERFORMANCE.md §25).
  Off by default: with more groups than threads the pool is already full.
- **scikit-learn is a second opinion in the tests, and the Rust models are
  property-tested.** `huber` is held to `LinearRegression` and
  `HuberRegressor`, `marginal`'s split to a decision stump, and `sgd` to
  `SGDRegressor`, live. proptest generates streams for all 21 models and
  holds each to the model contract. Every test library, Python or Rust,
  must name an open-source licence, which a test checks. The package still
  depends on polars alone.

### Fixed

- **A `po.target` table on the LazyFrame paths.** `lf.online.fit_predict`
  and `lf.online.predict` raised `unhashable type: 'dict'` on any spec with
  a table target, relative or merely renamed, while the plan was built; the
  projection now keeps the target's column and its reference (a fix by name
  alone would have projected the reference away and refused the run).
- **A row at the input bound against a vanishing spread.** A row of weight
  `1e-100` followed by one of `1e100` leaves `kmeans` and `micro` a
  standardized spread of `4e-200`; the next row at the bound is `5e199`
  scaled units away, whose square overflows. `micro` reported the distance
  as infinite and, reading the overflowed square as "no change to the
  radius", *absorbed* the row; `kmeans` reported infinity and never set a
  runner-up. Both report the distance now (computed without squaring where
  the square overflows; ordinary rows keep their bits), an overflowed
  square is infinitely far, and ties among such squares go to the nearest.
  Found by the model contract's property test once its values reached the
  bound, which they now do.
- **A quantile `robust` fit no longer overshoots a row far outside its
  band.** A row outside the band is one term of the score and none of the
  Hessian, by design, so its nudge moved the fit at the row by the row's
  leverage -- unbounded when the Gram holds no curvature that far out. A
  target of `1e100` and features of `1e100` at weights from `1e-100`
  (inside the input bound) took a slope to `1e248` and the prediction at
  `1e100` to `-inf`. The nudge is now bounded so the fit at the row moves
  by at most the row's residual: the row reaches its band's edge. The bound
  binds on early rows too, where a row's leverage exceeds its share of the
  weight: the quantile golden's three values moved by about 1e-3 of
  themselves, and the QuantReg comparisons hold. Found by the same
  property test.
- **`ew_ridge` and `lasso` keep each target's own feature mean as a pair
  of its own.** The cross accumulator kept it as an offset from the
  all-row mean and reconstructed it as their sum: a target absent on a row
  whose features stood at the input bound left both at `1e99`, the sum
  resolved nothing below `1e83`, and the next present row's deviation of
  `0.4` read as `1e83` -- the prediction at `1e100` was `-inf`, windowed
  or not. State schema 17; a file from 14, 15 or 16 loads, its offsets
  turned into means once. Under `own_rows` the own mean is the Gram's to
  the bit, so a stream whose targets are present on every row is
  unchanged; a target with gaps moves in its last bits. Found by the same
  property test.
- **`deco`'s `loglik` is NaN where the density is past the double's
  range**, as `hmm`'s is, where it reported `-inf`: a row far past the
  standardiser's spread, under a `ρ` the density clamps to the edge of
  singular, overflowed the quadratic form. Found by the same property test.
- **A window no longer fits the rounding of rows it cannot resolve.** Rows
  at `1e100` before a window and a row of weight `1e100` inside it leave
  the live co-moments near `1e100`, with the window's own spread below
  their last digit; the subtraction that removes the older rows returned
  noise near `1e84`, and a windowed `lasso` fitted it to a prediction of
  `-inf`. A windowed variance no larger than the rounding of the terms it
  is formed from is read as no spread, as a held feature's is, so the
  feature gets no slope. Every window oracle and the held-feature tests are
  unchanged. Found by the same property test.
- **`marginal`'s bins from a 0.10.0 state.** A histogram loaded from a
  state written before the means' low parts panicked on its first row whose
  features were all null with a target present (the Rust API; the bank
  skips such a row). The low parts are sized on the first row that could
  write a cell, on both the plain and the sharded path.
- **Relative targets, four refusals and a message.** `sgd` under
  `loss="logistic"` or `"poisson"` took a relative target, as `ftrl` does
  not; a table target merely *named* like a feature was refused as a leak
  (the column is the leak, not the name); a `bocpd`/`hmm` slot compared
  names, so a table named like the hazard put another column in the slot
  (the slot must be the column itself, and its message prints the names
  again); a temporal clock read as a table target's column or reference
  was refused later, with another message; and an empty `name`, `column`
  or `relative_to` was refused nowhere.
- **`hit_rate` under a ratio target.** A ratio is positive by construction,
  so sign agreement about zero read 1.0 whatever the fit; the hit test is
  about 1 -- did the ratio go up or down. A difference and a log ratio are
  about zero, as before.
- **The runs follow the window on a restore.** A state written before the
  runs' flag (0.10.0) resumed without a window kept tracking runs for the
  rest of its life; a windowed spec given a state whose runs are off would
  have read every held feature as moving, with no error. Every model's
  restore now sets the runs off without a window and refuses the other;
  `ewridge`'s also refuses a windowed spec whose state has no ring, as its
  siblings did; and `hmm`, a windowless owner, keeps no runs.
- **Corrupt states refused before the first row**: a bins histogram whose
  offsets disagree with its edges or whose low parts are the wrong length;
  a lag ring longer than the deepest lag, which read every lag a row too
  recent, or with fewer target rows than feature rows, which panicked.
- **`marginal(shards=...)`, three things it did not say.** With a window at
  the default `window_every` a sharded model flushed -- one fork-join --
  per row, the regime measured as slower than unsplit, and `"auto"` did not
  know: it sizes a windowed model's flush by the snapshot cadence now, and
  a snapshot every row is never split. The bins' warm-up hold was reserved
  whole on the first held row, 64 KB a group at the default and 640 MB
  across ten thousand short groups: it grows by doubling, capped at the
  hold, so the budget still counts the most it can reach. `ModelBank.load`
  compared `shards` with the saved specs and refused a bank resumed under
  another count, which the docstring promised: the count is the caller's
  now, the saved one when `load` is given no specs. And a Rust caller
  reading `state()` or `pair()` with rows held is refused in every build,
  not only a debug one.
- **The Python builders check a table target's shape and a list's
  floor.** `targets=[3]`, `[None]`, `[{"col": "p"}]` and a table entry of
  the wrong type are named by parameter, where they reached Rust and were
  named by JSON path; `lags=[-1]` and `cross_lags=[-1]` likewise, where
  serde named `model`; and `bin_edges={"x": [inf]}` is refused by name.
- **`max_error_inflation` is refused by name on a model without a ridge
  system** (every model but `ewridge`), where it was range-checked and
  dropped.
- **A feature that stops moving leaves no rounding artefact in the
  clusters' metric.** The feature moments' means are pairs, as every other
  running mean now is, and `kmeans` and `micro` give a stream at a level of
  1e8 the labels they give it at 0.
- **`corrchange`'s constancy test works at any level of the columns.** The
  long-run standard deviation its statistic divides by was formed from raw
  moments, so `E[x²] − E[x]²` lost the columns' level digits: off by 1.2e-5
  of itself at a level of 1e5 and NaN at 1e8, where the test then flagged
  nothing. It is now computed on the span centred at its means and scaled
  by its standard deviations, which is the same number in exact arithmetic
  (the paper's own `ξ_t` form) and is the same double at levels up to 1e12.
  Two verdicts change with it. A pair within rounding of `|ρ| = 1` -- a
  derived or duplicated column -- has no long-run standard deviation and no
  verdict, where the old form's rounding stood in for one; and a span with
  one far outlier gets the verdict the formula gives, a flag, where the old
  form cancelled to nothing (docs/REGIMES.md §4 on the delta method's heavy
  tails).
- **A feature or target that stops moving keeps the fit it had.** A
  running mean given one value row after row stopped a few rounding steps
  short of it, once its step rounded to nothing. Every variance and
  covariance centred on that mean then settled on the gap instead of
  decaying, and a model that divides one by the other read two rounding
  artefacts. A lasso's slope on a feature held at a level of 1e8 went from
  0.5 to -4.7e3 within 40 halflives. `sgd` and `kalman` predicted
  differently at each level the feature sat at, by up to 0.12. `marginal`
  gave a held target a correlation of -0.06 with a moving feature, where it
  goes to zero, and its bins' split gain read 0.45. Every running mean is
  now carried as two doubles, so no part of a step is rounded off, and the
  fits stay within a rounding step of the level of the fit at 0.5: they keep
  their slopes for 150 halflives at levels from 0 to 1e12, and with no decay. This covers `ew_cov`,
  `ew_ridge`, `lasso`, `robust`, `kalman`, `sgd`, `marginal` (pairs, lags
  and bins), `deco`, `bocpd`, `ew_class`, `hmm` and `emit_autocorr`.
- **A windowed fit no longer standardizes a feature by rounding.** A
  feature that holds one value over every row inside a `window` has no
  spread there, and the fit now says so exactly: its variance, covariances
  and covariance with the target are zero, so a lasso or a standardized
  ridge drops it and a plain ridge gives it a slope of zero. The window's
  subtraction left a remainder instead, which grows with the feature's
  level and with the rows since the window's edge, and which a lasso at a
  penalty of zero divided by itself: predictions of 1e55 where the fit was
  -1.0. A feature counts as held when every row inside the window carried
  its value, under any window and halflife. `ew_cov`'s and `ew_class`'s own
  windows read it the same way: a held feature has a variance of 0 and a
  null correlation there, where it read noise.
- **A windowed `marginal` pair reports a feature or target held over the
  window as having no spread.** Its variance and covariance are zero, its
  mean is the value, its correlation is null, and a held target has a
  slope of zero. The window's subtraction left a remainder, which `beta`
  divided by itself.
- **A lasso's `lam_selected` under a `window` is chosen on the errors
  inside it.** Four things had it read others: the window's snapshot took
  the selection after the row's own error, with its weight aged twice; the
  choice read the window as it stood a row earlier; a row that did not
  score the target left the choice from an older window standing; and the
  window aged by the model's halflife where `select_halflife` differs. A
  window with no scored row of the target leaves the last choice standing.
- **The PyPI page's links to other files work.** PyPI shows the README,
  where a relative link such as `docs/PLAN.md` resolved against pypi.org
  and was a 404; only in-page links worked. The release workflow now
  rewrites the README's 76 relative links to GitHub at the release's tag
  before it builds the packages (`scripts/pypi_readme.py`), and the README
  in the repository keeps its relative links. PyPI never changes a
  published description, so 0.10.0's page stays as it was; the fix shows
  from the next release.
- **`label_delay` keeps chunk invariance (hard rule 3).** The clock a
  stream's held rows cover was a running sum within a chunk and a fresh sum
  at each chunk's start, which round differently, so `settled_frac` could
  differ in its last bit between one chunk and several, and a
  `min_settled_frac` at that value could withhold a prediction in one
  chunking and not the other. The stream now keeps that clock per model in
  its state. A single-chunk run's numbers do not change; a run fed in
  chunks now gives them too.
- **A duration past 292 years is refused, naming the parameter.** A
  `pl.duration` that long wrapped silently, so 585 years was kept as
  `384ns`, and a `timedelta` that long raised an `OverflowError` that
  named nothing. Both now read `spec "m": halflife is longer than 292
  years, the most a clock can hold`, as the text form always did.
- **A space after a duration's sign is refused.** `"+ 5m"` was accepted,
  and named a grid's field `@h+ 5m`; polars refuses it too.
- **`lasso`'s docstring says what its coordinate descent reads.** `c_i` is
  each feature's covariance with the target over the feature's standard
  deviation, not a correlation; an elastic net's predictions do not scale
  with the target, since its ridge part is added to a correlation; and the
  selection's errors count the rows the target's `min_periods` still
  withholds from the output.
- **`sgd`'s docstring gave the intercept an `l2` it does not get.** The
  update equations and the `l2` entry now say the ridge is on the slopes
  only, as the code has always done.
- **`marginal`'s docs no longer promise the bins' warm-up replay to the
  bit in every case.** A row of weight zero inside the warm-up is held as
  its decay alone, folded into the next held row, and a product of decays
  rounds differently from the decays one at a time: the histogram then
  agrees with one built from the edges given up front to about 1e-15 of
  the data's scale, as the design doc has always said.
- **The Arrow output's docs no longer say duckdb reads it directly.**
  `fit_predict_arrow`'s docstring and the type stub named duckdb among
  its direct readers. duckdb 1.5.5 refuses the struct and takes it
  through `pl.Series(s)`, as the README already said.

### Changed

- **The ridge and lasso window snapshots are `k + T` doubles smaller.** A
  snapshot cloned the means' low parts, which the window's subtraction
  never reads; a ring near its budget thins or refuses a little later than
  it did in 0.10.0 + task 130.
- **Finding a spec's columns no longer takes time quadratic in their
  number.** Seven lookups by column name scanned every column. At 10,000
  features they took about 480 ms of an 800 ms call, and now take none
  that shows (docs/PERFORMANCE.md §24).
- **`marginal`'s bins take a third more memory, and the 256 MiB check
  counts what they take.** Each bin carries its mean as a pair now, four
  values where 0.10.0 kept three (see "A feature or target that stops
  moving keeps the fit it had", above), and the check had gone on counting
  three. It counts from the types now: every value a bin keeps, and a held
  warm-up target at its real sixteen bytes rather than eight. So a spec
  0.10.0 built can now be refused: one whose histogram needs more than
  256 MiB at four values a bin, or whose warm-up hold does once its targets
  are counted in full. Each limit is per group, and per halflife of a grid,
  as it always was; the docs now say so, and that the last warm-up row
  holds both at once.
- **A window's snapshots are counted in full against `window_budget`.**
  `ewridge`'s, `lasso`'s and `marginal`'s hold a little more than 0.10.0's,
  the means' low parts and each target's count of learned rows, and the
  budget now counts it, so a ring near its limit thins or refuses a little
  sooner than it would have.
- **`marginal`'s row takes 7–50% less time, every number the same to the
  bit.** Its pair, lag and bin updates are each one loop over slices now,
  shared with the sharded path. With six lags at nine targets a row takes
  48% less time, and with the moments alone 38% less (docs/PERFORMANCE.md
  §25).
- **`marginal`'s bins cost 2.6 times less at nine targets.** Each
  feature's bin is found once per row rather than once per target, and
  every number is the same to the bit. One target's bins cost a fifth
  less too (docs/PERFORMANCE.md §22).
- **Outputs differ from 0.10.0 in their last bits** wherever a running
  mean is taken, since the means are carried as pairs now (see "A feature
  or target that stops moving keeps the fit it had", above). On the release
  comparison that is 21 of its 30 specs and 130 of its 291 fields, by a
  median of 3e-16 of the value and at most 1.4e-14 (`bocpd`'s `p_change`;
  measured again on 2026-09-26, after tasks 102 and 103). The diagonal accumulator behind `sgd`, `kalman`,
  `deco` and `corrchange` takes 6.0, 10.7 and 24 ns a row at 4, 16 and 64
  slots where it took 5.2, 6.3 and 15.5, so `sgd` steps about 16% slower at
  16 features; `ew_ridge` and `ew_cov` are unchanged.
- **State schema 17.** The cross accumulator's own means (17, above). A
  stream with a `label_delay` keeps, per model, the
  clock its held rows cover (15). A model with a window keeps, per slot of
  its accumulators, the value the slot has held since it last changed and
  the learned row that started that run, for the window to read; a model
  without one keeps a flag saying it keeps none; every
  running mean keeps what its double leaves out; and `kmeans` and `micro`
  keep each feature's long-run reference for the metric's floor; and
  `marginal` keeps its `cross_lags` (16). States saved by 0.10.0
  (schema 14) still load. The clock is rebuilt as 0.10.0 did at a chunk
  boundary, the runs start at the next row, and a mean starts as the
  double it was saved as, and a `marginal` keeps its cross terms at every
  lag.
- **`holt` reports null coefficients for a target not yet observed.** It
  reported `[0, 0]`, a level no row had given, where every other model's
  `coef` is null before it has anything to report.

## [0.10.0] — 2026-09-24

### Added

- **A temporal clock, with its parameters as durations (`docs/PLAN.md` task
  88).** A `Datetime`, `Date` or `Duration` column can now be the clock, and
  every parameter measured in clock units -- `halflife`, `max_dclock`,
  `min_backwards_jump`, `session_gap`, `label_delay`, and a model's
  `window`, `solve_every` and own halflives -- is then a duration, written
  as `pl.duration(minutes=10)`, a `timedelta`, or polars' duration text
  `"10m"`. The spec keeps the text, which the command line's TOML takes
  too. The clock is read in its own integer nanoseconds, and the gap
  between rows is taken in integers before it becomes seconds, so the same
  instants stored in milliseconds, microseconds or nanoseconds give the
  same numbers to the bit, a nanosecond timestamp keeps its nanoseconds
  whatever the stream's age, and a zone-aware column is read as its UTC
  instants. A clock must lie between the years 1677 and 2262.
  A numeric clock is unchanged. `po.prep.embargo`'s `delay` and
  `po.eval.rolling_metrics`' `window` take durations the same way.

### Changed

- **A clock parameter of the wrong kind is refused, naming the column, the
  parameter and the fix.** A plain number on a temporal clock, which would
  silently take the column's storage unit; a duration on a numeric clock; a
  spec that mixes the two; a rate per clock unit (`lam`, `kalman`'s `q`) on
  a temporal clock; a `Time` column as the clock; and a duration finer than
  the clock can act on, such as `max_dclock="12h"` on a `Date` clock.
  Before, every temporal clock was refused.
- **A string given for a clock parameter is read as a duration**, so a bad
  one is a `ValueError` naming what is wrong with it (`halflife "10" is not
  a duration: 10 has no unit`) where it was a `TypeError` about its type.
- **A state file whose specs carry a duration is envelope version 3.** Every
  other file is still version 2, byte for byte, so a build from before
  durations reads it, and refuses a file with a duration by its version.
- **State schema 14.** The clock state keeps its previous row's value in the
  form the source had it, a number or a temporal clock's nanoseconds, so the
  gap between two instants is taken in integers. States saved by 0.9.x do
  not load (`MIN_SCHEMA_VERSION` is 14, the pre-1.0 policy).

### Fixed

- **The guides are rewritten to `docs/WRITING.md`, and the false claims the
  rewrite found are corrected against the code (`docs/PLAN.md` task 90).**
  Twelve documents: the eight guides under `docs/`, the documents index,
  `CONTRIBUTING.md`, `SECURITY.md` and `llms.txt`. Each keeps every number,
  name, link, ID and section number another file cites. The corrections
  that change what a reader would do:
  - `docs/REGIMES.md`'s `corrchange` tables predated the S3 fix of
    2026-09-19, and are measured again: a shared-scale t5's size of .075 is
    now .045, and both readings of the paper's distribution land within
    0.011 of its table. Its `hmm` recovery ran on streams that never
    switched regime, and now says so.
  - `docs/RUNNER.md` credited the command line with 0.95 and 1.41 GB of
    memory, which were the removed `po.run`'s.
  - `docs/STATE-WORKFLOW.md` said `load_state` accepts a `ModelBank`, which
    raises a `TypeError`.
  - `docs/OUTPUTS.md` named a halflife grid's suffix `__hl` where it is
    `@h`.
  - `docs/PERFORMANCE.md`'s headline read 2.8× where its own table gives
    2.4×, and it showed `hmm` with `covariance="diag"`, which is refused.
  - The README's chunk-size figure is now the one `docs/PERFORMANCE.md` §20
    measured, and it says `coef` lands on each group's last row in a chunk.
- **`kalman` is held to river's `BayesianLinearRegression` again.** The test
  was deleted in `509c6cf` with nothing in its message, while
  `docs/TESTING.md`'s T-R2 went on citing it. It passes unchanged, and is
  restored.
- **`scripts/regime_experiments.py all` runs to the end again.** Its `epps`
  step had stopped the run since a rename on 2026-09-07, and its printed
  conclusions now match the measured document.
- **The command line's `--no-output` help** says a run needs `save_state`
  or `closed_groups`, which is what the runner checks.

## [0.9.1] — 2026-09-21

### Fixed

- **The `support_coef` warning no longer fires on a fit the model is itself
  withholding.** It is raised only on a row whose prediction the gates let
  through, so the first solve of a spec — one row against `k` slopes,
  under-determined by construction, and a warning that cannot be retracted —
  no longer produces a message the next row contradicts. Found on the
  shipped 0.9.0 wheel: an ordinary two-feature fit warned at `n_eff = 1.00`
  ("0.27 data and 0.73 ridge") and read `support_coef = 1.00` from row 2 to
  the end of the stream. A genuinely undetermined design still warns, once,
  as before — including a spec frozen on a one-row solve, where the warning
  is correct.
- **The two clock assertions in `tests/test_frame.py` accept either
  exception.** py-polars 1.x wraps an exception raised inside a Python IO
  source as its own `ComputeError`; 2.0.0rc2 — published hours after 0.9.0
  was cut — lets it through unwrapped as the bank's `ValueError`. Both are
  right for their version, so the tests assert the one the installed polars
  has rather than pinning 1.x, which is what the advisory next-major leg
  reported red on. No library code changed by this one.

## [0.9.0] — 2026-09-21

### Added

- **Not using a model before it is ready, stated as intent
  (`docs/WARMUP-AND-CONVERGENCE.md`).** Two gates, neither a number that
  needs a formula in the user's head. `min_settled_frac` withholds
  predictions until the decay window has filled this far toward steady
  state, `settled_frac = 1 − 2^(−T/h)` with `T` the decay time the models
  have seen -- `0.5` is one halflife whatever the row rate. Off by default:
  under a stationary process a mean-form fit is unbiased from its first
  row, so what it guards is a history that does not represent the process,
  which only the user can judge. `max_error_inflation` withholds while the
  estimation error is expected to inflate a prediction's error over the
  noise floor by more than this ratio, `sqrt(1 + edf / n_kish)` -- the
  effective degrees of freedom the solve used over Kish's effective sample
  size. Default `sqrt(2)`: the estimation variance no larger than the noise.
  It tracks the model, so adding a feature moves the gate, and reads Kish's
  `n` rather than the weight, so uneven weights withhold for longer. Every
  row now says how settled its stream is (`settled_frac`) and why its
  predictions are null (`withheld_reason`, a categorical), and on `coef`'s
  rows `ewridge` reports each coefficient's data share (`support_coef`,
  `1 − ridge·(S⁻¹)_jj`: a duplicated pair reads 0.5 each). Opt-in,
  `emit_error_inflation` gives the same ratio for each row's own features,
  the row's leverage against the factor its fit came from, so a row leaning
  on a direction the data never showed reads large. `summary()` carries the
  same statistics per group, and a `ReadinessWarning` is raised once per
  (spec, group) for a coefficient more ridge than data, and for a noise gate
  the stream has settled below, with the way out. Measured against the
  identities the theory predicts: the gate's ratio tracks the observed
  out-of-sample error within 2% down to `n_kish ≈ 2.3` coefficients; the
  per-row form is conservative (10% high at 12, 54% high at 2.3 -- what an
  exact `G₂` would buy).

### Changed

- **`ewridge`'s `min_periods` defaults to 0**: the noise gate is its
  readiness gate, and the `k + 1` rows its first solve needs are the
  model's own floor, not a setting. An explicit `min_periods` still floors.
  On unit weights `sqrt(2)` opens where `k + 1` did, so the first prediction
  is on the same row; under a heavy row weight it opens later, as it should.
  Every other model keeps `min_periods` and its default. States saved by
  0.8.x do not load (schema 13).
- **One clock check instead of two, and it reads `max_dclock`.** A backwards
  clock jump smaller than `min_backwards_jump` is refused as out-of-order
  rows whatever `on_clock_reset` says, and the bank is untouched. It
  defaults to `max_dclock`: adjacent rows are never further apart than that
  and a session is longer, so a jump back by less is a late row, not a
  boundary. A jump of at least that much takes the policy. `0` switches it
  off, and it is off by default under an infinite `max_dclock`, which gives
  it nothing to compare against. Measured on one-second ticks under a
  five-minute cap: a row thirty seconds late and one four minutes late are
  refused, where the old typical-step rule accepted both silently, and a
  real day boundary is accepted. States saved by 0.8.x do not load (schema
  12: the clock state no longer carries the removed rules' fields; the
  pre-1.0 policy).

### Removed

- **`min_session_clock`** and the frequency rule behind it, which measured
  the span between two backwards jumps against a "session length" that no
  parameter carries. Its default of `max_dclock` caught nothing (0 of 2,965
  jumps in a reordered file), and 0.8.1's default of the halflife refused
  every intraday stream whose sessions were shorter than the model's
  memory, which is the normal case. Session length was never the question;
  only the size of the jump is.
- **`backwards_jitter_ratio`** and the typical-step estimate behind it,
  which compared a jump to an exponentially weighted mean of recent forward
  steps. That mean never exceeds `max_dclock`, so the rule could not refuse
  anything the cap does not, while costing two persisted fields, a decay
  constant and a warmup during which it was silent. Set `min_backwards_jump`
  instead, in clock units.

## [0.8.1] — tagged 2026-09-20, never published

### Changed

- **`min_session_clock` now defaults to the larger of `max_dclock` and the
  halflife** (a `lam` read as the halflife it is), where it defaulted to
  `max_dclock` alone. That bound -- a session shorter than one adjacency gap
  is not a session -- put a row-scale number on a session-scale quantity.
  Measured against a query engine's block reordering of an ordered file
  (DuckDB with `preserve_insertion_order = false`), `max_dclock = 10` caught
  none of 2,965 backwards jumps whose spans ran from 71 to 2.5e6 clock
  units, and the bank fitted the shuffled rows silently; the halflife
  refused at the seventh. Never weaker than before, since `max_dclock` still
  sets the floor, and now on for a `max_dclock = inf` spec with a finite
  halflife, where it was off. A stream whose genuine sessions are shorter
  than its halflife should declare them with a `session` column, which
  clears the inferred session and is the intended way to state a boundary.

## [0.8.0] — 2026-09-19

### Added

- **Obviously out-of-order rows are refused by default, whatever
  `on_clock_reset` says.** Two checks on the clock, each disabled with `0`,
  each named in the error together with the key that turns it off:
  `backwards_jitter_ratio` (default `1.0`) refuses a backwards step no larger
  than that many typical forward steps -- a transposed pair, a row one tick
  late, two sources never merged -- on its first occurrence;
  `min_session_clock` (default
  `max_dclock`, off when that is `inf`) refuses a second backwards jump
  closer than that to the previous one, a "session" too short to be one. A
  single backwards jump that then holds is still a session boundary and
  takes the policy as before. The refusal is chunk-level through the
  existing pre-scan, so the bank is untouched. Both need `clock`, and both
  guard learning only: `predict` scores a row before the last learned clock
  as the policy says, as it always did. This is a behaviour change for
  streams that fed such rows under `"max"`, `"zero"` or `"reset_state"`,
  which absorbed them silently; `"error"` streams see no change.

The review of 2026-09-18 (`docs/REVIEW-2026-09-18.md`: every file in the
repository read, each finding reproduced by the test that now pins it) found
three defects that returned silently wrong numbers, and a set of crashes and
lost guards. All are fixed here. Numbers move for `corrchange`, for
`huber`/`quantile` on data with a level, for `ew_ridge` through the origin
with a prior, and for `kmeans` where a far row sat in the seed buffer; the
state schema is 11.

### Fixed

- **`corrchange`'s monitor statistic depended on the columns' units.** The
  delta-method gradient of `ρ` with respect to the two variances carried
  `σ²` where it needed `σ³`, so the long-run variance of the estimate scaled
  with the data: on `(x, 100·y)` the size test read 0 flags in 200 where
  5 % is nominal. The gradient is now `[−½σ_xy/(σ_x³σ_y), −½σ_xy/(σ_xσ_y³),
  1/(σ_xσ_y)]`, and the statistic is free of the units to 1e-9 (S3).
- **`huber` and `quantile` lost the fit on data with a level.** The robust
  models kept raw cross-moments `E[z·y]` beside a centred covariance, and at
  a level of 1e8 the slopes were rounding noise (a quantile slope of 1.000
  for 2.032). The cross-moments are now centred, `E[(z − m)(y − ȳ)]` in
  Welford form, with the intercept solved out; a level of 1e8 costs the fit
  nothing (S2).
- **`ew_ridge` dropped `coef_prior` in the standardized solve through the
  origin.** With `standardize = true` and `add_intercept = false` the prior
  never entered the right-hand side: `ridge = 1e12` landed on zero, not on
  the prior, and a moderate ridge fit the same with a prior as without. It
  enters as `ridge · c0 · s`, the prior in standardized units (B2).
- **A NaN passed the core validators of `sgd`, `kalman` and `rls`.** Each
  bound tested `v <= 0` or `v < 0`, which a NaN passes: a NaN
  `clip_gradient` panicked in `f64::clamp` on the first learned row, a NaN
  `obs_var` made `kalman` predict its prior for the life of the stream with
  no error, and a NaN entry in `rls`'s `coef_prior` never left the QR state.
  Every such field is refused by name, from TOML and from hand-written JSON
  as the Python builders already did (B4).
- **`kmeans`: a far row in the seed buffer set a cluster radius to ∞.**
  Seeding marks rows far by the buffer's own cut, and the first split-merge
  check folded that pool at a cut of ∞ before any cluster had a trusted
  radius, after which the typical radius was ∞ or NaN. The pool is skipped
  while there is no cut to place it at (B5).
- **A windowed `ew_cov` without lags did not round-trip in the compact
  encoding.** Two `skip_serializing_if` fields, one of them not last, in a
  positional encoding: the window decoded into the lag slot. `ew_cov` writes
  its lag slot as `nil` (B6). A window snapshot's Kish sum is now its last
  field for the same rule; no model wrote a snapshot without one, so nothing
  observed changes there (B7).
- **Every model's `restore`, and the stream's, check the state's shape
  against its cfg.** `rls`, `robust`, `pa`, `ftrl`, `lasso`'s selection
  fields, `deco`, `ew_cov`, `rcov`, `corrchange`, `marginal`, `ew_class`,
  `hmm`, `holt`, `bocpd`, `seqtest`, `kmeans` and `micro` loaded a state
  whose vectors had the wrong length and panicked on the first row; the
  stream copied its per-instance diagnostics with only their outer length
  checked, replayed waiting rows of any width, and never compared a
  restored model's width with the spec's. All of it is refused as an
  invalid state, as `ew_ridge`, `sgd` and `kalman` already did, and the
  bit-flip fuzz now runs `fit_predict` on every state that loads (B3).
- **The sign hit rate ages on an excluded zero target.** Under a non-binary
  loss a finite `y == 0` is not scored (it has no sign), but it now ages the
  hit weight like any other row; before, the hit rate ran on a different
  clock from `ic` and `r2` on a stream with exact zeros (S1).
- **`ew_cov`'s lag-correlation reads `None` until a pair of the configured
  lag exists.** For `lag >= 2` the accessor returned `Some(0.0)` for the
  first `lag - 1` rows, before any lagged pair had been seen (D1).
- **A windowed `marginal` or `ew_class` reports `n_eff` as exactly 0 once a
  gap empties the window**, matching its pairs, rather than the rounding
  crumb the truncating subtraction left (S4).
- **An integer column used as both `session` and `group` is ordered
  numerically under `group_close = "monotone"`.** It was read as text, so a
  numerically sorted key spanning single and double digits was refused at
  "10 after 9".
- **`hmm`: a row whose state densities are all non-finite ages the whole
  filter, not just `n_eff`.** Such a row now decays the states and the
  transition counts like a zero-weight row instead of advancing `n_eff`
  alone; it is rare (every state's density must underflow at once).

### Performance

- **The windowed models build their per-row snapshot only when the window
  keeps it.** `ew_ridge`, `ew_cov`, `lasso`, `marginal` and `ew_class` built
  an O(k²) snapshot on every row and dropped all but one in `window_every`;
  it is now formed inside the store, so the discarded ones are never built.
  No output changes (P1).
- **`hmm`'s `full` covariance shape caches its per-state factorization**, as
  `ew_class` does, so a `learn = false` scorer factorizes each state once
  rather than on every row. Output is bit-identical.
- **`refresh_time` clones a group key only when the group is first seen**, not
  on every row.

### Changed

- **State schema 11.** `huber`/`quantile` keep centred cross-moments,
  `ew_cov` writes its lag slot unconditionally, and a window snapshot's
  Kish sum is its last field. States saved by 0.7.x do not load
  (`MIN_SCHEMA_VERSION` is 11, the pre-1.0 policy).

## [0.7.4] — 2026-09-18

A patch: `fit(lf)` reads its plan once and skips the deprecated JSON scan
where nothing in the plan can match, 2.3× faster on a small fit. No model
returns a different number than it did in 0.7.3, the state schema is
unchanged, and no spec changed. The review before this tag found no live
defect; one latent blind path — an empty `explain` text would have been read
as "no markers" and skipped a real hazard, though polars never produces one
— is closed and pinned, and the join-variant test now covers `right`, `full`,
`join_asof` and `join_where` as the code comment already claimed.

### Changed

- **A plan is read once per run, and the deprecated JSON scan is skipped when
  nothing in it can be a hazard.** `fit(lf)` inspected the plan twice: once
  through `explain` for `ConsumedSourceWarning`, and once through
  `serialize(format="json")` for `OrderNotGuaranteedWarning`. The `explain`
  text is now read once and handed to both, and it is read *first* as a
  filter — a plan whose text holds no `JOIN`, `AGGREGATE` or `UNIQUE` cannot
  contain a node the order walk reports, so the JSON is never touched.

  Measured on a 100-row fit with a typical `halflife` spec: **0.382 ms →
  0.164 ms**, the fixed plan overhead falling from +0.280 ms to +0.060 ms
  (4.7×). Sharing the text is what makes this a saving rather than a wash —
  reading `explain` twice would cost more than the JSON scan it avoids on a
  small plan. On a 200-column schema the JSON path alone was 2.13 ms, of which
  the walk, not the serialization, was 1.28 ms.

  The stronger reason is durability, not speed: `serialize(format="json")` is
  deprecated in polars, and most plans now never reach it.

  The filter can only make the check cheaper, never blinder. A plan that
  cannot be explained falls through to the JSON path rather than being
  skipped, and `_HAZARD_TAGS` — the one table both the filter and the walk
  read — is guarded by a test that fails if the walk ever reports a tag the
  table omits, since such a drift would silently stop warning. Checked across
  every join variant (inner, left, right, full, semi, anti, cross),
  `group_by` and `unique`: each carries its marker, and a plan with no hazard
  carries none.

  **No regression preceded this.** Bisected across `v0.7.0`–`v0.7.3` by
  running each tag's Python package against one compiled extension:
  `fit(LazyFrame)` was 0.371, 0.381, 0.376, 0.382 ms — ~3% drift, inside
  noise — and `fit(DataFrame)` flat at 0.102 ms throughout. `ModelBank.fit`
  did not exist before 0.7.0, so there is nothing older to compare. What is
  real is structural and has been true since `fit` was introduced: the plan
  inspection is a fixed ~0.27 ms against ~0.10 ms of fitting, so on small
  inputs `fit(lf)` has always cost several times `fit(df)`. That is the cost
  this change removes.

## [0.7.3] — 2026-09-18

A patch: the spent-stream guard reads polars 2.0's plan spelling as well as
1.x's. No model returns a different number than it did in 0.7.2, the state
schema is unchanged, and no spec changed — one string match widens.

### Fixed

- **`ConsumedSourceWarning`'s discriminator missed this package's own plan
  form on polars 2.0.** py-polars 2.0 renders an IO source that was given an
  `explain_name` as `PYTHON[<name>] SCAN` rather than `PYTHON SCAN`, and
  `_explain_kwargs` names our plan form `polars-online` — passed only where
  the signature accepts it, so 2.0 gets the name and 1.x does not. The check
  tested for the literal `"PYTHON SCAN"`, so on 2.0 it stopped recognising our
  own plan, and `release.yml`'s advisory next-major leg failed the assertion
  that documents why the marker alone is not the discriminator (1 failed,
  2,660 passed, on 2.0.0-rc.1).

  **What was never affected**, measured on 2.0.0-rc.1 rather than assumed:
  `pl.scan_arrow_c_stream` is *not* named by polars — neither over a polars
  frame nor over a DuckDB relation — so both still read `PYTHON SCAN`, and a
  second `fit` over a spent DuckDB stream still raised
  `ConsumedSourceWarning` there. The defect never reached the hazard the
  guard exists for; it was confined to our own plan form, which is reusable
  in any case. No user could meet it either: 2.0.0 final is not on PyPI
  (latest 1.44.2, with 2.0.0rc1 the only 2.x), and installers decline
  prereleases, so `polars>=1.34.0,<3` resolves to 1.44.2. The advisory leg
  did exactly what it exists for — catching a break before the major ships.

  The pattern now matches `PYTHON(\[...\])?\s+SCAN`, so 1.x and 2.0 behave the
  same rather than quietly differently; on 1.44.2 the answers are unchanged
  where they were already right. Both spellings are pinned as literal text, so
  they hold with no 2.0 install, alongside three shapes that must *not* match
  — an in-memory frame, a parquet scan, and a bare `SCAN []` — because the
  risk in widening this pattern is that it starts matching anything with
  `SCAN` in it, and would then warn on exactly the reusable sources the guard
  exists to leave alone.

## [0.7.2] — 2026-09-18

A patch: `ModelBank.fit` stops warning about a row order that cannot change
what it leaves behind. No model returns a different number than it did in
0.7.1, the state schema is unchanged, and no spec changed. What moves is where
a warning fires, and it fires in strictly fewer places — every case that
warned before still warns, except a fit whose result provably does not depend
on the order.

### Changed

- **`ModelBank.fit` no longer warns about row order where order cannot change
  what it produces.** A fit whose every spec is an accumulator with no decay —
  `ewridge`, `rls`, `huber` or `lasso` at `lam=1.0` — reaches the same
  coefficients whatever order the rows arrived in, because its sums commute.
  Measured over 200 rows, ordered against shuffled: 3.3e-16, 8.9e-16, 6.7e-16
  and 7.8e-16 respectively — **to rounding, never to the bit**, since the sums
  commute mathematically but not in floating point. `fit` returns nothing and
  keeps only the state, so for those specs the order genuinely does not matter
  and `OrderNotGuaranteedWarning` was a false positive.

  The exception is deliberately narrow, and the measurements are why. It does
  **not** extend to `fit_predict_batches` or `lf.online.fit_predict` over the
  very same specs: `pred` is out-of-sample by construction, so row *i* is
  predicted from the rows before it and reordering moves every prediction —
  1.33 on the same rows whose coefficients agreed to 3.3e-16. Nor does it
  extend to any model whose update does not commute, which is every other one:
  with no decay at all, `sgd` moves 5.9e-03, `pa` 5.1e-02, `ftrl` 3.3e-02 and
  `quantile` 2.8e-03. "No halflife" is not on its own a reason to expect order
  not to matter.

  Each disqualifying option was measured rather than assumed: `window` 8.3e-03
  (and it lives *inside* the nested `model` dict for `ewridge` and `lasso`, so
  a top-level check would miss it), `gram_block_rows` 6.3e-04 — which row sits
  in the pending block when a solve fires depends on arrival order —
  `label_delay` 4.3e-04, and `drift_action="reset"` **8.9e-01**, the largest of
  all. That last one read as harmless at 3.3e-16 until the fixture actually
  made drift fire: a green result from a code path that never executed is not
  evidence, and it is now denied on measurement. Options whose path could not
  be made to fire at all — `session`/`session_gap`, `ridge_decay`,
  `long_halflife`/`session_shrink` — are denied as unproven rather than
  promoted. A spec key the check does not recognise counts as unsafe, so an
  option added later cannot quietly become exempt.

## [0.7.1] — 2026-09-18

A patch: a plan that read a spent Arrow stream is reported now, rather than
passing for a fit that learned nothing. No model returns a different number
than it did in 0.7.0, the state schema is unchanged, and no spec changed —
`ConsumedSourceWarning` is a diagnostic over what a bank already did, and the
only public name this release adds.

### Fixed

- **A plan that read a spent Arrow stream no longer passes for a fit.** An
  Arrow C stream is consumed once — the PyCapsule specification says a capsule
  "can only be consumed once" — so a `LazyFrame` from
  `pl.scan_arrow_c_stream(...)` over a DuckDB relation or a pyarrow reader
  gives its rows the first time it is collected and nothing every time after,
  silently, with no error from polars (measured: 1,000 rows, then 0). A bank
  fed that plan twice learned from every row and then from none, and the
  second run left a state that looked finished and was empty.
  `ModelBank.fit`, `ModelBank.fit_predict_batches` and `lf.online.fit_predict`
  now raise `ConsumedSourceWarning` when a plan whose source is a Python scan
  delivers no rows at all, naming the call, the fix (rebuild the plan per run)
  and how to silence it. The *pair* is the discriminator, not either half:
  re-collecting a `scan_parquet` is legitimate, and this package's own plan
  form carries the same `PYTHON SCAN` marker while being perfectly reusable,
  so neither can trip it — nor can an empty in-memory frame, which stays an
  ordinary run. It warns rather than raises because an empty query is not a
  mistake, and a `head(0)` pushed into the scan is excluded for the same
  reason. The check reads `explain`, which does not execute the plan and so
  cannot consume the stream it exists to protect.

### Changed

- **`duckdb` joins the `dev` dependency group**, which turned three claims in
  `docs/ARROW-SOURCES.md` from recalled into measured — and two of them were
  wrong. Its DuckDB recipe did not run: `record_batch` is not a method on
  duckdb 1.5.5, and a relation resolves an unknown attribute as a column name,
  so it raised `AttributeError: This relation does not contain a column by the
  name of 'record_batch'`; the surviving spellings (`fetch_record_batch`,
  `to_arrow_reader`, `rel.pl()`) all need pyarrow, so the recipe is now
  `pl.scan_arrow_c_stream(rel)`, which needs neither and streams. Its §3 cited
  DuckDB issue #17084 for a relation's `__arrow_c_stream__` working only once
  and built a decision on that precedent; on 1.5.5 both calls succeed, so the
  precedent is gone — what survives is that the captured *stream* is
  single-use while the relation is not. And its comparison table claimed
  memory "O(state), independent of stream length" end to end, which the
  measurements do not earn (106 MB at 1M rows and 271 MB at 4M with no bank
  attached at all). The package's own dependencies are unchanged: it still
  requires only `polars`, and every duckdb test is `importorskip`ed, so none
  of this is needed to run the suite.

## [0.7.0] — 2026-09-17

### Documentation

- **Every document reads as the code stands.** A sweep for what tasks 83, 85
  and 86 and the 0.7.0 release had left behind: `docs/PLAN.md` §6 described
  the expression plugin as shipping and is now the record of its removal and
  the reason; `docs/STATE-WORKFLOW.md` presented `po.run` as a live surface in
  its four-step guide, its table and its rules, and now carries a dated note
  with the CLI and `ModelBank.fit(lf)` in its place; `docs/PERFORMANCE.md`'s
  runner and memory sections say what their `po.run` and expression rows now
  are; `runner.rs`'s doc comments no longer describe a Python caller; the
  testing ledger's runner row cites the tests that exist rather than the
  deleted `test_runner.py`; the extending guide no longer cites a deleted
  helper; the version-pin examples say `~=0.7.0`; and CLAUDE.md's layout
  calls the bank what it is. The ledgers -- this file, the enhancement and
  improvement lists, the phrasing and review logs -- keep their history.
- **The runner guide's shell examples are executed, not asserted.** Its
  Python block became a command-line invocation when the runner left Python
  (task 83), which left the guide with no runnable examples at all while the
  README's every Python block runs. The harness now collects ```sh blocks
  from that guide -- and only that guide, since the README's are `pip
  install`, `uv sync` and the development commands -- and runs each line
  against the built `online` binary, in a directory holding the files the
  fixture writes, with the binary on `PATH` so a block runs exactly as
  printed.
  The first run found three false claims in the guide, all now fixed rather
  than worked around: the `--resume` examples read a state saved from a
  *different* spec than the config declared, so they could not have loaded;
  the sidecar example borrowed a config with no `group_close`, which the
  binary correctly refuses; and the state-vocabulary paragraph, the
  parallelism note, the chunk-size note and the version floor all still cited
  the removed Python entry point. The seven-line montage of invocations is
  now separate blocks, each self-contained, because an example that cannot
  run on its own cannot be checked.


- **How to tune memory with Polars' own settings**, in the README. The
  read-ahead is what grows, not the bank: the streaming engine prefetches row
  groups ahead of whatever consumes them, sized from the thread count, and a
  local disk needs none of it while a bank is the bottleneck. Three variables
  move it, and the section says which, what they measure, and what not to
  carry across. Measured here on 8M rows by 12 columns in 80 row groups, with
  the allocator's page retention off: a sink goes 1.63 to 1.12 GB and a
  batched bank 1.41 to 1.07 GB. The prefetch is read *per scan*, not once at
  import, so it can be set from Python at any point before the scan that
  should use it -- shell, before-import and after-import all give the same
  number. The reduction depends on how much data a row group holds, so the
  larger figure in `docs/PERFORMANCE.md` (1.86 to 0.51 GB, on 262,000-row
  groups) does not carry to a file with smaller ones.

### Added

- **A plan whose row order is unspecified is warned about before a bank reads
  it.** An online model learns in row order, so the order a plan delivers is
  part of the model -- and `fit(lf)`, `fit_predict_batches(lf)` and
  `lf.online.fit_predict` run the plan through polars' streaming engine, where
  a `join`, `group_by` or `unique` without an order guarantee delivers a
  different stream than `lf.collect()` gives. Measured on 200,000 rows:
  `collect()` kept the input order, `collect_batches()` did not, and
  `maintain_order="left"` made the two agree. So a plan checked by collecting
  it learned something else when fed, silently. Each entry point now inspects
  the plan when it is handed over and raises `OrderNotGuaranteedWarning`,
  naming the node and the fix: `maintain_order="left"` on a join,
  `maintain_order=True` on a `group_by`, a sort after a `unique` (whose flag
  the streaming engine does not honour), or a sort before the bank. A sort
  above the node settles it and is not flagged. Best-effort by design: the
  inspection reads `LazyFrame.serialize(format="json")`, which polars has
  deprecated, and falls silent rather than fail on a plan it cannot read --
  one already holding a bank, for instance. The warning is a `UserWarning`,
  shown by default; the note on each method is the guarantee under it.
- **`ArrowStruct` is exported and documented.** `fit_predict_arrow` returned a
  type a caller could neither import for an annotation nor find in the
  reference; it is `polars_online.ArrowStruct` now.
- **The model bank is Arrow inside, with Polars as an adapter.** The bank no
  longer reads a `DataFrame` or builds a named Series: it reads an
  `ArrowChunk` and returns one Arrow struct array per spec. `fit_predict` and
  `predict` are that pair between the adapter that makes a chunk from a frame
  and the step that names each struct after its spec, so they behave exactly
  as before — same values, same errors, same order.
  The split is by what a decision is *about*. Everything Polars-shaped —
  finding a column by name, refusing a dtype that is not numeric, the cast to
  `Float64`, the cast of a key or a label to text, whether a group key is an
  integer, and the refusals of a temporal clock and of a group column
  `group_close = "monotone"` cannot order — moved into one adapter module.
  Everything model-shaped stayed in the bank, because it holds whoever
  supplies the data: a finite clock, a non-negative weight, a `strict_binary`
  target that is 0 or 1, a hazard above 1, a label among the declared classes.
  Four helpers went away entirely, and `compare_targets` — the one place the
  bank read its *own* output back through Polars — now finds the field in the
  struct's own schema.
  What this opens: a caller holding Arrow arrays can feed the bank with no
  Polars in the process, through `Bank::fit_predict_arrow`. Proven rather than
  claimed, with a chunk built by hand from arrays nothing in Polars ever
  touched.

- **`ModelBank.fit_predict_arrow`**, the output over the Arrow PyCapsule
  interface. `PySeries` reaches py-polars' private `_export`/`_import`, which
  is why this package carries a Polars floor and why that interface promises
  no stability; `__arrow_c_array__` is public and standardised, and any Arrow
  consumer reads it — `pl.Series(obj)`, pyarrow, duckdb. The values are
  `fit_predict`'s exactly: equal dtype, equal length, identical field names,
  identical per-field null counts, and the nested `coef` list equal with nulls
  compared rather than skipped. Exporting hands the buffers to the consumer,
  so a struct exports once and says so if asked twice. The input side still
  arrives as a frame.

- **`ModelBank.fit_predict_batches` takes a `LazyFrame`**, and does the
  chunking itself: the plan is read `chunk_rows` rows at a time (100,000 by
  default) and fed chunk by chunk, so memory is the state plus a chunk however
  long the plan's input. A `DataFrame` is one chunk. An iterator of frames is
  fed as it comes, unchanged. This is the shape the file-to-file runner had,
  without the file.
- **`ModelBank.fit`**, the run whose product is its state: the same pass with
  the output dropped as it comes, so no chunk's result is held and no frame is
  assembled from them. The state it leaves is byte-identical to the one
  `fit_predict_batches` leaves over the same rows. It saves the result, not the
  work -- every row is still predicted before it is learned from, which is what
  makes the fit out-of-sample, and the output columns are still built before
  they are dropped.

### Changed

- **The advisory next-major CI leg is green again.** One test line passed
  `memory_map=False` to `pl.read_ipc`, a keyword polars 2.0 removed, which
  made the `release.yml` "next major" leg red on 2.0.0rc1 from 0.6.0 onward --
  two failures in 2,639, both the same parametrised test. On polars 1.x that
  keyword already defaults to `False`, so it was passing the default
  explicitly and dropping it changes nothing on either version. Verified by
  building the wheel and running the test against a real 2.0.0rc1, not by
  reading the signature. Test-side only: the package never passes
  `memory_map`, so no published wheel was ever affected, and the leg is
  `continue-on-error` by design so it never withheld a release.

- **`predict` refuses a group key that `group_close = "monotone"` cannot
  order, as `fit_predict` does.** The check moved into the chunk adapter with
  the Arrow work, so both calls meet it; before, `predict` alone ran on a float
  key the spec could never have ordered. Pinned by a test either way.
- **A hand-built `ArrowChunk` is validated.** `ArrowChunk::new` refuses a
  column given but not listed in `names` -- it was silently invisible to the
  check that lets a scoring call leave a target out, so the target scored as
  missing -- and a name given twice in the same form, where the first silently
  won. A column supplied in the wrong form, a clock as `Int64Array`, is named
  as such rather than reported "not found" beside a list that includes it.
  `new` takes any name that converts to a `PlSmallStr`, `&str` included, and
  the crate re-exports `PlSmallStr`.
- **`fit_predict_batches` slices a `DataFrame` when `chunk_rows` is given**,
  where it validated the argument and then fed the frame whole.
- **A broken bank refuses a chunk before the chunk is cast.** The Arrow
  adapter had moved the cast ahead of the check, so a bank that could not go
  on reported a column error instead, and did a frame's worth of casting to
  find it. The "not found" message says "the input has columns", one wording
  for a frame and for a hand-built chunk alike.
- **The API snapshot records `ModelBank` signatures, not names alone.** A
  parameter added or a default moved on a method is now a diff in
  `tests/api_surface.txt`, as it already was for the spec builders and the
  frame namespaces; `fit_predict_batches` gaining `chunk_rows` had left no
  trace.

### Removed

- **The expression plugin is gone: `pl.col("y").online.<model>(...)`,
  `po.online`, and `InMemoryExpressionWarning` with it.** It read every row by
  construction -- polars hands a stateful user expression its whole column in
  either engine -- so it was the one surface that could not stream, and it
  warned on every use to say so. Everything it did, the bank and the plan do
  without the warning: features that were expressions become columns computed
  before the call, and `.over(group)` becomes the spec's `group`.
  **What it cost the wheel, measured rather than assumed.** The plugin needed
  `pyo3-polars`'s `derive` feature, which turns on `polars-plan/python`, which
  only `polars-lazy/python` propagates to `polars-mem-engine` -- so `derive`
  was why `lazy` was there too. With the plugin gone, `cargo check -p online-py`
  builds clean without either, and the extension no longer asks pyo3-polars for
  the query engine. `online-polars` still does, for the runner the command line
  uses.
  About thirty tests went with it. They asserted expression-equals-bank, but
  both entry points call the same `Bank::fit_predict` in Rust, so what they
  checked was the plugin's column packing, not any model's arithmetic; each
  model keeps its own bank tests and, for five of them, its numpy oracle.

- **`polars_online.run` is gone; the `online` command line keeps the runner.**
  The runner's Python entry point built its chunk iterator with py-polars and
  handed the frames to Rust, so it duplicated what `ModelBank` and
  `lf.online.fit_predict` already do from Python while dragging the whole
  Polars lazy engine, the parquet, CSV and IPC readers and the sinks into the
  extension module, where no Python path reached them. File-to-file work is
  the `online` binary's (`docs/RUNNER.md`), and in-process work is the bank's.
  Its per-chunk `progress` callback has no command-line equivalent and is
  removed rather than moved; a caller driving `fit_predict_batches` counts
  chunks itself.

## [0.6.0] — 2026-09-16

A minor: many models return a different number than they did in 0.5.1, and
the state schema is 10, so a file written by an earlier release is refused
rather than loaded. Behind it are two full reviews of the library
(`docs/REVIEW-2026-09-12.md`, `docs/REVIEW-2026-09-15.md`), a new reading
for a target that is null on some rows (`target_gaps`), and the whole
Python API reference and the README written again from scratch. Every
entry that moves a number says so.

### Changed

- **A target null on some rows is fitted on its own rows** (`ewridge`,
  `lasso`; docs/PLAN.md task 81). They read the Gram over every row against
  the target's cross-moments over its own, so each slope moved with the
  target's level: `(m_j − m)·ȳ_j / Var(x)` on top of the fit, `m_j` a
  feature's mean over the target's rows. A new parameter, `target_gaps`,
  picks between two readings. `"own_rows"`, the default, is exactly the fit
  of the rows with the target's nulls dropped. `"pairwise"` keeps one Gram
  over every row and centres each target's cross-moments at its own means,
  as pandas' pairwise-complete covariance does. **Numbers change** for every
  `ewridge` and `lasso` stream with a null target. Under `"own_rows"` a null
  target no longer moves its own fit at all, and `n_eff` keeps counting the
  row.
- **`lasso` keeps its cross-moments centred**, as `ewridge` has since the
  code review's N1, so a level on the features and the target costs its path
  nothing. Without gaps its fit is the same to rounding; the arithmetic is
  different, so the last bits are not guaranteed. `ewridge` without gaps is
  unchanged to the bit.
- **`bank.gram()` returns one entry per Gram**, each naming its `targets`,
  and every entry carries `means_by_target`, each target's column means over
  its own rows. Under `"own_rows"` targets missing on different rows have
  Grams of their own, and a closed group writes one row per Gram, with that
  Gram's targets' coefficients and weight. `po.gram.solve`, `lasso_path` and
  `coef_stats` read `means_by_target`, so they reproduce either reading.
- **`po.gram.solve(standardize=True)` and `po.gram.lasso_path` without an
  intercept read raw moments**, as the models have since the code review's
  C8. They scaled centred co-moments against raw cross-moments there, which
  is least squares only when every feature has mean zero.
- **State schema 8; files of schema 6 and 7 no longer load.** While the
  project is pre-1.0, a state saved before this release has to be refit.
- **A spec that sets a knob its switch leaves off is refused**, where it
  was ignored without a word. That covers `drift_action = "reset"`,
  `drift_delta` or `drift_threshold` without `emit_drift`; `average_eta`
  without `emit_averaged`; `resid_autocorr_lag` without `emit_autocorr`;
  `long_halflife` without `session_shrink`; `session_gap` without
  `session`; `on_clock_reset` without `clock`; and `coef_every` on a model
  that reports no coefficients. `session_shrink` is refused beside
  `session_gap = "reset"` or `group_close = "session"`, where the blend
  never ran. `holt` takes `halflife` or `level_halflife`, not both.
- **Feature sets and spec names are checked by name.** A set named twice, a
  column twice in one set, an empty set and `feature_sets = []` are refused,
  and so is a spec named `""`, `"spec"` or `"group"`, which the bank's
  tables use for their own columns. `marginal` refuses `window` with
  `lags`, as `ew_cov` does.
- **Every way into the library checks a spec the same way.**
  `output_fields`, `output_index`, `coef_fields`, the expression plugin and
  a run config's `validate` now fill a spec's defaults and build its models,
  as the bank does. A dict for a model with no target that leaves `targets`
  out is accepted by all of them, and a spec the bank refuses is refused by
  all of them.
- **`add_intercept` no longer moves the warm-up** of `ew_cov`, `kmeans`,
  `micro`, `ew_class` and `holt`, which have no intercept. Their default
  `min_periods` is `k + 1` either way, the value the builders' default
  gave, so only a spec with `add_intercept = False` reports its first row
  one row later.
- **A window costs less per row.** `predict` and `n_eff` read the window's
  weights alone, where they copied the whole O(k²) accumulator on every row.
  At k = 200 a windowed `ewridge` row went from 34.6 to 17.2 µs, and an
  `ew_cov` that emits no statistics from 28.1 to 9.8 µs. Every number is
  the same to the bit.
- **`Kalman::pred_var` takes the row it answers for** (Rust API). It read
  the last row's regressor, which a save drops, so a loaded filter answered
  with the observation noise alone.
- **A window's snapshots have a memory budget** (`ewridge`, `lasso`,
  `ew_cov`, `ew_class`, `marginal`; the code review's P4). The ring grew with
  the window and nothing checked it: at k = 1000 over a 3,600-row window it
  was about 29 GB per instance. A new parameter, `window_budget`, bounds each
  ring in MiB. `{"thin": mib}` drops every other snapshot and doubles the
  spacing, as often as it takes, which can only shorten the window.
  `{"refuse": mib}` stops the ring at the budget and refuses the chunk,
  naming the ring's size and `window_every`. **A window with no budget
  refuses past 256 MiB**, so a run whose ring grew past that, which ran
  before, now stops with that error; `{"refuse": float("inf")}` is no bound.
  The budget is checked as the rows are learned, so a bank refused for it
  has learned part of the chunk: it refuses every later `fit_predict`,
  `predict` and `save`, and is rebuilt from its last save.
- **`fit_predict_batches` drains the closed groups as it goes**, given a
  `closed_groups` path, and writes what it drained when the chunks stop --
  at their end, at a `break`, or at an error (the code review's P5). A
  `ModelBank`'s queue is bounded only by draining it.
- **`holt`'s level and trend are weighted means** (the code review's S29
  and S30). Each is `(λ·W·old + w·new)/(λ·W + w)`, as every accumulator here
  is, so a row at weight `w` counts `w` times and an infinite halflife fits
  the whole history. **Numbers change for every `holt` stream**, weighted or
  not: the gains start at 1 and fall to the textbook's fixed ones as the
  weight saturates, so the first rows follow the series sooner; from there
  the fit is statsmodels' `Holt`. The textbook recursion read a weight only
  as learn-or-not, and at an infinite halflife froze the level at the first
  row. **`trend_halflife=inf` is now the whole history's drift, not a trend
  pinned at zero**, and a plain level with no trend no longer has a
  spelling. A row at the previous row's clock is a second observation the
  level takes in. `lam=1` builds, as `halflife=inf`; it was refused in
  `level_halflife`'s name.
- **`ftrl` keeps its proximal term as a decayed sum** (the code review's
  C24). Under a halflife, decaying `n` inside the square root shrank every
  coefficient toward zero on every row: a constant target of 5 settled at
  2.25 at `halflife=100`. It settles at 4.65 now, `5/(1 + (1 − λ)(β/α +
  l2))`: the penalties stay constants on the sums' scale, a mean-scale ridge
  of `(1 − λ)(β/α + l2)`, and a gap still scales the coefficients by
  `λ^t(d + c)/(λ^t·d + c)`, which the docs state. **Numbers change for every
  `ftrl` stream with a halflife**; without one it is river's to the bit, as
  before.
- **State files are schema 9.** `holt` and `ftrl` carry new state, and a
  schema-8 file is refused by its version (pre-1.0, no loader).
- **Each target's `min_periods` is checked against its own weight** (the
  code review's S2) -- the rows it was present on, inside the window under
  one -- for `ewridge`, `lasso`, `kalman`, `huber`, `quantile` and `holt`.
  It was checked against the shared `n_eff`, the same for every target, so
  a target present on one row in ten passed warm-up on the other targets'
  count. **A sparse target's first prediction comes later**; the emitted
  `n_eff` is the shared weight, as before.
- **`emit_averaged` compares the slots' errors as ratios** (the code
  review's S23): each slot weighs `exp(−eta·(σ²/σ²_best − 1))`, so `eta`
  means the same in any target's units. The weights were
  `exp(−eta·(σ² − σ²_best))`, in the target's units squared, so `eta = 1`
  was an equal-weight mean for a return and the argmin for a price.
  **`pred_<t>__averaged` changes** for every spec that emits it.
- **`inf` is taken where it means something** (the code review's S27):
  `huber_delta` is least squares for `huber` and the squared loss for
  `sgd`, `long_halflife` makes the long run the whole history,
  `select_halflife` selects on the plain mean, `level_halflife` forgets
  nothing (as `halflife` does, the same knob), `pa`'s `c` caps nothing (mode
  `"pa"`), and `average_eta` is `emit_selected`'s argmin, a tie shared. The
  builders refused each, and JSON could not carry it. **Where it means
  nothing it is refused by name**, in `validate` as in the builders:
  `drift_delta` and `drift_threshold` (a detector that never fires),
  `quantile_eps` and `pa`'s `eps` (a model that never learns), `ftrl`'s
  `alpha`, `beta`, `l1` and `l2`, and `sgd`'s `learning_rate`. A TOML `inf`
  got past `validate` for each. `ridge` and `kalman`'s `q` leave the
  builders' table of what may be infinite; Rust refused both already.
- **`marginal` takes `min_periods = inf`**, a gate that never opens, as
  every other model does and the builders document. It alone refused it.
- **Under a `window`, `sigma` and `resid_z` are the window's** (`ewridge`,
  `lasso`; the code review's S1). The fit is read from the rows inside the
  window, and the spread beside it was the stream's EW mean over the whole
  history, so a burst of errors the window had dropped still widened
  `sigma` for as long as the halflife remembered it. The stream now cuts
  its spread with a ring of snapshots of its own, on the model's rows and
  its `window` and `window_every`, so the two describe the same rows. What
  reads the spread moves with it: drift's scale, the conformal band, and
  the ranking `emit_selected` and `emit_averaged` take. **Numbers change**
  for every windowed spec that emits or reads `sigma`. The ring is a pair
  of floats a slot a snapshot, kept only when something reads the spread,
  and `window_budget` bounds it as it bounds the fit's.
- **`bank.gram()` and a closed row carry `cross_centred`**, each target's
  cross-moments centred at its column means and its own mean -- what the
  model solves from (the code review's N4). `po.gram.solve`, `lasso_path`
  and `coef_stats` read them, and `merge` pools them, where each formed
  `cross_moments − m·ȳ`: two numbers the size of `L²` at a level `L`,
  which kept `L²·ε` of the answer. At a level of `1e6` the offline solve's
  predictions were off by `2.5e-4`, and at `1e8` by 3. A closed-groups
  sidecar gains the column.
- **`quantile` fits by a Newton step on the smoothed check loss** (the code
  review's N9). It reweighted each row by the IRLS weight of its prior
  residual, `2·side·σ/max(|r|, eps·σ)`, and froze that weight into the
  accumulators. Splitting the cross-moment by `y = p + r` shows what that
  left: beside the pinball subgradient, a spring of strength `E[w]` pulling
  the fit back toward the fit each row was scored against, so it settled a
  fraction `1/(1 + ln(1/eps))` of the way to the quantile regression -- 0.164
  from `statsmodels`' `QuantReg` at the median of a skewed noise after 20 000
  rows and 0.477 at the 0.9 quantile, against `QuantReg`'s own standard
  errors of 0.007 and 0.021, and a `quantile = 0.9` fit whose coverage read
  0.777. A row inside a band of half-width `h = quantile_eps·σ` is now a
  least-squares row with target `y + 2h(τ − ½)`, and a row outside it adds
  `2h·ψ_τ(r)·z` to the cross-moment and nothing to the Gram: the curvature is
  the same density on both sides, so the rows' own history cancels. Measured
  after it: 0.005 and 0.006 from `QuantReg`, inside its standard errors, and
  a coverage of 0.858 over that stream and 0.893 over its second half.
  **Numbers change for every `quantile` stream**, and the fit follows a level
  shift the frozen weights lagged -- 600 rows after a jump of 3 it covers
  2.87 of it, where it covered 1.2. `huber` is untouched, its weights having
  always been bounded by 1.
- **`quantile_eps` is that band's half-width, and defaults to 0.2**, where it
  was the floor under `|r|` in the IRLS weight and defaulted to `1e-3`. It
  still says "closer than this counts as zero"; what it bounds is the
  curvature the step leans on rather than a weight. At 0.2 the band holds
  about a fifth of a stream at the median and a fifteenth at the 0.9
  quantile: a much narrower one converges more slowly (0.19 from `QuantReg`
  after 8 000 rows at `0.1`, against 0.10 at 0.2) and a much wider one
  smooths the quantile toward the mean (0.08 the other way after 100 000
  rows at 0.4).
- **`quantile`'s warm-up counts the rows present, and its band has a
  floor** (the second review of 2026-09-15, F3). The warm-up read the
  band's weight, which a halflife caps at the band's share of the
  effective sample -- a fifteenth of it at `τ = 0.9` -- so under a short
  halflife the fit kept falling back into warm-up, least-squares rows
  aimed at the mean: coverage 0.825 at `halflife = 30` and 0.864 at 40
  where 0.9 was asked. It counts the rows the target was present on now,
  and the band is never narrower than `(k/n)^{2/5}` of `σ` for the
  target's effective sample `n`, the smoothed-quantile bandwidth rate,
  which a long stream leaves behind and which keeps the step fed where the
  band's share of the sample would be a few rows. Measured after: 0.895
  and 0.896. The warm-up had also rebuilt a fit a row at the input bound
  left behind, whose moments the band's nudges cannot move until its
  weight has decayed to nothing -- where each is a step that outgrows the
  band, and the fit oscillates until that weight underflows (the
  bounded-extremes contract, 1500 halflives on). A band holding under one
  row per coefficient takes least-squares rows until it holds rows again;
  the floor keeps a settled band well clear of that. **Numbers change**
  for `quantile` streams under a finite halflife.
- **The per-target `min_periods` gate reads the rows present for `huber`
  and `quantile`** (F1). It read the target's accumulated weight, which
  for `quantile` was the band's from N9 on -- so under a halflife a
  `min_periods` above the band's saturated weight closed the gate again
  after the first predictions: at `τ = 0.9`, `halflife = 100` and
  `min_periods = 20`, predictions per thousand rows of 178, 233, 2, 88,
  155 and 203 -- and for `huber` the reweighted sum. Both now read the
  rows the target was present on, at their raw weights, decayed: hard rule
  8's number, and the one the docs named. A `huber` stream whose warm-up
  met outliers reports its first prediction a row or two earlier.
- **State files are schema 10.** `robust` carries the per-target
  observation weights, and a schema-9 file is refused by its version
  (pre-1.0, no loader).

### Fixed

- **A failed `run` publishes the closed groups it drained** (F2). The
  sidecar was drained from the bank after every chunk and published only
  by a run that completed, so a run that failed midway had drained the
  earlier chunks' closed rows into a temporary it then deleted, and a
  caller-owned bank no longer held them. It is published with what it
  drained however the run stops, as `fit_predict_batches` already wrote
  on a `break` or an error; the output keeps its whole-run rule.

- **`sgd(loss="huber")` panicked on a NaN `huber_delta`**, from TOML or the
  Rust API: neither the spec nor the model checked it, and `f64::clamp`
  panics on a NaN bound. Both refuse it now.

- **`max_dclock` caps the time a run of skipped rows hands the next row**
  (the code review's S3). Each skipped row's delta was capped on its own and
  the folded total was not: ten skipped rows 100 apart under a cap of 60
  handed the next row 660. **Numbers change** wherever a run of skipped rows
  spans more than `max_dclock`.
  A run of skipped rows past the cap also breaks adjacency, so `ew_cov`'s
  and `marginal`'s lagged co-moments are cleared at the next row, as on a
  capped row.

- **`ftrl(strict_binary=True)` refuses a chunk whose target is not 0 or 1**,
  naming the row and the value, before any stream is touched (the code
  review's S31). It skipped the row silently and still counted it toward
  `n_eff`, where the docs said it was an error.

- **`po.run` and the CLI held every closed group until the run ended** (the
  code review's P5). The `closed_groups` sidecar was drained once, after the
  last chunk, so its rows waited in the bank for the length of the run. The
  bank is drained after every chunk now, and each drain goes to the
  sidecar's writer as it comes; the file is published with the output, as
  before.

- **A window with `window_every` above 1 kept rows older than itself**
  (`ewridge`, `lasso`, `ew_cov`, `ew_class`, `marginal`). After a clock gap
  longer than the window, or wherever `window_every` rows span more clock
  than it, the newest snapshot was older than the window and stayed the
  boundary, so rows the window excludes stayed in the fit. At a cadence of
  5, the row after a long gap reported a window weight of 2 where it alone
  was inside. Such a row is now snapshotted whatever the cadence. **Numbers
  change** for those streams; `window_every = 1` is unchanged.
- **`σ²` ages on every row** (`ewridge`, `robust`, `kalman`). A row with a
  target and no prediction, such as one where `min_periods` is unmet after a
  clock gap, rightly added nothing to the residual variance. It did not age
  its weight either, and neither did a zero-weight row in `robust`. So `σ²`
  forgot less across such rows than the clock says. In `kalman` it sets the
  observation and process noise, and in `robust` the width of every cut, so
  their predictions after such rows change.
- **A `session_shrink` blend under `ridge_decay` keeps the decaying
  prior** (`ewridge`). The blend put the ridge prior back at full strength
  at every session boundary. The prior now mixes as the moments do, `1 − f`
  of the model's and `f` of the long-run twin's, so `session_shrink = 1`
  lands exactly on the twin's fit.
- **`lasso`'s selection survives a zero-weight row on the first
  prediction.** It formed `0/0` there, and the NaN held the selection at the
  heaviest penalty for the life of the state.
- **`solve_failures` counts what it says.** `lasso` counts a coordinate
  descent that runs out of `max_cd_iters` before `cd_tol`, one per target
  and path point; it was always 0. `robust` counts a standardized solve that
  fails at every jitter, as it counted a plain one.
- **A state that contradicts its own config is refused.** That is an `sgd`
  state whose `scaler` disagrees with `scale_features`, or whose AdaGrad
  sums disagree with its schedule. The first loaded and read raw inputs with
  coefficients learned on standardized ones; the second panicked on its
  first step.
- **`ftrl` refuses NaN** in `alpha`, `beta`, `l1` and `l2`. The core took it
  and returned NaN from the first row; the spec layer refused only `alpha`.
- **The bare `EwCov` state calls itself `ew_cov_accumulator`** in errors. It
  said `ew_cov`, which is the bank model's name.
- **`bocpd` and `hmm` read the column they name.** A spec that named
  `hazard_col` or `exog_tvtp` and left `targets` out had `targets` filled
  from the first feature, which was then read as the hazard or the
  exogenous series. **Numbers change** for such specs. The expression form
  now packs that column too; before, it failed when the plan ran.
- **A feature expression named after the clock, session or weight column
  is refused** in the expression form. The plugin reads its inputs by name,
  so such a feature silently replaced that column.
- **`ModelBank.specs` is the spec the bank runs**, filled in, before a save
  as after one. A hand-written dict read differently on the two sides of a
  round trip.
- **`output_index` and `coef_fields` carry a single combo's ridge**, and a
  single named feature set's name; both were null.
- **`po.spec.coef_index` refuses every kind with no coefficients** with a
  `ValueError` naming it. Four of them raised whatever polars raises on an
  empty series.
- **Building `lf.online.predict(bank)` leaves the bank's closed groups
  alone.** Reading the output's schema drained them, so the rows a caller
  had fitted and not yet read were gone before the plan ran.
- **`predict` scores a new session the way `fit_predict` does** under
  `group_close = "session"`: as the first row of a fresh stream, null with
  `n_eff` 0. It scored the new session with the closed one's fit.
- **`hmm`'s warm-up ages as `n_eff` does.** The states were seeded with the
  buffered rows' raw weights, so they started heavier than the rows' age
  warranted, and their ridge weaker. **Numbers change** for an `hmm` with a
  finite halflife.
- **A drift reset builds one model instance**, the one it resets, instead
  of every instance of the halflife grid.

### Documentation

- **The Python API reference is written from scratch** to `docs/WRITING.md`:
  the spec builders, `ModelBank`, the frame and expression namespaces, the
  runner, and the `gram`, `eval`, `corr`, `prep` and `sim` modules. A
  builder now states its fit as math, its parameters with their units, the
  fields of the struct it writes with a link to `docs/OUTPUTS.md`, a
  runnable example, and what it refuses. A function or model that generates
  a downstream table summarises that table and the contents of its structs,
  and links to them. Every `.. code-block:: python` in a public docstring
  runs in the test suite: 59 of them.
- **A mechanism is documented where its API is.** The review records under
  `docs/` are unchanged, and the explanations they carried now also live in
  the docstrings and Rust module comments that own the behaviour, so the
  current state of the library is readable from the API alone.
- **The README is written again from an outline**, so that like sits with
  like, each idea is stated once, and no term is used before it is defined:
  the introduction, the model table, install, how a bank sees a stream,
  running a bank, saving and serving, preparing a stream, reading the fit,
  diagnostics, the model sections, performance, and the comparisons. Prose
  is kept for what code with comments cannot carry — the update rules, the
  sweeps as tables, and the reason behind a rule — and all 59 of its Python
  blocks run in the test suite. The steps for raising the Polars ceiling
  moved to `docs/RELEASE-READINESS.md`, beside the measurements they rest
  on.

## [0.5.1] — 2026-09-11

The first release of the 0.5 series: 0.5.0 was tagged but never published
(below). A minor because the supported range of Polars is wider, which is
a minor release by this package's own rule. No model returns a different
number than it did in 0.4.1.

### Changed

- **The Polars ceiling is raised: `polars>=1.34.0,<3`.** py-polars 2.0 is
  now inside the declared range. The whole suite passes on `2.0.0rc1` with
  the same numbers as on 1.44, all three interfaces work, and
  `LazyFrame.collect_batches` — the floor — is unchanged; the measurements
  are in `docs/RELEASE-READINESS.md`. Nothing about an install changes
  today, since no installer resolves to a release candidate: a user gets
  the newest 1.x until 2.0.0 ships, and then gets it without waiting on a
  release of ours. One Polars 2.0 behaviour moves in our favour — a query
  that fails *after* the bank stops the source instead of draining it, so
  `save_state` is not written on a long stream, narrowing the gap
  `docs/STATE-WORKFLOW.md` calls R6. The Rust side is unchanged: py-polars'
  major and the `polars` crate's version are independent, and the wheel
  carries its own statically linked copy.
- **A release is now blocked on the newest Polars its own range admits.**
  `release.yml`'s check runs in two legs: *the newest in-range* (stable
  only, honouring the ceiling) gates the publish, and *the next major*
  (unpinned, prereleases allowed) is advisory. So a wheel is never
  published green only on the version it was built against, and a beta of
  a major we have not adopted cannot withhold a release.

### Added

- **A plan with nothing to write runs once where a query uses it twice**
  (task 77). The IO source declares `is_pure` to `register_io_source`
  exactly when a run has no `save_state` and no `closed_groups` sidecar, so
  Polars shares one execution for a self-join or `pl.concat([plan, plan])`
  instead of running the source twice, concurrently. A run that writes
  keeps both, because dropping a duplicate node drops its effects too.

### Documentation

- **Time order is no longer stated as a requirement of the library.** The
  README's opening sentence said the library was for "rows that arrive in
  time order"; it is for data that never fits in memory at once, and time
  order matters only for a local, rolling fit through a decay. The same
  claim is corrected in three other places, and `llms.txt` now gives the
  current Polars range.
- **The README is rewritten for one stated reader** (task 68): someone who
  knows statistics, a little Polars and time-ordered data, and nothing about
  the internals of Polars or this project. The introduction now defines the
  four words the rest of the document uses (spec, model bank, stream and
  chunk, state) before using them; the stream section is split into one
  subsection per concept, with the clock, decay, groups, weights and warm-up
  each defined where it lives; and prose that described what a parameter
  does, what comes out of a structure or how to call something is a code
  example with comments, all of which run in the test suite. `po.run` and
  the `online` command line moved to their own guide, `docs/RUNNER.md`. The
  rules the rewrite followed are `docs/WRITING.md`, each drawn from a
  reported problem in `docs/PHRASING.md`, the log the rewrite was worked
  from.

## [0.5.0] — tagged 2026-09-10, never published

The `v0.5.0` tag exists and points at the same package as 0.5.1, but its
release run withheld the publish, and nothing reached PyPI or GitHub
Releases. The cause was in the new release-time Polars check, not the
package: the blocking leg passed `--prerelease=disallow`, which applies to
every dependency, and the docs group's `furo` needs a beta of
`sphinx-basic-ng`, so the environment could not be resolved and the check
failed before running a test. The check failing closed is what it was
built to do. 0.5.1 is the same change with that flag removed.

## [0.4.1] — 2026-09-09

A patch: `hit_rate` on a `sgd(loss="logistic")` or `ftrl` fit reads a
different number now, because the old one was wrong (1.0 on every such fit,
whatever it had learned), not because a definition changed underneath a
working number. `pred`, `coef` and every other output are untouched; nothing
here needed a `SCHEMA_VERSION` bump or a spec change. A regression fit's
`hit_rate` is unaffected to the bit.

### Fixed

- **`hit_rate` read 1.0 for every `sgd(loss="logistic")` or `ftrl` fit**
  (task 76). It was scored as `pred.signum() == y.signum()` with `y == 0`
  rows dropped; a logistic fit's `pred` is a probability and its `y` a 0/1
  label, both positive by construction, so the sign test always agreed and
  `hit_rate` reported a perfect score whatever the fit did — 1.0 on a fit
  trained on pure-noise features, measured. It is now accuracy at a 0.5
  threshold on a fit whose declared loss is `logistic`, gated on that
  declared loss rather than on a row's values, with every row scoring
  (`y == 0` is one of the two classes, not the excluded case it is for a
  signed target). A regression fit's `hit_rate` is unchanged to the bit.
  `r2` and `ic` were already correct there under different names — the
  Brier skill score and the point-biserial correlation — and are now
  documented as such (`emit_metrics`'s docstring, the README's output
  table). `po.eval.metrics`/`rolling_metrics`/`sums` take the same reading
  behind a new `binary` keyword, and `metrics`/`rolling_metrics` add a
  `log_loss` column when it is set; there is no streaming log loss, since
  an EW accumulator would put a `ln` result into a model's persisted state
  (`docs/PLAN.md` §11a's B4 rule). No `SCHEMA_VERSION` bump: `SlotMetrics`'s
  fields are unchanged in shape, only in what the caller's own choice of
  loss makes them count.

## [0.4.0] — 2026-09-08

**`sgd` changes its numbers in this release, and nothing else does.** Both
entries under Changed are `sgd`: a defect in `scale_features` that made it
diverge wherever there are few rows per feature, and a rewrite of the inner
loop that costs 2 ns per feature per row instead of 13–14 and sums the dot
product in a different order. A fit that uses `scale_features=True` moves
materially; every other `sgd` fit moves at rounding level; no other model's
numbers, no output field and no state file changes. The chunk gather that
carries half of that speed-up is in the bank's shared path, so every model
now reads its rows from rewritten code — the values are identical, and
`ewridge` at `k = 10,000` runs at the same 52 rows/second it did before,
because its own Gram update dominates the gather.

**A minor, not a patch, and nothing here breaks.** The API, the spec keys
and `SCHEMA_VERSION` 6 are as they were, and a 0.3.x state file loads into
this build and continues to the bit. The version moved anyway because the
rule this project states — while pre-1.0, the minor carries the changes a
user has to read about before upgrading — is about what a reader must know,
and "the same `sgd` fit now returns different numbers" is that, whether or
not a signature moved. So, upgrading from 0.3.x: an `sgd` prediction you
stored will not reproduce, and a `scale_features=True` fit is a different
fit, which is the point of the fix. Everything else, including every state
file you hold, is untouched.

### Changed

- **`sgd` with `scale_features=True` standardises each row against moments
  that include the row** (task 74) — sklearn's `partial_fit` then
  `transform` — instead of the moments from before it. **Every
  `scale_features=True` prediction changes**; nothing else does (`n_eff`,
  chunk invariance, the state after a row, the cost, and every unscaled fit
  are as they were; no `SCHEMA_VERSION` bump). Why: standardising against
  moments from before the row is stricter than the leakage rule requires —
  the rule is about the target, and the row's features are known at
  prediction time — and it is unstable wherever there are few rows per
  feature. A variance estimate a few rows old can be tiny by chance, the
  standardised value huge, and one step with `lr · |z|² > 2` throws a
  coefficient where the next hundred rows do not bring it back: R² −6.9
  over rows 25–50 of 200-row groups (`k = 20`, `learning_rate=0.01`),
  where `SGDRegressor` at the same rate scored 0.45. With the row inside
  the moments a standardised value is bounded by `sqrt(n_eff)`, the first
  row of a stream standardises to zero (only the intercept learns from
  it), and the same table now reads 0.43 / 0.70 / 0.91 over rows 25–50 /
  50–100 / 100–200 against sklearn's 0.45 / 0.71 / 0.91 — what is left is
  that sklearn's loop standardises the row it *predicts* against the
  moments before it, where here the one standardised row serves the
  prediction and the step, and it closes as the fit converges. The wide fit was
  the same defect on every row — 2,000 rows over 10,000 features is 0.2
  rows per feature — and its predictions now correlate 0.999997 with
  `SGDRegressor`'s at `k = 10,000` (was 0.52) and 0.99999995 at `k = 1,000`
  (was 0.978), R² 0.8512 against `scale_features=False`'s 0.8516. The row
  is admitted at *unit* weight for the standardisation (its actual weight
  still governs what it teaches), which is what keeps `predict(x)` equal to
  the `pred` the next `step` reports, weight or no weight, and makes the
  moments read on a unit-weight stream bit-identical to the ones the update
  leaves behind. `kalman`'s `standardize` still reads the moments from
  before the row and is unchanged: its gain is normalised by `z'Pz + σ²`,
  so a large standardised value moves the state by a bounded amount.

- **`sgd` costs 2 ns per feature per row instead of 13–14** (task 75,
  `docs/PERFORMANCE.md` §20). At `k = 10,000` a bank runs it at 45,000
  rows/second against 13,000 before, and against 20,007 for `SGDRegressor`
  in batches of 1,000 — with every prediction made from the state as it
  stands; at `k = 1,000`, 486,000 against 217,000, and at `k = 20`, 10.8M
  against 8.9M. None of it was the arithmetic. The bank walked a row across
  one `Vec` per feature at a stride of the chunk height — a page per feature
  per row — and now gathers each chunk into a row-major buffer once (a
  tiled transpose, 3 µs per row at that width); the step indexed three
  nested `Vec`s per feature with a bounds check on each and chose its
  schedule per feature, and now runs zipped slices with the rate raised
  once per row; the accept check no longer short-circuits, so it
  vectorises; and the dot product is summed in eight interleaved partial
  sums instead of one chain of dependent additions. **That last one changes
  bits**: the order is fixed by the code and the same on every platform,
  but it is not 0.3.1's, so `sgd` predictions differ from the last
  release's at rounding level — 1e-16 relative on squared loss, 1.5e-11 at
  worst across 48 configurations of a 400-row stress stream (Huber at a
  constant rate, whose clipped gradient lets a perturbation persist). The
  pipeline goldens (1e-12) pass unchanged; everything else in the change
  is bit-identical, checked by a signature of every `step` and `predict`
  over those 48 configurations. What is left at `k = 10,000` is measured
  in §20: the data summary is now the largest item (7 of 20 µs per row),
  and the frame hand-off costs about 8 ms per call at 10,000 columns
  (pyo3-polars' per-Series export), so feed wide frames in tall chunks.

### Documentation

- **"How does this compare to scikit-learn?" now has an answer** (task 72).
  A new README section, "Against scikit-learn", and `docs/PERFORMANCE.md` §19
  behind it, measured with `scripts/sklearn_comparison.py` — scikit-learn is
  not a dependency; the script says so and exits if it is missing. Accuracy
  is not the difference: at `k = 20` every contender reaches the stream's
  noise ceiling, and under drifting coefficients the row-by-row contenders
  are within 0.001 of each other (`ewridge` 0.9907, `sgd` 0.9906,
  `SGDRegressor` 0.9899 row by row and 0.9820 in batches of 1,000 — the
  batched gap is staleness, not algorithm). The throughput difference is a
  difference in semantics: sklearn's mini-batch form predicts from a state
  up to 999 rows stale, and asked for a prediction from the state as it
  stands it runs at 3,400 rows/second against `sgd`'s 6M. Where the Gram
  wins is short histories: 500 groups of 200 rows, `ewridge` is at 0.97 by
  rows 25–50 of a group where the best `SGDRegressor` setting is at 0.73.
  Where sklearn wins is stated with the same numbers: at `k = 10,000`,
  `ewridge` carries 860 MB of state and 53 rows/second against 0.31 MB and
  18,980 for `SGDRegressor` in batches of 1,000 — and that cost is the
  matrix, not the output: `coef_every=1` costs 2.5%, the solve 0.2%, and
  the rank-1 update moves 800 MB per row at 85 GB/s, near memory
  bandwidth; `gram_block_rows=1024` buys 7.2×. `sgd` is the `O(k)` answer,
  and at the same semantics (row by row) it is faster than `SGDRegressor`
  (3× when the section was written, 15× after task 75 above) and agrees
  with it (correlation 0.9954). The wide table's
  learning rate is now `0.2 / k` for both libraries — an LMS step is
  stable only while `eta · |z|² < 2` and `|z|² ≈ k` — and it carries an R²
  column; its first version had timed two diverged fits at 0.01.

### Fixed

- **`sgd` with `scale_features=True` was wrong wherever there are few rows
  per feature** — the start of every group, measured at R² −6.9 over rows
  25–50 of 200-row groups where `ewridge` scores 0.97, and every row of a
  wide fit: at `k = 10,000` its predictions correlated 0.52 with
  `SGDRegressor`'s at the same step where `scale_features=False` correlates
  0.9954 (task 72's comparison found both, in 0.3.1). Fixed by the change
  of scaler order above (task 74); the tests that would have caught it are
  in `tests/test_sgd.py::TestFeatureScaling` — the short-history table,
  a numpy replica agreeing to 1e-12, and the wide case.

## [0.3.1] — 2026-09-08

### Added

- **`ewridge(gram_block_rows=)`** (task 71, `docs/ENHANCEMENTS.md` E51).
  Hold that many rows back and bring the `k×k` co-moment matrix up to date
  once per block with one matrix product, instead of one rank-one update
  per row. Off by default. Measured single-threaded on the whole step with a
  256-row block: 5.1× at 256 features, 6.6× at 1,000, 5.9× at 2,000; a
  solve every 512 rows dilutes that to about 4×, since the solve costs the
  same either way (`docs/PERFORMANCE.md` §18).

  What does not change: `n_eff`, the timing of every prediction, chunk
  invariance (the block is merged when it fills, before a solve and before a
  session blend — never because a chunk ended) and `gram()`, which reports
  the held rows without merging them. What does: the merged matrix is a
  floating-point sum in a different order, so a blocked fit agrees with the
  per-row fit to rounding rather than to the bit, and its last bits can
  differ between CPUs. Refused with `window`, with a solve every row
  (`solve_every <= 0` or `max_rows_between_solves <= 1` — the default
  `solve_every` is `halflife / 50`, so `lam` and `halflife=inf` need it
  set) and where the held rows would exceed 256 MiB. A state file written by
  0.3.0 loads with the block off; one written by this build with an `ewridge`
  spec, blocked or not, does not load on 0.3.0, since a saved spec carries
  the new key and a spec denies unknown fields.

  The held rows travel in the state file, so a bank saved mid-block resumes
  on the same block boundary. `SCHEMA_VERSION` stays 6: the field is
  additive, so an `ewridge` state written before it loads with blocking
  off, continues to the bit, and re-saves carrying the new key; a bank with
  no `ewridge` re-saves byte for byte.

### Documentation

- **The clock does not have to be a time, and now the headline says so.** It
  is any monotone numeric column, so sorting a frame by one of its features
  and clocking on that feature makes `halflife` a bandwidth in the feature's
  units: each row is fit on the rows before it under weight
  `0.5 ** (Δx / halflife)`, which is a local linear regression with a
  one-sided exponential kernel. Named in the README's opening list, with an
  example and the caveats under "A clock that is not time", and in
  `polars_online.spec` and `llms.txt`. Measured, not asserted: the fit agrees
  to 1e-12 with a kernel-weighted least squares recomputed from scratch at
  every row (`tests/test_ewridge.py`), and on `sin(x)` at a bandwidth of 0.25
  it sits 0.08 from the truth where the best straight line sits 0.39. The
  kernel is one-sided because a row is scored before it is learned from, so a
  curve is followed with the lag that implies.

## [0.3.0] — 2026-09-08

### Added

- **A state file describes itself, and can be read without this library**
  (task 69, `docs/ENHANCEMENTS.md` E68). `ModelBank.load("bank.state")`
  needs no `specs=`: `bank.specs` returns every spec as the dict its builder
  made, and with `groups()`, `output_fields()`, `rows_seen()` and the four
  diagnostic tables that is enough to walk a bank nothing has described.
  New `to_json()` and `save_json()` write the whole state as JSON — an
  export, not a second state format, since `load` reads msgpack and only
  msgpack.

  The export is faithful including the values JSON has no literal for.
  `serde_json` writes `NaN` and `±inf` as `null` and says nothing about it,
  and `halflife=inf` (no decay) puts an infinity in every stream's `decay`,
  so a naive export was silently wrong on ordinary banks. Non-finite floats
  are written as `"nan"`, `"inf"` and `"-inf"` — the spelling a spec's
  `halflife` already used — and every export is read back and checked against
  the state before it is returned. **State files are unchanged**: the tagging
  keys on `is_human_readable()`, which msgpack reports as `false`, and
  `crates/online-core/tests/state_encoding.rs` pins an annotated field to the
  same bytes as a bare `f64`.

### Changed

- **`ModelBank.coef()` takes every spec by default, and leads with a `spec`
  column.** It was the only one of the four read accessors that required a
  spec name, while `last_row()`, `summary()` and `describe()` all defaulted
  to the whole bank — so a bank's coefficients could not be read in one call,
  and frames from different banks did not stack. `bank.coef()` now sweeps,
  skipping a spec that has no coefficients (an `ew_cov` emits statistics, a
  `seqtest` emits evidence); naming one of those still raises, because then
  the question was about that spec. **Breaking**: every `coef()` frame gains
  `spec` as its first column, so code selecting by position needs a look.
- **`ModelBank.specs` is read-only and returns a copy** (task 69). It was an
  attribute set in `__init__`, which kept it out of `tests/api_surface.txt`
  (the snapshot walks the class) and let an in-place edit desynchronise the
  Python view from the Rust bank — `bank.specs[0]["features"] = [...]` left
  `coef()` labelling coefficients from a spec the bank was not running.
  Assigning to it now raises `AttributeError`, and mutating what it returns
  changes nothing. Reading it is unaffected.

- **`marginal(bins=)`: the nonlinear view** (task 66,
  `docs/ENHANCEMENTS.md` E67). Every statistic `marginal` reported was
  linear, and a feature can be strongly related to a target with `corr` at
  zero — a threshold, a V, a saturation. `bins=16` adds the target's weight,
  mean and variance inside each of the feature's bins (its response curve)
  and the best single cut of it: `split_gain`, the fraction of the target's
  variance that cut removes, `split_at`, and `split_gain_t`. That is a
  regression stump's gain for every pair in the pass that gives it `corr`,
  at `O(bins)` of state per pair. Edges come from `bin_edges` outright or are
  learned from the first `bin_warm_rows` rows under `bin_rule`; the warm-up
  rows are held and replayed, not spent, so the histogram is what it would
  have been had the edges been known first. Each bin's moments are kept in
  Welford form, so a target far from zero keeps its variance; the quantile
  rule is weighted and keeps a point mass — an indicator's zero — in a bin
  of its own; `bin_edges` is refused beside the learned kind's knobs
  (task 67 review).
- **`marginal(lags=)` and `n_serial`** (task 65, `docs/ENHANCEMENTS.md` E66).
  `t` is built on `n_kish`, which says nothing about serial dependence: on a
  smooth stream `t` reports evidence that is not there. `lags=` accumulates
  the pair's moments at those lags — bit-identical to `ew_cov(lags=)` — and
  `serial_rule` turns them into Bartlett's correction, reported as
  `n_serial` and `t_serial` beside `t`, with `phi_x`, `phi_y` and the four
  `lagcorr_*` columns — `ew_cov`'s `lagcorr` numbers exactly, unclamped. On
  two independent AR(1) series at `phi = 0.9` and `0.8`: `t = 2.39`,
  `t_serial = 1.03`. A row where the target is missing holds the lag moments
  as it holds the pair's (task 67 review).
- **Closed-group rows carry the lag and bin blocks** (task 67). A closing
  `marginal` with `lags=` or `bins=` adds `pair_lagcorr_*`, `pair_n_serial`,
  `pair_t_serial`, `pair_phi_*`, `pair_bin_*` and `pair_split_*` beside the
  other `pair_*` columns — lists of lists where `marginal()` has a list per
  pair — under `marginal()`'s null rule (NaN is null, `±inf` stays). A bank
  none of whose closing marginals asked has no such columns.
- **`docs/OUTPUTS.md`: what every model writes** (task 64,
  `docs/ENHANCEMENTS.md` E65). Every spec adds one struct column and nothing
  said what was in it per model — `hmm`'s `state` and `p1_<j>`, `bocpd`'s
  `run_mode`, `micro`'s `outlier`, `seqtest`'s two e-processes. The field
  lists are generated from `po.spec.output_fields` and the meanings written
  once per field stem, so the document cannot drift from the code;
  `tests/test_outputs_doc.py` regenerates and compares, and the generator
  writes `**undocumented**` for a stem it has no meaning for so a new field
  cannot ship silently. Each model's README section links to its section.
- **`llms.txt`** (task 59), the [llmstxt.org](https://llmstxt.org) map for
  coding agents: the two streaming surfaces in full, the rules an assistant
  otherwise guesses wrong (predict-before-update, chunk invariance, decay on
  the clock, `n_eff` as a weight, the in-memory expression form), and links
  into the README, the API reference and the guides. It is served from the
  repo root and, through `html_extra_path`, from the API reference, so one
  file cannot drift from itself; `tests/test_llms_txt.py` holds its model
  names, links and README anchors to the registry and the tree.
- **The README links into the API reference** (task 60). Each model in the
  table of models links to its builder's entry, with a `math` link beside it
  to the section below; the first mention of `ModelBank`, `po.run`,
  `lf.online.fit_predict`, `po.eval`, `po.gram`, `po.corr`, `po.prep`,
  `po.sim`, the spec helpers and `InMemoryExpressionWarning` links to its
  entry. `tests/test_api_links.py` resolves every such link against the
  Python objects the anchors are built from, so a rename breaks the suite
  rather than the page.

### Added

- **`window` on `ew_cov`: an exponentially weighted accumulator with a hard
  cutoff** (task 63b, `docs/PLAN.md` §13). `window=w`, in clock units, makes
  a row older than `w` contribute *nothing*, where the exponential weight
  alone leaves 12.5% of it at three halflives. Inside the window the weights
  are still exponential — it is not a rolling flat mean. It is exact rather
  than approximate: an EW sum contains its own past, so everything at or
  before a time `u` is `lam^(t-u)` times the accumulator as it stood then,
  and subtracting that leaves precisely the rest. The model keeps a ring of
  snapshots to do it, which is the one place here where memory grows with a
  window rather than with the state; `window_every` trades boundary
  tightness for memory, and only ever shortens the effective window. `n_eff`
  becomes the weight inside the window, a clock gap longer than `window`
  reports nulls rather than stale numbers, and the sixteen models whose
  state is not a sum of per-row contributions refuse the keyword by name.
  Verified against a direct windowed sum in Rust and against polars'
  `rolling().agg()` in Python.
- **`window` on `ewridge`: a regression with a hard cutoff** (task 63c). The
  Gram, the per-target cross-moments and the residual variance are truncated
  by the same identity and the fit is solved from the result, so no row older
  than the window is in the coefficients at all — the thing an exponential
  decay cannot promise and polars has no primitive for. `n_eff`, `sigma` and
  `resid_z` come from the window too. On a stream whose slope flips from +3
  to −2, a halflife of 60 still reports −0.53 a hundred rows later where
  `window=40` reports −1.999996. Refused with `ridge_decay` and
  `session_shrink`, where the identity does not hold. Verified against a
  direct weighted-least-squares solve over the in-window rows, in Rust and
  again in Python against numpy.
- **`window` on `lasso`** (task 63c). The same cutoff on the path, and the
  selection error is truncated with it, so the chosen `lambda` fits the rows
  the coefficients see. A window can therefore change the *support*, not just
  the magnitudes: on a stream where `x0` drives the first regime and `x1` the
  second, a 40-unit window takes `x0` to exactly zero where the decayed path
  still carries 0.67 of it.
- **`window` on `marginal`** (task 63c). The pairwise screen gains the same
  cutoff, applied at the readout: every moment a pair is built from is
  truncated, so `corr`, `beta` and `t` describe the window. Two regimes of
  opposite sign cancel over a long history, so an unwindowed screen can
  report no relationship where there is a strong one — 0.0006 against −0.99
  on the same stream.
- **`window` on `ew_class`** (task 63c), which completes the set. Each class's
  moments get the cutoff, so a classifier can follow class means that move:
  on a stream where they swap halfway, the windowed labels are right 100% of
  the time over the last hundred rows and the unwindowed ones are at chance.
  It is also the one that costs — `covariance="full"` pays a factorization
  per class per row, because a truncated covariance moves every row where a
  decayed one does not. `docs/PERFORMANCE.md` §16 measures every model's
  window, and measures that the windowless path is unchanged.

### Changed

- **State files written before 2026-09-07 no longer load, deliberately.**
  `MIN_SCHEMA_VERSION` is 6. The naming pass renamed spec keys with no
  aliases, and a spec denies unknown fields, so an older file names fields no
  builder has; rejecting it on the version is a better error than failing on
  a field name nobody chose. The fixtures that proved older files load are
  gone, as are the schema-1 and schema-2 conversion paths in `rls`, `sgd` and
  `kalman`. A state saved by 0.2.0 has to be refit. This is a one-off taken
  while the library is days old — the rule that a loader is kept for the
  previous version applies from here.
- **Six more names** (the 2026-09-07 pass): `rcov`'s `n_max` → `block_rows`
  and `h_max` → `max_bandwidth`, `kmeans`'s `sm_every` →
  `split_merge_every`, the ridge family's `coef0` → `coef_prior`, `rcov`'s
  `preavg_ticks` → `preavg_rows`, and `refresh_time`'s `n_ticks_<s>` column →
  `n_obs_<s>`. "Ticks" assumed market data in a library whose clock is
  anything monotone; `coef0` read as "the coefficient of feature 0" when it
  is the prior mean. Names that appear as symbols in a quoted formula
  (`theta`, `jitter`, `q`, `p0`, `c`, `beta_mu`) were left alone.
- **`SCHEMA_VERSION` is 6.** The `ew_cov` spec gained two keys, and spec
  fields serialize their nulls, so every spec's bytes moved — the same
  reason 4 and 5 bumped. A schema-5 file loads, continues to the bit and
  re-saves as 6.
- **Three spec keywords renamed** (task 63a), because a fourth meaning of
  `window` is about to be added and the existing two did not describe what
  they do. `rcov`'s `window` is the pre-averaging length, counted in rows,
  and is now `preavg_rows`. `corrchange`'s `horizon` and `window` were one concept —
  rows per comparison block — under two names, one required by each kind,
  and are now a single `span_rows` required by both (at least 8 for
  `"monitor"`, at least 3 for `"window"`). `bocpd`'s `truncate` is a
  probability floor for pruning the run-length vector and is now
  `prune_below`. No alias is accepted, and a bank file written by 0.2.0 does
  not load: a saved state carries its specs verbatim, so the old bytes name
  fields no builder has.

### Fixed

- **The FFI leak test no longer mistakes an allocator step for a leak**
  (task 61). `assert_plateaus` compared the first and last of its
  post-warm-up marks, so one late 3.4 MB jump read as a 14.5 KB/iter slope
  and failed a `main` run whose previous run on the same tree was green. The
  statistic is now the median block-to-block gap over five blocks, which
  reads that trace as 0.0 KB/iter and a sustained leak unchanged. Test-only.

### Fixed

- **A spec float lost its last bit crossing into Rust.** `serde_json`'s
  default parser is fast rather than correctly rounded, so
  `-0.41215148805088475` arrived as `-0.4121514880508847`. Nothing for a
  halflife; everything for a `marginal` bin edge, since edges read back from
  an earlier run are data values and a row sitting exactly on one is the
  common case rather than a coincidence. The crate's `float_roundtrip`
  feature is now enabled in all three crates.
- **`window_every` without `window` was accepted by three models**
  (`marginal`, `lasso`, `ew_class`), where `ew_cov` and `ewridge` had always
  refused it. In the compact msgpack encoding it also decoded silently as
  `window = 1`.
- **Two optional fields in a row broke the compact msgpack encoding.** That
  encoding writes a struct as a bare array, so a skipped field slides
  everything after it; `marginal`'s lag moments had been added in front of
  its window. State files use the named encoding and were unaffected, which
  is exactly why `crates/online-core/tests/state_encoding.rs` now sweeps
  every combination in both.

## [0.2.0] — 2026-09-06

A large release. 0.1.x had eleven regression and filtering models; 0.2.0
adds **ten more** — `kmeans` and `micro` (clustering), `ew_class`
(classification), `seqtest` (a sequential test of a sign), `marginal`
(per-pair moments), `deco` (equicorrelation), `rcov` (a block's realised
covariance), `hmm` (a hidden Markov filter), `corrchange` (is the
correlation structure constant?) and `bocpd` (how long has this regime
lasted?) — and the options and plumbing they wanted: conformal intervals,
the Mahalanobis distance, EW-PCA and lagged co-moments on `ew_cov`,
constrained coefficients on `sgd` and `pa`, coefficient reversion on
`kalman`, a label delay, refresh-time sampling, a closed-group queue that
bounds a bank over an unbounded key space, and the `po.corr` and `po.sim`
modules beside them. Throughput went up 2.0–2.8× and thread scaling from
3.2× to 6.2× on ten cores.

Every model keeps the contract — predict before update, O(state) memory,
chunk invariance, `n_eff` before the row — and **every number the 0.1
models produce is unchanged**, checked by a bit-identical dump over twelve
configurations. State files are written in schema 5, and files from 0.1.x
load and continue. One breaking change: a residual diagnostic set on a
model that has no predictions is refused by name, where `ew_cov` used to
accept it silently.

### Added

- **`docs/REGIMES.md`: what the detectors actually find**, generated by
  `scripts/regime_experiments.py` (committed, not regenerated by the gate —
  the size study alone is 2000 replications). Five experiments: `hmm`'s
  recovery of a covariance regime and why the default seeding cannot find
  one; `corrchange`'s size and power against Wied, Krämer & Dehling's tables
  at 2000 and 1000 replications, across three data-generating processes,
  which found that **their tables cannot be matched without knowing which
  bivariate `t₅` they used** — the two readings straddle their figure, and
  the gate's test now pins the nominal level on Gaussian pairs instead; the
  denominator behind both, `D̂`, against the closed-form value it estimates,
  which is exact on Gaussian pairs and 15 % low with a 40 % scatter on a
  `t₅` and so accounts for the whole difference;
  `corrchange(window)` against `bocpd` on the same break, which is 29 rows
  and 51 flags per 1000 quiet rows against 98 rows and 0.68; and the Epps
  curve, where refresh time recovers 0.54 of a true 0.8 and the lag
  inversion 0.76.

- **The five new models are in the benchmark and in
  `docs/PERFORMANCE.md` §15**, so the README's throughput table covers them
  and a regression shows up where every other model's would. Two findings
  worth the knob names: **`bocpd`'s `truncate` is not a tuning knob, it is
  what makes the model finite** — the run vector grows by one entry a row,
  so `truncate = 0` is `O(rows²)` (measured halving at 5k/10k/20k rows) and
  the default `1e-6` is flat in the length of the stream; and **`rcov` pays
  at the close, not per row** — `plain` is free, the BNHLS `kernel` is
  `O(n·H)` with the automatic bandwidth, so 0.21 ms, 2.7 ms and 44 ms per
  close at 1,000, 5,000 and 20,000 rows a block, and `preavg` is the one to
  reach for on very large blocks.

- **`bocpd`: how long has this regime lasted?** (`docs/ENHANCEMENTS.md`
  E61, task 55). Adams & MacKay's run-length posterior, their Algorithm 1 in
  log space, with a normal-inverse-gamma (`emission="diag"`) or
  normal-inverse-Wishart (`"gaussian"`) conjugate emission per run, a
  hazard that can be read per row from a column, and `truncate` / `max_run`
  to keep the run vector finite. Outputs `p_change`, `run_mode`, `run_mean`,
  `pred_<f>`, `logscore` and `n_eff`.

  **`run_mode` is the answer and `p_change` is the alarm.** `run_mode` is
  the pre-row run length, so `t − run_mode` is the row the current run began
  on; a variance step, a mean shift and a correlation break are all dated to
  the right row within a few rows of it. `p_change` is `P(r ≤ 1)` — `P(r =
  0)` is exactly the hazard on every row whatever the data, which is why it
  is not what is reported — and it is a per-row likelihood ratio, so it
  spikes on a variance step (0.83) and barely lifts on a mean shift.

  `emission="robust"` tempers each row by `(π(x)/π(mode))**robust_beta` in
  what the run learns *and* in the message it passes, so one 20-σ row is a
  non-event where the plain model calls it a changepoint and swallows it.
  The knob trades against detection: above about 0.2 nothing is ever found,
  and the default is 0.1. This is a β-power weighting and **not** the
  diffusion-score-matching posterior of Altamirano, Briol & Knoblauch
  (2023), which stays a follow-up.

- **`corrchange`: has the correlation structure changed?**
  (`docs/ENHANCEMENTS.md` E59, task 54). Two tests. `kind="monitor"` is Wied,
  Krämer & Dehling's **closed-sample** constancy test run over consecutive
  spans of `horizon` rows, with the paper's `D̂`, Kolmogorov critical values
  computed from the series (1.3581 at 5%), and Bonferroni over the pairs —
  and its size and power held to the paper's own Tables 1 and 2 rather than
  to numbers this implementation produced. `scalar=True` runs the same CUSUM
  on `deco`'s equicorrelation, which is one statistic however many columns.
  `kind="window"` measures how big a change is between two adjacent windows,
  against a fixed threshold or a **permutation** quantile — not a sign-flip
  null, which leaves every correlation exactly where it was.

  The sequential form with a boundary function is Wied & Galeano (2013),
  unread here; it stays an ENHANCEMENTS §10 follow-up.

- **`hmm`: a Gaussian hidden Markov model, filtered online**
  (`docs/ENHANCEMENTS.md` E60, task 53). `ew_class` without the labels:
  Hamilton's filter one row at a time, each state's accumulator taking the
  row at its responsibility, and the transition matrix learned from the
  **filtered joint of consecutive states** with a Dirichlet prior. Outputs
  `p_<k>`, `p1_<k>`, `state`, `loglik` and `n_eff`, all read before the row,
  with the state means as `coef`. `exog_tvtp` drives the matrix from a
  column instead.

  Measured: on two-dimensional blobs 1.5 apart, a memoryless nearest-centre
  rule *given the true centres* is 85% right and the filter is 99%.

- **`po.sim.regimes`: a seeded simulator for correlation regimes**
  (`docs/ENHANCEMENTS.md` E64, task 52). A stream of `m` series whose
  correlation changes by regime, with the parts that make a detector's job
  real: asynchronous observation, microstructure noise on the level, AR(1)
  returns, a volatility that moves with the state, a cycle_profile pattern and a
  volume clock. Returns `rows` (levels, clock, session, volume),
  `truth_rows` and `truth_blocks`, all byte-identical for a given seed.

- **`po.corr`: correlation matrices, read and repaired**
  (`docs/ENHANCEMENTS.md` E62, task 51). `po.gram`'s complement, in the same
  style: numpy only, pure functions, one longhand check each. Higham's
  nearest correlation matrix (his Algorithm 3.3 with Dykstra's correction,
  and his own published examples as the test — the matrices, the distances,
  the null vector, the rank and the iteration count), Ledoit–Wolf shrinkage
  with the optimal intensity from the rows, Fisher's transform, the
  equicorrelation trio that pins `deco` offline, the absorption ratio,
  spectral and block summaries, the Marchenko–Pastur edges and density,
  `signal_share`, three forecast losses, the Epps inversion over `ew_cov`'s
  lagged co-moments, and `fisher_se` with its AR(1) inflation.

- **`rcov`: a block's realised covariance, robust to microstructure noise**
  (`docs/ENHANCEMENTS.md` E57, task 50). Three estimators over a group's
  returns: `plain` (`Σ x x'`, which equals `n` times an `ew_cov(lam=1)`'s
  uncentred second moment at close, to the bit), `kernel` (the multivariate
  realised kernel of Barndorff-Nielsen, Hansen, Lunde & Shephard, Parzen
  weights and jittered end points) and `preavg` (Christensen, Kinnebrock &
  Podolskij's modulated realised covariance). No decay and nothing per row
  but `n_eff`: the value is the block, emitted in the `group_close` row with
  `rcov`, `rcorr`, `rcov_n`, `bandwidth_used`, `omega2`, `iv_sparse`, `iq`
  and `psd_repaired`.

  Nothing reads a future row: the jittered *end* point is formed at close
  from observations already in state, and a product enters `Γ̂_h` only once
  both legs are final. `weight` is 0 or 1 only, and the block is the same
  from one chunk or a thousand.

- **`po.prep.refresh_time`: asynchronous series on a common grid**
  (`docs/ENHANCEMENTS.md` E58, task 49). Barndorff-Nielsen, Hansen, Lunde &
  Shephard's refresh-time rule — a grid point wherever every series has
  ticked at least once since the last one, each carrying its last observed
  value — as a Rust operator (`crates/online-polars/src/refresh.rs`) wrapped
  as a lazy source, so a tick stream too long to hold still is. Long input,
  one row per grid point out: `time_refresh`, `<s>_value`, `n_obs_<s>` and
  `retained_fraction`, plus `by` and `keep` columns. `pairs=True` runs an
  independent two-series grid per pair, which keeps far more of the data
  when one series is slow. Nothing is interpolated, and the grid is the same
  from one chunk or a thousand.

- **Lagged co-moments on `ew_cov`** (`docs/ENHANCEMENTS.md` E56, tasks 47
  and 48). `ew_cov(lags=[1, 2, 5])` accumulates `E_w[d_t d'_{t−ℓ}]` beside
  the contemporaneous co-moments, with both deviations against the mean
  before the row — the same `a` and `b`, so lag 0 would be `comoments`
  exactly. Read them from `gram()` as `lags` and `lag_comoments`, from a
  closed group's row, or as `lagcorr_<a>_<b>_l<ℓ>` output fields by adding
  `"lagcorr"` to `stats` (both orientations: a lagged matrix is not
  symmetric).

  With it, the rule for anything a model keeps *by row*: the ring is emptied
  on a session change and on a clock gap beyond `max_dclock`, through a new
  `OnlineModel::clear_lags` the stream calls at those two events and no
  others. `po.gram.merge` reports no lags for a pooled Gram — the pairings
  across a part boundary are what no part holds — and `subset` slices them.

- **`deco`: one correlation for the whole matrix** (`docs/ENHANCEMENTS.md`
  E55, task 46). Engle & Kelly's dynamic equicorrelation as an
  `OnlineModel`, `O(m)` a row where a full correlation matrix is `O(m²)`.
  The row is standardised against an `EwDiag`'s pre-row moments and their
  Lemma 2.3 closed form gives the row's estimate; the level follows either
  `EwCov`'s mean recursion (`dynamics="ew"`) or the paper's eq. 21 with
  correlation targeting (`"linear"`, with `alpha` and `beta`). `blocks`
  estimates one number per named block and one per pair of blocks instead,
  through a `K x K` Woodbury factorization rather than an `n x n` one.
  Outputs `u`, `rho`, `loglik` and `n_eff`, all read before the row.

  Two facts the docstring and the README state plainly, because both are
  easy to assume otherwise: `u` is a **downward biased** estimate of the
  equicorrelation (the paper's own remark — `E[u]` is about 0.20 for a true
  0.30 at six columns), and `rho` is **not** an `ew_cov`'s `corr` over the
  same columns, the mean of a ratio not being the ratio of means.

- **Closed-group emission: a group's accumulators, emitted when it is
  finished** (`docs/ENHANCEMENTS.md` E54, task 45). A new common parameter
  `group_close = "monotone" | "session"`. Under `"monotone"` a key smaller
  than the largest one fed so far is finished; under `"session"` a group's
  span ends where its `session` value changes. Either way the bank emits one
  row per (group, decay instance) — the accumulators exactly as they stood,
  `n_eff`, `n_kish`, the span's row counts and clock range, the Gram as list
  columns, `coef`, an `ew_cov(pca=r)`'s eigendecomposition, a `marginal`'s
  pairs — and **drops the stream**. That is what keeps a bank over an
  unbounded key space bounded.

  Read the rows with `ModelBank.closed_groups(spec=None, *, drop=True)`, or
  write them as a sidecar file with `po.run(closed_groups=path)`,
  `lf.online.fit_predict(closed_groups=path)` or `online --closed-groups
  path`; the sidecar is written once, at the end, through a temporary
  renamed into place. `po.gram.from_row(row)` reads a row back as a
  `gram()` mapping, so `po.gram.solve(po.gram.from_row(row))` is the exact
  solve on a closed group. The closed row **is** the `gram()` a driver would
  have read at that point, bit for bit — one builder makes both.

  With `output=None` that is the whole shape of an accumulate-only pass:
  read a stream that does not fit in memory, write one row per block.
  `"monotone"` refuses a chunk whose keys are out of order (naming the row),
  a null key, and a key column it cannot order; `group_close` is refused
  without `group`, with `label_delay`, and — for `"session"` — without
  `session` or with `session_gap`.

- **`label_delay`: a target that is only known later is learned later**
  (`docs/ENHANCEMENTS.md` E47, task 40). A common parameter in clock units:
  each row is scored where it sits and learned from only once the model's
  clock has moved `label_delay` further on. The prediction, `sigma`,
  `resid_z`, the metrics, drift, the conformal interval, `n_eff` and
  `min_periods` then all see only labels that had really arrived. Without
  it, a forward-looking target hands the model that much of the future
  before it predicts the rows in between: a test shows an autocorrelated
  *noise* column scoring +5% out-of-sample R^2 on a 20-row forward sum, and
  below zero once the delay is on. The buffer is per group, lives in the
  state and is saved with it; a reset drops it and a session change releases
  it. Rows still waiting when a stream ends are never learned from.
- **`polars_online.prep.embargo`**: the same thing written out as data --
  every row twice, a zero-weight prediction at `t` and a lesson at
  `t + delay`, merged back into clock order with `merge_sorted`. The native
  path is tested against it field by field and agrees to the bit, except for
  `resid_quantiles`, `emit_autocorr` and `emit_drift`, which take no row
  weight and so are fed twice by the doubled stream and once by
  `label_delay`.
- **`marginal`: every (feature, target) pair's EW moments, kept in the
  state** (`po.spec.marginal`, `docs/ENHANCEMENTS.md` E44, task 37). Per
  pair the mean, variance and covariance in `ew_cov`'s arithmetic — a
  pair's `corr` is bit-identical to an `ew_cov` over the two columns — plus
  Σw and Σw² per target, O(p·T) per row where one `ew_cov` over all the
  columns is O((p+T)²). Nothing is emitted per row but `n_eff`;
  `ModelBank.marginal(spec, group=None)` reads the pairs as a long frame
  (`group, instance, feature, target, n_eff, n_kish, mean_x, var_x,
  mean_y, var_y, cov, corr, beta, t`), null below the target's
  `min_periods` (default 3) or where undefined. A null target ages its own
  pairs and learns nothing; weights, clocks, sessions, groups, the halflife
  grid, save/load, `describe`/`summary`, the lazy plan, the runner, the CLI
  and the expression form (`n_eff` alone) as for every model. Golden
  values on every OS include the pairs at the end of the stream.
- **The Gram export is a complete sufficient statistic** (`ModelBank.gram`,
  `docs/ENHANCEMENTS.md` E45, task 38). `gram()` gains `n_kish`,
  `target_means`, `target_vars` and `target_n_kish`: the accumulators now
  track `Σw²` beside `Σw`, and `ewridge` and `lasso` keep each target's own
  mean and variance beside its cross-moments. Without `Var[y]` no residual
  variance, R², information criterion or standard error could be computed
  from a saved Gram; with it they can, and `n_kish = n_eff² / Σw²` is the
  sample size they divide by (`n_eff` counts weight, not rows). A target's
  variance is bit-identical to an `ew_cov` over that column. A state saved by
  0.1.x has none of them and reports `None` for all four for the
  rest of its life — the sums cannot be replayed, and a partial one paired
  with a whole-stream `n_eff` would be wrong by the length of the history.
  Such a state still loads, still continues to the bit, and still re-saves
  byte for byte.
- **`polars_online.gram`: the accumulators, read back** (`po.gram`,
  `docs/ENHANCEMENTS.md` E46, task 39). Eight numpy-only functions over what
  `ModelBank.gram()` returns: `merge` (Chan-Golub-LeVeque pooling of disjoint
  row sets), `subset`, `correlation`, `solve` (the model's own ridge, in
  original units, a grid of ridges from one eigendecomposition),
  `lasso_path` (the `lasso` model's coordinate descent offline, plus
  per-feature `penalty_weights`), `coef_stats` (residual variance, R^2,
  standard errors and t at the Kish sample size), `vif` and `condition`
  (Belsley's indexes and variance-decomposition proportions). `gram()` also
  names its axes now -- `columns`, with `"intercept"` first where the spec
  has one, and `targets` -- so a column can be taken by name. `solve` and
  `lasso_path` are held against the models themselves rather than against a
  second copy of the formula; they agree to a few ulps, not bit for bit,
  since the models factorize with `faer` and numpy with LAPACK.
- **`po.eval.sums` / `merge_sums` / `from_sums`: metrics for output that is
  never materialised** (`docs/ENHANCEMENTS.md` E49, task 42). `sums` reduces
  a chunk of output to ten doubles per (slot, target, key), `merge_sums` adds
  the sums of disjoint row sets, and `from_sums` gives back the same `n`,
  `r2`, `ic`, `hit_rate` and `mse` that `metrics` computes from the rows,
  plus `rmse`. A run comparing fifty slots over a billion rows keeps ten
  doubles per key instead of writing the rows out to evaluate them later.
  The sums are centred rather than raw -- weighted means and centred second
  moments, merged with a parallel-axis term -- so a target sitting on a
  large offset does not destroy the variance the way `sum(y**2) -
  sum(y)**2 / n` does. `weight=` names a column to weight rows by.
- **`ew_cov` with `stats=[]`** accumulates only (`docs/ENHANCEMENTS.md`
  E43, task 36): the spec learns the same moments, emits nothing but
  `n_eff`, and its value is its state — `ModelBank.gram()`,
  `ModelBank.describe()`, `ModelBank.summary()`. `pca` and
  `mahal_quantiles` still add their outputs without a statistic in the
  list; `stats=None` still means `["mean", "std", "corr"]`. Before this the
  constructor refused an empty list, so accumulating a Gram over a wide
  set of columns meant emitting every mean on every row.
- **A run whose product is its state writes no output** (`po.run` without
  `output`, `online --no-output`, `docs/ENHANCEMENTS.md` E50, task 43). An
  accumulator-only spec emits `n_eff` a row and nothing else; over a billion
  rows that is 8 GB of file written so it can be deleted. `output` is now
  optional and `save_state` is required in its place -- a run that writes
  nothing and saves nothing has done nothing. The state a quiet run leaves
  is byte-identical to the one a writing run leaves. `no_output=True`
  clears an `output` a config carries.
- **`targets` is optional in TOML for a model that has none**
  (`docs/ENHANCEMENTS.md` E53, task 43). `ew_cov`, `kmeans` and `micro`
  learn from no target, and `po.spec.*` fills `targets` with `features[0]`
  silently; a TOML author had to write that line by hand or be refused with
  "targets must be non-empty" -- for a model that has none. It is filled at
  parse time now, along with `drift_action = "flag"`, so a spec written in
  TOML and the same spec written in Python save byte-identical state files.
  A spec that names no features either says *that*.
- **The Gram update is 14-63% faster, bit for bit** (`docs/ENHANCEMENTS.md`
  E48, task 41). `EwCov::update` is the hottest loop in the library, run
  once a row by every Gram model. It now computes the deviations `x - m`
  once into a row scratch instead of recomputing `x[j] - m[j]` inside every
  row of the matrix, and runs its inner loop over slice iterators so the
  bounds checks that were keeping it scalar are gone. Same operations in the
  same order: every golden value is unchanged and no state file moves. -14%
  at k = 4, -63% at 16, -45% at 64, -22% to -27% from 200 up.
  E48's actual proposal -- compute one triangle and mirror it -- was
  measured and **rejected**: it is not bit-identical (the products commute
  but the association does not, so the two triangles differ in the last bit)
  and it is 49% to 107% *slower*, because the mirror store walks a new cache
  line per element. `docs/PERFORMANCE.md` section 14 has the numbers.

- **`kmeans`: exponentially weighted k-means** (`po.spec.kmeans`,
  `docs/PLAN.md` §11a, task 23). The first model with no target: every
  column of interest goes in `features`, and each row's outputs are read
  from the centres *before* the row is learned — `cluster` (the nearest
  centre's index, `i32`), `dist` and `dist2` (the distance to it and to the
  runner-up), `n_eff`, and the centres as `coef` (`k` slots `cluster{j}`,
  one coordinate per feature; `po.spec.coef_index` lays them out and
  `unnest` names them `coef_cluster0_x1`). Distances are in units of each
  feature's EW standard deviation unless `standardize=False`. Seeding waits
  for `warm_rows` learned rows, then `lloyd` (default; ten restarts of ten
  iterations over the buffer), `kmeanspp`, `farthest` or `first`; centres
  update every `update_every` rows. Halflife, clock, weight, group and
  `min_periods` mean what they mean everywhere else, and a null or
  non-finite feature row is skipped with its clock tick folded into the next
  row's, as for every other model.
- **A split–merge move for `kmeans`**, on by default (`split_merge=0.5`,
  `split_merge_every=100`, `dead_frac=0.05`; `split_merge=0` gives plain k-means).
  Rows farther from every centre than `1 + 4·sqrt(2/p)` typical radii are
  summarised per cluster instead of learned, so an outlier neither drags a
  centre nor widens its radius. At each check the two closest clusters merge
  when their centres are within `split_merge` summed radii, and a cluster
  lighter than `dead_frac·n_eff/k` is declared dead; the freed centre goes
  to the far rows' mean, once those are at least three rows and five per
  cent of the window's weight. Measured on a blob born after seeding: tail
  ARI 1.000 after `log2(1/dead_frac)` halflives (4.3 by default, 2 at
  `dead_frac=0.25`), where plain k-means never recovers (0.71–0.73). Five
  per cent uniform outliers: ARI 0.984, no spurious move. What it repairs
  and what it costs is in the README's `kmeans` section.
- Rust: `online_core::{KMeans, KMeansCfg, SeedRule, ClusterSummary,
  FeatureMoments, SplitMix64, dist2}`; `ModelState::KMeans`. The state
  schema stays at 2 — a new variant, not a new layout — so a 0.2 bank that
  holds a `kmeans` model fails to load on 0.1 at deserialization rather than
  by version.
- `tests/reference_cluster.py`: a numpy oracle for the whole recursion
  (seeding, standardization, the batch update, far rows, split–merge), held
  bit-exact by `tests/test_kmeans.py`.
- **`micro`: density-based clustering** (`po.spec.micro`, `docs/PLAN.md`
  §11a, task 24): DenStream-style micro-clusters — a decayed weight, a
  centre and a Welford radius each — with a single-linkage step over the
  established ones, so clusters can have any shape and any number, rows
  that belong to none are flagged, and a cluster can be born or die
  mid-stream. Per row, all read before the row is learned: `cluster` (the
  label of the nearest established summary, `i64`, null while there is
  none), `dist`, `micro` (the id of the summary the row goes to, or opens),
  `outlier` (`bool`: no established summary takes it), `n_clusters` and
  `n_micro` (`i32`), `n_eff`, and `coef` = one `[id, label, n, radius,
  centre…]` row per established summary, ragged (`coef_fields` is empty and
  `coef_index` refuses it, like `ew_cov`). Parameters: `eps` (required, the
  per-standardized-coordinate radius bound), `beta_mu` (3), `max_clusters`
  (200), `prune_every` (100), `macro_link` (derived from the spacing the
  summaries show unless set; `2` links only summaries that touch),
  `standardize` (true). A row is admitted where a unit row would be and
  absorbed with its full weight; the radius is capped at `eps` after every
  absorption. Measured at 20k rows against the truth: moons, rings and five
  Gaussians in twenty dimensions ARI 1.000, 5% uniform noise flagged 94% /
  real rows 0.3%, a cluster born mid-stream labelled within 200 rows. How
  to choose `eps`, and the two ways to get it wrong, are in the README's
  `micro` section.
- Rust: `online_core::{Micro, MicroCfg, MicroCluster, merged_radius2}`;
  `ModelState::Micro` (schema still 2, as for `kmeans`). Two `Source`
  kinds (`Id`, `Flag`) carry `i64` and boolean fields out of the `pred`
  buffer, so a struct can now hold `Int64` and `Boolean` columns.
- **Adaptive conformal intervals** on every regression model
  (`docs/ENHANCEMENTS.md` E36, `docs/PLAN.md` task 25): `conformal=0.9`
  adds `lo_<slot>`, `hi_<slot>` and `coverage_<slot>` — the interval
  `pred ± q` at that coverage and the exponentially weighted coverage it
  has delivered so far. `q` tracks the quantile of `|resid|` directly,
  `q ← max(0, q + conformal_rate · sigma · w · (1{|resid| > q} − α))`, so
  the long-run coverage is the level asked for with no assumption on the
  residuals and an error that shrinks like `1/T` (the bound is stated in
  `online_core::conformal` and asserted as a hard inequality on 200k-row
  streams in `tests/test_conformal.py`). The step is in units of the slot's
  `sigma` (`conformal_rate`, default 0.05), the radius starts at the
  Gaussian one `sigma · Φ⁻¹(1 − α/2)` and is null until then, and it is
  read before the row like every other output. Measured on 200k rows:
  coverage within 0.01 of 0.9 on Gaussian, Student-t(2.5),
  lognormal-scale-mixture and regime-shifting residuals, where
  `pred ± 1.645·sigma` covers 0.94–0.95 on the last three. Weighted,
  chunk-invariant, in the state file, honoured by `predict` (the radius is
  read and not moved) and restarted by a drift `reset`. Refused by name for
  `ew_cov`, `kmeans` and `micro`.
- Rust: `online_core::{Conformal, norm_ppf}` (Acklam's inverse normal, so a
  Python mirror is bit-exact); `Source::Conformal`. The state schema stays
  at 2: the per-slot trackers are a `#[serde(default)]` field, so a 0.1
  state file loads and a bank with `conformal` set starts its intervals
  from the first chunk it sees.
- **Mahalanobis distance and EW-PCA on `ew_cov`** (`docs/ENHANCEMENTS.md`
  E37 and E38, `docs/PLAN.md` task 26). `"mahal"` in `stats` adds `mahal`,
  the row's distance from the running mean in the metric of the running
  covariance, `sqrt(δᵀ (C + s·prior·I)⁻¹ δ)` with the same fading prior as
  `partial_corr` (so it needs `precision_prior`); with one column it is
  `|z|`, and on Gaussian columns `mahal²` is χ²_k — measured on 200k rows at
  k = 8, the mean of `mahal²` is within 2% of 8 and the 99% χ² threshold
  flags 1.0% ± 0.2% of rows. `mahal_quantiles=[0.5, 0.99]` adds
  `mahal_q0.5`, `mahal_q0.99`: P² quantiles of the scores so far (unweighted,
  like `resid_quantiles`), read before the row. `pca=r` adds the top `r`
  eigenpairs of the covariance as `pc<j>_var`, `pc<j>_share` (of the trace),
  `pc<j>_<feature>` (the loadings) and `pc<j>_score` (the row's projection,
  `Σ v_j,i (x_i − m_i)`); `pca_every=n` refreshes the O(k³)
  eigendecomposition every `n` learned rows once `min_periods` is reached
  and scores the rows in between on the last loadings. Loadings are signed
  for continuity — each refresh keeps `v_new · v_old ≥ 0` with the previous
  one, and the first makes the largest-magnitude entry positive — because
  the usual largest-entry rule flips a component the moment two loadings
  trade the lead (it did, on a 5-column Gaussian). All three are read
  before the update, are chunk-invariant, live in the state file (schema
  still 2, `#[serde(default)]`), and are frozen by `predict`. Throughput
  at 200k rows, Mrows/s, k = 4 / 16: the base `mean, std, corr` 7.4 / 0.86;
  `+ mahal` 3.9 / 1.1; `pca=2, pca_every=1` 0.98 / 0.10 and `pca_every=100`
  6.5 / 1.9 — the decomposition is the cost, so amortize it. `output_index`
  kinds `mahal`, `mahal_q` (with its `quantile`), `pc_var`, `pc_share`,
  `pc_score` (over every feature) and `pc_loading` (its own column).
- Rust: `online_core::{Pca, EwCovStat::Mahal}`, `EwCovCfg::{mahal_quantiles,
  pca, pca_every}`; `EwCovModel::{mahal, pca}` and
  `EwCovModel::labels(names, stats, mahal_quantiles, pca)`.
- `tests/test_ew_cov_scores.py`: a Welford replay oracle for the whole
  stream (clock gaps, `max_dclock`, zero and null weights, skipped rows), a
  numpy `eigh` oracle with the continuity rule at every refresh, χ²
  calibration and a 3-factor recovery at 200k rows, a covariance switch,
  and the chunk / save-load / predict / expression / runner / TOML contract.
- **`ew_class`: Gaussian classification on per-class `ew_cov` moments**
  (`po.spec.ew_class`, `docs/ENHANCEMENTS.md` E39, `docs/PLAN.md` task 27).
  A label column (`label=`) and its declared `classes=` in place of a
  numeric target; one exponentially weighted Gaussian per class, scored by
  Bayes' rule *before* the row is learned. `covariance="full"` (default)
  gives each class its own covariance (QDA), `"shared"` pools them by the
  class weights (LDA, one factorization per row), `"diagonal"` keeps the
  variances (naive Bayes). `precision_prior` (required) is the per-class
  ridge that makes a class scoreable from its first row and fades like
  `partial_corr`'s. Outputs: `class` (String, null before `min_periods` or
  before any class has been seen), `p_<class>` for every declared class
  (exactly 0 for a class no row has carried), `n_eff` (every accepted row,
  labelled or not), and `coef` = the class means (`coef_<class>_<feature>`
  after `unnest`; `coef_index`'s `target` is the class). A null label
  scores the row and learns nothing from it — the late-label case; a value
  the spec does not list raises, naming the row, the value and the classes;
  integer, boolean and categorical label columns are read through their
  text (`classes=["0", "1"]`). Residual diagnostics are refused by name, as
  for the clusterers. Measured at 200k rows, six features, three classes
  with their own covariances: within 0.001 of the Bayes rate the generating
  parameters allow, posteriors calibrated to 0.01; 0.9 / 1.8 / 5 Mrows/s
  full / shared / diagonal (k = 6), 1.6 / 3.2 / 6.9 at k = 2.
- Rust: `online_core::{EwClass, EwClassCfg, Covariance}`,
  `online_core::quad_forms_logdet` (every quadratic form and the
  log-determinant off one Cholesky), `ModelState::EwClass` (schema still 2);
  `online_polars::ModelKind::EwClass { classes, covariance, precision_prior }`
  and the TOML `type = "ew_class"` with `targets = ["<label column>"]`.
- `tests/test_ew_class.py`: a replay oracle of the per-class recursion in
  the core's operation order (weights, means, `n_eff` bit-exact; posteriors
  to 1e-9 through numpy's `slogdet` / `solve`) over null labels, null
  features, zero and null weights and a capped irregular clock; the Bayes
  rate and calibration at 200k rows; LDA ≡ QDA on a shared covariance, QDA
  alone seeing a spread, a full covariance alone seeing a correlation, a
  class swap relearned; and the chunk / save-load / predict / groups / grid
  / coef / expression / lazy / runner / CLI / refusal contract.
- **`coef` lists are finite-or-null inside the list too.** A slot with no
  value (an `ew_class` class no row has carried) is null in the list and in
  `ModelBank.coef`, where a NaN would have broken the frame's
  finite-or-null rule.
- **Constrained coefficients on `sgd` and `pa`** (`coef_min`, `coef_max`,
  `coef_sum`; `docs/ENHANCEMENTS.md` E40, task 28). A bound is a number for
  every slope or one per feature, `inf` for no bound on that side; the sum
  fixes the slopes' total. After every update the slopes move to the
  nearest feasible point — the Euclidean projection onto the box, the
  simplex (`coef_min=0.0, coef_sum=1.0`: long-only, fully invested
  weights), or any box with a sum — and the intercept is never constrained.
  `O(k)` per row for a box alone, `O(k log k)` with a sum; no new state, and
  a saved state loads unchanged. The fit starts from the projected zero
  (uniform weights on a simplex); a zero-weight or null-target row leaves it
  alone; under `scale_features=True` the bound is on the coefficient in the
  caller's units and `coef` reports what the projection returned. `pa`
  projects after each update, so its step no longer meets the margin
  exactly and a truth outside the set is never reached — keep `c` small. A
  sum the bounds cannot reach, a floor above a cap, or an infinite bound on
  the wrong side is refused by name, from Python, the plan and the CLI.
  Rust: `online_core::Constraint` (`lo`, `hi`, `sum`, and `project`) on
  `SgdCfg::constraint` / `PaCfg::constraint`; TOML `coef_min = [0.0, 0.0]`,
  `coef_max = "inf"`, `coef_sum = 1.0` under `[specs.model]`. Verified by
  a Python replay of both models and the projection, held bit-exact to the
  bank's `pred`, `n_eff` and `coef` over six constraint sets, three
  schedules and three PA modes, with nulls, zero and NaN weights and an
  irregular clock; and on 200k rows, Dirichlet weights recovered on the
  simplex to 0.005 and feasible to 1e-12 at every row
  (`tests/test_constraints.py`).
- **Coefficient reversion on `kalman`** (`revert_halflife`;
  `docs/ENHANCEMENTS.md` E41, task 29). The coefficient prior was a random
  walk: a learned slope stayed until new rows moved it, and its variance
  grew without bound over a run of null targets. With `revert_halflife` a
  slot decays toward zero with the clock — `β ← Φβ`, `P ← ΦPΦ + Q·Δclock`,
  `Φ = diag(2^(−Δclock/r_i))` — before each update, so a regressor active
  only in bursts is forgotten between them and the prior variance settles
  at `q_i·Δclock/(1−φ_i²)`: a mean-reverting (AR(1)) coefficient. A scalar
  applies to every slot including the intercept; a list is one halflife per
  slot, intercept first, and `inf` (the default) keeps a slot a random
  walk. Zero is zero in the standardized coordinates — "no effect" for a
  slope, "the target averages zero" for the intercept — and the default is
  bit-identical to before. A zero-weight or null-target row still advances
  the transition (it is clock), and `ModelBank.predict` propagates by the
  same `Φ` over the distance from the last learned row, capped by
  `max_dclock`, so it returns exactly what the next `fit_predict` row would.
  NaN, zero and negative halflives are refused by name, from Python, the
  plan and the CLI; `rls`/`ewridge` do not take the argument. Rust:
  `KalmanCfg::revert_halflife` (`serde(default)`: a saved state loads
  unchanged); TOML `revert_halflife = ["inf", 40.0, 40.0]`. Verified by a
  Python replay held to 1e-9 against the bank over thirteen configurations
  (per-slot and shared `P`, explicit `q`/`obs_var`/`p0`, nulls, skipped
  features, zero weights, no intercept, `standardize=False`, a capped gap);
  the shrink over an irregular clock with skipped rows exact to 1e-11; and
  on 300k rows with the exact-Bayes process noise, a reverting filter
  tracks a sparse mean-reverting slope at 0.51× the random walk's
  tracking error (0.86× dense), a slot left at `inf` is within 0.2% of the
  unmodified filter, and a random-walk truth is still best tracked by the
  random walk (`tests/test_kalman_revert.py`).
- **`seqtest`: a sequential test of a sign, by betting** (`po.spec.seqtest`,
  `docs/ENHANCEMENTS.md` E42, task 30). Not a regression: per target it keeps
  two e-processes — the wealth of a gambler betting the next sign is
  positive, and of one betting it is negative, each staking the
  Krichevsky–Trofimov fraction `max(0, (n⁺−n⁻)/(n+1))` of the counts so far
  — so `log_e_pos ≥ ln(1/α)` rejects "no more likely positive than negative,
  given the past" at level α by Ville's inequality, read at any row, as
  often as you like, with no distribution assumed. Fields, all as they
  stood *before* the row: `log_e_pos_<t>`, `log_e_neg_<t>`, `n_pos_<t>`,
  `n_neg_<t>` (`i64`) and `n_eff`; a zero, null or NaN is a tie that bets
  and counts nothing. **With `a` and `b` it compares two specs of the
  bank**: the sign tested is `|resid_b| − |resid_a|` (positive when `a` came
  closer), the fields are `log_e_a_<t>`, `log_e_b_<t>`, `wins_a_<t>`,
  `wins_b_<t>`, `a_suffix`/`b_suffix` pick a grid instance, and a row where
  either side is null is no trial. The bank runs in two phases — every
  other spec, then the comparisons, reading the residuals from the structs
  just assembled — and returns the columns in spec order; a refused chunk
  updates neither phase; `ModelBank.predict` compares the scored sides.
  `weight`, `halflife`/`lam`, `features` and every residual diagnostic are
  refused by name (a trial is a row; an e-process does not forget);
  `session` and `on_clock_reset="reset_state"` restart it. `coef_fields` is
  empty and `coef_index`/`ModelBank.coef` refuse it. The expression form
  runs column mode on its column and refuses `a`/`b` with the way to write
  the comparison. **`po.eval.seqtest(df, targets=, a=, b=, by=)`** is the
  same computation in polars expressions over a frame you already have,
  bit-identical to the bank in both modes. Rust: `online_core::{SeqTest,
  SeqTestCfg}`, `ModelKind::SeqTest { a, b, a_suffix, b_suffix }`,
  `ModelState::SeqTest`; TOML `type = "seqtest"`, `a = "ridge"`, `b =
  "kalman"`. Verified against a scalar replay (`tests/reference.py::
  seqtest_ref`) to 1e-12, the closed-form KT wealth `2ⁿ B(n⁺+½, n⁻+½)/π`
  through `math.lgamma`, the twin on a million rows, and the guarantee
  itself: over twenty thousand fair-coin streams, and twenty thousand
  dependent ones still under the null, the crossing rate of `1/α` stays
  under α at 0.05 and 0.01 (`tests/test_seqtest.py`).
- **`--dry-run` and `RunConfig::validate` build the bank**, so a duplicate
  spec name or a comparison naming a spec the bank has not got is reported
  before the input is opened, not on the first chunk.
- **`ModelBank.last_row(spec=None, group=None)`: the output row of the last
  row each group learned from, as a frame**, from a live bank or one loaded
  from a state file (`docs/PLAN.md` §11a, task 34). One row per `(spec,
  group)` — `spec`, `group`, then the spec's output fields unnested, so it
  is the `fit_predict` row field for field: `pred`, `sigma`, the metrics,
  the interval, `n_eff`, `coef` when that row carried it (a chunk's last
  learned row does; `coef()` has them otherwise). Specs with different
  fields stack with nulls (`diagonal_relaxed`), and `pl.concat` over the
  `last_row()` of many saved banks is a table of fits to compare — the
  reason it exists: a run's diagnostics no longer have to be kept from the
  last row of its output file. The state file carries the row (`Bank::
  last_row`, `LastRow` in Rust), an additive field with no format bump, so
  a file from 0.1.x loads and reports a null row, as does a group that has
  not learned from a row yet; a chunk that ends in skipped rows keeps the
  row before them, and `predict` never moves it.
- **`ModelBank.summary(spec=None, group=None)` and
  `ModelBank.describe(spec=None, group=None)`: what each group was fed, as
  frames**, from a live bank or a loaded state file (`docs/PLAN.md` §11a,
  task 35). `summary` is one row per `(spec, group)`: `rows_fed`,
  `rows_processed`, `rows_skipped`, `rows_learned`, `rows_zero_weight`,
  `weight_sum`, `clock_min`, `clock_max`, `last_clock`, `session_changes`,
  `clock_backwards`, `resets`. `describe` is one row per input column per
  `(spec, group)` — `column`, `role` (`feature`, `target`, `weight`),
  `count`, `null_count`, `mean`, `std`, `min`, `max` — over every row fed,
  counting a null, NaN, infinity or magnitude beyond `1e100` as the models
  do, as missing; a label column carries counts only and an unsupervised
  model lists its features. Undecayed and accumulated in row order
  (Welford), so chunking cannot move a bit; `predict` does not move them.
  The state file carries the summary (`Bank::summary`, `Bank::describe`,
  `DataSummary` in Rust), an additive field with no format bump: a file
  from before it loads and reports nulls for everything but
  `rows_processed` and `last_clock`, which the stream always kept, and
  never grows a summary — a count that began partway would read as the
  whole history. A loaded summary is checked against its spec and its own
  arithmetic (`Stream::restore`), so a file whose summary is not its spec's
  is refused, not reported. Costs about a nanosecond per input column per
  row.
- **The state-file tests made rigorous** alongside it: every facet of a
  bank (coefficients, last row, summary, column statistics) equal across
  save and load; a loaded bank re-saves byte for byte; every truncation and
  a sweep of bit flips of a real file are refused or loaded, never a panic;
  and a frozen 0.2.0 fixture (`crates/online-polars/tests/state_schema3.rs`)
  that the next layout change has to keep loading, with its summary and last
  row intact and its stream continued to the bit.

### Changed

- **`SCHEMA_VERSION` is 5** (`po.schema_version()`), up from 2 in 0.1.x, in
  three steps that are each additive with defaults — so **a 0.1.x bank file
  loads, continues the stream to the bit, and re-saves in the new layout**,
  and `MIN_SCHEMA_VERSION` is still 1. Schema 3 is `kalman`'s and `sgd`'s
  standardiser (below); schema 4 is the spec gaining `label_delay`, and a
  stream carrying the rows it has accepted but not yet learned from; schema
  5 is the spec gaining `group_close`, and a stream that closes on session
  keeping the session value of the span it is in. Nothing in a model's own
  state changed in 4 or 5 — the bumps are because every spec's bytes moved,
  which is what hard rule 5 asks to be told about. Each layout is frozen as
  a fixture with a real file's bytes (`state_v1.rs`, `state_schema2.rs`
  through `state_schema5.rs`); the schema-5 one carries a bank with two
  closed groups nobody has read, an `ew_cov` with a partly filled lag ring,
  and one of each new model mid-stream. The bank `format_version` is
  unchanged at 2. A 0.1.x build cannot read a file saved by 0.2.0, as
  before for any newer schema.

- **Residual diagnostics are refused for a model that predicts no target.**
  `ew_cov` already refused `emit_selected` and `emit_averaged`; it,
  `kmeans`, `micro` and `ew_class` now refuse `emit_sigma`, `emit_resid_z`,
  `emit_metrics`, `resid_quantiles`, `emit_autocorr`, `emit_drift` and
  `conformal` too, by name
  (`"emit_sigma does not apply to ew_cov (it has no predictions, so no
  residuals)"`), where `ew_cov` used to accept the flag and silently emit
  nothing for it. A spec that set one of them on `ew_cov` must drop it.
- `Decay::factor` computes `exp2(-d/h)` rather than `0.5.powf(d/h)`. A
  release build already did (LLVM rewrites the one into the other), so no
  released number moves; a debug build now agrees with it bit for bit, and
  so can a reference in another language.
- **The new families surveyed and tuned, bit for bit** (`docs/PERFORMANCE.md`
  §13, task 31). Every output is unchanged — two dumps over every family,
  with groups, weights, `predict` and chunk ends, compare bit-identical
  against the previous build — and, per 400k rows at k = 20 on one thread:
  the default `ew_cov` (mean, std, corr: 230 statistics) 758 → 222 ms, the
  full-covariance `ew_class` 1510 → 808, `ew_cov` PCA at `pca_every=100`
  332 → 162, `micro` 37 → 24, the simplex-constrained `sgd` and `pa`
  179 → 157 and 169 → 149, `kalman` 238 → 225. What changed: `ew_cov`
  takes `k` square roots per row for its correlations rather than
  `k(k−1)`; `ew_class` keeps one Cholesky factor per class and
  refactorizes only the class a row learns; `kalman` and the constraint
  projection reuse per-row scratch instead of allocating; a model with no
  predictions no longer carries residual tracking; and the bank feeds each
  (spec, group) through its stream in runs sized to the cache with a
  slot stride that is an odd number of cache lines, so a wide model's
  speed no longer depends on the caller's chunk size — a 65 536-row chunk
  used to run the default `ew_cov` 2–3× slower than one of 65 552. Output
  validity is assembled as a packed bitmap, and a single-group chunk is
  copied rather than scattered. Thread scaling at 14 threads over 64
  groups: `ew_cov` 276 → 152 ms, `ew_class` 324 → 191 per 800k rows.
- **`kalman` and `sgd` standardize with a diagonal accumulator**
  (`EwDiag`; task 33). Both kept a full exponentially weighted covariance
  of the features and read only its diagonal — O(k²) of co-moment updates
  a row for k variances. The replacement is that diagonal, operation for
  operation, so every output is unchanged to the bit (a dump over twelve
  configurations, with groups, weights, two targets, a save/load mid-stream
  and `predict`, compares bit-identical against the previous build), and,
  per 400k rows on one thread: `kalman` at k = 20 223 → 179 ms, at k = 50
  1065 → 908; `sgd` with `scale_features` at k = 20 109 → 62, at k = 50
  279 → 121. **State schema 3.** The two models' serialized layout changed,
  so `SCHEMA_VERSION` is 3 (`po.schema_version()`); bank files written by
  0.1.x (schema 2) still load — a schema-2 `kalman` or `sgd` state is
  converted by taking the diagonal it was already using, and continues the
  stream identically — and a real 0.1 bank file is frozen as a fixture
  (`crates/online-polars/tests/state_schema2.rs`) alongside the schema-1
  one. The bank `format_version` is unchanged at 2. A 0.1.x build cannot
  read a file saved by 0.2.0, as before for any newer schema.
- **README *Performance*: the other families** — a second table
  (`scripts/benchmark.py --markdown`) for conformal intervals, `sgd`, `pa`
  and the simplex, `kalman` with reversion, `ew_cov` with and without the
  Mahalanobis distance, the three `ew_class` covariances, `kmeans`,
  `micro` and `seqtest`; the regression table regenerated on the same
  build.
- **A documentation pass over everything** (task 58). Each of the twenty
  model sections in the README now links to its builder in the API
  reference, whose docstring lists every keyword with its default, and to
  its Rust module, whose comment states the recursion; the README gains a
  table of contents and groups what a stream needs before a bank sees it
  (*Preparing a stream*) and what a bank can tell you afterwards (*Reading
  the fit*). Every builder docstring was checked against the code that
  reads it, so a default in the reference is the default the model uses.
  `docs/README.md` is new and says which document to read for what; every
  document under `docs/` opens with a dated line saying what became of it,
  and `docs/STATE-WORKFLOW.md` opens with the four-step workflow itself
  rather than the research behind it. Nothing that runs changed.

### Fixed

- **A review of the E54–E64 batch, and every item it found**
  (`docs/REVIEW-E54-E64.md`, task 57). Twenty-nine items: twenty-eight
  fixed, each with the test that catches it, and one made and then reverted
  (below) when CI showed what it cost. Four were wrong answers rather than
  missing guards, and three moved a golden.

  - **`ew_cov` lags: a bank saved before the ring was full never filled it
    again.** The ring's depth was read back from `VecDeque::capacity()`,
    which a clone or a msgpack round-trip shrinks to the length it holds, so
    a save taken on a short stream — or just after a session change or a
    capped gap, both of which empty the ring — left the deeper lags decaying
    to nothing for the rest of the run.
  - **`rcov`: a clock break inside a block corrupted the estimate.** A gap
    over `max_dclock`, or a session change, dropped the end-jitter ring
    instead of closing the stretch: the `m` returns waiting in it were lost
    and the first return after the break was emitted `m + 1` times, with the
    reported `n` unchanged so nothing downstream could tell. A break now
    splits the block into **stretches**, each closed the way the last one
    is, and the lagged sums add over them — so no product pairs two returns
    across the break, and an unbroken block is unchanged to the bit.
  - **`hmm`: `min_periods` withheld the row from the filter, not just from
    the output.** A warm-up row was never learned from, and under decay an
    `n_eff` that plateaued below the threshold meant a filter that never
    learned at all — every row null, for ever. It now gates the report
    alone, as it does in every other model here.
  - **`bocpd`: a hazard column value of 1 or less silently dropped the
    row.** It reported nulls and left the posterior where it stood while
    `n_eff` counted it. Such a value is now refused naming the row (null
    still falls back to the spec's own `hazard`), and a row whose predictive
    cannot be evaluated is counted in `solve_failures`.
  - **`predict` reads the targets slot** where a model takes a parameter
    from it: `bocpd`'s `hazard_col` and `hmm`'s `exog_tvtp` used to answer
    from the configured default, so `ModelBank.predict` disagreed with
    `fit_predict` on every row where the column differed. Both now give the
    step's answer, and the `predict == step` contract tests it with a column
    that varies.
  - **`hmm` and `corrchange` did not decay `n_eff` on a zero-weight row**,
    so `min_periods` quietly meant a different number of rows for them after
    any weightless stretch (hard rule 8). The model contract now checks the
    recursion against zero-weight rows for every model, without naming a
    decay: a zero-weight row must advance the clock and nothing else.
  - **`label_delay` replayed across a capped gap after the ring was
    cleared.** Only the matured rows were released on a gap over
    `max_dclock`, so the ones still waiting were learned *after* the models
    dropped their row-lagged state — pairing rows across the very break the
    clear was for. All pending rows are now released on a capped gap, as
    they already were on a session change.
  - **`prep.refresh_time` returned the `by` column as text** whatever it
    came in as, so the result did not join back to its own input (and did
    not match the schema the lazy plan declared).
  - **A high-water mark is now refused in both directions.** A mark written
    under an integer key column and read under a text one let through
    exactly the groups it exists to refuse (`"9" > "10"` bytewise); the flag
    is saved with the bank.
  - Validation gaps closed, each with the case that reaches it: `bocpd`'s
    `prior_scale` (positive, symmetric, positive definite) and `prior_mean`
    (finite); `hmm`'s given `covs` (symmetric and positive definite — a
    state with no density takes no responsibility for any row);
    `corrchange`'s `crit`; `rcov`'s `window`, `block_rows` and `max_bandwidth` against
    `bandwidth`; `deco`'s block list written by hand (a duplicate name, an
    empty list); `corr.nearest` on non-finite input and `max_iter = 0`;
    `corr.shrink` on fewer than two rows; and `sim.regimes` normalises a
    transition row that `np.allclose` accepts but `rng.choice` does not.
  - One item was fixed and then **reverted**: renormalising `bocpd`'s
    run-length log-joint is exact on paper, but `z` comes out of `ln` and
    libm's last bit differs between platforms, so feeding it into the state
    made a bank saved on macOS continue differently on Linux. A libm result
    may be compared or reported; putting one into the state costs
    cross-platform reproducibility, which is worth more than the tidiness.
  - Documented rather than changed, with a test pinning each: ties in
    `refresh_time` are broken by row order; a zero-weight `corrchange` row
    is reported as if it would be learned; `eig_vecs` are signed for
    continuity with the previous *closed group*; a `Categorical` group key
    is ordered bytewise, so a frame sorted by its physical order is refused.

## [0.1.1] — 2026-09-04

A faster chunk plan and a guide to the chunk size. Every number a model
produces is unchanged.

### Changed

- **The chunk plan: every phase parallel, and no stride** (`docs/PERFORMANCE.md`
  §12, P9–P11). A spec's columns are gathered once, group after group, so
  each stream reads a contiguous run; output fields are built one job each
  into `Vec<f64>` + validity; columns are read in parallel, multi-chunk
  columns copied per arrow chunk, and an integer group key is bucketed by
  its value rather than cast to text (the keys and output are identical, and
  a test says so). Measured on a 400k-row chunk over 64 groups at 14
  threads: 37 → 17 ms; the README's 12M-row grouped workload 3.25 → 2.48 s.
  Below 4096 rows a chunk's columns and fields are done on the calling
  thread, so the expression plugin's small `.over()` groups do not fan out
  for nothing. Every output is bit-identical; the golden, chunk-invariance
  and oracle suites are unchanged.
- **README: a *Chunk size* guide** under Parallelism — what `chunk_rows`
  does and does not change, and a sweep from 20k to 2M rows on interleaved
  and group-sorted data. The section's memory numbers are now peak
  footprint (`/usr/bin/time -l`), where they had been RSS with the
  memory-mapped input counted in. The README's measured numbers are
  regenerated on this build.
- **`benchmark.yml` keeps both tables in its artifact** (throughput and
  thread scaling), so two runs can be compared without the browser.

## [0.1.0] — 2026-09-03

First release.

### Models

Ten online regression models plus streaming moments, all on exponentially
weighted **mean-form** accumulators with centered (Welford) co-moments:
`ewridge`, `rls`, `lasso`, `kalman`, `huber`, `quantile`, `sgd`, `pa`, `ftrl`,
`holt`, and `ew_cov`.

### Interfaces

Three, with identical numerics: a Polars **expression plugin**
(`pl.col("y").online.ewridge(...)`; in-memory only, and it warns so since —
see *Changed* below), a chunk-fed **`ModelBank`** with O(state)
memory that reports what it holds (`groups()`, `rows_seen()`) and can forget
stale groups (`drop_groups()`), and a standalone **CLI** (parquet in, parquet
out, TOML config). The Python surface is typed: PEP 692 keywords on the
builders and the namespace, and `po.online(expr)` for type checkers, which
cannot see a registered namespace.

### Parallelism

One task per (spec × group) per chunk on the bank's own thread pool, sized
by **`POLARS_ONLINE_MAX_THREADS`** (unset: one per core; read when the pool
is built, at the first bank call; `po.thread_pool_size()` reports it).
Polars' readers and writers stay on polars' pool, `POLARS_MAX_THREADS`,
which also sizes what its reader holds in flight — so a run can keep polars
small for memory and give the bank every core, and the README's
*Parallelism* section measures why. A value that is not a count is refused
by name. Thread count changes speed and nothing else; a test runs the same
stream at 1 and 8 threads and requires identical output.

### Guarantees

- Predictions are out-of-sample by construction.
- Chunk invariance: 1 chunk or 1000 produces identical output, as does saving
  state mid-stream and resuming. (`coef` is a reporting cadence and excepted.)
- `n_eff` means the same thing in every model, which is what makes
  `min_periods` portable across a bank.

### Diagnostics

`emit_sigma`, `emit_resid_z`, `emit_drift` (Page-Hinkley), `emit_metrics`
(ic / r² / hit rate), `emit_autocorr`, `resid_quantiles` (P²),
`emit_selected` and `emit_averaged` for online model selection and averaging.

### Verified against [river](https://riverml.xyz)

FTRL's z/n recursion to 1e-12; Kalman ≡ `BayesianLinearRegression` to 3.6e-15;
`EwCov` ≡ river's Welford statistics exactly. Two documented places where the
libraries legitimately differ are pinned by tests rather than left as
surprises.

### Known limitations

- `polars>=1.34.0,<2`. The floor is measured (`LazyFrame.collect_batches`,
  which the streaming paths read with, arrived in py-polars 1.34.0; see
  *Changed* below); the ceiling is a bet that 1.x keeps the interface, hedged
  by a version-negotiated plugin ABI that refuses to load rather than
  misbehave and by a weekly canary against the latest polars. The Rust
  `polars` inside the wheel is pinned exactly, but it never meets the user's
  copy — data crosses on the Arrow C Data Interface. The README's
  *Versioning and the Polars pin* has the matrix.
- Requires Python 3.12+ (`abi3-py312`).
- Wheels for macOS (arm64, x86_64), Windows x64 and Linux (x64 glibc and
  musl, aarch64 glibc); anything else builds from the sdist with a Rust
  toolchain.

### Before the release

*The entries below were written as the code evolved, before anything was
published; they describe changes relative to earlier development snapshots,
not to a released version, and stay because they record why things are the
way they are.*

#### Added

- **`online.unnest(specs)`: a bank's output as flat columns, the
  coefficients named.** `lf.online.unnest(specs)`, `df.online.unnest(specs)`
  and `po.unnest(frame, specs)` take each spec's struct column apart in
  place — scalar fields under their own names, each `coef` list as one
  column per coefficient named on the field grammar (`coef_y_intercept`,
  `coef_y_x1__r0.5@h500` beside `pred_y__r0.5@h500`). `specs` may be the
  spec dicts, a `ModelBank`, or the path of a saved state; a parquet the
  CLI wrote reads back flat through `pl.scan_parquet(..).online.unnest(..)`.
  The names come from the new **`polars_online.spec.coef_fields(spec)`**:
  every coefficient with the `coef` field it sits in, its `position` there,
  its column `name`, and `target`, `halflife`/`lam`, `ridge`,
  `feature_set`, `lambda`, `term` — rendered by the same Rust code as the
  field names (`online_polars::coef_fields`, `CoefField`). `coef_index` is
  unchanged and is now derived from it.
- **A weekly native leak check in CI** (`.github/workflows/leakcheck.yml`,
  PLAN task 18): `scripts/leakcheck.sh` under `leaks` on macOS and valgrind
  on Linux, Mondays and on demand; nothing gates on it, a red scheduled run
  is the report. Wiring it showed the script's earlier "0 leaks" was a blind
  check — pymalloc's arenas are invisible to both tools — so it now runs
  under `PYTHONMALLOC=malloc`, counts differentially (1 iteration against
  1000) and has a control mode that leaks one object per iteration and must
  be caught; the job runs the control too. What it cannot see, and says so:
  memory from polars' allocator, i.e. the Rust side, which
  `tests/test_ffi_memory.py` covers by RSS.
- **An API reference, built from the docstrings with Sphinx** (`docs/reference/`;
  `uv run --group docs sphinx-build -W docs/reference docs/_build/html`), in
  the gate and CI with warnings as errors, and published to GitHub Pages
  from `main`: <https://hgilde.github.io/polars-online/>. The `docs`
  dependency group (`sphinx`, `furo`) is separate from `dev`. The first
  build found four docstrings that were not valid reStructuredText; fixed.
- **`ModelBank.coef(spec, group=None)`: the coefficients behind a fit, as a
  frame**, from a live bank or one loaded from a state file — one row per
  `(group, instance, position)` with `coef_index`'s `target`, grid values
  and `term`, so `bank.coef("ols").pivot("term", index=["group",
  "instance"], values="coef")` is the betas per group. The values are what
  the output's `coef` field reported on the last row each group learned
  from (the fit after that row, which the next `pred` is computed from);
  null before the group's first solve — the solve schedule's decision, not
  `min_periods`', which gates `pred` alone, so the frame carries `n_eff`
  for how much weight is behind each fit; an empty frame for a group the
  bank has never seen; `ValueError` for `ew_cov`. Rust: `Bank::coef` and
  the `Coef` row. Before this, the betas of a saved state were reachable
  only through `predict` on a one-row frame or a hand solve over `gram()`.
  The README's new *Saving, loading and reading a model* section shows
  save/load and the coefficients each in both the bank's form and the
  query's (`coef_index` + `list.to_struct` for the per-row path in polars).
- **`save_state=` on the plan: `lf.online.fit_predict(specs, load_state=,
  save_state=)`**, and on `df.online.fit_predict` and `po.fit_predict`. The
  state the execution ends in — after the last row the source fed the bank:
  the stream's end, or the `n` rows of a `head(n)` — is written to the path
  when the run ends, atomically (`ModelBank.save`), as the same bytes a bank
  fed those rows saves and `po.run(save_state=)` writes. `load_state` and
  `save_state` may be the same path, for a resume in place. The plan stays
  pure, and that is what makes the write safe: polars runs a plan's source
  once per use in a query — twice, on two threads, under a self-join,
  `pl.concat` or `pl.collect_all` of two sinks — and every run writes the
  same bytes. Nothing is written by a run the caller abandons or one the
  bank ended with an error; a node after the bank failing does not stop the
  bank, so the state is written then (`po.run` saves only after its output
  is committed). `docs/STATE-WORKFLOW.md` has the measurements and the
  rules.

- **`lf.online.fit_predict(specs)` — the bank as a polars source.** A
  `LazyFrame` in, a `LazyFrame` out: executing it (`collect`,
  `collect_batches`, `sink_parquet`, …) streams the plan's rows through a
  fresh `ModelBank` in `chunk_rows` chunks, so a query with the bank in it is
  O(chunk) in memory — where the expression plugin in the same query is
  O(data) in either engine, because polars calls a user expression once with
  its whole column. Bit-identical to `po.run`'s output; 12M rows in 2.8 s at
  0.78 GB live (the plugin: 14.4 s, 7.3 GB). Filters, selections and `head`
  after the bank are pushed into the source and honoured there — a filter
  after never changes what the bank learns from — and a selection reaches
  the input scan. The plan is pure: every run starts from the specs' state
  or `load_state` (and `save_state=`, below, writes where it ends). Also
  `lf.online.predict(bank)` to
  score against a bank or a state file, the eager twins
  `df.online.fit_predict(specs)` / `df.online.predict(bank)`, and
  `po.fit_predict(frame, …)` / `po.predict(frame, bank)` for type checkers.
  Rides on polars' IO-plugin interface (`register_io_source`), documented
  but marked unstable by polars (`docs/RELEASE-READINESS.md`).
- **`ModelBank.predict(df)`** scores a frame against the bank exactly as it
  stands and updates nothing: no clock advance, no decay, `n_eff` frozen. Row
  `i` carries what `fit_predict` would have reported had it been the next row
  of the stream — the same fields, the same values — every row scored from the
  same state, with the clock distance measured from the last row the bank
  learned from. The target column is optional (then `resid` is null), `weight`
  is not read, unknown groups score null, and the stream's session and clock
  policies still hold. Concurrent `predict` calls are fine; a `fit_predict`
  racing one is refused. Also from the runner, as `po.run(predict=True)`, the
  TOML key `predict = true`, and the CLI flag `--predict` — each needs a
  loaded state and refuses `save_state` (the keyword and the flag drop a
  config's own `save_state`, so one TOML serves both the learning and the
  scoring run). Roughly twice the throughput of `fit_predict`.
- **`OnlineModel::predict`** (Rust, `online-core`): the step without the
  step, implemented by every model and held to `predict == step` row by row
  in `tests/model_contract.rs`.
- **The runner reads and writes parquet, ipc, csv and ndjson**, told from
  the extension (`.parquet`/`.pq`, `.ipc`/`.arrow`/`.feather`, `.csv`,
  `.ndjson`/`.jsonl`) or named with `input_format=` / `output_format=` (TOML
  keys of the same names, CLI `--input-format` / `--output-format`). CSV
  cannot hold the bank's struct columns, so there each spec is flattened to
  `<spec>.<field>` columns and `coef` is a JSON list;
  `pl.col("ridge.coef").str.json_decode(pl.List(pl.Float64))` reads it back
  bit-exact.
- **`po.run(input=...)` takes any source py-polars can stream**: a path
  (globs and cloud URLs as `pl.scan_*` takes them), a `LazyFrame` — any query,
  including one with a Python UDF — a `DataFrame`, or any iterable of
  `DataFrame`s in stream order. The reading is py-polars' own
  (`collect_batches`), so a CSV streams through the wheel's SIMD parser;
  frames handed in are taken as they come, `chunk_rows` chunking what polars
  reads. Also `keep_columns=` to select input columns before the bank (and
  before the scan reads them), and `progress(rows, chunks)`, called after
  each chunk; an exception raised in it or in the input iterator surfaces as
  itself and no output is published.
- **Rust:** `online_polars::run(bank, Input, Output, RunOptions, progress)`
  is the pipeline the CLI and `po.run` share — `Input::Lazy(LazyFrame)` or
  `Input::Batches { frames, schema }` in, `Output::File { path, format }` or
  `Output::Batches(callback)` out — with `run_config_on(cfg, Input, ..)` for
  a `RunConfig` over an input the caller already has, `Format`
  (`from_path`, `scan`, `name`, `ALL`) and `DEFAULT_CHUNK_ROWS`.
  The three stages now overlap and a plan is read in one streaming pass
  instead of a `slice().collect()` per chunk, so on parquet the same run is
  **1.6–2.7× faster than before** (`po.run`, 3M rows: 1.93 → 0.72 s with
  groups interleaved, 3.30 → 2.12 s group-sorted; the CLI 2.14 → 0.83 s and
  3.84 → 2.55 s). The extension grows 4% for the three extra formats
  (gzipped 18.8 → 19.8 MB; wheel 19.8 → 20.8 MB; CLI 51 → 53 MB); no new
  dependency outside polars. Measured in `docs/PERFORMANCE.md` §10.

#### Changed

- **The bank's thread pool is its own, sized by `POLARS_ONLINE_MAX_THREADS`**
  (`crates/online-polars/src/pool.rs`), where it used to be rayon's global
  pool and `RAYON_NUM_THREADS` — a name that said nothing about which pool
  it was next to `POLARS_MAX_THREADS`. `RAYON_NUM_THREADS` now reaches
  nothing here: the per-core default is spelled out rather than left to
  rayon, and `tests/test_portability.py` checks that neither it nor
  `POLARS_MAX_THREADS` sizes the bank's pool. The runner's parquet page
  encoding and NDJSON serialization moved the other way, onto polars' pool
  (`polars_core::runtime::THREAD_POOL`, already in the tree), so that
  `POLARS_MAX_THREADS` is polars' readers *and* writers in every form.
  `po.thread_pool_size()` is new, the mirror of `pl.thread_pool_size()`.
- **Every public entry point documents its failure modes, and they follow
  one contract** (`polars_online.__doc__` states it): a file problem is
  the `OSError` subclass for what went wrong, naming the path; a parameter,
  spec or column problem is `ValueError` naming the spec, parameter or
  column; the wrong kind of object is `TypeError`; a name or position that
  is not there is `KeyError`/`IndexError`; a bank used from two threads is
  `RuntimeError`; inside a plan, a run-time error is polars'
  `ComputeError` carrying that message. Rust: `# Errors` on `Bank::new`,
  `fit_predict`, `predict`, `run_config`, `run_config_on` and `run`;
  `cargo doc` builds without a warning. What did not fit the contract
  was changed to:
  - **An unknown key in a spec, a `po.run` config or a CLI TOML is
    refused**, naming the keys there are (the CLI with the line), where a
    misspelt `halflfe` used to fall silently back to the default.
    `Spec`, `ModelKind` and `RunConfig` are `deny_unknown_fields`.
  - `ModelBank.load` raises `FileNotFoundError` (or the `OSError` subclass
    the platform gives, e.g. `PermissionError` for a directory on Windows)
    for a path it cannot read and `ValueError` for a file that is not a bank, a
    newer build's file (now told from garbage by its envelope), or a spec
    mismatch — it raised `OSError` for all of them.
  - `po.run` raises the `OSError` subclass for an unreadable `load_state`,
    an unwritable output or `save_state`, each naming the path, and checks
    `save_state`'s directory *before* the run, so a typo there no longer
    costs the run and the state. `config=` that is not a dict, a path or
    `None` is `TypeError`; `chunk_rows < 1` is `ValueError` on every surface.
  - A spec position out of range (`ModelBank.gram(3)`, `groups(3)`, …) is
    `IndexError`, not `ValueError`; every bank method, not just
    `fit_predict`, gives the "bank is busy" `RuntimeError` when another
    thread holds it.
  - A chunk the bank refuses leaves no empty new groups behind: `groups()`
    lists only what the bank has learned from.
  - `eval.unpack` on a struct with no `pred_*` fields is `TypeError` naming
    the fields it found; `rolling_metrics(window=0)` is `ValueError`; a
    non-numeric `clock` there is `TypeError`.
  - Rust: `online_polars::Gram` is exported like the other bank types.
- **`load_state=` on the plan, and `predict(path)`, read the file when the
  plan is built**, not each time it runs: the plan carries the state, as
  `df.lazy()` carries a frame, so a plan collected twice gives the same
  frame whatever happened to the file in between, and `load_state=p,
  save_state=p` used twice in one query cannot race one run's load against
  the other's write. Build the plan again to pick up a newer file.
  `predict(bank_object)` still scores the bank as it stands when the plan
  runs.
- **`head(n)` on the plan feeds the bank exactly `n` rows.** The source
  applied polars' pushed slice to its output and fed the bank the whole
  chunk the `n`th row fell in; it now trims the input chunk, so the state
  after a `head(n)` is the state after `n` rows. The numbers are unchanged
  except `coef`, reported on each chunk's last row, which now lands on the
  `n`th row.

- **The expression form warns on every use** (`docs/PLAN.md` §6). Each
  `pl.col("y").online.<model>(...)` call now issues
  `polars_online.InMemoryExpressionWarning`, new and exported: polars hands
  a stateful user expression its whole column in either engine, so that
  form is O(data) — 7.3 GB at 12M rows against 1.35 GB for
  `lf.online.fit_predict([spec])` in the same query — and a reader who took
  it for the streaming form learned otherwise from a memory profile. The
  warning says why, names the plan to write instead, and gives the one-line
  filter for a frame in memory on purpose; it is a `UserWarning` because a
  `DeprecationWarning` is hidden outside `__main__`, which is exactly the
  pipeline module where it matters. The README shows the two forms side
  by side in a closing note. Nothing else moves: the expression still runs,
  `po.online` is still exported, and the numbers are the same bits.
- **`polars>=1.34.0,<2`** (was `>=1.28.1`). `po.run` over a path or a plan
  has read with `LazyFrame.collect_batches` since the runner became
  format-agnostic, and so does `lf.online.fit_predict`; py-polars added it
  in 1.34.0, and on 1.28.1–1.33 those calls failed with an `AttributeError`
  the latest-only canary could not see. The whole suite passes on 1.34.0,
  1.38.1 and 1.44.1 with identical numbers; `ModelBank` and the expression
  plugin alone still work from 1.28.1.
- **`lasso`'s `lam_selected_<target>`** is reported as it stood *before* the
  row — the λ the row was scored with — rather than after the row's error
  joined the selection. A one-row shift in that column, which makes it
  identical between `fit_predict` and `predict`.
- **`Step.coef`** (Rust) is gone: it was never `Some`; coefficients are read
  through `coefficients()`.
- The busy-bank message now says the bank "is in use on another thread" and
  that concurrent `predict` calls are fine.
- **Rust runner API:** `run_lazy` is `run` and takes an `Input`; the progress
  closure returns `PolarsResult<()>` (an `Err` stops the run) instead of
  `()`; the native module's `run_config` is `run_config_frames` (the Python
  side reads, Rust fits and writes). `po.run`'s signature and TOML keys are
  unchanged, with the new keywords optional.
- **`rls` is 20% faster at k=20 and 57% faster at k=50** (model arithmetic;
  1.63M → 1.93M rows/s through the bank at k=20). The per-row
  back-substitution summed each row in the one order that serialized it on
  the coefficient just solved; it now sums from the far end. A summation
  order is a rounding-level change: the golden signatures moved by at most
  1.2e-15, inside their 1e-12 tolerance.

#### Documented

- **The docs say what the bank is for a table in any row order.** It was
  introduced as "built for ordered event data"; row order reaches a bank's
  fit only through decay, and with decay off (`halflife=inf`, `lam=1.0`)
  `ewridge` is least squares over every row seen — `numpy.linalg.lstsq` to
  2e-13 in any order, 1.4 GB against `lstsq`'s 3.97 GB at 6M rows × 20
  features from parquet. The README leads with both shapes and has an "Any
  row order" section; `tests/test_row_order.py` pins the claim. Documented
  with it, and pinned, a trap that is not fixed: a huge *finite* halflife
  inherits the `halflife/50` solve cadence and so solves once and stays
  there — `inf` is the no-decay setting and `solve_every` the throttle.
- **How to score without learning**: give the rows weight `0`, which freezes
  the coefficients bit for bit, rather than nulling the target, which does
  not. The README also states the cost — a zero-weight row still advances the
  clock, so `n_eff` decays while scoring and `min_periods` can blank the
  output.
- **An upstream `filter` costs a bounded window, not the data**
  (`docs/PERFORMANCE.md` §11). The plan form reads its input with polars'
  `collect_batches`; the streaming engine bounds what is in flight in
  morsels per thread, and for a predicate pushed into a parquet scan the
  morsels are whole row groups of what the filter keeps: the reader applies
  the predicate itself and the scan then restores the column order through
  a 7-slot-per-thread pipeline — 2.5 GB at 12M rows and 3.1 GB at 36M on
  14 threads when the filter keeps every row, 1.2 GB when it keeps half,
  0.7 GB on 2 threads, 0.38 GB with the predicate column first in the
  projection (the stage becomes a no-op; an accident, not a recipe) —
  against 0.65 GB with nothing upstream and 0.78 GB for the same filter
  written *after* the bank, where it is pushed into the source and applied
  per chunk. Filter after unless the model should skip those rows, and then
  give them weight 0 through `when/then/otherwise` (1.3 GB; 1.1 with
  `pl.Config.set_streaming_chunk_size(25_000)`, which shrinks any
  `with_columns` window, and the filter's only once such a node above the
  scan makes the reader split its row groups) rather than filtering.
  `.over()` and `sort` upstream are O(data), and `sink_batches` with the
  default engine collects its input on polars 1.x (`engine="streaming"`
  streams; 2.0 makes it the default). The
  engine's own map of which is which:
  `lf.show_graph(engine="streaming", plan_stage="physical")`. A filter run
  inside the source would be 0.81 GB with identical output; not added — a
  second `filter` differing only in memory, for a cost that is
  polars' column-reorder stage to remove.
- **Which surface is O(data)**, measured (`docs/PERFORMANCE.md` §11): the
  expression plugin — 2.0 GB at 3M rows, 7.3 GB at 12M, in either engine,
  because polars' streaming engine collects the input of any user
  expression before calling it. The bank, `po.run` and the CLI are flat at
  ~0.75 GB from 3M to 12M rows, nearly all of it polars' parquet
  read-ahead; `POLARS_ROW_GROUP_PREFETCH_SIZE=1` takes the CLI to 0.15 GB at
  the same speed.
- **The README is written to be read.** It opens with a summary of what the
  package does — the model table, the ways to run a bank, the stream
  semantics, the two guarantees, state as a file, diagnostics — and then
  keeps like with like: the loop, the query, the job and the expression form
  under one heading, the stream parameters under another, the coefficient
  and field-name material together. The facts are the previous README's;
  measurements stay where they decide something and otherwise point at
  `docs/`. Every python block still runs under the README harness in
  `tests/test_production_hardening.py`.

#### Fixed

- **Two writers of one state file in one process no longer share a
  temporary.** `atomic.rs` named its temporary sibling by pid alone, so two
  threads saving the same path at the same moment — `ModelBank.save` from
  two threads, or now a plan with `save_state=` used twice in one query —
  created and wrote *the same* temporary and the rename published a
  mixture. The name now carries a process-wide sequence number, so the
  destination is always the old file or one writer's whole file; the
  runner's output file is written the same way and is covered too. Held by
  a two-thread, fifty-round test that fails under the old name.

- **The runner (`po.run` and the CLI) no longer panics on a parquet with
  more than one row group.** A chunk that spanned a row-group boundary
  arrived as a multi-chunk frame, the bank's outputs are single-chunk, and
  the batched parquet writer handed arrow a record batch of mismatched arrays
  (`RecordBatch requires all its arrays to have an equal number of rows`).
  Polars writes 262,144-row groups by default, so any file longer than
  `chunk_rows` was affected; the tests had written every input in one row
  group. The chunks are now aligned before writing.

- **`coef` is null, never an empty list, before a model's first solve.** Rows
  between `coef_every` snapshots were already null; warmup rows were an empty
  list, which made `coef.list.get(position)` — the documented way to read one
  coefficient — raise "index out of bounds" instead of returning null.
- **`holt` accepts `level_halflife` on its own.** For Holt the level halflife
  is the spec's halflife — one knob under two names — but a spec that gave
  only `level_halflife` was refused with "one of halflife/lam is required",
  including the example in this project's own README.
- **Every polars dtype can now cross into the model bank.** A `Decimal` or
  `Int128` column *anywhere* in the frame — even one no spec named — aborted
  the process with `activate 'dtype-decimal' feature`, and `Int8`/`UInt8`/
  `Array` columns failed with a polars error naming neither the column nor the
  fix. The missing dtype features are enabled, so unused columns are carried
  through whatever they are, and narrow numeric columns (`UInt8`, `Decimal`,
  …) are usable as features, cast to `f64` and bit-identical to the `Float64`
  columns they came from. The extension grows 7% (gzipped 17.6 → 18.9 MB); no
  new dependency.

- **State and output files are written atomically** — a temporary sibling,
  then a rename into place. `ModelBank.save` used to truncate the destination
  and write into it, so an interrupted save (a kill, a full disk, a quota)
  left a truncated file *and* destroyed the last good state; a `--resume` loop
  then started the stream over. The CLI's output parquet is published the same
  way, so a run that fails halfway leaves the previous output intact instead
  of a headless parquet under its name. Saving now costs a filesystem sync
  (~4 ms on macOS, where `sync_all` is `F_FULLFSYNC`); save less often if that
  matters more than surviving a crash.
