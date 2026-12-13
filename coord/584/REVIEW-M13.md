# REVIEW M13: vector_ar, holt (ETS), stl (+ring), spectral, fourier

Read at `rheon/main` 3d174eac1: every line of `crates/rheon-core/src/{vector_ar.rs, vector_ar/{fit,reads,tails}.rs,
holt/ets.rs, stl.rs, stl_ring.rs, spectral.rs}`, `holt.rs`'s diff against v2.0.0 with the step it sits in, the wiring
(`rheon-polars/src/{spec/vector_ar.rs, bank/vector_ar.rs, windows/seasonal.rs}`, the stream's seasonal-clock and
own-wait paths), the Python builders (`_spec_vector_ar.py`, `_spec_trend.py`, `_spec_ar.py::spectral`,
`polars/_fourier.py`, `ops.py::stl/mstl`, `_bank.py::vector_ar`), the test modules by outline with the cases a finding
turns on read in full, the `MODELS`/`OUTPUTS`/`WINDOWS` rows and the CHANGELOG entries. Nothing was built or run in
Rust. Each number below is from a script in `.claude/coord/584/M13-evidence/` (line-for-line ports of the Rust named,
scipy 1.18.1 and statsmodels 0.15.0 as oracles); where a finding rests on reading alone it says so. The machine's load
was 23 while the timings ran, so read them as within a factor of two.

## Verdict

`vector_ar`'s least-squares core is right and well held: the one-factor algebra (every order from a leading block), the
Wald form and its five readings, the standard errors, the impulse responses' covariance and the Kish count in the
degrees of freedom all re-derive, and its F and χ² tails are accurate to 4e-12 against 50-digit values (more accurate
than scipy at 1e-286). `stl.rs` is a faithful translation, `fourier` is sound, and `spectral`'s recursion, its
Lomb-Scargle sums and its block algebra check out. The defects are where a model written and tested at "one row a
clock unit" meets the library's own promise of a clock: `holt`'s heuristic start stores a slope per row as a trend per
clock unit (34 off on the first prediction of an hourly series in seconds, 410 rows to recover); its damped trend is
its own process only at a step of 1; its fixed gains throw away all but the first row of a bucket; and `spectral`'s
window decides its edge on the summed double clock that `Stamp` was introduced to retire. `stl` refits a window that
a fixed dot product reads to 5e-16, once per component, at 1 ms to 3 s a row. The rest is smaller: `select` on rank-
deficient residuals, reads under a ridge, a duplicate of `crate::special`, guards that are absolute where the
neighbouring one is relative.

Counts: BUG 8, PRINCIPLE 7, TEST 1, DOC 1, USER 0.

## Findings

### M13-1 (BUG) `holt`'s heuristic start stores a slope per row as a trend per clock unit

`crates/rheon-core/src/holt/ets.rs:641-693` (`fit_start`, the trend set at `:670-672`, the replay at `:677-691`),
`:703-779` (`heuristic`, the line at `:767-778`), `:69-75` (`first_step`).

What is wrong. `heuristic` regresses ten values on `x = 1..10`, their row index, so its slope is the level's change
a row. `fit_start` stores it as `trend`, and `carried` (`:459-465`) multiplies `trend` by the clock step `s`. The two
are one number only where rows are one clock unit apart. The moving average and the phase means are also taken over
`m` consecutive held rows, which is a season only at one row a bucket. Every test of the start runs on a row clock
with `period = m` (`ets_tests.rs:387-431`, `tests/test_second_opinion_ets.py:263`).

Failure scenario (`M13-evidence/ets_heuristic_units.py`, a port of `heuristic`, `fit_start` and `learn`). An hourly
series, slope 0.05 a row, a daily season, noise 0.3, the same rows twice: on a row clock, and with `clock` in seconds
(`period="1d"`, half-lives times 3600). Without damping the recursion is unit-free, so the two should agree. Row
clock: first prediction after the start off by 0.37. Seconds: off by 34.2, rms 12.9 over the next 100 rows, 410 rows
until within twice the row clock's error. With the slope divided by the rows' step the two runs agree to 2.8e-14.

First principles. The trend is per clock unit everywhere else in the model; a start fitted to rows must be fitted
on their clocks. Fix: regress the ten values on their clock values (`Held::at`, already kept), which gives the slope
per clock unit and the level one `first_step` before the first row on any spacing; take the moving average and the
phase means over a season of the clock, or refuse the start (withhold with a reason) while the held rows are not one
a bucket (`phase[i] != i mod m`). Test: the start on a temporal clock and on `period != seasonal_periods`, held to
the row-clock run.

### M13-2 (BUG) `spectral`'s window decides its edge on the summed double clock

`crates/rheon-core/src/spectral.rs:793-902` (`learn_windowed`: `tau = win.clock` at `:802`, the eviction at
`:874-884`), `:1020-1022` (`left`).

What is wrong, by reading. A block leaves when `left(closed_both, tau - b.origin, width)`, both operands the model's
clock summed from `d_clock` in doubles. The ring beside it (`win.ring`) trims by the exact stamps
(`window.rs:1021-1033`, `Stamp::cmp_span`), and `clock.rs:299-309` states why: "a thousand steps of 1 ms come to
1.0000000000000007 s, so a row exactly one window old fell outside the window on some rows and inside on others
(review CB1)". `spectral`'s blocks bring that back. The tests' windows use steps of 0.5 or random steps
(`tests/test_spectral.py:166`, `spectral/tests.rs:476`), whose sums are exact or never land on the edge.

Failure scenario (`M13-evidence/window_edge.py`). Rows 100 ms apart, `window_size="10s"`, a block a row. Under
`closed="right"` the window should hold 100 rows; by the float edge it holds 101 on 34% of rows. Under `"both"` it
should hold 101 and holds 100 on 66%. The power then differs from scipy's periodogram of the window's rows by a
row's share, 1%, on those rows, and from the same window in every other windowed model.

Fix. Keep each block's first row's `Stamp` and evict by `closed.has_left(now, block.stamp, width)`, as the ring
does; the phases may keep the summed clock, which enters only as differences of nearby clocks. Test: a 0.1 step, a
window of a whole number of steps, both `closed` values, the row count held by `weight_sum` at unit weights and no
decay.

### M13-3 (BUG) The damped trend is its own process only at a clock step of 1

`crates/rheon-core/src/holt/ets.rs:592-613` (`learn`, the slope at `:606`); stated in `holt.rs:104-109`,
`python/rheon/_spec_trend.py` (*Seasons and damping*), `docs/MODELS.md:2451`.

What is wrong. Over `s` clock units a damped trend adds `φ_s·b` to the level and ends at `φ^s·b`. The update reads
the slope the level moved at as `(l' − l)/s` and averages it with `φ^s·b`. A row the model forecast exactly has
`l' − l = φ_s·b`, so the update moves the trend to `φ^s·b + h·(φ_s/s − φ^s)·b`: unchanged only where `φ_s/s = φ^s`,
which is `s = 1` or no damping. In error-correction form the trend should take `h·(l' − L)·φ^s/φ_s`.

Failure scenario (`M13-evidence/ets_damped.py`, part a; a port of `learn`). A noise-free damped series
(`φ = 0.8` a row, `b₀ = 2`) from its known start: predicted to 3.6e-15 with every row observed. With every other
target null (each learned row at `s = 2`): off by 0.110. The same rows an hour apart on a clock in seconds, every
half-life times 3600: off by 0.111, whatever `initial_trend` is given. With the slope read as `(l' − l)·φ^s/φ_s`:
7e-15 and 3.6e-15. So "a row with a null target ... gives the same level, trend and predictions as if it were
absent" and "the trend is per clock unit" both fail under damping, and a temporal clock is not the row clock
rescaled.

Fix. `slope = (l' − l) · φ^s / φ_s` (`(l' − l)/s` undamped, unchanged). At `s = 1` the factor is `φ/φ = 1`
exactly, so statsmodels' bits on a row clock stay. The Rust and Python written-out oracles
(`ets_tests.rs:102`, `test_second_opinion_ets.py:441`) share the `/s` form and so pass; add the noise-free process
as the oracle, at `s = 2` and on a clock in seconds.

### M13-4 (PRINCIPLE) The fixed forms' gain reads elapsed clock alone, so all but one row of a bucket is wasted

`crates/rheon-core/src/holt/ets.rs:45-49` (`fixed_gain`), `:551-621` (`learn`; `w_level` and `w_trend` are kept at
`:608`, `:615` and read by no gain).

What is wrong. Every gain is `1 − λ^gap` (at weight 1), the gain of a mean whose held weight is the one rows *at
this gap* would saturate at. For the level on an even clock that is the textbook constant. For a seasonal value with
`r` rows in a bucket, the first row of each visit meets a gap of nearly a season and takes the whole visit's gain;
the others meet a gap of one step and take almost none. A row at the last row's clock takes exactly 0 and is
dropped (documented, `ets_tests.rs:666`). The warm form of the same model, and every accumulator in the library,
is a weighted mean of observations.

Failure scenario (`M13-evidence/ets_rows_per_bucket.py`). 24 buckets a day, `seasonal_half_life` 7 days, noise 1,
the season's rms error after 60 days over 40 seeds, fixed gain against the weighted mean of the same rows at the
same decay: 0.231 against 0.231 at one row a bucket, 0.209 against 0.107 at 4, 0.209 against 0.027 at 60: `√r`
times noisier (7.63 at 60). Minute rows under an hourly bucket use one row in sixty.

First principles. A known start is a state with a saturated weight, not a different estimator: start `W` at
`1/(1 − λ)` (a phase's at its visits' saturation) and take the weighted-mean gain `w/(λ^gap·W + w)` the warm form
takes. At unit steps and unit weights that is `1 − λ`, statsmodels' recursion to a few ulps rather than to the bit;
if the bit-equality is wanted, take the fixed gain where `W` is at its saturation to the bit. Rows sharing a clock
then count as observations, as they do in the warm form.

### M13-5 (PRINCIPLE) `stl` and `mstl` refit a window each row, once per component, where one dot product reads the value

`crates/rheon-core/src/stl_ring.rs:263-303` (`step`, `emit`); `crates/rheon-polars/src/windows/seasonal.rs:176-205`
(`row`: a ring and a fit per `StlDef`, and a `StlDef` holds one `component`); `docs/WINDOWS.md:582-642`.

What is wrong. Without `robust` (the default) STL is linear in its window; `Stl::is_linear` and the test
`the_fit_without_robustness_is_linear` say so. The value an operator emits is then `w·y` for a weight vector fixed
by the settings, `W` and the position read. The operator runs the whole fit instead, and `trend`, `seasonal` and
`resid` of one decomposition are three operators with three rings and three fits (the guide's own example asks for
two). No document states the cost.

Measured (`M13-evidence/stl_linear.py`, `stl_embargo.py` part 2, `mstl_cost.py`; statsmodels' compiled loop, the
same operations). The filter built from `W` unit impulses equals the fit to 5.1e-16 of `max|y|` (p=24, s=7) and
2.8e-16 (p=12, s=11). One fit: 0.94 ms at the default window of a daily season of hourly rows (W=145), 42 ms for a
weekly one (W=1,009), 271 ms for that robust, 3.0 s for a daily season of minute rows (W=8,641), 215 ms for the
guide's MSTL of 24 and 168 (W=2,353): 31 minutes a component for one year of hourly rows. The dot product is `W`
multiplies.

Fix. For a linear decomposition, build the filter once when the run is built and emit `w·y`; share one ring and
one fit (or one set of filters) among operators that differ only in `component`; keep the per-row fit for `robust`
and state its cost in the docstring and `WINDOWS.md`. The value moves by rounding from statsmodels' bits; hold it to
the exact decomposition within the operations' bound, as `tests/reference_stl.py` already does for arm64.

### M13-6 (PRINCIPLE) A null inside the window shifts every later row one phase, and `stl` reports the splice as a decomposition

`crates/rheon-core/src/stl_ring.rs:5-9`, `:263-275`; `crates/rheon-polars/src/windows/seasonal.rs:5-18`;
`tests/test_stl.py:173` (the behaviour is tested as intended).

What is wrong. The module says a clock break empties the ring because "STL is positional, so a gap would shift
every phase after it". A null input is the same gap and is skipped instead: the rows after it sit one position
early in every cycle-subseries until it leaves the window.

Failure scenario (`M13-evidence/stl_embargo.py`, part 3). Hourly rows, period 24, season amplitude 5, noise 0.2,
one null at row 600. The seasonal's rms error is 0.088 before, 0.266 over the next 145 rows (max 0.957), 0.084 once
the null has left.

First principles. The rule the module already states for a break. Fix: a null on a row that is present either
empties the ring, as a break does, or holds its place (the loess takes a zero weight there, which Cleveland's
design allows and statsmodels' build does not, so it would be the model's own extension); the first is the one
line that keeps "exactly statsmodels on those W values" true.

### M13-7 (BUG) `select` reads a rank-deficient residual matrix as an exact fit and chooses it

`crates/rheon-core/src/vector_ar/fit.rs:322-331` (`ln_det_sse`), `:362-365` (`None => Some(NEG_INFINITY)`, before
FPE's own `df` check at `:375-378`), `:387-405` (`choose`).

What is wrong. With `k` series and `n` learned rows, order `q`'s residuals have rank at most
`df = n − (kq + 1)`, so `det SSE = 0` whenever `df < k`, on any data. The code reads that as "an exact fit, which
is then the best".

Failure scenario (`M13-evidence/var_select_early.py`). White noise, k=3, p=4 (true order 0), AIC and BIC alike:
order 1 at 5 and 6 learned rows, 2 at 8, 3 at 10 and 12, 4 at 14 and 15, each at `df` of 0 to 2; the criteria
first compare finite values at 16 rows. The row's predictions and `order` are that order's.

First principles. A Gaussian likelihood is defined where the residual covariance can be positive definite. Fix:
order `q` is a candidate only where `df_resid(q) >= k`; `−∞` stays for a singular matrix at such an order (a
noise-free series); with no candidate, `order` is null and the prediction is withheld `not_identified`. Test: the
chosen order on the rows before `df >= k`.

### M13-8 (BUG) Under a ridge, `emit_se_coef` and `ModelBank.vector_ar`'s reads apply least-squares formulas the spec itself refuses

`crates/rheon-core/src/vector_ar/fit.rs:183-198` (`sse`), `:520-556`; `vector_ar/reads.rs:162-255`, `:594-615`;
`crates/rheon-polars/src/bank/vector_ar.rs:87-170` (no check of `ridge`).

What is wrong. `validate` refuses `select` and `causality` beside a ridge ("a causality test's law holds for least
squares"). The bank's `table="causality"`, `"order"`, `"orth_irf"`, `"fevd"`, `se=True` and `emit_se_coef` run on
the same ridge fit. There `S_yy − RᵀR` with `L Lᵀ = S + ridge·I` is the penalized objective, `SSE + ridge·BᵀB`, and
`(S + ridge·I)⁻¹σ²/n` is not the ridge estimator's variance.

Measured (`M13-evidence/var_ridge_reads.py`, a VAR(1) of two series, 400 rows). The `SSE` read over the residuals'
co-moment: 1.083 and 1.028 on the diagonal at ridge 0.5, 1.091 and 1.029 at 2.0. The variance read over the
sandwich `(S+rI)⁻¹S(S+rI)⁻¹`: 1.38 and 1.45 at 0.5, 2.5 and 2.8 at 2.0.

Fix. Refuse those reads and `emit_se_coef` beside `ridge > 0`, with the reason the constructor gives; or form the
residual co-moment as `S_yy − 2BᵀS_zy + BᵀSB` and the sandwich. There is also no test of a `vector_ar` fit at
`ridge > 0` at all (only its refusals): hold the coefficients to scikit-learn's `Ridge`.

### M13-9 (PRINCIPLE) `vector_ar/tails.rs` is a second incomplete beta and gamma beside `crate::special`

`crates/rheon-core/src/vector_ar/tails.rs` (whole file, added 2026-11-24); `crates/rheon-core/src/special.rs:141`
(`chi2_sf`), `special/beta.rs:213-221` (`betainc`, `beta_inc_c`), added 2026-11-23 as "one special-functions
module in rheon-core, on the libm crate".

What is wrong. Two implementations of the same functions on the same `libm`, a day apart. `special` carries a
cancellation-free prefactor for large shapes (`special.rs:130-138`) and is held to scipy through `rheon-py`;
`tails` forms `lgamma(a+b) − lgamma(a) − lgamma(b)` directly and is tested on closed forms at small degrees of
freedom.

Measured (`M13-evidence/tails_vs_scipy.py`, a port). `tails` is right: within 4e-12 of 50-digit values at
`F(40; 40, 9873.2) = 7.3e-286` (scipy is 3.6e-5 off there), χ² within 7e-13. Its one weakness is the large-shape
cancellation: 2.3e-8 relative at `F(2.5; 250, 3.3e7)`, a denominator a long undecayed stream reaches.

Fix. `f_sf` from `special::beta_inc_c`, `chi2_sf` from `special::chi2_sf`, and `tails.rs` removed; its closed-form
tests move to `special`.

### M13-10 (BUG) `damped_steps` and `fixed_gain` form `1 − φ` by subtraction

`crates/rheon-core/src/holt/ets.rs:449-456`, `:45-49`.

What is wrong. `φ = 0.5^(1/h)` and `1.0 − φ` lose digits as `h` grows, and past `h ≈ 6e15` `φ` is 1 and the
quotient is `0/0`. Nothing bounds `damping_half_life` above. A level made NaN this way is not caught outside the
multiplicative guard (`:587-591`), so it stays (the class hard rule 9 names).

Measured (`M13-evidence/ets_damped.py`, part b, `s = 3600`). Relative error of `φ_s`: 6e-11 at `h = 1e6`, 3.7e-8
at 1e9, 5.0e-5 at 1e12, 20% at 2.6e15 (30 days on an integer nanosecond clock), 38% at 1e16, NaN at 1e17.
`fixed_gain` at `s/h = 1e-11` is 6.931455e-12 against 6.931472e-12.

Fix. `φ_s = φ · expm1(−s·ln2/h) / expm1(−ln2/h)` and `a = −expm1(−s·ln2/h)` from `libm`; at `s = 1` the first is
still `φ` to the bit (the same call twice). Test both sides of the half-life where `φ` rounds to 1.

### M13-11 (PRINCIPLE) A season's phase 0 is the first row, where `rp.ops.fourier` in the same part anchors on the clock

`crates/rheon-core/src/holt/ets.rs:415-444` (`phase`), `:505-507` (the origin); `python/rheon/_spec_trend.py:134-137`
("phase 0 being the first row's"); against `python/rheon/polars/_fourier.py:171-175` (the epoch, or Monday for
whole weeks, "as Polars' `dt.truncate` starts one").

What is wrong. `initial_seasonal[p]` means "the value `p` buckets after whichever row came first". Under `group=`
each group's first row is its own phase 0, so one known pattern cannot be given to groups that start at different
hours; a reset rebuilds the model and re-applies the pattern with phase 0 at the first row after it, rotated by
wherever in the season the reset fell (by reading: `Holt::new` sets `origin = None`). The seasonal values are also
read by nothing: `coef` is `[level, trend]` (`holt.rs:545-555`; `Holt::seasonal` has no caller in `rheon-polars`),
though the docstring calls them "the two numbers a prediction reads", so a fitted season cannot be inspected or
carried into a known start.

First principles. A season on a clock is a function of the clock. Fix: on a clock column, phase
`⌊m·((c − anchor) mod P)/P⌋` with `fourier`'s anchor and an `origin` parameter of the same meaning; the first row
stays phase 0 only without a clock column. Report the `m` seasonal values after `[level, trend]` in `coef` (named
by `coef_index`), or as a bank read.

### M13-12 (BUG) Lomb-Scargle's "the target has no spread" guard is `yy > 0.0`

`crates/rheon-core/src/spectral.rs:541`, beside the relative guard on the determinant at `:519`, `:539-541`.

What is wrong. `yy = S − B²/A` on raw sums is rounding for a constant target, positive or not by chance. The test
of the guard (`spectral/tests.rs:404-408`) uses 4.0 with no decay, where every sum is exact.

Measured (`M13-evidence/ls_constant.py`, a port of `learn` and `ls_power`). A constant 0.1: a power is emitted on
1,285 of 1,990 rows with no decay and 1,941 under a half-life of 50 (values 1e-20 to 7e-17), null on the rest. A
level of 1e6 with noise 1e-3: emitted on 1,174 rows, null on 816, where the true variance is below the sums'
rounding and every emitted value is noise.

Fix. Withhold where `yy <= c·ε·S` (the subtraction's own rounding floor, as `SPREAD` does for the determinant).
Better, keep `B` and `S` centred (the weighted Welford step `ewridge`'s Gram takes), so a level costs no digits:
the same cancellation sits in `X − m·U` on the DFT path. Test a constant that is not a dyadic number, under decay.

### M13-13 (PRINCIPLE, 552) The heuristic start is a fixed row count

`crates/rheon-core/src/holt/ets.rs:77-88` (`start_rows`: 10 rows, or 5 seasons, raised to `10 + 2⌊m/2⌋`),
`:767` (the first 10 values).

What is wrong under the 2026-11-22 rule. "Hold 10 rows / 5 seasons, then start" is the pattern named there. It is
statsmodels' definition and is not the default, which is why it is here and not above. It also inherits the
definition's bias: the line is fitted to the moving average, whose first value sits at row `⌊m/2⌋`, and its
intercept is used as the level before row 1 (`ets_tests.rs:461-468` pins this), `⌊m/2⌋` rows of trend too high.

The condition. The start's states are a least-squares fit of a level, a trend and `m` seasonal values. It is
identified once the held rows' design has full rank (`m + 1` rows with a trend), and usable once each state's
standard error at the rows in hand is below a stated share of the residual spread, the reading `vector_ar` and
`garch` use. Keep `"heuristic"` as the named statsmodels option if it is wanted for parity; give the seasonal and
damped forms a condition-based start (the weighted line fit the warm form already keeps, with seasonal columns), so
`"warm"` need not refuse them.

### M13-14 (PRINCIPLE) `vector_ar` does not forward the wrapped fit's error inflation

`crates/rheon-core/src/vector_ar.rs:761-979` (the `OnlineModel` impl forwards the window, stamp, solve-share and
target-weight hooks to `self.fit`, and not `error_inflation_into`).

What is wrong. The identification gate opens at as many learned rows as an equation has coefficients, where the
residual degrees of freedom are 0 and the fit interpolates; `min_weight` defaults to 0 "with this gate in its
place". The library's finite-sample guard for a least-squares fit, `sqrt(1 + edf/n_kish)` under
`max_error_inflation`, is `ewridge`'s and is refused for `vector_ar`, whose fit is that `ewridge`. Fix: forward
`error_inflation_into` (at the chosen order's `params(q)` under `select`) so the spec takes `max_error_inflation`.

### M13-15 (BUG) Three restores accept a state that then panics

By reading. (a) `crates/rheon-polars/src/windows/seasonal.rs:153-160` (`fits`) checks only that a ring's count is
at most `window_rows`; `StlRing` is a derived `Deserialize` (`stl_ring.rs:114-120`). A ring with empty `values`
passes, is "full" (`0 == 0`), and `window()` takes `% 0`; one shorter than `W` indexes `f.seasonal[at]` past its
end. (b) `holt/ets.rs:354-379` (`fixed_shape_ok`) allows `held` empty under a heuristic start; with any `seen`
false, `hold` indexes `self.held[j]`. (c) `spectral.rs:1220-1227` checks a block's and the total's `Sums` by their
summed length (`s.len() == per`), so `x` of `2F` and `u` empty passes and `add_turned` indexes `bs.u[k]`. Fix: a
`StlRing::fits(w)` that holds `values.len() == w`, `head < w`, `count <= w`; `held.len() == n` wherever a target is
unseen; each of `x`, `u`, `v` by its own length, as the live sums are at `:1216-1218`.

### M13-16 (TEST) Missing cases, each beside the finding it would have caught

- `holt` heuristic start on a temporal clock, on `period != seasonal_periods`, and with a null among its rows (M13-1).
- `holt` damped forms against the noise-free damped process at `s = 2` and on a clock in seconds, not against a
  second copy of the recursion (M13-3); `damping_half_life` on both sides of where `φ` rounds to 1 (M13-10).
- `holt` fixed forms with several rows a bucket against the weighted mean (M13-4).
- `holt`'s `state_bytes` against the bytes a state writes: `ets_tests.rs:615` holds only the cap's two sides. The
  bound counts 16 bytes a seasonal value and 36 a held row, msgpack writes 18 and up to 41, the field names are
  not counted (the config's alone are over 145 characters, the whole bound of a plain one-target model), and
  `Held`'s vectors grow by doubling, so memory can be twice the bound: `reserve_exact(start_rows)` and a test as
  `vector_ar`'s (`tests.rs:345`, fresh, after a stream, and not loose).
- `spectral` under a window on a step that does not sum exactly, both `closed` values (M13-2); Lomb-Scargle on a
  constant that is not dyadic, under decay (M13-12).
- `vector_ar` at `ridge > 0` (M13-8); `select` before `df >= k` (M13-7); the tails at fractional and at 1e7 degrees
  of freedom against scipy (M13-9; today 1e-12 at small integer shapes only).
- `stl` with a null inside the window against the truth, and a damaged ring refused (M13-6, M13-15).

### M13-17 (DOC) Reader-facing text that the code does not bear out

- `docs/OUTPUTS.md:345-356`, `:401-412`: no row for `forecast_<h>_<t>`, `forecast_sum_<h>_<t>`, `causality<i>_stat`,
  `causality<i>_p` or `order`, though both docstrings send the reader there for "each field's type and when it is
  null". Add "also writes" tables as `krls` has.
- `vector_ar`: after a session change or a capped gap the next `p` rows have null predictions and a null
  `withheld_reason` (by reading: `not_identified()` is `!defined`, and nothing else names the row;
  `any_model.rs:643`). Name the reason.
- `docs/WINDOWS.md:585-586` and `ops.py::stl` ("where it no longer moves", "has stopped moving"): measured against
  the whole history's decomposition the window's centre differs by 0.0054 of the noise's sd on the seasonal and
  0.0017 on the trend at p=24, s=7, and 0.0002 at twice the window (`stl_embargo.py`, part 1). Say "moves by under
  1% of the noise", with the measurement.
- `python/rheon/_spec_trend.py:134`: "one step before the first row" is one clock unit without a season (one second
  on a temporal clock), not one row; say so, and that `initial_trend` is per clock unit, where statsmodels' is per
  row.
- `_spec_trend.py`, `coef`: "the two numbers a prediction reads" is not so under a season (M13-11).
- `CHANGELOG.md:1264`: the *Added* entry for `spectral` names `scaling="lomb_scargle"`, which no release will have
  (`method="lomb_scargle"`, line 199).
- `_bank.py::vector_ar`, `table="mean"`: "null where `I − ΣA_j` is singular" holds for an exactly zero pivot
  (`reads.rs:133-160`); near a unit root the mean is a very large number. Say so, or return null where
  `table="stability"` reports a modulus at or above 1.
- `holt` with several targets under the heuristic start: `withheld_reason` is `below_warm_rows` on rows where a
  fitted target's prediction is present, while any other target still holds (`Holt::starting` is any-target,
  `ets.rs:383-385`). State it beside `target_not_positive` as a reason that can stand beside a prediction, or make
  the wait per target.

## Checked and found sound

- `vector_ar` design order, the one-factor algebra and each order as a leading block (`fit.rs:1-25`): re-derived.
- The Wald form `λ = df·tr(SSE_E⁻¹ βᵀ G⁻¹ β)` against statsmodels' `C Cov Cᵀ`, and all five `CausalityKind`
  readings and their degrees of freedom: re-derived.
- Kish's count as `n` in `Σ_u`, the covariance and the F law: `Var(b) = σ²S⁻¹/n_kish` to first order and
  Satterthwaite's `ν = (Σw)²/Σw²` both give it; the measured sizes (4.4%, 3.6%) are the documented ones.
- `coef_variances` (intercept `(1 + z̄ᵀS⁻¹z̄)σ²/n`), `ma_rep`, `orth_ma_rep`, `fevd`, the companion matrix and
  `irf_stderr`'s `G_i`, `C_i`, `C̄_i`, `H` and `Σ_σ` against statsmodels' `IRAnalysis`: line by line.
- `vector_ar`'s out-of-sample order (report, then step, then refresh), zero-weight and incomplete rows, the ring
  under `clear_lags`, `OwnRows` keeping unlearned rows out of the Gram, `hold_residual`, the state bound's
  arithmetic (41 lags of 2 targets, 462,088 bytes at 10 by 10: recomputed).
- "Lags count learned rows", identification by relative pivots, and the windowed identification read each solve:
  sound decisions, stated in the docs.
- `tails.rs` numerically (above).
- `holt`'s warm form: the larger of the line fit's and the weighted mean's gain is a lower bound on the diffuse
  Kalman gain of the local linear trend, exact without decay; the REG-4, REG-5 and C7 guards read correctly.
- `holt/ets.rs` level, trend and season updates against statsmodels' `_predict` at `s = 1`; `fixed_gain` is
  `1 − λ` to the bit at `w = 1` (the rounding argument checked); the integer phase path and its float fallback;
  the heuristic's moving average against pandas' `rolling(center=True)` and `shift(-1).rolling(2)`.
- `stl.rs` against the Fortran and `_stl.pyx` (`est`, `ess`'s three branches, `ma`, `rwts`, `onestp`, MSTL's loop).
- The STL embargo's default (`h = max p(s−1)/2`, centre of `2h + 1`): the centre is within 1% of the noise of the
  whole history's value; `closed="left"` reads no row at or after its own.
- `spectral`'s recursion, scipy's density and spectrum scalings, the weighted-mean detrend, the Lomb-Scargle sums
  (`CC`, `SS`, `CS` from `V` at twice the frequency) against Zechmeister and Kürster, the relative `SPREAD` guard,
  the block algebra (turn, close, leave, merge, retotal) and `clear_lags`: re-derived.
- `fourier` and `calendar_fourier`: integer reduction, Polars' floor mod (checked on 2.0.0), the epoch and Monday
  anchors, the wall clock of a zoned column.
- 537: `vector_ar`'s and `spectral`'s windows are bounded by `window_budget` (256 MiB refuse by default), their
  sums by `max_state_bytes`; `stl`'s ring by `8W + 24`; `holt`'s held rows by `start_rows` (the bound's looseness
  is in M13-16).
- No plan, task or record reference in the part's public docstrings or error messages.
