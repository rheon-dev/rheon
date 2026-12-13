# REVIEW M3: the `garch` family

Code read at `rheon/main` 3d174eac1, every line of `crates/rheon-core/src/garch.rs` and `garch/{dist,filter,fit,guard,
horizons,linalg,math,optim,series}.rs`; the four test modules read for coverage; the wiring (`stream/model_cfgs.rs`,
`stream/any_model.rs`, `spec.rs`), `python/rheon/_spec_garch.py`, `tests/test_garch*.py`, `tests/test_second_opinion_garch*.py`,
the `garch` rows of MODELS.md / OUTPUTS.md, the CHANGELOG entry of PLAN 587 and the `gjr_t` ledger entries. No build was
run. Numbers below marked *replica* come from small Python re-implementations of the Rust formulas (numpy/scipy, in the
session scratchpad), not from the Rust build; `arch`'s source was read from the uv cache (`arch/univariate/volatility.py`,
`recursions_python.py`).

## Verdict

The estimator's mathematics is sound and closely checked: every filter, sensitivity recursion, score, Fisher block,
forecast and projection I derived by hand agrees with the code, and with `arch`'s source where `arch` defines the quantity.
The weak part is the newest: the start's gates added by PLAN 587 (2026-11-28) and two older EGARCH choices. Two defects
make the model report nothing, or garbage, on ordinary data: EGARCH's online variance bound is not `arch`'s and is not
scale-equivariant, so about 255 consecutive zero returns send the reported variance up by five orders of magnitude (and on
small-scale returns it never comes back); and the new Wald gate on `1 − P` withholds for good, as `not_identified`, any
GARCH/GJR whose optimum sits on the stationarity face, which is where the repo's own cached BTC one-minute returns put it.
The adaptive default's cuts mix five confidence levels and need 4k to 33k rows for persistence 0.99 to 0.999, more than the
default `max_state_bytes` holds from about 0.998. The default configuration (`adaptive_start = true`) has no state fixture,
one Rust test series and no oracle truth above persistence 0.98. The module doc of `garch.rs` still describes the
pre-587 start.

## Findings

### M3-1 BUG: EGARCH's online variance bound is not `arch`'s, is unit-dependent, and binds on a quiet run
`crates/rheon-core/src/garch/filter.rs:213-229` (bound), `:278` (the 0.94 mean), test `garch/review_tests.rs:303-318`.

What is wrong. The filter holds `s` to `[m/10⁶, m·10⁶]`, `m` the 0.94-weighted mean of `e²`, and above it returns
`hi + ln s − ln hi`. `arch` (`volatility.py:959-965`) floors the upper bound at `1 + max e²` and the lower at `var/10⁸`
over the whole sample; the online form dropped both floors because they look ahead, and kept the formula. Two
consequences: (a) `m` falls 6% a row on zero returns, so after about 223 rows `hi` is under any `s` the recursion holds
and the bound binds where `arch`'s never would; (b) `hi + ln(s/hi)` adds a pure number to a variance, so what it returns
depends on the returns' units, and for `hi ≪ 1` it is of order `ln(s/hi)`, i.e. 1 to 700, whatever the variance is. The
bounded value is then pushed as the `ln s` lag.

Failure (replica, fixed `α = 0.10, γ = −0.05, β = 0.95`, 500 normal rows, 400 zero returns, 300 normal rows):
- variance 1e-4 (daily decimal returns): row 255 of the zeros reports 0.0545, the next 7.6, then 22 for the rest of the
  run, against a true 2e-5; about 100 rows after returns resume it is back.
- variance 1e-8 (one-minute decimal returns): 0.0545, 16.4, 31; after returns resume it stays near 5 through the end
  (still bound-flagged 300 rows on): `s_b = hi + (ω + β ln s_b) − ln hi` has a stable spurious fixed point there.
- variance 1 (percent returns): 0.2 becomes 13.
The model is documented as equivariant in the target's units; this path is not. Zero-return runs of this length are
routine in illiquid one-minute bars and forward-filled prices. `garch_5_a_long_run_of_zeros_leaves_egarch_reporting`
feeds 13,000 zeros and asserts only `is_finite() && > 0`, which 22 and 700 pass.

First principles. The bound exists so a runaway step leaves a number. It must (1) scale with the returns: an excess
relative to the bound, e.g. `hi·(1 + ln(s/hi))`; and (2) be read from a scale a quiet run does not erase: the series'
running mean square (`Series::mean_e2`, already state) beside the 0.94 mean, which is what `arch`'s sample-wide floors
stand for. With `hi = 10⁶·max(m, mean_e2)` a zero run never binds.

Fix. Make the upper bound's reference `max(m, mean_e2)` (the batch likelihood passing the buffer's `v`), make the excess
multiplicative, and make the zeros test assert the variance stays within a stated factor of the process's own
recursion. Reword "as `arch`'s does" (MODELS.md:4381, `_spec_garch.py:269`).

### M3-2 BUG: a GARCH/GJR whose optimum is on the stationarity face is withheld for good as `not_identified`
`crates/rheon-core/src/garch/fit.rs:780-788` (gate), `:477-480`, `:509` (cuts), `garch/series.rs:291` (the wait).

What is wrong. Since PLAN 587 a start with no inputs needs `SE(P) ≤ c·(1 − P)`, `c = 2` with `warm_rows`/`warm_span`
given and `0.51` by default. The set holds `P ≤ 1 − 10⁻⁴`. A fit on that face has `1 − P = 10⁻⁴`, so it needs
`SE(P) ≤ 2·10⁻⁴` (or `5.1·10⁻⁵`). `SE(P)` falls as `1/√n` and the buffer is capped, so the gate never opens.

Failure (replica on `.cache/BTCUSDT-1m-2024-01-02..11.parquet`, 14,399 one-minute returns, the repo's own public test
data). The Gaussian GARCH(1,1) likelihood over `P < 1` is maximized at `P = 1.0000`; on rheon's face the fit is
`α = 0.115, β = 0.885`, LR far past 13.8. Expected-information `SE(P)` at that fit: `2.0e-3` at 2,000 rows, `3.2e-3` at
8,192, `2.4e-3` at 14,399, ten times the explicit cut and fifty times the default's. Reaching `2·10⁻⁴` needs about two
million rows; the default cap holds 16,372. So `rp.spec.garch("g", targets=["r"])` on this data, with or without
`warm_rows`, reports nothing on any row, and names the reason `not_identified` although the variance process is
overwhelmingly identified. Before 48df13f5e the same start was stepped from: MODELS.md:4405-4407 still says "an optimum
on a bound ... is one", and `a_start_on_a_bound_at_its_optimum_is_stepped_from` covers only the `α = 0` face.

First principles. Stationarity here is a constraint the set enforces at every step, not a hypothesis the rows must
reject; near-integrated variance is the normal state of intraday returns. An active constraint has no Wald test: the
uncertainty that matters is along the face. `decrement_in` already reads the optimum that way; the SE gates should too.
The same holds for `ω` at its floor.

Fix. Evaluate the SE gates on the information restricted to the tangent space of the constraints active at the
optimum, and drop the gate on a bound that is active (`1 − P`, `ω`'s floor). Add a start on the stationarity face to the
Rust tests and the BTC series to the oracle tests.

### M3-3 PRINCIPLE: the adaptive default's cuts are five tuned levels, and starve persistent series under the default cap
`crates/rheon-core/src/garch/fit.rs:455-509`, `:642-666`, `:1144-1158`; `garch.rs:239-251`;
`crates/rheon-polars/src/stream/model_cfgs.rs:585-598`.

What is wrong. The gates use `Φ⁻¹(0.9995)` (unit-domain parameters), `Φ⁻¹(0.90)` (`ω`), `Φ⁻¹(0.99)` (feedback), a bare
`2` (`1 − P`), `Φ⁻¹(0.975)` (adaptive `1 − P`, FIGARCH's `ω`), then halves for the default and a third for a t's shape.
Docs call the default's "quadratic-basin" bounds; nothing derives a half or a third from a basin, no test measures the
handoff they are meant to protect, and the gates are skipped wholesale with inputs (`q > 0`), which need them no less.
For a skewed t the "exact expected Student-t block" is the symmetric t's, with `λ` read from BHHH. This is the tuned
threshold CLAUDE.md's no-row-counts rule warns of, one remove on.

Failure (replica: simulated GARCH(1,1), gates at the truth with the expected information, tries doubling from 64, five
seeds). First passing try: `P = 0.98` 2,048 rows; `P = 0.99` 4,096 (one seed 2,048); `P = 0.995` 4,096 to 8,192;
`P = 0.998` 16,384 to 32,768; `P = 0.999` 32,768 to 65,536. One `garch` target under the default 256 KB holds 16,372
rows, two targets 8,181 each. So by default persistence 0.999 never starts with one target, 0.998 never with two
(binding gate: `1 − P`, 0.71 against 0.51 at the cap), and a daily series at 0.99 waits sixteen years where the 2,000-row
default waited eight. The explicit cuts pass the same series at 2,000 to 8,000 rows. Every oracle truth is at 0.98 or
below, so no grid sees this.

First principles. A gate should be the condition the handoff needs, at one level. What the rows report is the variance;
its relative uncertainty from parameter error averages `2k/n` whatever the persistence, so a persistent series is no
worse placed to report than a short-memory one. What the recursive step needs is an optimum (the decrement), an
identified process (the LR test) and an information matrix that can be inverted (the pivot rule, already used with
inputs). Per-parameter Wald tests beyond that ask for precision on `ω` and `1 − P` separately that the output does not
need.

Fix. Either replace the per-parameter cuts by the pivot rule on the scaled information (all `q`) plus one level, or
keep them at one level (0.999) with M3-2's treatment of active bounds; in both cases measure the handoff directly
(out-of-sample log score from an n-row start against the batch path, per form and persistence) and state in the docstring
how many rows persistence 0.99 and 0.999 need against the default cap.

### M3-4 BUG: a waiting start's ring can resume growing with its head off 0, and the next try fits rows out of order
`crates/rheon-core/src/garch/series.rs:343-355` (`buffer_row`), `:239-241` (`start`), `garch.rs:970-975` (`grows`).

What is wrong. After a try, `grows` false turns the buffer into a ring (`head` advances). `grows` is
`with <= cap && rows < bound`; the first term depends on the other targets' buffers. Under `warm_rows` every buffer
stays within its share, so the first term is implied by the second and never flips. Under `warm_span` a target's first
span may hold more than its share, so a second target can enter ring mode with `rows < bound`, and when the first target
starts and frees its buffer, `grows` turns true again: the row is `push`ed at the end with `head ≠ 0`. `start` then does
`rotate_left(head)`, which puts the pushed rows before the rows at indices `0..head`, which are older.

Failure. Two targets, `warm_span`, default cap, `bound = 8,181`. A buffers 12,000 rows in its span, fails its try and
keeps them. B (sparser) fails at 3,000 rows, grows to 4,372, where `with > cap`, and rings. A starts on a later try;
B's next rows are appended while `head ≠ 0`. B's next try fits a likelihood whose lags are scrambled and replays the
filter in that order, so its start parameters and its first lags are wrong, and stay wrong at gain `1/W`. `has_shape`
accepts the state. `mutant_tests.rs:153-169` builds exactly the pre-condition (target 0 not growing under the cap with
`rows < bound`) and stops there.

Fix. In `buffer_row`, before a `push` with `head != 0`, rotate the ring into order and zero `head` (or never resume
growth once a ring). Test: the scenario above, asserting the buffer's order against the stream.

### M3-5 PRINCIPLE: EGARCH's box `α ≥ |γ|` is not Nelson's model, is not needed for the guard, and the docs deny its price
`crates/rheon-core/src/garch/fit.rs:101-117`, `garch/series.rs:651-657`; docs/MODELS.md:4379-4390;
`python/rheon/_spec_garch.py:267-274`.

What is wrong. The set forces the news curve `α|z| + γz` to be non-negative. Neither Nelson (1991) nor `arch` does; a
leverage term larger than the magnitude term (a positive return lowers variance) is the EGARCH counterpart of a GJR whose
`α` sits at 0, which the code's own tests use as their example of a common fit. The stated reason is the filter's
contraction, but that is what the Lyapunov guard holds, and a process outside the box contracts: `E ln|β − (α|z| +
γz)/2|` is `−0.077` at `(0.10, −0.15, 0.97)` and `−0.047` at `(0.05, −0.20, 0.98)` (scipy quadrature). The box is not
sufficient either (`|μ|` passes 1 at large `|z|` inside it), which is why the guard exists. Both docs say "It agrees
with `arch` wherever `arch`'s own filter contracts"; the oracle test's own docstring says otherwise ("`arch`'s optimum
lies outside it", `test_a_start_on_a_face_is_short_of_arch_by_the_sets_price_alone`), and `in_our_set` drops such cases
from the LR agreement.

Failure. On a series with `γ = −0.15, α = 0.10`, rheon's fit sits on `α = |γ|` for good and its variance differs from
`arch`'s on every row after a positive return, with nothing reported to say a bound is active.

First principles. Keep the constraint that is the condition (the Lyapunov exponent below 0, and `α ≥ 0`, `|β| < 1`), and
drop the one that is a proxy for it.

Fix. Remove the two `α ≥ |γ|` rows (keep `0 ≤ α ≤ 1`, `|γ| ≤ 1`), add an oracle truth with `|γ| > α`, and until then
correct the sentence in both docs to name the restriction and its cost.

### M3-6 TEST (hard rule 5): the default spec's state form has no fixture
`crates/rheon-core/src/garch.rs:370-408`; `crates/rheon-core/tests/state_fixtures/garch*.rs`;
`crates/rheon-polars/tests/state_fixtures.rs:1151`.

`GarchCfg` writes 13 fields only when `adaptive_start` is true, which is what every spec without `warm_rows`/`warm_span`
builds. Every core fixture, golden and contract case sets `adaptive_start: false`; the one bank fixture uses
`"warm_rows": 50`. The form the default writes is frozen nowhere, in either crate, and the 13-field read of a state is
exercised only by one in-test round trip of an empty model. Fix: a core fixture and a bank fixture of a default `garch`
(mid-doubling and started), and the same for `dcc`'s margins.

### M3-7 TEST: the default configuration and each gate are held on one easy series
`crates/rheon-core/src/garch/tests.rs:1492-1620`; `tests/test_second_opinion_garch.py:92-110, 598-608`.

- `adaptive_start = true` runs in Rust on one GARCH(1,1) at `P = 0.98` (accepting any start from 1,024 to 4,096 rows).
  GJR, EGARCH, FIGARCH, t, skewed t and variance targeting never run under the default's cuts in a Rust test. The block
  titled "Adaptive doubling ... identifies realistic series" sets `warm_rows` to the default but leaves
  `adaptive_start` false, so it tests the explicit cuts.
- No gate but the LR cut, the decrement and FIGARCH's `SE(d)` has a both-sides test: `OMEGA_REL_SE_CUT`,
  `FEEDBACK_REL_SE_CUT`, `MEAN_REV_REL_SE_CUT`, `PARAM_SE_CUT` on `α`/`β`/`γ`, the t's `2/ν`, the targeted `SE(ln v̄)` and
  every `ADAPTIVE_*` value are named by no test. `a_start_waits_under_the_lr_cut_and_starts_over_it` computes its
  expectation from the fit's own `se_ok`, so it cannot fail on a wrong cut.
- Oracle truths stop at persistence 0.98, all EGARCH truths have `α > |γ|`, and `start_of` always passes `warm_rows`, so
  the start `arch` is held against is never the default one. No test runs `garch` on real returns; the cached BTC
  series would have shown M3-2.
- No test covers a start on the stationarity face, M3-4's ring, or the variance's size through a zero run (M3-1).

### M3-8 DOC: the `garch.rs` module doc describes the start before PLAN 587
`crates/rheon-core/src/garch.rs:62, 99-108, 110-153, 197-199`; `crates/rheon-polars/src/spec.rs` (`warm_rows`:
"absent is 2,000"); docs/OUTPUTS.md:141.

The module doc says `a_t = 1/(n + 2000)` "after a 2,000-row start", "2,000 by default; at least 50 for GARCH, GJR and
EGARCH" (twice), "32,000 for the default start's buffer", and of the gates names only the LR test, the decrement and
FIGARCH's `SE(d)`; `MIN_START_ROWS` is 1 and the default is adaptive. The spec field's doc says absent is 2,000.
OUTPUTS.md defines `not_identified` for `garch` as "do not yet tell its variance process from a constant variance",
which no longer covers the SE gates. `_spec_garch.py:274` gives the state as `8·(2k + m + n(n+1)/2 + 9)` without the
inputs' `q`. `garch/linalg.rs:1` says "at most six parameters" (14 with inputs and a skewed t) and "nothing here
allocates on a model's row but the projections" (`unpack`, `chol_solve` and `set_of` allocate on every step).

### M3-9 PRINCIPLE: the null model's fit is not held to the soundness the alternative is
`crates/rheon-core/src/garch/fit.rs:966-1007` (line 1006).

For a t or skewed t, `f₀` is `maximize(...)`'s value with no check of its decrement. A null fit stopped short
understates `f₀` and overstates the LR statistic, the anti-conservative direction: a start can pass the 0.999 cut on a
difference the optimizer left. Fix: return the null fit's decrement inside its set and wait while it is past
`SOUND_DECREMENT`, as the alternative does.

### M3-10 PRINCIPLE: a start that waits on convergence is named `below_warm_rows`
`crates/rheon-core/src/garch/series.rs:279, 288`; `crates/rheon-polars/src/stream/any_model.rs:642`.

A fit not at its optimum, one with no finite likelihood, and an EGARCH whose optimum lies on the guard's boundary (where
the objective drops to `−∞` and no decrement is small) all wait with `theta` NaN, which the bank reads as the warm-up.
The last can wait for the whole stream under a reason that says "more rows". The library has `not_converged`
(`OwnWait::NotConverged`, `gmm`'s). Fix: carry the wait's cause in the series and report `not_converged`.

### M3-11 PRINCIPLE (537): the work of a start's try is unbounded and unstated; FIGARCH's is `O(rows × M)` an evaluation
`crates/rheon-core/src/garch/fit.rs:273-333, 1107-1160`; `garch/optim.rs:53`.

Forecast work has a cap (`max_forecast_work`); the start's fit has none. A FIGARCH try on the default cap's 16,369 rows
at 1,000 lags costs about `6.5·10⁷` multiply-adds an evaluation, and a fit takes up to about 600 evaluations (27 grid
points, 50 iterations of 8 curvature probes and a line search, then two decrements): by arithmetic, seconds to tens of
seconds on the row that triggers it, again every 16,369 rows while the series waits, per target and group. Not measured
(no build). At 64 MiB the same try is hours. Fix: state the try's cost in the docstring and bound it (the buffer a
FIGARCH try reads, or a work cap as the forecasts have); measure it in `rheon-bench`.

### M3-12 TEST: the "no platform math" guard no longer reads the code `garch` calls
`crates/rheon-core/src/garch/tests.rs:1044-1072`; `crates/rheon-core/src/special.rs:63`.

The scan lists nine files and forbids `.powi(`, but `dist.rs` now delegates `ln Γ`, `ψ` and the trigamma difference to
`crate::special`, which the scan does not read, and `horizons.rs` is not listed. `special::trigamma_half_diff` calls
`p.powi(...)`, whose result Rust does not promise to the bit across targets, and it feeds `se_u ≤ shape_cut`, a start
gate: the "last bit chooses the path" case `garch/math.rs` exists to remove. Fix: scan `special*.rs` and `horizons.rs`
too, and write the power as multiplications.

### M3-13 PRINCIPLE: the `gjr_t` start cases' ledger floors measure the oracle, not rheon
`oracles.toml` (`start_{hi,lo}_gjr_t_*_short_in_set`, raised 2026-11-28 and 2026-11-30).

`short_in_set` is SLSQP's best likelihood less rheon's, a difference of two values near `10³` whose SLSQP side moves
`10⁻¹⁰` to `4·10⁻⁹` between runners while rheon's bits do not move; the floors (`10⁻⁸`, under a bound of `10⁻⁶`) are sound
and mask nothing the start promises. But the quantity cannot tighten, and three raises in two days were spent on
`arch`'s noise. Better: ledger the start's own Newton decrement inside its set (bit-identical, the number the gate
reads), and hold the SLSQP comparison to the `10⁻⁶` bound alone.

### M3-14 DOC: `project_exact`'s cost is stated for FIGARCH only
`crates/rheon-core/src/garch/linalg.rs:376-383`. "99 at FIGARCH's 7 constraints" is the least case: GJR with 8 inputs
and a t has 15 rows in `with_shape`, `2¹⁵` subsets of up to 13, each an LU of order up to 26. It runs only where
Dykstra's sweeps do not stop; state the worst case or cap the subset size by the constraints that can be active together.

No USER item: each choice above has an answer from the condition it stands for.

## Checked and found sound

- GARCH, GJR filters and `∂s/∂θ` recursions, inputs' `π` included, backcast lags (`b`, `b/2`): as `arch`'s recursion.
- EGARCH recursion, the multiplier `β − (α|z| + γz)/2` of the sensitivity, the `ln b` lag, the bounded branch's slope.
- FIGARCH weights against `arch`'s `figarch_weights`, all three derivative recursions, `∂(ω/(1−β))/∂β`, the backcast
  tail sums in the batch likelihood, `variance` and `predict` the same bits.
- Student-t and Hansen skewed-t density against `arch`'s source; `w`, `∂/∂ν`, `∂/∂λ` and both overflow branches by hand.
- `student_t_fisher_block`: the location-scale t's information and the change to `(ln s, ν)`.
- The step: gain `w/W`, expected information `½ ∂ln s ∂ln sᵀ`, BHHH for a t, `ν` stepped as `ln(ν − 2)`, the Schur
  projection, `exact`'s clamps, variance targeting's chain rule and Huber slope.
- Hard rule 2 (variance, z-score and forecasts read before `learn`; a start fitted on a row reports from the next),
  rule 3 (no chunk-dependent state), rule 8 (`n_eff` before the row; each target's own weight gates it; after a ring the
  target's weight is its buffer's), rule 9 (a zero-weight or absent row steps no lag, mean or buffer), no `unsafe`.
- State: `GarchCfg`'s positional write and defaulted read; `Series`'s trailing skipped fields; `has_shape`/`has_values`;
  every data-sized part (buffer, `xbuf`, FIGARCH's ring) under `max_state_bytes`, at the call or as rows come.
- Forecasts: GARCH/GJR recursion, Nelson's closed form and the MGF (derived), FIGARCH's pass, the work check.
- LR statistic at Kish's scale, the χ² cuts, the restrictions' count per form; `SOUND_DECREMENT` and `decrement_in`.
- `optim.rs`: the slopes rule, Armijo, the stops; `linalg.rs`: Cholesky, LU, Dykstra, the exact projection.
- 552: the fixed counts left are `arch`'s backcast (75 rows, all of a shorter buffer), iteration caps judged by the
  decrement, the first try's 64 rows (derived), 64 guard bins; no row count gates a start. The stale "at least 50" is
  M3-8.
- API names: `vol`, `dist`, `truncation` are `arch`'s; Polars has no counterpart. No plan or record reference in the
  docstring, MODELS.md's entry or any error message.
