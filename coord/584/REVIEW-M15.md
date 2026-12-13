# REVIEW M15: `corrchange` (monitor, sequential, window; clock forms; Holm; the Wave 5 permutation recovery)

Read at 3d174eac1: `crates/rheon-core/src/corrchange.rs` (all 3,122 lines, and the 1,356 lines changed
since v2.0.0 against the old source), `boundary.rs`, `clock_span.rs`, the parts of `since.rs`, `clock.rs`,
`window.rs`, `window_moments.rs` and `comp.rs` it calls, its three test modules (by name and the ones that
decide a finding in full), `stream/model_cfgs.rs`, `spec/limits.rs`, `stream/state_cap.rs`, the stream's
withheld path, `bank/fields.rs`, `python/rheon/_spec_changepoint.py` (builder and the whole docstring),
`tests/test_corrchange.py` (the 553 grid, the scale-ratio test, the bandwidth test),
`tests/test_smaller_options_oracles.py` (Holm), the fixtures' cases, OUTPUTS/MODELS/REGIMES/how-to rows,
the CHANGELOG entries and rule 5's 9th, 17th and 27th exceptions. Scripts and outputs:
`.claude/coord/584/M15-evidence/`. Every number below is from a Python port of the code at this sha
(the port reproduces the docstring's own tables: 0.075 against 0.077 at m = 50, 0.064 against 0.063 at
100, 0.120 against 0.121 for t5), not from a build.

## Verdict

The code is careful and the plumbing is sound: out-of-sample reads, chunk invariance, zero-weight rows,
state save/load, the clock edges, the cap, the Lemire draw, and the Wave 5 buffer changes all read
correct, and the monitor's linear CUSUM with the grid shift is the right statistic for one pair at 5%.
The statistics do not hold the level the docs and the CHANGELOG headline claim once the test leaves the
one-pair, 5%, automatic-bandwidth, continuous-data cell that every size test measures. Four of those are
bugs a user meets at defaults or documented settings: `sequential` flags 16% of unchanged cycles at ten
features and a 100-row history (24% at 50) where the level says 5%; a configured `bandwidth` near a
span's rows flags 20% to 100% of stable spans, and a clock span can put any bandwidth there; `sequential`
on tick-rounded data reports an infinite statistic on its fourth monitored row in 4% to 42% of cycles;
and a released state with `monitor_rows` of 2 or 3 no longer loads. The first two have one
first-principles cause (a scale estimate's own uncertainty is not in the critical value), which is the
rule CLAUDE.md already states, and "no least count of rows" was adopted without it. Two more are better
answers than the shipped decisions: the monitor's level at a Bonferroni share is about zero at spans up
to 200 rows (power 0.03 against an attainable 0.25), and a moved scale ratio can get a verdict from a
scale-free CUSUM instead of a null flag.

Counts: BUG 6, PRINCIPLE 8, TEST 2, DOC 1, USER 0.

## Findings

### M15-1 (BUG) `sequential` does not hold its level: short histories, heavy tails, and every Bonferroni share

`corrchange.rs:1826-1884` (`sequential_stats`), `:1750-1797` (`begin_monitoring`, the scale at 1766),
`:845-861` (critical value); docs `python/rheon/_spec_changepoint.py:1033-1087`, `docs/REGIMES.md:88`,
`docs/how-to/detect-a-break.md:417`, `CHANGELOG.md:252,281-283`.

What is wrong. `V_k = ((k−3)/√(m−3))·|z_k − z_h|·(1 − ρ̂_h²)/σ̂` is compared with the boundary law as if
`σ̂/(1 − ρ̂_h²)` were known. It is a Bartlett estimate from `m` rows of `ξ`, whose squares are heavy
tailed (for Gaussian pairs at ρ = 0, `Var ξ² = 8`, so σ̂² has about `m/4` degrees of freedom before the
kernel takes more). The variance `b + b²` accounts for `ρ̂_h`; nothing accounts for `σ̂`.

Failure (`M15-evidence/seq_size.py`, `seq_size_bonferroni.txt`, `seq_fwer.txt`, `seq_short_history.txt`;
Gaussian rows, nothing changed, `monitor_rows = window_rows`):

| case | flagged | nominal |
|---|---|---|
| one pair, m = 50 / 100 / 250 (the docs' own cell) | 0.075 / 0.064 / 0.056 | 0.05 |
| same, the scale known (σ_z = 1) | 0.041 / 0.045 / 0.046 | 0.05 |
| per pair at α/45 (10 features), m = 50 / 100 / 250 | 5.4x / 3.1x / 1.8x nominal | 1x |
| per pair at α/190 (20 features), m = 50 / 100 / 250 | 10.1x / 5.1x / 2.1x | 1x |
| **10 features, default Bonferroni, cycles flagged**, m = 50 / 100 / 250 | **0.24 / 0.16 / 0.08** | 0.05 |
| one pair, m = 8 (the row form's minimum), K = 8 / 32 | 0.15 / 0.19 | 0.05 |
| one pair, m = 4 to 6 (reachable under `window_size`) | 0.09 to 0.16 | 0.05 |

The known-scale row isolates the cause: all of the excess is σ̂. The docs measure one pair at 0.05 only,
say what is left "is the history itself ... which no treatment of the monitored rows can see", and give
a row count as the remedy ("Take a history of a few hundred rows"; the how-to's "lengthen `window_rows`
to a few hundred rows"). REGIMES says the detector "holds its size at every boundary", and the CHANGELOG
that the tests "hold their level at every span length" and that a "history too short for a verdict is
tested and cannot flag, by the statistic's own bound". No bound exists for `sequential`; that sentence
is true of `monitor` only.

First principles. This is CLAUDE.md's own rule (no row counts: "the estimate's own finite-sample
uncertainty at the rows in hand"). A treatment of the critical value sees what a treatment of the rows
cannot: σ̂² is a variance estimate with `ν` effective degrees of freedom, so the crossing probability is
`E_s[P(sup G/w > c·s)]` over `s² ~ Γ(ν/2, 2/ν)`, Student's argument for a sup law. With
`ν̂ = 2m/((κ̂_ξ − 1) + 4Σ_{l≥1} w_l²)` from the history's own `ξ` (`seq_size_corrected.py`): Gaussian
0.049 / 0.045 / 0.044 / 0.046 / 0.041 at m = 20 / 50 / 100 / 250 / 1000 (shipped 0.095 to 0.046), t5
0.062 / 0.060 / 0.057 at 50 / 100 / 250 (shipped 0.115 / 0.103 / 0.082). Below m ≈ 20 it halves the
excess and does not remove it (0.067 to 0.094 at m = 5 to 12), because a kurtosis from `m` rows is
bounded by `m`: there ν itself is not identified, which is the condition to withhold a cycle's verdict
on, with a reason.

Fix. Solve each cycle's critical value against the mixture at the pair's `ν̂` (the series at γ = 0; at
γ > 0 one cached table of `boundary_cdf` per γ), withhold where `ν̂` is not identified, and replace the
three doc claims and the row-count remedies with the measured table at 1, 45 and 190 pairs.

### M15-2 (BUG) A configured `bandwidth` near a span's rows flags most stable spans; a clock span puts any bandwidth there

`corrchange.rs:1572-1585` (`bartlett_sd`), `:1716-1720`, `:1752-1755` (the bandwidth read as given);
`crates/rheon-polars/src/spec/limits.rs:111-124` (refused only above `window_rows`);
`tests/test_corrchange.py:1059` pins `bandwidth = window_rows` as accepted.

What is wrong. `ξ` sums to 0 over the span, so with weights `1 − l/b` near 1 the estimate goes to
`(Σξ)²/T = 0`: its bias is of order `b/T` downward and its degrees of freedom about `3T/(2b)`. The limit
law is read as if `b/T` were 0. The row form refuses only `b > window_rows`; under `window_size` the
bandwidth is a fixed count of rows and the span's rows are the data's.

Failure (`mon_bandwidth_clock.txt`; Gaussian, ρ 0.6, nothing changed, α 0.05, share of spans flagged):
row form, `window_rows = 100`: bandwidth 25 → 0.020, **50 → 0.20, 100 → 0.85**. Clock form,
`bandwidth = 5`: a span that holds 4 / 5 / 6 / 8 / 10 / 15 rows flags **0.90 / 0.68 / 0.47 / 0.24 / 0.13**
/ 0.045. Bandwidth 20 on a 10-row span: 1.00. The docstring's "tested at the rows it holds, with no least
count" and "a span too short to carry a verdict cannot flag" hold at bandwidth 1 only (the test that
shows it, `a_clock_span_of_few_rows_is_tested_with_no_floor`, sets `bandwidth: Some(1)`). The same
estimate scales `sequential`'s history.

First principles. The statistic's law at a fixed `b/T` is known (Kiefer and Vogelsang's fixed-b limit:
the critical value grows with `b/T`), and it is the same mechanism as M15-1: carry the scale estimate's
degrees of freedom, `ν ≈ 3T/(2b)`, and its `1 − b/T` bias in the critical value, so `b → T` cannot flag
rather than always flagging.

Fix. Read the critical value at the span's own `b/T` (fixed-b, or M15-1's mixture with the Bartlett `ν`
and the bias factor); until then a span whose rows do not support the configured bandwidth is read at
`⌊ln T⌋`, and the row form's bound and its test move from `b ≤ window_rows` to the condition.

### M15-3 (BUG) `sequential` on tied (tick) data: an infinite statistic and a flag on the fourth monitored row

`corrchange.rs:1866-1873`: `pair_corr(..).clamp(-1.0, 1.0)`, then `atanh`, with the comment "a period
whose rows are collinear where the history's were not has changed".

Failure (`seq_ticks.txt`; Gaussian pairs rounded to a tick, m = K = 100, nothing changed): at a tick of
1 standard deviation (values in about seven levels, as price changes in ticks are) and ρ = 0.9, 19% of
cycles report `stat = inf` and 25% flag, median flag row 4; at ρ = 0.6, 4.7% infinite, 11% flagged; at a
tick of 2 sd and ρ = 0.9, 42% infinite. At half a sd, 1.1% and 4.2%. Four rows such as
`(0,0),(1,1),(0,0),(−1,−1)` have `ρ̂ = 1` exactly. This is the failure task 553 removed (a flag on the
first rows "whatever the data") surviving for data with ties, and `inf` reaches the `stat` column.

First principles. `k` rows cannot evidence `|ρ|` beyond about `1 − 1/(2k)`; the claim "collinear has
changed" is true of many rows and false of four. The history's side already says so: a collinear history
is "no verdict" (`influence_into`, `:1550`). Bounding `|ρ̂_k|` at `1 − 1/(2k)` keeps the power for a true
move to collinearity (z = ½·ln(4k − 1): no flag at k = 4, far past the boundary by k ≈ 30 at m = 100)
and removes the artefact.

Fix. Bound the monitored correlation by its sample's resolution before `atanh` (or report no verdict
while `1 − ρ̂_k² ≤` the history's own collinearity guard), and add a tied-data size test.

### M15-4 (BUG, rule 5) A released state with `kind="sequential"`, `monitor_rows` of 2 or 3 no longer loads

`corrchange.rs:609-617` (the new floor, in `validate`), `:3033` (`restore` runs `validate`).

v2.0.0 accepted `monitor_rows ≥ 2` (`corrchange_v200.rs:427`), core and bank. Task 553 raised the floor
to 4 between pairs inside `validate`, which `restore` runs, so a 1.0.0 to 2.0.0 state of such a spec is
refused with "needs monitor_rows of at least 4". Rule 5's 27th exception says "a state of schema 61 to 71
loads as it was". The file already has the pattern for exactly this: the `n_perm` refusal sits in `new`,
"Refused here and not in `validate`, which a restored state runs too" (`:1187-1189`). Loaded, such a
state is harmless: its periods report nothing (`informed`).

Fix. Move the two `monitor_rows` floors to `new`; freeze a kept state with `monitor_rows = 2` that loads
and reports nothing.

### M15-5 (BUG) `window`: while one column is flat over the pool, every row redraws all `n_perm` permutations

`corrchange.rs:2940` (`if self.perm_crit.is_none() || self.redraw_due()`), `:2369-2378`.

A column constant over the `2·window_rows` pooled rows has no correlation in any arrangement, so every
draw is NaN, `permutation_crit` returns `None`, and "no value in force" is read as "never drawn" on the
next row. Each row then costs `n_perm` passes over the pool, `n_perm·2w·k²`, where the docstring promises
`n_perm·k²` a row "whatever the window": at the defaults and `window_rows = 250`, 500 times the stated
cost for as long as the column stays flat (a halted instrument, a stale feed). The test that covers the
case (`a_permutation_with_no_defined_statistic_draws_no_critical_value`) sets `permute_every_rows: 1`, so
it cannot see it. The answer is that a draw that yields no value is still the draw for its cadence.

Fix. Track "drawn for these windows" apart from "has a value" (reset `since_perm` and the clock either
way; redraw early only before the first draw since the ring started).

### M15-6 (BUG, low) Clock `window`: `crit = inf` on a report whose earlier window is empty, and a stale value after the windows empty

`corrchange.rs:2483-2492` (`perm_crit_for`), `:2444-2466`, `:2741-2755`, `:2905-2907`.

After a quiet stretch of `D` to `2D` with no row in `(t − 2D, t − D]`, or any gap past `2D`, `n1 = 0`
with a value still held: `spread(0, n2) = inf`, so the row reports `stat` null, `crit = inf`, `flag`
false. And when the clock empties the ring, `first` restarts but `perm_crit` and `perm_counts` do not
(a `reset` and `clear_lags` both drop them), so the first report after the refill is compared with a
value drawn from windows that share no row with it, rescaled.

Fix. No critical value where either window has no correlation (`n < 2`); call `restart_windows` when a
trim empties the ring.

### M15-7 (PRINCIPLE) `monitor` at a Bonferroni share: the level is near zero at spans up to 200 rows, and the power with it

`corrchange.rs:830-836` (`monitor_crit`), `:2518-2556`.

`Q` is self-normalised and bounded (`≤ √T/2` at bandwidth 1), so its upper tail is far thinner than
Kolmogorov's at finite `T`: fine at 5% (the docs' table), not at `α/npairs`. Measured
(`mon_size.txt`, `mon_power.txt`, Gaussian, ρ 0.6): at α/45 (ten features) the share of stable pairs
flagged is 0.00x nominal at T = 50 and 100, 0.08x at 200, 0.65x at 1000. For a jump from 0 to 0.6 at
mid-span, power at the shipped value against the value the statistic's own null gives at that level:
**0.025 against 0.25 at T = 100, 0.54 against 0.78 at T = 200** (0.3 → 0.8: 0.04 / 0.32 and 0.67 / 0.87).
A user with ten features and the docstring's own 200-row span has two thirds of the power the docs'
one-pair figures suggest, and at 100 rows a tenth. Holm does not help: its first step is Bonferroni's.

First principles. The conservatism comes from estimating the variance under the null: a large excursion
inflates `D̂`. The maximum over `j` of the pair's CUSUM is a correlation of `ξ` with a step, and the
statistic with the variance taken about the fitted step (the max-t form, `Q_j/√(1 − Q_j²T/(j(T−j)))`)
has the normal-theory tail at every `T`; or the critical value is read from the statistic's finite-`T`
law. Either keeps the level at or under nominal by construction.

Fix. Adopt the studentised form (or a finite-`T` critical value) and measure it at 1, 45 and 190 pairs;
at the least, add the multi-pair table to the docstring, which today gives size and power for one pair
only.

### M15-8 (PRINCIPLE) A moved scale ratio can have a verdict: the quadrant CUSUM reads no scale

`corrchange.rs:2544-2552`, `:2557-2564` (flag withheld, NaN); the 553 decision.

Withholding is right for `ξ`. But `s_t = sign(x_t − med_x)·sign(y_t − med_y)` has
`E[s] = (2/π)·asin ρ` whatever positive path either column's scale takes, so its CUSUM tests the same
null with the ratio moving. Measured (`mon_sign.txt`, x's scale doubling at 0.3T, α 0.05): stable at
ρ 0.9, the quadrant CUSUM flags 0.044 (T = 200) and 0.050 (T = 1000) where the linear one passes its
critical value on 0.52 and 1.00 of spans and the shipped test returns null; with a jump 0.5 → 0.8 as
well, it flags 0.42 and 0.99, where the shipped test returns null on 0.91 and 1.00 of spans. A crisis
that raises one column's volatility and the correlation together is the case users have, and today it
never gets a flag. Its efficiency is lower with steady scales (0.42 against 0.84 at T = 200), so it is
the fallback and not the test.

Fix. Where a pair's ratio CUSUM passes the critical value, read the pair's verdict from the quadrant
CUSUM rather than null; keep `scale_ratio_moved` as the note that the verdict is the quadrant's.

### M15-9 (PRINCIPLE, 552) The fixed counts that remain, and the row counts given as remedies

`corrchange.rs:584-604` (`window_rows ≥ 8`, monitor and sequential), `:718-724` (`n_perm ≥ 20`); docs
`_spec_changepoint.py:1085` ("a few hundred rows"), `:1147` ("a tenth of `window_rows`").

- `monitor`'s 8: `window_size = 3` on the row clock runs where `window_rows = 4` is refused, to the bit
  the same span. The condition exists and is in the tests: a span cannot flag where
  `max_j √(j(T−j)/T) <` its critical value (T ≤ 5 at 5% and one pair; it depends on α, the pairs and the
  bandwidth). Refuse by that predicate, as `n_perm` too small to flag is refused by `perm_rejections`.
- `sequential`'s 8 ("the long-run variance is estimated from those rows") guards nothing: 15% to 19% at
  m = 8 (M15-1). Its condition is M15-1's.
- `n_perm ≥ 20` duplicates `perm_rejections(alpha, n_perm) ≥ 1` at α ≤ 0.05 and wrongly refuses 9 to 19
  draws at α = 0.1, where the test can flag.
- The docs' "few hundred rows" goes with M15-1; "a tenth of `window_rows`" is a measured table, which is
  the right form, and can stay as the table.

### M15-10 (PRINCIPLE) A `flag` of false where nothing was tested

`corrchange.rs:2557-2564`, `:2601-2604`, `:2634-2637`; `docs/OUTPUTS.md:783-786`.

A report with no statistic (a flat column, a collinear pair, an empty window) or no critical value (the
window kind's first report after a fill or a reset) writes `flag = false`. OUTPUTS says `flag` is null
"where `stat` is" and `crit` null "where `stat` is"; both are false in these cases. The monitor's
withheld flag already takes the principled form: no verdict is null. A false says "tested, unchanged".

Fix. `flag` (and `n_flagged`) null wherever `stat` or `crit` is not a number; correct OUTPUTS either way.

### M15-11 (PRINCIPLE) The held permutation value's rescale is first order; redraw by the condition

`corrchange.rs:2474-2492`; `corrchange_clock_tests.rs:234` checks the formula, not the size.

`√((1/n₁+1/n₂)/(1/n₁⁰+1/n₂⁰))` is the large-sample spread. Measured (`perm_rescale.txt`, one pair, draws
and report on independent rows): drawn at (100,100), reported at (50,50) or (200,200): 0.054 to 0.069;
drawn at (5,8) or (20,20), reported at (200,200): 0.057 to 0.082; drawn at (200,200), reported at (5,8):
**0.13 at ρ 0.6, 0.18 at ρ 0.9**. The rate collapsing inside one `permute_every` (a session's end) is the
last case. The condition for a redraw is the counts leaving the range the rescale holds over, not only
the clock.

Fix. Count a redraw due when a report's `(n₁, n₂)` differ from the drawn counts by more than a factor
(2 keeps every measured cell under 0.07), and test the size at the edges.

### M15-12 (PRINCIPLE, 537) The row form's state has no stated cap

`crates/rheon-polars/src/stream/model_cfgs.rs:1224-1233` ("`window_rows` bounds them already");
`corrchange.rs:1256-1265`.

Under `window_size` the held rows are capped (256 KB default, 64 MiB ceiling). Under `window_rows` the
state is `8·width·window_rows` (monitor), twice that (window), `8·width·(window_rows + monitor_rows)`
(sequential), checked against nothing, and `max_state_bytes` is refused: `window_rows = 10⁷` at ten
features is 1.6 GB a group with no refusal, where no clock form may pass 64 MiB. Also unnamed: the
window kind's transient buffers (`work.pool`, a second copy of the ring; `work.stats`, up to 8 MB at
`n_perm = 2²⁰`) and `monitor`'s `work.rows` (a full span's rows kept as spares).

Fix. Check the row form's bytes at the call against the same ceiling, by the same words.

### M15-13 (PRINCIPLE, low) `sequential` takes its history as stable without reading it

`corrchange.rs:1750-1797`. The docstring says the history's constancy is the paper's Assumption 1,
"which `kind = "monitor"` over the same rows checks"; nothing checks it. The history's `ξ` is already
formed for `σ̂`; its CUSUM is one more pass a cycle. A history that fails its own constancy test (one
begun inside a transition, as the history after every flag is) is not a baseline: withhold the cycle
with a reason, or start the history again.

### M15-14 (PRINCIPLE, low) `since_change` under `sequential` still forms correlations of two rows

`corrchange.rs:1906-1950`. Eq. 8's `ρ̂_j` is `±1` at `j = 2`, the remainder 553 removed from the
detector. Measured (`seq_dating.txt`): 0.5% to 2.5% of dated flags land on monitored rows 1 to 3 with
the break at row 30 or 62, and the mean dating error is 10% to 40% above that of the influence-sum
argmax over the same rows (6.8 against 4.8 rows; 10.6 against 8.7), which is what `monitor` dates by.

### M15-15 (TEST) No Rust test reads the scale-ratio check, Holm past its first step, or `n_flagged`

`corrchange_tests.rs` has no test that reaches `held`, `PairStat::ratio`, `flag_withheld`, `monitor_holm`
or `sequential_n_flagged` (grep: none; the only `holm` is the refusal's wording). They are held by
Python alone (`test_a_moved_scale_ratio_withholds_the_flag_by_name`, one span each way; the Holm grid),
which `cargo mutants` does not see. The fixtures do not reach them either: core `corrchange_holm` runs
10-row spans that cannot pass a Bonferroni value, and the bank's `cc_holm` has two features, one pair,
where Holm is Bonferroni (PLAN 550's non-degenerate rule).

Add, in Rust: a pair's ratio just under and just over the critical value (flag 1, flag NaN), one pair
held while another flags (flag stays 1, `n_flagged` counts one), every pair held (NaN, `n_flagged` NaN),
Holm with the second-ranked pair between `α/m` and `α/(m−1)` on both sides, the same for
`sequential_n_flagged`, and a Holm fixture of three or more features whose spans flag.

### M15-16 (TEST) Every size and power test is one pair at `alpha_adjust="none"`, automatic bandwidth, continuous rows

`tests/test_corrchange.py:1640-1799` and the Rust size tests. Missing, each a case above: the default
Bonferroni at several features (M15-1, M15-7); a configured bandwidth at a large share of the span and a
clock span shorter than the bandwidth (M15-2); tied data (M15-3); both sides of `informed`'s `m > 3`
(a clock history of 3 and of 4 rows; the row form cannot reach it); a flat column's redraw count
(M15-5); a clock window whose earlier window is empty (M15-6); the rescaled value's size (M15-11).
`SEQUENTIAL_SIZE` pins the over-rejection as the target ("at most the review's" 0.077, 0.121).

### M15-17 (DOC) Small items

- `corrchange.rs:432-458`: `perm_rejections`' doc comment sits on `up_to_three`; the public function has
  none, and every `[`perm_rejections`]` link lands on it.
- `:1010-1014`, `:814-828`, `:1368-1374`, `:1410`: `seq_crit`, `fixed_crit` and `sequential_crit_of`
  are a dead chain since 553 moved the value to `Monitoring::crit` (computed at `new` and on load, read
  nowhere; the field's doc still says it is the critical value); `n_outputs_for()` returns 5 whatever
  `emit_n_flagged` is and is used by one test.
- `:1496-1501` and the docstring's "cannot flag": true at bandwidth 1 and α ≤ 0.05 a pair (T ≤ 5); at
  `alpha = 0.2`, `"none"`, T = 3 the bound 0.816 is above the critical value 0.736. Say the condition.
- `alpha_adjust="holm"`: `flag` is Bonferroni's on every report but one with a held pair (Holm's first
  step is Bonferroni's); only `n_flagged` moves. The docstring should say so.
- `CHANGELOG.md:252`: the headline "hold their level at every span length and correlation" is the
  monitor's; the entry's own figures for `sequential` are 0.047 to 0.083 and 0.121.

## Decisions re-derived

- 553, "switch to the new statistics" (rule 5's 27th): the linear CUSUM is the right reading of WKD's
  proof and the grid shift is the right constant; sound for one pair. Better answers: M15-7 (the tail),
  M15-8 (a verdict under a moved ratio). The Fisher-z detector's `b + b²` is exact for `ρ̂_h`; it left out
  `σ̂` (M15-1) and ties (M15-3). The exception's "loads as it was" is not true of M15-4's states.
- 553, "no least count of rows": right for `monitor` at bandwidth 1; wrong as stated for `sequential`
  and for any configured bandwidth (M15-1, M15-2). The principle stands; the condition was not written.
- Task 114, WKD's kernel `1 − l/γ` over Newey-West's: both consistent, WKD's is the paper's; no better
  answer.
- Task 328 (9th) and 457/464 (17th): the merged sums and the Lemire draw read correct; the value held for
  `window_rows` reports is measured near α and documented as "about", which is honest.
- Bonferroni by default, Holm as an option: sound (a held pair counted as a step keeps the family-wise
  rate over the pairs that have a law; checked by Holm's proof).

## Checked and found sound

- Out of sample (rule 2): every report is read before the row enters; `predict` and `step` share `read_into`; the redraw follows the report.
- Chunk invariance (rule 3): no per-chunk state; `Work` is not state and a clone drops it.
- Zero weight (rule 9): a weight-0 row enters no ring, key count, span or period; the bank never steps one and scores it through `predict_at` at its stamp; the core's own path decays `n_eff` as the trait says.
- `n_eff` (rule 8): before the update and the row's decay; nothing gates on it here.
- Save/load: custom `Serialize` matches the derived `Deserialize` under named maps; `restore` checks shapes, the clock fields and `ring_rows`; fixtures freeze each clock form, `permute_every`, Holm with `n_flagged`, and realistic cases for monitor and sequential.
- Libm: `Monitoring::crit`, `z_level` are skipped and rebuilt; `atanh` is `libm`'s; no libm result is saved.
- Clock edges: `span_reached` and `WindowClosed::Right` on exact stamps; `(t − 2D, t − D]`, `(t − D, t]` as Polars' `rolling_*_by` reads them; row-clock equivalences (`D` ↔ `D + 1` rows; window `n` ↔ `n`) tested to the bit; `permute_every = inf` never comes due on any stamp form.
- The cap: admit before any clock or decay moves, warning once past half, refusal by the bank; counts rows after the trim.
- Wave 5 recovery (5d17e53d2): the buffers written whole on every path (`co_moments_fixed` copies all three; the wide path zeroes them), `block == 1` reads `order` directly with the same draws, `dev` precomputed gives the same bits, cold Holm functions are the inlined code.
- Permutation test: `perm_rejections`, `min_perm`, the order statistic `stats[len − m]`, unequal windows, short last block, `below_by`'s exact uniformity.
- Kolmogorov series, the theta form, the three-way quantile, `GRID_SHIFT = −ζ(½)/√(2π)`; `boundary.rs`'s cache (one solve per `(p, γ)`), `MIN_SEQUENTIAL_TAIL` held for Holm's ranks too.
- Holm: ranks, `α/(m − rank)`, stop at the first non-rejection, NaN pairs counted in `m`; oracle against statsmodels over 50 seeds.
- Wiring: `corrchange_cfg` defaults (the clock forms' `permute_every` and `monitor_span`), other-kind refusals, `scale_ratio_moved` last in precedence, field sources, `predict_at` on both clocks.
- Reader-facing text: no plan, task or review reference in the docstring, error messages or guides; the docstring's arithmetic (1.5849, 0.0476, 0.0498, 35 and 3 splits, T ≤ 5) checks.
- API names: `window_rows`/`window_size`, `permute_every_rows`/`permute_every`, `alpha_adjust` words as statsmodels has them; Polars has no concept here to match.
