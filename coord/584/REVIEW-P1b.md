# REVIEW P1b: `ewm_profile` (bins, window, quantile, harmonics), the cross operators, `window_quantile.rs`

Read at `rheon/main` 3d174eac1, every line of `crates/rheon-polars/src/windows/profile.rs`, `profile/harm.rs`,
`cross.rs`, `cross/order.rs`, `cross/nb.rs` and `window_quantile.rs` (the whole file, and its diff from v2.0.0); the
profile and cross paths of `windows.rs` (`push`, `flush_in`, `end_in`, `restart_in`, `KernelDef::discount`),
`windows_frame/defs.rs::profile_def`, `formula.rs::profile_of`; `python/rheon/polars/ops.py` 2311-3058 and
`_formula.py` (`_cross`, `profile`, `_origin`, `_span`); `tests/test_ewm_profile.py`, `tests/test_cross.py` (and the
test list of `test_cross_relations.py`); `docs/WINDOWS.md` 362-573, `docs/records/PERIODIC-PROFILE-DESIGN.md`, the
CHANGELOG entries, FEATURES.md's rows, and the profile fixtures in `crates/rheon-polars/tests/state_fixtures.rs`.
Nothing was built; the numbers below are from scripts in `.claude/coord/584/P1b-evidence/` (statsmodels, numpy,
Polars 2.0.0), each with its `.out` beside it.

## Verdict

The bin form of the profile, the two-stack windows, the weighted sketch and the cross operators are careful code:
the arithmetic is the stated definition, the edges are decided on raw clocks, chunk invariance holds by construction
(each row's phase is read from its own clock), zero-weight rows count in no clock, and every state the data sizes has
a named cap checked by row. Three things in the part are wrong at the level of the concept, not the code. The
harmonic variance does not estimate the variance about the fitted curve (I confirm P1a-2, and its proposed fix is
unbiased but still not the right estimator; the residual form is, and it is one-pass in no more state). A clock break
empties a profile, so on the data the operator is for (sessions, nights, weekends) it never holds more than one
stretch, and no doc says so. And the user's "keep reading where `c(φ) < 0`" decision keeps exactly the reads that are
not estimates: measured, a variance read there is not null 1 to 50% of the time and is then 1.3 to 3,900 times the
truth, and the mean read at the same phase has a standard deviation of up to 3,800 around a level of 100 with unit
noise. Beyond those: `cross_std` returns 0.0 where its variance is undefined, the cross state has no frozen fixture,
and a few cap and underflow edges.

## Findings

### P1b-1 BUG: the harmonic variance is not the variance about the curve (P1a-2 confirmed, the fix refined)
`crates/rheon-polars/src/windows/profile/harm.rs:316` (`v = dot(β₂) − dev²`), `:8-11`, `:310-319`;
`profile.rs:250-251`; `python/rheon/polars/ops.py:3016-3030`; `_formula.py:1277-1282`; `formula.rs:2523-2530`;
CHANGELOG 95-116 and 1016-1019. Evidence: `harm_var_estimators.py`, `harm_var_one_pass.py`.

I derived this before reading P1a's file and reach the same two conclusions, so P1a-2 stands on both counts:

(a) With `x = μ(φ) + ε` and fit weights `aᵢ(φ) = wᵢdᵢ zᵢᵀG⁻¹z(φ)` (`Σaᵢ = 1`, the constant is in the basis),
`E v(φ) = c(φ)σ² + [Σ aᵢ μᵢ² − μ(φ)²]`. The bracket is the K-harmonic fit of `μ²` less `μ²`, and `μ²` has harmonics up
to `2K`: it is 0 only for a flat mean or one on at most `K/2` harmonics. For `μ = A cos 2πφ`, `K = 1` it is
`−(A²/2) cos 4πφ`. Measured (statsmodels WLS, weighted and decayed rows over 20 periods, `σ² = 1`, 400 draws, 5,000
rows): `A = 3` reads −3.51 at phase 0 (null on 100% of draws) and +5.55 at a quarter period; `A = 10` reads −48.9
and +51.7. No stream length removes it.

(b) The read is `c(φ)σ²`, never divided by `c(φ)`, while `bias` is refused for harmonics and a bin's default divides
by exactly this factor.

What I add to P1a-2: **its fix (the second moment on `2K` harmonics) is unbiased but is still the wrong estimator.**
Any "fit of `x²` less the square of the fit of `x`" carries the cross term `2 Σ (bᵢμᵢ − aᵢμ(φ)) εᵢ`, which does not
cancel when the two fits use different weights, so its error scales with the cycle's amplitude times the noise, not
with the noise alone. Measured, same streams, RMSE against `σ² = 1` and the share of reads that are negative (null):

| rows | A | current (K on both) | P1a's fix (`x²` on 2K, over `c`) | residual form (below, over its `c_B`) |
|---|---|---|---|---|
| 300 | 0 | 0.18, 0% | 0.26, 0% | 0.18, 0% |
| 300 | 3 | 4.6, 100% at phase 0 | 0.52, 2-4% | 0.19, 0% |
| 300 | 10 | 50, 100% at phase 0 | 1.59, 26-28% | 0.18-0.19, 0% |
| 5,000 | 10 | 50, 100% at phase 0 | 0.35-0.37, 0.2% | 0.045-0.048, 0% |

A daily cycle ten noise deviations high is an ordinary volume or delay profile; there P1a's fix is null on a quarter
of 300-row reads and eight times noisier than it need be. Even where no truncation bias exists (K = 2, the mean on
harmonic 1, A = 3, 2,000 rows) the current form's RMSE is 0.20 against 0.092.

**First principles.** The variance profile is `σ²(φ) = E[(x − μ(φ))² | φ]`: fit the squared residuals about the
fitted curve on the same basis, `v_B(φ) = z(φ)ᵀ G⁻¹ q`, `q = Σ w d z (x − zᵀβ)²`, `β = G⁻¹r₁`. Its error does not
depend on the mean's shape, and on a bin's indicator basis it is the bin's `M2/V1`. It looks two-pass (the residuals
need the final `β`) but is not: `q = r₂ − 2Hβ + Cγ` with `H_aj = Σ w d z_a z_j x`, `C_am = Σ w d z_a y_m` (`y` the
`2K` basis) and `γ` the coefficients of `(zᵀβ)²` on `y`; products of Fourier terms are Fourier terms (`cos a cos b =
(cos(a−b) + cos(a+b))/2`), so `H` is linear in `T = Σ w d x y` (4K+1 numbers) and `C` in `S = Σ w d y₃` (the `3K`
basis, 6K+1 numbers). `harm_var_one_pass.py` rebuilds `v_B` and its share from those sums and matches the row-by-row
computation to 3e-9 relative (uncentred, level 100; centred as `Gram::shift` does it will be tighter) for K = 1, 2, 3.

**The fix, in detail.**
1. State per Gram: `S` (6K+1), `S₂ = Σ (w d)² y₃` (6K+1), `T` (4K+1), `U = r₂` (2K+1), and `n`, `tau`, `c`:
   `18K + 7` numbers. `G`, `G₂` and `r₁` are rebuilt from `S`, `S₂`, `T` at a read (linear), so the Cholesky, the
   `PIVOT` rule and `n_eff(φ)` do not change. Against today's `(2K+1)(2K+2) + 2(2K+1) + 3` for a variance: K = 1
   25 against 21 numbers (200 against 168 bytes), K = 2 43 against 43, K = 3 61 against 73, K = 8 151 against 343;
   P1a's fix kept as Grams is 32, 77, 142, 767. A row's update becomes O(K), from O(K²). So the state rule is met
   without a raise from K = 2 up, and K = 1 grows by 32 bytes a Gram.
2. The shift about the weighted mean stays (`T_m += δ S_m`, `U_a += δ(2T_a + δ S_a)`); a merge adds the sums after
   the shift, as today; a decay scales `S`, `T`, `U` by `d` and `S₂` by `d²`.
3. The share: `E v_B(φ) = c_B(φ) σ²`, `c_B = Σ aᵢ (1 − 2hᵢᵢ + zᵢᵀMzᵢ)`, `hᵢᵢ = wᵢdᵢ zᵢᵀG⁻¹zᵢ`, `M = G⁻¹G₂G⁻¹`, also
   from `S` and `S₂` (verified in the same script); on a bin it is `(V1² − V2)/V1²`. `bias=False` (the default, as a
   bin) reads `v_B / c_B`; `bias=True` reads `v_B`; drop the refusal of `bias` with `harmonics` (the three places
   above). Mean of `v_B / c_B` over the table's draws: 0.98 to 1.01.
4. Withheld where `c_B(φ)` is not above its floor (P1b-3) or `v_B < 0` (possible only where some `aᵢ < 0` dominate;
   0% of the table's reads, against today's 30% in `harm.rs`'s own test, whose "122 of 400 withheld" is this bias:
   `A²/2 = 5e-7` against `σ² = 3.3e-7`, and `cos 4πφ > 2/3` on 27% of phases).
5. Layout: the profile is in no release, so the windows fixtures regenerate; no loader.
6. Tests: a known `σ²` under a curve (A = 0, 3, 10 noise deviations; phases 0, 1/8, 1/4) with the mean of the reads
   inside Monte Carlo error; the oracle is statsmodels `WLS` of the squared residuals of its own `WLS` fit, which
   computes `v_B` itself; `harmonics=1` on `tests/test_ewm_profile.py`'s `stream` (cycle 3, noise 1), where today's
   test uses `harmonics=2` and so never meets the bias (`:666`); `harm.rs:810-842` draws about a flat level of 10,
   which is the one mean the bias vanishes for.
7. Docs: the docstring's "the variance the fit of x² less the square of the fit of x" (`ops.py:3020-3021`), the two
   refusal messages that give it as the reason, WINDOWS.md 558-562, CHANGELOG 95-116 and 1016-1019.

### P1b-2 PRINCIPLE: a gap past `gap_cap` or a session change empties the profile
`crates/rheon-polars/src/windows.rs:2802-2806` (`restarted` includes `own.session_changed || own.capped`),
`:4003` (`end_in` sets `g.restart` for a cut as for a reset), `:4081` (`restart_in`: `g.profile.clear()`);
`profile.rs:948`, `:979-981`. Silent in `ops.py:2931-2939` and `docs/WINDOWS.md:493-573`.

A profile's state is cleared at every clock break, as a window's queue is. `gap_cap` is required with a clock and is
one value for every formula of the call, and so is `session`.

Failure: hourly bars on trading days, `rp.stream.with_windows(df, vol=rp.ops.ewm_profile("r2", period="1d", bins=24,
half_life="30d", closed="left"), m=rp.ops.ewm_mean("r", half_life="1h"), clock="t", gap_cap="2h", group="symbol")`.
Each night (and each weekend at any `gap_cap` shorter than the weekend) is a gap past the cap, so each morning every bin is
empty: `vol` is null on the first row of every hour of every day, and on later rows of the hour holds that day's rows
alone. With `session="date"` the same at any `gap_cap`. The 30-day half-life never acts. The uses the docstring
names ("each hour of the trading day", the design record's "minute of the trading session") are the ones this
defeats. The tests do not see it: `stream()` runs around the clock and every run sets `gap_cap` to 30 days or more
(`tests/test_ewm_profile.py:44-70, 153`); the design record's realistic case, "an intraday volatility U-shape with
weekends missing", was not written.

First principles: a window ends at a gap because it would otherwise measure across a silence (a value held, a row
`ℓ` back that is no longer `ℓ` rows ago). `rheon-core`'s own account (`clock.rs:256-262`) is that decay "copes with
that by construction". A profile's phase is read from the absolute clock and its weights from absolute age; nothing
in it spans the gap. Only a reset (a step back past `restart_after_step_back`, a session under
`session_gap="reset"`) makes its ages meaningless.

Fix: keep `g.profile` across a cut (carry `End` into the restart and clear the profile only on `End::Discard`), decay
by the uncapped age as now; say in the docstring and the guide what a break and a reset each do; add the weekend and
the `session=` cases, held to the same `group_by` oracle over the whole frame.

### P1b-3 PRINCIPLE: where `c(φ) ≤ 0` the read is an extrapolation, for the variance and the mean (the "keep reading c < 0" decision)
`harm.rs:313` (`.abs() <= PIVOT`), `:20-26`, `:301-309` (the mean has no such test), tests `:756-774`;
CHANGELOG 111-113; `ops.py:3024-3028`. Evidence: `harm_c_negative.py`.

`c(φ) = 1 − Σaᵢ²`, and under equal noise the fitted mean at `φ` has variance `σ² Σaᵢ²`. So `c(φ) < 0` says exactly:
the fit at this phase is noisier than one row read alone. That is not a curiosity of the variance; it is the
harmonic form's "a phase no row has reached". The decision keeps those reads because they are "not 0 by
construction". True, and they are also not estimates: `E v = c σ² < 0`, so a read that survives the `v < 0` rule is
positive by noise alone. Measured (unit noise about 100, rows on the first fifth of a period, 2,000 draws; every
case passes `solve`'s `PIVOT` rule, at `cond(G)` up to 2.6e9):

| K, rows | read at | `c(φ)` | variance not null | median of those (truth 1) | sd of the mean read |
|---|---|---|---|---|---|
| 1, 200 | 0.35 | −0.43 | 49% | 1.27 | 1.19 |
| 2, 200 | 0.25 | −10 | 22% | 3.1 | 3.4 |
| 3, 200 | 0.21 (the next row's phase) | −1.4 | 38% | 1.4 | 1.55 |
| 3, 200 | 0.35 | −1.8e5 | 1.5% | 291 | 424 |
| 3, 200 | 0.60 | −1.4e7 | 0.9% | 3,902 | 3,802 |

Under `closed="left"` in a stream's first period (or the first after a restart, or across a data gap) each row reads
just beyond the phases seen, which is this table. A bin there reads null; the harmonic form reads a mean of 100 ±
424 and, now and then, a variance of 291.

This is the condition rule (CLAUDE.md, "no row counts"): the estimate's own finite-sample uncertainty at the rows in
hand. Fix: (1) the variance is withheld where the share is not above the floor, one-sided (`c ≤ PIVOT`), which also
makes `v/c` (P1b-1) well defined; (2) the mean keeps `G₂` too and is withheld where `c(φ) ≤ 0`. Cost of (2), to
state under the state rule: `p(p+1)/2` numbers a Gram for a mean, 120 to 168 bytes at K = 1 (the CHANGELOG's own
measure for the variance: 0.99 to 1.07 of the instructions a row); in the sums form of P1b-1 it is `4K + 1` numbers.
A cheaper sufficient test with no `G₂` exists (`n_eff(φ)` above the largest decayed row weight, a one-number
recursion), but it withholds reads that `c` would keep. Tests on both sides: the table's phases 0.21 and 0.10 for
K = 3, and K = 1 at 0.25 (`c = +0.78`, read) against 0.35 (withheld).

### P1b-4 BUG: `cross_std` reads 0.0 where its variance is undefined
`crates/rheon-polars/src/windows/cross.rs:257` (`var.max(0.0).sqrt()`), reached from `:246-256` and through
`cross/nb.rs:114-120`. Evidence: `small_checks.py`, item 1.

Under `bias=False` the variance is NaN where `V1² − V2` is not above 0. `f64::max` returns the other argument for a
NaN, so the standard deviation is `0.0`, a value, not null. `profile.rs:839-840` has the right form and the comment
that says why ("`max` would make a withheld NaN 0").

Failure: a stamp of two rows with weights 1 and 1e-17 (`V1 = 1` in doubles, `V1² − V2 = 0`): `cross_std` reads 0.0,
and the docstring's own example, `(r − cross_mean) / cross_std`, reads ±inf. Also any weights at or above about 1.4e154 (`V2 = inf`, `V1² − V2 = NaN`).

Fix: `let var = if var < 0.0 { 0.0 } else { var };` as in the profile. Test both sides of `V1² − V2 > 0`: weights
`(1, 1e-9)` read, `(1, 1e-17)` null; `tests/test_cross.py:51` draws weights from 0.2 to 3.0 only.

### P1b-5 TEST (rule 5): no frozen fixture holds a cross operator's state
`crates/rheon-polars/tests/state_fixtures.rs` (profiles at 618-627 and 680-685; no `cross_*` tree anywhere under
`crates/*/tests`); the state is `cross.rs:264-307`.

`Cross` is serialized inside the windows state (version 15): the open stamp, `acc`, `prev`, `open_rows`, `prev_rows`,
`nb_open` with each row's keys, `nb_bytes`, `nb_prev`, `refs`, `warned`, `warning`. Every field but the first five is
`#[serde(default)]`, so a rename or a reorder decodes silently as empty. The Rust and Python tests round-trip within
one build, which freezes nothing. Rule 5 asks a fixture for every form a layout can take.

Fix: one `with_windows_cross` fixture saved mid-stamp with rows held: a `"right"` mean, a `"left"` weighted std, a
`"left"` rank (a non-empty `prev_rows`), a `"right"` quantile (`open_rows`), a `"right"` and a `"left"` neighbors
operator (`nb_open` with keys, `nb_prev`), a `cross_ref` with its reference row seen (`refs`), and the half-cap
warning raised; a test that decodes the file and holds each of those non-empty. In the same pass, the harmonic forms
not frozen: a mean (a Gram with no `G₂`) and a fit with no window (the one harmonic fixture is a windowed variance).

### P1b-6 BUG (rare): a ratio is read through an absolute decay, so three forms give three answers once the weight underflows
`profile.rs:607-610` (`moments`: both stacks decayed to the read time, then merged), `:773` (`q.weight(k, tau) <=
0.0`), `harm.rs:498-506` (`Harm::read`); against `profile.rs:816-823`. Evidence: `small_checks.py`, item 2.

Every statistic here is a ratio in which the decay to the read time cancels; the bin form says so and reads
undecayed. The other forms decay first. Once a phase's newest row is more than about 1,074 half-lives old the factor
is 0: the windowed mean is `0/0 = NaN` if both stacks hold rows and the old mean if only one does (so the read
depends on whether a turn-over has happened), the quantile is withheld, the harmonic fit is withheld (`G = 0`), and
the bin form reads its mean. `G₂` goes at half that age (`d²`), where `c(φ)` then reads 1.

Failure: `period="1d", bins=24, half_life="1m", window_size="3d"`: 23 hours between visits is 1,380 half-lives; the
first row of each hour reads null where the same call without `window_size` reads yesterday's mean. A half-life far
below the period is an odd call, so this is rare; the point is one question with three answers.

Fix: merge the front stack into the back at the back's own time (the newer of the two) and read there; read a
quantile wherever the sketches hold stored weight (`QSide::read` is already relative to the newest anchor); read
the harmonic fit at the newer Gram's time.

### P1b-7 BUG (537, small): three edges of the profile's cap
`profile.rs:884-886` and `:900-909`; `windows.rs:2687-2691` against `:2702-2733` and `:2802`; `profile.rs:919-925`
against `:1027-1032`.

(a) A group's first row, and its first after a restart, is checked at the definition's bytes alone: the row and a
quantile's first octave (80 to 104 bytes and 512) are not counted, so the row that takes the state past the cap is
taken and the next is refused. `max_state_bytes=135`, one bin, a window: row 0 leaves 136 bytes held, row 1 is
refused "would hold 216". The docstring says the run refuses the row that would take it past.
(b) The check runs before the clocks are stepped and reads `g.restart` as set by an earlier row, so a row that itself
restarts its group is checked against the state it is about to discard and can be refused for it. (Moot for a cut if
P1b-2 is adopted; still true of a reset.)
(c) Under a window only the row's own bin is evicted; rows outside the window in other bins are counted until a row
next lands there, and a refusal can name bytes that are already dead. `window_size` below the period makes it the
usual case (`period="1d", bins=24, window_size="1h"`: about 24 hours of rows held and counted for a one-hour window),
and the docstring's "under a window the rows inside it" is then off by the same factor.

Fix: count the row and the growth on a fresh state; step the clocks before the check (or check after `restarted` is
known); before refusing, evict every bin at `now` and count again (no cost on the row that is not refused), and say
in the docstring that a bin is emptied when it is next reached.

### P1b-8 TEST: cases no test holds
- A gap past `gap_cap`, a session change and a reset with a profile (P1b-2): whichever behaviour is chosen is untested.
- A cross operator and a profile in one call. P1a-1 is real as seen from this side: `profile::flush` writes at
  `out.first + j` (`profile.rs:1090-1093`) and `flush_in` passes `first: p.ops.len()` (`windows.rs:3975`) where `push`
  passes `ops.len() + cross.len()` (`:3021`); `Parts` (`:3118-3140`) carries no cross count.
- The harmonic variance against a known noise variance under a curve; `harmonics=1` on the tests' own stream (P1b-1).
- Both sides of `c(φ)`'s floor from the negative side, and a near-singular Gram either side of `PIVOT`: only exact
  rank deficiency and a well-spread fit are tested (`harm.rs:658-669`, `test_ewm_profile.py:687-701`), and
  `min_samples=12` in the statsmodels test (`:670`) skips the rows from 5 to 11 where the two could differ.
- `period="7d"`, `"14d"`, `"168h"` (P1b-9a), and a negative or zero `origin` as a number.
- A zero-weight row's own read on the row clock, under each `closed`: `test_a_zero_weight_row_reads_its_phase...`
  compares the rows of weight above 0 only (`:318-324`).
- `cross_std` either side of `V1² − V2 > 0` (P1b-4), over every group and over neighbors.
- The underflow reads of P1b-6 and the first-row cap of P1b-7(a).

### P1b-9 DOC
(a) **The phase is not Polars' `t − t.dt.truncate(period)` for `"7d"`.** `profile.rs:739` starts any period that is a
whole number of weeks in nanoseconds on Monday; Polars starts `"1w"`, `"2w"`, `"3w"` on Monday and `"7d"`, `"14d"`
at the epoch, a Thursday (`polars_truncate_weeks.py`: equal for `1w`, `2w`, `3w`, `2d`, `5h`, `36h`; unequal for
`7d`, `14d`). Rheon's rule is the better one (one span, one phase, however it is written, a `timedelta` included),
so the fix is the sentence: `ops.py:2896-2898` and `:3000-3001`, `profile.rs:12-14`, WINDOWS.md 547-548, CHANGELOG
1011. The same sentence is elapsed time on a zoned clock (4h at 05:00 on the day the clocks go forward, as the design
record measured); the text beside it says wall clock, so write the formula on the wall clock:
`w − w.dt.truncate(period)`, `w = t.dt.replace_time_zone(None)`.
(b) `half_life` (`ops.py:2862-2867`) and WINDOWS.md 553-554: "a phase not seen for a long time weighs little". In the
bin form nothing reads that weight: a row reads its own bin, the decay cancels, and `min_samples` counts rows ever.
A bin unseen for a year reads the same value as the day it was last fed. Say that, and that `window_size` is what
drops old rows (the design record's "go stale and be withheld" was not built).
(c) `Raises` (`ops.py:2943-2956`) omits: `harmonics` not a whole number from 1 to 64; `bins` and `harmonics` both
or neither (`TypeError`); `harmonics` with `stat="quantile"` or any `bias`; `quantile` given without
`stat="quantile"` (`TypeError`); `bias` given for a mean or a quantile (`TypeError`, "bias is given"); `origin` not
finite, or a duration not above 0.
(d) `docs/FEATURES.md:162`: "mean, variance or standard deviation" omits the quantile and the harmonic form.
(e) `harm.rs:110-111`: "every platform then holds the same bits" holds for the basis only; the Grams are scaled by
the platform's `exp2` (`windows.rs:565`), as the CHANGELOG's Windows note itself records.

### P1b-10 PRINCIPLE (name, reverses part of PLAN 588): `origin` is Polars' `offset`
`ops.py:2824, 2893-2898`; `_formula.py:1488-1509`; CHANGELOG 192.

The parameter is a span added to the default start (`"9h30m"`, `"6d"`). Polars names that `offset`
(`group_by_dynamic(every, period, offset)`), and pandas' `resample` keeps the two apart the same way: `origin` is a
timestamp, `offset` a timedelta added to it. 588 renamed `offset` to `origin`, away from both. The user's own rule
("where Polars has the concept, use its name") gives `offset`; nothing is released under either name. In the same
place: a number may be 0 or negative, a duration must be above 0 (`"0s"` and `"-2h"` are refused, `0.0` and `-2.0`
taken), though the phase is a remainder and every finite span is meaningful; take any finite duration.

### P1b-11 USER: the cross operators' default cap against the cross-sections they are for
`cross.rs:372-383`, `ops.py:2354-2362`. Evidence: `small_checks.py`, item 3.

Under `closed="right"` each operator is charged `8 · (outputs of the whole call + 1)` bytes for every row of the open
stamp, against a default cap of 256 KB. A stamp may then hold 16,384 rows with one operator column in the call, 5,461
with 5, 2,978 with 10 and 1,057 with 30 (8,192, 4,096, 2,520 and 992 for a rank or a quantile). A panel of 3,000
symbols with ten formulas is refused on its first stamp at the defaults, and every unrelated formula added to the
call lowers the count. The refusal names the fix, and the accounting is documented, so nothing is wrong; whether the
default should hold a few thousand rows a stamp at a typical call's width (4 MiB would hold 16,000 rows at 30
columns) is a cost and taste trade-off with no principle to settle it: a cap must exist, and its size is the user's.

## Checked and found sound

- Bin moments (`profile.rs:851-865`, `Mom::add/merge`, `cross.rs:227-234`): West's weighted Welford with decay,
  re-derived; the reliability-weights correction `V1²/(V1² − V2)` is `1/c` for the indicator basis.
- The decay cancels in every bin ratio (`read` undecayed), so a bin one row fills has `V1² − V2` exactly 0.
- Phase: integer arithmetic on temporal and integer clocks; `rem_euclid` at a negative clock; a float phase that
  rounds to the period lands in the last bin and at share 0; Monday origin equals Polars for `1w`, `2w`, `3w`; the
  wall clock through chrono-tz across both changes and a half-hour zone (Rust and `zoneinfo` tests).
- Chunk invariance (rule 3): the phase is the row's own clock; ties read one value per stamp; no state depends on
  where a chunk ends. Out-of-sample (rule 2): `"left"` reads before the stamp's rows join; `"right"` is the
  library's and Polars' convention and the docstring steers an adjustment to `"left"`.
- Zero weight (rule 9): no division by a zero weight anywhere (`add` is reached only at `w > 0`; `b.v1 > 0` guards
  the first decay); the row clock does not count the row; it reads where the clock stands.
- Window edges: `outside` in integers for nanoseconds and integer clocks, `closed`'s far end as Polars'
  `rolling_*_by`; the two-stack turn-over and pop (moments, Grams and the sketch's three-weights-a-row restore)
  rebuild exactly the remaining rows; `pop(front − 1)` matches `prev`'s newest-first order.
- `window_quantile.rs`'s weighted additions: `push_weighted`, `turn_over_weighted`, `growth` (an upper bound on what
  a push adds), `weight`, `has_shape`/`holds`/`covers` (a damaged row outside the arm is refused, not indexed); the
  walk from the top for `p > 0.5` returns the same bucket as the walk from the bottom; a decay to 0 folds to an
  empty sketch with `scale` reset, so `w / scale` never divides by 0.
- `solve` (Cholesky, relative pivot, no jitter) and `Gram::shift`/`add`/`merge` algebra; `n_eff(φ)` closed form.
- State (537): every data-sized part is named and capped by row (window rows, sketch buckets, harmonic rows; a
  cross stamp's held rows, values, keys, the stamp before's members), bar the edges in P1b-7. New serde fields carry
  `#[serde(default)]`. I found no path on which a state that passes `fits`/`has_shape` panics.
- 552: no tuned row count in the part. `min_samples` is the user's and Polars'. The cross operators' "fewer than two
  members" is structural (it is `V1² > V2` at positive weights, the condition for a spread), and a null for a lone
  row keeps a residual of exactly 0 from being learned as data; it departs from Polars' `over(clock)`, which the
  docstrings and tests say.
- Cross ranks against Polars' five methods in both directions, the `"left"` rank "as though added last", the six
  interpolations as the docstring defines them (held to Polars over the stamp by `tests/test_cross.py:440-481`), the
  weighted `inverted_cdf` (the total is the last
  cumulative sum, so the last share is exactly 1), neighbors resolved at the stamp's close, the reference row
  refused twice, a clock break forgetting the stamp before, a reset discarding the open stamp.
- Decisions re-derived and kept: decay by the clock's age (right on an uneven grid, equal to per-period smoothing on
  an even one); the wall clock for a zoned phase; calendar periods refused; `min_samples` over a weight;
  `closed="right"` by default; a quantile from `ewm_quantile`'s sketch; a harmonic window in two stacks of Grams with
  no downdate; no jitter in the solve.
- Not measured (read-only review): `phase` parses the zone name on every row of a zoned clock (`profile.rs:735`),
  and `Gram::read` allocates four vectors a read; both could be resolved once per definition if a profile shows up
  in a budget.
