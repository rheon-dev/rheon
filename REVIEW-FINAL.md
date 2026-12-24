# holt: the final review's changes (not for merging)

**From the coordinator.** The model is built as specified: the reviewer's own derivations match it to 6e-15 and 5e-13. What is left:

- **A: do not build it.** The schema stays 76. No release carried 76, so a state written by an earlier build of 76 is owed nothing
  (CLAUDE.md, rule 5), and other models' layouts have moved under the same number on the branch yours will join. Leave the current set's
  fixtures as they are: the coordinator regenerates them at the merge.
- **B: build it.** A young 2.2.0 state (schema 75 and before) of a fixed start reads its trend's clock too heavy, and the loaded model is
  worse than 2.2.0 going on. Section 0 has both causes, the failing inputs and both formulas, checked by emulation. Derive each yourself
  before you build it and say if you find it wrong. Hold: every row of the table; saved after 1, 2, 3, 15, 60 and 1,000 rows; hourly rows
  in seconds and weight 0.001 as they are now; even unit steps at weight 1 to the bit or to rounding, as the draft exception says; the
  first forecast after the load 2.2.0's; what is loaded saves and loads again to the same bytes. A test on each side of every condition.
- **C: build it.** The CHANGELOG and the draft exceptions name the largest costs the review measured (sections 2 and 3), and the new
  largest moves of saved states after B.
- Keep the heuristic start in commits of its own, as now, and say which of B's code belongs to it, so that it can still be left out.

Push at least every 30 minutes, "Question:" for a decision, "Done:" at the end with what you ran.

---

# Review of `refs/vm/fix-holt` at fe77049de ("Done:"), 2026-12-24

Base `c6946bbe3`. Read at 82b4bef95; fe77049de differs from it in two doc files only
(`docs/models/forecasting-and-trees.md`, `python/rheon/_spec_trend.py`), checked by diff.
Built here: the tip's wheel (`pkg_new`), and the tip with the heuristic start's commits
reverted (`pkg_noh`). 2.2.0 is `task-890/pkg_rel`. Everything below was run by me unless it
says otherwise; scripts and cached results are in `sim/`.

**Verdict: NOT READY, on two defects of the loader and schema, both small. The model itself
is built as specified and I found no fault in it.**

## 0. Required changes

**A. The schema number must move (76 to 77).** `main` already writes schema 76, with the
trend's weight counted by rows. The branch keeps 76 and reads a state of 76 as counted by
the clock (`SLOPES_ON_THE_CLOCK = 76`), so a state written by a build of `main` loads and is
read under another meaning, which rule 5 (a) excludes, where the rule for a schema no
release carried is a refusal by its number.
Failing input (`sim/dev76.py`, the writer is the build of `main` in
`coord/fable-915/pkg_main`): `holt`, warm start, every weight 1,000, 200 rows, saved, loaded
by the branch. It loads without a word; the rms error over rows 201 to 500 after is 1.82
against 0.86 for the writer going on (step 0.01 at weight 1: 0.58 against 0.46). Under
`start="known"` or `"heuristic"` the same file is refused as "damaged, since its trend's
weight is out of range", which it is not, and at weight 0.001 it loads and is misread.
The repository shows the same thing: the committed fixture `holt_heuristic` of the current
set, written by `main` at schema 76, is refused by the tip as "damaged"
(`every_fixture_saves_its_bytes_again`). Regenerating the set under the same number leaves
every such file in the field misread or misnamed; under 77 it is refused by its number.

**B. A young 2.2.0 state of a fixed start has its trend's clock read too heavy.**
Two causes, both in `ets.rs`:

- `read_young_start` (heuristic) takes the clock since the start *stood*, which includes the
  first step, one clock unit with no row in it. At 60 rows a clock unit that is 60 rows of
  clock the slope never saw.
- `read_level_weights` (known) leaves the trend at the marker `-1.0`, a settled clock,
  whatever the state's own count of rows says. Where 2.2.0 had given its start up (heavy
  rows, many rows a unit) the state's slope is a few rows old and is then held as a long
  history's.

Failing inputs (2.2.0 saves after 15 rows, trend on, level half-life 20 rows, trend 80;
rms error of the forecast against the signal over rows 11-50 / 51-200 after the load):

| state | 2.2.0 going on | loaded by the branch | never stopped |
|---|---|---|---|
| known, 60 rows a clock unit | 0.99 / 0.36 | 1.56 / 1.31 | 0.20 / 0.18 |
| known, every weight 1,000 | 0.50 / 0.21 | 0.91 / 0.70 | 0.17 / 0.18 |
| known, every weight 30 | 0.31 / 0.21 | 0.40 / 0.33 | 0.17 / 0.19 |
| heuristic, 60 rows a clock unit | 1.31 / 0.47 | 1.85 / 1.19 | 0.86 / 0.32 |

Level-only states of the same kinds move by under 1e-3: it is the trend alone
(`sim/saved.py new SX_`). Saved after 60 rows the loss is the draft exception's own line
(0.339 to 0.404); the draft has no younger state, where it is three times that.

A reading that removes it, checked by emulation (`sim/emu.py`, `sim/emu_known.py`: the
continuation written in numpy from 2.2.0's own level and trend; with the branch's reading it
reproduces the library's loaded forecasts to 8e-15 in all 11 cases, so the emulation is the
loader):

- heuristic: the trend's share from `T - first_step`, the clock from the first row. Loaded
  becomes 1.26 / 0.42 at 60 rows a unit (2.2.0 going on: 1.34 / 0.48); unchanged on even
  unit steps and on hourly rows in seconds.
- known: `V = settled * min(1, (1 - lam_b^T') / q)`, `q = 1 - lam_b^T * sat_b / V_rows` the
  rows' share of 2.2.0's own count (`sat_b = 1/(1 - lam_b^first_step)`), `T'` the clock since
  the start with the first step counted as no more than one of the rows' steps. This is the
  level's `u = A/W` said of the trend. Loaded then equals 2.2.0 going on within 0.007 noise
  sd in the three failing rows above, stays at rounding on unit steps at weight 1 (4e-15),
  and is the branch's own reading where the start was held too heavy (hourly rows in
  seconds, weight 0.001).

**C. Text.** The CHANGELOG's account of what the heuristic start costs leaves out its largest
costs (section 3), and the trend's entry leaves out the late loss after a very long gap
(section 2). Both are measured below.

## 1. Built as specified, and right from first principles?

**The level, `W = A/u`.** A known start is the state of a fit long run on rows like those to
come. Its settled weight is `W_inf = sum over all past rows of lam^age * w`. The rows since
the start hold `A = sum lam^age * w`, the rows before it `lam^T * W_inf`, so
`W_inf = A/(1 - lam^T) = A/u`, and the gain is `w*u'/A'` with `A' = lam*A + w`,
`u' = 1 - lam*(1 - u)`. The code is that (`level_mean`), state in `w_level`, `w_trend`,
`gain_w[j][0]`, no new field. Consequences, all confirmed on the library: weights times a
constant change no forecast; the first row's gain is `1 - lam^s` whatever its weight; rows of
weight 1 a unit apart take the constant gain to the bit.

**The trend.** `V' = lam_b*V + s`, `b' = (lam_b*V*b + (l' - l))/V'`: the level's total
move over the total clock. Fixed forms begin `V = s/(1 - lam_b^s)` at the first learned step.
A row at the last row's stamp adds its move and no clock.

**The season.** A phase's first weight is the bucket's weight at the level's rate,
`W*(1 - lam_l^(P/m))`, over `1 - lam_s^P`, then `W_p' = lam_s^gap * W_p + w`. Exactly 1 a
bucket on one row of weight 1 a bucket.

**The heuristic start** (`weigh_start`): after the replay, `u = 1`, `W = A`;
`V = min(V, span of the line)`; a phase's weight at most its held visits' weight.

**Checks.** I wrote the fixed forms in numpy from the derivations above, not from the code
(`sim/model.py`), and the warm start's recursion with the slope on the clock
(`sim/check_warm.py`):

| | cases | worst relative difference, library against the written-out form |
|---|---|---|
| known start (seasons, damping, tied stamps, nulls, weight-0 rows, 4 clocks) | 144 | 5.7e-15 |
| heuristic, no season | 96 | 6.6e-15 |
| heuristic, season, statsmodels' states | 24 | 1.8e-15 |
| warm start, slope on the clock, larger of textbook and line-fit gains | 150 | 5.1e-13 |

2.2.0 matches the slope-by-rows form in all 150 warm cases and the clock form in 105 (the
ones where they coincide). So the Done message's two claims hold: the slope counts by the
clock it was measured over, and rows at one stamp move it.

Two things the derivation says the heuristic weights are not: `W = A` gives a ten-row
line's level about two to three times the evidence it has (the replayed state is mostly the
line's value at its beginning), while `V = span` is about right for the slope. They are a
step in the right direction, not an optimum; the several-rows-a-bucket costs in section 3
are where the overstatement shows.

## 2. Better and worse than 2.2.0 against the true signal

159 scenarios, 12 series of 8 targets each, truth matched to the half-lives (Harvey's local
linear trend for Holt's gains), noise sd 1; rms error of the forecast against the noise-free
signal over forecasts 1-10 / 11-50 / 51-200 / 201+ (seasonal: seasons 1 / 2-3 / 4-10 /
11-40). A known start is handed over from a fit that never stopped, which is also run on.
`sim/report.py W_|K|H`. 29 scenarios keep every bit (every warm, known and one-row-a-bucket
seasonal form on unit steps at weight 1), 2 move by rounding, 128 move; no forecast is null
in one build and served in the other.

**Warm start: nothing worse.** Ratios new/2.2.0 where it moves:

| | 1-10 | 11-50 | 51-200 | 201+ |
|---|---|---|---|---|
| lognormal steps | 0.76 | 0.32 | 0.51 | 0.70 |
| Poisson arrivals | 0.78 | 0.03 | 0.05 | 0.002 |
| bursty | 2.2.0: 7e6, 8e17, 4e46, inf; new: 30.9, 0.44, 0.21, 0.12 | | | |
| lognormal weights, sigma 1 / 2, even steps | 0.92 / 0.62 | 0.87 / 0.08 | 0.75 / 0.003 | 0.75 / 5e-5 |
| a gap of 2.5 trend half-lives | 1.00 | 1.00 | 0.62 | 0.92 |
| slope that turns (four clocks) | 0.16-1.00 | 0.08-1.00 | 0.04-1.03 | 0.13-1.05 |

Largest ratio above 1 anywhere: 1.05 (a turning slope on lognormal steps, late), 1.03.

**Worse, warm and fixed alike: late after a very long gap** (`sim/gaps.py`). A gap of `G`
leaves the trend holding a clock of `G`, forgotten only at the trend's half-life. Forecasts
2-200 after the gap are better than 2.2.0's (0.54 / 0.24 / 0.22 against 0.97 / 1.4 / 0.57),
forecasts 201-600 worse: 1.12 times at 30 trend half-lives, 1.33 at 100, 1.39 at 1,000
where the signal stood still over the gap, and 1.07, 1.09, 1.23 where it wandered on.
The builder names this as a later task; it is in neither the CHANGELOG nor the plan.

**Known start.** Better, against a fit that never stopped (2.2.0 / new / never, forecasts
1-10 then 51-200):

| | 2.2.0 | new | never |
|---|---|---|---|
| hourly rows, clock in seconds | 0.190, 0.681 | 0.183, 0.193 | 0.178, 0.193 |
| every weight 1,000 | 1.297, 0.256 | 0.197, 0.190 | 0.197, 0.190 |
| every weight 0.001 | 0.199, 0.581 | 0.186, 0.185 | 0.186, 0.185 |
| Poisson arrivals | 0.403, 16.0 | 0.161, 0.194 | 0.158, 0.194 |
| season, every weight 1,000 (seasons 1, 4-10) | 1.387, 0.755 | 0.422, 0.416 | 0.422, 0.416 |
| season, 12 rows a bucket | 0.287, 0.177 | 0.190, 0.162 | 0.164, 0.158 |

Worse than 2.2.0 (new/2.2.0), every one from the same cause, the first rows setting the
unit of weight and rate:

| regime | 1-10 | 11-50 | 51-200 |
|---|---|---|---|
| first row 100 times heavier, level only | 1.62 | 1.32 | 1.03 |
| first row 100 times lighter | 1.73 | 1.27 | 1.01 |
| the same with a season (seasons 1, 2-3, 4-10) | 1.38 | 1.94 | 1.09 |
| a gap of 2 level half-lives after row 5 | 1.20 | 1.10 | 0.99 |
| about 3 rows a stamp, random | 1.00 | 1.03 | 1.06 |
| five rows a stamp, level only | 1.02 | 1.02 | 1.00 |
| season with 30% nulls (seasons) | 1.00 | 1.03 | 1.04 |

All gone by forecast 51 to 200. The docstring and CHANGELOG state the first two (as "1.7
times") and the order of rows within a stamp (I measure at most 0.09 noise sd under a known
start; 2.2.0's was 0.54 late).

Not worse than 2.2.0 but no better, and worth the owner knowing: at 60 rows a clock unit a
known start is still nearly given up at its first row (0.51 over ten forecasts against 0.18
never stopped; 2.2.0 level-only 0.52), because the start stands one clock unit, three
half-lives here, before the first row. The docstring says so ("2.6 times"). The CHANGELOG's
heading, that the starts "read neither the clock's unit", is true of the weight and not of
where the start stands.

**Half-lives.** Level half-life none: every bit kept in all starts (the level never moves;
2.2.0's errors there, 30 and up, are unchanged). Trend half-life none: bits kept under warm
and known. Short (3 rows): within 1% everywhere. Long (200): the fixed starts gain most
(heuristic 0.71 / 0.34 / 0.15 / 0.04 of 2.2.0's error).

**Damped, multiplicative.** Read as their undamped, additive forms throughout: within 0.02
of them in every pairing I ran.

## 3. The heuristic start alone

Three builds on the 63 heuristic scenarios: 2.2.0, the branch without the heuristic commits
(`noh`), the branch (`sim/report.py H rel noh new`).

**With it against without it: never worse by more than 1%.** Largest new/noh: 1.01 (season
without a trend; level half-life half a season). Typical: 0.77 / 0.40 / 0.19 / 0.53 on unit
steps at weight 1, the same with a slope, damped, hourly rows, any weight scale.

**Without it the branch is worse than 2.2.0** wherever 2.2.0's fault had been hiding the
heuristic's overweight, because the start weights alone make a heuristic start as heavy as
a known one in every unit (noh/2.2.0):

| regime | 1-10 | 11-50 | 51-200 | 201+ |
|---|---|---|---|---|
| every weight 1,000 | 1.24 | 2.41 | 4.55 | 1.87 |
| 60 rows a clock unit | 0.82 | 1.43 | 3.62 | 2.29 |
| lognormal weights | 1.02 | 1.25 | 2.41 | 1.96 |
| a fifth of rows close after the last | 1.00 | 2.14 | 2.13 | 0.43 |
| season, 12 rows a bucket (seasons) | 1.35 | 1.36 | 1.34 | 1.14 |
| season, lognormal weights | 1.23 | 1.39 | 1.33 | 1.24 |

So the two parts are separable in git and not in merit: leaving the second out is a loss
against 2.2.0 on such data, not only a gain forgone.

**With it, against 2.2.0.** Better nearly everywhere: unit steps at weight 1
0.77 / 0.40 / 0.19 / 0.53; hourly rows in seconds 0.68 / 0.21 / 0.03 / 0.02; bursty from
1e7 and up to 1.3 / 1.3 / 0.33 / 0.19; a season, one row a bucket 0.97 / 0.84 / 0.69 / 0.85.
Worse (new/2.2.0):

| regime | first span | second | third |
|---|---|---|---|
| season, 12 rows a bucket, add / mul | 1.30 / 1.26 | 1.13 / 1.16 | 0.94 / 0.96 |
| season, 3 rows a bucket, add / mul | 1.17 / 1.17 | 1.02 / 1.01 | 0.84 / 0.80 |
| season, lognormal weights, 1 / 3 a bucket | 1.18 / 1.24 | 1.12 / 1.14 | 0.76 / 0.92 |
| season, about 3 rows a bucket at random times | 1.26 | 1.06 | 0.47 |
| season, damped, 3 a bucket | 1.10 | 1.00 | 0.93 |
| level only, every weight 1,000 (forecasts 1-10, 11-50) | 1.40 | 1.03 | 1.00 |

In each, 2.2.0's weights were too light by its fault, and too light happens to suit a start
read from few rows. The CHANGELOG names twelve rows a bucket as "0.33 to 0.36" over seasons
2 to 4; the first served season, which it does not give, is the 30%.

**A wild row just after the start** (`sim/probes.py wild`): a value 1,000 noise sd off at
the first served row moves the next forecast by 118 where 2.2.0's moved 34 (and the warm
start's 364); by row 31 it is 54, by row 151 the same as 2.2.0. Under warm and known starts
a wild row moves exactly what it did. A value of 1e300 leaves the same forecasts non-finite
as in 2.2.0, no more.

**What the lost parity means** (`sim/probes.py parity`, statsmodels' `ExponentialSmoothing`
with `initialization_method="heuristic"`, 20 series a line, largest difference in noise sd):

| | first forecast | next 9 | 11-50 | 51-200 | 201+ |
|---|---|---|---|---|---|
| 2.2.0, and the branch without the commits | 5e-14 | 9e-14 | 2e-13 | 2e-13 | 6e-14 |
| branch, no season, half-life 20 | 5e-14 | 1.3 | 4.7 | 5.2 | 2.0 |
| half-life 5 | 4e-14 | 0.58 | 0.78 | 0.39 | 2e-4 |
| half-life 50 | 4e-14 | 1.5 | 8.0 | 15 | 14 |
| additive, m = 6 | 7e-14 | 0.49 | 1.1 | 1.0 | 0.26 |
| additive, m = 12, long half-lives | 2e-13 | 0.61 | 3.7 | 4.2 | 2.9 |

A user who checks `start="heuristic"` against statsmodels now sees agreement in the fitted
states and one forecast, then differences of whole noise standard deviations for several
half-lives. The differences are statsmodels' error, not `holt`'s (section 2), but the check
they ran in 2.2.0 fails. The way back is documented and works: statsmodels' initial states
handed to `start="known"` reproduce its whole fit
(`test_a_known_start_handed_statsmodels_heuristic_states_is_its_whole_fit`, passes on the
wheel).

**Can it be left out by dropping its commits? Yes for the code, by hand for the text.**
On fe77049de, `git revert` of `9c0d6f787 51cefe276 ea10508eb 3bf79192d 772d5429f` is clean
(the first is a later split of a test file that sits on the others and has to go with
them). The result's `crates/`, `tests/` and `oracles.toml` equal 096733d51's. Its wheel
builds; its 191 holt Python tests pass; its Rust holt tests fail only where the tip's do
(section 8); statsmodels parity is back at 1e-13; on unit steps at weight 1 it equals 2.2.0
exactly. The docs commit `efee1ee86` and the three docstring
commits after it do not revert: conflicts in `python/rheon/_spec_trend.py` and
`docs/models/forecasting-and-trees.md`, and the CHANGELOG entry stays. Those need a hand
edit.

## 4. The third row of a warm start

The same. Forecast 3 is identical in the two builds (largest relative difference 2.6e-16
over 400 series on eight clock and weight patterns): 2.1 noise sd on even steps, 13.8 with
a first step of 0.1, 132 with 0.01, 13,200 with 1e-4. Nothing is withheld in either. From
forecast 4 on they are equal on even steps at one weight and the branch is better
elsewhere (Poisson steps, forecast 8: 0.95 against 8.2; lognormal weights, forecast 21:
0.66 against 1.42). The two-row slope is as unguarded as it was; the builder lists it as a
later task and it is not in the plan.

## 5. Rules

`sim/rules.py`, 40 configurations (start x season x trend x damping, two clocks), and
`sim/wsum.py`, 20:

- **Chunks:** one chunk against chunks of 7: identical.
- **Save and load** at rows 3, 8, 13, 35, 36, 150 (before, inside and after the held rows):
  identical; a re-saved loaded 2.2.0 state goes on to the bit in all 174 saved cases.
- **Weight 0:** rows of weight 0 put between the rows, one as the first row, move no other
  forecast (under 1e-9), are themselves predicted, and move `weight_sum` nowhere. A leading
  row of weight 0 starts no clock.
- **`weight_sum`** equals 2.2.0's in every start, and `status` and reasons are 2.2.0's.
- **Scale of the weights:** every weight times 1,024 or 0.001 changes no forecast.
- **No row counts:** none added. The ten held values are statsmodels' definition, as
  before. New constants are rounding bands (1e-9).
- **A wild row:** section 3.
- **Out of sample:** the written-out forms predict before they learn and match.

One soft spot, not a required change: `read_young_start` stops reading a start as young
where `lam^T` falls under 1e-9 (30 level half-lives), and the trend's share then jumps from
`1 - lam_b^T` to 1. With a trend half-life a hundred times the level's that is a jump from
0.19 to 1 in the trend's clock between two states a row apart.

## 6. Tests loosened or changed

| test | change | verdict |
|---|---|---|
| `tests/test_holt.py`, two-row line against the textbook | `assert same == (half_life > t[-1])`, both ways | justified: while nothing is forgotten the line fit's slope gain is the larger |
| `ets_tests.rs`, written-out model | restated to `A/u`, clock trend, bucket weight | it is the definition; my independent copy agrees to 6.6e-15 |
| `a_row_at_the_last_rows_clock_teaches...` | the trend now moves | follows from the derivation; the order of rows in a stamp now moves a warm forecast by 9e-15, was 1.57 |
| `the_order_of_rows_within_a_stamp...` | known: 0.6 until the start is forgotten; damped 0.05 for good | a stated cost; I measure 0.09 at most |
| `a_heavier_row_is_the_row_given_more_than_once` | known: 0.33 until forgotten | same |
| `tests/test_second_opinion_ets.py` | heuristic parity narrowed to states and first forecast (16 ulps); later rows held to the written-out form at 1e-12 and asserted to differ from statsmodels | the withdrawn promise itself: the owner's second question |
| `oracles.toml` | six heuristic cases retired, six `_start` cases added | the same question; a retirement is not a tightening |
| `tests/test_released_state.py` | `holt` 0.11, `full_holt` 2.2, marked as waiting for the grant | the owner's; honestly marked |
| `state_fixtures` | three new `*_slopes_by_rows` fixtures, forms 466 to 469 | fine; freezes the marker form |
| frozen fixtures, pinned bits | left failing | correct: 1 lib test and 4 fixture tests fail on the tip, all `holt`, as the Done message says |

## 7. Saved 2.2.0 states

`sim/saved.py new`: 174 cases, 12 states of 8 targets each, saved by 2.2.0 at 15, 60 and 300
rows (2, 6, 20 seasons).

- **Every one loads. The first forecast after the load is 2.2.0's exactly (0 in all 2,088
  states), no forecast is null that 2.2.0 served, and a re-save goes on to the bit.**
- **Unit steps, weight 1:** warm 0 to 7e-15; known 4e-15 to 1e-14 (rounding, not bits);
  seasonal known, one row a bucket, 2e-15 to 3e-14. Half-lives of none: 0.
- **Heuristic, unit steps, weight 1:** moves by definition, 4.95 noise sd saved 5 rows
  after its start, 2.1 after 50, 0.011 after 290. The loaded state's error is below 2.2.0's
  going on (11-50 after: 1.02 against 2.23).
- **Elsewhere** the largest move is 2.2.0's own fault being forgotten: known, hourly rows in
  seconds 1.4 to 1.6; weight 0.001, 1.0; lognormal weights 2.8; Poisson arrivals, thousands
  (2.2.0 had run away). Where 2.2.0 had a fault the loaded state is the better one from
  forecast 51 on, with three kinds of exception. Required change B. A slope already thrown
  when saved, which is kept and takes about three trend half-lives to forget (warm, Poisson
  arrivals, saved at 60 rows: 52 / 33 / 2.1 against 44 / 26 / 10 over forecasts 11-50,
  51-200, 201-600). And a known start that is the truth itself, which my saved cases hand
  in: there 2.2.0's holding it too hard on light rows looks good for a while (season,
  weight 0.001, seasons 2-3 and 4-10: 0.33 / 0.40 loaded against 0.19 / 0.31, and 0.39 /
  0.41 for a fit that never stopped), as does one row of weight 1 among twelve a bucket
  (2 to 5% for ten seasons).
- **Seasonal known, weight 1,000, young:** 0.99 / 0.98 / 0.67 against 0.90 / 0.69 / 0.46
  (seasons 2-3, 4-10, 11-30): most likely required change B again; I did not separate the
  trend's part from the season's there.

**The draft exception's truth.** Its figures that I could set beside mine agree: first
forecast 0; unit steps at rounding; known "sixty rows a unit" 0.339 to 0.404 (mine
0.56 / 0.23 to 0.64 / 0.34); seasonal weight 1,000 worse after the load; heuristic unit
steps 1.65 to 1.21, largest move 1.9 (mine 2.1). What it understates: it samples one age
(60 rows), and the loss of required change B is three times larger at 15. What it does not
say at all: a state of schema 76 from `main` (required change A). The frozen fixtures'
largest moves (5.9e-3 to 4.9e-2) I did not reproduce beyond seeing each fixture test fail
on a `holt` case at the size the message gives for its first row.

## 8. What I did not check

- The 16-row largest move of each frozen fixture; clippy; the oracle ledger's hashes; the
  +1.8% instruction count; any mutation run; Windows or x86.
- The whole test suite: I ran the holt Python tests (218 pass on the tip, 191 on the
  reverted tree) and `cargo test -p rheon-core --lib holt` and `--test state_fixtures` on
  the tip (110 pass and 1 fail; 87 pass and 4 fail, the failures all `holt`'s waiting for
  the grant). On the reverted tree the same two commands give 101 pass and 1 fail, 87 pass
  and 4 fail: the same five tests on the same fixtures, and nothing of the revert's own.
- The remedies of required change B are emulated in numpy, not built in Rust.
- `label_clock`, `embargo`, `gap_cap`, horizons beyond one step, more than one group.
- Real data: every figure is from simulated series whose truth matches the half-lives.

## 9. For the owner

**The start weights.** Under `start="known"`, and for seasonal values, `holt` now weighs
the start by the rows' own rate and weight instead of assuming one row of weight 1 per
clock unit. Better: the clock's unit and the scale of the weights no longer matter, so
hourly rows on a clock in seconds go from 3.5 times the error of a fit that never stopped
to within 3% of it, weights of 1,000 from 6.6 times to equal, and rows of weight 1 one unit
apart keep every bit. Worse: the first rows set the scale, so a first row 100 times heavier
or lighter than the rest, or a long gap among the first rows, costs 1.2 to 1.7 times the
error over the next ten rows and is gone by the fiftieth. A saved 2.2.0 model loads and
gives the same next forecast; on unit steps at weight 1 it goes on to rounding, and
elsewhere later forecasts move by 1 to 3 noise standard deviations, toward the better fit.
Without the second change below, `start="heuristic"` becomes up to 4.6 times worse than
2.2.0 on heavy, dense or unevenly weighted rows, so the two are best taken together.

**The heuristic start.** Under `start="heuristic"` the fitted start now counts as the few
rows it was read from, not as a long history. Better: a wrong starting slope is forgotten in
tens of rows instead of hundreds, so on plain data the error is 0.4 of 2.2.0's over
forecasts 11 to 50 and 0.2 over 51 to 200, and no case I ran is more than 1% worse with it
than without it. Worse: only the fitted states and the first forecast still equal
statsmodels'; later ones differ from it by 1 to 15 noise standard deviations for several
half-lives, and a user who wants statsmodels' numbers must hand its initial states to
`start="known"`, which still matches it exactly. Also worse than 2.2.0: with several rows
per seasonal bucket the first served season's error rises 17% (three rows) to 30% (twelve),
and a wild value right after the start moves the forecasts 3.4 times as far. A saved 2.2.0
model loads with the same next forecast; saved within a few half-lives of its start its
later forecasts move by up to 5 noise standard deviations, toward the truth, and an older
one goes on unchanged.
