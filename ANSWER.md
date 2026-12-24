# Coordinator's decisions on this answer (not for merging)

1. Build the level's weight as `W = A / u`, by the section "Build" below.
2. Take the optional load of section 3 for `start="known"`: `u = max(A / W, 1 - lam^T)`. The heuristic start keeps `u = A / W`.
3. The season's weights go in the same release, in a commit of their own after the level's, by section 4. Simulate it first, with the
   same bands and the same handover, several rows a bucket included; if `A / u` is not clearly better there than 2.2.0, stop and write
   `Question:` with the table. State its bytes a target as a function of `m`, beside today's.
4. Restate the two tests of section 1.3 as it says; do not loosen them for the warm start. Put a test on each side of every condition you add.
5. Extend the exception's draft by the reviewer's sentence, and by one for the season. It stays a draft: the owner has not granted it. Give the
   largest move measured on the library, for the level, the trend and the season, in the draft and the CHANGELOG.
6. When all is in: the closing checks, then `Done:` with a summary under 300 words. A fresh review of the finished build follows.

# The level's weight under a known or heuristic start: answer to DESIGN.md at e059f4d81

**Build it as designed, `W = A / u`.** The claims reproduce. Three things go with it, none a change of form:
the guards in "Build" below, a restatement of two tests the design breaks (rows at one stamp, section 1.3),
and the documentation of section 2. One optional improvement to the load (section 3). The season is the same
definition and not the same state (section 4).

Everything here is numpy (`sim/level*.py` in this directory, 400 series a line, no build). Two set-ups:

- **Exact filter** (`level1.py`): the author's set-up, a start drawn from the filter's settled covariance, error over the
  exact filter's. It reproduces the design's `A / u` column within 0.08 in every line (other seeds), and its 2.2.0 column's
  3.1 to 3.3 and 2.4 to 2.5.
- **Handover** (`level2.py`, `level3.py`): a fit of this kind runs 1,500 rows on the stream, its level and trend are then given
  as the known start, and each reading is compared with that fit going on with its own `W`. This is the claim "settled"
  tested directly: a reading that is right finds `W` again. Ratios below are rms forecast error over the never-stopped
  fit's, rows 1-10 / 11-50 / 51-200 / 201-1200 after the start. That fit is 1.00 of the exact filter at one weight and
  1.14 to 1.20 at lognormal weights, in every band.

"First" is the first step in the rows' mean steps: 1/3600 is hourly rows on a clock in seconds, 60 is rows a second apart
on a clock in minutes.

## 1. The limits

### 1.1 Where it is right (measured)

| clock, first, weights, half-life in rows | 2.2.0 | `A / u` |
|---|---|---|
| even, 1, one weight, 20 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| even, 1/3600, one weight, 20 | 1.07 / 1.50 / 3.35 / 1.29 | 1.03 / 1.01 / 1.00 / 1.00 |
| even, 1/3600, one weight, 50 | 1.03 / 1.22 / 1.85 / 2.32 | 1.00 / 1.00 / 1.00 / 1.00 |
| Poisson, 1, one weight, 50 | 1.00 / 1.00 / 1.00 / 1.00 | 1.01 / 1.01 / 1.01 / 1.00 |
| Poisson, 1/3600, one weight, 50 | 1.03 / 1.20 / 1.92 / 2.42 | 1.01 / 1.00 / 1.00 / 1.00 |
| bursty (gamma 0.3 steps), 1, one weight, 20 | 1.02 / 1.01 / 1.00 / 1.00 | 1.05 / 1.03 / 1.00 / 1.00 |
| five rows a stamp, 1/3600, one weight, 50 | 1.03 / 1.20 / 1.88 / 2.38 | 1.02 / 1.02 / 1.00 / 1.00 |
| whole stamps, three rows a stamp on average, 1, 20 | 1.00 / 1.00 / 1.00 / 1.00 | 1.03 / 1.03 / 1.01 / 1.00 |
| the same, 1/3600 | 1.01 / 1.13 / 1.70 / 2.58 | 1.01 / 1.01 / 1.00 / 1.00 |
| even, 1, lognormal (sigma 1), 20 | 1.01 / 1.00 / 1.00 / 1.00 | 1.03 / 1.02 / 1.00 / 1.00 |
| even, 1, every weight 1,000, 20 and 50 | 2.98 / 1.25 / 1.01 and 4.29 / 1.91 / 1.10 | 1.00 / 1.00 / 1.00 |
| even, 1, every weight 0.001, 20 | 1.09 / 1.58 / 3.01 / 1.07 | 1.00 / 1.00 / 1.00 / 1.00 |

- **Weights times a constant**: no forecast moves (largest move 3e-14 at times 1,000 and times 0.001). 2.2.0 gives the start
  up at the first row at times 1,000 and freezes it at times 0.001.
- **A long gap**: `u` goes to 1 and `W` to `A`, the warm start's mean. A gap of 10 half-lives before row 31: 1.00 in every band.
  A gap of 2 half-lives before row 6 at first 1/3600: 1.20 / 1.10 / 1.00, where 2.2.0 is 1.13 / 1.95 / 3.53.
- **A drift of the rate**: ten times the rows from row 101, and a fourfold rise over 400 rows: 1.00 in every band. Once `u`
  is near 1 the form is the never-stopped fit's own recursion, so it follows a rate exactly as that fit does (which is then
  1.15 and 1.07 of the exact filter: the weighted mean's property, not the start's).
- **A weight of 0, a null target**: a fifth of the rows at weight 0: 1.01 / 1.01 / 1.00. `T`, `u` and `A` move only at a
  learned row, by the whole step carried in `since`, which is the rule for a row that teaches nothing.
- **Damped and seasonal forms**: the gain does not depend on the form. Under a season the first step is a bucket; several rows
  a bucket is the "five a stamp at first 5" line of 1.2: 1.17 / 1.06, against 2.2.0's 1.29 / 1.13. Not simulated: the damped
  recursion itself, the multiplicative guard, the heuristic start's replay. They are reasoned in "Build".

### 1.2 Where it costs (measured; each is to be said in the documentation)

| case, half-life 20 | 2.2.0 | `A / u` |
|---|---|---|
| rows 60 a clock unit (first 60) | 2.80 / 1.25 / 1.05 / 1.00 | 2.78 / 1.25 / 1.05 / 1.00 |
| five rows a stamp, first 5 | 1.29 / 1.13 / 1.00 | 1.17 / 1.06 / 1.00 |
| first row of weight 0.01, the rest 1 | 1.00 / 1.00 / 1.00 | 1.88 / 1.32 / 1.01 |
| first row of weight 100, the rest 1 | 1.00 / 1.00 / 1.00 | 1.68 / 1.41 / 1.04 |
| the same at first 1/3600 | 1.76 / 1.72 / 3.14 / 1.23 | 1.75 / 1.45 / 1.05 / 1.00 |
| fifth row of weight 100, the rest 1 | 1.00 / 1.00 / 1.00 | 1.19 / 1.38 / 1.04 |
| even, lognormal sigma 2 | 0.97 / 0.91 / 0.98 | 1.18 / 1.08 / 1.01 |
| Poisson, lognormal sigma 2 | 0.97 / 0.87 / 0.97 | 1.21 / 1.08 / 1.00 |
| even, lognormal sigma 2, first 1/3600 | 1.12 / 1.67 / 3.18 / 1.06 | 1.06 / 1.05 / 1.00 / 1.00 |

- **The first learned row** is the one place the clock unit still enters. `T` there is the first step plus the steps of the
  rows before it that taught nothing, never 0, and `g = u = 1 - lam^T` whatever the row's weight. With rows 60 a clock unit that
  gain is 0.875 where the settled one is 0.034: the start is given up at its first row, exactly as in 2.2.0, and `A / u` then
  behaves as a warm start (which is the right weight for a level known from one row). No scale-free rule can do better at
  row 1: the rate is not known there. Accepted.
- **The first row sets the unit of weight.** A first row a hundred times lighter than the rest is taken at the full first
  gain (its noise is ten times the others'), and a row a hundred times heavier, first or early, is read as the stream's
  rate: it takes at most `u'` of the level though it deserves 0.78, and the rows after it are weighed down by
  `(100 + n) / n`. This fades as `1/n`, not at the half-life. In these lines 2.2.0 reads 1.00 only because the stream
  was built at its assumption, weight 1 and one row a clock unit; at any other scale it has the same loss and the larger
  ones of 1.1. In the simulation the heavy row is truly that precise (noise variance `r / w`).
- Heavy-tailed weights cost 0.2 of the error in the first ten rows and 0.1 in the next forty. The same reason.

I tried three forms to remove these (a weighted mean laid on `A / u` read before the stamp, the same with each row's gain
capped at `u'`, and a start weight kept as state and moved toward `A / u`). None is better: the first gives the start up at
the row after a light one (3.40 / 2.12), the second is within 0.11 of `A / u` in every line, better in four and worse in two, and breaks at near-ties instead of
ties (1.3),
the third learns the rate too slowly (1.49 / 1.98 at first 1/3600). `A / u` is the best of the four. They are `mean`,
`capmean` and `held` in `level2.py`.

### 1.3 Rows at one stamp: the form is not a weighted mean while `u < 1`

At one stamp `u` stands and `A` grows, so `W_k = W_(k-1) + w_k / u` and the gain is `w_k / W_k`: a row adds `w / u` to the
weight and is taken at `w`. So until the start is forgotten:

- **Order within a stamp moves later forecasts.** Five rows a stamp, the same values reversed within each stamp: the next
  stamp's forecast moves by 0.15 of the noise's sd rms and 0.46 at most after the first stamp, 0.10 / 0.39 over stamps 2-5,
  0.03 / 0.20 over stamps 6-20, 0.004 at most after 60 (first 5, half-life 20). At first 1/3600: 0 after the first stamp,
  0.02 / 0.07 over stamps 2-5. 2.2.0 and the warm start: 1e-13.
- **A row of weight 2 is not the row twice.** From a common first stamp on: 0.18 of the noise's sd at most over the first
  five stamps at one weight (half-life 8), 0.02 at half-life 40, 0.24 at lognormal weights.
- **The first stamp**: its rows take `u1 * w_k / S_k`, `S_k` the stamp's weight so far. Five equal rows move the level by
  `1 - prod(1 - u1/k)`, about `2.3 * u1`. Rows 2-5 at the first row's stamp cost 1.01 / 1.01 (1.09 / 1.06 at first 1/3600,
  where 2.2.0 is 1.10 / 1.50 / 3.10).

The effect fades as `(stamps so far) * 0.5^(T / half-life)`; it is exactly 0 once `u` rounds to 1. It is inherent: a form
that learns the unit of weight from the rows as they come weighs a row by what is known when it arrives, and a form that
waits for the stamp to end must keep the level the stamp began from (new state) and then differs between a tie and a
near-tie by the same amount. `A / u` at least is continuous: rows a millionth of a clock unit apart and rows tied give the
same forecasts (measured, 0.000), where the capped mean differs by 0.09 rms / 0.26.

**Required of the build**: `the_order_of_rows_within_a_stamp_changes_no_later_forecast` and
`a_heavier_row_is_the_row_given_more_than_once` hold the known start to 1e-11 from the first stamp. Under `A / u` they
cannot. Keep them at 1e-11 for the warm start, and for the known start assert 1e-11 only from the stamp where
`(stamps + 1) * 0.5^(T / half-life) < 1e-12`, with a stated bound before it (the figures above are maxima over 400
series). The replicate test also needs a common first stamp for its three streams: the first row sets the unit, so
streams that open with rows of weight `2w`, `w` and `0.01w` are three different starts under any scale-free form.

### 1.4 `u = 0`, no half-life, rounding

- A learned row never has `T = 0`: `since` starts at the first step. `u' = 0` at a learned row only where `lam` rounds to 1
  (no half-life, or a step under about 1e-16 half-lives). Then `g = 0` and the level is held: 2.2.0's behaviour ("sets no
  cadence"). Write it as a branch, not as `w * 0 / A'`: see "Build".
- `1 - lam` carries a relative error of `eps / (1 - lam)`, and `u` sums it; `A` sums `lam`'s in the same way. `W = A / u` is
  then as exact as 2.2.0's `1 / (1 - lam)`: no new loss, no `exp_m1` needed.

## 2. What a known start claims, and what the documentation must say

"Settled" is the right reading, and the only one the arguments can carry. A caller gives a level for one of three reasons:

1. **A state handed over** from a fit that ran before (the parameters of a saved model, a fit in another system). Settled is
   then exact, and the handover table is that case: 1.00 to 1.05 at one weight wherever the rows are no closer than the
   first step.
2. **The textbook recursion**: `initial_level` as statsmodels and R read it, constant gains from the first row. Settled is that
   definition, and the branch at weight 1 keeps it to the bit.
3. **A belief**: a level the caller knows exactly, or a guess. Neither can be said without an uncertainty, and the API takes
   none. Settled sits between them: an exact level is given up at the half-life, a poor one is kept that long. The second
   belongs to `start="warm"` or `"heuristic"`.

The second half of the claim, that the rows behind the start were like the rows to come (their rate and their weights), is
new with this design and must be said, because it is what makes a light or heavy first row cost. Where the past ran at
another rate the start's weight is off by the ratio of the rates, and that is forgotten at the half-life.

The guide and the docstring must say, in these terms (no reference to this record):

- A known start is the state of a fit that has run for a long time on rows like the ones to come. It stands one clock unit
  before the first row, one season bucket under a season. Name the unit for a temporal clock.
- The first learned row moves the level by `1 - 0.5^(T / half_life)` of its error, `T` the clock from where the start stands
  to that row, whatever its weight. From then on the level is a weighted mean whose weight is `A / u`: the decayed weight of
  the rows learned since the start, over the share `u = 1 - 0.5^(T / half_life)` of a settled span they have filled.
- Every weight times a constant changes no forecast. The first rows set the unit: a first row far lighter or heavier than the
  rows after it is weighed wrongly, up to 1.9 times the error over the first ten rows at a factor of 100, gone in about 50.
- Rows much closer than one clock unit: the first row is taken at a large gain and the start is mostly given up there (2.8
  times the error over the first ten rows at 60 rows a clock unit). Give the clock in a unit near the rows' spacing, or
  start warm.
- Rows at one stamp are taken in the order they come while the start is remembered, and a row of weight 2 is close to, not
  exactly, the row twice; both hold exactly once the start is forgotten, a few half-lives on. Give the largest measured
  move.
- On an even clock whose step is not the first step, the constant gain is reached as `(n - 1) / n` at row `n`, so
  statsmodels' recursion is matched to the bit only where the step is the first step and every weight is 1.
- A level that is a guess is kept for a half-life: use the warm or the heuristic start.

## 3. A 2.2.0 state: `u = A / W`

Right. In a 2.2.0 state `W = lam^T * W0 + A`, so `A <= W` and `u` is in `(0, 1]`. It reads the saved `W` as the settled
weight the state's own rows imply, which makes `W` continuous across the load: nothing moves at the load, and the first
forecast after it is 2.2.0's to the bit (level and trend are untouched). On an even clock of the first step's size at
weight 1 the saved `W` is the saturation to the bit, the branch is taken, and the state goes on as if never stopped (rule
5, tier b); `u = A / W` is then `1 - lam^T` in exact arithmetic. Elsewhere the next gain differs unless `A = W` or
`W = w / (1 - lam)` (algebra: the two forms' next weights differ by a multiple of `(A - W) * ((1 - lam) * W - w)`), and
the state continues under the new definition from what it holds (tier c).

What it moves, measured (`level4.py`, `level6.py`; rows 1-10 / 11-50 / 51-200 after the load, over the never-stopped fit's):

| state saved by 2.2.0 | 2.2.0 going on | `u = A / W` | `u = max(A / W, 1 - lam^T)` |
|---|---|---|---|
| even, first 1, weight 1, after 100 rows | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| first 1/3600, half-life 20, after 10 rows | 1.23 / 1.64 / 3.46 | 1.18 / 1.10 / 1.00 | 1.12 / 1.03 / 1.00 |
| the same after 100 rows | 2.87 / 3.49 / 3.21 | 2.81 / 2.39 / 1.09 | 2.50 / 1.58 / 1.01 |
| first 1/3600, half-life 50, after 100 rows | 1.64 / 1.83 / 2.62 | 1.63 / 1.67 / 1.28 | 1.55 / 1.35 / 1.06 |
| every weight 0.001, half-life 20, after 60 rows | 2.07 / 2.46 / 2.53 | 2.02 / 1.69 / 1.03 | 1.81 / 1.23 / 1.00 |
| every weight 1,000, half-life 50, after 10 rows | 2.45 / 1.58 / 1.08 | 2.45 / 1.58 / 1.08 | 2.45 / 1.58 / 1.08 |
| first 60, after 10 rows | 1.50 / 1.14 / 1.04 | 1.50 / 1.14 / 1.04 | 1.50 / 1.14 / 1.04 |

A state that began too heavy is put right over one to two half-lives of rows, where 2.2.0 needed about ten. One that began
too light (weights far above 1) has `u` near 1 and goes on as before: its start was given up long ago and `W` is the
weight its level was in fact formed with.

**Optional, and I would take it for `start="known"`**: `u = max(A / W, 1 - lam^T)` with `T = first_step + clock - since[j]`,
all three in the state (`clock` is the sum of every row's step, the first row's included, and `since[j]` begins at the first
step, so this is exact for a known start), then `gain_w[j][0] = A / u`. A saved `W` above `A / (1 - lam^T)` claims more
than a settled span at its own rows' rate: that is the 2.2.0 fault itself, and the new definition can never hold it, so it
is cut at the load and the state is right at once (third column). A `W` below it is kept. The first forecast is unchanged
either way. Not for the heuristic start: its start stands one step before its first held bucket, whose clock the state does
not keep, so `T` would be too long where leading rows lacked the target; there `u = A / W`.

Validation at the load, any schema: `W` unset (NaN) or not finite, or `A = 0`, gives `u = 0`; otherwise `u` is clamped to
`[0, 1]` (rounding can put `A / W` an ulp above 1). A state of the current schema with `u` outside `[0, 1]` or not finite
is refused: a schema-76 state written before this change holds a count of rows there (one of 1 or less cannot be told
apart, and schema 76 was in no release).

Rule 5: the frozen known and heuristic fixtures of schemas 61 to 75 continue to the bit only where every row is on the
branch. The others need the user's exception, and the 105th as drafted (`EXCEPTION-DRAFT.md`) names the trend only. Add
to it, so that it is one exception for one move: "and the level's weight under a known or heuristic start, which a state
of schema 75 or earlier holds as a count of rows begun at one row of weight 1 a clock unit, and which is read from the
load on as `A / u`, `u = A / W`: the forecast at the load is the saved state's, and later ones move where the state's
rows were not of weight 1 one first step apart."

## 4. The season's weights

I agree that saved models should move once: the same release, and the same loader key (`schema_version < 76`). It is the
same definition: phase `p` has `W_p = A_p / u_p`, `u_p = 1 - lam_s^(T_p)`, `T_p` the clock since the phase's start stood,
which by today's convention is one season before the phase's first learned visit. It is not the same state. The level
finds `A` and a free slot for `u` already there; a phase has only `season_w` (`W_p`) and `season_at`. `A_p` can be read as
`W_p * u_p`, but `u_p` needs the clock of the phase's first learned visit, which is not kept and cannot be had from the
model's clock where a phase's first occurrences taught nothing, or under `gap_cap`. So:

- one new array, `u_p`: `m` doubles a target (about `9m` bytes saved: 216 at `m = 24`, 1.5 KB at `m = 168`), a third more
  than the three arrays a seasonal target holds now. Bounded by the model's shape. It is a layout addition: fixtures,
  `state_bytes`, and the size stated to the user before it lands.
- its own commit and its own simulation in the same wave. The fault is narrower there: the clock unit does not enter (the
  first visit's gap is the season), only the scale of the weights and the rows a bucket. I have not simulated it. The 1.3
  effect will be there too, and larger, because rows that share a bucket are the ordinary case for a season.

If the season's change cannot make this release, the trade is the coordinator's: the level alone moves non-seasonal
states once and seasonal ones twice (now and at the season's change); holding the level for the season leaves the 3.4
and 4.7 of section 1.1 in a release. I would ship the level and say in the CHANGELOG that the season's weights follow.

## Build

State under a fixed form, per target: `A = w_level[j]` (as now), `u = w_trend[j]` (0 at `started`), `W = gain_w[j][0]`
(NaN while unset). Note that 2.2.0 writes `w_trend` only inside the trend's branch: `u` must be written for every fixed
form, trend or none.

One learned row of weight `w > 0`, a step `s` after the target's last (`s` includes `since`), `lam = decay(s, level_half_life)`:

```
a  = 1 - lam
u' = u + a * (1 - u)            # 1 - lam^T; at the first learned row u = 0 and u' = a
A' = lam * A + w
if w == 1 and bits(W_or_sat) == bits(1 / a):     # W unset counts as the saturation, as now
    g = fixed_gain(lam, 1);  W' = 1 / a          # 2.2.0's bits; A' and u' are still written
elif u' <= 0:                                    # lam rounds to 1: no cadence
    g = 0;  W' = W                               # stays unset
else:
    W' = A' / u';  g = w / W'                    # g <= u' <= 1
```

- Commit `A'`, `u'`, `W'` only where the row is learned (`learn` returns true), with the level. A row the multiplicative
  guard refuses changes none of them and lengthens `since`, as now.
- The branch is consistent with the form: if `W = A / u = 1 / a` then `A' / u' = 1 / a` exactly, so staying on it is the
  form's own value, and leaving it is continuous. It is entered only from an unset `W` or a `W` equal to the saturation
  to the bit.
- `g` is in `[0, 1]` without a clamp: `A' >= w` and `u' <= 1`. `W'` is finite and positive wherever `u' > 0`.
- The heuristic start replays its held buckets through `learn` with the first step before the first one, so `T`, `A` and `u`
  are counted from there with no further code.
- Loading a schema before 76: section 3. In the same branch as the trend's mark; `w_trend` under a fixed form is
  overwritten, never read (the trend's conversion there reads `gain_w[j][1]`).
- CHANGELOG, tier (c): what continues (level, trend, the forecast at the load, `W` at the load) and what restarts (the
  weight's recursion; states whose rows were not weight 1 one first step apart move). State the largest move measured on
  the library.
- Tests: scale (weights times 2 and times 1e6 against weight 1, to rounding); the handover (a warm fit's level and trend
  given as a known start find the fit's forecasts, on a clock in another unit); `u' = 0`; a zero-weight row folded into
  the next step, to the bit; chunks and a save and load mid-stream, to the bit; a 2.2.0 fixture off the branch; the two
  tests of 1.3 restated.

## Not checked

The library: nothing here was built or run on it. The heuristic start, damping and the multiplicative season (reasoned
only). The season's weights. Instruction counts (one subtraction, two multiplications and an addition a learned row; the
division replaces one). Horizons past the next row. More than one target with nulls in some.
