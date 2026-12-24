**From the coordinator.** This answers the question of 62ffa72d5: build it, for this release, as section "Verdict" and section 3 say.

- One commit of its own for the code and its tests, and one for its docs: it withdraws something 2.2.0's docs promise (every later
  prediction under `start="heuristic"` being statsmodels'), so the owner is asked about it and must be able to have the rest without it.
- `start="known"` stays as built, and stays the oracle for the recursions: hand it statsmodels' own heuristic states in the tests.
- The oracle grid `holtwinters_heuristic` then holds the fitted states and the first served prediction. Say in the ledger what it holds now.
- Not simulated, so check on the library: multiplicative seasons and trends, damping, several rows a bucket. If a form gets worse than
  your present build by more than 2% anywhere, write "Question:" with the case.
- The docstring, the guide and the CHANGELOG say in plain words what changes for a user of 2.2.0, and why.
- Saved 2.2.0 states: as section on saved states says; add it to the exception's draft as a part of its own.

---

# Should a heuristic start claim less than a known one?

Answer to the session's question at `62ffa72d5`. Numpy only; the scripts are
`sim/heur.py` to `sim/heur8.py` in this directory. The model is the build's
fixed form as `refs/vm/fix-holt` has it (`level_mean`, `slope_gain`,
`mean_gain`, `heuristic`, `fit_start`), and it reproduces the session's two
library figures for this build: seasonal 0.895 and 0.758 against the
library's 0.905 and 0.695; without a season 1.42 against 1.336 and 1.659
(`sim/heur6.py`).

## Verdict

Yes. A heuristic start should claim what it was read from, and no more. Build
it for the release, as three assignments at the end of `fit_start`'s replay:

1. the level's share is 1, so its weight is the held rows' own, `W = A`;
2. the trend's clock is the clock the line's values span, where that is less
   than the clock it holds;
3. each phase's weight is the weight its held visits gathered.

Each only where its half-life is finite. Nothing else moves: the fitted
states are statsmodels', the replay is statsmodels' recursion, and the first
served prediction is statsmodels' to the bit at one row of weight 1 a unit.
Every later prediction under `start="heuristic"` leaves statsmodels'. That
parity is the thing to give up, and question 1 has no other answer: no form
keeps all four of the properties asked for (section 2).

Most of the loss the session measured is not the level's `A/u`. It is the
trend's clock, and with a season the phases' weights. Curing the level alone
recovers about a quarter of it (section 1).

`A/u` stays as built for `start="known"`.

## 1. What the estimates are worth, and where the loss is

The line through ten values gives a level with variance 0.467 of a value's
noise (`1/10 + 5.5²/82.5`, the intercept one step before the first value) and
a slope with standard deviation 0.110 of the noise's a step (`√(12/990)`),
whatever the half-lives. A fit that has long run holds far less
(`matched` truth, trend half-life four times the level's, noise sd 1):

| level half-life, rows | settled level, sd | settled trend, sd | line's variance over settled: level | trend |
|---|---|---|---|---|
| 3 | 0.454 | 0.0535 | 2.3 | 4.2 |
| 5 | 0.362 | 0.0254 | 3.6 | 19 |
| 10 | 0.259 | 0.0091 | 7.0 | 146 |
| 20 | 0.184 | 0.0032 | 14 | 1,170 |
| 50 | 0.117 | 0.0008 | 34 | 19,000 |

The build gives the line's slope the clock of a settled trend, about
`half-life/ln 2`: at a trend half-life of 80 rows, 115 rows of clock for a
slope read over 9. A phase's seasonal value is the mean of four or five
detrended values, and is given `1/(1 − λ_s^P)` visits: 4.8 at a seasonal
half-life of 3 seasons, which is fair, 15 at 10 and 44 at 30.

Which piece costs what, rms of the forecast against the rows, rows 12 to 300,
no season, one row a step, in the noise's sd (`sim/heur.py`; the last column
is the exact filter from a diffuse start):

| level half-life | the build | level's share 1 only | level and trend | 2.2.0 at every weight 1,000 | exact |
|---|---|---|---|---|---|
| 5 | 1.090 | 1.088 | 1.078 | 1.079 | 1.075 |
| 10 | 1.162 | 1.136 | 1.059 | 1.062 | 1.044 |
| 20 | 1.772 | 1.604 | 1.086 | 1.097 | 1.029 |
| 50 | 5.027 | 3.990 | 1.253 | 1.300 | 1.024 |

So where 2.2.0 looked good (weights of 1,000, sixty rows a unit) it was
because its weight of one row and its count of one row were swamped in all
three pieces at once, and the build's regression there is the trend's clock
now being settled on every clock: at sixty rows a unit the level's first gain
is already 0.875 under both builds, and the error is still 1.336 against
0.616.

## 2. No form keeps all four

Asked for: free of the clock's unit and the weights' scale; no new state; the
warm mean's or better where rows are dense or heavy; statsmodels' recursion
to the bit at one row of weight 1 a unit.

The first and the last together fix the answer on every even stream of one
weight whose rows are a first step apart: a form free of scale gives a stream
of weight 1,000 the gains of the same stream at weight 1, and parity makes
those the constant gains `1 − λ`, which is the settled claim. That stream is
the session's "all 1,000" line, 1.659 against 2.2.0's 0.528. So parity and
freedom of scale together are the loss, and one of them goes. Freedom of
scale is the defect this work fixes (11.9 on hourly rows in seconds; 3.7 and
5.5 at weights of 0.001), so it is parity.

What 2.2.0 promises, and it does promise it:

- the docstring (`python/rheon/_spec_trend.py`): "Under `start="known"` or
  `"heuristic"`, gains follow weighted means seeded at steady-state
  saturation `1 / (1 - lam)` so unit-weight evenly spaced rows match
  statsmodels' `ExponentialSmoothing` operation for operation";
- the CHANGELOG: "Under either start every gain is the fixed one, and on a
  row clock at weight 1 the predictions are statsmodels'
  `ExponentialSmoothing`'s with the same parameters to the bit";
- `docs/models/forecasting-and-trees.md`: the start's states "matching
  statsmodels' heuristic", and "Under those modes, gains are fixed";
- the oracle grid `holtwinters_heuristic` (50 seeds by 6 forms, floor 16
  ulps), `test_the_heuristic_start_is_statsmodels`, and the tests of several
  rows a bucket against statsmodels on the bucket means.

Who relies on it. The tests, as an oracle that the recursions are right; that
oracle stays whole under `start="known"`, which can be handed statsmodels'
own heuristic states. Someone checking the library against statsmodels: the
same route serves them, and the first served prediction still agrees. Nobody
forecasts better for it. And `heuristic` is not a start chosen for parity:
the how-to says a seasonal or damped fit "require[s] one of these two
starts", so it is the only way to run one without supplying states. The
constant-gain recursion from a guessed start is exponential smoothing's known
weak point; statsmodels' own default is to estimate the initial states, which
one pass cannot do. Weighing the guess as a guess is what one pass can do.

What stays statsmodels' under the recommendation: the fitted states, the
replay of the held rows (their predictions are withheld), and the first
served prediction, to the bit.

## 3. The form, and the ones it was chosen over

Rms of forecast against the true mean, noise sd 1, seasons 1-2 / 3-6 / 7-15 /
16-40 after the start (`sim/heur4.py`, `heur5.py`, `heur7.py`; one row a
bucket, trend half-life four times the level's; without a season rows 11-20 /
21-50 / 51-150 / 151-410). `true` is the settled form from the true states,
the floor.

| m, level hl in rows, season hl in seasons | true | the build | recommended |
|---|---|---|---|
| 12, 6, 3 | 0.58 / 0.59 / 0.59 / 0.59 | 0.63 / 0.60 / 0.59 / 0.59 | 0.64 / 0.60 / 0.59 / 0.59 |
| 12, 12, 10 | 0.31 / 0.32 / 0.34 / 0.35 | 0.66 / 0.52 / 0.41 / 0.36 | 0.61 / 0.45 / 0.38 / 0.36 |
| 12, 36, 10 | 0.24 / 0.26 / 0.28 / 0.29 | 1.33 / 1.35 / 1.11 / 0.59 | 1.06 / 0.51 / 0.36 / 0.31 |
| 12, 36, 30 | 0.15 / 0.16 / 0.17 / 0.19 | 1.45 / 1.52 / 1.27 / 0.60 | 1.14 / 0.50 / 0.36 / 0.26 |
| 12, 120, 10 | 0.21 / 0.23 / 0.26 / 0.27 | 2.03 / 2.55 / 3.06 / 3.03 | 1.55 / 0.76 / 0.37 / 0.33 |
| 4, 12, 5 | 0.39 / 0.41 / 0.42 / 0.43 | 0.94 / 0.93 / 0.80 / 0.57 | 0.85 / 0.65 / 0.50 / 0.44 |
| 4, 40, 20 | 0.15 / 0.17 / 0.19 / 0.21 | 1.37 / 1.85 / 2.43 / 2.60 | 1.13 / 0.85 / 0.66 / 0.51 |
| 24, 96, 10 | | 1.55 / 1.67 / 1.55 / 0.97 | 1.14 / 0.46 / 0.48 / 0.36 |
| 12, 120, 30, no trend | 0.09 / 0.11 / 0.12 / 0.15 | 0.51 / 0.46 / 0.40 / 0.29 | 0.48 / 0.37 / 0.28 / 0.21 |
| none, 3 | | 0.64 / 0.49 / 0.45 / 0.45 | 0.61 / 0.47 / 0.45 / 0.45 |
| none, 10 | | 0.87 / 1.14 / 0.58 / 0.26 | 0.70 / 0.58 / 0.28 / 0.26 |
| none, 20 | | 1.02 / 1.98 / 2.03 / 0.57 | 0.78 / 0.86 / 0.45 / 0.19 |
| none, 50 | | 1.13 / 2.81 / 5.38 / 4.69 | 0.82 / 1.11 / 1.03 / 0.37 |
| none, 100 | | 1.14 / 3.06 / 7.47 / 11.19 | 0.82 / 1.17 / 1.36 / 0.91 |

Worse than the build in one cell, by 0.01 (first line, where the trend's
half-life is short and the replay did teach it). Nothing is lost where the
half-lives are short beside the held rows, and up to ten times is gained
where they are long.

On uneven clocks and weights, no season, rms over 0-1 / 1-3 / 3-8 half-lives
after the start, the build then the recommended (`sim/heur8.py`; each line
has its own truth, matched to its half-life on its clock, so read across,
not down):

| stream | build | recommended |
|---|---|---|
| sixty rows a unit | 0.48 / 0.84 / 0.86 | 0.39 / 0.44 / 0.37 |
| hourly rows on seconds | 1.39 / 2.30 / 1.82 | 0.84 / 0.77 / 0.32 |
| lognormal weights, sd 1 | 1.04 / 1.97 / 1.42 | 0.64 / 0.60 / 0.28 |
| Poisson gaps | 1.16 / 2.43 / 2.05 | 0.68 / 0.81 / 0.35 |
| a gap of 3 half-lives inside the held rows | 0.33 / 0.24 / 0.22 | 0.32 / 0.23 / 0.21 |
| first held row 100 times the rest | 1.49 / 2.94 / 2.13 | 1.33 / 2.03 / 0.85 |
| half-life 3 rows | 0.64 / 0.62 / 0.52 | 0.63 / 0.58 / 0.49 |

The session's set-ups, in the model: without a season 0.417 where the build
has 1.42 and 2.2.0's best was 0.528 to 0.616; seasonal 0.786 then 0.560 where
the build has 0.895 then 0.758 and 2.2.0 at weights of 1,000 had 0.704 then
0.592. So with a season it is 12% behind 2.2.0's lucky case over the first
three seasons and ahead after; without one it is ahead throughout.

Tried and not recommended:

- **The trend's clock as the clock between all the held rows** (59 steps
  under a season of 12, where the line spans 9). Same without a season; with
  one, 0.84 / 0.58 / 0.35 and 1.31 / 1.17 / 1.03 where the line's span gives
  0.51 / 0.36 / 0.31 and 0.76 / 0.37 / 0.33. The slope was read over the
  line's values, and the settled replay hardly moves it.
- **Half the line's span.** Better without a season (0.68 against 1.03 at a
  half-life of 50), worse with one at long half-lives (0.54 / 0.59 against
  0.37 / 0.33). No reason for a half.
- **The weight of a mixture** (`1/(q²/W₀ + (1−q)²/W₁)`, `q` the share the
  replay left the start): for the trend and season no better than the line's
  span and the gathered weight; for the level better early and much worse
  late at long half-lives (1.12 / 1.01 against 0.37 / 0.33).
- **Claims made before the replay** (level's share 1 from the first replayed
  row; trend's clock and phases' counts from the fit). Better over the first
  two seasons with a season (0.97 or 0.71 against 1.55 at a level half-life
  of 120 rows; 0.68 to 0.75 on the session's set-up), worse later (0.68 /
  0.52 or 0.79 / 0.75 against 0.37 / 0.33) and without a season, and the
  first served prediction is no longer statsmodels'. Not dominant, and it
  costs the one piece of parity that can be kept.

## 4. For release

Build the three assignments. If the release cannot carry the loss of the
later predictions' parity, the fallback is `A/u` for both, as built, with the
CHANGELOG saying what it costs: it is free of scale, and its cost is the
slow start statsmodels itself has. Today's weight for the heuristic is not a
choice: it reads the clock's unit and the weights' scale. The warm weight for
the level alone is not one either: it gives up parity and recovers a quarter
of the loss.

One thing here is the user's to hear, not to decide the form of: a sentence
2.2.0 printed (section 2) is withdrawn for `heuristic`, and the oracle grid
`holtwinters_heuristic` narrows to the start's states and the first served
prediction, which the ledger counts as a relaxation.

## 5. A saved 2.2.0 state with a heuristic start

Still holding its rows: it fits under the new build and makes the new claims.
Nothing to convert.

Fitted: the first forecast after the load is the state's own to the bit, as
no weight is in a forecast. After that, under the new definition the state
continues from what it holds, read as follows (schema below 76, heuristic,
target seen, `A > 0`, finite level half-life):

- `left = (W − A)·(1 − λ_l^first_step)` is the start's share still in the
  level's weight, `λ_l^T`, by the same identity `read_level_weights`
  documents (`W = λ^T/(1 − λ) + A`). It gives the clock since the start,
  which a heuristic state does not otherwise keep.
- Where `left` is within the loader's tolerance of 0 (`1e-9`), the state has
  long run: as built (`u = A/W`, the trend saturated, the season kept), and
  it continues within rounding.
- Otherwise: the level `u = 1`, `W = A`. The trend's clock
  `gathered_over(T, s, trend half-life)` with `λ_b^T = left^(h_l/h_b)`, in
  place of the saturated one (the by-rows marker would carry the share
  `1 − λ_b^T`, 1 being today's). With a season and rows lighter than one of
  weight 1 a bucket, the known start's `cut_season_weights`, its bucket
  `A/(1 − left)·(1 − λ_l^first_step)`; other season weights are kept, at most
  one settled weight too heavy and decaying at the season's half-life.

This is the model's `h-lt` reading, for a state saved straight after its
start at weight 1: 1.22 / 0.99 / 0.60 / 0.33 where the settled weights go on
at 1.33 / 1.35 / 1.11 / 0.59, and 1.77 / 1.63 / 1.35 / 0.91 against 2.03 /
2.55 / 3.06 / 3.03 (`sim/heur2.py settled,h-lt,held`). The level's line is
the part that matters for light weights (2.2.0's 3.7 and 5.5); the trend's is
second, and without it a young state keeps a settled trend, which is what
2.2.0 did at weight 1 and worse than 2.2.0 went on where rows are dense or
heavy.

Tier (c): the values continue; the weights restart as the rows' own.

## 6. Documentation, tests, the exception

Docs (docstring, `forecasting-and-trees.md`, the how-to), in their own words:
a known start is taken as the state of a fit that has long run, and keeps the
fixed gains from its first row; a heuristic start is an estimate from the
rows it held, and is weighed as that, so its gains begin larger and settle to
the fixed ones over a few half-lives. Its fitted states and its first
prediction are statsmodels'; for statsmodels' whole recursion, pass
statsmodels' initial states to `start="known"`. Drop "under either start
every gain is the fixed one".

Exception's draft, added to the 105th: "Under `start="heuristic"` the fitted
start is weighed by the rows it was read from (the level by their weight, the
trend by the clock its line spans, a seasonal value by its visits) in place
of the weight of a long history, so every prediction after the first served
one moves, at one row of weight 1 a clock unit too, where it had been
statsmodels'; a saved state's values continue and its level's and trend's
weights are read as its rows' own."

Tests:

- restate `test_the_heuristic_start_is_statsmodels` and the grid to the first
  served prediction (to the bit) and the fitted states;
- add: `start="known"` handed `_initialization_heuristic`'s states is
  statsmodels' heuristic fit throughout (the recursions' oracle);
- a Rust test of the fit after the start against the weighted-mean recursion
  written out from `(A, span, G_p)`;
- a simulation test, both sides: half-lives above the held span, the error
  over the first half-lives is below the settled recursion's by a margin;
  half-lives well below it, the two agree within a small bound;
- weights times a constant and the clock's unit change no prediction, as for
  the known start.

## Build

At the end of `fit_start`, after the replay loop, for target `j`:

```
// level: the held rows are all it has
if level half-life finite && w_level[j] > 0 {
    w_trend[j] = 1.0;                 // u
    gain_w[j][0] = w_level[j];        // W = A
}
// trend: the clock the line was read over
if cfg.trend && trend half-life finite && gain_w[j][1] > 0 {
    gain_w[j][1] = gain_w[j][1].min(span);
}
// season: what each phase's replayed visits gathered
if seasonal half-life finite {
    for p with gathered[p] > 0 { season_w[j][p] = gathered[p]; }
}
```

- `span`: the clock from the first to the last of the values the line is
  fitted through, `clocks[k−1] − clocks[0]` in `heuristic`, which can return
  it. It is above 0 whenever the slope is finite.
- `gathered[p]`: a local array, `g = λ_s^gap·g + w` at each replayed bucket
  the guard lets through, `gap` the clock since that phase's last replayed
  visit. No state.
- An infinite half-life keeps its piece as it is: frozen is the user's
  instruction, not a claim of evidence.
- A phase no held row visited stays unset, and starts at its first visit from
  the level's bucket as now. With `W = A` that is lighter than settled while
  the level is young. Its value is the neutral one and nothing was read for
  it, so a weight of 0 would be the honest claim; left out, as it adds a form
  the season's weights can take. One corner, not simulated.
- No layout moves and no new field; the values sit in forms schema 76
  already holds, so its fixtures regenerate and no number changes.

## Not checked

The multiplicative season, a damped trend, two targets, several rows a bucket
with a season, and phases that differ in rate were not simulated here; the
assignments are the same arithmetic there. The 2.2.0 state's reading was
simulated as a model (`h-lt`), not on the library, and the identity for
`left` rests on the branch's own account of 2.2.0's weight. The library
figures to expect are in section 3; the session's `review/level_library.py`
and `review/season_library.py` will say whether the build matches them.
