# Coordinator's decisions on the season's weights (not for merging)

1. Build your form: a phase's weight read from the level at its first learned row, no new array.
2. Put in the two guards of the answer (no weight in the level, or `b` of 0) and the exact 1.0 on the level's branch, each with a test on both sides.
3. Take the cut at the load, `min(W_p, b / (1 - lam_s^P))`, for a known start only, where the level's start was too heavy. Test that an ordinary state is unmoved to the bit.
4. The reviewer only reasoned about the multiplicative, damped and heuristic forms: test each on the library, several rows a bucket included.
5. A phase's own rate is a task for later (PLAN 1012), not for this change. The documentation says what the shared rate costs.
6. Then the exception's draft with the season's sentence and largest moves, the closing checks, and `Done:`. A fresh review follows.

# The season's weights under a known or heuristic start: answer to the question at 0e7db6a8f

**Build the proposal**: at a phase's first learned row its weight is the weight a bucket carries at the level's rate,
over the seasons a settled value remembers, `W_p = b / (1 - lam_s^P)`, `b = W_level * (1 - lam_l^(P/m))`, and
today's weighted mean goes on from it. No new array. It is not better than `A / u` a phase in every case, but it is
better in the ordinary ones by more than it loses in the two where it is worse, and it keeps a bucket's rows a weighted
mean, which `A / u` a phase does not. Three things go with it: the guards in "Build", a cut at the load (section 3, I
would take it), and the documentation of section 4.

Numpy only (`sim/season*.py` here; `season.py` is the model, a rewrite of `review/season_start.py` with phases that
differ). The set-up is the session's: a settled additive fit with level and trend runs 60 seasons, its states are given
as the known start, and each reading of the season's weight is compared with the fit that never stopped. Ratios are
rms error of the forecast's signal over that fit's, seasons 1 / 2-3 / 4-10 / 11-40 after the start. `m = 6`, level
half-life 2 seasons, seasonal half-life 3 seasons unless said (10 was run for every line and reads the same unless
shown). The level's weight is `A / u` in every column. My figures agree with the session's table within 0.07.

## 1. Is it the right definition, and against `A / u` a phase

It is the right definition where every phase gets the same share of the rows. `W_level` just after a row is the rows'
rate of weight times the span a settled level remembers; times `1 - lam_l^(P/m)` that is the weight of the last bucket
(exactly `w` at one row of weight `w` a bucket, and `w * (1 + x + ... + x^(r-1))`, `x = lam_l^(P/(mr))`, at `r` rows
a bucket: 3% under `r * w` at 12 rows a bucket and a level half-life of 2 seasons); over `1 - lam_s^P` it is what a
phase visited at that weight every season holds just after its bucket. So one row of weight 1 a bucket is today's
`1 / (1 - lam_s^P)`, every weight times a constant moves nothing, and `r` rows a bucket count as `r`.

Where phases differ it is a prior, the same for every phase, and wrong for a phase by its own ratio to the average;
the ratio is forgotten at the seasonal half-life as the phase's rows replace it. `A / u` a phase has no such bias and
pays for it by learning the unit and the rate again in every phase, from one bucket a season.

| case | 2.2.0 | `A / u` a phase | from the level |
|---|---|---|---|
| 1 row a bucket, one weight | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| 1, every weight 1,000 | 1.00 / 1.70 / 1.08 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| 1, every weight 0.001 | 1.00 / 1.09 / 1.39 / 1.62 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| 1, lognormal (sigma 1) | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.07 / 1.02 / 1.00 | 1.00 / 1.04 / 1.02 / 1.00 |
| **several rows a bucket**: 3, one weight | 1.10 / 1.12 / 1.03 / 1.00 | 1.09 / 1.07 / 1.01 / 1.00 | 1.03 / 1.03 / 1.01 / 1.00 |
| 3, lognormal | 1.08 / 1.11 / 1.04 / 1.00 | 1.30 / 1.21 / 1.04 / 1.00 | 1.12 / 1.09 / 1.02 / 1.00 |
| 12, one weight | 1.62 / 1.30 / 1.05 / 1.00 | 1.44 / 1.21 / 1.03 / 1.00 | 1.18 / 1.08 / 1.01 / 1.00 |
| 12, lognormal | 1.67 / 1.39 / 1.07 / 1.00 | 2.01 / 1.43 / 1.08 / 1.00 | 1.35 / 1.11 / 1.02 / 1.00 |
| 3 on average at random times, lognormal (4 streams) | 1.09 / 1.09 / 1.03 / 1.00 | 1.24 / 1.21 / 1.05 / 1.00 | 1.13 / 1.09 / 1.02 / 1.00 |
| 1 on average at random times, lognormal (4 streams) | 1.00 / 1.00 / 1.00 / 1.00 | 1.03 / 1.08 / 1.04 / 1.00 | 1.01 / 1.05 / 1.01 / 1.00 |
| **a rate that differs**: 2 of 6 phases have 10 rows a bucket; the other four phases | 1.00 / 1.00 / 0.99 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.05 / 1.06 / 1.01 |
| the same, the two busy phases | 0.94 / 0.85 / 0.91 / 0.99 | 0.94 / 0.91 / 0.97 / 1.00 | 0.93 / 0.85 / 0.92 / 0.99 |
| **weights that differ**: 2 of 6 phases at weight 10; those phases | 0.99 / 1.38 / 1.07 / 1.00 | 0.99 / 0.99 / 1.00 / 1.00 | 0.99 / 1.05 / 1.02 / 1.00 |
| 2 of 6 phases at weight 0.1; those phases | 1.00 / 1.11 / 1.23 / 1.03 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.09 / 1.15 / 1.01 |
| the same, seasonal half-life 10 | 1.00 / 1.04 / 1.11 / 1.17 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.03 / 1.09 / 1.11 |
| **phases often empty**: 2 of 6 empty in 7 seasons of 10; every bucket empty half the time | 1.00 / 1.00 / 0.99 / 1.00 | 1.00 / 1.00 / 0.99 / 1.00 | 1.00 / 1.01 / 0.99 / 1.00 |
| **a rate drifting**: rows a bucket rise from 1 to 4 over seasons 4-16 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| **a phase first seen 8 seasons in**; that phase, seasons 9-10 and on | 1.01 / 1.00 | 1.01 / 1.00 | 1.01 / 1.00 |
| **first row of weight 0.01**, 1 row a bucket | 1.29 / 1.09 / 1.00 / 1.00 | 1.29 / 1.76 / 1.07 / 1.00 | 1.29 / 1.69 / 1.04 / 1.00 |
| the same, the first row's phase | 1.00 / 1.15 / 1.01 / 1.00 | 1.00 / 3.58 / 1.33 / 1.00 | 1.00 / 3.36 / 1.14 / 1.00 |
| first row of weight 0.01, 3 rows a bucket | 1.63 / 1.20 / 1.04 / 1.00 | 2.71 / 1.80 / 1.12 / 1.00 | 2.48 / 1.25 / 1.03 / 1.00 |
| the same, the first row's phase | 1.69 / 1.25 / 1.05 / 1.00 | 5.91 / 3.69 / 1.52 / 1.00 | 5.17 / 1.75 / 1.11 / 1.00 |
| **first row of weight 100**, 1 row a bucket | 0.85 / 0.85 / 0.93 / 1.00 | 0.85 / 0.88 / 0.96 / 1.00 | 0.85 / 0.99 / 1.20 / 1.09 |
| the same, seasonal half-life 10 | 0.96 / 0.92 / 0.96 / 0.99 | 0.96 / 0.97 / 0.99 / 1.01 | 0.96 / 1.01 / 1.10 / 1.21 |
| first row of weight 100, 3 rows a bucket | 0.93 / 0.99 / 1.00 / 1.00 | 0.94 / 0.99 / 1.01 / 1.00 | 0.92 / 1.07 / 1.16 / 1.03 |
| fourth row of weight 100, half-life 10 | 0.96 / 0.86 / 0.93 / 0.99 | 0.96 / 0.89 / 0.95 / 1.00 | 0.96 / 0.89 / 0.98 / 1.07 |
| lognormal sigma 2, 1 row a bucket | 1.13 / 1.04 / 0.97 / 0.99 | 1.13 / 2.02 / 1.27 / 1.01 | 1.13 / 1.44 / 1.11 / 1.01 |
| lognormal sigma 2, 3 rows a bucket | 1.39 / 1.15 / 1.05 / 1.00 | 3.46 / 2.64 / 1.42 / 1.01 | 2.05 / 1.35 / 1.08 / 1.00 |

(A ratio under 1 is a reading that beats the never-stopped fit, whose own weights are not the best there; it is not a
merit of the reading.)

Reading it:

- **Several rows a bucket**, the ordinary case for a season: from the level wins in every line, by up to 0.26 in the
  first season and 0.66 at lognormal weights. `A / u` a phase weighs a bucket's rows in the order they come (the
  level's own effect, section 1.3 of `ANSWER-level.md`, and larger here, since the first gain is `1 - lam_s^P`, 0.21,
  not the level's 0.06). From the level a bucket's rows are a weighted mean: exchangeable, and a row of weight 2 is the
  row twice, from the phase's first row on.
- **Phases that differ in rate or in weight**: `A / u` a phase is exact and from the level is off in the odd phases by
  at most 0.15 at a factor of ten, 0.06 over all rows, forgotten at the seasonal half-life (so it stands at 1.11 over
  seasons 11-40 at a half-life of 10). 2.2.0 has the same fault, larger (1.38, 1.23). This is the first of the two
  cases `A / u` a phase wins.
- **One row far heavier than the rest in the first season**: the second. The phases first learned while the level's
  `A / u` is still inflated by it are read too heavy, and unlike the level, which reads `A / u` again at every row, the
  season reads once: 1.2 over seasons 4-10, and 1.21 over seasons 11-40 at a half-life of 10. `A / u` a phase: 0.96 to
  1.01.
- **A first row far lighter than the rest**: both lose the first row's phase, whose given value takes `1 - lam_s^P` of a
  row with ten times the noise (3.4 in that phase over seasons 2-3; at 3 rows a bucket 5.2 in the first season). It is the
  level's "the first row sets the unit", at the season's larger first gain. No scale-free form avoids it.
- **Heavy-tailed weights** (sigma 2): every scale-free reading costs in the first three seasons, from the level least
  (2.05 / 1.35 against 3.46 / 2.64), and all more than 2.2.0 where its unit happens to be right (1.39 / 1.15).
- Empty phases, a drifting rate, a phase first seen late: no reading differs from another by more than 0.01.
- A level half-life of a quarter season (`season4.py`): the same order, 12 rows lognormal 1.36 / 1.06 against 1.54 / 1.15.

I tried a fourth reading, the level's rate read again at every visit (`re` in `season.py`: the start's share of a
phase's weight is `lam_s^(T_p) * b / (1 - lam_s^P)` with `b` as it stands now, plus the phase's own rows). It cures
the heavy early row (1.02 / 1.00) and is 0.05 better at 12 rows a bucket, is worse at heavy tails and a light first row
(1.61 against 1.35; 3.72 against 3.36), needs the clock since each phase's start, which the state does not hold, and
changes what `season_w` means. Not worth it.

Left out for its cost, so a task by the project's rule: **a phase's own rate**. Measured loss without it: at most 0.15
of the error in a phase whose weight a bucket is ten times or a tenth of the average, for about three seasonal
half-lives, and 1.2 after a row 100 times the rest in the first season. Its known form needs `m` doubles a target and
measured worse than this one elsewhere; the task is to find a form that does not.

## 2. Edges

A prediction is served on every row a prediction is served on today: the weight enters only a gain. Nothing is NaN, and
the only infinity is the one 2.2.0 has (no seasonal half-life).

| edge | what happens |
|---|---|
| the level on its branch (weight 1, every step a bucket) | `b` is 1.0 exactly (see "Build"), the phase's weight is `1 / (1 - lam_s^P)` to the bit and the season's own branch is taken: 2.2.0's bits, statsmodels' recursion |
| `u = 0`, or no level half-life | the level holds no weight (`W_level` unset): `b` cannot be read. The phase's first row sets its own unit, `b = w`: the first gain is `1 - lam_s^P` at any weight, 2.2.0's value at `w = 1`, and scale-free |
| `lam_l^(P/m)` rounds to 1 while `u > 0` | `b = 0`: the same fallback, `b = w` |
| no seasonal half-life, or `lam_s^P` rounds to 1 | `W_p = +inf`, the gain is 0 and the value never moves: 2.2.0's behaviour, through `mean_gain`'s existing branch. `b` must be above 0 for this (it is, by the two lines above), or `0 * inf` is NaN |
| a gap before the stream's first learned row | the level reads one row over a longer `T`, so `b = w * (1 - lam_l^(P/m)) / (1 - lam_l^T) < w`: the first phase trusts its given value less (first gain 0.79 after five seasons of nulls at a seasonal half-life of 3, where 2.2.0 gives 0.21 to a value six seasons old). The right direction |
| a gap before a phase's first row | the first visit's gap stays one season, as now. Reading the true gap instead moved nothing (1.00 to 1.01, `lvlg` in `season.py`) |
| the heuristic start | the held rows are replayed through `learn`, one joined row a bucket at the bucket's summed weight, so the level's `A / u` and each phase's read come from the replay with no further code, in the same units as the rows after it |
| a row of weight 0, a null | not learned, so nothing is read; the phase's first *learned* row reads. It moves no weight |
| the multiplicative form | the same weights. A row the guard refuses commits nothing, the level's `A`, `u`, `W` and the phase's weight included, and the phase reads again at its next row |
| two targets, nulls in one | each target reads its own level's weight; a target first learned late is the "gap before the first row" line |
| a phase's first stamp with rows of different weights | the read is after the first of them, so their order changes `b` by the share that row is of the weight so far: the whole of it at the stream's first stamp (the first row sets the unit), `1/n` of it later |

## 3. A saved 2.2.0 state

Keeping the weights is legal and it is not a cure. A learned phase's weight in a 2.2.0 state is
`lam_s^(T_p) / (1 - lam_s^P) + A_p`: the unit start's share and its own rows. The proposal changes nothing in a
weight once read, so a loaded state goes on exactly as 2.2.0 would in every learned phase, to the bit. Where the
start's share was too light (weights far above 1, several rows a bucket) that is right: the start was given up long ago
and the weight is the phase's own. Where it was too heavy (weights well under 1) the season stays frozen as in 2.2.0,
and unlike the level it never reads its rate again. Measured (`season5.py`; next 3 seasons / 7 more / the rest):

| 2.2.0 state, loaded 3 seasons in | kept | cut at the load | the new form from the start |
|---|---|---|---|
| every weight 0.001 | 1.25 / 1.54 / 1.61 | 1.13 / 1.02 / 1.00 | 1.00 / 1.00 / 1.00 |
| the same, seasonal half-life 10 | 1.06 / 1.13 / 1.34 | 1.04 / 1.02 / 1.00 | 1.00 / 1.00 / 1.00 |
| the same, loaded 12 seasons in | 1.71 / 1.90 / 1.46 | 1.49 / 1.08 / 1.00 | 1.00 / 1.00 / 1.00 |
| weights 0.001, 2 of 6 phases 0.01 | 1.28 / 1.57 / 1.54 | 1.22 / 1.12 / 1.01 | 1.06 / 1.03 / 1.00 |
| every weight 1,000, half-life 10 | 1.58 / 1.22 / 1.03 | 1.58 / 1.22 / 1.03 | 1.00 / 1.00 / 1.00 |
| one weight; lognormal; 3 rows a bucket; random times; 2 of 6 phases at weight 0.1 | 0.99 to 1.08 | the same to 0.01 | 1.00 to 1.06 |

Beside the level's cut I would not leave it: the release would cure the level of such a state and leave its season with
the fault the release is about. **The cut**: at the load of a schema before 76, per target, after the level's own
rule, where the level's start was too heavy,

```
W_l = min(W_saved, A / (1 - lam_l^T))        # the level's weight as its load rule leaves it
b   = W_l * (1 - lam_l^(P/m))
if the level is not on its branch and b < 1:
    for each learned phase p:  season_w[p] = min(season_w[p], b / (1 - lam_s^P))
```

It is the proposal's own definition applied to a weight that claims more than it: no subtraction of the start's
share (that needs `T_p` exactly, and at a factor of 1,000 an error of one bucket in it leaves the weight 38 times too
heavy; `cut+` in `season.py` shows a season's error leaves it frozen). A phase heavier than the average loses its
excess at the cut and is then where the new form would have started it. It needs the level's `min`, the
`u = max(A / W, 1 - lam^T)` of `ANSWER-level.md`: with `u = A / W` alone `W_l` is the saved weight and `b` is cut only
as far as the level's start has decayed. So: known start only, as there; the heuristic start keeps its weights. A state
on the branch is untouched, to the bit. The forecast at the load does not move either way.

If the cut is not built, the CHANGELOG must say that a saved model whose weights were far under 1 keeps its slow season
until it is fitted again.

## 4. Documentation, and the exception

The guide and the docstring, beside what they now say of the level:

- A seasonal value under a known or heuristic start is settled too. Its weight begins, at the phase's first learned row,
  at the weight one bucket carries at the rate the level has seen, over the seasons a settled value remembers,
  `1 / (1 - 0.5^(P / seasonal_half_life))`; from then on it is a weighted mean of the phase's rows. Every phase is taken
  to get the same share of the rows.
- One row of weight 1 a bucket is the constant gain, statsmodels' recursion to the bit. Every weight times a constant
  changes no forecast. Several rows a bucket each count, from the first season.
- A phase with many more or fewer rows than the others, or other weights, starts off by that ratio and comes right at the
  seasonal half-life (at most 1.15 times the error in such a phase at a factor of ten).
- The first row sets the unit for its phase: a first row far lighter than the rest gives that phase's value up (3 to 5
  times the error in that one phase for two or three seasons at a factor of 100). A row far heavier than the rest in the
  first season leaves the phases first seen after it slow for a few seasonal half-lives (1.2 times the error).
- Without a level half-life the level keeps no weight, and each phase's first row sets its own unit.
- A model saved by an earlier release: its learned phases keep their weights (or the cut, in one sentence, if built).

For `EXCEPTION-DRAFT.md`, added to the level's sentence so that it stays one exception: "and a seasonal value's weight
under those starts, which such a state holds, for a phase it has learned, as a count begun at one row of weight 1 a
visit, and for a phase it has not, as unset: an unset one begins at the weight a bucket carries at the level's rate, and
a learned one above that is cut to it where the level's own start is cut [drop this clause if the cut is not built];
the forecast at the load is the saved state's, and later ones move where the state's rows were not one of weight 1 a
bucket."

Released predictions of a fresh fit move as well (a known or heuristic seasonal start whose rows are not one of weight
1 a bucket): a CHANGELOG entry under the changed definition, with the largest move measured on the library.

## Build

In `learn`, the level's mean is computed first (`level_mean`), then the season's gain. Pass the unit to `mean_gain`:

```
a_b  = 1 - decay(first_step, level_half_life)          # first_step is P/m under a season
unit = 1.0                      if bits(mean.weight) == bits(1 / a_b)     # the level's branch at a bucket's step
       mean.weight * a_b        if that is finite and above 0
       w                        otherwise (the level's weight unset, or a_b = 0)
mean_gain(lam_s, w, held, unit):   held = unit * sat  where held is NaN     # sat = 1 / (1 - lam_s), inf allowed
```

- `mean.weight` is the level's weight after this row (`A' / u'`), not before: before the stream's first row there is none.
- `1.0 * sat` is `sat` to the bit, so the season's branch (`w == 1` and `held` the saturation) is taken exactly where
  2.2.0 took it. `(1 / a) * a` is not always 1.0 in doubles, hence the test on bits and not the product.
- Nothing new is committed: `w_phase` is written where it is now, after the multiplicative guard.
- Tests: scale (weights times 2 and 1e6, to rounding); a settled fit handed over at 3 rows a bucket finds its gains;
  one row of weight 1 a bucket to the bit against 2.2.0; rows of a bucket in another order and a row of weight 2 against
  the row twice, to 1e-11 from a phase's second stamp on (the season is a mean; the level's part of the forecast keeps
  the bound it has); no level half-life; no seasonal half-life (`inf`, gain 0, no NaN); the guard refusing a phase's
  first row; two targets with nulls in one; a 2.2.0 fixture with a phase unseen at the save.

## Not checked

The library (nothing was built). The multiplicative form, damping and the heuristic start's replay (reasoned from the
code at `refs/vm/fix-holt`). More than 6 phases. The cut on a state with nulls in one target. Instruction counts (one
`decay`, a multiplication and a comparison at a phase's first row only).
