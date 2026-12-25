# Review of PLAN 1129: `quantile` and a feature that held one value and then moves

Reviewed: `DESIGN-1129.md` (refs/vm/survivors-y), the rule as built (`98f213e29`,
`6d50c55f5`), and the builder's question in `6d50c55f5`: the rule as designed, or
the wider form. Checked on the released 2.2.0 wheel and on a Python port of the
model (`port1129.py`, here). No Rust was built or run.

## Verdict

**Build with changes, for 2.3.0.** Of the two: **the wider form, built on top of
the rule as designed, not in place of it.** The rule as designed is right as far
as it goes and is the part of the wider form that cannot be left out; alone it
leaves a hole beside the case it cures. The wider form is the better rule under
a half-life, but it is a trade and not a free gain, it moves most `quantile`
streams, and it makes the figures granted for 1017 stale: so it needs the
owner's yes (question below) and four reruns (must 5). If the owner says no, or
a rerun fails, the rule as designed ships alone in 2.3.0, with the hole written
down. Nothing here is a reason to hold 2.3.0 for either: the fault is severe on
ordinary data and is in 2.2.0.

Names below. **N**: the rule as designed (a feature whose variance in the band is
exactly 0). **W**: the wider form (a row outside the band whose own step would
pass its residual). **cur**: 1017's rule, without 1129. **old**: 2.2.0.

## The main point: N or W

### From first principles

A row outside the band is score with no curvature: `s psi(r) z` into the
cross-moment, nothing into the Gram. The step it makes is a Newton step whose
Hessian is the band's alone. That is sound where the band's Hessian stands for
the curvature along the row, and it is known to be wrong exactly where the step
would carry the row's own fit past the row's own target: the row's loss has its
kink there, so the band has less curvature along this row than this one row
brings. Today the model answers by cutting the step to the residual (G2, and
1017's reading of it). The cut fixes the length and leaves the cause: the row
still brings no curvature, so the next row along the same direction binds again
and is believed whole in its turn. The fit along such a direction is the last
row's target, its noise never averages, and what holds it between rows is the
ridge. That is the builder's flag at a half-life of 20: every flagged row
refreshes the all-row spread the ridge is relative to, none adds to the band,
and after two or three the ridge outweighs the band's variance and the slope is
gone. The design's section 3 claim that "has spread" and "has none" meet is
wrong for that reason: they meet only while the spread outweighs the ridge.

W answers with the standard remedy where a Newton step overshoots a
piecewise-linear loss: the row's own secant curvature, `v = w s |psi(r)| / |r|`
at target `y`. Its properties, all exact:

- The score at the scoring fit is the nudge's (`v r = w s psi`), so influence in
  the target stays bounded: a wilder residual gets a smaller weight.
- `|r| >= h`, so `v <= 2 |psi|` times a band row's weight: no secant row
  outweighs two band rows, whatever its target or leverage.
- With `t = |raw| (1 + u'A^-1u) / |r|`, the row's fit moves by `r t/(1+t)`:
  never to the target, never past it, and less than the cut moved it (`r`). So
  from one state W's step at the row is never the longer, as 1017's was not.
- A row far off in its target has a small `t` and does not fire. It fires on
  leverage, not on the residual.
- It needs no number. A still feature is its limit (`u'A^-1u` infinite) only if
  the dropped column is counted so; `nudge_movement` does not count it today
  (must 1).

What W costs, also from first principles:

- A secant row is a least-squares row at a frozen weight, and its target is the
  row's own `y`: it carries no level (1017's own caveat) and its pull later is
  `v r'`, not `psi`. A fit with many of them leans to the middle of those rows.
  Under a half-life they are forgotten; with none they never are.
- The response is not continuous in the row: at `t = 1` the cut moves the row's
  fit by `r` and W by `r/2`. The band's edge is such a line already, so this is
  no new kind of thing, but it is a second comparison that decides a discrete
  outcome (must 6).
- After a wild first target, W halves the error on each later row along that
  direction where the cut closed it in one.

### By simulation (the port; cells and files at the end)

Error is the served prediction's distance from the true quantile, noise 0.5.

| stream | cur | N | W |
|---|---|---|---|
| indicator on for good, effect 5, 0.5 and 0.9, half-life 500 and none: worst | 196 to 520 (median, no half-life: 5 off for good) | 0.24 to 0.37 | 0.22 to 0.29 |
| flag on 1 row in 200, median, at the flag: half-life 20 | 4.99 | 4.35 | 0.39 |
| the same, half-life 100 | 5.00 | 1.44 | 0.30 |
| the same, half-life 500 | 5.00 | 0.27 | 0.21 |
| the same at 0.9, half-life 500 | 5.00 | 0.32 | 0.22 |
| one-hot, 20 levels, half-life 100, median: worst / mean on the rows of levels under 1 row in 100 | 7.8 / 0.43 | 1.8 / 0.34 | 1.35 / 0.28 |
| a feature that starts to vary, half-life 100: worst | 3.9e4 | 8.8 | 8.8 |

The builder's figures for the flag (4.39, 1.23, 0.26 against 0.40, 0.29, 0.19)
are reproduced. The builder's "two features that part: 187 to 2.3" is not: in
the port cur, N and W all give 2.5 to 2.6 on my stream of that kind, so the 187
comes from something the port lacks or from a different stream, and should be
traced before it is quoted.

**Where nothing is wrong today** (no still feature; W against cur, paired by
stream, 5 or 6 streams of 3,000 rows a cell; N is cur to the bit on all of
these):

| features | k | tau | half-life | mean error W/cur | fired, of rows outside the band | most in 100 rows |
|---|---|---|---|---|---|---|
| normal | 3 | 0.9 | 20 / 50 / 100 | 0.974 / 0.993 / 1.000 | 0.75% / 0.08% / 0 | 3 |
| normal | 3 | 0.99 | 20 / 50 / 100 | 1.000 / 1.002 / 0.989 | 0 / 0.01% / 0.06% | 1 |
| normal | 10 | 0.5 | 20 / 50 / 100 | 0.945 / 1.000 / 1.000 | 6.8% / 0 / 0 | 7 |
| normal | 10 | 0.9 | 20 / 50 / 100 | 0.972 / 0.976 / 1.001 | 1.7% / 0.44% / 0.01% | 4 |
| heavy-tailed | 3 | 0.9 | 20 / 50 / 100 | 0.923 / 0.945 / 0.926 | 2.2% / 0.8% / 0.4% | 7 |
| heavy-tailed | 3 | 0.99 | 20 / 50 / 100 | 1.000 / 0.968 / 0.955 | 0 / 0.17% / 0.12% | 3 |
| heavy-tailed | 10 | 0.5 | 20 / 50 / 100 | 0.824 / 0.896 / 0.906 | 16.8% / 4.5% / 1.9% | 13 |
| heavy-tailed | 10 | 0.9 | 20 / 50 / 100 | 0.912 / 0.916 / 0.941 | 6.6% / 2.3% / 1.2% | 8 |
| heavy-tailed, 1 target in 100 is 50 off | 10 | 0.9 | 20 / 50 / 100 | 0.898 / 0.908 / 0.928 | 6.8% / 2.2% / 1.2% | 8 |
| correlated | 3 | 0.9, 0.99 | 20 to 100 | 0.993 to 1.000 | 0 to 0.12% | 2 |

No cell is worse in the mean. Over the 51 cells run so, three single streams
are past 1.02 (the most 1.053, heavy-tailed, 0.99, half-life 100). The share of
targets under the served prediction moves by 0.002 at most (0.5003 to 0.4985,
ten normal features, the median, half-life 20; 0.8901 to 0.8906 at 0.9). Worst single errors go both ways (12 to 10, 14 to
10, 10.8 to 12.3, 7.0 to 8.6). At 0.99 and a half-life of 20 nothing fires: the
model is on least-squares rows there.

So W does go on firing where the band is thin for its coefficients: 163 rows of
2,250 at ten heavy-tailed features and a half-life of 20, not the builder's "0
to 6 rows a stream". That is also where it gains most (0.82). The claim holds in
the builder's cells and not in general; the measurement must give the rate by
cell. The solves it adds are few where they cost: where it fires often the
default cadence solves on every row already (a half-life of 20 is due each row),
and at a half-life of 500 it fires on about 0.1% of rows outside the band.

**With no half-life** (a solve on every row, as such a spec has; final slopes
against statsmodels' QuantReg on the whole stream, 4,000 rows):

- Normal features, k 3 and 10, all four quantiles: W never fires. To the bit.
- Heavy-tailed, k 10, 16 streams: 4 to 5 rows a stream fire. Distance from
  QuantReg 0.0104 to 0.0116 at 0.1 (further on 12 of 16) and 0.0085 to 0.0090
  at 0.9 (9 of 16); from the truth 0.0143 to 0.0153 and 0.0138 to 0.0141
  (QuantReg itself: 0.0140, 0.0151). At the median W is nearer (0.0046 to
  0.0041, k 10; 0.0025 to 0.0020, k 3).

That is the frozen weight showing: a loss of 2 to 7% against the truth at the
tails, where rows are never forgotten. It is small and it is real, and it is
why W is the owner's choice and not a first-principles adoption: under a
half-life the simulation's truth says W, with none it says cur by a little.

**A wild target on the row that enters** (the first row on is 50 off):

- N and W both believe it: the next row is 49.7 off where cur is 5 off. That is
  design section 8's "first row believed", and it is the price of learning the
  feature at once. At 500 off it is 500.
- Indicator on for good, median, half-life 500: N stays 49.7 off until the
  cadence's next solve (rows 2 to 5: 49.7; rows 6 to 20: 10.5); W is solved on
  the next row (rows 2 to 5: 10.8, rows 6 to 20: 0.64). W halves: from 500 off
  it takes about ten rows.
- At 0.9 with the wild target above, both are slow (rows 6 to 20: 10 off):
  rows under a 0.9 fit have a ninth of the say. That is the quantile's own.
- Flag on 1 row in 200, first flagged target 50 off, half-life 500, median: N
  is right from the second flagged row (rows 2 to 5: 0.44); W halves (6.97),
  then is nearer (0.26 against 0.33 over rows 6 to 20, 0.15 against 0.19
  after).

**Repeated firing and loss of what was learned.** N fires once a feature in
every stream tried (once a level of a one-hot; never on a flicker from row 1, a
wild value in a varying feature, or a constant one). Neither rule clears
anything a feature with spread has learned: the clearing touches only
cross-moments of features with variance exactly 0, where nothing learned can
sit. W's rows add; they take nothing away.

**A saved 2.2.0 model whose cross-moment is already full** (state made under
old, gone on with from `g` rows after the indicator turned on; median, half-life
500; worst error after):

| saved | old goes on | N | W | N without the clearing |
|---|---|---|---|---|
| 1 row after | 251 | 0.91 | 0.91 | 6.6 |
| 20 rows after | 251 | 1.3 | 1.3 | 122 |
| 200 rows after | 251 | 1.8 | 1.7 | 731 |
| 800 rows after, a band row already in | 116 | 36 | 36 | 36 |

With no half-life: 1.0 to 2.1 with the clearing, 6.6 to 2,900 without. So: the
clearing is needed, and W does not replace it. And a state the fault has
already thrown (the feature has its sliver of variance) is healed by neither:
at 0.9 and a half-life of 500, saved 500 rows after, all four go on identically,
176 off at worst and 50 off 1,000 rows later. Such a row is far off in its
target, so W does not fire on it. This is 2.2.0's behaviour, not a new fault,
and the release text must say it (must 4).

**1017's rule and its granted text.** Under N both hold as written: N acts only
on a row that moves a still feature, which 1017's text does not speak of, and
1129's own text covers. Under W:

- The rule stands, with less to do. A row whose own single step passes its
  residual is the first case of 1017's condition (`copies * |raw| * movement >
  |r|` holds whenever `|raw| * movement > |r|`), and W takes it. 1017's reading
  is left the rows whose own step does not pass and whose step summed over the
  weight since the last solve would.
- "From one state the new step is never the longer" stays true of W too.
- "A state with no half-life or under `lam` ... goes on to the bit" stays true
  of 1017's change and is false of 2.3.0 with W in it: W fires under a solve on
  every row as well. 1129's text must then name every `quantile` state.
- The measured figures (2,160 states: 72 of 1,080, 217 of 540, 450 of 540, the
  55 of 134 that end further off) are 1017 alone. With W on, the same rows are
  taken differently, so they no longer say what a saved state does on 2.3.0.
  They must be rerun with W and the text granted again. 2.3.0 is not out, so
  this is cheap now and would be a second tier (c) change to the same states
  one release later.

### Why W in 2.3.0 and not after

One move of `quantile`'s outputs and saved states instead of two; 1017's text
re-measured before it ever ships; and the hole N leaves is beside the case that
sends a user to this fix (rare dummies under a short memory). Against: W is
measured on a prototype and a port, not yet on the Rust with the refit, the
sketch and the fixtures under it. Must 5 is that measurement. N is built and its
tests pass, so W holds nothing up.

## The seven questions, briefly

1. **Cause**: as stated, confirmed in the code and on 2.2.0 (REPRO-1129: 10 of
   10 streams past 50 at the median, half-life 500, effect 5; `huber` 0.19).
   Under the relative ridge and under `standardize` a column whose band variance
   is not usable is left out of `keep`; `nudge_movement` loops over `keep`, so
   its guard for a moved column with no spread is never reached, the step is
   taken whole and fills `cross[i]` with no variance beside it. Under an
   absolute ridge the guard is reached and the step is 0: never learned, never
   thrown. **Cure**: right. Tried in the port: no cross-moment for a dropped
   column (no runaway, but 5 off for 50 to 200 rows and never learned with no
   half-life); the refit's majorizer row (0.8 to 4.5 off over the first 50 rows
   where the secant is 0.15 to 0.39); a full-weight row (as good on clean
   streams, unbounded pull on a wild target: 5.6 against 15 at 0.1 went its way
   once, 2.2 against 1.4 at the median the other); no solve on the row (1.0 to
   2.5 over the first 50 rows, 3.3 at 0.99). **Fixed point**: one secant row a
   feature is one least-squares row among the band's; its share decays, or goes
   to 0 with no half-life, and the estimating equation is otherwise unchanged.
   The level reaches its quantile overall. Rows of a feature that is rarely on
   are served toward their own median at the tails (flag on 1 row in 200,
   half-life 500: 0.29 of flagged targets under the 0.1 prediction, 0.88 under
   the 0.99), the same nature as 1017's steps held to a target.
2. **"No spread"** as exactly 0 is unit-free and count-free, and `resolved`
   keeps a feature that never moved at exactly 0 through any jitter. Sound
   through the origin (mean square), per target, with weights, with several
   features moving on one row (each gets `a b d^2`). A combination of features
   that have each moved is not seen by it and need not be: the ridge holds the
   new direction (two flags that part: cur and N alike, worst 2.5). Under decay
   a variance that was ever above 0 does not come back to exactly 0 in practice
   (it stops at denormals), so "off for so long that it is new again" is not
   what happens: such a feature goes the tiny-variance way, where N does not
   reach (the hole above; on real 2.2.0 at a half-life of 20, a flag off for
   1,200 half-lives is 4.2 off for 20 rows and then learned). No window exists
   in `quantile`. Hazards: must 2.
3. **Fire again and again**: no, above.
4. **Bits**: under N a stream with no still feature moves no bit, by
   construction (the rule cannot fire before a fit, and after it every feature
   that has varied has variance in the Gram). But "no such feature" is narrower
   than it sounds: any dummy or one-hot level first seen after the first fit on
   a row outside the band moves. Say so in the CHANGELOG's `Moves:`. Under W:
   normal features at half-lives from about 100 and with none do not move in the
   port; heavy-tailed ones and thin bands do.
5. **Interactions**: 1017's gate over-counts copies after the row's own solve
   and then reads what is left exactly, so it is safe. The kept band system is
   rebuilt by the solve. The level must follow the row's own solve, and the
   solve must be skipped where the row is due one: the code does both, the
   design says neither. The trigger row has share 0 in the level by itself (no
   Gram variance). The refit's final rebuild sums nudges unbounded into every
   column's cross-moment and does not ask `band_misses_active_feature`, so it
   can leave a filled cross-moment with no variance: the clearing is needed in
   new builds too, not only for old states. Start gate: no fit, so least-squares
   rows, untouched. Chunk invariance: the rule reads the state and the row
   only. Zero weight: excluded by `teaches`. Late rows carry their decay in the
   weight. No shard merge, no feature sets, no window for `quantile`.
6. **Saved models**: taking the fix is right, and the clearing with it. The
   real alternative is a mark in the state that keeps old files on the old
   rule: a schema change that keeps the fault in every file saved before the
   upgrade. Tier (c) with a real alternative, so the owner's. Question below.
7. **2.3.0 or wait**: 2.3.0. About 40 lines, no state, the fault severe and on
   ordinary data, and 2.3.0 already moves `quantile` (889, 1017).

## Musts

1. **The rule, as it is to be built** (replaces design section 2):

   > On a row of weight above 0, for each target that has a fit:
   > (1) If the row moves a feature the band has no spread in (its variance in
   > the band, through the origin its mean square, is exactly 0, and the square
   > of the row's resolved deviation is above 0), set to 0 the cross-moment of
   > every feature the band has no spread in.
   > (2) If the row is outside the band, and (1) held or its own step would
   > pass its residual, `|raw| (1 + u'A^-1u) > |r|` with `raw = w s psi(r) / W`
   > and `W` the Gram's weight, it enters the Gram as a least-squares row of
   > weight `v = w s |psi(r)| / |r|` and target `y`, and brings the band's
   > count of weight nothing. A movement that is not a number is not past; an
   > infinite one is.
   > (3) The target is solved on that row, unless the row is due a solve, and
   > the level follows the solve. The cadence's counts are left as they are.
   > Every other row outside the band is a nudge as today, 1017's reading
   > included.

   Without the second half of (2)'s condition this is N. W is not "one condition
   in place of two rules": (1) and its test stay, for rows inside the band too,
   and for every 2.2.0 state (6.6 to 2,900 off without it).

2. **A fired row must leave the feature with spread, or the rule must be shown
   harmless where it cannot.** Features have no floor below (1e-170 is legal),
   and `v` falls with the residual, so `a b d^2` can underflow to 0 where
   `d * d > 0`. Then the rule fires on every such row: a solve a row, and the
   cross-moment cleared each time. Test it and state the outcome.

3. **Text.** In the module docs and `moves_a_still_feature`'s docs, replace
   "whose parabola lies above the check loss with its least at the row's target,
   so that no such row is thrown past it" with:

   > whose least is at the row's own target, so that the row's fit moves toward
   > its target and never past it. It is the loss's secant at that fit and not
   > a bound on the loss: off the median the parabola of a row on the lighter
   > side lies under the loss beyond the target.

   In the design, strike "the refit already takes this row in the same case":
   the refit's majorizer row has the band's weight `w/(2 width)` and target
   `fit + 2 h psi`, a different and slower row. Strike section 3's claim that
   the two sides meet. If N ships alone, section 8 gains: "a feature seen
   rarely under a half-life short of its gap: 4.3 off at a half-life of 20, 1.2
   to 1.4 at 100 (5.0 before); the ridge is relative to all rows' spread, which
   each such row refreshes while none adds to the band".

4. **The saved-state text** (rule 5, tier (c)) must say: which states (N: one
   in which a feature has had one value in the band; W: every `quantile`
   state); that the cross-moment of such a feature restarts at the first row
   that moves it and everything else continues; that predictions are 2.2.0's to
   the bit until that row; that a state the fault has already thrown is not
   healed and stays as 2.2.0 leaves it until it is refit; the alternative and
   what it keeps; and the measurement, with and without the clearing.

5. **For W to ship in 2.3.0**, on the Rust, each with figures: (a) 1017's 2,160
   states rerun with W on, both texts regranted; (b) the oracle ledger, with any
   grid that loosens named (expect heavy-tailed features with no half-life at
   the tails, by about a tenth of the distance from QuantReg); (c) the frozen
   fixtures: one whose continuation moves is a relaxation of their checks, the
   owner's and numbered; (d) cost, with the firing rate by cell, ten features
   and a half-life of 20 among them; (e) the share of targets under the served
   prediction at 0.1, 0.9 and 0.99, with and without. Any that fails: N alone.

6. **W's test decides a discrete outcome at the rounding** (`r` against `r/2` at
   the row). Its inputs include the band's width, which is `powf` of `ln`
   (`quantile_width`). The module docs must name the case under CLAUDE.md's
   rule for the math library, as the band's edge already has to, and a test must
   stand on both sides of the line and on it (equal: a nudge).

7. **The CHANGELOG's `Moves:`** names who moves, as in question 4, and says that
   a wild first target of a new feature is believed until later rows correct it.

## Shoulds

- `moves_a_still_feature` reads a feature's variance only where its slope is
  exactly 0. Under an absolute ridge a still column is kept, and a cross-moment
  filled by a refit's rebuild would give it the slope `c / ridge`: the rule then
  never fires and never clears. Show by test that this cannot arise, or read
  the variance first.
- Make a dropped column that a row moves count as infinite movement in
  `nudge_movement`, so that N is W's limit in the code and not a second test
  beside it.
- Stop the refit's final rebuild from filling a cross-moment that has no
  variance beside it, or file it: it is the same fault's other door.
- Trace the builder's "two features that part: 187" before quoting it.
- A middle form I tried, in case the owner wants the rare flag cured and no
  ordinary stream moved: fire where the band's variance of the feature is not
  above the ridge on it, and the row brings more than the ridge. Flag at a
  half-life of 20: 0.44; at 100: 0.40; never fired on any stream without such a
  feature (to the bit). It reads a regulariser as a test and needs a guard of
  its own, so it is less well founded than W. Not recommended over W.
- A task for the state already thrown: 2.2.0 files in that state stay 50 to 176
  off for a thousand rows at a half-life of 500. A check at load that a slope
  stands on a variance the ridge outweighs would find them.

## Tests to demand (both sides of each condition)

For N (several exist in `still_feature_tests.rs`; the list is what must be held):

- The row at the feature's value, one rounding off, and one whose squared
  deviation underflows: a nudge. One past: fires. (exists)
- A fired row leaves spread above 0; the underflow case of must 2.
- Inside the band at the first move: cleared, the band's weight, no extra
  solve. Outside: secant weight against its definition by faer's LU, with an
  intercept and through the origin, default ridge, `standardize`, absolute.
  (exists)
- A row that is due a solve: one solve, counted. Not due: the target alone is
  solved, and the cadence's counts and the next due row are as without it.
- The level follows the row's own solve: a test that fails without
  `level_follows`.
- Two still features of which the row moves one (the other's cross-moment is
  cleared too: say why that is right); two that move on one row; two identical
  new dummies.
- A 2.2.0 state with a full cross-moment and variance 0: cleared, the fit that
  of a state whose cross-moment was 0. One with variance above 0 already: goes
  on to the bit under N.
- A refit that leaves a filled cross-moment with no variance: cleared by the
  first row that moves the feature.
- Weight 0 on the moving row: nothing moves, the filled cross-moment included.
  (exists) A late row. Two targets, one inside its band and one outside on the
  same row. (exists)
- Chunk invariance with the firing row first, last and alone in its chunk.
- Save and load about the row. (exists) Units by powers of two. (exists)
- The flag on 1 row in 200 at half-lives 20 and 500: the figure each rule
  leaves, as a test, on whichever side ships.

For W, further:

- `|raw| (1 + u'A^-1u)` just under `|r|`: the build before, to the bit. Just
  over: the secant row, solved on. Equal: a nudge. Not a number: a nudge.
  Infinite: fires.
- The same row twice: the second does not fire.
- 1017's reading still reached: a row whose own step does not pass and whose
  summed step does is cut as before; `summed_steps_tests.rs` unchanged or its
  changes listed.
- A target 1e6 scales off on a row of high leverage: no fire, and the fit moves
  no further than under cur.
- At 0.9 and 0.99, a row on each side of the fit.
- A state with no half-life: to the bit until the first fired row, and to the
  bit throughout on a stream with none.
- Ten heavy-tailed features at a half-life of 20: the firing rate, the error
  against cur, the share under.
- A wild first target on an indicator and on a rare flag: the rows it takes to
  come back, both rules.

## The owner question (draft)

> `quantile` has a fault, in 2.2.0 too: a feature that held one value and then
> moves (a flag that switches on, a category first seen) can throw its
> predictions by hundreds of noise deviations, or is never learned. The narrow
> fix changes only the first row on which such a feature moves, and nobody
> without such a feature sees a difference. The wide fix also changes every row
> whose correction would overshoot the row itself: it learns a rare flag under a
> short half-life (4.3 off down to 0.4) and is 8 to 18% nearer the true quantile
> on heavy-tailed features under short half-lives, but it moves most `quantile`
> models a little, is 2 to 7% further off at the tails where there is no
> half-life, and the figures you granted for 1017 would be measured again with
> it. Either way a model saved by 2.2.0 loads unchanged and takes the fix from
> the first such row on; the alternative, marking old files to keep 2.2.0's
> behaviour, needs a new state format and keeps the fault in them, and a model
> the fault has already thrown stays thrown until it is refit. May saved models
> take the fix, and do you want the narrow form or the wide one (recommended)?

## What I did not check

- No Rust was built or run: not the rule as built, not its tests, not the
  builder's prototype of W. `a_place_never_seen_is_not_in_the_level`, which the
  builder says needs a new side, I did not read.
- The port has no refit of the first rows, no sketch, bet or shrinkage in the
  level (an exact weighted quantile of a store stands in), one target, an
  intercept always, the relative ridge except where said. Weights, zero-weight
  rows, late rows, through the origin, `standardize` off and several targets
  were judged from the code, not simulated.
- With no half-life the port's cadence is a share of the weight (a spec with
  `solve_every` set), except in the oracle runs, which solve on every row as the
  default does. The no-half-life cells of the indicator, wild-target and
  saved-state runs are on the sparse cadence.
- An early solver in the port (LU on the unscaled system) gave garbage beside
  tiny variances; it was replaced by Cholesky on the scaled system, as the Rust
  has. Every figure in the tables above is from after the fix
  (`out_indicator_c`, `out_short_flag`, `out_streams_c`, `out_wide_*`,
  `out_oracle*`, `out_wild`, `out_resume_old`). The refused cures of question 1
  and the served shares of a rare flag (`out_indicator_a/b`, `out_streams_a/b`)
  are from before it; where rerun they agree. The `tiny` stream
  (0.1, then 0.1 + 1e-9, then 1.1) is thrown under every rule either way (1e8):
  not cured by N or W, and inherent to a first step of 1e-9.
- The stream with wild targets at 0.99 (`flag200w`, `heavyw`) has no valid true
  quantile there; read only its 0.5 and 0.9 cells.
- Cost in instructions, the budgets, the oracle ledger and the frozen fixtures
  under either rule. `real_flag.py` (a rare flag on the 2.2.0 wheel) was written
  and not run; that 2.2.0 never learns it is from the port's `old` and `cur`.
- 5 to 16 streams a cell throughout: enough for the factors of 10 and for the
  paired comparisons shown, not for differences of a percent.

## Files

All in `/Users/hgilde/rheon/.claude/coord/fable-1129/review/`. `port1129.py`
(rules `old`, `cur`, `new` = N, `newW` = W, `newR` the middle form, and the
refused cures); `exp_indicator.py`, `exp_streams.py`, `exp_short.py`,
`exp_wide.py` (the cost table), `exp_oracle.py`, `exp_wild.py`, `exp_resume.py`,
`real_decayed.py`; outputs `out_*.txt`, `repro1129_2.2.0.txt`.
