# Review of PLAN 1017 (`quantile`'s step between two solves)

Reviewed: `refs/vm/survivors-y` at 6fcde9c68 ("Done: 1017"; the same tree as
47145277f), against its base cddfe6b58 and `wave-2026-12-23-4` at c3fe9007f.
2026-12-25, Fable, high.

How it was checked. No Rust was built and the branch's build is not on this
machine, so the new rule was never run as Rust here. What was run:

- the released 2.2.0 wheel and the dev build of slot 2 (the base's `quantile`,
  889 in it): the old rule, real;
- `port.py`, a reduced Python port of the fit (band, least-squares rows, nudges,
  leverage, the MAD, the share cadence; no refit, no served level, no sketches)
  with the old rule, the branch's, and three variants. On the old rule it
  throws the same streams as the real build at quantiles 0.5 and 0.9
  (`real_vs_port.py`: 7 of 8, 6 of 8, 11 of 11, 7 of 7 thrown streams in
  common at half-lives 500 and 200; 6 of 7 and 9 of 9 at 50). At 0.99 it throws
  fewer (6 for the real 10), so its figures there are indicative only.

Every script is in this directory and ends in under a minute but `exp_states.py`
over all its cells (about 20 s a call).

## Verdict

The bound is the right one and the build is sound: merge it, after the musts
below. None of the musts changes the rule. They are a claim that is too wide,
an exception text with a wrong account of which states move, tests that hold
one quantile only, and a file that must not land.

One finding is not of this branch and stays after it: **an indicator that turns
on for good still throws `quantile`**, at every cadence, in 2.2.0 and after
1017 (section 4a). It needs its own task.

## 1. Is the bound right?

**Yes.** The old bound let a row bring itself to its own target: past that
point the row's own term of the loss turns round, so nothing in it asks for
more. That reasoning is about the fit the row's step is added to, and the old
code read the residual at the last solve's fit instead. The new bound reads it
where the reasoning needs it, at the fit the sums solve to as the row arrives.
It is the same rule, applied at the right place, and it costs one dot product
because `A⁻¹u` is already solved (`quad_form` runs both triangular solves, so
`QuadWork::solution` is `A⁻¹u`, not `L⁻¹u`: checked in `solve.rs`).

From one state the new step is never longer than the old: `left` is clipped to
`[0, |r|]`. So the change only shortens steps.

Held on each count asked:

| | |
|---|---|
| both sides | `toward` takes the sign of the stale residual; the tests take both sides at 0.5 only (must 4) |
| every quantile | the rule has no level in it. Old build thrown on 5, 3 and 4 of 6 seeds at 0.1, 0.9, 0.99 (`proposed_tests.py`); port under the new rule: none of 540, worst 19.5 |
| decay | `weight_since_solve` does not age and `aged` does, so copies are counted high: the gate reads more often, never less |
| a window | `quantile` takes none (`robust.rs`: "No window here") |
| small, large weights | `copies * raw` is `W_since · s·ψ/W_band`: the row's own weight cancels. An overflow reads `left`; a NaN (`inf · 0`) takes the old bound. Neither is worse than 2.2.0 |
| correlated, heavy tails | the leverage is the full `u'A⁻¹u`; port, a spread 100 times wider for good, normal and t(2): none thrown of 64, old 58 of 64 (`exp_gate.py`) |
| units of y, x, weights | y: `raw`, `r`, `left` scale together; x: `movement` and `left` are invariant under the relative ridge and under `standardize` (under an absolute ridge they are not, as before); weights: above |
| one target of several | `weight_since_solve` is the model's, as the cadence's is. A target null on some rows, or solved alone by its refit, counts high: it reads `left` more often, which is exact. **Not tested** (should 4c) |
| chunk borders | every input is state (`weight_since_solve`, the kept systems, the sums) or computed in the row (`nudge.work`). Schema 61's fixture carries `weight_since_solve` (its bytes checked), and 2.2.0 counts it the same way |

**Constants.** One, `copies > 1.0`: the first row after a solve, where the old
bound is exact. It is not a row count. The tests' thresholds (5.0, 0.12, 0.1)
are loose bounds against the true line, not read from the code.

**The gate** (`copies * |raw| * movement > |r|`) is the one part that is not
first principles. It assumes the rows since the solve are copies of the row in
hand, and where it does not read, a row takes its own step though rows of
greater leverage may already have passed its target (the fourth test pins
exactly that). I looked for a stream where this matters and found none:

- leverage falling as `100/i` within each period of ten rows, the pattern that
  maximises what unread rows can add (their sum is at most a harmonic number
  times the residual, 2.9 at ten rows): gated and ungated agree within noise,
  worst 0.5 to 1.4 under both, the old rule 9e7 on one stream of 32;
- a feature's spread 100 times wider for good, normal and t(2): gated and
  ungated agree within noise, none thrown;
- 2,160 port states: reading on every nudge moves 40 and 35 states of 540 on
  normal and correlated features where the gate moves 29 and 23, with the same
  accuracy (geometric mean 0.9994 against 0.9992 of the old distance).

So the gate buys what the branch says (fewer moved streams, 0.3% to 1% of a
row) and I could not make it cost anything. Keep it.

**A better form at the same cost?** None found. Tried in the port: reading on
every nudge (above), and letting a row whose target the sums' fit has passed
step back by its other side's score. The second is no better (after a shift:
worst 0.144 against 0.149 at the median, mean distance 1.31 against 1.20 of
old at 0.99 and half-life 500, 1.15 against 1.32 at 0.99 with none) and
changes what a row's side means.

Two corners, neither a must:

- `solve()` clears `weight_since_solve` for every target, also one whose solve
  failed and kept its old fit. Its next row counts one copy. The nudge then
  rebuilds the same system, fails the same way and steps 0, so I see no path to
  a long step; not tested.
- With `feature_sets` whose weighing set is not the first, `nudge_movement` and
  now `left_of_residual` read set 0's system while `r` is the weighing set's.
  The movement's mismatch is from before; the new read can only shorten a step.
  Not checked further.

## 2. The cost

Port against the build's figures (states saved at rows 200, 500, 1,500 by the
old rule, 1,000 rows on under each; the build's design, other seeds):

| streams | build: move | build: distance new/old | port: move | port: distance new/old |
|---|---|---|---|---|
| normal + correlated | 72 of 1,080 | 0.97 to 1.01 | 52 of 1,080 | 0.988 to 1.012 |
| heavy-tailed | 217 of 540 | 0.98 to 1.04 | 239 of 540 (t, 2 d.o.f.) | 0.945 to 1.123 |
| a shift | 450 of 540 | worst error 1.5e7 to 19 | 452 of 540 | 7.7e8 to 19.5 |
| shift, old not thrown | 134: 55 further, 79 nearer, most 2.70 | | 144: 71 further, 73 nearer, most 2.72 (0.28 for 0.10) | |

The port agrees in every row, and in where the ordinary streams move: all 52
at a half-life of 50 (the build: 67 of 72). **Confirmed in kind and size, not
to the digit.**

**One thing in these figures is mislabelled, and it matters for the owner's
question.** A third of the 2,160 states have no half-life and are said to be at
"the default cadence". A bank's spec with no half-life, or with `lam`, solves
on every row by default (`spec.rs`, `solve_every_default`: `0.0`), and such a
state goes on to the bit. Real build, no half-life, 12 shifted streams: default
0 thrown; `solve_every=20` 6 thrown. The build's no-half-life cells moved (450
of 540 cannot be reached otherwise), so they were run at several rows a solve:
a configuration a bank has only where `solve_every` is set. The largest ratio,
2.7, is in those cells. Under finite half-lives the port gives 282 of 360
moved, 80 not thrown by the old rule, 40 further and 40 nearer, most 1.64
(0.21 for 0.13).

**What the 55 have in common.** Three things, the third of which the branch did
not find:

1. The old rule did not throw them (it must be so: the others are at 1e7).
2. Long memory. Port, states not thrown: at a half-life of 50, 10 further and
   29 nearer (0.83 of the old distance); at 500, 30 and 11 (1.05); none, 31 and
   33. Where the fit lands in the rows after the shift stays for about a
   half-life.
3. **They sit on the median side of their quantile.** Of the 16 port states
   past 1.3 times, 15 end with the new fit on the median side of the true
   quantile and further that way than the old: at 0.9 and 0.99 a late bias of
   -0.04 to -0.23 where the old had -0.12 to +0.06, at 0.1 the mirror image.
   Over all not-thrown states at 0.99 the late bias is -0.092 for -0.034.

The cause of the third: a step held at its bound carries no level. A row above
the fit asks for `τ` and one below for `1 - τ`, but while the leverage is large
both are cut to "my own target", so the fit lands among the rows' targets, near
their middle, whatever `τ` is, and climbs to the quantile at the memory's pace.
The old sum of steps overshot on the heavy side, toward the tail, which at a
tail quantile happened to be the right way where it did not diverge.

This is in 2.2.0 too, solved on every row, where the branch changes nothing
(`real_bias.py`, real build, half-life 500, 60 streams, served prediction
against the true quantile, signed, by rows since the shift):

| quantile | 0-20 | 20-50 | 50-100 | 100-200 | 200-400 |
|---|---|---|---|---|---|
| 0.99 | -0.58 | -0.28 | -0.15 | -0.06 | +0.00 |
| 0.9 | -0.38 | -0.13 | -0.08 | -0.03 | -0.01 |
| 0.1 | +0.28 | +0.09 | +0.04 | +0.02 | +0.01 |

And the old rule where it was not thrown is worse than that reference, not
better: at 0.99 its mean distance is 4.9, 1.1, 0.44, 0.31, 0.17 over the same
spans (the 8 streams of 60 it did not throw), against 0.81, 0.31, 0.19, 0.13,
0.09 solved on every row.

**Fault or price: the price of the bound**, on top of a limit of the bound
itself that 2.2.0 has at every cadence. It is not for this change to cure. It
is worth a task (below): a form of the bound that keeps the two sides' ratio.

The port's fit only, without the served level, and weak at 0.99: the build's
own 55 should be re-read by the sign of their error to confirm point 3 (should).

## 3. Saved models

**Tiers.**
(a) holds: no layout change, no field added, `weight_since_solve` read under
the meaning it had (2.2.0's source counts it on every row with weight, as now).
(b) does not apply: this is a change of definition.
(c) applies, with a real alternative (keep the old rule for old files behind a
new mark), so the choice is the owner's. The alternative keeps the runaway.

**Does a fixture reach it?** By the branch's run on Linux, none moves. I could
not run them. The merged tree's gate must show it again (the wave has changed
since); if one moves, the text below needs its relaxation and a number.

**A number?** Rule 5 numbers "each relaxation of the frozen fixtures' checks".
This relaxes none, so by the rule's letter it needs the owner's yes and no
number, and the record already has that form: "Without a number, **granted by
the user, 2026-12-25** (PLAN 1064, 1065 and 1077 ...)". Older entries with no
relaxation were numbered all the same (the seventh, the hundred-and-second).
Recommended: without a number, CLAUDE.md's count stays 115.

**Is `EXCEPTION-1017.md` true, complete and plain?** Mostly true; not complete.

- *"Which states: every `quantile` state"* is too wide. Only a state whose spec
  solves less often than every row can move: a finite `half_life` at the
  default cadence, or `solve_every` set. No half-life and `lam` at the default
  go on to the bit. The text names only `max_rows_between_solves=1` and
  `solve_every=0`.
- *"the default cadence"* over the no-half-life cells is wrong (section 2).
- The tiers are not stated one by one, nor the alternative as a choice.
- *"I find no cause they share"*: there is one (section 2, point 3).
- The paragraph on 889's level ("What stays slow") is a trace of one stream and
  belongs to no decision here; leave it out of the record.
- True as written: nothing restarts; every field keeps its meaning; predictions
  are the old ones to the bit until the first solve after a shortened step; no
  way to tell old states apart without a new field.

**The corrected text**, for `docs/records/STATE-CONTINUATION.md` once the owner
says yes (figures are the build's own; the two port lines are marked):

> Without a number, **granted by the user, <date>** (PLAN 1017, the step of a
> `quantile` row outside its band; tier (c), a change of definition): no layout
> changes, no field is added, no state is refused, no kept or current fixture
> moves and no check is relaxed.
> *Which states*: a `quantile` state whose spec solves less often than every
> row: a finite `half_life` at the default cadence, or `solve_every` set. A
> state with no half-life or under `lam`, which solves on every row unless
> `solve_every` is set, goes on to the bit, as does one under
> `max_rows_between_solves=1`.
> *The change*: a row outside the band steps the fit at most to its own target.
> That was read at the fit of the last solve, for each row alone, so `m` rows
> lying the same way out moved the fit `m` times over. It is now read at the fit
> the sums already solve to, where the row's own step, repeated over the weight
> learned since the last solve, would pass its target. From one state the new
> step is never the longer.
> *Tier (a)*: holds. Every field is read under the meaning it had;
> `weight_since_solve`, which the new reading uses, is in every schema from 61.
> *What continues*: everything the state holds. *What restarts*: nothing.
> *What moves*: the steps of rows learned after the load that the new reading
> shortens, so the coefficients from the next solve on, and the predictions,
> residuals, level, scale and diagnostics read from them. Every prediction is
> 2.2.0's to the bit until the first solve after such a row.
> *The alternative*: keep the old reading for old files, behind a new mark in
> the state. Such a state still runs away after a feature's lasting shift: in
> 2.2.0, 30 of 40 streams at a half-life of 500 after a shift of 100
> deviations, errors to 2e14.
> *Measured*: 2,160 states saved by the build before the change (889 in it, so
> not files of the 2.2.0 wheel, which 889 moves first: the hundred-and-twelfth)
> and gone on with for 1,000 rows by both builds. Features normal, correlated,
> heavy-tailed, and normal with one shifted by 100 deviations 100 rows after
> the load; 1, 3 and 10 features; quantiles 0.1, 0.5, 0.9, 0.99; half-lives 50
> and 500 at the default cadence, and none at several rows a solve, which
> stands for a spec with `solve_every` set; saved at rows 200, 500 and 1,500;
> five streams a cell; equal weights. Distance is a prediction's mean distance
> from the true quantile, the noise's deviation 0.5.
> Normal and correlated features: 72 of 1,080 move on some row, 67 of them at a
> half-life of 50 and none without one; distance 0.97 to 1.01 of what it was.
> Heavy-tailed: 217 of 540, 0.98 to 1.04. A shift: 450 of 540, the worst error
> 19 where it was 1.5e7. Where the old reading threw the fit, none of 316 ends
> further off. Where it did not, 55 of 134 end further off and 79 nearer, 0.89
> of the old distance over the 134; three are past 1.3 times, the most 2.70
> (0.27 for 0.10), all saved at row 1,500 at 0.9 or 0.99.
> Those 55 are at long memory (51 at a half-life of 500 or none) and mostly at
> a tail (36 at 0.9 or 0.99): a step held to its target carries no level, so
> after a shift the fit lands among the rows' targets and reaches a tail
> quantile at the memory's pace, as it does in 2.2.0 solved on every row (the
> served 0.99 quantile 0.58 low over the first 20 rows after the shift, 0.15
> over rows 50 to 100, level by 200 to 400; 60 streams, half-life 500). The old
> sum of steps overshot toward the tail. [A reduced Python port gives, under
> finite half-lives alone, 40 of 80 further off and 40 nearer, the most 1.64.]
> `crates/rheon-core/src/robust/summed_steps_tests.rs` holds the reading to its
> definition.

The bracketed sentence is the port's and should be replaced by the build's own
count over its finite half-lives, which it has the data for.

## 4. Tests and claims

### 4a. A claim that is false as written (must)

*"`quantile` no longer runs away after a feature's lasting shift"* is wider
than what was measured: every stream measured shifts a feature that varied
before. **A feature with one value before it moves is not reached.** An
indicator, 0 until row 1,500 and 1 after, effect 5 on a noise of 0.5, three
features, the median (`real_indicator.py`, 10 streams, errors past 50):

| | default cadence | solved on every row |
|---|---|---|
| 2.2.0 wheel, half-life 500 | 10 of 10 (worst 168) | 10 of 10 (165) |
| base build, half-life 500 | 10 of 10 (247) | 10 of 10 (241) |
| base build, effect 2, half-life 500 | 6 of 10 | 7 of 10 |
| either, no half-life, effect 2 | 10 and 9 of 10 | 10 and 9 of 10 |
| either, no half-life, effect 5 | never learned: error 4 to 5 for all 1,500 rows | the same |

The error sits at the whole effect for 400 rows and more (the nudge reads "no
spread in the band" and steps 0), then goes wild. `huber` on the same streams:
worst 0.19. Solved on every row the branch is 2.2.0 to the bit (`copies` is
exactly 1), so **the branch has this at that cadence, proved without running
it**. At the default cadence the port's rule moves no step on these streams.
This is a second fault, in 2.2.0, and 2.3.0 ships it unless it is fixed.

Replacement for the entry's first bullet and heading:

```
- **`quantile` no longer runs away after a lasting shift of a feature that
  varied before it** (PLAN 1017). After one feature moved by 100 of its
  deviations for good, at a half-life of 500 rows and the default cadence, 30
  of 40 streams reached errors past 500, up to 2e14, in 2.2.0 too. None does
  now, and the largest error in the 3,000 rows after the shift is 1.1 at the
  median stream and 3.3 at the worst, in units of the target whose noise is
  0.5. It took three or more rows to a solve, so a stream solved on every row
  was safe: one under `max_rows_between_solves=1`, and one with no half-life
  or under `lam` unless `solve_every` is set. A feature with one value until
  it moves, an indicator that turns on for good, is not cured by this and
  still throws the fit at every cadence (PLAN <new>).
```

A task for PLAN.md:

```
- [ ] <new>. **`quantile` is thrown by a feature that had one value and then moves** (from 1017's review, 2026-12-25; in 2.2.0 too, at every cadence). An indicator 0 for 1,500 rows and 1 after, effect 5 on a noise of 0.5, three features, the median: errors past 50 in 10 of 10 streams at a half-life of 500, at the default cadence and solved on every row; at effect 2, 6 and 7 of 10 on main, 4 and 0 in 2.2.0; with no half-life and effect 5 the fit never learns it (error 4 to 5 for 1,500 rows). `huber` on the same streams: 0.19. The error stays at the whole effect for 400 rows (a nudge on a column with no spread in the band steps 0), then grows. 1017's bound does not reach it. Repro: `.claude/coord/fable-1017/real_indicator.py`. Guard by the condition, not a row count. M.
```

### 4b. Other claims (must, each one line)

- *"at the default cadence and half-lives of 50 rows to none"* (CHANGELOG, the
  bits bullet): with no half-life the default is a solve on every row and
  nothing moves. Write: "at half-lives of 50 rows to none and several rows a
  solve (the default under a finite half-life; with none, only where
  `solve_every` is set)".
- *"`huber`, `expectile` and `glm` do not have the fault"*: the Done message
  says `glm` was measured to shifts of 100 and that past it "the poisson fit's
  link error reached 28 at every cadence and the gamma's came out null". Write:
  "`huber` and `expectile` do not have the fault, at shifts of 100 and 10,000
  deviations and up to 50 rows a solve: each of their rows brings its curvature
  with its step. `glm` did not show it at shifts up to 100 and was not measured
  past them." And file the `glm` reading as a task: it is at every cadence, so
  not this fault, and nobody has looked at it.
- *"Rows no solve overshot keep their bits"*: write "A stream keeps its bits up
  to its first row whose step is shortened".

`docs/models/regression.md` is accurate as merged. The Performance entry is the
build's own measurement (cachegrind); not checked, and the Budgets run has not
counted it (tolerance 2%, so +0.5% should pass).

### 4c. A comment that claims more than the code does (should)

`left_of_residual`'s doc ends: "no run of projections takes a fit further from
one that meets them all, however many rows a solve takes together". With noise
no fit meets them all, and rows the gate does not read are not projections.
Replace the last paragraph before "`A^-1 u` is what ..." with:

```rust
    /// `c` the scaled cross-moment, and to nothing where that fit is past the
    /// target already. A step so held is at most the projection, in `A`'s
    /// norm, of the fit as it stands onto the fits that meet the row's target:
    /// it brings its row to its target at most, however many rows the solve
    /// takes together. The caller reads it only where copies of the row's own
    /// step over the weight since the solve would pass the target. A row of a
    /// smaller step is one term of the score as before, though rows of greater
    /// leverage may have passed its target already
    /// (`copies_that_only_reach_the_target_leave_the_step_its_own`).
```

and in the module docs, "`r` is what the rows since the last solve have left of
the residual, not the whole of it" gains "where as many copies of the row's
step as the weight since the solve holds would pass its target".

### 4d. Tests

What is there is good: the definition test computes the rule from faer's LU and
takes all four ways a step can go, in four forms of the system, at weights over
a factor of 30; the tie tests hold both sides of `copies > 1` and of the gate's
`>`. `the_first_row_after_a_solve...` passes on the old rule too, by design: it
holds the side of `copies > 1.0` that must not change. Of the Python test's six
cases the four of `huber` and `expectile` pass on the old code, also by design:
they guard the entry's sentence about them.

Missing (must): **every test of the fix is at the median, with the shift
upward, on a feature that is normal before and after.** Add to
`tests/test_quantile_shift.py` (each fails on the base build and on the 2.2.0
wheel, run here: `proposed_tests.py`; **not run on the branch's build**, where the port gives
worst 19.5 for the first and 25 to 50 for the second, far inside both bounds):

```python
from statistics import NormalDist


def _fit(x: np.ndarray, y: np.ndarray, **kw) -> np.ndarray:
    df = pl.DataFrame({f: x[:, i] for i, f in enumerate(FEATURES)} | {"y": y})
    spec = rp.spec.quantile("m", targets=["y"], features=FEATURES, half_life=500.0, **kw)
    return rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy()


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["up", "down"])
@pytest.mark.parametrize("tau", [0.1, 0.9, 0.99])
def test_a_lasting_shift_does_not_throw_a_tail_quantile(tau, sign):
    """No prediction is further from the true quantile than the shift moved
    the target, 100: a fit that never learned the shift is that far off, and
    2.2.0 went past it on 3 to 5 seeds of 6 at each level and sign."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((4000, 3))
        x[1500:, 0] += sign * 100.0
        line = 1.0 + x @ COEF
        pred = _fit(x, line + 0.5 * rng.standard_normal(4000), quantile=tau)
        off = np.abs(pred - (line + 0.5 * NormalDist().inv_cdf(tau)))
        assert np.max(off[1550:]) < 100.0, seed


def test_a_change_of_a_features_unit_does_not_throw_the_fit():
    """``x0`` arrives in a unit 1,000 times smaller from row 1,500 on, the
    target unchanged, so its coefficient is 1,000 times smaller from there.
    A fit that kept the old coefficient is the bound: no later prediction is
    further off than its worst row. 2.2.0 went to 1e14 on 6 seeds of 6."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((4000, 3))
        line = 1.0 + x @ COEF
        x[1500:, 0] *= 1000.0
        off = np.abs(_fit(x, line + 0.5 * rng.standard_normal(4000), quantile=0.5) - line)
        never_learned = np.abs(1.0 + x @ COEF - line)[1500:].max()
        assert np.max(off[1550:]) < never_learned, seed
        assert np.mean(off[-1000:]) < 0.1, seed
```

Both bounds come from the stream, not from a run. If either fails on the merged
build that is a finding to bring back, not a bound to loosen.

Should:
- two targets, one null on a third of its rows, the other shifted: no runaway,
  and the first target's outputs the same as in a model of its own (the shared
  `weight_since_solve`);
- a save and load between two solves in the 30 rows after a shift, continued to
  the bit (state alone decides the step, by reading; nothing holds it there);
- the build's 55 re-read by the sign of their error (section 2).

## 5. The merge with `wave-2026-12-23-4` (c3fe9007f)

`git merge-tree` gives three conflicts, all of two lists growing at one place:

1. `crates/rheon-core/src/robust.rs`, the test modules at the file's end: keep
   the wave's whole block (`equality_tests` to `served_tests`, the `costs`
   module among them) and add the branch's three lines after it.
2. `CHANGELOG.md`, *Fixed* (about line 2046): keep both, the wave's entries and
   then 1017's, with 4a's and 4b's replacements.
3. `CHANGELOG.md`, *Performance* (about line 4051): keep both, `pca`'s entry
   and 1017's.

`docs/models/regression.md` merges by itself and reads right. The wave's own
changes to `robust.rs` since the base are test hooks only (`costs::count`), and
`solve.rs` is untouched there; `RobustCfg` has the same fields on both sides,
so the test's struct literal stands. 889 is in the base already: the branch was
written on top of it.

Also at the merge:

- **Delete `EXCEPTION-1017.md`** from the root (must): a discussion file, not a
  record. Its text, corrected, goes to `STATE-CONTINUATION.md` on the owner's
  yes; CLAUDE.md's count does not move if it is entered without a number.
- PLAN 1017 to `PLAN-INDEX.md` as one line; file the three tasks: the indicator
  (4a), `glm` past a shift of 100 (4b), and
  ```
  - [ ] <new>. **A `quantile` step held to its target carries no level** (from 1017's review). After a lasting shift the fit lands among the rows' targets and reaches a tail quantile at the memory's pace: 2.2.0 solved on every row serves the 0.99 quantile 0.58 low over the first 20 rows, 0.15 over rows 50 to 100, level by 200 to 400 (60 streams, half-life 500; `.claude/coord/fable-1017/real_bias.py`). Try a bound that keeps the ratio of the two sides' steps; measure against the true quantile and against a solve on every row. S.
  ```
- **Clippy under Rust 1.101 has not seen this work.** The branch's run was an
  older clippy with one lint allowed. By reading, the new lines hold none of
  what 43cfcbb4b fixed (a `bool::then` of a plain value, a `map_or_else` of a
  constant, a needless `as_slice`), and the index loops in `by_definition` use
  their index in arithmetic. To be run on the merged tree.
- The oracle ledger's hash of `convergence.quantile_robust_sets` was not
  recorded again on the branch (its Done message): `scripts/oracles.py rerun`
  on the Mac.

## Not checked

- Any Rust: build, the unit tests, both crates' fixtures, clippy 1.101, on the
  branch or the merged tree. The new rule as Rust was never run here.
- The build's figures to the digit: the port is reduced, weak at 0.99, and has
  no served level.
- States written by the 2.2.0 wheel itself, loaded through 889's start and then
  stepped under the new rule (the build did not either).
- More than one target, `feature_sets`, a failed solve, `refit_clock`'s refit
  over a span holding a shift (its replay sums nudges with no bound, by design).
- The Budgets run, macOS and Windows, the instruction cost.
