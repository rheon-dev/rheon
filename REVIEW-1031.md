**From the coordinator.** Do every "change first" and every point marked for the fixer below, each in its own commit, when 1055 is done.
For 1037: keep its tests, drop its library change (the merged branch has the fix as 978, commit 7c6fbc587) and its CHANGELOG entry's own claim.
For 1034: take the loop-free serving-rule form, so that no window 2.2.0 accepted is refused. For 1031: decide "no information" from `theta`, and add the
nine seeds as a test; read the asymmetric model and `garch`'s same ridge for the same road, and say what you find without changing `garch`.
The merge conflicts are the coordinator's. The user is asked about 1035's saved models separately: change nothing for that.
Then delete this file and commit with "Done: 1031 review" in the message. Inputs were derived by reading and a port: where the crate differs,
trust the crate and say so.

# Review of 1031, 1032, 1034 to 1038 on refs/vm/fix-holt (tip 068e94125)

Read only: no build, no Rust test run. Python ports and runs are in this folder
(`dccport.py`, `dccrun*.py`, `p1034*.py`, `p1037*.py`). The only compiled code
run was the wheel already in slot 2 (4a773cb93: the wave's code, none of these
seven fixes), used to see what the code does without them.

## Verdicts

| task | verdict |
| ---- | ------- |
| 1031 | **Change first**: the same stop remains by a second road (9 of 4,000 streams of the test's own family, in a port). |
| 1032 | Merge. |
| 1034 | **Change first** (small): past 2^26 rows it refuses what 2.2.0 took, at load too. A loop-free form that refuses nothing is below. |
| 1035 | Merge after three additions (cost measured, one test, one oracle line); one question for the user. |
| 1036 | Merge; one sentence for the CHANGELOG. |
| 1037 | **Do not merge as it is**: the wave already holds this fix as task 978. Keep the tests, fold the rest. |
| 1038 | Merge. |

## For the coordinator, before anything else

1. **1037 is 978 again.** `wave-2026-12-23-4` holds 7c6fbc587 ("Task 978: a
   label too late for the window is scored whatever the chunks"), with
   `tests/test_late_spread_chunks.py` and a CHANGELOG entry that already says it
   could stop the bank in 2.2.0. The branch was cut before it. All 11 tests of
   `tests/test_label_window_chunks.py` pass on slot 2's wheel, which has 978's
   two lines and nothing of 1037. A wider search on that wheel (7 specs, 4
   seeds, chunks of 1, 7, 60: two targets with nulls, weights with zeros,
   `min_weight` given, `lasso`, drift, `coef_every=1`) found no output and no
   byte that depends on the chunks. So the "21 bytes" of PLAN 1037 are most
   likely 978's fault seen on a branch without it; close 1037 as that unless
   998's reviewer still shows them on the wave.
2. **The merge conflicts in three files** (`git merge-tree wave-2026-12-23-4
   068e94125`):
   - `crates/rheon-polars/src/stream.rs`, the `plan.outside` block: 978's
     `resize(inst.model.get().n_outputs(), NAN)` against 1037's block. Take
     1037's block (a superset; `inst.n_slots` is the same number).
   - `crates/rheon-core/src/hoeffding_tree_classifier.rs`, `first_mix`: the wave
     has a `switches::slow_read()` counter in the old body, and
     `survivors_tests.rs:1050` (`a_first_mix_is_told_by_a_class_with_rows`)
     calls the old five-argument form. 1035's body wins; that test must be
     rewritten to the new form (it holds the old rule, "any class with a row
     tells", which 1035 shows false), and the counter in `first_mix` goes or
     is redefined. This needs the fixer, on the wave's tree.
   - `crates/rheon-core/src/normalized_conformal.rs`: two `mod` lines; keep both.
3. The tip's tree still holds `EXCEPTION-*.md` and `NEXT-1055.md` at the root,
   and holt's commits below. None of those files is for merging.
4. The fixer's closing run did not check rheon-polars' older-schema fixtures
   past `v72/bank_plan525` (they stop at holt's failure).

## 1031 `dcc`: change first

**What is right.** At `a = g = 0` every `Q_t` is `Q̄` whatever `b` is, so `b`
has no score and no information, and stepping in the others is the right cure.
Holding a coordinate at exactly 0 is right too. The likelihood oracle in
`corner_tests.rs` is independent (written out for two series). The online
step's projection changes by a residue only (the EXCEPTION's 7e-16 fits that).

**What it missed.** `informed` decides "no information" by `h[i][i] == 0.0`.
That holds at `a = b = 0`. At `a = 0` exactly and `b > 0`, which the fix now
makes common (a held coordinate is exactly 0), `advance` computes
`(1 − b)·Q̄ + b·Q`, which is `Q̄` only to rounding. `dq_b` is then a residue,
`h_bb` is about 1e-30 to 1e-33 and not 0, `g_b` about 1e-17, and `informed`
does nothing. The step solved is `d_b = g_b / h_bb`, about ±1e15: `b` is thrown
to 0 or to the cap by the sign of a rounding error. Since the likelihood is flat
in `b` there, the step is taken as `flat` and the loop ends, at `(0, 0)`, where
the likelihood may still rise in `a`: the fault of the task, by another road.
Or (seed 715) no step ascends at the thrown `b` and the fit breaks off at
`(0, b)` below a better point.

Measured in a port (`dccport.py`, the loops of `rows.rs`, `mat.rs`, `region.rs`
and `fit.rs` in their order, symmetric model, two series), on the test's own
family (`Short::new(n, 0.3, false, 1 + 7919·seed)`, `n = 12 + 7·seed mod 69`):

- seeds 0 to 399: the branch's rule stops short on none (as the Rust test
  finds), the old code on 56.
- seeds 0 to 3,999: the branch's rule stops short on **9**: 680, 715, 1278,
  1289, 1348, 1644, 2598, 3498, 3911, by up to 0.051 in the likelihood-ratio
  statistic, the projected gain up to 0.18 (so "not sound": withheld as not at
  its optimum). 55 streams have an iterate at `a = 0`, `b > 0` with a residue
  `h_bb`. Example, seed 1644 (`n = 66`): the iterate `(0, 0.3861309936135426)`
  has `h_bb = 2.3e-31`; the fit ends at `(0, 0)` after 2 iterations.
- With the rule below ("structural"), seeds 0 to 1,999: none stops short.

As before, no start is wrong, one can come late. But which `b` the fit is
thrown to is decided by rounding, which is what the task set out to remove.

**Change.** In `fit.rs`, decide "no information" from `theta`, not from `h`'s
rounding:

1. `informed` takes `theta` (and `g`). Parameter `b` (index 1) has no
   information where the feedback is exactly 0: `theta[0] == 0.0 && (p == 2 ||
   theta[2] == 0.0)`. There, set row 1 and column 1 of `h` to 0, its diagonal
   to the largest of the others' (or 1), and `g[1]` to 0, so residues enter
   neither the solve, the projection's metric, the Armijo gain nor
   `projected_gain`. Keep the `h[i][i] == 0.0` rule as it is for anything else.
   Use the same in the loop of `fit` and in `projected_gain` (which then needs
   `theta`, which it has).
2. Tests, each seen to fail on 068e94125:
   - the premise: for seed 1644's stream, `objective(rows, &[0.0,
     0.3861309936135426], true)` has `0 < h[3] < 1e-20`. If Rust gives exactly 0
     there, my port differs from the crate: say so and find such a point by
     scanning seeds for an iterate with `theta[0] == 0.0 && theta[1] > 0.0 &&
     h[3] != 0.0`.
   - `the_fit_goes_on_from_a_corner_where_b_says_nothing` over seeds 0 to
     3,999 (or the nine seeds above by name, if 8,000 fits are too slow for the
     essentials), expecting `short == 0`.
   - `informed` on each side of the new condition: `theta = [0, 0.4]` with
     `h = [80, 1e-16, 1e-16, 1e-31]` (b's row and column 0, diagonal 80);
     `theta = [1e-3, 0.4]` (untouched); three parameters `[0, 0.4, 0.01]`
     (untouched: `g` feeds back) and `[0, 0.4, 0]` (uninformed).
3. Correct the CHANGELOG's figures after the change if they move, and add what
   a saved state does (below).

**Not required, worth a PLAN line.** (a) On the ridge `a = g = 0` every `b` is
the same model, but the score of `a` depends on `b`; the fit reads it at one
`b`. With the structural rule, 1,083 of 2,000 port streams end at `a = 0`, and
from another `b` the likelihood rises on 74, by at most 0.71 in the statistic
against a cut of 15.2, so no start hangs on it at these sizes. (b) Seed 1736
(`n = 20`) uses its 100 iterations and ends with a projected gain of 5e-4, not
sound: slow convergence, older than this task.

**Mutants no test catches (as the branch stands).** None in the added lines
that matters; the gap is the missing case above. `informed`'s `1.0` can be any
positive number (the score is 0 there): equivalent.

**A saved 2.2.0 state.** EXCEPTION-1031 reads true as far as I can check by
reading (its table I could not rerun). No layout, no fixture. Tier (b) for a
state saved after its start: it continues within a bound (7e-16 in a
correlation), which the CHANGELOG entry must state; add: "A model saved after
its start continues within 1e-15 of a correlation; one saved before it may
start on an earlier try." Before its start it is a fault put right, with no
old form worth keeping. No numbered exception, nothing for the user.

**Cost.** Two small `Vec`s an iteration of the start's fit; nothing per row.

## 1032 regression trees' guard: merge

Right. With `dw0 > 0` and `dw2_0 == 0` the count since the attempt reads 0 and
the guard's bound `n_inc + k` is void, so it must not arm. The new condition
arms in one case the old did not: `dw0 == 0` with `0 < dw2_0 < min_dw2`. That
is safe (the count read is 0, every armed row is at least `max(min_dw,
sqrt(min_dw2))`, so Titu's bound and the 1e-5 headroom hold), and it needs a
total weight some 1e15 times a row's to occur.

- Tests are real: a scan on every row is the guard's definition, and `2.01`
  comes from the weights. Both sides of the changed clause are held.
- **Uncaught mutant**: none of the clause's. Unheld behaviour: the case
  `dw0 == 0`, `0 < dw2_0 < min_dw2` (now arms) has no test; add
  `assert!(arms(2.0, 2.0 + 1e-12))` to `the_guard_arms_only_on_sums_it_can_read`
  if you agree it should arm.
- Saved state: EXCEPTION-1032 is true. The guard is not saved; 2.2.0's own
  answer there depended on whether a load fell before the row, so there is no
  single 2.2.0 continuation. Tier (b), no exception, nothing for the user.
- Cost: a scan a row only while squares are being lost.
- For the plan, not this task: the scan itself reads 0 rows since the attempt
  while the squares are lost (`kish_n(dw, 0) = 0`), so 400,000 rows of 1e-8
  after two of weight 1 never bring an attempt by themselves. Differences of
  running sums cannot count rows 1e8 times lighter than the sum.

## 1034 `min_window_for_coverage`: change first (small)

Below 2^26 rows the new function equals 2.2.0's (port: 300,000 coverages, 0
differ; the argument that at most one window shorter serves holds for `w(w+1)
< 2^53`). The integer arithmetic is exact. The hang is gone.

**The fault.** From 2^26 rows on it returns the double's exact need, which is
larger than 2.2.0's answer: 99,999,999 for 99,999,998 at `1 − 1e-8`, 10 rows
more at `1 − 3e-9`, 60 at `1 − 1e-9`, 9,537 at `1 − 1e-10`. `validate()` runs
at load (`hoeffding_tree_regressor.rs:2090`), so a spec or a saved 2.2.0 state
whose `leaf_conformal_window_rows` is 2.2.0's minimum is now refused. 2.2.0's
own error message tells the user that minimum, so a spec in this range is
likely to sit exactly on it. Rule 5 (a) has no exception: a saved state loads.
It needs `max_state_bytes` and `max_total_bytes` above 1 GiB and a coverage
above `1 − 1.5e-8`, so it is rare, but there is no EXCEPTION-1034 and the
CHANGELOG does not say it. It is also inconsistent: below 2^26 the function
follows what `quantile` serves (9 rows for 0.9, whose double needs 10), above
it does not, though `quantile` serves from the shorter window there too.

**Change.** Make it one rule at every size: the smallest `n` at which
`quantile` serves, `fl(c·(n + 1)) <= n`, in integers. With `m = c·2^53`,
`d = 2^53 − m`, and `n` in `[2^e, 2^(e+1))`, rounding to nearest gives
`fl(c(n+1)) <= n` exactly when `m(n+1) <= n·2^53 + 2^e` (a tie goes to `n`,
whose last bit is even, below 2^52), that is `n >= (m − 2^e)/d`. So:

```
exact = ceil(m / d)                       // the condition in exact numbers; it serves
e = floor(log2(exact))
best = exact
for ee in [e, e − 1] (ee >= 0):
    n = max(2^ee, ceil((m − 2^ee) / d))
    if ee >= 52 and m(n+1) == n·2^53 + 2^ee and (n >> (ee − 52)) is odd: n += 1   // u128
    if n < 2^(ee+1): best = min(best, n)
return best
```

`p1034b.py` (`serve_min`) is this, checked against 2.2.0's loop on 400,000
coverages (uniform, `w/(w+1)` and its neighbours up to 2^31, powers of two
±3, `1 − 10^-u`) wherever the loop ends in 3,000 steps: 0 differ, and each
answer serves while one row fewer does not. It gives 99,999,998 at `1 − 1e-8`,
999,999,968 at `1 − 1e-9`, 9,999,989,635 at `1 − 1e-10`, 2^52 at the last
double under 1. `TOLD_APART` and the `shorter` test go.

Tests to change: the oracle becomes the serving condition itself, in floats,
on both sides (`c·(w+1) <= w`, and `c·w > w − 1` or `w == 1`), over the sets
the tests already use and the doubles next to 1; `need(1.0 − 1e-8)` is
99,999,998; keep the decimal test in integers (it holds below 2^26) and
`the_calibrator_serves_from_that_many_scores_on`. CHANGELOG: drop "The answer
was also short there" and the 2^26 sentence; say no window is judged otherwise
than before, wherever 2.2.0 answered.

**If the exact form is kept instead**, it is the user's question (draft at the
end), and the CHANGELOG must name the refusal.

**Mutants no test catches (as the branch stands)**: `w > 1` in `shorter` is
dead (`c > 0.5` gives `w >= 2`); `coverage <= 0.5` to `< 0.5` (at 0.5 the
integer path gives 1 too); `w < TOLD_APART` to `<=` (at `w = 2^26` the product
`c·2^26` is exact, so `shorter` is false). All three equivalent.

**Cost**: none; validation only.

## 1035 `hoeffding_tree_classifier`: merge after three additions

**The form is right.** The nonzero statistics must be a function of the
nonzero rows in their order, and must take what the observers take while no
zero has come; the clipped form is the only one the state can continue (the raw
values before the first zero are not kept). The span is rightly the nonzero
rows' own. I checked by reading that before a zero `clip_to_nonzero_span` is
the observers' clip op for op (`pooled` against `pooled_obs`, the `W2` sum, the
Kish size, `mean_sd_of`), that its short cut can only return a value the span
keeps (the span is never under 4 sd), and that `all_zero`'s claim holds: a
first nonzero value arriving on stored zeros meets a pooled variance of 0 and
is not clipped, so "every class at exactly 0" means every raw value was 0. The
hurdle is on only under `merit_preprune`, where the observers clip. Out of
sample and chunk-invariant: the clip reads state before the row, and nothing
transient. No other model keeps such statistics.

**Add before merging.**

1. **The cost, measured** (a per-row path; CLAUDE.md asks for it). Two parts:
   `clip_to_nonzero_span` on every nonzero value of a mixed feature (a loop
   over the classes, Chan's merge with a division a class, two more divisions,
   where there was one Welford step), and `first_mix`, which now reads every
   class's observer on every row for a feature all zero so far, where it read
   one. Time (a) the budget's dense case (`instructions.hoeffding_tree_classifier`
   is 0.7% under its budget), (b) a stream with mixed features, (c) a wide
   sparse one: many features all zero, five classes or more. State the figures
   in a CHANGELOG *Performance* entry. If (c) is large, say so and stop: a
   cheaper read is then a task.
2. **A test of the legacy side**: a tree under `legacy_v210_split_rules` takes
   nonzero values raw (the `clipped` flag's false branch). Today a mutant that
   clips always is caught by nothing.
3. **The Python oracle** `_kept` copies the code's four constants of the
   Student-t expansion. Add one assertion that its polynomial is scipy's
   `t.ppf(norm.cdf(4), n − 1)` at the `n` the stream reaches, within the
   expansion's own error there (measure it; state it), so the constants are
   held to a library and not to the code. In `clip_tests.rs`,
   `a_nonzero_value_is_held_to_the_span_of_those_before_it` takes its span from
   the crate's `clip_span_sd`; acceptable if that function has its own oracle
   test, which I did not look for.

**Mutants no test catches**: the `clipped` false branch (item 2); `mean.abs() <
1e300` in `clip_to_nonzero_span` (no legal input reaches a mean of 1e300, and
without it the exact path returns the same value); `(1.0 − 1e-12)` to `(1.0 +
1e-12)` (the span exceeds 4 sd by far more until Kish's size passes 1e11); any
mutant that only sends more values down the exact path (same bits, slower).

**A saved 2.2.0 state.** EXCEPTION-1035's text is true by reading; its table I
could not rerun. It leaves out part (a): a leaf where one class's values were
all clipped to exactly 0 now reads the next true zero as the first mix. Tier
(c): a change of definition; the CHANGELOG says what continues (what is
learned) and what changes (values from the load on), which it does. No fixture
moves, so no numbered exception. But 2.2.0's files are schema 75 and the code
is at 76, so keeping 2.2.0's rule for them is possible (a flag like
`legacy_v210_split_rules`, a new field), and rule 5 (c) gives that choice to
the user. Draft at the end; I recommend switching.

**Merge note**: see the coordinator's item 2 (`first_mix` on the wave).

## 1036 `PooledClipPlan`: merge

Right: the short cut and the exact edge part only where `s / denom` is
subnormal, and `is_exact` keeps the short cut out of there (`span^2 <= 64`, so
a bound of 128 least normals has a normal variance, with a factor 2 to spare).
A subnormal `s` with a normal variance (weights of 1e-100) is fine: both paths
read the same `s`. The test compares against `clip_to_pooled_span`, the
reference by definition, and was seen to fail.

- **Mutants no test catches**: any that raises `is_exact`'s threshold (128 to
  a larger number, or the range's start to infinity): same bits, only slower.
  Only a timing sees them.
- Saved state: EXCEPTION-1036 is true. Tier (b): no definition changes. Its
  bound belongs in the CHANGELOG entry: add "there the two edges lay up to a
  few percent of the span apart" (the EXCEPTION's figure). No exception,
  nothing for the user.
- Cost: one comparison replaces `is_finite` in the two- and three-class paths.

## 1037 late labels: fold into 978

The cure at the site is right, and the reason is as the fixer says: the
scratch is cleared after every run (`scratch_pool`), so a run's first released
row found `step.pred` empty, the served record did not fit and was dropped.

**The extra 2.2.0 fault is real.** In v2.2.0's `stream.rs` (line 5217) the
metrics run `met.update_with(step.pred[slot], …)` for every learned row. With
`label_clock`, `window_size` and `emit_metrics`, a call whose first released
row for a group is past the window reaches it with `step.pred` empty: a panic,
"index out of bounds: the len is 0 but the index is 0". 2.2.0 has the same
scratch pool, so any chunk boundary before such a label does it. It is a stop
of the bank, not a wrong number, and 978 already cures it on the wave. I read
this in the source; I did not run 2.2.0's wheel.

**What to do.**

1. Keep `tests/test_label_window_chunks.py` (its `hit_rate` from the
   definition and the five-row stop are not in 978's test). They pass on the
   wave without 1037.
2. In `stream.rs` take 1037's block. Its five further lines (`withheld`,
   `extra`, `n_eff`, `target_n_eff`, `target_kish.clear()`) are right in
   principle: the gate of such a row should read the state's weights, not the
   last step's or a cleared buffer's. But **no test fails without any of
   them** (the wheel without them passes all 11, and my search found no byte
   that moves). Either show an input where one matters (a `min_weight` given,
   so the gate reads `step.n_eff`; the "not met" notice's wait in the saved
   state is where it would show) and test it, or say in the commit that they
   are hygiene with no observable effect found.
3. One CHANGELOG entry, 978's, with 1037's "index out of bounds" sentence
   folded in; drop 1037's own. PLAN 1037 closes as 978's fault.
4. Not checked: a model whose step reports fewer slots than `n_outputs()`
   (the comment at `stream.rs:4999` allows it). Its served record would have
   the step's length, not `n_slots`, and would still be dropped. If any model
   does, name it and size the buffer from the record.

**A saved 2.2.0 state.** EXCEPTION-1037 is true and is 978's story: no layout,
and the state goes on as 2.2.0 would on longer chunks. Tier (b); the wave has
settled it.

**Cost**: nothing measurable (a few stores on a rare row).

## 1038 `half_space_trees`: merge

Right. The root of the reference is by definition the weight learned, the
state counts that weight, and both readers of the replay (`close_first_window_
learned` and the read-only `score_pending_learned`) go through
`replay_warm_buf`. Unsampled, the root already is that sum in that order.
Holding the gate to `w_sum` instead would have been wrong after the window
(`w_sum` runs on). Rule 8 holds: `weight_sum` is the weight of the rows the
score is read from.

- Tests are real: `n_eff == rows`, both sides of `min_weight` (`rows` and
  `rows + 1`), five sizes, both window forms, every tree's root by its bits.
- Mutants: none uncaught that I can name.
- Saved state: EXCEPTION-1038 is true, including that a state saved inside the
  second window keeps 2.2.0's root and stays withheld until that window
  closes (it goes on exactly as 2.2.0 would, so tier (b) holds to the bit
  there). Saved inside the first window: tier (b), scores within about 1e-13
  of themselves, and given where 2.2.0 withheld them, which is the fix. The
  CHANGELOG says so. No exception, nothing for the user.
- Cost: one store a tree at one row of a stream.

## Questions for the user, if they are put

**1035** (rule 5 (c); I recommend switching):

> Task 1035 changes what a classifier tree's leaf keeps for a feature that
> mixes zeros and nonzeros: each nonzero value is now clipped to the span of
> the nonzero values before it; 2.2.0 clipped only until the feature's first
> zero. A model saved by 2.2.0 follows the new rule from its load on; what it
> learned stays. With gross outliers 9% to 26% of predicted classes change and
> accuracy rises (0.595 to 0.620); clean streams move on 0.006% of rows.
> Switch saved models (recommended), or keep 2.2.0's rule for them behind a
> flag?

**1034**, only if the exact form is kept (I recommend the change above, which
leaves no question):

> Task 1034 makes the shortest conformal leaf window exact. Under 67 million
> rows nothing changes. Above that (a coverage past 1 − 1.5e-8 and a cap over
> 1 GiB) a spec or a saved 2.2.0 model sitting on 2.2.0's minimum is refused:
> 99,999,998 rows at 1 − 1e-8, where 99,999,999 are now asked. Rule 5 says a
> saved state always loads. Keep 2.2.0's minimum there (recommended), or
> accept the refusal?

## Not checked

- No Rust test was run and the fixed build was never run; every claim about
  the branch's behaviour is from reading or from a port.
- The dcc port covers the symmetric model with two series; the asymmetric one
  (`p = 3`) and more series are not ported. `garch`'s start has the same ridge
  (`α = 0`); I did not read whether its fit has the same stop.
- The tables in EXCEPTION-1031 and EXCEPTION-1035, and the CHANGELOG's "68 of
  400, up to 2.6", were not reproduced (my port finds 56 of 400 on the old
  code, by less).
- 2.2.0's wheel was not run; the panic is read from its source.
- Speed and instruction counts of any of the seven; `budgets.toml`'s cases.
- `clip_span_sd`'s own oracle; `half_space_trees`' default `min_weight`.
- The interplay of 1035 with the wave's survivor tests beyond the one compile
  break found.
