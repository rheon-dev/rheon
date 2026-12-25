# Review of PLAN 981 as built in `refs/vm/fix-holt` (bf0bd1c60)

Reviewer: Fable, high. Scope: the window rebuild (981) only; `rls` without a prior (906)
and `ewm_profile`'s `center` are the other reviewer's.

## Verdict

**Not ready to merge.** The mechanism is right for the case it was built on (one wild
value, one size, a column that moves): from the second window after the value the
window's sums equal the exact window sums to rounding at every size I tried (1e5 to
1e100), where 2.2.0 reads rounding for ever. But the condition is wrong on both sides
in ways an ordinary stream reaches:

1. it **starts the window over on a stream with no wild value**: a target that holds 0
   over a window after having moved (a count that is mostly 0, a 0/1 target). 2.2.0
   reads those windows rightly. This is a regression;
2. it **serves a window of rounding without withholding it** after two wild values of
   different sizes in one window, and after any value past about 1e14 spreads;
3. its guard, which is not state, does not agree with testing every row once sums have
   been rebuilt, so **a save and load can move outputs**;
4. a rebuilt snapshot floors the target's variance, which costs 10 to 20 times the
   rounding it need;
5. four CHANGELOG and doc claims are false, and the entry has no `Moves:` clause;
6. the closing run (Rust tests, clippy, the 2.2.0 comparison, budgets) has not been made
   on the sha.

1 to 3 share one root: **a rebuild moves the sums to the window's scale but they still
carry the old scale's rounding, and nothing records that**; and whether a column held or
moved is guessed from those sums where its run would say. Each must below has a test to
write first and the fix that passed in my port.

**How far this evidence reaches.** I could not build Rust. Everything is from reading
the branch and from a Python port of the rebuild for one target and k features
(`port.py`; flat weights or given ones, no decay, no Kish pairs, no late-row absorb, no
solve), checked against exact integer window sums and against the released 2.2.0 wheel.
The port reproduces the author's own figures (7.7e-3 at 1e7; rebuild from 1e6; start
over from 7e7). Each defect below must first be made to fail as a Rust or Python test on
the branch; if one does not fail there, the port is wrong on that point and I want to
know.

## Musts

### 1. A target that holds 0 starts the window over

**What happens.** `ewridge(half_life=inf, window_size=20)`, one feature
`x = ((37 t) mod 64)/32 - 1`, `y = 3.0` at row 10 and `0.0` on every other row, 160 rows.
No value is wild.

| | `weight_sum`, rows 28..36 | minimum from row 25 |
|---|---|---|
| 2.2.0 wheel (`rel220_min.py`) | 19, 19, 19, 19, 19, 19, 19, 19, 19 | 19 |
| port of the branch | 19, 19, 19, 19, **1, 2, 3, 4, 5** | **1** |

The port rebuilds at row 30 and starts over at row 31. On random streams
(`exp_ordinary.py c`, `exp_carry.py b`, `rel220.py` + `rel220_port.py`):

| stream, window 200 | rebuilds | start-overs |
|---|---|---|
| `y` is 0 but for one row in 200, 60,000 rows | 101 | 25 |
| `y` is 0 or 1, 1 on one row in 200, 60,000 rows | 101 | 26 |
| `y` is 0 but for 3 rows in 200, 300,000 rows | 229 | 77 |
| the same stream on 2.2.0, 6,000 rows: `weight_sum` | 199 on every row | none |
| the same 6,000 rows in the port | 10 | 4 (792 of 5,750 rows under 199) |
| the branch's own contract stream (`a_target_that_goes_quiet_keeps_its_window`) held at **4.0**, 200 seeds | 1 run | 0 |
| the same held at **0.0**, 200 seeds | 200 runs | **131 runs** |

The contract test's doc names "a count that is mostly 0" and then holds the target at
4.0. At 4.0 it passes; at 0.0 it fails in 131 of 200 seeds.

**Why** (`dbg_zero.py` traces it). The window's target is all 0 after rows that moved:
`Acc::loss` finds `left = 0`, the cross-moments prove nothing, `unproven(0, rounding)`
is `Half` (at a value of 0 every rounding is "past its 2^-26"), and the rebase writes
the live target mean as the subtraction's residue (about -3e-18) with variance 0. The
next row's `y = 0` is then `3e-18` from the mean; `resolved`'s `8ε·max(|x|, |m|)` is
relative to that residue and lets it through, so the variance becomes about 6e-38. On
the row after, `before = 6e-38`, `left = 0`: `All`. `moves_with_a_slot` now reads the
rebuilt snapshot's cross residue (about 3.6e-16, rounding of the *old* scale) against
`max(rows,64)·ε·whole` at the *new* scale, finds it "above rounding", and the window
starts over. A feature that holds 0 does the same where its run is forgotten (a late
label): 0/1 dummy, runs forgotten on 2% of rows, 60,000 rows: 101 rebuilds, 72
start-overs.

**Test first** (both fail on the branch if the port is right):

```python
# tests/test_window_after_a_wild_value.py
@pytest.mark.parametrize("build", [rp.spec.ewridge, rp.spec.lasso])   # and ar, vector_ar on y's lags
def test_a_target_that_is_mostly_0_keeps_its_window(build):
    n = 160
    df = pl.DataFrame({
        "t": [float(t) for t in range(n)],
        "x": [((t * 37) % 64) / 32.0 - 1.0 for t in range(n)],
        "y": [3.0 if t == 10 else 0.0 for t in range(n)],
    })
    spec = build("m", targets=["y"], features=["x"], clock="t", gap_cap=1e9,
                 half_life=float("inf"), window_size=20.0)   # ewridge: ridge=0.0, max_rows_between_solves=1
    out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
    assert out["weight_sum"][25:].min() == 19.0      # 2.2.0: 19.0 on every row
```

and in `crates/rheon-core/tests/model_contract/window_rebuild.rs`, run
`a_target_that_goes_quiet_keeps_its_window` over `for held in [4.0, 0.0, -2.5, 1e-3]`
and over the seeds, and add the stream above with `y` 0 or 1.

**Fix** (in the port: `fix_runs` + `fix_snap`; the three streams above go to 0 rebuilds
and 0 start-overs, the forgotten-run dummy to 101 rebuilds and 0 start-overs):

(a) **The target keeps a run, as each feature does.** `Runs::track_one` exists for
exactly this ("as each target of a regression is") and `marginal` already holds
`y_runs` and reads a held target from it (`marginal.rs:1906`). In `Acc`: a `Runs` over
the targets, tracked in `learn_per_row` at the target's own row count, forgotten where
the features' are. Then

```rust
// gaps/rebase.rs, Acc::loss, per target t, before any variance is read:
if self.y_runs.started_by(n_targets, t, old.rows(t)).is_some() {
    continue;                 // held over the whole window: nothing to lose
}
```

and `window_into` / `TargetMoments::truncated_into` read a held target as its value with
variance 0, as `subtract` does a held feature. Cost: 16 bytes a target in the state,
none in a snapshot. It is a layout change: `SCHEMA_VERSION` 77 after the merge, fixtures
regenerated, no loader (76 is in no release).

(b) **A rebuild writes a column it could not tell from held as held.** In `stand_on`,
where the rebuilt variance is 0 and `|mean_left - last value| <= rounding +
rounding_floor(|last value|)` (the test `worst` already makes), write the mean as the
run's last value, not as the subtraction's residue. The rebuilt sums then assert
nothing finer than the old scale's rounding, and `resolved` has a true level to compare
the next row with.

### 2. A rebuild forgets the rounding its sums still carry

After a `Half` rebuild every snapshot is `snapshot - edge`, computed at the old scale:
its absolute rounding is `max(rows,64)·ε·B_old` for one more window, whatever the live
sums' scale becomes. The next test reads `before` at the new scale and does not know.

**(a) Two values of different sizes** (`exp_carry.py a`; window 200, 600 rows read after
the first value leaves; "bad" = window variance off the exact one by more than 10%):

| stream | branch | events on the branch |
|---|---|---|
| `x`: 1e9, then 1e5 thirty rows on | **194 rows bad** | rebuild, rebuild 145 rows later, no start-over |
| `y`: 1e12, 1e6, 1e9, 3e5, 1e7 on five rows | **170 rows bad** | rebuild, start over 171 rows later |
| either, with the fix below | 1 row (the leaving row) | rebuild, start over when the second leaves |

The 1e9 leaves: `before/left = 1e8`, `Half`, right. The 1e5 leaves thirty rows on:
`before/left = 5e7 < 2^26`, no loss by the test; but the sums hold `ε·1e18` of rounding
beside a variance of 1. The variance reads 0 for 115 rows and is 24% off in the second
window. A glitch that writes one wild value usually writes several, of several sizes.

**(b) Past about 1e14 spreads** (`exp_big.py`, `exp_carry.py a`): the mean's rounding is
past the spread, so `worst` cannot prove the column moved and `unproven` returns `Half`.
Of 6 streams at 1e14 and 1e15 in `x`, 4 are only rebuilt: 175 to 186 of the next 200 rows
read a variance more than 10% off (0, and a mean 5e-4 spreads off, in the one I traced),
with full `weight_sum`. At 1e20
and 1e100 the port happens to start over one row later (the residue is then large
enough to "prove" movement). `a_column_whose_run_is_forgotten_starts_no_window_over`
pins this as intended (`run(0.0, 1.0, 1e17) == Loss::Half`, "the mean has no digit
either"), and the how-to says "A value some 1e8 times its column's spread empties the
window as it leaves", with no upper limit.

**Test first.** In `window_rebuild.rs`, against exact window sums (rationals of the
same doubles; `port.py`'s `Exact` is 30 lines) or, as the existing test does, against
the clean stream: for `[1e9 at r, 1e5 at r+30]`, `[1e12, 1e6, 1e9, 3e5, 1e7 at
r..r+4]`, and single values of 1e14, 1e15, 1e17 at four positions each, in a feature and
in the target: every row from the first value's leaving either reads a window within
1e-6 of exact or reports a `weight_sum` that counts from a start-over. The single
existing test (`a_wild_value_is_forgotten_three_windows_on`) starts reading three
windows on, which is after everything above is over.

**Fix** (in the port: `carry` + `fix_proof`, with must 1's; all rows above go to 1 bad
row, the leaving one, and ordinary streams are unchanged: normal, Cauchy, a trend, a
level shift of 1e6 and of 1e10 spreads, a target at 0; the one exception is (b)'s
caution):

(a) **The ring keeps the scale its sums were last rebuilt from**, per column, in sum
form (`before · W_R` at the rebuild; the larger of it and what is held if one is
already held), and how many rewritten snapshots are still in the ring. It is state:
`8·(k + targets) + 8` bytes a windowed model, none in a snapshot. While any rewritten
snapshot remains, the test reads the larger scale:

```rust
// worst() and Acc::loss, per column j, while self.rebuilt_from is live:
let before_eff = before.max(self.rebuilt_from[j] / w_left);   // sum form back to mean form
match by_weight.loss(before_eff, left, rows) {
    Loss::All  => /* the proof, with before_eff in mean_left and in moves_with_a_slot's `whole` */,
    Loss::Half if by_weight.loss(before, left, rows) == Loss::None => Loss::None, // nothing new to rebuild
    l => l,
}
```

It lapses when the last rewritten snapshot leaves, and is cleared by a start-over.

(b) **Where the runs know the column moved inside the window and its mean's rounding is
past its level's 2^-26, that is `All`, not `Half`.** The run is exact knowledge; the
mean-against-last-value proof fails exactly where the rounding is largest. One caution
from the port: a run that only *began* inside the window (tracking restarted after a
`forget`) is not a run that saw a change, and at a last value of 0 the 2^-26 test is
always true; treating the first as the second started a 0/1 dummy's window over 101
times in 60,000 rows. `Runs` needs to say which it is (the row its tracking began at,
one `u64` a `Runs`), and where it cannot, the answer stays `Half` as built.

(c) State (a)'s limit in the docs if (b) is not built: past about 1e14 spreads the
window is rebuilt, not begun again, and its first window reads rounding. I do not think
that should ship unstated.

### 3. The guard is not state, and after a rebuild it is not sound

`Guard` is `#[serde(skip)]` with `PartialEq` always true, on the argument that it only
spares tests that would find nothing. Its bound (`stays`, the pooling identity, which I
re-derived and which holds in exact arithmetic) assumes snapshots that hold exact sums.
Rewritten snapshots hold the old scale's rounding. In the port (`exp_guard.py`,
`exp_guard3.py`): the same stream run guarded, tested on every row, and with the guard
dropped every 37 rows (what a load does):

- 76 streams with one value of 1e5 to 1e9, repeated values, a trend, a scale that halves
  every 50 rows: identical events and identical views to the bit, all three ways;
- **6 of 41** streams at 1e14 to 1e100 or with two sizes in a window: different. E.g.
  1e15 in `x` at row 1000: guarded, rebuild at 1200 and nothing more; every row, start
  over at 1205; reloaded, start over at 1221.

So a bank saved and loaded inside that stretch continues differently from one that was
not: rule 5 (b) fails, and so does any checkpointed run against a straight one. With
must 2's fix the guard is not consulted while a rewritten snapshot is in the ring, and
that count is state: **0 of 41** differ.

**Test first** (`window_rebuild.rs`): for the streams of must 2 and one value of 1e15,
a model saved and loaded on every row equals, to the bit and on every output, the model
that was not. `a_guarded_ring_loses_nothing_at_any_edge` never rebuilds its ring (it
counts losses and goes on), so it does not reach this.

**Fix:** `is_guarded()` is false and `guard_by` returns while must 2's count of
rewritten snapshots is above 0. Keep `Guard` out of the state only if the test above
holds; otherwise serialize it.

### 4. A rebuilt snapshot floors the target's variance

`AccSnap::less` rebuilds the target moments with `tm.truncated_into`, which sets a
variance at or under `rounding_floor(terms)` to 0: right for a read, wrong for a
snapshot, whose rounding the later subtraction would have cancelled. The Grams were
moved off the floor for this reason in 65502f4af (`subtract::<false>`); the target was
not. Worst relative error of the window's target variance in the first window after
the value, 20 seeds (`exp_floor.py`):

| size | as built, median / max | kept as subtracted, median / max |
|---|---|---|
| 1e7 | 7.7e-3 / 1.1e-2 | 5.6e-4 / 8.1e-4 |
| 3e7 | 9.6e-2 | 4.8e-3 |
| 6e7 | 0.40 / 0.56 | 1.9e-2 / 3.2e-2 |

That variance is `ar`'s order selection (a discrete outcome), the Gram export's
`target_vars` and `gramfit`'s spread. Replacement:

```rust
// ewcov.rs
pub(crate) fn truncated_into<const READ: bool>(&self, old: &Self, f: f64, /* as now */) {
    ...
    out.var[t] = if READ && var <= crate::window::rounding_floor(terms) { 0.0 } else { var };
}
// gaps/rebase.rs, AccSnap::less
tm.truncated_into::<false>(then, f, &per, |j| Some((wj[j], rows(j))), &mut left);
// every read: ::<true>
```

A unit test beside `a_snapshot_less_an_earlier_one_is_of_the_rows_between`: a snapshot
less an earlier one, then less a later live state, gives the target variance of the
rows between within `rows·ε·before`, for a target whose rebuilt variance is under the
floor.

### 5. The CHANGELOG entry and the docs

Each replacement assumes musts 1 to 4 are built; re-measure the figures on the build.

- **"No other stream changes a bit."** False. A rebuild runs wherever a column's
  variance over all rows, its mean's movement included, passes 2^26 times its variance
  in the window: a level shift of 1e3 or 1e6 spreads (1 rebuild), `x = t` (3 in 300,000
  rows), Cauchy rows (1 at a window of 200, 5 at 50), and, as built, every target that
  holds 0. Replace with: "A stream changes only where a rebuild runs: where a column's
  variance over all its rows so far is 2^26 times its variance inside the window, as
  after a level that moved by some 8,000 of the window's standard deviations or a trend
  that has run that far. The window then reads the same sums to rounding, and later
  rows are rounded at the window's scale."
- **No `Moves:` clause.** The entry moves `ewridge`, `lasso`, `ar`, `vector_ar`,
  `ew_cov` and `ew_class` under a `window_size`. If the release comparison's workload
  has such a spec on a trending or shifted column, CI fails on it. Run
  `scripts/compare_release.py` and end the entry with `Moves:` and the fields it
  reports, or say it reported none.
- **"A windowed row costs 0.2% to 1.5% more instructions."** True only while the guard
  holds. Tests a row in the port: 0.010 on stationary rows; 0.59 to 0.95 on a trend, a
  random walk, a column that holds a value, a 0/1 column, weights that fall from 1 to
  1e-6. There the O(k) test runs on most rows. State both, from a measured case with a
  held column, and see should 2.
- **"by up to 7e-3 at 1e7"** is must 4's floor; after it about 8e-4. And just under the
  start-over mark (3e7 to 6.7e7 spreads) the first window is off by far more than at
  1e7: say "by up to N at 6e7" with the measured N.
- **"from a value of some 1e8 spreads ... The window starts over"** and the how-to's
  "A value some 1e8 times its column's spread empties the window as it leaves": true to
  about 1e14 as built (must 2 (b)).
- **PLAN 981 names `marginal`**; the entry says `marginal` does not do this yet, and
  the branch's PLAN diff adds only 1112 and 1113. 981 stays open, or a numbered task for
  `marginal` is added in this change with the reason it was left.

### 6. The closing run

By the author's own message on bf0bd1c60: the Rust unit and integration tests have not
run on the branch as a whole (the build ran out of memory), clippy and the 2.2.0
comparison are still to do, nine fixtures written on Linux need rewriting on a Mac, and
`garch_figarch` differs on Linux. `budgets.toml` is untouched though every windowed row
gained a test. `scripts/quick.sh --extended`, the lints, `compare_release.py` and the
Budgets run are owed on the final sha.

## Shoulds

1. **The read on the row a value leaves on, and reads between learned rows.**
   `mend_window` runs on a learned row after its read. The leaving row's prediction is
   read from sums with no digits (documented; `ewridge` holds its residual out of σ²),
   and a run of rows of weight 0 or with a null target after the value has left keeps
   reading the un-mended window until the next learned row. Test the loss at the read
   and withhold with a reason. A PLAN task if not built now.
2. **The guard never holds where a column is held.** `stays` reads `left = 0` for a
   held column and fails, so the test runs on every row (0.95 tests a row for a column
   at 3.7; 0.92 for a target at 0 with must 1's run). `moments_stay` and `Acc::stays`
   should skip the columns `worst` skips.
3. **The start-over mark against the yardstick.** At the mark the rebuilt window keeps
   rounding equal to what is left: after must 4 the first window's variance is off by up
   to about 3e-2, which is 0.3 of its standard error at 200 rows, for one window. The
   repository's yardstick calls past 0.1 a correctness matter. A mark four times lower
   (`left <= 4·max(rows,64)·ε·before`) brings it to about 0.1 and starts over from about
   3.5e7 spreads where it is 6.7e7 now. I would take it; it is small either way.
4. **`ByWeight::of`'s `heavier` after a rebuild** divides the weight so far, which
   restarted, by the rows ever learned, which did not. It is clamped at 1, so it can
   only fail to discount. Count rows from the rebuild.
5. **`READ`'s floor is `128ε·B` and the `All` mark `max(rows,64)·ε·B`**: for windows
   under 128 rows a variance can read 0 and still be `Half`. One constant for both.
6. **`All` restarts every target of the spec** where one lost its digits. Defensible
   (one `weight_sum` a spec); for a multi-target `ewridge` a per-target restart loses
   less. Note it in the model's docs.
7. **Rule 5 (b) on a 2.2.0 state.** The entry says such a state "is rebuilt on its next
   learned row". No test loads one. A `v<N>` fixture need not exist for it: build the
   state on the branch with `mend_window` skipped, save, load, and hold that it rebuilds
   and then continues to the bit of the straight run.
8. **A task for the exact form** (CLAUDE.md, "What is left out ... becomes a task").
   Every loss here comes from adding ordinary rows to sums that hold a wild one. A ring
   whose snapshots each stand on their own origin (a new origin opened at the row whose
   deviation is 2^26 of the window's, the closed span kept as the snapshot the ring
   already holds) never adds the two together: no `Half`, no `All`, no proof of
   movement, no row lost. Its cost is a pooled read over the origins in the window. It
   is a rewrite of the window, not of this fix, and should be measured.

## The brief's questions

1. **The condition.** The 2^26 mark, the `All` mark and `ByWeight` are right for one
   column that moves: 0 rebuilds and 0 start-overs in 300,000 rows of normal, t(2) and
   lognormal-weighted rows, weights of 1e-100 or 1e100, 1 falling to 1e-6 and back, one
   row of weight 1e12, units of 1e-9 and 1e9, a level of 1e12, `closed="both"`, windows
   of 10 and 20; a rebuild and no start-over for Cauchy rows, a trend and a level shift
   to 1e6 spreads; one true start-over at a shift of 1e8 spreads and up, where the digits
   are gone in mean form. It fails on a column at 0 (must 1), on a second size (must 2a)
   and past 1e14 (must 2b). `max(rows, 64)` and `SHORT = 16` are a rounding bound's
   constant and a cost cut-over, not row counts standing in for a condition. Not
   exercised: a gap under `gap_cap` with a decay, late labels beyond the emulation of a
   forgotten run, groups (each group is its own model; nothing in the rebuild is
   shared), warm rows.
2. **Exactness.** From the second window after one value: exact to about 1e-15 at every
   size. First window: the rounding the co-windowed rows took, `~8ε·before/left` (1e-3 at
   1e7 to 3e-2 at 6e7 for a feature; ten times that for the target until must 4).
   Chunk invariance: the rebuild runs per learned row from state alone, so a chunk
   boundary cannot move it; the guard is the one thing that is not state (must 3).
   Out-of-sample: the mend is after the read and before the learn; nothing of the row's
   target reaches its own prediction. Shards and merges: `forget` on a merge takes the
   runs away, which is must 1's second route. Not checked on Rust.
3. **State.** 981 as built adds no serialized field (the guard is skipped; a start-over
   reuses `emptied`), no schema change, and moves no `rheon-core` fixture; the
   `rheon-polars` fixture changes in the diff are 906's and `center`'s. Tier (b): no
   definition changed, and a 2.2.0 state rebuilds on its next learned row (should 7).
   The musts add `16·targets + 8·(k + targets) + 16` bytes a windowed model (a target's
   run, the rebuilt-from scale, its count, the run's tracking row), nothing a snapshot,
   so nothing that grows with the window; schema 77, fixtures regenerated, no loader.
   No real alternative needs the owner.
4. **Cost.** A test is O(k) and runs on about 1% of stationary rows, most rows where a
   column is held or trending. A rebuild is one pass over the ring, O(window · k²), at
   most about once a window for one column (the author's 3.8× a row for `ewridge` at
   k = 2 with a wild value in every window of 200). As built a target at 0 rewrites up
   to 0.36 snapshots a row; with must 1, none. With must 2 the test runs on every row
   for one window after a rebuild.
5. **Rule 8.** A rebuild stands the weight and Kish's sum on the window's own
   (`q_lo` 0), so `weight_sum`, the `min_weight` gate and Kish's size are the window's
   before and after; a start-over counts from 0, and the fit is of those rows. Right,
   except that must 1's start-over reports 1 where 199 sound rows are in the window, and
   must 2's rebuilt windows report full weight over sums of rounding.
6. **Tests.** `a_wild_value_is_forgotten_three_windows_on` fails on old code and is
   sound, but compares with the clean stream from three windows on, so it sees neither
   the first window nor a second size. `a_target_that_goes_quiet_keeps_its_window` tests
   4.0 only. No test runs both sides of the `All` mark end to end, a second value, a
   size past 1e14, a late label, a save and load across a rebuild, or a loaded 2.2.0
   state. The unit tests in `window/rebase/tests.rs` are thorough on `loss`, `ByWeight`
   and the guard without a rebuild; their oracle (`direct`, sums of the rows) shares no
   arithmetic with the subtraction.
7. **Merge with `wave-2026-12-23-4`** (`git merge-tree`, base 419b251a5; the wave is 662
   commits on).
   - Textual conflicts in this half's files: `CHANGELOG.md`, three places, each a list
     both sides added to (*Changed*: 906's entry beside 907's; *Fixed*: 981's entry
     beside the wave's; *Performance*: 906's two beside the wave's two): keep both
     sides, the wave's first. `docs/records/PLAN.md`, one place, both sides' new tasks:
     keep both (1110, 1112, 1113 beside the wave's 1107 to 1135; the wave has no 1110). `rls.rs` and `spec/pinned.rs` conflict too; they are the other half's.
   - Auto-merged, read for meaning: `window.rs` (the wave adds a test-only `KEPT`
     counter and `shadow_tests`; the branch's `guard` field is already in
     `WindowShadow::new`'s literal, and no wave file builds a `Snapshots` literal);
     `own_size.rs` (the wave rewrites `after`/`after_late` as quotients past the half;
     the branch's `set_own_sizes` after a rebuild writes sizes and calls neither);
     `ewridge.rs`, `ewcov.rs`, `ewcov/diag.rs`, `gaps.rs`, `ewclass.rs` (the wave adds
     test modules and two one-line edits); `lasso.rs` (the wave changes about 100
     lines of the window fit: the branch's `mend_window` call sits in `step`, and
     `lasso/window_fit_tests.rs` must be run on the merge). `SCHEMA_VERSION` is 76 on
     both; the musts make it 77 on the merge. The wave's `gaps/bytes_tests.rs` and
     `ewridge/window_bytes_tests.rs` pin byte counts: 981 as built changes none; must
     1's run adds 16 bytes a target to the live `Acc`, so those pins move with it.
   - `cargo test --no-run` after the merge, as after every one.

## Not checked

- Anything on compiled Rust: every number here is the port's or 2.2.0's.
- `ew_class`, `ew_cov` (dense and diag), `lasso`, `ar`, `vector_ar` end to end: their
  `mend_window`s were read, and share `worst` and the ring; only `ewridge`'s path with
  one target was ported. `ew_class`'s per-class sums at a class with no rows are the
  same shape as a column at 0 and should get must 1's test.
- A decay with a window, Kish pairs through a rebuild, `absorb_late` and thinning
  (`every` > 1) through a rebuild, `label_clock`, groups, warm rows, shards and merges.
- The instruction counts, memory, and the budgets.
- The other half of the branch.

## Files

All in `/Users/hgilde/rheon/.claude/coord/fable-981-review/`: `port.py` (the port; the
review's proposals are flags, off by default: `fix_runs`, `fix_snap`, `carry`,
`fix_proof`), `port_asbuilt_backup.py`, `exp_wild.py`, `exp_floor.py`, `exp_ordinary.py`
(`ord_a.txt` to `ord_d.txt`), `dbg_zero.py`, `exp_fix.py`, `exp_quiet.py`,
`exp_guard.py` (`guard.txt`), `exp_guard2.py`, `exp_guard3.py`, `dbg_guard.py`,
`exp_big.py`, `exp_carry.py` (`carry_a2.txt`, `carry_b2.txt`), `repro_min.py`,
`rel220.py`, `rel220_port.py`, `rel220_min.py` (the last three run on the 2.2.0 wheel).
`new/`, `old/`, `wave/` are `git archive` exports and `merged_CHANGELOG.md` the trial
merge's file; nothing in the repository was changed.
