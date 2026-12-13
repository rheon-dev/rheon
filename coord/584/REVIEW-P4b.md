# REVIEW P4b: rheon-polars' bars and refresh (`rp.stream.bars`, `rp.stream.refresh_time`)

Read at `rheon/main` 3d174eac1: `crates/rheon-polars/src/bars.rs` and `bars/tests.rs` whole,
`crates/rheon-core/src/bars.rs` and `exact.rs` whole (M22's and M9's, read for the load path), `refresh.rs`'s
non-test code whole and every changed test hunk, `refresh/held.rs`'s diff, `age.rs`, `refresh/age_tests.rs`, the
Python surface (`python/rheon/polars/stream.py:486-1474`), the binding (`crates/rheon-py/src/lib.rs:1085-1215`,
`:2162-2262`), `tests/test_stream_bars.py` whole, the bars and refresh parts of `tests/test_step_back_policy.py`
and `tests/test_stream_carry.py`, the bars fixtures' cases and form checks, `docs/records/BARS-DESIGN.md`, the
CHANGELOG entries and the FEATURES rows. No build was run: every finding is from the code, and where a number
or a Polars behaviour decides it, from a script in `.claude/coord/584/P4b-evidence/` (Polars 2.0.0, each with
its output saved beside it). Two of them, `aggregates_call_text.py` and `call_errors.py`, run the package's own
pure-Python parser with the native module stubbed, and read it from a worktree at 3d174eac1 under
`.claude/coord/584/wt-P4b`, removed since: add it again to rerun them.

## Verdict

The crossing rule, its exact arithmetic, the limited feed, the cuts and the refresh grid with ages are sound,
and each is held to an oracle that shares no arithmetic with it. The defects are at the edges of the bars
operator, which was built in one day (2026-11-23) and has not had a review round: the check that a state was
saved by the same call does not read the aggregations at all, so an edited aggregate resumes into the old one's
open bar; `nan_min` and `nan_max` are accepted and computed as `min` and `max`; a row of weight 0 moves the clock
the order check reads, which hard rule 9 forbids and the bank does not do; and a `UInt64` group key past 2^63
fails at the first bar. On the 537 lens, `refresh_time` has no bound of any kind on its state, where bars has two
caps and a monotone close. M9's pointer is confirmed: one load path, two fields, and beside the unchecked exact
sums the same load skips the checks the 2026-11-23 review gave `refresh_time`'s clocks. Nothing here needs the
user.

Counts: BUG 10, PRINCIPLE 6, TEST 3, DOC 2, USER 0.

## Findings

### P4b-1 (BUG) A state saved by another call's aggregates loads: the check reads no aggregation

`python/rheon/polars/stream.py:1003`, `:1018-1020`, `:1362`; `crates/rheon-polars/src/bars.rs:833-835`, `:224-242`,
`:849-857`.

`_bar_aggregates` replaces each aggregation by a column reference before it writes the aggregate's text, so
`call["aggregates"]` holds only the arithmetic around the aggregations. `open=pl.col("bid").first()`,
`pl.col("ask").first()`, `.last()` and `.max()` all write `open=["col","_rp_bars_agg0"]`
(`P4b-evidence/aggregates_call_text.out`, run through the package's own parser). The Rust side compares the
aggregations themselves only when the call carries no text (`!b.call.contains_key("aggregates")`), and Python
always sends one, so that comparison never runs. An aggregation over an expression is not caught by it either:
`(price*size).sum()` and `(price*size*2).sum()` are both `{"kind":"sum","column":"_rp_bars_in0"}`, and the
input's expression is in neither the config nor the text.

Failure: day 1 runs `open=pl.col("bid").first(), high=pl.col("bid").max()` with `save_state`; day 2 the call is
edited to `pl.col("ask")` and resumed. It loads. Each group's first bar of day 2 reports the bid that opened it
on day 1 as `open`, and a `high` that is the maximum over bids and asks. An edit of the kind alone (`first` to
`last`) is refused, but as "the state is damaged ... Load an undamaged copy", by `Acc::fits`.

The docstring says a state "must have been saved by the same call", and the design that a load is refused,
naming the setting, when the aggregates differ. Fix: write each aggregate's text from the tree before the
replacement (the kind and the input's own tree), and compare `aggregates` in Rust whatever the text says, so the
difference is named as "the aggregates". Test: one refusal each for an edited kind, input column and input
expression.

### P4b-2 (BUG) `nan_min` and `nan_max` are accepted and computed as `min` and `max`

`python/rheon/polars/stream.py:972-974`.

Polars serializes `pl.col("x").nan_max()` as `{"Agg": {"Max": {"input": ..., "propagate_nans": true}}}`
(`P4b-evidence/agg_serialized.out`). The walk takes `body["input"]` and drops the rest of the body, so the
aggregate becomes kind `max` (`aggregates_call_text.out`, the `nan_max` row). Over a bar holding `[NaN, 1.0]`
Polars' `nan_max` gives NaN and the bar gives 1.0, with nothing said. `first(ignore_nulls=True)` is safe only
because Polars happens to name it `FirstNonNull`.

Fix: the accumulator already keeps `nan`, so take `propagate_nans` as a flag on `Min` and `Max` and give NaN
when it is set and a NaN was seen; and refuse any key of an aggregation's body the walk does not read, so the
next option Polars adds is refused by name instead of dropped. Test against Polars' `group_by` with NaNs.

### P4b-3 (BUG) A row of weight 0 moves the clock the order check reads (hard rule 9)

`crates/rheon-polars/src/bars.rs:338-339`, `:1117-1139`, `:949-953`; `tests/test_step_back_policy.py:986-1021`
against `:369-411`.

`Group::last_clock` is set by every row, weight 0 included, and a row of positive weight is checked against
it. On `t = 10 (w=1), 15 (w=0), 12 (w=1)` the third row is refused under `on_step_back="error"` and silently
dropped under `"skip"` (`P4b-evidence/zero_weight_order_clock.txt`). The bank accepts it: its own test says
"t=15 (w=0, does NOT advance clock!) -> t=12 (w=1, valid because 12 >= 10!)". Rule 9 lists "a step-back or
session rule" among the clocks a zero-weight row counts in none of. The bars test in the same file holds the
opposite: its oracle `_drop_stale` reads no weight, and its "3 stale rows" include `t=4`, stale only against a
weight-0 row at `t=5`.

So the docstring's "the stream behaves as if the row were not there" fails under `"skip"`: the bars with the
weight-0 rows deleted hold a row the bars with them do not. The design's reason, "an input out of order is
refused whatever its weights", does not need a second clock: a weight-0 row can be checked against the last
row of positive weight, as the bank checks it, without moving anything.

Fix: drop `last_clock`; check every row against `time_last` alone, a weight-0 row included (refused or skipped
if behind it, otherwise ignored). The bars state is version 1 and unreleased, so the fixtures are regenerated.
Correct the bars case of `test_step_back_policy.py` to the bank's rule and add the three-row case above.

### P4b-4 (BUG) A `UInt64` group key past 2^63 fails at its first bar

`crates/rheon-polars/src/bars.rs:1337-1341`; accepted at `:449-454`.

The group column is written back from the keys' text by `strict_cast(Int64)` then `strict_cast(d)`. A `UInt64`
key above `i64::MAX` does not parse as an `Int64`, so the first bar of that group ends the run with Polars'
"conversion from `str` to `i64` failed" (`P4b-evidence/uint64_group_key.out`; the direct cast to `UInt64` works,
as it does for every narrower integer). Half of all `pl.col("sym").hash()` values are such keys (0.508 measured).

Fix: `s.strict_cast(d)` directly. Test: a `UInt64` group holding `2^64 − 1`, and a negative `Int8`.

### P4b-5 (BUG) An aggregated column whose type changes between runs resumes to nulls, or to "damaged"

`crates/rheon-polars/src/bars.rs:224-242`, `:256-264`, `:1567-1607`.

`Acc::fits` checks the class only for a sum. `First`, `Last`, `Min` and `Max` hold a `Val` of the saved
column's class and load under any. Resume a state whose `price` was `Int64` on a `Float64` `price` (schema
drift between two days' files): the open bar's `Min { best: Some(I(100)) }` compares `Equal` with every new
`Val::F` (`cmp`'s catch-all), so it never moves, and `physical` writes a `Val::I` into a float column as null.
The first bar after the resume has null `open`, `low` and `high`. A sum's change of class is refused, but as
"the state is damaged".

First principles: the state means what it says only on the columns it was read from. Fix: `fits` holds each
held `Val` to the column's class, and a mismatch is refused as another call's ("aggregate `low` read an integer
column when the state was saved, and reads a float one now"), not as damage.

### P4b-6 (BUG) M9-11 settled: one load path, two unchecked exact sums, and three more unchecked fields

`crates/rheon-core/src/exact.rs:75-79`, `:173-193`; `crates/rheon-core/src/bars.rs:84-88`, `:103-116`;
`crates/rheon-polars/src/bars.rs:776`, `:849-864`.

`Expansion` is held by two fields only, both in a bars state: `Group.crossing` (`Running::Exact`) and
`Acc::SumFloat.exact`. Both reach memory by one path, `Bars::load_bytes` (`rp.stream.bars(load_state=)`; a
checkpoint hands the stage's bytes to the same call and decodes nothing itself). Both deserialize through the
derived transparent `Vec<f64>`; `Expansion::from_parts` is called by tests alone. Confirmed with a port of
`grow`, `round` and `canonicalize` (`P4b-evidence/expansion_nan.out`): a list holding a NaN or an infinity
grows by one part each pass of `canonicalize` and indexes `tops[41]` on the next row with a quantity, a panic
(`PanicException` in Python) where the load should have said "damaged". A finite list out of canonical form is
read as another value: `[2.0, 1.0]` is 3 but compares as 1, and `[-5.0, 1.0]` passes `Crossing::from_parts`'
sign check as a remainder of at least 0.

The same loop leaves three more things unchecked, each reachable only through a sealed file:
- `g.crossing.kind` is never compared with the call's. `from_parts(cfg.kind, running)` checks the running
  quantity's form, and `step` then dispatches on the file's kind, so a file whose crossing says `imbalance`
  runs the reset rule under a `"sum"` call.
- `rows > 0` with `time_last` absent passes (`(rows == 0) == time_open.is_none()` is the only tie) and panics
  at `expect("a bar holds a row")` in `cut` and `finish`.
- The three instants are not held to the clock's kind or to finite numbers. This is the defect the 2026-11-23
  review fixed for `refresh_time`'s `last_time` (REFRESH-2, `refresh.rs:768-782`): a NaN `time_last` is below
  no later clock, so no step back is ever seen.

Fix: `#[serde(try_from = "Vec<f64>")]` on `Expansion` through `from_parts`, and the same on `Crossing` through
its own; in `load_bytes`, hold `crossing.kind() == cfg.kind`, the running quantity to `RUNNING_PARTS`,
`rows > 0` to `time_last.is_some()`, and each instant to `clock_kind` and to a finite number. One test per
refusal, each on a resealed file, as `damaged_step_back_state_and_policy_mismatch_are_refused` does.

### P4b-7 (PRINCIPLE, 537) `refresh_time`'s state has no bound: not a group's bytes, not the groups'

`crates/rheon-polars/src/refresh.rs:180-182`, `:1203-1208`, `:203`; `python/rheon/polars/stream.py:528-543`.

Every group's grids, last clock and skip count stay for the life of the stream, and the docstring's own
example of a group is "a trading day". Nothing is checked at the call or as it runs, and nothing closes a
group. A group's bytes are fixed by the call (`P4b-evidence/refresh_state_bytes.out`, from the struct layouts):
284 B at three series, 45 KB under `pairs` at 30, 515 KB at 100 (twice the 256 KB every other per-group state
is held to) and 13 MB at 500. A year of days at 100 series under `pairs` is 123 MiB of state, saved whole at
each run; ten years 1.2 GiB. `refresh.groups`' scaling cell records the growth as linear in groups.

Bars answered the same question the same day: bytes fixed by the call are checked when the query is built,
the groups together are capped with a notice at half, and a monotone key closes what it has passed. Fix: give
`refresh_time` the same three (`max_state_bytes`, `max_total_bytes`, `group_close="monotone"`), with bars'
defaults, which refuse nothing that is reasonable today (1 GiB is 3.7 million groups of three series). While
there: the pair loop scans all `m(m−1)/2` pairs a row where a tick touches `m − 1` (`refresh.rs:1218-1232`);
index the pairs by series.

### P4b-8 (PRINCIPLE) A state saved under `on_step_back="error"` is refused under `"skip"`, which blocks the recovery the option is for

`crates/rheon-polars/src/bars.rs:812-826`; `crates/rheon-polars/src/refresh.rs:725-733`;
`tests/test_step_back_policy.py:1160-1193`.

The policy shapes nothing in the state but the skip counts. A run under `"error"` that reaches its end skipped
nothing, so continuing it under `"skip"` gives exactly what one run under `"skip"` gives. The case the option
exists for is the one refused: day N fails on a late row, and the user reruns day N from day N−1's state with
`on_step_back="skip"`. The answer is "Give on_step_back = "error", as the state was saved, or leave out
load_state to start over", so the only way forward is to rebuild the whole history.

A load should refuse what would make the continued state mean something else, and nothing more. Fix: load
either way; keep the counts a `"skip"` state holds when it continues under `"error"`. The same refusal is in
`with_windows` and `merge` (pointer for P2 and P4a).

### P4b-9 (PRINCIPLE) A bar cut short is stamped before it could be known

`crates/rheon-polars/src/bars.rs:1316-1325`; `python/rheon/polars/stream.py:1230-1235`;
`docs/records/BARS-DESIGN.md:643-646`.

The docstring's reason for `time_close` is that it is "when the bar becomes known", so a consumer at
`time_close` reads nothing ahead. That holds for a complete bar. A cut bar's `time_close` is its last row's
clock, and it is known only at the row that cut it: `gap_cap` later, at the next session's first row, at
another group's row under a monotone close. That row's clock is in no output column. Merged with another
stream by `time_close` (`rp.stream.merge` takes it: the bars are in clock order within a group), a cut bar
lands before the gap has elapsed, carrying `complete = false`, which says no row came for `gap_cap` after it.

The build's choice (every value in the bar is from rows at or before its last) is right for the values and
wrong for the bar's existence. Fix: add the clock of the row the bar was emitted at (equal to `time_close` on
a complete bar, the cutting row's on a cut one, null under `final`), and have the docstring name it as the
clock to join on; or, at the least, correct the note, which today claims the property for every bar.

### P4b-10 (BUG) `min` and `max` part from Polars on the sign of zero

`crates/rheon-polars/src/bars.rs:258`, `:274`, `:283`.

`partial_cmp` reads `0.0` and `-0.0` as equal, so the first one seen stays. Polars orders `-0.0` below `0.0`:
over `[0.0, -0.0]` its `min` is `-0.0` and the bar's is `0.0`; over `[-0.0, 0.0]` its `max` is `0.0` and the
bar's `-0.0` (`P4b-evidence/polars_agg_semantics.out`). The design claims the two "to the bit". Fix:
`total_cmp` on the values that are not NaN. Test with both orders.

### P4b-11 (BUG) A float sum at or past 2^1020 is infinite where Polars' and `fsum`'s is finite

`crates/rheon-polars/src/bars.rs:310-312`, `:1646-1647`; `crates/rheon-core/src/exact.rs:246-253`.

`add_checked` refuses once `|sum| + |x| >= 2^1020` (1.12e307), and the accumulator then reports its sign as
an infinity and reads no later value. A bar holding the single value `1.5e307` sums to `inf`; Polars and
`math.fsum` give `1.5e307`. `[1e307, 1e307, -1e307, -1e307]` gives `inf` against 0. After the flag a later
`-inf` gives `-inf` where Polars gives NaN. The inputs are far from any data, but the docstring promises
Polars' answer and `fsum`'s rounding without a bound, and neither side of the threshold has a test above
`exact.rs`'s own.

Fix: past the bound, go on in one plain double (which is what Polars does and is finite when Polars' is), and
say so in the docstring. Test both sides of 2^1020 against Polars, and freeze the form in a fixture.

### P4b-12 (BUG) An `Int128` quantity past `Int64` adds 0 with nothing said

`crates/rheon-polars/src/bars.rs:465-476`, `:1717-1718`.

`numeric` accepts every numeric dtype, and `Quantity::read` casts an integer column to `Int64` without the
check, so a value past it becomes null, and a null quantity adds 0 (`P4b-evidence/int128_quantity.out`). The
clock and the aggregates refuse an `Int128` by name. Fix: refuse it for the quantity the same way.

### P4b-13 (BUG) `bars` makes neither of the two source checks `refresh_time` was given on 2026-11-23

`python/rheon/polars/stream.py:1398-1474` against `:827`, `:860`, `:894-908`.

REFRESH-2 found that `refresh_time` "said nothing of a single-use Python source gone spent" and fixed it.
`bars`, built the same day, has the order warning and not this one: a second `collect` of a bars plan over
`pl.scan_arrow_c_stream` returns no bars and no `ConsumedSourceWarning`. Fix: the same block, and the same
test (`test_refresh_time_checks_its_plan_as_a_bank_does`).

### P4b-14 (PRINCIPLE) `carry` means two things on an incomplete bar

`crates/rheon-polars/src/bars.rs:1306`, `:1322` against `:1235`, `:1242`.

A bar cut short reports `carry = 0.0` (the remainder is reset first and never shown). A bar emitted by
`final=True` reports the open remainder (4.0 in `test_final_emits_the_open_bars_and_saves_none_open`), which
is then reset too. By the docstring ("the remainder carried into the next bar") both are 0; by what is useful
both are the running quantity the bar ended with. Fix: one meaning for both. The second is the better one,
since it tells a reader how far along the cut bar was and is otherwise lost; document it as the quantity past
the last multiple at the bar's end, which a complete bar carries on and a cut one drops.

### P4b-15 (PRINCIPLE, 537) Bars' bound leaves four things outside it, and its skip counts are written and never read

`crates/rheon-polars/src/bars.rs:395-400`, `:588-601`, `:889-892`, `:962-965`, `:1086`;
`crates/rheon-py/src/lib.rs:2182-2262`.

- `skipped_step_back` is kept beside the groups "so `group_bytes` is unchanged": up to `56 + key` bytes a
  group that no cap counts. A `u64` in `Group` is 8 bytes inside the cap.
- `skipped_groups_run` holds the key of every group that skipped a row in this run. Under a monotone close it
  outlives the groups, so it grows with the stream. The notice needs only a count: flag the group's first skip
  of the run.
- A loaded state is held to neither cap (the caps are not part of the call's check, rightly), so a state
  saved under a larger `max_total_bytes` runs past the smaller one until a new group appears. Check on load,
  with the refusal `admit` gives.
- `max_state_bytes` has no ceiling, where the design says it "means what it means on a spec ... at most 64
  MiB", and a group's key may fill it.
- The persisted counts have no reader. `PyBars` and `PyRefreshTime` expose neither
  `total_skipped_step_back` nor the per-group list (tests alone call them); Python sees the one notice a run.
  A monotone close also drops a closed group's count (`:1086`), so the "total persisted" is not a total. Either
  give the counts a reader or keep only what the notice needs; state that nothing reads should not be in a
  file whose layout is frozen at release.

### P4b-16 (PRINCIPLE) `final=True` emits integer groups in the order of their text

`crates/rheon-polars/src/bars.rs:1222-1223`.

`keys.sort()` is `GroupKey`'s derived order, which is the text's: group 10 before group 9, and −5 before −9.
`key_cmp` exists because that order is wrong for an integer column, and the monotone close uses it. Fix: sort
by `key_cmp(.., integer)` here too, and say the order in the docstring, which is silent on it.

### P4b-17 (TEST) The cuts are held on five-row frames only, and never under a slice

`tests/test_stream_bars.py:372-417`, `:287-312`, `:319-344`; `crates/rheon-polars/src/bars/tests.rs:179-192`.

The design promised the Polars construction for the cuts ("a session, a gap cut or a reset adds the stretch's
index to the group keys"). The tests have it for the crossing rule and not for one cut: `gap_cap`,
`max_span`, `session` and the restart are each a hand-written frame of five or six rows, ungrouped, with no
weight. Missing, each on a realistic seeded stream against `group_by` with the stretch's index in the keys:
every cut with groups; cuts with rows of weight 0 (the property test of weight 0 sets no clock option, so "it
cannot end a gap or start a session" is untested end to end); `partial="drop"` with the bar indices; and the
design's own special case, a `.head(n)` that ends between a cut and its row, resumed, at every `n`. The last
is held only by calling `cut` twice in a unit test.

### P4b-18 (TEST) Refusals, bounds and group types the build owed and did not test

`crates/rheon-polars/src/bars.rs:1184-1186`, `:1406-1414`, `:449-454`, `:1337-1341`;
`docs/records/BARS-DESIGN.md:615-620`.

No test above `rheon-core` reaches: the refusal of 2^53 thresholds in one row (its message is never produced
in a test); a threshold on each side of 1e100, and a count threshold on each side of 2^53 and of a whole
number (`check_threshold` has no test in the crate `cargo mutants` sees); "one row of a million thresholds"
and "a stream whose quantities are all 0", both listed as owed; a quantity on each side of 1e100. No test
anywhere uses a `Categorical` or a `Date` group, a null group key, an integer key of two digits under
`final=True`, or a `UInt64` key (P4b-4 would have failed it): every bars test groups by a `String` or the
days 1 and 2.

### P4b-19 (TEST) No scaling cell holds a bars state flat in the stream's length

`crates/rheon-bench/src/scaling.rs:429-436`.

`merge` and `refresh_time` each have `*.groups` and `*.history` cells. Bars has two instruction cases and one
resident-memory case, and `BARS-DESIGN.md:699-710` reports that case's peak is not flat (56, 98, 136 MiB at
1M, 3M, 5M rows), attributes it to the parquet scan and leaves it untraced. A `bars.history` cell (state bytes
constant in rows) and `bars.groups` (linear) would hold the claim the design makes by argument.

### P4b-20 (DOC) Bars has no guide, and three guides are silent on what this part added

`docs/FEATURES.md:179`; `docs/README.md:238`; `docs/how-to/bound-memory.md`;
`docs/how-to/align-series-that-tick-at-their-own-times.md`.

- The FEATURES row sends a reader of `rp.stream.bars` to `WINDOWS.md`, which does not contain the word. Bars
  is the only stream operator without a how-to (the recipe the design already has, dollar bars into a bank
  and VPIN over them, is one).
- `bound-memory.md` names neither `max_total_bytes` nor that `refresh_time` has no cap.
- The align how-to does not mention `age=True`; the merge how-to got its staleness example.
- `docs/README.md` files `BARS-DESIGN.md` as "written before any code ... Design only"; its own status line
  says built.

### P4b-21 (DOC) Six statements that are not what the code does

- `CHANGELOG.md:541-542`: "one summary `ReadinessWarning` per chunk". For `bars` and `refresh_time` it is one
  a run (`stream.py:1462`, `:890`), as their docstrings say.
- `stream.py:601-607` and `:661-664` (`refresh_time`'s `load_state` and Raises): the state must also match
  `on_step_back` (until P4b-8 lands).
- `stream.py:1160-1163`: "what Polars' `group_by` gives ... dtype and nulls included" and "rounded once". An
  integer sum past its dtype is refused where Polars wraps (a better answer, but the Raises list omits it); a
  temporal sum is refused where Polars 2 gives one; a `Float32` sum is rounded twice
  (`BARS-DESIGN.md:650-652` says so, the docstring does not).
- `stream.py:1230-1233`: P4b-9's note.
- An aggregate named as the `group` column, and an aggregation over a column the frame lacks, fail with
  Polars' duplicate-name and column errors from inside the plan, not with a sentence of this library
  (`stream.py:959`, `:996-997` check neither).
- `BARS-DESIGN.md:243`, `:308` say 27 parts, `:621`, `:730` say 28; `parts_below(334)` is 27 (M9-18 has
  `exact.rs`'s copy).

## Checked and found sound

- The crossing rule over frames: a row of positive weight is cut for, then added, then closes at most one
  bar; `time_open`, `rows`, `session` and `time_last` move only on such a row; one lookup a row.
- The limited feed: a cut and its row are the only two bars one row gives, the limit is tested between them,
  `cut` is idempotent, and a row not consumed is read again to the same state. I first read the monotone close
  as able to pass the limit (Polars does not trim a source that overshoots `n_rows`,
  `P4b-evidence/io_source_slice.out`); it cannot, since under a monotone close exactly one group is open.
- The Python source's slice and filter order: `n_rows` counts bars before the predicate, which is what Polars
  asks of a source (`head(3).filter` pushes both, `filter.head` pushes the filter alone; same evidence file).
- The docstring's example, by hand: three bars, `(1,3,4,3,8.0)` the second, the open bar of 8 kept.
- `span_past` on each pair of clock kinds, exact through `Expansion` for a mixed pair; a restart at exactly
  `restart_after_step_back` is not one; `gap_cap` and `max_span` cut past the setting and not at it.
- The aggregates against Polars 2.0.0's `group_by` (`polars_agg_semantics.out`): NaN skipped by `min` and
  `max` unless alone, null `first` and `last`, an all-null sum of 0, `inf − inf` and NaN sums, the sum dtypes
  (`Int8`/`16`, `UInt8`/`16` to `Int64`, Boolean to `UInt32`), `count` and `len` in `UInt32`.
- The integer quantity's two doubles (exact for `|v| < 2^64`), the negative test on their sum, the bound
  `R < 2e100 < 2^334` under a constant and a column threshold, and `RUNNING_PARTS = 27`.
- `group_bytes` against the structs; the cap at the call, at a group's first row with its key, the notice at
  half; the monotone close's subtraction.
- The envelope and checksum on both states; `refresh_time`'s loader of versions 1 and 2; the fixtures' form
  checks (`state_fixtures_extra/mod.rs:968-1014`, `:653-672`) decode each file and hold the forms non-empty.
- `refresh_time`: Definition 1 with ties by row order; a tick with no usable value moves the clock and not
  the series; the docstring's example by hand (two points, 0.75 each); `fits` under `age`; the held points
  carry their clocks; the limited scan holds only the last row's points.
- Ages: Polars' own subtraction in the clock's dtype, held in Python against `join_asof` over nine clock
  dtypes with exact dtype equality, so the two copies of Polars agree on each; a state resumed on a coarser
  unit floors.
- Hard rule 2 (a bar holds rows at or before its close), 3 (every decision a function of the rows before it;
  tested at chunk sizes from 1 with the state's bytes), 5 (bars is a new kind at version 1 with four fixtures;
  `refresh_time`'s additions are absent when unused), 6 (no `unsafe`, no libm value in either state).
- Lens 6: no fixed row count in the part. Lens 7 for bars: named in P4b-15; for `refresh_time`: P4b-7.
- No plan, task or record reference in either docstring or in any error message read.

## Pointers for later parts

- P2, P4a: `with_windows` and `merge` refuse an `on_step_back` that differs from the state's, as P4b-8.
- P4a, M22: whether any other stream operator keeps a clock of rows of any weight, as bars' `last_clock`
  (P4b-3); the bank's rule is the test at `tests/test_step_back_policy.py:369-411`.
- P6: a source's `save_state` is reached only when the generator runs to its end; under `filter(...).head(n)`
  Polars pushes no slice and may stop pulling, so whether the state is then saved depends on the engine.
- X3: `refresh_time` (P4b-7) and bars' leftovers (P4b-15). X4: P4b-20.
- X5: `bar_forge` is the one third-party oracle for bars; `ml4t-engineer`, `mlfinpy` and `finmlkit` were
  checked once outside the suite (`BARS-DESIGN.md:583-595`).
