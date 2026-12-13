# REVIEW M17: `audit` (rheon/main 3d174eac1 against v2.0.0)

Read in full: `crates/rheon-core/src/audit.rs` (2,410 lines; the 1,022 changed, and the rest for context),
`audit/hll.rs`, `audit/hll_tests.rs`, `audit/hll_mutant_tests.rs`, `audit/tests.rs` (the diff), `audit/hll_tables.rs`
(checked by script, not by eye), `crates/rheon-polars/src/bank/audit.rs`, the audit arms of `stream.rs`,
`stream/{model_cfgs,state_cap,any_model}.rs`, `spec.rs`, `spec/{clock,models}.rs`, `bank/{fields,refusals}.rs`,
`python/rheon/_spec_audit.py`, `ModelBank.audit`'s docstring, the audit half of `polars/_check.py`,
`tests/test_audit_hll.py`, the audit cases of `tests/cases/mod.rs`, both `state_fixtures.rs` form lists, the
`model_contract` audit entries, MODELS/OUTPUTS/CHANGELOG rows, PLAN 509/535/537/538/552/587 and rule 5's exceptions 24
and 25. Nothing was built or run from the tree; the numeric checks are Python under
`.claude/coord/584/M17-evidence/`.

## Verdict

The HyperLogLog++ arithmetic is right: the hash, register and rank are datasketch's, the three estimate regimes are the
paper's, the tables are datasketch's to the bit (checked), and the sliding structure (per-register Pareto frontier, lazy
heap, trim, the read-only `count_excluding` and `entries_after`) is correct on every path I traced, with the atomic cap
check mirroring the commit path exactly. The non-HLL changes (zero-weight rule, the Misra-Gries merge cut, the
`unit_root_t` square-root form, merge refusals) are sound. What is wrong is the clock the windowed sketch is keyed by.
The bank hands the audit the *decayed, per-group* stamp every model's window uses, while the audit's own rule, stated
in its docs and applied to its step, is the clock as fed. So `distinct_window_size` keeps values from before any gap
past `gap_cap`, and `audit(pooled=True)` merges windows whose stamps have different origins (a temporal clock's count
from each group's first row; a row clock's count of each group's own rows). Both are silent, and no test crosses
`gap_cap` or pools a temporal clock. The rest is smaller: a state layout that breaks the crate's own compact-encoding
rule, byte accounting that leaves out the sketch's heap, a cap that switches on only with the sketch, three core-only
edge cases, and docstring sentences the sketch made false.

Counts: BUG 6, PRINCIPLE 5, TEST 1, DOC 2, USER 1.

## Findings

### M17-1 BUG: `distinct_window_size` is measured on the decayed clock, so a gap past `gap_cap` does not empty the window

`crates/rheon-polars/src/stream.rs:4628-4643` (the audit is stepped with `plan.elapsed_step` but handed
`plan.stamp`), `stream.rs:2563-2564` (`stamp: adv.stamp`, the decayed clock),
`crates/rheon-core/src/clock.rs:1354-1359` (`ex.removed += raw - d; Stamp::Raw(c, ex.removed)`),
`crates/rheon-core/src/audit.rs:2161-2180` (`now` is the handed stamp), `audit.rs:1685-1706` (`restart` clears the
clock window), `python/rheon/_spec_audit.py:102-107, 286-291`.

What is wrong: every stamp the stream hands is the row's place on the decayed clock: each step capped at `gap_cap`, a
session change's step replaced by `session_gap`, and the whole clock started over at a reset. That is right for a
model, whose window ages with its decay. An audit decays nothing; its module doc and docstring say it "records the
clock as fed", and review 6 (C-5) already made its *step* the elapsed one for that reason. The sketch's window was wired to
the model clock anyway. `gap_cap` is required with a clock and the how-to tells users to give the audit the models'
clock keywords, so every clocked audit has a cap, usually far below the window.

Failure: float clock, `gap_cap=5`, `distinct_window_size=10`, rows at `t = 0, 1, 2, 3` with `x = 1, 2, 3, 4`, then
`t = 1000` with `x = 5`. The row at 1000 is stamped `Raw(1000, 992)`, decayed clock 8; the four old entries are 8, 7,
6 and 5 units old on that clock, all inside 10. `approx_n_unique_x` reads about 4 on that row, and `bank.audit()`
about 5 after it, where the last 10 clock units hold 0 and 1 values. The same audit's clock table reports
`step_max = 997`. The same holds for `bank.predict` rows, read at the capped step. Two more consequences: (a) a
numeric `session_gap` moves `approx_n_unique_<col>`, against the docstring's "a numeric `session_gap` changes none of
its rows or tables" (`_spec_audit.py:290`); (b) a reset empties the clock-windowed sketch (`restart`, because the
stamps start over) while the row-windowed one keeps its rows, and the docstring says a reset "keeps its counts"
(`:289`). After a session reset whose clock went on forward, the values of the last minutes are gone from a "5m"
window.

First principles: a window over "the last W clock units" of a record of the data is over the clock column's own
values. The core already behaves that way when no stamp is handed (`Place::own` sums the elapsed steps), so the core
and the bank disagree today.

Fix: hand an `audit` the row's raw clock as its stamp (`RowPlan::clock`: absolute `Ns`, `Raw(c, 0)`, `Int(c, 0)`, the
group's row index without a column), not `plan.stamp`; clear the window only at a step back
(`restart_after_step_back`), where the clock itself went back. Add a test with a step past `gap_cap` inside the
window, one with a numeric `session_gap`, and one across each kind of reset.

### M17-2 BUG: `audit(pooled=True)` merges clock windows whose stamps have different origins

`crates/rheon-core/src/audit.rs:1822-1946` (`merge`; `merged_now` at `:1931`),
`crates/rheon-core/src/clock.rs:578-581, 652-655` (a temporal stamp is nanoseconds summed from the stream's first row,
zeroed at a reset), `crates/rheon-polars/src/bank/audit.rs:108-118`, `python/rheon/polars/_bank.py:3042-3049`,
CHANGELOG `:647-649`.

What is wrong: each group is its own stream with its own `ClockState`, so its stamps are its own. `merge` takes the
later of the two last stamps as "now" and drops what has left the window at it. That is the union's window only when
the two groups' stamps are one clock. They are not: (1) on a temporal clock `Stamp::Ns` counts from each group's first
accepted row; (2) with no clock column the stamp is the group's own row index, exactly the case `merge` refuses for
`distinct_window_rows` ("each group counts its own rows with no shared clock") and accepts for
`distinct_window_size`; (3) on any clock, groups that capped different gaps, or one of which was reset, hold
different removed time. The only check is that the two stamps are the same enum variant.

Failure (temporal): `clock` a `Datetime`, `distinct_window_size="5m"`, group `a` fed one row a minute from 09:00 to
10:00, group `b` fed at 09:59 and 10:00. `a`'s last stamp is `Ns(3600 s)`, `b`'s is `Ns(60 s)`. Pooled "now" is 3600
s, `b`'s two entries are 3540 s "old" and dropped. The pooled count is `a`'s last five values; one stream of both
groups holds seven in its last five minutes. Reverse the start times and the group with the newest rows is the one
dropped. Failure (row clock): `distinct_window_size=10.0`, no clock, groups of 1,000 and 50 rows: the pooled count is
the long group's last ten rows alone. Neither raises. The refusal for `distinct_window_rows` even advises "Use
distinct_window_size on a clock column to pool windowed counts across groups".

Also: the merged audit's live entries are not held to `max_state_bytes`, so `Audit::restore(&merged.state())` can
refuse a state `merge` just returned (`has_shape`, `audit.rs:1553-1558`); and `place` is left at `self`'s when the
other side's stamp is the later one (`:1931-1939`).

First principles: two windows pool when their stamps are points on one clock. With the fix of M17-1 (absolute raw
stamps) they are, for every clock column, and the merge as written is then exact; a row clock has no shared clock and
is refused as `distinct_window_rows` is.

Fix: after M17-1, refuse the pooled merge when `on_rows` is set on either side; until then refuse every clock-window
merge on a temporal or row clock. Add a pooled test on a `Datetime` clock with groups that start apart, and one with a
capped gap in one group.

### M17-3 BUG (latent): `AuditHllState` has two skipping fields, and a warned state does not load from the compact encoding

`crates/rheon-core/src/audit.rs:1469-1473` (`over`: `skip_serializing_if = "Option::is_none"`, then `warned`:
`skip_serializing_if = "is_false"`), against the crate-wide rule in `crates/rheon-core/tests/state_encoding.rs:1-20`
("at most one field may skip, and it must be last") and the same note in `gaps.rs:862-867` and `ewcov.rs:362-367`.

What is wrong: with `over = None` and `warned = true`, the state of any group past half of its cap and under it,
`rmp_serde::to_vec` writes `[sketches, true]`. The derived `visit_seq` reads the second element as
`over: Option<u64>`, meets a boolean and fails. Bank files are named, so no file breaks, which is the situation
`state_encoding.rs` was written for. The test named for both encodings (`hll_tests.rs:487-527`) never reaches a
warning, and the one test of a warned state is of the named encoding alone: "`warned = true` must survive named
msgpack round-trip" (`hll_tests.rs:930`). Not run here (no build); the reading is of serde's derive and the crate's
own account of the same failure in `marginal`.

Fix: write both fields always (the struct is itself absent without the sketch, so no pre-sketch byte moves; the three
`audit_hll*` fixtures and `bank_audit_hll` regenerate, all unreleased schema 72). Add the warned and the over forms to
`state_encoding.rs` or to the contract's compact pass.

### M17-4 PRINCIPLE (537): the byte count the cap is held to leaves out the sliding sketch's heap, and a clock entry is 48 bytes, not 40

`crates/rheon-core/src/audit/hll.rs:50-53` (`HLL_ROW_ENTRY_BYTES = 24`, `HLL_CLOCK_ENTRY_BYTES = 40`), `:321-333`
(`Node`, `HeapEntry`), `:378` and `:667-670` (the heap, rebuilt only past `2·max(m, 64)` entries),
`crates/rheon-core/src/audit.rs:292-306` (`hll_fixed_bytes`: `8 << p` a sliding column).

What is wrong: `max_state_bytes` is documented as the memory a group's state may hold. A sliding column is counted as
8 bytes a register (heads and tails) plus 24 or 40 an entry. Not counted: the lazy min-heap, up to `2m + 1` entries of
16 bytes (`u64` stamp) or 48 bytes (`Stamp`, which holds an `i128`, so 32 bytes at 16-byte alignment, plus the
register), that is up to 32 or 96 bytes a register against the 8 counted; the node `Vec`'s spare capacity and free
list. And `Node<Stamp>` is 32 + 4 + 4 + 1 padded to 48, so the clock entry constant is a fifth short. At `p = 12` on a
clock window the heap alone may hold 393 KB beside a 256 KB cap. The sizes are from the layout rules, not measured;
nothing in the tests pins them. Smaller, same lens: `Digest::has_shape` (`audit.rs:1015-1024`) bounds no length of
`centroids`, so a file may load any number of them.

First principles: a cap on bytes counts the bytes held, or says what it leaves out. The heap is bounded by the shape,
so it belongs in the fixed part.

Fix: add the heap's bound to `hll_fixed_bytes`, set the entry constants from `size_of::<Node<_>>()`, and pin both in a
test (`assert_eq!(size_of::<Node<Stamp>>() as u64, HLL_CLOCK_ENTRY_BYTES)`); bound `centroids.len()` in `has_shape`.
Each raises the count, so M17-13's reach numbers get worse; bring the two together.

### M17-5 PRINCIPLE: the state cap applies to the whole audit only once the sketch is on, so adding 256 bytes a column refuses an audit that ran

`crates/rheon-core/src/audit.rs:269-273` (`enforces_state_cap`), `:397-424`;
`crates/rheon-core/src/audit/hll_tests.rs:654-664, 846-864` pin it; PLAN 535 says the opposite.

What is wrong: without `distinct_precision` or `max_state_bytes` no byte is checked: `distinct_cap = 65_536`, 1 MiB a
column, is taken. With `distinct_precision` set, the default 256 KB is held against the whole state, counters and
digest included. At the defaults a column is 9,600 bytes, so an audit of 27 columns (259,200 bytes) runs, and the same
audit with `distinct_precision=8` (9,856 a column, 266,112) is refused, with the advice "Lower distinct_precision or
distinct_cap" at the lowest precision there is. PLAN 535 records the user's settled word as "its largest
`distinct_cap`, 1 MiB a column, is refused at the call past `max_state_bytes`", which the code does not do and a test
holds it not to (`Audit::new(big).is_ok()`).

First principles: one rule. PLAN 537's cap is for the part the data sizes; here that is the sliding entries. Either
(a) the default cap is held against what the sketch adds (its tables and entries) and the whole state only under an
explicit `max_state_bytes`, which moves no existing audit and has no cliff; or (b) the whole state is always checked,
as 535 says and as every other settings-sized model is, which refuses a default audit from 28 columns. (a) keeps
PLAN 509's "no existing output or default moves"; (b) keeps 535's sentence. They cannot both hold; today's switch
keeps neither.

Fix: take (a), or (b) with the user's word since it refuses audits that run today; either way drop "Lower
distinct_precision" from the message when it is at 8. Overlaps X3.

### M17-6 BUG (core only): a row of unusable weight is counted by the audit and not by its sketch, and its step is lost to the clock window

`crates/rheon-core/src/audit.rs:2038, 2064-2078` (plain), `:2097-2150` (rows), `:2190-2194` (clock);
`hll_tests.rs:385-390` pins the first half.

What is wrong: the module doc's rule is "a value is a value whatever its row weighs, so a row of a weight that is not
usable (past the bound, not a number, or below 0) is counted with no weight". `record_base_row` follows it; the sketch
does not (`hll_weight_ok`). After four such rows `n_unique` is 4 and `approx_n_unique` is 0.0: two columns of one
table over different rows. In the clock window without a handed stamp the same branch returns before `place.step`, so
the row's step never reaches the window's clock while `step_clock` counted it: after a row of weight NaN that arrives
100 clock units late, a window of 10 still holds everything from before it. A bank's audit takes no weight, so only a
caller of the core meets either.

Fix: gate the registers on the value alone (`weight != 0.0`), as the counters are; step the place on every row that
`record_base_row` takes.

### M17-7 BUG (core only): `predict` and `step` put a window's edge in different places when no stamp is handed

`crates/rheon-core/src/audit.rs:1792-1805` (`clock_ahead`) against `:2174-2180` (`place.peek`).

What is wrong: with no stamp, `step` reads the row at `Raw(own + dt, 0)` and compares `(own + dt) − s` with the span;
`predict` reads `back_by(last, −dt) = Raw(own, −dt)` and compares `(own − s) + dt`. The two sums round differently.
Failure (`M17-evidence/predict_vs_step_edge.py`): steps 0.1, 0.1, 0.1, 0.1, then a row 0.3 later, window 0.5, closed
right. For the entry at 0.2, `predict` gets 0.5 (left the window) and `step` 0.49999999999999994 (still in), so
`predict(x, 0.3).pred != step(x, .., 0.3, w).pred`; 754 such cases among five-step paths of five step sizes at
ordinary window lengths. The stream always hands a stamp, where the two agree. The contract test that would have
found it (`model_contract/generated.rs:533-593`, predict equals step on every row) runs `audit` with `distinct: None`
only (`lower_floor.rs:1086-1094`).

Fix: where the place is the model's own (no stamp was ever handed), read ahead as `place.peek(dt)`, the expression
`step` uses; keep `back_by` for a handed last stamp. Add the plain, row-window and clock-window audits to the
contract.

### M17-8 PRINCIPLE: a row-windowed sketch makes every pooled table an error

`crates/rheon-core/src/audit.rs:1843-1850`, `crates/rheon-polars/src/bank/audit.rs:108-118`.

What is wrong: `Bank::audit` merges before it knows which table was asked for, and `merge` refuses any audit with
`distinct_window_rows`. So `bank.audit(table="clock", pooled=True)` and `table="pairs"` raise about a sketch they do
not read, and only when the frame covers two groups or more; with one group the same call returns. The Raises list of
`ModelBank.audit` (`_bank.py:3109-3125`) does not name the error.

First principles: the counts, moments, pairs and clock pool exactly whatever the sketch does; what cannot pool is one
column.

Fix: pool everything else and report `approx_n_unique` null in the pooled table (the docstring says why), or refuse
`table="columns"` alone.

### M17-9 PRINCIPLE (552): `random_walk` still stands on a row count, and the condition it stands in for is available

`python/rheon/polars/_check.py:150-162, 1176-1192` (`RANDOM_WALK_MIN_ROWS = 25`; task 587 B12, approved 2026-11-28),
and `:148-149` (`FEW_VALUES_ROWS = 100`, unchanged since 2.0.0).

What is wrong: the finite-sample critical value made the test valid at every `n` (the coefficients match statsmodels
exactly from `n = 5` to 1,000; `M17-evidence/random_walk_check.out`), so the floor of 25 is no longer about validity.
What it does is keep white noise from being flagged: with no floor, independent rows read "cannot be told from a
random walk" 74% of the time at 7 pairs, 45% at 11, 6% at 19. That is a condition, not a row count: the column was
never shown to persist. Stated as one (the lag-1 slope told from 0 at its own standard error, `ρ̂ / se > 1.96`, *and*
not told from 1 by the Dickey-Fuller value) it flags white noise at most 1.1% of the time at every `n` tried, flags
within half a point of what the floor flags from 25 pairs up, and flags a true random walk 65% of the time at 11 pairs
and 92% at 19, where the floor says nothing. `ρ̂` and `se` come from the two columns the audit already reports.
`few_values` waits for 100 usable rows for the same kind of reason; its condition is that the set of values is
complete (the Good-Turing share of unseen values, the counters holding one row over `n`, is small), which the exact
counters give.

Fix: replace the floor by the two-sided condition; the test at `tests/test_check.py:678-702` then needs the white
noise side. `few_values` as a follow-up. Overlaps X2, which reads the Rust crates only.

### M17-10 BUG (in 2.0.0, unchanged): the audit counts a step exactly at `gap_cap` as a gap, and the clock does not treat it as one

`crates/rheon-core/src/audit.rs:1996` (`d_clock >= cap`) against `crates/rheon-core/src/clock.rs:1259, 1343, 1423`
(`capped = raw > cfg.gap_cap`); `python/rheon/polars/_check.py:1032-1043`.

What is wrong: `check()` says of each counted gap "each is a break, across which a model forgets only gap_cap of clock
and drops its lags". A step equal to the cap is capped to itself and breaks nothing. Failure: daily rows on a `Date`
clock with `gap_cap="1d"`: the audit reports every step a gap, `regular = 0`, `step_mean`, `step_std` and `step_cv`
null (so `irregular_clock` can never fire), and `check()` reports N breaks where no model capped a step or dropped a
lag. The docstrings say "at or past", so the audit is as documented; the documented line is the wrong one. The one
test is at the cap exactly (`audit/tests.rs:684-707`), neither side of it.

Fix: `d_clock > cap`, the docstrings to "past `gap_cap`", and a test one ulp each side. A stream whose steps sit at
the cap changes its clock table, so it needs a CHANGELOG line.

### M17-11 TEST: what the tests do not reach

1. The estimate against the oracle, both sides of both thresholds, at each precision. `tests/test_audit_hll.py:56-60`
   and the 50-seed grid reach the bias-corrected regime at `p = 8` and 10 only and the raw regime (`E > 5m`) at
   `p = 8` only; `p = 12, 14, 16` are read in linear counting alone, and `p = 9, 11, 13, 15` not at all. In Rust
   (`hll_tests.rs:133`, `if p <= 12`) the two upper regimes of `p = 13..16` are never run, and those of 8..12 are held
   to four standard errors of the truth, not to an oracle. The tables match datasketch (checked), so I expect no
   failure; the gap is that `p = 12`, the docstring's example, past 3,100 values is compared with nothing but the
   truth at 3 SE. Add per `p` in 8..=16 a count just under and just over the threshold and just under and over `5m`,
   against datasketch; pin a few of its values in Rust for the mutants.
2. The cases of M17-1 and M17-2: a step past `gap_cap` inside the window (every test sets `gap_cap` at 50 or 100 over
   steps of at most 15), a numeric `session_gap`, a reset of either kind through the bank, pooling on a temporal
   clock and after a capped gap, pooling a row-clock `distinct_window_size`.
3. An integer clock: the file's docstring (`:6`) lists it and no test has one; `Stamp::Int` is reached only by stamps
   built by hand in Rust.
4. Rule 5's forms. The fixtures freeze `Plain`, `SlidingRows` and `SlidingClock` entries
   (`state_fixtures.rs:2405-2433`, `state_fixtures_extra/mod.rs:1045-1054`) and not `over: Some`, `warned: true`,
   `max_state_bytes: Some`, `on_rows: true`, or a temporal (`Ns`) or integer stamp in an entry.
5. The contract (M17-7): no sketch variant in `model_contract`.
6. `size_of` for the two entry constants (M17-4), and the warned state in the compact encoding (M17-3).
7. No instruction budget for a sketch path; the CHANGELOG's 110 to 203 ns a row are arm64 only and stand unguarded
   (x86 owed at 583, as it says).

### M17-12 DOC: sentences the sketch made false or left unsaid

`python/rheon/_spec_audit.py`:
- `:93-95` "an `approx_n_unique` column beside `n_unique` (which stays defined past `distinct_cap`)": the clause
  attaches to `n_unique`, which is null past the cap.
- `:299-300` "An audit predicts nothing, so it has no prediction to keep out-of-sample", against the Output rubric
  above it, which says each row holds `approx_n_unique_<col>` read before the row.
- `:288-291` a reset "keeps its counts", and "a numeric `session_gap` changes none of its rows or tables": M17-1.
- `:98-100` "rows of positive weight", in a builder that refuses `weight`: every row counts, a null value's row
  included (the test at `test_audit_hll.py:134-160` relies on it); say that.
- The two windows' rows before the row are not the same rows: `distinct_window_rows=W` reads the `W` rows before this
  one, `distinct_window_size=W` on the row clock reads the rows less than `W` before this row's own place, `W − 1` of
  them under `closed="right"`. OUTPUTS.md `:569-570` says "over the window" for both.
- The update states the hash and the registers and not the estimate. The rule is that the docstring states the math:
  `m·ln(m / V)` while it is at most the precision's threshold, else `E = α_m·m² / Σ 2^(−M_j)`,
  `α_m = 0.7213 / (1 + 1.079 / m)`, less the mean bias of the six nearest tabled estimates while `E ≤ 5m`.

`python/rheon/polars/_bank.py:3109-3125`: Raises omits the pooled refusal (M17-8).
`crates/rheon-core/src/audit.rs:410-414`: "Lower distinct_precision" at precision 8 (M17-5).

### M17-13 DOC: nothing says what a windowed sketch holds, and at the documented precision the default cap is close

`python/rheon/_spec_audit.py:88-116` gives "4 KiB per column" at `p = 12`, the plain sketch's. A windowed one holds 8
bytes a register and one entry (24 bytes on rows, 40 on the clock, as counted today) for each value in the window not
dominated by a later one in its register: by simulation (`M17-evidence/sliding_entries.out`) about 0.74 entries a
register when the window holds `m` distinct values, 1.17 at `2m`, 1.66 at `4m`, and half an entry more for each
doubling. Under the default 256 KB, with the default `distinct_cap`:

| `p` | columns | the run is refused once a window holds about |
|---|---|---|
| 12 | 1 | 10,000 distinct values on the clock, 36,000 on rows |
| 12 | 5 | 260 a column on the clock |
| 12 | 7 | refused at the call |
| 14 | 1 | 3,300 on the clock, 5,600 on rows |
| 16 | any | refused at the call |

So the docstring's own example, on five columns, stops the bank at about the 256 values `n_unique` counts exactly. The
cap and its refusal are the 537 rule and work as written; the reader is not told the size or how to set
`max_state_bytes` for a window. State the formula and one worked figure in the `max_state_bytes` entry and in
MODELS.md's `audit` section.

### M17-14 PRINCIPLE (low): `approx_n_unique` is a `Float64` where Polars' is an integer

`crates/rheon-polars/src/bank/audit.rs:175-182`, `bank/fields.rs:2137-2143` (the user's API choice of 2026-11-27).

Polars' `approx_n_unique` returns an integer, and this table's rule is "every count is an `Int64`". Linear counting is
never whole: a constant column reads 1.000122 at `p = 12` and 1.00196 at `p = 8`, so `approx_n_unique == 1` is false
where `n_unique == 1` and Polars' own `approx_n_unique() == 1` are true. The fraction carries nothing at a 1.6%
standard error. By the project's own rule (Polars' name, values and semantics where Polars has the concept) the
column is the rounded count, `Int64`; the datasketch parity is then held on the unrounded core value in Rust and on
the rounded one in Python. Low: it is a dtype, and it was chosen.

### M17-15 USER: `closed` is the one sketch option without the `distinct_` prefix

`python/rheon/_spec_audit.py:27, 108-112`. `distinct_cap`, `distinct_precision`, `distinct_window_rows` and
`distinct_window_size` say what they belong to; `closed` does not, on a builder whose other edge is `gap_cap`'s. Two
conventions pull apart and neither is a principle: Polars' and every other builder's word is `closed` beside
`window_size`; this builder's own is the prefix. `distinct_closed` reads unambiguously; `closed` matches the library.
Taste.

## Checked and found sound

- `reg_and_rank` is datasketch's index and rank to the bit; `rho` spans `1..=65 − p` (`hll.rs:71-76`).
- `count_from_rank_counts` is the HLL++ algorithm as published and as datasketch runs it: linear counting under the
  threshold, bias-corrected to `5m`, raw past it, no large-range correction on a 64-bit hash (`hll.rs:119-139`).
- `hll_tables.rs`: thresholds, raw estimates and biases for `p = 8..=16` equal `datasketch.hyperloglog_const` value
  for value, and every raw table is strictly ascending, as `estimate_bias`'s `partition_point` needs
  (`M17-evidence/check_tables.py`).
- HLL++ accuracy: relative RMSE 0.044 to 0.064 at `p = 8` and 0.011 to 0.015 at `p = 12` over `n/m` from 0.1 to 10,
  under `1.04/√m` everywhere and no bump at either threshold; Ertl's table-free estimator on the same histograms is
  the same to the third digit, so it would buy no accuracy and lose the datasketch oracle
  (`M17-evidence/hllpp_vs_ertl.out`). The decision for HLL++ stands.
- The rank histogram makes the sum exact in at most 58 power-of-two terms; the cached estimate is not state, so a
  loaded sketch recomputes the same bits; no platform libm (`libm::log`), nothing libm-made in the state.
- `SlidingHll`: `add_key`'s domination (equal stamp, lower-or-equal rank dropped; later stamp pops ranks at or below),
  `trim` through the lazy heap (a stale top is never newer than its register's head, so "top not expired" does imply
  "nothing expired"), `count_excluding` and `entries_after` as read-only mirrors of trim-then-add, `merge` as the
  frontier of the union, the canonical file form and its checks on load.
- `step_with_hll`: every read is taken before the row's keys go in (rule 2); the fast and boundary paths give the same
  bits; a refused row changes nothing (`over` aside) on rows and clock; `fast_max` is a true upper bound (a key adds
  at most one entry net); a weight-0 row reads and changes nothing and takes the handed stamp with it (rule 9);
  `n_eff` is the weight before the row (rule 8).
- Chunk invariance and save/load: nothing in the sketch depends on chunking; the heap's stale entries and the slab's
  layout are not state and not observable.
- Zero-weight rule (exceptions 24 and 25): consistent with rule 9's "as if the row were not there"; the test compares
  whole states with and without the rows; no bank audit takes a weight.
- `Counts::merge`'s saturating cut is Agarwal et al.'s merge, error bounds added; the wrap it replaces is tested on
  the review's case.
- `unit_root_t`'s square-root form: `[0, 1e-155, 0, 1]` gives −1/√3 by hand; ours equals statsmodels'
  `adfuller(maxlag=0, regression="c")` to 2e-15 on a 200-row walk.
- `mackinnon_tau_c` equals `statsmodels.tsa.adfvalues.mackinnoncrit(N=1, "c")` at 5% for `n` from 5 to 1,000.
- `has_shape` for the sketches: register count and rank bounds, entries strictly ordered, none expired or in the
  future, the stamp's form, `over` only past the cap, bytes within the cap.
- Merge refusals: columns, pairs, cap, clock settings, precision, both windows and `closed` must match.
- Schema: the sketch is a trailing optional field in unreleased schema 72; a file of 61 to 71 loads with none; no
  variant name moved.
- Wiring: `audit_cfg`, `reads_at_stamp`, the field names (`approx_n_unique_<col>`, Polars' word), the notice and
  refusal words in `state_cap.rs` and `refusals.rs`, the duration check on `distinct_window_size`.
- No reader-facing text in the part cites the plan, a task or a record; error messages name the parameter and the way
  out.
- Fixed row counts in the core module: none tuned. `n < 2` and `n < 3` are where the statistics are undefined.
- No `unsafe`; `f64` throughout.

## Evidence

`.claude/coord/584/M17-evidence/`: `check_tables.py` (tables against datasketch), `hllpp_vs_ertl.py` and `.out`,
`sliding_entries.py` and `.out`, `random_walk_check.py` and `.out`, `predict_vs_step_edge.py` and `.out`,
`audit.rs.diff`. M17-1, M17-2, M17-3, M17-6 and M17-10 are from reading the code paths cited, not from a run: the
brief allows no build.
