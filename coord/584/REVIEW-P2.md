# REVIEW P2: `windows_frame` and `formula` (the window formulas' serialized form, the row operators' pass, `invert`)

Read at `rheon/main` 3d174eac1 against `v2.0.0`. Whole files: `crates/rheon-polars/src/formula.rs` (source, lines 1-2610),
`formula/scalar.rs`, `windows_frame/defs.rs`, `windows_frame/rows.rs`, `python/rheon/polars/_formula.py`; `windows_frame.rs`
by every changed line of its source (the diff of the two non-test halves, 956 lines added) with the functions around
them (`plan`, `since_input`, `check_scale`, `new`, `feed_inner`, `settle`, `assemble`, `save_bytes_with`, `load_bytes`
whole). For the interplay only: `rheon-core`'s `root.rs` (`find_root`, whole), `clock_drift.rs`'s update, the core's
`peek`, `step_clocks`, `push`'s skip branch, `push_stale`, `settle` (`windows.rs`, `windows/step_back.rs`), `span.rs`'s
`Span` and `Duration`, `targets.rs`'s formula-target reader, `_spec.py`'s `formula_target`, `stream.py`'s `_formulas` and
the `settle` call, `ops.py`'s `invert`, `unknown` and `cross_ref` docstrings. Tests by their cases, and by body where a
finding turns on one: `formula.rs`'s 12, `formula/scalar/tests.rs`, `windows_frame/tests.rs`, `load_tests.rs`,
`tests/window_rows.rs`, `tests/window_invert.rs`, the windows configs of `tests/state_fixtures.rs`,
`tests/test_invert.py`, `test_second_opinion_invert.py`, `test_formula_paths.py`, `test_step_back_policy.py`'s
`with_windows` case, `test_windows.py`'s respelling case. `_basis.py` only where it meets a formula (it does not: P2-8);
its own math is P6's. `tests/test_formula_targets.py` and `tests/formula_targets.rs` by their diff's size only (108 and
10 lines), not read. Nothing was built. Python checks ran under Polars 2.0.0 with `_formula.py` and `_basis.py` loaded
from the worktree behind a stub of the extension's `parse_duration` (`.claude/coord/584/P2-evidence/harness.py`); a
finding says *by reading* where no script reproduces it.

## Verdict

The grammar and the interpreter are sound. Every field of `OpNode` that changes an operator's values is in its key, so no
two different operators share a hidden column; each default is resolved before the key is written; the list form
round-trips through JSON, TOML and msgpack; `invert`'s running error bounds are each a true bound (re-derived below) and
its certificate reads them correctly, an infinite bound included; the row operators' pass rewinds, previews and saves
its state consistently, and its skip rule is the core's. The defects are at the seams. Two things are read as something
they are not: an integer literal above `i64::MAX` as a double (so `pl.col("id") == 2**64 - 1` matches two ids, P2-1), and
a `since` of any numeric type as a boolean when another formula read the same column first (P2-3). Two state rules the
CHANGELOG states do not hold: after the new `settle`, a resumed input that starts at the last stamp is not always
refused (P2-2), and a state does not resume under another spelling of one duration once it holds a row with a clock
operator's column (P2-4). The larger questions are of principle: `invert` is documented for implied volatility and has
no node a pricing formula's normal CDF can be written in (P2-5), cannot run without an unrelated window operator beside
it (P2-6), and the row operators, computed in the same pass as `increment`, may not feed a window as `increment` may
(P2-7). The Rust reader of every operator added since 2.0.0 is pinned by 12 unit tests written for 2.0.0's four
operators, and three of its refusals list part of what they claim to list.

Counts: BUG 4, PRINCIPLE 5, TEST 3, DOC 3, USER 0.

## Findings

### P2-1 — BUG — an integer literal above `i64::MAX` is read as a double, and a typed one of a dtype outside the cast table loses its type

`crates/rheon-polars/src/formula.rs:56-68` (`Literal::from_json`: `n.as_i64()`, else `n.as_f64()`), `:80-88` (`to_json`
writes the double back); `python/rheon/polars/_formula.py:302-309` (`_literal`: any `int` passes; `typed` only for a
dtype in `_DTYPES`).

What is wrong. Polars serializes `pl.col("id") == 18446744073709551615` as `{"Dyn": {"Int": 18446744073709551615}}`, and
`_literal` carries it as `["lit", 18446744073709551615]` (`P2-evidence/literals.out`). serde_json holds that as a `u64`;
`as_i64()` is `None`, so the reader takes `as_f64()` and the node is `Literal::Float(1.8446744073709552e19)`, rebuilt as
`lit(f64)`, a dyn *float*. The comparison is then made in doubles. The same branch reads a typed literal:
`pl.lit(2**63 + 1, dtype=pl.UInt64)` arrives as `["cast", ["lit", 9223372036854775809], "UInt64"]` and is rebuilt as the
double `9.223372036854775808e18` cast to `UInt64`, which is `2**63`, one off. Separately, `_literal` keeps a typed
literal's dtype only when the dtype is one a `cast` reads, so `pl.lit(5, dtype=pl.Int128)` (and `UInt128`, `Float16`)
is carried as the untyped `["lit", 5]` and the expression's dtype and overflow are no longer Polars'.

Failure (`P2-evidence/big_literal.py`, `.out`; Polars 2.0.0; the second row is what the rebuilt expression computes,
`lit(f64)` being Python's dyn float): ids `[2^64-1, 2^64-2, 2^64-1025, 2^63+1, 2^63]` as `UInt64`.

| expression | Polars as written | literal read as a double |
|---|---|---|
| `id == 2**64 - 1` | `[T, F, F, F, F]` | `[T, T, F, F, F]` |
| `id == 2**63 + 1` | `[F, F, F, T, F]` | `[F, F, F, T, T]` |

In a run this is `cross_ref(x, where=pl.col("id") == <a 64-bit id>)` picking two rows of a stamp (`CrossRefTwice`, or
the wrong reference row at a stamp that holds only the neighbour), a `since` that fires on the neighbouring id, or a
`when` that takes the wrong branch, with no error. The Rust half is *by reading*.

First principles. The list form's promise is that the rebuilt expression is the one Polars was given. A literal is exact
or it is refused: there is no third reading in which an integer silently becomes the nearest double.

Fix: in `Literal::from_json` take `as_u64()` after `as_i64()` (a `Literal::UInt(u64)`, rebuilt with `lit(u64)`, also a
dyn int) and refuse a JSON integer that is neither (serde_json parses one past `u64` as a double already, so refuse it
in `_literal`, by name, where the Python `int` is still exact); in `_literal` refuse a `Scalar` literal whose dtype is
not in `_DTYPES` instead of dropping the dtype.

### P2-2 — BUG — after `settle`, a resumed input that starts at the last stamp is taken when its first row opens a new session of its group

`crates/rheon-polars/src/windows_frame.rs:2364-2371` (`settle`, new), `:1932-1956` (the unsliced resume's check: only
`Ok(Peek::SameStamp)` is refused); `crates/rheon-polars/src/windows.rs:2639-2647` (`peek`: `own.session_changed` returns
`NewStart` before the stamps are compared); `python/rheon/polars/stream.py:2587-2595`; CHANGELOG "returns the newest
stamp's rows" (PLAN 567). *By reading.*

What is wrong. `settle` reads every group's backward windows that were waiting on the last stamp `T` "as they stand" and
lets those rows out. Its licence is the CHANGELOG's sentence: "A run resumed on an input that starts at that stamp is
refused, so no row can join them." The refusal asks `peek` about the input's first row only, and `peek` answers
`NewStart` when that row's *own group* changed session, whatever the stamp. Under `group` a session is each group's, so
one group's new session says nothing about the others.

Failure. `group="g"`, `session="s"`, `clock="t"`, `b = ewm_mean("x", half_life=..., window_size=...)` (`closed="right"`).
File 1 ends `(g=B, s=1, t=T)`; saved with `save_state`, so `settle` emits that row with B's window at `T` holding one
row. File 2 is `(g=A, s=2, t=T)`, `(g=B, s=1, t=T)`, ... The first row is A's new session: `NewStart`, no refusal. The
second row is B's, same session, same stamp, not a step back: it joins B's window at `T`. One run over the two files
gives both of B's rows at `T` the window of both; the split gives the first of them the window of one. The CHANGELOG's
"One run equals any split into saved runs, to the bit, at every split point between stamps" does not cover this split
(it is inside a stamp), but its "is refused" does, and the output differs silently. Before `settle` the waiting row
stayed in the state and the two agreed.

First principles. What must be refused is a row at a stamp whose windows were already read for its group, not an input
whose first row has a property. The core knows, per group, the last stamp it flushed at `settle`.

Fix: have `settle` mark each group it flushed with the stamp read, and refuse (by row, with the same words) any later row
of that group at that stamp in the same session; drop the first-row test for the unsliced case, or keep it as the early
form of the same rule. Test: the case above, and the test in P2-12.

### P2-3 — BUG — `since` is held to a boolean only if no earlier formula read the same node

`crates/rheon-polars/src/windows_frame.rs:950-959` (`since_input` returns the plan's input when the node is already
among them, before the dtype is looked at), `:836-839`; read at `crates/rheon-polars/src/windows.rs:2939`
(`row.values[i] == 1.0`). *By reading.*

What is wrong. The plan keeps one list of distinct operator inputs, shared by every operator, `since` included.
`input_of`, `cross_input`, the profile's and the STL's lookups all hold a new node to "a number"; `since_input` holds a
new node to `Boolean`. Each returns early on a node that is already in the list, so a `since` that another operator
read first as its *input* is never checked.

Failure. `tests/test_rolling_extrema.py:322-324` holds
`with_windows(df, m=rp.ops.rolling_max("x", since="e"), ...)` with `e` an `Int64` to the refusal "since must be a
boolean". The same call with one formula before it,
`with_windows(df, a=rp.ops.ewm_mean("e", half_life=1.0), m=rp.ops.rolling_max("x", since="e"), ...)`, is accepted: `e`
is in the inputs by the time `m` is planned. With the keywords in the other order it is refused. Accepted, a float
`since` restarts the window exactly where its value is `1.0` and nowhere else (a `2.0` or a `0.5` is no event), which
is nobody's definition of an event.

First principles. A check on what a parameter is belongs to the parameter, not to the cache it shares.

Fix: in `since_input`, look the node's dtype up before the early return (the dtype of a shared node is one
`dtypes_of` call at plan time), or keep the dtype beside each planned input and compare it there. A test with both
orders.

### P2-4 — BUG — a state does not resume under another spelling of one duration when it holds a row with a clock operator's column

`crates/rheon-polars/src/windows_frame.rs:407-409` (`hidden`: the column is named by the operator's JSON),
`crates/rheon-polars/src/formula.rs:306-308`, `:322-328` (a span is written as its text), `:3438-3453` of
`windows_frame.rs` (`load_bytes`: the held frame's columns less the *new* call's hidden names must be the input's);
`crates/rheon-polars/src/span.rs:186-190` (two durations are equal when their lengths are). *By reading.*

What is wrong. The library's rule (task 160, PC3; `tests.rs:770`, `test_windows.py:2336`) is that "5000ms" resumes the
call that saved "5s": `same_call` compares formulas with durations by length. But a row operator's hidden column,
which the rows a state holds carry beside the input's, is named by the operator's key, and the key writes a duration
as it was spelled. On load the run is built from the new call, so its hidden names carry the new spelling; the held
frame carries the old one, which is then counted among the input's columns.

Failure. Temporal clock; `lag = rp.ops.clock_lag("ts", event="e", half_life="60s")` beside
`ahead = rp.ops.ewm_mean("x", half_life="1m", window_size="1m", reverse=True)` (so rows are held across the save);
`save_state`. Resume with `half_life=timedelta(minutes=1)` (written `"1m"`) or `"60000ms"`: `same_call` passes, and the
load is refused with "the state holds N rows with columns [..., `@po:["clock_lag",...,"half_life":"60s"...]`: f64], but
the input has [...]. Resume the state on an input with the columns and types it was saved with." The input is the
right one. `clock_drift` and `clock_step` alike; and a bank's formula target that holds one, through the same run. The
two respelling tests hold only window operators, whose columns are not in the held frame.

First principles. An operator's identity in a state is what `same_call` says it is. The name of its column must be a
function of that identity, not of its spelling.

Fix: write a span into the key by its length (nanoseconds for a duration), which also makes `"1m"` and `"60s"` one
operator and one hidden column in a call that writes both; or name the held frame's hidden columns by the row
operator's index and keep the keys in the plan. A fixture state saved before the change must still load: rename on
load by position. Test: P2-12.

### P2-5 — PRINCIPLE — `invert` is documented for implied volatility, and no pricing formula with a normal CDF can be written in its nodes

`crates/rheon-polars/src/formula/scalar.rs:90-105` (`BINARY`, `UNARY`: `+ - * / ** log neg abs exp sqrt`),
`python/rheon/polars/_formula.py:1639-1654` (`INVERT_NODES`), `python/rheon/polars/ops.py:3419-3422` ("such as a
pricing formula for the volatility that gives a quoted price"); the plan's own account of task 563 (its motivation is
the implied-volatility surface, with Black-76 "a composition", "on the user's side").

What is wrong. The use the docstring opens with, and the one the operator was built for, is Black-76 or
Black-Scholes: `e^(-rT) (F Φ(d1) - K Φ(d2))`. `Φ` is not expressible in the interpreter's nodes: there is no `erf`,
no normal CDF, and no conditional to build a piecewise approximation from; a rational approximation in `exp` (accurate
to about `1e-7`) would defeat a solver whose point is a certified `2e-12`. So the composition the design leaves to the
user cannot be made, and nothing says so until `_invert_nodes` refuses whatever the user tried.

First principles. A solver for "a closed-form function of the row" is as useful as its closed forms. The library
already has the function to the accuracy the certificate needs (`rheon_core::special::normal::norm_cdf`), and the
interpreter's design takes a new node as one evaluation and one bound: `|Φ(a') - Φ(a)| <= φ(min |a|) e_a <= e_a/√(2π)`,
plus the function's own stated error in ulps.

Fix: add `norm_cdf` (and `erf`, the same code) as a unary node with that bound, written from Python as
`rp.ops.norm_cdf(expr)` (a `@po:` column read only inside an invert's parts, as `unknown` is), with a Black-76
implied-volatility case held to `scipy.optimize.brentq` over `scipy.stats.norm.cdf`: bracket `[1e-4, 5]`, deep
out-of-the-money rows that must come back `not_determined`. Until then the docstring should name a use the nodes can
write.

### P2-6 — PRINCIPLE — a run of inverts alone is refused, so the docstring's own example carries an unrelated window operator

`crates/rheon-polars/src/windows_frame.rs:598-610`, `python/rheon/polars/stream.py:2067-2075`,
`python/rheon/polars/ops.py:3497` (`level=rp.ops.ewm_mean("y", half_life=1.0),   # a run computes a window
operator`), `:3633` (the same stand-in in `unknown`'s example).

What is wrong. `invert` is element-wise and stateless; `with_windows` is the only thing that computes it; and
`with_windows` refuses a call whose formulas are all inverts, "so the run has no window to compute". The reader's
remedy is to add a window operator they do not want and drop its column. The reason given is the implementation's,
and it is no longer true of the implementation: since windows state 15 a call of row operators alone runs on an empty
core, and rows pass straight through it.

First principles. An operator the library offers should be computable by itself. Either `invert` runs alone (an empty
core, as a row-only run has), or it should be a plain Polars expression (`Invert::to_expr` already is one,
`map_multiple`, element-wise; it is the Python side that has no way to hand Polars a Rust closure without the
expression plugin that was removed).

Fix: let `plan` take a call with no operator when at least one formula holds an invert (drop the second check and the
`debug_assert`), and remove the stand-in from both examples.

### P2-7 — PRINCIPLE — a row operator may not feed a window operator, though it is computed in `increment`'s pass and exposed as `increment` is

`crates/rheon-polars/src/formula.rs:1688-1694` (`has_window_operator`: any operator but a step), `:1718-1733` (the
refusal: "its input holds a window operator"), `python/rheon/polars/_formula.py:608-616`,
`crates/rheon-polars/src/windows_frame.rs:628-715` (every row operator planned before the window operators, its
column in `incr_schema`).

What is wrong. `rolling_max(run_length("px"), window_size="1h")` (the longest freeze in the last hour),
`ewm_mean(run_length("px") > 10, ...)`, `rolling_max(clock_lag(...), ...)` (the worst lag in the window) are refused,
and the user is told to run `with_windows` twice, two passes over the stream and two states. `ewm_sum(tick_sign(...) *
q)` is allowed. Mechanically the four are the same as the two steps: each is a hidden column of the chunk written in
pass one, in the schema the operator inputs are typed against, resolved by the same closure, rewound and previewed by
the same code. The stated reason ("whose values no operator reads in the run that makes them") restates the rule. The
refusal also calls `run_length` "a window operator", which the rest of the library says it is not.

First principles. An operator's input is a function of the row and of what pass one made of the rows before it. All six
row operators are that.

Fix: `has_window_operator` as `!op.kind.is_row()`, `_input_tree` against `ROW_OPERATORS`; keep the refusal of a row
operator inside a row operator's input. One oracle test: the two-call form against the one-call form, to the bit.

### P2-8 — PRINCIPLE — the formula's allow-list refuses element-wise nodes with a reason that is not theirs, and the library's own basis expressions cannot be an operator's input

`python/rheon/polars/_formula.py:219-229` (`_refuse`), `:253` (`"Not": "the operator ~"`), `:180-199` (`ACCEPTED`);
`python/rheon/polars/_basis.py:288-325` (`is_nan`, a NaN literal); `P2-evidence/literals.out`.

What is wrong. Every refusal says the same thing: the formula "is computed a chunk at a time, so a part that reads
other rows, such as a shift, a cumulative or rolling function or an aggregation, would read only its chunk's rows."
That is the reason for `shift`. It is not the reason for `~`, `is_nan`, `round`, `sign`, `log1p`, `//`, which read one
row and are refused all the same (each confirmed in the evidence file). `&` and `|` are read and `~` is not, in a
grammar whose `since` and `where` are predicates. And `rp.ops.bspline("x", knots=...)[0]`, an element-wise expression
this library builds and files beside the window operators in `rp.ops`, is refused as an operator's input: "holds the
method is_nan".

First principles. The rule is "element-wise", and the real reason for an allow-list is that Polars' serialized form is
unstable (rule 13), so each node read is a node maintained. That is a fine reason to keep the list short; it is a
different sentence from the one the reader gets, and it argues for adding the cheap, stable ones (`not`, `is_nan`)
rather than for none.

Fix: add `["not", x]` and `["is_nan", x]` (one line each side), which, with the splines' NaN branch written without a
NaN literal, lets them feed an operator as `hinge` and `interactions` already can (both pass `to_tree` today); split the
refusal's reason: "reads other rows" for the nodes that do, "is not one of the nodes a formula reads" for the rest.

### P2-9 — PRINCIPLE (537, pointer for X3) — a window run's state grows with the number of groups, which nothing caps

`crates/rheon-polars/src/windows_frame.rs:1329-1331` (`incr_state`, `incr_index`), `rows.rs:191-214` (a state a key,
made at the key's first row); the core's `groups` and `index` alike.

Each group's state is capped (a run 48 bytes, a drift 88, a window `max_state_bytes`), and the count of groups is the
data's: a `group` column of order ids grows the state by the stream's length. No cap, warning or refusal names it, in
`with_windows` or (no `max_groups` exists anywhere in `rheon-polars`) in the bank. This is the one data-dependent
part of this part's state with no stated bound. The principled answer is the per-operator one applied a level up: a
`max_groups` (or a state-bytes cap for the run) checked as a group is made, with the same half-way warning. It is
X3's to weigh across the library; it is recorded here because the row operators add a second per-group table.

### P2-10 — TEST — the Rust reader of every operator added since 2.0.0 is pinned by tests written for four operators

`crates/rheon-polars/src/formula.rs:2630-2659` (`every_node_kind_round_trips`: `ewm_mean`, `rewm_sum`, `ewm_rate`,
`increment`), `:2799-2816` (`WINDOW_HEADS.len() == 19`), the reader at `:764-1481`, `:1849-2597`.

What is missing. The reader grew from about 500 lines to 2,600: cross operators, moments, profiles, STL, the row
operators, extrema, exact quantiles and ranks, each with its own refusals and its own `params_json` branch. Only Rust
tests are seen by `cargo mutants`, and in Rust: no round trip (`to_json` then `from_json`, equal node and equal text)
for any cross operator, `ewm_profile` (bins or harmonics), `ewm_moments`, `rolling_quantile`, `rolling_rank`,
`clock_lag`, `clock_step` or `run_length` with a tolerance; and no test of these refusals, in either language (grep of
`crates/` and `tests/` for each message): "bins and harmonics are both given", "harmonics takes stat", "origin must
be finite", "adjust must be true", "a lag must be finite", "lag_tolerance must be finite", "one power and one lag",
`clock_step`'s "bias is set, but only stat", `run_length`'s "abs_tol must be a finite number", `mstl`'s "is not one of
the periods", `stl`'s "component must be". Several more are held only through Python's builder, whose message shares
the words but is other code ("a rank takes no weight", "where is required", "neighbors must name"). The reader is the
only check a TOML spec, the CLI and a saved state pass through.

The key is what makes two formulas share an operator, so one property deserves a test of its own: for every `OpNode`
field, two nodes that differ in it alone have different keys (today true, P2 read each branch; nothing holds it).

Add: one table-driven Rust test of `(text, canonical text)` per head and per optional parameter; one of `(text, the
refusal's words)` per error branch; the key-injectivity test; and hold `WINDOW_HEADS` to an enumeration of `OpKind`
rather than to the number 19 (P2-13).

### P2-11 — TEST (rule 5) — no frozen windows state holds a cross-group operator

`crates/rheon-polars/tests/state_fixtures.rs:477-690` (the eleven windows configs); rule 5: "a fixture must freeze
every form a layout can take".

The windows fixtures freeze means and variances, quantiles, moments, extrema, the row operators, a row-only run, an
invert, an integer clock, profiles and tick signs. None holds `cross_mean`, `cross_std`, `cross_rank`,
`cross_quantile`, `cross_ref` or a `neighbors` list (grep of the fixture sources: 0 hits each), all new since 2.0.0.
Under `closed="right"` a cross operator holds the rows of the open stamp across a save, and a `"left"` one the last
closed stamp's value: that state has save-and-resume tests in Python (`test_cross.py:236`, `test_cross_relations.py:293`)
and no frozen bytes, so a layout change in `windows/cross.rs` would pass the gate. Add one config with a `"right"`
mean, a `"left"` ref, a rank and a quantile with `neighbors`, saved inside a stamp. (The operator is P1b's; the state
file and its version are this part's.)

### P2-12 — TEST — cases no test holds

- **`settle` at a tie, with groups and sessions.** `a_settled_state_continues_to_the_bit_at_every_split`
  (`windows_frame/tests.rs:1621`) is ungrouped, has no session, and skips every split inside a tied stamp. Add: the
  refusal of each split inside a tie; and P2-2's case.
- **A respelled duration with a clock operator and held rows** (P2-4), in Rust beside
  `a_state_resumes_another_spelling_of_one_length`.
- **`since` after a formula that reads the same column** (P2-3), both orders.
- **`on_step_back="skip"` over `run_length`, `clock_lag` and `clock_drift`.** `test_step_back_policy.py:637` has
  `increment`, `tick_sign` and `clock_step`. The skip is one `continue` for every row operator, so this is cheap, and
  it is the only place the pass's skip rule is held to the core's (two implementations of one decision: `rows.rs:229-267`
  and `step_clocks`). Add a case where the stream's clock steps back and the row's own group's does not.
- **`invert` against `brentq` on a realistic case.** The oracle test (`test_second_opinion_invert.py`) draws one
  smooth family, `x³ + a x + e^(b x)`, on `[-5, 5]`: a bracket that holds 0 (so `rel_tol` never enters `eps`),
  increasing only, never flat. Add a bracket away from 0 (`[1e-4, 5]`, the docstring's own), a decreasing function,
  and a function flat at the root, where `brentq` returns a point and the node must say `not_determined`.
- **The contract test's "all six forward operators"** (`formula.rs:3284`) covers six of eight: `rrolling_quantile`
  and `rrolling_rank` are not in its TOML.
- **Literals at the type's edges** (P2-1): `2**63 - 1`, `2**63`, `2**64 - 1`, a typed `UInt64` above `i64::MAX`,
  each against Polars' own evaluation of the expression.

### P2-13 — DOC — three refusals list part of what they say they list, and one names the wrong thing

Error messages are reader-facing (the 2026-11-23 review's SPEC-11 was this defect: "it named three of six").

- `formula.rs:1483-1499`: an unknown head is told "It can hold increment ..., run_length, clock_lag and clock_drift,
  clock_step, the window operators {WINDOW_HEADS}, and these operators within one row". `WINDOW_HEADS` (`:503-523`)
  has 19 names and omits `cross_mean`, `cross_std`, `cross_rank`, `cross_quantile`, `cross_ref`, `ewm_profile`, `stl`,
  `mstl`; `invert` is not named either. The unit test asserts the length is 19 under the message "every window
  operator but the row operators", which is false of those eight. Derive the list from `OpKind`.
- `python/rheon/_spec.py:1084-1087`: "holds no window operator looking ahead (ewm_mean, ewm_sum, ewm_rate or
  ewm_quantile with reverse=True)": four of eight; `rolling_max`, `rolling_min`, `rolling_quantile` and `rolling_rank`
  look ahead under `reverse=True` too, and the Rust message beside it (`forward_heads()`) names all eight.
- `crates/rheon-polars/src/targets.rs:317-323`: "a cross-group operator (cross_mean or cross_std)": two of five.
- `_formula.py:310`: a `datetime` or `timedelta` literal (`pl.col("ts") >= datetime(2024, 1, 1)`, a natural `since`)
  is refused as "a literal of a type a formula does not carry, such as a list or bytes". Name the type, and the
  remedy (a `date`, or the comparison computed as a column first).
- `formula.rs:1722-1731`: "its input holds a window operator" for a row operator (P2-7).

### P2-14 — DOC — the CHANGELOG adds `rp.ops.invert` nowhere, and its account of `settle` states P2-2's refusal as a fact

`CHANGELOG.md` (Unreleased): the only mention of `invert` is the rename note ("`ops.invert`'s `xtol`/`rtol` are
`abs_tol`/`rel_tol`", line 120), which says the names it lists were in no release. No entry says the operator and
`rp.ops.unknown` exist, what they compute, their oracle, or that a windows state holding one is version 14 (the row
operators' entry says 14 "since" them and does not mention the node). A pointer for X4. And lines 295-307, "A run
resumed on an input that starts at that stamp is refused, so no row can join them ... With `group` the refusal needed
no extension", is the claim P2-2 shows false for a first row that opens a session.

### P2-15 — DOC — smaller statements

- `formula.rs:1-31`, the module's grammar: lists the 2.0.0 operators, `ewm_moments` and the row operators, then
  "Nothing else is read". The extrema, exact quantiles and ranks, the five cross operators, `ewm_profile`, `stl`,
  `mstl` and `invert` are read. `:1494`: `expect("fifteen heads")` of a list of 19.
- `windows_frame/rows.rs:306-307`, "learns nothing, and the clock still decays the sums (rule 9)": rule 9 now says the
  opposite of a zero-weight row (it leaves the clock where it was). The behaviour here is right for what the row is, a
  row of the stream with a missing value, which steps a window run's clock as every row does; the comment should say
  that and not cite the rule. (M22-8 is the same drift in the trait's doc.)
- `rheon-core/src/clock_drift.rs`'s `step` doc says a row missing a value "is not passed at all, and its clock step is
  carried by the next row's `d_clock`"; `rows.rs:308` passes it at weight 0. The two differ in the decay factor's last
  bit (`f(a)·f(b)` against `f(a+b)`), not across chunkings; one of the two sentences should go. (M22's file.)
- `ops.py:3466-3467`, `detail`'s `lo` and `hi`: "the final bracket, null where none was searched". On
  `bracket_invalid` none was searched and the row's own (unordered) ends are given (`root.rs`'s `refused`); null only on
  `input_missing`.
- `_formula.py:950-951`, `:1223-1224`, `:1383-1384`: "The node carries what the native reader writes back ... so the
  two spell an operator's column alike." Nothing reads Python's spelling but the reader that re-derives its own key,
  and no test holds the two alike; either hold it (a pyo3 `canonical(tree)` compared in one parametrized test) or drop
  the sentence.

## Checked and found sound

- **The key** (`params_json`, `to_json`): every `OpNode` field that changes an operator's values is written for the
  kinds that take it (`half_life` but for the capped kinds, `adjust`, `window_size`, `closed`, `min_samples`,
  `partial`, `bias` where a variance, `quantile`, `interpolation`, `method`, `descending`, `weight`, `neighbors`,
  `where`, `since`, `event`, `stat`, `abs_tol`, `max_state_bytes`, the moments' powers, lags, kind, resolved bias and
  tolerance, the profile's and the STL's own); a default is resolved before it is written (a moments' `bias`, a cross
  quantile's interpolation, MSTL's seasons sorted with their spans); `run_length` at `abs_tol = 0` and the steps write
  no parameters, one form of one operator.
- **Round trip**: `["lit"]`, `["lit", null]` and a bare `null` clip bound read to one node; a float literal stays a
  float through JSON, TOML and named msgpack (serde_json's float `Number` is never `as_i64`); a non-strict cast keeps
  its third element.
- **Dyn literals**: Rust's `lit(i64)` and `lit(f64)` are `LiteralValue::Dyn` in polars-plan 0.55.2
  (`dsl/lit.rs:537-549`), as Python's bare numbers are, so `pl.col("f32") * 2` keeps its dtype through the rebuild.
- **`map_multiple`** is `FunctionOptions::elementwise()` (`polars-plan-0.55.2/src/dsl/mod.rs:1711`), so `invert`'s
  expression may be handed any slice; Polars' `log(base)` is `x.log(base)` (`polars-ops` `log.rs:30`), as the
  interpreter's.
- **The running error bounds** (`scalar.rs:168-245`), each re-derived: `a ± b`, `a·b` (`|a|e_b + |b|e_a + e_a e_b`),
  `a/b` (`(e_a + |a/b| e_b)/(|b| − e_b)`, infinite at `|b| <= e_b`), `exp` (`|v| expm1(e)`), `ln` (`−ln(1 − e/a)`),
  `√` (`e/(√a + √max(a − e, 0))`, `√e` at 0), `**` (`|v| expm1(|b| l + |ln|a|| e_b + l e_b)`); `u|v|` on the computed
  value is the round-to-nearest bound; `2^-1074` covers underflow. A base of 0 with an inexact operand gets an infinite
  bound, which looks too coarse for `(x − c)³` at `x = c` and is not: `certify_zero` then widens by `2ε` and certifies.
- **`find_root`'s use**: `usable` on every column, the target and both ends before the solve; the target's own bound
  added to `f`'s; `BoundReached` raised as an error naming the row; `detail`'s struct and dtypes; a broadcast column.
  The docstring's "`[1e-4, 5]` at `abs_tol=2e-12` is at most 46" is right (`n½ = 41`, `n_max = 42`, `+4`).
- **Rule 3** in the row operators' pass: one state a group, moved a row at a time; a slice or a refused row rewinds to
  the snapshot and replays the rows the core took (`rewind_increments`); a bank's preview runs on a clone
  (`preview_increments`) and the feed recomputes from the same state. `invert` holds no state.
- **Rule 2**: a row operator's value includes its own row, as a `closed="right"` window's does; it is a feature of the
  row, and no prediction is formed here.
- **The skip rule** (`rows.rs:229-267`) against the core's (`step_clocks`, `push_stale`): the stream's clock without a
  session under `group`, the group's own with one, a restart past `restart_after_step_back` before a skip, state and
  `stream_clock` untouched on a skipped row; a stale row's operator slots are NaN in the core, so the bare path needs
  no mask and the lazy path's `@po:stale` mask covers `fill_null` and literals.
- **The bare-operator fast path**: taken only when every formula is one operator under aliases; same columns, order,
  dtype and nulls as the lazy path (`a_feed_of_bare_operators_is_the_lazy_engines` holds it); an invert is never bare.
- **Units**: a span's `value()` is seconds for a duration, which is what `elapsed` gives on a temporal clock, so a
  clock operator's `half_life` and its `d_clock` agree; `abs_tol` is scaled to nanoseconds for a temporal input and
  compared in integers; a clock operator's two times must both be temporal or both numbers.
- **Scale check**: a clock operator's `half_life`, a moments' nonzero lags and tolerance, a profile's period, origin
  and window all enter `check_scale`, so a duration on a number clock (or the reverse) is refused for each.
- **State layout** (rule 5): `IncrState.rows` is `default` and skipped when empty, so a state of steps alone keeps
  2.0.0's bytes (`a_state_of_increments_writes_no_row_state`); versions 9 to 14 load, the placeholder core is checked
  before it is stripped, and a row-only 15 re-saves byte for byte (`load_tests.rs`); the increments' widths, the tick
  signs' carried slots, each row state's variant and one state a key are checked on load. Fixtures freeze the row
  operators with held rows, a row-only run and an invert.
- **Ceilings** (537, per group): an extremum's and an exact order's `max_state_bytes` are held to 64 MiB in the core
  (`extrema.rs:67`, `exact_order.rs:82`) though the reader takes any positive number; a cross operator's and a
  profile's in the reader; an STL's in `stl_def`; a row-clock window's bytes at build (`windows_frame.rs:1551-1570`).
- **552**: no fixed row count decides anything in this part. `min_samples` is the caller's (Polars' name and
  defaults: `rolling_sum_by`'s is 0 in Polars 2.0.0, `P2-evidence/polars_defaults.out`); MSTL's `7 + 4 i` spans and
  STL's 7 are statsmodels' defaults, assigned to the periods in sorted order as statsmodels does; `MAX_HARMONICS = 64`
  is a shape cap; `parts > 8` is a rechunk heuristic that changes no value.
- **Polars' names**: `rolling_quantile`'s `interpolation="nearest"`, `rolling_rank`'s and `cross_rank`'s
  `method="average"`, `descending`, `closed`, `min_samples`, `bias`, `adjust` are Polars' words and defaults
  (signatures in `polars_defaults.out`).
- **No plan references** in this part's reader-facing text: the docstrings of `invert` and `unknown` and every error
  message read cite no task, review or record (the module docs and comments do, which the rule allows).
