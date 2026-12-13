# B4 fork notes (P4b + P6): text for the parent to merge

## CHANGELOG (Unreleased; short)

### Changed / Fixed
- `rp.stream.bars`: a new output column `time_known`, the clock of the row a bar was emitted at (its close; the cutting row's for a bar cut short; null under `final`). Join or merge bars on it. Moves: every bars output gains the column.
- `rp.stream.bars`: a bar cut short reports as `carry` the quantity it ended with, as a `final` bar does. Moves: `carry` of cut bars (was 0.0).
- `rp.stream.bars`: a row of weight 0 is checked against its group's last row of positive weight and moves no clock. Moves: a row after a weight-0 row that is ahead of it is no longer refused or skipped.
- `rp.stream.bars`: `nan_min` and `nan_max` give NaN where the bar holds one, as Polars does (they were computed as `min`/`max`). An option of an aggregation a bar does not read is refused by name. Moves: `nan_min`/`nan_max` columns.
- `rp.stream.bars`: `min`/`max` order `-0.0` below `0.0`; a float sum past `2**1020` continues in one double (finite where Polars' is); `final` emits integer groups in numeric order; `final` under a slice keeps the bars past it open; a `UInt64` group key past `i64::MAX` is written back. Moves: those columns at those edges.
- `rp.stream.bars`: a load compares each aggregation (kind and input) and each input's kind of value; a state saved under either `on_step_back` loads under the other (also `rp.stream.refresh_time`). A damaged state (NaN clock, wrong crossing kind, a non-canonical exact sum) is refused as damaged where it was read or panicked.
- `rp.stream.bars` refuses: an operator in `quantity`/`threshold`/an aggregate (compute it with `with_windows` first); an infinite span is no cut; a NaN/infinite threshold gets the range message; a wrong-typed cap is a `WrongTypeError`; a quantity wider than 64 bits; an aggregate named as the group; an aggregate of a missing column.
- `rp.stream.bars` and `rp.stream.merge` warn (`ConsumedSourceWarning`) of a spent single-use source; `merge` names the stream. Both have typed overloads.
- `lf.rheon.fit_predict`/`predict` say the stale rows a query skips under `on_step_back="skip"` once a run, not once a chunk. (Replaces CHANGELOG ~541's "one summary `ReadinessWarning` per chunk": a run for the stream functions and the query namespace; a call for `ModelBank.fit_predict`.)
- `rp.ops.fourier` / `rp.ops.calendar_fourier`: `order` is `harmonics`, `freq` is `every` (Polars' and `ewm_profile`'s words), both take `prefix`; a text period names the terms as written (`"1w"` gives `t_sin1_1w`). `calendar_fourier` on a `Date` reads its midnight (was NaN under `every="1h"`). A numpy integer is an integer. Neither was released.
- `rp.ops.interactions` refuses an output named as an input; the basis builders refuse a `str` pattern naming several columns.
- `rheon.gram.solve(constraints=)` checks the pair by the spec's rule (one native check); a constraint row at 1e200 or 1e-200 is accepted by both.
- `rp.stream.with_windows` takes a call of `rp.ops.invert` alone (Python half; Rust half is the parent's P2-6).
- Bars state (version 1, unreleased): `Group.last_clock` removed, `skipped` per group, a float sum's `plain`; fixtures regenerated.

### Corrections to existing entries
- CHANGELOG ~1148: the entry adding `merge` says "with `by`"; it is `group`.
- CHANGELOG ~987, FEATURES.md:164, WINDOWS.md:577: `fourier` is statsmodels' `Fourier` at the same reduced phase to the bit; statsmodels' own terms drift from it over many periods (1.8e-12 after 400 daily periods of hourly rows). Replace "to the last bit" accordingly.
- CHANGELOG ~541: "persisting skip counts across save/load": per open group now (bars), dropped with a group a monotone close closes.

## FEATURES.md
- :179 `rp.stream.bars`: point the guide column at the docstring (`stream.html#rheon.polars.stream.bars`) and at `how-to/bound-memory.md` for its caps; WINDOWS.md does not cover bars.
- :164-165: the parameter names (`harmonics`, `every`) and the "to the last bit" wording above.

## For the parent (your files)
- ops.py: `invert`'s and `unknown`'s docstring examples carry a stand-in `ewm_mean` (P2-6); drop it now the Python side accepts inverts alone.
- P6-14 (`ewm_moments` leg `"bid@1"`) is in `_formula.py`: not done.
- P6-18 ops.py bullets and P6-2's `mstl` `Sequence[int]` are yours.
