# REVIEW P6 — the Python package, first half

Scope at 3d174eac1: `python/rheon/polars/stream.py` (all), `_formula.py` (all; `profile`, `_cross`, `_origin` and
`_span` are P1b's and the Rust reader P2's, read here where they meet the rest), `_basis.py` and `_fourier.py` (all,
their own math), `gram.py` (the diff: `constraints`, the bounds, `_check_shapes`, `_held`, `coef_stats`' bias term),
`ops.py` (the module docstring, `_window`, `increment`, `tick_sign`, `run_length`, the clock operators, `invert`,
`unknown`, `stl`, `mstl`; the window operators are P1a/P1b's), `_frame.py` (the diff), `rheon/__init__.py`,
`rheon/polars/__init__.py`, `_renamed.py`'s `moved_function`; `tests/test_basis.py`, `test_fourier.py`,
`test_stream_bars.py`, `test_linear_constraints.py`, `test_ewridge_bounds.py` (the `gram.solve` parts); the CHANGELOG's
Unreleased entries, `docs/FEATURES.md` and `docs/WINDOWS.md` for these surfaces.

Evidence is in `.claude/coord/584/P6-evidence/` (`*.py` with its `*.out`). The runtime checks ran the Python of
3d174eac1 against the native module built in slot 2 (fix-584-M1: 3d174eac1 plus kalman fixes, which touch none of
this part); `P6-evidence/README.txt` says how to rebuild that copy. Nothing was built.

## Verdict

The part is sound where it has math of its own. `bspline` is scipy's design matrix to 1e-15 at every degree,
`natural_spline` is R's `ns` (the same reflectors, so the same signs) and spans the natural cubic space,
`interactions` is scikit-learn's column order, `calendar_fourier` is statsmodels' to the bit in ns, us and ms,
`fourier`'s integer reduction is exact for negative clocks, and `gram.solve`'s constrained and bounded solves agree
with a KKT solve and scipy to 1e-15. The pushdowns of all four stream sources leave the output unchanged, under
every operator kind and `like=`. What is wrong is at the edges of the newest surfaces, `rp.stream.bars` first: it
computes `nan_max` as `max` without saying so, it is the one stream function with no typed overloads (its own
docstring example fails mypy, and so does `merge`'s), three of its refusals are a JSON parser's or Polars' own, and
it and `merge` lack the spent-source warning the other sources give. `calendar_fourier` gives NaN on a `Date` clock
with an hourly unit where statsmodels gives (0, 1). `gram.solve` checks `constraints` with a second implementation
of the spec's rule, and the two disagree. The docs say `fourier` is statsmodels' `Fourier` "to the last bit" in
three places, which holds only inside one period, and `rp.stream.bars` has no guide. No finding is a wrong number
in a default path.

Counts: BUG 8, PRINCIPLE 6, TEST 1, DOC 3, USER 0.

## Findings

### P6-1 BUG: a bar's `nan_max` and `nan_min` are computed as `max` and `min`

`stream.py:970-976` (`_bar_aggregates.walk`).

Polars serializes `pl.col("x").max()` and `pl.col("x").nan_max()` as one node, `{"Agg": {"Max": {"input": ...,
"propagate_nans": false|true}}}`. The walker takes `body["input"]` and drops `propagate_nans`, so both become the
bar's `max`. The docstring says each aggregate "gives what Polars' `group_by` gives over the bar's rows".

Failure (`bars_aggs.out`): `x = [1, NaN, 3, null, 5, NaN]`, bars of three rows,
`nhi=pl.col("x").nan_max()`: bars give `[3.0, 5.0]`; Polars' `group_by` gives `[NaN, NaN]`. The same for `nan_min`.
A caller who asked for the NaN to show gets a number.

First principles: an aggregation the bar does not compute is refused by name, as `mean` and `last_non_null` are;
a flag that changes the result is part of the aggregation. Fix: refuse `propagate_nans: true` naming `nan_max`
(or carry it to the Rust side and compute it); read every key of the node, and refuse a key not known, so a flag
a later Polars adds cannot be dropped the same way.

### P6-2 BUG (type hints): `bars` returns a union, and `merge`'s overloads give a union for queries and for a dict

`stream.py:1024-1048` (`bars`, no `@overload`), `:1483-1510` (`merge`), `ops.py:3806-3807` (`mstl`).

`embargo`, `refresh_time` and `with_windows` each have a `LazyFrame -> LazyFrame` and a `DataFrame -> DataFrame`
overload. `bars` has none, and `merge` has one for `*frames: pl.DataFrame` and a catch-all returning the union.

Failure (`typed_snippet.out`, mypy over the package, which ships `py.typed`):
- `rp.stream.bars(df, ...).rows()`, the docstring's own example: `Item "LazyFrame" of "LazyFrame | DataFrame" has
  no attribute "rows"`.
- `rp.stream.merge(lf, lf, clock="t").collect()`, the call the function is for: `Item "DataFrame" ... has no
  attribute "collect"`.
- `rp.stream.merge({"quotes": df, "trades": df}, clock="t").rows()`, the docstring's own example: the same error.
- `rp.ops.mstl("x", periods=(24, 168))`: refused as not a `list[int]`, though the body takes any iterable
  (`list(periods)`); every other sequence parameter here is `Sequence[...]`.

Fix: two overloads for `bars`; for `merge`, overloads for `*frames: pl.LazyFrame`, `Mapping[str, pl.DataFrame]` and
`Mapping[str, pl.LazyFrame]` before the catch-all; `Sequence[int]` for `periods` and `windows`.

### P6-3 BUG: `calendar_fourier` gives NaN on a `Date` clock under `freq="1h"`

`_fourier.py:367-370`.

On a `Date`, `start.dt.offset_by("1h") - start` is 0, so the share is `0 / 0`. A `Date` is midnight, where the
hour's share is 0.

Failure (`fourier_check2.out`): `calendar_fourier("t", freq="1h", order=1)` on `[2026-01-01, 2026-01-02]` (`Date`)
gives `(nan, nan)` on each row; statsmodels' `CalendarFourier("h", 1)` on the same dates gives `(0.0, 1.0)`, and so
does this function on the same instants as a `Datetime`. A NaN feature is a missing one, so a bank fed the terms
skips every row with nothing said.

Fix: read a `Date` as its `Datetime` before truncating when the unit is below a day (or always), so the term is
`(0, 1)`; test `Date` against statsmodels for all six units.

### P6-4 BUG: three of `bars`' refusals are not the library's

`stream.py:1339-1353` (threshold), `:1362-1371` (spans), `:1391` (`json.dumps`).

Failures (`bars_aggs.out`, `stream_probe.out`):
- `gap_cap=float("inf")` or `max_span=float("inf")`: `ValueError: invalid bars: gap_cap: expected value`. The span
  goes into the JSON as `Infinity`, which the Rust reader's parser refuses. `with_windows` maps the same value to
  `"inf"` (`_clock_value`), and an infinite cap is how a spec says no cap.
- `threshold=float("inf")`: `invalid bars: threshold.value: expected value`, where 1e101 gets the range message.
- `threshold=float("nan")`: "threshold nan is not exactly a double. Give ... an integer up to 2^53", because
  `float(nan) != nan`.
- `max_state_bytes="1MB"` (or `1.5`, `True`): a plain `ValueError`, where the package's contract gives a wrong type
  `TypeError`, and `_formula.py` gives the same parameter `WrongTypeError`.

Fix: an infinite `gap_cap` or `max_span` is no cut (drop the key); check the threshold's finiteness and range in
Python before the exactness test; split the type test from the range test.

### P6-5 BUG: an operator in `bars`' `quantity`, `threshold` or an aggregate fails as Polars' missing column

`stream.py:1309-1322` (`column_of`), `:984` (an aggregate's input).

`_formula.to_tree` and `_formula._walk` read an operator's stand-in column as its node and accept it, so the
expression reaches Polars with a column no frame has.

Failure (`bars_probe2.out`): `rp.stream.bars(trades, clock="t", kind="imbalance",
quantity=rp.ops.tick_sign("price") * pl.col("size"), threshold=5.0)` raises Polars'
`ColumnNotFoundError: unable to find column "@po:[\"tick_sign\",[\"col\",\"price\"]]"`, with a resolved plan
under it. `tick_sign`'s docstring (`ops.py:2226-2229`: the signed volume "an imbalance bar ... reads") and the
CHANGELOG (1091-1093: "it feeds `rp.stream.bars`' imbalance bars") point a reader at this call. The same for
`threshold=` an operator and for an operator under `.last()` in an aggregate.

First principles: a part that holds an operator is refused where it is read, naming the operator and the remedy,
as `_row_input` does (`_formula.py:1511-1532`). Better still, since `tick_sign` and `increment` are row operators
that carry two numbers a group, `bars` could compute a step operator in `quantity` itself; until then refuse it.
Fix: after each `to_tree`, refuse `operators(tree)` and `holds_invert(tree)` by name: "add it as a column with
rp.stream.with_windows first, and pass that column". Add the two-call form to `bars`' examples.

### P6-6 BUG: `bars` and `merge` give no warning on a spent single-use source

`stream.py:1400-1404` (`bars`: the order check alone), `:1786-1794` (`merge`: the same). The comment at
`:816-818` says `merge` makes both plan checks.

Failure (`stream_probe.out`, a Python source that gives its rows once, run once before): `with_windows` and
`lf.rheon.fit_predict` each give 0 rows and a `ConsumedSourceWarning`; `refresh_time` has the same check. `bars`
gives 0 bars and says nothing. `merge({"a": spent, "b": rows})` gives 5 rows, all of `b`, and says nothing: a
merged stream missing one of its streams looks like a quiet stream.

Fix: the same check in both (`read == 0` for `bars`; for `merge`, a stream that read no row, named in the
warning), and correct the comment.

### P6-7 BUG (rare): `bars(final=True)` under a slice drops open bars from the output and from the state

`stream.py:1457-1461`.

When the input ends before the slice is met, `finish()` empties every open bar and `head(n_rows - seen)` then cuts
the ones past the slice. They are in neither the output nor the saved state, which "holds none open".

Failure (`stream_probe.out`): ten rows, two groups, `threshold=4`, `final=True`, `save_state`, `.head(3)`: the run
returns `(g0, bar 0)`, `(g1, bar 0)`, `(g0, bar 1 open)`; `(g1, bar 1)`, holding the row at `t = 9`, is dropped. The
run resumed from that state starts both groups at bar 2. The docstring's rule for a slice is that the state is
the state after the last bar returned.

Fix: under a slice, finish only the bars the slice still wants and keep the rest open in the state (or refuse
`final=True` under a slice that the feed did not meet).

### P6-8 BUG (small): four refusals and one overwrite in the stateless builders

- `_fourier.py:222-247`: `fourier("t", period=np.int64(24), order=1)` raises `TypeError: 'int64' object is not an
  instance of 'str'`, PyO3's message with no function or parameter. A numpy integer is an integer everywhere else
  in the package (`numbers.Integral`). The same test (`isinstance(order, int)`) refuses a numpy `order`, by name.
- `_basis.py:907-923`: `interactions` checks an output's name against the other outputs and never against the
  inputs. With columns `a`, `b` and `a_x_b`, `df.with_columns(rp.ops.interactions(["a", "b", "a_x_b"]))` replaces
  the input column `a_x_b` (10, 20) with `a * b` (3, 8) and says nothing (`basis_check.out`). Refuse an output named
  as an input.
- `_basis.py:50-57`, `:860-867`: a `str` input is `pl.col(input)` unchecked, so `"*"` or `"^a.*$"` expands to several
  columns and fails as Polars' `DuplicateError` on `'*_hinge_0'`. The multiple-outputs check runs for a `pl.Expr`
  alone; run it on the built expression for both.
- `_fourier.py:86-92` with `:367`: `calendar_fourier` on a column that is not temporal says "but the period is a
  duration. Use a temporal clock, or an integer clock with an int period", which is `fourier`'s advice: this
  function has no period and takes no integer clock.
- `stream.py:2697`: `save_checkpoint(folder, ...)` raises "rp.stream.save_checkpoint: save_state '...' is a
  folder", and an empty path "save_state '' names no file. Name a file, such as 'run.state'": its parameter is
  `path` (`stream_probe.out`). Give `_save_path` the parameter's name.

### P6-9 PRINCIPLE: `gram.solve` checks `constraints` with a second implementation, and the two disagree

`gram.py:1681-1772` (`_parse_constraints`), against the native check a spec's `constraints` goes through.

The bounds are checked natively (the refusals in `gram_check.out` are the native ones), so a spec and `gram.solve`
say one thing. The constraints are checked again in numpy.

Failure (`constraint_rank.out`), the same `(R, r)` given to `rp.spec.ewridge(constraints=)` and to
`rheon.gram.solve(bank.gram(...), constraints=)`:

| `(R, r)` | the spec | `gram.solve` |
|---|---|---|
| rows `[1, 1, 0]`, `[1, 1, 1e-15]` | accepted | refused, "linearly dependent" |
| `R = [[True, False, False]]` | refused, `TypeError` | accepted |
| `R` of one axis, a scalar `r`, text | `TypeError` | `ValueError` |
| a row `[1e200, 1e200, 0]` or `[1e-200, 1e-200, 0]` | refused as "all zeros (or overflows its norm)" | the same, with numpy's `RuntimeWarning: overflow` leaking |

So a bank fitted under constraints can export a Gram that `gram.solve` refuses to solve under them. The last row
is wrong in both: scaling a row and its right-hand side changes no constraint, and the row's norm is finite; only
its square is not.

First principles: one rule, one place. Fix: `gram.solve` hands `(R, r)` to the native validator the spec uses (as
the bounds do), and the rank test scales each row by its largest entry before any square. Then the two-sided
tests of that rule hold both callers.

### P6-10 PRINCIPLE (537; for X3, P4a, P4b): `merge(group=)` and `refresh_time(group=)` keep a state per group with no cap and no close

`stream.py:1512-1523` (`merge`'s signature), `:528-543` (`refresh_time`'s).

`bars` has `max_state_bytes`, `max_total_bytes` and `group_close="monotone"`. The other two have none of the
three, and `refresh_time`'s docstring gives `group` as "such as a trading day", a key that only grows.

Measured (`state_growth.out`, the saved state for 10, 100, 1,000 and 10,000 groups of four rows):

| call | bytes at 10,000 groups | a group |
|---|---|---|
| `refresh_time(group="day")`, two series | 1,037,914 | 104 |
| `merge(group="day", carry=["x"])` | 808,933 | 81 |
| `with_windows(group="day")`, one `ewm_mean` (P2-9) | 5,300,444 | 530 |
| `bars(group="day")` | 1,579,314 | 158 |
| `bars(group="day", group_close="monotone")` | 584 | 0 |

The growth is with the stream's length for a key like a day, which the rule on bounded state excludes. Fix: the
same three parameters on `merge` and `refresh_time` (a monotone key closes the groups before it; a cap refuses a
new group past it, naming it), or, at the least, the state's size as a function of the groups in each docstring.

### P6-11 PRINCIPLE: the stateless builders do not share one interface

`_fourier.py:127-133`, `:261`, `:284-285`, `:289`; `_basis.py:388-396`; `ops.py:2813` (`ewm_profile`).

- **Output names.** `fourier`'s docstring names its columns `{clock}_sin{i}_{period}`. The label is the period's
  canonical text: `period="1w"` gives `t_sin1_7d`, `"24h"` gives `t_sin1_1d`, `timedelta(hours=36)` gives
  `t_sin1_1d12h` (`fourier_check.out`). `calendar_fourier(freq="1w")` gives `t_cal_sin1_1w`. A reader who selects
  `t_sin1_1w` gets Polars' missing column.
- **No `prefix`.** `bspline`, `natural_spline` and `hinge` take `prefix`; `fourier` and `calendar_fourier` do not,
  so the weekly terms at two origins in one `with_columns` are a duplicate-name error, and the caller has to
  rename each expression by hand.
- **Two words for one count.** The number of sine and cosine pairs is `order` in `fourier` and `calendar_fourier`
  and `harmonics` in `ewm_profile`, in one module. `order` is also `sarima`'s `(p, d, q)` and a moment's order here.
- **`freq`.** The value is a Polars duration string (`"1mo"`, `"1q"`), which Polars names `every`
  (`dt.truncate(every)`, `group_by_dynamic(every=)`); `freq` is statsmodels' word for a pandas offset (`"ME"`).
- **`input`.** The basis builders take a name or an expression; the Fourier builders take a name alone (the
  dtype is read through a selector), which the docstring does not say is why.

Fix: name the columns by the period as written when it is text (or state the canonical rule and show `"1w"`
giving `7d`); give both Fourier builders `prefix`; one word, `harmonics`, for the count; `every` for the calendar
unit. None is released.

### P6-12 PRINCIPLE (cost): `bspline`'s expression doubles with each degree

`_basis.py:36-37`, `:226-276`.

`_MAX_DEGREE = 10` is said to keep "the Cox-de Boor expression graph compact". The recursion is written as a
tree: each basis of degree `p` holds two of degree `p - 1`, and Polars evaluates the tree, not the shared graph.

Measured (`basis_cost.out`, 12 knots, 100,000 rows, the streaming engine, load 7-9):

| degree | serialized expression | a row |
|---|---|---|
| 3 (default) | 0.14 MB | 80 ns |
| 5 | 0.60 MB | 354 ns |
| 7 | 2.44 MB | 1,540 ns |
| 10 | 19.64 MB | 15,283 ns |

A B-spline of degree `d` has `d + 1` nonzero functions at a point, each a polynomial of degree `d` on its span,
so the work a row needs is `O(d^2)`. First principles: build each basis as its pieces, `when x in span j then
p_ij(x - k_j)`, the coefficients found exactly at build time in the span's own coordinate (as `_bspline_scalar_eval`
already evaluates the boundary values), which is `O(K d^2)` in all and keeps the 1e-15 agreement. The default is
cheap as it stands, so this ranks last among the fixes; until then say in the docstring that the cost doubles a
degree.

### P6-13 PRINCIPLE: `lf.rheon.fit_predict` warns of skipped rows once a chunk, the stream functions once a run

`_frame.py:1009-1068` (the source feeds the bank a chunk at a time and each feed warns); `stream.py:890-891`,
`:1462-1463`, `:1847-1848`, `:2600-2601` (one warning after the input).

Measured (`step_back_notices.out`, 12 rows with 4 stale ones, `on_step_back="skip"`, `chunk_size=3`): `with_windows`,
`bars`, `refresh_time` and `merge` each give one `ReadinessWarning`, "skipped 4 stale rows". `lf.rheon.fit_predict`
gives four, "skipped 1 stale row" each. `chunk_size` "changes no output", and under `-W error` it changes which
row the query stops at. A query run is one run: the namespace should hold the counts and warn once, at the
input's end, as the stream functions do. (`ModelBank.fit_predict` called a chunk at a time warns a call, which
is right: the caller made the chunks.) The CHANGELOG's "one summary `ReadinessWarning` per chunk" (543) is then
wrong for the four stream functions today, and right for none after the fix.

### P6-14 PRINCIPLE (small): `rp.ops.ewm_moments` cannot name a column whose name ends in `@` and a number

`_formula.py:1100-1107`; `_spec_moments.py:21-27` for the spec's rule.

A leg `"x@1"` is `x` lagged 1. The spec's builder reads a key that is one of `features` whole, so a column named
`bid@1` can be a leg there. The operator has no `features`, so `{"bid@1": 2}` is always `bid` lagged 1: with both
columns in the frame it reads the wrong one and says nothing, and with `bid@1` alone it reports `bid` missing.
Structure in a name needs a way out. Fix: take a leg as a `(column, lag)` pair too, `{("bid@1", 0): 2}`, the text
form staying as the short one; or refuse a key whose whole text is a column of the frame and whose head is too.

### P6-15 TEST: cases no test holds

- `bars`: `nan_max`/`nan_min` (P6-1); an infinite span and a NaN or infinite threshold (P6-4); an operator in
  `quantity` (P6-5); `final=True` under an unmet slice with `save_state` (P6-7); a spent source (P6-6, `merge` too).
- Types: no test type-checks a call of `bars`, `merge`, `with_windows` or `refresh_time`
  (`tests/test_kwargs_typing.py` pins the spec builders' `**common` alone). Run mypy over the docstring examples
  of `rheon.polars.stream`, which would have caught P6-2.
- `calendar_fourier` on a `Date` for each unit, against statsmodels (P6-3); `fourier`'s names for a duration
  period (`test_fourier.py:77` pins an integer period's alone); a numpy integer period; two origins in one frame.
- `gram.solve(constraints=)`: of `_parse_constraints`' eleven refusals one is tested through `gram.solve`
  (`test_linear_constraints.py:384`, dependent rows). None of the NaN returns of `_ridge_solves_constrained` is
  (`m_mat` singular, a column `standardize` dropped under a constraint: `gram_check.out` shows all-NaN), nor
  `constraints` with `features=`, with a ridge grid, or on a within-pooled Gram (each checked here against a KKT
  solve and found right).
- `interactions`: an output named as an input (P6-8); a `str` input holding a wildcard.
- For X5: `test_fourier.py` holds the sines to numpy's `sin` bit for bit, "because numpy's `sin` and Rust's are
  the platform's libm here". numpy picks its `sin` by the CPU it runs on, so the equality is a property of the
  runner. Python's `math.sin` is the platform's libm on every runner and would hold the same claim.

### P6-16 DOC: `fourier` is not statsmodels' `Fourier` "to the last bit" as three documents say

`CHANGELOG.md:987-988`, `docs/FEATURES.md:164`, `docs/WINDOWS.md:577-579`. The docstring is careful
(`_fourier.py:152-153`: "`Fourier(n, 1).in_sample` at the same phase"), and the module docstring says only the
calendar terms are to the bit (`:31-32`).

Measured (`fourier_check2.out`): over one period at order 1 the terms equal statsmodels' bit for bit (periods 7,
24, 365, 1,440, 86,400). Against `Fourier(24, 3).in_sample` over 400 periods, 17% of the values are equal and the
largest difference is 1.8e-12, because statsmodels multiplies the unreduced position and its angle's rounding
grows with the row. A reader who checks the claim sees a mismatch and takes this library for the one in error.
Say what is true: the same definition; equal to the bit at the reduced phase; statsmodels' own terms drift from
these as its index grows, 1.8e-12 after 400 daily periods of hourly rows.

### P6-17 DOC: `rp.stream.bars` has no guide

`docs/FEATURES.md:179` gives `WINDOWS.md` as the guide for `rp.stream.bars`. `WINDOWS.md` does not hold the word
(`grep`), and no page under `docs/` or `docs/how-to/` does but the feature index and TESTING. `merge` has a
how-to. A bar is a new kind of stream with its own questions (which clock a bank learns a bar at, imbalance bars
from `tick_sign` in two calls, a threshold from a column, resuming), all answered only in the docstring. Write
the how-to and link it from the index.

### P6-18 DOC: counts, tables and names the newer code left behind

- `stream.py:2181`, `:2196`: `like` takes the clock settings, "all six above", and "the six clock keywords": there
  are seven since `on_step_back` (`_CLOCK_KEYS`, `_WINDOW_KEYS`). `ops.py:221-224` lists six, without it.
- `ops.py:26-132`: "Every operator is defined once ... and held to it in the tests", over a table without
  `cross_mean`, `cross_std`, `cross_rank`, `cross_quantile`, `cross_ref`, `ewm_profile`, `stl`, `mstl` and `invert`.
  The module's opening paragraph names none of the cross-group operators, the profile, the decompositions or the
  Fourier terms.
- `rheon/polars/__init__.py:36-42`: the table of modules gives `stream` as late targets, series at their own
  times and EW windows, and `ops` as "the window operators": no `merge`, `bars` or checkpoint, and no stateless
  builders.
- `CHANGELOG.md:1148`: the entry that adds `merge` says "with `by`", the name before the rename to `group` (186).
- `_fourier.py:216`, `:356`: messages start `fourier:` and `calendar_fourier:`, where the CHANGELOG (217) says an
  operator's message names it by its `rp.ops` path, as `_basis.py`'s do.
- `stream.py:2656`, `:2665`: `save_checkpoint` refuses "a name given twice", which a mapping cannot hold.
- `stream.py:1136`: `bars`' docstring gives `max_state_bytes` as "256 KiB"; the operators' docstrings give the same
  number as "262144 (256 KB)". One unit.

## Checked and found sound

- `bspline` against `scipy.interpolate.BSpline.design_matrix`: degrees 0 to 10, 2 to 9 knots, at the knots and
  between, worst 1.0e-15; at knots offset by 1.7e9, 2.2e-16; partition of unity; `"constant"`, `"linear"` and
  `"null"` on null, NaN and both infinities (`basis_check.out`, `basis_cost.out`).
- `natural_spline`: second derivative to 0 at both boundary knots, linear and C1 past them, `K` or `K - 1` columns
  of full rank, scipy's natural `CubicSpline` in its span to 1e-9, and R's `ns` formula by numpy's QR to 2.7e-15
  with the same signs (row scaling leaves the reflectors unchanged); two knots give the linear space.
- `interactions` against `PolynomialFeatures`, degrees 2 to 4, with and without self products, order and values.
- `fourier`: floor mod for negative integer clocks and a nonzero origin, exact against Python integers; clocks
  before 1970; the Monday origin of a whole-week period; a zoned clock on its wall clock across a DST change; null
  in, null out; no Python function in the plan for an accepted clock; it streams.
- `calendar_fourier` against `CalendarFourier` for all six units on ns, us and ms `Datetime` clocks: bit-equal.
- `gram.solve(constraints=)` against a KKT solve: ridge 0 and 0.5, `standardize`, no intercept, `features=`, a ridge
  grid, `q = k`, a within-pooled Gram (intercept NaN), a collinear pair identified by its constraint; the
  bounds against scipy's `lsq_linear` (4e-16) and `coef_sum` against SLSQP (1.7e-8, SLSQP's tolerance); the
  bounds' refusals; `_held`'s algebra for a side with no weight on a target; `coef_stats`' bias term; `_check_shapes`.
- The stream sources' pushdowns (`projection.out`): `with_windows` under `select` of every output and of each one,
  for fifteen operator kinds (weights, `since`, `where`, lagged legs, `event`, `invert`) and under `like=`; a
  filter, a slice, each order of the two, `tail` and an offset slice, for `with_windows`, `bars`, `merge` (with
  `carry`) and `refresh_time` (with `age`); `merge` against the diagonal concat's stable sort; the streaming engine.
- `_formula.py`'s reader under the installed Polars 2.0.0: 34 accepted forms round-trip through `to_tree` and
  `from_tree` to equal frames; 32 refused forms, `log1p` among them, are each named by the reader's word
  (`formula_reader.out`).
  `operators`, `columns`, `holds_invert` and `_invert_nodes` walk every node kind, an invert's parts included.
- `with_windows(like=)`: a spec's numeric `session_gap`, `"reset"`, a spec with no features (`garch`), and the
  refusal of a clock keyword beside it. `_restart_setting`, `_check_on_step_back`, `_clock_value`.
- `save_checkpoint` and `load_checkpoint`: a bank, bytes and a path as a stage; an empty mapping, an empty name, a
  missing folder; the two docstring examples.
- `_frame.py`'s diff: `_read_state` on bytes, `_save_path`'s new refusals, `coef_prior` among a spec's columns,
  `discard_closed` (a `fit_predict` run's bank is its own, so dropping its closed rows loses nothing), the
  namespaces forwarding `on_step_back`.
- `rheon/polars/__init__.py`: the seven root operators forward with a `RheonDeprecationWarning` and leave
  `__all__`; the three old `rewm_*` names refuse. `rheon/__init__.py` is unchanged since 2.0.0.
- Every docstring example of `bspline`, `natural_spline`, `hinge`, `interactions`, `fourier`, `calendar_fourier`,
  `bars` and `merge` gives the output printed under it (`doc_examples.out`). No public docstring or message in the
  part cites the plan, a task or a record; no pandas in the package.
- Rule 9 as it stands at 3d174eac1 (a zero-weight row counts in no clock): `bars`' `weight` and `embargo`'s
  docstring say it; `merge` and `refresh_time` read no weight and say so.
- 552: the part holds no fixed row count. `_MAX_DEGREE`, `_MAX_INTERACTION_DEGREE` and `MAX_HARMONICS` are caps on
  a shape, and the thresholds in `_ridge_solves_constrained` (`1e-12`, `1e14`) are on a condition.
