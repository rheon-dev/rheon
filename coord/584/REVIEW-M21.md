# REVIEW M21: the sketches (`ddsketch`, `tdigest`, `psquared`, `held_median`, `tails`)

Read at 3d174eac1, every changed line of `crates/rheon-core/src/{ddsketch,ddsketch_model,tdigest,tdigest_model,psquared,held_median,tails}.rs`,
their test modules, the rheon-polars wiring (`spec.rs`, `spec/models.rs`, `stream/model_cfgs.rs`, `stream/state_cap.rs`,
`bank/refusals.rs`, `bank/fields.rs`, `stream.rs`'s `beyond`), the two Python builders, `tests/test_ddsketch.py`,
`tests/test_tdigest.py`, the contract, golden and fixture cases, MODELS/OUTPUTS/FEATURES/CHANGELOG and the two design
records. Nothing was built; every number below is from a Python port in `.claude/coord/584/M21-evidence/`.

## Verdict

The mapping, the merge rule, the P² recursion and the two small repairs (`held_median`, `tails`) are right, and the
plain (never-forgetting) forms are well tested against the packages. The defects are in what was added around them.
The windowed `ddsketch` keeps `W_t`, `S_t`, `n_eff` and the bucket weights as running sums it subtracts from, with
nothing that re-sums them: one row of weight 1e9 among unit weights leaves `S_t` at 0 for good, so every level is
null for the rest of the stream (M21-1), and the windowed and decayed forms are not in the recovery contract that
would have caught it. A clock window's `withheld_reason` is read from the state before the rows that leave at the row
are taken out, so its nulls carry no reason (M21-2). `tdigest` accepts any level in (0, 1) but on `k_1` cannot resolve
one inside its outer centroid: on a Pareto stream `q0.9999` read 95.8 where the exact is 39.0, with its tail mean on
the wrong side of it (M21-3); and each read compresses a copy of rows the state holds exactly, which costs both
accuracy and most of the kind's 126M-instruction budget (M21-4). Two size checks wrap in a release build (M21-5).
Three decisions deserve a better answer: refusing the median, building a window that can never report its level, and
the stated reason a t-digest takes no decay (M21-6, 7, 8).

Counts: BUG 7, PRINCIPLE 6, TEST 6, DOC 5, USER 1.

## Findings

### M21-1 — BUG — a windowed `ddsketch` never recovers from one large weight
`crates/rheon-core/src/ddsketch_model.rs:484-511` (`pop_oldest`: `(target_w - w).max(0.0)`, `(target_w2 - w*w).max(0.0)`,
`(w_sum - w).max(0.0)`), `crates/rheon-core/src/ddsketch.rs:287-302` (`Store::remove`, line 300).

What is wrong: under `window_rows` or `window_size` the three sums and each bucket's weight are running sums a leaving
row is subtracted from. They are set back to an exact 0 only when the target's (or bucket's, or ring's) row count
reaches 0, which a full row window never does. A weight large enough to absorb the others' low bits takes those bits
with it when it leaves, and nothing puts them back.

Failure (ported line for line, `M21-evidence/window_cancellation.py`, `.out`): `window_rows = 25`, unit weights, one row
of weight `w` at row 60, read at row 199 (the row left 114 rows earlier). Exact `W = S = 25`, Kish 25.

| `w` | `n_eff` | `W_t` | `S_t` | Kish `n_t` | level 0.25 |
|---|---|---|---|---|---|
| 1e6 | 25 | 25 | 25 | 25 | reported |
| 1e8 | 25 | 25 | 24 | 26.04 | reported, `n_t` off for good |
| 1e9 | 25 | 25 | **0** | **0** | **null for the rest of the stream** |
| 1e17 | 32 | 32 | 0 | 0 | null; `weight_sum` 32, bucket weight 32 |
| 1e100 | 0 | 0 | 0 | 0 | null; `weight_sum` 0 |

`S_t` holds `w²`, so it breaks at a weight ratio near 1.3e8 (`w² > 2^54`), far inside `INPUT_BOUND = 1e100`, which
`model.rs:627-633` promises a model returns from "once such a row has decayed". After it, `S_t` reads `0 → 1 → 0` every
row, `effective_rows` is 0 at every read, every level and tail mean is NaN with `level_beyond_sample`, and at 1e17
`weight_sum` and the quantiles' bucket are wrong too. The decayed form heals (it never subtracts); a clock window heals
only if its ring empties.

First principles: a sum maintained by subtraction is exact only while no operand has absorbed another's bits; the ring
holds every row's weight and slot, so the exact sum is always available. The condition to act on is the cancellation
itself, not a row count.

Fix: in `pop_oldest`, when the removed weight dominates what is left (`w > 2^k · (W - w)` for the weight, the same on
`w²` for `S_t`, and on the bucket in `Store::remove`), re-sum `w_sum`, `W_t`, `S_t` and the touched buckets from the
ring; add the row- and clock-windowed forms to `recovers_from_bounded_extremes` as `Recovery::Twin` (M21-13).

### M21-2 — BUG — a clock window's withheld levels carry no `withheld_reason`
`crates/rheon-polars/src/stream.rs:4570` (`beyond = has_levels && inst.model.get().beyond_sample()`, "read before the
step"), `crates/rheon-polars/src/stream/any_model.rs:736-741`, `crates/rheon-core/src/ddsketch_model.rs:345-350` against
`:642-646` (`trim(key)` then `read_into`).

What is wrong: `beyond_sample()` reads `effective_rows` from the state as the last row left it. A clock-windowed
`ddsketch` takes out the rows that have aged past the window at this row's stamp inside `step_into`, before the read.
The reason is decided on more rows than the read sees.

Failure: `ddsketch(quantiles=[0.4], window_size=25, clock="t")`, rows 13 apart. Before each step the ring holds the two
previous rows (`n = 2`, 0.4 identified, `beyond = false`); the step drops the row now 26 old and reads one row
(`0.4·2 < 1`), so `q0.4`/`es0.4` are null on every row with `withheld_reason` null. The same after any gap longer than
the window. The docstring promises `"level_beyond_sample"` on exactly such a row. A row window is not affected (its row
leaves after the add). No test reads the reason under a clock window (`tests/test_ddsketch.py:452-468`).

Fix: decide the reason from the row's own report (a level slot that is NaN, as `hawkes`' `unidentified` is read from
the row), or give `beyond_sample` the row's stamp and read the window as it stands there, as `read_ahead` does.

### M21-3 — PRINCIPLE — `tdigest` reads levels its compression cannot resolve, and their tail mean lands on the wrong side
`crates/rheon-core/src/tdigest.rs:370-383` (the end pieces of `read`), `:345-367` (`tail_mean`),
`crates/rheon-core/src/tdigest_model.rs:101-107, 155-157` (any level in (0, 1); only the sample is checked).

What is wrong: on `k_1` the outer centroid holds up to `N sin²(π/δ)` rows (9.9e-4 of the stream at δ = 100; 749 rows
at N = 1e6). A level whose rank falls in its outer half is read by a straight line from the centroid's mean to the
all-time minimum or maximum. `level_identified` asks only whether the *rows* identify the level; nothing asks whether
the *digest* does. The tail mean, by partial mass, is the outer centroid's mean there, so it sits inside the quantile.
This is the defect the design record found in the first ES ("the end pieces run ... to the largest row over half that
centroid's weight") and fixed for ES only; the quantile still has it.

Failure (`M21-evidence/tdigest_port.py`, `.out`; N = 1e6, δ = 100):

| stream, level | `q` | exact `q` | `es` | exact `es` |
|---|---|---|---|---|
| Pareto(2.5), 0.9999 | **95.83** | 39.00 | 39.88 (**below `q`**) | 62.67 |
| Pareto(2.5), 0.999 | 17.79 | 16.03 | 24.81 | 26.06 |
| normal, 0.0001 | −4.322 | −3.716 | −3.339 (**above `q`**) | −3.957 |
| normal, 0.0002 | −3.964 | −3.534 | −3.339 (above `q`) | −3.786 |

At δ = 200 the 1e-4 lower tail mean is still on the wrong side (−3.674 against `q` −3.708). The docstring's "rank error
at most 2.0e-3" is a statement about levels 0.01 to 0.99; at level 0.999 a rank error of 2e-3 spans the whole tail, and
the kind is offered for value at risk and expected shortfall, where 0.999 is an ordinary level.

First principles: `E[X | X ≤ q] ≤ q` holds for every distribution, so an estimate pair that breaks it is wrong whatever
the data; and a level is reportable only where both the sample and the sketch resolve it. The condition is in the state:
the level's rank lies in the outer half of an end centroid that holds more than one row.

Fix: withhold such a level with a reason (the same condition at every sample size, no count), or refuse at spec build a
level with `min(p, 1−p) < sin²(π/δ)/2` naming the compression that resolves it (`δ ≥ π / asin(√(2p))`: 223 for 1e-4);
clamp the boundary centroid's share of the tail mean to the quantile's side; state the resolved range in the docstring.

### M21-4 — PRINCIPLE — a `tdigest` read compresses a copy of rows the state holds exactly
`crates/rheon-core/src/tdigest.rs:303-308` (`settled`), `:316-338`; `budgets.toml:332-334` (126.0M instructions against
`ddsketch`'s 16.5M and `ar`'s 9.8M).

What is wrong: every read clones the buffer (up to `8δ` rows), sorts it and runs the merge pass, then reads the
compressed result. Compression exists to bound the state; applying it to a throwaway copy discards information the
state still holds. Until `8δ` rows have arrived (800 at the default) the buffer is the whole sample, and the read is
still an interpolation over about 53 centroids.

Failure (`M21-evidence/tdigest_small.py`, `.out`): with 200 to 799 rows held exactly, `q` is up to 2.3% and `es` up to
1.6% from the same read rule applied to the held rows themselves (Pareto, n = 799, level 0.99; normal n = 500 level 0.01:
1.8%). A bank of many groups with a few hundred rows each never leaves this regime. `class_metrics.rs:292` already takes
the exact points for the same reason (`exact_points`).

First principles: read the union of the centroids and the buffered rows as it stands (each buffered row a centroid of
its own weight): strictly more information, the same state, chunk invariance untouched. Kept sorted on insert (the same
order a stable sort gives), the read is one merge walk, `O(δ + buffer)` with no sort and no allocation.

Fix: read `centroids ∪ buffer` unmerged; keep the buffer sorted. It moves outputs (toward the exact value) and the
fixtures' buffer order, so it carries its measured cost per the layout rule; the design record already lists the cheaper
read as open (PLAN 545).

### M21-5 — BUG — two state-size checks wrap, so a huge setting passes them
`crates/rheon-core/src/tdigest.rs:153-156` (`max_bytes`), `crates/rheon-core/src/ddsketch_model.rs:139-146`
(`fixed_bytes`, `n as u64 * self.ring_row_bytes()`). No `overflow-checks` in `[profile.release]`.

Failure (`M21-evidence/overflow.py`, `.out`): `compression = 1e300` (any value ≥ 2^64, and any multiple of 2^60) computes
`max_bytes` = 72: `floor(c) as u64` saturates, `+ 1` wraps, `16 * pairs` wraps. It passes the 256 KB check; the first row
calls `reserve_exact(usize::MAX)` (`tdigest.rs:243`) and panics with a capacity overflow, a `PanicException` in Python
where a `ValueError` at the spec was promised ("no ceiling but `max_state_bytes`"). A debug build panics in `validate`
itself. `ddsketch(window_rows = 2**60)` with two targets (2^62 with one) computes a ring of 0 bytes and passes; the ring
then grows a row at a time with no check, since a row window's ring is counted only through `fixed_bytes`.

Fix: `saturating_mul`/`saturating_add` (or compare in `f64`) in both; test `compression` at 2^60, 2^64 and 1e300 and
`window_rows` at 2^60 on both sides. The same product is worth a grep in the other windowed kinds (X3).

### M21-6 — PRINCIPLE — a quantile sketch that refuses the median
`crates/rheon-core/src/tdigest_model.rs:108-115`, `crates/rheon-core/src/ddsketch_model.rs:171-178`; the coordinator's
decision, `docs/records/TDIGEST-DESIGN.md` ("exactly 0.5 refused by name").

What is wrong: 0.5 is refused because its tail mean has no side. The quantile at 0.5 is the best identified level there
is (reported from the first row), and the one most often asked for; `rp.ops.ewm_quantile`'s own benchmark reads 0.5. The
refusal's advice ("such as 0.49 or 0.51") hands the user a different quantile under the median's intent. The core
already reads 0.5 (`DdSketch::reads` "reads the upper"; `tests/test_ddsketch.py` LEVELS include it).

First principles: one output's ambiguity is no reason to withhold another that is well defined. Report `q0.5`; make
`es0.5` null with the reason stated in OUTPUTS (or fix its side by a stated convention).

Fix: accept 0.5 in both kinds, `q0.5_<t>` reported, `es0.5_<t>` null by design; drop the refusal and its tests.

### M21-7 — PRINCIPLE — a row window that can never identify a level builds, and writes null forever
`crates/rheon-core/src/ddsketch_model.rs:148-236` (`validate`); `tests/test_ddsketch.py:464-468` asserts the nulls.

What is wrong: Kish's size is at most the number of rows (Cauchy–Schwarz), so under `window_rows = N` a level with
`p (N + 1) < 1` or `(1 − p)(N + 1) < 1` is withheld on every row of every stream. `ddsketch(window_rows=10,
quantiles=[0.05])` builds and its output is null from the first row to the last; a test holds that as intended.

First principles: what the settings alone decide is checked at the call, as the ring's bytes are. A spec whose output
cannot be non-null is a mistake to name, not a stream to run.

Fix: refuse at spec build, naming the smallest window that reports the level (`N ≥ ⌈1/min(p, 1−p)⌉ − 1`: 19 for 0.05);
turn the test into the refusal's both sides (18 refused, 19 built). A clock window's rows are the data's, so it keeps
the per-row rule.

### M21-8 — PRINCIPLE — "a merging digest cannot take a row out, so it has no decayed form" does not follow
`crates/rheon-core/src/tdigest.rs:170-185` (`check_no_span`), `crates/rheon-polars/src/spec/models.rs:1242-1248,
3036-3044`, `python/rheon/_spec_tdigest.py:36-41`, `docs/MODELS.md:5330-5333`.

What is wrong: a window takes rows out; a decay does not. Decaying every row by the same factor multiplies each
centroid's weight by that factor and leaves its mean (a weighted mean of rows whose relative weights are unchanged),
and the merge rule reads only weight ratios. So the decayed t-digest is exact in the sense the decayed `ddsketch` is
rounded, and cheaper: with the decay kept as one running scale and each new row entered at `w / D` (forward decay, the
device `held_median.rs` already uses) a decay is `O(1)` a row and touches no centroid. `ddsketch`'s decay was refused on
the same argument and then built (the design record, parts 6-7); `tdigest`'s refusal kept the argument. The one real
wrinkle is `lo`/`hi`, the all-time extremes the end pieces interpolate to, which a decay does not age (M21-3's fix
removes that dependence).

Fix: either build the decayed form (state: one scale, or the per-row multiply as `ddsketch`), or keep the refusal and
state the true reason (not built; the extremes do not decay). The window refusal's reason is right as it stands.

### M21-9 — BUG — `level_identified` reports a level one row later than its mirror
`crates/rheon-core/src/tdigest_model.rs:155-157`.

What is wrong: the upper edge is tested as `(1.0 - p) * (n + 1.0) >= 1.0`, and `1 − 0.9` is `0.09999999999999998`.
Failure (`M21-evidence/level_identified.py`, `.out`): with equal weights 0.1 is reported from `n = 9` and 0.9 from
`n = 10`; 0.2 from 4 and 0.8 from 5; 0.0001 from 9,999 and 0.9999 from 10,000; 0.0005/0.9995 likewise. So
`quantiles=[0.1, 0.9]` writes `q0.1` and not `q0.9` on the tenth row. The tests hold the edge only at 0.05/0.95 and
0.01, where the rounding happens to fall right (`tdigest/model_tests.rs:60-70`).

Fix: test the upper edge without forming `1 − p`: `p * (n + 1.0) <= n` is symmetric on all 19 levels tried. Add 0.1/0.9
and 0.2/0.8 on both sides of their row to the Rust test and the bank test.

### M21-10 — BUG — two messages tell the user to "raise alpha", a parameter that no longer exists
`crates/rheon-polars/src/stream/state_cap.rs:131, 136`; `crates/rheon-polars/src/bank/refusals.rs:150, 154`.

The cap notice and the run's refusal for `ddsketch` say "Shorten window_size, or raise alpha" and "Raise alpha". The
parameter has been `relative_accuracy` since the naming pass (CHANGELOG:121). A user who follows the message gets
serde's unknown-field refusal. `budgets.toml:341` ("the default alpha") and the design record keep the old word too.
Fix: "raise relative_accuracy"; pin the word in `tests/test_error_messages.py`.

### M21-11 — BUG — `DDSKETCH_RELATIVE_ACCURACY` is not `tanh(1/128)`, and nothing uses it
`crates/rheon-core/src/ddsketch.rs:50-52`.

`pub const DDSKETCH_RELATIVE_ACCURACY: f64 = 0.007_812_341_060_101_111`, documented as "`tanh(1/128)`: `gamma = e^(1/64)`".
`tanh(1/128) = 0.0078123410581610138…`; the constant is 1.94e-12 above it (2.5e-10 relative), and its `gamma` is
`e^(1/64)(1 + 3.9e-12)`. The right value is `EW_QUANTILE_ALPHA` (`stats.rs:28`), which the bank's default and every test
use; this constant is public (`pub mod ddsketch`) and referenced nowhere. The default now has three definitions: two
Rust literals, one wrong, and Python's `math.tanh(1.0 / 128.0)` computed by the platform's libm at import and compared
with `==` (`_spec_ddsketch.py:16, 220`).
Fix: delete the constant or define it as `crate::EW_QUANTILE_ALPHA`; hand the Rust value to Python instead of
recomputing it.

### M21-12 — BUG — the bytes held against `max_state_bytes` are not the bytes held
(a) `crates/rheon-core/src/ddsketch.rs:232-236, 251-258`: `bucket_bytes` is 12 (16 windowed), but each live bucket also
holds an 8-byte representative in `reps` (not state, but memory) and the vectors' spare capacity. At the 256 KB cap an
unwindowed target holds about 21,000 buckets and 170 KB the check never sees. `tdigest` counts capacity; `ddsketch`
counts serialized length.
(b) `crates/rheon-core/src/tdigest.rs:242-244, 428-430`: the buffer is reserved exactly only when its capacity is 0. A
restored digest's buffer has capacity equal to its length, so the next pushes double it past `8δ` (500 held → 1,000;
up to 1,598), and `bytes()` passes `max_bytes()` for the rest of the run. `the_state_stays_within_its_bound`
(`tdigest/model_tests.rs:226-240`) runs only a fresh model.
(c) `tdigest.rs:243`: the full `8δ` buffer (12.8 KB a target at the default) is reserved on a group's first row, so
100,000 groups of ten rows hold 1.3 GB of empty buffer.
Fix: count `reps` (20/24 bytes a bucket); reserve when `capacity < buffer_cap`, growing by doubling capped at
`buffer_cap`; hold the bound in a test on a restored model at several buffer depths.

### M21-13 — TEST — the windowed and decayed `ddsketch` are outside the recovery contract
`crates/rheon-core/tests/model_contract/recovery_since_2_0.rs:128-131` runs `stays_finite_over` on the plain form only;
`expectile` runs all three of its forms as `Recovery::Twin(1e-6)` (`:58-66`). The two forms that forget are the ones the
contract is about, and the windowed one fails it (M21-1). `common.rs:304-305` still says `ddsketch`'s "decayed form is
refused". Fix: add `ddsketch` rows, clock and decayed as `Twin`; correct the comment.

### M21-14 — TEST — every window test uses whole-number weights
`crates/rheon-core/src/ddsketch/model_tests.rs:84-112` ("weights whole numbers, so every subtraction is exact"),
`tests/test_ddsketch.py:231, 364-401` (weights `1 + integers`, or 1). No test puts weights such as `uniform(0.1, 3)`
through a window and holds the reads, `weight_sum` and Kish's size to the exact window's within a stated bound, over
enough rows for the running sums to drift. The docstring's "the sketch is the one the window's rows alone build" is
exact only for such dyadic weights; say "within rounding" or re-sum (M21-1).

### M21-15 — TEST — the fixtures do not freeze every form of the `DdSketch` layout
`crates/rheon-core/tests/cases/mod.rs:4603-4647` ("the zero count stays empty on a linear target"),
`crates/rheon-core/tests/state_fixtures.rs:2239-2259`. Not frozen: a non-zero `zero_w`/`zero_n`, a `Slot::Zero` code and
a `Slot::ABSENT` code in the ring, `over: Some`, `warned: true`, `clock.on_rows`, `closed: Both`, `max_state_bytes:
Some`. Rule 5 asks for every form a layout can take, held non-empty by the decode test. Fix: give the windowed cases a
0.0 and an absent target, add an over-the-cap case, and list the paths.

### M21-16 — TEST — `tdigest` has no test that the tail mean is on its tail's side of the quantile, nor any level past 0.99
`tests/test_ddsketch.py:189` asserts `(es <= q) if p < 0.5 else (es >= q)` for `ddsketch`; `tests/test_tdigest.py` has
only "below the mean and above". All accuracy tests stop at 0.01/0.99 and N = 100,000, where M21-3 does not show.
Fix: the invariant at every tested level, and levels 1e-3 and 1e-4 at N = 1e6 on the heavy-tailed streams.

### M21-17 — TEST — a restored `ddsketch` whose ring disagrees with its sketches loads
`crates/rheon-core/src/ddsketch_model.rs:548-583` (`has_shape`). The ring's codes are checked for form, not against the
sketches: `target_n[j]` against the non-absent codes of target `j`, each bucket's `n` against its code's count, `zero_n`
likewise. A state with `target_n = 0` and a full ring loads; the first row to leave then underflows `target_n[j] -= 1`
and `zero_n -= 1` (a panic in a debug build, a wrapped count in release that never returns the sums to 0). Fix: count
the ring once in `has_shape`; add the case to `a_state_of_the_wrong_shape_is_refused`.

### M21-18 — TEST — the "numpy `inverted_cdf`" oracle is written by hand
`tests/test_ddsketch.py:92-108` (`_exact`): a `cumsum` and `searchsorted`. numpy 2.5.2 computes it:
`np.quantile(x, p, method="inverted_cdf", weights=w)` gave the same value at five levels on 10,001 weighted rows, and
`rp.ops.ewm_quantile`'s tests already call it (`docs/TESTING.md:217`). Fix: the library call for the quantile; the tail
mean has no library form and stays by hand.

### M21-19 — DOC — the `ddsketch` docstring describes a dense store
`python/rheon/_spec_ddsketch.py:180-184`: "one double a bucket from the smallest to the largest key held ... about 1,400
buckets". The stores are sparse, 12 bytes a live bucket (16 windowed), about 1,470 for that range (`ln(1e10)·64 =
1,474`), as the Rust docs and MODELS.md say. A dense store was tried and dropped (345 KB for two values).

### M21-20 — DOC — three figures for one measured rank error
`crates/rheon-core/src/tdigest.rs:73-75` (2.4e-3 at 100, 1.2e-3 at 200), `tdigest.rs:125-126` in an error message
("near 2.5e-3 ... near 1.2e-3"), `python/rheon/_spec_tdigest.py:56-58` and `docs/MODELS.md:5403` (2.0e-3 and 9.3e-4).
One measurement, stated once the same way; and its levels (0.01 to 0.99) beside it (M21-3).

### M21-21 — DOC — the refusals and docs point past the model that forgets
`tdigest.rs:177-183`, `psquared.rs:212-217`, `spec/models.rs:3036-3044`, `_spec_tdigest.py:31-33, 157-158`,
`docs/MODELS.md:5322-5324`, CHANGELOG:1229-1230: "use the windowed DDSketch (`ewm_quantile` with a `window_size`)". They
were written before the `ddsketch` kind existed. A user of `rheon.spec.tdigest` who wants forgetting wants
`rheon.spec.ddsketch(window_rows=…/window_size=…/half_life=…)`, the same output fields with a tail mean, not a window
operator that has none.

### M21-22 — DOC — smaller errors
- `docs/MODELS.md:5346`: `es_p,t = mean of Q_t over the tail past q_p,t`: the retired curve integral; `Q_t` is defined
  nowhere. The partial-mass rule is stated below it.
- `tdigest_model.rs:36-38` says levels are reported "from the 3rd row ... the 19th ... the 99th"; both docstrings and
  MODELS.md say the fourth, twentieth, hundredth (the row that first reads them). One wording.
- `docs/OUTPUTS.md:641-646`: `tdigest`'s rows say "(a window's, under a window)"; it takes none.
- `spec/models.rs:1261-1264`: the comment says the `ddsketch` settings are checked "under each decay the spec's grid
  gives"; the code checks the first (`decays.first()`); the rest are caught by `build_models` at `spec.rs:3607`.

### M21-23 — DOC — the module docs overstate the window
`ddsketch_model.rs:27-34` and the docstring: "a bucket whose rows have all left is exactly 0, so the sketch is the one
built from the rows left". True of an emptied bucket; a bucket still holding rows carries the rounding of every add and
subtract since it was last empty (M21-1, M21-14).

### M21-24 — PRINCIPLE (low) — `PSquared` ships and no spec reaches it
`crates/rheon-core/src/lib.rs:346`, `crates/rheon-py/src/lib.rs:1762`. PLAN 544 (2) asked for "P² as a quantile option";
what was built is a public core type, a test hook in the wheel and a `check_no_span` no spec calls. It has no error
bound, no weights and no forgetting, and both sketches dominate it here. Either wire it where it was meant or keep it
out of the public surface; as it stands its refusal text is unreachable.

### M21-25 — USER — two DDSketches at one accuracy
`EwQuantile` (`stats.rs`, behind `rp.ops.ewm_quantile` and the MAD scales; bucket from the float's bits, piecewise-linear
in `log2`) and `DdSketch` (`ddsketch.rs`, the package's logarithmic mapping from series) are both `tanh(1/128)` sketches
with different bucket edges, so `ewm_quantile(window_size=W)` and `ddsketch(window_size=W)` differ by up to a bucket on
the same rows. `DdSketch` pays 15 divisions a value for its `log2` so that every key is the `ddsketch` package's, the
strongest oracle available; `EwQuantile`'s index costs a few instructions and has only the accuracy bound as its oracle.
Unifying them means giving up one: the exact-key oracle or the cheaper index. No principle ranks an oracle's strength
against a per-row cost and a duplicate implementation; it is a cost trade-off.

## Checked and found sound

- `Mapping`: `value(k)/γ^k = 1 − α`, `value(k)/γ^(k−1) = 1 + α`; `min_possible`, zero count and negative store as the
  package's `LogarithmicMapping`/`DDSketch.add`; keys under 2^29 at `α ≥ 1e-6`; slot codes round-trip for negative keys.
- `exp2` at the top of the range: the one bucket that reads `inf` has a true representative past `f64::MAX`, and
  `INPUT_BOUND = 1e100` keeps the model far from it (`M21-evidence/ddsketch_top.py`).
- `DdSketch::reads`/`walk`: the rank rule equals numpy's weighted `inverted_cdf`; `es` is on `q`'s side by construction;
  the fall-through is unreachable for the ascending walk (same summation order as `weight()`).
- `ddsketch` out of sample (read before add), `n_eff` before the row's own decay and equal to the window's weight after
  the trim, a zero-weight row reading the window as it stands; chunk invariance (no per-chunk state; `next` and
  `warning` are `serde(skip)`); `reps` refilled on `restore`.
- The decayed form: `S_t` by `f²`, a bucket removed at underflow, `f = 0` empties everything, the rounding bound as stated.
- `HeldCap` use: admit before learning, a trimmed trial only when rows leave, the half-cap notice once.
- `TDigest`: `k_1`, the limit by the sine addition formula and its clamp (`2q − 1 ≥ cos b`), the pair argument for at
  most `δ + 1` centroids (58/59 and 115/116 observed at 1e6 rows), stable sort with centroids first, `merge_from`.
- `TDigestModel`: read before add, zero weight, Kish's size scale-free, the output layout against `bank/fields.rs`.
- `level_identified` as a condition (Weibull plotting positions): no fixed row count in the part (552); the buffer's
  `8δ`, P²'s five first values and the series' term counts are not early-data guards.
- `PSquared` against Jain and Chlamtac line by line: cells, position increments, the parabolic and linear moves, the
  first-values read as river's.
- `held_median`: `rescale` recomputing sums bottom-up (reverse preorder puts children first), `run` with a count of 0
  and a decay of 0; `tails`: the overflow guard leaves a loadable state, the `is_normal` guards, Kish's size at underflow.
- Withheld-reason order and the spec refusals for features, decay beside a window, both windows, `closed` without
  `window_size`; the Python builders drop defaults as the Rust spec does.
- 537: every data-dependent part is named and capped (buckets and a clock ring as rows go in, a row ring and the digest
  at the call), apart from M21-5 and M21-12.

## Evidence

`.claude/coord/584/M21-evidence/`: `window_cancellation.py`, `tdigest_port.py`, `tdigest_small.py`,
`level_identified.py`, `overflow.py`, `ddsketch_top.py`, each with its `.out`.
