# REVIEW P1a: rheon-polars' window operators (windows.rs and windows/ less profile and cross)

Code at `rheon/main` 3d174eac1. Read in full: `windows.rs`, `windows/{acc,read,gap,held_mass,check,clock_form,
sorted_map,step_back,plain,extrema,exact_order,seasonal}.rs`, `windows/moments.rs` (the non-test half),
`python/rheon/polars/ops.py` for the operators of this part and `_formula.py`'s `operator()`, `docs/WINDOWS.md`.
Read for the harmonic variance, which the assignment names: `windows/profile/harm.rs`'s `Gram::read` and header, and
`ewm_profile`'s docstring. Skimmed: `keys.rs`, the test modules (names, the brute-force harness, the kernel grid).
Not built and not run: every number below is from Polars 2.0.0 itself, numpy, or a transcription named as one. Scripts
and their outputs are in `.claude/coord/584/P1a-evidence/`.

## Verdict

The queue core is careful work: edges are decided from raw clocks in one form everywhere, the far-edge mass (WIN-1) is
right on each side of each switch, the memos are bit-neutral, and the three one-operator loops are line-for-line the
general path (I walked each against `forward_step` + `close` + `fill_forward` + `Queue::push` and against
`read_backward` + `write_backward`). The exact-order formulas are Polars' on 1,080 cases. Two defects give wrong
columns: a `"right"`-closed profile in one call with a cross operator writes its value into the cross operator's
column and leaves its own null, and the harmonic variance is not an estimate of the noise variance wherever the mean
curve is not flat (it reads `σ² − (A²/2) cos 4πφ` for a mean `A cos 2πφ` at one harmonic, at any number of rows).
`ewm_rate` is biased on the simplest stream there is, a constant rate, by `ln 2 · step / (2 · half_life)` settled and
by a factor of 2 at a stretch's second row. The windowed `ewm_*` queues have no byte cap where every newer operator
has one. The Wave 5 additions (the one-operator loops, `adjust=True`, the exact quantile and rank) have no Rust test
that holds them to a definition: the brute-force grid has arms for them that no kernel reaches.

## Findings

### P1a-1 BUG: a profile that waits writes into a cross operator's column
`crates/rheon-polars/src/windows.rs:3972-3976` (`flush_in`), against `:3019-3022` (`push`).

`push` gives a profile its outputs at `ops.len() + cross.len()`. `flush_in` builds the same `profile::Out` with
`first: p.ops.len()`, without the cross operators' count (`Parts` does not carry it). The outputs are ordered window
operators, cross, profiles, seasonals (`windows_frame.rs:915-931`), and one call may hold both kinds
(`windows_frame.rs:1536`). `ewm_profile`'s default is `closed="right"`, which waits, so its value is written only by
`profile::flush` (`profile.rs:1090-1093`).

Failure: `rp.stream.with_windows(panel, m=rp.ops.cross_mean("r", closed="left"), p=rp.ops.ewm_profile("r",
period=..., bins=..., half_life=...), clock="t", gap_cap=..., group="symbol")`. Column `p` is null on every row
(nothing writes offset `ops.len() + 1`). Column `m` holds the profile's value, not the cross mean: a `"left"` cross
writes as the row arrives (`cross.rs:596, 607`) and the stamp's flush then overwrites it. Under a `"right"` cross the
cross value is written after the flush (`before_row`, `finish`), so `m` is right wherever the cross writes and `p` is
still null. With more profiles than cross operators the profiles read each other's values, shifted.

No test holds a cross operator and a profile in one call (`tests/test_ewm_profile.py` has no cross operator;
`profile.rs`'s tests build `Windows::with_profiles` alone).

Fix: carry the cross count in `Parts` and use `p.ops.len() + n_cross` in `flush_in`; add a test with a cross operator
of each `closed` beside a profile of each `closed`, held to the two run apart.

### P1a-2 BUG: the harmonic variance does not estimate the variance about a mean curve that is not flat
`crates/rheon-polars/src/windows/profile/harm.rs:316` (`v = dot(β₂) − dev²`), `:310-315`; `profile.rs:251`;
`python/rheon/polars/ops.py:3013-3027` and `:2860-2861`. (The file is P1b's; the assignment names the harmonic
variance, so it is read here. The two reviews should be reconciled.)

(a) Truncation. The read is the `K`-harmonic fit of `x²` less the square of the `K`-harmonic fit of `x`. With
`x = μ(φ) + ε`, its mean is `c(φ) σ² + [P_K(μ²)(φ) − μ(φ)²]`, `P_K` the fit onto `K` harmonics. `μ²` has harmonics up
to `2K`, so the bracket is 0 only for a flat mean or one that uses at most `K/2` harmonics. For `μ = A cos 2πφ`,
`K = 1`: the bracket is `−(A²/2) cos 4πφ`. Measured (`harmonic_variance.py`, 200,000 rows of equal weight, uniform
phases, `σ² = 1`, numpy's solve of the same normal equations):

| A | read at φ=0 | φ=0.125 | φ=0.25 | the same with `x²` fitted on `2K` harmonics |
|---|---|---|---|---|
| 0 | 1.003 | 1.004 | 1.004 | 1.009, 1.005, 0.998 |
| 0.5 | 0.889 | 1.006 | 1.121 | 1.008, 1.006, 1.002 |
| 1 | 0.501 | 0.996 | 1.491 | 0.996, 0.996, 0.995 |
| 3 | −3.496 (null) | 1.002 | 5.507 | 1.003, 1.007, 1.004 |

So a daily cycle three noise deviations high reads a variance 5.5 times the truth at a quarter of the period and
null at its peak, at any stream length. The module's own test shows the symptom and calls it a withholding: with a
cycle and noise of one size, "the fit of the squares falls below the square of the fit" on 122 of 400 reads
(`harm.rs:561-563`). The oracle is statsmodels' WLS on the same basis, which holds the arithmetic and not the
estimand; no test reads a known `σ²` under a mean curve.

First principles: `E[x² | φ] = μ(φ)² + σ²(φ)` lives on `2K` harmonics when `μ` and `σ²` live on `K`. Fit the second
moment on the `2K`-harmonic basis and subtract the square of the `K`-harmonic mean. The `K` basis is a prefix of the
`2K` one, so one Gram of `4K + 1` terms serves both (15 numbers where 6 are kept at `K = 1`, plus `G₂`): a state
growth to state beside today's bytes and raise under the state rule. With no state change, the docstring must say
that the variance is right only where `harmonics` is at least twice what the mean curve needs, and that a null or an
inflated variance at a phase is the mean's shape, not noise.

(b) The read keeps `c(φ)` of the noise variance and is never divided by it. `bias=True` is refused for the harmonic
form (`profile.rs:251`) and the default `bias=False` means "corrected for the weights' number and inequality" for a
bin, which divides by exactly this `c` (`(V1² − V2)/V1²`). The docstring states `E v = c(φ) σ²` and the read computes
`c(φ)` on every call, for the null test alone. Measured: 8 rows, flat mean, read at φ = 0.3, 20,000 draws: mean read
0.564 against `σ² = 1`, mean `c(φ)` 0.568, mean of `v / c(φ)` 0.997. Fix: under `bias=False` report `v / c(φ)` where
`c(φ)` is above its floor (null elsewhere, a negative `c` included), and take `bias=True` as the uncorrected read, as
a bin does.

### P1a-3 PRINCIPLE: `ewm_rate` is not the rate of a constant-rate stream
`crates/rheon-polars/src/windows/read.rs:252` and `:280-282`, `windows.rs:3633-3636`, `windows/plain.rs:224-230`,
`held_mass.rs:83-91`; `python/rheon/polars/ops.py:60-64, 701-842`; `docs/WINDOWS.md:47`.

The rate is `Σ λ^(T − t_j) x_j / ∫_0^span λ^s ds`: point masses at the rows over continuous time. Read at a row, the
row itself is always at age 0 and weighs 1. Transcribed (`rate_bias.py`), one unit of `x` a row, a unit of clock a
row, true rate 1:

| half_life (rows) | row 1 | row 2 | settled, `closed="right"` | settled, `closed="left"` |
|---|---|---|---|---|
| 1 | 2.079 | 1.617 | 1.3863 | 0.6931 |
| 3 | 2.009 | 1.513 | 1.1200 | 0.8889 |
| 10 | 2.001 | 1.501 | 1.0351 | 0.9657 |
| 100 | 2.000 | 1.500 | 1.0035 | 0.9965 |

Settled, it is `u / (1 − e^(−u))`, `u = step · ln 2 / half_life`, above 1 under the default and below 1 under
`"left"`. Looking ahead under the default the nearest row is a step away, so the same stream reads the `"left"`
column: a feature and a target of one constant stream differ by a factor of 2 at a half-life of a row. At a stretch's
start the first row is counted and its interval is not: the docstring's own example prints it,
`[None, 3.0, 2.5, 3.5, 4.5]` for `x = 1..5` and a window of 2, where row 1 divides the rows `{0, 1}` by the span
`(0, 1]`, whose rows alone give 2.0. With `half_life=inf` and a whole window it is exact.

First principles: the library's own convention is that row `i`'s value belongs to `(t_{i−1}, t_i]` (`ewm_mean`). A
quantity accumulated over that interval has density `x_i / Δ_i`, and its decayed rate is `Σ (x_i / Δ_i) m_i / Σ m_i`,
`m_i` the interval's mass inside the window: the time-weighted mean of `x / step`, pooled by stamp. That reads 1.0 on
the stream above at every half-life (measured, half-lives 1 and 10), on a partial window and in both directions. The
documented use, a volume rate from `increment` of a running volume, is exactly this case.

Fix: either move `ewm_rate` to that form (it moves a 2.0.0 operator's outputs by the table above, so the move itself
is the user's to approve), or keep the form and state in the docstring and WINDOWS.md the bias, its size
`ln 2 · step / (2 · half_life)`, its sign under each `closed` and direction, and the unbiased expression
`rp.ops.ewm_mean(x / step)`. Either way add the known-answer test (P1a-6).

### P1a-4 PRINCIPLE (537): the windowed `ewm_*` queues and the rows held for output have no cap
`windows/extrema.rs:102-109` (`cap_of` answers only for `is_capped` statistics), `windows/plain.rs:138-148`,
`windows.rs:2899-2903, 3002-3006`, `windows/moments.rs:42-44` (`max_state_bytes = Some(u64::MAX)`).

Data-dependent state in this part, and its cap:

| state | grows with | cap | checked |
|---|---|---|---|
| `Queue` rows of `rolling_max`/`min`, `rolling_quantile`/`rank` under a window | rows inside the span | `max_state_bytes`, 256 KB, at most 64 MiB | on the row clock at build; on a clock per row |
| `Queue` rows of windowed `ewm_mean`/`sum`/`rate`/`var`/`std`/`quantile` (104 bytes a row for one operator, 152 in a queue holding a variance, plus sketches) | rows inside the span | none | never |
| `ewm_moments`' model under a window | rows inside the span | `u64::MAX`, by design ("whatever their number") | never |
| `held_values`/`held_meta`, `waiting`, `pending` | rows inside the longest look-ahead span; rows at one stamp; rows behind a silent group, up to `gap_cap` | none | never |
| `groups`, `index` | distinct keys | none | never |

A burst inside a window (a clock in seconds, 1,000,000 rows at one second, `window_size="1m"`) grows the second and
fourth rows without bound or notice; the same burst on `rolling_max` is refused at a named row. The window bounds the
span, not the bytes, which is the reason the extrema were given a cap ("a window on a clock holds every row inside
its span, so a burst fills it", `ops.py`, `rolling_max`).

First principles: one rule for state the data sizes: named in the docstring, a stated cap, a warning at half, a
refusal at the cap. Fix: give every windowed kernel the same `max_state_bytes` and count the held rows against it.
The default is the one open point: 256 KB refuses 2.0.0 calls that run today (about 2,500 rows a group in one
window), so either the default for the 2.0.0 operators is the 64 MiB ceiling, or a default warns and only an explicit
cap refuses. That choice is a cost trade-off for the user; that a cap exists is not.

### P1a-5 TEST: the brute-force grid reaches neither the one-operator loops nor the Wave 5 statistics
`crates/rheon-polars/src/windows/tests.rs:991-1105` (`all_kernels`), `:735-737, :775-804` (the arms).

`all_kernels` puts four to nine operators on every kernel, so `every_operator_matches_its_definition` and its
siblings never run `forward_step_one_narrow_mean` (`windows.rs:3763`), `run_forward_one_narrow` (`plain.rs:1547`) or
`run_group_queue_one_narrow` (`plain.rs:1694`). Commit 5d17e53d2, which added the three, changed no window test.
`tests/window_plain.rs` holds the plain loop to `push`, but for a lone forward mean both sides are the specialized
loop, so a defect the two share passes. What holds them today: spot values in `far_tests.rs`, the frozen state
fixtures, and the Python suite, which `cargo mutants` does not see.

The brute force has arms for `PointMean`, `ExactQuantile` and `ExactRank`, and no test constructs an `OpDef` with any
of them: the arms are dead. The exact arms build the implementation's own `OrdSide` and call its `quantile` and
`rank`, so they would share its arithmetic if they ran.

Fix: add to the grid a kernel with one `Mean` each way under each `closed`, one lone `Sum` and `Rate` under a window,
a `PointMean` beside and apart from a `Mean`, and an `ExactQuantile` (each `Interp`) and `ExactRank` (each method)
looking back and ahead; write the exact arms from a sorted `Vec` (the six formulas and the four rank counts), not
from `OrdSide`.

### P1a-6 TEST: cases no test holds
- A cross operator and a profile in one call (P1a-1).
- A known noise variance under a mean curve for the harmonic variance, and `v / c(φ)` on few rows (P1a-2).
- A constant-rate stream reads its rate, back and ahead, at a short half-life and on a stretch's first rows (P1a-3).
- `tests/test_window_ops_exact.py:38-76` holds `rolling_quantile` to Polars at one level, 0.37, where `(n − 1) q` is
  never a half, never 0 and never `n − 1`: the rounding of `"nearest"` at a half (the median of an even window), and
  levels 0, 0.5 and 1, are not held. I ran the transcribed formulas against Polars 2.0.0 over `n = 1..12`, fifteen
  levels and the six rules (`quantile_interp.py`): 1,080 cases, no mismatch, so the formulas are right and only the
  test is thin. Add the levels 0, 0.5, 1 and a window of even length.
- The forward exact quantile is held only at the median, `closed="left"`, `"linear"`, by `isclose` at 1e-14, against
  `np.median`; a forward rank only under `"average"`. Hold each to the backward operator over the reversed stream, to
  the bit, as the extrema are (`test_rolling_extrema.py:140`).
- `adjust=True` is held to Polars at `rtol=1e-14, atol=1e-15` while the test's docstring says "to 1 ULP"
  (`test_window_ops_exact.py:203-226`) and `acc.rs:98-101` says "to the bit" (P1a-12).

### P1a-7 PRINCIPLE: a cap in this part warns nowhere and takes the row it refuses
`windows.rs:884-892` (`Refusal::OverCap`), `:3069-3081`; `extrema.rs` (no warning).

A cross operator and a profile warn once at half of `max_state_bytes` and refuse the row that would pass it, before
anything moves (`Refusal::StateCap`, "the row is not taken"). An extremum and an exact-order operator give no
warning, take the row, and then refuse the run ("the core is not to be fed again"). So the same parameter name has
two behaviours, and the stricter operator is the one that gives no notice. Nothing in the queue stops the check from
running before the push: the queue's length with the row is `len() + 1`. Fix: check before the row is taken, as
`StateCap` does, and raise the same half-cap warning.

### P1a-8 DOC: `rp.ewm_profile` is not a name
`docs/WINDOWS.md:641`. The "Which to use" table names `rp.ewm_profile`; the operator is `rp.ops.ewm_profile` alone
(the CHANGELOG: the operators added since 2.0.0 are in `rp.ops` only; `python/rheon/polars/__init__.py` has no such
name). Fix: `rp.ops.ewm_profile`.

### P1a-9 DOC: the glossary's "window operator" predates the rolling operators
`docs/GLOSSARY.md:127`. It defines a window operator as "one of the exponentially weighted functions of `rp.ops`:
`ewm_mean`, `ewm_sum`, `ewm_rate`, `ewm_quantile`, `ewm_var` and `ewm_std`" and rules that "*Rolling* stays for
Polars' own `rolling_*` functions". `rp.ops.rolling_max`, `rolling_min`, `rolling_quantile` and `rolling_rank` are
window operators, weigh no row, and carry Polars' word on purpose. Fix: define the term by the window, list both
families, and drop the rule.

### P1a-10 DOC: `rolling_quantile` and `rolling_rank` do not state their definitions
`python/rheon/polars/ops.py:1422-1526, 1528-1620`. Every other operator of the module has a Notes section with its
formula and a Raises list by parameter. These two have neither: the six interpolation formulas (`h = (n − 1) q`,
`"nearest"` rounding a half up, `"equiprobable"`'s `ceil(n q) − 1`) and the four rank counts are in
`exact_order.rs`'s header only; what a null, a NaN or an infinity does is not said (a quantile gives the window as it
stands at a null row, as Polars' does; a rank is null there); the `RefusedValueError`s (no `window_size`, a `closed`
that leaves the row out of a rank's window, `"ordinal"`, `"random"`) are not listed. The claim "Matches Polars'
`rolling_rank_by`" holds from py-polars 2.0: the test itself notes that 1.x mishandles repeated stamps
(`test_window_ops_exact.py:97-98`), and the supported range starts at 1.37. Fix: Notes with the formulas, the
missing-value rule, the Raises by name, and the version from which the Polars comparison holds.

### P1a-11 DOC: `tau_t` has no capped step
`python/rheon/polars/ops.py:30-31`: "`tau_t` is row *t*'s clock with each step capped at `gap_cap`". A step past
`gap_cap` ends the stretch and the policy time starts again at 0 (`windows.rs:2731-2732, 2802-2806`); no step is ever
capped into `tau`. The sentence is a spec's rule, not a window's, and contradicts the paragraph after it. Fix: "row
*t*'s clock since its stretch began".

### P1a-12 DOC: `plus_point`'s "to the bit" is not held and looks false
`crates/rheon-polars/src/windows/acc.rs:98-101`. The comment says the `(m_b − m_a) / W` form makes an unwindowed
`adjust=True` mean match Polars' "to the bit". No test holds bits (the Python test holds 1e-14). A transcription of
`Queue::push`'s unwindowed fold differs from Polars 2.0.0 on 7 to 1,436 of 2,000 non-null rows across half-lives 1 to
100 (`point_mean_bits.py`; the transcription's `2.0 ** x` stands for `exp2`, so the count is indicative, not exact).
Polars decays by `1 − α` a row where this takes `exp2(−d / h)` of the distance, so bit equality is not to be
expected. Fix: say what is measured, in ulps, in the comment and in the test's docstring.

### P1a-13 PRINCIPLE (cost): each STL component is a decomposition of its own
`crates/rheon-polars/src/windows/seasonal.rs:185-205`; `windows_frame/defs.rs` (`stl_def` shares inputs only).

`rp.ops.stl(..., component="trend")` and `component="resid"` of one series, the guide's own example
(`docs/WINDOWS.md:601-602`), keep two rings and run the fit twice a row; with a seasonal it is three. `row` also
builds the `StlOperator` from its settings for each operator on each row. The components of one decomposition are
one fit. Fix: key a ring and a fit by the settings less `component`, and give each operator its component of the one
result; measure the saving before deciding (a fit of `W` rows a row is the cost).

### P1a-14 TEST: the far-edge form is not timed on x86-64
`CHANGELOG.md:3918`: "The form from the far edge is not yet timed on x86-64." The rule is both platforms, two
layouts, before a per-row change stands. Fix: run `winbench`'s windowed mean cases on the x86 host, default and
aligned, and replace the sentence with the numbers.

## Checked and found sound

- Edges: one comparison (`Gap::cmp_window`, `cmp_zero`) decides membership, the cut's `on_edge`, the forward close and
  `whole`; integer nanoseconds against a duration, the raw doubles' one subtraction on a number clock.
- WIN-1: `mass_back`'s three branches are the one integral (product below a half-life, difference above, length below
  `2^-53`); `mass_between_close` and `mass_between_fill` agree with the queue's anchors; tests sit on each side of
  each switch (`far_tests.rs`, `memo_tests.rs`).
- Memos: every slot is keyed by the distance's bits and holds one pure function; shared slots (`mass_far`) hold the
  same function for each user; a 0 key cannot be reached.
- The huge-half-life mass unit is used by every mass and by no rate; `e = Σ m_i m_j` stays in range.
- `find_oldest` and `Tail` stay valid across a turnover, a clear and a load (`seq`s rise and are never reused).
- The one-operator loops against the general path, statement by statement: the eviction predicates, the open row's
  filter and `open_on_edge`, `first_own` and the base, the value's three null conditions, the filled row's five
  doubles, `stamp_values`, `last_valued`, `partial`'s drop and write.
- The plain pass: a restart row cut by `end_in` at the group's own last row equals `end_silent`'s cut in row order; the
  deferred flushes read groups nothing has touched; the block's rows wait before any forward step and none closes its
  own window.
- Extrema: the tie rule is Polars' (verified on 2.0.0: the earliest row wins for both the maximum and the minimum);
  `since` by stamp in each of the six forms; `complete` with an event.
- Exact order: the six quantile rules are Polars 2.0.0's on 1,080 cases; rank's zero handling and the open row's
  count; the tree's counts through every rotation; the state as sorted pairs; `x_by_seq`'s search of the descending
  stack.
- Defaults and names against Polars 2.0.0's signatures: `closed="right"`, `min_samples=1`, a sum's `min_samples=0`
  (`rolling_sum_by`'s own default, and 0.0 on an empty or all-null window), `interpolation="nearest"`,
  `method="average"`, `quantile`, `bias`. A null row gives the window as it stands in Polars' `rolling_*_by` too; a
  rank is null there in both.
- `ewm_mean` is `ewm_mean_by`: a null row holds the value from the last valued row, a repeated stamp moves nothing
  (verified). `ewm_var` under `adjust=False` gives the first row null on 2.0.0.
- `adjust=False` refused: sound. `ewm_mean_by` is `ewm_mean(adjust=False)` on a unit clock (within 1 ulp, verified),
  but after a null Polars' `adjust=False` weighs the next value `α / ((1 − α)^gap + α)` where this weighs it
  `1 − (1 − α)^gap`, so accepting `False` would promise a mode this does not have; `True` matches on every non-null
  row.
- The docstring examples of `ewm_mean`, `ewm_sum`, `ewm_rate`, `rolling_max`, `rolling_quantile`, `rolling_rank`
  and WINDOWS.md's two worked tables, by hand.
- Rule 9 has no reach here (no weight); a row a `like=` spec skips still steps the clocks and gives null ahead.
- Rule 5: the Wave 5 fields are written only where present and frozen by `with_windows_exact_order`; `check()` covers
  each new part (`point`, `ord`'s multiset against the rows, `ext`'s shape).
- 552: no fixed row count decides a statistic in this part. `BLOCK` and `PASS` size buffers; `min_samples` is the
  caller's, with Polars' default; the corrected variance is withheld by its condition (`e = 0`), not by a count.
- No plan, task or record reference in `ops.py`'s docstrings or `docs/WINDOWS.md`.
