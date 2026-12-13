# Fable's review of the 2026-12-13 requirements research

Reviewed: `REQUIREMENTS.md`, `RESEARCH.md` (tasks 705-717) and `DECISIONS.md`
(the seven accepted recommendations), against `CLAUDE.md` and the code on
rheon/main `6f4b9bb49`. Nothing in the repo was edited. The scratch checks
are in `scratch/fable/`.

How each finding was reached is marked: **ran** (a scratch check, with its
file), **read** (the code or docstring on rheon/main), or **reasoned** (an
argument not run). The rheon checks ran on slot 4's build (`integration`
`06f5a7ba2`, rheon 2.1.0 dev), not on `6f4b9bb49` itself. The worker's own
checks ran on the 2026-11-28 build, which has no `ties=` keyword, so its
note that `ewm_sum` "is unchanged in what they touch" does not hold for
ties.

No accepted decision is wrong on principle. Five of the seven need a change,
and two of those changes (decisions 1 and 2) alter what the user accepted,
so they go back to the user. Four designs carry an error that a test would
have caught late: the burstiness standard error (2.2), the `ready`
definition (2.1), the variance formed from exact sums (2.3), and the claim
that `increment` avoids Epps (2.4).

## Summary

| item | verdict | the change | evidence |
|---|---|---|---|
| 2.1 readiness at read time (706) | adopt with change | `ready` is the gate a row at `at` would meet, which reads the stored weight. Do not decay the weight to `at`. Under a clock window `at` trims; under decay it changes nothing. Report `age` beside it for staleness | **ran** `ready.py`: after a gap of 20 half-lives the next row reads `weight_sum` 7.717 and is not withheld; only the row after it reads 1.000 and is |
| 2.1 idle close (707, 708) | adopt with change | One rule, not a lazy rule plus a sweep: a group closes at the first counted row of the spec whose clock is more than `group_idle` past the group's last counted row. That row is the closed row's place in the queue. It is the rule `with_windows` already applies at `gap_cap`. The spec's newest clock is saved state | **read** `queue_closed` sorts by the closing row so the queue is "a function of the data alone"; a sweep at a chunk's end is not. **read** `windows/plain.rs`, the silent list |
| 2.1 flag close (709) | adopt with change | Say what a flag on a weight-0 row does (ignored, counted). Let it sit beside idle close. `skip_learned` must know a closed group was learned. The refusal beside `label_clock` blocks the settlement case and needs a follow-up | **read** `skip_learned` keeps a row whose "group is one that spec has not seen" |
| 2.1 `drop_groups(before=)` (710) | adopt | none | |
| 2.1 per-tick latency (711) | adopt | none | |
| 2.1, missed | add a task | `with_windows(group=)` and `merge(group=)` hold a state per key for ever. Every recipe below runs through them, so closing groups in the bank alone does not bound a churning pool | **read** both docstrings: "a key that only grows ... adds a group for each" |
| 2.2 arrival intensity (705) | adopt with change | `ties="prefix"` is the recursion; the default is not. A gap past `gap_cap` restarts the sum. The standard error given is wrong. Replace the gated ratio with the fast count standardized against the slow rate | **ran** `intensity.py`, `burst_se.py`, `burst_z.py` |
| 2.3 latest-value cross-section (712, 713) | adopt with change | Exact sums are not enough: the last step must be exact too. Do not save the accumulators; rebuild them. Reuse the AVL tree `rolling_quantile` runs on. Define null and weight 0, the stamp, and what a post-target input means | **ran** `exact_var.py`: one double per exact sum gives a relative error of 4.8e-5 at mean 1e6, sd 1, and 140 at mean 1e9. **ran** `exact_final.py` |
| 2.4 anchors (714, 715) | adopt with change | The loading is attenuated by `r_a / (r_a + r_e)`, not free of Epps. Measure and state it; gate age against the entity's own step. A shared anchor Gram gives the O(N k) form the requirement asks for | **ran** `epps.py`: 0.91 of the true loading at 10 anchor ticks an entity tick, 0.75 at 3, 0.49 at 1 |
| 2.5 k-means radius (716, 717) | adopt with change | `dist_scaled` is null where the cluster's radius has nothing behind it. `far` is null while no cut exists. Say that `far` reads the typical radius and `dist_scaled` the cluster's own. Emit the weight behind the radius | **read** `kmeans.rs`: `RADIUS_ROWS = 10`, `far_cut = INFINITY` until then, `r2 = d2` after one row |
| D1 names | adopt with change, to the user | The names stand. The two modes must combine, with each other and with `"session"`: a pool needs settlement and a TTL at once | **reasoned** from requirement 2.1, which lists both |
| D2 no sweep without global order | adopt with change, to the user | Agreed: no lateness keyword. But no silent fallback to a per-group rule either: the two rules close a group at different rows, so one keyword would mean two things | **read** `queue_closed`; **reasoned** below |
| D3 no eviction on memory pressure | adopt | none | **reasoned**: outputs would follow byte sizes, which move with a layout change and with the platform |
| D4 exact sums | adopt with change | The exact last step, and no saved accumulator | as 2.3 |
| D5 exact ordered multiset | adopt with change | Reuse `windows/exact_order.rs`. Counts only at first: no `weight=` on the quantile or rank under `carry` | **read** `exact_order.rs` |
| D6 burstiness as a recipe | adopt with change | The recipe is the standardized form, which needs five kernels. If its test shows that, an operator is the better answer and the question returns to the user | **ran** `burst_z.py` |
| D7 `carry_shared` later | adopt | none | |

---

## 2.1 KeyedPool

### Readiness at read time (706): the definition is at the wrong time

The design says `ready` is true where "the post-update n_eff, decayed to
`at`, meets `min_weight`", and calls that "the gate the next row would
meet". Those are two different things. Rule 8 defines `n_eff` as the weight
before the row's update and before its own decay, so the next row meets the
stored weight, whatever its clock.

**Ran** `scratch/fable/ready.py`: `ewridge`, `half_life=5`, `min_weight=3`,
50 rows, then a gap of 100 clock units (20 half-lives).

| row | `weight_sum` | `withheld_reason` |
|---|---|---|
| last row before the gap | 7.716 | none |
| `predict()` probe after the gap | 7.717 | none |
| weight-0 row after the gap | 7.717 | none |
| first counted row after the gap | 7.717 | none |
| second counted row after the gap | 1.000 | `below_min_weight` |

A weight decayed to `at` would read `7.7 * 2**-20` and report the group as
not ready, where its next row is in fact predicted. Task 706's own oracle (a
weight-0 probe row's `withheld_reason`) refutes the task's definition.

The change:

- `ready` at `at` is whether a row of the group at clock `at` would have its
  prediction withheld by a gate that reads no feature: `min_weight`,
  `min_settled_frac`, a convergence gate. Under decay it does not depend on
  `at`. Under a `window_size` in clock units it does, because the window is
  trimmed at the row's stamp (rule 8).
- A gate that reads the row's features (the noise gate, for one) cannot be
  judged without a row. The docstring names those gates. `ModelBank.predict`
  with real feature rows already answers for them and learns nothing.
- Staleness is a separate question with its own column: `age = at -
  clock_last`, a clock difference. A snapshot of warmed, fresh keys is
  `last_row(at=t).filter(pl.col("ready") & (pl.col("age") <= bound))`.
- Drop `weight_at`. A decayed weight is the gate of no row.

### Idle close (707, 708): one rule, on the spec's clock

The design has two mechanisms: a lazy rule (a group's own row past the span
closes it) and a sweep at chunk ends, call ends and `drain_to`. As designed
the sweep breaks rule 3 in two places, and the lazy rule alone does not meet
the requirement.

1. **The closed queue's order.** **Read** `Bank::queue_closed`
   (`crates/rheon-polars/src/bank.rs`): closed rows are sorted by the row
   that closed them, then spec, key and instance, "so the queue is a
   function of the data alone". A sweep at a chunk's end has no closing row.
   One chunk gives "B (returned at row 500), then A (swept at the end)"; two
   chunks cut before row 500 give "A, then B". The `closed_groups=` file
   would differ by chunking.
2. **Weight-0 rows.** A weight-0 row of a group arriving after the clock
   has passed the group's span is scored against the old state if the sweep
   has not run yet, and against nothing if it has. Whether it has run depends
   on where the chunk ended.
3. **The lazy rule alone frees nothing that matters.** A settled contract or
   a dead sensor never returns, so its group is never closed, its closed row
   never written, and its memory never freed. The existing guide says the
   same of the other modes: the last group "stays open because no later row
   proves it has ended".

There is one rule that has neither problem, and rheon already uses it.
**Read** `with_windows`' docstring and `windows/plain.rs`: "A group silent
past `gap_cap` is cut as the stream's clock passes the cap", at the row
whose clock shows it, with the groups kept in a "silent list" in the order
of their last rows.

The rule for the bank:

- The spec's clock is read in input order across groups. A counted row
  behind the spec's newest counted clock is refused by row, as `with_windows`
  refuses it. This is what `group_close="idle"` requires, always.
- Group `g` closes at the first counted row `r` of the spec, of any group,
  with `clock(r) - clock_last(g) > group_idle`, checked as a difference of
  raw clocks (time rule 8). `r` is the closed row's `at`, so the queue stays
  a function of the data. A group's own returning row is the special case
  where `r` is its own.
- Every row of `g` after `r` in input order meets a fresh stream, a weight-0
  row included, whatever its own clock. This is `Weightless::Fresh`, which
  the session close already uses.
- A weight-0 row moves no clock (rule 9): it does not advance the spec's
  newest clock, closes nothing, and is not held to the order check.
- Implementation: a chunk pre-pass forms the running maximum of counted
  clocks (O(n)); each group's cut is found from it; groups are still
  processed side by side. The index is the runner's silent list, a linked
  list moved to the tail on each counted row, O(1). Under global order no
  ordered index is needed, so the research's O(log G) per move goes away.
- State. "None serialized" is not right. The spec's newest counted clock
  cannot be rebuilt from the groups once the group that held it is dropped
  or closed by a flag, so it is a saved field of the bank, like `high_water`
  for `"monotone"`. That is a bank layout change under rule 5.
- A clock that only advances on rows needs a row to advance it. When every
  key is quiet, a heartbeat is a counted row of a group of its own with a
  null target. `drain_to` is not the tool: it is defined for held rows, and
  `group_close` is refused beside them. Task 710 covers a loop that wants to
  choose the time itself.
- `restart_after_step_back` beside `group_idle` must be defined before it is
  built: either refused, or a restart of the stream's clock closes every
  group, as it "resets every group" in `with_windows`.

### Flag close (709)

Chunk invariance holds: the close is at the flagged row, after it is
learned. Four things to settle in the task:

- **A flag on a weight-0 row.** Rule 9 puts such a row in no session rule.
  The consistent reading is that its flag is ignored and counted in
  `summary()`. A settlement marker is then a row with a null target and a
  weight above 0, which rule 9 already names as the way to keep a row's
  place. The guide must say this, or a user who marks settlement with weight
  0 leaks groups without a word.
- **Beside idle close.** See decision 1.
- **`skip_learned`.** **Read** its docstring: a row is kept when "its group
  is one that spec has not seen". A group closed by flag or by idleness is
  gone from the bank, so on a resumed run its learned rows are kept, learned
  again as a fresh group, and closed a second time. Review BANK-1 fixed this
  for `"monotone"` with the saved mark. Under global order the saved newest
  clock is the mark for every row strictly before it. Rows at the newest
  stamp need the keys closed at that stamp, kept until the clock moves on:
  one stamp's closures, so bounded. Without global order (flag alone) there
  is no mark, and `skip_learned` must refuse with the reason.
- **Beside `label_clock`.** The refusal is carried over "at first". In the
  motivating case, a prediction market, the label arrives at settlement, so
  the spec likely has `label_clock` or `embargo`. The rule exists: at the
  flagged row, held rows whose known time is at or before it are learned;
  the rest are never learned and are counted. Write the follow-up task now.

### The gap the research missed: the window runner and the merge

**Read** `with_windows`: "Under `group` each group holds its clock and each
operator's running state ... about 530 bytes for one `ewm_mean` ... a key
that only grows, such as an order id, adds a group for each." **Read**
`merge`: the same, about a hundred bytes a group, with `group_close=
"monotone"` as its only close.

The recipes for 2.2 (`ewm_sum` per entity), 2.3 (the cross-section) and 2.4
(`merge`, then `increment` per entity) all run in those two stages. A pool
whose bank closes idle groups still grows without bound upstream of it.

The runner cuts a silent group's windows at `gap_cap` already, but it cannot
free the group there for nothing: **read** `increment`, which is null only
on a group's first row and a session's, so it carries its last value across
a cut. Freeing the group would turn the returning row's increment into a
null. So the runner and the merge need the same explicit `group_idle` (and
the flag), with the same rule. This is task 718 below.

### Decisions 1, 2 and 3

**Decision 1 (names): adopt with change, to the user.** The names fit the
family. The flaw is that `group_close` holds one word. Requirement 2.1 asks
for explicit eviction and a TTL on the same pool: contracts that settle are
flagged, and contracts that go dark are timed out. Either `group_close`
takes a list (`["flag", "idle"]`, and `"session"` beside either), or
`group_idle=` and `group_close_on=` each turn their own rule on with no mode
word. The second is smaller: no keyword is "required with the mode".

**Decision 2 (no sweep without global order): adopt with change, to the
user.** Agreed in full that a `lateness` keyword is a calibration nobody can
derive. The change is to the fallback. The research keeps "the lazy rule
alone" where the rows are not in global order. The two rules close a group
at different rows (the first row past the span, or the group's own return),
so its closed row sits at a different place in the queue and its weight-0
rows are scored differently. One keyword cannot mean both according to the
order the data happens to be in, and the bank cannot find out later: once it
has freed a group it cannot fall back. So `group_close="idle"` requires
global order and refuses a row behind the newest clock. Data in another
order uses `drop_groups(before=)` (710), or a `session` column. If the user
wants the per-group rule for unordered streams, it gets a name of its own
(it is a session whose boundary is a gap, and it frees no memory).

**Decision 3 (no eviction on memory pressure): adopt.** One more reason
than the research gives. Byte sizes change when a layout changes and differ
by platform, so an output that follows them would move at a release that
"alters no definition", which rule 5's tier (b) forbids.

---

## 2.2 Arrival intensity and burstiness

### `ewm_sum` of ones is the recursion under `ties="prefix"`, within a stretch

**Ran** `scratch/fable/intensity.py`: 3,000 rows, 308 of them in tied
stamps, three dormant gaps of 40 clock units, `half_life=5`, against the
requirement's recursion row by row.

| `gap_cap` | `ties` | max relative error, all rows | rows off by more than 1e-9 |
|---|---|---|---|
| 1e12 | `"instant"` (default) | 0.57 | 155 |
| 1e12 | `"prefix"` | 2.8e-14 | 0 |
| 30 | `"prefix"` | 0.033 | 318 |
| 10 | `"prefix"` | 0.033 | 318 |

- **Ties.** The default gives every row of a stamp the stamp's total, so the
  first row of a tie reads rows after it. The worker's check compared against
  the recursion's value on each stamp's last row, so it did not see this. The
  recursion as the requirement writes it is `ties="prefix"`. That is also the
  causal form, the one a feature needs.
- **`gap_cap`.** In the window operators a gap past `gap_cap` is a clock
  break and the sum starts over, where the recursion decays through it. The
  difference is the old value times `2 ** (-gap / half_life)`: 3.3% here.
  The recipe must say that the two agree only within a stretch.
- The agreement is 2.8e-14, not bit for bit. The oracle test holds a
  tolerance.

### The standard error is wrong, in both directions

The research gives the relative standard error of one decayed count as
`1 / sqrt(2 λ)` and of the ratio as `sqrt(1/(2 λ_f) + 1/(2 λ_s))`.

- The first is right only on a stretch older than a few half-lives. At a
  stretch's start the count is a plain Poisson count, error `1 / sqrt(N)`.
- The second leaves out the covariance. Both sums count the same events:
  `Cov(S_f, S_s) = r / (α_f + α_s)`. With `ρ = h_s / h_f` and `n_f = r /
  α_f`, the variance of the log ratio on a steady stream is
  `(ρ - 1)² / (2 n_f ρ (ρ + 1))`.

**Ran** `scratch/fable/burst_se.py` (steady Poisson, 20,000 draws a line):

| `h_f`, `h_s`, stretch age | sd of the log ratio | research's formula | with the covariance | from sums of squared weights |
|---|---|---|---|---|
| 10, 20, old | 0.0345 | 0.1020 (2.95x) | 0.0340 | 0.0339 |
| 10, 40, old | 0.0559 | 0.0931 (1.67x) | 0.0558 | 0.0558 |
| 10, 100, old | 0.0719 | 0.0873 (1.21x) | 0.0714 | 0.0714 |
| 10, 100, age 10 | 0.0256 | 0.1555 (6.1x) | 0.0714 (2.8x) | 0.0251 |
| 10, 100, age 2 | 0.0122 | 0.3226 (26x) | 0.0714 (5.9x) | 0.0106 |

The estimate that is right at every age uses only existing operators. A
decayed sum's variance is the sum of its squared weights, and `(2 **
(-Δ/h)) ** 2` is the weight at half-life `h / 2`. So `Var S_f` is `ewm_sum`
of ones at `h_f / 2`, `Var S_s` the same at `h_s / 2`, and the covariance is
`ewm_sum` of ones at `h_f h_s / (h_f + h_s)`.

### The gated ratio is the wrong statistic for an alarm

A ratio with a gate needs the gate because the ratio fails at low counts.
The fast count standardized against what the slow rate predicts does not:

`z = (S_f - r_s M_f) / sqrt(r_s (V_f + (M_f/M_s)² V_s - 2 (M_f/M_s) C))`

with `r_s = S_s / M_s` the slow rate, `M` the decayed time each window
covers, and `V_f`, `V_s`, `C` the decayed time at the three half-lives
above. Each `M` is `ewm_sum / ewm_rate` at its half-life.

**Ran** `scratch/fable/burst_z.py` (steady Poisson, `ρ = 10`, 40,000 draws):

| events per fast half-life | log ratio over its plug-in error: sd, P(z < -3) | fast count against the slow rate: sd, P(z > 3) |
|---|---|---|
| 0.3 | 5.64, 0.370 | 0.93, 0.0085 |
| 1 | 1.92, 0.092 | 0.98, 0.0058 |
| 3 | 1.17, 0.017 | 1.00, 0.0045 |
| 10 | 1.03, 0.0026 | 1.00, 0.0026 |
| 30 | 1.01, 0.0016 | 1.01, 0.0025 |

The second statistic has unit spread from 0.3 events a half-life up, with no
floor and no gate. Its upper tail is heavier than a normal's (0.00135),
because a Poisson count is skewed; the recipe states that. It is the answer
to the requirement's "floor/epsilon": a dormant stream has a small `z`
because its variance says so.

Three more points for the recipe:

- **Use `ewm_rate`, not `α · λ`.** The research offers both as "the ratio of
  rates". On a new stretch `λ_f ≈ λ_s ≈ N`, so `α_f λ_f / (α_s λ_s)` reads
  `h_s / h_f`: every new entity looks like a burst. `ewm_rate` divides by the
  time the window has covered, so both rates read `N / T` and the ratio is 1.
  Keep the ratio as the descriptive number and `z` as the alarm.
- **`closed="left"`.** Read at an event row under the default `"right"`, the
  sum counts the row itself, so the rate is high by `α`, more for the fast
  one. `ewm_rate`'s docstring already says the form is unbiased on Poisson
  arrivals under `"left"`.
- **Where the comparison holds nothing.** At a stretch's first rows both
  windows hold the same events, the variance above is 0 and `z` is 0/0. The
  recipe gives null there by that condition (the variance is not above 0),
  not by a count. A read decayed to a late `t` can underflow both sums to 0;
  the same condition covers it.

### The read at `t`

`λ · 0.5 ** ((t - t_last) / h)` is right for the sum within `gap_cap`. Past
`gap_cap` a row at `t` would read a new stretch, so the closed form must give
what that row would. The rate needs its own form, because the time covered
grows too: `rate(t) = S d / (M d + (h / ln 2)(1 - d))`, `d = 0.5 ** ((t -
t_last) / h)`, `M = S / rate` at the last row. The oracle for both is a
probe row at `t` run through `with_windows(load_state=...)` and not saved.

### Decision 6 (recipe, not an operator): adopt with change

Keep the recipe. But the correct recipe reads five kernels and a variance
formula, which is a lot to ask a reader to copy without a slip. If task 705's
test confirms that, it is the same kind of evidence decision 7 waits for,
and the question of an operator returns to the user with it.

The `tick` oracle: `SimuHawkesExpKernels` with a baseline of 0 simulates no
events, so it must be given the timestamps (`set_timestamps`) and tracks the
intensity on a grid, not at the events. I did not run it. It then tests the
read at `t`, which is useful; the per-row values are held to the direct sum.

---

## 2.3 Cross-sections over each group's latest value

### Decision 4 (exact sums): adopt with change

**Exact sums do not give an accurate variance by themselves.** The worker's
scratch formed the variance in exact rationals from start to end
(`float((e2 - e1 * e1 / N) / (N - 1))`), so its "0" error is of that, not of
"sums held exactly, then `var` formed once". Rounding each exact sum to one
double and then subtracting brings the cancellation back, worse than the
Welford drift it replaces.

**Ran** `scratch/fable/exact_var.py` (pool of 1,000, truth by `fractions`):

| mean, sd | one double per exact sum | double-double per sum | plain Welford, no removal |
|---|---|---|---|
| 1e6, 1 | 4.8e-5 | 1.9e-18 | 2.2e-11 |
| 1e9, 1 | 1.4e2 | 6.0e-15 | 7.6e-8 |
| 1e9, 1e-3 | 1.3e8 | 1.1e-8 | 2.3e-6 |
| 100, 1 | 2.9e-13 | 6.9e-17 | 2.2e-15 |

The last step can be exact with the accumulator alone, no big-number
arithmetic. Read each exact sum as a short expansion (round, subtract the
rounded value, round again). Split each product of `n · Σx²` and `Σx · Σx`
by TwoProduct. Add every term to a scratch accumulator and round once.

**Ran** `scratch/fable/exact_final.py`: 2 components for `Σx`, 3 for `Σx²`,
7 products. The relative error is 0 at every case above and at mean 1e15.
A constant cross-section gives exactly `0.0`, and two values one ulp apart
give the exact `4.8e-35`. So the variance is never negative and is 0 only
when every value is equal, with no clamp.

Further changes:

- **Do not save the accumulators.** The operator must hold each group's
  latest value, weight and clock to remove it later. Because the sums are
  exact, accumulators rebuilt at load from those entries hold the same
  value, and the outputs continue to the bit. The saved form is then one
  sorted list of entries: no 67-chunk layout frozen in a fixture, and no
  question of whether two histories leave the same chunk bytes. The AVL tree
  already does this ("saved bytes depend only on the window's multiset").
- **Drift does not need TwoProduct; accuracy does.** Adding and removing the
  same doubles cancels exactly whatever they are. The split matters because
  an error of half an ulp in each `x²` is multiplied by the conditioning in
  the last step.
- **Screen the terms.** A value whose square overflows gives an infinite
  term, and adding then removing an infinity leaves a NaN that never washes
  out. Such a value is missing, or refused by row, before it reaches an
  accumulator.
- **TwoProduct on x86.** `f64::mul_add` is a library call on a build
  without the FMA target feature. Time it against Dekker's split on both
  platforms.
- **Size and cost.** Neal's small accumulator is 67 chunks of 64 bits, 536
  bytes, plus a few words: about 1.6 KB for three, in memory only. The
  research's "a few ns" is one add. A replacement under `weight=` is 16 adds
  (`w`, `w x` as 2 terms, `w x²` as 4, in and out), and each stamp read is
  about 14 adds and 3 roundings of 67 chunks. My estimate is of the order of
  0.1 µs a change and 0.3 µs a read; it is an estimate, and the task
  measures it.
- **`neighbors=`.** Each row reads its own set there, so nothing is O(1).
  Refuse `carry=True` beside `neighbors=` at first.

### Decision 5 (exact ordered multiset): adopt with change

**Read** `crates/rheon-polars/src/windows/exact_order.rs`: an order-statistic
AVL tree with insert, remove, k-th and rank in O(log U), no `unsafe`, 48
bytes a distinct value, saved as sorted `(value, count)` pairs and rebuilt at
load. It is what `rolling_quantile` and `rolling_rank` run on, held to
Polars bit for bit. Use it; do not write a B-tree. Its ends are the minimum
and maximum.

It counts; it does not weigh. `cross_quantile` takes `weight=` (the weighted
inverse distribution). Cumulative weights summed along a tree path differ in
the last bit from a sum in sorted order, and here the comparison picks a
value, a discrete outcome. So under `carry=True` the quantile and rank take
no `weight=` at first.

### What the design leaves undefined

- **Null and weight 0.** The research has a row with a null value or weight
  0 remove the group. `merge(carry=)` says the opposite of a null ("a null
  in a stream is no value, so the value before it goes on"), and today's
  `cross_*` say a row of weight 0 "contributes nothing and counts in no
  stamp". Both readings are legitimate for different inputs: on a raw feed a
  null is no news, and on a model's output a null is the model withholding.
  The rule I recommend is one sentence: the cross-section reduces each
  group's latest row, and a latest row with no value or no weight
  contributes nothing. It needs no keyword, it is what "warmed-up keys"
  means for a bank's output, and a feed that wants the other reading fills
  forward first with `merge(carry=)`. The docstring must say that this
  differs from `merge`'s `carry`, since the keyword is shared.
- **The stamp.** "`"left"` reads the cross-section before the row's update"
  would give the rows of one stamp different values by their order. Today's
  operators give every row of a stamp one value: `"right"` is after the
  whole stamp, `"left"` is before it. Keep that.
- **Expiry.** A held value leaves at `max_age` and at the group's cut at
  `gap_cap`, whichever is sooner, so memory is bounded by the keys active
  within `gap_cap`. Entries arrive in clock order, so expiry is the silent
  list again, O(1).
- **A post-target input.** The operator reads a column and takes each value
  as known at its row's clock. A field that has learned its row's target
  (`resid`, a coefficient after the update) is known at the row's known
  time, which under `embargo` or `label_clock` is later. A cross-section of
  such a field at a row's predict time would hold values not yet known.
  With a pre-target field there is nothing to fix. With a post-target field
  the rows are first re-clocked to their known time, and a feature built
  from the result reads `closed="left"`. Task 713 states this and tests it.

---

## 2.4 Each entity on shared anchors

### `increment` does not avoid Epps

The entity's price at its tick is fresh. The anchor carried to that tick is
stale by its age at both ends of the interval. So the anchor's increment
covers `[s_{i-1}, s_i]` and the entity's covers `[t_{i-1}, t_i]`, the
overlap is short by the age, and the loading is pulled toward 0. For Poisson
ticks at rates `r_a` and `r_e` the factor is `r_a / (r_a + r_e)`.

**Ran** `scratch/fable/epps.py` (true loading 1.5, Brownian anchor):

| anchor ticks per entity tick | plain recipe | `r_a/(r_a+r_e)` | age under 0.1 of the step (rows kept) | next step's anchor increment added, coefficients summed | Hayashi-Yoshida pairing over the anchor's own variance |
|---|---|---|---|---|---|
| 100 | 0.988 | 0.990 | 0.990 (87%) | 0.997 | 0.990 |
| 10 | 0.910 | 0.909 | 0.972 (33%) | 0.992 | 0.998 |
| 3 | 0.749 | 0.750 | 0.945 (9%) | 0.937 | 1.001 |
| 1 | 0.494 | 0.500 | 0.936 (2%) | 0.744 | 0.997 |
| 0.3 | 0.223 | 0.231 | 0.956 (0%) | 0.396 | 0.994 |

The library's own guide (`docs/explanation/asynchronous-series.md`) says the
same of refresh times: "Some attenuation still remains", because the latest
tick lags. The recipe is sound where anchors tick much faster than entities,
and it must say how much faster: 9% low at ten to one.

Changes to 714:

- State the factor and hold it in the test, with the simulation's true
  loading as the oracle.
- Gate the anchor's age against the entity's own step (`a_age / Δt`), not
  against a fixed span. A fixed span is a calibration, and it cuts quiet
  entities' rows most.
- Give the remedy where anchors are not much faster: the next interval's
  anchor increment as a second regressor with the coefficients summed
  (Dimson's form, which the lagged-covariance guide already takes for
  correlations), or the Hayashi-Yoshida pairing.
- Last-observed against a time-decayed anchor: the research is right. A
  smoothed anchor's increment is smoothed, which adds bias.

### The O(N k) form the requirement asks for

The requirement's purpose is "an O(N k) alternative". One `rls` per entity
is O(N k²) memory, as the research says (about 470 MB at N = 10^5, k = 20).
The research offers `marginal`, k separate univariate betas, which are not
the loadings unless the anchors are uncorrelated.

Every entity regresses on the same anchors. So the k by k Gram of the
anchors is one matrix for the pool, and an entity needs only its k
cross-moments with them: `β_i = Σ_AA⁻¹ c_i`, residual variance `Var(dy_i) -
c_iᵀ Σ_AA⁻¹ c_i`. State is O(k) an entity and O(k²) once. A snapshot of
every entity's loadings is one solve against an N by k matrix, which is what
"vectorized" means in the requirement's title. The pieces exist: `marginal`
keeps the pairs, `ew_cov` keeps the anchors' covariance.

With the anchors' covariance read from their own ticks and the cross-moments
paired by Hayashi-Yoshida, the same structure is also the unbiased one in
the table above. It is an estimator of its own, equal to RLS only when every
entity ticks with the anchors, so it needs its own oracle and its own test.
Task 719 below is research first.

### Decision 7: adopt

`merge` without `group` already carries the anchors to every row and checks
the merged rows as one stream. Wait for the recipe.

---

## 2.5 K-means radius

**Read** `crates/rheon-core/src/cluster/kmeans.rs` and `summary.rs`:

- `r2_j` is the EW mean of the squared distance each learned row had to its
  centre before the row moved it, far rows left out. `dist` at a new row is
  the same kind of distance. So `dist² / r2_j` has mean about 1 on a
  cluster's own rows with no correction for the centre's error. `dist /
  radius` against the cluster's own radius is the right scale where clusters
  differ in spread (dormant is tight, shock is wide), which is the
  requirement's case.
- The model's `far` test is against a different yardstick: the typical
  radius, the mean of the trusted radii leaving out the largest, times `1 +
  4 sqrt(2/p)`. Emitting both under one keyword without saying so will
  confuse: a row can be `far` with a small `dist_scaled`, in a wide cluster.
- The radius is not defined from the first rows. After one learned row
  `r2_j` is that row's own squared distance to the seed. A re-placed centre
  is given the typical radius. A just-seeded cluster has `r2_j = 0`, where
  `dist / radius` is infinite or 0/0.
- Until some cluster has `RADIUS_ROWS = 10` rows, `far_cut` is infinite and
  nothing is far. An emitted `far = false` there says "not far" where the
  truth is "no cut yet".

Changes to 716:

- `dist_scaled` is null where the read cluster's `r2_j` is 0: the radius has
  nothing behind it. That is a condition, not a count.
- `far` is null while the cut is infinite.
- Emit the cluster's weight `n_j` (read before the row) beside `radius`. On
  a blob, `dist_scaled²` follows about `F(p, p·m)`, `m` the rows behind the
  radius, so one threshold means different tail probabilities for a young
  cluster and an old one. The docstring gives that law and says `n_j` is
  within a factor of 2 of `m` under decay at unit weights. A reader who
  wants a score valid at every age reads the tail of that law. The model
  holds no `Σw²` a cluster, so the exact `m` would be a state change; do not
  make it without a need.
- The docstring says which radius each field reads.
- `RADIUS_ROWS = 10` and `FAR_ROWS = 3` are row counts of the kind the
  no-row-counts rule names. `far` would publish a test that rests on them.
  Add them to the note the research already makes about `warm_rows = 500`
  for tasks 538/552; do not fix them here.
- The how-to (717) points to `gmm` where clusters are not round in
  standardized units: one scalar radius a cluster cannot describe them.

Rule 5 is untouched as the research says: the fields are reads of state the
model keeps.

---

## Corrected task drafts

Unchanged from `RESEARCH.md`: 710, 711, 715.

- [ ] 705. **Recipe: arrival intensity and burstiness** (requirements 2026-12-13, 2.2). How-to over `ewm_sum` and `ewm_rate` of ones per group, `ties="prefix"`, `closed="left"` for the rates. Contents: the decayed intensity and that it equals `λ_i = λ_{i-1} e^{-αΔ} + 1` within a stretch (a gap past `gap_cap` starts it over); the ratio of `ewm_rate`s as the descriptive burstiness (1 on a steady stream and on a new one; not `α·λ`); the alarm `z = (S_f - r_s M_f) / sqrt(r_s (V_f + (M_f/M_s)² V_s - 2 (M_f/M_s) C))` from five kernels (`h_f`, `h_s`, `h_f/2`, `h_s/2`, `h_f h_s/(h_f+h_s)`), null where its variance is not above 0, no floor and no gate; the read at `t >= t_last` for the sum and for the rate, cut at `gap_cap`; ties and steps back. Oracles: the direct sum, Polars `ewm_sum_by` on distinct stamps, a probe row for the read, a Poisson simulation for `z`, tick's tracked intensity for the read on a grid. If the recipe needs the five kernels as written, report that as the case for an operator. S. No deps.
- [ ] 706. **Readiness at read time** (2.1): `last_row(at=)` and `groups()` gain `ready` and `age`. `ready` is whether a row of the group at clock `at` (default `clock_last`) would be withheld by a gate that reads no feature; it reads the stored weight (rule 8), trimmed at `at` under a clock window, never decayed to `at`. `age = at - clock_last`. The docstring names the gates that need a row's features and points to `predict`. No state change. Oracle: a weight-0 probe row's `withheld_reason` at `at`, for a decayed model after a long gap and for a clock-window model. S. No deps.
- [ ] 707. **`group_idle=` closes a group the spec's clock has left behind** (2.1; replaces the research's 707 and 708). The spec's counted rows are in clock order across groups, a row behind the newest refused by row. A group closes at the first counted row of the spec more than `group_idle` past the group's last counted row (a raw clock difference); that row is the closed row's place in the queue; every later row of the group, weight 0 included, meets a fresh stream. Weight-0 rows advance nothing and are not order-checked. A chunk pre-pass of the running newest clock and the runner's silent list, O(1) a row. The spec's newest clock and the keys closed at the newest stamp are saved (bank layout, rule 5: `v<N>/`, a loader, fixtures that freeze the new forms non-empty). `skip_learned` reads the saved mark. Beside `restart_after_step_back`: defined or refused, decided in the task. Refused beside `embargo`/`label_clock`. A heartbeat is a counted row of its own group with a null target; documented. `summary()` counts closures; CLI `--closed-groups`. Oracle: `drop_groups` called just before each closing row, to the bit. M-L. No deps. Needs the user's answer on decisions 1 and 2.
- [ ] 708. **(merged into 707.)**
- [ ] 709. **`group_close_on=` closes a group at a flagged row** (2.1): the flagged row is predicted and learned, then the group closes, in the bank, the plan and the CLI. A flag on a weight-0 row is ignored and counted in `summary()`; a settlement marker is a row with a null target. May sit beside `group_idle` and `"session"`. `skip_learned` under it: by 707's mark under global order, refused with the reason without it. Oracle: `drop_groups` after that row. M. Shares 707's close path.
- [ ] 709b. **Flag close beside `label_clock` and `embargo`** (2.1): at the flagged row, held rows known at or before it are learned, the rest are counted and dropped; the closed row is the sums then. Design first. M. After 709.
- [ ] 712. **Cross-sections over each group's latest row** (2.3): `cross_mean/std/quantile/rank(..., carry=True, max_age=)` plus `cross_min`/`cross_max`. Definition: at a stamp, each group's latest row at or before it (`"right"`) or before it (`"left"`), every row of a stamp reading one value; a latest row with no value or weight contributes nothing; a value leaves at `max_age` or at its group's cut at `gap_cap`. Moments: exact sums of `w`, `w x`, `w x²` (TwoProduct terms into a small superaccumulator), and the variance's last step exact too (expansions of the sums, products split, one scratch accumulation, one rounding). Non-finite terms screened before the accumulator. Quantile, rank, minimum and maximum on `windows/exact_order.rs`, with no `weight=` at first. Refused beside `neighbors=`. Saved state is the sorted entries only; accumulators and tree are rebuilt at load. Window-checkpoint fixtures. Oracles: Polars forward-fill pivot, `fractions`, numpy `inverted_cdf`. Measure memory and time on arm64 and x86 before landing, `mul_add` against Dekker's split. L. No deps.
- [ ] 713. **Recipe: a cross-sectional regime stream into change detection** (2.3): 712's output, one row a stamp, into a `holt` level with `emit_drift` and into `bocpd` (first confirm an intercept-only spec runs on this build). States which bank fields are known at the row's clock and which at its known time, re-clocks the second kind, and reads `closed="left"` for a feature. Test: changing any target at or after a stamp leaves that stamp's value unchanged. S. After 712.
- [ ] 714. **Recipe: regress each entity on shared anchor streams** (2.4): `merge(carry=anchors)` without `group`, per-entity `increment`, `rls`/`ewridge(group=)` with `emit_sigma`, loadings from `coef()`. States the attenuation `r_a/(r_a+r_e)` and holds it against a simulation's true loading at several rate ratios; gates anchor age against the entity's own step; gives the next-interval regressor with summed coefficients where anchors are not much faster. Memory at N k² stated. Oracles: `join_asof` plus per-entity statsmodels WLS and padasip RLS for the arithmetic, chunked and resumed; the simulation for the bias. S-M. No deps.
- [ ] 716. **`kmeans(emit_radius=True)`** (2.5): `radius = sqrt(r2_j)` of the read cluster, `cluster_weight = n_j` before the row, `dist_scaled = dist / radius` (null where `r2_j` is 0), `far` (null while no cut exists). The docstring says `dist_scaled` reads the cluster's own radius and `far` the typical one, and gives the `F(p, p·m)` reference. Output only. Oracle: the longhand reference's radii; a Gaussian mixture for the calibration bound below. S. No deps.
- [ ] 717. **Recipe: cluster entities by their stream features** (2.5): as drafted, plus a pointer to `gmm` for clusters that are not round, and 707/718 for churn. S. After 716.
- [ ] 718. **Idle and flag close in `with_windows(group=)` and `merge(group=)`** (2.1; new). The same rule and keywords as 707 and 709, so a pool's per-key state is bounded in every stage. The runner's silent list is the index. An operator that carries across a `gap_cap` cut (`increment`, and whichever others the task finds) starts over at an idle close, stated in its docstring. Checkpoint and merge-state fixtures. M. After 707.
- [ ] 719. **Research: loadings on shared anchors in O(N k)** (2.4; new). One anchor Gram for the pool, k cross-moments an entity, `β_i = Σ_AA⁻¹ c_i`; first as a composition of `marginal`, `ew_cov` and one solve at the snapshot, held to per-entity WLS on synchronous data; then the Hayashi-Yoshida pairing for ticks at their own times, held to a simulation's true loadings. Report state and time against 714 at N = 10^5, k = 20. No build without the report. S (research). After 714.

## Test bounds each build must hold

Every one stands on both sides of its threshold, on a threaded pool, at
several chunkings including one row a chunk.

**705**
- `ewm_sum` of ones under `ties="prefix"` equals the recursion on every row
  within a stretch, relative error at most 1e-12 (measured 2.8e-14), with at
  least 5% of rows in tied stamps. Under the default `ties` the test shows
  the rows that differ, so the recipe's choice is pinned.
- A gap just under `gap_cap` decays; just over it restarts.
- On steady Poisson streams at 0.3, 1, 3, 10 and 30 events a fast half-life,
  `z` has a standard deviation in [0.9, 1.1] and `P(z > 3)` under 0.01.
- On a new stretch the ratio of `ewm_rate`s has median within 10% of 1 from
  the first row that gives a value; `z` is null while its variance is not
  above 0.
- A planted burst (rate times 5 for two fast half-lives) gives `z > 3` within
  one fast half-life in at least 95% of draws at 10 events a half-life.
- The read at `t` equals a probe row's value to 1e-12, on both sides of
  `gap_cap`.

**706**
- `ready` equals "a weight-0 probe row at `at` has no `withheld_reason`", for
  every group, for a decayed model after a gap of 20 half-lives (ready) and
  for a clock-window model at an `at` past the window (not ready).
- `ready` is unchanged by a save and load, and the call moves no state: the
  bytes saved before and after it are equal.

**707, 709, 718**
- Outputs, the closed queue's rows and their order, `summary()` and the
  bytes saved at any row are equal under every chunking.
- Equal to the bit to `drop_groups` called just before each closing row.
- A step of exactly `group_idle` does not close; the next representable
  clock value does. On a temporal clock the test is in integer nanoseconds.
- A weight-0 row: does not close a group, does not keep one alive, is not
  refused for its clock, and after a closing row is scored as a fresh
  stream's row, at any chunking.
- A weight-0 flagged row closes nothing and is counted; a flagged row with a
  null target closes and teaches nothing.
- Save at any row, resume with `skip_learned` on input that overlaps: the
  outputs and closed rows equal the run that never stopped, including a cut
  inside a stamp that holds a close.
- With keys that arrive for ever and each live for a bounded span, the
  bank's, the runner's and the merge's state bytes stay under a bound that
  depends on the keys alive within `group_idle`, over a stream of at least
  100 times that many keys.
- A row behind the spec's newest clock is refused by row, and the bank is
  left as it was.

**712**
- After any history of adds, replacements and removals, every output equals,
  bit for bit, the output of a fresh operator fed the surviving entries in
  sorted order.
- A constant cross-section has variance exactly 0.0 and a standard deviation
  of 0.0, never negative, never NaN, after 10^6 replacements.
- Mean 1e9, sd 1e-3: variance within 2 ulps of the `fractions` value.
- Two values one ulp apart: the exact variance.
- A value whose square overflows never reaches the state; after it is
  replaced, the outputs equal those of a stream without it.
- Quantile, rank, minimum and maximum equal Polars on the forward-filled
  pivot bit for bit, including `-0.0` and `0.0`.
- Saved bytes depend on the entries alone: two histories with the same
  surviving entries save the same bytes, and a loaded state continues to the
  bit.
- `max_age`: an entry of age exactly `max_age` is in; the next clock value
  is out.
- Time per change and per read on arm64 and x86, and bytes a group, beside
  today's per-stamp form, in the task's report before it lands.

**713**
- Changing any target at or after a stamp leaves the `closed="left"` value
  at that stamp unchanged, under `embargo` and under `label_clock`.

**714**
- Synchronous data: coefficients equal per-entity statsmodels WLS within the
  tolerance the existing `rls` oracle holds, chunked and resumed.
- Poisson ticks at 100, 10, 3 and 1 anchor ticks an entity tick: the fitted
  loading over the true one is within 0.02 of `r_a/(r_a+r_e)`. The remedy
  the recipe gives is within 0.03 of 1 at 10 and above.

**716**
- On a stationary mixture of round Gaussian blobs with different spreads,
  the mean of `dist_scaled²` over each cluster's own rows is in [0.9, 1.1]
  once the cluster's weight is past 100, and its 95th percentile is within
  10% of `F(p, ∞)`'s.
- `dist_scaled` is null, not infinite and not NaN, on every row read against
  a cluster whose `r2_j` is 0. `far` is null on every row before the first
  cut exists.
- The new fields are equal under every chunking, and a state saved before
  the change loads and gives them.

## What goes back to the user

1. **Decision 1.** The names stand, but idle and flag close must combine
   (and sit beside `"session"`). Either `group_close` takes a list, or
   `group_idle=` and `group_close_on=` each stand alone with no mode word.
   I recommend the second.
2. **Decision 2.** `group_idle` always requires the spec's rows in clock
   order across groups. The per-group "lazy" rule is not kept as a silent
   fallback, because it closes a group at a different row. If the user wants
   it for unordered streams, it gets its own name.
3. **Decision 6**, only if 705 confirms the five-kernel recipe: whether the
   standardized burst statistic becomes an operator.
4. **New work the user has not seen**: 709b (flag close beside
   `label_clock`), 718 (the runner and the merge) and 719 (the O(N k)
   research). 718 is needed for the requirement's purpose; the other two are
   the user's to rank.

## Scratch checks

In `.claude/coord/req-2026-12-13/scratch/fable/`, run with slot 4's Python:

| file | what it shows |
|---|---|
| `intensity.py` | `ewm_sum` of ones against the recursion by `ties` and `gap_cap` |
| `burst_se.py` | the log ratio's standard error: empirical, the research's, with the covariance, from squared-weight sums |
| `burst_z.py` | false alarms of the two burst statistics by events per half-life |
| `ready.py` | which weight gates the row after a gap |
| `exact_var.py` | the variance formed from exact sums in one double, in double-double, in rationals |
| `exact_final.py` | the exact last step by expansions, TwoProduct and one rounding |
| `epps.py` | the loading on a last-observed anchor by tick-rate ratio, and three remedies |

Not run: the superaccumulator's time (an estimate), tick's intensity
tracking on given timestamps, and anything in the bank or runner beyond
reading the code named above.
