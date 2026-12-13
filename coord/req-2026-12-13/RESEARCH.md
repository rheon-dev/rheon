# Research: requirements 2.1-2.5 of 2026-12-13, against rheon/main

Read-only research on rheon/main `6f4b9bb49` (2026-12-12). No repo file was
edited. Scratch checks are in `scratch/`. They ran on the older build in
`/Users/hgilde/rheon` (2026-11-28), whose `ewm_sum` is unchanged in what they
touch.

## Summary

| req | exists today | gap | size | when |
|---|---|---|---|---|
| 2.1 KeyedPool | Most of it. A spec's `group=` is the keyed container: state is created on first sight, one spec per estimator kind, and one bank holds many specs. `drop_groups` gives explicit eviction (Python and the Rust `rheon_bank::Bank`). `groups()` gives each group's `clock_last`, which supports a hand-written TTL sweep. `group_close` (`monotone`/`session`) closes groups automatically and emits `closed_groups()`. `min_weight`/`min_settled_frac` gate warm-up (state still learns). `last_row()`, `coef()` and `summary()` give snapshots. `max_total_bytes` caps memory | (a) No clock TTL inside the plan or the CLI, and no "a returning key starts fresh" rule. (b) No eviction on a row flag (settlement) inside the plan. (c) No read-time readiness column on a snapshot. (d) Single-row latency of `rheon_bank` is unmeasured | M (a), M (b), S (c), S (d) | after |
| 2.2 Arrival intensity | Yes, as a composition. `rp.ops.ewm_sum(ones, half_life=)` per group is exactly `λ_i = λ_{i-1}e^{-αΔ} + 1` (scratch: 1.7e-14 relative to the direct sum on 4,000 rows with 194 tied stamps). `ewm_rate` gives it per unit time. A ratio of the two is the burstiness ratio. Ties (`ties="instant"`), steps back (`on_step_back`, `restart_after_step_back`) and `gap_cap` are already the library's rules. `hawkes` is the model-based form | A recipe, an oracle test, and a principled withhold for the ratio in place of an epsilon. A read at an arbitrary `t` is a closed form on the last value | S | before or after (doc only) |
| 2.3 Cross-sectional aggregators | Partly. `rp.ops.cross_mean/std/rank/quantile/ref` reduce across groups, but over the rows sharing one clock stamp, not over each group's latest value | A "latest value of each group" cross-section with staleness (`max_age`), entry and exit by weight or null, O(1) moments with exact (drift-free) add and remove, and O(log G) quantiles, min and max | L | after |
| 2.4 Multi-anchor RLS | Yes, as a composition: `rp.stream.merge(carry=anchors)` (last observed value plus `<c>_age`), then `rp.ops.increment` per entity, then `rls`/`ewridge(group=entity, half_life=)` with `emit_sigma`, then `coef()`/`last_row()`. `marginal` covers k separate univariate betas in O(k) state | A recipe plus oracle test; `merge` cannot carry an ungrouped (shared) column beside grouped ones in one call; memory at large N·k² needs stating | S (recipe), S-M (merge) | after |
| 2.5 Decayed online k-means | Yes. `rp.spec.kmeans` has a clock half-life on centre weights, an out-of-sample `cluster`, `dist` and `dist_second`, `standardize` (EW variance per feature) and `scale_floor`. `micro` (DenStream-like), `gmm`, `half_space_trees` and `random_cut_forest` are the alternatives | `dist` is not relative to the cluster's own spread, so it does not compare across clusters as an anomaly score. The model already keeps `r2_j` and a "far" test and emits neither | S | after |

Translation to rheon's surfaces. A per-tick `update(key, ts, value)` is a
row of a frame with a `group` column. The same spec runs in three places: the
chunk-fed `ModelBank` (Python, or `rheon_bank::Bank` in Rust), the LazyFrame
plan (`lf.rheon.fit_predict`, `.rheon.with_windows`), and the CLI (TOML,
`--closed-groups`). Anything proposed below is a spec or operator option, so
it reaches all three. Methods such as `evict(key)` exist only on the bank
objects (`drop_groups`). The plan and the CLI need a data-driven equivalent
(a flag column or a clock rule), which is also what keeps rule 3 (chunk
invariance) by construction.

---

## 2.1 KeyedPool

### 1. What rheon already has

| functional requirement | rheon today | covers? |
|---|---|---|
| map `entity_id` to any estimator by factory or config | `group="entity"` on any `rp.spec.*` builder: one state per (spec, group), created on the first row of the key. The spec dict is the factory, and JSON (`rp.spec.to_json`) is the config for the CLI and `rheon_bank`. `python/rheon/_spec.py` `_common(group=...)`, `crates/rheon-polars/src/bank.rs` | covers |
| `update(key, ts, value)`, lazy init | a frame row `(group, clock, target/features)`. `fit_predict` predicts each row before learning it (rule 2). A new key starts empty, or shrunk to a parent with `prior_from`/`prior_weight` (`docs/how-to/shrink-each-groups-fit-toward-a-parent.md`) | covers (batched, not per tick) |
| `evict(key)` | `ModelBank.drop_groups(keys, spec=)` (`python/rheon/polars/_bank.py:830`) and `rheon_bank::Bank::drop_groups` (`crates/rheon-bank/src/bank.rs:365`). A dropped key that returns starts fresh | covers on the bank, misses in the plan and the CLI |
| TTL, lazy on access plus `evict_expired(now, ttl)` | No clock TTL. The `groups()` docstring itself shows the manual sweep: `bank.groups().filter(pl.col("clock_last") < cutoff)` then `drop_groups`. `group_close="monotone"` (a higher key closes the lower) and `"session"` (a session change closes the span) free state and queue `closed_groups()` (`docs/how-to/close-groups.md`). `max_total_bytes` refuses new groups past a cap and warns at 1 GiB | partly: sweep by hand only, no lazy "returning after TTL starts fresh" |
| warm-up gating, state updates immediately | `min_weight` (portable n_eff gate, rule 8), `min_settled_frac`, and per-model gates (`warm_rows`/`warm_span`, the noise gate `max_error_inflation`). Withheld rows still learn, and `withheld_reason` says why | covers (as weight, not a row count, per the "no row counts" rule) |
| snapshot of active, warmed entities as a DataFrame | `last_row(spec, group)` (each group's last output row, unnested, with `withheld_reason`), `coef()`, `summary()`, `groups()`. `fit_predict_arrow` is the Arrow PyCapsule path. `coef_every` emits coefficients on a clock cadence inside the stream | covers, except "ready now" is not a column (below) |

### 2. The gap, and what would break a hard rule as written

- **TTL by wall clock** breaks rule 4 and "clock as column": the only time
  is the clock column. A TTL is a span on the clock, like `gap_cap`.
- **"Lazy eviction on access"** is a per-row rule on the group's own data: a
  row whose step since its group's last counted row exceeds the TTL starts
  the group fresh. It is chunk-invariant by construction, works in parallel
  per group, and needs no new state, since `clock_last` is already kept
  (`groups()` reports it). Rule 9: a weight-0 row moves no clock, so it
  neither refreshes a key's TTL nor counts as its return.
- **The periodic sweep `evict_expired(now, ttl)`** only frees memory. It
  agrees with the lazy rule only if no row of a swept group can later arrive
  with a clock under `now`. That holds when the spec's rows are in clock
  order across groups, as `cross_*` and `merge` already require. Without
  global order, a sweep can free a group whose next row (behind the global
  clock) would have continued it. That would break rule 3, because the
  output would depend on when the sweep ran.

  With global order, sweeping at the end of every chunk and every call
  leaves exactly `{clock_last >= newest - ttl}` at every save point under any
  chunking. That keeps rule 3 for outputs and for the bytes saved.
- **Rule 5.** No per-group layout changes: the TTL is a spec field, and the
  sweep index is rebuilt at load from each group's `clock_last`, not
  serialized. A new spec key needs `#[serde(default)]` and, since the spec
  sits in the state, the usual fixture and schema step (copy to `v<N>/`, a
  trivial loader).
- **Snapshot "excluding unwarmed keys" vs out-of-sample.** `last_row`'s
  `withheld_reason` is the gate before the last row was learned. A snapshot
  read after it should use the gate the next row would meet: the weight
  after the update, decayed to the read clock. Otherwise a key that crossed
  `min_weight` on its last row reads as unwarmed. This is a read, so it is
  fine under rule 2, provided it is defined as "the gate at `at=`".
- **Explicit `evict(key)` in the plan and the CLI** needs to come from the
  data: a boolean column marking a key's last row (settlement), closed after
  that row is learned. This is chunk-invariant.
- **Per-tick FFI overhead** is answered by batching today. The single-row
  cost of `rheon_bank::Bank::fit_predict` (for a Rust service that does see
  ticks one at a time) has not been measured.
- `group_close` is refused beside `embargo`/`label_clock`, because held rows
  outlive the group. The same refusal should carry over at first.

### 3. Literature and oracle

TTL or idle expiry is an engineering rule, not an estimator. The oracles:

- `drop_groups` called at the same rows (the lazy rule is equal to the bit
  to a drop just before the returning row).
- For a fresh restart, a fresh bank fed the post-gap rows alone.
- Polars itself: `group_by` with `diff` of the clock to find each key's
  restarts.

Session expiry in stream processors (Flink's session windows with a gap,
Kafka Streams' inactivity gap) is the same rule. Precedent only.

### 4. Proposed design, smallest first

1. **Readiness at read time** (S): `last_row(..., at=None)` and `groups()`
   gain `ready` (and `weight_at`). `ready` is true where the post-update
   n_eff, decayed to `at` (default the group's own `clock_last`), meets
   `min_weight`/`min_settled_frac`. No state change. Snapshot of warmed keys:
   `bank.last_row(at=t).filter("ready")`.
2. **`group_close="idle"` with `group_idle=<span>`** (M). Lazy rule: a row
   whose clock step since the group's last counted row exceeds `group_idle`
   closes the old group (queued to `closed_groups()`, as the other modes
   do) and starts a fresh one; `summary()` counts it. Sweep: at each chunk
   end and call end, and at `drain_to(clock)`, groups with
   `clock_last < newest - group_idle` are closed and freed. The sweep is
   allowed only when the spec's rows are in clock order across groups: the
   bank refuses a row behind that spec's newest clock, naming it, as
   `cross_*` does. Without that order, the lazy rule alone applies and memory
   is freed with `drop_groups`.

   State: none serialized. In memory, an ordered index of `(clock_last,
   group)`, about 48 B a group. Cost per row O(1) for the lazy check, plus
   O(log G) per index move (only where a group's `clock_last` changes order:
   once per group per chunk if updated at chunk end). Keywords: `group_idle`
   (span, no default: required with the mode).
3. **`group_close="flag"` with `group_close_on="<bool column>"`** (M): the
   flagged row is predicted and learned, then the group closes and is
   freed. This is settlement in the plan and the CLI. No state.
4. **`drop_groups(before=clock)`** on both banks (S): the requirement's
   `evict_expired(now - ttl)` as one call, for chunk loops; the user owns
   its timing, as with `drop_groups` today.
5. **Measure** single-row and small-batch `rheon_bank::Bank::fit_predict`
   latency on arm64 and x86, as the per-tick deployment number (S).

### 5. Open questions for the user

- **Names.** `group_close="idle"` plus `group_idle`, and `group_close="flag"`
  plus `group_close_on`, extend the existing family. Polars has no TTL
  concept to match. *Recommend these names.*
- **Sweep without global clock order.** Options: (a) refuse the sweep and
  keep the lazy rule only; (b) sweep against `newest - group_idle -
  lateness` with a `lateness` keyword. *Recommend (a)*: inputs from `merge`
  are globally ordered already, and (b) adds a calibration nobody can pick
  from first principles.
- **Memory-pressure eviction** (least recently updated when
  `max_total_bytes` is hit). It is deterministic, but it changes outputs as
  a function of byte sizes, which no user reasons about. *Recommend not to
  build it.* Keep the refusal, and let idle closure bound the groups.

---

## 2.2 Continuous-time arrival intensity

### 1. What rheon already has

- **`rp.ops.ewm_sum(input, half_life=, ...)`** in `.rheon.with_windows(clock=,
  group=, gap_cap=)` (`python/rheon/polars/ops.py:639`). On a column of
  ones it is `Σ_k 2^{-(t - t_k)/h}` over each group's rows at or before the
  row: the requirement's `λ(t_i) = λ(t_{i-1})e^{-αΔ} + 1`, with
  `α = ln 2 / h`.

  Scratch `scratch/intensity_check.py`: 5 groups, 4,000 rows, 194 tied
  stamps. The maximum relative error against the direct sum is 1.7e-14, and
  the recursion's value at each stamp's last row matches too. At `dt = 0`,
  `ties="instant"` gives every row of a stamp the stamp's total (Polars'
  `rolling_*_by` convention), and `ties="prefix"` gives the running count.
  Both are safe.
- **`rp.ops.ewm_rate`** (`ops.py:801`): the same sum per unit of decayed
  time, so a Poisson stream reads its rate. Its docstring states the bias at
  a stretch start and on a grid.
- **Out of order:** `on_step_back="error"|"skip"`, `restart_after_step_back`
  (the library convention). `gap_cap` ends windows at a long gap, so a
  dormant stream starts over. Set `gap_cap` well above the slow half-life
  where a dormant period is data.
- **`rp.spec.hawkes`** (`python/rheon/_spec_point.py`,
  `crates/rheon-core/src/hawkes.rs`): fitted conditional intensity
  `intensity_<t>`, read before the row's events. Its excitation `R_ju` is
  the same decayed sum, times `β`. A row with a null target is a clock tick
  that reads the intensity at that time.
- **Clock-health operators:** `clock_step` (mean, std, zeros and backs of
  arrival steps), `clock_lag`, `clock_drift` (`docs/how-to/watch-a-feeds-timing.md`).

### 2. The gap

- **A read at `t >= t_last` without mutating** is the closed form
  `λ_last · 0.5 ** ((t - t_last) / h)` on the last output row: one Polars
  expression, a difference of clocks per rule (8).

  `ModelBank.predict` learns nothing, for `hawkes`. For the window operators,
  running query rows through `with_windows(load_state=bytes)` without
  `save_state` leaves the saved state untouched. No new mechanism is needed.
- **The ratio's floor or epsilon** is a calibration with no first-principles
  value. A principled gate exists. For a decayed count of Poisson arrivals
  at rate `r`, Campbell's theorem gives `E λ = r/α` and `Var λ = r/(2α)`, so
  the relative standard error is `1/sqrt(2λ)`. The ratio's is about
  `sqrt(1/(2λ_f) + 1/(2λ_s))`. Withhold (null) while that exceeds a keyword,
  instead of flooring the denominator. This is the "estimate's own
  uncertainty" guard the no-row-counts rule asks for.
- **Normalization.** Raw `λ_f/λ_s` sits at `h_f/h_s` on a steady stream.
  The ratio of rates (`ewm_rate`, or `α·λ`) sits at 1. Recommend the rate
  form.

No hard rule is at risk: all of this is existing operators.

### 3. Literature and oracle

- Hawkes (1971), *Biometrika* 58(1):83-90. Ozaki (1979), *AISM* 31:145-155:
  the O(1) recursion for the exponential kernel. Campbell's theorem / Rice
  (1944) for the shot-noise mean and variance. Burstiness alternatives: Goh
  & Barabási (2008), *EPL* 81:48002 (`B = (σ-μ)/(σ+μ)` of inter-event
  times); Kleinberg (2002), KDD, "Bursty and hierarchical structure in
  streams".
- **Oracles:**
  - `tick` (in the dev group, 0.8.0.2): `SimuHawkesExpKernels` with
    `track_intensity`, at `μ = 0` and adjacency `1/β`, gives the same decayed
    sum.
  - Polars' own `ewm_sum_by` (the docstring holds `ewm_sum` equal to it on
    distinct stamps).
  - The direct numpy sum.

### 4. Proposed design

No new code in the core. One how-to, "Measure arrival intensity and
burstiness", with an oracle test (`tick` plus Polars). Its contents:

- `ewm_rate` at two half-lives and their ratio;
- the `1/sqrt(2λ)` gate written in Polars;
- the read-at-`t` closed form;
- ties and steps back.

Optional, only if the user wants it as an operator (S-M):
`rp.ops.ewm_rate_ratio(input, fast=, slow=, max_rel_se=0.5)`, whose
keyword is a calibration with a default. State is two decayed sums a group
(16 B), already what two `ewm_rate` calls hold.

### 5. Open questions

- **Recipe or operator.** *Recommend the recipe:* the ratio is one line of
  Polars, and a new operator is API surface to maintain.

---

## 2.3 Incremental cross-sectional aggregators

### 1. What rheon already has

- **`rp.ops.cross_mean`, `cross_std`, `cross_rank`, `cross_quantile`,
  `cross_ref`** (`ops.py:2590-3091`; task 557;
  `docs/how-to/compare-each-group-with-the-others.md`). They reduce across
  every group's row at one clock stamp (or over `neighbors=`) and broadcast
  the result back. `closed="left"` is the causal form, `weight=` excludes
  rows, the cap is `max_state_bytes`, and Polars' `.over(ts)` is the oracle.
- **`merge(carry=...)`** forward-fills a column per group, with its age.
- **Detection:** drift detectors (`emit_drift`, `drift_kind="cusum"|...`),
  `emit_breaks` (`cusum_<t>`), and `bocpd` all read a model's residuals.
  A scalar stream reaches them through a spec on it: a `holt` level or an
  intercept-only fit on the scalar, with `emit_drift`. That form is
  unverified on this build; `features=[]` is used with `holt` in
  `tests/test_holt.py`.

### 2. The gap

The requirement is a cross-section over each active key's *latest* value
(last observation carried), not over rows that share a stamp. A pool's keys
tick at their own times and rarely share a stamp. What is missing:

- **(a) A per-group "latest value" held in the window runner.** It enters
  on a row with a value and weight above 0. It is replaced on the group's
  next such row. It leaves on a row with a null value or weight 0 (for
  example `withheld_reason` not null, the warm-up rule), on age past
  `max_age`, or on the group's restart under a break.
- **(b) Count, mean and variance with O(1) add and remove.** Without
  drift, that is the main design question below.
- **(c) Min, max and quantiles under removal.** Insert-only sketches (GK,
  KLL, t-digest) cannot delete. DDSketch can, because its buckets are
  counts, as long as no bucket collapse has happened. Exact answers need an
  order-statistic multiset, O(log G) a change.
- **(d) A scalar output on every row.** Feeding it to CUSUM is the
  composition above.

Hard rules:

- **Rule 3:** the aggregate at a row must be a function of the multiset of
  latest values, not of the order of updates. Exact accumulation makes that
  true by construction. Plain Welford add/remove does not (it is
  deterministic given row order, so chunk-invariant, but it drifts).
- **"Periodic exact recalibration every M evictions"** is a fixed count.
  Replace it with a condition: recompute from the held values when the
  running error bound (`γ_n Σ|x|`, Higham ch. 4) exceeds a set fraction of
  the variance. Better still, make removal exact, so that no recalibration
  exists.
- **Decay:** the cross-section is unweighted over keys (or weighted by a
  column), so add/remove does not conflict with decay. Staleness is
  `max_age` on the clock, not a weight that fades. A decayed cross-section
  (each key's value weighted by its age) would stop being O(1) to remove,
  so leave it out.
- **Global clock order** across groups is required, as `cross_*` already
  requires.

Drift, measured (scratch `scratch/addremove_drift*.py`, a pool of 1,000,
mean 1e6, sd 1):

| method | relative variance error | conditions |
|---|---|---|
| Welford add + reverse-Welford remove | 3e-11 → 1.8e-10 | 10^3 → 10^6 replacements |
| Welford add + reverse-Welford remove | 3.3e-10 | 2e5 replacements, mean moving 1e6 → 1e7 |
| Neumaier sums shifted by a fixed `K` | 1.8e-12 | the same moving mean (`K` goes stale) |
| exact sums of `x` and `x²` | 0 | throughout |

### 3. Literature and oracle

- **Add and remove:** Welford (1962), *Technometrics* 4(3); West (1979),
  *CACM* 22(9):532-535 (weighted updates); Chan, Golub & LeVeque (1983),
  *Am. Stat.* 37(3); Schubert & Gertz (2018), SSDBM, "Numerically stable
  parallel computation of (co-)variance".
- **Compensated and exact summation:** Kahan (1965), *CACM* 8(1);
  Neumaier (1974), *ZAMM* 54; Higham, *Accuracy and Stability of Numerical
  Algorithms* (2002), ch. 4; Ogita, Rump & Oishi (2005), *SIAM J. Sci.
  Comput.* 26(6):1955-1988 (TwoSum, TwoProduct, Sum2, Dot2); Shewchuk
  (1997), *Discrete Comput. Geom.* 18:305-363 (the basis of Python's
  `math.fsum`); Neal (2015), "Fast exact summation using small and large
  superaccumulators", [arXiv:1505.05571](https://arxiv.org/pdf/1505.05571)
  (C code, and the PyPI [`xsum`](https://pypi.org/project/xsum/1.1.0)
  package); Demmel & Nguyen (2015), *IEEE Trans. Comput.* 64(7),
  reproducible summation.
- **Quantile sketches:** Greenwald & Khanna (2001), SIGMOD; Karnin, Lang &
  Liberty (2016), FOCS (KLL); Dunning & Ertl (2019), arXiv:1902.04023
  (t-digest); Masson, Rim & Lee (2019), *PVLDB* 12(12) (DDSketch, relative
  accuracy, mergeable). Deletion-capable (turnstile) quantiles: Cormode &
  Muthukrishnan (2005), *J. Algorithms* 55 (Count-Min / dyadic).
  Order-statistic trees: CLRS ch. 14.
- **Oracles:**
  - Polars: pivot each group's latest value forward (`forward_fill` over a
    `group_by` of clock), then `mean`/`var`/`quantile` across, per row.
  - `math.fsum` and `fractions` (exact).
  - river's `stats.Var.revert`, as a second opinion on the Welford remove
    path.
  - numpy's `quantile(method="inverted_cdf")`, already the `cross_quantile`
    oracle.
  - `ddsketch` (dev group) for the sketch path.

### 4. Proposed design

`cross_mean/std/quantile/rank` gain `carry=False` (default: today's
per-stamp form) and `max_age=None`. Under `carry=True` they reduce over each
group's latest value as of the row. `closed="right"` includes the row's own
update; `"left"` reads the cross-section before the row's update. The rest
of what each mode does is in item (a) of the gap. New `cross_min`/`cross_max`
would match Polars' `min`/`max`.

- **Moments:** exact sums of `w`, `w·x` and `w·x²`, each product split
  exactly by TwoProduct (FMA) into hi and lo before adding. Adding and
  removing are then exact inverses, and `count`, `mean` and `var` are
  formed once from exact sums. That means no drift, no recalibration
  keyword, and bit-identical results under any update order. Unit weights
  first, `weight=` second (`w·x·x` is two TwoProducts, four terms).
- **Accumulator:** a Neal small superaccumulator, 67 × 64-bit chunks = 536
  B each, so 3 × 536 ≈ 1.6 KB per operator, independent of G. Add or
  remove costs a few ns (Neal measures under 2× a plain sum).
- **Quantiles, min and max:** an exact order-statistic multiset (B-tree with
  subtree counts), O(log G) per change and about 40 B per group.
- **Per-group state:** latest value, weight and clock, 24 B plus key
  storage. With the multiset, about 64-80 B a group. At G = 10^5 that is
  about 8 MB, held to `max_state_bytes`, which the user raises (task 700).
- **Speed:** O(1) moments plus O(log G) for quantiles per row, against
  today's O(rows at the stamp).
- **Rule 5:** a new operator state form, so fixtures for the window
  checkpoint (copy to `v<N>/`, a loader).
- **Feeding CUSUM:** recipe. `with_windows(regime=cross_mean(..., carry=True))`,
  keep one row per stamp, then a spec on it with `emit_drift=True,
  drift_kind="cusum"`, or `bocpd`.

### 5. Open questions

- **Exact or compensated.** Exact (superaccumulator) or compensated with a
  condition-triggered recompute. *Recommend exact:* it costs about 1.6 KB
  per operator, removes the calibration, and makes chunk invariance and
  continuation hold to the bit by construction.
- **Quantile engine.** Exact multiset, or DDSketch with deletion. *Recommend
  exact:* it is O(G) memory, which the held latest values need anyway.
  Offer DDSketch only if G reaches about 10^7.
- **Mean, std and variance outputs:** variance with `ddof` as in Polars
  (default 1), matching `cross_std` today.

---

## 2.4 Multi-anchor RLS per entity

### 1. What rheon already has (composition, every piece built)

1. `rp.stream.merge(anchors, entities, clock="ts", carry=["a1", ..., "ak"])`
   *without* `group`. The anchors' last observed levels, with `<c>_age`, are
   carried to every row (`python/rheon/polars/stream.py:1864`;
   `docs/how-to/merge-streams-by-the-clock.md`).
2. `.rheon.with_windows(group="entity", da_j=rp.ops.increment("a_j"),
   dy=rp.ops.increment("px"))`. Each anchor's change over that entity's own
   inter-tick interval is the synchronous pairing. It avoids Epps' attenuation
   for the anchors (`docs/explanation/asynchronous-series.md`). A stale
   anchor is gated with `weight = 0` where `a_j_age` exceeds a bound.
3. `rp.spec.rls("beta", targets=["dy"], features=["da_1", ...],
   group="entity", clock="ts", half_life=..., emit_sigma=True)`, or
   `ewridge`. RLS with forgetting is per row (`lam`) or on the clock
   (`half_life`), with the `delta` prior (`_spec.py:2539`).
4. The betas and residual variance come from `coef()`, `last_row()`, or
   per row (`coef`, `sigma_dy`). `marginal` gives k separate univariate
   betas at O(k) state. `prior_from` shrinks sparse entities toward a pooled
   parent.

### 2. The gap

- **No recipe or test** holds the composition end to end.
- **`merge` scopes `carry` by `group` when `group` is given**, so one call
  cannot carry shared anchors to every entity and also validate per-entity
  order. Two merges work today.
- **"Time-decayed anchor state"** (an anchor's EW level in place of its last
  value) is `rp.ops.ewm_mean("a_j", ...)` without `group`, then
  `increment` per entity. It is possible but biased (the anchor's increment
  is smoothed). *Recommend last-observed plus an age gate.*
- **Memory:** `rls` per entity keeps about `(k+1)²` doubles plus targets,
  about 3.7 KB at k = 20, plus the bank's per-group overhead (about 1 KiB:
  `stream/scratch_pool.rs`). At N = 10^5 that is about 470 MB. That is
  allowed (bounded by groups), but it should be stated, and the TTL
  (2.1) is what keeps N bounded.
- **No hard rule at risk:** the features are pre-target and known at the
  row (rule 2). Increments are per group and chunk-invariant.

### 3. Literature and oracle

- Haykin, *Adaptive Filter Theory*, 5th ed. (2014), ch. 10 (exponentially
  weighted RLS). Ljung & Söderström (1983).
- Asynchronous regressors: Epps (1979), *JASA* 74(366); Hayashi & Yoshida
  (2005), *Bernoulli* 11(2):359-379 (overlapping-interval covariance; the
  per-entity-interval increment is its regression analogue);
  Barndorff-Nielsen et al. (2011), *J. Econometrics* (refresh time,
  `rp.stream.refresh_time`).
- Factor models on anchors: the k-anchor projection is a time-series
  regression on observed factors (Fama-MacBeth style first pass).
- **Oracles:**
  - `padasip` (dev group) `FilterRLS` with forgetting `mu`.
  - `statsmodels` WLS with weights `λ^(T-t)` per entity.
  - Polars `join_asof` in place of `merge(carry=)`.

### 4. Proposed design

- **(S)** A how-to "Regress each entity on shared anchor streams" with an
  oracle test. It uses `join_asof` plus per-entity statsmodels WLS to the
  bit, under any chunking and with a save and load mid-stream. It states
  the memory at N·k², and `marginal` as the O(k) alternative.
- **(S-M)** `merge(..., carry=[...], carry_shared=[...])`: carry the listed
  columns across all groups while `group=` scopes the rest. State is one
  row of shared carried values per merge (8k B plus ages).

### 5. Open questions

- **`carry_shared` or two merges.** *Recommend `carry_shared`*, after the
  recipe shows the need.

---

## 2.5 Time-decaying online k-means

### 1. What rheon already has

`rp.spec.kmeans` (`python/rheon/_spec_cluster.py:18`,
`crates/rheon-core/src/cluster/kmeans.rs`):

| requirement | `kmeans` |
|---|---|
| features in R^d with timestamps | `features=[...]`, `clock=`, and `gap_cap` |
| exponential forgetting of centre weights | `n'_i = λ n_i` for every centre, with `λ = 0.5^(Δclock/half_life)` |
| `(cluster_id, distance)` | `cluster`, `dist` and `dist_second`, read before the row is learned (out-of-sample); `emit_distances` adds every centre's distance |
| online standardization | `standardize=True` (the default) measures in EW standard deviations per feature, floored by `scale_floor` |

Beyond the requirement it has seeding (`init`, `warm_rows`/`warm_span`),
mini-batch cadence, split-merge and dead-centre re-placement, and frozen
`centers=` for scoring only.

Alternatives: `micro` (DenStream-style micro-clusters with an `outlier`
flag), `gmm` (likelihood), and `half_space_trees`/`random_cut_forest`
(anomaly scores).

Clustering entities is one spec without `group`, over rows that carry each
entity's features, often outputs of a per-entity bank. The entity's current
cluster is Polars `group_by(entity).last()` on the output.

### 2. The gap

- **`dist` is in global feature-std units.** Clusters of different spread
  make it incomparable as an anomaly score. The model already keeps each
  centre's EW squared radius `r2_j` and a "far" test (`d² > f·R̃`, about
  four standard deviations), but emits neither.
- **`warm_rows` defaults to 500, a row count.** It predates the
  no-row-counts rule; `warm_span` exists. It is not in scope here, but
  should be noted for 538/552.
- **No hard rule at risk:** the new fields are pre-target reads of existing
  state.

### 3. Literature and oracle

- MacQueen (1967), sequential k-means; Sculley (2010), WWW, "Web-scale
  k-means clustering" (mini-batch); Aggarwal, Han, Wang & Yu (2003), VLDB
  (CluStream); Cao, Ester, Qian & Zhou (2006), SDM (DenStream).
- **Oracles:**
  - Today: scikit-learn `KMeans`/`MiniBatchKMeans` and the longhand
    `tests/reference_cluster.py::KMeansRef`.
  - river's `cluster.KMeans(halflife=)` moves centres by a fixed fraction
    a row, not by a clock decay, so it is a second opinion only at fixed
    cadence.
  - river `CluStream`/`DenStream` for `micro`.
  - For the new score: `dist / sqrt(r2_j)` computed longhand from `coef`
    plus the reference's radii.

### 4. Proposed design

`emit_radius=False` adds:

- `radius`, `sqrt(r2_j)` of the read cluster;
- `dist_scaled`, `dist / radius`, a cluster-relative anomaly score;
- `far`, the model's own test.

No state change, a few flops per row, and output-only, so rule 5 is
untouched. Plus a how-to: "Cluster entities by their stream features".

### 5. Open questions

- **Score definition:** `dist / radius` or a chi-square p-value. *Recommend
  `dist_scaled`* and state its approximate chi distribution in the
  docstring. A p-value assumes a spherical Gaussian blob that k-means does
  not fit.

---

## 6. Proposed PLAN tasks (from 705)

- [ ] 705. **Recipe: arrival intensity and burstiness** (requirements 2026-12-13, 2.2; `.claude/coord/req-2026-12-13/RESEARCH.md`). How-to over `ewm_sum`/`ewm_rate` of ones per group: the decayed intensity, the rate-ratio burstiness withheld while `sqrt(1/(2λ_f)+1/(2λ_s))` exceeds a stated bound (no epsilon floor), the read at `t >= t_last` as `λ·0.5**((t-t_last)/h)`, ties and steps back; oracle test against the direct sum, Polars `ewm_sum_by` and tick `SimuHawkesExpKernels` intensity. S. No deps.
- [ ] 706. **Readiness at read time** (2.1): `last_row(at=)` and `groups()` gain `ready`/`weight_at`, the gate the next row would meet (post-update n_eff decayed to `at`); no state change; oracle: a zero-weight probe row's `withheld_reason`. S. No deps.
- [ ] 707. **`group_close="idle"` with `group_idle=`** (2.1): a group's row past `group_idle` since its last counted row closes it (queued to `closed_groups`) and starts fresh; weight-0 rows neither refresh nor revive; refused beside `embargo`/`label_clock`; summary counts; spec key with `#[serde(default)]`, fixtures per rule 5; oracle: `drop_groups` at the same rows, to the bit, under any chunking. M. No deps.
- [ ] 708. **Sweep of idle groups** (2.1): under 707, close and free groups with `clock_last < newest - group_idle` at chunk ends, call ends and `drain_to`, only where the spec's rows are clock-ordered across groups (a row behind the newest refused by row); saved bytes equal at every save point under any chunking; CLI `--closed-groups`. M. After 707.
- [ ] 709. **`group_close="flag"` with `group_close_on=`** (2.1): a boolean column closes its group after the flagged row is learned (settlement) in the bank, the plan and the CLI; oracle: `drop_groups` after that row. M. No deps (shares 707's close path).
- [ ] 710. **`drop_groups(before=clock)`** on `ModelBank` and `rheon_bank::Bank` (2.1): one call for a chunk loop's TTL sweep. S. No deps.
- [ ] 711. **Measure per-tick latency of `rheon_bank::Bank`** (2.1): one-row and small batches against 1,000-row batches, arm64 and x86, a `docs/PERFORMANCE.md` line; no code change unless it shows a fixed cost worth removing. S. No deps.
- [ ] 712. **Cross-sections over each group's latest value** (2.3): `cross_mean/std/quantile/rank(..., carry=True, max_age=)` plus `cross_min`/`cross_max`, in the window runner; exact add/remove moments (TwoProduct + a small superaccumulator, Neal 2015; no recalibration count), an exact order-statistic multiset for quantiles; entry/exit by weight and null; global clock order; state about 64-80 B a group plus 1.6 KB, held to `max_state_bytes`; window-checkpoint fixtures; oracles Polars forward-fill pivot, `math.fsum`/`fractions`, numpy `inverted_cdf`, river `Var.revert`. Measure memory and speed before landing. L. No deps.
- [ ] 713. **Recipe: a cross-sectional regime stream into change detection** (2.3): 712's output, one row per stamp, into a `holt` level with `emit_drift` (`cusum`) and into `bocpd`. S. After 712.
- [ ] 714. **Recipe: regress each entity on shared anchor streams** (2.4): `merge(carry=anchors)` without `group`, per-entity `increment`, an anchor-age weight gate, `rls`/`ewridge(group=)` with `emit_sigma`, betas from `coef()`; memory at N·k² stated, `marginal` as the O(k) form; oracle `join_asof` plus per-entity statsmodels WLS and padasip RLS, chunked and resumed. S. No deps.
- [ ] 715. **`merge(carry_shared=)`** (2.4): carry listed columns across every group while `group=` scopes the rest; one shared row in the merge state, fixtures. S-M. After 714 shows the need.
- [ ] 716. **`kmeans(emit_radius=True)`** (2.5): `radius`, `dist_scaled = dist / radius` and `far` from state the model keeps; output-only; oracle the longhand reference's radii. S. No deps.
- [ ] 717. **Recipe: cluster entities by their stream features** (2.5): a per-entity bank's outputs into one `kmeans`, `dist_scaled` as the anomaly score, each entity's latest cluster by `group_by().last()`; with 707 for churn. S. After 716.

All of these come after the current release; the user asked for research
only. 705, 714 and 717 are documentation and tests and could land earlier
under the doc rule ("in-flight docs and basic maintenance").

Sources: [arXiv:1505.05571](https://arxiv.org/pdf/1505.05571),
[xsum on PyPI](https://pypi.org/project/xsum/1.1.0); the other citations
are standard references named in full above, not re-fetched.
