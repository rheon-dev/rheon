# REVIEW X3: task 537 across the library, and one policy for the caps (rheon/main 3d174eac1)

Read: `CLAUDE.md` ("State stays bounded ..."), PLAN 537, `docs/EXTENDING.md`, every `REVIEW-*.md` and `TRACKER.md` in
this directory, `clock_span.rs`, `window.rs` (the budget), `stream/state_cap.rs`, `bank/refusals.rs`, `spec/limits.rs`,
`spec/diagnostics.rs`, `spec/conformal.rs`, `spec/label_clock.rs`, `stream.rs` (`Persisted`, `state_over_cap`),
`stream/label_delay.rs`, `bank.rs` (the fields, the pre-pass, the refusal), `bars.rs` (`admit`), `windows/extrema.rs`,
`windows/moments.rs`, `windows/cross.rs`, and each kind's `fixed_bytes`/`state_bytes`/`validate`/`restore`. The
per-kind inventory was taken by three read-only survey passes over `rheon-core` (their rows are marked *survey* where I
did not re-read the line); every line a finding below rests on I read myself, and every number is in
`X3-evidence/checks.py` / `checks.out`. Sizes of Rust types (`Stamp` 32 bytes, an entry holding one 48) are from the
layout rules, not measured: no build.

## Verdict

The 537 machinery is sound where it was applied: `HeldCap` (warn at half, refuse before the row is taken) is used the
same way by 24 modules, and the kinds built since 2.0.0 each name their clock-window rows. What the library lacks is a
single account. There are eleven default byte figures (256 KiB, 2 MiB, 9 MiB, 64 MiB, 256 MiB five times with three
meanings, 320 MiB, 1 GiB), four units they are counted in (a consumer of an instance, a group, a spec's groups, a call),
and no total: nothing in the bank, `with_windows`, `refresh_time` or `merge` adds a group's parts together or the groups
together, so no number a reader is given bounds memory. Beside the part reviewers' findings (cited by id in the table),
this pass found: the cap is per model instance and per consumer, so a half-life grid multiplies it (X3-2); thirteen
settings that size state against a count ceiling or nothing (X3-3); the byte check wrapping in ten more places than
M21-5 found (X3-4); `bocpd`'s default pair of settings never consistent at any width (X3-5); twelve kinds whose load
does not hold a data-sized state to its cap, which P5-1's adopted fix needs (X3-6); `ddsketch` refusing a run where its
own paper collapses buckets (X3-7); a data-sized sketch no review named, up to 1 MiB a slot (X3-8); and held rows under
`embargo` for which the one existing bound is refused as a parameter (X3-9). The policy below reduces the open USER
items on default caps to one number (the total) and one acknowledgement (`random_cut_forest`'s forest).

## The policy: two numbers, three kinds of size, one account

**Why one is needed.** Memory held is the sum over groups of the sum over parts. A per-group cap bounds nothing while
the count of groups is the data's (P2-9, P4b-7, P5-4, P6-10), and a per-part cap bounds no group while nothing sums the
parts (P3-9, X3-2). So the total is the only cap that bounds memory, and it is the only one whose number has to come
from outside the library.

**Rule 1: the kind of size decides where the check lives and what happens at the cap.**

| class | the size is | checked | at the cap |
|---|---|---|---|
| **S**, settings-sized | a function of the spec alone: a row window, lags, a smoother's lag, trees × points, states, arms, a buffer of `n` rows | once, at the call, by one `fixed_bytes(spec)` in checked arithmetic; again at load | the spec is refused, naming the setting and the bytes. Never a run-time refusal (M16-1) |
| **D**, data-sized in a group | the data's: rows inside a span of the clock, rows held for a label, buckets, distinct values, nodes, runs | as each row goes in, before it is taken; a notice at half | a **window** (its rows are the answer) refuses, on the chunk's pre-pass where the clock alone decides it, so the bank is left as it was (P5-1). A **summary** (buckets, runs, nodes, atoms, clusters) degrades by its own rule with the loss reported (X3-7) |
| **G**, sized by the groups | one entry a group or a member: the group tables, a cross-section's open stamp, a tie's rows, the closed queue, notices | as a group or a member is admitted, against the total alone | the new group or stamp is refused; a notice at half; a monotone key closes what it passed (bars' three, P4b-7) |

**Rule 2: two numbers, tied by one count, and no third.**

- `T` = `max_total_bytes`: what one bank, or one stream operator's run, may hold in all. `inf` is allowed (the user,
  2026-11-21). Bars already carries 1 GiB.
- `g` = `max_state_bytes`: what one group may hold in all its instances and consumers together (X3-2, P3-9's first
  option). 256 KiB (PLAN 537).
- The figures in the code already agree: 1 GiB = 4,096 × 256 KiB, and the 64 MiB ceiling is `T / 16`
  (`checks.out`). So the rule is `g = T_default / 4096` and ceiling `= T_default / 16`: the default total holds four
  thousand groups each at its cap, which is the panel the reviews call ordinary (M8-6, P1b-11).
- Every other default figure goes: `half_space_trees`' 2 MiB (`hst.rs:50`), `random_cut_forest`'s 9 MiB (`rcf.rs:43`),
  the warm-ups' 256 MiB a group that "no setting raises" (`kmeans.rs:682`, `bocpd.rs:373`, `stream/state_cap.rs:19-57`;
  new since 2.0.0), the fixed 256 KiB no key moves (`spec_ext.rs:16`, `health_ks.rs:308` at load), and
  `gmm`/`ewm_moments`/bars with no ceiling (X3-3). The 2.0.0 budgets (`window_budget` 256 MiB an instance a group,
  `bin_budget` 256 MiB, `refit_budget` 320 MiB a spec, the fixed Gram-block and `rcov` 256 MiB) stay as they are until
  the next major (rule 4) and are counted in `T` meanwhile.

**Rule 3: a default is derived from the cap, never the cap from a default.**

- An S-class state with no cap written is held to `max(g, fixed_bytes(the kind's default settings at this spec's width))`.
  A spec that changes no shape setting always builds; one that raises a shape setting past `g` names its bytes. This is
  what `half_space_trees` (82 KB under a 2 MiB default, M20-18) and `random_cut_forest` (M20-19) need, with no figure
  of their own.
- Where a count bounds a D-class summary (`max_run`, `max_atoms`, `max_clusters`, `distinct_cap`, a sketch's buckets),
  the count's default is `floor((g − fixed) / entry bytes)`, said at the call, and the structure degrades at it. Then
  the default settings cannot meet the default cap (X3-5, X3-10).
- The default configuration of every kind, on its ordinary input, runs under the default cap. A registry test holds it
  over `ModelKind::KINDS` (X3-11).

**Rule 4: 2.1.0 is a minor release.** `budgets.toml`'s sign-offs name it, and the CHANGELOG's own rule is that a
breaking change takes a major. A default that refuses a call 2.0.0 ran is one. So on a surface 2.0.0 had (the windowed
`ewm_*` operators, `embargo`'s held rows, `with_windows`' and `refresh_time`'s groups, the bank's total, the 2.0.0
kinds' count-ceilinged settings), a new cap is built now, **notices at its default and refuses only where the caller
set it**; the refusing default arrives with the next major, as the root aliases leave then. On a surface new in 2.1.0
(every kind since 485, bars, `merge`, the cross and profile operators) the default refuses from the start.

**Rule 5: a cap is a setting of the run, not of the fit** (P5-1, adopted). It follows that every load checks the
restored state against the caller's cap, in the cap's words (X3-6), and that one accountant exists: two trait hooks,
`fixed_bytes(cfg)` and `held_bytes(&self)`, in memory bytes (X3-8), which the group's check, the bank's total and the
docs' table all read (CC4's resolver is the spec half of this).

**What it settles.**

| open item | by the policy | residue for the user |
|---|---|---|
| P1a-4 (windowed `ewm_*` queues, `ewm_moments` operator, rows held for output) | D-class windows: the cap is built, `g`. The `ewm_*` operators are 2.0.0's, so rule 4: a notice at `g`, refusal only at a written cap, until the next major. None of the three options P1a-4 lists needs choosing | none |
| P4a-8 (held rows under `embargo`, formula targets; the merge's tie) | held rows are a D-class window: byte cap a group, admitted on the pre-pass as `label_clock`'s is; 2.0.0 surface, so rule 4. The merge's tie is one stamp's rows across the stream, G-class: the total | none |
| P1b-11 (cross operators' 256 KiB) | an open stamp is one row a group: G-class. 256 KiB is a per-group figure applied to a state that is one per call; its cap is the total (4.3 million rows a stamp at 30 columns under 1 GiB, against 1,057 today) | none |
| M20-18, M20-19's cap | rule 3: no figure of their own | M20-19 only: the forest itself (X3-14) |
| M2-9, M19-7.2, P4a's pointer (warm-ups at 256 MiB) | a warm-up over a span is a D-class buffer a batch pass reads: `g`, raised by `max_state_bytes`; `kmeans` takes the key | none |
| M16-1, X3-5 | rule 3's second line | none |
| P5-4, P2-9, P4b-7, P6-10 | rule 1's G row, rule 2's `T`, one account | `T`'s value (X3-13) |

## Findings

### X3-1 PRINCIPLE (high): eleven default figures, four units of account, and no total

`clock_span.rs:33,37` (256 KiB, 64 MiB); `hst.rs:50` (2 MiB); `rcf.rs:43` (9 MiB); `window.rs:127` (256 MiB an
instance a group, `inf` taken, `spec.rs:4738-4751`); `cluster/kmeans.rs:682`, `bocpd.rs:373`, `hmm.rs:712-718` (256 MiB
a warm-up); `margbins.rs:1801`, `ewridge.rs:330`, `rcov.rs:400` (256 MiB, three meanings); `rheon-polars/src/spec.rs:130`
(320 MiB a spec's groups); `spec_ext.rs:16` (256 KiB, no key); `bars.rs:1268` and `stream.py:1042-1043` (256 KiB a
group, 1 GiB in all). No `max_total` or `state_bytes` hook exists in `bank.rs`, `runner.rs`, `rheon-py`, `rheon-bank`
or `OnlineModel` (`model.rs:1045-1110` has `take_state_warning` and `state_over_cap` only).

What is wrong. A reader cannot compute what a bank holds. The same word, `max_state_bytes`, is "a group's" in every
docstring and is checked per consumer per instance (X3-2); a 2.0.0 window may hold 1,024 times what a 2.1.0 window
may, and four times the new ceiling; a warm-up over a span may hold 256 MiB a group where the fit it seeds may hold
256 KiB; and the one total that exists is bars'.

Failure. `rp.spec.ewridge(..., window_size="1d")` over 4,000 symbols: each ring may reach 256 MiB before anything is
said (1 TiB in all), while `rp.spec.realized(..., window_size="1d")` beside it stops the bank at 3,640 rows a symbol.

First principles and fix: the policy above. The work is CC4 (one resolver), P5-4 (the total), and the two trait hooks
of rule 5; the defaults follow from rules 2 to 4 with no further decision but X3-13.

### X3-2 PRINCIPLE (high): the cap is held per instance and per consumer, so a group holds a multiple of it

`rheon-polars/src/stream.rs:1182-1227` (`state_over_cap`: the first model instance over its own cap, then one ring,
then one calibration slot); `robust.rs:3062-3080`, `sgd.rs:2896-2900` (each instance admits against the whole cap);
`stream/build.rs:124`, `stream.rs:1883-1886` (the window budget set on every instance); `spec.rs:3243-3275` (a
`half_life` list is refused only when empty); `spec/models.rs:2956-2959` against `checks.rs:349-352` (feature KS:
checked for one instance, held by each). `kalman`'s smoother is the one consumer that sums its instances
(`spec/smooth.rs:97-123`).

What is wrong. P3-9 counted six consumers of one key. There is a second axis: a spec with `D` half-lives builds `D`
instances, and each holds the whole cap. Nothing bounds `D`.

Failure. `rp.spec.huber(..., half_life=[...8 values], huber_refit_span="1d", max_state_bytes=64 << 20)` with
`emit_conformal_p`, clocked calibration and `feature_ks_*`: the refit buffers may hold 8 × 64 MiB, the rings 64 MiB,
the calibration 64 MiB, the KS rings 8 × what the call checked, in one group the docstring says holds 64 MiB.
`rp.spec.ewridge(half_life=[...8], window_size=...)`: 8 × 256 MiB a group.

First principles. A bound is a number a reader can multiply by the count of groups. Fix: CC4's resolver returns the
group's cap, the S parts of every instance and consumer are summed at the call and refused together naming each, and
the D parts admit against what is left, through one per-group counter (the stream already owns every part).

### X3-3 PRINCIPLE (medium): thirteen settings size the state against a count ceiling, or against nothing

Each is S-class and known at the call; none is held to bytes. Sizes are for one group and one instance
(`checks.out`).

| setting | where | held to | at its ceiling |
|---|---|---|---|
| `hmm(n_components)` | `hmm.rs:753-777` (`check_k` only) | `MAX_K` 1,024 | 24 MiB of `K²` matrices and about 11 MiB of moments at 50 features, 136 times the default cap |
| `ew_cov(lags)`, `marginal(lags)` | `ewlagcov.rs:60,111-121` | `MAX_LAG` 2²⁰ on the deepest; the list's length unbounded | ring 824 MiB at 100 features; `lags=range(1, 2**20+1)` allocates 78 GiB at build (`c: vec![0.0; l*k*k]`) |
| `rcov(noise_stride, iv_stride, jitter, preavg_rows)` | `rcov.rs:215-229,604-618` | `MAX_RING` 2²⁰ each; only `gamma` has a byte check | 4.7 GiB at build at 100 features for the two strides |
| `micro(max_clusters)` | `cluster/micro.rs:188-193,608-622` | at least 1; no ceiling; load does not hold `mc.len()` to it (*survey*, `micro.rs:905-930`) | grows 16 KB an outlier row at 1,000 features |
| `marginal(bin_refit_rows)` | `spec/limits.rs:39-62` names only the Huber and quantile keys | `u32` | `HeldDevs` reserves 275 GB at `2**32 − 1` under `refit_budget=inf` (`margbins.rs:900-906`), the failure `MAX_REFIT_ROWS` was added for |
| `ljung_box_lags` | `spec/diagnostics_ext.rs:61-84`; `specification.rs:377-384` | `MAX_LAG` | under a horizon each read builds a `lags²` matrix: 74.5 GiB at 100,000 |
| `horizon_rows` | `spec/diagnostics.rs:266-273` (`nw_lags`: "twice it whatever it costs") | `MAX_LAG / 2` | sizes the calibration's, coverage's, breaks' and specification's lag vectors: 1 GiB a slot at ten features |
| `robust_se_lags` | `spec/diagnostics.rs:574-578` | bytes only if a key is written (P3-11, M10) | 1 GiB a slot at ten features |
| `arch_lm_lags` | `spec/diagnostics_ext.rs:90`; `spec_ext.rs:111-114` | above 0; bytes by plain `usize` | (*survey*) a wrap or a capacity panic past 2³¹ |
| `corrchange(window_rows, monitor_rows)` | `corrchange.rs:882,995` | nothing, and `max_state_bytes` is refused (M15-12 has `window_rows`) | `monitor_rows=10**9`: `(24 + 8d)` GB |
| `ewridge(ridge × feature_sets)` with `keep_factor`, `lasso(lasso_path)` | `ewridge.rs:346-348,3846-3893`, `lasso.rs:378` (*survey*) | list lengths unbounded | `2·G·combos·k²·8`, `t·path·k·8` |
| `resid_autocorr_lag` | `stats.rs:832-837` | `MAX_LAG` | 8 MiB a slot |
| `gmm(n_components)`, `gmm`/`ewm_moments`/bars `max_state_bytes` | `cluster/gmm.rs:144,211-217`; `ewm_moments.rs:623-628`; `bars.rs:588` | 65,536; no ceiling on the cap (M19-7 has `gmm`'s, P4b-15 bars') | `ewm_moments(max_state_bytes=2**40)` is taken |

First principles. A count ceiling was each review's answer to one panic (`CD10`, `CE4`, `CF2`, `CF4`); the class is
"a setting sizes an allocation", and its answer is one function. Fix: every such setting enters the kind's
`fixed_bytes`, checked at the call against the group's cap. Those that 2.0.0 had take rule 4 (a notice past `g`, the
count ceilings kept, refusal at the next major); `hmm`, `corrchange`, `arch_lm_lags`, `gmm`, `ewm_moments`' ceiling
and `micro`'s load check are new or harmless and are held now.

### X3-4 BUG (medium): the byte check wraps in ten more places, and a row window is then never checked again

`Cargo.toml:104-117` sets no `overflow-checks` for release. Plain `*` and `+` on `u64`/`usize`:
`expectile.rs:306-313` (`fixed_bytes`), `realized.rs:462-475` and `realized/series.rs:97-99`,
`power_variation.rs:515-520`, `garch.rs:694-709` (`series_bytes`, the rows and FIGARCH's `8 M`), `dcc.rs:218-236`,
`ewm_moments.rs:555-592`, `isotonic.rs:160-165`, `holt/ets.rs:84-106`, `stl_ring.rs:98-100`. M21-5 found `tdigest`
and `ddsketch` and asked for this grep; `class_metrics` inherits `tdigest`'s (`tdigest.rs:153-156`).

Failure (`checks.out`). `isotonic(window_rows=2**58)`: `64 · 2⁵⁸` is 0, the spec builds, and `held_bytes` returns 0
under `window_rows` (`isotonic.rs:402-405`), so the ring grows a row at a time with no check, as a model with no
window. The same for `realized(window_rows=2**61)` (72 a row), `power_variation(window_rows=2**60)`,
`dcc(warm_rows=2**61)` at two series, `garch(warm_rows=2**60)`, and `expectile(window_rows=737869762948382065)`
(25 n wraps to 9). `holt(seasonal_periods=2**62)` with a season and the heuristic start: `5 m` wraps in `usize`, the
held bytes and `16 m` wrap to 0, the check passes at 145 bytes, and the build asks for a vector of 2⁶² and panics, a
`PanicException` where the spec promised a `ValueError`.

Fix. One helper in `clock_span.rs` (`Bytes`, saturating, or `u128`) that every `fixed_bytes` is written in; clippy's
`arithmetic_side_effects` on those functions; a registry test that gives every integer setting 2²⁰, 2⁴⁰, 2⁶⁰ and
`2⁶⁴ − 1` and holds that the spec is refused or its bytes are under the cap (X3-11).

### X3-5 BUG (medium): `bocpd`'s default `max_run` never fits the default cap, and `full` at 127 features cannot hold two runs

`bocpd/extras.rs:99-102` (the call checks the cap's range alone), `:170-187`; `bocpd.rs:2556-2564`;
`stream/model_cfgs.rs:1043-1044`; `bocpd/hazard.rs:55-75`. Extends M16-1, which showed the one-feature default.

What is wrong. The cap admits `floor(262,144 / run_bytes)` runs: 5,461 at one feature under `"diag"`, 520 at 20, 108
at 100; under `"full"` 266 at 10, 73 at 20, 19 at 40, 3 at 100 and **1 from 127** (`checks.out`). `max_run`'s default
is 10,000 at every width (480 KB at one feature, 5 MB at 20). So the setting that is documented as the bound never is,
and nothing at the call says how many runs the spec may hold. A recursion always holds at least two runs after its
first row, so `bocpd(covariance_type="full")` on 127 features is refused by the bank on its first learned row. M16-1's
replica saw up to 507 live runs on quiet two-feature streams; the cap admits fewer than that from 21 features under
`"diag"` and from 7 under `"full"`, and no test runs a quiet stream at those widths. Also uncounted: the negative
binomial hazard's table, 16 bytes a run length up to `max_run` (160 KB at the default beside a 256 KiB cap;
`max_run=10**9` on a quiet stream reaches 16 GB).

Fix. M16-1's, by rule 3: the cap is a count `N = floor(cap / run_bytes(1))`, refused at the call under 2 with the
bytes two runs need; `max_run` defaults to `N`; past `N` the runs of least mass go; the hazard table is counted or
bounded by `N`.

### X3-6 PRINCIPLE (medium): twelve kinds load a data-sized state without holding it to the cap

P5-1 (adopted) makes the cap a setting at load and says "check each restored state against the caller's cap". Today:

| kind | part not held at load | where |
|---|---|---|
| `realized`, `power_variation` | a clock window's rows | `realized.rs:720-747` (read), `power_variation.rs:745-773` |
| `dcc` | the stage's buffer, any length | `dcc.rs:462-475` (read) |
| `ddsketch` | buckets and the clock ring | `ddsketch_model.rs:548-580,710-724` |
| `ewm_moments` | the clock ring and the clocked lag buffers | `ewm_moments.rs:1203-1226` |
| `corrchange` | the ring and the monitoring rows, every form | `corrchange.rs:3036-3081` |
| `isotonic` | distinct points and the clock ring | `isotonic.rs:707-770` |
| `sarima` | the start's buffer | `sarima.rs:1052-1100` |
| `gmm` | the start's buffer | `cluster/gmm.rs:1219-1270` |
| `hmm`, `kmeans` | the count-form warm buffer | `hmm.rs:2641-2647`, `kmeans.rs:1785-1801` |
| conformal p-value ring on a clock | the entries (M18-13) | `conformal_variants.rs:623-635` |
| drift detectors | the file's own `window_size`/`max_width` are trusted | `drift/detector.rs:97-108`, `stream.rs:2004-2009` |
| `audit`, `random_cut_forest` | the digest's centroids (M17-4); the trees' node counts | `audit.rs:1015-1022`, `rcf.rs:560-665` |

(Rows other than the two marked *read* are from the survey.) Held today: `hawkes`, `expectile`, `glm`, `garch`,
`huber`/`quantile`/`sgd` spans, `krls`, `dependence`, `bocpd`, the Hoeffding trees, the calibration clock, `audit`'s
sliding sketch. `health_ks` is held to a constant instead of the spec's (M18-2).

What is wrong. Under a cap that a load may change, a state over the caller's cap must be refused at the load with the
cap's own message, and one under a larger cap must load. Today the first loads and stops the bank on its next row,
and a damaged file may carry any length. Fix: `held_bytes()` (rule 5) compared at every `restore`; one registry test:
for each kind with a D part, a state saved near its cap loads under a larger cap, and is refused under a smaller one
in the words of the run-time refusal, not as "damaged".

### X3-7 PRINCIPLE (medium): at the cap, like structures do unlike things, and `ddsketch` refuses where its paper collapses

| structure | at its cap today |
|---|---|
| Hoeffding trees | stop splitting, deactivate the least promising leaves (`may_grow`, `enforce_cap`) |
| `krls` atoms, `micro` clusters, `audit`'s table, ADWIN, `tdigest` | stop admitting, evict the lightest, decrement all, drop the oldest bucket, merge |
| `bocpd` runs | the run is refused and the bank is broken (M16-1) |
| `ddsketch` buckets | the same (`ddsketch_model.rs:623-640`; `state_cap.rs:150-154`: "Raise alpha") |
| `isotonic` distinct `x` | the same ("Round the feature to fewer values in the query") |
| `gmm`'s buffer | withheld for good with no refusal (M19-3) |
| `audit`'s sliding sketch entries | the run is refused |

First principles. A summary's size is its accuracy, so at its cap it gives up accuracy by a stated rule; refusing the
run is for a window, whose rows are the answer. DDSketch's own bounded form (Masson, Rim and Lee 2019, section 2.3;
Datadog's collapsing stores) merges the lowest, or highest, buckets past a count, and every quantile outside the
collapsed range keeps its relative error. Fix: `ddsketch` takes the count from `g` (rule 3), collapses at it, and
withholds (with a reason) any level that falls in the collapsed range; `bocpd` as X3-5. `isotonic`'s distinct values
and the sliding sketch have no such rule of their own, so they keep the refusal, made resumable by P5-1.

### X3-8 PRINCIPLE (medium, 537): a data-sized sketch no review named, and counts that are not the bytes held

1. `resid_quantiles` (and `ew_cov`'s `mahal_quantiles`) build an `EwQuantile` with no band
   (`stream.rs:1712-1717`, `stats.rs:184-232`; the MAD's is held to 8 octaves, `robust.rs:279`). Its buckets follow
   the range of the residuals' logarithms, up to the float range: 130,944 buckets, 1 MiB a sketch (about twice that
   with the vector's spare room), one per output slot per instance per group, counted by no cap and unchecked at load
   (*survey* for the index range, `stats.rs:353-366,414-416`). A target with a few residuals at `1e-300` and at
   `1e300` is enough. In 2.0.0 already. Fix: a band (the MAD's rule), or the cap.
2. The count is not the memory. A conformal p-value entry is counted 24 bytes and holds a `Stamp`
   (`conformal_variants.rs:64` against `:546-550`: 8 + 32 + 8), so a ring holds twice its cap; M17-4 found the same
   in `audit`, M21-12 in `ddsketch`, M7 in `bandit` (`beta`), M20-18 in `half_space_trees`. `kalman`'s smoother and
   `sarima` count the file's 9 bytes a number; `tdigest` counts capacity; `ddsketch` counts serialized length.
3. Scratch as large as the data-sized part, in every group, outside every count: `dependence` (M14-10), `dcc`'s
   `start()` (M4-5), `gmm`'s `resp`/`logp` (`n × K`, 8 GiB a try at 65,536 components with a full default buffer;
   M19-7), `corrchange`'s `Work` (8 MiB at `n_perm = 2²⁰`, and a copy of the ring), `expectile`'s `Fit` (a copy of the
   window each row, *survey*), `micro`'s link matrix (128 MiB a checkpoint), `specification`'s `lags²` (X3-3).

First principles: one unit, memory held, capacity included; a scratch that grows with a D part is counted with it or
held once per worker (M14-10's fix). Fix: the entry constants set from `size_of` and pinned by a test (M17-4's fix,
everywhere), and `held_bytes()` as the single reader.

### X3-9 PRINCIPLE (medium): under `embargo` the held rows have no bound and the existing one is refused

`spec/label_clock.rs:80-90` ("max_held_rows applies only under label_clock"); `stream/label_delay.rs:499-517`,
`:772-830`; `stream.rs:607-632`. Sharpens P4a-8 and P3's pointer.

`label_clock` has the right mechanism: `max_held_rows`, checked on the chunk's pre-pass so a refusal leaves the bank
as it was, with `drop_oldest` as the other action. It is off by default, counts rows, and cannot be written beside
`embargo` or a formula target, which hold the same `PendingRow`s. A held row is about `8k + 16m + 150` bytes and
`24 + 8·slots` more an instance for the prediction it was scored with: at 20 features, `embargo="5d"` on one-second
ticks holds 145 MiB a group, in memory and in every state file (`checks.out`).

Fix. One byte cap on a group's held rows and their records, admitted on the same pre-pass, for all three sources;
`max_held_rows` stays as its row form and is accepted under `embargo`. Default by rule 4 (a 2.0.0 surface): a notice
at `g`.

### X3-10 PRINCIPLE (low): a kind's default settings must run under the default cap, and eight do not

Rule 3's third line, gathered: `bocpd` (X3-5, M16-1); `audit` with a windowed sketch at the documented precision
(refused at the call from 7 columns, M17-13); `garch` at persistence 0.998 and above (M3-3); `gmm` from about 20
features (M19-3); `glm`/`expectile` past 1,280 groups (M8-6); the cross operators on a 3,000-symbol panel with ten
formulas (P1b-11); `random_cut_forest` (its own 9 MiB, M20-19); `dependence`, whose scratch is 2.7 times its cap
(M14-10). Each is its part's to fix; the contract that would have caught them is one test (X3-11).

### X3-11 TEST: PLAN 537 asks for "a test per model [that] drives the size past the cap"; there is no sweep

`crates/rheon-core/tests/model_contract.rs` holds `n_eff` for every kind and nothing about size. Add, over
`ModelKind::KINDS` and the operators: (a) `fixed_bytes(cfg)` against the bytes of a fresh state, within a stated
slack; (b) every integer setting at 2²⁰, 2⁴⁰, 2⁶⁰, `2⁶⁴ − 1`: refused, or built under the cap (X3-3, X3-4); (c) for
each D part, the notice at half and the action at the cap, on both sides of each; (d) the load under a smaller and a
larger cap (X3-6); (e) the default spec at 1, 5 and 20 features on a long quiet stream (X3-10); (f) a spec with a
grid of half-lives holds the group's cap, not a multiple (X3-2).

### X3-12 DOC: no page gives a bank's memory as a function of features, groups and window

CLAUDE.md asks each change for "bytes as a function of k, groups and window"; the docstrings give a default figure
and, for a few kinds, a formula. The table below is that page's content: one reference table in `docs/MODELS.md`
("What a group holds"), each row linked from its builder's `max_state_bytes` entry, with the rows a default cap
admits (3,640 a target for `realized`, 2,520 for a windowed `ewm_mean`, 10,900 a pair for `dependence`). The
refusals should say which class they are (M12-11's wrong words come from one default arm, `state_cap.rs:234`).

### X3-13 USER: the total's default, the one number no principle sets

`g` and the ceiling follow from `T` (rule 2); `T` itself is what a process may spend on state, which is the machine's
owner's to say. Proposal: 1 GiB, bars' figure, `inf` allowed. What it admits: 4,096 groups each at its cap; about
1,000 groups of a default `random_cut_forest` at four features; a cross-section of 4.3 million rows at 30 columns. A
fraction of the machine's memory was considered and not proposed: the same bank would then refuse on the Windows
deployment and run on the development Mac. With it goes one question the principle answers but the user decided
otherwise in words: rule 4 says the **bank's** total warns in 2.1.0 and refuses from the next major, where
"Bank wide cap with an option for inf" (2026-11-21) reads as a refusing default now.

### X3-14 USER (M20-19, narrowed): `random_cut_forest`'s default forest

Rule 3 removes the 9 MiB figure: the default forest is admitted because it is the default, and its bytes
(`nt·[ts(28 + 16d) + 12(ts + 1)] + ts(8d + 8) + ...`, 578 KB at one feature, 1.08 MB at four) are stated. What
remains is the forest: 40 trees of 256 points is already under the reference implementations' 100 × 256, a smaller
one is noisier by `sqrt(trees)`, and CLAUDE.md asks that a state this far above the other kinds' be raised with the
user. No principle picks the count of trees.

## The table: every part of the state the data or an unbounded setting sizes

`k` features, `m` targets, `W` rows in a window, `d` = `k` plus the intercept. "inst" = per model instance (one a
half-life); "grp" = per group. Class as in rule 1. A blank in "load" means the restore holds the part to its setting.
Ids are the part reviews'; *X3-n* is this review's.

### Model kinds

| kind | part | class | cap: name, default, ceiling | call | as it runs | load | at the cap | bytes | open |
|---|---|---|---|---|---|---|---|---|---|
| `ewridge`, `lasso`, `ew_cov`, `ew_class`, `marginal`, `ar`, `spectral`, `vector_ar` | the window's snapshot ring | D | `window_budget`, refuse past 256 MiB, inst·grp, `inf` taken | above 0 only | the chunk's pre-pass refuses it whole; or thins | re-applied; refused at the next chunk | refuse (bank left as it was) or thin | a snapshot a learned row: `ew_cov` `8(3 + k + k²)`, diagonal `8(3 + 2k)` | X3-1, X3-2 |
| `ewridge` | a held Gram block | S | fixed 256 MiB | yes, saturating | | block length from the file not compared (*survey*) | refuse spec | `B·d·G·8`; the rows' targets and weights not counted (*survey*) | |
| `ewridge`, `lasso` | systems a ridge × feature set; the path | S | none | | | | | `2·G·combos·k²·8`; `m·path·k·8` | X3-3 |
| `rls`, `pa`, `ftrl`, `sgd` (fit), `deco`, `seqtest`, `dist_fit` | none | | | | | | | `O(m·k)` or `O(k²)` | |
| `huber`, `quantile`, `sgd` (Huber) | refit buffer, `*_refit_rows` | S | `MAX_REFIT_ROWS` 2²⁰ (spec layer); `refit_budget` 320 MiB a spec's groups, `inf` taken | yes | reserved whole at a target's first learned row | the ceiling is not re-read | past the budget a group's refit is given up, with a notice | `8n(k + 4 + 6·mad + 16)` a target | M19-8 |
| the same | refit buffer, `*_refit_span` | D | `max_state_bytes`, 256 KiB, 64 MiB, **inst** | yes | `HeldCap` | yes | refuse run | rows as above | X3-2 |
| any regression | `resid_quantiles`, `mahal_quantiles` sketch | D | none | | | | | to 130,944 buckets, 1 MiB a slot·inst | X3-8 |
| any regression | `resid_autocorr_lag` | S | `MAX_LAG` | count | | | | `8(lag + 1)` a slot | X3-3 |
| `ew_cov`, `marginal` | lag ring and lagged sums | S | `MAX_LAG` 2²⁰ on the deepest lag | count | | ring at most the lag | refuse spec | `max·(8k + 24) + L·k²·8` | X3-3 |
| `ew_class` | a class's moments | S | the spec's class list | | | | | `C·8(k² + k + 3)` | |
| `marginal` | bins, the bins' warm-up hold | S | `bin_budget` 256 MiB, inst·grp, `inf` taken | yes, saturating | | (*survey*: hold not determined) | refuse spec | cells `m·bins·8`; hold `rows·(8k + 16m)` | M7-5 |
| `marginal` | the bins' refit hold | S | `refit_budget`; no row ceiling | | reserved whole | re-reserved | give up | `n·(48m + 16)` | X3-3 |
| `kalman` | smoother ring | S | `max_state_bytes`, summed over inst | yes (spec layer) | | shape against the saved lag (P5's pointer) | refuse spec | `rings·lag·(9·numbers + ...)`, file bytes | X3-8 |
| `kmeans` | warm buffer, `warm_rows` | S | fixed 256 MiB | yes | grows to 1,000 rows past the checked size while seeds repeat (`kmeans.rs:1266-1281`) | not held | refuse spec | `rows·(8k + 32)` | X3-6 |
| `kmeans` | warm buffer, `warm_span` | D | fixed 256 MiB, no key | | `HeldCap` | not held | refuse run | the same | M19-7 |
| `micro` | summaries | D by a count | `max_clusters` 200, no ceiling | at least 1 | evicts the lightest | not held | evict | `max_clusters·(16k + 100)`; link matrix to 128 MiB | X3-3 |
| `rcov` | lagged products; rings, strides, jitter | S | 256 MiB for the products; 2²⁰ returns for the rest | yes; count | | yes | refuse spec | `(ring + 1)k²·8`; `ring·(8k + 24)`; `6·stride·k·8` | X3-3 |
| `holt` | held start rows, seasonal values | S | `max_state_bytes` | yes, wraps | | yes | refuse spec | `64 + m(81 + 16·periods + 36·start_rows)` | X3-4, M13-16 |
| `hmm` | transition and state moments | S | `MAX_K` 1,024 | count | | | | `24K² + 8K(k(k+1)/2 + 2k)` | X3-3 |
| `hmm` | warm buffer, `warm_rows` | S | none | | | not held | | `rows·(8k + 32)` | M2-5 |
| `hmm` | warm buffer, `warm_span` | D | `max_state_bytes`, else 256 MiB | | `HeldCap` | yes | refuse run | the same | M2-9 |
| `hmm` | smoother ring | S | `max_state_bytes` | yes | | yes | refuse spec | `8K(lag + 2) + 16·lag` | P3-5 |
| `bocpd` | live runs | D by a count | `max_run` 10,000, no ceiling; `max_state_bytes` | range only | before the step | yes | refuse run | a run `8(3 + 3k)`, full `8(3 + 2k + k²)` | M16-1, X3-5 |
| `bocpd` | hazard table | D | none | | | rebuilt | | 16 a run length | X3-5 |
| `bocpd` | warm buffer, rows / span | S / D | 256 MiB / `max_state_bytes` else 256 MiB | yes / no | / `HeldCap` | yes | refuse | `rows·8(k + 4)` | M2-9 |
| `corrchange` | ring, monitoring rows, `*_rows` | S | none; the key is refused | | | not held | | `8·width·rows` (twice under `window`) | M15-12, X3-3 |
| `corrchange` | the same, on the clock | D | `max_state_bytes` | | `HeldCap` | not held | refuse run | the same and a stamp | X3-6 |
| `corrchange` | permutation work | scratch | `MAX_PERM` 2²⁰ | count | | | | `8·n_perm` and a copy of the ring | X3-8 |
| `audit` | distinct table | D by a count | `distinct_cap` 256, at most 65,536 | bytes only if the sketch or the key is on | decrement all | yes | bounded error | `16·cap` a column, counted | M17-5 |
| `audit` | sliding distinct sketch | D | `max_state_bytes` | fixed part | `HeldCap` | yes | refuse run | `8·2^p` + 24 or 40 an entry | M17-4, M17-13 |
| `glm`, `expectile` | refit buffer: rows / span / adaptive | S / D / S | `max_state_bytes`; `refit_budget` over groups | yes / no / yes | / `HeldCap` / commits at the cap | yes | refuse / commit | `8·m·rows·(k + 2)` | M8-6 |
| `expectile` | window, rows / clock | S / D | `max_state_bytes` | yes, wraps / fixed part | none / `HeldCap` | yes | refuse | a row `8(k + m + 1) + m` (+32) | X3-4 |
| `hawkes` | window, events / clock | S / D | `max_state_bytes` | yes, saturating | / `HeldCap` | yes | refuse | an event `8(2 + D + k)` (+32) | P5-1 |
| `garch` | the start's buffer; FIGARCH's ring | D to a bound; S | `max_state_bytes` | yes, wraps | grows to the bound, then a ring; span: `HeldCap` | yes | ring / refuse run | `(16 + 8q)·rows`; `8M` | X3-4, M3-3, M3-11 |
| `dcc` | stage matrices; buffer; margins | S; D; as `garch` | `max_state_bytes` | yes, wraps | span: `HeldCap` | buffer not held | ring / refuse run | `8((2 + s)p² + ...)`; a row `8(p + 2)` | X3-4, X3-6, M4-5 |
| `realized`, `power_variation` | window, rows / clock | S / D | `max_state_bytes` | yes, wraps | none / `HeldCap` | clock form not held | refuse | a row `16 + 56m` (+32); undercounts (*survey*) | X3-4, X3-6 |
| `realized`, `power_variation` | jump-test ring; kernel rings | S | `max_state_bytes`; reach 2²⁰ | yes | | yes | refuse spec | `16(K − 2)`; `8·Σ reach` | |
| `pca` | components | S | 256 KiB | yes | | yes | refuse spec | `8(2 + 3k + qk + q)` | |
| `tdigest` | centroids, buffer | S by compression | `max_state_bytes` | yes, wraps | merges | yes | merge | `16(⌊δ⌋ + 1 + 8δ)` a target | M21-5, M21-12 |
| `ddsketch` | buckets | D | `max_state_bytes` | fixed part | `HeldCap` | not held | refuse run | 12 or 16 a bucket; representatives not counted | X3-7, M21-12 |
| `ddsketch` | ring, rows / clock | S / D | the same | yes, wraps | / counted | clock not held | refuse | `8 + 4m` a row (+32) | M21-5 |
| `ewm_moments` | sums, row lags, row window | S | 256 KiB, no ceiling | yes, after the layout is built | | yes | refuse spec | `8(W(2 + legs) + ...)` | M11-10, X3-3 |
| `ewm_moments` | clock ring, clocked lag buffers | D | the same | | `HeldCap` | not held | refuse run | `8(4 + legs)`, 24 a row counted | X3-6 |
| `ar`, `spectral`, `vector_ar` | rings and sums | S | `max_state_bytes` | yes | | yes | refuse spec | `ar` `8·lag + 8(4K² + 17K + 64)`; `spectral` `8(4F + 3)`, `F ≤ 4,096`; `vector_ar` about `32(k·p)²` | |
| `isotonic` | distinct `x` | D | `max_state_bytes` | fixed part | `HeldCap` | not held | refuse run | 40 a point | X3-6, X3-7 |
| `isotonic` | window, rows / clock | S / D | the same | yes, wraps | none / `HeldCap` | rows yes, clock no | refuse | `16 + 48m` a row | X3-4 |
| `krls` | atoms; window | D by a count; S / D | `max_atoms` 100; `max_state_bytes` | yes, saturating | stops admitting; `HeldCap` | yes | stop / refuse | `8(a(a + 1) + a·k + ...)` and a header from `size_of` | M19-7 |
| `dependence` | ring, tables, bin warm-up | S / D | `max_state_bytes` | yes | `HeldCap` | yes | refuse | a row `8(k + m + 1)` (+32); scratch 64 a row uncounted | M14-10, M14-2 |
| Hoeffding trees | leaves, branches, observers | D | `max_state_bytes` (a tree a target shares it) | one leaf fits | `may_grow`, `enforce_cap` | yes | stop splitting, deactivate | `40 + 20B + 35L + ...` | M20-1 |
| `bandit` | arms | S | 256 KiB | yes | | yes | refuse spec | `K·8(k(k + 1)/2 + k)`; `beta` not counted | M7 |
| `half_space_trees` | mass arrays | S | **2 MiB** | yes | | yes | refuse spec | `16·trees·(2^(h+1) − 1)`; split arrays not counted | M20-18 |
| `random_cut_forest` | trees, ring, shingle | S | **9 MiB** | yes | | node counts not held | refuse spec | 578 KB at one feature, 5.7 MB at 32 | M20-19, X3-14 |
| `sarima` | orders' rings; the start's buffer | S; D | `max_state_bytes` | yes, saturating | `HeldCap` a slot | buffer not held | refuse run | a slot `9(2 + k)`, file bytes | M12-3, M12-11 |
| `gmm` | start buffer; components | D; S | `max_state_bytes` 256 KiB, no ceiling; 65,536 components | not 0 | stops buffering | not held | withheld for good | a row `8(k + 1)`; `K·k²` unchecked | M19-3, M19-7 |

### Diagnostics on a spec (a slot is an instance × target × ridge or feature set)

| part | class | cap | call | as it runs | load | bytes | open |
|---|---|---|---|---|---|---|---|
| conformal p-value ring, rows (1,000) / clock | S / D | the spec's `max_state_bytes` ÷ rings | yes | / `HeldCap` | rows yes; clock entries not | `64 + 24n` counted, 48 an entry held | M18-13, X3-8 |
| calibration on a clocked `embargo` | D | the cap ÷ slots | fixed part | `HeldCap` | yes | `160 + 48n`, `128 + 40n` | P3-4 |
| calibration, coverage, breaks, specification on row lags | S | none; lags `2·horizon`, at most 64 from `embargo`, 2²⁰ from `horizon_rows` | count | | yes | `8(8 + 6L)`, `48L`, a sandwich of `k` | X3-3 |
| robust standard errors | S | 256 KiB only if a key is written | conditional | | yes | `8(2d² + L(d² + d))` and the meats | P3-11, M10 |
| ARCH LM, White | S | fixed 256 KiB, no key | yes, across slots | | | `8(d(d + 1)/2 + d + 2 + lags)` | P3-9, X3-3 |
| feature KS rings | S | the spec's cap at the call, a constant at load | for one instance | | constant | `8kW` an instance | M18-2, X3-2 |
| ADWIN, KSWIN | S | `drift_options.max_state_bytes` 256 KiB | yes, × slots | ADWIN drops the oldest | the file's own sizes trusted | about 2 KB; `8W + 48` | X3-6 |
| the windowed spread's ring | D | `window_budget` | | pre-pass | | | |
| classification metrics (`rp.eval`) | S | 256 KiB a key | at construction, wraps | | none | two digests and the bins | X3-4 |

### The stream and the bank

| part | class | cap | checked | bytes | open |
|---|---|---|---|---|---|
| rows held under `embargo` or a formula target, and the prediction each was scored with | D | none; `max_held_rows` is refused here | never | `8k + 16m + 150` a row and `24 + 8·slots` an instance | P4a-8, X3-9 |
| rows held under `label_clock` | D | `max_held_rows`, off by default | the chunk's pre-pass: refuse whole, or drop the oldest | the same | X3-9 |
| the groups (a stream a key and spec) | G | none; the caller's `drop_groups` | never | the sum of the rows above | P5-4, P2-9 |
| the closed queue, the notices, the PCA signs | G | none; the caller's drain | never | a closed row with its Gram; a sentence | P5-4 |
| formula targets' windows | as `with_windows` | | | | P2-9 |
| recycled streams | fixed | 16 MiB (`bank.rs:824`) | | | |

### Window operators (`with_windows`, formula targets), a kernel a group

| part | class | cap | checked | bytes | open |
|---|---|---|---|---|---|
| `rolling_max`/`min`/`quantile`/`rank` queue | D | `max_state_bytes` 256 KiB, 64 MiB | row clock at build; a clock each row, after the row is taken, no notice | 48 a row and up | P1a-7 |
| windowed `ewm_mean`/`sum`/`rate`/`var`/`std`/`quantile` queue | D | none | never | 104 to 152 a row (2,520 rows in 256 KiB) | P1a-4 |
| `ewm_moments` operator's window | D | `u64::MAX` by design (`windows/moments.rs:42-44`) | never | as the model | P1a-4 |
| rows held for output (look-ahead, ties, a silent group) | D / G | none | never | 8 a value and a `Meta` | P1a-4 |
| profile bins, sketch, harmonic rows | D | 256 KiB, 64 MiB | notice at half, the row refused before it is taken | 80 a row, 56 a bucket | P1b-7 |
| cross-section's open stamp (one per call) | G | 256 KiB, 64 MiB | the same | `8(outputs + 1)` a member | P1b-11 |
| `stl`, `mstl` ring | S | 256 KiB, 64 MiB | at build, wraps | `8W + 24`; five work vectors of `W` | X3-4 |
| run and drift row operators | fixed | | | 48, 88 a group | |
| the group tables | G | none | never | 530 a group measured (P6-10) | P2-9 |

### Stream functions

| function | part | class | cap | open |
|---|---|---|---|---|
| `bars` | a group's open bar; the groups | S; G | `max_state_bytes` 256 KiB at the call and at a group's first row; `max_total_bytes` 1 GiB with a notice at half; `group_close="monotone"` | P4b-15 (skip lists uncounted, a loaded state held to neither, no ceiling) |
| `refresh_time` | a group's grids; the groups | S; G | none of the three | P4b-7, P6-10 (284 B a group at three series, 515 KB at 100 under `pairs`) |
| `merge` | rows at the last clock; a group's carry | G; G | none | P4a-8, P6-10 (81 B a group) |
| `embargo` (the frame doubling) | none | | | |
| `rp.eval` sums a key | the output's own size | | | |
| the GBDT adapter's sample | fixed by `k` rows (2.0.0, unchanged) | | | |
| the command line with `group_close` and no reader | the closed queue, in every state file | G | none | P5-4 |

## Checked and found sound

- `HeldCap` (`clock_span.rs:121-156`): a row that would pass the cap is not taken and no state moves; the notice is
  raised once; 24 modules use it and none words the rule its own way.
- The window ring's budget is the one cap with a pre-pass (`bank.rs:3990-4030`): the chunk is refused whole and the
  bank is as it was. It is the pattern P5-1 asks the clock-decided caps to follow; `label_clock`'s `check_labels` is
  the second instance.
- Bars' three (per-group bytes at the call, a total with a notice at half, a monotone close) are the right design for
  G-class state and are what `refresh_time`, `merge`, `with_windows` and the bank lack.
- The Hoeffding trees, `krls`, `micro`, `audit`'s table, ADWIN and `tdigest` degrade at their caps by their own rules.
- Held to bytes at call, run and load together: `hawkes`, `glm`, `expectile`'s clock window, the `huber`/`quantile`/`sgd`
  spans, `krls`, `dependence` (bar its scratch), the calibration clock, `audit`'s sliding sketch, `garch`.
- No data-sized part: `rls`, `pa`, `ftrl`, `sgd`'s fit, `deco`, `seqtest`, `dist_fit`, `pca`, `ar`, `spectral`,
  `vector_ar`'s sums, `bandit`, the classic conformal trackers, the scores, `influence`, `shrink`, the row operators.
- `MAX_REFIT_ROWS`, `MAX_LAG`, `MAX_RING`, `MAX_K`, `MAX_PERM`, `MAX_FREQUENCIES`, `KALMAN_MAX_HORIZONS`: each stops
  the panic it was added for; X3-3 is about bytes below them.
- 1 GiB = 4,096 × 256 KiB and 64 MiB = 1 GiB / 16 (`checks.out`): the three figures the policy keeps were already one
  family.
- Not checked: whether a bank loaded from a file's own specs runs them through `refuse_values_that_mean_nothing`
  (the survey could not determine it); the survey's *inferred* undercounts for `realized`'s `Entry` and
  `ewm_moments`' rows, which need `size_of` in a build.

## Evidence

`X3-evidence/`: `checks.py`, `checks.out` (every number above), `found1.txt`, `found2.txt` (the part reviews' state
findings in full), `mentions.txt`, `consts.txt` (every cap, budget and ceiling constant in the crates), `extract.py`,
`find537.py`.
