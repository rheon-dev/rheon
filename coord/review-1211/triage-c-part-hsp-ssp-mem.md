# TRIAGE-C part: HSP-02..09, SSP-01..09, MEM-01..03, INV-02/03

Read-only triage at rheon/main = 2e11f3983. Paths are rheon/main. "Unreleased" = not in v2.1.0
(tag object -> 68f59946e): `horizon_span`/`robust_se_span` came with f904382, `smooth_span` with
2a547b7, both after the tag (checked: `git merge-base --is-ancestor f904382 v2.1.0` false;
`smooth_span` absent from the tag's crates). The extension record (E.md, run at 2e11f39) re-ran
HSP-02..09, SSP-*, MEM-01, INV-02/03: all **stand, same numbers**. main has not moved since 2e11f39.
In-flight overlap: none of these files is touched by integration 6f4b9bb49 (22 files, ensemble only)
or glm-gate-fable. No budget case covers horizon_span/smooth_span (PERF-05), so the x86 profiling
list cannot see HSP-05/06, SSP-02/06; MEM-02 overlaps it (ewridge_k5, hoeffding_tree_classifier,
marginal, bank_*_groups are on since-2.1.0-up.txt).

### HSP-02 — cap estimate under-counts the clock rings; bank lost mid-chunk
- Review: Medium; run. E.md: stands (run, identical).
- Stands: `crates/rheon-polars/src/checks.rs:1098-1105` (`clock_could_pass`: entry = max(HAC, coverage, STAMP+32) = 4 scores, a quantile breaks ring holds `factor_width(true)` = 5); `crates/rheon-polars/src/stream/counter.rs:368-385` (counter's per-row bound counts calibration+coverage slots only, no breaks/RESET rings); `stream/state_cap.rs:441-461`; `bank/cap_prepass.rs`. Unreleased (rings new in f904382).
- Class: BUG. Release: BEFORE — turns a clean refusal into "bank cannot go on" (live bank lost), on an ordinary cap/burst.
- Outputs: none. State layout: none. Size: S.
- Fix: per-row bound = sum over `Checks::rings()` of `bytes_for(1,dim,full) - bytes_for(0,dim,full)`, used in both `clock_could_pass` and `counter_could_pass`.
- Test: hit the cap by exactly one row at ring widths 3/4/5 (calibration, RESET, quantile breaks), with and without a group counter, chunk sizes m+1 for m<8 and m>=8 (the 64-vs-72 threshold): refused whole, `save_bytes` byte-identical to before.

### HSP-03 — clock kernel on the capped clock, emptied at every capped gap
- Review: High where `gap_cap < 2*horizon_span` and gaps recur; run (lead). E.md: stands.
- Stands: `crates/rheon-polars/src/stream.rs:4139-4147` (capped gap / session -> `clear_lags`); `checks.rs:640-662`; `crates/rheon-core/src/clock_kernel.rs:313-315` (ring) and `:510-513` (buckets); weights `1 - dt_ratio(now, stamp, ...)` at `:320-335` on the capped stamp; elapsed stamp exists (`stream.rs:2518`, `ClockAdvance::elapsed_stamp`). Unreleased.
- Class: PRINCIPLE (which clock the overlap lives on; whether a capped gap cuts it) — Fable high. Release: BEFORE — default for a clocked `embargo` (unreleased); levels of 17-37% vs 5% on a weekday clock with a weeks horizon is wrong results in ordinary use.
- Outputs move: cusum, cusum_sq, break_wald, breusch_pagan, ramsey_reset, se_coef_hac on streams with capped gaps only. State: ring stamps become elapsed stamps (semantics of a stored field; schema 74 unreleased -> fixture regen OK; the v73 kept sets hold no clock ring, so no exception). Size: M.
- Fix: weigh pairs by elapsed-clock separation and do not empty clock forms on `plan.capped` (keep for session change if sessions are meant to cut). Minimum: stop clearing on capped gap + notice when `gap_cap < 2H`.
- Test: weekday clock (days), H=21, gap_cap 1.5 vs 50: rejection rates of cusum/break_wald/t(hac) within MC error of each other and of ~5-8%; both sides of `gap_cap = 2H`. Oracle: statsmodels `cov_hac`-style Bartlett on elapsed lags (numpy-written kernel over true separations; statsmodels `sandwich_covariance.weights_bartlett` for the row case).

### HSP-04 — Bartlett at 2H reads 5/6 of an H-overlap; level floor ~7%
- Review: Medium; derived+run. E.md: stands.
- Stands: `crates/rheon-polars/src/spec/horizon_span.rs:46-52` (`clock_bandwidth` = 2H); `clock_kernel.rs:320-335` (ring weights), bucket weights `1 - j/M` further down (~`:530-580`); docs/DIAGNOSTICS.md account. Overlaps LIN-03 (rows form, other triage) and FAC-01 (BRK/FAC slice).
- Class: PRINCIPLE — reopens the owner's Q11 decision (window shape, not reach) on new evidence; Fable high, then user. Release: BEFORE for the decision (clock form is unreleased and becomes the default; changing after release moves released outputs); the guide's "few effective blocks" sentence is a DOC fix BEFORE regardless.
- Outputs move: every field under a clock horizon (~+9% se). State: none (same ring and sums). Size: S-M (+PSD fallback).
- Fix: flat-top `min(1, 2(1 - dt/B))` on the same ring/buckets, falling back to the triangle when not PD; or keep Bartlett and state the 7% floor.
- Test: Poisson rate 2, H=5, half_life=400: mean se/sd of intercept within 0.02 of 1.0 (flat-top) vs 0.916 (Bartlett, documented); closed form `sqrt((1+(1-1/(3c)) rH)/(1+rH))` held at c=1,2,4. Oracle: numpy truth from the known MA(H) autocovariance; statsmodels HAC on the rows form for the triangle side.

### HSP-05 — pre-pass copy runs on nearly every chunk > ~4,096/rings rows
- Review: Medium (cost); run, both builds. E.md: stands (10 vs 20-22 us/row at 2e11f39).
- Stands: `checks.rs:1098-1105` (`held + entry*rows > cap`, rows = whole chunk + pending, `state_cap.rs:441-443`); `bank/cap_prepass.rs`; cap divided among rings (`horizon_span.rs` ~`:110-145`).
- Class: PERF. **Slowdown since 2.1.0** for a spec shape that 2.1.0 ran (clock + `embargo` + emit_breaks/emit_specification): 4-5 us/row then, 19-26 us/row in one 40k chunk now (2-5x). Not in any budget case (PERF-05), so x86 profiling cannot see it. Release: BEFORE.
- Outputs: none. State: none. Size: S-M.
- Fix: replace `rows` by the chunk's max count of rows inside one bandwidth (two-pointer over the clock column, zero-weight rows counted) + what the ring holds. Same fix serves SSP-06 (bound by stamps within D).
- Test: 40k-row chunk with ~10 rows inside B: pre-pass not taken (counter/flag), output and state bit-identical; a burst that reaches the cap by one row: pre-pass taken and chunk refused whole. Add a budget case (clocked embargo + breaks + spec, one 40k chunk).

### HSP-06 — exact ring walked twice a row; O(rows inside B)
- Review: Low-Medium; run+reproduced. E.md: stands (3.5 vs 190 us/row at 10 vs 10,000 inside B).
- Stands: `clock_kernel.rs:299-309` (`age` touches every entry), `:320-335` (`weigh`), `KernelEntry` with a `Vec<f64>` per entry (~`:75-80`). Unreleased.
- Class: PERF. Not a budget-case slowdown; at <=100 rows inside B the cost is small (7 -> 12 us). Release: AFTER (cost bites only under bursts/long horizons on fast clocks) — but the flat `VecDeque<f64>` layout part is cheaper before release (schema 74 fixture regen; after release it needs a v74 loader).
- Outputs: last digits (sliding sums) -> fixture regen. State: yes if flattened/sums kept. Size: M-L (breaks pass needs ~10 sums).
- Fix: running sums S0, S1 (and the breaks' polynomial sums) with a running decay product, rebuilt once a ring turnover; flatten entries.
- Test: sliding vs ring walk agree to 1e-12 relative at 10/100/10,000 rows inside B, and after 1e8 scores leave a ring of ~1 scores (rebuild period both sides).

### HSP-07 — sub-resolution bandwidth weighs every pair 1; overflowing horizon_span silently dropped
- Review: Low; run. E.md: stands.
- Stands: `clock_kernel.rs:517-527` (`index`: f64 path `.floor() as i64` saturates; ns path `unwrap_or(i64::MAX)`); `horizon_span.rs:22-33` (`bandwidth_of` returns None for non-finite 2H: horizon dropped with no word). Unreleased.
- Class: BUG (edge). Release: BEFORE — S, and adding a refusal after release would turn away accepted specs.
- Outputs: only on the nonsense inputs. State: none. Size: S.
- Fix: when the index does not fit (>= 2^63 or non-finite) treat as >= M buckets back (empty sums); refuse `horizon_span`/`robust_se_span` whose doubled value is not finite.
- Test: robust_se_span 1e-14 / 1e-16 / 1e-300 on unit steps: `se_coef_hac == se_coef_hc0` on all; 1.7e308 refused with its reason.

### HSP-08 — horizon_span=H vs horizon_rows=H differ ~1% (reach 2H vs 2H+1)
- Review: Low; derived+run. E.md: stands.
- Stands: `horizon_span.rs:42-52` (doc states it); `crates/rheon-core/src/sandwich.rs:1357-1358` (`1 - (l+1)/(lags+1)`). Documented difference.
- Class: TASTE-COST (aligning the rows form moves released `horizon_rows` outputs ~1%), and moot if HSP-04's flat-top is adopted. Release: AFTER — documented convention; decide together with HSP-04.
- Outputs: rows form ~1% if aligned. State: none. Size: S.
- Fix/test: if aligned, unit clock `horizon_span=H` equals `horizon_rows=H` to 1e-12 at H=4,8.

### HSP-09 — rows form keeps a d×d matrix per lag
- Review: Low; run. E.md: stands (686 KB vs 68 KB, 30 vs 6 us at d=32, H=32); wider now that lag ceiling follows a written cap.
- Stands: `crates/rheon-core/src/sandwich.rs:497` (`gammas: Vec<Vec<f64>>`), `:580`, `:1132` (a product a lag a row), `:1357-1358`. Older code (released).
- Class: PERF (memory+time, opt-in `robust_se_lags`/`horizon_rows`). Release: AFTER — released layout, no wrong results.
- Outputs: none to rounding (fold at weights). State: yes — released sandwich layout -> needs a loader folding per-lag Gammas at their weights (v73/v74 sets continue; no exception needed if the fold is exact; check bit identity). Size: M.
- Fix: ring of L scores + one weighted lag matrix (as the bucket form).
- Test: new vs old se_coef_hac agree to 1e-12 at d=8/32, L=5/64; old-state fixture loads and continues; statsmodels `cov_hac` oracle unchanged.

### SSP-01 — hmm writes smoothed values twice after a weight-0 row past a break (= INV-03)
- Review: Medium; run (lead). E.md: stands.
- Stands: `crates/rheon-polars/src/stream.rs:4192-4208` (scoring copy, `copy.clear_lags()`), `:4810-4819` (`span_smooth::write` from whatever model is in the instance = the copy), `:5675` (original put back); `crates/rheon-core/src/hmm.rs:2821` `clear_lags` closes open rows. Unreleased (2a547b7).
- Class: BUG. Release: BEFORE — double-counted outputs; also a hard-rule-9 smell (a weight-0 row emits learned-state output it does not own).
- Outputs: only on the wrong rows. State: none. Size: S.
- Fix: skip `span_smooth::write` when `kept_model` is set (or drop the copy's closed list before the write).
- Test: hmm + smooth_span + weight col, weight 0 on first row after a capped gap and after a session change (1 and 4 such rows): empty list on those rows, each `smoothed_for` stamp exactly once; controls without break / without weight 0; chunks 1/7/whole; kalman control. Values oracle: hmmlearn forward-backward (or numpy) on the window.

### SSP-02 — span close walks every open observation; O(n k^2..k^3) a row
- Review: Medium; run+reproduced. E.md: stands.
- Stands: `crates/rheon-core/src/kalman/smooth/span.rs:284-311` (loop `:303`); `crates/rheon-core/src/hmm/smooth.rs:222-284` (`close_first`). Unreleased; same as TS-03 on the rows form (other triage).
- Class: PERF. Not a budget-case slowdown (opt-in; default cap holds ~116 obs, ~0.3 ms/row). Release: AFTER — opt-in, bounded by the default cap.
- Outputs: to rounding, not bit (breaks "smooth_span = D equals smooth_lag = D-1 to the bit" unless TS-03 moves together). State: yes (composites per slot) — before release = fixture regen; after = loader. Size: L.
- Fix: two-stack composed affine maps for kalman, shared pass when a row closes > half the ring; hmm as is.
- Test: composed vs pass agree to 1e-12 at n=50/750 and on bulk-close after long gaps; numpy RTS smoother oracle (already matches to 2e-15).

### SSP-03 — reset drops open observations; hmm has no tail read
- Review: Medium; run. E.md: stands.
- Stands: `crates/rheon-polars/src/stream.rs:4112` (`inst.reset()` with nothing closed); `crates/rheon-polars/src/bank/smoothed.rs:43-49` (refuses non-kalman). Older in kind (smooth_lag loses L), new in size (data decides the count).
- Class: BUG (silent loss of rows' values at every session reset; e.g. last 30 min of each day = 7.7% rows) — with a PRINCIPLE fork only if a reset is meant to discard (then DOC). Release: BEFORE for close-and-write at reset (adds values on reset rows; doing it after release adds outputs to released smooth_span streams — benign, but cheap now); hmm `smoothed_tail` AFTER (new API/frame shape).
- Outputs: values appear on reset rows; none move. State: none. Size: M (close) + M (hmm tail).
- Fix: before `inst.reset()`, close all open observations and write them on the resetting row (as hmm does at a break).
- Test: 120 rows, session change at 60, session_gap="reset", smooth_span=5: obs 55..59 each written once on row 60, for kalman and hmm; numpy RTS / forward-backward on rows 0..59 as oracle.

### SSP-04 — embargo tie at exactly D−E decided by f64 rounding, also on temporal clocks
- Review: Low; run+derived. E.md: stands.
- Stands: `crates/rheon-core/src/kalman/smooth/span.rs:240-250` (`span - delay` f64); `crates/rheon-core/src/hmm.rs:2805`; `clock.rs` `cmp_span_ns` (~`:297-395`) not used here. Unreleased.
- Class: BUG (exact-tie semantics; not look-ahead). Release: BEFORE — S, unreleased; a later fix moves outputs on ties.
- Outputs: only on exact ties. State: two i128 carried (spec-derived, likely not state). Size: S.
- Fix: on a temporal clock compare in ns via `cmp_span_ns(span_ns - delay_ns)`; fix "known before" vs SPAN-INVENTORY's "known by" to one wording.
- Test: 100 ms Datetime grid, (D,E) = (1.1s,0.2s), (0.9s,0.3s), (1.2s,0.2s): tie row excluded in all (rule "known before"); both sides: one ns either side of the tie.

### SSP-05 — how-to's 2^(−D/h) reach rule holds only at regular spacing
- Review: Low (cause TS-01, other triage); run. E.md: stands.
- Stands: `docs/how-to/choose-a-kalman-drift-speed.md:115`; `crates/rheon-core/src/kalman.rs:890` (`gap_noise`, d*d).
- Class: DOC (the doc misstates on the clock the feature is for). Release: BEFORE (text). The TS-01 fix is the other triage's.
- Outputs/state: none. Size: S.
- Fix: say the rule is for even spacing and a gap inside the span cuts the reach (give 0.39 Poisson / 0.15 bursty at one half-life).
- Test: none beyond the docs lint (no plan refs).

### SSP-06 — cap pre-pass counts all chunk rows as open under smooth_span
- Review: Low; run. E.md: stands.
- Stands: `crates/rheon-polars/src/stream/state_cap.rs:441-450` (`row_bytes * (rows + pending)`); `bank/cap_prepass.rs`. Unreleased.
- Class: PERF (+27-39% on whole-frame calls; opt-in). Release: BEFORE only as a rider on HSP-05 (same fix, same file); alone it would be AFTER.
- Outputs/state: none. Size: S (with HSP-05).
- Fix: bound by the chunk's max rows within one D (two-pointer on stamps), embargo-held rows included.
- Test: 40k rows, smooth_span=10: pre-pass not taken; a burst reaching the cap by one row: refused whole, state unchanged.

### SSP-07 — m targets: each closed obs padded to m·k, (m−1)·k null
- Review: Low; run. E.md: stands.
- Stands: `crates/rheon-polars/src/stream/span_smooth.rs:64-80` (`vec![f64::NAN; m * k]` at `:71`); `docs/OUTPUTS.md:271` (says NaN; frame holds null). Unreleased output shape.
- Class: TASTE-COST (output shape; m² k growth, 5.8 GB/M rows at 8 targets vs 0.7). Release: BEFORE for the decision — field is unreleased; changing after release breaks a released shape.
- Outputs: shape of `smoothed_coef`/`smoothed_se_coef` under smooth_span with m>1. State: none. Size: M.
- Options: (a) per-target `smoothed_coef_<t>` (labels already per target); (b) inner lists of k + a target-index list; (c) keep, fix the doc's NaN->null.
- Test: m=1,2,8: each inner list has k numbers, no padding nulls; values equal to today's non-null slice.

### SSP-08 — D counted on the capped clock, not said
- Review: Low; run. E.md: stands.
- Stands: `kalman/smooth/span.rs:227-237`, `hmm.rs` (~`:2730-2766`); `python/rheon/_spec_kalman.py:220-237`.
- Class: DOC. Release: BEFORE (text misstates against the clock column). Size: S.
- Fix: one sentence per builder + OUTPUTS: D counts the model's clock (step at most gap_cap, session gap counts session_gap); kalman's span is not closed by a capped gap, hmm's is.
- Test: the review's capclock case pinned (kalman writes clock 49 at row 90 under gap_cap 10).

### SSP-09 — text/behaviour mismatches (5 items)
- Review: Low; run. E.md: stands; item 1 docstring reworded at 2e11f39 but "Only with `smooth_lag`." remains.
- Stands: (1) `python/rheon/_spec_kalman.py:259` "Only with ``smooth_lag``." and refusal `crates/rheon-polars/src/spec/smooth.rs:213-214` "Set smooth_lag"; (2) `_spec_kalman.py:234-235` (holds only with no null targets); (3) sub-resolution spans accepted (gap_cap refuses); (4) `D <= E` refusal prints bare number beside a duration; (5) `crates/rheon-polars/src/bank/smoothed.rs:70` `v.max(0.0).sqrt()` turns the null placeholder into 0.0 (older).
- Class: DOC (1,2,4) + BUG (3 edge refusal, 5 wrong value 0.0 for withheld se). Release: BEFORE — S; texts misstate; item 5 emits a wrong number.
- Outputs: item 5 only (0.0 -> null). State: none. Size: S.
- Test: item 5: withheld obs gives null se in `smoothed_tail` like the stream; item 3: "1ns" span on a µs clock refused with gap_cap's reason; item 2: sentence carries the "every row observes the target" condition.

### MEM-01 — `max_total_bytes` counts 1/5..1/27 of what a small group holds; docstring says 1.1-2.2x
- Review: Medium; run, both builds. E.md: stands, wider (plan 700 lets a group reach the total; CAP-03, AMF-04, LIM-02, LIM-03 are the same class at 2e11f39).
- Stands: `crates/rheon-polars/src/bank/total.rs:18` (1.1-2.2 in module doc), `:66` (`fresh_group_bytes`); `python/rheon/polars/_bank.py:495`; `docs/how-to/bound-memory.md`. The docstring text is new since 2.1.0 (not in the tag's `_bank.py`; PLAN 624 2026-12-06).
- Class: DOC (BEFORE: a docstring that misstates by 2.5-12x, unreleased) + TASTE-COST (counting the fixed per-group cost raises every bank's count; banks with a written total that pass today may refuse — the user's).
- Outputs/state: none. Size: S (doc) / M (count).
- Options: (a) doc only: say 5-30x for small fixed-size groups, give the ~6-8 KB/group constant; (b) add `size_of::<Stream>()`*slack + per-instance constant to the count, held by `group_footprint` ("counted >= half of live heap at 10k small groups"). Coordinate with the extension's CAP-03/LIM-02 owner.
- Test (b): 25k groups ewridge k5 / 30k seqtest: counted/RSS within stated factor; both sides of the cap.

### MEM-02 — budget raise re-bases to the count, forgiving drift; seven raised before their own fix
- Review: Medium; read+derived. E.md: stands, not touched.
- Stands: `budgets.toml` raises (e9551a3, 1d2a5b2, 2b3c8ec); `scripts/budgets.py:441` (`unexplained_raises` checks `to > from`, entry, quote; nothing bounds `to`). ewridge_k5 +17.8% since the day after 2.1.0 in three raises.
- Overlap: x86 profiling list has ewridge_k5 +10.4%, hoeffding_tree_classifier +15.6%, bank_ewridge_k5_groups +9.9%, bank_seqtest_groups +9.1%, marginal +2.8%, marginal_bins_huber +1.3% — the profiling already covers the release side.
- Class: TASTE-COST / process (the user's convention for raises). Release: AFTER for tooling; BEFORE only in that the release sign-off must read the product of raises since 2.1.0 (the profiling task does).
- Outputs/state: none. Size: S.
- Options: raise = traced move only (`to <= from*(1+traced)`, traced a field `raises` reads), raise after a same-commit fix's count; `raises` prints product of raises since last release beside `drift_signoff`.
- Test: `scripts/budgets.py` unit tests: a raise larger than the traced move rejected; product printed.

### MEM-03 — scaling check floor: quadratic passes from fixed cost 119 units
- Review: Low; derived+reproduced. E.md: stands.
- Stands: `tests/test_scaling.py:208` (`INCREMENT_FLOOR = 0.25`), `:211-246`, docstring `:221` ("several hundred"), `:238`. Test-only.
- Class: DOC/test. Release: AFTER — no user effect; current cases read 2.6-6.9 (in the working regime).
- Size: S. Fix: fit F,c,q from the three least times and bound `q*256/t3`; or correct docstring to 59/119 and add self-tests at F=120, 300.
- Test: self-tests at F=0/50/120/300 with q=0 pass, q=c/5 fail.

### INV-02 — ring notice prints one ring's bytes as "past half"; refusal names default 262143
- Review: Low; run, both builds. E.md: stands.
- Stands: `crates/rheon-polars/src/stream/state_cap.rs:342-352` (`calibration_cap_notice` from `stream.rs:5433` with `group_bytes, group_cap`); refusal `crates/rheon-polars/src/bank/refusals.rs:195-211` (`cap` = summed floor shares 3×87,381 = 262,143). Unreleased.
- Class: BUG (message misstates numbers). Release: BEFORE — S; a message users act on.
- Outputs/state: none. Size: S.
- Fix: print rings' summed bytes against the cap the threshold is on; print the user's cap or the documented default 262144.
- Test: embargo 400/600/1600 with 3/2/1 rings: the printed bytes > cap/2; refusal at embargo 800 names 262144.

### INV-03 — = SSP-01 (same defect, counted there).
