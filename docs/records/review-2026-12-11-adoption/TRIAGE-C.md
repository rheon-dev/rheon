# TRIAGE-C: PY, PERF, RUN-01..10, and the update's BRK / FAC / HSP / INV / MEM / SSP (plus patterns F and G)

Triaged by reading at `rheon/main` = 2e11f3983, read-only. Nothing was built or run, and the review's own runs are not repeated here. v2.1.0 = 143eb1f23 = **schema 72**. Schemas 73 and 74 are unreleased, and kept sets v61..v73 exist.

Two facts hold across the update's findings:

- **All HSP / SSP / BRK / FAC code is unreleased.** `f904382` (horizon_span), `2a547b7` (smooth_span) and the breaks code under PLAN 596 (`breaks/pit.rs`, `factor.rs`, `read.rs`) all come after the tag. A fix there moves no released number, except through the load of an old state.
- **The extension record (run at 2e11f39) re-ran these findings, and every one stands with the same numbers.** main has not moved in this code since.

In-flight work:

- `integration` 6f4b9bb49 touches none of these files, with one exception: 226834138 adds `t_as_normal` tests in `breaks/pit_tests.rs` and the mutants lists. So batch B5 bases on `integration`.
- glm-gate-fable touches glm only.
- The x86 profiling list (`584/since-2.1.0-up.txt`) contains none of these findings' paths. No budget case covers `emit_breaks`, `horizon_span` or `smooth_span`, so the profiling cannot see HSP-05 / SSP-06 (a real slowdown since 2.1.0) or BRK-03 / FAC-06 (per-row cost added since 2.1.0).

Section files (full entries, one per finding):

- this file: HSP-01 / FAC-03 / INV-01, then patterns F and G
- `triage-c-part-py-perf.md`: PY-01..10, RUN-07, PERF-01..06
- `triage-c-part-run-brk-fac.md`: RUN-01..06, RUN-08..10, BRK-01..05, FAC-01..07
- `triage-c-part-hsp-ssp-mem.md`: HSP-02..09, SSP-01..09, MEM-01..03, INV-02/03

Each part's entries are also appended below, after the pattern section.

## Summary table

Classes: B = BUG, P = PRINCIPLE (to Fable first), T = TASTE-COST (the user's call), F = PERF, D = DOC. "B4 after Fable" means the item is BEFORE if Fable answers in time.

| id | sev | class | release | size | out moves | layout | batch |
|---|---|---|---|---|---|---|---|
| **HSP-01 / FAC-03 / INV-01** | High | B (hard rule 5, hits released v2.1.0 files) | **BEFORE** | S-M | no (pin form) | no | **B1** |
| HSP-02 | Med | B | BEFORE | S | no | no | B2 |
| HSP-03 | High (cfg) | P | BEFORE (decide; new default) | M | yes | stamps semantics in 74 (regen) | B4 after Fable |
| HSP-04 | Med | P (reopens Q11) | BEFORE (decide); the doc sentence BEFORE regardless | S-M | yes, about 9% se | no | B4 after Fable |
| HSP-05 | Med | F, **slowdown since 2.1.0** (2-5x on a 2.1.0 spec shape) | BEFORE | S-M | no | no | B2 |
| HSP-06 | Low-Med | F | AFTER (the flat-ring layout is cheaper before) | M-L | last digits | yes | — |
| HSP-07 | Low | B (edge) | BEFORE | S | nonsense inputs only | no | B1 |
| HSP-08 | Low | T | AFTER (with HSP-04) | S | about 1% if aligned | no | — |
| HSP-09 | Low | F | AFTER (released layout, needs a loader) | M | rounding | yes | — |
| BRK-01 | Med | B | BEFORE | S-M | `cusum_sq` | no | B5 |
| BRK-02 | Low | P | AFTER | S | first rows | no | — |
| BRK-03 | Low | F (unbudgeted, since 2.1.0) | AFTER, but add an `emit_breaks` budget case BEFORE | S | ≤1.5e-10 | no | B5 (optional) |
| BRK-04 | Low | D | BEFORE | S | no | no | B5 |
| BRK-05 | Low | B (numeric) + D | AFTER; part (b) can ride B5 | S | ≤1e-11 | no | B5 (opt.) |
| FAC-01 | Med | P | BEFORE if Fable agrees, else doc | S | yes | no | B5 after Fable |
| FAC-02 | Med | P (+T on bytes) | BEFORE, at least the doc | M | `break_wald` | +8(L+8) B per feature in 74 (regen) | B5 after Fable |
| FAC-04 | Low | D | BEFORE | S | no | no | B9 |
| FAC-05 | Low | B | BEFORE | S-M | yes (scale-invariant) | maybe 1 f64 in 74 | B5 |
| FAC-06 | Low | F | AFTER (rides B5 if done) | S | last digits | no | — |
| FAC-07 | Low | D | BEFORE | S | no | no | B9 |
| SSP-01 / INV-03 | Med | B (also a hard-rule-9 smell) | BEFORE | S | wrong rows only | no | B3 |
| SSP-02 | Med | F | AFTER | L | rounding | yes | — |
| SSP-03 | Med | B (close at reset); P only if a reset is meant to discard | BEFORE for close-and-write; hmm tail AFTER | M | values added | no | B3 |
| SSP-04 | Low | B | BEFORE | S | ties only | no | B3 |
| SSP-05 | Low | D | BEFORE | S | no | no | B9 |
| SSP-06 | Low | F | BEFORE as a rider on HSP-05 | S | no | no | B2 |
| SSP-07 | Low | T (unreleased output shape) | BEFORE (decide) | M | shape | no | B3 after the user |
| SSP-08 | Low | D | BEFORE | S | no | no | B9 |
| SSP-09 | Low | D + B (item 5 emits 0.0 for null) | BEFORE | S | item 5 | no | B3 (code) / B9 (text) |
| MEM-01 | Med | D (new text wrong by 2.5-12x) + T (count fixed bytes) | doc BEFORE; count AFTER | S / M | no | no | B9 |
| MEM-02 | Med | T (process) | AFTER (the 2.1.0 profiling covers the release side) | S | no | no | — |
| MEM-03 | Low | D/test | AFTER | S | no | no | — |
| INV-02 | Low | B (message) | BEFORE | S | no | no | B2 |
| RUN-01 | High | B (fix rides EWR-01) | BEFORE | S/M | first served row | no | EWR-01's batch |
| RUN-02 | Med | P (task 278 decision; with STR-04) | code AFTER unless STR-04 goes BEFORE; DIAGNOSTICS HC0 figure BEFORE | S/M | `sigma` & co. | no | B9 (fig) |
| RUN-03 | Low | B (messages) | BEFORE | S | `withheld_reason` | no | EWR-01's batch (ewridge.rs, stream.rs) |
| RUN-04 | Med | B (level), cause not isolated | BEFORE (probe, else doc the real level) | M | yes | no | B8 (with TIME-02/REG-04) |
| RUN-05 | Low | P | AFTER if EWR-02 makes the ridge relative; else with EWR-02 | S | warnings | no | EWR-02's batch |
| RUN-06 | Med | F (not since 2.1.0) | AFTER | M | no | no | — |
| RUN-07 | Low | constraint on PY-01/02 | with B6 | S | no | no | B6 |
| RUN-08 | Low | D | BEFORE | S | no | no | B9 |
| RUN-09 | Med | P/T (default) | BEFORE (warning + doc at least) | S/M | `score` if default changes | learned limits in 74 | TREE-08's batch |
| RUN-10 | Med | P (with TS-01) | AFTER; doc BEFORE | S/M | yes | no | B9 (doc) |
| PY-01 | High | B | BEFORE | S | `horizon>1` only | no | B6 |
| PY-02 | High | P (+D: "no lags hold 5%" refuted) | doc BEFORE; fixed-b BEFORE if Fable confirms | M | p-values | no | B6 after Fable |
| PY-03 | Med | T | AFTER | M | new column | no | — |
| PY-04 | Med | T | AFTER | S | new column | no | — |
| PY-05 | Med | F (not since 2.1.0) | AFTER | S | rounding | no | — |
| PY-06 | Low-Med | B (small) + D | BEFORE | S | O(tol) | no | B7 |
| PY-07 | Med | B (+ P: min-norm vs NaN) | BEFORE | S | singular systems only | no | B7 |
| PY-08 | Low | D (+P exact factor AFTER) | doc BEFORE | S | no | no | B6 |
| PY-09 | Low | F | AFTER | S-M | ~4e-16 | no | — |
| PY-10 | Low | D (+T `corr_returns`) | doc BEFORE | S | no | no | B7 |
| PERF-01 | Med | T (overlaps CEN-04) | AFTER | M-L | small | (a) yes | — |
| PERF-02 | Med | F bit-identical (not since 2.1.0; the profiler should check the a3f9bc44e `gaps.rs` compaction in `ewridge_k5` +10.4%) | AFTER | M | no | no | — |
| PERF-03 | Med | F bit-identical | AFTER | M | no | no | — |
| PERF-04 | Low | F bit-identical (a possible cheap recovery for the narrow cases on the x86 list) | AFTER unless the profile shows `exp2` | S | no | no | — |
| PERF-05 | Low | F (infra) | AFTER, but add the `emit_breaks` / clocked-embargo / smooth_span cases BEFORE (see B2/B5) | S-M | no | no | B2 |
| PERF-06 | Low | F / T (Windows) | AFTER | S-M | no | no | — |

Counts (approximate; some ids carry two classes, or a BEFORE doc part beside an AFTER code part): about 37 ids have BEFORE work and about 23 are AFTER only.

## Proposed BEFORE batches (no file overlap; ordered by risk)

| # | Batch | Items | Main files | Notes |
|---|---|---|---|---|
| **B1** | **Old states under a clocked embargo (hard rule 5)** | HSP-01 / FAC-03 / INV-01; HSP-07 (refusal part) | `crates/rheon-polars/src/bank.rs` (load, before `Bank::built`), new `crates/rheon-polars/src/bank/old_horizon.rs`, `spec/horizon_span.rs`, `tests/test_released_state.py`, a new `state_fixtures_extra/old_horizon.rs`, `docs/records/STATE-CONTINUATION.md` | First. Run the released-state test against the real v2.1.0 wheel. The form needs no exception (see the entry); option B needs the user. |
| B2 | Caps and the pre-pass | HSP-02, HSP-05, SSP-06, INV-02; budget cases for clocked-embargo+breaks+spec (40k chunk), smooth_span and `emit_breaks` (PERF-05) | `checks.rs` (`clock_could_pass`), `stream/counter.rs`, `stream/state_cap.rs`, `bank/cap_prepass.rs`, `bank/refusals.rs`, `budgets.toml`, `crates/rheon-bench` | HSP-05 is the one slowdown since 2.1.0 in this triage. Measure it against 2.1.0 on arm64 and x86. |
| B3 | Smoother on a clock | SSP-01, SSP-03 (close at reset), SSP-04, SSP-09 items 3 and 5; SSP-07 once the user picks | `stream.rs` (span bits, reset), `stream/span_smooth.rs`, `kalman/smooth/span.rs`, `hmm.rs`, `hmm/smooth.rs`, `bank/smoothed.rs`, `spec/smooth.rs` | Base after B1 merges if it touches `bank.rs` (it should not). Oracle: numpy RTS / hmmlearn forward-backward. |
| B4 | Clock kernel (after Fable) | HSP-03, HSP-04 (+HSP-08 if flat-top) | `core/clock_kernel.rs`, `stream.rs` (capped-gap `clear_lags` only, after B3), `checks.rs` (`clear_lags`, after B2), DIAGNOSTICS horizon section | Sequence it after B2 and B3, since it shares files. |
| B5 | Breaks statistics | BRK-01, BRK-04 (doc in `breaks.rs` / `pit.rs`), FAC-05, BRK-05(b); FAC-01 / FAC-02 after Fable; optionally BRK-03 / FAC-06 | `core/breaks.rs`, `breaks/pit.rs`, `breaks/read.rs`, `breaks/factor.rs`, `special.rs` | **Base on `integration`** (226834138). FAC-02's layout goes into 74 with regenerated fixtures. |
| B6 | Forecast-comparison tests (Python) | PY-01, RUN-07, PY-08 doc; PY-02 doc now, fixed-b after Fable | `python/rheon/polars/_eval_compare.py`, `eval.py`, `docs/how-to/compare-two-models.md` | Oracles: statsmodels `S_hac_simple` / `cov_hac`, scipy `chi2.sf`, KV(2005) table points for fixed-b. |
| B7 | Python toolkits | PY-06, PY-07, PY-10 doc | `python/rheon/corr.py`, `gram.py`, `polars/sim.py` | Oracles: statsmodels `corr_nearest`, numpy/scipy `lstsq`. |
| B8 | `corrchange` level | RUN-04 probe+fix, together with the other triager's TIME-02 / REG-04 | `core/corrchange.rs` | Hand it to whoever owns TIME-02 / REG-04. |
| B9 | Docs that misstate (pattern G, this triage's share) | FAC-04, FAC-07, SSP-05, SSP-08, SSP-09 items 1, 2, 4, MEM-01 text, RUN-02 HC0 figure, RUN-08, RUN-10 note, the HSP-04 "few blocks" sentence | `docs/DIAGNOSTICS.md`, `docs/OUTPUTS.md`, `docs/how-to/choose-a-kalman-drift-speed.md`, `docs/how-to/bound-memory.md`, `python/rheon/_spec_kalman.py`, `python/rheon/spec.py`, `python/rheon/polars/_bank.py`, `bank/total.rs` doc, `python/rheon/polars/ops.py`, CHANGELOG | Not breaks.rs, which is B5's. Docstring pins move with the text. No PLAN/record references in reader-facing text. |

Other triagers' batches that carry my RUN items:

- RUN-01 and RUN-03 go with EWR-01 (`ewridge.rs`, `stream.rs` support notice).
- RUN-05 goes with EWR-02.
- RUN-09 goes with TREE-08.

## PRINCIPLE questions for Fable (high)

1. **HSP-03**: should the clock kernel weigh pairs by their *elapsed*-clock separation, and should a gap past `gap_cap` stop emptying the clock forms (a session change still cutting)? Or should `gap_cap < 2H` be refused or noticed?
2. **HSP-04 / FAC-01 / LIN-03 / HSP-08** (one question): Bartlett at 2H reads 5/6 of an H-overlap, which leaves a level floor of 6-7%. Choose among:
   - a flat-top `min(1, 2(1−d/B))`, with the triangle as a PSD fallback;
   - inverting the taper's closed form `f*`;
   - keeping Bartlett and documenting the floor.
   This reopens the user's Q11, so the user sees Fable's answer.
3. **FAC-02**: under a horizon, should `break_wald` use a per-coefficient factor (`D^½ V D^½`), the full sandwich middle, or one scalar plus a doc?
4. **PY-02**: should fixed-b (Kiefer-Vogelsang) be the default reference when `lags>0`, with the bandwidth advice `min(max(2h, ⌈1.3√n⌉), n/4−1)`?
5. **PY-07**: at `ridge=0` on a singular Gram, return the minimum-norm solution or NaN?
6. **RUN-02 / STR-04**: should the warm-up fold use `e²/(1+h_pred)`, or start at the gate (against task 278's "a gate moves no state")?
7. **RUN-05**: what does "settled" mean for a fit with no decay, with no row count?
8. **RUN-10 / TS-01**: should the drift be charged as `q·D` or `q·D²` on an irregular clock, and should `gap_cap` bound the `D` built up across null targets?
9. **BRK-02**: a spread-reliability floor `sqrt(2/nu) ≤ c` against no wait (this reopens PLAN 596).
10. **SSP-03**: is a session reset meant to discard the smoother's open observations? If yes, the item is a doc fix.
11. **PY-08** (low): adopt the exact decayed HLN factor, which needs W3?

## TASTE-COST items for the user

- **HSP-01 form.** (A) Pin the old horizon: load with `horizon_span=0`, a notice, and continuation to the bit. This needs no exception and is what I recommend. (B) Adopt the horizon: the clock forms start empty and the other sums go on. B is a change of definition, so it needs a rule-5 exception, and it still cannot carry `emit_arch_lm` / `emit_white` / `emit_spiegelhalter`, which would need A or a field going null.
- **SSP-07.** The multi-target `smoothed_coef` shape is unreleased. Options: (a) a field per target; (b) inner lists of k plus a target index; (c) keep it and fix the doc's NaN to null. Today it holds 5.8 GB per million rows at 8 targets, against 0.7.
- **FAC-02 bytes.** The per-coefficient form adds 8(L+8) B per tested feature. Fold it into 74 and regenerate.
- **RUN-09.** Learned `limits` (2k floats, in 74) against a warning only.
- **MEM-01.** Count each group's fixed bytes, which may refuse banks with a written total that pass today, or document 5-30x.
- **MEM-02.** Should a budget raise be held to the traced move, with `raises` printing the product since the last release?
- **PERF-01.** Solve cadence: (a) factor every 8th refresh plus one refinement step (2.5-4.3x at half-life 100, k 20-50, for under 0.01 SE of staleness, with a state counter); (b) a width-aware share; (c) keep it.
- **PY-03 / PY-04.** Add `ic_se` and `ssc_expected` columns?
- **PY-10.** Add `corr_returns` and a stationary start? Seeded sim output would move.
- **PERF-06.** Cap the default threads on Windows, or document the buffer?
- **HSP-08.** Align the rows form to 2H? Released `horizon_rows` outputs move by about 1%. Moot under a flat-top.

---

### HSP-01 / FAC-03 / INV-01: a state saved before `f904382` with a clocked `embargo` and the break / specification / robust-SE diagnostics is refused as "damaged"
- **Review:** High, run (138 of 947 old-build states refused as damaged, 8 more by the spec rule). The extension re-ran it at 2e11f39 with identical results.
- **Cause, exactly:** `f90438286` "PLAN 538/536 horizon_span: the diagnostics read a clocked horizon in time" (2026-12-11, schema 73, after v2.1.0 and before 334868eb9's schema 74). It made `Spec::clock_horizon()` default to `embargo` on a clocked spec with no `horizon_rows` (`crates/rheon-polars/src/spec/horizon_span.rs:38-46`).
  - Before this commit, `Spec::horizon()` was 0 for a clocked embargo, at v2.1.0 (`spec/diagnostics.rs:359-369` there) as now. So the diagnostics' accumulators of such a state hold no clock form: `Breaks{clock: None, lags: 0}`, `Specification{het_hac: None, reset_hac: None}`, and a `Sandwich` with no clock part.
  - On load, the spec deserialises with `horizon_span = None`, so the *fresh* set is built with clock forms (`breaks_clock()`, `specification_clock()`, `robust_se_bandwidth()` all `Some`).
  - `Checks::fits` (`crates/rheon-polars/src/checks.rs:543-617`) then fails at three places: `Breaks::has_shape_clock` (`core/breaks.rs:294`) needs `clock.is_some()`, `Specification::has_shape_clock` (`core/specification.rs:271-282`) needs both HAC sandwiches with a clock, and `Sandwich::clock_fits` (`core/sandwich.rs:616-622`) gets `(None, Some)`. The load ends in the "damaged" message at `crates/rheon-polars/src/stream.rs:1998-2012`.
  - `restart_factor` (the 63rd exception's loader, `bank.rs:5371-5379`) does not help: it restarts the factor and "the clock ring keeps its place", but it never creates a ring (`core/breaks.rs:253-271`).
  - `emit_arch_lm`, `emit_white` and `emit_spiegelhalter` are refused one step earlier, by the spec check at `spec/diagnostics_ext.rs:189-205` (`clock_horizon()` now `Some`). At v2.1.0 the same check used `horizon() > 1`, which is 0 on a clock, so those specs were accepted then. A loaded bank offers no place to give `horizon_span=0`.
- **Does it hit released v2.1.0 files? Yes (by reading; not yet run against a v2.1.0 file).**
  - v2.1.0 is schema 72. Its spec shape, a clock with `gap_cap`, an `embargo`, and `emit_breaks` / `emit_specification` / `emit_robust_se` / `emit_arch_lm` / `emit_white`, was accepted then. The v72 loader path only seeds cover and restarts the factor; neither builds a clock form. So a released file of that shape is refused today, and so would every 1.x and 2.x release's be, for the same reason.
  - No test met it. The v72 kept set `bank_calibration_clock_embargo` has the clocked embargo with `emit_breaks/specification/robust_se` all false (checked in its msgpack). The released-state workload has no `emit_breaks` + `embargo` spec at all (`tests/test_released_state.py:768-774, 1911-1914`, `FACTOR_RESTARTED` held empty).
  - Unreleased states are hit too. Schema-73 states written between `48416fced` and `f904382` are refused, while 73 states written after `f904382` (the kept `v73/bank_horizon_span`) hold clock forms and load. So the schema number cannot tell the two apart: the fix must detect by shape.
- **Also misstated by this:** the 63rd exception in `docs/records/STATE-CONTINUATION.md` (~:1698) and `test_released_state.py:764-769` say no released file has `emit_breaks` under a horizon, and the record says the clocked embargo counts as a horizon. Under the new definition a released clocked-embargo file *is* under a horizon. The text needs correcting with the fix. Overlap: this is a live instance of **BANK-04** (a default the state does not pin is re-read from the code: `horizon_span` defaults to `embargo`), which belongs to another triager. Tell that triager, so that BANK-04's general fix (pin unwritten defaults at save) covers `horizon_span` too.
- **Class:** BUG, a break of hard rule 5 on released files. **Release: BEFORE**, first: a v2.1.0 user's ordinary clocked forecasting bank with diagnostics will not load after upgrading, under a message that says the file is corrupt.
- **Outputs move:** none under form A. Layout change: none. No rule-5 exception is needed under form A. Size S-M.
- **Fix (form A, recommended; no exception):**
  - **Where:** in the bank load, before `Bank::built(specs)` (`bank.rs` ~:5309), pin the old horizon for each spec that has a `clock`, an `embargo` > 0, no `horizon_rows` and no `horizon_span`. For each such spec, set `horizon_span = 0` in the loaded spec and add a notice: "this state was saved before the diagnostics read the embargo as the target's horizon; it continues as saved, without one; give `horizon_span` and rebuild to read it".
  - **When to pin:** pin where the file's schema is ≤ 72. Pin also where it is 73 and the saved `checks` of any stream hold a breaks, specification or sandwich accumulator with no clock form (a helper `Checks::holds_clock_forms()`), or where the spec has `emit_arch_lm` / `emit_white` / `emit_spiegelhalter` on, which a post-`f904382` spec cannot have.
  - **What then holds:** the spec check accepts `horizon_span=0` (its own refusal names it as the remedy), `fits` passes, the stream continues to the bit as it would at `horizon_span=0`, and a re-save writes the pin, so the re-saved file is stable.
  - **Form B** (adopt the horizon from the load, clock forms empty, other sums go on) is a change of definition: it needs a rule-5 exception, which is the user's, and it cannot carry ARCH / White / Spiegelhalter. It is listed under TASTE-COST.
- **Tests that should hold:**
  - (1) `tests/test_released_state.py`: add two clocked workload specs (clock, `gap_cap`, `embargo`), one with `emit_breaks` + `emit_specification` + `emit_robust_se`, one with `emit_arch_lm` + `emit_white`. Every release from 1.0 to 2.1.0 writes them, and each must load, carry the notice and continue. The run against the real v2.1.0 wheel settles the "by reading" above.
  - (2) Rust, in `state_fixtures_extra`: save a stream at `horizon_span=0`, rewrite the file's spec to drop `horizon_span` (rmpv), load it, and require bit-equality with the `horizon_span=0` run, plus byte-equal re-save. Both sides of the detector: `v73/bank_horizon_span` and the current fixture (clock forms present) are not pinned and continue as today.
  - (3) A clocked embargo spec *without* any of the switched-on readers loads unchanged (control).
  - (4) The "damaged" message stays for a truly mis-shaped set (a k mismatch).
  - No oracle is needed: the equality is to the library's own `horizon_span=0` run.

## Pattern F (per-row work the output does not need): this triage's share

- **Not slowdowns since 2.1.0:** PERF-01..04, PY-05, PY-09 and RUN-06. Their code is in v2.1.0 with the same call counts (PERF-04's `exp2` count in `checks.rs` is the same at the tag). All are AFTER. PERF-02/03/04 are bit-identical, and PERF-04 is the cheapest candidate if the x86 profile of `ewridge_k5` (+10.4%), `pa` or `sgd` shows `exp2`. PERF-02 points the profiler at a3f9bc44e (the PLAN 665 `gaps.rs` compaction), which is inside the `ewridge_k5` delta window.
- **Slowdowns or new per-row cost since 2.1.0:**
  - HSP-05 is a real slowdown on a spec shape 2.1.0 ran (clocked embargo + breaks/spec: 4-5 µs → 19-26 µs a row in one 40k chunk). It is BEFORE, in B2.
  - SSP-06 is the same mechanism and rides HSP-05.
  - BRK-03 and FAC-06 are per-row cost that `emit_breaks` gained since 2.1.0 (CHANGELOG: 840-1,050 ns a row). They are not in any budget, so add an `emit_breaks` budget case BEFORE, which makes them visible to the release's profiling rule.
- **Infrastructure:** PERF-05 is the pattern-level fix. A budget case for each per-row path a finding names (`ewridge_k20_t10`, a short half-life, a clocked embargo with breaks, smooth_span, `emit_breaks`, a rolling quantile) plus a cache-sim on the wide cases. The release needs only the three new-code cases, and only if they are measured against 2.1.0 too.
- **Other triagers' F items** (CEN-04, BANK-01..03, TIME-01/04, TS-03, GLM-04, VOL-04, REG-06, COV-04, LIN-06/07) are not triaged here. Note that TS-03 and SSP-02 share one answer (composed maps), and so do PERF-01 and CEN-04 (one solve-schedule decision).

## Pattern G (text says what the code does not): this triage's share

Every one of these is a DOC fix, BEFORE, size S, in batch B9 unless noted:

- PY-02's "no number of lags holds 5%" (B6)
- PY-06's PSD claim (B7)
- PY-08's helper docstring (B6)
- PY-10's `truth_blocks` (B7)
- RUN-02's DIAGNOSTICS HC0 figure
- RUN-03's two messages (code, EWR-01's batch)
- RUN-08's "mirror"
- BRK-04's "exactly N(0,1)" (B5)
- FAC-04 and FAC-07
- SSP-05, SSP-08 and SSP-09 items 1, 2, 4
- MEM-01's "1.1-2.2x"
- INV-02's numbers (code, B2)
- HSP-04's "few effective blocks"
- the 63rd exception's "no released file has `emit_breaks` under a horizon" (B1)

The other triagers' G items are EWR-05, STR-05, TS-05, GLM-05, COV-05, TREE-08, WIN-02 and GAP2-06. Every reader-facing fix must state its reason from first principles, with no reference to the PLAN, a task or a record, and must move its docstring pins with it.

---


<!-- from triage-c-part-py-perf.md -->
## TRIAGE-C, part: PY-01..10, RUN-07, PERF-01..06 (checked against rheon/main 2e11f3983)

Read-only, by reading at `rheon/main`. v2.1.0 = 143eb1f23 (tag object 68f59946e); the review's base 47f0246 is 552 commits after it.
In-flight overlap checked: `integration` 6f4b9bb49 touches none of these files (only `crates/rheon-core/src/lib.rs`, not `DEFAULT_SOLVE_SHARE`); glm-gate-fable is glm only; none of these is in the x86 slow list except as noted under PERF-02/04.

### PY-01 — `giacomini_white(horizon=h)` keeps `lags=0`
- Review: High; run (50.9% / 85.8% rejection of a true null at h=5 / 20, n=500).
- Stands: yes. `python/rheon/polars/_eval_compare.py:514-515, 538-539, 562-563, 586-587` (four overloads, `lags: int = 0`), chi2 p at `:859`; how-to `docs/how-to/compare-two-models.md:236`. No overlap.
- Class: BUG (a default that is the wrong size by construction once `horizon>1` is given).
- Release: BEFORE — a test stated at 5% rejects at 50-86% on the ordinary call.
- Outputs move: yes, only for `horizon>1` with no `lags`; `horizon=1` bit-identical. State: none (Python). Size S.
- Fix: `lags=None` → 0 at `horizon=1`, `2*horizon` above; warn on explicit `lags < horizon-1`. Must respect RUN-07's gate (`n > 4(lags+1)`), say so in the null message.
- Test: size sim at h=1 (unchanged to the bit) and h=5, 20 (≤ ~9% at 2h, both sides of the `lags = h-1` warning edge); oracle for the variance: statsmodels `sandwich_covariance.S_hac_simple` / `cov_hac` on `Z_t`, scipy `chi2.sf` for the p.

### PY-02 — DM / CW / GW HAC statistics read against N(0,1) / chi2; fixed-b holds the level
- Review: High; run (DM only): normal at 2h 7.0-15.1%, fixed-b 5.2-8.3%.
- Stands: yes. `python/rheon/polars/eval.py:4361` (`_hac_test`), `reference: Literal["normal","t"]` at `:5032/:5055/:5078/:5101`, advice text `:5168`, `:5196`; `_eval_compare.py:278` (`apply_hln_and_pvalue`), `df_t = n - 1.0` at `:322`; how-to `compare-two-models.md:22`, `:236`, `:250` ("roughly 2 h").
- Class: PRINCIPLE (Fable high): adopt fixed-b (Kiefer-Vogelsang) as the reference when `lags>0`, and the bandwidth advice (6h vs `1.3 sqrt(n)`); the docstring's "no number of lags holds 5%" is refuted (DOC part).
- Release: BEFORE for the doc sentence (misstates a limit); the fixed-b default BEFORE if Fable confirms (default clearly worse: 7-15% vs 5-8%), else AFTER as an option.
- Outputs move: p-values only (statistic unchanged). State: none. Size M (table + branch in `apply_hln_and_pvalue`, CW one-sided, GW F-type; decayed path needs `b` from Kish n).
- Fix: `reference="fixed-b"` from KV's Bartlett polynomial (`1.96 + 2.9694b + 0.4160b² − 0.5324b³`, b=(L+1)/n), default when `lags>0`; advice `min(max(2h, ⌈1.3√n⌉), n/4−1)`.
- Test: size sims at n=250/500/2000, h=1/5/20, both sides of the `lags=0` switch (lags=0 keeps normal bit for bit). No Python library computes fixed-b critical values: check the polynomial against KV (2005) Table 1's printed points, and the HAC S against statsmodels `S_hac_simple`.

### PY-03 — `metrics` / `from_sums` / `compare_specs` give `ic`, `r2`, `hit_rate` with a row count and no SE
- Review: Medium; run (sd(ic)·√n = 1.46-3.76 with forward target, persistent pred).
- Stands: yes. `eval.py:4243` (`_scores`), callers `:1093-1105`, `:1470-1479`, `:2217`. No overlap.
- Class: TASTE-COST (a missing output, not a wrong one) + DOC.
- Release: AFTER for `ic_se` (new output, second pass); a one-sentence DOC warning ("`n` is not the effective count for a forward target") could ride BEFORE (S) but nothing misstates today.
- Outputs move: no (new column behind a keyword). State: none. Size M.
- Fix: optional `ic_se` from a HAC variance of `(pred−mean)(y−mean)` with `lags=` as PY-02.
- Test: under no relation, h=1 → `ic_se·√n ≈ 1`; h=20, AR 0.95 → ≈3.76; oracle statsmodels OLS of standardized y on pred with `cov_type="HAC"` (slope t ≈ ic/ic_se).

### PY-04 — `interval_metrics`' `ssc` is a minimum over bins, biased low
- Review: Medium; run (exact 90% interval reads 0.8203 at n=30, 3 bins).
- Stands: yes. `python/rheon/polars/_eval_intervals.py:846`, `:880` (`pl.col(c_scov).min()`), strata `:678`; defaults `eval.py:1508-1509`.
- Class: TASTE-COST (add `ssc_expected` / exact p) + DOC (say `ssc` is biased below nominal at small bins).
- Release: AFTER — the number is what it says (a minimum); nothing wrong is stated. Doc sentence can ride any doc batch.
- Outputs move: no (new column). State: none. Size S.
- Fix: emit `ssc_expected` = E[min of B binomial proportions] from the bin counts, or p = 1 − Π(1 − F_b(ssc)).
- Test: oracle scipy.stats.binom: exact E[min] at n=30/100/1000, bins 3/10, matches the review table (0.820, 0.595…).

### PY-05 — `corr.shrink` builds `(T,k,k)` arrays for Ledoit-Wolf moments
- Review: Medium; reproduced (153 MiB at T=2000,k=100; 1.18 s vs 0.43 s).
- Stands: yes. `python/rheon/corr.py:655` (`prod = d[:, :, None] * d[:, None, :]`). Unchanged since 2.1.0 → not a slowdown since 2.1.0.
- Class: PERF (memory O(Tk²) → O(k²); time 2.7-3.7x). No budget case covers it (Python).
- Release: AFTER — no wrong result; not a regression.
- Outputs move: to rounding (same alpha to ~12 digits). State: none. Size S.
- Fix: `π = (d²)ᵀ(d²)/T − S∘S`, `θ = (d³)ᵀd/T − diag(S)S`.
- Test: identity target alpha equals sklearn `covariance.LedoitWolf().shrinkage_` (already the oracle); constant-correlation target equal to the old form to 1e-12 on a seeded frame.

### PY-06 — `corr.nearest` returns the unit-diagonal iterate, indefinite by ~tol
- Review: Medium, after run Low-Medium; run: min eig −4e-9..−4e-4, Cholesky fails 50/50; the rescaled other iterate is singular by construction too (needs 1e-12 jitter).
- Stands: yes. `python/rheon/corr.py:370` (docstring), `:472-474` (comment, `out = y`).
- Class: BUG (small) + DOC: the docstring/comment claim a semidefinite unit-diagonal result cannot be had; `D^{-1/2} X_k D^{-1/2}` is one.
- Release: BEFORE (S) — a doc that misstates, and the fix is three lines; outputs move by O(tol).
- Outputs move: yes, O(tol). State: none. Size S.
- Fix: return `Z = D^{-1/2} X_k D^{-1/2}`; docstring says it is PSD and singular by construction (add jitter to factor).
- Test: `eigvalsh(Z).min() >= -1e-14`, diag == 1 exactly, Frobenius distance to input within tol of statsmodels `stats.correlation_tools.corr_nearest` on the same input; both a `tol=1e-8` and `tol=1e-4` case.

### PY-07 — `gram.solve(ridge=0)` on an exactly collinear system returns rounding-driven finite coefficients
- Review: Low → Medium after run (15.89/15.40/−14.90 vs −1.51/−2.00/2.51 on shuffled rows, no warning).
- Stands: yes. `python/rheon/gram.py:1920` (comment promising NaN), divisions around it; `:2875` (`solve_subsets` admits "rounding size").
- Class: BUG (silently arbitrary coefficients; comment and behaviour disagree). Small PRINCIPLE sub-question for Fable: min-norm or NaN.
- Release: BEFORE — wrong results with no word in a plausible case (a duplicated column).
- Outputs move: only for singular-to-rounding systems. State: none. Size S.
- Fix: drop eigenvalues below `d_max·k·eps` (the `vif` tolerance) → minimum-norm solution, continuous with ridge→0; or NaN per the comment.
- Test: exactly collinear → equals numpy `linalg.lstsq` / scipy `linalg.lstsq` min-norm (and row order does not change it); a near-collinear system just above the tolerance unchanged to the bit (both sides of the threshold).

### PY-08 — HLN factor under `half_life` at `W2²/W4`; helper documents Kish `W1²/W2`
- Review: Low; reproduced (gap < 1% of the variance at half-life 20).
- Stands: yes. `eval.py:4945` (`hln_ew_factor_expr(w2, w4, lags)`); helper `_eval_compare.py:344-347` (doc: "Kish n = w1²/w2").
- Class: DOC (the helper's arguments are the squared weights' sums, so its text misreads the call) + PRINCIPLE-light (exact factor needs `W3`).
- Release: doc sentence BEFORE (S, misstates); exact factor AFTER (<1%).
- Outputs move: doc no; exact factor yes, < 1%. State: none. Size S.
- Fix: say "Kish n of the squared weights, W2²/W4"; later the exact `1 − 2W3/(W1W2) + W2/W1²`.
- Test: (exact factor) simulation at half-life 20 and 200 (0.9711 / 0.9971); no library computes a decayed HLN — the definition is the oracle.

### PY-09 — `mean_seqtest`'s betting path is a Python per-row loop
- Review: Low; reproduced (1.0 M vs 12.6 M rows/s).
- Stands: yes. `python/rheon/polars/_eval_compare.py:979`, `:1051` (`for i in range(n_rows)`). PLAN 664 (dc3d8989d) moved GW and interval kernels out of Python loops, not this one.
- Class: PERF; not a slowdown since 2.1.0. No budget case.
- Release: AFTER.
- Outputs move: to ~4e-16. State: none. Size S-M.
- Fix: cumulative Polars expressions per key, or the native chunk the `cm_eb` path calls.
- Test: existing `mean_seqtest` tests plus equality to 1e-12 against the loop on a seeded frame.

### PY-10 — `sim.regimes` `truth_blocks["corr"]` described as the block's true correlation and as the innovations'
- Review: Low; reproduced.
- Stands: yes. `python/rheon/polars/sim.py:301` ("true correlation matrix"), `:362` (note: innovation), `:526-528` (`prev_row = zeros`).
- Class: DOC (decided: truth is the innovation correlation) + TASTE-COST (`corr_returns`, stationary start moves seeded output).
- Release: BEFORE for the one-line text fix (misstates); the rest AFTER.
- Outputs move: text no; stationary start yes (seeded frames). State: none. Size S.
- Fix: `:301` says "innovation correlation"; later `corr_returns` from `ρ·√((1−φi²)(1−φj²))/(1−φiφj)`.
- Test: a docstring-pin test; for `corr_returns`, sample correlation of a long seeded draw within MC error (numpy `corrcoef`).

### RUN-07 — a `6h` bandwidth is withheld when n ≤ 24h+4
- Review: Low; run.
- Stands: yes. `python/rheon/polars/eval.py:4347-4358` (`_ROWS_PER_LAG = 4`, `_few_rows = 4(lags+1)`); how-to `compare-two-models.md:22` already says groups need well over `4(lags+1)`.
- Class: DOC / constraint on PY-01/PY-02 (not a defect by itself: the gate is deliberate).
- Release: BEFORE only as part of the PY-01/02 batch (any new default or advice must sit inside the gate: `min(·, n/4 − 1)`).
- Outputs move: no. State: none. Size S.
- Fix: write the gate into the new resolved default/advice; the null reason names it.
- Test: both sides of the gate at lags=120: null at n=484, value at n=485 (already the measured edge).

### PERF-01 — default solve cadence lets the solve dominate a row at short half-lives
- Review: Medium; run in part (solve 60% / 77% of a row at hl 100, k 20 / 50; sparse schedule 2.5-4.3x faster).
- Stands: yes. `crates/rheon-core/src/lib.rs:1354` (`DEFAULT_SOLVE_SHARE = LN_2/50`), used `ewridge.rs:6123`, `ewridge/unread.rs:170`, `expectile.rs:2336`, plus robust/lasso/glm cadence. Present at 2.1.0 → not a slowdown since 2.1.0. Budget: none at a short half-life (PERF-05).
- Class: TASTE-COST (moves outputs within the staleness the default accepts; user's call). Options: (a) factor every 8th refresh + one refinement step (≈3k² vs k³/3; +<0.01 SE staleness; needs a guard and a state flag/counter → schema); (b) width-aware share. Overlaps CEN-04 (another triager's area: `half_life=inf` solves every row).
- Release: AFTER — a cost, not a wrong result; outputs move (not bits) so it needs the yardstick.
- Outputs move: yes (small). State: (a) yes (schema 74 unreleased: fixture regen OK). Size M-L.
- Test: staleness vs every-row fit ≤ 0.12 SE at k/H = 20/100, 50/1000 (both sides of the guard: refinement residual falling vs not); oracle crate::oracle (faer LU) for the every-row fit.

### PERF-02 — under `own_rows` each target recomputes the Gram's deviations and mean
- Review: Medium; derived (10-13 ns per target saved at k=20; 15-20% of a ten-target row).
- Stands: yes. `crates/rheon-core/src/gaps.rs:197` (`Cross::learn`), `:248` (`advance`), `:1036` (`learn_per_row`); `ewcov.rs` `update_by`. Present at 2.1.0 (`gaps.rs:184`, `:994` there). gaps.rs changed since by a3f9bc44e (PLAN 665 compaction) — the x86 profiler should check whether that compaction is in the `ewridge_k5` (+10.4%) / `bank_ewridge_k5` (+8.7%) deltas; this finding itself is not a regression.
- Class: PERF, bit-identical. Budget: none (only `ewridge_gram_t10`, which is blocked).
- Release: AFTER.
- Outputs move: no (bit-identical by the struct's own invariant). State: none if `mj` still written. Size M.
- Test: existing `ewridge/tests.rs` `cross.mj[0] == gram mean` and chunk-invariance; add a per-row `ewridge_k20_t10` budget (PERF-05).

### PERF-03 — the stream steps the whole triangle every row; bit-identical held steps used only by the robust refit
- Review: Medium; derived (held: 52 → 32 ns a row at 21 coefficients).
- Stands: yes. `crates/rheon-core/src/ewcov.rs:149` (`rank_one_lower_rows`), `ewcov/held.rs:7` (`HELD_ROWS = 64`). Present at 2.1.0. Budget: `ewridge_k20`, `ewridge_k200` see instruction counts only.
- Class: PERF, bit-identical; not a slowdown since 2.1.0.
- Release: AFTER.
- Outputs move: no, if every save/snapshot/solve/split settles first. State: none. Size M.
- Test: bit-equality of outputs and saved bytes, held vs row-by-row, with a save inside a hold and at chunk ends (chunk invariance 1 vs 1000 chunks).

### PERF-04 — one `exp2` per row computed twice (stream and model) and again per check
- Review: Low; read.
- Stands: yes. `crates/rheon-core/src/clock.rs:70` (`Decay::factor`); `crates/rheon-polars/src/checks.rs:1161, 1174, 1187` (calibration ×3), `:1208`, `:1244`, `:1254`, `:1262`, `:1284`, `:1291`, `:1299`, `:1307`, `:1315`. Same call count at 2.1.0 (`checks.rs:909-1018`) → not a slowdown since 2.1.0. Narrow cases (`ewridge_k5` +10.4%, `pa`, `sgd`) are where it shows; a one-slot memo is a cheap bit-identical recovery the x86 profiler may want if it finds `exp2` in a profile.
- Class: PERF, bit-identical.
- Release: AFTER (unless the 2.1.0 profiling wants it as a recovery).
- Outputs move: no. State: none (16 bytes scratch). Size S.
- Test: bit-identical outputs on a regular and an irregular clock; budget `ewridge_k5` falls.

### PERF-05 — budgets miss the paths above; instruction counts blind to cache misses
- Review: Low; read.
- Stands: yes. `budgets.toml` (no `ewridge_k20_t10`, short-half-life, grid or rolling-quantile cases; no cache counters); `docs/PERFORMANCE.md`; MEM-02 (update) is a related example.
- Class: PERF (test infrastructure).
- Release: AFTER — but adding the cases before the release would let the 2.1.0 comparison see them only if a 2.1.0 baseline is measured too; not required.
- Outputs move: no. State: none. Size S-M.
- Fix: cases `ewridge_k20_t10` (per-row gaps), `ewridge_k20_hl5`/`h100`, `window_rolling_quantile_w10k`; callgrind `--cache-sim=yes` for the wide cases.
- Test: `scripts/budgets.py check` holds the new keys.

### PERF-06 — faer's x86 packing buffer 2×L3 per thread, never released
- Review: Low; read.
- Stands: yes. `Cargo.lock` `private-gemm-x86 0.1.22` (`:2886`); `crates/rheon-polars/src/pool.rs:411` (`available_parallelism`, one thread per logical core). Not since 2.1.0.
- Class: PERF (memory, Windows commit) / TASTE-COST (fewer default threads on Windows vs a doc note).
- Release: AFTER — no Windows many-core report; no output effect.
- Outputs move: no. State: none. Size S (doc) to M (pool cap).
- Fix: on Windows cap default threads so `threads·2·L3` stays under a share of the commit limit, or document it.
- Test: unit test of the cap arithmetic on synthetic L3 / commit figures, both sides of the bound.

<!-- from triage-c-part-run-brk-fac.md -->
## TRIAGE-C part: RUN-01..06, RUN-08..10, BRK-01..05, FAC-01..07

Read at rheon/main 2e11f3983 (read-only; no build, no run). v2.1.0 = 143eb1f23 = schema 72;
schemas 73 and 74 are unreleased; kept sets on main: v61..v73 in both crates.
`breaks/pit.rs`, `breaks/factor.rs`, `breaks/read.rs` do not exist at v2.1.0: every BRK/FAC
defect is in unreleased code (PLAN 596, commits 695482570, 334868eb9, e996bdae7, d1738324a), so
fixes there move no released number; outputs of v72 states loaded go on under the new
definition anyway (the 62nd/63rd exceptions already restart the factor).
In-flight overlap: 226834138 (on `integration`) adds tests to `breaks/pit_tests.rs` and mutants
toml entries for `t_as_normal`; BRK-03/BRK-05 touch `t_as_normal`'s callers/branches, so a BRK
worker must base on `integration` or rebase onto it after merge. glm-gate-fable: no overlap.
x86 profiling list: no RUN/BRK/FAC case is in it (no budget covers `emit_breaks`; CHANGELOG says
so) — BRK-03/FAC-06 are therefore unbudgeted per-row cost added since 2.1.0.

### RUN-01 — exactly determined first served fit under `half_life=inf`/`lam=1` with ridge>0
- Severity High; run (verifier + lead).
- Stands. `crates/rheon-core/src/ewridge.rs:3922` (`if n_eff < self.cfg.min_weight` — opens at
  equality) and `:2596-2606` (`plain_floor = k_total`, `w < plain_floor` withholds; `w == k_total`
  solves). Overlap: none in flight. Owner of the shared fix: EWR-01 (other triager).
- Class BUG (the gate's own statistic is infinite there in predictive form) — fix rides EWR-01's
  PRINCIPLE answer.
- Release BEFORE: 25-123 noise sd on the first served row of an expanding fit at defaults is a
  default clearly worse in ordinary use.
- Outputs move (first served row(s) withheld). No state. Size S on its own, M with EWR-01.
- Fix: whatever EWR-01 adopts must make the predictive inflation `edf/(n_kish - edf - 1)` infinite
  at `n_kish <= edf + 1`, so this row is withheld by the condition, not by a row count. Test:
  `half_life=inf`, ridge 0 / 1e-12 / 1e-6, k=1,5,10: first served row has `n_kish > edf + 1`;
  one row below withheld, one above served; served-row RMSE vs statsmodels OLS out-of-sample
  prediction SE (`get_prediction`) within its CI.

### RUN-02 — `sigma` folds the model's own floor regardless of the gates; `sigma_y` emitted while `pred_y` null
- Severity Medium; run.
- Stands, and is a recorded decision: `crates/rheon-polars/src/stream.rs:587-597`
  (`ungated_spread`, task 278 batch 17: "a gate withholds output only, so it must not move them");
  `crates/rheon-polars/src/stream/pre_row_sigma.rs:29-30`. Owner of the shared answer: STR-04
  (other triager; unbiased fold of warm-up errors) and EWR-01.
- Class PRINCIPLE (Fable high): should the spread weigh each warm-up residual by its predictive
  variance (STR-04's leverage-corrected estimator), or start at the served gate? The rule
  "gate moves no state" is principled; the fold's bias is the defect.
- Release AFTER unless STR-04 goes BEFORE (same code); reason: conservative (too wide), not
  look-ahead; HC0 meat 1.15-1.21 vs DIAGNOSTICS' 0.96-1.10 is a doc misstatement — fix the doc
  figure BEFORE (S).
- Outputs move (`sigma`, `zscore`, `se_coef*`, drift scale) if adopted; state: none new if the
  correction is read from the slot's leverage at fold time; S doc / M code.
- Fix: fold `e^2 / (1 + h_pred)` (STR-04). Test: Gaussian, `half_life=inf`, k=10: mean of
  `sigma^2` over rows 12..100 within MC error of 1 (true noise); HC0 against statsmodels
  `cov_type="HC0"` on the same rows.

### RUN-03 — two messages name the wrong cause
- Severity Low; run.
- Stands. (a) `crates/rheon-core/src/ewridge.rs:3922-3924`: below `min_weight` returns all-infinite
  inflation, which the stream reads as `above_max_error_inflation`
  (`crates/rheon-polars/src/stream/reasons.rs:22`). (b) `crates/rheon-polars/src/stream.rs:5600-5609`:
  support notice says "lower ridge below ..." even where `ridge=0` and the share is the jitter's.
- Class BUG (message/reason). Release BEFORE: a reason/message that misstates the cause; cheap.
- Outputs move: `withheld_reason` string on those rows only (existing code `below_min_weight`,
  no new code, no layout). Size S.
- Fix: (a) return a "not read" marker below the floor so the stream reports `below_min_weight`
  (or `not_identified` below `k_total`); (b) branch the notice on whether the user set a ridge;
  with jitter say "the columns are collinear; the solver's jitter set the split". Test: rows just
  below/at/above the floor give below_min_weight / (gate's own) / null; notice text with ridge=0
  vs ridge=1e-6 (`crates/rheon-polars/tests/notice_paths.rs`).

### RUN-04 — sequential `corrchange` 4-5x too liberal at small pair levels (not TIME-02)
- Severity Medium; run (cause not isolated).
- Stands: `crates/rheon-core/src/corrchange.rs:2020-2036` (`scale_dof`), `:2075-2130`
  (`sequential_stats`); corrchange.rs touched only by PLAN 700 caps since. Owner of the exact
  inflation: TIME-02/REG-04 (other triager).
- Lead for the cause (read): `scale_dof` takes `kurt` from the history itself; at T = 12-40 the
  sample kurtosis is bounded by ~T and biased low on t(4), so `nu` is too high and `infl` too
  small; second suspect: Fisher's `Var z = 1/(k-3)` at small `k` on heavy tails.
- Class BUG (stated level is not the level). Release BEFORE if the cause is found in a short
  probe; otherwise BEFORE as DOC (state the realised level at short histories in the builder
  docstring). Released model (in v2.1.0).
- Outputs move (`corrchange` flags/statistics). No state if `nu` is recomputed. Size M (probe +
  fix).
- Test: null MC, Gaussian and t(4), history 12/40/200, d=2 and 20: per-pair rejection within a
  binomial 99% band of nominal (both sides: history just below/above where the 4x appears);
  oracle: scipy.stats `t`/`norm` for the critical values; the pair-level rate itself is the
  check.

### RUN-05 — ridge-dominance notice never fires under `half_life=inf`
- Severity Low; run.
- Stands, by design: `crates/rheon-polars/src/stream.rs:826-841` (`NOTICE_SETTLED = 0.95`; "A
  stream without decay never settles (its fraction is NaN), so it is never judged", task 116 G),
  used at `:5570`. Owner of the root: EWR-02/GLM-02 (relative ridge).
- Class PRINCIPLE (Fable high): what is "settled" for an expanding fit — e.g. judge when the
  data share's own sampling spread is below its distance from 0.5 — no row count.
- Release AFTER if EWR-02 makes the ridge relative (then the notice is moot for scale); else
  BEFORE as part of EWR-02's batch. Outputs: warnings only. No state. Size S.
- Test: `half_life=inf`, feature sd 1e-4 (share ~0.01) warns once; sd 1 (share ~1) never warns.

### RUN-06 — `garch(dist="t")` that never starts costs ~20x a normal one
- Severity Medium (perf); run (not located).
- Stands: `crates/rheon-core/src/garch/series.rs:279-322` (`start` → full `fit` each try),
  `:330-360` (`settle`/`wait`: tries at each doubling of rows seen, review 584 M4-5);
  `garch/fit.rs`. In 2.1.0. Not in the x86 slower-than-2.1.0 list (no garch-t case). Owner of the
  gate that keeps it from starting: VOL-02 (other triager).
- Class PERF. Release AFTER: not a slowdown since 2.1.0; cost is bounded per doubling.
- Outputs: none. State: none. Size M (profile first: likely `ln Γ` terms per likelihood eval or
  the extra shape dimension's line search; hoist per-eval constants).
- Test: a budget case `garch_t_never_starts` (instructions) beside `garch` normal; fitted θ
  unchanged to the bit on a starting series.

### RUN-08 — forward `ewm_mean` default omits the row's own standing value; doc calls it the mirror
- Severity Low; run.
- Stands: `python/rheon/polars/ops.py:59`, `:167`, `:201`, `:622` ("the mirror"). Owner of
  semantics: WIN-03 (other triager); memory note "window operator semantics held to Polars'".
- Class DOC. Release BEFORE (S): a reader-facing docstring that misstates; semantics change, if
  any, AFTER with WIN-03.
- Outputs: none for the doc fix. Size S.
- Fix: say the forward window at `closed="right"` is `(t, t+w]` and on sparse ticks starts at
  the next row; give `closed="both"`/left for the held-value reading. Test: docstring example
  doctest on a 3-tick path showing both.

### RUN-09 — `half_space_trees` at default `limits` scores outliers below ordinary rows on z-scored features
- Severity Medium; run.
- Stands: `python/rheon/_spec_anomaly.py:~78-85` (`limits` default (0, 1), doc covers only the
  "all score the same" case); `crates/rheon-core/src/hst.rs`. In 2.1.0. Owner: TREE-08 (other
  triager).
- Class PRINCIPLE/TASTE (default): learn `limits` from the withheld first window (TREE-08) vs
  keep (0,1) and refuse/warn when the first window's range falls outside it.
- Release BEFORE (at least the warning + doc): a detector that ranks outliers below inliers at
  the default on ordinary standardized input is a default clearly worse in ordinary use.
- Outputs move only if the default changes (then `score` moves: CHANGELOG Moves). State: a
  learned-limits default adds 2k floats → layout change in 74 (unreleased: regen OK; v72/v73
  states keep their stored limits on load). Size S (warning) / M (learned limits).
- Test: z-scored Gaussian + 1% outliers at 6 sd: outlier median score > inlier median (default);
  features in (0,1) unchanged to the bit; oracle: river `HalfSpaceTrees` with explicit limits.

### RUN-10 — `kalman`: a run of null targets has no gap cap
- Severity Medium; run.
- Stands: `crates/rheon-core/src/kalman.rs:209-235` (noise charged once per observation as
  `q D^2`, `D` accumulated over null-target rows; `gap_cap` caps each row's `d`, not `D`), handled
  at `:3754`. Owner: TS-01 (other triager). Bears on SSP-05 (smoother reach).
- Class PRINCIPLE (Fable high, with TS-01): the charge's form (`q D` vs `q D^2`) on an irregular
  clock; and whether `gap_cap` bounds the accumulated `D`.
- Release AFTER with TS-01 (recorded design, task 211; documented); interim DOC BEFORE (S): say
  in `kalman`'s builder that a run of null targets is not capped.
- Outputs move if changed; state: none (D already stored). Size S doc / M with TS-01.
- Test: 25 and 50 null rows at half-life 50: information kept within MC error of `rls`'s
  `2^(-D/h)` (0.697/0.493); a gap below the cap unchanged to the bit.

### BRK-01 — `cusum_sq` read as N(0,1) but is a centred chi-square (heavy +, unreachable −)
- Severity Medium; run both builds, reproduced.
- Stands: `crates/rheon-core/src/breaks.rs:594-609` (`cusum_sq`), `:615-623` (`fourth_excess`);
  docs `docs/DIAGNOSTICS.md:38`, `:373`, `:558-562`; `docs/how-to/detect-a-break.md:20`. Unreleased
  code (PLAN 596). No in-flight overlap (226834138 is `t_as_normal` tests only).
- Class BUG (documented threshold's level is wrong both sides).
- Release BEFORE: unreleased code; the guide's "0.28%" misstates (7-14% of clean young streams
  flag on +3; a fall in noise undetectable at half-life 2). Cheapest before release.
- Outputs move (`cusum_sq` everywhere). No state (K' from existing S1, S2, beta*). Size S-M.
- Fix: `cusum_sq = Phi^-1(G_{K'}(K' Z2/S1))`, `K' = 2 S1^2/(r(beta*-1)S2)` (or Wilson-Hilferty);
  under a horizon read the same through the factor. Test: null MC per breaks_half_life 2/5/20/50
  and rows 1-5/5-20/20-150/300+: both tails' `>3` rate within band of 0.135% (allow the
  documented residual at hl<=5); `|.|>1.96` ~5%; oracle scipy.stats.chi2.cdf + norm.ppf for the
  transform at fixed (K', Z2/S1); sd x0.25 fall detected at hl=5.

### BRK-02 — normal score from the first row with a spread fails on a target on a grid
- Severity Low; run both builds.
- Stands: `crates/rheon-core/src/breaks.rs:390-397` (`studentized`: any `nu > 0`), `:428-491`.
  `SCALE_ROWS` gone. Unreleased.
- Class PRINCIPLE (Fable high; reopens PLAN 596's removal of the wait): a floor on the spread's
  Kish size expressed as a CV condition (`sqrt(2/nu) <= c`), not a row count — is it justified
  without knowing the data's resolution?
- Release AFTER: Low; first 5-20 scored rows on coarse targets only; continuous noise is better
  than before.
- Outputs move (first `z` / `cusum` rows later). No state. Size S.
- Test: integer-rounded target at 1 and 0.5 sd/tick: `|z|>3` in rows 1-5 within band; continuous
  t(3)/Laplace from nu=1 unchanged; oracle scipy.stats.t.

### BRK-03 — per-row incomplete beta + Phi^-1 where Hill's closed form (already in crate) costs a log and sqrt
- Severity Low; read, run.
- Stands: `crates/rheon-core/src/breaks.rs:390-397` → `breaks/pit.rs:71-126`; `breaks/read.rs:152-165`
  (`through_t`), `:194` (`hill`). Unreleased; overlap: 226834138 (`pit_tests.rs`, mutants toml).
- Class PERF: unbudgeted per-row cost added since 2.1.0 (CHANGELOG: 840-1,050 ns/row for
  `emit_breaks`; no budget case). Release BEFORE by the profiling rule only if a budget case
  covers `emit_breaks`; otherwise AFTER — recommend adding an `emit_breaks` budget case BEFORE so
  the cost is measured (memory: profile slowdowns before release).
- Outputs move ≤1.5e-10 relative where Hill is taken (states' fixtures regen in 74). Size S.
- Fix: `studentized` calls `through_t` (Hill for nu>=20 inside its region, exact elsewhere).
  Test: transform vs mpmath (`mpmath.betainc` + `mpmath.erfinv`) at 1.5e-10 on the Hill region,
  5e-16 elsewhere; both sides of nu=20 and of the region's edge.

### BRK-04 — Student's t at Kish size exact only at equal weights; docs say "exactly N(0,1) at every nu>0"
- Severity Low; run, reproduced.
- Stands: `crates/rheon-core/src/breaks/pit.rs:19`, `crates/rheon-core/src/breaks.rs:19`
  ("exactly `N(0, 1)` from the first row"), `:396` (`nu = v1^2/v2`). Unreleased.
- Class DOC. Release BEFORE (S): doc misstates; conservative, small.
- Fix: "exact at equal weights; conservative by up to ~0.7 point at 5% at breaks half-life <=5".
  Test: none new (doc); optionally pin size at hl=2 within band of 4.35%.

### BRK-05 — transform accuracy 4.4e-13 not held past the beta's side switch below nu=5e5 and in far-tail log branch
- Severity Low; run, reproduced.
- Stands: `crates/rheon-core/src/breaks/pit.rs:106-112`; `crates/rheon-core/src/special.rs:166-171`
  (`ln_x = ln df − 2 ln t − log1p(df/t²)`); `special/beta.rs` pair. (b) is unreleased, (a)
  older. Overlap: 226834138.
- Class BUG (numeric, tiny) + DOC. Release AFTER (no statistic moves; 1/9 of Hill's accepted
  error) — except (b), a one-line fix that can ride BRK-03's batch.
- Fix: (b) `ln_x = -log1p(t²/df)` where `t² < df`; (a) state bound `~nu·5e-17` below the cut, or
  DiDonato-Morris two-argument fraction. Test: vs mpmath 60 digits at nu 5e3/5e4/499,999 and
  5e5+ either side of the switch and of `t²=df`.

### FAC-01 — CUSUMs hold 6-7% under declared overlap: Bartlett taper bias in closed form; inverting it holds 4.4-5.0%
- Severity Medium; run both builds, reproduced.
- Stands: `crates/rheon-core/src/breaks/factor.rs:312-318` (`f = ratio / phi`), `:366` (`nu`);
  `crates/rheon-polars/src/spec/diagnostics.rs:~376-403` (`L = 2h`, clamp rewritten by PLAN 700).
  Unreleased. Shares cause with LIN-03/HSP-04 (other triagers).
- Class PRINCIPLE (Fable high): invert the taper (`f* = (3M − sqrt(9M² − 12M f̂ + 4))/2` for
  f̂>=1) vs a flat-top window vs leaving it; and on a clock M = rows in one bandwidth.
- Release BEFORE (unreleased code; documented sizes 4.6-6.9% would move; cheapest now) if Fable
  agrees; otherwise AFTER with a doc of the 6-7%.
- Outputs move (`cusum`, `cusum_sq`, `break_wald` under a horizon). No state. Size S.
- Test: MA(h−1) overlap cells 20/4/2, 200/4/2, 50/10/5, 200/20/10: `|cusum|>1.96` within band
  of 5%; f̂=1 identity; oracle: statsmodels `cov_hac`/`sandwich` Bartlett at the same lags for
  f̂, and the closed form checked on dense quadratic forms (numpy).

### FAC-02 — `break_wald` scales every coefficient by the intercept's factor; slope tests switched off
- Severity Medium; run both builds, lead's own run.
- Stands: `crates/rheon-core/src/breaks.rs:1547-` (`wald_in(.., long_run)`, one scalar);
  `crates/rheon-polars/src/checks.rs:~813-818`. Older (scalar at 47f0246), made worse since
  (5.8% vs 40.5% detection). The scalar form is in 2.1.0; the factor's form is unreleased.
- Class PRINCIPLE (Fable high): per-coefficient factor (channel per tested feature, `D^½VD^½`)
  vs full sandwich middle from `emit_robust_se` vs scalar + doc.
- Release BEFORE: the declared horizon makes a slope break of 0.5 sd go from 99.8% to 3.4%
  found — the option does the opposite of what its text leads users to; at minimum a DOC BEFORE
  saying "do not declare the horizon for a slope-only break test on a non-persistent feature".
- Outputs move (`break_wald` under a horizon). State: +8(L+8) bytes per tested feature → layout
  change in unreleased 74: fold into 74 and regen, or 75; v72/v73 loaders already restart the
  factor so no new exception. Size M.
- Test: white vs AR(0.9) feature, k=1,2, horizon declared: size within band of 5% each; slope
  break d=0.5 detected ≥ undeclared k=1 test's power at equal size; oracle: statsmodels OLS
  `cov_type="HAC"` per-coefficient Wald on the twin windows.

### FAC-03 — same defect as HSP-01 (state saved before clocked horizon refused as "damaged")
- Pointer only: see HSP-01 in the main triage.

### FAC-04 — implicit row gate: fields present but never pass for ~2L rows; `nu` 3-4x low there
- Severity Low; run both builds.
- Stands: `crates/rheon-core/src/breaks/factor.rs:366`; `CHANGELOG.md:58-59` ("no row-count gate");
  `docs/DIAGNOSTICS.md:~469-471`. Unreleased (presence from row 6); blindness older.
- Class DOC (remedies tried by the reviewer are not ready; any remedy is PRINCIPLE later).
- Release BEFORE as DOC (S): the guide says "reads as little evidence"; state it in rows of `L`
  ("nothing passes for ~2L rows, <1% to ~4L, 5% from ~8L; again after a reset or an old state's
  load"). No code.

### FAC-05 — factor sums carry w^5..w^6; null above ~1e50, silently wrong below ~1e-50
- Severity Low; run both builds.
- Stands: `crates/rheon-core/src/breaks/factor.rs:262-278` (`ww*ww`, `w3*ww`), `:300-302`,
  `:333-356`. New since 334868e (unreleased).
- Class BUG (scale invariance; the low side returns wrong numbers silently).
- Release BEFORE (unreleased; silent wrong output; cheap now): S-M.
- Fix: fold `w / w_ref` with `w_ref` the group's first positive weight (one f64 per group →
  layout change inside unreleased 74: regen) — or, no state: null the read where any sum is
  subnormal. Test: weights scaled by 1e-80, 1e-50, 1, 1e50, 1e70: fields equal to c=1 within
  1e-10 (both sides of each threshold).

### FAC-06 — reads do more work than needed: Wald map uses incomplete beta at k=1,2; factor formed three times a row
- Severity Low; read.
- Stands: `crates/rheon-core/src/breaks/read.rs:378-405` (`wald_on_chi2`), `breaks.rs:544,561,606`
  (`factor_of` per statistic → `factor::read`), `factor.rs:321-366`. Unreleased.
- Class PERF (unbudgeted cost since 2.1.0; same note as BRK-03). Release AFTER unless an
  `emit_breaks` budget case shows it; ride BRK-03's batch if done.
- Fix: k=2 `nu·log1p(w/nu)`; k=1 `through_t(sqrt w, nu)^2`; compute group part once per row;
  two-slot cache. Outputs move in last digits. Test: vs scipy.stats.f.sf / chi2.isf at k=1,2.

### FAC-07 — five statements about the factor not borne out
- Severity Low; read, run.
- Stands: (1) `crates/rheon-core/src/breaks.rs:~60-100` module doc still `P1_l`/`G1` fallback;
  (2) `CHANGELOG.md:55`, `docs/DIAGNOSTICS.md:~465`, `factor.rs:20-22` "(0, L+1]" (is
  `(0,(L+1)/phi]`); (3) `CHANGELOG.md:82-83` single row at 1,000 spreads (contradicted by
  `CHANGELOG.md:199-200` and DIAGNOSTICS:289); (4) `python/rheon/spec.py:1289-1296` missing
  level term and old sizes; (5) `CHANGELOG.md:68` 5.4% → ~6.1-6.3%.
- Class DOC. Release BEFORE (S): unreleased CHANGELOG and a public docstring misstate.
- Fix: correct the five; spec.py docstring is pinned by tests (docstring-pass rule) — update the
  pin. Test: `tests/test_no_plan_references.py` and docstring pins pass.

<!-- from triage-c-part-hsp-ssp-mem.md -->
## TRIAGE-C part: HSP-02..09, SSP-01..09, MEM-01..03, INV-02/03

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
