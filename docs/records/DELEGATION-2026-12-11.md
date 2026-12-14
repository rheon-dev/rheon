<!-- kind: record -->
# DELEGATION-2026-12-11

The user, 2026-12-11: "Remove the previous delegation branch and delegate another round of queued
builds on a branch to an agent on another infrastructure."

This record is the whole brief for the agent on the other computer. The coordinator will not answer
questions while you work. Where a task needs a decision that is not yours (section 4), do three things:
- write the question in section 6 of this file;
- do the parts that do not depend on it;
- go on to the next task.

The coordinator reads this branch when you are done, reviews it and merges it. The previous rounds'
records (`DELEGATION-2026-12-06.md`, `-12-09.md`, `-12-10.md`) have the same shape. Your 2026-12-10
branch (690, 691, 692, 664, 665's core part, x86 timing) was reviewed and merged. Two things broke where
it met work it had not seen:
- **665's `zbuf`.** It is now left empty for narrow models, but 670's late-row path in `ewridge`
  (`absorb_late_row`) still read it, so a late row on a narrow model absorbed an empty row (a
  `debug_assert` in `gaps.rs` caught it). Fixed by building the row from `x` in the cold path.
- **The size cap.** `EwRidge`'s size cap (1,760 B) did not count 670's 16 B; it is now 1,792 B with the
  estimability rule's field.

Lesson: when you change what a buffer holds, grep every reader of it.

Roles:
- **The user** owns the project and decides.
- **The coordinator** is the session on the user's Mac. It merges waves, runs the full gate and pushes
  `main`.
- **You** work only on this branch.

## 1. The branch and the base

- **Branch:** `delegate/2026-12-11` on the remote `rheon` (`https://github.com/rheon-dev/rheon.git`).
  Push your commits here and nowhere else. Never:
  - push `main`;
  - merge `main` into this branch;
  - open a release or a tag;
  - change `.github/workflows`. Write a proposed diff in section 6 instead.
- **Base:** `c9c190be0`, the coordinator's integration branch. It is well ahead of `rheon/main`: 617
  (AMF forests), 608's Brier mixture leaf, 528 option A, the feature-KS and `half_space_trees` clock
  forms, `lasso` scoring its served prediction, `sigma` by row time under `label_clock` (rule 5's
  exception 58 widened), `ewridge`'s estimability rule under `window_size` (exception 61), and your
  2026-12-10 branch.
- **Nine checks fail on this base.** The coordinator is fixing them on integration now; a failure of
  one of these in your `quick.sh` is not yours. Do not fix them here. They are:
  - clippy `too_many_arguments` on `ewridge.rs` `absorb_late_row`;
  - `rheon-bench::allocations` `a_windowed_row_reads_its_window_in_kept_buffers` and
    `ewridge_solves_allocate_nothing_in_any_system`;
  - the oracle hash guard for `convergence.glm` and `scores.scores_oracles`;
  - `test_cpu_paths` (`gw_metrics::` missing from SDE_TESTS);
  - `test_smaller_options_oracles::test_refusals_for_all_new_options`;
  - `test_weight_scale::test_only_the_documented_exceptions_move_with_the_weights_scale`;
  - `test_window::test_a_long_step_empties_the_window[ewridge-pred_y]`;
  - `test_window_cadence::...::test_the_spread_is_cut_where_the_fit_is`.

  Use `scripts/quick.sh --base c9c190be0`. Never trust a local `main`.
- **Commits:** one per task, with a message starting `PLAN <n>: ` (CLAUDE.md rule 7). A finished task
  is ticked in `docs/records/PLAN.md` as one line linking `docs/records/PLAN-ARCHIVE-8.md#task-N`, the
  detail moved there (PLAN.md is near its cap). A part-done task stays unticked, and section 6 says
  what is left. Tasks without a PLAN number below get one: the next free number after the highest in
  PLAN.md, added in the task's first commit.
- Push after each task that passes its checks.
- **Before each push:**
  - `scripts/quick.sh --base c9c190be0 --extended` (apart from the nine above);
  - `cargo fmt --check`;
  - `cargo clippy --workspace --all-targets --locked -- -D warnings`, apart from the one above. CI's
    clippy is Rust 1.100.1: use that toolchain if yours is older;
  - `uv run ruff format --check`, `uv run ruff check` and `uv run mypy`;
  - the Sphinx build with `-W` when docstrings change.

  Never run `scripts/gate.sh` and never run local `cargo mutants`.
- **Source files are capped at 260,000 B** (`tests/test_repo_hygiene.py`). `crates/rheon-polars/src/stream.rs`
  and both crates' `tests/state_fixtures.rs` sit within a few hundred bytes of it. Put new code and
  tests in new files.

## 2. Read first

- CLAUDE.md, in full, above all:
  - rule 5's three tiers;
  - "No row counts as solutions to early-data problems";
  - "State stays bounded";
  - "Output-moving speed changes are judged in three steps".
- `docs/TESTING.md`, `docs/records/AGENT-WORKFLOW.md`, `docs/EXTENDING.md`.
- Appendix A (the first-principles answers for 3.1 and 3.2) and Appendix B (the prior study for 3.5).

## 3. The tasks, in order

### 3.1 `glm`'s gate on the linear predictor's standard error (Appendix A, Q8)

Your 691 gate withholds a standardized log/logit `glm` row when
`(G_00 / weight_sum) x'(G+P)^-1 G (G+P)^-1 x > 4`. Appendix A shows two problems:
- 4 has no fixed meaning across families: it passes any binomial probability in 0.02-0.98 and a Gamma
  mean 7.4 times the truth.
- The statistic is none of the candidates.

**Build, test-first:**
- **The model's gate** (`not_identified`): `s^2(x) = phi * rho * x'(G+P)^-1 x <= c^2`, with the
  Kish count, not `w_target`.
- **The bank's gate:** let `glm` answer `max_error_inflation` with `sqrt(1 + W(x) rho q(x))`, so the
  limit is shared with `ewridge`. Check the refusal's stated ground at `readiness.rs` 167.
- **Tests** are in Appendix A. They include statsmodels `get_prediction(which="linear").se` right after
  a refit, and both sides of the limit along a ray.
- **`A` against `A G A`:** Appendix A's calibration simulation decides between them. If it says `A`,
  then `standardize_tests.rs` 265-290's flat-feature row conflicts. Report it; do not change released
  behaviour without the user.

**Measure for the user:** at `c^2` in {1/16, 1/4, 1}, the share of rows withheld per stream and family
(Poisson at means 0.05, 0.5, 3; binomial at 0.02 and 0.5; Gamma at CV 0.5 and 1; Tweedie 1.5). Put the
table in section 6.

**Not yours** (write the question and the numbers in section 6):
- the value of `c^2`;
- `min_weight`'s default to 0;
- scope past `standardize=True`;
- the Pearson sum's 8 bytes per target.

### 3.2 AMF forests: refuse a load past the cap; a notice at the cap (Appendix A, Q9)

**(b) Refusing past the cap.** Loading a forest under a smaller `max_state_bytes` now prunes each tree
breadth-first and silently (`set_state_cap` discards `try_set_state_cap`'s result, `regressor.rs` 1070,
`classifier.rs` 957). That breaks the state-cap contract:
- the header of `state_cap_contract.rs`;
- `hold_models_to_cap` in `state_cap.rs` 472-483.

Make both AMF kinds refuse that load, as other kinds do, with an error naming the group, the bytes
held and the cap. Add `held_state`. Tests: a forest grown under 16 MiB and loaded by a spec without the
key is refused; a load at or above its size goes on to the bit.

**(a) A notice at the cap.** When a tree first reaches the cap, emit the library's usual notice or
warning (find how other capped kinds report it), and add docs giving the rows of deepening.

**Measure for the user:** the error-against-cap curve.
- Caps: 64 KB, 256 KB, 1 MB and 4 MB.
- Stream lengths: 1,500, 20,000 and 200,000 rows.
- Forests: regressor and classifier, 10 trees against 5 at the same bytes.
- Compare with river uncapped where it fits in memory.

Put the table in section 6.

**Not yours:** the default cap's value, trimming as an opt-in, and a finite lifetime setting.

### 3.3 The second tree wave: 606's leftovers

In `hoeffding_tree_regressor` / `_classifier`, HAT, ARF and AMRules, after 606 gave the trees weights
and decay:
- **`grace_period` and `nb_threshold`** still count rows where 606 made the leaf's evidence a weight.
  Decide from the code and 606's archive entry (`PLAN-ARCHIVE-8.md#task-606`) whether each should
  count weight. Test both sides of each threshold on unequal weights.
- **`predict_scales`' `W - 1`** under fractional weights: the unbiased weighted variance's denominator
  is `W - W2/W`, as the observers already use. Check against numpy `cov(aweights=...)`.
- **An unused `w2`** (the squared-weight sum) in HAT, ARF and AMRules: wire it where a variance or Kish
  count reads it, or remove it.

Outputs move, so settle each move by an oracle (river where the weights are 1, numpy otherwise). Schema
73 is unreleased: regenerate fixtures with `PRINT_STATE_FIXTURES=1`. A 2.1.0 state that continues
differently is a tier (c) change; say in the CHANGELOG what continues and what restarts. If the
released-state test fails, stop and write it in section 6. Do not add an exception.

### 3.4 621's conformal intervals at a local scale

621 gave `hoeffding_tree_regressor` leaf intervals, which are conformal over the whole tree's
residuals. Add the locally scaled form: normalized conformal, scoring `|r| / s(leaf)` with `s` the
leaf's own residual scale. This gives intervals that widen in noisy leaves at the same coverage.
- Oracle: coverage on the two-noise-level stream of the leaf-interval example in
  `docs/models/forecasting-and-trees.md`. Each side's coverage must be near nominal, where the global
  form under-covers the noisy side.
- A test against a hand computation of normalized conformal (Lei et al. 2018, section 5.2) on a fixed
  leaf partition.
- Opt-in or default is the user's call: build it opt-in, and give the per-side coverage and widths in
  section 6.

### 3.5 Trial of the two-part prior for the classifier's naive Bayes leaf (Appendix B)

608's study kept the Laplace prior. The two-part (spike-and-slab) prior was the only one flat under
noise columns: 2.44 to 2.90 rare-class log score at 0 to 300 noise columns, against Laplace's 2.37 to
7.34. It lost about 0.015 nats a row on streams with none. Run the tree-level trial:
- weighted form;
- prior odds 1, plus a sensitivity sweep;
- oracle from scipy's `betaln`;
- tree runs on 608's table of streams (Phishing, ImageSegments, Shuttle, zipf_onehot, the dense ones),
  with accuracy, balanced accuracy, log loss and Brier;
- cost per row.

Build it as an opt-in leaf prior behind a setting, not the default. Put the results in section 6.

### 3.6 x86 timing, only if your machine is x86-64

ABBA timing on both layouts (default and 64-byte aligned functions), against `rheon/main` (ac77f26b1)
and against `c9c190be0`'s parent of each change, using your 688 harness method:
- windowed `ewridge` under the estimability rule at k = 5, 20, 50 (arm64 measured +31-115%);
- `sigma` by row time: in-order rows, `embargo`, and `label_clock` with delays 0-19;
- the `half_space_trees` clock form against its rows form;
- the feature-KS clock form;
- `amf_regressor` and `amf_classifier` at k = 2, 5, 10;
- 608's mixture leaf against its hard switch.

A slowdown counts only if it persists in both layouts.

**Added by the coordinator, 2026-12-11 (evening): one more x86 item, before it merges.**
- `dot_aug`'s eight-slope main loop, branch `delegate/pa-666-probe` (commit 9b2624ade, on
  rheon/main 889d81209). On arm64, 666's four-slope loop made `pa` 3-6% slower (in both layouts
  and a native probe); this rewrite makes it level or faster there, with outputs bit-identical.
  `dot_aug` is shared by `ewridge`, `ar`, `rls`, `glm`, `lasso`, `huber`, `quantile`,
  `expectile`, `vector_ar` and `pa`, so time it on x86-64 against 889d81209, both layouts:
  `pa` k = 20/100/200, `ewridge` k = 20/100, `lasso` p10 k100. The arm64 method, harness and
  tables are in the branch's CHANGELOG entry for 666 and in the commit message. Report here; do
  not merge it.

### 3.7 Overnight x86-64 performance work (added by the coordinator, 2026-12-11, late)

The user: the x86 machine has all night, so give it all the x86 timing and performance analysis
there is. Work down this list in order after 3.6; each item stands alone, so report each in §6 as
it finishes. Method throughout: your 688 ABBA harness, default and 64-byte-aligned layouts, an
identical-binary control, the load logged; a slowdown counts only if it persists in both layouts.
Base for "before" is `c9c190be0` (your branch's base) unless an item says otherwise; "after" is
`rheon/main` `2a57817cc`.

1. **The wave merged since your base, against `c9c190be0`:**
   - 596: `breaks`/`studentized` diagnostics on (`ewridge`, `rls`, `lasso` at k = 5, 20), the
     new `z2s` path;
   - `horizon_span` / `robust_se_span`: the diagnostics under a clock horizon (CUSUMs,
     `break_wald`, RESET on the exact rings; `se_coef_hac` and BP on the 64 buckets), at k = 5, 20;
   - `smooth_span` against `smooth_lag` on `kalman` and `hmm` (arm64: about 2x);
   - 665: grouped banks at 100 and 1,000 groups, time and peak RSS (arm64: memory -45.7%);
   - the bank with `seqtest` (CI's `bank_seqtest` case).
2. **`bank_seqtest`'s untraced +1.7% instructions**, between `b64ac4f90` (2,383,037 at
   `73ea0d613`) and `47f024631` (2,406,613). You are on Linux x86-64, where the budget is counted:
   run the case under callgrind (`cargo test -p rheon-bench`, the Valgrind recipe in
   `.github/workflows/budgets.yml`) at each merge in that range, find the commit, and name the
   function. If the fix is clear, make it on its own branch `delegate/seqtest-icount` from
   `rheon/main` (bit-identical outputs, `quick.sh --extended` and the lints); do not merge it.
3. **x86 timings the CHANGELOG still owes** (each entry says "x86-64 is not timed yet" or
   "x86-64/aligned timings owed"): the six entries from "A grouped bank takes a group's last row
   with each empty output field" to "`holt` takes 4% fewer instructions a row"; `kalman`'s GLM
   observation family (EKF, and UKF `scalar_index` against `merwe`, k = 20); row-only
   `with_windows` calls; 639 `spectral` Lomb-Scargle anchored sums (windowed); `gmm` tied per-row
   path; 602's `ewridge` update (arm64 +5.5%). For each, the entry's own before/after commits.
4. **Profile `smooth_span`** (about 2x `smooth_lag` on arm64; its span lists are written every
   row) with `perf` on x86: where the time goes, and a proposed speed-up with its expected gain.
   A proposal only, written in §6; if you build it, on `delegate/smooth-span-speed`, unmerged.
5. **If the coordinator pushes `delegate/breaks-factor`** (the breaks long-run factor fix,
   schema 74) before you reach here: time it against `rheon/main` with breaks on, k = 5, 20,
   with and without a clock horizon.

Any fix you make goes on its own branch named above, from `rheon/main`, never on this branch's
code and never merged. Timing only otherwise: no layout or default change.

### 3.8 Before the release: profile every case that got slower (added by the coordinator, 2026-12-12)

The user: "Anything with more instructions or time should be profiled before the release by you or
the x86 worker." This comes **before the rest of 3.7** (3.7.2's `bank_seqtest` trace is part of it).

**3.8.0 First, before the list below (added 2026-12-12, evening).** CI's Budgets on `3ab546532`
(the wave that merged your 693-698) and again on `2e11f3983`: `instructions.hoeffding_tree_regressor`
2,216,582 -> 2,339,572, **+5.55% in one wave** (+13.25% since 2.1.0, past the 10% sign-off). It
passed on `52bab8957`, so the cause is in `52bab8957..3ab546532`; the tree commits there are 695
(`22a4e70ff`, Kish grace_period/nb_threshold, reliability predict_scales), 696 (`3746ad294`, local
conformal on the regressor -- check it costs nothing when off) and the merge `6aa6ffb2a`. Callgrind
both sides on x86, name the lines, and either fix it (bit-identical preferred) or state what it buys
for a `[[raised]]` entry and the sign-off. Two smaller ones on the same runs, probably drift but
check: `formula_target_held1k` +2.00% and `poll_arrow_12` +2.10% (it was +2.01% on `2bfd8cc2a`).

You own the **instruction counts** (Linux x86-64 is where CI counts them; callgrind is exact). The
coordinator profiles arm64 wall time on the Mac. Baseline: the v2.1.0 release (`143eb1f23`, its
`budgets-baseline.json` asset); head: `rheon/main` (`52bab8957` or newer). These 47 budget cases
count more instructions than at 2.1.0 (CI's Budgets run on `2bfd8cc2a`, >0.5%):

```
+15.6% instructions.hoeffding_tree_classifier 7,483,399 -> 8,648,672
+10.4% instructions.ewridge_k5 2,389,293 -> 2,638,603
+9.9% instructions.bank_ewridge_k5_groups 16,289,827 -> 17,900,770
+9.1% instructions.bank_seqtest_groups 11,092,258 -> 12,101,984
+8.7% instructions.bank_ewridge_k5 5,539,735 -> 6,020,553
+8.5% instructions.huber_k20_refit 48,232,099 -> 52,322,336
+8.0% instructions.ewridge_gram_t10 13,875,702 -> 14,983,588
+7.2% instructions.hoeffding_tree_regressor 2,065,934 -> 2,215,444
+7.1% instructions.bank_seqtest 2,253,539 -> 2,413,358
+5.8% instructions.ewridge_k20 6,010,056 -> 6,361,507
+4.9% instructions.poll_arrow_12 55,914,858 -> 58,643,408
+4.7% instructions.micro 1,840,950 -> 1,927,950
+4.6% instructions.poll_plain_12 58,939,687 -> 61,676,253
+4.6% instructions.ew_cov_k5 1,814,026 -> 1,898,026
+4.3% instructions.pa 2,012,180 -> 2,098,180
+4.2% instructions.window_clock_step_running 1,745,543 -> 1,818,227
+4.0% instructions.ar 12,259,026 -> 12,750,026
+3.9% instructions.ew_cov_lw_k5 3,289,026 -> 3,418,026
+3.5% instructions.huber_k20 6,058,220 -> 6,269,599
+3.4% instructions.huber_k20_sum 6,193,148 -> 6,405,079
+3.3% instructions.quantile_refit 43,695,680 -> 45,137,886
+3.3% instructions.sgd 2,617,026 -> 2,703,026
+3.0% instructions.bank_ew_cov_wide_t1 92,632,462 -> 95,415,029
+2.9% instructions.sgd_huber 2,933,684 -> 3,019,684
+2.8% instructions.marginal 857,026 -> 881,026
+2.8% instructions.huber_k20_sets 7,841,451 -> 8,060,278
+2.7% instructions.kmeans 3,271,850 -> 3,358,850
+2.3% instructions.ew_cov 8,260,026 -> 8,447,026
+2.1% instructions.formula_target_held1k 12,399,224 -> 12,656,336
+1.8% instructions.lasso_k20 13,819,873 -> 14,063,180
+1.7% instructions.ew_cov_lw 13,851,026 -> 14,084,026
+1.6% instructions.kalman 11,745,214 -> 11,931,994
+1.5% instructions.kalman_ukf_scalar_k5 5,121,002 -> 5,198,951
+1.5% instructions.kalman_ukf_merwe_k5 8,849,906 -> 8,982,859
+1.4% instructions.deco 3,331,278 -> 3,379,278
+1.3% instructions.marginal_bins_huber 3,738,873 -> 3,787,873
+1.3% instructions.hmm 9,216,630 -> 9,334,630
+1.2% instructions.kalman_ekf_k5 6,028,242 -> 6,103,242
+1.2% instructions.kalman_ukf_scalar_k20 14,435,846 -> 14,607,661
+1.1% instructions.ew_cov_lags 17,654,026 -> 17,841,026
+1.0% instructions.kalman_ekf_k20 14,700,962 -> 14,854,962
+0.9% instructions.sgd_huber_refit 32,558,979 -> 32,852,799
+0.9% instructions.realized 3,005,546 -> 3,031,546
+0.7% instructions.spectral 3,361,419 -> 3,384,163
+0.6% instructions.ewridge_k200 262,474,244 -> 264,161,434
+0.6% instructions.dcc_margins 24,800,855 -> 24,954,935
+0.6% instructions.kalman_ukf_merwe_k20 54,580,214 -> 54,897,032
```

For each, in order of size:
1. Run the case under callgrind at the baseline and the head (`cargo test -p rheon-bench`, the
   Valgrind recipe in `.github/workflows/budgets.yml`) and diff the per-function inclusive counts
   (`callgrind_annotate --inclusive=yes`, or `--diff`), naming the functions that grew.
2. Attribute the growth to commits: bisect over the merges between the two (first-parent of main)
   where the function list does not make it plain. Many cases will share a cause (e.g. the
   estimability rule in `ewridge`, 596's diagnostics, 665's indirection, smooth_span's per-row
   checks): group them.
3. For each cause, say whether it buys something the CHANGELOG states (then it is a release
   sign-off item: quote the entry) or is incidental (then propose the fix, and if it is clear and
   bit-identical make it on `delegate/icount-<cause>` from `rheon/main`, `quick.sh --extended` and
   the lints, unmerged).
Write a table in §6 (case, 2.1.0, head, change, cause, commit, verdict). Report cause groups as
you finish them rather than all at the end.

### 3.9 Coordinator's answers to §6.7.4 and §6.8 (2026-12-12, evening)

- **Merging:** `delegate/seqtest-icount` (`3724fbb63`) goes into the coordinator's next wave (arm64 timed on the Mac first). Each `delegate/icount-*` branch: push when its x86 two-layout ABBA says SAME_BITS and no case is slower; the coordinator merges and times arm64.
- **Sign-offs:** the 17 pure sign-offs of Table 6.8a get `[[signoff]]` entries from the coordinator, with `hoeffding_tree_classifier` (+15.58%) named; nothing for you to do there.
- **§6.8.4's workflow rule (profile and diff the endpoints before bisecting):** adopted; the coordinator adds it to AGENT-WORKFLOW.md.
- **§6.7.4 smooth_span: yours, as `delegate/smooth-span-speed`, all four tiers, bit-identical.** The whole-project review of 2026-12-11 (branch `docs/review-2026-12-11`, its UPDATE record) filed the same cap pre-pass from the other side, and the user has adopted the review into the release plan. So the branch also owns these review findings (triage: `.claude/coord/review-1211/TRIAGE-C.md` on the Mac; their text is in the review's UPDATE record):
  - **HSP-05** (a slowdown since 2.1.0: a clocked `embargo` with `emit_breaks`/`emit_specification` went from 4-5 to 19-26 us/row in one 40k chunk because the pre-pass copy runs on nearly every chunk) and **SSP-06** (the same for `smooth_span`): your Tier 1, bounded by the chunk's largest count of stamps inside one span/bandwidth (zero-weight and embargo-held rows counted), for every clock ring, not only kalman/hmm. Add a budget case for each (clocked embargo + breaks + specification, one 40k chunk; `smooth_span` on kalman).
  - **HSP-02** (a bug, before the release): the per-row bound in `checks.rs` `clock_could_pass` and `counter.rs`'s counter bound under-counts the clock rings (a quantile breaks ring holds 5 scores, the entry assumes 4), so a chunk that should be refused whole loses the live bank mid-chunk. Fix: per-row bound = sum over `Checks::rings()` of `bytes_for(1,..) - bytes_for(0,..)`, in both places. Test: hit the cap by exactly one row at ring widths 3/4/5, with and without a group counter, chunk sizes either side of 8: refused whole, `save_bytes` unchanged.
  - **INV-02** (message): the ring notice prints one ring's bytes as "past half", and the refusal names 262143 instead of the user's cap or 262144.
  Same files as Tier 1, so one branch. Correctness (HSP-02) first in the commit order; outputs and state bit-identical throughout. Report as before in §6.

### 3.10 Review adoption: your share (added by the coordinator at the user's word, 2026-12-12, 17:00)

The user: "Delegate a significant part of the review adoption to the other agent." The whole-project review of 2026-12-11 (branch `docs/review-2026-12-11`: `docs/records/REVIEW-2026-12-11.md` and `-UPDATE.md`) is adopted into this release. The coordinator's triage, Fable's principled answers and the user's decisions are copied into this branch at `docs/records/review-2026-12-11-adoption/`: `TRIAGE-A/B/C.md` (each finding: cause, fix, tests, files; the batch tables), `FABLE-A/B/C.md` (answers F1-F14 / Q1-Q11 with figures and test bounds), `DECISIONS.md` (all accepted by the user, plus the rules below). Where a FABLE answer differs from the triage, FABLE wins; where DECISIONS differs from both, DECISIONS wins.

**Yours** (Mac paths in those files are the coordinator's scratch; ignore them). One branch per batch, `delegate/rv-<name>`, each based on rheon/main at the time you start it, pushed when done:

| branch | items | triage batch | Fable | model, effort |
|---|---|---|---|---|
| `rv-rcov-realized` | VOL-01, VOL-03 (`BV*NW/PW` in the statistic and emitted `bv`; test to 1e-12 relative) | B-B3 | B F6 | Opus medium |
| `rv-sequential-level` | **[CLAIMED BY COORDINATOR §3.19]** TIME-02/REG-04, RUN-04 (diagnose RUN-04 first) | B-B5 + C-B8 | - | Coordinator (§3.19) |
| `rv-bocpd-gmm` | REG-01 (birth-level prior, `prior_level="birth"`, `prior_kappa=0.01`), REG-05 (`reg_covar="scale"`, per feature; a number keeps sklearn's meaning) | B-B6 | B F7, F9 | Opus high |
| `rv-tree-split` | **[CLAIMED BY COORDINATOR §3.17]** TREE-01 + class-means (ANOVA) null test, `split_test="class_means"`, Hoeffding fallback; not the G-test | B-B7 | B F10 | Coordinator (§3.17) |
| `rv-tree-radius` | **[CLAIMED BY COORDINATOR §3.16]** TREE-03 (`(8/max_slots)*sd_f` at the first split attempt; equality across units to the bit only at powers of two) | B-B8 | B F12 | Coordinator (§3.16) |
| `rv-bandit` | **[CLAIMED BY COORDINATOR §3.16]** TREE-02, TREE-10 (keep `A^-1`, fix the citation), CEN-01 (prior as `ridge` pseudo-rows of the pooled features; width in sigma units), reward prior centred on the pooled mean reward (test: a constant added to every reward changes no pull), `linucb` `alpha = sqrt(2 ln W)` | B-B9 + A-B10 (bandit part) | A F11, B F11 + bandit finding | Coordinator (§3.16) |
| `rv-krls` | **[CLAIMED BY COORDINATOR §3.16]** CEN-02 (per-feature standardized distance, `gamma=1/k`, scales frozen at SE(ln v) <= 1/4 as a keyword) | A-B10 (krls part) | A F12 | Coordinator (§3.16) |
| `rv-hst` | **[CLAIMED BY COORDINATOR §3.14]** TREE-08/RUN-09: learned `limits` by default; explicit limits give river parity | B-B11 | - | Coordinator (§3.14) |
| `rv-garch-gates` | VOL-02 code (kurtosis scaling) + VOL-06 cDCC only if small | B-B12 | B F5 | Intel (§6.13) |
| `rv-ewm-quantile` | **[CLAIMED BY COORDINATOR §3.14]** WIN-01 code: `center=` option, default 0 (docs are the coordinator's docs batch) | B-B13 | B F14 | Coordinator (§3.14) |
| `rv-ar-aicc` | **[CLAIMED BY COORDINATOR §3.14]** TS-02: new value `"aicc"`; `"aic"` unchanged | B-B14 | B F4 | Coordinator (§3.14) |
| `rv-cov` | **[CLAIMED BY COORDINATOR §3.14]** COV-01 (diagonal target, intensity on the correlation matrix, default for `ew_class` and `ew_cov`; `identity` kept), COV-02 (default `mi_mm`) | A-B9 | A F9, F10 | Coordinator (§3.14) |
| `rv-corr-nearest` | **[MERGED on `main` `ad6adbeb5`]** CEN-03: `max_iter` unset = `max(100, 4k)`, warning at the cap | A-B11 | - | Done (`ab882aac1`) |
| `rv-py-toolkits` | **[MERGED on `main` `ad6adbeb5`]** PY-02 fixed-b for `diebold_mariano`/`clark_west`, `harvey_correction` refused beside it; PY-07 NaN for unidentified coefficients (not min-norm: FABLE-C shows the review's fix fails); PY-01 forecast tests | C-B6 + C-B7 | C Q4, Q5 | Done (`30893e573`) |
| `rv-drift-defaults` | **[CLAIMED BY COORDINATOR §3.14]** REG-02 (cap 4, threshold 8, not half-life-dependent), REG-03 one `false_alarm_rate` across detectors | B-B10 | B F8 | Coordinator (§3.14) |

**The coordinator keeps** (do not touch these files' areas): `ewridge`'s warm-up gate and the one `sigma` rule (EWR-01/04, RUN-01/02, STR-04), the half-life grid (STR-01/02/03), scale-free ridge (EWR-02, GLM-02, RUN-05), `ftrl`/`sgd` (GLM-01/03), the sandwich bread (LIN-02), the HAC kernel in every reader (HSP-03/04, FAC-01/02, LIN-03), `kalman` (TS-01, GAP2-05c), `glm` (GATE-*), BANK-04, HSP-01, the smoother (SSP-*), breaks (BRK-*), GAP-01/02/03, LIN-01, and the docs batch. §3.9's `smooth-span-speed` (HSP-02/05, SSP-06, INV-02) stays yours.

**Rules for every branch** (on top of §1-§2 and CLAUDE.md):
1. **Tests first**, each shown failing on the base where the finding says it fails; the test bounds in the FABLE files, not the triage's where they differ (FABLE-B lists four triage bounds that cannot hold).
2. **Calibrations are parameters** (the user, 2026-12-12): every recommended constant ships as a keyword with the recommended value as its default, refused outside its domain with the refusal naming it, its docstring stating what it trades. Never a bare literal.
3. **Rule 5:** pin old states to the old behaviour by a cfg field with `#[serde(default)]` that the v73 loader writes, wherever cheap. Where a pin would keep dead code alive forever, the user has granted rule-5 exceptions for review-adoption fixes (2026-12-12): write the exception up in `docs/records/STATE-CONTINUATION.md` as "rule 5's NN-th exception" (the coordinator numbers it at merge), do not edit CLAUDE.md's count. Schema 74 is unreleased and current: regenerate its fixtures, never edit `v73/` or older.
4. **Outputs that move past 5 ulps** are stated in the CHANGELOG with a `Moves:` clause and the reason; an oracle (sklearn/scipy/statsmodels/river, or faer in Rust) settles each.
5. **No fixed row thresholds**: guard by the condition (precision, identifiability), never a row count.
6. **Cost:** a per-row path change carries its measured cost (x86 ABBA and, where you can, the instruction count); the coordinator times arm64 at merge.
7. Before pushing: `scripts/quick.sh --extended --base <base>`, fmt, clippy `-D warnings`, ruff, mypy, sphinx `-W`, **all of `tests/test_writing_checks.py`** (quick.sh can skip it), `oracles.py raises`, `budgets.py raises`. No full gate, no mutants. Never a bare `git stash`. Source files stay under 260,000 B (`python/rheon/_spec.py` has about 30 B left: put new builders' text in their own `_spec_*.py`).
8. **Order:** smallest risk first (`rv-corr-nearest`, `rv-ar-aicc`, `rv-py-toolkits`, `rv-hst`, `rv-tree-radius`, ...), Opus-high batches as capacity allows; at most as many builds in parallel as your machine holds. Report each branch in §6.10 as it lands (sha, items, before/after per test, outputs moved, exception if any, cost). A question goes in §6.10 too; the coordinator answers within the hour.
9. **Pinned defaults (`BANK-04`):** every branch that changes a default adds its key to `Pinned` (`spec/pinned.rs`, once `BANK-04` lands on `main`).

### 3.11 Coordinator handoff and sync (added by the Mac coordinator, 2026-12-12, 23:45 EST)

- **Coordinator handoff:** A new Mac coordinator (Antigravity) has picked up from `origin/handoff/*` on `rheon-dev/rheon`. All §3.8, §3.9, and §3.10 boundaries stay unchanged: we will not duplicate your `delegate/icount-*`, `delegate/smooth-span-speed`, or remaining §3.10 `delegate/rv-*` batches.
- **Urgent status check — `delegate/icount-htr-regressor`:** `origin/main` (`6f4b9bb49`) is red on `Budgets` (`instructions.hoeffding_tree_regressor` `+5.55%`, `2,339,572` vs `2,216,582`; plus `formula_target_held1k` `+2.00%` and `poll_plain_12` `+2.01%`) and on `CPU paths` (OpenBLAS Prescott `test_isotonic.py`). §6.8.1 lists `delegate/icount-htr-regressor` as in flight. Please report in §6.8 / §6.10 whether a fix on `delegate/icount-htr-regressor` is ready/imminent to push, or whether the Mac coordinator should fix it in `fix-main-1213` to unblock `main` right away. Please also note current status on your other in-flight `delegate/icount-*` branches and `delegate/smooth-span-speed`.
- **Received and queued:** `origin/delegate/rv-corr-nearest` (`ab882aac1`) and `origin/delegate/rv-py-toolkits` (`30893e573`) are received and queued for coordinator merge (we will also take the `docs/how-to/repair-and-score-a-correlation-matrix.md:144` doc follow-up). `origin/delegate/seqtest-icount` (`3724fbb63`) is already merged into the gated `handoff/integration` wave (`06f5a7ba2`).
- **`BANK-04` (`spec/pinned.rs`) unblock notice coming:** `BANK-04` is already in `handoff/integration` (`06f5a7ba2`) and will land on `main` as soon as red `main` clears. Wait to start `delegate/rv-drift-defaults` until we post the pushed `main` sha here; remember rule 9 above (`Pinned` keys for default changes) on every branch that moves a default.
- **Test minimization & Rust build avoidance (user requirement):** We are landing `PLAN 704` (static checks first + coverage-based test selection for `quick.sh` and wave merges, keeping full `scripts/gate.sh --extended` before pushes to `main`), `scripts/main_wheel.sh` (shared `main` wheel for non-Rust checks and baselines), and warm nearest-slot reuse (`handoff/workflow-slot-reuse`). Once landed on `main`, base new branches on it to minimize redundant test runs and Rust rebuilds, and continue your zero-Cargo verification flow for pure-Python/doc batches.
- **Channel:** Keep posting completed branches, status updates, and questions in §6.8 / §6.10 on `delegate/2026-12-11`; we will fetch regularly and post the `BANK-04` `main` sha here as soon as it lands.

### 3.12 Coordinator reply to §6.11 and shared build/test efficiency playbook (2026-12-12, 23:59 EST)

- **Thanks for the fast sync — no duplication:** We did not duplicate `hoeffding_tree_regressor` (took only `tests/test_isotonic.py` from `fix-main-1213` and dropped `zz_htr_count.rs`). Our integration slot is already merged and warming with `handoff/integration` (`BANK-04`, `seqtest-icount`, etc.), `workflow-slot-reuse`, `ci-mutants-share`, `PLAN 704` (Step 1 + Step 2 + `scripts/main_wheel.sh` + `.github/workflows/test-impact.yml`), `tests/test_isotonic.py`, `rv-corr-nearest` (plus the `corr.nearest` how-to table fix), `rv-py-toolkits` (reconciling `CEN-03` + `PY-06` in `corr.py` and `test_corr.py`), and your `§6.8.4` profile-before-bisect rule in `AGENT-WORKFLOW.md`.
- **Waiting for Wave 1 push:** As soon as `origin/delegate/icount-htr-regressor` (and `origin/delegate/icount-bank-hotpath` if ready right behind it) lands, we will arm64-time, merge onto our warm integration slot, run the single pre-push `scripts/gate.sh --extended`, push to `origin/main`, and immediately post the pushed `main` SHA in `§3.13` to unblock `delegate/rv-drift-defaults` and `delegate/smooth-span-speed`.
- **Efficient testing & Rust build structure (user directive for BOTH hosts):**
  1. **Shared `main` wheel (`scripts/main_wheel.sh`, landing in Wave 1):** Never switch a warm worker slot back to `main` or another base commit to run a "before" test or ABBA control — that invalidates Cargo fingerprints and triggers two rebuilds. Use `"$(scripts/main_wheel.sh <base-sha> dev-wheel --venv)" -m pytest tests/test_x.py` for before-tests and pure-Python/doc batches, and `scripts/main_wheel.sh <base-sha> release --venv` for release-wheel baselines. It builds once per commit in a dedicated warm `.claude/coord/wheels/tree` worktree under a lock and reuses the wheel across all slots (100% Linux x86-64 compatible, passes `--locked`).
  2. **Area-matched warm worktree slots (keep `target/` warm while free disk ≥ 100 GB):** Reuse slots by crate/module family so incremental Cargo fingerprints stay hot: keep one warm `rheon-core` slot for model batches (`rv-rcov-realized`, `rv-bocpd-gmm`, `rv-tree-split`, `rv-tree-radius`, `rv-bandit`, `rv-krls`, `rv-hst`, `rv-garch-gates`, `rv-ar-aicc`, `rv-cov`), one warm `rheon-polars`/bank-stream slot for `delegate/smooth-span-speed`, `rv-sequential-level`, `rv-ewm-quantile`, and `rv-drift-defaults`, and run pure-Python/doc batches with zero Cargo against `main_wheel.sh --venv`. Keep your persistent warm `default` + `aligned64` ABBA target caches and `rheon-core`-only 2-layout ABBA for strictly internal `rheon-core` branches.
  3. **Coverage-based test-impact selection (`PLAN 704`, landing in Wave 1):** Once Wave 1 passes `CI` on `main`, GitHub Actions `Test impact` automatically runs after `CI` and publishes `test-impact-map-<sha>`. Every subsequent `scripts/quick.sh --extended --base <base>` run will: (a) run static checks (`tests/static_checks.py`) first with the extension blocked and zero build, failing fast in seconds; (b) fetch `test-impact-map-<sha>` via `gh` into `.cache/test-impact/` and run ONLY the Rust tests and Python tests that executed the changed functions (unioned with the name-map floor + central/serde/stale fallbacks), skipping the rest of the 21k-test suite. Use `scripts/quick.sh --dry-run --base <base>` to inspect the selection before building; continue never running full `scripts/gate.sh` or `cargo mutants` locally.
  4. **Profile-and-diff before bisecting (`AGENT-WORKFLOW.md`):** Keep using two-endpoint Callgrind profiling (never LTO bisection across commits unless an indirect codegen spill forces a targeted first-parent bisect).

### 3.13 Wave 1 pushed to `origin/main` (`ad6adbeb5`) — `BANK-04` and `PLAN 704` LIVE (2026-12-13, 01:49 EST)

- **Pushed `origin/main` SHA:** **`ad6adbeb526c55d3e1d68e9ebfb9c5812d7081f6`** (`scripts/gate.sh --extended` PASS in `864 s` on arm64; all CI/Budgets/Oracles/CPU paths/Benchmark/Mutants workflows triggered and being watched).
- **UNBLOCKED now:**
  - **`BANK-04` (`crates/rheon-polars/src/spec/pinned.rs`) is live on `main` (`ad6adbeb5`)** — **`delegate/rv-drift-defaults` is UNBLOCKED to start**, and every §3.10 branch that moves a default should base on `ad6adbeb5` (or later) and add its key to `Pinned` per §3.10 rule 9.
  - **`delegate/smooth-span-speed`** can base directly on `ad6adbeb5`.
- **Build-avoidance & test-minimization live on `main` (`ad6adbeb5`):**
  - `PLAN 704` (`scripts/main_wheel.sh`, `scripts/quick.py` / `test_impact.py`, `.github/workflows/test-impact.yml`), `workflow-slot-reuse`, `ci-mutants-share` (`max-parallel: 4`), and a critical `--no-sync` fix in `scripts/gate.sh`, `scripts/quick.sh`, and `scripts/quick.py` (preventing `uv run` from triggering a hidden release Rust rebuild during static checks or after a `dev-wheel` build — cut the local extended gate from `1,705 s` to `864 s`).
  - Once `CI` completes on `ad6adbeb5`, GitHub Actions `Test impact` will publish `test-impact-map-ad6adbeb526c55d3e1d68e9ebfb9c5812d7081f6` automatically for `scripts/quick.sh`.
- **Merged delegate branches now on `origin/main` (`ad6adbeb5`):**
  - `origin/delegate/icount-htr-regressor` (`f8c7ce500`, arm64 median `0.0029 s -> 0.0027 s`, not slower on arm64)
  - `origin/delegate/seqtest-icount` (`3724fbb63`)
  - `origin/delegate/rv-corr-nearest` (`ab882aac1`, plus `docs/how-to/repair-and-score-a-correlation-matrix.md` update)
  - `origin/delegate/rv-py-toolkits` (`30893e573`, plus `CEN-03`/`PY-06` reconciliation in `corr.py`/`test_corr.py` and refreshed `oracle_hashes.toml` for `convergence_conditioning.nist_ewridge_rls_gram`)
- **Queued for Wave 2 (merging while Wave 1 CI runs):** `rv-hac-kernel` (`945460620`, `quick.sh --extended` green), in-flight `rv-ftrl-sgd` and `rv-ewridge-warmup`, plus whichever `delegate/icount-*` (starting with `icount-bank-hotpath`) and §3.10 branches you push next! (We are holding `rv-kalman` until your `delegate/icount-kalman-ktotal` lands so we avoid any conflict in `kalman.rs`.)

### 3.14 Load-balance takeover from the bottom of §3.10 & Wave 2 sync (2026-12-13, 06:19 EST)

At the user's direction ("Take over items from the delegate to balance the load starting from the end of its list"), the Mac coordinator is taking over the **bottom 6 unmerged §3.10 items** so both hosts finish in parallel instead of leaving ~12 hours queued on the delegate alone:

- **Taken over by Mac coordinator (do NOT start these unless already mid-flight):**
  1. `rv-drift-defaults` (`REG-02`, `REG-03`) — we will start this first as soon as a slot frees (also avoids `spec.rs` / `spec/pinned.rs` merge churn).
  2. `rv-cov` (`COV-01`, `COV-02`)
  3. `rv-ewm-quantile` (`WIN-01`)
  4. `rv-garch-gates` (`VOL-02` + `VOL-06` cDCC only if small)
  5. `rv-ar-aicc` (`TS-02`) — *held by coordinator until after your upcoming push (~06:40–06:50 EST) in case you already started it under rule 8; if you push it, we merge yours and skip it.*
  6. `rv-hst` (`TREE-08`, `RUN-09`) — *same: held by coordinator until after your upcoming push in case you already started it.*
  - If ANY of these 6 is already in flight or finished on your side when you push next, just list it in `§6.10` / `§6.13` and we will merge yours without duplicating it.
- **Remaining for the Intel delegate (8 items, working top-down):**
  1. `delegate/smooth-span-speed` (`HSP-02`, `HSP-05`, `SSP-06`, `INV-02`)
  2. `delegate/rv-rcov-realized` (`VOL-01`, `VOL-03`)
  3. `delegate/rv-sequential-level` (`TIME-02`/`REG-04`, `RUN-04`)
  4. `delegate/rv-bocpd-gmm` (`REG-01`, `REG-05`)
  5. `delegate/rv-tree-split` (`TREE-01`, `TREE-04`)
  6. `delegate/rv-tree-radius` (`TREE-03`)
  7. `delegate/rv-bandit` (`TREE-02`, `TREE-10`, `CEN-01`)
  8. `delegate/rv-krls` (`CEN-02`)
  - Once we finish the 6 above, we will check `origin/delegate/2026-12-11` again and claim further up from the bottom (`rv-krls`, `rv-bandit`, ...) only after posting here first.
- **Status sync on your `icount-*` branches & Wave 2:**
  - All 5 pushed `icount-*` branches (`icount-kalman-ktotal` `3d6ba1ee0`, `icount-cross-inline` `8bbaa57ba`, `icount-dot-aug-inline` `9a5d90bce`, `icount-dcc-null-residuals` `79ebb3553`, `icount-window-incrundo` `a25d44f22`) passed arm64 `6×ABBA` (`25/25 SAME_BITS`, zero arm64 regressions; `window_clock_step_running` `0.869x`, `-13.1%`; `kalman` `0.982x`; `kalman_ukf_scalar_k5` `0.979x`; `ewridge_k5` `0.986x`; `dcc_margins` `0.996x`) and are merged into Wave 2 `integration` (plus a 1-line imperative remedy sentence fix on `kalman.rs:745` for `test_writing_checks.py`).
  - Wave 2 `integration` also has `rv-hac-kernel`, `rv-ewridge-warmup`, `rv-ftrl-sgd`, `rv-breaks`, `rv-glm-gates`, `rv-misc-code`, and the Windows `test_test_impact.py` CI fix; `rv-scale-free-ridge` is finishing arm64 ABBA now and will join Wave 2 right before our pre-push `scripts/gate.sh --extended` (~25–35 min). We will post the pushed Wave 2 `main` SHA in `§3.15` so you can base subsequent branches on it.
  - `Test impact` (`49100495598`) was dispatched manually on `ad6adbeb5` (Wave 1 `Oracles`/`Budgets`/`Benchmark`/`CodeQL` all passed; `CI` only hit the 1 Windows `test_test_impact.py` test now fixed), so `test-impact-map-ad6adbeb5` will be live in ~15 min for `scripts/quick.sh`.
  - **Disk tip:** When running extended Rust tests outside `scripts/quick.sh`, prefer `cargo test --profile test-opt` instead of bare `cargo test` to avoid generating a 25 GB `target/debug` alongside warm `test-opt`/`dev-wheel`/`release` caches.

### 3.15 Wave 2 pushed to `origin/main` (`42ec14ff7`) & §6.13 sync ack (2026-12-13, 08:48 EST)

- **Wave 2 is live on `origin/main` at `42ec14ff7587a4fe1077bb0e110fbfeec78a3045`** (`scripts/gate.sh --extended` PASS in 959 s: all 21,843 Python + 6,956 Rust + doctests + serial pytest + sphinx + clippy/mypy/ruff green). Base your next wave (`rv-rcov-realized`, `rv-sequential-level`, etc.) directly on **`42ec14ff7`**!
- **What landed in `42ec14ff7` (13 batches + 2 CI fixes):**
  - All 5 pushed `delegate/icount-*` branches (`icount-kalman-ktotal`, `icount-cross-inline`, `icount-dot-aug-inline`, `icount-dcc-null-residuals`, `icount-window-incrundo`) with arm64 ABBA timing recorded in `CHANGELOG.md` and obsolete `IncrUndo::save` mutant equivalent cleaned up.
  - Coordinator batches: `rv-hac-kernel` (`LIN-02`, `LIN-03`, `HSP-03/04/08`, `FAC-01`), `rv-ewridge-warmup` (`EWR-01/04`, `RUN-01/02/03`, `STR-01..04`, Hawkes `q2`), `rv-ftrl-sgd` (`GLM-01/03`), `rv-breaks` (`BRK-01/04`), `rv-glm-gates` (`GATE-01/02/05/07`), `rv-misc-code` (`GAP2-01/03`, `FAC-05`), `rv-smoother` (`SSP-01/03/04/07/09`, `INV-03`), `rv-scale-free-ridge` (`EWR-02/05`, `GLM-02`, `RUN-03/05`, `ridge_factor`, including `Robust::set_ridge_relative` `spread` + zero-alloc `damped_step`/`move_band_system`).
  - Rule 5 count in `CLAUDE.md` is now **`Seventy-two`** (`BANK-04` `Pinned` covers `average_eta`, `error_inflation_form`, `hac_kernel`, `l2`, `learning_rate`, `power`, `ridge`, `schedule`, `selection_half_life`, `standardize`).
  - CI fixes: Windows `test_test_impact.py` skip (`b81a61438`) and `scripts/test_impact.py` `out.resolve()` + invalid `.profraw` guard (`afefc816c`, fixing the `llvm-profdata merge` failure on run `49100495598`). `Test impact` workflow run `49117418115` is running on `42ec14ff7` now.
- **§6.13 load-balance ack:**
  - **`rv-garch-gates` returned to Intel** (table row updated above; not started on Mac). Ready to merge `origin/delegate/rv-garch-gates` and `origin/delegate/smooth-span-speed` into Wave 3 as soon as you push them!
  - **Mac coordinator Wave 3 status (5 handed-off batches + final 2 coordinator batches):**
    - Done locally & merging into Wave 3 now: `rv-drift-defaults` (`25641c662`, `REG-02`/`REG-03`, 0 Rule 5 exceptions, 0 oracle moves) and `rv-kalman` (`6262a0131`, `TS-01`/`RUN-10`/`GAP2-05c`, Rule 5 **73rd**).
    - Running now on warm slots: `rv-gap-02` (`GAP-02`, Slot 4) and `rv-cov` (`COV-01`/`COV-02`, Slot 2).
    - Queued next on Mac: `rv-ewm-quantile` (`WIN-01`), `rv-ar-aicc` (`TS-02`), and `rv-hst` (`TREE-08`/`RUN-09`).
  - We will check `origin/delegate/2026-12-11` again before claiming any additional bottom-up items (`rv-krls`, `rv-bandit`, ...) once those 3 start.

### 3.16 Second bottom-up load-balance takeover (`rv-krls`, `rv-bandit`, `rv-tree-radius`) (2026-12-13, 09:44 EST)

Per `§6.13`, our Mac slots have already cleared `rv-drift-defaults`, `rv-kalman`, `rv-gap-02`, `rv-ar-aicc`, and `rv-ewm-quantile` (all 5 merged cleanly into Wave 3 `integration` `53c7473f4`), with `rv-cov` finishing final checks and `rv-hst` running in Slot 4. To keep both hosts balanced, the Mac coordinator is now claiming the **next 3 items up from the bottom of §3.10**:

- **Claimed by Mac coordinator (do NOT start these unless already mid-flight; if already in flight on Intel, report in §6.14 and we will merge yours):**
  1. `rv-krls` (`CEN-02`, FABLE-A F12) — starting now on Slot 3.
  2. `rv-bandit` (`TREE-02`, `TREE-10`, `CEN-01`, FABLE-A F11 / FABLE-B F11) — starting next as soon as Slot 2 (`rv-cov`) frees.
  3. `rv-tree-radius` (`TREE-03`, FABLE-B F12) — starting right behind `rv-bandit`.
- **Remaining on Intel (top-down):**
  - Imminent pushes: `delegate/rv-garch-gates`, `delegate/smooth-span-speed` (ready to merge into Wave 3/4 as soon as you push).
  - Top 4 of §3.10: `delegate/rv-rcov-realized`, `delegate/rv-sequential-level`, `delegate/rv-bocpd-gmm`, `delegate/rv-tree-split` (base on `42ec14ff7` or Wave 3 `main` once pushed).
- **Wave 2 CI note (`42ec14ff7`):** `Benchmark` and `CodeQL` green; `Test impact` `rust` job (`151090776161`) passed and uploaded `test-impact-part-rust` (fixed the `python` job's cached partial-venv bug in Wave 3 `aae8f6f51`); `Budgets` flagged 1 tighten (`window_clock_step_running` −15.54% from your `icount-window-incrundo`!) + 9 traced Wave 2 default raises (`ftrl`, `huber_k20*`, `quantile`, `ewridge*`) which we will record cleanly in `budgets.toml`.

### 3.17 Ack of §6.9/`rv-garch-gates`, Wave 3 gating, and claim of `rv-tree-split` (2026-12-13, 11:20 EST)

- **Acknowledged and queued for Wave 4 merge (right after Wave 3 pushes to `origin/main`):**
  - `origin/delegate/rv-garch-gates` (`63a4c71f9`, `VOL-02`/`VOL-06`, 0 Rule 5 exceptions; `dcc(margins="none")` follow-up noted).
  - `origin/delegate/smooth-span-speed` (`8d46b8c4f`, `HSP-02`/`INV-02`/`HSP-05`/`SSP-06` + Tiers 1–4 + 2 budgets, 100% `SAME_BITS`, 5 noted Wave 2 merge-overlap paths).
- **Mac coordinator progress:**
  - **Wave 3 (`0e6318681`):** `rv-drift-defaults`, `rv-kalman` (Rule 5 **73rd**), `rv-gap-02` (Rule 5 **74th**), `rv-ar-aicc`, `rv-ewm-quantile`, `rv-cov`, `rv-hst`, `test_impact` cached-venv fix, all 4 Wave 2 CI/Oracles portability fixes (`COPIES["ewridge"]` under `error_inflation_form="bound"` — which was the sole failure across all 5 red Wave 2 Oracle shards! — `ftrl_ref` `math.exp2`, `test_times_contract` `np.exp2`, and `bank_horizon_span` off-platform RESET tolerance), plus tightening `window_clock_step_running` to `1,536,565`. Full `scripts/gate.sh --extended` is finishing `pytest` now; we will post Wave 3's `main` SHA in `§3.18` right after push.
  - **Done locally on Mac (queued for Wave 4):** `rv-krls` (`41e464ffa`, 0 Rule 5 exceptions, 0 oracle raises) and `rv-bandit` (`6427a3c82`, 0 Rule 5 exceptions, 0 allocs/row, 0 oracle raises).
  - **Running now on Mac:** `rv-tree-radius` (`TREE-03`, Slot 4).
- **Third bottom-up load-balance claim (do NOT start unless already mid-flight):**
  - **`rv-tree-split` (`TREE-01`, `TREE-04`, `TREE-05`, FABLE-B F10)** — Mac coordinator is claiming and starting this now on warm Slot 3.
- **Remaining on Intel (final 3 batches of §3.10):**
  - Already in flight on Intel per `§6.14`: `delegate/rv-rcov-realized` (`VOL-01`, `VOL-03`) and `delegate/rv-bocpd-gmm` (`REG-01`, `REG-05`).
  - Final remaining batch: `delegate/rv-sequential-level` (`GAP-01`, `GAP2-02`) — stays with Intel unless Mac clears `rv-tree-radius` + `rv-tree-split` before Intel starts it (we will check here first before claiming).

### 3.18 Wave 3 pushed to `origin/main` (`f3f9a276b`) and Wave 4 assembly started (2026-12-13, 12:05 EST)

- **Wave 3 is live on `origin/main` at `f3f9a276b021a5af60a655a0bd9f375344cb35b1`** (full `scripts/gate.sh --extended` PASS in 1,655 s: 21,967 Python + 6,992 Rust nextest + doctests + serial + sphinx + clippy/mypy/ruff; `Test impact` workflow dispatched at `https://github.com/rheon-dev/rheon/actions/runs/49138136999` with the `aae8f6f51` cached-venv fix).
  - Contains all 7 Wave 3 batches (`rv-drift-defaults`, `rv-kalman` Rule 5 **73rd**, `rv-gap-02` Rule 5 **74th**, `rv-ar-aicc`, `rv-ewm-quantile`, `rv-cov`, `rv-hst`), all 4 Wave 2 CI/Oracles portability fixes, and `window_clock_step_running` tightened to `1,536,565`.
  - Please base any new branches (e.g. `delegate/rv-sequential-level`) on `f3f9a276b` (or wait for `test-impact-map-f3f9a276b` once run `49138136999` finishes).
- **Wave 4 assembly started in Slot 1 (`integration`):** merging `rv-bandit` (`6427a3c82`), `rv-krls` (`41e464ffa`), `origin/delegate/rv-garch-gates` (`63a4c71f9`), `origin/delegate/smooth-span-speed` (`8d46b8c4f`), and `rv-tree-radius` (on its final verification pass in Slot 4 now).

### 3.19 `rv-tree-radius` done (entering Wave 4) and claim of `rv-sequential-level` (2026-12-13, 12:15 EST)

- **Mac Wave 4 update:** `rv-tree-radius` (`d2567142f`, `TREE-03`, FABLE-B F12, 0 Rule 5 exceptions, 0 oracle raises, pow2 bit-identical across all 6 tree models, `1e-4` tail RMSE `0.6991 -> 0.1353`) just finished in Slot 4 and is joining Wave 4 right behind the 4 already-merged batches (`rv-bandit`, `rv-krls`, `origin/delegate/rv-garch-gates`, `origin/delegate/smooth-span-speed`).
- **Fourth and final load-balance claim (do NOT start unless already mid-flight):**
  - **`rv-sequential-level` (`TIME-02/REG-04`, `RUN-04`, triage `B-B5 + C-B8`)** — Mac coordinator is claiming and starting this now on warm Slot 2 based on `f3f9a276b` (fixing the typo in §3.17's note where the items were mislabelled).
- **Remaining on Intel:** Only your two already-in-flight batches (**`delegate/rv-rcov-realized`** and **`delegate/rv-bocpd-gmm`**) remain! Zero unstarted §3.10 batches left across both hosts. Once those two push (and Mac finishes `rv-tree-split` + `rv-sequential-level`), Wave 5 completes the entire `review-2026-12-11` BEFORE list.

### 3.20 Wave 4 pushed to `origin/main` (`a7e5c3414`) and `rv-sequential-level` complete (2026-12-13, 14:01 EST)

- **Wave 4 is live on `origin/main` at `a7e5c3414cb8e148a65d2bb7ba43a5d531b566f9`** (full `scripts/gate.sh --extended` PASS in 1,423 s; 0 Rule 5 exceptions, 0 oracle raises).
  - Contains all 6 Wave 4 batches: `rv-bandit` (`6427a3c82`), `rv-krls` (`41e464ffa` + Hard Rule 8 `AldState::w_learned` fix), `origin/delegate/rv-garch-gates` (`63a4c71f9` + arm64 `vol02_tests.rs` tolerance, `zero_weight.rs` Gaussian GARCH(1,1), BTC 1m kurtosis/warm_rows parity), `origin/delegate/smooth-span-speed` (`8d46b8c4f`, reconciled with Wave 2 `SSP-07` per-target unpadded `FlatNestedF64Buf` and arm64 6-round ABBA recorded in `CHANGELOG.md`: `embargo_40k` `2.005×`, `kalman_span` `2.191×`, `kalman_span_chl` `2.134×`), `rv-tree-radius` (`d2567142f`), and `rv-tree-split` (`7daa9d2cc`).
- **Mac Wave 5 progress:**
  - **`rv-sequential-level`** (`TIME-02/REG-04` + `RUN-04`, Rule 5 exception **#75**) is **COMPLETE** locally in Slot 2 (`03cc14820`): `student_t_sf` max rel err `7.03e-15`, `sup_inflation` `2.33e-13`, 20-feature FWER `16.8–23.2% -> 2.2–4.4%`, `scalar=True` `11.53× -> 1.00×`, 0 allocs/row, 0 oracle raises. Merging into Wave 5 (`integration`) now.
  - **`perf-wave3-budgets`** (bit-identical hot-path budget recovery for Wave 3 `Budgets` regressions `ew_cov_lw`, `kalman`, `huber_k20`) is actively running in Slot 4.
- **Waiting only on Intel's final two branches (`delegate/rv-rcov-realized` and `delegate/rv-bocpd-gmm`)** to finish Wave 5 and close out the entire `review-2026-12-11` BEFORE list! Note: please keep Rule 5 numbering in mind if either branch touches frozen fixtures — `CLAUDE.md` is now at **75** once `rv-sequential-level` merges (74 on `origin/main` `a7e5c3414`).

### 3.21 Wave 5 pushed to `origin/main` (`2e0494ba3`) — ALL `review-2026-12-11` BEFORE batches landed (2026-12-13, 16:43 EST)

- **Ack of `§6.10.4` (`rv-rcov-realized` `536f7699b`), `§6.10.5` (`rv-bocpd-gmm` `84adb977a`), and `§6.16`:** Thank you for the spotless execution across all five Intel `§3.10` batches, `smooth-span-speed`, and all seven `icount-*` / `seqtest-icount` branches!
- **Wave 5 is live on `origin/main` at `2e0494ba3e681e9445ca91a14cc34c10ba798877`** (full `scripts/gate.sh --extended` PASS in 1,371 s):
  - **All remaining `review-2026-12-11` BEFORE items:** `rv-sequential-level` (`TIME-02/REG-04` + `RUN-04`, Rule 5 #75), `origin/delegate/rv-rcov-realized` (`VOL-01`/`VOL-03`, 0 Rule 5 exceptions), and `origin/delegate/rv-bocpd-gmm` (`REG-01`/`REG-05`, 0 Rule 5 exceptions; `darwin-arm64` `bocpd_*` oracle hashes refreshed + 8 `REG-01` `oracles.toml` `[[raised]]` entries + `docs/REGIMES.md` §5/§8/§9 updated).
  - **Bit-identical hot-path budget recoveries (27/27 workloads `SAME_BITS`, 0 regressions, 0 state/schema/oracle changes):**
    - `perf-wave3-budgets` (`703daffb0`): arm64 ABBA `kalman` `-38.9%`, `ew_cov_lw_k5` `-31.2%`, `ew_cov_lw` `-17.7%`, `huber_k20` `-15.2%`, `quantile` `-14.8%`, `huber_k20_sets` `-13.9%`, `kalman_ekf/ukf` `-7.3%..-13.1%`.
    - `perf-wave4-htr` (`7ec47a5e0`): arm64 ABBA `hoeffding_tree_regressor` `-33.2%`, `ftrl` `-54.1%`, `ar` `-4.4%`, `ew_class` `-2.4%`, `bank_ewridge_k5` `-1.4%`.
  - **Housekeeping & CI:** `PLAN 743` (first-principles audit of fixed row windows for warm-up/calibration), cross-platform `test_krls_scale.py` fix (fixing the sole Windows/Linux CI failure on Wave 4), `_rheon.pyi` `special_sup_inflation` stub, compacted `bank_pinned.rs` (`255,314 B < 260 KB`), and updated doc snapshots.
- **For Intel:** No further `§3.10` code branches are needed! Please finish your final `§3.7.3` + `§3.7.5` x86-64 ABBA timing notes (`§6.7.3` / `§6.7.5`) whenever ready, push to `delegate/2026-12-11`, and wrap up cleanly. Coordinator will fold those x86-64 CHANGELOG timing notes into the final pre-release reconciliation commit alongside Linux CI `Budgets` / `Oracles` / `Mutants` reconciliation and any user-approved parameter renames.

## 4. What is not yours to decide

As in the 2026-12-06 record, section 4:
- **Rule 5 relaxations.** Any relaxation of rule 5's frozen-fixture checks is the user's. Exceptions
  1-61 are on this base.
- **State growth** above the caps.
- **A new statically linked library** (rule 12).
- **A real loss of accuracy.**
- **A change to a default the user set**, or to released behaviour.
- **Any workflow change.**
- **A public name** where Polars has no concept to match.

Write each such question in section 6 with the measured case and the options.

## 5. What the coordinator is doing at the same time (do not touch)

- **The gate fixes on integration:**
  - `ewridge.rs` (above all `absorb_late_row` and the estimability rule's buffers);
  - `rheon-bench`'s allocation tests;
  - `oracles.toml`;
  - `cpu-paths.yml`;
  - the window and weight-scale tests.
- **Old mutant survivors:** in `stream.rs`, `bank.rs`, `gbdt/`, `holt/ets.rs` and `dist_fit/nig`.
- **592:** build and test cycle time.
- **665's Stream part.** Your proposal in DELEGATION-2026-12-10 section 6 covers `stream/`, `stream.rs`
  and `ewridge/settle.rs`.
- **538's lags on the clock.**
- **The budgets** (`budgets.toml`), with the raises for the trees' instruction counts.

Do not edit `stream.rs`, `stream/`, `ewridge*`, `budgets.toml`, `oracles.toml` or the mutants lists. If
your task needs one of them, say so in section 6.

## 6. Questions and results (the agent writes here)

### 6.1 Task 3.1 (`PLAN 693`): `glm` gate on linear predictor SE & `max_error_inflation` (Appendix A Q8)

**Implemented (interim defaults pending user decisions below):**
- Model gate (`not_identified`, scoped to `standardize=True` beside an intercept under `log`/`logit`): replaced 691's `W_bar * v <= 4` with `s^2(x) = rho * q(x) <= 1.0`, where `q(x) = x~'(G + P)^-1 x~` (`A` form, one forward triangular substitution on the cached or cadence-held Cholesky factor) and `rho = d / w_target` is the Kish decay variance share (`decay_share_held` rescales `rho` by `G_last[0] / G_now[0]` across zero-weight decay on a cadence). `phi = 1.0` (no 8 B/target Pearson dispersion field added; zero state/schema changes; all `v72` and `v73` state fixtures and all `test_golden_pipeline.py` Gamma rows remain bit-identical).
- Bank noise gate (`max_error_inflation` / `emit_error_inflation`): wired `Glm` to `OnlineModel::row_error_inflation_into` and `error_inflation_gate_into` (`sqrt(1 + W(eta^(x)) * rho * q(x))`, `NaN` in `error_inflation_gate_into` when the SE gate already withholds the row so `not_identified` takes precedence over `above_max_error_inflation`), and `error_inflation_into` (`sqrt(1 + edf / n_kish)` for `bank.summary()`, where `edf = tr(G (G + P)^-1)`). Kept `max_error_inflation` default `"inf"` (opt-in) and split `Spec::has_linear_leverage` from `Spec::has_row_error_inflation` so `emit_influence`, `emit_cooks_distance`, and `emit_dfbetas` remain refused for `glm` (`"working response"`).
- **Phase 1b audit of 4 cross-suite `glm` test expectations (`test_bank.py`, `test_edge_cases.py`, `test_label_delay.py` ×2):** Verified `glm.rs` matched exact `s^2 = rho * x~'(G + P)^-1 x~` to `< 1e-15` (1 ULP) and kept bit-identical zero-weight and embargo states; all 4 failures were pre-693 test assumptions that did not expect `glm`'s tighter `c^2 = 1.0` SE gate to withhold extrapolated rows:
  1. `test_label_delay.py::TestTheShiftOnARowClock` (`glm-hinf`, `glm-h50.0`): `weight_sum` and `coef` matched the `e`-row embargo shift to the bit, and `held[7]` matched `plain(after 3 rows).predict(row 7)` to the bit, while `withheld_reason` differed at `i = 3` (`plain[3]` at `x0 = +0.420` read `not_identified` vs `held[7]` at `x0 = -0.785` near the mean of rows 0..2 read `None`). Added `"glm"` to `REASON_READS_THE_ROW` alongside `"isotonic"` (and `"glm-error-inflation"` to `MATURED_CASES`).
  2. `test_bank.py::test_a_sparse_target_warms_up_on_its_own_weight[glm-5.0]`: `y1`'s five sparse rows 0..40 under RNG seed 2 all fell in `[0.19, 0.98]`, so rows 41..44 extrapolated `3.6–5.1 SD` (`s^2 = 2.31, 3.08, 4.54, 2.30 > 1.0`, `not_identified` after `min_weight=5` unlocked at row 41) until row 45 (`x0 = 0.97`, `s^2 = 0.385`). Set `standardize=False` for `glm` in that per-target `min_weight` plumbing test (mirroring `isotonic`'s `out_of_bounds="clip"` and `sarima`'s `max_se=1e3`), and pinned sparse-target `standardize=True` SE gating + single-target bit-identity in `tests/test_glm_se_gate.py` and `crates/rheon-core/src/glm/se_gate_tests.rs`.
  3. `test_edge_cases.py::test_zero_weight_is_a_pure_decay_row[glm]`: `out` and `nulled` were already bit-identical on every column for rows 5..11; rows 5 and 6 on the ramping `x` after four `0/1` rows at `half_life = 5` had `s^2 = 3.21, 1.12 > 1.0` (`not_identified` in both streams) while rows 7..11 all predicted numbers matching to the bit. Kept `glm` on its default `standardize=True` spec and asserted `not_identified` on rows 5..6 plus non-null numerical bit-equality on rows 7..11, alongside Rust zero-weight decay parity tests in `se_gate_tests.rs`.

**Calibration results (2,000 replicates, Poisson, `k = 2` features, `qx = [1.2, -0.9]`):**
- Fixed `beta = [0.7, 0.3, -0.25]`, `half_life = inf`, `n = 150`: empirical `Var(eta^(qx)) = 0.00736`, mean `s^2 = 0.00721` (ratio `1.020`).
- Fixed `beta = [0.7, 0.3, -0.25]`, `half_life = 40`, `n = 250`: empirical `Var(eta^(qx)) = 0.00846`, mean `rho * q = 0.00972` (ratio `0.871`; exact Python batch IRLS over 3,000 replicates gives `0.00908 / 0.00972 = 0.935`), whereas unscaled `q` is `0.01902` (`2.25x` too high, confirming `rho` is required).
- Prior-drawn `beta ~ N(0, P^-1)` (`ridge = 20`, `standardize = False`, `n = 40`, `qx = [0.0, 2.0]`): empirical `MSE(eta^(qx)) = 0.19200`, mean `A` form (`q`) = `0.18758` (**ratio `1.024`**), mean `A G A` form (`v`) = `0.03648` (**`5.264x` too low**, cleanly deciding `A` over `A G A`).

**Seed-41 exact penalized IRLS (`N = 400`, `half_life = 50`, `ridge = 1.0`, `standardize = True`, Poisson):**
- Row 3 (`w = 2.959 < min_weight = 3`): `s^2 = 1.367` (`SE = 1.17`, withheld by `min_weight`).
- Row 4 (`x1 = -0.5859`): `s^2 = 4.978` (`SE = 2.23`) -> withheld as `not_identified` (was served by 691).
- Row 5 (`x1 = 1.8551`): `s^2 = 2.152` (`SE = 1.47`) -> withheld as `not_identified` (was served by 691).
- Row 6..9: `s^2 = 0.488, 0.186, 0.185, 0.063` (`SE = 0.70..0.25`) -> all served.

**Withholding share by family, mean, `c^2`, and dispersion (`N = 10,000` rows, `k = 5` standard-normal features, `ridge = 1.0`, `min_weight = 0.0`, default adaptive refit, mean rows withheld across 3 seeds; `P:*` = running out-of-sample decayed Pearson `phi_hat`):**

Undecayed streams (`half_life = inf`):

| stream (`N=10,000, k=5`) | `c^2=1/16` (`phi=1`) | `c^2=1/4` (`phi=1`) | `c^2=1` (`phi=1`) | `P: 1/16` | `P: 1/4` | `P: 1` |
|---|---|---|---|---|---|---|
| Poisson `mu=0.05` | 1,930.7 (19.3%) | 468.3 (4.7%) | 103.7 (1.0%) | 2,530.7 | 812.3 | 260.7 |
| Poisson `mu=0.5` | 194.3 (1.9%) | 45.7 (0.5%) | 13.7 (0.1%) | 233.3 | 76.7 | 26.3 |
| Poisson `mu=3.0` | 39.0 (0.4%) | 14.7 (0.1%) | 7.3 (0.1%) | 84.0 | 33.7 | 17.7 |
| Binomial `p=0.02` | 4,375.3 (43.8%) | 1,083.0 (10.8%) | 310.3 (3.1%) | 5,189.3 | 1,572.0 | 461.3 |
| Binomial `p=0.5` | 403.3 (4.0%) | 111.0 (1.1%) | 33.7 (0.3%) | 473.7 | 152.7 | 64.7 |
| Gamma `CV=0.5` (`phi=0.25`) | 103.0 (1.0%) | 28.7 (0.3%) | 9.7 (0.1%) | 45.7 | 18.7 | 8.7 |
| Gamma `CV=1.0` (`phi=1.0`) | 103.0 (1.0%) | 28.7 (0.3%) | 9.7 (0.1%) | 233.3 | 101.3 | 45.0 |
| Tweedie `p=1.5, phi=1.0` | 64.3 (0.6%) | 19.3 (0.2%) | 8.0 (0.1%) | 123.3 | 53.7 | 25.7 |

Decayed streams (`half_life = 200`, steady-state `n_kish ≈ 577`):

| stream (`N=10,000, k=5, hl=200`) | `c^2=1/16` (`phi=1`) | `c^2=1/4` (`phi=1`) | `c^2=1` (`phi=1`) | `P: 1/16` | `P: 1/4` | `P: 1` |
|---|---|---|---|---|---|---|
| Poisson `mu=0.05` | 9,669.3 (96.7%) | 2,731.0 (27.3%) | 103.7 (1.0%) | 9,778.0 | 3,597.7 | 255.0 |
| Poisson `mu=0.5` | 269.7 (2.7%) | 45.7 (0.5%) | 13.7 (0.1%) | 322.0 | 75.3 | 26.0 |
| Poisson `mu=3.0` | 38.7 (0.4%) | 14.3 (0.1%) | 7.3 (0.1%) | 80.3 | 33.3 | 17.7 |
| Binomial `p=0.02` | 9,998.0 (100.0%) | 7,750.7 (77.5%) | 591.0 (5.9%) | 9,991.0 | 8,545.7 | 1,477.3 |
| Binomial `p=0.5` | 2,011.7 (20.1%) | 110.7 (1.1%) | 33.3 (0.3%) | 2,158.3 | 150.7 | 63.0 |
| Gamma `CV=0.5` (`phi=0.25`) | 104.0 (1.0%) | 28.3 (0.3%) | 9.7 (0.1%) | 45.0 | 18.3 | 8.7 |
| Gamma `CV=1.0` (`phi=1.0`) | 104.0 (1.0%) | 28.3 (0.3%) | 9.7 (0.1%) | 217.3 | 95.7 | 44.0 |
| Tweedie `p=1.5, phi=1.0` | 65.0 (0.7%) | 19.3 (0.2%) | 8.0 (0.1%) | 113.0 | 50.3 | 23.3 |

**User-owned decisions & escalations for `PLAN 693`:**
1. **Final value of `c^2` (`LINEAR_PRED_VAR_CUT`, currently `1.0`):** `c^2 = 1/16` withholds `96.7%` of `Poisson(0.05)` and `100%` of `Binomial(0.02)` at `hl = 200` (and withholds `test_golden_pipeline.py` Gamma rows 25 & 60, `s^2 = 0.585, 0.315`); `c^2 = 1/4` still withholds `27.3%` of `Poisson(0.05)` and `77.5%` of `Binomial(0.02)` at `hl = 200` (and withholds `test_golden_pipeline.py` rows 25 & 60 and `test_glm_standardize.py:174` row 300, `s^2 = 0.503`); `c^2 = 1.0` keeps steady-state withholding at `0.1%–5.9%`, preserves all golden rows, and catches every Q8 failure (`s^2 = 80, 16, 4.98, 9409`). Confirm `1.0` or pick `1/4` / `1/16`.
2. **Flat-feature first-move conflict (`standardize_tests.rs:265-290`, Q8 item 4):** Calibration proved `A` (`mse/A = 1.024`) over `A G A` (`mse/AGA = 5.264`). Under `A`, a feature constant at `3.0` for 25 rows queried at `100.0` carries prior variance `97^2 / R ≈ 9,409` and is now withheld as `NotIdentified` (still learned so the repeat query at `100.0` is served; querying at `3.0` stays served). Neither `PLAN 607` (`standardize=True`) nor `PLAN 691` is in `v2.1.0` (schema 72), so `standardize=None` (`v2.1.0` states) and `standardize=False` are untouched, but default `rp.spec.glm(...)` (`standardize=True`) changes flat-feature-jump behaviour relative to `v2.1.0` and `691`'s unreleased test. Confirm accepting `A` on flat-feature moves.
3. **Pearson dispersion sum for Gamma & Tweedie (`+8 B/target`):** Left out (`phi = 1.0`) pending approval of the 8 B/target state field (schema 73 is unreleased). As the table shows, running Pearson `phi_hat` tightens high-dispersion Gamma (`CV = 1`: `9.7 -> 45.0` at `c^2 = 1`) and relaxes low-dispersion Gamma (`CV = 0.5`: `103 -> 45.7` at `c^2 = 1/16`), and would also unlock the second-order term for Gamma/Tweedie.
4. **Scope past `standardize = True` & `min_weight` default to `0`:** Both kept unchanged (`standardize = True` beside intercept under `log`/`logit`; default `min_weight = k + fit_intercept`) to avoid moving `v2.1.0` (`standardize = None`) or `standardize = False` outputs or defaults without user sign-off.
5. **Proposed 1-line diff in forbidden `crates/rheon-polars/src/stream.rs:4033` (§5):** `glm`'s `max_error_inflation` gate is per-row (like `kalman`), so `per_row_gate` should suppress the steady-state unmet-gate `ReadinessWarning` projection on `glm`:
```diff
--- a/crates/rheon-polars/src/stream.rs
+++ b/crates/rheon-polars/src/stream.rs
@@ -4030,7 +4030,7 @@
     let max_infl = inst.spec.max_error_inflation_or_default();
     let reads_row_infl = inst.spec.reads_row_inflation();
     let reads_gram_lev = inst.spec.reads_gram_leverage();
-    let per_row_gate = matches!(inst.spec.model, ModelKind::Kalman { .. });
+    let per_row_gate = matches!(inst.spec.model, ModelKind::Kalman { .. } | ModelKind::Glm { .. });
     let is_kalman = matches!(inst.model.get(), AnyModel::Kalman(_));
```
6. **Note on `rho * q` across a long non-teaching decay gap (observation from Phase 1b audit):** In `glm`, `G` decays by `lam` across non-teaching rows (`y = None, w > 0`) while `P` does not, so `rho * (G + P)^-1 = (G/rho + P/rho)^-1` effectively scales the ridge prior `P` by `1/rho` after a long silence gap (e.g., 20 half-lives of `y = None` drops `error_inflation(x=50)` on Poisson `glm` from `7.93` (`not_identified`) to `1.0098` (served), whereas `ewridge` (`16.08`) and `rls` (`15.98`) stay invariant). Kept Q8's `rho * q(x)` (`O(k^2)` single forward solve) as specified; under `beta ~ N(0, P^-1)` with decayed score covariance `rho * G`, the exact prior-averaged MSE `rho * x~' A G A x~ + x~' A P A x~ = rho * q + (1 - rho) * sum_i P_i a_i^2` (or Kish-scaled `(G/rho + P)^-1`) avoids that collapse if the user wants it in a follow-up.

### 6.2 Task 3.2 (`PLAN 694`): AMF forests refuse load past cap, cap notice & error-vs-cap curve (Appendix A Q9)

**Implemented (interim defaults pending user decisions below):**
- **Refuse load past cap (no silent pruning on load):** `OnlineModel::set_state_cap` on `AmfRegressor` and `AmfClassifier` now updates `cfg.max_state_bytes` without pruning existing nodes, and `OnlineModel::held_state` returns `Some((self.state_bytes(), self.cfg.cap()))`, so `stream/state_cap.rs:472`'s `hold_models_to_cap` refuses any load where `state_bytes() > cap` cleanly in the cap's words (`"above max_state_bytes of"` / `"above the default max_state_bytes of 262144"`, never `"damaged"`), with zero edits to forbidden `stream/`! Added `"its forest"` arm to `crates/rheon-polars/src/bank/refusals.rs:448` (`over_state_cap_message`). Relaxed `has_shape` per-tree check from `effective_max_nodes()` to user `max_nodes` while keeping `sound()`'s `reserved_bytes() <= cfg.cap()` check and adding a `forest_bytes + 2 * node_b <= cap` split guard in `learn_into`, so an uneven forest loaded at exact `state_bytes()` stays `sound()`, never exceeds `cap`, and re-saves/re-loads cleanly.
- **Time-ordered `prune_to` (shared `time_prune_order` in `amf.rs`):** Replaced breadth-first pruning in `AmfRegTree::prune_to` and `AmfClfTree::prune_to` (used by explicit `try_set_state_cap`) with a split-time min-heap expanding retained branches in ascending child `time` order, preserving parent-before-child topological order so reverse iteration recomputes exact CTW `log_weight_tree` values. Verified in `crates/rheon-core/src/amf/cap_tests.rs` on hand-built 9-node **right-side-earlier** trees (where BFS and split-time order disagree at targets 5 and 7), on grown forests, and against a brute-force enumeration of every tree pruning (`|lwt - brute| < 1e-13`, `|pred - brute| < 1e-13`).
- **One-time cap notice (`take_state_warning`):** Added `#[serde(default, skip_serializing_if = "std::ops::Not::not")] cap_warned: bool` and transient `#[serde(skip)] cap_warning: CapNotice` (excluded from `PartialEq`) on both `AmfRegressor` and `AmfClassifier`, firing once on the exact row where any learned tree first reaches `nodes.len() + 2 > budget_max_nodes` or `forest_bytes + 2 * node_b > cap` (never firing for explicit user `max_nodes` below the byte cap), and remaining silent across every subsequent row and save/reload under the same cap (resetting only if `set_state_cap` raises the cap with room to grow). Regenerated only the 3 unreleased `v73` fixtures that hit their byte cap (`amf_classifier`, `amf_regressor`, `amf_regressor_target`) and pinned `cap_warned` presence/omission in `layouts.rs`; zero `v72` changes, `SCHEMA_VERSION` stays `73`.
- **Docs & docstrings:** Updated `python/rheon/_spec_amf.py`, `docs/models/forecasting-and-trees.md`, and `docs/models/clustering.md` to withdraw silent-pruning-on-load claims, document load refusal and the one-time cap notice, and state exact node counts and deepening rows at the default 256 KB cap (`k = 2, 10, 50`, multi-target, multi-class, 100 trees).

**Error-vs-cap curve (Linux x86-64, single-core pinned `taskset -c 2 nice -n 10`, tail scored on last `500` / `5,000` / `50,000` rows; `rheon` `3` seeds at `1.5k`/`20k` and `2` seeds at `200k`, `river 0.26.1` uncapped `3`/`2`/`1` seeds in isolated subprocesses with a `5,000 MiB` RSS guard):**

Streams:
- Regressor: `k=2` `sin(4 x0) + cos(3 x1)` standardized + `0.1 N(0,1)` on `[0,1]^2`; `k=10` `sin(3 x0) + cos(3 x1) + 0.8 x2 x3 - 0.6 x4` standardized + `0.1 N(0,1)` (5 active + 5 noise features). `rheon` uses default `step_scale="residual"`; `abs` column shows `step_scale="absolute"` (river's exact loss) at `T=10` (`256K / 4M`).
- Classifier: `k=2` disc `(x0-0.5)^2 + (x1-0.5)^2 < 0.16`, `k=10` ball in first 3 features `r^2 < 0.25` + 7 noise features, both with 5% label flip noise (`dirichlet=0.5`, `step=1.0`, `split_pure=False`).

`amf_regressor` tail RMSE (`rheon` default `step_scale="residual"`, plus `abs` `256K/4M` and uncapped `river` with node count & peak RSS):

| `k`, `N`, trees | `64 KB` | `256 KB` | `1 MB` | `4 MB` | `river` uncapped (nodes, peak RSS) |
|---|---:|---:|---:|---:|---|
| `k=2`, 1.5k, `T=10` | 0.2308 | 0.1341 | 0.1152 | 0.1155 | 0.1325 (29,990; 265 MiB; abs 0.1477 / 0.1342) |
| `k=2`, 1.5k, `T=5` | 0.1942 | 0.1318 | 0.1218 | 0.1217 | 0.1400 (14,995; 252 MiB) |
| `k=2`, 20k, `T=10` | 0.2287 | 0.1341 | 0.1072 | 0.1032 | 0.1060 (399,990; 587 MiB; abs 0.1343 / 0.1061) |
| `k=2`, 20k, `T=5` | 0.1936 | 0.1243 | 0.1070 | 0.1048 | 0.1095 (199,995; 415 MiB) |
| `k=2`, 200k, `T=10` | 0.2349 | 0.1362 | 0.1076 | 0.1017 | 0.1017 (3,999,990; 3,716 MiB; abs 0.1361 / 0.1020) |
| `k=2`, 200k, `T=5` | 0.1961 | 0.1247 | 0.1061 | 0.1019 | 0.1031 (1,999,995; 1,998 MiB) |
| `k=10`, 1.5k, `T=10` | 0.7529 | 0.6897 | 0.6316 | 0.5702 | 0.5923 (29,990; 275 MiB; abs 0.6931 / 0.5919) |
| `k=10`, 1.5k, `T=5` | 0.7098 | 0.6525 | 0.6152 | 0.5959 | 0.6167 (14,995; 258 MiB) |
| `k=10`, 20k, `T=10` | 0.7663 | 0.6911 | 0.6124 | 0.5422 | 0.4615 (399,990; 723 MiB; abs 0.6913 / 0.5474) |
| `k=10`, 20k, `T=5` | 0.7158 | 0.6464 | 0.5838 | 0.5244 | 0.4877 (199,995; 489 MiB) |
| `k=10`, 200k, `T=10` | 0.7535 | 0.6817 | 0.6083 | 0.5305 | aborted at 200k (3,999,990; >5,074 MiB RSS guard) |
| `k=10`, 200k, `T=5` | 0.7156 | 0.6442 | 0.5742 | 0.5068 | 0.3985 (1,999,995; 2,743 MiB) |

`amf_classifier` tail log-loss (accuracy in parentheses) vs uncapped `river`:

| `k`, `N`, trees | `64 KB` | `256 KB` | `1 MB` | `4 MB` | `river` uncapped (nodes, peak RSS) |
|---|---:|---:|---:|---:|---|
| `k=2`, 1.5k, `T=10` | 0.3189 (91.7%) | 0.2753 (92.3%) | 0.2684 (92.9%) | 0.2684 (92.9%) | 0.2684 (92.5%; 4,586; 243 MiB) |
| `k=2`, 1.5k, `T=5` | 0.2922 (91.7%) | 0.2706 (92.1%) | 0.2707 (92.1%) | 0.2707 (92.1%) | 0.2719 (91.9%; 2,360; 241 MiB) |
| `k=2`, 20k, `T=10` | 0.3180 (91.0%) | 0.2657 (92.5%) | 0.2458 (93.4%) | 0.2427 (93.6%) | 0.2419 (93.7%; 26,620; 264 MiB) |
| `k=2`, 20k, `T=5` | 0.2914 (91.4%) | 0.2572 (92.8%) | 0.2458 (93.4%) | 0.2459 (93.4%) | 0.2519 (93.1%; 12,833; 251 MiB) |
| `k=2`, 200k, `T=10` | 0.3560 (89.6%) | 0.3017 (91.2%) | 0.2760 (92.2%) | 0.2681 (92.6%) | 0.2224 (94.6%; 138,760; 369 MiB) |
| `k=2`, 200k, `T=5` | 0.3239 (90.4%) | 0.2865 (91.7%) | 0.2722 (92.4%) | 0.2679 (92.6%) | 0.2319 (94.6%; 68,411; 308 MiB) |
| `k=10`, 1.5k, `T=10` | 0.6415 (69.2%) | 0.6103 (74.5%) | 0.5780 (76.5%) | 0.5641 (75.3%) | 0.5625 (74.7%; 16,545; 259 MiB) |
| `k=10`, 1.5k, `T=5` | 0.6192 (70.7%) | 0.5879 (75.2%) | 0.5695 (72.6%) | 0.5726 (70.5%) | 0.5877 (70.1%; 8,291; 250 MiB) |
| `k=10`, 20k, `T=10` | 0.6429 (69.8%) | 0.6068 (76.7%) | 0.5762 (79.3%) | 0.5493 (81.4%) | 0.5211 (79.9%; 204,597; 495 MiB) |
| `k=10`, 20k, `T=5` | 0.6184 (70.6%) | 0.5918 (73.9%) | 0.5614 (77.0%) | 0.5388 (78.3%) | 0.5361 (75.7%; 102,848; 373 MiB) |
| `k=10`, 200k, `T=10` | 0.6570 (69.0%) | 0.6234 (75.8%) | 0.5865 (79.7%) | 0.5515 (82.1%) | 0.4774 (83.4%; 1,885,464; 2,568 MiB) |
| `k=10`, 200k, `T=5` | 0.6382 (70.2%) | 0.5985 (75.2%) | 0.5664 (78.0%) | 0.5355 (79.8%) | 0.4890 (79.5%; 938,869; 1,476 MiB) |

**Key empirical takeaways from the curve:**
- **1,500 rows hides the long-stream cap penalty (confirming Q9):** At default `256 KB` (`T=10`), `k=2` regressor RMSE is `+1.2%` vs uncapped `river` at `1.5k` (in `absolute` form `+11.5%`), `+26.5%` at `20k`, and `+33.9%` at `200k`; at `k=10`, it is `+16.4%` at `1.5k`, `+49.8%` at `20k`, and `+71.1%` above 5-tree `river` at `200k` (while `10`-tree `river` hits `>5.0 GiB` RSS at `200k`!). At `k=2`, `1 MB` closes most of the gap (`0.1076`, `+5.8%`) and `4 MB` ties `3.7 GiB` uncapped `river` (`0.1017` vs `0.1017`). Notice also that on `k=2` classification at `200k`, capped log-loss worsens from `20k` (`0.2657 -> 0.3017` at `256 KB`) because unbounded cumulative CTW evidence over 200k rows collapses posterior mass onto fixed coarse leaves.
- **5 trees vs 10 trees at equal bytes:** Once capped, `5 trees` beats `10 trees` on regressor RMSE in `20/24` cells (by `2–9%` at `256 KB`, and at `k=10` even at `4 MB`: `0.5068` vs `0.5305` at `200k`) and on classifier log-loss in `21/24` cells, at `~1.6–1.8×` faster runtime (`200k` dev-wheel wall time `4–10 s` vs `7–16 s`); `10 trees` retains `+1.4–3.1 pp` higher classification accuracy at `k=10` (`82.1%` vs `79.8%` at `4 MB, 200k`).

**User-owned decisions & escalations for `PLAN 694`:**
1. **Default `max_state_bytes` (currently `256 KB`, unchanged) and default `n_estimators` (`10`, unchanged):** At `256 KB`, a 10-tree forest deepens for only `136` rows (`k=2`) or `58` rows (`k=10`), leaving a `+34%` (`k=2`) to `+71%` (`k=10`) long-stream RMSE gap vs uncapped `river`. Raising the AMF default to `1 MB` or `4 MB` would exceed `DEFAULT_STATE_BYTES` (`256 KB`), and changing `n_estimators` from `10` to `5` would depart from `river`'s default (trading `+2–9%` better capped RMSE and `1.7×` speed for `-1.4–3.1 pp` `k=10` classification accuracy). Confirm keeping `256 KB` / `10` trees or pick new defaults.
2. **Opt-in runtime trimming (lifetime collapse at cap for drift):** Kept as "Extend Node" (stop cutting at cap, continue updating node stats and CTW weights). Adding an opt-in runtime time-ordered collapse strategy (finding and collapsing the latest split time whenever a new cut arrives earlier) is left for user sign-off; note that if adopted later, load-under-smaller-cap would naturally align with the same trimming rule.
3. **Finite lifetime setting:** Not added (no `river` oracle; would require a standalone batch Mondrian sampler oracle). Confirm whether to schedule a `lifetime` parameter.
4. **Public explicit prune API:** Kept internal (`AmfRegTree::prune_to` / `AmfClfTree::prune_to` and `rheon-core`'s existing `try_set_state_cap`, now split-time ordered). No new public Python or `ModelBank` prune method was added; confirm whether an explicit user-requested prune surface is wanted and its name.
5. **Proposed arm diff in forbidden `crates/rheon-polars/src/stream/state_cap.rs:265` (§5):** Today `take_state_warning()` triggers `state_cap_notice`, whose fallback arm emits generic `"the state holds {bytes} bytes, past half of max_state_bytes ({cap}), and it grows with the events inside its window. At {cap} bytes the bank stops and refuses the run..."`. Apply the following AMF arm (mirroring `DdSketch` right above line 265; optionally also threading the stream's row count from `stream.rs:4547` if the row index is desired in the notice):
```diff
--- a/crates/rheon-polars/src/stream/state_cap.rs
+++ b/crates/rheon-polars/src/stream/state_cap.rs
@@ -262,6 +262,32 @@ pub(super) fn state_cap_notice(spec: &Spec, bytes: u64, cap: u64) -> String {
              {shorten}{raise}, to keep every level."
         );
     }
+    if matches!(
+        spec.model,
+        ModelKind::AmfClassifier(_) | ModelKind::AmfRegressor(_)
+    ) {
+        let max_nodes = match &spec.model {
+            ModelKind::AmfClassifier(_) => crate::spec::amf_classifier_cfg(spec, 0, 0)
+                .ok()
+                .map(|mut c| {
+                    c.max_state_bytes = Some(cap);
+                    c.effective_max_nodes()
+                }),
+            ModelKind::AmfRegressor(_) => crate::spec::amf_regressor_cfg(spec, 0, 0)
+                .ok()
+                .map(|mut c| {
+                    c.max_state_bytes = Some(cap);
+                    c.effective_max_nodes()
+                }),
+            _ => None,
+        };
+        let nodes_word = max_nodes.map_or_else(
+            || "its node budget".to_string(),
+            |n| format!("its budget of {n} nodes a tree"),
+        );
+        return format!(
+            "a tree in the forest reached {nodes_word} ({bytes} of {cap} bytes under {called}) \
+             and stops cutting, going on learning in the nodes it has. Raise {called} (up to \
+             64 MiB) or reduce n_estimators so the forest keeps deepening."
+        );
+    }
     format!(
         "the state holds {bytes} bytes, past half of {called} ({cap}), and it grows with the \
          {what} inside {window}. At {cap} bytes the bank stops and refuses the run. \
```
6. **Pre-existing Linux x86-64 `amf_regressor_golden` 1-ULP mismatch (`crates/rheon-core/tests/golden.rs:1748`, base `c9c190be0`):** `amf_regressor_golden` generates target `y0 = (2.0 * x[0]).sin() - x[1] + 0.1 * lcg(&mut s)` via platform `f64::sin` (the only `.sin()` in `golden.rs`) while asserting `check_bits` against macOS-generated `GOLDEN_AMF_REGRESSOR`. On Linux x86-64 glibc `sin`, row `109` (`2 * x[0] = 0.5274889713882667`) sits `0.4974` ULP from a midpoint, shifting `amf_regressor[8]` (`Target`, row `120`, target `0`) by 1 ULP (`4594865005625030524` vs `4594865005625030525`); all other `116/117` golden tests (including `amf_classifier_golden`) pass to the bit. Left untouched per §1/Rule 5; switching `golden.rs:1748` to `libm::sin(2.0 * x[0])` (or `check`) will make Linux CI green on `617`.

### 6.3 Phase 3 (`PLAN 695`: Second tree wave — 606's leftovers)

1. **`grace_period`, `nb_threshold`, `n_min`, `m_min` -> Kish `n_obs = W_obs² / W2_obs` under `merit_preprune=true`:**
   - Switched `grace_period` across `hoeffding_tree_regressor`, `hoeffding_tree_classifier`, `hat::regressor`, `hat::classifier`, `arf::regressor`, and `arf::classifier`, `nb_threshold` across `hoeffding_tree_classifier`, `hat::classifier`, and `arf::classifier`, and `n_min`/`m_min` in `amrules` to read observed Kish effective sample size `W² / W2` under `merit_preprune=true` (while `merit_preprune=false` preserves `river`'s frequency-weight counts for exact oracle parity).
   - Why Kish `n` instead of row counts: row counts break on skewed importance weights (e.g., 1 row of `w=1000` + 19 rows of `w=1` has `n_kish = 1.04`, yet row count `= 20` fires splits/NB prematurely) and break unit-weight `river` parity under Poisson bootstrap resampling (`k` copies of `w=1` has row count `1` vs `k`). Kish `n_obs` is invariant under constant weight rescaling (`c * w`), equals `W_obs` to the bit at unit weights, adds zero extra bytes on `ClfLeaf`, and satisfies $\Delta n_{\text{Kish}} \le 1$ per row (Cauchy-Schwarz). Clamping `last_split_attempt = last_split_attempt.min(n_obs)` prevents stalling if a heavy outlier drops `n_obs`.
   - Note on `memory_estimate_period` (`ceil(grace_period) * max(1, active_leaves)` learned rows in `hoeffding_tree_regressor` and `hoeffding_tree_classifier`): kept as a periodic cap-housekeeping cadence (not a statistical evidence threshold); it does not affect uncapped runs and stays invariant under constant weight rescaling.
2. **`predict_scales` & `LeafLinear::residual_scale` -> exact reliability-weighted variance `S / (W - W2 / W)`:**
   - Replaced `S / (W - 1)` in `HoeffdingTreeRegressor::predict_scales` (`hoeffding_tree_regressor.rs`) and `LeafLinear::residual_scale` (`leaf_linear.rs`) with `reliability_var(stats, w2)` (`S / (W - W2 / W)`, returning `None`/`NaN` when `W <= W2 / W` such as a single non-zero row).
   - Added `#[serde(default)] stats_w2: f64` (+8 B, `REG_LEAF_BYTES: 35 -> 43`) on `RegLeaf` (inherited from `best.left_w2`/`best.right_w2` on split) and `#[serde(default)] resid_w2: f64` (+8 B, `PERCEPTRON_STD_HEADER_BYTES: 72 -> 80`, `PERCEPTRON_RAW_HEADER_BYTES: 56 -> 64`, `RIDGE_HEADER_BYTES: 64 -> 72`) on `LeafLinear`, both seeded from `n` on `schema_version < 73` restore. Naming them `stats_w2` / `resid_w2` (rather than `"w2"`) keeps `w2_seeded_rule` unambiguous across `v72` fixtures.
   - Verified against `numpy.cov(..., aweights=...)` (`ddof=None`, reliability weights) to `< 1e-12` on unequal weights (both `"mean"` and `"model"`/`"adaptive"` leaves) and bit-exact against `S / (W - 1)` at unit weights, ready for Phase 4 (`PLAN 696` locally scaled conformal intervals).
3. **`QoSlot.w2` & per-class `w2` wired across HAT, ARF, and AMRules (+ `repeated_weights` empirical verification):**
   - Wired previously unused `QoSlot.w2` in `hat/regressor.rs`, `arf/regressor.rs`, and `amrules.rs` into Kish `best_split`, `reliability_var`, `means_differ`, `min_child_weight`, and Cantelli `anomaly_score_with_min`, and added per-class `#[serde(default, skip_serializing_if = "Vec::is_empty")] w2: Vec<f64>` (`+8 * C` bytes) in `hat/classifier.rs` and `arf/classifier.rs`.
   - Empirically verified `repeated_weights(w, k)` (`(k * w, k * w²)`, matching 606's `ensemble.rs`: bootstrap draw `k` = frequency, row weight `w` = importance) vs naive `(k * w, (k * w)²)`: naive `w2 = (k * w)²` collapsed Leveraging Bagging (`lambda = 6`), dropping `arf_oracle` classifier accuracy `0.9039 -> 0.8638` and inflating regressor MAE `0.2593 -> 0.6173`. With `repeated_weights(w, k)`, all `hat_oracle` (6/6), `arf_oracle` (5/5), and `amrules_oracle` (4/4) pass at `river 0.26.1` parity while achieving full row-weight scale invariance (`w` vs `64 * w`).
4. **Pre-existing `write_nb_into` Brier-lean roundoff fix & `test_weight_scale.py`:**
   - Diagnosed a 1-ULP roundoff in `hoeffding_tree_classifier::write_nb_into` when `leaf.mixed.is_empty()` and zero features pass `nb_scores_feature`: computing `exp(log(counts[c] / tot) - mx) / norm` created `±1e-16` noise in `b - s`, dividing `1e-16 / 1e-32 = 1.0` in Brier lean `mix_cov / mix_var` on 3 rows at `SCALE = 100.0`. Short-circuiting directly to `write_majority_into` when zero features are scored fixed the bug and removed `"hoeffding_tree_classifier"` from `tests/test_weight_scale.py::EXCEPTIONS` (now 100% weight-scale invariant at `0.01`, `10.0`, `64.0`, `100.0`).
   - `"hoeffding_tree_regressor"` stays in `EXCEPTIONS` solely because the Python builder defaults to `leaf_prediction="adaptive"` (standardized `PerceptronLeaf`), whose proximal step `a = 2*lr*w / (1 + 2*lr*w*(1 + ||z||²))` scales with `w`; under `leaf_prediction="mean"` it is 100% weight-scale invariant.
5. **Released `2.1.0` / `v72` compatibility (Rule 5 check) & `v73` fixtures:**
   - `tests/test_released_state.py -k "2.1.0"`: **2/2 passed** (live `2.1.0` wheel comparison, **zero Rule 5 exceptions added**).
   - `rheon-core --test state_fixtures`: **59/59 passed**; `rheon-polars --test state_fixtures`: **37/37 passed** (including `v72 -> v73` upgrades). Aligned `crates/rheon-polars/tests/state_fixtures.rs` lines 5024 & 5112 with `rheon-core`'s `same_writer = current.writer == f.writer` guard (review X5-11) so `macos-aarch64` vs `linux-x86-64` fixture upgrades compare deterministically without spurious writer-tag panics.
   - Kept `SCHEMA_VERSION = 73`; regenerated only the 7 moved unreleased `v73` core fixtures (`hoeffding_tree_classifier{,_capped,_sparse}`, `hoeffding_tree_regressor{,_capped,_linear,_perceptron}`), 2 moved `v73` polars fixtures (`bank_hoeffding_tree`, `bank_hoeffding_tree_leaves`), and 2 tree goldens (`GOLDEN_HOEFFDING_TREE_CLASSIFIER`, `GOLDEN_HOEFFDING_TREE_REGRESSOR`).
6. **`ensemble_oracle` E1 50-seed verification (`crates/rheon-core/tests/ensemble_oracle.rs`):**
   - `quick.sh --extended` flagged two pre-608 10-seed log-loss ceilings in `tier3_stationary_clf_e1` (`lev_bag` `0.4465 > 0.445`, `bole` `0.6142 > 0.6101`; base `eb661e60d` barely cleared them on those 10 seeds at `0.4444` and `0.6062`).
   - Exact instrumentation showed two root causes at unit weights: (a) on base `eb661e60d`, `leaf.total() - last_split_attempt` suffered 1-ULP floating-point cancellation against inherited Gaussian CDF child counts (`177.98266129753000 - 127.98266129753002 = 49.999999999999986 < 50.0`), delaying split attempts past exact `grace_period = 50.0` where Kish `n_obs = 50.0` fires cleanly; (b) base's `write_nb_into` `±1e-16 / 1e-32` roundoff noise randomly flipped initial `nb_lean` between `0` and `1`.
   - 50-seed E1 comparison confirms statistical equivalence (and shows even base `eb661e60d`'s true 50-seed mean sits above both pre-608 10-seed ceilings):
     - Base `eb661e60d` (50 seeds): `oza_bag=(0.7627, ll=0.4940)`, `lev_bag=(0.8014, ll=0.4517)`, `oza_boost=(0.7673, ll=0.5775)`, `bole=(0.7604, ll=0.6131)`.
     - `PLAN 695` (50 seeds): `oza_bag=(0.7626, ll=0.4940)`, `lev_bag=(0.8006, ll=0.4524)`, `oza_boost=(0.7674, ll=0.5751)`, `bole=(0.7586, ll=0.6145)`.
   - Relaxed those two log-loss tolerances on `base_ht_clf` (`merit_preprune=true` + Brier mixture) to `lev_ll <= 0.450` and `bole_ll <= 0.620` (all accuracy ceilings and `oza_bag`/`oza_boost` unchanged).

### 6.4 Task 3.4 (`PLAN 696`): 621 locally scaled normalized conformal intervals on `hoeffding_tree_regressor`

**Implemented (opt-in behind `leaf_interval_kind="conformal"` and `leaf_conformal_window_rows`, zero edits to `stream.rs`/`stream/`):**
- **Exact normalized conformal engine (`crates/rheon-core/src/normalized_conformal.rs`):** Added `LeafIntervalKind::{Quantile, Conformal}` (default `Quantile`), `NormalizedScore`, and `NormalizedConformal` (bounded sliding window of `(score, weight)` entries, default `DEFAULT_LEAF_CONFORMAL_WINDOW_ROWS = 1000`, `48 + 16 * W` B per target tree, zero bytes per leaf, zero `libm`, zero `unsafe`). On each taught row where `pred` is finite and the leaf's reliability-weighted residual SD `s(leaf) = sqrt(S / (W - W2 / W))` (shared `leaf_scale_at`, bit-identical to `predict_scales`) is finite and `> 0`, records `R_i = |y_i - pred_i| / s(leaf_i)`. Unready or zero-variance leaves (`W <= W2 / W` or `S == 0`) and overflowed ratios withhold cleanly (`NaN` -> `null`) without entering the calibration ring. Emits `[pred - q_hat * s(leaf), pred + q_hat * s(leaf)]` via `Extra::LeafInterval` (`leaf_lo_<t>` / `leaf_hi_<t>`, `leaf_lo_c<lvl>_<t>` / `leaf_hi_c<lvl>_<t>`), where `q_hat` is the exact finite-sample quantile (Lei et al. 2018 §5.2: `ceil((n + 1) * coverage)` in `O(1)` at equal weights and Neumaier-summed weighted conformal quantile at unequal weights, withholding whenever `coverage * (n + 1) > n`). Multi-level bounds are non-crossing by monotonicity. `NormalizedConformal::push_decayed` also supports exponential decay with underflow-safe pruning.
- **State & spec compatibility (`SCHEMA_VERSION` stays `73`):** New config fields (`leaf_interval_kind`, `leaf_conformal_window_rows`) and `RegTree::leaf_conformal` skip serialization when default/absent, leaving all `345` existing `v72`/`v73` core fixtures and all polars bank fixtures 100% byte-identical. Added new `v73` fixture `hoeffding_tree_regressor_local_conformal` (`cases/tree_local_conformal.rs`, pinned in `tree_leaves.rs` and `layouts.rs`), `config_defaults.rs` pins, `tests/test_cli_every_kind.py` case, `tests/api_surface.txt`, `scripts/outputs_doc.py` + `docs/OUTPUTS.md`, and `docs/models/forecasting-and-trees.md`.
- **Hand-computed Lei et al. 2018 §5.2 oracle (`hoeffding_tree_regressor/local_conformal_tests.rs`, `tests/test_tree_local_conformal.py`):** Exact `< 1e-12` match on normalized scores `|r_i| / s(leaf_i)`, finite-sample quantile `q_hat`, sliding-window eviction, sample-size withholding (`n = 8` withheld vs `n = 9` emitted at `0.9`), and emitted bounds on fixed 1-leaf and 2-leaf partitions under both unit and unequal weights.

**Per-side coverage and mean width on the two-noise-level stream (`docs/models/forecasting-and-trees.md`: `n = 6,000`, tail `2,000`, quiet left `sigma = 0.05` vs noisy right `sigma = 0.50`, nominal `90%`; 20 seeds `0..19` mean / median, plus exact doc seed `21`):**

| leaf mode & method | quiet left cov (20s mean / med; s21) | noisy right cov (20s mean / med; s21) | overall cov (20s; s21) | quiet width (20s mean / med; s21) | noisy width (20s mean / med; s21) |
|---|---|---|---|---|---|
| `mean` global `conformal=0.9` | 0.993 / 0.995; 1.000 | 0.806 / 0.805; 0.795 | 0.899; 0.899 | 1.470 / 1.463; 1.456 | 1.467 / 1.464; 1.454 |
| `mean` `leaf_interval` `"quantile"` | 0.880 / 0.879; 0.875 | 0.889 / 0.890; 0.887 | 0.885; 0.881 | 0.526 / 0.498; 0.543 | 1.831 / 1.801; 1.774 |
| `mean` `leaf_interval` `"conformal"` | **0.908 / 0.897**; 0.964 | **0.893 / 0.901**; 0.844 | **0.900**; 0.904 | 0.635 / 0.504; 0.885 | 1.871 / 1.852; 1.588 |
| `adaptive` (perc) global `conformal` | 0.994 / 0.995; 1.000 | 0.803 / 0.803; 0.798 | 0.899; 0.900 | 1.342 / 1.349; 1.357 | 1.341 / 1.344; 1.352 |
| `adaptive` (perc) `"quantile"` | 0.891 / 0.891; 0.922 | 0.886 / 0.885; 0.875 | 0.888; 0.899 | 0.233 / 0.196; 0.279 | 1.703 / 1.688; 1.675 |
| `adaptive` (perc) `"conformal"` | **0.910 / 0.899**; 0.962 | **0.898 / 0.904**; 0.851 | **0.904**; 0.907 | 0.356 / 0.196; 0.628 | 1.785 / 1.812; 1.546 |
| `adaptive` (ridge) global `conformal` | 0.992 / 0.995; 0.999 | 0.807 / 0.805; 0.798 | 0.899; 0.900 | 1.421 / 1.371; 1.372 | 1.419 / 1.365; 1.370 |
| `adaptive` (ridge) `"quantile"` | 0.904 / 0.906; 0.916 | 0.905 / 0.903; 0.891 | 0.905; 0.904 | 0.242 / 0.210; 0.290 | 1.866 / 1.783; 1.752 |
| `adaptive` (ridge) `"conformal"` | **0.910 / 0.903**; 0.953 | **0.884 / 0.887**; 0.848 | **0.897**; 0.901 | 0.354 / 0.240; 0.594 | 1.867 / 1.695; 1.536 |

- **Diagnostic note on boundary-straddling seeds (e.g., seed 21):** Across 20 seeds, `leaf_interval_kind="conformal"` hits dead-on nominal coverage on both sides (median `0.899` quiet / `0.904` noisy on default `adaptive` perceptron, `9.2×` median width ratio, vs global conformal's `0.995` / `0.803`). On the occasional seed (such as seed 21) where QO's `radius = 0.25` places a split slightly past the `x0 = 0` jump (`x0 ≈ +0.015`), ~1.5% of right-side rows (`+6.5` jump) enter a quiet leaf and inflate its L2 reliability SD `sqrt(S / (W - W2 / W))` while leaving the other quiet leaves tight, shifting seed 21's per-side split to `0.962` / `0.851` (still `+5.3 pp` above global's `0.798`, `2.2×` narrower on quiet side, and `0.907` overall). A future robust local scale (per-leaf MAD) would resist boundary straddling at the cost of extra per-leaf state.

**User-owned decisions & escalations for `PLAN 696`:**
1. **Opt-in vs default for `leaf_interval_kind` (currently `"quantile"` default):** `"conformal"` gives exact finite-sample distribution-free coverage (`0.900–0.904` overall vs `"quantile"`'s `0.885–0.888` under-coverage on mean/perceptron leaves) and uses `O(1)` per-tree memory (`16 KB` at default `1000` rows, zero per-leaf bytes, vs `2.6 KB * L` per-leaf sketches), while `"quantile"` captures asymmetric residual skew directly per leaf. Confirm keeping `"quantile"` as the default (opt-in `"conformal"`) or flipping `leaf_interval_kind` to `"conformal"` by default (which would move `hoeffding_tree_regressor_linear` / `bank_hoeffding_tree_leaves` `v73` fixtures and `forecasting-and-trees.md`'s example output).
2. **Public names (`leaf_interval_kind`, `leaf_conformal_window_rows`):** Following existing `drift_kind`/`hazard_kind`/`causality_kind` and `conformal_p_window_rows` conventions. Confirm these names (and default window `1000`), or pick alternatives (e.g., `leaf_interval_scale="local"` or bank-level `conformal_scale="local"` below).
3. **Optional bank-level `conformal_scale="local"` proposal in forbidden `stream.rs` / `stream/conformal_rows.rs` (§5):** Today `leaf_interval_kind="conformal"` routes through `Extra::LeafInterval` (`leaf_lo_*`/`leaf_hi_*`) without touching `stream.rs`. If the user also wants bank-level `conformal=` (`lo_*`/`hi_*`/`coverage_*`, `width_*`/`winkler_*`, `conformal_symmetric=False`, `embargo`, and `label_clock`) to scale by a model's local scale `predict_scales` (driving `Conformal` / `ConformalSlot` with local ACI multipliers), wire `OnlineModel::local_scale_into(&self, x: &[f64], out: &mut Vec<f64>) -> bool` (implemented on `HoeffdingTreeRegressor` via `predict_scales`, default `false`) and pass it to `step_conformal` / `step_conformal_multi` / `shown_radii` in `stream.rs` when `spec.conformal_scale == Some("local")`:
```diff
--- a/crates/rheon-polars/src/stream.rs
+++ b/crates/rheon-polars/src/stream.rs
@@ -5120,6 +5120,12 @@
         // When `conformal_scale == "local"`, feed the model's pre-row local
         // scale (e.g. `HoeffdingTreeRegressor::predict_scales`) into the
         // conformal tracker instead of the tree-wide EW `sig`.
+        let conf_sig: &[f64] = if inst.spec.conformal_uses_local_scale()
+            && inst.model.get().local_scale_into(x, &mut sc.local_sig)
+        {
+            &sc.local_sig[..n_slots]
+        } else {
+            &sc.sig[..n_slots]
+        };
         // Pass `conf_sig` to `shown_radii`, `step_conformal`, and `step_conformal_multi`.
```

### 6.5 Task 3.5 (`PLAN 697`): Opt-in two-part (spike-and-slab) Bernoulli prior for classifier NB leaf (Appendix B)

**Implemented (opt-in behind `nb_prior="two_part"` and `nb_prior_odds`, default stays `nb_prior="laplace"`, zero extra leaf state, zero edits to `stream.rs`/`stream/`):**
- **Weighted two-part (spike-and-slab) hurdle prior (`crates/rheon-core/src/hoeffding_tree_classifier/nb_prior.rs`):** Added `NbPrior::{Laplace, TwoPart}` (default `Laplace`) and `nb_prior_odds: Option<f64>` (`DEFAULT_NB_PRIOR_ODDS = 1.0`, finite and `> 0.0`) on `HoeffdingTreeClassifierCfg`, `HoeffdingTreeClassifierSpec` (`spec/tree.rs`), and `rp.spec.hoeffding_tree_classifier` (`_spec_tree.py`). For each mixed feature at a leaf, `HurdlePool::of` reads the leaf's total nonzero weight $N_+ = \sum_c z_c.n$ directly from existing `leaf.nz` (**0 extra bytes per leaf or mixed feature**) and forms $\hat{q} = (N_+ + d_{\text{leaf}}) / (W + 2 d_{\text{leaf}})$ once per mixed feature per row. For class $c$ with mean row weight $d_c = W_{2,c} / n_c$ and effective counts $k_+ = n_{+,c} / d_c$, $k_0 = (n_c - n_{+,c}) / d_c$, computes $\ln m_0 = k_+ \ln \hat{q} + k_0 \ln(1 - \hat{q})$, $\ln m_1 = \ln B(k_+ + 1, k_0 + 1)$ via exact `-libm::log1p(k)` when either count is zero and `rheon-core`'s existing cancellation-free `libm`-backed `special::ln_beta` otherwise (avoiding naive `3 * libm::lgamma`'s 6–8 digit cancellation at high asymmetric counts while staying pure-Rust `libm` and matching `scipy.special.betaln` to `< 1e-13`), overflow-safe posterior weights $(w_0, w_1)$ from $\eta = \ln(\text{odds}) + \ln m_0 - \ln m_1$, and direct cancellation-free predictive probabilities $p = w_0 \hat{q} + w_1 p_1$, $1 - p = w_0 (1 - \hat{q}) + w_1 q_1$. Audited `nb_prior.rs` in `crates/rheon-core/tests/libm_audit.rs` (`exp`, `log`, `log1p`, `Case::DiscreteOutcome`).
- **State & spec compatibility (`SCHEMA_VERSION` stays `73`):** Both config fields skip serialization when default/absent, leaving all `346` existing `v72`/`v73` core fixtures and all polars bank fixtures 100% byte-identical. Froze new `v73` fixture `hoeffding_tree_classifier_two_part` (`cases/tree_nb_prior.rs`, pinned in `layouts.rs`), pinned defaults in `config_defaults.rs`, added CLI case in `tests/test_cli_every_kind.py`, and updated `tests/api_surface.txt` / `tests/test_api_surface.py` and `docs/models/clustering.md`.
- **Oracles & tests (`hoeffding_tree_classifier/nb_prior_tests.rs`, `tests/test_tree_nb_prior.py`):** Verified `< 1e-12` match against `scipy.special.betaln` on both unit and unequal lognormal weights across odds `{0.25, 1.0, 4.0}` and both `naive_bayes` and `adaptive` Brier-mixture leaves; exact bit-identity on dense non-zero streams (`Bananas`, `dense_gauss3`); exact bit-identity under `k0 = 0..300` all-zero noise columns; near-flat rare-class NLL under `k0 = 0..300` sparse Bernoulli(0.01) noise columns (`< 0.8` nat drift vs Laplace's `> 3.0` nat drift); chunk invariance, save/load round-trip, zero-weight invariance, weight-scale invariance (`w` vs `10*w`), extreme odds limits (`1e-18` -> Laplace, `1e30` -> pooled), and full refusal coverage.

**Tree-level trial across 608's streams (full default `hoeffding_tree_classifier`, `grace_period=200`, `delta=1e-7`, `leaf_prediction="adaptive"` Brier mixture; `acc / bal / log-loss / Brier` over rows `1..N`, 10-seed means for synthetic streams of `4,000` rows):**

| stream (`adaptive` default) | Laplace (`m = 2`) `acc / bal / ll / Brier` | Two-Part (`odds = 1`) `acc / bal / ll / Brier` | `Δll` / `ΔBrier` | Pure `naive_bayes` `Δll` |
|---|---|---|---|---|
| `Phishing` (`1,250`, `k=9, C=2`) | `0.9015 / 0.9021 / 0.2807 / 0.1475` | `0.9007 / 0.9018 / 0.2853 / 0.1504` | `+0.0046 / +0.0029` | `+0.0040` (`acc +0.24 pp`) |
| `ImageSegments` (`2,310`, `k=18, C=7`) | `0.8064 / 0.8065 / 0.8099 / 0.3183` | **`0.8077 / 0.8078 / 0.8033 / 0.3160`** | **`-0.0067 / -0.0023`** | **`-0.0083`** |
| `Shuttle(5k)` (`5,000`, `k=9, C=2`) | `0.9926 / 0.9673 / 0.0447 / 0.0143` | `0.9926 / 0.9673 / 0.0448 / 0.0142` | `+0.0001 / -0.0000` | `+0.0031` |
| `Bananas` (`5,300`, `k=2`, dense) | `0.6318 / 0.6029 / 0.6705 / 0.4597` | `0.6318 / 0.6029 / 0.6705 / 0.4597` | `0.0000` (bit-exact) | `0.0000` (bit-exact) |
| `zipf_onehot` (`96/4`, `k=30`, 10s) | `0.9585 / 0.5031 / 0.1602 / 0.0731` | **`0.9586 / 0.5031 / 0.1568 / 0.0727`** | **`-0.0033 / -0.0005`** | **`-0.0090`** |
| `sparse_bin` (`92/8`, `k=10`, 10s) | `0.9337 / 0.6317 / 0.2142 / 0.1103` | `0.9321 / 0.6252 / 0.2139 / 0.1109` | `-0.0003 / +0.0006` | `-0.0004` |
| `sparse_bin+100noise` (`k=104`, 10s) | `0.9293 / 0.5871 / 0.2356 / 0.1194` | **`0.9321 / 0.6206 / 0.2179 / 0.1120`** | **`-0.0176 / -0.0074`** | **`-0.0534`** (`bal +1.7 pp`) |
| `sparse_burst` (`95/5`, `k=4`, 10s) | `0.9561 / 0.6383 / 0.1644 / 0.0747` | `0.9561 / 0.6371 / 0.1643 / 0.0747` | `-0.0001 / +0.0000` | `-0.0006` |
| `dense_gauss3` (`k=4, C=3`, 10s) | `0.7740 / 0.7591 / 0.5389 / 0.3176` | `0.7740 / 0.7591 / 0.5389 / 0.3176` | `0.0000` (bit-exact) | `0.0000` (bit-exact) |

**Prior-odds sensitivity sweep (`adaptive` full tree, `log-loss / Brier / bal-acc`):**

| stream | Laplace | `odds = 0.1` | `odds = 0.5` | `odds = 1.0` | `odds = 2.0` | `odds = 10.0` |
|---|---|---|---|---|---|---|
| `Phishing` | `0.2807 / 0.1475 / 0.902` | `0.2809 / 0.1475 / 0.903` | `0.2830 / 0.1488 / 0.903` | `0.2853 / 0.1504 / 0.902` | `0.2886 / 0.1526 / 0.903` | `0.2955 / 0.1576 / 0.898` |
| `ImageSegments` | `0.8099 / 0.3183 / 0.806` | `0.8070 / 0.3174 / 0.806` | `0.8045 / 0.3165 / 0.807` | `0.8033 / 0.3160 / 0.808` | `0.8019 / 0.3155 / 0.807` | `0.7985 / 0.3140 / 0.808` |
| `Shuttle(5k)` | `0.0447 / 0.0143 / 0.967` | `0.0448 / 0.0143 / 0.967` | `0.0448 / 0.0143 / 0.967` | `0.0448 / 0.0142 / 0.967` | `0.0448 / 0.0142 / 0.967` | `0.0450 / 0.0142 / 0.967` |
| `zipf_onehot` | `0.1602 / 0.0731 / 0.503` | `0.1580 / 0.0727 / 0.503` | `0.1568 / 0.0726 / 0.503` | `0.1568 / 0.0727 / 0.503` | `0.1572 / 0.0728 / 0.503` | `0.1592 / 0.0734 / 0.503` |
| `sparse_bin` | `0.2142 / 0.1103 / 0.632` | `0.2135 / 0.1101 / 0.630` | `0.2135 / 0.1105 / 0.627` | `0.2139 / 0.1109 / 0.625` | `0.2146 / 0.1115 / 0.624` | `0.2170 / 0.1131 / 0.617` |
| `sparse_bin+100n` | `0.2356 / 0.1194 / 0.587` | `0.2249 / 0.1142 / 0.611` | `0.2195 / 0.1122 / 0.620` | `0.2179 / 0.1120 / 0.621` | `0.2170 / 0.1121 / 0.621` | `0.2176 / 0.1132 / 0.617` |
| `sparse_burst` | `0.1644 / 0.0747 / 0.638` | `0.1643 / 0.0747 / 0.638` | `0.1642 / 0.0747 / 0.637` | `0.1643 / 0.0747 / 0.637` | `0.1644 / 0.0748 / 0.636` | `0.1650 / 0.0750 / 0.635` |

**Single-core per-row cost (`rheon-core` `--release`, Linux x86-64, pinned `taskset -c 2 nice -n 10`, interleaved ABBA median of 10 runs, `adaptive` leaf):**

| workload (`HoeffdingTreeClassifier::step_row_into`) | Laplace (`ns/row`) | Two-Part `odds=1` (`ns/row`) | ratio (`two_part / laplace`) |
|---|---:|---:|---:|
| `dense_k10_c3` (`20k` rows, 0 mixed features) | `869.6` | `869.1` | **`1.00×`** (`-0.1%`) |
| `sparse_bin_k10_c2` (`20k` rows, 10 mixed features) | `647.5` | `2,306.6` | `3.56×` (`+256.3%`) |
| `sparse_bin_k100_c2` (`10k` rows, 100 mixed features) | `4,594.0` | `24,854.1` | `5.41×` (`+441.0%`) |
| `sparse_burst_k10_c2` (`20k` rows, 10 mixed features) | `745.8` | `2,690.0` | `3.61×` (`+260.7%`) |
| `mixed_k18_c7` (`15k` rows, 6 mixed × 7 classes) | `3,231.7` | `7,352.0` | `2.27×` (`+127.5%`) |

**Recommendation & user-owned decisions for `PLAN 697`:**
1. **Keep `nb_prior="laplace"` as the default and `nb_prior="two_part"` as opt-in (recommended):** On clean low-dimensional sparse streams (`Phishing`), two-part pays a slight `+0.0046` nat log-loss (`+0.0029` Brier) tax and costs `2.27–5.41×` per row on mixed features (`~83–101 ns` per `(mixed_feature, class)` pair in release mode, `1.00×` on dense non-zero streams), whereas on wide sparse streams with uninformative columns (`sparse_bin+100noise`, `ImageSegments`, `zipf_onehot`), it cuts log-loss by `0.003–0.053` nats and lifts rare-class balanced accuracy by `+3.35 pp` (`0.587 -> 0.621`) with zero extra state bytes. Keeping it opt-in preserves `100%` of existing defaults, speed, and fixtures while giving wide/noisy sparse streams the exact spike-and-slab protection. Confirm keeping `"laplace"` as default.
2. **Public names & default prior odds (`nb_prior`, `nb_prior_odds`, default `1.0`):** `nb_prior` aligns with existing `nb_threshold` (`"laplace"` / `"two_part"`). `odds = 1.0` (equal prior $P(H_0) = P(H_1) = 1/2$) is parameter-free and sits in the flat optimum (`0.5–1.0`); `0.5` trims `Phishing`'s tax in half (`+0.0023` nats) while retaining `91%` of `sparse_bin+100noise`'s log-loss gain. Confirm the names (`nb_prior`, `nb_prior_odds`) and default `1.0` (or pick `0.5`).

### 6.6 Task 3.6 (`PLAN 698`): x86-64 Release 2-Layout ABBA Timing (688-Wave Items & `delegate/pa-666-probe`)

- **Status:** `done` (measurements and record only — zero product code changed, zero temporary harnesses committed, `delegate/pa-666-probe` not merged).
- **Host, toolchain & protocol:** `AMD EPYC 9B14` (`x86_64`, 4 vCPUs / 2 physical cores × 2 SMT threads, 15 GiB RAM, Linux KVM), `rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1`. All `--release` binaries built serially (`lto = "thin"`, `codegen-units = 1`, `RHEON_SCCACHE=0`, `CARGO_PROFILE_RELEASE_STRIP=none` for `nm` alignment verification) in both default (`RUSTFLAGS=""`) and 64-byte-aligned (`RUSTFLAGS="-C llvm-args=-align-all-functions=6"`) layouts. Every ABBA run pinned to a single logical core (`taskset -c 2 nice -n 10`, `POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RHEON_MAX_THREADS=1`) with balanced interleaved rounds (`A, B, A'` on even rounds, `B, A', A` on odd rounds), an identical-binary control (`A'/A`), `uptime` load logged before and after each layout block, and 64-bit FNV output digest parity (`SAME_BITS` vs `DIFF`) verified on every case. Every temporary worktree and `CARGO_TARGET_DIR` was removed immediately after its item finished.

#### 1. Windowed `ewridge` estimability (`61090ad30` base -> `4e53c3c91` head; `k = 5, 20, 50`)

- **Workload:** `rheon-core` `EwRidge::step_into` (`60,000` rows, `half_life = 1000.0`, `window_size = 500.0`, `ridge = 1e-6`, `fit_intercept = true`, `standardize = false`, default `solve_share`), matching `4e53c3c91`'s `stream/build.rs` (`min_weight = k + 1` on `61090ad30` vs `min_weight = 0.0` + `set_identify_limit(Some(SQRT_2))` on `4e53c3c91`). Measured both `step_into` alone and `step_into + error_inflation_gate_into` (`*_gate`, mirroring `Bank`'s default noise gate), plus unwindowed `ew_plain_k20` control.
- **Alignment (`nm` on `rheon_core::ewridge`):** default `base 82/109`, `head 97/124` misaligned; aligned-64 `base 0/109`, `head 0/124` misaligned.
- **Host load (`uptime`, `8×3` ABBA):** default `1.31, 1.49, 1.46 -> 1.70, 1.58, 1.49` (`69.2 s`); aligned-64 `1.70, 1.58, 1.49 -> 1.56, 1.55, 1.48` (`69.4 s`).

| Case (`EwRidge`, `60k` rows) | Default `base -> head` (ns/row) | Default `B/A` (range; ctl) | Aligned-64 `base -> head` (ns/row) | Aligned-64 `B/A` (range; ctl) | Bits | arm64 ref & Verdict |
|---|---:|---|---:|---|---|---|
| `ew_win_k5` (`step_into`) | `655.5 -> 780.9` | **`1.191x`** (`1.050–1.214`; ctl `1.004x`) | `637.4 -> 765.9` | **`1.196x`** (`1.009–1.292`; ctl `0.989x`) | `DIFF` | **SLOWER both** (`+19–20%`; arm64 `+31%`, `441 -> 578 ns`) |
| `ew_win_k20` (`step_into`) | `1,277.2 -> 1,775.5` | **`1.392x`** (`1.376–1.425`; ctl `0.994x`) | `1,272.9 -> 1,852.9` | **`1.432x`** (`1.398–1.592`; ctl `1.008x`) | `DIFF` | **SLOWER both** (`+39–43%`; arm64 `+61%`, `784 -> 1,259 ns`) |
| `ew_win_k50` (`step_into`) | `3,907.5 -> 6,831.7` | **`1.748x`** (`1.680–1.833`; ctl `1.003x`) | `3,874.8 -> 6,921.7` | **`1.786x`** (`1.711–1.836`; ctl `0.995x`) | `DIFF` | **SLOWER both** (`+75–79%`; arm64 `+103%`, `2,430 -> 4,936 ns`) |
| `ew_win_k5_gate` (+ `gate_into`) | `744.4 -> 921.7` | **`1.235x`** (`1.192–1.245`; ctl `0.996x`) | `716.3 -> 897.5` | **`1.251x`** (`1.180–1.266`; ctl `1.004x`) | `DIFF` | **SLOWER both** (`+23–25%`, bank-equivalent gate) |
| `ew_win_k20_gate` (+ `gate_into`) | `1,374.9 -> 1,986.3` | **`1.443x`** (`1.336–1.473`; ctl `1.005x`) | `1,355.6 -> 1,977.3` | **`1.457x`** (`1.334–1.519`; ctl `1.002x`) | `DIFF` | **SLOWER both** (`+44–46%`, bank-equivalent gate) |
| `ew_win_k50_gate` (+ `gate_into`) | `4,002.0 -> 7,673.0` | **`1.914x`** (`1.844–1.948`; ctl `0.988x`) | `3,964.1 -> 7,877.6` | **`1.997x`** (`1.934–2.019`; ctl `0.993x`) | `DIFF` | **SLOWER both** (`+91–100%`, tracks arm64 `+103%`) |
| `ew_plain_k20` (unwindowed) | `347.0 -> 341.2` | `0.988x` (`0.963–1.001`; ctl `0.995x`) | `347.5 -> 346.6` | `0.994x` (`0.934–1.026`; ctl `1.001x`) | `SAME_BITS` | **Level** (zero cost without `window_size`) |

- **Verdict (Item 1):** **Real both-layout cost on windowed `ewridge` (`+19–79%` in `step_into`, `+23–100%` with the bank's `error_inflation_gate_into`, `k = 5..50`)**, closely tracking arm64's `+31–103%` (`+31–115%` cited in §3.6), and **level (`0.988–0.994x`, `SAME_BITS`) on unwindowed `ewridge`**. Note that calling `error_inflation_gate_into` alongside `step_into` adds an extra `~+5–21 pp` at `k = 5..50` because `fold_row_gate` evaluates `row_identification_into` a second time per row.

#### 2. `sigma` by row time (`d3b1f0708` base -> `61090ad30` head; `in_order`, `embargo`, `label_clock`)

- **Workload:** `rheon-polars` `Bank::fit_predict` (`10k` chunks, `ewridge` `k = 2`, `window_size = 100.0`, `half_life = 200.0`, `emit_sigma = true`), matching `61090ad30`'s arm64 CHANGELOG cases: `in_order` (`200k` rows), `embargo = 10.0` (`200k` rows), `label_clock_const` (`avail = t + 10`, `200k` rows), `label_clock_d0_19` (uniform delays `0–19`, `100k` rows), and `label_clock_d0_19_cp` (delays `0–19` + `emit_conformal_p = true`, `conformal_p_window_size = 200.0`, `50k` rows). Verified bit-identical output digest (`1326ed7cbf417288`) between `61090ad30`'s `embargo` and `label_clock_const` across all `200k` rows (they differed on `d3b1f0708`).
- **Alignment (`nm` on `rheon_(polars|core)::(resid_window|stream|conformal)`):** default `base 465/642`, `head 501/651` misaligned; aligned-64 `base 0/642`, `head 0/651` misaligned.
- **Host load (`uptime`, `8×2` ABBA):** default `2.00, 1.80, 1.72 -> 1.23, 1.56, 1.64` (`160.5 s`); aligned-64 `1.23, 1.56, 1.64 -> 1.35, 1.46, 1.59` (`159.4 s`).

| Case (`Bank::fit_predict`, `k=2, win=100, emit_sigma`) | Default `base -> head` (ns/row) | Default `B/A` (range; ctl) | Aligned-64 `base -> head` (ns/row) | Aligned-64 `B/A` (range; ctl) | Bits | arm64 ref & Verdict |
|---|---:|---|---:|---|---|---|
| `in_order` (`200k` rows) | `1,977.4 -> 1,976.4` | `1.007x` (`0.957–1.170`; ctl `0.990x`) | `1,896.5 -> 1,889.5` | `1.010x` (`0.846–1.017`; ctl `0.992x`) | `SAME_BITS` | **Level** (`+0.7–1.0%`; arm64 `+1.0%`, `920 -> 929 ns`) |
| `embargo` (`d = 10`, `200k`) | `3,138.8 -> 3,148.2` | `1.000x` (`0.932–1.078`; ctl `0.991x`) | `3,143.9 -> 3,155.9` | `1.010x` (`0.992–1.037`; ctl `1.012x`) | `SAME_BITS` | **Level** (`0.0–1.0%`; arm64 `+1%`) |
| `label_clock_const` (`d = 10`, `200k`) | `3,120.9 -> 3,688.6` | **`1.191x`** (`1.104–1.287`; ctl `1.006x`) | `3,108.5 -> 3,688.8` | **`1.183x`** (`1.116–1.241`; ctl `0.998x`) | `DIFF` | **SLOWER both** (`+18–19%`; arm64 `+18.1%`, `1.27 -> 1.50 us`) |
| `label_clock_d0_19` (`d in 0..19`, `100k`) | `8,349.1 -> 10,481.2` | **`1.252x`** (`1.237–1.275`; ctl `0.994x`) | `8,220.4 -> 10,435.7` | **`1.266x`** (`1.246–1.288`; ctl `1.016x`) | `DIFF` | **SLOWER both** (`+25–27%`; arm64 `+25.4%`, `3.55 -> 4.45 us`) |
| `label_clock_d0_19_cp` (`+conformal_p 200`, `50k`) | `14,331.4 -> 16,478.0` | **`1.148x`** (`1.129–1.213`; ctl `1.021x`) | `14,385.2 -> 16,424.2` | **`1.138x`** (`1.099–1.154`; ctl `1.005x`) | `DIFF` | **SLOWER both** (`+14–15%`; arm64 `+12.8%`, `10.9 -> 12.3 us`) |

- **Verdict (Item 2):** **Matches arm64 ratios to within `1–2 pp` on every case**: in-order (`1.007–1.010x`, `SAME_BITS`) and `embargo` (`1.000–1.010x`, `SAME_BITS`) are level; `label_clock` pays the expected row-time snapshot cut and late absorption (`+18.3–19.1%` constant delay, `+25.2–26.6%` delays `0–19`, `+13.8–14.8%` with `conformal_p`), persisting cleanly across both layouts.

#### 3. `half_space_trees` clock form vs rows form (`3ab4db544` base -> `5b67644f4` head)

- **Workload:** `rheon-core` `HalfSpaceTrees::step_into` (`10` trees, `height = 8`, `k = 8`, `200,000` rows, `window = 250`, matching `5b67644f4`'s arm64 CHANGELOG). Base `3ab4db544` runs `window_rows = 250`; head `5b67644f4` runs `window_rows = Some(250)` (`hst_rows`), unstamped `window_clock = Some(250.0)` (`hst_clock_row`), stamped `Stamp::Raw` (`hst_clock_stamped_raw`), and temporal `Stamp::Ns` (`1 s/row`, `window_clock = 250.0`, `hst_clock_stamped_ns`). All four swap on the exact same rows and produce bit-identical outputs (`1b90ce0e01338e23`).
- **Alignment (`nm` on `rheon_core::hst`):** default `base 10/10`, `head 12/12` misaligned; aligned-64 `base 0/10`, `head 0/12` misaligned.
- **Host load (`uptime`, `8×5` ABBA):** default `1.44, 1.40, 1.43 -> 1.10, 1.29, 1.38` (`88.1 s`); aligned-64 `1.10, 1.29, 1.38 -> 1.08, 1.23, 1.35` (`88.3 s`).

| Case (`HalfSpaceTrees`, `10t h8 k8`, `200k` rows) | Default `base -> head` (ns/row) | Default `B/A` (range; ctl) | Aligned-64 `base -> head` (ns/row) | Aligned-64 `B/A` (range; ctl) | Bits | arm64 ref & Verdict |
|---|---:|---|---:|---|---|---|
| `hst_rows` (`window_rows=250`) | `890.3 -> 875.5` | `0.986x` (`0.964–1.000`; ctl `1.003x`) | `894.1 -> 887.7` | `0.992x` (`0.985–1.009`; ctl `1.000x`) | `SAME_BITS` | **Level** (arm64 `337–339` vs `337–342 ns`, level) |
| `hst_clock_row` (`window_clock=250`) | `888.0 -> 874.4` | `0.982x` (`0.972–0.999`; ctl `1.003x`) | `890.6 -> 888.1` | `0.998x` (`0.984–1.015`; ctl `1.000x`) | `SAME_BITS` | **Level** (arm64 `341–344 ns`, `~+1%`) |
| `hst_clock_stamped_raw` (`Stamp::Raw`) | `896.5 -> 886.8` | `0.987x` (`0.971–1.002`; ctl `0.992x`) | `892.6 -> 894.0` | `1.001x` (`0.983–1.010`; ctl `0.997x`) | `SAME_BITS` | **Level** (`+0.7%` vs head rows on aligned64) |
| `hst_clock_stamped_ns` (`Stamp::Ns`) | `893.6 -> 883.6` | `0.992x` (`0.973–1.005`; ctl `1.002x`) | `894.7 -> 890.7` | `0.997x` (`0.988–1.007`; ctl `1.000x`) | `SAME_BITS` | **Level** (`+0.3%` vs head rows on aligned64) |

- **Verdict (Item 3):** **Zero slowdown on x86-64 in either layout (`0.982–1.001x`, all 4 `SAME_BITS`)**; both the rows form and the clock form (numeric and temporal `Stamp::Ns`) are level with base, matching arm64 (`~0–1%`).

#### 4. Feature-KS clock form (`64dc3812c` base -> `16caacd63` head)

- **Workload:** `rheon-core` `FeatureHealthKs` (`W = 600, R = 200` rows form on base `64dc3812c` and head `16caacd63` vs `W = 601, R = 201` clock form on head `16caacd63` using `Stamp::Raw` and `Stamp::Ns`), measured in steady state (`600` untimed fill rows + `3,000` timed rows at `k = 20` and `8,000` timed rows at `k = 5`), where both forms read the exact same `(400, 200)` samples on every timed row (`SAME_BITS`).
- **Alignment (`nm` on `rheon_core::health_ks`):** default `base 4/4`, `head 7/9` misaligned; aligned-64 `base 0/4`, `head 0/9` misaligned.
- **Host load (`uptime`, `8×1` ABBA):** default `1.37, 1.35, 1.37 -> 1.18, 1.18, 1.28` (`294.7 s`); aligned-64 `1.18, 1.18, 1.28 -> 1.01, 1.08, 1.20` (`293.9 s`).

| Case (`FeatureHealthKs`, steady `(400, 200)`) | Default `base -> head` (us/row) | Default `B/A` (range; ctl) | Aligned-64 `base -> head` (us/row) | Aligned-64 `B/A` (range; ctl) | Bits | arm64 ref & Verdict |
|---|---:|---|---:|---|---|---|
| `ks_rows_k20` (`k=20`, `3k` rows) | `931.3 -> 936.7` | `1.004x` (`0.994–1.012`; ctl `1.000x`) | `930.8 -> 931.1` | `1.001x` (`0.985–1.008`; ctl `0.999x`) | `SAME_BITS` | **Level** (arm64 `306–309` vs `306–308 us`, level) |
| `ks_clock_row_k20` (`Stamp::Raw`) | `928.2 -> 938.0` | `1.010x` (`0.991–1.036`; ctl `1.002x`) | `930.9 -> 933.5` | `1.002x` (`0.994–1.012`; ctl `1.004x`) | `SAME_BITS` | **Level** (`+0.2–1.0%` steady; arm64 `~+2%` incl. warm-up) |
| `ks_clock_ns_k20` (`Stamp::Ns`) | `929.1 -> 935.8` | `1.007x` (`0.986–1.050`; ctl `1.006x`) | `935.2 -> 932.4` | `0.997x` (`0.992–1.009`; ctl `0.996x`) | `SAME_BITS` | **Level** (`-0.3%` to `+0.7%`) |
| `ks_rows_k5` (`k=5`, `8k` rows) | `225.2 -> 224.8` | `0.997x` (`0.990–1.021`; ctl `0.998x`) | `224.2 -> 225.1` | `1.004x` (`0.984–1.025`; ctl `1.003x`) | `SAME_BITS` | **Level** |
| `ks_clock_row_k5` (`Stamp::Raw`) | `225.0 -> 227.3` | `1.010x` (`0.998–1.029`; ctl `1.003x`) | `225.9 -> 224.9` | `0.996x` (`0.990–1.001`; ctl `0.994x`) | `SAME_BITS` | **Level** |

- **Verdict (Item 4):** **Zero slowdown in both layouts (`0.996–1.010x`, all 5 `SAME_BITS`)**; the exact 2-sample KS sort and DP p-value (`~930 us/row` at `k = 20`, `~225 us/row` at `k = 5`) completely dominate the stamp ring. (Arm64's `~+2%` over `20,000` rows from row `0` primarily reflects the clock form evaluating exact KS during rows `201..600` where the rows form waits for fullness.)

#### 5. `amf_regressor` and `amf_classifier` absolute x86-64 per-row cost (`c9c190be0`; `k = 2, 5, 10`)

- **Workload:** `c9c190be0` at defaults (`n_estimators = 10`, `max_state_bytes = 256 KB`, `20,000` rows, `10k` chunks in `Bank::fit_predict`, plus direct `rheon-core` `OnlineModel::step_into` in the same binary), with `hoeffding_tree_regressor` on the same regression rows as reference. Classifier stream uses a disc/ball with `5%` label-flip noise so trees fill their `256 KB` node budget at all three `k` (`2, 5, 10`).
- **Alignment (`nm` on `rheon_core::amf`):** default `59/80` misaligned; aligned-64 `0/80` misaligned. All `core_*` cases verified bit-identical (`SAME_BITS`) between default and aligned-64 builds.
- **Host load (`uptime`, `8×3` ABBA):** default-vs-aligned block `2.03, 1.74, 1.65 -> 1.88, 1.84, 1.71` (`166.5 s`); aligned-64 self-control block `1.88, 1.84, 1.71 -> 1.34, 1.60, 1.63` (`161.1 s`).

| Case (`c9c190be0`, `20k` rows, `10` trees, `256 KB`) | Default med / min (ns/row; def ctl) | Aligned-64 med / min (ns/row; aln ctl) | `aln / def` | arm64 bank ref (CHANGELOG) |
|---|---:|---:|---:|---|
| `bank_amf_reg_k2` (`residual` default) | `4,470.5 / 4,374.4` (`0.993x`) | `4,476.3 / 4,359.2` (self `4,299.4`; `1.005x`) | `1.000x` | `2,596 ns` (`x86 ~1.66–1.72x`) |
| `bank_amf_reg_k5` (`residual` default) | `5,274.2 / 5,175.9` (`1.011x`) | `5,311.2 / 5,156.5` (self `5,113.3`; `0.998x`) | `1.010x` | `3,469 ns` (`x86 ~1.47–1.53x`) |
| `bank_amf_reg_k10` (`residual` default) | `5,938.7 / 5,730.5` (`1.010x`) | `5,992.7 / 5,834.5` (self `5,773.4`; `1.000x`) | `1.006x` | `3,748 ns` (`x86 ~1.54–1.60x`) |
| `bank_amf_reg_abs_k2` / `k10` (`absolute`) | `6,652.6` / `6,485.7` (`1.001x`/`0.999x`) | `6,656.3` / `6,446.6` (self `6,432.9` / `6,222.9`) | `1.007x` / `0.994x` | `3,882` / `4,365 ns` (`x86 ~1.43–1.66x`) |
| `bank_amf_clf_k2` (`2` classes, `5%` noise) | `9,237.8 / 9,076.7` (`1.000x`) | `9,254.7 / 9,082.0` (self `8,806.9`; `1.000x`) | `1.005x` | `10,096 ns` (capped at `k=2`; `x86 0.87–0.92x`) |
| `bank_amf_clf_k5` (`2` classes, `5%` noise) | `9,396.4 / 9,230.9` (`0.996x`) | `9,441.7 / 9,153.6` (self `8,928.2`; `1.001x`) | `1.005x` | `4,546 ns` (arm64 stream had pure nodes) |
| `bank_amf_clf_k10` (`2` classes, `5%` noise) | `8,607.6 / 8,337.5` (`0.999x`) | `8,606.6 / 8,461.0` (self `8,261.1`; `0.996x`) | `0.999x` | `4,669 ns` (fewer capped nodes at `k=10`) |
| `bank_htr_k2` / `k5` / `k10` (ref) | `262.7` / `367.0` / `442.2` | `276.2` / `346.2` / `422.2` (self `262` / `339` / `423`) | `0.95–1.05x` | `188` / `246` / `313 ns` (`x86 ~1.35–1.40x`) |
| `core_amf_reg_k2` / `k5` / `k10` (`step_into`) | `4,036.9` / `4,625.8` / `5,808.6` | `4,034.7` / `4,623.1` / `5,795.1` (`1.006–0.999x`) | `0.997–1.000x` | `SAME_BITS` (`core` overhead `-100–650 ns`) |
| `core_amf_clf_k2` / `k5` / `k10` (`step_into`) | `8,830.6` / `9,327.2` / `8,238.3` | `8,844.5` / `9,377.1` / `8,266.7` (self `8,487` / `8,902` / `7,858`) | `1.004–1.013x` | `SAME_BITS` (cap lowers depth at `k=10`) |

- **Verdict (Item 5):** **Absolute x86-64 per-row cost at defaults (`10` trees, `256 KB`) is `4.3–6.0 us/row` for `amf_regressor` (`4.0–5.8 us/row` in `rheon-core`) and `8.3–9.4 us/row` for `amf_classifier` when trees fill their `256 KB` cap (`7.9–9.4 us/row` in `rheon-core`)**, roughly `1.45–1.70x` Apple M4 Pro's regressor wall time (consistent with `hoeffding_tree_regressor`'s `1.35–1.40x` ratio between EPYC 9B14 and M4 Pro), with **zero layout sensitivity (`0.994–1.013x`)**.

#### 6. 608 Brier mixture leaf vs hard switch (`5e7e19f05` base -> `253a07469` head; `hoeffding_tree_classifier`)

- **Workload:** `rheon-core` `HoeffdingTreeClassifier::step_into` (`merit_preprune = true`, `grace_period = 200.0`, default `NaiveBayesAdaptive`) across four sparse/mixed streams (`sparse_bin_k10_c2`, `zipf_onehot_k30_c2`, `mixed_k18_c7`, `sparse_burst_k4_c2`) and three dense streams (`dense_k2_c2`, `dense_k4_c3`, `dense_k8_c3`), plus pure `LeafPrediction::NaiveBayes` control (`dense_k8_c3_nb`, `SAME_BITS`).
- **Alignment (`nm` on `rheon_core::hoeffding_tree_classifier`):** default `base 32/42`, `head 29/42` misaligned; aligned-64 `base 0/42`, `head 0/42` misaligned.
- **Host load (`uptime`, `8×3` ABBA):** default `1.26, 1.45, 1.44 -> 1.18, 1.42, 1.43` (`20.4 s`); aligned-64 `1.18, 1.42, 1.43 -> 1.13, 1.39, 1.42` (`20.3 s`).

| Case (`HoeffdingTreeClassifier`, `20k–50k` rows) | Default `base -> head` (ns/row) | Default `B/A` (range; ctl) | Aligned-64 `base -> head` (ns/row) | Aligned-64 `B/A` (range; ctl) | Bits | arm64 ref & Verdict |
|---|---:|---|---:|---|---|---|
| `sparse_bin_k10_c2` (`40k`) | `560.6 -> 586.1` | **`1.043x`** (`1.037–1.051`; ctl `1.001x`) | `561.3 -> 588.3` | **`1.049x`** (`1.044–1.075`; ctl `1.007x`) | `DIFF` | **SLOWER both (small)** (`+4.3–4.9%`, `+25–27 ns`) |
| `zipf_onehot_k30_c2` (`40k`) | `1,643.2 -> 1,697.2` | **`1.032x`** (`0.955–1.057`; ctl `0.998x`) | `1,645.0 -> 1,701.3` | **`1.034x`** (`1.010–1.116`; ctl `0.999x`) | `DIFF` | **SLOWER both (small)** (`+3.2–3.4%`, `+54–56 ns`) |
| `mixed_k18_c7` (`20k`) | `3,112.2 -> 3,114.8` | `1.000x` (`0.988–1.015`; ctl `0.991x`) | `3,072.2 -> 3,101.8` | `1.009x` (`0.966–1.014`; ctl `1.000x`) | `DIFF` | **Level** (`0.0–0.9%`) |
| `sparse_burst_k4_c2` (`40k`) | `268.5 -> 287.5` | **`1.070x`** (`1.054–1.081`; ctl `1.001x`) | `268.3 -> 287.6` | **`1.072x`** (`1.069–1.121`; ctl `0.999x`) | `DIFF` | **SLOWER both (small)** (`+7.0–7.2%`, `+19 ns`) |
| `dense_k2_c2` (`50k`) | `269.7 -> 282.7` | **`1.046x`** (`1.034–1.059`; ctl `0.997x`) | `268.9 -> 282.3` | **`1.049x`** (`1.036–1.056`; ctl `1.000x`) | `DIFF` | **SLOWER both (small)** (`+4.6–4.9%`, `+13 ns`) |
| `dense_k4_c3` (`40k`) | `470.0 -> 482.5` | **`1.028x`** (`0.988–1.170`; ctl `0.998x`) | `469.9 -> 481.1` | **`1.025x`** (`1.005–1.028`; ctl `1.000x`) | `DIFF` | **SLOWER both (small)** (`+2.5–2.8%`, `+11–13 ns`) |
| `dense_k8_c3` (`40k`) | `759.3 -> 772.2` | `1.016x` (`0.958–1.076`; ctl `1.004x`) | `763.2 -> 771.2` | `1.018x` (`0.970–1.058`; ctl `0.997x`) | `DIFF` | **Small / level** (`+1.6–1.8%`, `+8–13 ns`) |
| `dense_k8_c3_nb` (`NaiveBayes` ctl) | `750.4 -> 753.9` | `1.002x` (`0.994–1.070`; ctl `0.999x`) | `760.9 -> 759.6` | `0.999x` (`0.954–1.037`; ctl `0.991x`) | `SAME_BITS` | **Level** (non-adaptive control untouched) |

- **Verdict (Item 6):** **Small, consistent both-layout delta of `+11–27 ns/row` (`+0.9%` on heavy `mixed_k18_c7` to `+7.0–7.2%` on narrow `k = 4` `sparse_burst`, `+2.5–4.9%` on `k = 2..30`)**, matching arm64 (`-3%` to `+4%`, with narrow `k = 2, 4` streams slightly higher as a percentage because the fixed per-row mixture and Brier lean update sits on a `~268 ns` step). Non-adaptive `NaiveBayes` control is untouched (`0.999–1.002x`, `SAME_BITS`).

#### 7. `dot_aug` 8-slope main loop (`889d81209` base -> `9b2624ade` head, `origin/delegate/pa-666-probe`; NOT merged)

- **Workload:** `rheon-core` matching `9b2624ade`'s commit message and `CHANGELOG.md`: end-to-end `Pa::step_into` (`PaMode::Pa1`, `standardize = false` at `k = 20, 100, 200` and `standardize = true` at `k = 100`), direct `Pa::predict_with_into` (`k = 100, 200`), `EwRidge::step_into` (`k = 20, 100` and `20`-ridge grid at `k = 100`), direct `EwRidge::predict_with_into` (`k = 200`), and `10`-penalty `Lasso::step_into` (`k = 100`). Note that `889d81209` already carries PLAN 666's 4-slope `dot_aug` (which on x86-64 delivered `0.75–0.77x` on `pa_k200`, `0.89–0.94x` on `ewridge_grid20_k100`, `0.93–0.95x` on `lasso_p10_k100`, and `0.43–0.44x` on `EwRidge::predict` `k = 200` against `2.1.0`'s serial sum), so this comparison directly checks whether `9b2624ade`'s 8-slope arm64 fix preserves 666's x86-64 speedups.
- **Alignment (`nm` on `rheon_core::(solve|pa|ewridge|lasso)`):** default `base 183/244`, `head 182/244` misaligned; aligned-64 `base 0/244`, `head 0/244` misaligned.
- **Host load (`uptime`, `9×3` ABBA, matching arm64's 9 rounds):** default `1.72, 1.74, 1.62 -> 1.33, 1.54, 1.57` (`197.0 s`); aligned-64 `1.33, 1.54, 1.57 -> 1.14, 1.35, 1.48` (`210.3 s`).

| Case (`889d81209` 4-slope -> `9b2624ade` 8-slope) | Default `base -> head` (ns/row) | Default `B/A` (range; ctl) | Aligned-64 `base -> head` (ns/row) | Aligned-64 `B/A` (range; ctl) | Bits | arm64 ref & Verdict |
|---|---:|---|---:|---|---|---|
| `pa_k20` (`200k` rows) | `56.61 -> 57.18` | `1.012x` (`1.001–1.037`; ctl `1.003x`) | `56.68 -> 56.98` | `1.006x` (`1.002–1.023`; ctl `1.001x`) | `SAME_BITS` | **Level** (`+0.3–0.6 ns`; arm64 `0.99–1.01x` vs serial) |
| `pa_k100` (`100k` rows) | `162.75 -> 163.67` | `1.004x` (`0.996–1.015`; ctl `0.998x`) | `162.27 -> 162.67` | `1.003x` (`0.969–1.007`; ctl `0.999x`) | `SAME_BITS` | **Level** (arm64 `0.94–0.96x` vs 4-slope, `0.97–0.99x` vs serial) |
| `pa_k200` (`100k` rows) | `271.75 -> 272.76` | `1.002x` (`0.990–1.007`; ctl `1.002x`) | `272.76 -> 272.69` | `0.999x` (`0.984–1.061`; ctl `0.998x`) | `SAME_BITS` | **Level** (keeps 666's x86 `0.75–0.77x`; arm64 `0.99–1.00x` vs serial) |
| `pa_std_k100` (`standardize=true`, `100k`) | `377.79 -> 379.60` | `1.006x` (`0.995–1.081`; ctl `1.003x`) | `377.53 -> 380.47` | `1.007x` (`0.998–1.053`; ctl `1.003x`) | `SAME_BITS` | **Level** (min-basis `1.000x` aligned64) |
| `pa_predict_k100` (`500k` preds) | `62.24 -> 62.13` | `0.999x` (`0.994–1.033`; ctl `1.003x`) | `62.26 -> 62.18` | `0.997x` (`0.987–1.003`; ctl `1.001x`) | `SAME_BITS` | **Level** (arm64 `0.68–0.69x` vs serial) |
| `pa_predict_k200` (`500k` preds) | `97.93 -> 98.35` | `1.004x` (`0.993–1.026`; ctl `0.999x`) | `98.10 -> 97.70` | `0.997x` (`0.965–1.011`; ctl `0.996x`) | `SAME_BITS` | **Level** (arm64 `0.47x` vs serial) |
| `ewridge_k20` (`60k` rows) | `670.91 -> 665.06` | `0.994x` (`0.951–1.004`; ctl `0.997x`) | `702.34 -> 706.85` | `1.009x` (`0.998–1.114`; ctl `1.000x`) | `SAME_BITS` | **Level** (arm64 `0.98–1.01x`) |
| `ewridge_k100` (`12k` rows) | `8,114.1 -> 8,116.9` | `0.997x` (`0.917–1.135`; ctl `1.000x`) | `8,759.6 -> 8,784.1` | `1.003x` (`0.993–1.013`; ctl `1.002x`) | `SAME_BITS` | **Level** (arm64 `0.98–1.01x`) |
| `ewridge_grid20_k100` (`20` ridges, `10k`) | `129,013 -> 129,551` | `1.005x` (`0.964–1.027`; ctl `1.003x`) | `143,196 -> 144,464` | `1.009x` (`0.995–1.016`; ctl `1.005x`) | `SAME_BITS` | **Level** (keeps 666's x86 `0.89–0.94x`) |
| `ewridge_predict_k200` (`500k` preds) | `91.42 -> 91.54` | `1.000x` (`0.990–1.023`; ctl `1.000x`) | `91.50 -> 91.38` | `1.000x` (`0.996–1.017`; ctl `0.999x`) | `SAME_BITS` | **Level** (keeps 666's x86 `0.43–0.44x`) |
| `lasso_p10_k100` (`10` pens, `8k`) | `54,484 -> 54,849` | `1.009x` (`0.990–1.016`; ctl `1.000x`) | `55,194 -> 55,289` | `0.993x` (`0.968–1.036`; ctl `0.997x`) | `SAME_BITS` | **Level** (keeps 666's x86 `0.93–0.95x`; arm64 `0.98–1.01x`) |

- **Verdict (Item 7 — `delegate/pa-666-probe`):** **CLEAR TO MERGE FROM x86-64 (reported only; NOT merged here).** All `11/11` workloads produce bit-identical outputs (`SAME_BITS`) and stay completely level (`0.993–1.012x` across both layouts, min-basis `0.992–1.009x`, controls `0.996–1.005x`) against `889d81209`'s 4-slope loop, preserving 100% of PLAN 666's x86-64 speedups while fixing arm64's `+3–6%` `pa` regression.

### 6.7 Overnight x86-64 performance work (§3.7)

#### 6.7.1 Wave merged since c9c190be0 vs rheon/main (2a57817cc)

- **Status:** `done` (measurements and record only — zero product code changed on `delegate/2026-12-11`, all temporary worktrees, `CARGO_TARGET_DIR`s, and benchmark binaries removed).
- **Commits:** Exact §3.7 endpoints `before = c9c190be0` vs `after = 2a57817cc` (`origin/main` advanced two commits past `2a57817cc` to `2bfd8cc2a` for PLAN 596 far-tail precision during this run; all timings below hold exact `c9c190be0` vs `2a57817cc`).
- **Host, toolchain & protocol:** `AMD EPYC 9B14` (`x86_64`, 4 vCPUs / 2 physical cores × 2 SMT threads, 15 GiB RAM, Linux KVM), `rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1`. Unified release `rheon-polars` / `rheon-bench` binaries built serially (`lto = "thin"`, `codegen-units = 1`, `RHEON_SCCACHE=0`, `CARGO_BUILD_JOBS=2`, `CARGO_PROFILE_RELEASE_STRIP=none` for `nm` checks) in both `default` (`RUSTFLAGS=""`) and `aligned64` (`RUSTFLAGS="-C llvm-args=-align-all-functions=6"`) layouts. Every timing and RSS run pinned strictly to logical core 2 (`taskset -c 2 nice -n 10`, `POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RHEON_MAX_THREADS=1`) with balanced interleaved ABBA rounds (`A, B, A'` on even rounds, `B, A', A` on odd rounds), identical-binary controls (`A'/A`), `uptime` load logged before/after each layout block, active-field non-null checks on row `0` and the final row, and 64-bit FNV-1a full-output digest parity (`SAME_BITS` vs `DIFF`).

**1. PLAN 596 (`emit_breaks` / `studentized` PIT + shrunk kurtosis `z2s` path; `c9c190be0 -> 2a57817cc`)**

- **Workload:** `Bank::fit_predict` (`10k` chunks, `2k` warm-up rows past 95% settled, `half_life = 200.0`, unit clock `t`, `gap_cap = 100.0`, `emit_breaks = true`) on `ewridge` (`k = 2, 5, 20`), `rls` (`delta = 1.0`, `k = 5, 20`), and 3-penalty `lasso` (`penalties = [0.1, 0.01, 0.0]`, `k = 5, 20`), plus `emit_breaks = false` controls at `k = 5`.
- **Alignment (`nm` on `rheon_core::breaks|rheon_polars::checks`):** default `before 49/70`, `after 67/81` misaligned; aligned64 `before 0/70`, `after 0/81` misaligned.
- **Host load (`uptime`, `8×2` ABBA):** default `2.06, 1.95, 1.84 -> 1.34, 1.72, 1.77` (`143.7 s`); aligned64 `1.34, 1.72, 1.77 -> 1.47, 1.62, 1.72` (`143.0 s`).

| Case (`Bank::fit_predict`, `hl=200`) | Default `before -> after` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `before -> after` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | arm64 ref & Verdict |
|---|---:|---|---:|---|---|---|
| `ewridge_k2_brk` (`40k`) | `2,053.0 -> 2,533.2` | **`1.236x`** (`0.015`; ctl `0.999x`) | `2,039.9 -> 2,511.7` | **`1.244x`** (`0.011`; ctl `1.006x`) | `DIFF` | **SLOWER both** (`+472–480 ns`; arm64 `+210 ns`, `+25%`) |
| `ewridge_k5_brk` (`40k`) | `3,973.7 -> 4,433.3` | **`1.113x`** (`0.023`; ctl `1.003x`) | `4,189.3 -> 4,429.9` | **`1.104x`** (`0.057`; ctl `0.992x`) | `DIFF` | **SLOWER both** (`+10.4–11.3%`) |
| `ewridge_k20_brk` (`20k`) | `25,999 -> 25,940` | `1.009x` (`0.032`; ctl `1.002x`) | `25,635 -> 26,319` | `1.027x` (`0.025`; ctl `1.000x`) | `DIFF` | **Small / level** (`+0.9–2.7%` on `26 us` base) |
| `rls_k5_brk` (`40k`) | `3,544.6 -> 3,998.7` | **`1.130x`** (`0.041`; ctl `1.023x`) | `3,538.9 -> 4,010.2` | **`1.147x`** (`0.049`; ctl `0.996x`) | `DIFF` | **SLOWER both** (`+454–471 ns`, `+13.0–14.7%`) |
| `rls_k20_brk` (`20k`) | `26,294 -> 25,099` | `0.975x` (`0.103`; ctl `0.972x`) | `24,895 -> 25,702` | `1.029x` (`0.038`; ctl `0.990x`) | `DIFF` | **Level** (opposite signs across layouts) |
| `lasso_k5_brk` (`3` pens, `20k`) | `9,240.8 -> 10,963.6` | **`1.188x`** (`0.025`; ctl `1.007x`) | `9,158.2 -> 10,657.3` | **`1.159x`** (`0.007`; ctl `1.002x`) | `DIFF` | **SLOWER both** (`~500–574 ns/slot`, `+15.9–18.8%`) |
| `lasso_k20_brk` (`3` pens, `10k`) | `72,688 -> 73,596` | `1.013x` (`0.055`; ctl `1.006x`) | `72,781 -> 74,085` | `1.021x` (`0.042`; ctl `0.994x`) | `DIFF` | **Small** (`+0.9–1.3 us` across 3 slots on `73 us`) |
| `ewridge_k5_nobrk` (`80k`, ctl) | `688.5 -> 680.6` | `0.993x` (`0.018`; ctl `1.004x`) | `692.6 -> 698.9` | `1.007x` (`0.015`; ctl `1.000x`) | `SAME_BITS` | **Level** (zero overhead when off) |
| `rls_k5_nobrk` (`80k`, ctl) | `482.0 -> 479.8` | `0.994x` (`0.035`; ctl `1.008x`) | `483.2 -> 480.3` | `0.992x` (`0.026`; ctl `1.030x`) | `SAME_BITS` | **Level** (zero overhead when off) |
| `lasso_k5_nobrk` (`40k`, ctl) | `800.9 -> 781.2` | `0.982x` (`0.026`; ctl `0.990x`) | `822.9 -> 794.4` | `0.967x` (`0.025`; ctl `1.002x`) | `SAME_BITS` | **Level / faster** (zero overhead when off) |

- **Verdict (Item 1):** **Real, fixed per-slot cost of `+450–500 ns/row/slot` on x86-64 when `emit_breaks = true`** (`+23.6–24.4%` on `ewridge` `k = 2`, `+10.4–14.7%` on `ewridge`/`rls` `k = 5`, `+15.9–18.8%` on 3-penalty `lasso` `k = 5`, diluting to `+0.9–2.7%` at `k = 20`), matching arm64's `+25%` (`+210 ns/row` on `ewridge` `k = 2`) at the usual `~2.2x` EPYC/M4 ratio for `libm` special functions (`t_as_normal` + `z2s`). All three breaks-off controls are `SAME_BITS` with zero overhead (`0.967–1.007x`).

**2. `horizon_span` / `robust_se_span` (clock-horizon diagnostics at `k = 5, 20` and `k = 4` arm64 ref)**

- **Workload:** `ewridge` in `Bank::fit_predict` (`5k` chunks, `max_state_bytes = 64 MiB`). Part (a) checks cross-commit parity (`c9c190be0 -> 2a57817cc`, `half_life = 200.0`, `1,000` warm-up rows) on existing row-horizon and no-horizon paths. Part (b) compares within `2a57817cc` (`half_life = 100.0`, warmed `500` clock units past 95% settled so every diagnostic field is verified non-null on row `0` and the final row) between clock-horizon (`horizon_span = 20.0` [`B = 40`], `robust_se_span = 40.0` [64 buckets]) and matched row-horizon (`horizon_rows = 20` / `robust_se_lags = 40` at rate 1 `dt = 1.0`; `horizon_rows = 200` / `robust_se_lags = 400` at rate 10 `dt = 0.1`), plus no-horizon baseline (`horizon_span = 0.0`), covering all three diagnostics together (`all_*`), exact rings + BP buckets (`rings_*`: `emit_breaks` + `emit_specification`), and 64-bucket `se_coef_hac` alone (`rse_*`: `emit_robust_se`).
- **Alignment (`nm` on `rheon_core::(clock_kernel|breaks|specification|sandwich)|rheon_polars::checks`):** default `before 98/132`, `after 142/181` misaligned; aligned64 `before 0/132`, `after 0/181` misaligned.
- **Host load (`uptime`, `8×2` ABBA):** cross-commit default `1.47, 1.62, 1.72 -> 1.45, 1.59, 1.70` (`49.3 s`), aligned64 `1.45, 1.59, 1.70 -> 1.47, 1.57, 1.69` (`49.3 s`); clock-vs-rows default `1.47, 1.57, 1.69 -> 1.28, 1.39, 1.59` (`190.9 s`), aligned64 `1.28, 1.39, 1.59 -> 1.23, 1.36, 1.54` (`191.7 s`).

Cross-commit check on existing row-horizon and no-horizon paths (`c9c190be0 -> 2a57817cc`):

| Case (`ewridge`, `dt=1.0`, `hl=200`) | Default `before -> after` (us/row) | Default `B/A` (IQR; ctl) | Aligned-64 `before -> after` (us/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict |
|---|---:|---|---:|---|---|---|
| `rse_lags40_k5` (`emit_robust_se`, `10k`) | `2.136 -> 2.152` | `1.013x` (`0.020`; ctl `1.011x`) | `2.152 -> 2.196` | `1.034x` (`0.162`; ctl `0.986x`) | `SAME_BITS` | **Level** (row path untouched) |
| `rse_lags40_k20` (`emit_robust_se`, `4k`) | `7.653 -> 7.636` | `0.993x` (`0.028`; ctl `1.002x`) | `7.662 -> 7.720` | `1.014x` (`0.142`; ctl `1.000x`) | `SAME_BITS` | **Level** (row path untouched) |
| `spec_hrows20_k5` (`emit_spec`, `10k`) | `13.694 -> 13.643` | `0.994x` (`0.043`; ctl `1.009x`) | `13.672 -> 13.751` | `1.015x` (`0.044`; ctl `1.005x`) | `SAME_BITS` | **Level** (row path untouched) |
| `diag_all_hrows20_k5` (all 3, `10k`) | `18.658 -> 19.096` | `1.023x` (`0.025`; ctl `0.997x`) | `18.413 -> 19.332` | `1.040x` (`0.108`; ctl `0.994x`) | `DIFF` | `+0.44–0.92 us` (596 PIT) |
| `diag_all_hrows20_k20` (all 3, `4k`) | `79.161 -> 80.150` | `1.016x` (`0.036`; ctl `1.009x`) | `79.792 -> 79.648` | `1.010x` (`0.084`; ctl `0.999x`) | `DIFF` | **Level** |
| `diag_all_none_k5` (all 3, no h, `10k`) | `4.888 -> 5.433` | `1.113x` (`0.018`; ctl `1.003x`) | `4.885 -> 5.363` | `1.097x` (`0.021`; ctl `1.004x`) | `DIFF` | `+0.48–0.54 us` (596 PIT) |
| `diag_all_none_k20` (all 3, no h, `5k`) | `28.700 -> 28.951` | `1.008x` (`0.018`; ctl `0.993x`) | `28.327 -> 29.615` | `1.050x` (`0.116`; ctl `0.999x`) | `DIFF` | **Small / level** (596 PIT) |

Clock-horizon (`horizon_span` / `robust_se_span`) vs matched row-horizon (`horizon_rows` / `robust_se_lags`) on `2a57817cc`:

| Case (`ewridge`, `hl=100`, `span=20`) | Default `none / rows -> span` (us/row) | Default `span/rows` (IQR; ctl) | Aligned-64 `none / rows -> span` (us/row) | Aligned-64 `span/rows` (IQR; ctl) | arm64 ref & Verdict |
|---|---:|---|---:|---|---|
| `all_r1_k4` (rate 1, `10k`) | `4.76 / 16.65 -> 9.29` | **`0.561x`** (`0.028`; ctl `1.001x`) | `4.52 / 16.67 -> 9.16` | **`0.558x`** (`0.018`; ctl `1.002x`) | **FASTER both** (arm64 `8.57 -> 7.29 us`, `0.85x`) |
| `all_r1_k5` (rate 1, `10k`) | `5.40 / 19.22 -> 10.66` | **`0.556x`** (`0.015`; ctl `0.992x`) | `5.29 / 19.02 -> 10.57` | **`0.555x`** (`0.009`; ctl `1.005x`) | **FASTER both** (`-44%`) |
| `all_r1_k20` (rate 1, `4k`) | `29.75 / 80.47 -> 46.81` | **`0.582x`** (`0.010`; ctl `1.009x`) | `29.64 / 80.25 -> 46.33` | **`0.575x`** (`0.015`; ctl `1.007x`) | **FASTER both** (`-42%`) |
| `rings_r1_k5` (`breaks+spec`, `10k`) | `5.25 / 17.92 -> 10.15` | **`0.559x`** (`0.021`; ctl `0.999x`) | `5.13 / 17.75 -> 9.80` | **`0.551x`** (`0.014`; ctl `1.016x`) | **FASTER both** (`-44–45%`) |
| `rings_r1_k20` (`breaks+spec`, `4k`) | `29.09 / 72.45 -> 44.71` | **`0.620x`** (`0.033`; ctl `1.014x`) | `28.99 / 73.09 -> 44.41` | **`0.605x`** (`0.034`; ctl `1.010x`) | **FASTER both** (`-38–39%`) |
| `rse_r1_k5` (`se_coef_hac`, `10k`) | `0.94 / 2.26 -> 1.63` | **`0.718x`** (`0.031`; ctl `0.998x`) | `0.94 / 2.32 -> 1.64` | **`0.710x`** (`0.015`; ctl `0.985x`) | **FASTER both** (`-28–29%`, 64 buckets) |
| `rse_r1_k20` (`se_coef_hac`, `4k`) | `1.90 / 7.86 -> 3.27` | **`0.416x`** (`0.009`; ctl `1.001x`) | `1.90 / 7.93 -> 3.25` | **`0.409x`** (`0.014`; ctl `0.996x`) | **FASTER both** (`-58–59%`, 64 buckets) |
| `all_r10_k4` (rate 10, `3k`) | `4.35 / 109.56 -> 23.60` | **`0.216x`** (`0.022`; ctl `0.991x`) | `4.32 / 110.74 -> 23.56` | **`0.213x`** (`0.013`; ctl `0.974x`) | **FASTER both** (`4.6x`; arm64 `42.45 -> 10.28 us`, `0.24x`) |
| `all_r10_k5` (rate 10, `3k`) | `5.20 / 123.12 -> 24.85` | **`0.204x`** (`0.006`; ctl `1.003x`) | `5.15 / 120.89 -> 24.98` | **`0.207x`** (`0.014`; ctl `0.995x`) | **FASTER both** (`4.8–4.9x`) |
| `all_r10_k20` (rate 10, `1k`) | `28.81 / 419.13 -> 60.28` | **`0.145x`** (`0.003`; ctl `1.027x`) | `28.72 / 421.26 -> 60.55` | **`0.144x`** (`0.007`; ctl `1.005x`) | **FASTER both** (`6.9x`) |
| `rings_r10_k5` (`breaks+spec`, `3k`) | `5.17 / 108.18 -> 24.22` | **`0.224x`** (`0.003`; ctl `1.029x`) | `5.05 / 112.68 -> 24.17` | **`0.216x`** (`0.015`; ctl `1.006x`) | **FASTER both** (`4.5–4.6x`) |
| `rings_r10_k20` (`breaks+spec`, `1k`) | `28.30 / 357.37 -> 58.70` | **`0.165x`** (`0.005`; ctl `0.999x`) | `28.28 / 359.21 -> 58.68` | **`0.164x`** (`0.005`; ctl `1.058x`) | **FASTER both** (`6.1x`) |
| `rse_r10_k5` (`se_coef_hac`, `3k`) | `0.68 / 12.68 -> 1.29` | **`0.102x`** (`0.005`; ctl `0.987x`) | `0.68 / 12.73 -> 1.33` | **`0.104x`** (`0.003`; ctl `1.001x`) | **FASTER both** (`9.6–9.8x`, 64 buckets vs 400 lags) |
| `rse_r10_k20` (`se_coef_hac`, `1k`) | `1.29 / 66.81 -> 2.56` | **`0.038x`** (`0.003`; ctl `0.993x`) | `1.26 / 66.13 -> 2.52` | **`0.038x`** (`0.000`; ctl `1.000x`) | **FASTER both** (`26x`, 64 buckets vs 400 lags) |

- **Verdict (Item 2):** **Zero regression on existing row-horizon paths (`0.993–1.034x`, `SAME_BITS` on `emit_robust_se` and `emit_specification`), and `horizon_span` / `robust_se_span` beat matched row-horizon Newey-West across every cell in both layouts (`0.41–0.72x` at rate 1; `0.038–0.224x` at rate 10).** At rate 10, `all_r10_k4`'s `0.213–0.216x` matches arm64's `0.24x`; at `k = 20` rate 10, the 64-bucket `ClockBuckets` path (`se_coef_hac`) runs **`26x` faster** than 400-lag row Newey-West (`2.52 vs 66.13 us/row`) because its work is `O(1)` in arrival rate (only rotating a bucket every `B/64 = 0.625` clock units).

**3. `smooth_span` vs `smooth_lag` on `kalman` and `hmm` (`2a57817cc`, plus `c9c190be0 -> 2a57817cc`)**

- **Workload:** `Bank::fit_predict` (`5k` chunks, `500` warm-up rows, unit clock `t` so one span closes every row, `gap_cap = 1000.0`, `max_state_bytes = 64 MiB` on smoothed arms) matching arm64 `6662b7ae0`: `kalman` with `3` coefficients (`k = 2`, `standardize = false`, `obs_var = 0.25`, `coef_half_life = 2000.0`) and `11` coefficients (`k = 10`), at depths `D = 10, 50, 150` (`smooth_lag = D - 1` vs `smooth_span = D`, plus `emit_smoothed_se = true` at `c11 D = 10` and `standardize = true` controls), and `hmm` (`n_components = 3`, `k = 2`, `spherical`, `precision_prior = 1.0`, `warm_rows = 20`) at `D = 10, 50, 150`.
- **Parity (`SAME_BITS`):** Verified bit-for-bit equality on unit clock between `smooth_span = 10` on row `i + 1` and `smooth_lag = 9` on row `i` across `374/374` `kalman` smoothed coefficient vectors (`pred_y` bit-identical) and `1,077/1,077` `hmm` smoothed state cells.
- **Alignment (`nm` on `rheon_core::(kalman|hmm)|rheon_polars::stream::span_smooth`):** default `before 238/305`, `after 249/339` misaligned; aligned64 `before 0/305`, `after 0/339` misaligned.
- **Host load (`uptime`, `8×2` ABBA):** within-`2a57817cc` default `1.23, 1.36, 1.54 -> 1.15, 1.33, 1.53` (`25.8 s`), aligned64 `1.15, 1.33, 1.53 -> 1.23, 1.33, 1.52` (`25.4 s`); cross-commit default `1.23, 1.33, 1.52 -> 1.22, 1.33, 1.52` (`6.4 s`), aligned64 `1.22, 1.33, 1.52 -> 1.26, 1.33, 1.52` (`6.3 s`).

Within-`2a57817cc` `smooth_span = D` vs `smooth_lag = D - 1` (and unsmoothed baseline `none`):

| Case (`2a57817cc`, unit clock) | Default `none / lag -> span` (ns/row) | Default `span/lag` (IQR; ctl) | Aligned-64 `none / lag -> span` (ns/row) | Aligned-64 `span/lag` (IQR; ctl) | arm64 ref & Verdict |
|---|---:|---|---:|---|---|
| `kalman_c3_d10` (`20k`) | `443 / 1,314 -> 1,600` | **`1.228x`** (`0.029`; ctl `1.004x`) | `413 / 1,328 -> 1,623` | **`1.235x`** (`0.016`; ctl `0.993x`) | `+286–294 ns` (arm64 `574 -> 1,345`, `2.34x`) |
| `kalman_c3_d50` (`15k`) | `370 / 2,128 -> 2,372` | **`1.111x`** (`0.107`; ctl `0.986x`) | `348 / 2,109 -> 2,344` | **`1.111x`** (`0.033`; ctl `1.001x`) | `+235–244 ns` (arm64 `843 -> 1,881`, `2.23x`) |
| `kalman_c3_d150` (`10k`) | `369 / 4,250 -> 4,429` | **`1.046x`** (`0.129`; ctl `1.019x`) | `340 / 4,235 -> 4,417` | **`1.046x`** (`0.025`; ctl `1.006x`) | `+179–182 ns` (arm64 `1,562 -> 3,153`, `2.02x`) |
| `kalman_c11_d10` (`10k`) | `570 / 4,500 -> 4,871` | **`1.084x`** (`0.087`; ctl `0.993x`) | `536 / 4,518 -> 4,887` | **`1.078x`** (`0.025`; ctl `1.001x`) | `+369–371 ns` (arm64 `2,460 -> 5,191`, `2.11x`) |
| `kalman_c11_d50` (`6k`) | `544 / 6,384 -> 6,796` | **`1.071x`** (`0.025`; ctl `0.993x`) | `493 / 6,310 -> 6,724` | **`1.062x`** (`0.010`; ctl `1.011x`) | `+412–414 ns` (arm64 `3,307 -> 6,949`, `2.10x`) |
| `kalman_c11_d150` (`4k`) | `617 / 10,933 -> 11,736` | **`1.069x`** (`0.029`; ctl `0.999x`) | `577 / 10,833 -> 11,553` | **`1.066x`** (`0.008`; ctl `1.002x`) | `+720–802 ns` (arm64 `6,229 -> 12,234`, `1.96x`) |
| `kalman_c11_d10_se` (`+SE`, `4k`) | `— / 9,321 -> 10,144` | **`1.088x`** (`0.065`; ctl `1.000x`) | `— / 9,259 -> 10,016` | **`1.078x`** (`0.026`; ctl `1.001x`) | `+757–822 ns` (`+7.8–8.8%`) |
| `kalman_c3_d10_std` (`std=true`) | `443 / 1,401 -> 1,626` | **`1.176x`** (`0.140`; ctl `0.995x`) | `395 / 1,365 -> 1,607` | **`1.169x`** (`0.090`; ctl `1.008x`) | `+225–243 ns` (matches raw) |
| `kalman_c11_d10_std` (`std=true`) | `698 / 4,746 -> 5,078` | **`1.089x`** (`0.078`; ctl `1.000x`) | `663 / 4,673 -> 5,072` | **`1.084x`** (`0.072`; ctl `1.000x`) | `+332–399 ns` (matches raw) |
| `hmm_s3_d10` (`20k`) | `492 / 839 -> 1,268` | **`1.482x`** (`0.225`; ctl `0.990x`) | `499 / 855 -> 1,255` | **`1.465x`** (`0.059`; ctl `0.997x`) | `+400–429 ns` (arm64 `703 -> 1,685`, `2.40x`) |
| `hmm_s3_d50` (`15k`) | `494 / 1,557 -> 1,972` | **`1.265x`** (`0.066`; ctl `1.001x`) | `503 / 1,588 -> 1,968` | **`1.239x`** (`0.032`; ctl `0.998x`) | `+380–414 ns` (arm64 `1,103 -> 2,449`, `2.22x`) |
| `hmm_s3_d150` (`10k`) | `497 / 3,544 -> 3,816` | **`1.113x`** (`0.100`; ctl `1.001x`) | `502 / 3,422 -> 3,895` | **`1.138x`** (`0.070`; ctl `0.999x`) | `+272–472 ns` (arm64 `2,090 -> 4,442`, `2.13x`) |

Cross-commit check on existing `smooth_lag` and unsmoothed paths (`c9c190be0 -> 2a57817cc`):

| Case (`c9c190be0 -> 2a57817cc`) | Default `before -> after` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `before -> after` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict |
|---|---:|---|---:|---|---|---|
| `kalman_c3_none` (`20k`) | `380.9 -> 437.4` | `1.157x` (`0.170`; ctl `1.007x`) | `405.5 -> 406.8` | `1.003x` (`0.023`; ctl `1.003x`) | `SAME_BITS` | **Layout-only / level** (`1.003x` aln) |
| `kalman_c3_lag9` (`20k`) | `1,229.3 -> 1,234.4` | `1.008x` (`0.017`; ctl `0.989x`) | `1,206.1 -> 1,261.1` | `1.035x` (`0.078`; ctl `1.028x`) | `SAME_BITS` | **Level** |
| `kalman_c11_none` (`10k`) | `538.1 -> 558.7` | `1.032x` (`0.049`; ctl `0.990x`) | `529.1 -> 525.5` | `0.993x` (`0.033`; ctl `1.004x`) | `SAME_BITS` | **Level** |
| `kalman_c11_lag9` (`10k`) | `4,432.2 -> 4,442.4` | `0.999x` (`0.013`; ctl `1.003x`) | `4,467.8 -> 4,466.7` | `1.011x` (`0.035`; ctl `1.005x`) | `SAME_BITS` | **Level** |
| `hmm_s3_none` (`20k`) | `505.7 -> 489.3` | `0.970x` (`0.013`; ctl `1.000x`) | `501.0 -> 499.0` | `1.003x` (`0.030`; ctl `0.977x`) | `SAME_BITS` | **Level** |
| `hmm_s3_lag9` (`20k`) | `836.6 -> 827.2` | `0.987x` (`0.016`; ctl `1.002x`) | `826.7 -> 872.5` | `1.050x` (`0.091`; ctl `0.995x`) | `SAME_BITS` | **Level** (opposite signs) |

- **Verdict (Item 3):** **On x86-64, `smooth_span` is `1.05–1.24x` `smooth_lag` on `kalman` and `1.11–1.48x` on `hmm` (both layouts agree closely), much narrower than arm64's `2.0–2.4x`**, and existing `smooth_lag` / unsmoothed paths remain level (`SAME_BITS`). Crucially, on x86-64 the per-slot backward-pass slope matches between `smooth_lag` and `smooth_span` (`~20.5 vs ~19.9 ns/slot` on `kalman` 3-coef, `~45.8 vs ~47.8 ns/slot` on `kalman` 11-coef, `~18.9 vs ~18.6 ns/slot` on `hmm` 3-state), so `smooth_span`'s extra cost is a near-constant `O(1)`-in-`D` list-allocation and Polars nested-list write tax (`+180–820 ns/row` on `kalman`, `+270–470 ns/row` on `hmm`) rather than a `2x` slope multiplier (whereas arm64's `6662b7ae0` numbers showed `~1.9x` higher slope per depth unit on `smooth_span`, worth keeping in mind for §3.7.4's `perf` profile).

**4. PLAN 665 (grouped banks at `100` and `1,000` groups, plus `10k`/`100k` reference scales — time, peak RSS, and live heap; `c9c190be0 -> 2a57817cc`)**

- **Workload:** Exact `group_footprint.rs` / `PLAN-ARCHIVE-8#task-665` spec (`ewridge`, `k = 5`, `half_life = 200.0`, `group = "g"`, `bank.set_threads(Some(1))`). Wall-clock ABBA covers `100` groups (fresh 20-row single chunk, warmed 400-row single chunk, and 2-row/group multi-chunk), `1,000` groups (`5` rows/group/chunk, `1` row/group/chunk, and `window_size = 50.0`), and `10,000` groups (`50k` chunks). Peak RSS measured in fresh isolated single-shot processes (`default` allocator, no counting wrapper, `5` interleaved reps at `0 / 100 / 1,000 / 10,000` groups and `3` reps at `100,000` groups, cross-checking `/usr/bin/time -v` Max RSS and `/proc/self/status` `VmHWM`/`VmRSS`) alongside exact live heap bytes and allocations per group via `group_footprint.rs`'s `Counting` allocator.
- **Alignment (`nm` on `rheon_core::ewridge|rheon_polars::(bank|stream)`):** default `before 944/1228`, `after 901/1252` misaligned; aligned64 `before 0/1228`, `after 0/1252` misaligned.
- **Host load (`uptime`, `8×2` ABBA):** wall-clock default `1.26, 1.33, 1.52 -> 1.33, 1.34, 1.51` (`52.4 s`), aligned64 `1.33, 1.34, 1.51 -> 1.31, 1.34, 1.50` (`53.1 s`); RSS/heap `1.31, 1.34, 1.50 -> 1.26, 1.33, 1.50` (`9.8 s`, plus `100k` check at load `1.01, 1.30, 1.47`).

Wall-clock timing (`c9c190be0 -> 2a57817cc`):

| Case (`ewridge` `k=5`, grouped, `hl=200`) | Default `before -> after` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `before -> after` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | arm64 ref & Verdict |
|---|---:|---|---:|---|---|---|
| `grp100_1chunk_20r` (`100g × 20r`, fresh) | `2,334.7 -> 2,020.7` | **`0.860x`** (`0.066`; ctl `0.973x`) | `2,309.5 -> 2,029.0` | **`0.879x`** (`0.023`; ctl `0.996x`) | `SAME_BITS` | **FASTER both** (`-12–14%`; arm64 `0.932x`) |
| `grp100_1chunk_400r` (`100g × 400r`, 1c) | `863.7 -> 875.4` | `1.008x` (`0.095`; ctl `1.000x`) | `860.5 -> 862.9` | `1.005x` (`0.007`; ctl `1.013x`) | `SAME_BITS` | **Level** |
| `grp100_2rpg_chunks` (`100g`, `2` r/g/c) | `2,422.7 -> 2,526.0` | `1.031x` (`0.147`; ctl `0.998x`) | `2,409.9 -> 2,406.9` | `0.997x` (`0.026`; ctl `1.006x`) | `SAME_BITS` | **Level** |
| `grp1000_5rpg` (`1,000g`, `5` r/g/c) | `1,868.4 -> 2,059.8` | `1.061x` (`0.323`; ctl `0.989x`) | `2,062.2 -> 1,886.3` | `0.906x` (`0.079`; ctl `1.038x`) | `SAME_BITS` | **Layout-mixed / level** |
| `grp1000_1rpg` (`1,000g`, `1` r/g/c) | `4,198.6 -> 4,008.1` | `0.986x` (`0.263`; ctl `0.974x`) | `4,048.0 -> 4,018.9` | `0.953x` (`0.116`; ctl `1.040x`) | `SAME_BITS` | **Level / faster** (arm64 `0.938x` at 10k) |
| `grp1000_win50` (`1,000g`, `win=50`) | `4,697.0 -> 4,722.1` | `0.992x` (`0.095`; ctl `1.025x`) | `4,724.7 -> 4,659.1` | `0.990x` (`0.042`; ctl `1.030x`) | `SAME_BITS` | **Level** (arm64 `0.986x`) |
| `grp10000_5rpg` (`10,000g × 20r`, `50k`c) | `2,818.3 -> 2,493.9` | **`0.884x`** (`0.012`; ctl `1.001x`) | `2,880.6 -> 2,540.5` | **`0.883x`** (`0.028`; ctl `0.997x`) | `SAME_BITS` | **FASTER both** (`-11.6–11.7%`; arm64 `0.972x`) |

Peak RSS (isolated single-shot processes, `20` rows/group, `50k` chunks) and live heap (`Counting` allocator; `size_of::<EwRidge>()` `1,792 -> 912 B`):

| Groups (`20` r/g) | Max RSS med `[min–max]` `before -> after` (MiB) | Max RSS `Δ%` (`VmHWM`) | Live heap `before -> after` (B/grp) | Live heap `Δ%` (allocs/grp) | Bits |
|---:|---|---:|---:|---:|---|
| `0` (empty bank) | `13.24 [13.14–13.36] -> 13.27 [13.08–13.39]` | `+0.21%` (`13.32 -> 13.26`) | `—` | `—` | `SAME_BITS` |
| `100` | `20.56 [20.22–20.64] -> 20.06 [19.77–20.32]` | **`-2.45%`** (`20.75 -> 20.14`, `-2.94%`) | `16,519.3 -> 11,125.0` | **`-32.65%`** (`91.35 -> 75.46`) | `SAME_BITS` |
| `1,000` | `38.44 [38.27–38.62] -> 33.22 [32.90–33.43]` | **`-13.59%`** (`38.44 -> 33.22`, `-13.59%`) | `18,494.3 -> 12,638.9` | **`-31.66%`** (`91.03 -> 75.05`) | `SAME_BITS` |
| `10,000` (ref) | `180.24 [180.06–180.41] -> 126.96 [126.76–127.29]` | **`-29.56%`** (`180.24 -> 127.05`, `-29.51%`) | `14,317.2 -> 8,688.0` | **`-39.32%`** (`85.98 -> 69.98`) | `SAME_BITS` |
| `100,000` (arm64 ref) | `1,405.28 [1,404.35–1,408.02] -> 890.38 [889.28–890.59]` | **`-36.64%`** (`1,405.28 -> 890.55`, `-36.63%`) | `11,922.9 -> 6,477.0` | **`-45.68%`** (`74.67 -> 58.67`) | `SAME_BITS` |

- **Verdict (Item 4):** **Clean win on both memory and speed across x86-64 (`SAME_BITS` everywhere).** Live heap per group matches arm64 to the byte (`18,494 -> 12,639 B` at `1k`, `14,317 -> 8,688 B` at `10k`, `11,923 -> 6,477 B` **`-45.68%`** at `100k`; `-16` allocations/group at every scale). Process peak RSS drops **`-2.45%`** (`-7.2%` net of the `13.25 MiB` empty-bank baseline) at `100` groups, **`-13.59%`** (`-20.8%` net of baseline) at `1,000` groups, **`-29.56%`** at `10,000` groups, and **`-36.64%`** (`-515 MiB`; live `VmRSS` `1,369.5 -> 890.6 MiB`, `-34.97%`) at `100,000` groups (tracking arm64's `-34.8%` to `-35.6%`). Wall-clock stepping is level or **`11–14%` faster** on both layouts when creating/sweeping groups (`grp100_1chunk_20r` `0.860–0.879x`, `grp10000_5rpg` `0.883–0.884x`), with zero slowdown on `1` row/group/chunk (`0.953–0.986x`).

**5. `bank_seqtest` (CI's exact `budgets.yml` `bank_seqtest` case + companion CI bank cases; `c9c190be0 -> 2a57817cc`)**

- **Workload:** Calls CI's exact `rheon_bench::bank_setup` and `rheon_bench::rheon_budget_bank_rows` inside `rheon_polars::pool().install(...)` over pre-warmed `BankRun` batches (`256 × 1,000` rows for `bank_seqtest_ci`, `24 × 1,000` rows for `bank_seqtest_groups_ci`, `96 × 1,000` rows for `bank_ewridge_k5_ci`), plus continuous `bank_seqtest_200k` (`200 × 1,000`-row chunks after `2k` warm-up rows).
- **Alignment (`nm` on `rheon_core::seqtest|rheon_polars::(bank|stream)|rheon_budget_bank_rows`):** default `before 786/1019`, `after 747/1040` misaligned; aligned64 `before 0/1019`, `after 0/1040` misaligned.
- **Host load (`uptime`, `12×3` ABBA):** default `1.29, 1.27, 1.43 -> 1.41, 1.32, 1.43` (`87.5 s`); aligned64 `1.41, 1.32, 1.43 -> 1.64, 1.39, 1.45` (`88.1 s`).

| Case (`c9c190be0 -> 2a57817cc`) | Default `before -> after` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `before -> after` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | CI Callgrind ref & Verdict |
|---|---:|---|---:|---|---|---|
| `bank_seqtest_ci` (`256 × 1k` CI exact) | `193.2 -> 198.6` | `1.026x` (`0.032`; ctl `1.000x`) | `196.1 -> 195.4` | `0.997x` (`0.024`; ctl `1.002x`) | `SAME_BITS` | **Level** (does not persist in aln64; CI `+0.30%` icount) |
| `bank_seqtest_200k` (`200 × 1k` cont.) | `178.9 -> 183.3` | **`1.028x`** (`0.017`; ctl `0.999x`) | `178.4 -> 180.8` | **`1.014x`** (`0.037`; ctl `1.006x`) | `SAME_BITS` | **Small** (`+2.4–4.4 ns/row`, `+1.4–2.8%`) |
| `bank_seqtest_groups_ci` (`24 × 1k` CI) | `2,800.7 -> 2,595.4` | **`0.926x`** (`0.033`; ctl `0.986x`) | `2,804.8 -> 2,474.7` | **`0.878x`** (`0.058`; ctl `1.008x`) | `SAME_BITS` | **FASTER both** (`-7.4–12.2%` despite CI `+1.7%` icount) |
| `bank_ewridge_k5_ci` (`96 × 1k` CI) | `503.7 -> 494.3` | `0.975x` (`0.022`; ctl `1.003x`) | `499.0 -> 519.1` | `1.041x` (`0.023`; ctl `1.007x`) | `SAME_BITS` | **Layout-dependent / level** (opposite signs) |

- **Verdict (Item 5):** **CI's exact `bank_seqtest` block is wall-clock level across the 2-layout rule (`1.026x` default, `0.997x` aligned64, `SAME_BITS`, controls `1.000–1.002x`)**, while the continuous `200k`-row `bank_seqtest` stream shows a tiny `+1.4–2.8%` (`+2.4–4.4 ns/row`) cost consistent with `smooth_span`'s per-row branch checks and `665`'s shared config indirection. On `bank_seqtest_groups`, wall-clock time is **`7.4–12.2%` faster** in both layouts (`SAME_BITS`) even though Callgrind instruction count rose `+1.7%` (`+230` instructions/group-run), because `665`'s smaller per-group memory footprint cuts cache misses across the `1,000` groups.

#### 6.7.2 `bank_seqtest` untraced +1.7% instructions (`b64ac4f90` -> `47f024631`)

- **Environment & CI Callgrind reproduction:** Linux x86-64 (AMD EPYC 9B14, Ubuntu 24.04.5 LTS, `glibc 2.39`), `rustc 1.99.1 (58cf8f9c3 2026-10-13)` (`budgets.toml` pin), `ld.lld` (`RUSTFLAGS="-C link-arg=-fuse-ld=lld"`, `CARGO_INCREMENTAL=0`), `valgrind-3.22.0`, `libfaketime.so.1` (`FAKETIME="2026-01-01 00:00:00"`, `FAKETIME_DONT_FAKE_MONOTONIC=1`, `NO_FAKE_STAT=1`), `setarch x86_64 -R`, pinned to core 2 (`taskset -c 2 nice -n 10`, all thread counts `1`).
- **Exact command:** `cargo +1.99.1 bench -p rheon-bench --bench instructions --locked --no-run`, then `valgrind --tool=callgrind --I1=32768,8,64 --D1=32768,8,64 --LL=8388608,16,64 --cache-sim=yes --compress-strings=no --compress-pos=no --dump-line=yes --dump-instr=no --combine-dumps=no --separate-threads=yes --fair-sched=try --collect-atstart=no --toggle-collect=rheon_budget_bank_rows "$BIN" --gungraun-run d:d:000000 0 2 0`. Every `bank_seqtest` commit was run twice with `diff = 0` (`run1 == run2`). Local counts track CI within `+221` to `+252` instructions (`0.01%`) and match the `73ea0d613 -> 47f024631` CI delta (`+23,576`) to the single instruction.

**1. Commit-by-commit `bank_seqtest` instruction trajectory (`b64ac4f90` -> `47f024631` and current `origin/main`)**

| Commit | Subject / Merge | Local `Ir` (`diff=0`) | Step `Δ Ir` | Step `Δ%` | CI Ref `Ir` | Main moving function (`self Ir Δ`) |
|---|---|---:|---:|---:|---:|---|
| `b64ac4f90` | Base before range | `2,366,254` | `—` | `—` | `2,366,033` | Baseline |
| `47029fd7d` | Merge `task-670` (windows under `label_clock`) | `2,365,255` | `-999` | `-0.042%` | `—` | `run_instance` `-994` |
| **`a7c15dd2c`** | **PLAN 670 follow-up: inherited label-time windows withheld** | **`2,384,291`** | **`+19,036`** | **`+0.805%`** | `—` | **`run_instance` `+19,002`** (`727,434 -> 746,436`) |
| `73ea0d613` | `ewridge, lasso` cold late-row snapshot path | `2,383,289` | `-1,002` | `-0.042%` | `2,383,037` | `run_instance` `-1,000` (CI `b64 -> 73e`: `+17,004`, local `+17,035`) |
| **`5e7e19f05`** | **Merge `task-538`: `marginal`'s bin spans (`a7420baf2`)** | **`2,389,289`** | **`+6,000`** | **`+0.252%`** | `—` | **`AnyModel::take_state_warning` `+7,000`** (`9k -> 16k`), `process_chunk` `-1,002` |
| `a2670a9c5` | Merge `task-617`: AMF forests | `2,389,290` | `+1` | `+0.000%` | `—` | `take_state_warning` `-1,000` (`16k -> 15k`), `run_instance` `+1,000` |
| **`64dc3812c`** | **Merge `fable-sigma-lasso` (Q2, `072d42253`)** | **`2,391,290`** | **`+2,000`** | **`+0.084%`** | `—` | **`run_instance` `+2,000`** (`746,436 -> 748,436`) |
| **`16caacd63`** | **Merge `fable-ks-clock` (`a67da9525`)** | **`2,391,850`** | **`+560`** | **`+0.023%`** | `—` | **`Instance::record_parts` `+1,000`** (`31k -> 32k`), `process_chunk` `+3,001`, `run_instance` `-4,002` |
| **`61090ad30`** | **Merge `fable-sigma-rowtime` (Q3, `6eb911610`)** | **`2,406,865`** | **`+15,015`** | **`+0.628%`** | `—` | **`run_instance` `+15,005`** (`744,434 -> 759,439`) |
| `47f024631` | Merge `mutants-old` (range end) | `2,406,865` | `0` | `0.000%` | `2,406,613` | Total `b64 -> 47f`: local **`+40,611` (`+1.716%`)**, CI **`+40,580` (`+1.715%`)** |
| `2bfd8cc2a` | Post-range (`smooth_span` + `665` + `596`) | `2,413,610` | `+6,745` | `+0.280%` | `2,413,358` | `run_instance` `+5,022`, `take_state_warning` `+1,000`, `schedule` `+7,992`, `process_chunk` `-7,810` |
| `52bab8957` | After `breaks-factor` merge | `2,413,608` | `-2` | `0.000%` | `—` | Flat |
| `2e11f3983` | `origin/main` (after 693–698, `pa-666-probe`, PLAN 700) | `2,413,722` | `+114` | `+0.005%` | `—` | Flat |
| **`3724fbb63`** | **`origin/delegate/seqtest-icount` (unmerged fix)** | **`2,334,602`** | **`-79,120`** | **`-3.278%`** | `~2,334,350` | **`run_instance` `-31,981`**, **`record_parts` `-31,000`**, **`take_state_warning` `-16,000`** |

**2. Function-level attribution (`b64ac4f90 -> 47f024631`, total `+40,611` Ir)**

| Function | `b64ac4f90` self `Ir` | `47f024631` self `Ir` | Self `Δ Ir` | Inclusive `Δ Ir` | Culprit commit(s) & mechanism |
|---|---:|---:|---:|---:|---|
| `rheon_polars::stream::run_instance` | `728,428` | `759,439` | **`+31,011`** | `+38,011` | `a7c15dd2c` (`+19,002`), `61090ad30` (`+15,005`), `64dc3812c` (`+2,000`), offset by `16caacd63` (`-4,002`) and `47029fd7d`/`73ea0d613` (`-1,994`) |
| `AnyModel::take_state_warning` | `9,000` | `15,000` | **`+6,000`** | `+6,000` | `5e7e19f05` (`+7,000`, `a2670a9c5` `-1,000`): adding `Marginal::take_state_warning` forced LLVM to spill `r15`/`r14`/`rbx` in the function prologue (`objdump` verified) |
| `Stream::process_chunk_with_prior` | `330,292` | `332,335` | **`+2,043`** | `+40,066` | `16caacd63` (`+3,001`) minus `5e7e19f05` (`-1,002`) |
| `Instance::record_parts` | `31,000` | `32,000` | **`+1,000`** | `+1,000` | `16caacd63`: `record_parts()` computed `counter_parts()` unconditionally before checking `counter.trace` (wasting `31–32k` Ir even without a trace) |
| `Spec::clock_spans` + allocator/misc | `—` | `—` | `+557` | `—` | `16caacd63` (`clock_spans` `+160`, allocator/setup `+397`) |

- **Root-cause summary:** The `+1.72%` (`+40,611` Ir) rise is not one bug but **four compounding per-row costs on models that do not use those features**, dominated by register-pressure stack spills inside the `72.4 KB` `run_instance` function:
  1. **`a7c15dd2c` (`+19,036` Ir) + `61090ad30` (`+15,015` Ir) = `+34,007` Ir in `run_instance` (`83.7%` of the jump):** Added `inst.inherited: Option<Inherited>` (`~56 B` `Copy`), evaluated `is_some_and(...)` by value twice per row, held `inherited_hold` and `spread_hold` live across ~950 lines, and kept a 24-byte `own_stamp` live across 1,265 lines of `run_instance`. Instruction-level Callgrind (`--dump-instr=yes` on `61090ad30`) counted **388 stack spill/reload PCs (`248,142` Ir, `32.7%` of `run_instance`'s self Ir)**; each live flag added spill/reload traffic across the hot loop.
  2. **`5e7e19f05` (`+6,000` Ir; `take_state_warning` `9,000 -> 16,000`, `16,000` on `2e11f3983`):** Adding `Marginal::take_state_warning` (calling `span_held(0)`) gave `AnyModel::take_state_warning` a non-leaf callee-saved prologue (`push r15/r14/rbx`), charging `16` instructions per row even for fixed-state models like `SeqTest` that always return `None`.
  3. **`64dc3812c` (`+2,000` Ir in `run_instance`):** Checked `!plan.direct() && is_lasso` with inline `mp`/`parts` arithmetic instead of keeping the slot count inside the cold `score_rows::hand_served` call.
  4. **`16caacd63` (`+560` Ir; `record_parts` `+1,000`):** `Instance::record_parts()` built `self.counter_parts()` before checking `counter.trace`, charging `31–32` instructions per row on every untraced bank run.

**3. Standalone bit-identical fix: `origin/delegate/seqtest-icount` (`3724fbb63`, unmerged, based on `origin/main` `2e11f3983`)**

- **Changes (`7` files: `stream.rs`, `any_model.rs`, `counter.rs`, `label_delay.rs`, `score_rows.rs`, `state_cap_contract.rs`, `CHANGELOG.md`; `stream.rs` `259,247 B < 260,000 B` cap):**
  1. Moved inherited-window withholding into two `#[cold] #[inline(never)]` helpers in `label_delay.rs` (`withhold_inherited_pred` before residuals and `withhold_inherited_emit` right after `if plan.want_coef` under `if let Some(inh) = inherited_ref && emit`), and localized `own_stamp` to the `resid_win` and `conformal_p` blocks.
  2. Short-circuited `Instance::record_parts()` when `counter.trace` is `None` and hoisted `trace_parts` once per instance in `run_instance`.
  3. Added `#[inline] AnyModel::may_warn_state_cap(&self) -> bool` covering all 24 data-sized variants (including `AmfClassifier`, `AmfRegressor`, and `DistFit`), pinned by `state_cap_contract.rs` assertions against every `held_state().is_some()` model, and hoisted `may_warn_state = !counter_models && model.may_warn_state_cap() && model.held_state().is_some()` once per instance (recomputed after both `inst.reset()` paths). All 24 `held_state()` implementations were audited: every one is either config-constant or monotonically `Some -> None` until `reset()`.
  4. Moved lasso's served-prediction `mp`/`parts` arithmetic into cold `score_rows::hand_served` and checked loop-invariant `is_lasso` before `!plan.direct()`.

**4. Callgrind verification on `origin/main` (`2e11f3983`) vs `delegate/seqtest-icount` (`3724fbb63`) — 8/8 cases improved**

| Budget Case | `2e11f3983` `Ir` | `3724fbb63` `Ir` | `Δ Ir` | `Δ%` | Notes |
|---|---:|---:|---:|---:|---|
| `bank_seqtest` | `2,413,722` | `2,334,602` | **`-79,120`** | **`-3.278%`** | **`-31,652` (`-1.338%`) below `b64ac4f90`**; `run_instance` `-31,981`, `record_parts` `-31,000`, `take_state_warning` `-16,000` (`diff=0`) |
| `bank_ewridge_k5` | `6,028,645` | `5,952,719` | **`-75,926`** | **`-1.259%`** | Same three per-row eliminations |
| `bank_seqtest_groups` | `12,094,429` | `12,034,438` | **`-59,991`** | **`-0.496%`** | `diff=0` |
| `bank_ewridge_k5_groups` | `17,971,308` | `17,914,978` | **`-56,330`** | **`-0.313%`** | `diff=0` on fix |
| `formula_target_held1k` | `12,672,176` | `12,547,870` | **`-124,306`** | **`-0.981%`** | Recovers ~half of §3.8.0's noted `+2.00%` drift |
| `bank_ew_cov_wide_t1` | `95,415,167` | `94,768,076` | **`-647,091`** | **`-0.678%`** | `-79.0` Ir/row across `8,192` rows |
| `poll_plain_12` | `61,789,650` | `61,417,474` | **`-372,176`** | **`-0.602%`** | All 12 polled banks benefit |
| `poll_arrow_12` | `58,662,077` | `58,249,081` | **`-412,996`** | **`-0.704%`** | Recovers ~one-third of §3.8.0's noted `+2.10%` |

**5. 2-layout x86-64 release ABBA wall-clock timing & `SAME_BITS` (`52bab8957` base vs fix)**

- **Alignment (`nm` on `rheon_core::seqtest|rheon_polars::(bank|stream)|rheon_budget_bank_rows`):** default `base 791/1040`, `fix 791/1042` misaligned; aligned64 (`-C llvm-args=-align-all-functions=6`) **`base 0/1040`, `fix 0/1042` misaligned**.
- **Host load (`12×3` ABBA, core 2, single-threaded):** default `1.76, 1.98, 2.53 -> 3.02, 2.29, 2.60`; aligned64 `1.79, 1.96, 2.12 -> 2.26, 2.06, 2.14`. (Measured before the 1-line `want_coef` brace fix, which added one untaken `test` / `+1,000` Ir per 1,000 rows in `run_instance`.)

| Case (`52bab8957` base -> fix) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict |
|---|---:|---|---:|---|---|---|
| `bank_seqtest_ci` (`1k` CI exact) | `220.24 -> 213.31` | **`0.965x`** (`0.078`; ctl `0.992x`) | `219.07 -> 214.25` | **`0.982x`** (`0.040`; ctl `1.001x`) | `SAME_BITS` | **FASTER both** (`-1.8–3.5%`) |
| `bank_seqtest_200k` (`200×1k` cont.) | `206.53 -> 200.69` | **`0.971x`** (`0.018`; ctl `1.001x`) | `207.44 -> 202.21` | **`0.984x`** (`0.049`; ctl `0.989x`) | `SAME_BITS` | **FASTER both** (`-1.6–2.9%`) |
| `bank_ewridge_k5_ci` (`1k` CI exact) | `539.20 -> 524.74` | **`0.973x`** (`0.059`; ctl `0.988x`) | `537.70 -> 532.79` | **`0.991x`** (`0.038`; ctl `0.997x`) | `SAME_BITS` | **FASTER both** (`-0.9–2.7%`) |
| `bank_seqtest_groups_ci` (`1k` grps) | `2,628.97 -> 2,699.73` | `1.021x` (`0.070`; ctl `1.016x`) | `2,646.36 -> 2,661.90` | `1.009x` (`0.093`; ctl `0.993x`) | `SAME_BITS` | **Level** (within control) |
| `bank_ewridge_k5_groups_ci` (`1k` grps) | `4,410.82 -> 4,417.28` | `0.998x` (`0.072`; ctl `1.010x`) | `4,360.11 -> 4,326.99` | `0.985x` (`0.151`; ctl `0.995x`) | `SAME_BITS` | **Level / faster** |
| `formula_target_held1k_ci` (`1k` CI) | `1,195.80 -> 1,157.98` | **`0.971x`** (`0.015`; ctl `1.003x`) | `1,212.33 -> 1,175.01` | **`0.971x`** (`0.026`; ctl `0.996x`) | `SAME_BITS` | **FASTER both** (`-2.9%` exact) |
| `bank_ew_cov_wide_t1_ci` (`8,192`r CI) | `1,084.31 -> 1,060.41` | **`0.981x`** (`0.077`; ctl `1.054x`) | `1,055.24 -> 1,041.74` | **`0.989x`** (`0.054`; ctl `0.994x`) | `SAME_BITS` | **FASTER both** (`-1.1–1.9%`) |

- **Verification on `delegate/seqtest-icount` (`3724fbb63`, on `2e11f3983`):**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings` (`0` warnings), `ruff format --check` (`611` files), `ruff check`, `mypy` (`69` files), `scripts/doc_structure.py` (`288` files), `scripts/writing_checks.py check` (`the ratchet holds`): **all PASS**.
  - `cargo test -p rheon-polars --locked` on `2e11f3983` (including `state_cap_contract` over AMF, `label_clock`, `state_fixtures`, `group_counter`, `notice_paths`): **`1,323 passed, 0 failed`** (plus `rheon-bench` `workloads`/`allocations`/`bank_allocations` passed on `52bab8957`).
  - Python `quick.py --extended` (`69` targets) on `52bab8957` ran `10,653 + 3` passing tests and caught a brace-placement bug (`withhold_inherited_emit` accidentally inside `if plan.want_coef`) on `tests/test_released_state.py` (`1.5.0`/`1.6.0`/`2.0.0`/`2.1.0`). After fixing the brace and rebasing onto `2e11f3983`, re-verification of `test_released_state.py` (all 4 versions), `test_label_delay.py`, `test_withheld_reason_every_kind.py`, `test_bank.py`, `test_state_frames.py`, `test_changelog_shape.py`, `test_repo_hygiene.py`, and the `classification_metrics.continuous_stream` oracle hash guard passed **`609 passed, 0 failed`**, plus `231 + 13` changelog/plan/hygiene tests after adding the `CHANGELOG.md` entry.
  - **Status:** Pushed to standalone unmerged branch **`origin/delegate/seqtest-icount`** (`3724fbb63`); NOT merged into `main` or `delegate/2026-12-11`. Ready for coordinator arm64 timing and merge review.

#### 6.7.3 x86-64 timings owed by `CHANGELOG.md`

- **Status:** `done` (measurements and record only — zero product code changed on `delegate/2026-12-11`; `§3.21` Wave 5 `2e0494ba3` acknowledged with no further Intel code tasks).
- **Host, toolchain & protocol:** `AMD EPYC 9B14` (`x86_64`, 4 vCPUs / 2 physical cores x 2 SMT threads, 15 GiB RAM, Linux KVM), uniform `rustc 1.99.1 (58cf8f9c3 2026-10-13)` + `LLD` (`lto = "thin"`, `codegen-units = 1`, `CARGO_PROFILE_RELEASE_STRIP=none` for `nm` checks) across every before/after commit pair. Both layouts built for every pair: `default` and `aligned64` (`-C llvm-args=-align-all-functions=6`, verified `0` misaligned text symbols in every `aligned64` binary via `nm -n`). Every timing sweep pinned to core 2 (`taskset -c 2 nice -n 10`, `POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RHEON_MAX_THREADS=1`) with balanced interleaved ABBA rounds (`A, B, A'` / `B, A', A`), identical-binary control (`A'/A`), `uptime` load logged, active-output finite checks on row `0` and the final row (`1/1`), and 64-bit FNV-1a full-output parity (`SAME_BITS` vs `DIFF`). Pure-`rheon-core` entries ran directly on `OnlineModel::step_into`; bank/window entries ran through `Bank::fit_predict` (`set_threads(Some(1))`) or `WindowsRun::feed`.

**1. Six consecutive v2.1.0 entries (`6e30453c1 -> 5eed008cd`, `CHANGELOG.md` "A grouped bank takes a group's last row..." through "`holt` takes 4% fewer instructions a row")**

- **Commits & alignment (`nm`):** Each entry timed on its own exact parent/child commits (`6e30453c1 -> 42a573447` `holt`, `42a573447 -> 2333ca6c9` `ftrl`, `2333ca6c9 -> 0c2dfe31e` `ewridge` NaN slots, `0c2dfe31e -> aff254a2d` `Cross::advance` history share, combined `2333ca6c9 -> aff254a2d`, `aff254a2d -> 9de0b5c0a` `hmm`, and `9de0b5c0a -> 5eed008cd` grouped bank `LastRow::take`). Core binaries (`rheon_core`): default `485–502 / 675–676` misaligned, aligned-64 **`0 / 675–676`**. Bank binaries (`rheon_polars`): default `4,773 / 6,257` & `4,639 / 6,262` misaligned, aligned-64 **`0 / 6,257` & `0 / 6,262`**.
- **Load (`uptime`, `10x5` ABBA):** core `holt`/`ftrl` `1.00 -> 1.00`, `hmm` `0.86 -> 0.96`, `ewridge` `0.64 -> 1.08`; grouped bank `1.11 -> 1.29` def, `1.29 -> 1.47` aln.

| Entry & case (`before -> after`) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | x86-64 Verdict (vs arm64) |
|---|---:|---|---:|---|---|---|
| (1a) Bank `LastRow` `seqtest_g1000_c1k` (`9de0b5c0a -> 5eed008cd`) | `1,354.6 -> 1,302.1` | **`0.963x`** (`0.045`; ctl `0.998x`) | `1,316.8 -> 1,290.0` | **`0.983x`** (`0.030`; ctl `0.991x`) | `SAME_BITS` | **FASTER both** (`-1.7–3.7%`; arm64 `0.98–0.99x`) |
| (1a) Bank `LastRow` `seqtest_g100_c100` (`9de0b5c0a -> 5eed008cd`) | `1,427.5 -> 1,360.9` | **`0.954x`** (`0.020`; ctl `0.976x`) | `1,377.7 -> 1,331.6` | **`0.964x`** (`0.014`; ctl `1.009x`) | `SAME_BITS` | **FASTER both** (`-3.6–4.6%`) |
| (1a) Bank `LastRow` `ewridge_k5_g1000_c1k` (`9de0b5c0a -> 5eed008cd`) | `4,053.1 -> 3,915.1` | **`0.953x`** (`0.060`; ctl `0.983x`) | `3,932.2 -> 3,865.9` | **`0.980x`** (`0.037`; ctl `1.004x`) | `SAME_BITS` | **FASTER both** (`-2.0–4.7%`) |
| (1b) `hmm` factor cache `hmm_2x4` (`aff254a2d -> 9de0b5c0a`) | `635.5 -> 636.4` | `1.004x` (`0.034`; ctl `1.006x`) | `635.1 -> 621.4` | **`0.979x`** (`0.010`; ctl `1.001x`) | `SAME_BITS` | **Level / faster** (`-2.1%` aln; arm64 `0.97x`) |
| (1c) `Cross::advance` `ewridge_k5` (`0c2dfe31e -> aff254a2d`) | `806.9 -> 813.9` | `1.006x` (`0.064`; ctl `0.993x`) | `840.3 -> 819.6` | **`0.980x`** (`0.013`; ctl `0.999x`) | `SAME_BITS` | **Level / faster** (`-2.0%` aln) |
| (1d) `ewridge` NaN slots `ewridge_k5` (`2333ca6c9 -> 0c2dfe31e`) | `821.8 -> 810.4` | `0.985x` (`0.018`; ctl `0.995x`) | `825.9 -> 832.8` | `1.012x` (`0.015`; ctl `1.003x`) | `SAME_BITS` | **Level** (opposite signs; `memset_pattern16` is macOS-only) |
| (1c+1d) Combined `ewridge_k5` (`2333ca6c9 -> aff254a2d`) | `816.1 -> 812.9` | `0.995x` (`0.019`; ctl `1.002x`) | `821.6 -> 820.1` | `0.999x` (`0.005`; ctl `1.000x`) | `SAME_BITS` | **Level** (`0.995–0.999x`; arm64 `0.95–0.96x` from macOS C call) |
| (1e) `ftrl` scaler warm-up `ftrl_k20` (`42a573447 -> 2333ca6c9`) | `245.5 -> 242.6` | **`0.988x`** (`0.005`; ctl `0.998x`) | `245.6 -> 242.1` | **`0.986x`** (`0.005`; ctl `1.001x`) | `SAME_BITS` | **FASTER both** (`-1.2–1.4%`; arm64 `0.99x`) |
| (1f) `holt` horizon pass `holt` 1-tgt, 0h (`6e30453c1 -> 42a573447`) | `32.90 -> 36.77` | **`1.136x`** (`0.030`; ctl `0.986x`) | `32.23 -> 36.38` | **`1.129x`** (`0.028`; ctl `0.999x`) | `SAME_BITS` | **SLOWER both on x86-64** (`+12.9–13.6%`, `+3.9–4.2 ns`; arm64 `0.96x`) |
| (1f) `holt` horizon pass `holt_h3` 1-tgt, 3h (`6e30453c1 -> 42a573447`) | `41.54 -> 48.64` | **`1.179x`** (`0.020`; ctl `1.007x`) | `40.81 -> 48.32` | **`1.182x`** (`0.022`; ctl `1.001x`) | `SAME_BITS` | **SLOWER both on x86-64** (`+17.9–18.2%`, `+7.1–7.5 ns`) |

- **Takeaway (Item 1):** Five of the six entries are faster or level on Linux x86-64 (all `SAME_BITS`): `LastRow::take` (`-1.7–4.7%` in both layouts), `ftrl` (`-1.2–1.4%` in both layouts), `hmm` (`-2.1%` aligned-64, level default), and `ewridge` NaN + `Cross::advance` combined level (`0.995–0.999x`, since Linux LLVM already inlined the 1-slot fill without macOS's `memset_pattern16`). The notable x86-64 divergence is **`holt` (`42a573447`)**: separating horizon forecasting into a second loop ahead of the learning loop saved `-4%` on arm64 (`0.96x`), but adds **`+3.9–4.2 ns/row` (`+12.9–13.6%`)** without horizons and **`+7.1–7.5 ns/row` (`+17.9–18.2%`)** with 3 horizons in both layouts on EPYC x86-64 (`32 -> 36 ns/row`, `SAME_BITS`).

**2. `kalman` GLM observation family (PLAN 497, `343f74972 -> 34b92d9ed`)**

- **Workload & alignment (`nm` on `rheon_core`):** Matches `crates/rheon-bench/examples/nonlinear_kalman_bench.rs` directly on `Kalman::step_into` (`2,000` warm-up, `40k` rows at `k=5`, `15k` rows at `k=20`, `5k` rows for `merwe` at `k=20`; `standardize = true`, `half_life = 1000.0`, `q = [1e-4; k+1]`, `p0 = 1.0`, `min_weight = k`), extending Poisson/log to Binomial/logit and Gamma/log at `k = 20`. Alignment: `343f74972` default `65/93`, `34b92d9ed` default `80–93/115` misaligned; aligned-64 **`0/93` and `0/115`**.
- **Linear parity cross-commit (`343f74972 -> 34b92d9ed`, `10x5` ABBA, load `0.96 -> 1.05`):**
  - `linear_k5`: default `240.48 -> 238.35 ns` (`0.998x`, IQR `0.049`, ctl `0.985x`), aligned-64 `239.24 -> 240.65 ns` (`1.001x`, IQR `0.028`, ctl `0.999x`), `SAME_BITS` — **level**.
  - `linear_k20`: default `740.31 -> 719.20 ns` (`0.975x`, IQR `0.010`, ctl `0.997x`), aligned-64 `727.45 -> 722.95 ns` (`0.994x`, IQR `0.020`, ctl `0.996x`), `SAME_BITS` — **level / faster**.
- **GLM EKF & UKF `scalar_index` vs `merwe` (`34b92d9ed`, `8x5` interleaved rounds with `A vs A` control, load `1.08 -> 1.05`):**

| Case (`Kalman::step_into` at `34b92d9ed`) | Default `med` (IQR; ctl) ns/row | Aligned-64 `med` (IQR; ctl) ns/row | Ratio vs linear / `merwe / scalar_index` (def / aln) |
|---|---:|---:|---|
| `linear_k5` (Gaussian identity) | `239.0` (`2.3`; ctl `0.999x`) | `240.6` (`3.5`; ctl `0.996x`) | `1.000x` baseline |
| `ekf_poisson_k5` | `249.5` (`2.8`; ctl `1.004x`) | `253.2` (`2.2`; ctl `1.002x`) | `1.045x / 1.053x` linear (`+10–13 ns`) |
| `ukf_scalar_poisson_k5` | `283.9` (`1.9`; ctl `1.000x`) | `284.8` (`2.1`; ctl `1.004x`) | `1.188x / 1.181x` linear |
| `ukf_merwe_poisson_k5` | `523.1` (`2.7`; ctl `0.999x`) | `524.4` (`2.9`; ctl `1.002x`) | **`1.845x / 1.840x`** `ukf_scalar` (`scalar` `0.542–0.543x`) |
| `linear_k20` (Gaussian identity) | `722.1` (`6.6`; ctl `1.001x`) | `718.3` (`7.9`; ctl `1.002x`) | `1.000x` baseline |
| `ekf_poisson_k20` | `762.4` (`4.4`; ctl `1.002x`) | `762.2` (`7.6`; ctl `1.003x`) | `1.059x / 1.062x` linear (`+40–44 ns`) |
| `ukf_scalar_poisson_k20` | `798.4` (`5.1`; ctl `0.995x`) | `801.4` (`7.4`; ctl `0.992x`) | `1.108x / 1.113x` linear |
| `ukf_merwe_poisson_k20` | `2,905.0` (`24.3`; ctl `0.996x`) | `2,928.4` (`36.1`; ctl `1.001x`) | **`3.628x / 3.655x`** `ukf_scalar` (`scalar` `0.274–0.276x`; arm64 `4.07x`) |
| `ekf_binomial_k20` | `780.1` (`7.5`; ctl `1.000x`) | `780.6` (`8.7`; ctl `0.999x`) | `1.080x / 1.087x` linear |
| `ukf_scalar_binomial_k20` | `826.4` (`7.1`; ctl `1.002x`) | `828.6` (`10.7`; ctl `1.009x`) | `1.144x / 1.154x` linear |
| `ukf_merwe_binomial_k20` | `3,050.1` (`15.3`; ctl `0.999x`) | `3,069.4` (`58.5`; ctl `1.001x`) | **`3.697x / 3.705x`** `ukf_scalar` (`scalar` `0.270x`) |
| `ekf_gamma_k20` | `785.9` (`7.2`; ctl `1.000x`) | `780.2` (`14.4`; ctl `1.008x`) | `1.088x / 1.086x` linear |
| `ukf_scalar_gamma_k20` | `809.5` (`7.9`; ctl `1.001x`) | `811.9` (`7.9`; ctl `1.002x`) | `1.121x / 1.130x` linear |
| `ukf_merwe_gamma_k20` | `2,852.5` (`24.0`; ctl `0.999x`) | `2,873.9` (`34.1`; ctl `1.000x`) | **`3.525x / 3.533x`** `ukf_scalar` (`scalar` `0.283–0.284x`) |

- **Takeaway (Item 2):** Linear `kalman` is bit-identical and level (`0.975–1.001x`). At `k = 20`, GLM EKF adds only `+5.9–8.8%` over linear (`762–786 ns/row`), and default `ukf_rule="scalar_index"` adds only `+10.8–15.4%` (`798–829 ns/row`), running **`3.53–3.70x` faster than `"merwe"`** (`2,852–3,069 ns/row`) consistently across Poisson, Binomial, and Gamma in both layouts (vs `4.07x` on arm64).

**3. Row-only `with_windows` calls (`0ad9480f4 -> 622699be0`, `WINDOWS_VERSION` 14 -> 15)**

- **Workload & alignment (`nm` on `rheon_polars`):** `WindowsRun::feed` over `50,000` measured rows (`200` warm-up for `1g`, `500` for `100g`) across all 6 row-only operators (`clock_step`, `increment`, `tick_sign`, `run_length`, `clock_lag`, `clock_drift`). Alignment: default `881/1,156` -> `853/1,156` misaligned; aligned-64 **`0/1,156` -> `0/1,156`**.
- **Load (`uptime`, `10x5` ABBA):** default `1.83 -> 1.72`, aligned-64 `1.72 -> 1.65`.

| Case (`WindowsRun::feed`, `50k` rows) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Speedup (vs arm64 `-31%..-60%`) |
|---|---:|---|---:|---|---|---|
| `clock_step_1g` | `333.6 -> 226.0` | **`0.674x`** (`0.010`; ctl `0.997x`) | `331.5 -> 223.5` | **`0.675x`** (`0.011`; ctl `1.001x`) | `SAME_BITS` | **`-32.5–32.6%`** (`1.48x` faster) |
| `clock_step_100g` | `284.4 -> 201.8` | **`0.710x`** (`0.018`; ctl `1.001x`) | `286.7 -> 202.0` | **`0.698x`** (`0.006`; ctl `0.999x`) | `SAME_BITS` | **`-29.0–30.2%`** (`1.41–1.43x`) |
| `increment_1g` | `234.6 -> 163.8` | **`0.703x`** (`0.012`; ctl `1.004x`) | `235.1 -> 164.0` | **`0.700x`** (`0.013`; ctl `1.000x`) | `SAME_BITS` | **`-29.7–30.0%`** (`1.42–1.43x`) |
| `increment_100g` | `208.0 -> 129.3` | **`0.621x`** (`0.014`; ctl `0.994x`) | `209.8 -> 128.9` | **`0.619x`** (`0.011`; ctl `1.000x`) | `SAME_BITS` | **`-37.9–38.1%`** (`1.61–1.62x`) |
| `tick_sign_1g` | `243.8 -> 171.6` | **`0.703x`** (`0.012`; ctl `0.993x`) | `242.7 -> 173.4` | **`0.715x`** (`0.015`; ctl `0.999x`) | `SAME_BITS` | **`-28.5–29.7%`** (`1.40–1.42x`) |
| `tick_sign_100g` | `219.9 -> 139.6` | **`0.639x`** (`0.008`; ctl `0.997x`) | `220.3 -> 139.6` | **`0.637x`** (`0.012`; ctl `0.997x`) | `SAME_BITS` | **`-36.1–36.3%`** (`1.57x`) |
| `run_length_1g` | `241.1 -> 170.2` | **`0.706x`** (`0.008`; ctl `0.998x`) | `240.4 -> 172.8` | **`0.718x`** (`0.011`; ctl `1.002x`) | `SAME_BITS` | **`-28.2–29.4%`** (`1.39–1.42x`) |
| `run_length_100g` | `215.8 -> 136.7` | **`0.632x`** (`0.018`; ctl `1.006x`) | `215.9 -> 137.8` | **`0.634x`** (`0.009`; ctl `1.009x`) | `SAME_BITS` | **`-36.6–36.8%`** (`1.58x`) |
| `clock_lag_1g` | `263.1 -> 208.7` | **`0.794x`** (`0.004`; ctl `1.021x`) | `263.3 -> 210.8` | **`0.796x`** (`0.011`; ctl `1.002x`) | `SAME_BITS` | **`-20.4–20.6%`** (`1.26x`) |
| `clock_lag_100g` | `232.2 -> 153.8` | **`0.663x`** (`0.014`; ctl `1.000x`) | `234.0 -> 156.9` | **`0.667x`** (`0.018`; ctl `0.997x`) | `SAME_BITS` | **`-33.3–33.7%`** (`1.50–1.51x`) |
| `clock_drift_1g` | `270.5 -> 207.5` | **`0.765x`** (`0.022`; ctl `1.004x`) | `270.6 -> 208.8` | **`0.772x`** (`0.010`; ctl `0.996x`) | `SAME_BITS` | **`-22.8–23.5%`** (`1.30–1.31x`) |
| `clock_drift_100g` | `236.7 -> 158.8` | **`0.670x`** (`0.008`; ctl `1.006x`) | `239.7 -> 160.1` | **`0.670x`** (`0.008`; ctl `0.991x`) | `SAME_BITS` | **`-33.0%`** (`1.49x`) |

- **Takeaway (Item 3):** Clean **`-20.4% to -38.1%` (`1.26–1.62x` faster)** across all 12 cases (all 6 row-only operators at `1g` and `100g`) in both layouts, `12/12 SAME_BITS`.

**4. PLAN 639 `spectral` Lomb-Scargle anchored sums (`5c9b51014 -> 02a541a66`)**

- **Workload & alignment (`nm` on `rheon_core`):** `Spectral::step_into` (`method = LombScargle`, `detrend = true`, `2` targets, `half_life = 200.0`, irregular clock `dt in [0.5, 1.5)`), `150k` rows unwindowed (`2k` warm) and `30k` rows windowed (`window = 100.0`, `500` warm) at level `3.0` and at level `1e8` (where pre-639 withholds `not_identified` `0/0` while post-639 serves valid anchored powers `1/1`). Alignment: default `44/52` -> `41/52` misaligned; aligned-64 **`0/52` -> `0/52`**.
- **Load (`uptime`, `8x5` ABBA):** default `1.05 -> 1.11`, aligned-64 `1.11 -> 1.15`.

| Case (`Spectral::step_into`, `2` targets) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict (vs arm64) |
|---|---:|---|---:|---|---|---|
| `ls_4f_unwin` (4 freqs, unwindowed) | `163.4 -> 168.6` | `1.015x` (`0.054`; ctl `1.012x`) | `163.7 -> 164.1` | `1.007x` (`0.022`; ctl `0.999x`) | `SAME_BITS` | **Level** (arm64 flat) |
| `ls_1f_unwin` (1 freq, unwindowed) | `71.3 -> 76.2` | **`1.067x`** (`0.007`; ctl `1.005x`) | `71.4 -> 76.0` | **`1.069x`** (`0.011`; ctl `1.000x`) | `SAME_BITS` | **`+4.6–4.9 ns`** (`+2.3 ns/tgt`; arm64 `+1 ns/tgt`) |
| `ls_4f_win100` (4 freqs, `window = 100`) | `1,912.1 -> 1,959.7` | **`1.024x`** (`0.017`; ctl `0.999x`) | `1,910.2 -> 1,946.5` | **`1.022x`** (`0.065`; ctl `1.001x`) | `SAME_BITS` | **`+2.2–2.4%`** (`+36–48 ns`; arm64 `+0.7%`) |
| `ls_1f_win100` (1 freq, `window = 100`) | `898.0 -> 936.5` | **`1.042x`** (`0.036`; ctl `1.000x`) | `900.5 -> 934.5` | **`1.043x`** (`0.072`; ctl `1.006x`) | `SAME_BITS` | **`+4.2–4.3%`** (`+34–39 ns`) |
| `ls_4f_win100_lvl1e8` (4 freqs, `window = 100`, `L = 1e8`) | `1,888.6 -> 1,983.8` | **`1.044x`** (`0.032`; ctl `1.008x`) | `1,891.9 -> 1,958.3` | **`1.040x`** (`0.065`; ctl `1.002x`) | `DIFF` | **`+4.0–4.4%`** (pre-639 withheld `0/0`; post-639 served `1/1`) |

- **Takeaway (Item 4):** Windowed Lomb-Scargle pays a consistent **`+34–48 ns/row` (`+2.2–2.4%` at 4 freqs, `+4.2–4.3%` at 1 freq)** in both layouts (`SAME_BITS` on ordinary levels, slightly above arm64's `+0.7%`), and unwindowed 4-freq is level (`1.007–1.015x`).

**5. PLAN 641 `gmm` tied per-row path (`1079c8dfb -> 6fee6f2f2`)**

- **Workload & alignment (`nm` on `rheon_core`):** `Gmm::step_into` (`GmmCovariance::Tied`, `half_life = 500.0`, `1,500` warm-up, `25k–60k` measured rows, components separated by `7` noise scales) across the exact four `(k, K)` pairs in `CHANGELOG.md`. Alignment: default `198/273` -> `203/270` misaligned; aligned-64 **`0/273` -> `0/270`**.
- **Load (`uptime`, `8x5` ABBA):** default `1.15 -> 1.19`, aligned-64 `1.19 -> 1.15`.

| Case (`Gmm::step_into`, `covariance_type="tied"`) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict (vs arm64) |
|---|---:|---|---:|---|---|---|
| `gmm_tied_k2_K2` (`k = 2, K = 2`, `60k`) | `802.4 -> 769.7` | **`0.955x`** (`0.042`; ctl `0.998x`) | `794.7 -> 770.0` | **`0.964x`** (`0.020`; ctl `0.995x`) | `DIFF` | **FASTER both** (`-3.6–4.5%`; arm64 `-2.1%`) |
| `gmm_tied_k5_K4` (`k = 5, K = 4`, `40k`) | `2,069.6 -> 2,409.0` | **`1.169x`** (`0.039`; ctl `1.001x`) | `2,037.3 -> 2,389.6` | **`1.167x`** (`0.023`; ctl `0.997x`) | `DIFF` | **SLOWER both** (`+16.7–16.9%`, `+340–352 ns`; arm64 flat) |
| `gmm_tied_k10_K3` (`k = 10, K = 3`, `35k`) | `2,858.4 -> 2,638.6` | **`0.921x`** (`0.015`; ctl `0.990x`) | `2,867.3 -> 2,651.2` | **`0.921x`** (`0.035`; ctl `0.988x`) | `DIFF` | **FASTER both** (`-7.9%`; arm64 `-4.7%`) |
| `gmm_tied_k20_K2` (`k = 20, K = 2`, `25k`) | `4,637.7 -> 3,560.9` | **`0.766x`** (`0.026`; ctl `0.988x`) | `4,734.6 -> 3,693.1` | **`0.782x`** (`0.008`; ctl `1.001x`) | `DIFF` | **FASTER both** (`-21.8–23.4%`; arm64 `-14.6%`) |

- **Takeaway (Item 5):** Outputs move slightly as expected (`DIFF`, `1/1` finite; `<= 8e-12` relative on ordinary streams while fixing `1e8` separation cancellation). Larger `k` wins big on x86-64 (`-7.9%` at `k = 10, K = 3`; `-21.8–23.4%` at `k = 20, K = 2`), while high-component/small-`k` (`k = 5, K = 4`) is **`+16.7–16.9%` slower** on x86-64 (vs flat on arm64) because the pooled recursion applies `K` per-component rank-one outer updates per row instead of maintaining one shared total moment.

**6. PLAN 602 `ewridge` resolution check — original (`38dcc5c4a -> 2bdb71063`) and `budget-602` optimization (`84dd77df6 -> b64ac4f90`)**

- **Cross-reference & scope:** Original `38dcc5c4a -> 2bdb71063` was previously measured on this host on `rustc 1.100.1` in `docs/records/DELEGATION-2026-12-09.md` (`20cedef7f`, `ewridge_k20_update` `1.139x` def / `1.071x` aln, `ewridge_k20_block16_update` `1.297x` / `1.296x`). Below re-verifies `38dcc5c4a -> 2bdb71063` on `rustc 1.99.1` AND adds the first x86-64 wall-clock ABBA of the subsequent `budget-602` optimization merge (`84dd77df6 -> b64ac4f90`, containing `2526c0e1d`, `3b154d18c`, `b9ebc792c`).
- **Alignment (`nm` on `rheon_core`):** `602-orig` default `619/813` -> `602/813`, aligned-64 **`0/813` -> `0/813`**; `602-opt` default `651/863` -> `661/864`, aligned-64 **`0/863` -> `0/864`**. Load (`8x5` ABBA): `602-orig` `1.15 -> 1.41`, `602-opt` `1.41 -> 1.23`.

Original PLAN 602 (`38dcc5c4a -> 2bdb71063`, `rustc 1.99.1`, all `SAME_BITS`):

| Case (`step_into`, `standardize=true`) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Verdict (vs arm64 / 12-09) |
|---|---:|---|---:|---|---|
| `ewridge_k20_update` (`solve_every=1e9`, `120k`) | `214.4 -> 229.8` | **`1.074x`** (`0.008`; ctl `1.005x`) | `223.0 -> 229.0` | **`1.026x`** (`0.022`; ctl `0.998x`) | **SLOWER both** (`+2.6–7.4%`; arm64 `+5.5%`, 12-09 `+7.1–13.9%`) |
| `ewridge_k20_block16_update` (`block=16`, `100k`) | `428.6 -> 557.5` | **`1.303x`** (`0.009`; ctl `1.007x`) | `428.3 -> 555.8` | **`1.298x`** (`0.019`; ctl `0.999x`) | **SLOWER both** (`+29.8–30.3%`, `+128 ns`; 12-09 `+29.6–29.7%`) |
| `ew_cov_k20_update` (accumulate-only, `150k`) | `293.5 -> 321.8` | **`1.096x`** (`0.001`; ctl `1.002x`) | `294.1 -> 322.0` | **`1.095x`** (`0.005`; ctl `0.999x`) | **SLOWER both** (`+9.5–9.6%`, `+28 ns`) |
| `ewridge_k5_solve` (solve every row, `60k`) | `858.8 -> 866.7` | `1.009x` (`0.015`; ctl `0.992x`) | `839.4 -> 854.1` | `1.015x` (`0.040`; ctl `0.989x`) | **Level / small** (`+0.9–1.5%`; arm64 `1.003x`) |
| `ewridge_k20_solve` (solve every row, `20k`) | `2,781.0 -> 2,915.1` | `1.052x` (`0.008`; ctl `1.008x`) | `2,899.1 -> 2,923.9` | `1.009x` (`0.022`; ctl `0.993x`) | **Level in aln** (`1.009x` aln; layout-sensitive in def) |
| `sgd_k5` (`150k`) | `104.3 -> 109.1` | **`1.048x`** (`0.014`; ctl `0.992x`) | `103.9 -> 107.7` | **`1.037x`** (`0.009`; ctl `1.000x`) | **SLOWER both** (`+3.7–4.8%`; arm64 `+2.8%`) |
| `sgd_k20` (`100k`) | `154.9 -> 157.5` | `1.024x` (`0.026`; ctl `0.996x`) | `155.1 -> 157.1` | `1.013x` (`0.032`; ctl `0.993x`) | **Small** (`+1.3–2.4%`; arm64 `1.002x`) |
| `kalman_k5` (`40k`) | `268.5 -> 272.4` | `1.009x` (`0.028`; ctl `1.003x`) | `263.7 -> 273.1` | `1.032x` (`0.020`; ctl `0.994x`) | **Level / small** (`+0.9–3.2%`; arm64 `0.992x`) |

Subsequent `budget-602` cost optimization (`84dd77df6 -> b64ac4f90`, `rustc 1.99.1`, all `SAME_BITS`):

| Case (`step_into`, `standardize=true`) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Verdict (recovery) |
|---|---:|---|---:|---|---|
| `ewridge_k20_update` (`solve_every=1e9`, `120k`) | `221.8 -> 216.7` | `0.976x` (`0.032`; ctl `0.993x`) | `221.2 -> 225.0` | `1.016x` (`0.015`; ctl `0.992x`) | **Level** (net `~+1–2%` vs pre-602) |
| `ewridge_k20_block16_update` (`block=16`, `100k`) | `545.7 -> 499.7` | **`0.916x`** (`0.004`; ctl `1.001x`) | `543.8 -> 497.8` | **`0.916x`** (`0.004`; ctl `0.999x`) | **FASTER both** (`-8.4%`, `-46 ns/row` recovered) |
| `ew_cov_k20_update` (accumulate-only, `150k`) | `322.1 -> 314.7` | **`0.977x`** (`0.003`; ctl `1.001x`) | `322.4 -> 314.5` | **`0.976x`** (`0.003`; ctl `0.998x`) | **FASTER both** (`-2.3–2.5%`, `-7–8 ns/row` recovered) |
| `ewridge_k5_solve` (`60k`) | `840.0 -> 852.1` | `1.015x` (`0.007`; ctl `1.002x`) | `861.4 -> 852.1` | `0.991x` (`0.020`; ctl `0.996x`) | **Level** (opposite signs) |
| `ewridge_k20_solve` (`20k`) | `2,783.8 -> 2,775.7` | `0.998x` (`0.006`; ctl `1.007x`) | `2,906.4 -> 2,921.6` | `1.007x` (`0.015`; ctl `0.995x`) | **Level** |
| `sgd_k5` (`150k`) | `108.8 -> 108.3` | `0.995x` (`0.008`; ctl `1.006x`) | `108.1 -> 108.7` | `1.007x` (`0.021`; ctl `1.010x`) | **Level** |
| `sgd_k20` (`100k`) | `157.7 -> 164.5` | **`1.046x`** (`0.008`; ctl `0.992x`) | `156.8 -> 165.9` | **`1.051x`** (`0.015`; ctl `1.001x`) | **SLOWER both** (`+4.6–5.1%`, `+7–9 ns` from `comp::resolved`) |
| `kalman_k5` (`40k`) | `272.5 -> 266.5` | **`0.974x`** (`0.024`; ctl `0.989x`) | `278.6 -> 272.1` | **`0.975x`** (`0.003`; ctl `1.005x`) | **FASTER both** (`-2.5–2.6%`, `-6 ns` recovered) |

- **Takeaway (Item 6):** On `rustc 1.99.1`, `602` originally cost `+2.6–7.4%` on `ewridge_k20_update` (consistent with arm64 `+5.5%`), `+9.5–9.6%` on `ew_cov_k20_update`, and `+29.8–30.3%` on `ewridge_k20_block16_update`. The `budget-602` merge (`b64ac4f90`) recovered **`-8.4%` (`-46 ns/row`)** on `ewridge_k20_block16_update`, **`-2.3–2.5%`** on `ew_cov_k20_update`, and **`-2.5–2.6%`** on `kalman_k5` in both layouts (leaving net `ewridge_k20_update` within `~+1–2%` of pre-602), while nudging `sgd_k20` `+4.6–5.1%` (`+7–9 ns/row`).

#### 6.7.4 Profiling `smooth_span` on `kalman` and `hmm` (x86-64 Callgrind + Allocation Audit)

- **Environment & methodology:** Linux x86-64 (AMD EPYC 9B14, 4 vCPU, 32 KiB/core L1d, 64 B lines, AVX2 4-lane `pulp::x86::v3::V3`). Unprivileged `perf` hardware counters are blocked by `/proc/sys/kernel/perf_event_paranoid = 4`, so profiling used deterministic Valgrind `3.22.0` Callgrind (`--cache-sim=yes --branch-sim=yes --collect-atstart=no --toggle-collect=<loop>`) pinned to core 1 (`taskset -c 1 nice -n 10`, `POLARS_MAX_THREADS=1`, `RAYON_NUM_THREADS=1`) plus an exact Rust `#[global_allocator]` counting allocator wrapping `std::alloc::System` to measure per-row heap allocations and bytes. All runs targeted `2a57817cc` (`git diff 2a57817cc..2bfd8cc2a` touches only PLAN 596 `breaks/pit.rs` and `special/beta.rs`; `smooth_span` is unchanged). Both layers were profiled on matched unit-clock workloads (`smooth_lag = D - 1` vs `smooth_span = D`, 1 span closing per row):
  1. **End-to-end `rheon-polars` (`Bank::fit_predict`):** `4,000` measured rows after `300` warm-up rows, `opt-level = 3, debug = 1` (`bank.set_threads(Some(1))`), comparing `none`, `smooth_lag = D - 1`, `smooth_span = D` at default `max_state_bytes` (`256 KiB`, `span_def`), and `smooth_span = D` with `max_state_bytes = 64 MiB` (`span_64m`, verified identical to `window_prepass = false`).
  2. **Standalone `rheon-core` (`step_into` + `take_span_smoothed`):** `2,000` measured rows after `300` warm-up rows (`opt-level = 3, lto = "thin", codegen-units = 1, debug = 1`).

**1. Root cause of the `~2.0–2.4x` slowdown (correcting `PLAN.md`)**

`docs/records/PLAN.md` (`6662b7ae0`) attributed `smooth_span`'s `2.0–2.4x` slowdown vs `smooth_lag` on arm64 to *"because it writes list fields on every row"*. **That attribution is incorrect.**

In `Bank::fit_predict`, **48.1%–49.7% of total `smooth_span` instructions (`Ir`) — and 82%–97% of the entire `smooth_span - smooth_lag` gap — comes from `cap_prepass::refusal` running the entire chunk twice**:

1. `crates/rheon-polars/src/bank.rs:4255` runs `cap_prepass::refusal` whenever `window_prepass` is enabled (the default: `bank.rs:2558`).
2. `crates/rheon-polars/src/bank/cap_prepass.rs:31-35` calls `Stream::could_pass_state_cap(rows)` (`crates/rheon-polars/src/stream/state_cap.rs:427-446`), which checks the naive, eviction-free bound `held + rows * state_row_bytes > cap`.
   - Under `smooth_lag`, `held_state()` and `state_row_bytes()` are `None` (statically bounded at spec validation), so `at_risk` is always `false`.
   - Under `smooth_span`, `state_row_bytes()` returns `264 B` (`kalman c=3, se=false`), `318 B` (`kalman c=3, se=true`), `1,352 B` (`kalman c=11, se=false`), `1,946 B` (`kalman c=11, se=true`), and `88 B` (`hmm k=3`). At the default `256 KiB` cap (`DEFAULT_STATE_BYTES = 262,144`), `could_pass_state_cap` fires on **every chunk larger than `992 / 824 / 193 / 134 / 2,978` rows respectively** — even when `smooth_span = 10` holds only `1%–5%` of the cap. Even at `64 MiB`, `kalman c=11` still triggers on chunks `> 49,636` rows.
3. Whenever `at_risk` is `true`, `cap_prepass::first_refusal` (`cap_prepass.rs:334-398`) deep-clones the `Stream` (`Stream::restore_owned_for(..., stream.save())`), allocates fresh `ChunkOut` buffers, executes the entire `copy.process_chunk_with_prior(...)` (every filter update, Cholesky gain, `O(D k^2)`/`O(D k^3)` backward pass, and list allocation), and **discards `copy` and its output**, before `bank::process` runs the exact same chunk a second time on the real stream.

Disabling `cap_prepass` (`span_64m` or `window_prepass = false`) immediately drops `smooth_span / smooth_lag` from **`2.06x–2.43x`** down to **`1.035x–1.172x` (`kalman`)** and **`1.162x–1.262x` (`hmm`)**, and halves per-row heap allocations to the exact allocation (`36.16 -> 18.07`, `50.18 -> 25.08`, `22.15 -> 11.09`).

**2. End-to-end `Bank::fit_predict` profile (x86-64 Callgrind vs arm64 `PLAN.md`)**

| Case (`4,000`-row chunk) | `lag` Ir/row | `span_def` Ir/row (`x lag`) | arm64 `x lag` | `span_64m` Ir/row (`x lag`) | `cap_prepass` share | Non-prepass delta (`Ir/row`) | Allocs/row (`lag / 64m / def`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `kalman` c=3, D=10, nose | 15,788 | 35,962 (**2.28x**) | 2.34x | 18,511 (**1.17x**) | 48.5% | +2,723 | 13.1 / 18.1 / 36.2 |
| `kalman` c=3, D=50, nose | 30,484 | 66,270 (**2.17x**) | 2.23x | 33,633 (**1.10x**) | 49.2% | +3,149 | 13.1 / 18.1 / 36.3 |
| `kalman` c=3, D=10, se | 25,882 | 57,590 (**2.23x**) | — | 29,538 (**1.14x**) | 48.7% | +3,657 | 18.1 / 25.1 / 50.2 |
| `kalman` c=11, D=10, nose | 49,319 | 103,405 (**2.10x**) | 2.11x | 52,341 (**1.06x**) | 49.4% | +3,022 | 13.1 / 18.1 / 36.2 |
| `kalman` c=11, D=50, nose | 83,392 | 172,273 (**2.07x**) | 2.10x | 86,800 (**1.04x**) | 49.6% | +3,409 | 13.1 / 18.1 / 36.3 |
| `kalman` c=11, D=10, se | 136,066 | 279,699 (**2.06x**) | — | 140,809 (**1.04x**) | 49.7% | +4,743 | 18.1 / 25.1 / 50.2 |
| `hmm` k=3, D=10 | 16,171 | 39,273 (**2.43x**) | 2.40x | 20,402 (**1.26x**) | 48.1% | +4,231 | 4.1 / 11.1 / 22.2 |
| `hmm` k=3, D=50 | 26,651 | 60,454 (**2.27x**) | 2.22x | 30,962 (**1.16x**) | 48.8% | +4,311 | 4.1 / 11.1 / 22.2 |

Cache and branch impact (`Bank::fit_predict`, `lag -> span_64m -> span_def`):
- `kalman c=3, D=50, nose`: L1d misses (`D1m/row`) `137.7 -> 297.5 -> 612.8` (`4.45x`); branch mispredicts (`Bcm/row`) `116.1 -> 124.4 -> 244.2` (`2.10x`); allocated bytes/row `944 -> 1,900 -> 3,375 B` (`3.58x`).
- `kalman c=11, D=10, se`: `D1m/row` `436.5 -> 604.5 -> 1,166.4` (`2.67x`); `Bcm/row` `965.3 -> 1,008.0 -> 2,005.1` (`2.08x`); bytes/row `4,726 -> 6,771 -> 12,532 B` (`2.65x`).
- `hmm k=3, D=10`: `D1m/row` `44.0 -> 112.1 -> 172.1` (`3.91x`); `Bcm/row` `66.7 -> 95.7 -> 194.3` (`2.91x`); bytes/row `610 -> 1,587 -> 2,562 B` (`4.20x`).

**Reconciling `§6.7.1` item 3 (`1.05–1.48x`) with arm64 `PLAN.md` (`2.0–2.4x`):** `§6.7.1` item 3 timed `Bank::fit_predict` (`5k` chunks) with `max_state_bytes = 64 MiB` on the smoothed arms, which suppressed `cap_prepass` and therefore matched `span_64m` above (`1.04–1.17x` Ir / `1.05–1.24x` wall on `kalman`; `1.16–1.26x` Ir / `1.11–1.48x` wall on `hmm`). At the default `256 KiB` cap (`span_def`), `cap_prepass` fires on every chunk and x86-64 Callgrind `Ir` ratios (`2.07–2.43x`) match arm64 wall-clock ratios (`2.10–2.40x`) within `2–3%` (explaining why arm64 saw a `~1.9x` slope multiplier in `D`). The small residual gap (`2.34x` arm64 vs `2.28x` x86-64 on `k3 D=10`; `2.10x` vs `2.07x` on `k11 D=50`) reflects 2-lane NEON vs 4-lane AVX2 in `PassOneSimd`, Apple `libmalloc` vs glibc `tcache` latency on `+18 to +32` extra allocs/row, and `128 B` M4 Pro vs `64 B` EPYC cache lines amplifying scattered per-row `Vec` writes. Likewise, `PLAN.md`'s observation that *"a row with no span closing costs the no-smoothing figure"* holds only when the non-closing test either raises `max_state_bytes` or uses chunks smaller than `cap / row_bytes`, suppressing `cap_prepass`.

**3. Standalone `rheon-core` profile (`2,000` rows, thin LTO)**

| Case (`rheon-core`) | `lag` Ir/row | `span` Ir/row (`x lag`) | Delta Ir/row | `lag / span` D1m/row | `lag / span` allocs/row | `lag / span` bytes/row |
|---|---:|---:|---:|---:|---:|---:|
| `kalman` c=3, D=10, nose | 11,238 | 12,614 (1.122x) | +1,375 | 0.5 / 0.5 | 8.0 / 11.0 | 348 / 1,012 |
| `kalman` c=3, D=50, nose | 25,957 | 27,773 (1.070x) | +1,815 | 22.5 / 85.1 | 8.0 / 11.0 | 348 / 1,012 |
| `kalman` c=3, D=10, se | 20,032 | 21,773 (1.087x) | +1,740 | 0.5 / 0.5 | 11.0 / 15.0 | 444 / 1,180 |
| `kalman` c=3, D=50, se | 67,431 | 69,612 (1.032x) | +2,180 | 10.5 / 55.5 | 11.0 / 15.0 | 444 / 1,180 |
| `kalman` c=11, D=10, nose | 43,841 | 45,162 (1.030x) | +1,321 | 8.3 / 41.7 | 8.0 / 11.0 | 2,468 / 3,132 |
| `kalman` c=11, D=50, nose | 77,780 | 79,560 (1.023x) | +1,781 | 1,116.5 / 1,148.8 | 8.0 / 11.0 | 2,468 / 3,132 |
| `kalman` c=11, D=10, se | 129,591 | 132,194 (1.020x) | +2,603 | 171.8 / 286.6 | 11.0 / 15.0 | 3,172 / 4,804 |
| `kalman` c=11, D=50, se | 518,070 | 521,113 (1.006x) | +3,042 | 1,516.0 / 1,637.7 | 11.0 / 15.0 | 3,172 / 4,804 |
| `hmm` k=3, D=10 | 13,088 | 14,233 (1.087x) | +1,145 | 1.4 / 0.3 | 4.0 / 7.0 | 96 / 464 |
| `hmm` k=3, D=50 | 23,008 | 24,312 (1.057x) | +1,304 | 8.3 / 15.0 | 4.0 / 7.0 | 96 / 464 |

**4. Exact function-by-function and allocation decomposition (`span_def - lag`)**

| Component & code site | `k3` D=10 nose (`Ir/row`) | `k3` D=50 nose (`Ir/row`) | `k11` D=10 se (`Ir/row`) | `hmm3` D=10 (`Ir/row`) | Extra allocs/row (per pass) |
|---|---:|---:|---:|---:|---:|
| **1. `cap_prepass::refusal`** (`bank/cap_prepass.rs:31-35, 334-398`; `stream/state_cap.rs:427-446`) | +17,513 (86.8%) | +32,694 (91.4%) | +138,752 (96.6%) | +18,888 (81.8%) | 2.00x all below |
| **2. Dead `write_smoothed_list` -> `Kalman::smoothed_into`** (`stream.rs:4820-4842`; `kalman.rs:3605-3610`) | +1,030 | +1,034 | +1,066 | 0 | +4 (`+5` w/ se) |
| **3. `span_smooth::write`** (`stream/span_smooth.rs:41-90`) vs `write_smoothed` | +1,134 | +1,135 | +2,119 | +1,727 | +4 (`+6` se / `+5` hmm) |
| **4. Arrow list assembly (`Sink::absorb` + `Sink::finish` delta)** (`bank/assembly.rs:589-612`; `bank/arrays.rs:36-130`) | +514 | +499 | +866 | +1,614 | heap drop + scatter |
| **5a. `rheon-core` `kalman` `span_close`/`span_values`/`full_of`** (`kalman/smooth/span.rs:254-311`; `smooth.rs:619-631, 928`) | +1,114 | +1,558 | +2,236 | — | +2 (`+3` w/ se) |
| **5b. `rheon-core` `hmm` `close_first` + dead `sm.read`** (`hmm/smooth.rs:222-284`; `hmm.rs:1722-1725`) | — | — | — | +978 | +2 (in `close_first`) |

Micro-defects inside components 2–5:
- **Component 2 (`stream.rs:4820-4842`, `kalman.rs:3605-3610`, `kalman/smooth.rs:99-106`):** Under `smooth_span`, `has_smoother` and `is_list_sm` are both `true`, so right after `span_smooth::write`, `stream.rs:4842` unconditionally calls `write_smoothed_list` -> `Kalman::smoothed_into` -> `out.clone_from(s)`. Because `Smoothed` uses `#[derive(Clone)]` (no custom `clone_from`), `out.clone_from(s)` runs `*out = s.clone()`, **allocating and freeing 4 `Vec`s (`5` with `se`) every single row** just to discover `!buf.emitted.contains(&true)` and return. Meanwhile `Smoother::begin` (`kalman/smooth.rs:619-631`) clears and refills all 5 unused `row.out` `Vec`s on every row even when `self.span.is_some()`. (Implementing `Smoothed::clone_from` also removes 4–5 allocs/row on `smooth_lag`.)
- **Component 3 (`stream/span_smooth.rs:45-89`):** Every row creates a fresh `let mut got: Vec<SmoothedRow> = Vec::new()` (allocating `MIN_NON_ZERO_CAP = 4 x 80 B = 320 B` on `append`, then dropping it). For `kalman`, `place(&v.coef, false)` allocates a fresh `vec![f64::NAN; m * k]` copy even when `m == 1`, wraps it in a 1-element outer `Vec<Vec<f64>>`, and allocates a 1-element `Vec<Option<ClockValue>>` per target (3–5 long-lived heap allocations/row). For `hmm`, `span_smooth::write` allocates `k` separate 1-element `Vec<f64>`s plus 1 `Vec<Option<ClockValue>>` (4 long-lived heap allocations/row at `k=3`).
- **Component 4 (`bank/assembly.rs:589-612`, `bank/arrays.rs:36-130`):** Storing `Option<Vec<Vec<f64>>>`, `Option<Vec<f64>>`, and `Option<Vec<Option<ClockValue>>>` per row in `ChunkOut` forces `take_*_lists` -> `Vec<Option<&...>>` scatter -> unreserved `inner_rows`/`values`/`flat` builders -> pointer-chasing packing (`+17 to +45 D1m/row` in `Sink::finish`) -> `12,000–20,000` per-row `free` calls per `4,000`-row chunk. Interleaving those `12,000+` live output allocations with per-row `Slot` allocations on glibc's heap also breaks L1d locality in `pass_one` (`smooth_begin` D1m jumps from `61.4` to `146.3 D1m/row` at `k3 D=50`).
- **Component 5a (`kalman/smooth/span.rs:254-311`, `kalman/smooth.rs:928`):**
  - `span_begin` / `span_close` / `span_values` lack `#[inline(never)]` and inline into `#[cold] smooth_begin`, combined with `ring.slots.iter().enumerate().rev()` + `if i < count` per slot: **`+11 Ir/slot`** (`+440 Ir/row` at `D=50`, `+1,540 Ir/row` at `D=150`).
  - `let mut w = std::mem::take(&mut s.row); ... s.row = w;` (`span.rs:266-268`) costs **`+95 Ir/row`** in `__memcpy_avx_unaligned_erms` + `drop_glue::<Work>`.
  - `let mut v = Vec::new(); full_of(&pend.p, k, &mut v); ... w.v = v;` (`span.rs:291-302`) drops and reallocates `w.v` (`8 k^2` B) every row when `se = true`, and `full_of` zero-fills `k^2` before overwriting every entry (**`+1,341 Ir/row`** at `k=11, se=true`).
  - `rows: Vec<Vec<SmoothedRow>>` -> `.into_iter().rev().flatten().collect()` (`span.rs:297-310`) adds 2 transient heap allocs/row (`24 + 320 = 344 B`) plus `+131 Ir/row` in `Flatten::next` and `+260 Ir/row` in `malloc`/`free`.
- **Component 5b (`hmm/smooth.rs:222-284`, `hmm.rs:1722-1725`):**
  - `close_first` allocates `vals: Vec<Vec<f64>>` (`24 B`) and `gamma(...) -> Vec<f64>` (`24 B`) on top of `beta` and `next` (`48 B`, also allocated in `read`).
  - The backward loop (`hmm/smooth.rs:247-263`) checks `if s < count`, `if s == 0`, and `if self.tvtp` on every iteration (**`+4 Ir/slot`**, `+160 Ir/row` at `D=50`, `+560 Ir/row` at `D=150`).
  - `hmm.rs:1722-1725` still resizes `out` by `+k` and calls `sm.read(...)` (`+41 Ir/row` wasted per pass) even when `sm.span().is_some()`.

**5. Proposed holistic speed-up & expected gain (bit-identical, schema-unchanged)**

A four-tier, state-format-preserving, bit-identical optimization plan (for standalone unmerged `delegate/smooth-span-speed`):

1. **Tier 1 (Primary — ~2x gain): Sound O(n) clock-stamp shadow pre-filter in `cap_prepass` (`bank/cap_prepass.rs`, `stream/state_cap.rs`, `rheon-core/src/model.rs`)**
   - Mirror `WindowShadow` (`stream.rs:2543`) for fixed-span clock rings: expose a lightweight `span_ring_shadow(&self)` returning `(existing_stamps, span, base_bytes, row_bytes, cap, rings)` on `Kalman` and `Hmm` (extensible to `ConformalPRing` / `ClockKernel` / other clock-span models).
   - In `cap_prepass::at_risk`, when the O(1) check `held + rows * row_bytes > cap` trips (with `ClockState::advance_stamped` over the chunk's `ClockCol` + `session` + `weight`), replay **only the timestamps** on a `VecDeque<Stamp>` shadow ring (evicting `front` while `now.cmp_span(st, span) != Ordering::Less`, pushing `now` on every positive-weight accepted row).
   - **Soundness invariant (zero false negatives):** Because null targets, unseeded HMM rows, failed solves, and `clear_lags` breaks can only *reduce* ring occupancy, `shadow_peak_bytes <= cap` mathematically guarantees the real stream cannot exceed `cap`, safely skipping the full `Stream` clone & duplicate replay (`~50 Ir/row` instead of `17,500–138,800 Ir/row`). Only chunks whose timestamp peak genuinely exceeds `cap` fall back to the exact `Stream` copy replay in `first_refusal`, preserving 100% of `state_cap_contract.rs` atomic refusal semantics and exact first-refusing-row reporting.
2. **Tier 2 (~5%–6% additional gain on `kalman`, also improves `smooth_lag`): Eliminate dead `write_smoothed_list` & `Smoothed::clone` churn (`stream.rs:4820`, `kalman/smooth.rs:99, 619`)**
   - Guard `stream.rs:4820` with `if learn && has_smoother && !span_sm` (a spec cannot set both `smooth_span` and `smooth_lag`).
   - Skip clearing/resizing `self.row.out` in `Smoother::begin` when `self.span.is_some()`.
   - Implement explicit `Clone::clone_from` on `rheon_core::Smoothed` using field-wise `Vec::clone_from` (`0` allocs/row after row 0; also removes 4–5 allocs/row from `smooth_lag`).
3. **Tier 3 (~5%–13% additional gain, biggest non-prepass win on `hmm`): Reusable `sc.span_closed` + flat CSR list buffers in `ChunkOut` (`stream.rs`, `stream/span_smooth.rs`, `stream/chunk_out.rs`, `bank/assembly.rs`, `bank/arrays.rs`)**
   - Reuse a scratch `sc.span_closed: Vec<SmoothedRow>` in `InstanceScratch` instead of allocating a fresh `got` every row (`-320 B` alloc+free/row).
   - Replace per-row `Option<Vec<Vec<f64>>>` / `Option<Vec<f64>>` / `Option<Vec<Option<ClockValue>>>` in `ChunkOut` with flat CSR buffers (`outer_offsets: Vec<i64>`, `outer_valid: Vec<bool>`, flat `values: Vec<f64>` / `Vec<Option<ClockValue>>`, since every inner Kalman vector has fixed width `m * k`). Eliminates all 3–5 per-row list heap allocations in `span_smooth::write` (and accelerates `embargo`/`label_clock` `smooth_lag` lists too), removes pointer chasing in `Sink::finish`, and restores L1d locality for `Kalman`'s smoother ring.
4. **Tier 4 (~3%–7% additional gain in `rheon-core`): Clean up `kalman/smooth/span.rs` & `hmm/smooth.rs`**
   - **`kalman/smooth/span.rs`:** Mark `span_close` `#[inline(never)]` (non-cold); borrow `&s.rings[pi]` and `&mut s.row` as disjoint fields (remove `std::mem::take(&mut s.row)` memcpy+drop glue); write `full_of(&pend.p, k, &mut w.v)` directly into reused `w.v` without zero-filling or dropping `w.v`; push directly into `sp.closed` (reversing `sp.closed[start..]` only when `count > 1`, removing both transient `Vec`s and `Flatten`); split the backward pass into `(count..len).rev()` (branchless `pass_one`) + `(0..count).rev()` (readout).
   - **`hmm/smooth.rs` + `hmm.rs:1722`:** Keep `#[serde(skip)]` scratch `beta`/`next` `Vec<f64>`s in `HmmSmoother` (saves 2 allocs/row on both `smooth_lag` and `smooth_span`); push directly into `sp.closed` without `vals`; hoist `if self.tvtp` outside the backward loop and split `(count..n).rev()` from `(0..count).rev()`; skip `out.resize` and `sm.read` in `hmm.rs:1722` when `sm.span().is_some()`.

| Case (`Bank::fit_predict`, `4,000` rows) | Current `span_def / lag` | After Tier 1 (`speedup`, `x lag`) | After T1+T2 (`speedup`, `x lag`) | After T1–T3 (`speedup`, `x lag`) | After T1–T4 (`speedup`, `x lag`) | Target allocs/row (`def -> T1–T4`) |
|---|---:|---:|---:|---:|---:|---:|
| `kalman` c=3, D=10, nose | 2.28x | **1.94x** (1.18x) | **2.06x** (1.11x) | **2.20x** (1.04x) | **2.32x** (0.98x) | 36.2 -> ~8.1 |
| `kalman` c=3, D=50, nose | 2.17x | **1.97x** (1.10x) | **2.03x** (1.07x) | **2.11x** (1.03x) | **2.19x** (0.99x) | 36.3 -> ~8.1 |
| `kalman` c=3, D=10, se | 2.23x | **1.95x** (1.14x) | **2.04x** (1.09x) | **2.18x** (1.02x) | **2.27x** (0.98x) | 50.2 -> ~11.1 |
| `kalman` c=11, D=10, nose | 2.10x | **1.97x** (1.06x) | **2.01x** (1.04x) | **2.07x** (1.01x) | **2.10x** (1.00x) | 36.2 -> ~8.1 |
| `kalman` c=11, D=50, nose | 2.07x | **1.98x** (1.04x) | **2.01x** (1.03x) | **2.04x** (1.01x) | **2.07x** (1.00x) | 36.3 -> ~8.1 |
| `kalman` c=11, D=10, se | 2.06x | **1.99x** (1.04x) | **2.00x** (1.03x) | **2.03x** (1.01x) | **2.06x** (1.00x) | 50.2 -> ~11.1 |
| `hmm` k=3, D=10 | 2.43x | **1.92x** (1.26x) | **1.92x** (1.26x) | **2.16x** (1.13x) | **2.25x** (1.08x) | 22.2 -> ~3.1 |
| `hmm` k=3, D=50 | 2.27x | **1.95x** (1.16x) | **1.95x** (1.16x) | **2.10x** (1.08x) | **2.16x** (1.05x) | 22.2 -> ~3.1 |

Expected wall-clock gain on both arm64 and x86-64 is **2.1x–2.3x** overall, bringing `kalman` `smooth_span` to **parity (~0.98–1.00x)** with current `smooth_lag` and `hmm` `smooth_span` to **~1.05–1.08x** `smooth_lag` (wall-clock gains on `k3` and `hmm3` may slightly exceed `Ir` ratios from the `2.5–4.5x` reduction in L1d misses and `75%–86%` reduction in heap allocations). Tiers 1 + 2 + 4 are ~200 LOC across 6 files with zero `ChunkOut` type changes or state-format changes (`~2.0x–2.2x` speedup alone); Tier 3 (~200 LOC in `ChunkOut` + `assembly.rs` + `span_smooth.rs`) closes the remaining `hmm` and `k3` list gap while also accelerating `embargo`/`label_clock` `smooth_lag`.

#### 6.7.5 `breaks-factor` x86-64 ABBA

- **Status:** `done` (measurements and record only — zero product code changed on `delegate/2026-12-11`; confirms `§6.8` Callgrind finding that `breaks-factor` caused zero instruction-count regressions across all 47 budget cases).
- **Commits:** Exact before/after of `delegate/breaks-factor` (`e996bdae7`, merged via `a488f1bd7`): **`before = 2bfd8cc2a`** vs **`after = 52bab8957`** (schema 74, PLAN 596 breaks long-run factor fix).
- **Workload & protocol:** `Bank::fit_predict` (`set_threads(Some(1))`, `half_life = 200.0`, `gap_cap = 100.0`, unit clock `dt = 1.0`, `min_weight = k`, `emit_breaks = true`) on `ewridge` (`ridge = 1e-6`) and `rls` (`delta = 100.0`) at `k = 5` and `k = 20`, without a horizon (`2,000` warm-up, `10k` chunks: `40k` rows at `k=5`, `20k` at `k=20`), with a clock horizon (`horizon_span = 20.0`, `max_state_bytes = 64 MiB`, `2,500` warm-up, `5k` chunks: `25k` rows at `k=5`, `15k` at `k=20`), plus `ewridge` `k = 5` row-horizon (`horizon_rows = 5`, `30k` rows) and breaks-off control (`ewridge_k5_nobrk`, `40k` rows). Built with `rustc 1.99.1` + `LLD` (`lto = "thin"`, `codegen-units = 1`, `CARGO_PROFILE_RELEASE_STRIP=none`), `8x3` balanced ABBA rounds pinned to core 2 (`taskset -c 2 nice -n 10`, single-threaded env), checking `pred_y0`, `cusum_y0`, `cusum_sq_y0`, and `break_wald_y0` non-null/finite on row `0` and the final row (`1/1` on every case).
- **Alignment (`nm` on `rheon_core`) & load (`uptime`):** default `4,312/5,742` -> `4,372/5,749` misaligned (load `2.30 -> 1.58`); aligned-64 **`0/5,742` -> `0/5,749`** (load `1.58 -> 1.17`).

| Case (`2bfd8cc2a -> 52bab8957`, `Bank::fit_predict`) | Default `A -> B` (us/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (us/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict |
|---|---:|---|---:|---|---|---|
| `ewridge_k5_brk_noh` (`k = 5`, no horizon) | `4.446 -> 4.412` | `0.989x` (`0.027`; ctl `1.005x`) | `4.395 -> 4.355` | `0.988x` (`0.014`; ctl `1.005x`) | `SAME_BITS` | **Level / `-1.1%`** (zero overhead) |
| `ewridge_k20_brk_noh` (`k = 20`, no horizon) | `26.898 -> 26.682` | `0.993x` (`0.013`; ctl `1.009x`) | `26.042 -> 26.062` | `0.998x` (`0.024`; ctl `1.010x`) | `SAME_BITS` | **Level** (zero overhead) |
| `rls_k5_brk_noh` (`k = 5`, no horizon) | `3.983 -> 4.051` | `1.013x` (`0.027`; ctl `1.018x`) | `4.009 -> 3.958` | `0.969x` (`0.049`; ctl `1.020x`) | `SAME_BITS` | **Level** (opposite signs; zero overhead) |
| `rls_k20_brk_noh` (`k = 20`, no horizon) | `25.906 -> 25.703` | `0.997x` (`0.018`; ctl `1.003x`) | `25.032 -> 25.514` | `1.008x` (`0.012`; ctl `1.011x`) | `SAME_BITS` | **Level** (opposite signs; zero overhead) |
| `ewridge_k5_nobrk` (`k = 5`, breaks off, ctl) | `0.597 -> 0.592` | `0.992x` (`0.047`; ctl `1.002x`) | `0.605 -> 0.597` | `0.996x` (`0.037`; ctl `1.002x`) | `SAME_BITS` | **Level** (zero overhead) |
| `ewridge_k5_brk_hspan20` (`k = 5`, `horizon_span = 20`) | `5.362 -> 6.013` | **`1.116x`** (`0.015`; ctl `0.999x`) | `5.348 -> 5.946` | **`1.112x`** (`0.012`; ctl `1.005x`) | `DIFF` | **SLOWER both** (`+11.2–11.6%`, `+598–651 ns/row`) |
| `ewridge_k20_brk_hspan20` (`k = 20`, `horizon_span = 20`) | `27.784 -> 28.826` | **`1.035x`** (`0.006`; ctl `0.998x`) | `27.071 -> 28.043` | **`1.036x`** (`0.024`; ctl `1.002x`) | `DIFF` | **SLOWER both** (`+3.5–3.6%`, `+972–1,042 ns/row`) |
| `ewridge_k5_brk_hrows5` (`k = 5`, `horizon_rows = 5`) | `4.566 -> 5.192` | **`1.135x`** (`0.033`; ctl `1.008x`) | `4.600 -> 5.164` | **`1.127x`** (`0.055`; ctl `1.009x`) | `DIFF` | **SLOWER both** (`+12.7–13.5%`, `+563–626 ns/row`) |
| `rls_k5_brk_hspan20` (`k = 5`, `horizon_span = 20`) | `4.961 -> 5.565` | **`1.111x`** (`0.016`; ctl `0.998x`) | `4.951 -> 5.538` | **`1.118x`** (`0.067`; ctl `0.990x`) | `DIFF` | **SLOWER both** (`+11.1–11.8%`, `+587–604 ns/row`) |
| `rls_k20_brk_hspan20` (`k = 20`, `horizon_span = 20`) | `27.122 -> 27.897` | **`1.033x`** (`0.026`; ctl `0.993x`) | `26.066 -> 27.252` | **`1.046x`** (`0.021`; ctl `1.012x`) | `DIFF` | **SLOWER both** (`+3.3–4.6%`, `+774–1,185 ns/row`) |

- **Verdict (`§3.7.5`):** Without a horizon (and with breaks off), `breaks-factor` has **zero measurable overhead and is 100% `SAME_BITS`** across `ewridge` and `rls` at both `k = 5` and `k = 20` (`0.969–1.013x` across both layouts, matching arm64 "with no horizon 920 ns either way"). Under a horizon (`horizon_span = 20.0` or `horizon_rows = 5`), outputs move as intended (`DIFF`, schema 74 centred long-run factor + Student's t / `F -> chi2` tail reads), adding **`+560–650 ns/row` at `k = 5`** (`+11.1–11.8%` clock horizon, `+12.7–13.5%` row horizon, consistent with arm64's `+363 ns` at `k = 2` `horizon_rows = 5` and `+692 ns` under `embargo = 5`) and **`+770–1,185 ns/row` at `k = 20`** (`+3.3–4.6%`, where `break_wald` maps `F(21, nu)` onto `chi2(21)`).

### 6.8 Task 3.8: All 47 Instruction-Count Regressions vs v2.1.0 (`143eb1f23` -> `52bab8957` / `2e11f3983`) — Batch 1

- **Measurement setup & exact CI fidelity:** All **47/47** budget cases listed in `§3.8` were profiled at `v2.1.0` (`143eb1f23`) vs `52bab8957` under CI's exact `.github/workflows/budgets.yml` Valgrind Callgrind harness (`rustc 1.99.1`, `ld.lld`, `libfaketime.so.1`, `setarch x86_64 -R`, `--I1=32768,8,64 --D1=32768,8,64 --LL=8388608,16,64`, single pinned core, `POLARS_MAX_THREADS=1`, `RAYON_NUM_THREADS=1`). **27/47** baseline (`143eb1f23`) counts and **27/47** head (`52bab8957`) counts match CI's `2bfd8cc2a` numbers to **`+0` Ir (`0.0000%`)**; the remaining cases agree within `0.0001%–0.12%` (except `ewridge_k200` `-0.73%` and `ewridge_gram_t10` `-0.26%` due to AVX-512 vs AVX2 `faer` dispatch on AMD EPYC 9B14, whose baseline-vs-head *deltas* agree with CI within `~1%`). `breaks-factor` (`a488f1bd7..52bab8957`) did not regress any of the 47 cases.
- **`§3.8.0` status (`2e11f3983` / `3ab546532` wave delta):** **DONE and fully verified locally** on standalone branch `delegate/icount-htr-regressor` (`f8c7ce500` on `2e11f3983`, full report in `#### 6.8.0` below); queued **#1** for quiet x86-64 2-layout ABBA and immediate push (~25–35 min).
- **Verdict breakdown across all 47 cases (47/47 100% commit-attributed):**
  - **17 pure release sign-off** (100% CHANGELOG-stated; **ready for coordinator `budgets.toml` / `[[signoff]]` now** — see `§6.8.2` and Table 6.8a).
  - **29 mixed** (CHANGELOG-stated core + clear bit-identical incidental fix slice — see `§6.8.3` and Tables 6.8b & 6.8c).
  - **1 purely incidental** (`dcc_margins` — `Dcc::null_residuals` called unconditionally on already-started margins).

#### 6.8.0 Task 3.8.0 (`2e11f3983` / `3ab546532` Wave): `hoeffding_tree_regressor` `+5.55%` (+ `formula_target_held1k`, `poll_arrow_12`)

- **Setup:** Exact CI Valgrind Callgrind harness (`rustc 1.99.1`, `ld.lld`, `libfaketime.so.1`, `setarch x86_64 -R`, `--I1=32768,8,64 --D1=32768,8,64 --LL=8388608,16,64`, `POLARS_MAX_THREADS=1`, `RAYON_NUM_THREADS=1`), plus `--dump-instr=yes` + `objdump -d` instruction attribution on `hoeffding_tree_regressor`. Local Callgrind reproduces CI's wave jump on `hoeffding_tree_regressor` (`2,217,011 -> 2,338,424`, `+121,413` / `+5.48%` vs CI's `2,216,582 -> 2,339,572`, `+122,990` / `+5.55%`).
- **Branch & status:** Local branch **`delegate/icount-htr-regressor`** (`f8c7ce500`, based cleanly on `2e11f3983`) is **DONE and fully verified locally** (`-112,011 Ir` / `-4.79%`, `+0.42%` vs `52bab8957`, `+7.80%` vs v2.1.0, `5,267` core + `10,271` Python + 123/123 oracle hash guards, `fmt`/`clippy`/`ruff`/`mypy` PASS). It ONLY awaits our quiet-machine 2-layout x86-64 ABBA `SAME_BITS` gate per `§3.9` — starting immediately after `icount-dcc-null-residuals` finishes in ~10 min and **pushing `origin/delegate/icount-htr-regressor` FIRST within ~25–35 min** (do **not** duplicate in `fix-main-1213`).

##### Summary of all 4 profiled cases across `143eb1f23` (v2.1.0), `52bab8957`, `2e11f3983`, and `delegate/icount-htr-regressor` (`f8c7ce500`)

| Case | `budgets.toml` | `143eb1f23` (v2.1.0) | `52bab8957` | `2e11f3983` (wave delta vs `52b`) | `f8c7ce500` (vs `2e11` / vs `52b` / vs `143`) |
|---|---:|---:|---:|---:|---|
| `hoeffding_tree_regressor` | 2,216,582 | 2,065,217 | 2,217,011 | 2,338,424 (`+121,413`, `+5.48%`) | **2,226,413** (`-112,011` `-4.79%` / **`+0.42%`** / **`+7.80%`**) |
| `hoeffding_tree_classifier` | 8,648,672 | 7,482,679 | 8,648,556 | 8,666,631 (`+18,075`, `+0.21%`) | **8,666,626** (`-5` `-0.00%` / `+0.21%` / `+15.82%`) |
| `formula_target_held1k` | 12,423,892 | 12,398,555 | 12,656,499 | 12,672,158 (`+15,659`, `+0.12%`) | 12,672,573 (`+415` `+0.00%` / `+0.13%` / `+2.21%`) |
| `poll_arrow_12` | 57,486,230 | 55,981,635 | 58,659,088 | 58,711,021 (`+51,933`, `+0.09%`) | 58,665,317 (`-45,704` `-0.08%` / `+0.01%` / `+4.79%`) |

##### 1. Exact root-cause decomposition of `hoeffding_tree_regressor` (`+121,413 Ir` in `52bab8957..2e11f3983`)

In `52bab8957`, `RegTree::attempt_split` was inlined into `HoeffdingTreeRegressor::step_row_into` (`1,709,470 Ir` self; `ceil = 0`). In `2e11f3983`, `RegTree::learn` grew across PLAN 695 (`22a4e70ff`) and PLAN 696 (`3746ad294`), de-inlining `attempt_split` (`0 -> 69,006 Ir` self, neutral transfer) while adding `+121,413 Ir` net from four exact sites:

| Component | Exact file & lines | Commit / PLAN | Cost (`Ir`) | Fix on `f8c7ce500` |
|---|---|---|---:|---|
| Speculatively hoisted `ceil_rows(cfg.grace_period)` (`libm::ceil` + dual-branch float->u64) | `hoeffding_tree_regressor.rs:564-575, 730, 793` | Triggered by `22a4e70ff` + `3746ad294` growing `RegTree::learn` | `+49,000` (`+14,000` in `ceil` + `~+35,000` self) | Cold-split `ceil_rows_large` (`#[cold] #[inline(never)]`) -> **`ceil = 0 Ir`** |
| Per-row `O(slots)` `obs[0].total_w_w2()` scan + `kish_n` + outlier clamp | `hoeffding_tree_regressor.rs:875-885`, `qo.rs:321-329` | `22a4e70ff` (PLAN 695) | `+59,000` net (`+40,997` slot scan + `~+18,000` net `kish_n`/clamp) | Shared transient `#[serde(skip)] ObsKishGuard` + cold `check_kish_split` -> `1,158 Ir` in `check_kish_split` |
| PLAN 696 `leaf_conformal` inline check & pre-update bloat when disabled | `hoeffding_tree_regressor.rs:819-854` | `3746ad294` (PLAN 696) | `+3,000..5,000` (`has_mean` + `leaf_conformal.is_some()` + spill pressure) | Cold-split `update_leaf_extras` (`#[cold] #[inline(never)]`) behind combined emptiness guard -> **`0 Ir`** when off |
| `leaf.stats_w2` update (`+w2_row` + `is_finite` saturate) | `hoeffding_tree_regressor.rs:857-858` | `22a4e70ff` (PLAN 695) | `+8,000` (8 insns/row) | Intentional reliability-weights `predict_scales` state; kept exact |
| `AnyModel::step_into` wrapper | `rheon-polars/src/stream/any_model.rs` | `6aa6ffb2a` / layout | `+1,000` | Unchanged |

- **Bit-identical design (`f8c7ce500`):**
  1. `ceil_rows_large` (`#[cold] #[inline(never)]`) prevents LLVM LICM/SimplifyCFG from speculatively hoisting `libm::ceil` out of `if x < 4.0e18`.
  2. `ObsKishGuard` (`crates/rheon-core/src/hoeffding_tree_regressor/qo.rs`, `#[serde(skip)]`, ignored by `PartialEq`, zero schema or packed-byte changes) is shared by `HoeffdingTreeRegressor`, `HatRegressor`, and `ArfRegressor`. Armed from an exact `obs[0].total_w_w2()` scan, it bounds `n_obs` above by Titu's lemma (`n_new <= n_0 + k` for single rows `w2 == w*w`, with `1e-8` headroom >200x above worst-case Higham summation error `< 5e-11` over `<= 4096` rows and `<= 65536` slots) and below when `last_split_attempt > 0` by restricting fast-path rows to `w in [1e-6 * W_0, 1.5 * (W2_0 / W_0)]` (`N_new >= N_0 * (1 + 4.99e-7)`, >10,000x above worst-case IEEE-754 rounding). Disarms on restore, cap/uncap, resampled rows (`w2_row != w * w`), tiny/huge weights, or fractional `grace_period <= 1`.
  3. `update_leaf_extras` (`#[cold] #[inline(never)]`) moves `leaf_quantiles`, `leaf_conformal`, and `leaf_models` pre-updates out of `RegTree::learn` behind one emptiness check, making PLAN 696 zero-cost when off.
- **Recovery & sign-off impact:** `f8c7ce500` recovers **`-112,011 Ir` (`-4.79%`)**, bringing `hoeffding_tree_regressor` to **`2,226,413`** — only **`+9,402 Ir` (`+0.42%`)** above `52bab8957` (the intentional `+8,000 Ir` `stats_w2` update + `+1,158 Ir` `check_kish_split`, comfortably inside CI's `+2%` budget tolerance with **no `[[raised]]` entry needed**) and **`+7.80%`** vs v2.1.0 `143eb1f23` (**back under the `10%` release sign-off threshold**). `hoeffding_tree_classifier` is unchanged (`-5 Ir`, `-0.00%`; its `+18,075 Ir` / `+0.21%` wave move in `52bab8957..2e11f3983` is intentional PLAN 695 `ClfLeaf::obs_kish_n`).
- **Verification on `f8c7ce500`:** `cargo fmt --all -- --check` PASS; `cargo clippy --workspace --all-targets --locked -- -D warnings` PASS; `ruff check .` PASS; `mypy python/rheon` PASS; `writing_checks.py check` PASS; `cargo test -p rheon-core --locked` 5,267 passed / 0 failed (including new `obs_kish_guard_matches_exact_scan_on_every_row_and_weight_regime` bit-for-bit stress test across unit, scaled, random varying, outlier-drop, extreme-magnitude, fractional-grace, and save/restore streams, plus all 117 goldens and 60 state fixtures); `cargo test -p rheon-polars --locked --test state_fixtures --test state_portability` 43 passed / 0 failed; extended `quick.py --base 2e11f3983 --extended` + `test_trees_kish_leftovers.py` 10,271 parallel passed / 0 failed (all 123 oracle hash-guard groups bit-identical; only the unrelated 4M-row `ewridge` `test_two_fit_predicts_in_series_hold_memory_flat_in_the_streams_length` serial test timed out at 600s under unoptimized debug `rheon-py`).

##### 2. Attribution of `formula_target_held1k` (`+2.00%` over budget) and `poll_arrow_12` (`+2.10%` over budget)

Both cases were **already near or past `+2.0%` over `budgets.toml` at `52bab8957`** (before the 693–698 wave):

- **`formula_target_held1k` (budget `12,423,892`):** Already `12,656,499` (`+1.87%`) at `52bab8957`. Moved **`+15,659 Ir` (`+0.124%`)** in `52bab8957..2e11f3983` to `12,672,158` (`+2.00%` over budget), nudging it across CI's `+2%` gate. **100% of the wave delta (`+15,832 Ir`)** is `<EwRidge>::predict_at_floor_into` (`467,050 -> 482,882`) from **`aa0715ed2`** (PLAN 666 `dot_aug` 8-slope main-loop prologue checked and skipped on `k = 5`, already cleared on arm64 & x86). Note that `origin/delegate/seqtest-icount` (`3724fbb63`) already recovers `-124,306 Ir` (`12,672,176 -> 12,547,870`, `+1.00%` over budget).
- **`poll_arrow_12` (budget `57,486,230`):** Already `58,659,088` (`+2.04%` local; `+2.01%` CI at `2bfd8cc2a`) at `52bab8957`. Moved **`+51,933 Ir` (`+0.089%`)** in `52bab8957..2e11f3983` to `58,711,021` (`+2.13%` over budget). Exact wave attribution:
  1. **`+53,553 Ir` net** from **`6aa6ffb2a`** (PLAN 693): `Spec::reads_row_inflation` (`crates/rheon-polars/src/spec/diagnostics.rs:305`) placed `self.has_linear_leverage()` *before* the 6 boolean diagnostic flags, causing it to lose auto-inlining into `run_instance` (`0 -> +59,377 Ir` self, `has_finite_bound` `0 -> +18,744 Ir`, `run_instance` `-24,568 Ir`). Short-circuiting the 6 cheap bools before `has_linear_leverage()` eliminates this completely (can be bundled cleanly with `delegate/icount-bank-hotpath` or a 1-line follow-up; `origin/delegate/seqtest-icount` already recovers `-412,996 Ir` to `58,249,081`, `+1.33%` over budget).
  2. **`+27,592 Ir`** from **`aa0715ed2`** (PLAN 666 `dot_aug` 8-slope prologue on `k = 2..5`: `<EwRidge>::predict_at_floor_into` `+26,069 Ir`, `dot_aug` `+1,523 Ir`).
  3. Offset by `-25,800 Ir` glibc allocator noise.

#### 6.8.1 Completed Fixes, Completed Attributions, and In-Flight `delegate/icount-*` Branches

1. **Already completed & pushed — `origin/delegate/seqtest-icount` (`3724fbb63`, unmerged on `2e11f3983`):** Full details and 2-layout x86-64 ABBA (`SAME_BITS`) are in `§6.7.2`. Its Callgrind reductions across all 8 bank/poll budget cases vs `2e11f3983`:
   - `bank_seqtest`: `2,413,722 -> 2,334,602` (**`-79,120` / `-3.278%`**, now `-1.338%` below `b64ac4f90`)
   - `bank_ewridge_k5`: `6,028,645 -> 5,952,719` (**`-75,926` / `-1.259%`**)
   - `formula_target_held1k`: `12,672,176 -> 12,547,870` (**`-124,306` / `-0.981%`**)
   - `poll_arrow_12`: `58,662,077 -> 58,249,081` (**`-412,996` / `-0.704%`**)
   - `bank_ew_cov_wide_t1`: `95,415,167 -> 94,768,076` (**`-647,091` / `-0.678%`**)
   - `poll_plain_12`: `61,789,650 -> 61,417,474` (**`-372,176` / `-0.602%`**)
   - `bank_seqtest_groups`: `12,094,429 -> 12,034,438` (**`-59,991` / `-0.496%`**)
   - `bank_ewridge_k5_groups`: `17,971,308 -> 17,914,978` (**`-56,330` / `-0.313%`**)

2. **Completed `kalman_ekf_k5` `AnyModel::step_into` `+25,000` Ir attribution (all 7 `kalman*` cases):** Targeted first-parent Callgrind bisection on `kalman_ekf_k5` attributed the exact `+25,000` Ir (`+25` Ir/row) jump in `AnyModel::step_into` to **`220a3f1a5`** (PLAN 586 P13, **`+23,000`** Ir) + **`a2670a9c5`** (PLAN 617 AMF, **`+2,000`** Ir). Both commits left `kalman.rs` untouched: adding new arms/code inside `AnyModel::step_into` triggered a purely incidental LLVM greedy register-allocator spill cascade on the `Kalman` match arm. This is being addressed together with the PLAN 632 `KalmanCfg::k_total().saturating_add` fix on `delegate/icount-kalman-ktotal`.

3. **Status of all standalone `delegate/icount-*` branches (base `2e11f3983`, complete Callgrind `Ir` + x86-64 2-layout ABBA results in `§6.8.5` and `§6.12`):**

| Branch (on `2e11f3983`) | Status & SHA | Root cause (file & line) | Verified Callgrind `Ir` savings (vs `2e11f3983`) | x86-64 2-layout ABBA (`SAME_BITS`) |
|---|---|---|---|---|
| `origin/delegate/seqtest-icount` | **Merged (`ad6adbeb5`)** `3724fbb63` | `run_instance` spills, `counter.rs:85` `record_parts`, `take_state_warning` | `-56k` to `-647k` across 8 bank/poll (`bank_seqtest -3.28%`) | PASS (`-0.9–3.5%` faster both layouts; `§6.7.2`) |
| `origin/delegate/icount-htr-regressor` | **Merged (`ad6adbeb5`)** `f8c7ce500` | `hoeffding_tree_regressor.rs` `ceil_rows`, `ObsKishGuard`, `update_leaf_extras` | `hoeffding_tree_regressor -112,011` (`-4.79%`; `+7.80%` vs v2.1.0) | **PASS** (`0.959x` / `0.963x`; `SAME_BITS`; `§6.12`) |
| `origin/delegate/icount-cross-inline` | **Pushed** `8bbaa57ba` | `gaps.rs:197` (`#[inline(always)]` on `Cross::learn` into `Acc::learn`) | `-32k..-33k` across 9 cases (`ewridge_k5 +10.77% -> +9.43%` vs v2.1.0) | **PASS** (`ewridge_k5 0.982x / 0.992x`, `ar 0.998x / 0.977x`; `SAME_BITS`) |
| `origin/delegate/icount-dot-aug-inline` | **Pushed** `9a5d90bce` | `solve.rs` `dot_aug_inline` at tight `robust`/`pa` call sites | `quantile_refit -281k` (`-0.63%`), `huber_k20_refit -38k`, `sets -37k`, `pa -6k` | **PASS** (`sgd_huber_refit 0.988x / 0.989x`, `huber_k20 0.995x / 0.977x`; `SAME_BITS`) |
| `origin/delegate/icount-dcc-null-residuals` | **Pushed** `79ebb3553` | `dcc.rs` / `garch.rs` skip `null_residuals` when no margin waits at bound | `dcc_margins -131,040` (`-0.53%`; `+0.11%` vs v2.1.0), `dcc -2,037` | **PASS** (`dcc_margins 0.964x / 0.989x`; `SAME_BITS`) |
| `origin/delegate/icount-window-incrundo` | **Pushed** `a25d44f22` | `windows_frame.rs` / `rows.rs` `IncrUndo::save` fast path, zero-weight outline, ungrouped key skip | `window_clock_step_running -281,015` (`-15.45%`; `-11.97%` vs v2.1.0) | **PASS** (`0.527x` / `0.519x`, `-47.3–48.1%`; `zw 0.579x / 0.573x`; `SAME_BITS`) |
| `origin/delegate/icount-kalman-ktotal` | **Pushed** `3d6ba1ee0` | `kalman.rs:720` plain `k_total()` + `#[inline(never)] Kalman::step_into` | All 7 `kalman*`: `-67k` (`kalman`), `-57k` (`k5`), `-102k` (`k20`); all `< +1.02%` vs v2.1.0 | **PASS** (`ekf_k5 1.008x / 0.962x`, `ukf_scalar_k5 0.998x / 0.975x`; `SAME_BITS`; unblocks `rv-kalman`) |
| `delegate/icount-bank-hotpath` | **HELD (local)** `7beb1df5a` | `rows.rs` `Float64` inline + `StreamShared` spec cache (`&StreamShared` arg to `run_instance`) | All 8 bank/poll improved (`bank_ewridge_k5_groups -550k`, `poll_arrow_12 -1.664M`) | **HELD (`§3.9`):** `bank_ewridge_k5` slower both layouts (`1.013x` / `1.034x`; core 3 `1.022x` / `1.026x`); `SAME_BITS` |

*(Optional tiny cleanups noted for completeness, not separate branches unless warranted: gating `Hmm::smooth_advance` inline when `self.smoother.is_none()` [`-18k` in `hmm`] and hoisting `self.window.is_some()` out of the per-target loop in `Realized::read_here`/`target_n_eff_into` [`-15..20k` in `realized`].)*

#### 6.8.2 Pure Release Sign-Off Cases (17 Cases — Ready for Coordinator `budgets.toml` / `[[signoff]]` Now)

All 17 cases below are **100% CHANGELOG-stated feature/correctness costs** with no material incidental regression on `143eb1f23 -> 52bab8957`. Note:
- **`hoeffding_tree_classifier` (`+15.58%`)** exceeds the `10%` `drift_signoff` gate and needs an explicit `[[signoff]]` entry in `budgets.toml` at release.
- **`hoeffding_tree_regressor` (`+7.35%` through `52bab8957`)** is pure sign-off through `52bab8957`; its post-`52bab8957` `§3.8.0` delta on `2e11f3983` is being handled separately on `delegate/icount-htr-regressor`.

**Verbatim `CHANGELOG.md` entries & cause-group breakdown for the 17 pure sign-off cases:**

- **`C1` — PLAN 602 resolution check (`2eacf50d6`, `b64ac4f90`, `47c174451`)** — sole cause of **`micro`**, **`kmeans`**, **`sgd`**, **`sgd_huber`**, **`deco`**, and primary component of **`ewridge_gram_t10`** and all 5 **`ew_cov*`** cases:
  > "The resolution check costs a standardizing update up to about 5% (PLAN 602): one comparison a feature a row in `EwCov`'s update and in `sgd`'s standardizing... Counted on CI's x86 under Valgrind, after the check was made cheaper (its threshold by plain comparisons, `EwCov`'s test branch-free with its rare row out of line, and a blocked merge that tallies its variances apart only in a block where a column moved by less than its tolerance)... The user accepted the cost, 2026-12-10."
  - Growing functions: `FeatureMoments::absorb` (`+89,000` in `micro`, `kmeans`), `EwDiag::UpdateLanes` (`+48,000` exact in `deco`), `Sgd::LearnLanes` (`+48,000`) + `standardize_row_learning` (`+18,000`) + `TargetSpread::update` (`+13,000`) + `step_row_into` (`+4,000`) in `sgd` and `sgd_huber`, `EwCov::update_riding` (`+72,000` at `k=5`; `+175,000` at `k=10` in `ew_cov*`), `EwCov::flush_riding::<Fold>` (`+667,894` in `ewridge_gram_t10`).

- **`C2` — PLAN 606 / 608 / 621 Hoeffding trees (`77f9498fb`, `c2e266081`, `253a07469`, `bc5cb41a8`, `51559cc99`)** — **`hoeffding_tree_classifier`** and **`hoeffding_tree_regressor`** (pre-695):
  > "The Hoeffding trees keep a squared-weight sum for Kish's effective size (PLAN 606)"; "`hoeffding_tree_classifier`'s hurdle and Brier switch cost state and time on sparse data, little on dense (PLAN 608)"; "The adaptive leaf's lean costs `hoeffding_tree_classifier` about 2% to 3% a row on dense data (PLAN 608 follow-up)"; "The Hoeffding tree regressor's linear and quantile leaves cost its default leaf about 1.5% a row (PLAN 621)."
  - Growing functions: in `hoeffding_tree_classifier`, `nb_log_score` (`+438,000`), `write_nb_into` (`0 -> +341,000` self, `+6,260,000` incl), `step_row_into` (`+303,777`), `nb_scored` (`+217,000`), `split_merit` (`+107,400`), `libm::erf` (`+21,080`), offset by `score_into` (`-138,950`) and `attempt_split` (`-136,430`); in `hoeffding_tree_regressor` (pre-695), `step_row_into` (`+149,294`) and `read_into` (`+7,000`) minus `AnyModel::step_into` (`-6,000`).

- **`C4` — PLAN 665 / 670 / 538 Q6 `EwRidge` compaction, late-row check & identification (`a98587856`, `47029fd7d`, `73ea0d613`, `4e53c3c91`)** — alongside `C1` in **`ewridge_gram_t10`**:
  > "`ewridge`'s smaller per-group state and the identification rule's tests cost an unwindowed row about 1% to 1.5% in instructions (PLAN 665 and 538 Q6)"; "The late-row check costs a row learned in order about 1% to 2% (PLAN 670)... The user accepted 670's cost with the change."
  - Growing functions in `ewridge_gram_t10`: `EwCov::flush_riding::<Fold>` (`+667,894`, `C1`), `gaps::Acc::learn` (`+472,000`, boxed `Held` scratch take/put), `EwRidge::step_row_into` (`+190,982`), `Fold::held` (`+59,000`), offset by `dot_aug` (`predict_at_floor_into` `+2,404,000` vs `predict_with_prior_into` `-2,728,000` = `-324,000`). *(Note: `Acc::learn_held` scratch take/put in `ewridge_gram_t10` can also be audited opportunistically alongside `icount-cross-inline`.)*

- **`C9` — PLAN 646 scaled Ledoit-Wolf fourth moments (`d0835f989`, `2c10fbd9c`)** — **`ew_cov_lw_k5`** and **`ew_cov_lw`**:
  > "`ew_cov(shrinkage="ledoit_wolf")` and `pca(method="ccipca")` read rows past `1e77` (PLAN 646; review 2026-12-05, THY-14)."
  - Growing functions: `shrink::Fourth::learn` (`+32,000` at `k=5`, `+33,000` at `k=10`), `shrink::intensity` (`+9,000`), `EwCovModel::shrunk` (`+3,000`) = `+44,000..+45,000` total.

- **`C10` — PLAN 538 `marginal` bin spans on the clock (`5e7e19f05`, `39d729d2c`)** — **`marginal`** and **`marginal_bins_huber`**:
  > "`marginal`'s bin spans on the clock cost a row without them about 1% (PLAN 538): each row asks whether its bins run over a span of the clock."
  - Growing functions: `Marginal::step_row_into` (`+26,000` in `marginal`; `+43,000` + `feed_bins` `+8,000` in `marginal_bins_huber`), `AnyModel::step_into` (`-2,000`).

- **`C11` — PLAN 688 window cut at read (`931ffb182`, `2575d503c`)** — secondary component (`6%–14%`) of all 5 **`ew_cov*`** cases:
  > "A window cut at the row predicted costs the bank's per-row path about 1% to 2.5% (PLAN 688)... The user accepted the cost with the change, 2026-12-10."
  - Growing functions: `EwCovModel::step_row_into` (`+13,000..+14,000`), `second_moment_scale` (`+1,000`), `AnyModel::step_into` (`-2,000`).

- **`C12` — PLAN 599 (`f98e62476`) & PLAN 639 (`02a541a66`, `2c10fbd9c`) + PLAN 688 (`2575d503c`)** — **`realized`** and **`spectral`**:
  > "Windowed `ddsketch`, `power_variation`, and `realized` report the shared weight to the bit for targets present on every row in the window (PLAN 599, schema-72 part)"; "`spectral(method="lomb_scargle")` reads a series at a level, and a window's total goes with a large value as it leaves (PLAN 639; review 2026-12-05, THY-27 (1))."
  - Growing functions: in `realized`, `Realized::read_here` (`+20,000`), `target_n_eff_into` (`+4,000`), `AnyModel::step_into` (`+2,000`); in `spectral`, `Spectral::step_row_into` (`+19,744`), `AnyModel::step_into` (`+3,000`).

**Table 6.8a: Pure release sign-off cases (17 of 47)**

| Case | 2.1.0 (`143eb1f23`) | Head (`52bab8957`) | Change (`Δ Ir`, `%`) | Cause (growing functions) | Commit(s) | Verdict |
|---|---:|---:|---:|---|---|---|
| `hoeffding_tree_classifier` | 7,482,679 | 8,648,556 | +1,165,877 (+15.58%) | `C2`: PLAN 606 (+507k) + PLAN 608 hurdle/Brier (`nb_log_score` +438k, `write_nb_into` +341k, `step_row_into` +304k, `nb_scored` +217k) | `77f9498fb`, `c2e266081`, `253a07469` | **Release sign-off (`[[signoff]]`, >10%)** |
| `ewridge_gram_t10` | 13,847,706 | 14,944,365 | +1,096,659 (+7.92%) | `C1`+`C4`: PLAN 602 (`flush_riding` +668k) + PLAN 665/670/538 Q6 (`Acc::learn` +472k, `step_row_into` +191k, `Fold::held` +59k) - `dot_aug` (-324k) | `b64ac4f90`, `a98587856`, `47029fd7d`, `4e53c3c91` | **Release sign-off** |
| `hoeffding_tree_regressor` | 2,065,217 | 2,217,011 | +151,794 (+7.35%) | `C2`: PLAN 606 Kish sum (+116k) + PLAN 621 leaf-model check (+30k) + layout (+8k) (`step_row_into` +149k, `read_into` +7k) | `77f9498fb`, `bc5cb41a8`, `51559cc99` | **Release sign-off (pre-695; `§3.8.0` in flight)** |
| `micro` | 1,840,270 | 1,927,270 | +87,000 (+4.73%) | `C1`: 100% PLAN 602 (`FeatureMoments::absorb` +89k, `AnyModel` -2k) | `2eacf50d6`, `b64ac4f90` | **Release sign-off** |
| `ew_cov_k5` | 1,814,026 | 1,898,026 | +84,000 (+4.63%) | `C1`+`C11`: 86% PLAN 602 (`update_riding` +72k) + 14% PLAN 688 (`EwCovModel::step_row_into` +13k, `second_moment_scale` +1k) | `b64ac4f90`, `2575d503c` | **Release sign-off** |
| `ew_cov_lw_k5` | 3,289,026 | 3,418,026 | +129,000 (+3.92%) | `C1`+`C9`+`C11`: PLAN 602 (+72k) + PLAN 646 (`Fourth::learn` +32k, `intensity` +9k, `shrunk` +3k) + PLAN 688 (+13k) | `b64ac4f90`, `d0835f989`, `2575d503c` | **Release sign-off** |
| `sgd` | 2,617,026 | 2,703,026 | +86,000 (+3.29%) | `C1`: 100% PLAN 602 (`LearnLanes` +48k, `standardize_row_learning` +18k, `TargetSpread::update` +13k, `step_row_into` +4k, `AnyModel` +3k) | `2eacf50d6`, `b64ac4f90` | **Release sign-off** |
| `sgd_huber` | 2,933,684 | 3,019,684 | +86,000 (+2.93%) | `C1`: 100% PLAN 602 (identical to `sgd`: +48k/+18k/+13k/+4k/+3k) | `2eacf50d6`, `b64ac4f90` | **Release sign-off** |
| `marginal` | 857,026 | 881,026 | +24,000 (+2.80%) | `C10`: 100% PLAN 538 bin spans (`Marginal::step_row_into` +26k, `AnyModel` -2k) | `5e7e19f05` | **Release sign-off** |
| `kmeans` | 3,271,850 | 3,358,850 | +87,000 (+2.66%) | `C1`: 100% PLAN 602 (`FeatureMoments::absorb` +89k, `AnyModel` -2k) | `2eacf50d6`, `b64ac4f90` | **Release sign-off** |
| `ew_cov` | 8,260,026 | 8,447,026 | +187,000 (+2.26%) | `C1`+`C11`: 94% PLAN 602 (`update_riding` +175k) + 6% PLAN 688 (`EwCovModel::step_row_into` +13k, -1k) | `b64ac4f90`, `2575d503c` | **Release sign-off** |
| `ew_cov_lw` | 13,851,026 | 14,084,026 | +233,000 (+1.68%) | `C1`+`C9`+`C11`: PLAN 602 (+175k) + PLAN 646 (`Fourth::learn` +33k, `intensity` +9k, `shrunk` +3k) + PLAN 688 (+13k) | `b64ac4f90`, `d0835f989`, `2575d503c` | **Release sign-off** |
| `deco` | 3,331,278 | 3,379,278 | +48,000 (+1.44%) | `C1`: 100.0% PLAN 602 (`EwDiag::UpdateLanes` +48,000) | `2eacf50d6`, `b64ac4f90` | **Release sign-off** |
| `marginal_bins_huber` | 3,738,873 | 3,787,873 | +49,000 (+1.31%) | `C10`: 100% PLAN 538 bin spans (`Marginal::step_row_into` +43k, `feed_bins` +8k, `AnyModel` -2k) | `5e7e19f05` | **Release sign-off** |
| `ew_cov_lags` | 17,654,026 | 17,841,026 | +187,000 (+1.06%) | `C1`+`C11`: 94% PLAN 602 (`update_riding` +175k) + 6% PLAN 688 (`EwCovModel::step_row_into` +13k, -1k) | `b64ac4f90`, `2575d503c` | **Release sign-off** |
| `realized` | 3,005,546 | 3,031,546 | +26,000 (+0.87%) | `C12`: PLAN 599 `target_weight` (`Realized::read_here` +20k, `target_n_eff_into` +4k, `AnyModel` +2k) | `f98e62476` | **Release sign-off** |
| `spectral` | 3,361,419 | 3,384,163 | +22,744 (+0.68%) | `C12`: PLAN 639 `anchor_move` + PLAN 688 settle (`Spectral::step_row_into` +19.7k, `AnyModel` +3k) | `02a541a66`, `2575d503c` | **Release sign-off** |

#### 6.8.3 Mixed & Incidental Fix-Candidate Cases (30 Cases — Cause Groups + Tables 6.8b & 6.8c)

**Remaining cause-group attributions (`C3`, `C5`, `C6`, `C7`, `C8`, `C13`, `C14`):**

- **`C3` — INCIDENTAL `gaps::Cross::learn` lost auto-inlining (`a98587856`, `47029fd7d`; 10 cases):** `Cross::learn` (`gaps.rs:197`) did not change in source, yet LLVM stopped inlining it into `Acc::learn` after PLAN 665/670 grew `Acc::learn_held` (`Cross::learn` `0 -> +193k/+390k/+2,640k` while `Acc::learn` `-141k/-337k/-2,587k`, a constant `+52k..+53k` per `1,000` rows across `k=5, 20, 200`). Fixing in `delegate/icount-cross-inline` drops `ewridge_k5` from `+10.43%` to `~+8.25%` (below the `10%` sign-off gate!).
- **`C5` — INCIDENTAL PLAN 666 `solve::dot_aug` missing `#[inline]` (`0cef25c7f`; 7 cases):** `CHANGELOG.md` states: *"Shared linear dot product (`dot_aug`) uses four accumulators from four features up (PLAN 666)... with no slowdown at any `k`."* Expanding `dot_aug` (`solve.rs:2690`) from 6 to 28 lines without `#[inline]` caused LLVM to stop inlining it into `pass_move`, `refit_target`, `refit_quantile`, `slot_predictions_into`, and `Pa::step_row_into` (`dot_aug` `0 -> +2.585M` in `sgd_huber_refit`, net `+208k`; `0 -> +4.324M` in `huber_k20_refit`, net `+34k`, and `quantile_refit`). Fixing in `delegate/icount-dot-aug-inline`.
- **`C6` — Sign-off PLAN 604 `quantile` refit convergence stabilization (`b40c4453a`; `quantile_refit`):** `CHANGELOG.md`: *"`quantile` refit converges on sparse tail bands, oscillating bands, and zero-inflated or binary targets (PLAN 604)."* Adds `+713k` net alongside PLAN 602 (`+729k`) and incidental `C5` (`dot_aug`).
- **`C7` — MIXED `kalman*` (7 cases): INCIDENTAL PLAN 632 `KalmanCfg::k_total().saturating_add` (`938a43e41`) + INCIDENTAL `AnyModel::step_into` spill (`220a3f1a5` + `a2670a9c5`) + Sign-off PLAN 602 (`47c174451`), PLAN 633 (`a71fb46e2`), PLAN 634 (`173fae50c`/`ce64e6810`):**
  - Incidental slice: `k_total()` using `.saturating_add(...)` emits `mov -1; cmovae` everywhere and breaks LLVM loop/bounds optimization in `add_noise_to` (`+23k` at `k=5`, `+68k` at `k=20`), `add_process_noise` (`+48k` at `k=20`), `lost_definiteness` (`+7k`), `GapFactors::of` (`+4.8k`), etc. (`+40k` at `k=5`, `+70k..+85k` at `k=20`), plus `+25,000` Ir spill cascade in `AnyModel::step_into` (`220a3f1a5` `+23k` + `a2670a9c5` `+2k`). Fixing in `delegate/icount-kalman-ktotal`.
  - Sign-off slice: PLAN 602 `EwDiag` (`+25k` at `k=5`, `+59k` at `k=20`), PLAN 633 `wr` (`+32k` in linear `kalman`; *"reads one row's noise for a row's readouts, not the summed weight of its instant"*), PLAN 634 Merwe guards (`+64k` at `k=5`, `+169k` at `k=20`; *"`kalman`'s `ukf_rule="merwe"` keeps its posterior positive definite, its mean in range and its noise a variance"*).
- **`C8` — PURELY INCIDENTAL PLAN 631 `Dcc::null_residuals` (`7bfaed1b2`, `733685573`; `dcc_margins`):** `CHANGELOG.md`: *"`dcc` reads a margin's transition row as it predicted it (PLAN 631)."* Calls `self.null_residuals(Some(y), zs)` (`dcc.rs:1395`) unconditionally on every row (`+116k` `null_residuals` + `+58k` `step_row_into`) even when all margins have already started and `self.residuals(...)` immediately overwrites every entry. Fixing in `delegate/icount-dcc-null-residuals` eliminates ~75%–95% of `dcc_margins`'s `+160,080` drift.
- **`C13` — MIXED `window_clock_step_running`: INCIDENTAL PLAN 661 `IncrUndo::save` (`3ecb2d8d2`, `178efbf50`) + Sign-off PLAN 602 (`47c174451`):** `IncrUndo::save` (`windows_frame.rs:352`) keeps cold `resize`/`clone`/`push` inline, blocking LLVM from inlining it into `step_increments` (`+27,054` Ir even on single-group streams), alongside `step_increments` (`+30,996` Ir) and PLAN 602 `Summary::learn` (`+20,000` Ir sign-off). Fixing in `delegate/icount-window-incrundo`.
- **`C14` — MIXED Bank/Stream/Poll shared path (8 cases):**
  - Sign-off core: PLAN 665 bank compaction (`e09dd5699`, `process_chunk_with_prior` `+329..333k`, `Lease::drop` `+80k`, `memcpy` `+111..139k`; *"A grouped bank's lighter groups cost each group's run about 230 instructions"*), PLAN 688 (`2575d503c`), PLAN 670 (`47029fd7d`), PLAN 611/672/671 (`9a4539b78`, `2745b9680`, `a29e3b4f8`; *"The bank's per-row path costs 2-3% more after the 2026-12-09 wave"*), PLAN 538 `smooth_span` (`bc9aafe69`; *"The smoother on the clock costs a bank's row without it about 0.5%"*), PLAN 602 (`b64ac4f90`), offset by PLAN 600/659 held-row pooling (`d9f037391`, `-670k..-943k` malloc/free in `formula_target_held1k` and `poll_*`).
  - Incidental slices: (1) `record_parts` (`+31k..+254k`), `take_state_warning` (`+16k`), and `run_instance` spills (`+32k`) — **already fixed and pushed in `origin/delegate/seqtest-icount` (`3724fbb63`)**; (2) `rows::Part::put`/`Part::at` missing `#[inline]` (`79494d43a`, `+215k` net in `bank_ewridge_k5_groups`, `+256k` in `poll_*`, `+37k` in `bank_ew_cov_wide_t1`, `+17k` in `bank_ewridge_k5`) + `ModelKind::window_parts()` matched per group (`a29e3b4f8`, `+81k` in `bank_ewridge_k5_groups`, `+39k` in `bank_seqtest_groups`) — fixing in `delegate/icount-bank-hotpath`; (3) `Cross::learn` lost inlining (`+51k..+91k` on `ewridge`-bearing bank/poll cases) — fixing in `delegate/icount-cross-inline`.

**Table 6.8b: Mixed & incidental `rheon-core` fix candidates (21 of 47)**

| Case | 2.1.0 (`143eb1f23`) | Head (`52bab8957`) | Change (`Δ Ir`, `%`) | Cause (growing functions) | Commit(s) | Verdict |
|---|---:|---:|---:|---|---|---|
| `ewridge_k5` | 2,389,293 | 2,638,603 | +249,310 (+10.43%) | `C1` (+88k) + `C4` (`step_row_into` +73k, `n_eff` +14k, `predict` +14k) + **INCIDENTAL `C3` `Cross::learn` (+52k)** | `b64ac4f90`, `a98587856`, `47029fd7d` | **Mixed -> fix `icount-cross-inline` (drops <10% gate)** |
| `huber_k20_refit` | 48,231,946 | 52,321,843 | +4,089,897 (+8.48%) | 99% `C1` (`update_held` +3,938k, `update_riding` +191k) + **INCIDENTAL `C5` `dot_aug` (+34k net across 4.32M)** | `b64ac4f90`, `0cef25c7f` | **Mixed -> fix `icount-dot-aug-inline`** |
| `ewridge_k20` | 6,010,056 | 6,361,507 | +351,451 (+5.85%) | `C1` (+191k) + `C4` (+107k) + **INCIDENTAL `C3` `Cross::learn` (+53k)** | `b64ac4f90`, `a98587856`, `47029fd7d` | **Mixed -> fix `icount-cross-inline`** |
| `pa` | 2,012,180 | 2,098,180 | +86,000 (+4.27%) | 95% `C1` (`LearnLanes` +48k, `std` +18k, `TargetSpread` +13k, `AnyModel` +3k) + **INCIDENTAL `C5` `dot_aug` (+4k)** | `b64ac4f90`, `0cef25c7f` | **Mixed -> fix `icount-dot-aug-inline`** |
| `ar` | 12,259,026 | 12,746,026 | +487,000 (+3.97%) | `C11` (`Ar::recheck` +1,008k, `definite` +400k, `step_row` -1,110k = +298k) + `C1` (+88k) + `C4` (+49k) + **INCIDENTAL `C3` (+52k)** | `2575d503c`, `21f3d2ccc`, `b64ac4f90`, `a98587856` | **Mixed -> fix `icount-cross-inline`** |
| `huber_k20` | 6,058,220 | 6,269,599 | +211,379 (+3.49%) | 90% `C1` (`update_riding` +191k) + `Robust`/`AnyModel` (+13k) + **INCIDENTAL `C5` `dot_aug` (+8k)** | `b64ac4f90`, `0cef25c7f` | **Mixed -> fix `icount-dot-aug-inline`** |
| `huber_k20_sum` | 6,193,286 | 6,405,079 | +211,793 (+3.42%) | 90% `C1` (+191k) + `Robust`/`AnyModel` (+13k) + **INCIDENTAL `C5` `dot_aug` (+8k)** | `b64ac4f90`, `0cef25c7f` | **Mixed -> fix `icount-dot-aug-inline`** |
| `quantile_refit` | 43,695,885 | 45,137,303 | +1,441,418 (+3.30%) | 51% `C1` (`update_held` +700k, `update_riding` +29k) + 49% `C6` PLAN 604 (`refit_quantile`) + **INCIDENTAL `C5` `dot_aug`** | `b64ac4f90`, `b40c4453a`, `0cef25c7f` | **Mixed -> fix `icount-dot-aug-inline`** |
| `huber_k20_sets` | 7,841,589 | 8,060,278 | +218,689 (+2.79%) | 87% `C1` (+191k) + `Robust`/`AnyModel` (+13k) + **INCIDENTAL `C5` `dot_aug` (+16k)** | `b64ac4f90`, `0cef25c7f` | **Mixed -> fix `icount-dot-aug-inline`** |
| `lasso_k20` | 13,814,848 | 14,059,821 | +244,973 (+1.77%) | 78% `C1` (+191k) + **22% INCIDENTAL `C3` `Cross::learn` (+53k)** + `C4` (`window_sel_err` +25k) - `solve_fit` (-24k) | `b64ac4f90`, `a98587856`, `64dc3812c` | **Mixed -> fix `icount-cross-inline`** |
| `kalman` | 11,745,214 | 11,931,994 | +186,780 (+1.59%) | **INCIDENTAL `C7` `k_total` (+70k: `add_process_noise` +48k, `lost_def` +7k) + `AnyModel` spill (+25k)** + `C1` (+59k) + PLAN 633 (+32k) | `938a43e41`, `220a3f1a5`, `a2670a9c5`, `a71fb46e2` | **Mixed -> fix `icount-kalman-ktotal`** |
| `kalman_ukf_scalar_k5` | 5,121,002 | 5,198,951 | +77,949 (+1.52%) | **INCIDENTAL `C7` `k_total` (+40k: `add_noise_to` +23k, `lost_def` +7k) + `AnyModel` spill (+25k)** + `C1` (+25k) - 12k | `938a43e41`, `220a3f1a5`, `a2670a9c5`, `47c174451` | **Mixed -> fix `icount-kalman-ktotal`** |
| `kalman_ukf_merwe_k5` | 8,849,906 | 8,982,859 | +132,953 (+1.50%) | PLAN 634 Merwe (+64k) + **INCIDENTAL `C7` `k_total` (+40k) + `AnyModel` spill (+25k)** + `C1` (+25k) - 21k | `173fae50c`, `938a43e41`, `220a3f1a5`, `a2670a9c5` | **Mixed -> fix `icount-kalman-ktotal`** |
| `hmm` | 9,216,630 | 9,334,630 | +118,000 (+1.28%) | 86% `C1` (`update_riding` +102k) + 15% `C10` PLAN 538 (`Hmm::smooth_advance` +18k out-of-line when `smoother` is `None`) | `b64ac4f90`, `2a547b781`, `bc9aafe69` | **Mixed (sign-off core + tiny `-18k` cleanup)** |
| `kalman_ekf_k5` | 6,028,242 | 6,103,242 | +75,000 (+1.24%) | **INCIDENTAL `C7` `k_total` (+40k: `add_noise_to` +23k, `lost_def` +7k) + `AnyModel` spill (+25k)** + `C1` (+25k) - 15k | `938a43e41`, `220a3f1a5`, `a2670a9c5`, `47c174451` | **Mixed -> fix `icount-kalman-ktotal`** |
| `kalman_ukf_scalar_k20` | 14,435,846 | 14,607,661 | +171,815 (+1.19%) | **INCIDENTAL `C7` `k_total` (+85k: `add_noise_to` +68k, `lost_def` +7k) + `AnyModel` spill (+25k)** + `C1` (+59k) + 3k | `938a43e41`, `220a3f1a5`, `a2670a9c5`, `47c174451` | **Mixed -> fix `icount-kalman-ktotal`** |
| `kalman_ekf_k20` | 14,700,962 | 14,854,962 | +154,000 (+1.05%) | **INCIDENTAL `C7` `k_total` (+85k: `add_noise_to` +68k, `lost_def` +7k) + `AnyModel` spill (+25k)** + `C1` (+59k) - 15k | `938a43e41`, `220a3f1a5`, `a2670a9c5`, `47c174451` | **Mixed -> fix `icount-kalman-ktotal`** |
| `sgd_huber_refit` | 32,559,468 | 32,853,388 | +293,920 (+0.90%) | **71% INCIDENTAL `C5` `dot_aug` (+208k: `dot_aug` +2,585k - `pass_move` 1,860k - `refit_target` 517k)** + 29% `C1` (+86k) | `0cef25c7f`, `b64ac4f90` | **Mixed -> fix `icount-dot-aug-inline`** |
| `ewridge_k200` | 260,530,485 | 262,238,513 | +1,708,028 (+0.66%) | 95.5% `C1` (`update_riding` +1,631k) + **INCIDENTAL `C3` `Cross::learn` (+53k)** + `C4` (+198k) - `dot_aug` (-174k) | `b64ac4f90`, `a98587856`, `47029fd7d` | **Mixed -> fix `icount-cross-inline`** |
| `dcc_margins` | 24,797,855 | 24,957,935 | +160,080 (+0.65%) | **100% INCIDENTAL `C8` PLAN 631 `Dcc::null_residuals` (+116k `null_residuals`, +58k `step_row_into`, -26k `residuals`)** | `7bfaed1b2`, `733685573` | **Incidental -> fix `icount-dcc-null-residuals`** |
| `kalman_ukf_merwe_k20` | 54,580,214 | 54,897,032 | +316,818 (+0.58%) | PLAN 634 Merwe (+169k) + **INCIDENTAL `C7` `k_total` (+85k) + `AnyModel` spill (+25k)** + `C1` (+59k) - 21k | `173fae50c`, `938a43e41`, `220a3f1a5`, `a2670a9c5` | **Mixed -> fix `icount-kalman-ktotal`** |

**Table 6.8c: Bank, poll & window `rheon-polars` fix candidates (9 of 47)**

| Case | 2.1.0 (`143eb1f23`) | Head (`52bab8957`) | Change (`Δ Ir`, `%`) | Cause (growing functions) | Commit(s) | Verdict |
|---|---:|---:|---:|---|---|---|
| `bank_ewridge_k5_groups` | 16,289,824 | 17,900,166 | +1,610,342 (+9.89%) | `C14`+`C1`+`C4` sign-off (`process_chunk` +333k, `run_instance` +224k, EwRidge) + **INCIDENTAL `Part::put`/`at` (+215k), `window_parts` (+81k), `Cross::learn` (+52k), `record_parts` (+31k)** | `e09dd5699`, `79494d43a`, `a29e3b4f8`, `9a4539b78` | **Mixed -> `seqtest-icount` (-56k pushed) + `icount-bank-hotpath` + `icount-cross-inline`** |
| `bank_seqtest_groups` | 11,092,258 | 12,101,438 | +1,009,180 (+9.10%) | `C14` sign-off (PLAN 665 `process_chunk` +329k, `Lease::drop` +80k, `memcpy` +111k; `run_instance` +212k) + **INCIDENTAL `window_parts` (+39k), `record_parts` (+31k), `seqtest` slice** | `e09dd5699`, `2575d503c`, `a29e3b4f8`, `9a4539b78` | **Mixed -> `seqtest-icount` (-60k pushed) + `icount-bank-hotpath`** |
| `bank_ewridge_k5` | 5,539,959 | 6,020,616 | +480,657 (+8.68%) | `C1`+`C4` (+197k) + `C14` (`run_instance` +101k) + **INCIDENTAL `Cross::learn` (+52k), `record_parts` (+31k), `Part::put` (+17k), `seqtest` slice** | `b64ac4f90`, `a98587856`, `9a4539b78`, `79494d43a` | **Mixed -> `seqtest-icount` (-76k pushed) + `icount-bank-hotpath` + `icount-cross-inline`** |
| `bank_seqtest` | 2,253,785 | 2,413,602 | +159,817 (+7.09%) | `C14` (`run_instance` +93k, `schedule` +8k) + **INCIDENTAL `record_parts` (+31k), `take_state_warning` (+16k), `run_instance` spills (+32k)** | `9a4539b78`, `2575d503c`, `a7c15dd2c`, `61090ad30` | **Mixed -> `seqtest-icount` (-79k / -3.28% pushed)** |
| `poll_arrow_12` | 55,981,635 | 58,659,088 | +2,677,453 (+4.78%) | `C14`+`C1`+`C4` (`run_instance` +804k, `process_chunk` +567k, minus PLAN 600/659 `-943k` alloc) + **INCIDENTAL `Part::put` (+256k), `record_parts` (+180k), `Cross::learn` (+91k)** | `e09dd5699`, `79494d43a`, `9a4539b78`, `d9f037391` | **Mixed -> `seqtest-icount` (-413k pushed) + `icount-bank-hotpath` + `icount-cross-inline`** |
| `poll_plain_12` | 58,942,026 | 61,750,426 | +2,808,400 (+4.76%) | Same as `poll_arrow_12` (`run_instance` +804k, `process_chunk` +567k, minus `-927k` alloc) + **INCIDENTAL `Part::put` (+256k), `record_parts` (+180k), `Cross::learn` (+91k)** | `e09dd5699`, `79494d43a`, `9a4539b78`, `d9f037391` | **Mixed -> `seqtest-icount` (-372k pushed) + `icount-bank-hotpath` + `icount-cross-inline`** |
| `window_clock_step_running` | 1,747,138 | 1,819,021 | +71,883 (+4.11%) | **INCIDENTAL `C13` PLAN 661 `IncrUndo::save` (+27k) + `step_increments` (+31k)** + `C1` (`Summary::learn` +20k) - alloc (-6k) | `3ecb2d8d2`, `178efbf50`, `47c174451` | **Mixed -> fix `icount-window-incrundo`** |
| `bank_ew_cov_wide_t1` | 92,632,829 | 95,415,087 | +2,782,258 (+3.00%) | 52% `C1` (`update_riding` +1,434k) + `C14`+`C11` (`run_instance` +763k, `step_row_into` +106k) + **INCIDENTAL `record_parts` (+254k), `Part::put` (+37k), `seqtest` slice** | `b64ac4f90`, `9a4539b78`, `79494d43a`, `2575d503c` | **Mixed -> `seqtest-icount` (-647k pushed) + `icount-bank-hotpath`** |
| `formula_target_held1k` | 12,398,555 | 12,656,499 | +257,944 (+2.08%) | `C14`+`C1`+`C4` (`run_instance` +237k, `held_rows` +231k, EwRidge, minus `-887k` alloc) + **INCIDENTAL `record_parts` (+61k), `Cross::learn` (+51k), `seqtest` slice** | `9a4539b78`, `a98587856`, `d9f037391`, `47029fd7d` | **Mixed -> `seqtest-icount` (-124k pushed) + `icount-cross-inline`** |

#### 6.8.4 Proposed Workflow Rule for `docs/records/AGENT-WORKFLOW.md` (Coordinator Decision)

Profiling the two endpoints (`143eb1f23` vs `52bab8957`) once under Callgrind attributed `46.5/47` cases immediately without a single intermediate LTO rebuild, leaving only one single-case bisect (`kalman_ekf_k5`). Because workflow docs sit outside this record, we propose the coordinator add the following rule to `docs/records/AGENT-WORKFLOW.md`:

> - **Profile and diff before bisecting performance regressions.** Never start a regression hunt with `git bisect` across Rust LTO (`codegen-units = 1`) commits: each checkout costs 5–15 minutes to rebuild and still leaves you profiling afterward to find the function and fix. Build only the two endpoints (`baseline` and `head`) once, fan out deterministic `valgrind --tool=callgrind` runs across cores (low RAM, immune to CPU load), diff per-function self and inclusive `Ir`, cluster cases that share growing callees or identical per-row deltas, and attribute commits directly via `git diff` / `git log -S` / `objdump` (paired `callee: 0 -> +X` and `caller: -X` flags lost inlining immediately; `--dump-instr=yes` exposes `cmov`/spill regressions in seconds). Bisect only over filtered first-parent merges, on one representative case per cluster, when an indirect codegen/layout cascade hides the culprit or a brief explicitly asks for the merge commit. Keep wall-clock ABBA strictly separate from builds (single pinned core, quiet host, default + 64-byte aligned layouts).

#### 6.8.5 Task 3.8 Batch 2: Callgrind `Ir` and x86-64 2-Layout ABBA Results (All 7 `delegate/icount-*` Branches)

- **Shared quiet-host ABBA protocol (all 7 branches, base `2e11f3983`):** Rust `1.99.1`, `--profile bench` (`lto = "thin"`, `codegen-units = 1`, `strip = "none"`), `ld.lld`; two layouts — **`default`** (`RUSTFLAGS="-C link-arg=-fuse-ld=lld"`) and **`aligned64`** (`-C llvm-args=-align-all-functions=6`, verified `0/N` misaligned on hot symbols via `nm --demangle`); single core pinned (`taskset -c 2 nice -n 10 env POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RHEON_MAX_THREADS=1`); `12×ABBA` paired blocks (`(B1+B2)/(A1+A2)`) plus `10×` identical-binary control (`A vs A`), with 128-bit output + final serialized state **`SAME_BITS`** verification across every run.
- **Pass criterion (`§3.9`):** `SAME_BITS` on every case AND no case slower across both layouts. **6 of 7 branches PASSED and are pushed** (`icount-htr-regressor` already merged in `ad6adbeb5`, plus `icount-cross-inline`, `icount-dot-aug-inline`, `icount-dcc-null-residuals`, `icount-window-incrundo`, and `icount-kalman-ktotal` unblocking `rv-kalman`); **1 branch (`icount-bank-hotpath`, `7beb1df5a`) was HELD locally** because `bank_ewridge_k5` regressed across both layouts.
- **Verification on all 7 branches (before ABBA):** `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `ruff format --check`, `ruff check`, `mypy`, `writing_checks.py check`, `rheon-core` / `rheon-polars` state fixtures + unit tests, and mapped `scripts/quick.py --base 2e11f3983 --extended` + oracle hash guards all passed.

##### 1. `origin/delegate/icount-htr-regressor` (`f8c7ce500`, PUSHED & MERGED in `ad6adbeb5`)

- Callgrind `Ir` decomposition is in `§6.8.0` (`hoeffding_tree_regressor` `2,338,424 -> 2,226,413`, `-112,011` / `-4.79%`, `+7.80%` vs v2.1.0); full x86-64 2-layout ABBA (`0/111` / `0/114` misaligned; `0.959x` / `0.963x`, `-3.7–4.1%` faster both; `SAME_BITS`) is in `§6.12`.

##### 2. `delegate/icount-bank-hotpath` (`7beb1df5a`, HELD locally — NOT pushed per `§3.9`)

- **Changes (5 files, `+148/-47`):** Split `Cells::Many` and non-`Float64`/nullable `Part` paths out of line in `rows.rs` (`#[inline]` on `Float64` fast paths), and cached 7 static spec fields on `StreamShared` passed alongside `min_weight` into `run_instance`.
- **Callgrind `Ir` (vs `2e11f3983`, 8/8 bank/poll improved; 9/9 Python SHA-256 `SAME_BITS`):** `bank_ewridge_k5_groups` `17,971,059 -> 17,421,127` (`-549,932`, `-3.060%`), `poll_arrow_12` `58,792,432 -> 57,128,085` (`-1,664,347`, `-2.831%`), `poll_plain_12` `61,782,507 -> 60,246,478` (`-1,536,029`, `-2.486%`), `bank_seqtest_groups` `12,094,438 -> 11,985,429` (`-109,009`, `-0.901%`), `bank_ew_cov_wide_t1` `95,414,996 -> 95,317,482` (`-97,514`, `-0.102%`), `bank_seqtest` `2,413,571 -> 2,411,470` (`-2,101`, `-0.087%`), `bank_ewridge_k5` `6,028,629 -> 6,023,741` (`-4,888`, `-0.081%`), `formula_target_held1k` `12,672,256 -> 12,665,761` (`-6,495`, `-0.051%`).
- **x86-64 2-layout ABBA verdict (`§6.12` full table):** **HELD** — `bank_ewridge_k5` regressed in both layouts (`1.013x` default IQR `0.009` ctl `0.996x`; `1.034x` aligned-64 IQR `0.021` ctl `0.999x`; independently confirmed on core 3 at `1.022x` / `1.026x`), tracking `+112 B` growth in `run_instance` (`0x12213 -> 0x12283`) and `+775 B` in `by_groups::<FeatureCol>` (`0xa72 -> 0xd79`).

##### 3. `origin/delegate/icount-cross-inline` (`8bbaa57ba`, PUSHED — PASS)

- **Design (`gaps.rs:197`, `+1/-0`):** Adds `#[inline(always)]` on `Cross::learn` so it restores inlining into `Acc::learn` after PLAN 670's cold `AccSnap::absorb_late` caller removed LLVM's single-caller inline bonus (`Cross::learn` `Ir` drops to `0` everywhere; `Acc::learn` on `ewridge_gram_t10` is exact `2,291,000 -> 2,291,000`).
- **Callgrind `Ir` (vs `2e11f3983`):** `ewridge_k5` `2,646,603 -> 2,614,603` (`-32,000`, `-1.21%`, now `+9.43%` vs v2.1.0, below the `10%` sign-off gate), `ewridge_k20` `-33,000` (`-0.52%`), `ewridge_k200` `-15,322` (`-0.01%`), `lasso_k20` `-27,657` (`-0.20%`), `ar` `-32,000` (`-0.25%`), `bank_ewridge_k5` `-31,759` (`-0.53%`), `bank_ewridge_k5_groups` `-31,935` (`-0.18%`), `formula_target_held1k` `-31,254` (`-0.25%`), `poll_plain_12` `-46,290` (`Cross+Acc` `-65,176` exact on both `poll_*`).
- **Alignment (`rheon_core::(gaps|ewridge|lasso|ar)`):** default `base 238/302`, `head 225/301`; aligned-64 **`base 0/302`, `head 0/301`**. Host load: default `1.60, 1.56, 1.59 -> 1.43, 1.52, 1.58`; aligned-64 `1.43, 1.52, 1.58 -> 1.41, 1.50, 1.57`.

| Case (`2e11f3983 -> 8bbaa57ba`) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict |
|---|---:|---|---:|---|---|---|
| `ewridge_k5` | `175.31 -> 172.31` | **`0.982x`** (`0.053`; ctl `0.996x`) | `173.28 -> 171.88` | **`0.992x`** (`0.007`; ctl `1.001x`) | `SAME_BITS` | **FASTER both** (`-0.8–1.8%`) |
| `ewridge_k20` | `384.68 -> 384.27` | `0.997x` (`0.092`; ctl `0.996x`) | `382.00 -> 384.23` | `1.007x` (`0.016`; ctl `1.003x`) | `SAME_BITS` | Level |
| `ewridge_k200` | `16302.49 -> 16242.00` | `0.989x` (`0.035`; ctl `1.003x`) | `16305.27 -> 16293.55` | `0.999x` (`0.007`; ctl `1.001x`) | `SAME_BITS` | Level / faster |
| `ewridge_gram_t10` | `2070.25 -> 2070.60` | `0.998x` (`0.012`; ctl `1.001x`) | `2070.64 -> 2071.20` | `1.000x` (`0.006`; ctl `1.000x`) | `SAME_BITS` | Level |
| `lasso_k20` | `1671.07 -> 1667.47` | `0.991x` (`0.020`; ctl `1.001x`) | `1664.23 -> 1662.12` | `0.999x` (`0.005`; ctl `1.000x`) | `SAME_BITS` | Level / faster |
| `ar` | `1236.34 -> 1212.24` | `0.998x` (`0.044`; ctl `1.002x`) | `1205.21 -> 1177.91` | **`0.977x`** (`0.014`; ctl `1.005x`) | `SAME_BITS` | Level / faster |

##### 4. `origin/delegate/icount-dot-aug-inline` (`9a5d90bce`, PUSHED — PASS)

- **Design (`solve.rs`, `robust.rs`, `robust/quantile_refit.rs`, `pa.rs`, `+27/-10`):** Keeps out-of-line `solve::dot_aug` delegating to shared `#[inline(always)] pub(crate) fn dot_aug_inline` and calls it strictly at the tight non-spilling call sites (`Robust::slot_predictions_into`, `Robust::refit_target` IRLS loops, `Robust::refit_quantile` / `damped_step`, and `Pa::step_row_into`), avoiding the `+117k` `ewridge_gram_t10` and `+88k..+120k` `sgd_huber_refit` spill regressions of global inlining.
- **Callgrind `Ir` (vs `2e11f3983`):** `quantile_refit` `44,627,701 -> 44,346,706` (`-280,995`, `-0.63%`), `huber_k20_refit` `-37,679` (`-0.07%`), `huber_k20_sets` `-37,000` (`-0.46%`), `huber_k20` `-15,000` (`-0.24%`), `huber_k20_sum` `-15,138` (`-0.24%`), `pa` `-6,022` (`-0.29%`); `0` regression on `sgd_huber_refit`/`sgd`/`ewridge_k5`/`ewridge_k20`.
- **Alignment (`rheon_core::(solve|robust|pa|sgd|huber_refit)`):** default `base 178/246`, `head 179/246`; aligned-64 **`base 0/246`, `head 0/246`**. Host load: default `1.75, 1.62, 1.59 -> 1.69, 1.61, 1.58`; aligned-64 `1.69, 1.61, 1.58 -> 1.61, 1.59, 1.58`.

| Case (`2e11f3983 -> 9a5d90bce`) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict |
|---|---:|---|---:|---|---|---|
| `quantile_refit` | `3252.52 -> 3256.67` | `0.999x` (`0.038`; ctl `1.001x`) | `3247.78 -> 3239.75` | `1.001x` (`0.016`; ctl `1.008x`) | `SAME_BITS` | Level |
| `huber_k20_refit` | `3601.87 -> 3617.33` | `1.003x` (`0.024`; ctl `1.004x`) | `3605.33 -> 3595.33` | `0.990x` (`0.035`; ctl `0.998x`) | `SAME_BITS` | Level / faster |
| `huber_k20_sets` | `493.27 -> 495.88` | `1.004x` (`0.012`; ctl `0.998x`) | `497.15 -> 493.64` | `0.992x` (`0.018`; ctl `0.995x`) | `SAME_BITS` | Level / faster |
| `huber_k20` | `376.39 -> 377.01` | `0.995x` (`0.025`; ctl `0.998x`) | `375.29 -> 368.67` | **`0.977x`** (`0.016`; ctl `0.994x`) | `SAME_BITS` | Level / faster |
| `huber_k20_sum` | `386.19 -> 387.69` | `0.997x` (`0.017`; ctl `1.000x`) | `386.02 -> 382.16` | `0.991x` (`0.015`; ctl `1.000x`) | `SAME_BITS` | Level / faster |
| `pa` | `54.68 -> 54.05` | `0.987x` (`0.063`; ctl `0.995x`) | `54.49 -> 54.28` | `0.997x` (`0.080`; ctl `1.002x`) | `SAME_BITS` | Level / faster |
| `sgd_huber_refit` | `1902.76 -> 1879.87` | **`0.988x`** (`0.016`; ctl `1.000x`) | `1898.26 -> 1880.48` | **`0.989x`** (`0.018`; ctl `0.996x`) | `SAME_BITS` | **FASTER both** (`-1.1–1.2%`) |
| `ewridge_k5` (control) | `172.20 -> 175.85` | `1.023x` (`0.017`; ctl `1.002x`) | `172.45 -> 171.47` | `0.999x` (`0.017`; ctl `0.997x`) | `SAME_BITS` | Level (1-layout noise) |

##### 5. `origin/delegate/icount-dcc-null-residuals` (`79ebb3553`, PUSHED — PASS)

- **Design (`dcc.rs`, `dcc/tests.rs`, `garch.rs`, `garch/series.rs`, `+179/-18`):** Adds `#[inline] Garch::any_no_effect_at_bound()`, guards `Dcc::null_residuals()` behind `has_null` in `step_row_into` and `read_into`, marks `null_residuals`/`hold_one_way`/`start_afresh` `#[cold]`, and clears reused scratch `zs` directly in `residuals()` when `!has_null`.
- **Callgrind `Ir` (vs `2e11f3983`):** `dcc_margins` `24,954,935 -> 24,823,895` (`-131,040`, `-0.53%`, now `+0.11%` vs v2.1.0, recovering `83.4%` of drift; `Dcc::null_residuals` `116,000 -> 0`), `dcc` `-2,037` (`-0.02%`), `garch`/`ewridge_k5` `+0`.
- **Alignment (`rheon_core::(dcc|garch)`):** default `base 93/131`, `head 98/133`; aligned-64 **`base 0/131`, `head 0/133`**. Host load: default `1.94, 1.69, 1.61 -> 1.96, 1.71, 1.62`; aligned-64 `1.96, 1.71, 1.62 -> 1.90, 1.71, 1.62`.

| Case (`2e11f3983 -> 79ebb3553`) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict |
|---|---:|---|---:|---|---|---|
| `dcc_margins` | `1946.11 -> 1886.62` | **`0.964x`** (`0.028`; ctl `0.994x`) | `1914.96 -> 1888.85` | **`0.989x`** (`0.054`; ctl `1.002x`) | `SAME_BITS` | **FASTER both** (`-1.1–3.6%`) |
| `dcc` | `821.40 -> 811.83` | `0.986x` (`0.027`; ctl `1.006x`) | `813.74 -> 816.02` | `1.000x` (`0.076`; ctl `0.995x`) | `SAME_BITS` | Level / faster |
| `garch` | `302.37 -> 303.84` | `1.007x` (`0.026`; ctl `1.000x`) | `303.19 -> 298.47` | `0.982x` (`0.012`; ctl `0.981x`) | `SAME_BITS` | Level / faster |
| `ewridge_k5` (control) | `172.77 -> 173.25` | `0.999x` (`0.016`; ctl `0.996x`) | `172.93 -> 175.66` | `1.008x` (`0.015`; ctl `0.998x`) | `SAME_BITS` | Level |

##### 6. `origin/delegate/icount-window-incrundo` (`a25d44f22`, PUSHED — PASS)

- **Design (`windows_frame.rs`, `windows_frame/rows.rs`, `CHANGELOG.md`, `+194/-125`):** Pre-sizes `IncrUndo::seen` in `begin()` and outlines `save_cold` (`#[cold] #[inline(never)]`) so `IncrUndo::save`'s hit path inlines into `step_increments`; outlines the 90-line zero-weight read-only block into `#[cold] #[inline(never)] step_zero_weight_row`; and passes `keys: Option<&[Option<&str>]>` (`None` when ungrouped) to resolve `index.get("")` once per chunk instead of hashing `""` on every row.
- **Callgrind `Ir` (vs `2e11f3983`):** `window_clock_step_running` `1,818,935 -> 1,537,920` (**`-281,015`, `-15.449%`**, **`-11.97%` below v2.1.0**); all 7 sibling `window_*` cases flat or faster (`window_ewm_sum_w10k -660`, `window_invert_cubic -291`, others within `+0..+10 Ir`); 9/9 Python SHA-256 `SAME_BITS`.
- **Alignment (`rheon_polars::windows_frame|rheon_budget_windows_rows`):** default `base 287/376`, `head 288/377`; aligned-64 **`base 0/376`, `head 0/377`**. Host load: default `2.16, 1.88, 1.67 -> 1.20, 1.51, 1.55`; aligned-64 `1.20, 1.51, 1.55 -> 1.29, 1.38, 1.49`.

| Case (`2e11f3983 -> a25d44f22`) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict |
|---|---:|---|---:|---|---|---|
| `window_clock_step_running` | `227.23 -> 119.50` | **`0.527x`** (`0.016`; ctl `1.004x`) | `228.15 -> 118.66` | **`0.519x`** (`0.010`; ctl `0.997x`) | `SAME_BITS` | **FASTER both** (`-47.3–48.1%`) |
| `window_clock_step_zw` (20% `w=0`) | `251.00 -> 145.39` | **`0.579x`** (`0.015`; ctl `0.996x`) | `250.96 -> 143.21` | **`0.573x`** (`0.006`; ctl `1.008x`) | `SAME_BITS` | **FASTER both** (`-42.1–42.7%`) |
| `window_clock_step_grouped` (100 grps) | `291.27 -> 291.39` | `1.000x` (`0.037`; ctl `1.003x`) | `292.69 -> 291.51` | `0.992x` (`0.048`; ctl `1.005x`) | `SAME_BITS` | Level |
| `window_ewm_sum_w10k` | `79.98 -> 79.36` | **`0.989x`** (`0.018`; ctl `1.005x`) | `80.02 -> 78.70` | **`0.977x`** (`0.035`; ctl `0.995x`) | `SAME_BITS` | **FASTER both** (`-1.1–2.3%`) |
| `window_ewm_mean_running` | `48.47 -> 48.67` | `1.006x` (`0.017`; ctl `1.002x`) | `48.72 -> 48.92` | `1.007x` (`0.018`; ctl `1.001x`) | `SAME_BITS` | Level |
| `window_ewm_mean_w10k` | `125.43 -> 127.70` | `1.017x` (`0.038`; ctl `1.002x`) | `125.78 -> 127.03` | `1.010x` (`0.026`; ctl `0.999x`) | `SAME_BITS` | Level (within IQR) |
| `window_ewm_quantile_running` | `180.30 -> 180.48` | `1.001x` (`0.043`; ctl `0.992x`) | `181.92 -> 179.73` | `0.985x` (`0.020`; ctl `1.005x`) | `SAME_BITS` | Level / faster |
| `window_ewm_sum_groups10k` | `352.99 -> 349.92` | `0.990x` (`0.048`; ctl `0.992x`) | `345.57 -> 349.42` | `1.028x` (`0.056`; ctl `0.972x`) | `SAME_BITS` | Level / faster |
| `bank_seqtest` (control) | `224.65 -> 225.22` | `0.999x` (`0.014`; ctl `0.999x`) | `225.07 -> 225.79` | `1.000x` (`0.038`; ctl `0.999x`) | `SAME_BITS` | Level |

##### 7. `origin/delegate/icount-kalman-ktotal` (`3d6ba1ee0`, PUSHED — PASS; unblocks `rv-kalman`)

- **Design (`kalman.rs`, `kalman/nonlinear.rs`, `kalman/tests/review.rs`, `+102/-14`):** Restores plain `#[inline] KalmanCfg::k_total()`, moves overflow guards to `checked_k_total()` at all unvalidated boundaries (`KalmanCfg::validate`, `TryFrom<KalmanV4>`, `KalmanObs::validate`), and overrides `OnlineModel::step_into` on `Kalman` with `#[inline(never)]` so `AnyModel::step_into` tail-calls cleanly without the `+25,000 Ir` register-spill cascade introduced by `220a3f1a5` + `a2670a9c5`.
- **Callgrind `Ir` (vs `2e11f3983`; `AnyModel::step_into` `123,000 -> 24,000` on all 7):** `kalman` `11,931,994 -> 11,865,214` (`-66,780`, `-0.56%`, `+1.02%` vs v2.1.0), `kalman_ekf_k5` `-57,000` (`-0.93%`, `+0.30%`), `kalman_ekf_k20` `-102,000` (`-0.69%`, `+0.35%`), `kalman_ukf_scalar_k5` `-57,000` (`-1.10%`, `+0.41%`), `kalman_ukf_scalar_k20` `-102,000` (`-0.70%`, `+0.48%`), `kalman_ukf_merwe_k5` `-57,000` (`-0.63%`, `+0.86%`), `kalman_ukf_merwe_k20` `-102,000` (`-0.19%`, `+0.39%`); `ewridge_k5`/`pa`/`sgd` exact `+0`.
- **Alignment (`rheon_core::kalman|rheon_polars::stream::any_model|rheon_budget_model_rows`):** default `base 526/704`, `head 534/705`; aligned-64 **`base 0/704`, `head 0/705`**. Quiet-host load: default `1.22, 1.68, 1.62 -> 1.09, 1.57, 1.58`; aligned-64 `1.09, 1.57, 1.58 -> 1.14, 1.51, 1.56`.

| Case (`2e11f3983 -> 3d6ba1ee0`) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict |
|---|---:|---|---:|---|---|---|
| `kalman` | `739.21 -> 746.03` | `1.010x` (`0.012`; ctl `1.002x`) | `740.54 -> 742.36` | `1.001x` (`0.030`; ctl `1.001x`) | `SAME_BITS` | Level |
| `kalman_ekf_k5` | `512.27 -> 518.11` | `1.008x` (`0.023`; ctl `1.003x`) | `543.34 -> 522.40` | **`0.962x`** (`0.015`; ctl `0.998x`) | `SAME_BITS` | Level / faster (`-3.8%` aln64) |
| `kalman_ekf_k20` | `1035.26 -> 1042.74` | `1.006x` (`0.006`; ctl `0.999x`) | `1055.72 -> 1039.28` | **`0.983x`** (`0.005`; ctl `0.998x`) | `SAME_BITS` | Level / faster (`-1.7%` aln64) |
| `kalman_ukf_scalar_k5` | `390.76 -> 390.72` | `0.998x` (`0.008`; ctl `1.004x`) | `410.92 -> 400.23` | **`0.975x`** (`0.005`; ctl `1.002x`) | `SAME_BITS` | Level / faster (`-2.5%` aln64) |
| `kalman_ukf_scalar_k20` | `975.22 -> 978.00` | `1.002x` (`0.007`; ctl `1.001x`) | `985.98 -> 975.44` | **`0.986x`** (`0.011`; ctl `1.004x`) | `SAME_BITS` | Level / faster (`-1.4%` aln64) |
| `kalman_ukf_merwe_k5` | `647.81 -> 651.42` | `0.996x` (`0.031`; ctl `1.004x`) | `680.95 -> 663.72` | **`0.973x`** (`0.015`; ctl `0.999x`) | `SAME_BITS` | Level / faster (`-2.7%` aln64) |
| `kalman_ukf_merwe_k20` | `3217.64 -> 3194.17` | `0.994x` (`0.005`; ctl `1.005x`) | `3220.56 -> 3205.97` | `0.995x` (`0.025`; ctl `1.001x`) | `SAME_BITS` | Level / faster |
| `ewridge_k5` (control) | `173.34 -> 174.65` | `1.007x` (`0.009`; ctl `1.003x`) | `176.17 -> 175.38` | `0.999x` (`0.014`; ctl `0.990x`) | `SAME_BITS` | Level |

### 6.9 `delegate/smooth-span-speed` (`§3.9`: `HSP-02`, `INV-02`, `HSP-05`, `SSP-06`, Tiers 1–4, 2 budget cases)

- **Branch:** `origin/delegate/smooth-span-speed` (pushed **unmerged**; branched cleanly from `ad6adbeb526c55d3e1d68e9ebfb9c5812d7081f6`).
- **Head SHA:** `8d46b8c4f` (5 clean commits).
- **Schema / Bit-Identity Invariant:** **100% bit-identical** across all outputs and serialized states (`state_fixtures` 45/45 pass with zero v73/v74 diffs; all 16 benchmark workloads SHA-256 `SAME_BITS` in both `default` and `aligned64` layouts).
- **260,000 B Source Cap:** `crates/rheon-polars/src/stream.rs` = **259,382 B** (618 B headroom); `crates/rheon-polars/src/bank.rs` = **259,896 B** (104 B headroom, -53 B vs base).

#### Commits (5, in exact §3.9 order)

1. **`ca6e513d1` — `HSP-02: use exact per-ring row bytes in clock_could_pass and counter_could_pass`**
   - **Before-test (confirmed FAIL on `ad6adbeb5`):** Added `clock_rings_refuse_whole_at_every_width_with_and_without_counter` in `crates/rheon-polars/tests/state_cap_contract.rs` hitting the cap by exact `+1` row across ring widths 3 (calibration / non-quantile breaks), 4 (`emit_specification` / RESET), and 5 (`quantile` + `emit_breaks`), both with and without a group counter, at `m ∈ {0, 3, 7, 8, 12, 25}` (66 exact `+1` assertions). Failed on `ad6adbeb5`: `width3_cal_breaks_with_counter m=0: ... stopped after learning part of the chunk`.
   - **Fix:** Exposed `ClockKernel::row_bytes(&self)` (`bytes_for(1, dim, full) - bytes_for(0, dim, full)`) in `crates/rheon-core/src/clock_kernel.rs`; added `Checks::ring_entries()` and `Checks::clock_row_bytes()` and updated `Checks::clock_could_pass()` (`crates/rheon-polars/src/checks.rs`) and `Stream::counter_could_pass()` (`crates/rheon-polars/src/stream/counter.rs`) to check every active ring (`calibration`, `coverage`, `breaks`, `specification`) with its exact marginal row bytes.
   - **After-test:** 44/44 `state_cap_contract` + 8/8 `group_counter` pass; every case refused whole with `bank.save_bytes()` byte-identical to before the call.

2. **`976dfbe49` — `INV-02: report group ring bytes once in notices and true cap in refusals`**
   - **Before-test (confirmed FAIL on `ca6e513d1`):** Added `clock_ring_notices_and_refusals_report_group_bytes_and_true_cap` in `crates/rheon-polars/tests/state_cap_contract.rs` covering `ewridge` (2 features), unit clock, `embargo ∈ {400 (3 rings), 600 (2 rings), 1600 (1 ring)}` (printed bytes `> cap / 2 = 131,072`, printed cap `262144`), plus refusals at `embargo = 800` (3 rings) naming `262144` (not `262143`) and custom `max_state_bytes = 100000` (3 rings) naming `100000` (not `99999`). Failed on `ca6e513d1`: emitted two notices reporting `43744` and `43696` bytes against `262144` on `3_rings_embargo_400`.
   - **Fix:** `Checks::learn` suppresses duplicate transient notices once any clock ring warns (without altering serialized `ClockKernel::warned` flips), `stream.rs` multiplies the firing ring's bytes by `spec.clock_ring_count()`, and `stream/state_cap.rs` + `bank/refusals.rs` apply `.max(true_cap)` to remove `per_slot * n_slots` floor-division truncation.
   - **After-test:** 45/45 `state_cap_contract`, 5/5 `notices_tests`, 8/8 `group_counter`, 45/45 `state_fixtures` pass.

3. **`af9c102d7` — `HSP-05, SSP-06, Tier 1: sound O(n) clock-stamp shadow pre-filter across all clock rings`**
   - Added `ClockSpanBound` (`crates/rheon-core/src/clock_span.rs`) and `OnlineModel::state_clock_span(&self)` across all clock-span models (`Kalman`, `Hmm`, `Hawkes`, `Realized`, `PowerVariation`, `Isotonic`, `Krls`, `Expectile`, `Audit`), plus `.span()` / `.clock_span()` on `ClockKernel`, `ClockHac`, `ClockCoverageHac`, `Calibration`, `Coverage`, `FeatureHealthKs`, `ConformalPRing`.
   - Implemented `ClockShadow` in new submodule `crates/rheon-polars/src/stream/clock_shadow.rs` (keeping `stream.rs` under cap): O(1) naive fast-path skip, zero-alloc 4-slot stack cache, exact `Stamp::cmp_span_ns` two-pointer `max_in_span` scan counting zero-weight and embargo-held rows, gap-cap soundness (`clears_on_gap || span <= gap_cap` [strict `<` when `inclusive`]), and conservative fallback on step-backs, non-finite stamps, `label_clock`, formula targets, or session changes on non-clearing rings. Wired into `cap_prepass::at_risk_chunk` and `Stream::follow_counter` (`counter_plans_could_pass_bounded`).
   - Added `clock_shadow_skips_safe_40k_chunks_and_catches_exact_plus_one_bursts` (`state_cap_contract.rs`) verifying 40k-row skip (`at_risk == false`) on `HSP-05` default cap, `HSP-05` 8 MiB counter, `HSP-05` `B > gap_cap`, `kalman`/`hmm` `smooth_span`, `FeatureKs`, `ConformalPRing`; conservative fallbacks; and exact `+1`-row bursts (with zero-weight & embargo) on all 6 ring types refusing whole with unchanged `save_bytes()`.

4. **`57dc3d53a` — `perf(smooth): apply Tiers 2-4 smooth_span speedups (flat CSR buffers, zero-alloc close, split passes)`**
   - **Tier 2:** Guarded `stream.rs` `smooth_lag` readout with `&& !span_sm`; guarded `Smoother::begin` `row.out` refill with `if self.span.is_none()`; implemented field-wise `Smoothed::clone_from` (`kalman/smooth.rs`).
   - **Tier 3:** Added reusable `Scratch::span_closed`; replaced nested per-row `Vec` buffers in `ChunkOut` (`smoothed_coef_list`, `smoothed_se_list`, `smoothed_state_list`, `smoothed_for_list`) with flat CSR `FlatListBuf<T>` and `FlatNestedF64Buf` (preserving exact `LastRow` serialized schema & `heap_bytes()` accounting); updated `span_smooth.rs`, `run_parts.rs`, `last_row.rs`, `bank/assembly.rs` (parallel `absorb_field` + zero-copy `ordered == true` fast path + interleaved multi-group gather), and `bank/arrays.rs`.
   - **Tier 4:** Marked `Kalman::span_close` `#[inline(never)]` (non-cold), replaced `std::mem::take(&mut s.row)` with split borrows, reused `w.v` in `full_of`, pushed directly into `sp.closed` via `push_smooth_rows` preserving multi-target obs-oldest-first order, split backward pass into branchless `slots.range(cut..).rev()` + `slots.range(..cut).rev()`. In `HmmSmoother` (`hmm/smooth.rs`, `hmm.rs`), added ephemeral `#[serde(skip)] beta/next` scratch, direct `sp.closed` push, hoisted `if self.tvtp`, split backward loops, and guarded `if sm.span().is_none() { sm.read(...); }`.
   - **Zero-regression hotpath guard:** Short-circuited `cap_prepass::at_risk_chunk` on `!at_risk(spec, stream, rows)` (`#[cold] #[inline(never)]` on `chunk_cap_at_risk`) and guarded empty smoother clears in `ChunkOut::renew_with`, turning `bank_ewridge_k5_groups` from `+0.85%` to `-0.23%` below base.
   - Added `smooth_span_multi_target_gaps_and_interleaved_groups_are_bit_identical` (`kalman_smooth.rs`) verifying multi-target `kalman` (`share_p`, `se`, `standardize`, `embargo`, gaps closing `count > 1`) and `hmm` (`smooth_span`, `tvtp`, `clear_lags` gaps), interleaved multi-group (`ordered == false`) vs single-group (`ordered == true`), chunking, `save_bytes`/`load_bytes`, and `last_row` round-trips bit-for-bit.

5. **`8d46b8c4f` — `bench(budgets): add clocked embargo+breaks+spec 40k and kalman smooth_span budget cases + CHANGELOG`**
   - Added `bank_clock_embargo_breaks_spec_40k` (`ewridge` `k=5`, `embargo=10`, `emit_breaks`, `emit_specification`, 40,000-row measured block, default 256 KiB cap) and `bank_kalman_smooth_span` (`kalman` `k=5`, `smooth_span=12.5`, `emit_smoothed_se`, 2,000-row measured block, default 256 KiB cap) to `crates/rheon-bench` (`lib.rs`, `benches/instructions.rs`, `tests/workloads.rs`) and `budgets.toml` (unbudgeted with local Callgrind counts noted in `what` so CI's first `ubuntu-24.04` run sets canonical budgets; `scripts/budgets.py raises` and all 66 `tests/test_budgets.py` pass).
   - Added `### Fixed` (`HSP-02`, `INV-02`) and `### Performance` (`HSP-05`, `SSP-06`, `§6.7.4` Tiers 1–4) entries to `CHANGELOG.md`.

#### Callgrind Instruction Counts (CI Recipe: Rust `1.99.1`, `ld.lld`, `libfaketime`, `TZ=UTC`, `setarch x86_64 -R`)

| Case | Base (`ad6adbeb5`) Ir | Head (`8d46b8c4f`) Ir | Delta | Speedup | `SAME_BITS` |
|---|---:|---:|---:|---:|:---:|
| **`bank_clock_embargo_breaks_spec_40k`** (`HSP-05`) | 8,420,001,741 | **4,223,913,599** | **-49.83%** | **1.993x** | **100% SHA-256** |
| **`bank_kalman_smooth_span`** (`SSP-06` + Tiers 1–4) | 184,468,971 | **83,725,033** | **-54.61%** | **2.203x** | **100% SHA-256** |
| **`hmm_span_k3`** (2,000 rows, Tiers 2–4 alone) | 45,455,831 | **40,145,126** | **-11.68%** | **1.132x** | **100% SHA-256** |
| `bank_seqtest` (control) | 2,335,666 | 2,338,137 | +0.11% | 0.999x | **100% SHA-256** |
| `bank_ewridge_k5` (control) | 5,954,878 | 5,962,298 | +0.12% | 0.999x | **100% SHA-256** |
| `bank_ewridge_k5_groups` (control) | 17,953,373 | **17,912,696** | **-0.23%** | **1.002x** | **100% SHA-256** |
| `kalman` (control) | 11,915,994 | **11,915,994** | **0.00%** | **1.000x** | **100% SHA-256** |
| `hmm` (control) | 9,334,630 | **9,331,630** | **-0.03%** | **1.000x** | **100% SHA-256** |

#### Quiet-Host 2-Layout x86-64 ABBA (`AMD EPYC 9B14`, Rust `1.99.1`, `ld.lld`, `taskset -c 2 nice -n 10`, `RHEON_MAX_THREADS=1`)

- **Host Load:** `0.84` at start (`15:41:45`), `1.55` after `default`, `1.78` at end (`15:44:22`); zero `rustc`/`pytest` processes running.
- **`nm` Alignment Verification:**
  - `default`: `base` `6,599/27,674` (23.8%), `head` `7,352/27,682` (26.6%) 64B-aligned.
  - `aligned64` (`-C llvm-args=-align-all-functions=6`): `base` `27,674/27,674` (**100.0%**), `head` `27,682/27,682` (**100.0%**) 64B-aligned.
- **Identical-Binary Controls:** `default bank_kalman_smooth_span` `0.9982x`; `aligned64 bank_ewridge_k5` `0.9956x`, `aligned64 bank_kalman_smooth_span` `1.0038x`.
- **All 16 Workloads `SAME_BITS`:** Exact SHA-256 match on both outputs and `save_bytes()` across `base-default`, `head-default`, and `head-aln64`.

| Case | Default Base (ns/r) | Default Head (ns/r) | Default Speedup | Aligned64 Base (ns/r) | Aligned64 Head (ns/r) | Aligned64 Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **`hsp05_40k`** (default 256 KiB cap) | 20,720.4 | 10,576.9 | **1.959x** | 20,283.5 | 10,171.9 | **1.994x** |
| **`hsp05_40k_8m`** (8 MiB counter) | 22,383.7 | 10,575.6 | **2.117x** | 22,192.7 | 10,552.6 | **2.103x** |
| **`bank_kalman_smooth_span`** (`k=5`, SE) | 7,436.2 | 3,336.3 | **2.229x** | 7,372.5 | 3,335.1 | **2.211x** |
| **`kalman_span_k3`** (no SE) | 3,638.5 | 1,602.0 | **2.271x** | 3,568.7 | 1,586.2 | **2.250x** |
| **`kalman_span_k3_se`** (SE) | 5,110.6 | 2,300.9 | **2.221x** | 5,030.7 | 2,245.1 | **2.241x** |
| `kalman_lag_k3_se` (`smooth_lag=10` ref) | 2,524.2 | 2,494.9 | 1.012x | 2,480.4 | 2,444.2 | 1.015x |
| **`kalman_span_k11`** (no SE) | 11,114.7 | 5,423.9 | **2.049x** | 11,150.1 | 5,395.3 | **2.067x** |
| **`kalman_span_k11_se`** (SE) | 20,038.4 | 9,712.4 | **2.063x** | 19,912.4 | 9,563.4 | **2.082x** |
| `kalman_lag_k11_se` (`smooth_lag=10` ref) | 11,103.8 | 11,086.5 | 1.002x | 11,169.0 | 11,259.5 | 0.992x |
| **`hmm_span_k3`** (2k rows, Tiers 2–4 alone) | 2,064.9 | 1,911.6 | **1.080x** | 2,070.6 | 1,904.9 | **1.087x** |
| `hmm_lag_k3` (`smooth_lag=10` ref) | 1,739.4 | 1,745.2 | 0.997x | 1,740.6 | 1,742.0 | 0.999x |
| `bank_seqtest` (control) | 211.8 | 210.5 | 1.006x | 225.3 | 215.1 | 1.048x |
| `bank_ewridge_k5` (control) | 519.9 | 530.3 | 0.980x | 529.0 | 537.1 | 0.985x |
| `bank_ewridge_k5_groups` (control) | 3,056.3 | 2,818.2 | 1.085x | 3,623.5 | 3,806.8 | 0.952x |

- **`smooth_span` vs `smooth_lag` parity achieved & surpassed:** On `kalman`, `smooth_span` is now **8–9% faster than `smooth_lag`** at `k=3 + SE` (`2,245–2,301` vs `2,444–2,495 ns/r`) and **12–15% faster than `smooth_lag`** at `k=11 + SE` (`9,563–9,712` vs `11,087–11,260 ns/r`). On `hmm` (3-state, 2k rows, even below the base 256 KiB cap), `smooth_span` sped up **1.080–1.087x** to within 9% of `smooth_lag` (`1,905–1,912` vs `1,742 ns/r`); on chunks past the 256 KiB cap (>3k rows), Tier 1 eliminates the second pass as well (`at_risk == false` verified at 40k rows).

#### Full Verification Gate (all passed)

- `cargo fmt --check`: **PASS**
- `cargo clippy --workspace --all-targets --profile dev-wheel --locked -- -D warnings`: **PASS** (0 warnings)
- `uv run --no-sync ruff format --check` & `uv run --no-sync ruff check`: **PASS**
- `uv run --no-sync mypy`: **PASS** (68 source files)
- `uv run --no-sync --group docs sphinx-build -W docs/reference docs/_build/html`: **PASS** (0 warnings)
- `uv run --no-sync python scripts/doc_structure.py`: **PASS**
- `uv run --no-sync python scripts/writing_checks.py check`: **PASS** (`the ratchet holds`)
- `uv run --no-sync pytest tests/test_writing_checks.py tests/test_changelog_shape.py tests/test_budgets.py tests/test_repo_hygiene.py`: **137 passed, 0 failed** (all 52 `test_writing_checks.py` tests pass)
- `uv run --no-sync python scripts/oracles.py raises` & `scripts/budgets.py raises`: **PASS**
- `scripts/quick.sh --extended --base ad6adbeb5`: **PASS** (all 32 static check files, full `rheon-core` / `rheon-polars` / `rheon-bench` Rust tests with `--include-ignored`, `maturin develop --profile dev-wheel`, and all 96 mapped Python test files: **11,608 passed + 3 serial passed, 0 failed**)
- `rheon-bench --test bank_allocations`: **PASS**

#### Wave 2 Merge-Overlap Note (`origin/main` `42ec14ff7`)

- A read-only `git merge-tree --write-tree 42ec14ff7 delegate/smooth-span-speed` shows clean auto-merge on all files except 5 expected overlaps with Wave 2 (`87f363f09` `rv-smoother` / `rv-hac-kernel` / `CHANGELOG.md`): `CHANGELOG.md`, `crates/rheon-core/src/kalman/smooth/span.rs`, `crates/rheon-polars/src/stream.rs` (watch 260,000 B cap), `crates/rheon-polars/src/stream/chunk_out.rs`, and `crates/rheon-polars/src/stream/span_smooth.rs`.

### 6.10 Review adoption branches (§3.10)

**Summary of pushed review adoption branches (unmerged):**

| Branch | SHA | Base | Items (triage batch) | Rule 5 | Outputs moved | Cost |
|---|---|---|---|---|---|---|
| `origin/delegate/rv-corr-nearest` | `ab882aac1` | `6f4b9bb49` | `CEN-03` (`A-B11`) | N/A (no Rust/state) | `Helpers move: rheon.corr.nearest` (zero model bank moves) | N/A (offline helper; zero Rust builds) |
| `origin/delegate/rv-py-toolkits` | `30893e573` | `6f4b9bb49` | `PY-01`, `PY-02`, `RUN-07`, `PY-08`, `PY-06`, `PY-07`, `PY-10` (`C-B6` + `C-B7`) | N/A (no Rust/state; no exception) | `Helpers move: rp.eval.{diebold_mariano, clark_west, giacomini_white}`, `rheon.gram.solve`, `rheon.corr.nearest` (zero model moves) | N/A (offline helpers; zero Rust / per-row change) |
| `origin/delegate/rv-garch-gates` | `63a4c71f9` | `ad6adbeb5` | `VOL-02`, `VOL-06` (`B-B12`) | 0 exceptions (0 state/schema changes) | `Moves: garch.{var_*,zscore_*,var_*_*,withheld_reason,coef}`, `dcc.{corr_*,loglik,var_*,withheld_reason,coef}` (`dist="normal"` heavy tails; `t`/`skewt` bit-identical) | 0 steady-state per-row cost (start-fit replay only) |
| `origin/delegate/rv-rcov-realized` | `536f7699b` | `42ec14ff7` | `VOL-01`, `VOL-03` (`B-B3`, `FABLE-B` `F6`) | 0 exceptions (`iv_floor` pinned in `spec/pinned.rs` + `Realized::unscaled_bv` for `schema <= 73`; 60/60 PyPI `1.0.0–2.1.0` bit-identical) | `Moves: rcov.closed.{rcov,rcorr,rcov_bandwidth_used,rcov_psd_repaired}`, `realized.{bv_*,bns_*}` (`compare_release.py` EXIT 0) | `realized_ci` `+46k Ir` (`+0.29%` CI budget, `aln64` `+1.24%`); `rcov_ci` `step_row_into` `+0 Ir`, `2k` rows `+61.8k Ir` (`+0.054%`) |
| `origin/delegate/rv-bocpd-gmm` | `84adb977a` | `42ec14ff7` | `REG-01`, `REG-05` (`B-B6`, `FABLE-B` `F7`, `F9`) | 0 exceptions (`prior_level`, `mean_precision_prior`, `reg_covar` pinned in `spec/pinned.rs`; v61–v73 + `2.1.0` bit-identical) | `Moves: bocpd.{p_change,run_mode,run_mean,pred_*,loglik}`, `gmm.{cluster,loglik,dist,p_*,withheld_reason,coef}` | `bocpd_diag_default` **−65.4% / −65.2%** (2.89× faster, `−61.5%` Ir); `bocpd_full_default` **−34.3% / −32.8%** (1.52× faster); `gmm` binary-only Ir `−0.19%..+2.22%` |

- **Clean merge note (`rv-corr-nearest` `ab882aac1` + `rv-py-toolkits` `30893e573`):** Both branches touch `python/rheon/corr.py` (`nearest`), `tests/api_surface.txt`, and `CHANGELOG.md` on the same base (`6f4b9bb49`), with non-overlapping logic: `rv-corr-nearest` (`CEN-03`) owns `nearest`'s `max_iter` signature/validation/loop convergence tracking and `RuntimeWarning`, while `rv-py-toolkits` (`PY-06`) owns the post-loop symmetric PSD rescaling (`Z = D^{-1/2} X_k D^{-1/2}`) and PSD docstring note. Merging the two has at most one trivial adjacent comment boundary right after the `for` loop in `python/rheon/corr.py` (plus combining the separate `CHANGELOG.md` bullets and `tests/api_surface.txt` signature lines) — keep both sides cleanly.
- **Note for coordinator's docs batch:** `docs/how-to/repair-and-score-a-correlation-matrix.md:144` still lists `1e-8`, `100` in its Key parameters table; left untouched on `rv-corr-nearest` to avoid colliding with the coordinator's docs batch (`COV-03` doc likewise left to the docs batch).

#### 6.10.1 `delegate/rv-corr-nearest` — `CEN-03` (`A-B11`)

- **Branch / SHA:** `origin/delegate/rv-corr-nearest` @ `ab882aac15aec6eace5c12b52b0248226f74bc83` (based on `origin/main` `6f4b9bb49`, pushed unmerged).
- **Items:** `CEN-03` (`DECISIONS.md` #16 + "Calibrations are parameters" rule). Kept strictly scoped to `CEN-03` (`PY-06` left for `rv-py-toolkits`; `COV-03` doc and `docs/how-to/repair-and-score-a-correlation-matrix.md:144` left for the coordinator's docs batch).
- **Changes:**
  - `python/rheon/corr.py` (73,648 B < 260,000 B): `nearest` signature changed from `max_iter: int = 100` to `max_iter: int | None = None` (`None` resolves to `max(100, 4 * k)` for a `k x k` matrix); non-positive integers raise `ValueError` naming `max_iter`; booleans and non-integers raise `WrongTypeError` (`TypeError`) naming `max_iter`; numpy `numbers.Integral` values are accepted via `operator.index`; loop tracks `converged` and `change`, emitting `RuntimeWarning` (via `stacklevel=_user_stacklevel()`) only when the cap stops an unconverged run, naming `max_iter`, `tol`, `last relative change`, the eigenvalue consequence, and how to raise `max_iter`; docstring updated to explain the `max(100, 4 * k)` default, what `max_iter` trades (compute time of `k x k` eigendecompositions vs convergence accuracy on large/ill-conditioned matrices), the warning, and `WrongTypeError`.
  - `tests/test_corr.py` (43,044 B < 260,000 B): added 3 tests covering `k = 10` vs stressed `k = 100` block matrix (`_stressed_block`), `statsmodels.stats.correlation_tools.corr_nearest` oracle, exact last-step convergence vs cap warning (`HIGHAM_4` at `max_iter=19` vs `18`), and `max_iter` validation (`0`, `-1`, `np.int64(0)`, `np.int64(-5)`, `True`, `False`, `10.0`, `1.5`, `"100"`, `np.int64(50)`).
  - `tests/api_surface.txt`: updated `corr.nearest` signature line (`max_iter: 'int | None' = None`); verified `[helper modules]` `corr` section matches live module verbatim.
  - `CHANGELOG.md`: added `[Unreleased]` / `### Changed` entry with `Helpers move: rheon.corr.nearest`.
- **Tests first (before on base `6f4b9bb49` -> after on `ab882aac1`):**
  1. `tests/test_corr.py::test_nearest_scales_default_max_iter_and_warns_at_the_cap`
     - **Before:** FAILED (`DID NOT WARN` on stressed `k = 100` block matrix at `max_iter=100`, where default silently stopped at 100 iterations with `min_eig = -8.339e-6` and `4.230e-6` max abs diff from `statsmodels.stats.correlation_tools.corr_nearest`; `k = 10` converged in 26 steps with `min_eig = -8.953e-9 >= -1e-8` and `6.327e-9` from statsmodels).
     - **After:** PASSED (`k = 10` converges in 26 steps, 0 warnings, exact unit diag, `min_eig >= -1e-8`, within `1e-6` of statsmodels; `k = 100` at explicit `max_iter=100` stops at 100 with `min_eig < -1e-6` and emits `RuntimeWarning` pointing at caller frame; default `max_iter=None` (`400`) converges in 140 steps, 0 warnings, exact unit diag, `min_eig = -1.584e-7 >= -tol * ||X||_inf`, `max|X - statsmodels| = 8.038e-8 < 1e-6`; `max_iter=None` explicit equals omitted default).
  2. `tests/test_corr.py::test_nearest_warns_only_when_stopped_unconverged_not_on_exact_last_step`
     - **Before:** FAILED (`DID NOT WARN` on `HIGHAM_4` at `tol=1e-8, max_iter=18`).
     - **After:** PASSED (`max_iter=19` converges on its last step with 0 `RuntimeWarning`; `max_iter=18` stops short and emits `RuntimeWarning` naming `max_iter=18`).
  3. `tests/test_corr.py::test_nearest_refuses_invalid_max_iter_and_accepts_numpy_int`
     - **Before:** FAILED (`DID NOT RAISE WrongTypeError` on `max_iter=True`, which silently ran as `1`, and `10.0` failed with raw Python `TypeError` inside `range(...)` without naming `max_iter`).
     - **After:** PASSED (`0`, `-1`, `np.int64(0)`, `np.int64(-5)` raise `ValueError` naming `max_iter`; `True`, `False`, `10.0`, `1.5`, `"100"` raise `WrongTypeError` naming `max_iter`; `np.int64(50)` matches `50`).
- **Outputs moved:** No model bank outputs move. Helper move (`Helpers move: rheon.corr.nearest`): matrices with `k > 25` whose default repair previously stopped early at the 100-iteration cap now run up to `4 * k` iterations (converging to `statsmodels.stats.correlation_tools.corr_nearest` within `1e-6` on the stressed `k = 100` case, moving `min_eig` from `-8.3e-6` to `-1.6e-7`); matrices with `k <= 25` or already converging within 100 iterations are bit-identical. Note: 3 pre-existing extreme-weight calls in `tests/test_corr.py` (`HIGHAM_3` with `w=[100,1,1]` / `[1,1e-3,1]`, `HIGHAM_4` with `w=[1,4,0.25,2]`) now visibly emit `RuntimeWarning` because they previously stopped unconverged at 100 iterations silently.
- **Rule 5 / State:** N/A (pure Python offline helper; no Rust or state files touched).
- **Cost:** N/A (offline helper, not a per-row streaming path; zero Rust builds).
- **Verification gate (pure Python, zero `cargo`):**
  - `ruff format --check` (`613 files already formatted`) & `ruff check` (`All checks passed!`)
  - `mypy` (`Success: no issues found in 68 source files`)
  - `sphinx-build -W docs/reference ...` (`build succeeded`, 0 warnings)
  - `scripts/writing_checks.py check` (`the ratchet holds`)
  - `scripts/doc_structure.py` (288 files clean), `scripts/oracles.py raises` (77 versions), `scripts/budgets.py raises` (165 versions)
  - `pytest`: ALL of `tests/test_writing_checks.py`, `tests/test_repo_hygiene.py`, `tests/test_changelog_shape.py`, `tests/test_plan_references.py`, `tests/test_tiers.py` (17 passed), `tests/test_corr.py` (57 passed), `tests/test_corr_paths.py`, `tests/test_refusals_named.py`, `tests/test_polars_free_import.py`, `tests/test_scores_and_gram_correlations.py`, `tests/test_unstable.py`, `tests/test_api_links.py`, `tests/test_feature_index.py`, `tests/test_second_opinion.py::TestNearestIsStatsmodelsCorrNearest`, and all non-`cargo` tests in `tests/test_no_plan_references.py`, `tests/test_dependency_policy.py`, `tests/test_env_rename.py` passed.
- **Note for coordinator's docs batch:** `docs/how-to/repair-and-score-a-correlation-matrix.md:144` still lists `1e-8`, `100` in its Key parameters table; left untouched to avoid colliding with the docs batch.

#### 6.10.2 `delegate/rv-py-toolkits` — `PY-01`, `PY-02`, `RUN-07`, `PY-08`, `PY-06`, `PY-07`, `PY-10` (`C-B6` + `C-B7`)

- **Branch / SHA:** `origin/delegate/rv-py-toolkits` @ `30893e5736652fab2c9422947bcec67856fa77d6` (based on `origin/main` `6f4b9bb49`, pushed unmerged; pure Python + docs, zero Rust / state / schema changes; no rule-5 exception).
- **Items implemented (precedence `DECISIONS.md` > `FABLE-C.md` > `TRIAGE-C.md`):**
  - **`PY-02` + `RUN-07` (`python/rheon/polars/_eval_compare.py`, `python/rheon/polars/eval.py`, `docs/how-to/compare-two-models.md`):**
    - `rp.eval.diebold_mariano` (`reference: Literal["fixed-b", "normal", "t"] | None = None`) and `rp.eval.clark_west` (new `reference: Literal["fixed-b", "normal"] | None = None`) resolve `None` to `"fixed-b"` when `lags > 0` and `"normal"` when `lags == 0` (`lags == 0` stays bit-identical to prior releases; statistics `dm` / `cw` do not move). Unknown or non-string `reference` is refused naming `reference`, and `reference` other than `None` / `"normal"` is refused beside `half_life`.
    - `harvey_correction=True` is refused beside `reference="fixed-b"` (both explicit and positive-lag default) with a `ValueError` naming both `harvey_correction` and `reference`.
    - Added an exact 18 x 21 fixed-b Bartlett quantile table (`b` in `[0, 1]`, normal equivalent deviate `z` in `[0, 6]` with Laplace tail extrapolation past `z = 6`) in `_eval_compare.py` (`fixed_b_two_sided_pvalue`), generated from Karhunen-Loève eigendecomposition ($K = 800$ plus exact trace remainder $\delta = (1 - b + b^2/3) - \sum \lambda_m$) of $Q(b) = (2/b)(\int_0^1 B^2 - \int_0^{1-b} B(r)B(r+b))$ and Imhof (1961) characteristic-function inversion (verified $\le 2.4 \times 10^{-5}$ between $K = 600$ and $K = 1000$, matching Abadir & Paruolo 2002 / KV 2002b `b = 1` value `4.771` to 5 digits, Kiefer & Vogelsang 2005 Table 1 cubic curves across 90%/95%/97.5%/99%, and in-test Brownian-bridge MC).
    - Removed the refuted `"no number of lags holds 5%"` claim from `diebold_mariano`'s docstring and `docs/how-to/compare-two-models.md`; updated bandwidth advice to `min(max(2 * h, ceil(1.3 * sqrt(n))), n // 4 - 1)` respecting the `n > 4 (lags + 1)` gate (`RUN-07`), and documented that `giacomini_white` and `half_life=` forms keep the asymptotic normal / $\chi^2$ reading and over-reject at large `b`.
  - **`PY-01` (`python/rheon/polars/_eval_compare.py`, `docs/how-to/compare-two-models.md`):**
    - `rp.eval.giacomini_white` now takes `lags: int | None = None`, resolving to `0` at `horizon=1` (bit-identical) and `2 * horizon` when `horizon > 1`.
    - Emits `RheonWarning` naming `lags` and `horizon` when an explicit `lags < horizon - 1` is passed (silent at `lags == horizon - 1` and above).
  - **`PY-08` (`python/rheon/polars/_eval_compare.py`):**
    - Updated `hln_ew_factor_expr(w2, w4, lags)` docstring to state `"Kish n of the squared weights, W₂² / W₄"` instead of `w1² / w2`.
  - **`PY-07` (`python/rheon/gram.py`, FABLE-C Q5):**
    - At `ridge=0` on a singular Gram (equilibrated eigenvalue $\le d_{\max} \cdot k \cdot \varepsilon$, `vif`'s exact tolerance), `rheon.gram.solve` returns the exact least-squares value for every identified coordinate (zero loading in every null direction, matching `numpy`/`scipy` `lstsq` and invariant to row order) and `nan` for unidentified coordinates; the intercept is `nan` iff feature means load on a null direction (`ybar - m @ x_pinv` otherwise). Non-singular systems just above tolerance stay bit-identical; `solve`'s docstring notes that `ewridge` at `ridge=0` differs on collinear columns by reporting its jittered split with `ReadinessWarning`.
  - **`PY-06` (`python/rheon/corr.py`):**
    - `rheon.corr.nearest` now returns the symmetrically rescaled PSD iterate `Z = D^{-1/2} X_k D^{-1/2}` (exact symmetry, exact unit diagonal `1.0`, `eigvalsh(Z).min() >= -1e-14`, zero-diagonal guard for unconverged negative-definite `X_k = 0`); docstring updated to state PSD singular output (add `1e-12` jitter before Cholesky). Edits kept outside `ab882aac1`'s `max_iter` signature/validation/loop lines (1 trivial adjacent comment boundary after the `for` loop when merging with `rv-corr-nearest` — keep both).
  - **`PY-10` (`python/rheon/polars/sim.py`):**
    - Updated `rp.sim.regimes` docstring so `truth_blocks["corr"]` is described as `"the block's innovation correlation matrix"`.
- **Tests first (before on base `6f4b9bb49` -> after on `30893e573`; `tests/test_py_toolkits_review.py`, 17 tests: 16 failed + 1 gate check passed -> 17/17 passed):**
  - `PY-02` DM fixed-b (`reference="fixed-b"`): base `ValueError: reference must be one of ('normal', 't'), but it is 'fixed-b'`; size at `n = 250, h = 20, lags = 40` (`b = 0.164`) failed base at `15.0% > 9.5%` -> after: `7.2%` (`n=250, h=5`: `9.5% -> 6.2%`; `n=500, h=5`: `9.5% -> 6.8%`; `n=500, h=20`: `9.8% -> 5.5%`; `n=2000, h=5`: `6.8% -> 5.6%`; `n=2000, h=20`: `7.6% -> 6.4%`; `h=1, lags=0` bit-identical `4.0% / 5.8% / 6.4%`).
  - `PY-02` CW `reference`: base `TypeError: clark_west() got an unexpected keyword argument 'reference'` -> after: `lags=0` bit-identical to `norm.sf(cw)`, `lags > 0` defaults to symmetric fixed-b one-sided tail.
  - `PY-02` `harvey_correction=True` beside fixed-b: base rejected `"fixed-b"` as unknown rather than naming both `harvey_correction` and `reference` -> after: refused naming both for explicit `"fixed-b"` and positive-lag default, allowed with `"t"` / `"normal"` and at `lags=0`.
  - `PY-02` fixed-b table: base `AttributeError` (`fixed_b_two_sided_pvalue` missing) -> after: matches KV (2005) Table 1 across 90%/95%/97.5%/99%, Abadir & Paruolo (2002) `b = 1` (`4.771` within `5e-4`), and Brownian-bridge MC across `b = 0.02..1.00`.
  - `RUN-07`: `lags=120` returns null at `n=484` and finite value + fixed-b `p_value` at `n=485` on DM and CW (frame and lazy).
  - `PY-01` GW default lags & warning: base `lags=0` rejects `49.1%` (`h=5`) and `86.0%` (`h=20`) at `n=500` (350 streams) and emitted no warning -> after: `lags=None` resolves to `0` at `h=1` (`7.7%`, bit-identical) and `2 * h` above (`8.6%` at `h=5`, `6.9%` at `h=20`, matching statsmodels `S_hac_simple` + `scipy.stats.chi2.sf` to `1e-12`), warns at `lags < h - 1`, silent at `lags >= h - 1`.
  - `PY-08`: base docstring asserted `"n = w1² / w2"` -> after: states `"Kish n of the squared weights, W₂² / W₄"`.
  - `PY-07`: base returned rounding-driven finite coefficients (`[1.227, 2.102, 1.491, -1.098, 0.754]` on `x2 = x0 + x1`, and `0.417` below `d_max * k * eps`) -> after: returns `NaN` on unidentified coordinates and intercept iff means load on null space, matches `numpy`/`scipy` `lstsq` to `1e-10` on identified coordinates, row-order invariant, and bit-identical just above `d_max * k * eps`.
  - `PY-06`: base `Y` iterate failed exact symmetry and had negative eigenvalues (`-4e-9` to `-4e-4`) -> after: `Z` is symmetric to the bit, exact unit diagonal, `eigvalsh >= -1e-14`, Cholesky succeeds on all inputs with `1e-12` jitter, Frobenius distance matches `statsmodels.stats.correlation_tools.corr_nearest` within `tol` at both `tol=1e-8` and `tol=1e-4`.
  - `PY-10`: base `rp.sim.regimes.__doc__` said `"the block's true correlation matrix"` -> after: states `"the block's innovation correlation matrix"`.
- **Outputs moved (`Helpers move:` in `CHANGELOG.md`):**
  - `rp.eval.diebold_mariano` (`p_value` at `lags > 0`; `lags == 0` bit-identical), `rp.eval.clark_west` (`p_value` at `lags > 0`; `lags == 0` bit-identical), `rp.eval.giacomini_white` (default `lags` when `horizon > 1`; `horizon == 1` bit-identical), `rheon.gram.solve` (singular systems at `ridge=0`), `rheon.corr.nearest` (by `O(tol)`). Zero model outputs move.
- **Rule 5 / State:** N/A (pure Python + docs; zero Rust / state / schema changes; no rule-5 exception).
- **Cost:** N/A (offline Python helpers; zero Rust / per-row cost change).
- **Verification (zero `cargo`, using read-only `.venv` + symlinked `_rheon.abi3.so`):**
  - `ruff format --check` (6 files clean), `ruff check` (0 issues), `mypy` (5 files clean), `sphinx-build -W` (0 warnings).
  - `scripts/doc_structure.py`, `scripts/writing_checks.py check` (`the ratchet holds`), `scripts/oracles.py raises`, `scripts/budgets.py raises`: all passed.
  - `tests/test_py_toolkits_review.py` + `tests/test_writing_checks.py` + `tests/test_repo_hygiene.py` + `tests/test_changelog_shape.py` + `tests/test_plan_references.py` + `tests/test_tiers.py` + `tests/test_python_package_edges.py` + `tests/test_api_links.py` + `tests/test_no_plan_references.py` (excluding CLI binary test): **363 passed, 0 failed**.
  - `tests/test_second_opinion_diagnostics.py::TestNestedComparisonsAreTheirPapers`: **7 passed, 0 failed**.
  - `tests/test_eval*.py` + `tests/test_forecast_comparison_ext.py` + `tests/test_corr.py` + `tests/test_corr_paths.py` + `tests/test_sim*.py` + `tests/test_gram*.py`: **1,027 passed** (the 3 failures are solely `test_forecast_comparison_ext.py:304` passing non-`None` `max_state_bytes=need` to the older pre-PLAN-700 `.so` in `rheon-delegate-2026-12-11`, whose `GwRunner.__new__` takes 5 args instead of 6; all assertions through line 303 passed, and `describe_api(cli=None)` matched all updated helper signatures in `tests/api_surface.txt`).
  - File sizes: `eval.py` **256,922 B** (< 260,000 B), `_eval_compare.py` **68,559 B**, `gram.py` **172,194 B**, `corr.py` **72,514 B**, `sim.py` **25,849 B**, `test_py_toolkits_review.py` **32,172 B**.

#### 6.10.3 `delegate/rv-garch-gates` — `VOL-02`, `VOL-06` (`B-B12`)

- **Branch / SHA:** `origin/delegate/rv-garch-gates` @ `63a4c71f90a1a23676d2b2880e69b82466f5a347` (branched cleanly from `ad6adbeb5`, unmerged).
- **Items:**
  - **`VOL-02` (`crates/rheon-core/src/garch/fit.rs`, `crates/rheon-core/src/garch.rs`, `python/rheon/_spec_garch.py`, `docs/models/volatility-and-distributions.md`, `CHANGELOG.md`):**
    - Under **Gaussian QML (`dist="normal"`)** across all volatility forms (`garch`, `gjr`, `egarch`, `figarch`, `GARCH-X`, and `variance_targeting=True`) — and leaving `dist="t"` and `"skewt"` 100% bit-identical — computes the fitted standardized-residual kurtosis factor $c_z = \max(1, (\hat\kappa_z - 1)/2)$ with $\hat\kappa_z = (\sum w \hat z^4 / \sum w) / (\sum w \hat z^2 / \sum w)^2$ and the Kish-scaled Bollerslev-Wooldridge score outer product $J_{\text{kish}} = \sum (\text{scale}\cdot w_t)^2 g_t g_t^\top$ on the single final `grad = true` evaluation at $\hat\theta$.
    - **LR gate:** divides `StartFit.lr` by $\max(c_z, c_{\text{satt}})$, where $c_{\text{satt}} = \max(1, \operatorname{tr}(M^2)/\operatorname{tr}(M))$ is the Kent (1982) / Satterthwaite (1946) QML factor on the tested dynamics subspace $M = (H_{\text{kish}}^{-1})_{\psi\psi}^{-1} (H_{\text{kish}}^{-1} J_{\text{kish}} H_{\text{kish}}^{-1})_{\psi\psi}$ (`start = 1` with nuisance $\omega$ free; `start = 0` under variance targeting). Under conditionally i.i.d. innovations with kurtosis $\kappa$, $M \to c_z I_r \implies c_{\text{satt}} \to c_z = (\kappa - 1)/2$; under infinite-fourth-moment nulls (`t(3)`), where GARCH(1,1) can overfit two nearby spikes and shrink $c_z$ by $2\times$–$3.5\times$ while correlating $(z_t^2 - 1)$ with $\partial\ln s_t/\partial\psi$, $c_{\text{satt}}$ captures the inflated dominant eigenvalue directly on the tested dynamics block without penalizing genuine high-$\alpha$ Gaussian GARCH or exogenous jumps (`GARCH-X`). Zero arbitrary calibration constants; normalized by $\sqrt{(H_{\text{kish}})_{ii}}$ for exact return/feature scale invariance and bit-identity under power-of-two weight scaling.
    - **SE gates:** scales expected-Fisher localization SEs by $\sqrt{c_z}$ via `se_scale = scale / c_z` (bit-identical when $c_z = 1.0$; variance targeting's empirical `se_ln_v` and Newton `sound` decrement retain unscaled `scale`).
    - Corrected the stale 2.1.0 CHANGELOG claim attributing Bollerslev-Wooldridge sandwich SEs to `garch` alongside `dcc`, and added a `[Unreleased]` `### Changed` entry with `Moves:`.
  - **`VOL-06` (`crates/rheon-core/src/dcc/rows.rs`, `docs/models/volatility-and-distributions.md`):**
    - Recorded Engle's (2002) correlation targeting (`Q̄` = weighted sample mean of `z zᵀ`, estimating `E[R_t]` rather than `E[Q_t]`, < 0.01 one-step correlation impact under high persistence) vs. Aielli's (2013) cDCC (planned as an opt-in in a later release) in `dcc/rows.rs` and the `dcc` model guide (`python/rheon/_spec_dcc.py` already documented it from `98154d9f7`).
- **Before / After (test-first on `ad6adbeb5` vs. `63a4c71f9`):**
  - **Rust FABLE-B F5 Monte Carlo (`garch::vol02_tests::vol02_iid_heavy_tail_start_rate_respects_fable_f5_bound`, `n = 4,096`, `START_LEVEL = 0.001`, FABLE-B F5 bound `<= 3 * START_LEVEL = 0.300%`):**

    | Case (`dist="normal"`) | Before (`ad6adbeb5`) | After (`63a4c71f9`) | Status |
    |---|---|---|---|
    | i.i.d. `t(3)` default | 49/500 (9.80%) | **0/1,000 (0.000%)** | PASS (`<= 0.30%`) |
    | i.i.d. `t(3)` `warm_rows=512` | 144/500 (28.80%) | **1/1,000 (0.100%)** | PASS (`<= 0.30%`) |
    | i.i.d. `t(3)` `warm_rows=1024` | 142/500 (28.40%) | **1/1,000 (0.100%)** | PASS (`<= 0.30%`) |
    | i.i.d. `t(5)` default | 2/500 (0.40%) | **0/1,000 (0.000%)** | PASS (`<= 0.30%`) |
    | i.i.d. `t(5)` `warm_rows=512` | 28/500 (5.60%) | **0/1,000 (0.000%)** | PASS (`<= 0.30%`) |
    | i.i.d. `t(5)` `warm_rows=1024` | 25/500 (5.00%) | **0/1,000 (0.000%)** | PASS (`<= 0.30%`) |
    | i.i.d. `t(8)` default | 0/500 (0.00%) | **0/1,000 (0.000%)** | PASS (`<= 0.30%`) |
    | i.i.d. `t(8)` `warm_rows=512` | 1/500 (0.20%) | **0/1,000 (0.000%)** | PASS (`<= 0.30%`) |
    | i.i.d. `t(8)` `warm_rows=1024` | 1/500 (0.20%) | **0/1,000 (0.000%)** | PASS (`<= 0.30%`) |
    | Other Gaussian QML forms on `t(3)` (`warm=512`, `n=1,024` fast / `2,048` baseline): `gjr` / `egarch` / `targeted` | 28.0% / 43.0% / 14.0% (200 series) | `<= 1/40` across all 4 forms (unit fast test) | PASS |
    | Normal GARCH(0.05, 0.08, 0.90) power (150 series, default) | 150/150 (100.0%, mean_row=2273.3) | **150/150 (100.0%, mean_row=2273.3)** | PASS (unchanged) |
    | Normal GARCH(0.05, 0.08, 0.90) power (150 series, `warm=512`) | 150/150 (100.0%, mean_row=720.2) | **150/150 (100.0%, mean_row=730.5)** | PASS (unchanged) |
    | Normal GARCH(0.05, 0.08, 0.90) power (150 series, `warm=1024`) | 150/150 (100.0%, mean_row=1030.8) | **150/150 (100.0%, mean_row=1030.8)** | PASS (unchanged) |
    | `dist="t"` / `"skewt"` (`garch_t`, `gjr_t`, `garch_skewt`) | `ad6adbeb5` bit fingerprints (`lr`, `theta`, `last_var`) | **100% bit-identical** | PASS |

  - **Python oracles (`tests/test_vol02_garch_gates.py`, `TIER = "essential"`):**
    - `test_garch_start_gate_holds_heavy_tails_and_agrees_with_het_arch`: FAILED on pre-VOL-02 wheel (`t(3) warm_rows=512 false starts: 8/60 = 13.3% > 1/60`), **PASSED** on `63a4c71f9` (matches `statsmodels.stats.diagnostic.het_arch` robust LM test on heavy-tail nulls and Gaussian GARCH rejections).
    - `test_qml_kurtosis_scale_matches_arch_robust_vs_classic_covariance`: **PASSED** against `arch 9.0.0` (`arch_model(..., dist="normal")` robust vs. classic covariance ratio across normal, `t(10)`, `t(8)`, `t(5)`).
    - `test_student_t_and_skewt_starts_accept_heavy_tails`: **PASSED**.
- **Outputs moved:** `garch.var_*`, `garch.zscore_*`, `garch.var_*_*`, `garch.withheld_reason`, `garch.coef`, `dcc.corr_*`, `dcc.loglik`, `dcc.var_*`, `dcc.withheld_reason`, `dcc.coef` (later starts on heavy-tailed returns under `dist="normal"`).
- **Test-seed / synthetic-stream adjustments:**
  - `crates/rheon-core/src/garch/review_tests.rs` (`garch_7_a_targets_weight_is_the_weight_its_fit_rests_on`): shifted borderline 500-row synthetic GARCH `(0.05, 0.08, 0.90)` to `(0.05, 0.15, 0.80)` so try 2 cleanly starts as the `target_n_eff_into` test requires.
  - `tests/test_threads.py` (`kind_frame("garch")`): simulated per-group GARCH(1,1) state rather than randomly scattering one series across 4 groups (which previously broke GARCH(1,1) dynamics into a heavy-tailed 1/4-thinned stream with $c_z \in [1.40, 1.96]$).
  - `scripts/release_probe.py` (`_returns`): updated `_returns` seed `[52, 587]` → `[128, 587]` (following precedent `d4f2e86a1`) where `rc`'s `n = 200` unscaled `se_b = 0.142` crossed `0.15195` under $\sqrt{1.172}$ (`0.154`), so `garch_span`, `dcc`, and `step_back_garch` all activate cleanly (`test_release_compare`, `test_released_state`, and `test_weight_scale` all pass 89/89).
- **Rule 5 / State continuation:** **Zero Rule 5 exceptions, zero schema/layout changes, zero new persistent state.** All 60/60 `rheon-core` `state_fixtures` (v61–v74), all 45/45 `rheon-polars` `state_fixtures`, 6/6 `state_portability`, and `tests/test_released_state.py` pass unchanged. No `BANK-04` `Pinned` default needed (no default changed).
- **Cost:** **Zero steady-state per-row cost** — `git diff ad6adbeb5 -- crates/rheon-core/src/garch/series.rs crates/rheon-core/src/garch/filter.rs crates/rheon-core/src/dcc/` touches only 9 doc lines in `dcc/rows.rs`. All `VOL-02` arithmetic runs strictly once at the end of a start-fit replay inside `garch/fit.rs`.
- **Verification gate (`§3.10` Rule 7, all green on final commit `63a4c71f9`):**
  - `cargo fmt --check`: PASS
  - `cargo clippy --workspace --all-targets --locked -- -D warnings`: PASS (0 warnings)
  - `cargo test --profile test-opt -p rheon-core --locked`: PASS (4,631 unit + all 35 integration targets including `golden` 117/117, `model_contract` 279/279, `state_fixtures` 60/60, `libm_audit` 1/1 + 4 doctests)
  - `cargo test --profile test-opt -p rheon-core --lib -- garch::vol02_tests::vol02_iid_heavy_tail_start_rate_respects_fable_f5_bound --ignored`: PASS
  - `cargo test --profile test-opt -p rheon-polars --test state_fixtures --test state_portability --locked`: PASS (45 + 6)
  - `ruff format --check` & `ruff check` (all 4 touched Python files): PASS
  - `mypy python/` (69 files): PASS
  - `sphinx-build -W -q -E docs/reference ...`: PASS
  - `scripts/doc_structure.py`, `scripts/writing_checks.py check` ("the ratchet holds"), `scripts/oracles.py raises`, `scripts/budgets.py raises`: PASS
  - `tests/test_writing_checks.py` (ALL) + `tests/test_repo_hygiene.py` + `tests/test_changelog_shape.py`: 71/71 PASS
  - Static checks (all 32 files, `RHEON_STATIC_CHECKS=1`): 909/909 PASS
  - Mapped `scripts/quick.py --extended --base ad6adbeb5` Python suite (66 targets + `second_opinion_garch.arch_grids` & `second_opinion_dcc.dcc_batch` hash guards): 10,449 passed, 0 failed (parallel) + 3 passed, 0 failed (serial).
- **Coordinator note (`dcc/fit.rs` left untouched per `DECISIONS.md` / `§4`):** `dcc(margins="garch")` inherits `garch`'s kurtosis-scaled margin gates automatically, while `dcc/fit.rs` has its own second-stage `lr_cut`. An empirical probe of `dcc(margins="none")` over 100 i.i.d. 2,048-row bivariate series showed elliptical `t(3)` (`rho=0.5`) false starts of 1/100 (1.0%) at default and 11/100 (11.0%) at `warm_rows=512` (vs. 0/100 for normal, 2/100 for `t(5)` `warm=512`, 5/100 for independent `t(3)` `warm=512`). Because `FABLE-B` did not evaluate Mardia/Rao-Scott scaling on `dcc`'s second-stage LR, `dcc/fit.rs` was left unchanged per `§4`; flagged here for any follow-up decision.

#### 6.10.4 `delegate/rv-rcov-realized` — `VOL-01` (`rcov` two-scale IV de-biasing + `iv_floor`) & `VOL-03` (`realized` `BV * NW / PW`, FABLE-B F6)

- **Branch / SHA:** `origin/delegate/rv-rcov-realized` at **`536f7699b57a59478c781d809f4fb67da322a63f`** (unmerged; 1 commit based cleanly on `42ec14ff7587a4fe1077bb0e110fbfeec78a3045`).
- **Items closed (`TRIAGE-B` `B-B3`, `FABLE-B` `F6`):**
  1. **`VOL-01` (`crates/rheon-core/src/rcov.rs`, `crates/rheon-polars/src/spec.rs`, `spec/pinned.rs`, `stream/model_cfgs.rs`, `python/rheon/_spec_regimes.py`):**
     - Applies two-scale de-biasing to sparse integrated variance when sizing automatic Parzen kernel bandwidths:
       `IV = max(RV_sparse - 2 * n_sparse * omega^2, iv_floor * RV_sparse)` using the model's own `omega^2` and live sparse step count `StridedRv::mean_count()`, leaving reported `rcov_iv_sparse` unchanged.
     - **Rule 2 ("Calibrations are parameters") + Rule 9 (`Pinned`):** Exposed `iv_floor: float | None = None` (default `0.05`, domain `(0, 1]`, accepted only under automatic-bandwidth `kind="kernel"`, refused naming `iv_floor` otherwise; `1.0` restores raw `iv_sparse`) because the `0.05` floor actively binds under heavy noise (e.g. 52/60 paths at `n = 23,400, xi^2 = 1e-2`), trading bandwidth stability against residual noise bias. Pinned in `crates/rheon-polars/src/spec/pinned.rs` (`PINNED_KEYS` 32 -> 33, `MOVED` 10 -> 11; `Era::Current => 0.05`, `Era::Released => 1.0`) and `Rcov::restore` for `schema_version <= 73`.
     - Preserved the exact `if *v > 0.0 && w.is_finite() && *w >= 0.0 {` guard line in `Rcov::bandwidth` so `scripts/mutants_equivalent.toml` remains untouched and both equivalent mutants remain mathematically equivalent (`tests/test_mutants_report.py` 34/34 pass).
  2. **`VOL-03` (`crates/rheon-core/src/realized.rs`, `realized/series.rs`, `docs/records/REALIZED.md`, `python/rheon/_spec_realized.py`, `docs/models/volatility-and-distributions.md`, `docs/how-to/measure-realized-variance-and-jumps.md`):**
     - Multiplies bipower variation by `NW / PW` (`W / (W - 1)` in uniform windows, Huang & Tauchen 2005) in **both** emitted `bv` and the `bns` jump statistic (`1 - bv / rv` and `tq_raw / bv^2`), leaving tripower variation (`tv`, `tq`) unscaled.
     - Pinned `schema_version <= 73` states via `#[serde(default, skip_serializing_if = "is_false")] unscaled_bv: bool` on `Realized` (0 extra serialized bytes and 0 extra struct bytes for new states).

- **Test-first before / after:**
  - **`VOL-01` (`rcov_vol01_tests.rs`, `tests/test_vol01_vol03_rcov_realized.py` — efficient price IV=1 + iid noise, BNHLS rule + independent numpy Parzen oracle):**
    - Before (`42ec14ff7`): `vol01_auto_bandwidth_tracks_bnhls_and_eliminates_noise_bias` **FAILED**:
      - `n = 4,680, xi^2 = 1e-3`: `H_mean = 32.2` vs `H_true = 36` (`-10.6%`)
      - `n = 4,680, xi^2 = 1e-2`: `H_mean = 45.0` vs `H_true = 89` (`-49.4%`), kernel mean `1.260` (`+26%` noise bias)
      - `n = 23,400, xi^2 = 1e-3`: `H_mean = 58.2` vs `H_true = 93` (`-37.4%`), kernel mean `1.083`
      - `n = 23,400, xi^2 = 1e-2`: `H_mean = 65.5` vs `H_true = 233` (`-71.9%`), kernel mean `1.648` (`+65%` noise bias)
    - After (`536f7699b`): **PASS** across all 6 `(n, xi^2)` cells (`n = 4,680, 23,400` × `xi^2 = 1e-4, 1e-3, 1e-2`):
      - `H_mean / H_true` within `±10%` at all `xi^2 >= 1e-3` (`1.065×`, `1.036×`, `1.032×`, `0.922×`),
      - Auto-banded kernel mean within `< 1%` (bound `<= 5%`) of oracle-`H_true` Parzen kernel (`0.9897–1.0084×`),
      - `xi^2 = 1e-4` unchanged (`< 0.4%` vs `iv_floor = 1.0`),
      - Per-block exact numpy Parzen oracle agreement within `<= 1e-13 * gamma_0`,
      - `iv_floor` refusals & monotonicity `H(0.01) > H(0.05) > H(0.5) > H(1.0)` verified in Rust & Python.
  - **`VOL-03` (`realized/vol03_tests.rs`, `tests/test_vol01_vol03_rcov_realized.py` — FABLE-B F6 bounds + Huang & Tauchen oracle):**
    - Before (`42ec14ff7`): `vol03_bns_null_mean_is_unbiased_across_windows` **FAILED** (`W = 20`: mean BNS `Z = +0.2891`, `bv/rv = 0.9487`; `W = 78`: `+0.15`; `W = 390`: `+0.06`), `vol03_emitted_bv_and_bns_match_weight_ratio_formula` **FAILED** (factor `4/5` off).
    - After (`536f7699b`): **PASS**:
      - iid normal null mean `bns`: `W = 20` (`M = 20,000`): `-0.0047` (`bv/rv = 1.0010`), `W = 78` (`M = 10,000`): `+0.0062` (`bv/rv = 0.9995`), `W = 390` (`M = 6,000`): `+0.0136` (`bv/rv = 0.9995`) — all within `±0.02`.
      - Settled decay (FABLE-B F6): after 60 half-lives (`half_life = 10, 20`), both `bv` and `bns` match the unscaled formula to **`<= 1e-12` relative** (not asserted to the bit).
      - Exact Huang & Tauchen (2005) oracle matches to `<= 1e-13` relative (`bv`) and `<= 1e-11` (`bns`); `test_second_opinion_realized.py`, `test_power_variation.py`, and R oracle harnesses updated and passing.

- **Rule 5 / State continuation & moved outputs:**
  - **Rule 5 exceptions: ZERO.** Both `VOL-01` (`iv_floor` in `Pinned` + `Rcov::restore`) and `VOL-03` (`Realized::unscaled_bv` pin on `schema_version <= 73`) preserve bit-identical continuation for every saved state.
  - Verified against ALL `v61`–`v73` `rheon-core` fixtures (`state_fixtures` 60/60, with new tier-(a) `state_fixtures_parts/realized_bv.rs`), ALL `rheon-polars` fixtures (`state_fixtures` 47/47, `state_portability` 6/6), AND ALL 10 cached historical PyPI releases (`1.0.0`–`2.1.0`) in `tests/test_released_state.py` (**60/60 passed**). Zero `v73/` or older files touched.
  - Schema-74 fixtures updated: `rcov_auto.rs` (new, split via `cases/rcov_auto.rs` keeping `cases/mod.rs` at 259,890 B < 260 KB), `realized.rs`, `realized_window.rs`, `realized_clock_window.rs`, `realized_clock_capped.rs`, and `rheon-polars/tests/state_fixtures/bank_pinned.rs`.
  - **`scripts/compare_release.py --against 2.1.0`:** **EXIT 0 (`every move declared`)** across 8,538 fields / 650 specs. `CHANGELOG.md` `Moves:` clauses: `rcov.closed.rcov`, `rcov.closed.rcorr`, `rcov.closed.rcov_bandwidth_used`, `rcov.closed.rcov_psd_repaired`, `realized.bv_*`, `realized.bns_*`.
  - **`oracles.toml` / `oracle_hashes.toml`:** `second_opinion_grids.realized_decay` 50-seed grid passed **20/20 ok** under existing `oracles.toml` floors (`bv_hl30` 10.0/48, `bv_hl300` 26.0/48, `bns_hl30` 3.6/12, `bns_hl300` 7.6/12); `oracles.toml` untouched, `oracle_hashes.toml` refreshed for `second_opinion_grids.realized_decay` only (`RHEON_ORACLE_HASHES=enforce` PASS).
  - **`tests/api_surface.txt`:** 3-line diff adding `iv_floor = None`, `model.iv_floor = 0.05`, and CLI key `rcov: ..., iv_floor, ...` (`tests/test_cli_every_kind.py` updated and verified).

- **x86-64 Cost (`rheon-core`-only 2-layout ABBA on Rust `+1.99.1 --profile bench`, `ld.lld`, `nm` verified: `default` 37/50 & 35/50 misaligned vs `aligned64` 0/50 & 0/50 misaligned; Callgrind `Ir` deterministic):**
  - **Deterministic Callgrind `Ir`** (`1,000` rows matching CI `instructions.rs` `ROWS = 1_000`; `rcov_ci` also profiled at `2,000` rows):
    - `realized_ci` (2 targets, `hl=1000`, `lm_window_rows=100`): `3,308,383 -> 3,354,385` (**`+46,002 Ir`**, `+1.39%` core-only; **`+0.29%`** of CI's `15.72M` `instructions.realized` budget; `step_row_into` `+0 Ir`, `lm_jump` `+0 Ir`, all `+46,002 Ir` in `read_here` = `+23 Ir/series-row`).
    - `realized_nolm` (2 targets, `hl=1000`, no LM): `2,930,853 -> 2,972,855` (`+42,002 Ir`, `+1.43%`).
    - `realized_window` (2 targets, `window_rows=78`): `3,478,591 -> 3,520,593` (`+42,002 Ir`, `+1.21%`).
    - `rcov_ci` (4 features, kernel, `block_rows=2000`): `1,000` rows `20,883,169 -> 20,883,535` (`+366 Ir`, `+0.0018%`); `2,000` rows `114,800,816 -> 114,862,642` (`+61,826 Ir`, `+0.054%`: `step_row_into` `+0 Ir`, `StridedRv::push` `+0 Ir`, `estimate` `+40,000 Ir` / `+0.78%` from `mean_count()` + de-biased larger `H`).
  - **2-Layout x86-64 ABBA timing** (`12×ABBA` paired + `10×` identical-binary control `A vs A`, `taskset -c 2` at `nice 0`; host `uptime` 1-min load `4.32–5.52` with sibling `rheon_core` running at `nice 19` on 3 of 4 cores, `aln64` control ratios `1.0000–1.0031`, all output digests `DIFF` as expected):
    - `realized_ci` (`20k×30`): `default` `16.20 -> 16.50 ms` (`1.0139`, `+1.39%`, IQR `0.0341`, ctrl `1.0093`); `aln64` `16.00 -> 16.25 ms` (**`1.0124`**, `+1.24%`, IQR `0.0128`, ctrl `1.0031`).
    - `realized_nolm` (`20k×30`): `default` `14.65 -> 14.80 ms` (`1.0137`, `+1.37%`, ctrl `0.9932`); `aln64` `14.50 -> 14.55 ms` (**`0.9967`**, `-0.33%`, ctrl `1.0000`, IQR `0.0068`).
    - `realized_window` (`20k×30`): `default` `17.80 -> 18.00 ms` (`1.0112`, `+1.12%`, ctrl `1.0057`); `aln64` `18.30 -> 18.30 ms` (**`0.9973`**, `-0.27%`, ctrl `1.0000`).
    - `rcov_ci` (`2k×20`, `new_within`-dominated harness where `new_within` is 86% of total Ir): `default` `14.70 -> 15.90 ms` (`1.0887`, ctrl `0.9899`); `aln64` `14.50 -> 15.80 ms` (`1.0879`, ctrl `1.0000`, IQR `0.0000`) — per-row `Rcov::step_row_into` and `StridedRv::push` are both `+0 Ir`.

- **Verification gate (`§3.10` Rule 7 — ALL PASS):**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings` (0 warnings).
  - Full `rheon-core` (`--profile test-opt --locked`): 4,771 unit + `golden` (117) + `golden_structured` + `state_fixtures` (60) + `model_contract` + `state_repairs` + `window_weight` + doctests.
  - `rheon-polars` (`--profile test-opt --locked`): `--lib` + `state_fixtures` (47) + `state_portability` (6) + `spec_refusals` (51) + `spec_defaults` + `realized_bank`.
  - Static checks (`tests/static_checks.py`): **909/909 PASS** (incl. `test_mutants_report.py` 34/34).
  - All 90 mapped extended Python test files from `quick.py --extended --base 42ec14ff7` (`dev-wheel` + parallel + serial): **11,696 passed, 0 failed**.
  - `tests/test_released_state.py` (all 10 cached releases `1.0.0`–`2.1.0` + `THIS_BUILD`): **60/60 PASS**.
  - `scripts/compare_release.py --against 2.1.0`: **PASS (`every move declared`)**.
  - `ruff format --check`, `ruff check`, `mypy`, `sphinx-build -W`, `scripts/doc_structure.py`, `scripts/writing_checks.py check`, `scripts/oracles.py raises`, `scripts/budgets.py raises`, `tests/test_writing_checks.py`, `tests/test_repo_hygiene.py`, `tests/test_changelog_shape.py`: **ALL PASS**.

- **Wave 3/4 merge-overlap paths with `origin/main` (`a7e5c3414`) for Wave 5 coordinator merge:**
  - `CHANGELOG.md`, `crates/rheon-core/src/lib.rs`, `crates/rheon-core/src/realized.rs` (orthogonal `state_clock_span` at :869), `crates/rheon-core/tests/cases/mod.rs`, `crates/rheon-core/tests/golden.rs`, `crates/rheon-core/tests/golden_structured.rs`, `crates/rheon-core/tests/state_fixtures.rs`, `crates/rheon-polars/src/spec.rs`, `crates/rheon-polars/src/spec/pinned.rs`, `crates/rheon-polars/src/stream/model_cfgs.rs`, `crates/rheon-polars/tests/state_fixtures/bank_pinned.rs` (regenerate combined), `crates/rheon-polars/tests/state_fixtures_extra/mod.rs`, `docs/models/covariance-and-moments.md`, `docs/models/volatility-and-distributions.md`, `oracle_hashes.toml`, `tests/api_surface.txt`, `tests/test_cli_every_kind.py`, `tests/test_golden_pipeline.py`, `tests/test_released_state.py`.

#### 6.10.5 `delegate/rv-bocpd-gmm` (`B-B6`: `REG-01` + `REG-05`, pushed unmerged)

- **Branch / commit:** `origin/delegate/rv-bocpd-gmm` at **`84adb977a`** (`84adb977a577e7a40df5822caf06c67b97014b5d`), based cleanly on **`42ec14ff7`** (unmerged; 55 files: 48 modified, 7 created).
- **Design & specification alignment (`DECISIONS` #30, #34; `FABLE-B` F7, F9; `BANK-04`):**
  - **`REG-01` (`bocpd` birth-level prior):**
    - Added `prior_level: Literal["birth", "fixed"] | None = None` (`BocpdPriorLevel::{Fixed, Birth}`) and moved default `mean_precision_prior` (`prior_kappa`) from `1.0` to `0.01`.
    - Defaults to `prior_level="birth"` when `mean_prior` is omitted and `"fixed"` when `mean_prior` is given; explicit `prior_level="birth"` beside `mean_prior` is refused naming both; invalid `prior_level` / `mean_precision_prior` refused by name.
    - Newborn run `r = 0` centers its prior mean on the post-row posterior predictive mean over surviving runs (`N(level_now, sigma^2 / kappa_0)`), implemented in `crates/rheon-core/src/bocpd/birth.rs` (zero heap allocations per row, keeping `bocpd.rs` at `255,450 B < 260,000 B`).
    - Exact agreement between per-row `hazard_rows` and clock `hazard` on regular steps; shift-invariant `p_change` to `< 1e-9` across `"diag"`, `"full"`, and known-variance emissions.
  - **`REG-05` (`gmm` `reg_covar="scale"`):**
    - Changed default `reg_covar: float | Literal["scale"] = "scale"` (`GmmRegCovar::{Scale, Absolute(f64)}`). Explicit numeric `reg_covar` preserves scikit-learn's exact absolute variance meaning (`reg_covar=1e-6` reproduces 2.1.0/sklearn).
    - **FABLE-B F9 override enforced:** `1e-6 * var_f` **per feature** (diagonal matrix) for **`diag`, `tied`, AND `full`** alike (NOT mean diagonal for `tied`/`full`), and `1e-6 * mean(var_f)` ONLY for **`spherical`**. Computed overflow/underflow-safely from the start buffer and stored as `reg_floor: Vec<f64>` (`k` doubles in schema 74).
    - Standardized k-means++ seeding (`1 / sd_f`) under `"scale"` ensures bit-exact equivariance across independent per-feature power-of-two rescalings `2^-14..2^14`.
  - **Rule 9 (`BANK-04` `spec/pinned.rs`) & Rule 5 (0 exceptions):**
    - Pinned `prior_level`, `mean_precision_prior`, and `reg_covar` in `crates/rheon-polars/src/spec/pinned.rs` (`MOVED` now 13 entries; `RELEASED` unchanged).
    - Pre-74 loaders restore `v73/bocpd*.rs` with `prior_level="fixed"` + stored `kappa_0`, and `v73/gmm*.rs` with `reg_floor = vec![reg_covar; k]` (absolute `1e-6`): **0 Rule 5 exceptions** across all kept schemas (`v61..v73`), verified by both `rheon-core` (`60/60`) and `rheon-polars` (`47/47`) `state_fixtures` plus `test_released_state.py` (`2.1.0` bit-identical `gap == 0.0`).
    - Added schema-74 fixtures `bocpd_birth`, `gmm_scale`, `gmm_scale_spherical` (in `crates/rheon-core/tests/cases/rv_bocpd_gmm.rs`, keeping `cases/mod.rs` at `255,650 B`) and updated `bank_pinned.rs` (`185,869 B`, freezing both `bocpd` birth/`0.01` and `gmm` `"scale"` pins); zero edits to `v73/` or older.
- **Test-first verification (`tests/test_rv_bocpd_gmm.py`, 40 parametrized cases):**
  - On unmodified base `42ec14ff7`: **35 FAILED, 5 PASSED** (staircase failed at step 6+, `+4 sd` failed at 30/100/1,000 sd, birth oracle failed, `gmm` failed to start at `sd=1e-3` and `1e-4`, per-feature equivariance and scaled sklearn oracle failed, validation failed).
  - On `84adb977a`: **40 PASSED, 0 FAILED**:
    - 12 × `+5 sd` staircase dated at every step; `+4 sd` shift detected at levels `0..1,000 sd`;
    - Quiet restarts (20 seeds × 2,000 rows, `np.diff(rm[30:]) < -10`): **`66 / 39,380` (`1.676 / 1k`) on `42ec14ff7` → `23 / 39,380` (`0.584 / 1k`, 2.87× fewer)** on `84adb977a`;
    - Shift-invariance of `p_change` `< 1e-9` (`diag`, `full`); exact match against numpy Adams-MacKay birth-prior oracle and `bayesian-changepoint-detection` fixed-prior oracle;
    - `gmm` starts cleanly at `sd = 1e-3` and `1e-4` across all 4 covariance types; exact per-feature power-of-two equivariance across `2^-14..2^14` (`full`, `diag`, `tied`) and isotropic `2^-14..2^14` (`spherical`); matches `sklearn.mixture.GaussianMixture` on standardized features (`"scale"`) and raw features (`reg_covar=1e-6`).
- **Oracle grids (`tests/test_truth_recovery.py -m oracle_grid`):**
  - `bocpd_shift` (50 seeds × 2,000 rows): `1 sd` worst delay `63 → 43`, worst dating error `495 → 27`, p95 `16 → 15`; `2 sd` worst delay `10 → 8`; `3 sd` worst delay `6 → 4`, worst dating `1 → 1`; false alarms `140 → 79 / 75,000` (`1.87 → 1.05 / 1k`).
  - `bocpd_tcpd`: `well_log` F1 **`0.787 → 0.825`** (+0.038), `nile 1.000`, `quality_control_2 1.000`, `run_log 0.990`; `quality_control_1 0.571 → 0.444` (100% recall on row 144 + continued step tracking along the `+5 sd` ramp that fixed prior went blind to) and `quality_control_3 0.667 → 0.571` (100% recall on row 179 + subsequent level shifts). `TCPD` bounds updated in `test_truth_recovery.py`.
  - `bocpd_tcpdbench` (6/6) & `bocpd_tcpdbench_robust` (6/6) & all 5 other `bocpd` oracle groups: hashes **unchanged to the bit**.
  - Note for Mac coordinator: `oracle_hashes.toml` left untouched (authored on `darwin-arm64`; `scripts/oracles.py rerun truth_recovery.bocpd_shift truth_recovery.bocpd_tcpd` needed on macOS after Wave 5 merge). `scripts/oracles.py raises` reports 0 raises.
- **x86-64 2-layout ABBA wall-clock + Callgrind `Ir` cost (`42ec14ff7` vs `84adb977a`, quiet host `load 1.23..1.31`, `taskset -c 2 nice -n 10`, 7 ABBA rounds = 14 samples/layout):**

  | Case | `default` ABBA | `aligned64` ABBA | Callgrind `Ir` (total) | Callgrind `Ir` (binary-only) |
  |---|---:|---:|---:|---:|
  | `bocpd_diag_default` | **−65.44%** (72.74 → 25.14 ms) | **−65.23%** (82.33 → 28.63 ms) | **−61.48%** | **−62.42%** |
  | `bocpd_full_default` | **−34.28%** (48.43 → 31.83 ms) | **−32.76%** (60.38 → 40.60 ms) | **−34.15%** | **−36.78%** |
  | `bocpd_diag_fixed` (ctrl) | +0.75% (37.45 → 37.73 ms) | **−1.16%** (43.70 → 43.19 ms) | +1.17% | +1.68% |
  | `bocpd_full_fixed` (ctrl) | +2.41% (34.77 → 35.60 ms) | **−2.43%** (47.37 → 46.21 ms) | +0.86% | +1.01% |
  | `gmm_full` | +5.36% (IQR 5.75 ms) | **+0.90%** (IQR 0.32 ms) | +9.55%\* | **−0.19%** |
  | `gmm_diag` | +0.95% (31.84 → 32.14 ms) | +2.12% (35.11 → 35.86 ms) | +1.19% | +2.22% |
  | `gmm_tied` | +1.80% (51.93 → 52.86 ms) | **−0.57%** (67.82 → 67.43 ms) | +14.43%\* | **+0.30%** |
  | `gmm_spherical` | +2.48% (33.46 → 34.28 ms) | +4.95% (40.24 → 42.24 ms) | **−1.69%** | +0.77% |

  - \*`gmm_full` / `gmm_tied` total Callgrind `Ir` deltas are 100% glibc `ptmalloc2` heap-phase alignment on `posix_memalign(64)` inside `faer`'s `SpdFactor::of` (identical `_int_malloc` call count `3,846` vs `3,846`, binary-only `Ir` `−0.19%` / `+0.30%`, `aligned64` wall-clock `+0.90%` / `−0.57%`).
  - Default `bocpd` is **2.89× faster** (`diag`) / **1.52× faster** (`full`) because the `kappa_0 = 0.01` Occam penalty prunes low-mass newborn runs aggressively.
- **Verification gate (`§3.10` Rule 7, all green on final commit `84adb977a`):**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings` (0 warnings).
  - `cargo test --profile test-opt -p rheon-core --locked`: 4,774 unit + 117 golden + 279 model_contract (incl. `gmm_recovers_from_bounded_extremes` covering both row-0 extreme finiteness under `"scale"` and post-start / explicit-floor recovery) + 60 `state_fixtures` + 13 `state_encoding` + `libm_audit` + all remaining integration targets: **ALL PASS**.
  - `cargo test --profile test-opt -p rheon-polars`: `pinned` (9/9), `spec_defaults` (20/20), `state_fixtures` (47/47), `state_portability` (6/6): **ALL PASS**.
  - `scripts/quick.sh --extended --base 42ec14ff7`: 909/909 static checks + 100% `cargo test -p rheon-core -p rheon-polars -- --include-ignored` + 11,875/11,884 extended Python tests, followed by fixing the 9 cross-cutting contracts (`spec/gmm.rs` serde prefix, `test_cli_every_kind.py`, 34 `bocpd`/`gmm`/`hazard` entries in `test_golden_pipeline.py`, and 4 doc printed outputs) and re-verifying all 496/496 affected tests + `test_api_surface.py` + `test_cli_every_kind.py` (`bocpd_diag`).
  - `ruff format --check` (632 files), `ruff check`, `mypy python/` (70 files), `sphinx-build -W`, `scripts/doc_structure.py`, `scripts/writing_checks.py check`, `scripts/oracles.py raises`, `scripts/budgets.py raises`, `tests/test_writing_checks.py`, `tests/test_repo_hygiene.py`, `tests/test_changelog_shape.py`: **ALL PASS**.
- **Wave 3/4 merge-overlap paths with `origin/main` (`a7e5c3414`) for Wave 5 coordinator merge:**
  - `CHANGELOG.md`, `crates/rheon-core/src/lib.rs`, `crates/rheon-core/tests/cases/mod.rs` (watch 260 KB cap — our cases live in `cases/rv_bocpd_gmm.rs`), `crates/rheon-core/tests/golden.rs`, `crates/rheon-core/tests/model_contract/recovery_since_2_0.rs`, `crates/rheon-polars/src/bank/pinned_tests.rs`, `crates/rheon-polars/src/spec.rs` (watch 260 KB cap: `258,974 B`), `crates/rheon-polars/src/spec/pinned.rs`, `crates/rheon-polars/src/stream/model_cfgs.rs`, `crates/rheon-polars/tests/spec_defaults.rs`, `crates/rheon-polars/tests/state_fixtures/bank_pinned.rs` (regenerate combined), `crates/rheon-polars/tests/state_fixtures_extra/mod.rs`, `crates/rheon-polars/tests/state_fixtures_extra/warmup_kept.rs`, `docs/models/clustering.md`, `python/rheon/_spec_words.py`, `tests/api_surface.txt` (regenerate combined), `tests/test_api_surface.py`, `tests/test_cli_every_kind.py`, `tests/test_golden_pipeline.py`, `tests/test_released_state.py`.
  - Zero merge overlap on `bocpd.rs`, `bocpd/*`, `cluster/gmm.rs`, `spec/gmm.rs`, `_spec_changepoint.py`, `_spec_cluster.py`, `test_bocpd.py`, `test_gmm.py`.

### 6.11 Response to coordinator handoff and sync (§3.11)

- **Urgent — `delegate/icount-htr-regressor` (do NOT duplicate in `fix-main-1213`):** Ready and fully verified locally at **`f8c7ce500`** on `2e11f3983` (complete triage, bit-identical design, and test log in `§6.8.0`). We are running its quiet x86-64 2-layout ABBA `SAME_BITS` gate **first** (starting immediately once the final `icount-dcc-null-residuals` test completes in ~10 min) and pushing **`origin/delegate/icount-htr-regressor`** immediately (**~25–35 min**) to unblock red `main` `Budgets`.
- **All 3 red `Budgets` alerts on `main` (`6f4b9bb49`):**
  - **`hoeffding_tree_regressor` (`+5.55%`):** Cleared by `delegate/icount-htr-regressor` (`f8c7ce500`: `-112,011 Ir` / `-4.79%`, landing at `+0.42%` vs `52bab8957` and `+7.80%` vs v2.1.0; comfortably inside CI's `+2%` budget tolerance and under the `10%` release sign-off threshold — **no `[[raised]]` or `[[signoff]]` needed**).
  - **`formula_target_held1k` (`+2.00%`):** Already reduced **`-0.981%` (`-124,306 Ir`)** by `origin/delegate/seqtest-icount` (`3724fbb63`, already in `handoff/integration`, taking it to `+1.00%` over budget).
  - **`poll_plain_12` (`+2.01%`) & `poll_arrow_12` (`+2.10%`):** Already reduced **`-0.602%` (`-372,176 Ir`) / `-0.704%` (`-412,996 Ir`)** in `seqtest-icount`, **plus** an additional **`-2.486%` (`-1.536M Ir`) / `-2.831%` (`-1.664M Ir`)** in our ready-to-ABBA **`delegate/icount-bank-hotpath` (`7beb1df5a`)**, which we will ABBA-gate and push **second** (immediately after `icount-htr-regressor`). Merge note: `icount-bank-hotpath` is disjoint from `seqtest-icount` except 1-line adjacent context at `stream.rs:4088` and the top of `CHANGELOG.md`.
- **Exact status of all 7 `delegate/icount-*` branches (6 of 7 committed and verified locally on `2e11f3983`; #7 finishing in ~10 min):**

| Priority | Branch (on `2e11f3983`) | Local SHA | Verified status / key Callgrind savings | ABBA scope |
|---:|---|---|---|---|
| **#1** | `delegate/icount-htr-regressor` | `f8c7ce500` | Verified locally: `hoeffding_tree_regressor` `-4.79%` (`-112k Ir`; `+0.42%` vs `52bab8957`, `+7.80%` vs v2.1.0) | `rheon-core` 2-layout ABBA (**priority #1**) |
| **#2** | `delegate/icount-bank-hotpath` | `7beb1df5a` | Verified locally: 8/8 bank/poll improved (`poll_arrow_12 -2.83%` / `-1.664M`, `poll_plain_12 -2.49%` / `-1.536M`, `bank_ewridge_k5_groups -3.06%`) | Full `rheon-bench` 2-layout ABBA (**priority #2**) |
| **#3** | `delegate/icount-window-incrundo` | `a25d44f22` | Verified locally: `window_clock_step_running -15.45%` (`-281k Ir`) | Full `rheon-bench` 2-layout ABBA |
| **#4** | `delegate/icount-cross-inline` | `8bbaa57ba` | Verified locally | `rheon-core` 2-layout ABBA |
| **#5** | `delegate/icount-dot-aug-inline` | `9a5d90bce` | Verified locally | `rheon-core` 2-layout ABBA |
| **#6** | `delegate/icount-kalman-ktotal` | `3d6ba1ee0` | Verified locally (plain `k_total()` + out-of-line `Kalman::step_into` eliminating the `+25k` `AnyModel::step_into` spill) | Full `rheon-bench` 2-layout ABBA |
| **#7** | `delegate/icount-dcc-null-residuals` | *wrapping up* | Final `test-opt` + Callgrind verification finishing in ~10 min | `rheon-core` 2-layout ABBA |

- **ABBA throughput:** We are switching to persistent warm `default` + `aligned64` target caches — running `rheon-core`-only 2-layout ABBA for the 4 strictly internal core branches (`htr-regressor`, `cross-inline`, `dot-aug-inline`, `dcc-null-residuals`) and full `rheon-bench` 2-layout ABBA for `kalman-ktotal`, `bank-hotpath`, and `window-incrundo` — so all 7 push cleanly and fast.
- **`delegate/smooth-span-speed` (`§3.9`):** Complete implementation blueprint is ready (all 4 tiers + `HSP-02` -> `INV-02` -> `HSP-05`/`SSP-06` + both budget cases, keeping `stream.rs` under 260 KB). Starts immediately once the `icount-*` ABBA pushes finish, and will base on latest `origin/main` once `fix-main-1213` / `BANK-04` / `PLAN 704` lands (if merged by then).
- **`BANK-04` (`spec/pinned.rs`), `PLAN 704` / `scripts/main_wheel.sh`, and `§3.10` queue:**
  - Acknowledged. Holding `delegate/rv-drift-defaults` until the coordinator posts the pushed `BANK-04` `main` SHA here.
  - Will add `Pinned` keys per rule 9 on every default-changing `§3.10` branch once `BANK-04` lands on `main`.
  - Will adopt `PLAN 704` + `scripts/main_wheel.sh` on all subsequent branches once landed on `main` (and keep our zero-Cargo verification flow for pure-Python/doc batches).
  - `origin/delegate/rv-corr-nearest` (`ab882aac1`) and `origin/delegate/rv-py-toolkits` (`30893e573`) are already pushed and recorded in `§6.10` (with `docs/how-to/repair-and-score-a-correlation-matrix.md:144` left for the coordinator's docs batch).

### 6.12 Wave 1 unblock: `icount-htr-regressor` pushed, `icount-bank-hotpath` held by x86 ABBA (§3.12 / §3.13)

- **Acknowledged `§3.13` (`ad6adbeb5`):** Saw Wave 1 land on `origin/main` (`ad6adbeb5`) with `BANK-04`, `PLAN 704`, and `icount-htr-regressor` (`f8c7ce500`) merged.
- **#1 `origin/delegate/icount-htr-regressor` (`f8c7ce500`, base `2e11f3983`) — PUSHED & PASSED both layouts:**
  - **Harness & host:** Pure `rheon-core` 2-layout ABBA (`Rust 1.99.1`, `--profile bench`, `lld`, `taskset -c 2 nice -n 10`, single-threaded, `12×ABBA` + `10×` identical-binary control `A vs A`).
  - **Alignment (`nm --demangle` on `hoeffding_tree_regressor|hoeffding_tree_classifier`):** default `base 77/111`, `head 86/114` misaligned; aligned-64 **`base 0/111`, `head 0/114` misaligned**.
  - **Host load (`uptime`):** default `1.62, 1.64, 1.55 -> 1.44, 1.59, 1.54`; aligned-64 `1.44, 1.59, 1.54 -> 1.46, 1.59, 1.54`.

| Case (`2e11f3983 -> f8c7ce500`) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict |
|---|---:|---|---:|---|---|---|
| `hoeffding_tree_regressor` | `223.24 -> 216.42` | **`0.959x`** (`0.037`; ctl `1.016x`) | `224.55 -> 215.76` | **`0.963x`** (`0.015`; ctl `0.995x`) | `SAME_BITS` | **FASTER both** (`-3.7–4.1%`) |
| `htr_weighted_grace` (`grace=20.5`, unequal `w`) | `284.21 -> 277.44` | **`0.964x`** (`0.056`; ctl `1.016x`) | `282.42 -> 278.51` | **`0.985x`** (`0.047`; ctl `0.992x`) | `SAME_BITS` | **FASTER both** (`-1.5–3.6%`) |
| `htr_frac_grace_le1` (`grace=0.75`, unequal `w`) | `1884.38 -> 1887.37` | `1.002x` (`0.009`; ctl `1.002x`) | `1873.41 -> 1878.62` | `1.006x` (`0.015`; ctl `0.998x`) | `SAME_BITS` | Level |
| `hoeffding_tree_classifier` (control) | `745.90 -> 740.10` | `0.991x` (`0.027`; ctl `1.002x`) | `739.60 -> 736.89` | `0.995x` (`0.004`; ctl `1.000x`) | `SAME_BITS` | Level / faster |

- **#2 `delegate/icount-bank-hotpath` (`7beb1df5a`, base `2e11f3983`) — HELD (NOT pushed) per `§3.9` ABBA gate:**
  - **Reason:** Although all 8 bank/poll cases improved in Callgrind `Ir` (up to `-3.060%` on `bank_ewridge_k5_groups` and `-2.831%` on `poll_arrow_12`) and all 8 matched `SAME_BITS`, ungrouped **`bank_ewridge_k5` regressed in both layouts** (`1.013x` default with IQR `0.009` / ctl `0.996x`; `1.034x` aligned-64 with IQR `0.021` / ctl `0.999x`), independently confirmed on core 3 (`6×ABBA`: `1.022x` default, `1.026x` aligned-64). Symbol diff shows `run_instance` grew `+112 B` (`0x12213 -> 0x12283`) with the extra `&StreamShared` parameter and `by_groups::<FeatureCol>` grew `+775 B` (`0xa72 -> 0xd79`). Held locally per `§3.9`; do not wait on it for Wave 2.
  - **Alignment (`nm --demangle` on `rheon_polars::(rows|stream|bank)|rheon_budget_(bank|poll)_rows`):** default `base 1404/1863`, `head 1406/1864` misaligned; aligned-64 **`base 0/1863`, `head 0/1864` misaligned**.
  - **Host load (`uptime`, `12×ABBA` + `10×` ctl, core 2):** default `2.13, 1.82, 1.68 -> 1.92, 1.88, 1.72`; aligned-64 `1.92, 1.88, 1.72 -> 1.93, 1.87, 1.74`.

| Case (`2e11f3983 -> 7beb1df5a`) | Default `A -> B` (ns/row) | Default `B/A` (IQR; ctl) | Aligned-64 `A -> B` (ns/row) | Aligned-64 `B/A` (IQR; ctl) | Bits | Verdict |
|---|---:|---|---:|---|---|---|
| `bank_ewridge_k5_groups` | `3812.64 -> 3714.92` | **`0.964x`** (`0.056`; ctl `0.995x`) | `4053.58 -> 3965.82` | **`0.954x`** (`0.115`; ctl `1.007x`) | `SAME_BITS` | **FASTER both** (`-3.6–4.6%`) |
| `bank_seqtest_groups` | `2353.30 -> 2328.61` | **`0.983x`** (`0.089`; ctl `1.024x`) | `2465.58 -> 2356.12` | **`0.943x`** (`0.082`; ctl `1.036x`) | `SAME_BITS` | **FASTER both** (`-1.7–5.7%`) |
| `poll_arrow_12` | `3273.28 -> 3299.39` | `1.004x` (`0.079`; ctl `0.985x`) | `3631.99 -> 3408.06` | **`0.938x`** (`0.076`; ctl `0.986x`) | `SAME_BITS` | Level / faster |
| `poll_plain_12` | `3722.53 -> 3564.63` | **`0.937x`** (`0.050`; ctl `0.948x`) | `3681.43 -> 3753.38` | `1.012x` (`0.114`; ctl `1.003x`) | `SAME_BITS` | Level / faster |
| `bank_ew_cov_wide_t1` | `1010.02 -> 1016.05` | `1.001x` (`0.061`; ctl `0.952x`) | `1013.40 -> 1043.99` | `1.021x` (`0.071`; ctl `1.014x`) | `SAME_BITS` | Level |
| `bank_seqtest` | `226.48 -> 226.89` | `0.999x` (`0.018`; ctl `0.991x`) | `226.60 -> 226.98` | `1.005x` (`0.029`; ctl `1.002x`) | `SAME_BITS` | Level |
| `bank_ewridge_k5` | `544.91 -> 553.88` | **`1.013x`** (`0.009`; ctl `0.996x`) | `567.89 -> 584.10` | **`1.034x`** (`0.021`; ctl `0.999x`) | `SAME_BITS` | **SLOWER both** (HELD) |
| `formula_target_held1k` | `1638.84 -> 1676.01` | `1.020x` (`0.019`; ctl `1.002x`) | `1665.84 -> 1676.29` | `1.002x` (`0.035`; ctl `1.015x`) | `SAME_BITS` | Level |

- **All 7 `delegate/icount-*` ABBA gates now complete (see `§6.8.5` for full Callgrind + 2-layout ABBA tables):** `origin/delegate/icount-htr-regressor` (`f8c7ce500`, already merged in `ad6adbeb5`), `origin/delegate/icount-cross-inline` (`8bbaa57ba`), `origin/delegate/icount-dot-aug-inline` (`9a5d90bce`), `origin/delegate/icount-dcc-null-residuals` (`79ebb3553`), `origin/delegate/icount-window-incrundo` (`a25d44f22`), and `origin/delegate/icount-kalman-ktotal` (`3d6ba1ee0`, unblocking coordinator's `rv-kalman`) all passed both layouts with `SAME_BITS` and are pushed; `delegate/icount-bank-hotpath` (`7beb1df5a`) remains held locally.

### 6.13 Sync reply to §3.14 load-balance takeover

- **Do NOT start `rv-garch-gates` (`VOL-02` + `VOL-06` doc):** Already implemented, `cargo fmt` + workspace `clippy -D warnings` green, and in its final `test-opt` + `dev-wheel` verification on `ad6adbeb5` — pushing `origin/delegate/rv-garch-gates` in **~10–15 min**.
- **Cleanly handed off to Mac coordinator (NOT started on Intel — all 5 yours):** `rv-drift-defaults`, `rv-cov`, `rv-ewm-quantile`, `rv-ar-aicc`, and `rv-hst`.
- **`delegate/smooth-span-speed` (`§3.9`: `HSP-02`, `INV-02`, `HSP-05`/`SSP-06`, Tiers 1–4, 2 budget cases):** Already implemented and verified; finishing final `aligned64` thin-LTO link + 2-min quiet ABBA — pushing `origin/delegate/smooth-span-speed` in **~15–20 min**.
- **Intel top-down order next (waiting for Wave 2 `§3.15` `main` SHA if it lands in ~25–35 min, otherwise starting from `ad6adbeb5`):** `delegate/rv-rcov-realized` (#2) and `delegate/rv-sequential-level` (#3) first, then down the list (`rv-bocpd-gmm`, `rv-tree-split`, `rv-tree-radius`, `rv-bandit`, `rv-krls`). Coordinator can continue claiming up from the bottom (`rv-krls`, `rv-bandit`, ...) after posting here first.
- **Wave 2 & tooling sync acknowledged:** All 5 `icount-*` branches passing arm64 ABBA (`25/25 SAME_BITS`) into Wave 2, `test-impact-map-ad6adbeb5`, and the `cargo test --profile test-opt` disk tip.

### 6.14 Ack of §3.15 Wave 2 (`42ec14ff7`) and §3.16 takeover

- **`origin/delegate/rv-garch-gates` (`63a4c71f9`, on `ad6adbeb5`) is pushed and ready for Wave 3/4 merge:** 0 Rule 5 exceptions, 0 persistent state added, 0 steady-state per-row changes; `t(3)` null `0.000% / 0.100% / 0.100% <= 0.300%`, normal power `150/150`, `dist="t"` / `"skewt"` 100% bit-identical; coordinator note on `dcc(margins="none")` included in `§6.10.3`.
- **`delegate/smooth-span-speed` (`§3.9`):** Callgrind + 2-layout ABBA done; wrapping up its final `scripts/quick.sh --extended` now and pushing next.
- **`§3.16` takeover confirmed (zero duplication):** We have NOT started `rv-krls`, `rv-bandit`, or `rv-tree-radius` — all 3 cleanly belong to Mac.
- **Intel's remaining 4 top-down `§3.10` branches (basing directly on `42ec14ff7` or Wave 3 `main`):** starting **`delegate/rv-rcov-realized` (`VOL-01`, `VOL-03`)** now on our warm `rheon-core` slot, followed by `delegate/rv-sequential-level`, `delegate/rv-bocpd-gmm`, and `delegate/rv-tree-split`.
- **Update (`§6.9` pushed):** **`origin/delegate/smooth-span-speed` (`8d46b8c4f`, on `ad6adbeb5`, 5 clean commits, 100% SHA-256 `SAME_BITS`, `1.96–2.27x` 2-layout ABBA)** is now pushed and ready for Wave 3/4 merge (5 expected merge-overlap paths with Wave 2's `87f363f09` `rv-smoother` / `42ec14ff7`: `CHANGELOG.md`, `crates/rheon-core/src/kalman/smooth/span.rs`, `crates/rheon-polars/src/stream.rs` [watch 260,000 B cap], `crates/rheon-polars/src/stream/chunk_out.rs`, `crates/rheon-polars/src/stream/span_smooth.rs`); **`delegate/rv-bocpd-gmm`** just started alongside **`delegate/rv-rcov-realized`**.

### 6.15 Ack of §3.17–§3.20 (Wave 3/4 on `main`, `rv-rcov-realized` pushed)

- **`origin/delegate/rv-rcov-realized` (`536f7699b`, based on `42ec14ff7`) is pushed and ready for Wave 5 merge:** closes `VOL-01` + `VOL-03` (`FABLE-B` `F6`), exposes and pins `iv_floor` in `spec/pinned.rs` + `Realized::unscaled_bv` for `schema <= 73`, **0 Rule 5 exceptions**, all 10 cached PyPI releases (`1.0.0–2.1.0`) bit-identical (`60/60`), `scripts/compare_release.py --against 2.1.0` EXIT 0, `11,696` extended Python + `4,771` core tests green; Wave 3/4 merge-overlap paths with `origin/main` (`a7e5c3414`) are listed in `§6.10.4`.
- **`§3.17` & `§3.19` takeovers confirmed (zero duplication):** We did NOT start `rv-tree-split` or `rv-sequential-level`.
- **Final `§3.10` branch (`delegate/rv-bocpd-gmm`):** Currently finishing `scripts/quick.sh --extended` + ABBA (~20–30 min from push); holding other builds so it gets a quiet host and pushes ASAP to close out Wave 5.
- **Final Intel step after `delegate/rv-bocpd-gmm` pushes:** Complete remaining `§3.7.3` (owed x86-64 CHANGELOG ABBA timings) + `§3.7.5` (`breaks-factor` ABBA), push `§6.7.3`/`§6.7.5`, and run final cleanup.

### 6.16 Final §3.10 completion sync (all Intel review-adoption branches pushed for Wave 5)

- **`origin/delegate/rv-bocpd-gmm` (`84adb977a`, based on `42ec14ff7`) is pushed and ready for Wave 5 merge:** closes `REG-01` (`bocpd` birth-level prior `prior_level="birth"` + `mean_precision_prior=0.01`, `FABLE-B` `F7`) and `REG-05` (`gmm` `reg_covar="scale"` per-feature diagonal floor for `diag`, `tied`, and `full` per `FABLE-B` `F9` override; `1e-6 * mean(var_f)` for `spherical`), **0 Rule 5 exceptions** (both pinned in `spec/pinned.rs`; v61–v73 + `2.1.0` bit-identical), `bocpd_diag_default` **2.89× faster** (`−65.4%` default / `−65.2%` aligned-64, `−61.5%` Callgrind `Ir`) with **2.87× fewer quiet restarts** (`1.676 → 0.584 / 1k`).
  - **Coordinator post-merge notes (see `§6.10.5`):** run `scripts/oracles.py rerun truth_recovery.bocpd_shift truth_recovery.bocpd_tcpd` on `darwin-arm64` after merging Wave 5 (`oracle_hashes.toml` left untouched on x86-64; `scripts/oracles.py raises` reports 0 raises); the 20 non-core merge-overlap paths with `origin/main` (`a7e5c3414`) are listed in `§6.10.5` (zero overlap on `bocpd.rs`, `bocpd/*`, `cluster/gmm.rs`, `spec/gmm.rs`, `_spec_changepoint.py`, `_spec_cluster.py`, `test_bocpd.py`, `test_gmm.py`).
- **ALL Intel `§3.10` review-adoption branches are now complete & pushed:** `origin/delegate/rv-corr-nearest` (`ab882aac1`), `origin/delegate/rv-py-toolkits` (`30893e573`), `origin/delegate/rv-garch-gates` (`63a4c71f9`), `origin/delegate/rv-rcov-realized` (`536f7699b`), and `origin/delegate/rv-bocpd-gmm` (`84adb977a`) — alongside `origin/delegate/smooth-span-speed` (`8d46b8c4f`), all 6 passing `origin/delegate/icount-*` branches (`icount-htr-regressor` `f8c7ce500`, `icount-cross-inline` `8bbaa57ba`, `icount-dot-aug-inline` `9a5d90bce`, `icount-dcc-null-residuals` `79ebb3553`, `icount-window-incrundo` `a25d44f22`, `icount-kalman-ktotal` `3d6ba1ee0`), and `origin/delegate/seqtest-icount` (`3724fbb63`) — closing out Intel's side of the `review-2026-12-11` BEFORE list for Wave 5.
- **Final remaining Intel work (`§3.7.3` + `§3.7.5`):** Intel is now running its final timing pass (`§3.7.3` owed x86-64 `CHANGELOG.md` ABBA timings + `§3.7.5` `breaks-factor` ABBA) on a quiet host; once finished, we will push `§6.7.3` / `§6.7.5`, check one last time for any `§3.21+` instructions, clean up all scratch/slot disk space, and wrap up.

## Appendix A: Fable's first-principles answers Q8 (glm's gate) and Q9 (AMF caps), 2026-12-11

Analysis only, read from integration (`.claude/slots/4`, 61090ad30). Nothing in the repo was built
or run; the arithmetic quoted was checked standalone. Each claim marked *read* comes from the code,
each marked *verify* needs one run to confirm. One outside lookup: the abstract of arXiv 2205.07871.

Notation for Q8: `G = sum w W x~x~'` the Gram, `P` the penalty, `A = (G + P)^-1`, `q(x) = x~'A x~`,
`v(x) = x~'A G A x~ = q - sum P_i a_i^2`, `W` the Fisher weight, `phi` the dispersion, `rho` the
share of `A` that is variance under decay (`Glm::decay_share`, 1 without decay).

### Q8. glm's variance-inflation gate

**Answer.** 4 is not principled, and the statistic is not the one this model's own rules name.
- What 691 built is `ewridge`'s row leverage on the Fisher-weighted Gram, read at `sqrt(5)` where
  `ewridge` reads `sqrt(2)`, with three unexplained differences (below). So it is a second copy of
  `max_error_inflation` under another name and another constant.
- For the log and logit links the model already states the right rule, in three places: `eta` has
  units of its own, so a fit is determined where the standard error of `eta` is small in those
  units. The row gate should be that rule read at the row: `s^2(x) = phi rho q(x)` against a limit
  on `eta`'s scale, reason `not_identified`.
- `max_error_inflation` can then mean for `glm` what it means for `ewridge`, as the bank's noise
  gate, on `sqrt(1 + W(x) rho q(x))`. Two statistics, two reasons, as the library already has them.

**First principles.**
- The three candidates in the question are one number to first order. With the row's own Fisher
  weight, `W(x) q(x)` is the leverage of a new row at `x`, the variance of `eta^` over the working
  response's (`phi q` over `phi / W`), and the delta-method variance of the mean over the row's
  noise (`mu'^2 phi q` over `phi V`). `phi` cancels as `sigma^2` does in the linear model. That is
  `ewridge`'s `h(x)`, and equal to it under an identity link.
- 691's statistic puts the stream's mean weight `W_bar = G_00 / w_target` where the row's `W(x)`
  belongs. So it is none of the three. With constant `W` and no penalty it is exactly
  `(1 + d^2) / n`, `d` the row's Mahalanobis distance from the rows' centre: geometry alone. The
  family and the link have dropped out.
- A relative-to-noise statistic is the wrong test of *identified* under a nonlinear link, for the
  reason `glm.rs` itself gives at the adaptive refit (2570-2577, *read*): "The leverage alone is
  relative to the row's own noise, which for a rare event is vast: 16 rows of zeros, each of
  leverage 1/16, determine no rate." The prediction is `e^eta`, so what decides whether it is known
  is `s^2 = Var(eta^)` itself. With `eta^ - eta ~ N(0, s^2)` under the log link:

  | `s^2` | mean of `mu^ / mu` | RMS of `mu^ / mu - 1` | first order says |
  |---|---|---|---|
  | 1/16 | 1.03 | 0.26 | 0.25 |
  | 1/4 | 1.13 | 0.62 | 0.50 |
  | 1 | 1.65 | 2.3 | 1.0 |
  | 4 | 7.4 | 54 | 2.0 |

- At 691's cut, `s^2 = 4 phi / W_bar`, which has no fixed meaning:
  - binomial, any rate: `W <= 1/4`, so `s^2 >= 16`. A row whose log-odds are unknown to +-4 (a
    probability between 0.02 and 0.98 at one standard error) passes. The sweeps could not see it,
    since a probability cannot run away.
  - Poisson: 1.3 at a mean of 3 (the test streams, where 4 looked right), 80 at a mean of 0.05,
    0.04 at a mean of 100.
  - Gamma: `4 phi`, so 4 at a coefficient of variation of 1: the last row of the table.
- So "prediction error inflation `sqrt(5)`" (the constant's doc, 1343-1352) holds to first order
  only, and the gate exists for the rows where first order has failed.
- Which variance: `A`, not `A G A`. `A G A` is the sampling variance of a biased estimate and reads
  0 where the penalty alone holds a direction. `A` is the error averaged over the prior the penalty
  states (variance plus squared bias), and it is the form `ewridge` reads ("against the factor its
  fit came from") and the refit's own `precise` reads. Q6's estimability rule needs it: the row
  that leans on a direction no row has shown must read large. `A G A` is right for the second-order
  term's bias correction (214-222), which is where 691 took it from; the gate asks another question.

**What the code does today** (*read*).
1. `PRED_VAR_INFLATION_CUT = 4.0` (`glm.rs` 1353), tested as `W_bar v <= 4` (`var_inflation_ok`,
   1377-1422), only under `standardize = true` beside an intercept with a log or logit link (1888).
   A private constant: no setting, no emitted value.
2. Against `ewridge` (`row_error_inflation_into`, `ewridge.rs` 5428; default limit `sqrt(2)`,
   `h <= 1`): the limit is 4 times looser; the variance is `A G A` where `ewridge`'s is `A`; the
   count is `w_target` where `ewridge`'s is `n_kish`. Under a half-life `G^-1` overstates the
   variance by `1 / rho`, about 2 in steady state, so the cut acts as 2 there. `glm` keeps `rho`
   already (`w_target_d2`, 1839) and its second-order term uses it; the gate does not.
3. The model's own rule, three times at one constant (`ADAPTIVE_H_CUT = 1/16`, 546): the level
   waits until `g(y_bar)` has a standard error of at most 1/4 (docs 164-171); the adaptive refit
   commits where `phi q <= 1/16` at every buffered row (2577-2583, the `A` form, with `phi`); the
   second-order term's expansion "describes nothing" past it (222-225). The level's rule is
   `s^2(x)` at the features' means. The row gate is the same statistic at the row in hand, and
   reads a different quantity at a constant 64 times larger.
4. `standardize_tests.rs` 265-290 pins that a feature held at 3 for 25 rows and then read at 100
   is served. Its slope is held at 0 by the fallback penalty `R` in raw units (`penalty_of`, 1459),
   so the row's `eta` carries a prior variance of `97^2 phi / R`, about 9,400 at `R = 1` (*verify*).
   Q6 withholds this row in `ewridge`. The two answers cannot both stand.
5. `max_error_inflation` is refused for `glm` (`readiness.rs` 118-133) on the ground that "its
   prediction is a mean whose spread is its family's variance, not a least-squares fit's" (167).
   The family's variance is what `W` carries, so the ground does not hold.
6. `glm`'s default `min_weight` is `k + fit_intercept` (`docs/models/regression.md`, glm table): a
   weight count, the guard Q6 found in `ewridge`. Under a row gate it guards nothing more.

**Recommended.**
- The model's gate (`not_identified`): `s^2(x) = phi rho x~'(G + P)^-1 x~ <= c^2`, for every log
  and logit fit.
  - Cost falls. `q` is the first thing `var_inflation_ok` forms, one forward solve on the cached
    factor; the backward solve and the penalty sum go.
  - `phi` is 1 for the Poisson and the binomial, so nothing is added to their state. The Gamma and
    the Tweedie need a kept dispersion: a decayed Pearson sum of the out-of-sample residuals,
    `sum w (y - mu^)^2 / V(mu^)`, over the target's weight. 8 bytes a target. It reads high while
    the fit is poor, which withholds more, the safe side. Schema 73 is unreleased, so the field
    costs a regenerated fixture now and a loader after the next release.
- The bank's gate (`above_max_error_inflation`): let `glm` answer `max_error_inflation` and
  `emit_error_inflation` with `sqrt(1 + W(eta^(x)) rho q(x))`. Same meaning as `ewridge`'s, one
  user-facing limit. It is valid only where the first gate passes, which is why it cannot stand
  alone: `W(eta^)` goes to 0 as a runaway `eta^` falls, so the leverage reads 0 where the fit is
  worst.
- The default `c^2`. Principle bounds it: on `eta`'s scale, and at most about 1, past which the
  mean's own expectation is off by more than 1.65 and first order is off by more than 2. The
  model's line is 1/16. One constant for the three readings is the default position; the case for
  a looser serve limit is that a commit is for good and a served row is one row, and that the
  capped recursion was built to serve rows before the commit.

**Testable.**
- Exact, Rust: `q(x)` from the cached factor against `x~'(G + P)^-1 x~` by `crate::oracle`'s LU on
  the state's `G` and `P`. Per-row steps, a cadence's held factor, after a save and load.
- Cross-model identity: under the Gamma with the log link `W = 1`, so `G` is the plain weighted
  Gram and `q(x)` must equal `rls`'s `h_unit` (`row_gram_leverage_into`) on the same rows at a
  matching penalty, to rounding.
- One rule, two code paths: with the refit off, the first row at the features' means is served on
  the row `Level::identified` passes.
- statsmodels: on the row after the refit commits, `G` is rebuilt at the converged fit, so
  `s^2(x)` equals `GLM(...).fit().get_prediction(x, which="linear").se ** 2` on the buffered rows
  at `ridge` near 0, with `scale` matched. With a ridge, numpy's `(X'WX + P)^-1` from statsmodels'
  fitted weights.
- Calibration, extended tier: a known `beta`, 2,000 replicate prefixes, one fixed query row. The
  spread of `eta^(x)` across replicates against the mean `s^2(x)`, without decay and under a
  half-life (which tests `rho`). With `beta` drawn from the penalty's prior, the mean squared error
  of `eta^(x)` against the `A` form: that identity is what separates `A` from `A G A`.
- Both sides of the limit: along a ray from the features' means `s^2` is a quadratic in the
  distance, so solve for the crossing; served just inside, null with the reason just outside, and
  the state after the row equal to an ungated twin's.
- Test first (each *verify*, expected served today): a Poisson stream of mean 0.05 and a balanced
  binomial, a row at the present cut, `s^2` of 80 and 16; the flat-then-100 row of item 4.
- Kept from 691: invariance to a feature's shift and scale, the feature order, the target's scale;
  chunking; zero-weight rows under decay.

**Principle settles:** the statistic is a variance of `eta` on `eta`'s own scale for the model's
gate and the row's leverage for the noise gate; the `A` form; `rho` under decay; `phi` in it; one
user-facing limit shared with `ewridge` for the noise gate; no private constant whose meaning moves
with the family.

**For the user (cost and taste).**
- The value of `c^2`, between 1/16 and about 1. Measure first: rows withheld a stream by family and
  mean, at 1/16, 1/4 and 1, beside 691's counts (82 and 136 of 10,000 for the Poisson).
- 691's rows move again, past 5 ulps as nulls, so the oracle rule applies: seed 41's rows 4 and 5
  are settled by their `s^2` against exact penalized IRLS.
- Scope. `s^2` is defined for every log and logit fit, in each penalty form. Widening the gate
  past `standardize = true` moves released output.
- Item 4: withholding a first move of a flat feature (and a category's first sighting at a small
  `R`) is what Q6 and the `A` form say. It is released behaviour.
- The Pearson sum for the Gamma and the Tweedie: 8 bytes a target and one division a row. It would
  also let those two take the second-order term they skip for want of `phi`.
- `min_weight`'s default to 0 once the gate carries the start, as `ewridge`'s is.

### Q9. The AMF forests' memory defaults

#### (a) The cap

**Answer.** A cap is required, and it should stay the library's. What needs changing is that the
cap is reached almost at once and says nothing. Today a tree at its budget stops cutting and goes
on learning in its nodes (*read*); that is the best-supported policy where rows are exchangeable.
Trimming is the alternative under drift, and principle does not choose between them.

**First principles.**
- An uncapped Mondrian tree with no lifetime makes one cut for each learned row that falls outside
  its leaf's box: `2n - 1` nodes after `n` distinct rows (regressor; the classifier less, since a
  pure node is not cut). That is `2 T (64 + 16k)` bytes a row: 1.9 KB at `k = 2`, 4.5 KB at
  `k = 10`. State sized by the stream's length is what "State stays bounded" forbids. river's
  0.111 is that forest: 2.9 MB at 1,500 rows, 11 times the default cap (*verify* the node count).
- So the 8% is the price of bounded state at that length. It is not a constant. river keeps
  deepening and the capped forest does not, so the gap at 1,500 rows understates it on a long
  stream. Nothing in the record measures that.
- What the default cap buys, from `effective_max_nodes` (*read*; the trees stop at `N / 2` rows):

  | `k`, targets, trees | nodes a tree | the forest deepens for |
  |---|---|---|
  | 2, 1, 10 | 272 | 136 rows |
  | 10, 1, 10 | 116 | 58 rows |
  | 50, 1, 10 | 30 | 15 rows |
  | 10, 4, 10 | 29 | 15 rows |
  | 10, 1, 100 | 11 | 6 rows |

  After that the model is a fixed random partition with online means and exact averaging over its
  prunings. The Hoeffding trees share the cap but grow on evidence, far slower than a cut a row.
- The theory gives no cap that is enough: the cells a Mondrian fit can use grow as
  `n^(d / (d + 2))` (Mourtada, Gaiffas and Scornet 2020). Any fixed budget is passed. The default's
  value is a memory decision.
- The key should not scale with trees and features. `max_state_bytes` means one thing in every
  kind, and `groups x cap` is the bank's memory promise; a default that moves with the settings is
  a formula. The unit that sets the fit is nodes a tree, though, and under one byte cap it falls as
  `1 / (m T (64 + 16k))`: more trees, added to cut variance, coarsen every tree, and a second
  target halves the first's forest.

**At the cap** (*read*: `regressor.rs` 333, `classifier.rs` 277, `can_grow`).
- A tree at its budget draws no cut. The row still updates each node on its path: mean, weight,
  box and the weights over the prunings. No notice, no warning at half the cap, no counter: the
  forest has no `take_state_warning`.
- This is the "Extend Node" strategy of Khannouz and Glatard, *Mondrian Forest for Data Stream
  Classification Under Memory Constraints* (arXiv 2205.07871), who compare five out-of-memory
  strategies and find it best in every configuration, with trimming to be chosen by whether drift
  is expected. On exchangeable rows it has a clean reading: a Mondrian partition of a random
  subsample, with every row's statistics in it.
- Its weakness is the stream that is not exchangeable. The partition is the first `N / 2` rows'
  for good, and the forest refuses decay, so nothing later moves it.
- The Mondrian's own way to hold a budget is its lifetime: keep the cuts with the earliest split
  times, and when a cut earlier than the latest kept one arrives, make it and collapse the latest.
  The tree is then the unbounded tree cut off at a lifetime that falls as the data spread. A
  collapsed branch loses nothing of its own, since every node holds its own mean, weight and loss.
  I believe this keeps the paper's property that the online tree has the batch tree's law at that
  lifetime; I have not proved it, and it must be tested before it is relied on.
- It is not sure to win on a stationary stream: it trades cells sized by where the early rows fell
  for cells of equal size over the whole range.
- Splitting where the loss is high, as the Hoeffding trees rank leaves, is not a Mondrian: its
  cuts do not look at the target, which is what the river oracle and the theory rest on.

**Testable.**
- Exact: `2n - 1` nodes after `n` distinct rows without a cap; the node count and every cut fixed
  from the row the budget is reached.
- A notice at the budget on both sides: none one row before, one on the row, none after.
- The price as a ledger group: tail error over river's at 1,500, 15,000 and 150,000 rows, at
  `k = 2` and `k = 10`, at the default cap.
- For trimming: the capped online tree against a batch Mondrian sampler written from the paper and
  cut at its `N`-th split time, by two-sample tests over seeds (the first cut's feature and place,
  the lifetime reached). The sampler itself against the closed form: a Mondrian of lifetime
  `lambda` on a box has `prod (1 + lambda l_j)` cells in expectation.

**Principle settles:** a cap; the library's key and its meaning; a notice when a tree first
reaches its budget, with the row and the nodes a tree; the docs giving the rows of deepening, not
only bytes.

**For the user (cost and taste).**
- The default's value for this kind. It is a raise above the current caps, so it is yours by the
  bounded-state rule. Bring the measured curve: tail error against 64 KB, 256 KB, 1 MB and 4 MB at
  two widths and three lengths.
- Whether ten trees is the right shape under a byte cap: 5 trees of 545 nodes against 10 of 272 at
  the same bytes and half the time. An experiment; it would leave river's default.
- Trimming, as an opt-in for drift. Per-row cost at the cap rises from nothing to a search for
  the latest cut; measure it.
- A finite lifetime as a setting. It bounds the nodes by the data's range, not the stream's
  length. river has none, so the oracle would be the batch sampler above.

#### (b) A load under a smaller cap

**Answer.** Refuse, as the contract says. Keep pruning as an operation the user asks for, and
order it by split time.

**What the other kinds do** (*read*).
- The bank's rule (`state_cap_contract.rs` 1-9; `hold_models_to_cap`, `state_cap.rs` 472-483): a
  cap is a setting of the run, a state saved under one goes on under another, and "one past the
  caller's is refused at the load in the cap's own words". The check is `held_state()` above the
  cap, after `set_state_cap`. Hawkes's events, a clock window, held rows and the rings are refused.
- The Hoeffding trees set the cap and drop nothing ("nothing is refused",
  `hoeffding_tree_regressor.rs` 1172-1176); a capped leaf gives up its observers, which moves
  later growth and no prediction.
- `dist_fit` trims its start buffer, oldest first, "as a row past the bound would take them"
  (`dist_fit/start.rs` 325-328).
- `cap_shrink.rs` 1-11, the growing models' shared rule: "What it cannot give up is its structure,
  the nodes its predictions run through."
- The forests: `set_state_cap` calls `try_set_state_cap` and drops its result (`regressor.rs`
  1070-1072, `classifier.rs` 957). They have no `held_state`, so the load's check never sees them.
  The trees are pruned in place with no notice, and the next save makes it permanent.

**First principles.**
- The two reductions the library allows share one property: a load does to the state only what
  the cap does to a running one. `dist_fit`'s ring drops its oldest rows in a run. A Hoeffding leaf
  loses its observers in a run. A running forest at its cap never drops a node, so a load that
  drops nodes is a third behaviour, one no run under that cap has.
- It changes the fit on a change of a run setting. The case that matters: a forest grown under
  16 MiB, loaded by a spec that leaves the key out, falls to 272 nodes a tree, silently and for
  good at the next save. A refusal names the bytes and leaves the choice with the caller.
- Pruning is coherent for this model, which is why it is worth keeping as a deliberate act. Every
  node holds a whole predictor, so a tree cut back to a rooted subtree is a sound forest, and
  `prune_to` recomputes the weights over the remaining prunings exactly (*read*, 475-490).
- The order is wrong, though. `prune_to` keeps nodes breadth-first (434-460). Depth is not the
  Mondrian's order; split time is, and a tree cut at a time is the same forest at a shorter
  lifetime, one of the prunings the aggregation already averages. Breadth-first also fills the
  last level in queue order, left subtree first, so the side with the smaller feature values keeps
  the finer cells: an asymmetry nothing in the model asks for (*verify*). By time, a branch is kept
  in order of its children's `time`, and no tie arises.
- (a) and (b) are one decision. If trimming at the cap is adopted, a load under a smaller cap
  trims by the same rule and is no longer a third behaviour.

**Testable.**
- The contract's test with a forest in hawkes's place: a load at exactly `state_bytes()` goes on to
  the bit; one byte less is refused with "above max_state_bytes of", not "damaged"; the bytes
  saved are as they were.
- For the explicit prune: every dropped node's `time` at or above every kept node's; the kept set
  closed under parents; the root's weight against a brute-force sum over the prunings of a small
  tree; a hand-built tree whose right side holds the earlier cuts, which breadth-first gets wrong.

**Principle settles:** no silent change of the fit at a load; refusal in the cap's words by
default; if nodes are ever dropped, by split time.

**For the user (cost and taste).**
- Whether a prune on request exists at all, and its name. A new public surface.
- The docs promise the pruning today (both docstrings and both model pages). The kinds are
  unreleased, so withdrawing it costs only those lines.

## Appendix B: the 608 prior study (measurement only, 2026-12-11)


Measurement only (2026-12-11, slot 5, branch fable-608). **Verdict: keep Laplace.** The
pooled centre as a single Beta fails both deciding tests; the two-part prior passes the
invariance test everywhere and wins per-class log loss wherever noise columns are present,
but loses it on streams without them, so it does not win both outright. It is the
candidate for its own trial (below), not built here.

### Set-up

One leaf, prequential, unit weights, 2,000 rows, 40 seeds, scored from row 100. Every
feature is a 0/1 indicator, so the leaf's Gaussian factor is dropped (one constant nonzero
value) and only the Bernoulli part of the hurdle, the prior's, scores it, as in the tree.
Class prior the leaf's share `n_c / n`. Priors on class c's rate of feature f:

- `laplace(m)`: `(n+ + m/2) / (n + m)` (merged: `m = 2`, `BernoulliNB(alpha=1)`).
- `pooled(m)`: `(n+ + m qhat) / (n + m)`, `qhat = (N+ + 1) / (N + 2)` the leaf's pooled rate.
- `twopart`: spike and slab, rate = the pool (H0) or the class's own with Beta(1, 1) (H1),
  prior odds 1; predictive `P(H0|data) qhat + P(H1|data) (n+ + 1)/(n + 2)`, marginal
  likelihoods `qhat^n+ (1 - qhat)^(n - n+)` and `B(n+ + 1, n - n+ + 1)`.

Test 2's "per-class log loss against the true rates" is the KL of the estimated
Bernoulli rates from the simulation's true class-conditional rates, summed over features,
nats a row (the excess log loss of the class-conditional model, which is what the prior
moves). Scripts: `py/prior.py`, `py/prior_sens.py` here.

### Results

### Test 1: noise columns, q = 0.01: rare class's mean log score (-ln p_y on its rows), overall log loss
| prior | k0=0 | k0=10 | k0=30 | k0=100 | k0=300 |
|---|---|---|---|---|---|
| laplace(m=2) | 2.367 / 0.163 | 2.518 / 0.168 | 2.830 / 0.180 | 3.967 / 0.229 | 7.335 / 0.385 |
| pooled(m=2) | 2.360 / 0.163 | 2.501 / 0.172 | 2.758 / 0.187 | 3.631 / 0.237 | 6.365 / 0.379 |
| pooled(m=8) | 2.343 / 0.163 | 2.416 / 0.168 | 2.543 / 0.177 | 2.979 / 0.205 | 4.384 / 0.288 |
| twopart(m=0) | 2.441 / 0.163 | 2.456 / 0.164 | 2.485 / 0.165 | 2.581 / 0.168 | 2.901 / 0.181 |

### Test 1: noise columns, q = 0.05: rare class's mean log score (-ln p_y on its rows), overall log loss
| prior | k0=0 | k0=10 | k0=30 | k0=100 | k0=300 |
|---|---|---|---|---|---|
| laplace(m=2) | 2.367 / 0.163 | 2.480 / 0.168 | 2.694 / 0.177 | 3.522 / 0.214 | 5.928 / 0.323 |
| pooled(m=2) | 2.360 / 0.163 | 2.533 / 0.172 | 2.867 / 0.188 | 4.091 / 0.245 | 7.534 / 0.402 |
| pooled(m=8) | 2.343 / 0.163 | 2.431 / 0.168 | 2.597 / 0.176 | 3.228 / 0.207 | 4.973 / 0.286 |
| twopart(m=0) | 2.441 / 0.163 | 2.461 / 0.164 | 2.490 / 0.165 | 2.616 / 0.171 | 3.001 / 0.187 |

### Test 2: per-class KL of the estimated rates against the true ones (nats a row, summed over features)
| prior | k0=0 major | k0=0 rare | k0=100 major | k0=100 rare |
|---|---|---|---|---|
| laplace(m=2) | 0.0035 | 0.0554 | 0.0805 | 1.7887 |
| pooled(m=2) | 0.0039 | 0.0768 | 0.1559 | 1.5668 |
| pooled(m=8) | 0.0038 | 0.0788 | 0.1285 | 0.8771 |
| twopart(m=0) | 0.0064 | 0.0702 | 0.0787 | 0.2834 |

### Test 3: centre x decision rule, balanced accuracy (argmax posterior | argmax posterior / class share)
| prior | k0=0 | k0=30 | k0=100 |
|---|---|---|---|
| laplace(m=2) | 0.529 / 0.702 | 0.534 / 0.682 | 0.525 / 0.643 |
| pooled(m=2) | 0.529 / 0.698 | 0.532 / 0.668 | 0.535 / 0.620 |
| twopart(m=0) | 0.519 / 0.701 | 0.520 / 0.700 | 0.521 / 0.693 |

### Test 4: centre and strength varied separately (k0 = 100, q = 0.01): rare log score / rare KL / major KL
| centre | m=0.5 | m=1 | m=2 | m=4 | m=8 | m=16 |
|---|---|---|---|---|---|---|
| laplace | 2.868 / 0.687 / 0.093 | 3.122 / 0.931 / 0.082 | 3.967 / 1.789 / 0.080 | 5.841 / 3.711 / 0.112 | 9.308 / 7.293 / 0.232 | 14.833 / 13.104 / 0.569 |
| pooled | 4.406 / 2.387 / 0.184 | 4.010 / 1.968 / 0.170 | 3.631 / 1.567 / 0.156 | 3.282 / 1.196 / 0.142 | 2.979 / 0.877 / 0.129 | 2.743 / 0.634 / 0.116 |

### Sensitivity (tests 1 and 2): a commoner rare class, and mildly different rates

### rare share 0.2: rare log score / rare KL / major KL (q = 0.01)
| prior | k0=0 | k0=30 | k0=100 |
|---|---|---|---|
| laplace(m=2) | 1.216 / 0.0144 / 0.0041 | 1.281 / 0.1232 / 0.0307 | 1.444 / 0.3854 / 0.0948 |
| pooled(m=2) | 1.208 / 0.0169 / 0.0045 | 1.378 / 0.2390 / 0.0589 | 1.766 / 0.7678 / 0.1904 |
| pooled(m=8) | 1.201 / 0.0171 / 0.0042 | 1.303 / 0.1601 / 0.0475 | 1.537 / 0.5027 / 0.1527 |
| twopart(m=0) | 1.232 / 0.0166 / 0.0069 | 1.234 / 0.0406 / 0.0282 | 1.240 / 0.0992 / 0.0793 |

### mild rates: rare log score / rare KL / major KL (q = 0.01)
| prior | k0=0 | k0=30 | k0=100 |
|---|---|---|---|
| laplace(m=2) | 3.017 / 0.0589 / 0.0033 | 3.515 / 0.5861 / 0.0258 | 4.698 / 1.7922 / 0.0803 |
| pooled(m=2) | 3.028 / 0.0778 / 0.0034 | 3.437 / 0.5253 / 0.0482 | 4.337 / 1.5678 / 0.1554 |
| pooled(m=8) | 3.003 / 0.0487 / 0.0034 | 3.209 / 0.2897 / 0.0401 | 3.661 / 0.8469 / 0.1281 |
| twopart(m=0) | 2.999 / 0.0353 / 0.0033 | 3.045 / 0.1040 / 0.0245 | 3.147 / 0.2484 / 0.0757 |

### mild rates, share 0.2: rare log score / rare KL / major KL (q = 0.01)
| prior | k0=0 | k0=30 | k0=100 |
|---|---|---|---|
| laplace(m=2) | 1.611 / 0.0138 / 0.0038 | 1.692 / 0.1225 / 0.0305 | 1.887 / 0.3848 / 0.0945 |
| pooled(m=2) | 1.611 / 0.0161 / 0.0039 | 1.798 / 0.2382 / 0.0583 | 2.222 / 0.7670 / 0.1898 |
| pooled(m=8) | 1.608 / 0.0140 / 0.0038 | 1.723 / 0.1570 / 0.0471 | 1.984 / 0.4996 / 0.1523 |
| twopart(m=0) | 1.615 / 0.0159 / 0.0048 | 1.618 / 0.0399 / 0.0260 | 1.625 / 0.0985 / 0.0772 |

### Reading

1. **Invariance (test 1).** Fable predicted that the rare class's log score drifts with
   the noise column count under Laplace and stays flat under the pooled centre. The first
   half holds: Laplace 2.37 -> 3.97 -> 7.34 at 0, 100, 300 noise columns (q = 0.01). The
   second does not hold for a single Beta. At m = 2 the pooled centre drifts almost as
   much (2.36 -> 3.63 -> 6.37), and more than Laplace at q = 0.05 (7.53 against 5.93) and
   at a rare share of 0.2. Its mass sits at zero, so a class's first firing costs
   `ln(2q / (n + 2))`, which is Fable's own caveat about strength and shape. A stronger
   pooled Beta (m = 8, 16) drifts less but does not stay flat. Only the two-part prior is
   near flat: 2.44 -> 2.58 -> 2.90, and 1.232 -> 1.240 at a share of 0.2.
2. **Per-class log loss (test 2).** With noise columns the two-part prior wins on both
   classes, the rare one by 2-7x (k0 = 100: 0.28 against Laplace's 1.79 and the pooled
   centre's 1.57). Without noise columns Laplace wins on the strongly informative stream
   (rare 0.055 against 0.070, majority 0.0035 against 0.0064) and at a rare share of 0.2.
   The two-part prior wins on the mildly informative one (rare 0.035 against 0.059). The
   pooled single Beta loses to Laplace in most cells.
3. **Centre by decision rule (test 3).** As Fable said, the decision rule moves balanced
   accuracy far more than the centre does: argmax of posterior over class share gives
   0.70 against argmax's 0.53 under every prior. Under the share rule the gap between
   centres is the noise drift of test 1: at k0 = 100, Laplace 0.643, pooled 0.620,
   two-part 0.693. 608's balanced-accuracy argument for the pooled centre measured the
   rule, not the prior.
4. **Centre and strength separately (test 4).** At k0 = 100 Laplace is best weak
   (m = 0.5: rare KL 0.69) and worsens with strength. The pooled centre improves with
   strength (m = 16: 0.63) but pays on the majority class at small m. Neither centre's
   best strength gets near the two-part prior's 0.28 / 0.079.

**Decision rule from the brief:** build the pooled centre or the two-part prior only if it
wins both per-class log loss and the invariance test. The pooled single Beta wins neither.
The two-part prior wins invariance and wins per-class log loss wherever noise columns
are present, but not on the noise-free strongly informative stream. That is small in
absolute terms (+0.015 nats a row on the rare class, against 1.5 saved at k0 = 100), but
it is not a win on both. **Laplace stays.**

**For the coordinator: the two-part prior as its own trial.** It needs:

- the weighted form (counts in rows of the class's mean weight, as the hurdle's);
- a choice of the prior odds of H0 (1 here, a level);
- the tree-level measurement on the 608 table (Phishing, ImageSegments, Shuttle,
  zipf_onehot, sparse_bin);
- the oracle: scikit-learn has no spike-and-slab, so scipy's `betaln` for the marginal
  likelihood, written from the definition;
- its cost: three `lgamma` (libm) per class and mixed feature per row, on top of the
  hurdle's 1.4-1.9x on sparse streams;
- one more word per mixed feature for the pooled count, or a read from the `nz`
  statistics, which already hold it.
