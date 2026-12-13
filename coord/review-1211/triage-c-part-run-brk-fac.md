# TRIAGE-C part: RUN-01..06, RUN-08..10, BRK-01..05, FAC-01..07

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
