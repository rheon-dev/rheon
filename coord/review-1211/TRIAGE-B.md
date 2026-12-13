# Triage B: STR, BANK, TIME, TS, VOL, REG, TREE, WIN (+ RUN-02/04/06/08/09/10, patterns C/D/E)

Review: `rheon/docs/review-2026-12-11` (REVIEW-2026-12-11.md, -RUNS, -UPDATE, -EXTENSION). Checked against
`rheon/main` = 2e11f3983 by reading the cited code (git grep/show); nothing built or run. The extension
record already ran every scripted finding at 2e11f39 = main: **no finding in these areas is fixed;
TREE-06, TREE-07 and TREE-09 are fixed in part; BANK-04 is wider.** Paths below are main's.

In flight: `integration` 6f4b9bb49 (PLAN 608 pool lean + calibration, PLAN 596) touches
`ensemble.rs`, `ensemble/bagging.rs`, `ensemble/boosting.rs`, `ensemble/pool_calibrator.rs`,
`hoeffding_tree_classifier.rs` (adds `predict_pair_into` only; split code untouched). Overlaps:
TREE-01/04/05 (same file, different functions: merge after integration lands), TREE-11 (boosting
votes feed the new pool and its calibrator), TREE-13 (bagging.rs). glm-gate-fable: no overlap.

**Rule 5 note.** v73 fixtures exist for almost every model here (bocpd, corrchange_sequential*,
bandit*, dcc*, dist_fit*, ew_cov*, ar*, kalman ...). Any output-moving change on a path a v73 case
exercises breaks "continue to the bit" and needs a rule-5 exception (the user's), unless the new
behaviour is a config value the v73 loader pins to the old one (`#[serde(default)]` = old). Where
that pin is available it is named ("pin"); where it is not, "exc?" means: check whether a v73 case
reaches the path; if it does, the exception is the user's. Schema 74 is unreleased: new fields
fold into 74 with a fixture regen.

## Summary table

| id | title | sev | class | release | moves | size |
|---|---|---|---|---|---|---|
| STR-01 | grid ranked on unequal memories | High | PRINCIPLE | BEFORE | sel/avg on h-grids; +state 74 | M |
| STR-02 | `average_eta=1` ignores evidence | Med/High | PRINCIPLE | BEFORE (with 01) | avg | S |
| STR-03 | `__selected` null while others predict | Med | BUG | BEFORE | fills nulls | S |
| STR-04 (+RUN-02) | warm-up `sigma` too wide | Med | PRINCIPLE | BEFORE (with EWR-01) | sigma/zscore/drift early | M |
| STR-05 | spec tests read raw resid; level under decay | Low | DOC (+code AFTER) | BEFORE (doc) | none (doc) | S |
| BANK-01 | auto Gram threads count tasks not work | Med | PERF | AFTER | none (bit-id) | S |
| BANK-02 | ridge grid re-pools subsets | Med | PERF | AFTER | none (bit-id) | M |
| BANK-03 | 100k-row default chunk at any width | Med | TASTE-COST | AFTER (user) | `coef` rows w/o cadence | S |
| BANK-04 | written default refused; half-pinned defaults | Low (enabler) | BUG + TASTE-COST | BEFORE | load accept; pin | M |
| BANK-05 | FNV per byte on text keys | Low | PERF | AFTER | none | S |
| TIME-01 | snapshot windows evict by subtraction | Med/Low | TASTE-COST | AFTER | all windowed, rounding | L |
| TIME-02 (=REG-04) | `sup_inflation` 400-pt quadrature | Low-Med | BUG | BEFORE | fewer flags small alpha | S |
| RUN-04 | sequential corrchange 4-5x liberal | Med | BUG (cause unknown) | BEFORE | flags | M |
| TIME-03 | KS p-value under serial dependence | Low | DOC (+PRINCIPLE AFTER) | BEFORE (doc) | none (doc) | S |
| TIME-04 | KS re-sorts each row | Low | PERF | AFTER | none | S |
| TS-01 (+RUN-10) | kalman drift `q·D²` on irregular clocks | High | PRINCIPLE | BEFORE | all kalman under coef_half_life; exc | M |
| TS-02 | AIC at small Kish n | Med | PRINCIPLE | BEFORE if Fable in time, else AFTER | order at small n | S |
| TS-03 | smoother walks L slots | Med | PERF | AFTER | rounding; layout | M |
| TS-04 | horizons copy P per horizon | Low | PERF | AFTER | rounding | S |
| TS-05 | holt header formula stale | Low | DOC | BEFORE | none | S |
| VOL-01 | rcov bandwidth from noisy sparse IV | High (noise>=1e-3) | BUG | BEFORE | auto-band kernel | S |
| VOL-02 | GARCH start gates assume Gaussian kurtosis | Med | PRINCIPLE (+DOC) | BEFORE if Fable; doc BEFORE | starts on heavy tails | S |
| RUN-06 | `garch(dist="t")` unstarted series 20x cost | Med | PERF | AFTER (profile) | none | M |
| VOL-03 | BNS jump stat bias 1.28/sqrt(W) | Med | PRINCIPLE (light) | BEFORE if Fable | `bns` in windows | S |
| VOL-04 | GARCH step allocates | Med | PERF | AFTER | none | S |
| VOL-05 | Bessel K CF2 slow near 2 | Low | PERF | AFTER | last bits | S |
| VOL-06 | dcc Engle targeting, not cDCC | Low | PRINCIPLE | AFTER | model | M |
| REG-01 | bocpd blind once level travels | High | PRINCIPLE | BEFORE | bocpd at default; pin (κ0 stored) | S |
| REG-02 | Page-Hinkley default has ~no power | High | PRINCIPLE | BEFORE (needs BANK-04 pin) | flags | M |
| REG-03 | drift defaults at unequal FA rates | Med | TASTE-COST | BEFORE (at least doc) | flags (cusum, kswin) | S |
| REG-05 | gmm `reg_covar` absolute + identifiability | Med | PRINCIPLE (light) | BEFORE | gmm; pin | S-M |
| REG-06 | gmm allocs/refactor per row | Med | PERF | AFTER | none | S |
| TREE-01 | tie rule splits pure noise | High | BUG | BEFORE (with TREE-04) | classifier >3.2k rows/leaf | S |
| TREE-02 | bandit `alpha` in reward units | High (closed loop) | PRINCIPLE | BEFORE | bandit; pin | M |
| TREE-03 | regressor radius 0.25 absolute | High (small feats) | PRINCIPLE (light) | BEFORE | tree regressor; pin | M |
| TREE-04 | null test at Hoeffding radius; Gini range | Med | PRINCIPLE | BEFORE (with 01) | classifier | S-M |
| TREE-05 | thresholds on min-max grid | Med | PRINCIPLE (light) | AFTER, or ride with 01/04 | classifier | S |
| TREE-06 | HAT/ARF lack 3 rules (core-only) | Med | BUG | AFTER | core-only | S |
| TREE-07 | grace_period raw weight (rest) | Med | BUG | AFTER | sgt (core), river mode by design | S |
| TREE-08 (+RUN-09) | HST score scale, doc formula, limits (0,1) | Med | DOC + TASTE-COST | BEFORE (doc + warning) | doc; warning | S |
| TREE-09 | AMF first-come truncation (rest) | Med | PRINCIPLE | AFTER | amf | M |
| TREE-10 | discounted LinUCB width | Low-Med | PRINCIPLE | BEFORE with TREE-02 | bandit under decay; pin | S |
| TREE-11 | boosting vote weight (core-only) | Low | PRINCIPLE | AFTER (after 6f4b9bb49) | core-only | S |
| TREE-12 | SGT level text + weight sum (core-only) | Low | DOC + BUG | AFTER | core-only | S |
| TREE-13 | HAT/bagging per-row allocs (core-only) | Low | PERF | AFTER (after 6f4b9bb49) | none | S |
| WIN-01 | `ewm_quantile` not translation-equivariant | High | DOC + PRINCIPLE | BEFORE (doc; code if Fable) | quantile; pin anchor=0 | S/M |
| WIN-02 | z-score recipe includes the row | Med | DOC | BEFORE | doc/VALIDATION §6 | S |
| WIN-03 (+RUN-08) | backward ewm_mean is not the held path's average | Med | DOC (+feature AFTER) | BEFORE (doc) | none | S |

## Patterns C, D, E (as they touch these areas)

- **C, decay and irregular clocks:** TS-01/RUN-10, WIN-03/RUN-08, TREE-10. Pattern-level test worth
  adding once: "information kept across a gap D is 2^(-D/h)" as a contract test across the
  coefficient models, `rls` as reference (would have caught TS-01 and RUN-10).
- **D, tests whose stated level is not their level:** STR-05, TIME-02/REG-04/RUN-04, TIME-03,
  REG-03, VOL-02, VOL-03, TREE-01, TREE-12. Pattern-level fix: every emitted test/flag gets a null
  simulation at its default that asserts the realised level within a stated band (one table, like
  `oracles.toml`), on iid AND on the persistent/heavy-tailed case the docs name.
- **E, selection over a grid:** STR-01/02/03, one batch (B3).

## Entries

### STR-01: `emit_selected` ranks slots on errors over different memories
- High; run (v2), stands at 2e11f39 (extension: identical, 41% of rows on `@h25`).
- Now: `crates/rheon-polars/src/stream.rs:5069-5121` (per-instance fold at own `lam`);
  `bank/assembly.rs:472-500` (argmin `sigma`); `docs/DIAGNOSTICS.md:636-640`. No in-flight overlap.
- Class PRINCIPLE: the mechanism (paired comparison on a common memory) is clear; the default
  scoring memory (geometric mean of grid vs longest) is a model-behaviour choice for Fable.
- Release BEFORE: the documented use (switching stream) is worse than fixing the best slot
  (+166 vs -137 with a common memory).
- Moves `selected_<t>`, `pred_<t>__selected`, `pred_<t>__averaged` on half-life grids only. Layout:
  one f64 per slot + one weight per stream (fold into 74). v73: new score has no history; pin by a
  spec field defaulting to "own" for v73 states, else exc?. M.
- Fix: per-slot EW mean of squared residuals folded at one spec-wide `select_half_life`, rank on it.
  Test: stationary stream, selected MSE within noise of best fixed slot; switching stream beats
  best fixed; oracle = numpy argmin of an EW mean over the emitted per-slot `pred@h` columns
  (definition by hand; no library computes it). Both sides: grid of one half-life unchanged.

### STR-02: `average_eta = 1` ignores evidence
- Med alone, High with STR-01; run, stands. `spec.rs:3766-3767` (default 1.0); `assembly.rs:407-470`.
- PRINCIPLE (Fable, with STR-01): `eta = W_score/2 = h_score/(2 ln 2)`.
- BEFORE with STR-01 (default average worse than hard selection: 233 vs 194). Without STR-01 the
  W/2 rule does not help; do not ship alone.
- Moves `pred__averaged` at default. No state. `average_eta` is stream-level, re-read at load:
  v73 continuation moves unless BANK-04's pin lands first. S.
- Test: excess over best fixed slot <= 0 on stationary stream (12 seeds), oracle numpy DMA weights
  (Raftery-Karny-Ettler form by hand); explicit `average_eta` still honoured.

### STR-03: `pred_<t>__selected` null while other slots predict
- Med; run (2,768 of 4,890 rows null under `min_weight=100`), stands. `assembly.rs:487`
  (`s.is_finite()` only) then `:494` drops the row.
- BUG: require `prd(...).is_finite()` in the same test as the averaging loop (`:432`).
- BEFORE: null where a servable prediction exists; how-to `choose-among-a-grid-online.md:19` says
  "ready to serve immediately on every row".
- Moves: fills nulls only; `selected_<t>` follows the gated leader. No state; v73 grid fixtures
  with a gated slot would gain values: exc? (likely none). S.
- Test: grid with `min_weight` above the short slot's settled weight (`h/ln2`) and one below it:
  above, selected == argmin over predicting slots on every row any slot predicts; below, unchanged.

### STR-04 (+RUN-02): warm-up `sigma` is the plain mean of inflated early errors
- Med; run (median 1.41/1.16/1.06 at rows 100/300/1000, k=10), stands. Fold `stream.rs:5069-5121`;
  `stream/model_cfgs.rs:2178` (`read_floor`); `rheon-core/src/breaks.rs` (recursive residual;
  `studentized` now a normal score, spread still kept). RUN-02: same fold feeds `sigma` whatever
  the gates, `sigma_y` emitted while `pred_y` null.
- PRINCIPLE: same quantity as EWR-01 (other triage area); Fable should answer both at once:
  fold `e²/(1+h_t)` and report `sqrt(mean(1+h_t))`, or the O(1) mean-inflation form
  `1+p/(n-p-1)` from `n=p+2`. Keeps task 278 (gates move no diagnostic).
- BEFORE if EWR-01 is adopted (they share the code path); else AFTER.
- Moves `sigma`, `zscore`, drift scale, conformal, STR-01 ranking during warm-up; converge after.
  No state; per-row arithmetic change: v73 ewridge cases continuing mid-warm-up: exc? M.
- Test: k=3/10/30, `half_life=inf` and 200: median sigma/true in [0.97,1.03] from row 100; zscore sd
  ~1; oracle: statsmodels `recursive_olsresiduals` for the recursive residual (no decay case).

### STR-05: spec tests read raw residual; level under decay with persistent features
- Low; run (9.3-11.5% at nominal 5%, phi 0.95), stands. `checks.rs:1295` (`s.update(row.xs,
  row.preds[slot], e, ..)`, `e` raw); `docs/DIAGNOSTICS.md:113` says Ljung-Box, BP, RESET consume
  `v_t`. New: under a clock horizon `ljung_box` is now null with a notice.
- DOC: DIAGNOSTICS:113 misstates which residual; and the level note omits persistence under decay.
- BEFORE (doc): strike LB/BP/RESET from :113's list (or say "raw residual"), add: level holds for
  independent residuals; a short-memory fit on persistent features reads up to ~2.4x nominal with
  negative `rho_1`. Code (feed `rec`; centred `rho_l`) AFTER, Fable.
- No outputs. S. Test: `tests/test_no_plan_references.py` clean; doc test if any pins the sentence.

### BANK-01: auto Gram threads count tasks, not work
- Med; run in part (mechanism; time lost not measurable on the loaded box), stands.
  `bank.rs:1068` (`gram_share(work.len(), ..)`), `pool.rs:117`.
- PERF: `T_eff = ceil(sum w / max w)`, `w = rows*instances*(k+1)^2`. Up to ~3x on a wide spec beside
  narrow tasks (project's own single-spec speed-ups). Bit-identical.
- AFTER: time only. Measure a mixed bank (k=800/2000 beside 20/500 narrow groups) on arm64 + x86.
  S. Test: equal tasks keep today's share (pools 4/14/64); mixed bank gets full pool.

### BANK-02: ridge grid in `gram.solve_subsets` re-pools per ridge
- Med; read + numpy model (2-19x), stands. `python/rheon/gram.py:3106`, `:3131`;
  `rheon-polars/src/gramfit.rs` (`Ridge { ridge: f64 }`).
- PERF: pass the grid natively, pool once. Bit-identical. AFTER. M (gramfit.rs, rheon-py binding,
  gram.py). Test: grid results bit-equal to per-value calls.

### BANK-03: default chunk 100,000 rows at every width
- Med; run: peak 1.4 GiB at 500 cols, 2.9 GiB at 1,000; 10k-row chunk cuts 2.2x / 1.9x (Polars'
  read-ahead floor). Stands. `runner.rs:433`; `python/rheon/polars/_bank.py`; how-to set-the-chunk-size.
- TASTE-COST (user): (a) keep 100k, document the width cost; (b) `rows = clamp(64 MiB/(8*cols),
  10k, 100k)`: same below ~80 cols; moves which rows carry `coef` without a cadence (predictions
  and state chunk-invariant). Not a correctness issue.
- AFTER unless the user wants (b) in this release. S.

### BANK-04: a written-out default is a different spec at load; defaults half-pinned
- Low; run (refused for `ridge=1e-6`, `min_settled_frac=0.0`, `drift_delta=0.5`,
  `resid_autocorr_lag=1`, `average_eta=1.0`; at 2e11f39 also `nb_prior_odds=1.0`,
  `leaf_conformal_window_rows=1000`). `spec.rs:3224` (`fill_defaults`, four hand-picked), load
  comparison in `bank.rs`, `defaults.rs` (`resolved_defaults`), ewridge ridge literal in
  `stream.rs`/`stream/build.rs`/`stream/model_cfgs.rs`.
- BUG (equivalent spec refused; the careful pre-upgrade pin is exactly what fails) + TASTE-COST
  (pin all stream-level defaults in the state vs notice-only).
- BEFORE, and early: this release is about to change defaults (STR-02, REG-02/03, maybe others).
  Pin-all (write resolved stream defaults into the saved spec; v73 loader fills 2.1.0's values) is
  also what lets those default changes keep v73 continuation without exceptions.
- Moves: no outputs; load accepts more. Layout: saved spec gains resolved values (fold into 74). M.
- Test: for every default in `resolved_defaults`, save at default, load with it spelled out:
  accepted, outputs bit-equal; a different value: refused. v73 state + changed code default
  continues under 2.1.0's value.

### BANK-05: text group keys hashed byte-at-a-time
- Low; derived, stands (`bank.rs:236` `fnv1a`). PERF, ~10-15 ns/row on grouped narrow banks.
  AFTER. S. Keep FNV for the persisted session hash; keep `integer_group_keys_match_the_string_cast`.

### TIME-01: snapshot windows evict by subtraction
- Med, Low on ordinary data; run on `ew_cov` (rel. err 1.9e-3 at window sd 1e-4 after 1e6 rows;
  0.0 at 1e-5). Stands. `rheon-core/src/window.rs:2028` (`truncated_parts`), `:1674`, `:2504`.
- TASTE-COST (user): merge-based windows (as `window_moments.rs` already does): L, schema bump for 8
  models, every windowed output moves at rounding, goldens move; v73 window cases need a loader
  or exception. Bad regime needs a quiet window 4+ orders below its history under `half_life=inf`.
- AFTER. Optional BEFORE line in the how-to (`forget-rows-past-a-window.md`) that `half_life=inf`
  with a short window loses digits as the stream grows. L.

### TIME-02 (= REG-04): `sup_inflation`'s 400-point quadrature
- Low-Med; run in part: real at the default Bonferroni split (pair level 2.6e-4 at 20 features), but
  1.0-1.3x nominal at the dof in use (7-18); the exact inflation removed 0/18, 5/53, 3/74 false
  alarms. Silent `hi < 1e3` cap. `rheon-core/src/boundary.rs:292`, `:344-359`; caller
  `corrchange.rs:989`.
- BUG: exact series `4 sum (-1)^k P(T_nu > (2k+1)c)` via `special::student_t_sf`; refuse or NaN in
  place of the cap.
- BEFORE (S, local, no state: inflation recomputed on load) together with RUN-04.
- Moves: fewer flags only where alpha/pairs < ~1e-3 and nu < ~30. v73 `corrchange_sequential*`:
  exc? if their dof/level sit in that region.
- Test: inflation vs scipy (`scipy.stats.t.sf` series, and `scipy.integrate.quad` over the gamma
  mixture) to 1e-10 relative at alpha 0.05..1e-8, nu 1.5..200; `student_t_sf` far tail vs scipy to
  1e-12 relative down to 1e-15.

### RUN-04: sequential `corrchange` 4-5x too liberal at small pair levels
- Med; run (t(4), 40 rows history: 5.04x nominal; Gaussian, 12 rows: 4.69x; default 20-feature spec
  flags 13-20% of unchanged t(4) streams vs stated 5%). Cause not isolated; look at
  `corrchange.rs:2020` (`scale_dof`) and the inflation's gamma=0 approximation.
- BUG (stated level not held); diagnosis first (worker), then Fable if the fix is a modelling choice.
- BEFORE: wrong flag rate at the default spec. M. Moves flags; v73 corrchange_sequential: exc?.
- Test: null Monte Carlo (Gaussian and t(4), histories 12/40/250) realised FWER within 1.3x nominal
  at the default spec; oracle: Monte Carlo of the definition (numpy).

### TIME-03: KS p-value exact only for independent rows
- Low; run (12/28/70/95% below 0.05 at AR 0.3/0.6/0.9/0.98; statistic = scipy to 2e-15). Stands.
  `docs/DIAGNOSTICS.md:603-605` says "the p-value is exact at every pair of sizes" with no
  independence caveat (how-to and builder have it).
- DOC BEFORE: carry the independence caveat and the AR(1) figures into DIAGNOSTICS. Effective-size p
  (`n(1-r)/(1+r)` on the indicator at the pooled median) is PRINCIPLE, AFTER (new output). S.

### TIME-04: KS read re-sorts both samples per row
- Low; read, stands (`health_ks.rs:676-677`). PERF; incremental sorted samples, bit-identical. AFTER. S.

### TS-01 (+RUN-10): kalman drift `q·D²` is a half-life only at regular spacing
- High, bounded by `gap_cap`; run (keeps 0.74/0.10/0.03 across gaps 5/25/50 at h=50; 29x `rls`'s
  excess after a gap of 200). RUN-10: a run of null targets has no cap (0.097 vs `rls` 0.697 over 25).
  Stands; the new smoother (SSP-05) inherits it. `kalman.rs:890` (`gap_noise`), `:1720` (`q_into`),
  `:2347` (`add_process_noise`); `kalman/horizons.rs`; promise at `python/rheon/_spec_kalman.py:71-79`
  ("the half-life is the same whether rows come every unit or every hundredth ...") is false on an
  irregular stream.
- PRINCIPLE (Fable high): discount form `P <- F P F`, `F = diag(2^(D/(2h_i)))`, capped at the prior
  `p0`; user `q` as a random walk `q·D`; reverting slots exact AR form. Reopens task 150 / 211.
- BEFORE: wrong results on any session gap or patchy target in ordinary use; and the docstring
  misstates (doc-only fallback if the code fix slips).
- Moves every kalman output under `coef_half_life` (transient even at regular spacing); smoother
  and horizons follow. Definition change of stored `P`: v73 kalman cases need a rule-5 exception
  (user's). M.
- Test: one gap D in a dense stream keeps `2^(-D/h)` of information (both sides: D=0.1h..5h), equal
  to EW-RLS to 1e-12 at every spacing; null-target run same as clock gap; oracle: `rls` in-library
  is not independent enough, use statsmodels `MLEModel`/`KalmanFilter` with the discounted `P` by
  hand, or faer-based numpy EW-WLS.

### TS-02: `ar` / `vector_ar` order by large-sample AIC at small Kish n
- Med at most; run for `ar` (aic 0.176/0.078/0.029 vs AICc 0.127/0.059/0.024; `bic` 0.050 at h=20).
  Stands. `ar.rs:603`; `vector_ar/fit.rs:376`. `select` has no default (opt-in).
- PRINCIPLE (Fable): add `"aicc"` (Hurvich-Tsai; Bedrick-Tsai for VAR) and make the docs recommend it
  or `bic` under a half-life; or make `aic` mean AICc (equal in the limit).
- BEFORE if Fable answers in time (S, no state, order re-chosen each solve); else AFTER.
- Moves: order at small Kish n where `select="aic"`; v73 `ar_select`: exc? if it uses `aic` at small n.
- Test: AICc value vs statsmodels `AutoReg(...).aicc`-style formula by hand at unit weights; excess
  error lower than AIC at h=10/20 and equal at h=200.

### TS-03: fixed-lag smoother walks all L slots
- Med; derived/reproduced. Stands (`kalman/smooth.rs:775`, `:1036`). PERF: two-stack composition,
  14 products vs 2L. Rounding-level moves + slot layout change. AFTER. M.

### TS-04: horizon forecasts copy P per horizon
- Low; read, stands (`kalman/horizons.rs:221`, `:234`, `:239`). PERF; one quadratic form + diagonal
  per horizon. Rounding moves (exc? on kalman horizon fixtures). AFTER. S.

### TS-05: `holt.rs` header gives the old damped-trend update
- Low; read, stands. `crates/rheon-core/src/holt.rs:109` (`b' = h·(l' − l)/s + ...`) vs the code in
  `holt/ets.rs:790-820`. DOC BEFORE: `b' = h·(l' − l)·φ^s/φ_s + (1 − h)·φ^s·b` ("(l'-l)/s undamped").
  S. Test: none beyond cargo doc.

### VOL-01: `rcov` automatic bandwidth reads a noise-biased sparse IV
- High at noise ratio >= 1e-3, nil at 1e-4; run (1.29x true IV at n=4,680, 1.65x at 23,400 at
  1e-2). Stands. `rheon-core/src/rcov.rs:1268` (`bandwidth`), `:382` (`iv_stride`).
- BUG (two-scale de-biasing with the model's own `omega²`):
  `IV = max(RV_sparse − 2 n_sparse omega², 0.05 RV_sparse)`; optionally stride from the block.
- BEFORE: wrong in the unsafe direction, worse with more data. S, no state.
- Moves `rcov_bandwidth_used` and auto-banded kernel estimates; v73 rcov cases: exc? if they read
  the auto bandwidth at a noise level where it moves.
- Test: simulated efficient price + iid noise (xi² 1e-4/1e-3/1e-2, n 4,680/23,400): H within 10% of
  BNHLS rule at true xi; kernel/IV mean within 5%; at 1e-4 unchanged. Oracle: BNHLS formula by hand;
  numpy Parzen realized kernel.

### VOL-02: GARCH start gates assume a Gaussian fourth moment
- Med at defaults, High with explicit `warm_rows`; run (iid t(5) 0.85% started vs stated 0.1%;
  t(3) 5.6%; with `warm_rows=512` 3.9%). Stands. `garch/fit.rs:443` (`START_LEVEL`), `:467`
  (`lr_cut`); `dcc/fit.rs` reuses the cut. `CHANGELOG.md:4067` claims Fisher/Bollerslev-Wooldridge
  SEs for garch; only dcc has the sandwich.
- PRINCIPLE (Fable): divide LR by `c = max(1, (kappa_z − 1)/2)`, scale gate SEs by `sqrt(c)`; accept
  the power drop on t(5) GARCH (0.999 -> 0.956 at 1,024 rows).
- BEFORE if Fable agrees (S, one running sum in the replay, no state); the CHANGELOG/doc
  correction BEFORE regardless (DOC).
- Moves: later starts on heavy-tailed data. v73 garch/dcc unstarted cases: exc?.
- Test: iid t(3)/t(5)/t(8) start rate <= stated level (both `warm_rows` default and 512/1024);
  normal-innovation GARCH power unchanged; oracle `arch` package (`arch_model(..., dist="normal")`
  robust vs non-robust covariance) for the sandwich scale.

### RUN-06: `garch(dist="t")` series that never starts costs ~20x a normal one
- Med (perf); run (19.9 s vs 0.9 s, 60 series x 4,100 rows). Not located; `garch/series.rs:350-372`,
  `garch/fit.rs`. PERF AFTER: profile first (memory rule: profile slowdowns). M.

### VOL-03: `realized` BNS jump statistic biased by 1.28/sqrt(W)
- Med; run (mean Z +0.28/+0.15/+0.07 at W=20/78/390; `W/(W-1)` removes it). Stands.
  `realized/series.rs:483` (`bv = BV_SCALE * s_bv`).
- PRINCIPLE (light; reopens `REALIZED.md` "no small-sample factor"): `BV · NW/PW`, which is exactly 1
  at a settled decay (the record's objection) and `W/(W-1)` in a window (Huang-Tauchen 2005).
- BEFORE if Fable agrees: a stated level (P(Z>z.99) 0.022 at W=20) not held. S, no state.
- Moves `bns` in windows and early rows; v73 realized window cases: exc?.
- Test: null (iid normal) mean Z within ±0.02 at W 20/78/390; settled decay unchanged to the bit.
  Oracle: Huang-Tauchen statistic by hand in numpy.

### VOL-04: GARCH step allocates ~8 times per row
- Med; read. Stands (`garch/series.rs:578` `step`; `linalg.rs:100` `chol_solve` vs existing
  `chol_solve_in:108`). PERF, bit-identical. AFTER. S.

### VOL-05: scaled Bessel K continued fraction slow just above 2
- Low; reproduced. Stands (`special/bessel.rs:51`). PERF; last bits move (fixtures). AFTER. S.

### VOL-06: `dcc` targets the mean of z z' (Engle), not cDCC (Aielli)
- Low; derived. Stands (`dcc/rows.rs:154`). PRINCIPLE: offer cDCC or record the choice. AFTER. M.

### REG-01: `bocpd` goes blind once the level moves from the first rows
- High; run (staircase dated 1.00 x4 then 0.95, 0.47, 0.05, 0.15, 0 ...; `mean_precision_prior=0.01`
  dates every step). Stands. `bocpd.rs:1033` (`psin = base + k0*n/kn*dm*dm`), prior set once
  (`_spec_changepoint.py:515`).
- PRINCIPLE (Fable): (b) default `kappa0 = 0.01` (moves the wall; fails at L=1000) vs (c) per-run
  prior mean at birth (level-free; spurious restarts 4.0/1,000 needs retune).
- BEFORE: default clearly worse on any travelling level. S for (b).
- Moves bocpd at default; `kappa0` is stored in the state: v73 continues under its own value (pin),
  no exception.
- Test: staircase of +5 sd steps dated at every step; quiet-row restarts not above today's
  (0.04-0.06/1,000); single 4 sd shift at L=0/10/20/30. Oracle: Adams-MacKay recursion by hand in
  numpy (NIG predictive via `scipy.stats.t`).

### REG-02: Page-Hinkley default (`delta=0.5`, `threshold=20`) has almost no power
- High; run (0 of 300 tripled-noise breaks at h=50, 34% at h=100). Corrected by the run: Siegmund's
  threshold is too low on the library; a capped score needs a half-life-dependent threshold.
  Stands. `spec.rs:3728-3740` (defaults), `rheon-core/src/drift.rs`, `drift/detector.rs`.
- PRINCIPLE (Fable high): capped score `min(|r|/sigma, c)` plus a threshold derived from a stated
  false-alarm rate as a function of the half-life (not a fixed number).
- BEFORE: the default detector is effectively off (already documented: 1.5% caught), so this is a
  default clearly worse than a principled one. Needs BANK-04 pin first (stream-level default,
  re-read at load). M.
- Moves flags for every default PH user. Test: FA per 100k rows on Gaussian and t(3) at h 50/100/200
  under the target; power on sd x2/x3 and mean +2 sd above today's; oracle: Monte Carlo of the
  definition; `river.drift.PageHinkley` parity kept for the uncapped form.

### REG-03: drift detectors' defaults at unequal false-alarm rates
- Med; run (per 100k healthy rows: PH 0, cusum 215.8 = 1/463, kswin 124.9 = 1/801, adwin 0, ddm
  2.9-6.2, eddm 22.6-27.0). Stands. `spec.rs:3728-3740`, `drift/kswin.rs`, `drift/cusum.rs`.
- TASTE-COST (user): (a) one target (e.g. 1 FA per 10,000 Gaussian rows) with derived defaults:
  CUSUM h ~ 8.05, KSWIN alpha ~ 1e-4, PH per REG-02 (moves flags for cusum/kswin/PH; river parity
  defaults lost); (b) keep river's defaults and print each kind's implied rate in its docstring and
  DIAGNOSTICS.
- BEFORE at least (b) (DOC, S); (a) with REG-02 if chosen, after BANK-04.

### REG-05: `gmm` `reg_covar = 1e-6` absolute and also the identifiability floor
- Med; run (full never starts at sd 1e-3; none at 1e-4). Stands. `cluster/gmm.rs:176`, `:1359`
  (`identified`).
- PRINCIPLE (light; naming): floor = `reg_covar x` start buffer's per-feature variance (diag) / mean
  diagonal (others), stored. Fable or user: keep scikit-learn's name with ratio meaning, or rename
  (`reg_covar` absolute stays for parity, new relative default).
- BEFORE: default never runs on unscaled returns. S-M.
- Moves every gmm fit (ridge changes). Layout: k doubles (74). v73: loader stores absolute 1e-6 as
  the floor (pin), no exception.
- Test: identical cluster assignments across feature scales 1e-4..1e4 (equivariance); starts at sd
  1e-3; oracle `sklearn.mixture.GaussianMixture` with `reg_covar` set to the scaled value.

### REG-06: `gmm` allocates and refactors per row
- Med (perf); read. Stands (`gmm.rs:758-761`, `:794`). PERF, first step bit-identical. AFTER. S.

### TREE-01: under `merit_preprune` the tie rule splits pure noise
- High; run (200/200 noise streams split at row 3,400 with >=2 features). Stands at 2e11f39
  (extension: identical). `hoeffding_tree_classifier.rs:1906-1908`; same rule in
  `hat/classifier.rs` and `arf/classifier.rs` (core-only). In-flight 6f4b9bb49 edits this file
  (new `predict_pair_into` only): branch after integration merges.
- BUG: the comment above states the rule; make the null test a separate condition:
  `should = beats_null && ((best − s) > eps || eps < tau)`.
- BEFORE, but only together with TREE-04 (alone it makes the tree wait 80k rows for a 0.01-bit
  split).
- Moves classifier outputs past ~3,224 Kish rows in a leaf with >=2 features; river mode unchanged.
  No state. v73 classifier cases: exc? only if a case reaches eps < tau (likely not; check).
- Test: noise streams with 1, 2, 5 features: 0 splits by 20k rows; a real 0.05-bit split still found;
  both sides of `tau` (eps just above/below). Oracle: `river` HoeffdingTreeClassifier for river mode.

### TREE-02: bandit `alpha = 1.0` is in the reward's unit
- High in a closed loop, Med logged; run (worse-arm share 0.496 at reward scale 1e-3; lock-in 14% /
  27% at scales 1 / 10). Stands. `rheon-core/src/bandit.rs:524`, `:538`; default
  `rheon-polars/src/spec/bandit.rs:150` (`alpha`), `:152` (`ridge`, CEN-01 in another triage).
- PRINCIPLE (Fable): `mean + alpha * sigma_hat * width`, `sigma_hat` the running RMS of out-of-sample
  reward residuals; default alpha meaning (~2, or sqrt(2 ln t)); round-robin until identified.
- BEFORE: default not scale-equivariant, wrong policy at ordinary reward scales. With CEN-01.
- Moves every bandit at default. Layout: one field per group (74). v73: `alpha_scale="absolute"`
  pinned for old states, no exception. M.
- Test: action sequence identical under reward x c for c in 1e-3..1e3; worse-arm share and lock-in
  below threshold at every scale; oracle: numpy LinUCB copy (Li et al.) by hand.

### TREE-03: regressor observer radius 0.25 in feature units
- High for small features; run (3 leaves, tail RMSE 0.643 at unit 1e-4 vs 0.125 at 1; large-scale
  half withdrawn). Stands. `hoeffding_tree_regressor.rs:168`, `hoeffding_tree_regressor/qo.rs:243`;
  `amrules.rs`, `arf/regressor.rs`, `sgt.rs` root; `_spec_tree.py`. Overlaps PLAN 693-698 (on main)
  and KISH-06 (leaf models count weights).
- PRINCIPLE (light): `radius_f = c * sd_f` from the leaf's running feature sd, frozen at the first
  attempt, `c = 8/max_slots` (= 0.25 at unit spread); re-bucket once (exact); `radius=` stays as an
  absolute override. SGT already does this below the root.
- BEFORE: silently a stump on unscaled features at defaults. M.
- Moves regressor outputs on non-unit features. Layout: per-feature radius (74); v73 loader pins the
  absolute radius, no exception.
- Test: tail RMSE equal across feature units 1e-4..1e4 (both sides of unit); oracle `river`
  `HoeffdingTreeRegressor` with `TEBSTSplitter`/QO radius set to the scaled value.

### TREE-04: null test at Hoeffding radius; Gini range taken as 1
- Med; reproduced. Stands. `hoeffding_tree_classifier.rs:1890-1899`, `:1911`.
- PRINCIPLE (Fable, with TREE-01): `beats_null` as a G-test, `2 n_kish ln2 IG > chi2_{C-1}` at
  `delta / cuts`; Gini range `1 − 1/C`; keep Hoeffding for ranking (river parity).
- BEFORE with TREE-01. No state. Moves classifier splits (earlier on real signal). S-M.
- Test: noise false-split rate <= delta-level at n 400..20k; 0.01-bit split found by ~2.4k rows;
  oracle `scipy.stats.chi2_contingency(..., lambda_="log-likelihood")`.

### TREE-05: candidate thresholds equally spaced on observed min-max
- Med; reproduced (one 1000-sd outlier: 0 usable cuts in 100% of runs). Stands
  (`hoeffding_tree_classifier.rs:1688`).
- PRINCIPLE (light): cuts at quantiles of the class-observer Gaussian mixture, or mean ± 3 sd clipped.
- AFTER, or ride with TREE-01/04 (same function, same goldens move once). No state. S.
- Test: one outlier leaves >= 5 usable cuts; river mode keeps min-max. Oracle: `scipy.stats.norm`
  mixture quantiles.

### TREE-06: HAT/ARF classifiers lack three rules (core-only)
- Med; read; fixed in part at 2e11f39 (Kish bound under `merit_preprune`; bootstrap draws still
  counted as rows: KISH-05). Remaining: permanent deactivation past `max_share_to_split`
  (`hat/classifier.rs:1302-1307`), Hellinger range (`:1344-1348`); ARF same.
- BUG (propagation); core-only, no Python/CLI path: AFTER. Best done by sharing TREE-01's split
  function. S.

### TREE-07: `grace_period` counts raw weight (remainder)
- Med; fixed in part at 2e11f39 (PLAN 695: Kish schedule under `merit_preprune`). Remaining:
  `sgt.rs:671` raw `n` (core-only); river mode by design. New issues KISH-01 (schedule stalls under
  growing weights) and KISH-03 (rounded `>=`) belong to the extension triage.
- BUG (SGT); AFTER. S.

### TREE-08 (+RUN-09): half-space trees
- Med; run (score scale moves with height; terminal formula in docs != path-sum in code; at default
  `limits=(0,1)` z-scored features score outliers 0.880 below ordinary 0.951, no warning). Stands.
  `rheon-core/src/hst.rs:47-55` (path-sum); docs `docs/models/bandits-anomalies.md:85`,
  `python/rheon/_spec_anomaly.py:146` (terminal formula).
- DOC BEFORE: make both documents state the path-sum the code computes. BUG-lite BEFORE: warn when
  the first window's range falls outside `limits` (RUN-09 is silent inverted scores).
  TASTE-COST (user): learned limits from the first window as the default (river parity only with
  explicit limits) vs keep (0,1). Height-free score (b): AFTER.
- Moves: doc + a warning; (c) would move outputs and add 2k state. S.
- Test: warning fires on z-scored features at default limits and not on [0,1] features (both
  sides); `river.anomaly.HalfSpaceTrees` parity unchanged.

### TREE-09: AMF first-come truncation (remainder)
- Med; fixed in part (default cap 64 MiB, `amf.rs:80`: tail RMSE 0.868 -> 0.292); rule unchanged
  (`amf/regressor.rs:337`). Extension AMF-01..06 cover the new cap.
- PRINCIPLE (lifetime-budget pruning, keep smallest split times). AFTER. M.

### TREE-10: discounted LinUCB width uses `A^-1`, not the sandwich
- Low-Med; derived. Stands (`bandit.rs` header and width at `:509-524`).
- PRINCIPLE (light): width `sqrt(z' A^-1 Ã A^-1 z)` or the `sqrt(W2/W)` scale.
- BEFORE with TREE-02 (same file, same output move, same pin). S.
- Test: width matches the sandwich computed by numpy at stationary contexts; equal to today's at no decay.

### TREE-11: boosting vote weight (core-only)
- Low; derived. Stands (`ensemble/boosting.rs:26`, `:69`, `:342`). In-flight 6f4b9bb49 now pools
  members' probabilities by these votes and calibrates the pool: changing the vote moves the
  calibrator's input.
- PRINCIPLE: Jeffreys-smoothed error; SAMME-consistent `error_bound = 1 − 1/C` or drop `ln(C−1)`.
- AFTER, after 6f4b9bb49 merges. S.

### TREE-12: SGT test "one-sided" runs two-sided; raw weight sum (core-only)
- Low; derived. Stands (`sgt.rs:30` header, `:725` `f_sf(f_stat, 1.0, total_w − 1.0)`).
- DOC (code comment) + BUG (Kish n). Core-only: AFTER. S. Ride with TREE-07's SGT remainder.

### TREE-13: per-row allocations in HAT and bagging (core-only)
- Low; read. Stands (`hat/classifier.rs:1030-1031`, `:1411`; `ensemble/bagging.rs:561`, `:594`).
  PERF, bit-identical. AFTER, after 6f4b9bb49 (bagging.rs). S.

### WIN-01: `ewm_quantile` is accurate relative to zero
- High; run (price 100, sd 0.05: median 99.4975 or 100.4975, 10 sd off; centring first: 0.004 sd).
  Stands. `rheon-polars/src/window_quantile.rs`, `rheon-core/src/stats.rs` (64 buckets/octave of
  |x|); docstring `python/rheon/polars/ops.py:990` recommends it for "a level ... such as a
  median"; `:1126` and `docs/WINDOWS.md:229-235` say "within 0.78% ... at any scale".
- DOC BEFORE: say the 0.78% is of |x|, that a level far from zero is quantised in ~1% of the level,
  and give `c + ewm_quantile(x − c)` / `rolling_quantile`. PRINCIPLE (Fable): a per-stretch anchor
  (`center=` number or `"first"`) as option or default.
- BEFORE for the doc; the anchor BEFORE if Fable answers (one double of state, 74; v73 loader
  anchor = 0 (pin), no exception). S doc / M code.
- Test: error in sd units <= 0.01 on price/index/yield series with anchor; unchanged at mean-0
  data; oracle `numpy.quantile(..., method="inverted_cdf", weights=...)` (already the project's
  oracle); chunk invariance with the anchor.

### WIN-02: documented z-score recipe includes the row in its own mean and spread
- Med; run (a 10-sigma row after a 299 s pause reads 2.72; `closed="left"` gives 10.00). Stands.
  `python/rheon/polars/ops.py:267`, `:279`; the example near `:2064-2175`;
  `docs/how-to/scale-a-feature-by-its-spread.md:17`; `docs/VALIDATION.md` section 6.
- DOC BEFORE: recipe with `closed="left"` on both operators in all four places, one sentence why
  (compared with rows before it, as a prediction is). Regenerate VALIDATION §6 (small moves). S.
- Test: recipe test asserting the 10-sigma-after-pause row reads 10 to 1e-9 under `closed="left"`.

### WIN-03 (+RUN-08): backward `ewm_mean` is not the held path's time average
- Med; run (flickering quote: 100.977 vs path average 100.023; forward default 100.023 leaves out the
  row's own standing value). Stands. `rheon-polars/src/windows.rs:14-22`; `ops.py:59`, `:622`
  ("the mirror"); `docs/WINDOWS.md:6` ("time-weighted mid-price"), `:46` ("weights each value by the
  time it held").
- DOC BEFORE: say which quantity each direction computes; drop "time-weighted mid-price" for the
  backward operator on ticks; give the verified recipe `ewm_mean(x − increment(x))` (equals the path
  average to 3e-10). `hold="previous"` option: feature, AFTER (TASTE).
- No outputs. S. Test: doc example on the held path prints the path average via the recipe.

## Proposed BEFORE batches (no two share a file; ordered from least to most change risk)

Load rule: at most 2-3 building workers. Default-changing batches (B9, B10) wait for B4.

| batch | items | main files | gate |
|---|---|---|---|
| B1 docs | STR-05 (doc), TIME-03 (doc), TS-05, WIN-01 (doc), WIN-02, WIN-03/RUN-08, VOL-02 (CHANGELOG/doc), REG-03 (b) if chosen | `docs/DIAGNOSTICS.md`, `docs/WINDOWS.md`, `docs/how-to/scale-a-feature-by-its-spread.md`, `docs/VALIDATION.md`, `python/rheon/polars/ops.py` (docstrings), `crates/rheon-core/src/holt.rs` (header), `CHANGELOG.md`, drift docstrings in `crates/rheon-core/src/drift/*.rs` header text only | none; docstring-pinning tests, no-plan-references |
| B2 grid nulls | STR-03 | `crates/rheon-polars/src/bank/assembly.rs` | none (do first, alone) |
| B3 rcov + realized | VOL-01, VOL-03 | `rheon-core/src/rcov.rs`, `rheon-core/src/realized/series.rs`, `realized.rs`, `python/rheon/_spec_regimes.py` (rcov text), `docs/records/REALIZED.md` | Fable F6 for VOL-03 |
| B4 spec equality + pin | BANK-04 | `rheon-polars/src/spec.rs` (`fill_defaults`, `*_or_default`), `bank.rs` (load compare), `defaults.rs`, ewridge ridge literal in `stream.rs`/`stream/build.rs`/`stream/model_cfgs.rs` | user U2 (pin-all) |
| B5 sequential level | TIME-02/REG-04, RUN-04 | `rheon-core/src/boundary.rs`, `rheon-core/src/corrchange.rs`, `rheon-core/src/special.rs` (t tail check) | RUN-04 diagnosis first |
| B6 bocpd + gmm | REG-01, REG-05 | `rheon-core/src/bocpd.rs`, `python/rheon/_spec_changepoint.py`, `rheon-core/src/cluster/gmm.rs`, `python/rheon/_spec_cluster.py` | Fable F7, F9 |
| B7 classifier split | TREE-01, TREE-04 (+TREE-05 if Fable) | `rheon-core/src/hoeffding_tree_classifier.rs` (attempt_split region), classifier tests | Fable F10; after 6f4b9bb49 merges |
| B8 regressor radius | TREE-03 | `hoeffding_tree_regressor.rs`, `hoeffding_tree_regressor/qo.rs`, `amrules.rs`, `arf/regressor.rs`, `sgt.rs` (root observers), `python/rheon/_spec_tree.py` | Fable F12 |
| B9 bandit | TREE-02, TREE-10 (+CEN-01 from triage A/C) | `rheon-core/src/bandit.rs`, `rheon-polars/src/spec/bandit.rs`, the bandit builder | Fable F11; after B4 if any default is stream-level |
| B10 drift defaults | REG-02 (+REG-03 (a) if chosen) | `rheon-core/src/drift.rs`, `drift/detector.rs`, `drift/cusum.rs`, `drift/kswin.rs`, `spec.rs:3728-3740` (after B4 lands; same file) | Fable F8, user U3, after B4 |
| B11 HST | TREE-08 doc + warning (+limits if user) | `rheon-core/src/hst.rs`, `python/rheon/_spec_anomaly.py`, `docs/models/bandits-anomalies.md` | user U5 for learned limits |
| B12 GARCH gates | VOL-02 code | `rheon-core/src/garch/fit.rs`, `garch/series.rs`, `dcc/fit.rs` | Fable F5 |
| B13 ewm_quantile anchor | WIN-01 code | `rheon-polars/src/window_quantile.rs`, `rheon-core/src/stats.rs`, `rheon-polars/src/windows/profile.rs`, `ops.py` (after B1 merges) | Fable F14 |
| B14 ar order | TS-02 | `rheon-core/src/ar.rs`, `vector_ar/fit.rs`, `python/rheon/_spec_ar.py`, `_spec_vector_ar.py` | Fable F4 |
| B15 grid selection + sigma | STR-01, STR-02, STR-04/RUN-02 | `rheon-polars/src/stream.rs` (fold 5069-5121), `stream/model_cfgs.rs`, `stream/pre_row_sigma.rs`, `bank/assembly.rs` (after B2), `spec.rs` (after B4), `docs/how-to/choose-among-a-grid-online.md` | Fable F1, F2; coordinate with the EWR-01 batch (same fold) |
| B16 kalman drift | TS-01, RUN-10 | `rheon-core/src/kalman.rs`, `kalman/horizons.rs`, `kalman/smooth*.rs`, `python/rheon/_spec_kalman.py` | Fable F3, user rule-5 exception |

Risk order: B1, B2 (no model change); B3, B5, B6 (local, no or pinned state); B4 (load path,
enabler); B7, B8, B11, B12, B14 (model behaviour, goldens move); B9, B13 (state field + pin);
B10, B15 (defaults across specs, depends on B4); B16 (definition change, needs an exception).
B15 and the EWR-01 fix both rewrite the `sigma` fold in `stream.rs`: one worker, or serialize.

## PRINCIPLE questions for Fable (high)

- F1 STR-01/02: rank slots on a common scoring memory; its default (geometric mean of the grid vs
  the longest); `average_eta = W_score/2`; does `sigma` per slot stay on the slot's own decay?
- F2 STR-04 + RUN-02 (+EWR-01): `sigma` as the error scale of the row shown: `e²/(1+h_t)` fold with
  `sqrt(mean(1+h_t))`, or the mean-inflation form; how it keeps task 278's rule.
- F3 TS-01 + RUN-10: discount form `P·2^(D/h)` capped at `p0` vs today's `q·D²`; user `q` as `q·D`;
  reverting slots; null-target runs aged per row.
- F4 TS-02: AICc (Hurvich-Tsai / Bedrick-Tsai) as `"aicc"` or as what `"aic"` means; recommend
  `bic` under a half-life?
- F5 VOL-02: QML scaling of the LR and SE gates by `(kappa_z−1)/2`; accept the power loss.
- F6 VOL-03: `BV·NW/PW` against REALIZED.md's "no small-sample factor".
- F7 REG-01: `kappa0 = 0.01` vs per-run prior mean at birth.
- F8 REG-02: capped Page-Hinkley score and a threshold derived from a false-alarm rate as a function
  of the half-life (the run showed a fixed Siegmund threshold is wrong on the library).
- F9 REG-05: relative `reg_covar` and whether it keeps scikit-learn's name.
- F10 TREE-01/04/05: null test as a G-test at `delta/cuts`; Gini range; quantile thresholds; what
  stays for river parity.
- F11 TREE-02/10: alpha in `sigma_hat` units, its default; sandwich width under decay (with CEN-01).
- F12 TREE-03: radius from the leaf's feature sd, frozen at first attempt.
- F14 WIN-01: anchored quantile sketch: option or default; anchor choice.
- Later (AFTER): VOL-06 cDCC; TREE-09 lifetime pruning; TREE-11 vote; STR-05 code (rec into the
  spec tests, centred `rho_l`); TIME-03 effective-size p; RUN-04 if the diagnosis ends in a choice.

## TASTE-COST items for the user

- U1 BANK-03: default chunk by a 64 MiB byte budget (peak 1.4 -> ~0.65 GiB at 500 cols, 2.9 -> ~1.5
  GiB at 1,000; moves `coef` rows without a cadence) or keep 100k and document.
- U2 BANK-04: pin every resolved stream-level default in the saved spec (schema 74 field; v73 loader
  fills 2.1.0's values; lets this release change defaults without rule-5 exceptions) vs notice-only.
- U3 REG-03: one false-alarm target across drift kinds (cusum 1/463 rows and kswin 1/801 today;
  derived cusum h ~8.05, kswin alpha ~1e-4) vs keep river's defaults and print the implied rates.
- U4 TIME-01: merge-based windows for the eight snapshot models (L; schema bump; every windowed
  output moves at rounding). Suggest after the release.
- U5 TREE-08: learned HST limits as the default (river parity only with explicit limits) vs (0,1)
  plus a warning.
- U6 rule-5 exceptions likely needed if adopted: TS-01 (certain: `P` redefined); possibly STR-01/02/04,
  TIME-02/RUN-04, VOL-01, VOL-02, VOL-03, TS-02, TREE-01 (each only if a v73 case reaches the moved
  path; check per batch). REG-01, REG-05, TREE-02/10, TREE-03, WIN-01 can pin instead.
- U7 WIN-03: a `hold="previous"` option on backward `ewm_mean`/`ewm_var`/`ewm_std` (new feature).
