# Triage A: review 2026-12-11, areas EWR, LIN, GAP, GAP2, GLM, COV, CEN (+ RUN-01/02/03/05, GATE)

Triage of `rheon/docs/review-2026-12-11` (REVIEW, -RUNS, -COVERAGE, -UPDATE, -EXTENSION) against
`rheon/main` = 2e11f3983. Read-only; nothing built or run. Every finding below was re-read at
2e11f39 (cited code extracted with `git archive`); the EXTENSION's status tables (lines 3105-3463)
agree: **none of these is fixed at 2e11f39**. Paths below are 2e11f39 paths.

In flight: slot 4 (`integration` 6f4b9bb49, ensembles) touches none of these areas. Slot 7
(`glm-gate-fable` 1c1f110ab + uncommitted work) rewrites `glm.rs`'s gate (decay `rho q + (1-rho)a'Pa`,
flat feature reads inf, Gamma/Tweedie Pearson dispersion with a 95% bound, `max_se`,
`dispersion_confidence`, `emit_se_eta`) and touches `stream.rs` (Extra::Glm arm ~:5497),
`spec.rs` (glm fields ~:1748), `stream/model_cfgs.rs`, `_spec_glm.py`. It addresses GATE-03 and
GATE-04 of the EXTENSION; it does **not** touch GATE-01/02/05/07 (checked: `identified_at_mut`
still returns true while `waits(j)` or `w_target<=0`; `reads_row_inflation` unchanged; "exceeds
1.65 / 2.3" kept). Slot 7's base predates PLAN 700 (its tree diff against main shows 700 reverted
in `spec/diagnostics.rs`): a rebase concern for the slot, not for these batches.

Rule-5 note used below: schema 74 is current and unreleased, so a layout change regenerates v74
fixtures. **A default change that moves outputs** leaves a v73 state continuing on the cfg it
stored; if a v73 fixture case uses that default, its continuation cannot re-save the v74
fixture's bytes of the same case -> it needs a rule-5 exception (the user's) or a marked old rule
(the 8th exception's pattern). Each worker must check the v73 fixture cases first and bring it.

## Summary table

| id | short title | sev | class | release | outputs / state | size |
|---|---|---|---|---|---|---|
| GAP-01 | column `coef_prior` under per-row `label_clock` leaks labels | High | BUG | BEFORE | moves leaked rows; layout (held value + running max) | M |
| GAP-03 | prior delay check ignores `session_gap`, `weight` | Low | BUG | BEFORE | build refusal only | S |
| GAP-02 | `prior_weight` predicts at last learned W, not decayed | Med | PRINCIPLE | BEFORE if Fable adopts | first row after gaps | M |
| GAP2-01 | `bank.check()` "defect in rheon" on one-sided bound | Med | BUG | BEFORE | none (JSON only) | S |
| LIN-01 | bounded QP absolute floor in target units | Med-High | BUG | BEFORE | only where wrong (verify goldens) | S |
| EWR-01 (+RUN-01) | warm-up gate in-sample leverage; first served rows 3-123x noise | High | PRINCIPLE | BEFORE | warm-up nulls/reasons; cand. 1 adds S3 | M |
| EWR-04 | own floor vs raw weight sum | Med | BUG (with F1) | BEFORE | readiness when mean weight != 1 | S |
| RUN-02 | `sigma` fed from own floor whatever the gates | Med | PRINCIPLE (with STR-04) | BEFORE | sigma, se_coef, zscore early | M |
| RUN-03 | two messages name the wrong cause | Low | BUG | BEFORE | `withheld_reason` value; text | S |
| EWR-02 | default `ridge=1e-6` absolute, `standardize` off | High | PRINCIPLE (pattern A) | BEFORE | all default ewridge at non-unit scale; cfg flag | S-M |
| GLM-02 | same for `huber`, `quantile` | Med-High | PRINCIPLE (with EWR-02) | BEFORE | default huber/quantile | S |
| RUN-05 | ridge-share notice never fires under `half_life=inf` | Low | BUG (with F2) | BEFORE | one warning | S |
| LIN-02 | robust SE bread without the ridge | High | BUG | BEFORE | se_coef_hc0/hc2/hac/cluster with ridge | S-M |
| LIN-03 | Bartlett at 2h under-reads SE 9-11% | Med | PRINCIPLE (with HSP-04, FAC-01) | BEFORE if Fable adopts | se_coef_hac, HAC Wald | S |
| EWR-03 | uniform jitter erases small-scale coefs | Med | BUG | AFTER | jittered solves only | M |
| EWR-05 | `evidence` docstring absolute stop rule | Low | DOC | BEFORE | none | S |
| LIN-04 | lasso `tol=1e-10` | Low | TASTE-COST | AFTER | < 1e-3 SE | S |
| LIN-05 | lasso penalties absolute | Low | TASTE-COST | AFTER | none (new option) | S |
| LIN-06 | rls DFBETAS `k^3/2` | Low | PERF | AFTER (free) | none, bit-identical | S |
| LIN-07 | active set refactorises | Low | PERF | AFTER | last bits | M |
| GAP2-02 | Ctrl-C during eager `fit_predict` | Med | TASTE-COST | AFTER | none | M |
| GAP2-03 | no directory fsync; CLI "commit together" not crash-safe | Low | BUG | BEFORE (doc misstates) | none | S |
| GAP2-04 | raw conversion errors at Python boundary | Low | BUG | AFTER | none | S |
| GAP2-05 | magnitudes unchecked; kalman null `withheld_reason` | Low | BUG (c); TASTE (a,b,d) | (c) BEFORE; rest AFTER | (c) reason field | S |
| GAP2-06 | merge tie causality by listing order | Low | DOC | BEFORE (doc) | none | S |
| GLM-01 | `ftrl` prior does not age under decay | High | PRINCIPLE | BEFORE | every decayed ftrl; likely rule-5 | M |
| GLM-03 | `sgd` lr 0.01 ignores half-life and k | Med | PRINCIPLE | BEFORE | sgd under a half-life | S |
| GLM-04 | conformal p-value exp2 per entry | Med (perf) | PERF | AFTER | last bits; ring rescale at load | M |
| GLM-05 | two records' stale formula/figure | Low | DOC | BEFORE | none | S |
| COV-01 | shrinkage target `mu*I` not per-feature scale-free | High | PRINCIPLE (+DOC now) | BEFORE | new target option; ew_class default | M-L |
| COV-02 | default `mi` is plug-in biased 0.04-0.09 nats | Med | PRINCIPLE (quick) | BEFORE | default dependence output | S |
| COV-03 | `mp_edge` equal-weight only | Low-Med | DOC + TASTE (mode) | doc BEFORE; mode AFTER | none | S |
| COV-04 | PCA refresh every row | Low | TASTE-COST | AFTER | between refreshes | S-M |
| COV-05 | xi tie text stale | Low | DOC | BEFORE | none | S |
| CEN-01 | bandit `ridge=1.0` absolute, never decayed | High | PRINCIPLE (pattern A) | BEFORE | bandit at non-unit features; 2k doubles/group | M |
| CEN-02 | `krls` `gamma=1/k` | Med | PRINCIPLE (pattern A) | BEFORE | krls at non-unit features; k+1 doubles | M |
| CEN-03 | `corr.nearest` silent cap | Med | BUG (1); TASTE (2,3) | (1) BEFORE | warning only | S |
| CEN-04 | solve schedule every row at `inf`/`lam` | Med | TASTE-COST (Fable for principle) | AFTER | inf/lam coefficients within 1.4% weight | S |
| CEN-05 | constants not nearest double; two spellings | Low | DOC/cosmetic | AFTER | 1 ulp likelihoods | S |
| CEN-T1..T3 | census leads (hmm floor, gamma start, `invert` abs_tol) | - | unconfirmed leads | AFTER | - | - |
| GATE-01 | glm serves rows while capped recursion climbs | High | PRINCIPLE | BEFORE | first rows of every log-link glm | M |
| GATE-02 | `emit_error_inflation` changes `emit_breaks` | Med | BUG | BEFORE | glm break stats back to switch-free | S |
| GATE-03/04 | dispersion; flat-feature first move | Med | in slot 7 | (verify at merge) | - | - |
| GATE-05 | min_weight=0: row with no weight served | Low | BUG | BEFORE | one row a group at min_weight=0 | S |
| GATE-06 | two refactorizations a row | Low | PERF | AFTER | (b) moves rows after null targets | S |
| GATE-07 | doc bounds 1.65/2.3 not reached at s2=1 | Low | DOC | BEFORE | none | S |

## Proposed BEFORE batches (no shared files between batches running at once), by risk

1. **B1 causal priors** (hard rule 2): GAP-01, GAP-03. Files: `crates/rheon-polars/src/bank/prior.rs`,
   `crates/rheon-polars/src/stream/drain.rs` (held `own_prior`, :268), `stream/counter.rs`
   (held-row bytes), `python/rheon/_spec.py` coef_prior text (:1700-1720 only), rheon-polars
   state fixtures. GAP-02 follows in the same slot after Fable F5 (`ewridge/settle.rs`,
   `ewridge/prior.rs`) -- it must not run beside B4.
2. **B2 JSON/durability/docs** (crash + misstated doc): GAP2-01, GAP2-03, GAP2-06 doc, GLM-05, COV-05.
   Files: `rheon-core/src/constraint.rs`, `rheon-core/src/sgd.rs` (serde attr on `huber_delta`
   only), `rheon-polars/src/defaults.rs` (+ sweep test), `runner.rs`, `atomic.rs`, `bank.rs` (save
   doc), `python/rheon/polars/_bank.py` (save doc), `python/rheon/polars/stream.py` (merge doc),
   `docs/how-to/merge-streams-by-the-clock.md`, `docs/explanation/state-and-resuming.md`,
   `conformal_variants.rs` (header :30-36), `docs/records/ISOTONIC-DESIGN.md`,
   `dependence.rs` (header :52-56), `docs/records/DEPENDENCE-DESIGN.md`.
3. **B3 bounded QP**: LIN-01. Files: `rheon-core/src/qp.rs`, its tests. Independent; verify goldens
   do not move at ordinary target scales (g_scale binding changes for `|c| < 1`).
4. **B4 ewridge warm-up** (after Fable F1): EWR-01, RUN-01, EWR-04, RUN-03 (reason), RUN-02 (as F1
   answers; coordinate with whoever holds STR-04). Files: `rheon-core/src/ewridge.rs` (gate
   :3918-3972, `own_floor`/`capped` :1521-1543, sigma feed ~:6028-6056), `rheon-polars/src/stream/build.rs`
   (:400-410), `rheon-polars/src/spec.rs` (:3708, also moves `ar`/`vector_ar`/`hawkes`),
   `tests/test_weight_scale.py`, `docs/records/WARMUP-AND-CONVERGENCE.md`, `docs/DIAGNOSTICS.md`.
5. **B5 scale-free default ridge** (after Fable F2; **after B4 merges**: shares `ewridge.rs`,
   `stream/build.rs`): EWR-02, GLM-02, RUN-05, RUN-03 (notice text), EWR-05. Files:
   `stream.rs` (:155 default, notice :5541-5610, `settled_enough` :841), `stream/build.rs` (:387),
   `stream/model_cfgs.rs` (huber/quantile ridge), `rheon-core/src/robust.rs` (:2655),
   `ewridge.rs` (:3390), `python/rheon/_spec.py` (ewridge text :1580-1640, identify text
   :2201-2216, evidence :1871), `python/rheon/_spec_robust.py`. Slot 7 also edits `stream.rs`
   and `model_cfgs.rs` (other hunks): merge B5 after slot 7.
6. **B6 sandwich**: LIN-02 (+ LIN-03 if Fable F4 adopts; coordinate HSP-04/FAC-01 owner, same
   kernel). Files: `rheon-core/src/sandwich.rs` (:1316-1397, :1358, :2154), `rheon-polars/src/checks.rs`
   (:665-735, CheckCfg carries the penalty), `spec/diagnostics.rs` (`nw_lags` :393), `docs/DIAGNOSTICS.md`
   (coordinate with B4 on that file). One-line penalty handoff in `stream.rs`: run after B5 or
   pass the penalty via `checks.rs`/build only.
7. **B7 glm gate follow-ups** (after slot 7 merges; same file): GATE-01 (after Fable), GATE-02,
   GATE-05, GATE-07. Files: `rheon-core/src/glm.rs`, `spec/diagnostics.rs` (`reads_row_inflation`
   :308 -- shared with B6: serialize), `_spec_glm.py`.
8. **B8 gradient defaults** (after Fable F7, F8): GLM-01, GLM-03. Files: `rheon-core/src/ftrl.rs`,
   `stream/model_cfgs.rs` (:2107 sgd lr; shared with B5: serialize), `python/rheon/_spec.py` ftrl
   text (~:3091, :3265), `python/rheon/_spec_gradient.py`, `docs/how-to/choose-ftrl-penalties.md`.
9. **B9 covariance and dependence** (after F9, F10): COV-01 (doc first, then target), COV-02.
   Files: `rheon-core/src/shrink.rs`, `ewcov.rs`, `ewclass.rs`, `dependence.rs` (default measure),
   `rheon-polars/src/spec/dependence.rs` (:16, :81), `python/rheon/_spec_dependence.py`, `_spec.py`
   ew_cov/ew_class text (~:3555-3600, :3799-3836), `docs/how-to/choose-a-covariance-type.md`.
   (B2 edits `dependence.rs`'s header only: serialize or fold COV-05 into B9.)
10. **B10 unit-free bandit and krls** (after F11, F12): CEN-01 (+TREE-02 from the TREE triage, same
    builder), CEN-02. Files: `rheon-core/src/bandit.rs`, `rheon-polars/src/spec/bandit.rs`,
    `python/rheon/_spec_bandit.py`, `rheon-core/src/krls/*`, `python/rheon/_spec_krls.py`.
11. **B11 corr toolkit**: CEN-03 (1), COV-03 doc. File: `python/rheon/corr.py` only.
12. **B12 kalman reason**: GAP2-05 (c). File: `rheon-core/src/kalman.rs` (:405, :465 "sized again") --
    give to the TS-01 / RUN-10 owner, same file.

Doc-only items can ride B2 if B4/B5 are late: EWR-05 belongs to B5's `_spec.py` region; GATE-07 to B7.

## Questions for Fable (high)

- **F1 (EWR-01, RUN-01, EWR-04, RUN-02):** the warm-up gate's statistic: candidate 1 (`S3`, second
  order, one f64 per decay instance), candidate 2 (`sqrt(1+edf/(n_kish-edf-1))`, no state,
  conservative in fast steady EW), or the exact deterministic equivalent; whether the own floor
  becomes `n_kish >= k_total` or redundant under candidate 2; which residuals feed `sigma`
  (served rows only, or each scaled by its predictive inflation, STR-04's unbiased form). Reopens
  WARMUP §5.8/§7.4 and PLAN 538 Q6 (user's per-row-rule choice).
- **F2 (pattern A; EWR-02, GLM-02, RUN-05):** unset `ridge` as `1e-6 * c_ii` (relative, cfg flag)
  or `standardize=True` default (task 607 precedent; changes `coef_prior`/dropped-column meaning);
  how the support notice judges under no decay (mean-form share does not grow with n, so NaN
  `settled_frac` need not block it); the identify rule's off-span leverage `x_perp^2/(ridge n_kish)`.
  Ask as one principle: "a default compared with data is stated relative to a scale the model
  tracks", then per model (also CEN-01, CEN-02, COV-01, GLM-03).
- **F3 (LIN-02):** confirm `(B+P)^-1 M (B+P)^-1` with `P` in bread units; what `P` is under
  `robust_se_half_life` != fit's, under `prior_weight` (`tau D`), and for `rls`'s decayed `delta`.
- **F4 (LIN-03, HSP-04, FAC-01):** kernel when the horizon is known: trapezoid on `2h`,
  truncated at `h-1`, or Bartlett; PSD loss handling (null diagonal, `wald` refuses indefinite).
- **F5 (GAP-02):** solve at the read with `W` decayed to the predicted row under a prior (reopens
  TIME-RULES rule 3 for the prior case).
- **F6 (GAP-01, optional):** full fix (running max of label time, apply newest value whose running
  max passed) vs refusing a column prior under per-row `label_clock`. Principle is settled (rule 2);
  only the mechanism.
- **F7 (GLM-01):** age `beta/alpha` as the round-0 proximal term; intercept out of `l1`/`l2`; and
  `ftrl`'s `standardize=False` default (task 569 "intended"). Reopens the 2026-09-29 decision.
- **F8 (GLM-03):** `sgd` default under finite half-life `inv_scaling, power=1, lr=1` (gain
  `1/(1+lam n_eff)`), with the correlated-features caveat (0.267 vs 0.138 at H=1000, rho 0.9).
- **F9 (COV-01):** diagonal target `diag(S)` (OAS on `R`, LW with standardized fourth moment);
  default for `ew_class`, and for `ew_cov`?
- **F10 (COV-02):** `mi_mm` as default (can read negative) and an emitted null mean/sd or p-value.
- **F11 (CEN-01 + TREE-02):** bandit prior `ridge * diag(1, s_j^2)` from a pooled running spread;
  alpha in reward scale.
- **F12 (CEN-02):** `gamma = 1/(k v)`, and when to freeze `v` without a row count.
- **F13 (GATE-01):** start the waiting recursion at `g(y_bar)` once identified, and/or "a row whose
  last step was capped is not identified" (reopens glm.rs:134-136/:183-185).
- **F14 (CEN-04, principle part only):** should the share schedule apply under `inf` and `lam`.

## TASTE-COST items for the user

- **CEN-04:** share schedule at `inf`/`lam`: 2.4 / 4.5 / 8.7x faster at k = 5/20/50; predictions
  differ by 0.09 of the fit's estimation error rms (max 0.23-0.31); loses exact per-row RLS
  parity at the default; also lifts `gram_block_rows` refusal under `inf`.
- **LIN-04:** lasso `tol` 1e-10 -> 1e-7 (or `1e-3/sqrt(n_kish)`): about half to two thirds of
  17-25 sweeps a solve; outputs move < 1e-3 SE; reverses task 394/400's choice; rule-5 (lasso
  states continue within tol, like the 3rd exception).
- **LIN-05:** add `penalties_relative` (fraction of `s_y` or `lam_max`); no default change.
- **COV-04:** PCA refresh on a 1% accumulated-weight budget: 3x less eig work at H=200, 14x at 1000;
  components stale within that share.
- **GAP2-02:** Ctrl-C: `check_signals` between runs with a defined mid-frame bank state (M), or
  document `fit_predict(DataFrame)` as atomic and point to the LazyFrame path (S).
- **GAP2-05 (a,b,d):** refuse vs warn for half-life below clock resolution, 1e100 rule on bounds,
  `delta`, rates; warn on tiny numeric-clock half-lives.
- **GAP2-06:** `carry_ties="exclude"|"include"` argument vs doc paragraph only.
- **COV-03:** `mp_edge(weights="exponential")` mode (about ten lines numpy).
- **CEN-03 (2)/(3):** cap `max(100, 4k)` (~50 more k x k eigendecompositions at k=100) or Newton on
  the dual (Qi-Sun) / Anderson.
- **CEN-05:** nearest-double constants vs keeping four scipy-bit-equal literals.
- **Rule-5 exceptions** that the BEFORE default changes may need (each the user's): EWR-01 (sigma
  and gate state warm-up), EWR-02/GLM-02 (default ridge), GLM-01 (`prox` offset), GLM-03, COV-02,
  CEN-01, CEN-02, GAP-01 (held-row layout), GATE-01 -- only where a v73 fixture case uses the
  default being changed.

---

## Entries

### EWR-01 -- warm-up gate reads in-sample leverage (High; reproduced + run, confirmed twice)
- Stands: `crates/rheon-core/src/ewridge.rs:3972` (`(1.0 + edf / n).sqrt()`), `rheon-polars/src/spec.rs:3708-3718`
  (sqrt 2 default for ewridge, ar, vector_ar, hawkes), `stream/build.rs:408`. No in-flight overlap (glm's
  own gate is already out-of-sample per EXTENSION line 509).
- Class PRINCIPLE (F1). Release BEFORE: default serves first rows at 7.5/3.4/1.9x noise (k=10), 25-123x under `inf`.
- Outputs: warm-up `pred` nulls, `withheld_reason`, `sigma` move; steady state unchanged. Cand. 1 adds one f64 per
  decay instance (schema 74 field, serde default; v73 states cannot reconstruct `S3` exactly -> loader seeds or rule-5).
  Cand. 2 no layout. M.
- Fix: out-of-sample statistic per F1; `ar`/`vector_ar`/`hawkes` move with it.
- Test: Monte Carlo realised next-row rms error / noise at the first served row <= sqrt 2 (+MC tolerance) for k=3,10,50,
  no decay and H=500; just-below / just-above `n = 2 edf + 1`; equal-weight oracle `k/(n-k-1)` from
  `scipy.stats.invwishart` mean; Rust: `crate::oracle` LU for `x'G^-1x`.

### RUN-01 -- first served row under `inf`/`lam=1` is exactly determined (High; run)
- Stands: `ewridge.rs:5193` (`n_eff >= min_weight` at weight exactly `k_total`), `:3972`. Same fix as EWR-01 (cand. 2's
  denominator `n_kish - edf - 1 > 0` withholds it). BEFORE, bundled in B4. Test: under `inf` with ridge 1e-12 and 1e-6,
  first served row has `n_kish > edf + 1`, its error < 2x noise.

### RUN-02 -- `sigma` fed from own floor whatever the gates (Med; run)
- Stands: `ewridge.rs:6028-6056`, `:1521-1543`. Bears on STR-04 (other triage).
- PRINCIPLE (F1, with STR-04). BEFORE: `docs/DIAGNOSTICS.md` claims HC0 0.96-1.10, run reads 1.15-1.21 (doc misstates).
- Outputs: `sigma`, `se_coef`, `zscore`, robust meat early; if the state's sigma sums change, v73 fixtures may need rule-5. M.
- Fix: feed `sigma` the recursive residual scaled by its predictive inflation (or served rows only), per F1.
- Test: `se_coef_hc0`/true spread in [0.96, 1.10] under `inf` at default; `sigma^2` unbiased (MC) from first emitted row.

### RUN-03 -- two messages name the wrong cause (Low; run)
- Stands: `ewridge.rs:3923-3925` returns "true" (inflation reason) before any ratio when `n_eff < min_weight`;
  `stream.rs:5600-5608` says "lower ridge" to a user who set none and "1 ridge" on a jittered `ridge=0` fit.
- BUG, BEFORE (wrong reason emitted). `withheld_reason` moves to `below_min_weight` on those rows; no layout. S.
- Test: weights x1e-3 -> reason `below_min_weight`; unset ridge -> notice does not say "lower ridge" (says set
  `standardize`/relative); jittered `ridge=0` names the jitter, not "1 ridge".

### EWR-02 -- default ridge 1e-6 absolute, standardize off (High; run)
- Stands: `stream.rs:155`, `stream/build.rs:387` (`vec![1e-6]`), `ewridge.rs:3390`, `_spec.py:1585-1587`, notice
  `stream.rs:5541-5610`. Slot 7 edits other hunks of `stream.rs`.
- PRINCIPLE (F2, pattern A). BEFORE: default keeps 0.50 of the slope at sd 1e-3, 0.01 at 1e-4.
- Outputs: every default ewridge at feature variance far from 1 (< 1e-6 relative elsewhere). Needs a cfg marker
  (relative vs given) since the state stores the resolved ridge -> serde-default field; rule-5 if a v73 fixture uses
  the default ridge. Cost: one multiply per diagonal per solve, no state bytes. S-M.
- Fix: unset ridge -> `1e-6 * c_ii` on the centred diagonal (= standardize path's penalty), explicit ridge stays absolute.
- Test: predictions equal across feature scales 1e-5..1e4 to ~1e-12 at default (both sides: sd 1e-2, 1e-3, 1e-4);
  oracle scikit-learn `Ridge` on standardized features with `alpha = 1e-6 * W`, mapped back.

### EWR-03 -- uniform jitter erases small-scale coefficients (Med; run)
- Stands: `solve.rs:31`, `:290-298`, `:318`, `:337`; consumers `ewridge.rs:2480-2481` (`factor.jitter()` scalar), `:3057-3085`.
- BUG. AFTER: narrow (ridge=0, unstandardized, exact collinearity, mixed scales) and a `ReadinessWarning` names the column.
- Outputs: only jittered unstandardized solves; scalar `jitter()` consumers (evidence, Readiness, ew_class
  `diagonal_jitter`) need the per-column form. No state. M.
- Fix: `delta_i = eps * a_ii`, floor `eps * trace/k` for zero diagonals.
- Test: duplicate big column + small column at scales (1,1), (1e4,1e-4), (1e5,1e-4): small slope within 1e-3 of truth;
  oracle faer LU on `A + diag(delta)` (crate::oracle).

### EWR-04 -- own floor compared with raw weight sum (Med; run)
- Stands: `stream/build.rs:408`, `ewridge.rs:1521-1543`, `:5193`, `:5294`.
- BUG (fix form tied to F1). BEFORE: weights 1e-3 never serve in 20,000 rows; weights >= 10 serve from row 2.
- Outputs: first served row when mean weight != 1; `tests/test_weight_scale.py`'s known exception goes. Rule 8 unchanged
  (`weight_sum` emitted as is; only the own floor reads Kish). No layout. S.
- Fix: own floor `n_kish >= k_total` (as `quantile` did), or drop it if cand. 2 makes it redundant.
- Test: weight scales 1e-3, 1e-2, 1, 100: identical first served row and predictions to 1e-13 (both sides of the floor).

### EWR-05 -- `evidence` docstring absolute stop rule (Low; read)
- Stands: `python/rheon/_spec.py:1871-1872` vs `ewridge/evidence.rs:51-56` (`EVIDENCE_TOL` relative). DOC, BEFORE, S.
- Fix: "until the coefficients' L1 move is under 1e-12 of their L1 size, or 500 passes". Test: docstring pin if any.

### LIN-01 -- bounded QP tolerance floor in target units (Med-High; run vs scipy `lsq_linear`)
- Stands: `qp.rs:896-906` (`g_scale` starts 1.0), `:1145-1154`, `:870`, `:944`, `:1060`. No overlap.
- BUG. BEFORE: silent `Converged` with slopes stuck on bounds at target sd x corr < ~1e-11.
- Outputs: only wrong fits; but `g_scale` without floor tightens `tol_dual` wherever `|c| < 1` (returns targets): check
  goldens; no state. S.
- Fix: `g_scale = max_i(|c_i|,|g_i|)` (0 -> start optimal); `tol_b`, `p_norm` tests relative to `max|c_i|`; `:836` relative.
- Test: beside `extreme_feature_scales_solve_to_full_precision`, target x1e-12 and x1e12 equal to x1 up to scale;
  oracle scipy `lsq_linear` (Python), Rust: KKT check by enumeration of active sets with faer LU (`crate::oracle`).

### LIN-02 -- robust SE bread without the ridge (High; run)
- Stands: `sandwich.rs:1316-1397`, `:1178` (`fold_bread`); readers `checks.rs:665-735`, `stream.rs:5638-5642`. Clock
  form (HSP) shares the bread.
- BUG (F3 to confirm edge cases). BEFORE: 1.3-13x SE at ridge 0.03-3; via EWR-02 at default too.
- Outputs: `se_coef_hc0/hc2/hac/cluster` and HAC Walds for any material ridge; no state (P from cfg x weight sum at read). S-M.
- Fix: factorise `B + P` (P = ridge * W on slopes under "mean", x variance under `standardize`, ridge under "sum",
  0 on an unpenalised intercept).
- Test: MC se/true spread in [0.97,1.04] at ridge 1e-6, 0.03, 0.3, 3; algebraic oracle in Python with scikit-learn
  `Ridge` coefficients and numpy sandwich; Rust: faer LU on `B+P`.

### LIN-03 -- Bartlett at 2h under-reads SE (Med; run)
- Stands, cited clamp rewritten by PLAN 700: `sandwich.rs:1358`, `:2154` (clock form), `spec/diagnostics.rs:393-403`.
  Same issue as HSP-04 and FAC-01 (UPDATE) -- one owner.
- PRINCIPLE (F4). BEFORE if adopted (one line, same lags): 0.89 vs 0.96-0.98 of true spread on persistent features.
- Outputs: `se_coef_hac`, HAC Walds up to ~8%; states keep lags; no layout. S.
- Fix: trapezoid `min(1, 2(1 - l/(L+1)))` when lags come from a horizon; non-positive diagonal -> null; `wald` refuses indefinite.
- Test: MC at phi 0.98/0.5, h 10/30, n 600/4000; oracle statsmodels `cov_hac` with a custom weights function.

### LIN-04 -- lasso tol 1e-10 (Low; derived)
- Stands: `gramfit/cd.rs:48` (`sweep_tol`), `stream/build.rs:511`. TASTE-COST, AFTER (perf; outputs < 1e-3 SE; lasso
  rule-5 like the 3rd exception). S. Test: sweeps count drop, coef diff < 1e-3 SE vs 1e-10 run.

### LIN-05 -- lasso penalties in target units (Low; read)
- Stands: `gramfit/cd.rs`. TASTE-COST (new option), AFTER. S.

### LIN-06 -- rls DFBETAS full substitutions (Low; read)
- Stands: `rls.rs:831` (`leverage_in`), `:1062`. PERF, AFTER (bit-identical, free; may ride any wave). S.
- Test: bit equality of `dfbetas`/`se_coef` before and after.

### LIN-07 -- active set refactorises each iteration (Low; read)
- Stands: `qp.rs:1355`, `:1413`, `:1691`. PERF, AFTER; last-bit moves need the three-step check. M.

### GAP-01 -- column `coef_prior` under per-row `label_clock` leaks labels (High; run twice, lead)
- Stands: `bank/prior.rs:382` (`extract_prior_column`), held value now in `stream/drain.rs:268` (`own_prior`),
  guarantee text `_spec.py:1700-1720` (says no prediction sees a target early). No in-flight overlap.
- BUG, BEFORE: hard rule 2 (102 cells moved, first 40 clock units early).
- Outputs: moves only leaked cells. Full fix: 8 bytes a held row + a queue of values outliving rows -> layout change in
  schema 74 (fixtures regen); a v73 state holding rows under `label_clock` with a column prior cannot know the running max
  -> rule-5 exception (user's) unless reconstructed from the held rows' own label times. M.
- Fix: apply a row's column value only once every earlier-arrived row's label is known (running max of label time down
  arrival order); minimum now: docstring limited to a shared delay + refuse or warn on column prior under per-row
  `label_clock` (F6).
- Test: perturbation test (+1000 to one label at a time, delays {0,1,5,40}): 0 cells move before the label's known time;
  controls (upstream same `label_clock`, constant delay, `embargo`) still 0; chunk invariance 1 vs many chunks.

### GAP-02 -- prediction under `prior_weight` at the last learned row's W (Med; run, numpy oracle)
- Stands: `ewridge/settle.rs:7-11` (window-only settle), `ewridge/prior.rs:219` (`d0 = wj + tau`, also :382, :939).
- PRINCIPLE (F5; reopens TIME-RULES rule 3). BEFORE if adopted: first row after a halt predicted at slope +0.908 vs +0.115.
- Outputs: rows after gaps/embargo with a prior; no state (FitAge::Due machinery). M.
- Fix: mark the fit due when the step moved `W/(W+tau)` by more than the schedule share; solve at the read with W decayed.
- Test: the review's `prior_gap.py` case vs numpy solve of the documented system at decayed W (-0.161170); both sides of
  the share threshold; `ridge_scale="sum"` too.

### GAP-03 -- prior delay check misses `session_gap`, `weight` (Low; run)
- Stands: `bank/prior.rs:191` (`known_no_earlier`), `:303`. BUG, BEFORE (leaks 3 cells: hard rule 2). Build refusal; S.
- Fix: refuse a parent whose `session`, `session_gap`, or (under a row embargo) `weight` differ when either has a delay.
- Test: both repros refused with the difference named; equal settings accepted; perturbation test 0 cells.

### GAP2-01 -- `bank.check()` raises "defect in rheon" on one-sided bounds (Med; run)
- Stands: `constraint.rs:39-43` (bare `Vec<f64>` lo/hi), `defaults.rs:36`, `:62` (`faithful_json`). The `sgd`
  `huber_delta=inf` case may now be refused upstream for refit (`sgd.rs:976`); re-check, the bounds case stands.
- BUG, BEFORE. No fit or msgpack byte moves (`humanfloat` keys on `is_human_readable`; msgpack false). S.
- Fix: `humanfloat` on `Constraint::lo/hi` elements and `huber_delta`.
- Test: `resolved_defaults` sweep over every model with each optional bound none/one side/both; `bank.check()` passes;
  state bytes unchanged (state_encoding test).

### GAP2-02 -- Ctrl-C during eager `fit_predict` (Med; read + run)
- Stands: no `check_signals` in `crates/rheon-py/src`. TASTE-COST (GAP2-02 options above), AFTER (nothing documented wrong). M.

### GAP2-03 -- no directory fsync; CLI commit order not crash-safe (Low; traced)
- Stands: `runner.rs:2255` (`commit()`), `bank.rs:5523`, `atomic.rs:338` (`commit_durable` exists), only
  `checkpoint.rs:265` uses it; `docs/explanation/state-and-resuming.md:115` promises "commit strictly together".
- BUG, BEFORE (the doc promises what a two-filesystem power loss breaks). No outputs; one dir fsync a save (0.13 ms
  quoted). S.
- Fix: runner commits output durably, then state durably; `bank.save` doc says atomic, durable once the dir is (or
  durable too); stale-temp sweep matches any `.<name>.tmp<pid>-<token>-<seq>`.
- Test: syscall-order test via an injectable sync hook (fsync dir after each rename, output before state); stale temp of
  another dated name cleared.

### GAP2-04 -- raw conversion errors at the boundary (Low; run)
- Stands (81/85 lines identical; three cap refusals reworded by PLAN 700). BUG, AFTER, S. Fix: the spec builders'
  int/float checkers for `chunk_size`, byte caps, `check_lookahead(n)`; shortest round-trip float in messages.
  Test: each table row raises `ValueError` naming the parameter; bool refused.

### GAP2-05 -- magnitudes unchecked; kalman reason null (Low; run)
- Stands; new code (`horizon_span`, `robust_se_span`, `smooth_span`) widens it (HSP-07).
- (c) BUG, BEFORE: `withheld_reason` null on 596 of 600 null predictions breaks OUTPUTS.md's contract;
  `kalman.rs:405`/`:465` ("sized again"). Give to the TS-01 owner (same file). S.
- (a)(b)(d) TASTE-COST (refuse vs warn), AFTER.
- Test (c): `revert_half_life<=1e-3` on clock steps -> every null pred has a reason (or the spec is refused).

### GAP2-06 -- merge tie causality by listing order (Low; run)
- Stands: `python/rheon/polars/stream.py` merge docstring, `docs/how-to/merge-streams-by-the-clock.md:20`.
- DOC, BEFORE (cheap; the natural order `[quotes, trades]` silently gives same-stamp carry). Argument = TASTE, AFTER.
- Test: doc example runs (doctest) and matches `join_asof(allow_exact_matches=False)` for the strict order.

### GLM-01 -- `ftrl` prior does not age (High; run)
- Stands: `ftrl.rs:398` (`penalties`, base = beta/alpha), `:431` (`weight_of`), `_spec.py` ftrl (~:3265-3275).
- PRINCIPLE (F7; reopens 2026-09-29 decision and task 569). BEFORE: 1% event at 14.5% (H=100) at defaults; the how-to's
  `beta=0.1, l2=0` still 3.1%.
- Outputs: every decayed ftrl (nothing at `inf`). No new state, but v73 ftrl states continue differently unless
  `prox` is offset at load by `beta/alpha * lam^age` (age unknown in state?) -> likely rule-5 exception (user's). M.
- Fix: start `prox` at `beta/alpha` and drop `base` from the decayed rate; intercept out of l1/l2 (as glm, expectile, ewridge).
- Test: intercept-only rare event 1%/5% at H 50/100/1000 within MC error of truth; `half_life=inf` equal to river's
  `FTRLProximal` to the bit (existing parity); oracle river (already the parity oracle) and statsmodels `GLM`
  with `freq_weights=lam^age` for the decayed MLE limit.

### GLM-02 -- `huber`/`quantile` raw-unit ridge (Med-High; run)
- Stands: `robust.rs:2655` (`a[i2*kk+i2] += self.cfg.ridge`), `_spec_robust.py:26`, `:549` (`standardize=False`).
- PRINCIPLE with EWR-02 (F2). BEFORE: slope kept 0.46/0.50 at sd 1e-3.
- Outputs: default huber/quantile at non-unit features; cfg stored -> rule-5 only if a v73 fixture uses defaults. S.
- Fix: as F2 decides (relative `ridge * diag(C)` or `standardize=True`, task 607 precedent).
- Test: scale invariance 1e-4..1e4 at defaults; oracle statsmodels `RLM(HuberT)` and `QuantReg` on the same rows (ridge ~0).

### GLM-03 -- `sgd` constant lr 0.01 (Med; run)
- Stands: `stream/model_cfgs.rs:2107` (`unwrap_or(0.01)`), `_spec_gradient.py:161-207`, `sgd.rs` `lr_shared`.
- PRINCIPLE (F8). BEFORE: memory ~100 rows whatever `half_life`; excess error 0.12 vs 0.007 (k=20, H=1000).
- Outputs: sgd under a half-life; cfg resolved/stored -> rule-5 check. S.
- Fix: finite half-life -> `inv_scaling, power=1, learning_rate=1`; none -> keep constant.
- Test: excess/noise vs EW-OLS theory `(1-lam)(k+1)/2` at k 5/20/50, H 100/1000; oracle `ewridge` at the same half-life
  and scikit-learn `SGDRegressor` for the constant-rate path.

### GLM-04 -- conformal p-value exp2 per entry (Med perf; read)
- Stands: `conformal_variants.rs:718` (`p_value_at`). PERF, AFTER. Stored weights rescaled to an origin -> layout
  meaning change (schema step, v73 loader rescales); last-bit moves. M. Measure: ns/row at 500 and ~10,900 entries.

### GLM-05 -- stale formula and figure in two records (Low; read)
- Stands: `conformal_variants.rs:30-36` (`+1` where code uses `w_t`), `docs/records/ISOTONIC-DESIGN.md:154` (8,000 vs
  6,553). DOC, BEFORE (module doc misstates), S.

### COV-01 -- shrinkage toward `mu * I` (High; run)
- Stands: `shrink.rs:165-233` (`mu = tr/p`), callers `ewcov.rs`, `ewclass.rs`; text `_spec.py` (~:3585-3597, :3799-3836),
  `docs/how-to/choose-a-covariance-type.md:76-80` (recommends it).
- PRINCIPLE (F9) for the target and defaults; DOC now. BEFORE: corr 0.9 read 0.11-0.14 at a 100x unit ratio, silent;
  the docstring's "same at every scale" misstates for per-feature scale.
- Outputs: new target option; `ew_class` default change moves its outputs; LW diagonal needs a standardized fourth moment
  (schema 74 field; v73 states keep `mu I`). M-L.
- Fix: `shrinkage_target="diag"` (OAS on R from packed moments, no state; LW standardized fourth moment), steer docs.
- Test: equivariance under per-feature rescaling (corr equal to 1e-12); oracle scikit-learn `OAS`/`LedoitWolf` on
  standardized data scaled back, and `LinearDiscriminantAnalysis(shrinkage="auto")` for ew_class.

### COV-02 -- default `mi` plug-in bias (Med; run)
- Stands: `spec/dependence.rs:16`, `:81`; `dependence.rs:105` (`default_bins`), `:147`; `_spec_dependence.py`.
- PRINCIPLE (F10, quick). BEFORE: independent columns read 0.04-0.09 nats (Gaussian |rho| 0.30-0.41).
- Outputs: default dependence output; rule-5 check (cfg stores measures?). S.
- Fix: default `["mi_mm"]`; optional null mean/sd `sqrt(2(Bx-1)(By-1))/(2 n_e)`.
- Test: independent columns mean within 2 SE of 0 at windows 100/300/1000, H 50/200/1000; oracle scikit-learn
  `mutual_info_score` on the same bins plus Miller-Madow by hand; null sd vs scipy `chi2`.

### COV-03 -- `mp_edge` equal-weight edge (Low-Med; run in part)
- Stands: `python/rheon/corr.py:1324`. DOC BEFORE (say `n` is equal-weight; Kish `n` is first order only); mode
  TASTE AFTER. S. Test: bisection edge vs the paper's table (2.358 at m/n_kish 0.25); MC count of noise eigenvalues.

### COV-04 -- PCA refresh every row (Low; read)
- Stands: `ewcov.rs:4270`. TASTE-COST, AFTER (house convention). S-M. Chunk invariance kept (budget on weights).

### COV-05 -- xi tie text stale (Low; read)
- Stands: `dependence.rs:54` ("arrival order (oldest first)"), `docs/records/DEPENDENCE-DESIGN.md:56`. DOC, BEFORE, S.

### CEN-01 -- bandit ridge absolute, never decayed (High; run)
- Stands: `bandit.rs:104` ("never decayed"), `:340-342`; `_spec_bandit.py:27` (`ridge: float = 1.0`). TREE-02 (alpha)
  in the TREE triage touches the same builder.
- PRINCIPLE (F11). BEFORE: context ignored at feature scale <= 1e-3 (regret 0.98 = context-free).
- Outputs: every bandit at non-unit features; 2k doubles a group (schema 74 field; v73 states keep absolute ridge ->
  rule-5 check). M.
- Fix: `A_0 = ridge * diag(1, s_1^2..s_k^2)` from a pooled running spread.
- Test: slope ratio ~1 and regret equal across scales 1, 1e-2, 1e-4; oracle scikit-learn `Ridge(alpha=ridge)` on
  standardized context per arm for the arm's coefficient.

### CEN-02 -- krls `gamma = 1/k` (Med; run)
- Stands: `_spec_krls.py:22`, `krls/kernel.rs`. PLAN 701 (kriging study, not before release) will read krls defaults.
- PRINCIPLE (F12). BEFORE: predicts the mean at spread 1e-3 and >= 10.
- Outputs: krls default at non-unit features; k+1 doubles; schema field; rule-5 check. M.
- Fix: `gamma = 1/(k v)` frozen at a condition, not a count; health field for "no admissions"/"cap at once".
- Test: atoms and tail RMSE equal across spreads 1e-3..1e3; oracle scikit-learn `KernelRidge(kernel="rbf", gamma=1/(k var))`
  on the window.

### CEN-03 -- `corr.nearest` silent cap (Med; run)
- Stands: `python/rheon/corr.py:270-272` (`tol=1e-8, max_iter=100`). (1) BUG BEFORE: warn (`RuntimeWarning`) when the cap
  stops the run. (2)/(3) TASTE AFTER. S. No outputs move for (1).
- Test: k=10 converges, no warning; k=100 stressed block hits cap, warns; oracle statsmodels
  `stats.correlation_tools.corr_nearest` / min eigenvalue >= -tol.

### CEN-04 -- solve schedule every row at `inf`/`lam` (Med; run)
- Stands: `spec.rs:3787` (`solve_share_default`), `:3799`; `ewridge.rs:6117`; `stream/build.rs:404`, `:495`;
  `stream/model_cfgs.rs:1858`, `:1966`. TASTE-COST (F14 for the principle), AFTER: speed only; predictions within
  0.09 SE rms. Interacts with RUN-01 (first served row one later). S. Measure ns/row at k 5/20/50 (budgets).

### CEN-05 -- constants (Low; run)
- Stands; one copy moved (`cluster/gmm.rs:599`). AFTER, DOC/cosmetic. Likelihoods move 1 ulp; keep scipy-equal four
  per user. S. Test: digit test over one `const` per quantity in `special.rs`.

### CEN table leads (not confirmed by the review; AFTER)
- **CEN-T1** `hmm/conjugate.rs:112,127,165,212` `(cvd0 + g).max(1e-5)` in weight units (EWR-04's family): check whether
  it binds under small weights; fix as a share of total decayed weight.
- **CEN-T2** `dist_fit/gamma.rs:489-490` start-value floor 1e-12 in data units: binds only for mean < 1e-8.
- **CEN-T3** `root.rs:134-137` `invert(abs_tol=2e-12)` in the unknown's units (scipy's brentq default): three digits at
  1e-9 unknowns; bracket-relative default is a TASTE item.
- Table 1/2 otherwise point to findings above or other areas (TREE-02/03/08, REG-05).

### Patterns A and B in these areas
- **A (absolute constants):** EWR-02, GLM-02, RUN-05, EWR-03, EWR-04, LIN-01, LIN-05, CEN-01, CEN-02, COV-01, GLM-03,
  CEN-03, CEN-T1/T3. Ask Fable once (F2) for the rule; then each batch applies it.
- **B (large-sample statistics at small samples):** EWR-01 (+RUN-01/02), COV-02. STR-04 (other triage) shares RUN-02's fix.

### GATE (EXTENSION, glm gate; in-flight slot 7 overlaps)
- **GATE-01** (High; run, 3 builds): rows served while the capped recursion climbs (`glm.rs` WAITING_CAP; slot 7
  `identified_at_mut` still returns true while `waits(j)`). PRINCIPLE (F13), BEFORE (Poisson mean 1e6: 28 rows off by >e).
  Outputs: first rows of every log-link glm. M. Test: served rows' `|log(pred)-eta|` <= 1 at means 1..1e6 (both sides);
  oracle statsmodels `GLM` fit on the rows seen.
- **GATE-02** (Med; run): `reads_row_inflation` (`spec/diagnostics.rs:308`) true for glm under `emit_error_inflation`
  -> `emit_breaks` outputs change. BUG, BEFORE: gate on `has_linear_leverage()`. S. Test: glm breaks identical with and
  without `emit_error_inflation`.
- **GATE-03, GATE-04**: answered by slot 7 (Pearson dispersion; flat-feature infinity and decayed `rho q + (1-rho)a'Pa`).
  At merge, re-run the EXTENSION's `g02_units.py` and `g03_firstmove.py` cases as tests.
- **GATE-05** (Low; run): `w_target <= 0` answers identified (slot 7 keeps it). BUG, BEFORE (S, after slot 7):
  no weight = not identified. Test: min_weight=0 first row withheld.
- **GATE-06** (Low; perf): two refactorizations a row; slot 7 adds a backward solve where `rho < 1`. PERF, AFTER;
  re-time on slot 7's result.
- **GATE-07** (Low): "exceeds 1.65 / 2.3" at `s^2 = 1` are 1.6487 / 2.2565 (slot 7 keeps the text). DOC, BEFORE, S.
