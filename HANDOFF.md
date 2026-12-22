# Handoff, 2026-12-22

This document hands rheon back to the next agent cleanly after **Waves 0–4** on `rheon-dev/rheon`.
It assumes only a shell, git, `gh`, Rust (stable), `uv`, and Python 3.12+. Everything named below
lives in the repository, in `.claude/coord/`, or on GitHub (`rheon-dev/rheon`).

Read in this order:

1. `CLAUDE.md` (repo root): canonical project rules (binding on every agent).
2. `docs/records/PLAN.md`: active design and open task list (now slimmed to `~307 KB`, `104` open tasks; `grep` your task numbers — completed tasks live verbatim in `docs/records/PLAN-ARCHIVE-1.md`..`PLAN-ARCHIVE-14.md`, indexed in `docs/records/PLAN-INDEX.md`).
3. `docs/records/AGENT-WORKFLOW.md`: slots, load limits, quick/gate tiers, ABBA timing, and CI rules.
4. `docs/TESTING.md`: test tiers, traps, oracles, budgets, and load limits.

---

## 1. State at handoff

- **Released:** `2.2.0` is the latest release on PyPI. The next release is `2.3.0` (no `2.2.1`; the user, 2026-12-18).
- **`main`:** at **`750ed1d77`** (`750ed1d770c86426a617df5b3192ac0a62cd3aa1`), synced with `origin/main`, `rheon/main`, and the root checkout `/Users/hgilde/rheon`. Every push passed the full unpiped `scripts/gate.sh --extended` on the exact push SHA.
- **Schema:** `SCHEMA_VERSION = 76` (unreleased; `RELEASED_SCHEMA_VERSIONS = &[61, 62, 63, 64, 67, 72, 75]`).
- **Rule 5 exceptions (`docs/records/STATE-CONTINUATION.md`, counted in `CLAUDE.md`):** **95** (added `#92`–`#95` under the user's `2026-12-21` grant of all Rule 5 exceptions on the Decision List; zero `v61..v75` fixture bytes were modified).
- **What landed across Waves 0–4 (`5ad67f53e..750ed1d77`, closing 38 open tasks: 142 → 104):**
  - **Wave 0 (`4730dab70`):** Added Antigravity bridge files (`AGENTS.md`, `.agents/`) referencing canonical `CLAUDE.md` / `.claude/` without duplicating rules.
  - **Wave 1 (`8f79eb24a`):**
    - `ordinal`: **PLAN 876** (cancellation-free strictly positive observed Newton `H_obs` + `O(k²)` `add_observed_row`, 0 cap hits on hard cloglog fits) and **PLAN 845** (uniform `1/C` prior damping `I_0(x̄)`, short-HL cloglog failed steps `262 → 0`).
    - Fixed the `target_weight.rs` flake recursively inside `bits()` (casting nested `Categorical` inside `DataType::Struct` to `String`).
    - Applied `Budgets 50784838918` (9 new unreleased-model instruction budgets).
    - Split the 3 files at the 260 KB cap cleanly (`glm.rs` → `glm/{cfg,refit}.rs`; `bank.rs` → `bank/fit.rs`; `state_fixtures.rs` → `state_fixtures_extra/{windows_cases,stream_ops}.rs`).
  - **Wave 2 (`9eb2ccda5`):**
    - `tobit` (unreleased v76): **PLAN 858** (`mid2` `O(d²)` continuity term + PSD-preserving Option A curvature, `0/1,050` stalls), **PLAN 856** (all-one-sided runaway refusal pinned by `877`'s `informed()`), **PLAN 851** (decayed start-buffer eviction, `NotIdentified`/`NotConverged` wait reason, drop accounting & post-limit retry lag), **PLAN 852** (freeze exact rows ahead of censored rows in `Tobit::slide`), **PLAN 855** (clamp conformal bounds + realized `coverage`/`width`/`winkler` to `[L, U]`), **PLAN 857** (exclude crossed & `[L, U]`-covering no-op brackets from `summary().rows_learned` / `last_learned` with zero non-bracket overhead), and **PLAN 828** (`tobit` `O(1)` running buffer decay factor).
    - `ordinal` (unreleased v76): **PLAN 846** (stored `gram`/`frozen_gram`/`frozen_score` in linear gap coordinates `γ = (θ_0, d_1, …, d_{q-1}, β)`, 0 extra state bytes, rare-class cloglog Cholesky refusals **`279 → 0`**).
    - `multinomial` (unreleased v76): **PLAN 860** (zero-alloc SIMD `llt_lanes` up to `f=80` + blocked `faer` Cholesky & stripped batched gate solves in `Work`, **1.43×–5.03×** faster on arm64, **-54.74%** Linux x86-64 Valgrind instructions; filed follow-up **PLAN 878** for `<10× glm` at `C=10, k=20`), **PLAN 866** (refuse unconverged room fits + reuse cached factor in `predict`).
    - `glm`: **PLAN 872** (shrink-only clip-bounded 1D Bernoulli proximal row step guard when `!waiting && |moved| > 1.0`, zero released fixture movement).
    - Applied Wave 1 CI tightenings (`instructions.ordinal` `-7.38%`, 14 `second_opinion_ordinal` oracle metrics).
    - **Lossless `PLAN.md` archival & context hygiene:** Moved all 237 unarchived `[x]` tasks verbatim into `PLAN-ARCHIVE-12..14.md`, moved all 733 completed 1-line stubs into `docs/records/PLAN-INDEX.md`, added targeted-reading guidance in `CLAUDE.md` (lines 12–15), and slimmed `AGENTS.md` / `.agents/agents/*.md`.
  - **Wave 3 (`703841b16`):**
    - `glm`: **PLAN 814** (`identity` & `sqrt` links with 240-digit `mpmath`-certified non-convex cubic/quartic global minimizers in `glm/prox.rs`, `worst_ulps <= 2.85`), **PLAN 873** (`rescale` rows' share `Λ`, default `1.0` on `v61..v75`, **Rule 5 #92**), **PLAN 874** (fixed `bank/drain.rs` refit-return accounting & multi-`half_life` sibling coordination, kept `over_budget` on grouped returning specs with Rule 3/parallelism proof, documented `refit_budget=inf`).
    - `hoeffding_tree_regressor`: **PLAN 784** (drift adaptation sharing `tree_drift.rs` verbatim, `emit_n_replaced: bool = False` mirrored onto `hoeffding_tree_classifier`, `denom > 8 * EPS * n` 1-row Kish guard, River `FriedmanDrift` oracle).
    - `rls`: **PLAN 792** completed (`rls` prior credit with conservative `k - q` under constraints, `O(1)` fast-path gate bypass, faer LU oracle).
    - **PLAN 829** (`refit_rule::plateaued` updated to `libm::pow(kept, 0.65)`), **PLAN 822** (closed-cohort `half_life` caution in `docs/how-to/fit-a-hazard-model.md`).
    - Applied Wave 2 CI tightening (`instructions.multinomial` `-54.74%`) and closed 6 provably dominated studies (`844`, `863`, `843`, `862`, `850`, `820`; `809` already `[x]`).
  - **Wave 4 (`750ed1d77`):**
    - `ordinal` & `multinomial` (unreleased v76): **PLAN 841** (gap-cut SPD Woodbury 2nd-order bias + `slide_rows` fix, 26%–60% tighter oracle grids, 0 state bytes), **PLAN 861** & **PLAN 865** (0-alloc packed scalar `(C-1)×(C-1)` Woodbury 2nd-order bias + `slide_rows`/`n_frame` fixes + weight-unit-scaled multi-slide Firth freeze point, 0 state bytes).
    - `tobit` (unreleased v76): **PLAN 854** (zero-byte Fisher `n_eff,gate` with stale-`θ` guard + exact `2×2` `Cov(z'γ, ln θ)` closed-form `2 R_Tobit` gate, opening bracket-only & varying-limit 0-exact streams while keeping all-at-fixed-`L` groups `not_identified`).
    - `quantile`: **PLAN 821** (**Rule 5 #93**, granted 2026-12-21): `SignedEwQuantile(32, 6)` centered MAD (`<= 6,368 B`, 24% smaller than old `8,384 B`) + vanishing *conquer* rate `min(1, ((k + ln max(n,1))/n)^0.4)` over true Kish `n`; `quantile(0.9)` vs `QuantReg` bias dropped `2.53–2.96 SE → 0.05–0.22 SE`. Added `stats::` to `.github/workflows/cpu-paths.yml` `SDE_TESTS`.
    - `expectile` & `glm`: **PLAN 828** completed (**Rule 5 #94**, granted 2026-12-21): `O(1)` running `decay` factor on refit buffers (80-digit `mpmath` verified tighter than iterated multiply).
    - `sarima`: **PLAN 786** (**Rule 5 #95**, granted 2026-12-21): unified undecayed parameter-coordinate RPEM + exact Levinson–Szegő Fisher-metric congruence `R <- T R T'` on MA/SMA blocks (`ar1_096` `4.94 → 0.19 SE`, `ar1_sma4`/`ima11` `1.55 → 0.58 SE`) + `<76` pullback loader with unit-circle/finiteness guards + `sarima_estimated_constrained.rs` fixture.
    - Applied Wave 3 CI tightening (3 `convergence.glm` oracle metrics) and closed 7 verified shipped/false-premise backlog tasks (`707`, `708`, `709`, `731`, `769`, `771`, `777`).

---

## 2. User rulings recorded during this session (`2026-12-21`)

1. **Rule 5 exceptions GRANTED (`2026-12-21`):** The user granted **all** Rule 5 exceptions on the active Decision List:
   - Already landed: `#92` (`873`), `#93` (`821`), `#94` (`828`), `#95` (`786`).
   - **Still granted and ready to build next (no need to re-ask):** **`PLAN 864`** (Rule 5 impact on released `glm(family="binomial")`) and **`PLAN 802`** (Rule 5 impact on `ewridge` `prior_weight` & `bandit` `scale_free`).
   - *Important:* New Rule 5 exceptions discovered later in the older backlog (e.g. `PLAN 760` `huber` Newton row, `U1` below) were NOT part of that list and still require user approval.
2. **Standing autonomous mandate (`2026-12-21`):** Continue autonomously through Waves 5–6, new models, and the older backlog. Keep items needing the user parked without stalling progress, and **always run a first-principles review before bringing any question to the user**.
3. **Note on `PLAN 794 (1)`:** Already closed before this session via `PLAN 797` (`#50/#83/#84`) and `PLAN 798` (`#86`). Only `PLAN 794 (2)` (3 extra v2.1.0 bank fixtures) remains open.

---

## 3. Ready-to-build autonomous queue (blueprinted & Carbon-pre-checked in `.claude/coord/`)

All blueprints below were mathematically derived and (where noted) independently second-opinioned before coding. You can execute them directly in clean non-overlapping waves:

### Wave 5 (pre-`v2.3.0` + granted Rule 5 items)
- **`PLAN 864` (`glm(binomial)` + `multinomial` predictive KL serving gate — Rule 5 GRANTED):**
  - Full blueprint + Carbon second opinion: `.claude/coord/decisions-fp/MEMO.md` (§2) and `.claude/coord/decisions-fp/CARBON-SECOND-OPINION.md` (D2 fixes 1–4 — **read Carbon's fixes first!**).
  - Exact Expected Excess Log-Loss `R(η̂, s) <= R_cut(max_se)` (`R_cut(1.0) = 0.0937095` nats) using link-clipped log-space KL + split panel GL12 (`<= 2.9e-7` error over `[-40,40] × [1e-6,1e6]`) on `glm(binomial)`, and 1-vs-rest `R_ovr = Σ_c (1 - p̂_c) R_logit(...)` on `multinomial` (exact at `C=2`, exact Taylor limit, 0 blind spots at `C >= 5`, `O(Cf)`). Eliminates `"2 SEs"` completely.
- **`PLAN 802` (remaining weight-unit priors: `kalman`/`ewridge`/`bandit` — Rule 5 GRANTED):**
  - Blueprint + Carbon pre-check: `.claude/coord/wave5-786-802/REPORT.md` and `.claude/coord/wave45-carbon-precheck/REPORT.md` (**Catch E: 0-saved-byte `#[serde(skip)] tau: Option<f64>` on `ewridge`'s `System` fixes negative diagonal `-44,091` under deferred solves!**).
  - *Split warning:* `crates/rheon-core/src/ewridge.rs` is at `259,810 B` (190 B margin) — extract a cohesive block first!
- **`PLAN 789` (`rcov` opt-in spot covariance — user approved 2026-12-18, FP-settled):**
  - Blueprint: `.claude/coord/wave4b-analysis/` + `.claude/coord/decisions-fp/MEMO.md` (§6).
  - Allow `spot_bandwidth` without `group_close`/`group`/`block_rows`; `spot_kind: "plain" | "lag1" | None = None` defaulting to `"lag1"` (exact `(1 + λ_i)/2` irregular-clock cancellation + `psd` repair, `S/D` clock denominator) under `kind="kernel"|"preavg"` and `"plain"` under `kind="plain"`. Zero Rule 5 impact (`Option` fields skipped when `None`).
- **`PLAN 825` & `PLAN 826` (online bagging/boosting wrappers — unreleased schema 76, 0 Rule 5 cost):**
  - Blueprint: `.claude/coord/wave4a-analysis/` + `.claude/coord/decisions-fp/MEMO.md` (§8.1).
  - `825`: `DrawStream::child(self, stream_id)` avoiding `hat/regressor.rs`'s `j_high` lane; remove `bootstrap_sampling` refusal.
  - `826`: Add `Lasso` (single-penalty only), `Glm` (regressor + binary classifier via probability averaging + `PoolCalibrator`, refusing `offset`/`exposure`), `Robust` (`Huber` & `Quantile` with `aggregation="mean"` default, `median` opt-in), `Expectile`, `Isotonic`, `SgtClassifier`, `SgtRegressor`, `AmRules`.
- **`PLAN 794 (2)`:** Generate the 3 remaining v2.1.0 bank fixtures (`bank_robust_se_warming`, `bank_stale_prior`, `bank_label_window`) when disk allows (~10–15 GB temporary v2.1.0 build).

### Wave 6 (New Models & Older Backlog)
- **`PLAN 840` (`dynamic_factor` idiosyncratic AR(1) errors — unreleased v76, 0 user blockers):**
  - Blueprint: `.claude/coord/new-models-plan/REPORT.md` (§1) — exact collapse to `m = r(p+1)` + `HeldCap`-bounded tail for gaps `> p` (`~23 KB`, matches `statsmodels.DynamicFactor(error_order=1)` to `8.88e-16`), exact Cochrane-Orcutt PX-ECM + independent-AR(1) LRT null.
- **`bars.rs:1312` `finish()` flush-order bug** (uncovered in `new-models-plan/REPORT.md` §4 F3: flushes by group key instead of `time_close`, breaking `cross_*`).
- **Older backlog (`705–777`, all 50 tasks triaged in `.claude/coord/backlog-705-777/REPORT.md`):**
  - Zero-Rule-5 autonomous tracks ready in order: **Wave A** (`752` `kmeans`/`hmm` condition start via `WarmStart::Fixed`, `776` opt-in decayed `half_space_trees`, `765` `ExactSum` cache, `747(2)` Loewner edf chain); **Wave B** (`759` `refit_budget` doubling, `745-A` incl. `GRD-03` leakage bug); **Wave C** (top cost re-checks `738` hot-first windows, `740` packed `ew_cov`, `734` GARCH fallback starts, `726` NB Beta recurrence, `709b`, `762` free algo passes); **Wave D** (`770`, `775`, recipes `705`/`713`/`714`/`715`/`717`/`719`, `711` bench).

---

## 4. Parked User Decision List (do NOT decide without the user)

Everything below has already passed first-principles review (full proofs in `.claude/coord/decisions-fp/MEMO.md`, `.claude/coord/new-models-plan/REPORT.md`, `.claude/coord/backlog-705-777/REPORT.md`):

| # | Item | Question / Trade-off |
|---|---|---|
| **D4** | `PLAN 824` (`window_size` on online bagging) | Boosting is permanently refused from first principles (non-exact sequential weights). Bagging is exact, but only 3/11 bases have windows and every-row windows (`M=10..25, W=500..5000`) need **2.1 MB–2.5 GB** (`10×–9,600×` over `256 KiB` cap). **(A, rec)** keep refusing (`half_life`+ADWIN) vs **(B)** opt-in under strict `max_state_bytes`. |
| **D11** | `PLAN 790` (decaying robust scatter, approved `2026-12-18`) | First principles rules out `"tyler"` as default (`center=True` refused on `"tyler"` due to `k/d²` singularity) and selects `center=True` default. Confirm model name **`robust_scatter`** and unified `kind="huber" \| "student_t" \| "tyler"` defaulting to **`"huber"`** (`q=0.9`, Fisher-consistent Gaussian $\Sigma$) vs **`"student_t"`**. |
| **D15** | `PLAN 830` (`local_poly`) & `817` (Hamilton MAR) | `830`: row-as-query only vs also fixed `query=[...]` grid; confirm Scott default `bandwidth=None` & `coef` emission. `817`: `ar_form="mean"` on `hmm` (rec, 0–150 B in `spec.rs`, 12.4× Cappé state reduction) vs standalone `markov_ar`. |
| **D16** | Upstream `statsmodels 0.15.0` bug & `816` F1–F5 | Upstream bug found in `statsmodels 0.15.0` (`MarkovAutoregression._conditional_loglikelihoods` reshapes `variance` to `(K,1,1)` instead of `(K,)+(1,)*(order+1)`, corrupting `order>=2, switching_variance=True` by `0.426` llf — user's to file per `CLAUDE.md`). Also scope `816`'s F1/F2/F4/F5 LazyFrame ergonomics (F3 `bars.rs` bug can be fixed autonomously). |
| **U1–U4** | Backlog Rule 5 / trade-offs (`.claude/coord/backlog-705-777/REPORT.md`) | **U1:** `PLAN 760` (`huber` Newton row, unblocks `823`, needs a new Rule 5 exception — rec YES). **U2:** `747(3)` skip `ewridge` solves below `min_weight` (rec NO globally). **U3:** `762` budget raise only if free algo passes aren't enough. **U4:** future Rule 5 check after prototyping `755`/`757`/`721`. Also optional non-blocking follow-up from `802`: whether nonlinear `kalman` EKF/UKF should treat weights as `w/m` vs exposure counts. |
| **D6 / D7** | Operational | **D6:** cutting `v2.3.0` (`release.yml` + PyPI approval). **D7:** remote branch `hgilde-patch-1` (user's to delete). |

---

## 5. Watch items & housekeeping

- **CI on `750ed1d77` (Wave 4, just pushed):**
  - Watch `CI`, `Budgets`, `Oracles`, `Benchmark`, `CodeQL`, and `Mutants` on `750ed1d77`.
  - **Expected tighten-only CI runs on `750ed1d77`:** `Oracles` should tighten ~17 improved `ordinal`/`multinomial` metrics from `841`/`861`/`865` (and possibly `quantile`/`sarima` from `821`/`786`); `Budgets` may tighten `expectile_k20_slide` / `glm` from `828` or note `ordinal`/`multinomial` deltas from `841`/`861` — inspect and apply `measured.json` with Wave 5.
  - Prior Wave 3 (`703841b16`) CI: `CI`, `Budgets`, `Benchmark`, `CodeQL` all passed; `Oracles` was tighten-only (3 `convergence.glm` metrics, already applied in Wave 4 `4a5d3ff4b`).
  - **`refs/mutants/tested`:** currently at `4730dab70`. Wave 1's `Mutants` (`50863388036`) was running in the single-push concurrency group while later pushes' pending `Mutants` runs supersede each other cleanly, so `750ed1d77`'s `Mutants` run will test the cumulative `4730dab70..750ed1d77` diff once `50863388036` completes.
- **Files near the 260,000-byte source cap (`tests/test_repo_hygiene.py`):**
  - `crates/rheon-core/src/ewridge.rs` (`259,810 B` — split before `PLAN 802`!)
  - `crates/rheon-core/src/lasso.rs` (`259,716 B`)
  - `crates/rheon-core/tests/cases/mod.rs` (`259,108 B`)
  - `crates/rheon-core/src/ewridge/tests.rs` (`257,182 B`)
  - `crates/rheon-core/src/bocpd.rs` (`256,722 B`)
  - `crates/rheon-polars/src/stream.rs` (`256,374 B` — split `stream/persist.rs` before `830`/`790`)
  - `crates/rheon-polars/src/spec.rs` (`252,057 B` — split `spec/validate.rs` before `830`/`790`)
- **Worktrees, slots, and disk:**
  - Root checkout `/Users/hgilde/rheon` is clean on `main` (`750ed1d77`).
  - All 4 shared slots (`.claude/slots/1..4`) are **FREE**; `scripts/coord_check.sh` is **clean**.
  - Slot 1 keeps warm `target/release` + `target/test-opt` (debug & dev-wheel cleared; Slots 2–4 `target/` cleared) with **`~64 GiB` free on `/`**.
  - Remote branch `hgilde-patch-1` left untouched (user's to delete).
  - Antigravity-specific bridge files live in `AGENTS.md` and `.agents/`; `CLAUDE.md` and `.claude/` remain canonical.
