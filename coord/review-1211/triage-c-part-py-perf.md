# TRIAGE-C, part: PY-01..10, RUN-07, PERF-01..06 (checked against rheon/main 2e11f3983)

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
