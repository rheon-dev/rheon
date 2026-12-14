<!-- kind: record -->
# Second Update of the 2026-12-11 Review: Status of Each Earlier Finding (2026-12-13)

*Scope:* The second half of the review's second update, whose summary and new findings are in [REVIEW-2026-12-11-UPDATE-2.md](REVIEW-2026-12-11-UPDATE-2.md). This record has an entry for each of the 188 entries on file, as it stands at `main`'s commit `2e0494b`: the review's 99 findings and 10 run items, the 36 filed by its update and the 43 filed by its extension. An entry says whether the 159 commits from `2e11f39` to `2e0494b` fixed the finding, how that was checked, the evidence under both builds, and what is left. After each area's entries come what the area read and ran, the change's own claims put to the test, what was checked and found sound, and the leads not confirmed. No code was changed.

*Status:* As the reviewers wrote it on 2026-12-13. Nothing in it has been put to the owner.

## How to read this record

- **An entry's heading** is the finding's id and its status at `2e0494b`. The line under it gives the finding's title as filed, with a link to it in its own record. "Checked" says run (the scripts named, under the builds at `2e11f39` and at `2e0494b`) or read (the cited code at both commits). Then come what the finding said and what the owner changed, the evidence, and what is left.
- **The status words.** "Fixed" is against the finding as filed: its own script no longer shows it, or its cited text was put right. Where a heading says "fixed for" one case and "stands for" another, the entry is counted fixed in part. "Fixed in part as at `2e11f39`" is a finding the extension already found fixed in part and this change did not touch. "Changed in size" is a finding that stands with other numbers.

| Status at `2e0494b` | Entries | Checked by run | By reading |
|---|---|---|---|
| Fixed | 62 | 53 | 9 |
| Fixed in part | 38 | 35 | 3 |
| Fixed in part as at `2e11f39`, no change since | 3 | 2 | 1 |
| Stands, changed in size | 3 | 3 | 0 |
| Stands, cited code moved and nothing else | 1 | 0 | 1 |
| Stands | 81 | 44 | 37 |
| All | 188 | 137 | 51 |

- **A fix with a defect of its own** is still counted fixed. The defect is a new finding in [REVIEW-2026-12-11-UPDATE-2.md](REVIEW-2026-12-11-UPDATE-2.md), and the entry names it.
- **Ids.** An earlier finding's id links to its entry in this record. The line "Filed as" links to the finding itself. The ids RDG, GRD, LRV, KAL, SEQ, DRF, GLF, SPL, ENS, BKR, SHR, RVL, TKT, CLK, PIN and STC are this update's new findings and link to the other record.
- **Builds.** "b3", "before" and "the older build" are the build at `2e11f39`. "b4", "after" and "the newer build" are the build at `2e0494b`. In a file's name, "b1" and "b2" are the builds at `47f0246` and at `52bab89`. "The last pass" is the extension of 2026-12-12, and "this pass" is this update.
- **Paths and line numbers** are those of the repository at `2e0494b`.
- **Working files.** `scratch/u5-<area>/<name>` and bare script names are this update's working files, which like the review's are not in the repository. An output named `<script>.b3.out` or `<script>.b4.out` is that script's output under the one build or the other.
- **"I"** in an area's section is that area's reviewer. One entry, [EWR-03](#ewr-03), was written by the lead and says so.

## Where each entry is

Eighteen areas. Fifteen took the change by theme, and each has the earlier findings that its part of the change answers or bears on. The last three took 86 of the findings that no changelog entry names.

| Area | Entries | Fixed | Fixed in part | Stand |
|---|---|---|---|---|
| [Ridge and noise gate](#area-rdg) | 10 | 7 | 2 | 1 |
| [Grid selection, priors and the bounded fit](#area-grd) | 8 | 7 | 1 | 0 |
| [Long-run variances under a horizon, and the robust sandwich's bread](#area-lrv) | 7 | 5 | 2 | 0 |
| [Kalman filter and smoothers](#area-kal) | 8 | 5 | 3 | 0 |
| [Breaks and correlation change](#area-seq) | 10 | 3 | 3 | 4 |
| [Drift detectors, `bocpd` and `gmm`](#area-drf) | 4 | 3 | 1 | 0 |
| [`glm`, `ftrl` and `sgd`](#area-glf) | 9 | 5 | 3 | 1 |
| [Trees: split rules and observers](#area-spl) | 4 | 2 | 2 | 0 |
| [Tree ensembles and half-space trees](#area-ens) | 5 | 1 | 4 | 0 |
| [Bandit and KRLS](#area-bkr) | 4 | 2 | 1 | 1 |
| [Covariance, shrinkage and dependence](#area-shr) | 5 | 3 | 0 | 2 |
| [Volatility: `rcov`, `realized`, `garch`, `dcc`](#area-rvl) | 6 | 2 | 1 | 3 |
| [Python toolkit: forecast comparison, `gram`, `corr`, `sim`, `ops.ewm_quantile`, `aicc`](#area-tkt) | 10 | 4 | 5 | 1 |
| [Clock rings, state caps, bank checks and the command line's commit order](#area-clk) | 7 | 4 | 3 | 0 |
| [Pinned defaults, older saved states and the hard rules](#area-pin) | 5 | 1 | 2 | 2 |
| [The extension's tree and forest findings](#area-stc) | 21 | 0 | 0 | 21 |
| [The findings the changelog does not name, first part](#area-rest-1) | 26 | 4 | 4 | 18 |
| [The findings the changelog does not name, second part](#area-rest-2) | 39 | 4 | 4 | 31 |
| All | 188 | 62 | 41 | 85 |

<a id="area-rdg"></a>
## Ridge and noise gate (RDG)

*10 entries. The area covers the noise gate's out-of-sample form, the relative ridge and `standardize`, in `ewridge`, `ar`, `huber` and `quantile`. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-rdg).*

<a id="ewr-01"></a>
### EWR-01: fixed

Filed as [EWR-01](REVIEW-2026-12-11.md#ewr-01): The default noise gate reads the in-sample leverage `edf/n_kish`; a fresh row's is `edf/(n - edf - 1)` in warm-up, so the gate opens where the error is 3 to 11 times the noise

- Checked: run (`ewr01_gate.py`, `ewr01_edge.py`, `lead_checks.py`, `ewr01_steady.py` under both
  builds; `rdg_ar.py`, `rdg_sigma.py`).
- It said the gate read the mean leverage of rows already fitted, so the first served rows
  carried errors of many noise sds. The owner changed the default statistic to the error of a
  row not yet seen, `sqrt(1 + edf/(n_kish - edf - 1))` (`crates/rheon-core/src/inflation.rs:68`,
  `ewridge.rs:3903-3975`; entry "The noise gate of `ewridge`, `ar`, `vector_ar` and `hawkes`
  reads a row the fit has not seen, …").
- Evidence (ten features and an intercept, rms of error over noise sd at the first served row):
  `2e11f39` first serves at 11 rows learned (no decay) with 26.6, and 7.49, 3.44, 1.91, 1.42 at
  12, 13, 16, 23 rows; `ewr01_edge.py` 25.6 at the default and 123.2 at `ridge=1e-12`.
  `2e0494b` first serves at 23 rows (24 with decay or `ridge=0`) with 1.417, then 1.218 at 33
  and 1.168 at 44; 1.4 at every ridge in `ewr01_edge.py`. `ar` with 8 lags: 7.49 at the first
  served row before, 1.342 after. Three features: 2.99 before, 1.39 after.
- Left: the statistic is now conservative under decay and unequal weights ([RDG-04](REVIEW-2026-12-11-UPDATE-2.md#rdg-04)), and the
  first served row reads 1.520 with t(3) features (`rdg_sigma.py` case d), above the limit of
  1.414 it was admitted under; the entry states the Gaussian assumption.

<a id="run-01"></a>
### RUN-01: fixed

Filed as [RUN-01](REVIEW-2026-12-11.md#run-01): Under `half_life=inf` or `lam=1` with any ridge above 0, the first prediction `ewridge` serves comes from an exactly determined fit

- Checked: run (same scripts as [EWR-01](#ewr-01)).
- It said a default fit served rows whose error was many times the noise. Same change as [EWR-01](#ewr-01)
  plus the first solve waiting on Kish's size (`ewridge/warmup.rs:63`).
- Evidence: as [EWR-01](#ewr-01); the worst first-served-row figure I measured at `2e0494b` on Gaussian
  features is 1.417 (limit 1.414).
- Left: nothing at the finding's inputs.

<a id="ewr-04"></a>
### EWR-04: fixed for `ewridge` and `ar`; the same shape remains in `huber` and `quantile`

Filed as [EWR-04](REVIEW-2026-12-11.md#ewr-04): The model's own default floor `k_total` is compared with the raw weight sum, so the default readiness depends on the unit of the weights

- Checked: run (`ewr04_weights.py` under both builds; `rdg_weights.py`, `rdg_scale.py`).
- It said the first solve compared a sum of weights with a count of unknowns, so the unit of
  the weights decided when, or whether, a fit was served. The first solve now waits on Kish's
  size (`ewridge/warmup.rs:63`, same entry as [EWR-01](#ewr-01)).
- Evidence: `2e11f39`: weights times 1e-3 never served in 20,000 rows, times 1e-2 first served
  at row 2073, times 0.1 at 115, times 1 at 12, times 10 and more at row 2 (rms of the first
  three served rows 5.95). `2e0494b`: every scale from 1e-3 to 1e4 first serves at row 24,
  19,976 rows served, predictions agree to 7e-14, rms of the first three served rows 0.703.
- Left: `huber` and `quantile` at weights times 1e-3 serve no row on either build ([RDG-06](REVIEW-2026-12-11-UPDATE-2.md#rdg-06)).

<a id="run-02"></a>
### RUN-02: fixed in part

Filed as [RUN-02](REVIEW-2026-12-11.md#run-02): `sigma` is fed from the model's own floor whatever the gates are set to, and `sigma_y` is emitted while `pred_y` is null

- Checked: run (`ewr01_sigma2.py`, `lin02_baseline.py` under both builds; `rdg_sigma.py`).
- It said `sigma` was folded from residuals of an unready fit and read far too high for
  hundreds of rows, and was emitted before any prediction. The owner divides each residual by
  the row's deflator before folding and reports the predictive scale
  (`ewridge/warmup.rs:187`, `:263`; `ewridge.rs:6050-6110`; same entry).
- Evidence (sigma squared over the true noise variance, mean / median over streams): row 200:
  5.391 / 1.527 before, 1.062 / 1.060 after; row 1000: 1.856 / 1.128 before, 1.011 / 1.011
  after. `se_coef_hc0` over the sd of the coefficient: 1.15-1.21 before, 1.01-1.07 after.
- Left: `sigma` is still emitted on rows whose prediction is withheld (first `sigma` at row
  14, first prediction at row 23) and is the same under the three gate settings, which the
  entry keeps by design. The deflator is exact only at equal weights with no material ridge
  ([RDG-02](REVIEW-2026-12-11-UPDATE-2.md#rdg-02)), and `se_coef` now reads high during warm-up ([RDG-03](REVIEW-2026-12-11-UPDATE-2.md#rdg-03)).

<a id="run-03"></a>
### RUN-03: fixed

Filed as [RUN-03](REVIEW-2026-12-11.md#run-03): Two messages name the wrong cause

- Checked: run (`ewr03_jitter.py`, `ewr04_weights.py` under both builds).
- It said the withheld reason and the notice text pointed the user the wrong way (a weight
  floor reported as noise; "lower ridge" under `ridge=0`). Small weights are now served, so the
  reason no longer arises; under `ridge=0` the notice reads "0.499 data and 0.501 solver jitter
  (ridge is 0)" (`crates/rheon-polars/src/stream/support_notice.rs:180-211`; first entry).
- Left: nothing found.

<a id="run-05"></a>
### RUN-05: fixed

Filed as [RUN-05](REVIEW-2026-12-11.md#run-05): The ridge-dominance notice can never fire under `half_life=inf`

- Checked: run (`glm02_warn.py` under both builds; `rdg_notice.py`).
- It said no support notice could fire without decay. `2e11f39`: 0 notices under
  `half_life=inf` on every input. `2e0494b`, `half_life=inf`: an explicit `ridge=1e-6` on a
  feature of sd 3e-4 fires in `ewridge` ("0.0814 data and 0.919 ridge"), `huber` (0.0756) and
  `quantile` (0.0472); `ridge_factor=2.0` fires (0.333 / 0.667); a constant column fires ("0
  data and 1 ridge") (`support_notice.rs:89-143`; first entry).
- Left: the notice cannot fire on a duplicated pair ([RDG-05](REVIEW-2026-12-11-UPDATE-2.md#rdg-05)). The earlier script at defaults no
  longer exercises the trigger (support 0.999999), which is the ridge fix showing.

<a id="ewr-02"></a>
### EWR-02: fixed

Filed as [EWR-02](REVIEW-2026-12-11.md#ewr-02): The default `ridge = 1e-6` is an absolute number in the features' squared units while `standardize` defaults to off, so on returns-scale features the default shrinks the slopes by 50 to 99.99%

- Checked: run (`ewr02_scale.py`, `lead_ridge.py` under both builds; `rdg_scale.py`,
  `rdg_dead_col.py`).
- It said the default penalty was an absolute 1e-6 on the variance, so a feature in small units
  was shrunk away. The default is now `ridge_factor * c_ii`, solved in correlation coordinates
  (`crates/rheon-core/src/ewridge/relative.rs:115-140`; first entry).
- Evidence (share of the true slope kept, feature scales 1e-2 … 1e-5): 0.990, 0.498, 0.082,
  0.0099, 0.0002 before; 1.00000 at every scale from 1e-5 to 1e4 after, predictions agreeing to
  3.3e-14. `rdg_scale.py`: predictions and coefficients agree to 6e-14 across feature scales
  (1e-5, 1e-2, 1, 1e4 mixed), target scales 1e-6 and 1e6, weights times 100, with and without
  decay and without an intercept; `2e11f39` shows relative differences of 1.1 to 3.2 there.
- Left: nothing for `ewridge`. [EWR-03](#ewr-03) still stands under `ridge=0` (`ewr03_jitter.py` at
  `2e0494b`: slope 1.481 against 10,000); at the default all scales are right.

<a id="glm-02"></a>
### GLM-02: fixed for scale; worse for `quantile` on a column that rarely moves

Filed as [GLM-02](REVIEW-2026-12-11.md#glm-02): `huber` and `quantile` default to `standardize=False` with `ridge=1e-6` in the features' squared units, so a feature of sd 1e-3 keeps half its slope and one of sd 1e-4 keeps 1%

- Checked: run (`glm02_ridge_scale.py` under both builds; `rdg_scale.py`,
  `rdg_sparse_flag.py`).
- It said the absolute default ridge shrank `huber` and `quantile` slopes on small-unit
  features. Same change as [EWR-02](#ewr-02), through `robust.rs:2886` and `:3009`.
- Evidence: kept share at feature sd 1e-3 and 1e-4: 0.5 and 0.0099 under the old rule; at
  `2e0494b` `huber` 0.9993 and `quantile` 0.9995 at every sd.
- Left: the default now sends every default `quantile` fit through the scaled band system,
  which gives a rarely moving column a slope in the millions ([RDG-01](REVIEW-2026-12-11-UPDATE-2.md#rdg-01)).

<a id="ewr-05"></a>
### EWR-05: fixed

Filed as [EWR-05](REVIEW-2026-12-11.md#ewr-05): The `evidence` docstring gives an absolute stopping rule; the code's is relative

- Checked: read. The `evidence` docstring now states the stopping rule the code applies
  (`python/rheon/_spec.py:1899-1900`; first entry).

<a id="ewr-03"></a>
### EWR-03: stands

Filed as [EWR-03](REVIEW-2026-12-11.md#ewr-03): The jitter ladder adds `eps * trace/k` to every diagonal entry, so on a mixed-scale design the first rung erases the small-scale coefficients while the condition check, done in equilibrated coordinates, passes the result

- Checked: run (the review's `ewr03_jitter.py`, unchanged, under both builds; `scratch/u5-ridge-gate/ewr03_jitter.b3.out`, `ewr03_jitter.b4.out`).
- What the finding said: the jitter ladder adds one amount to every diagonal entry, so on a design of mixed scales its first rung erases the small-scale coefficients while the condition check passes the result. The owner changed nothing in the ladder. The default ridge is now relative to each column's scale ([EWR-02](#ewr-02)), and that changes when the ladder is reached.
- Evidence: under `ridge=0` and under `ridge=1e-12`, with feature scales of 10,000 and 0.0001 and a noise sd of 0.5, the slope on the small-scale feature reads 1.481 against a true 10,000, with a residual rms of 1.1152, on both builds. At the default ridge the build at `2e11f39` read 97.86 (residual rms 1.1055), and the build at `2e0494b` reads 9927 with a residual rms of 0.5002, at every scale tried.
- Left: the finding as filed, for a fit that asks for no ridge or a negligible one. At the default it no longer shows.
- This entry is the lead's. The area's reviewer ran the script and gave its numbers under [EWR-02](#ewr-02).

### RDG: what was read and run

Read closely at `2e0494b`: `crates/rheon-core/src/ewridge/relative.rs`, `ewridge/warmup.rs`,
`ewridge/bread_penalty.rs`, `inflation.rs:50-85`, `ewcov.rs:75-99`, the centred solve, the gate
and the sigma fold in `ewridge.rs` (`:2685-2715`, `:3255-3470`, `:3903-3975`, `:6050-6110`),
`robust.rs:2880-3090` (the band system and the band scales), and
`crates/rheon-polars/src/stream/support_notice.rs` and `stream/unmet.rs`. Skimmed:
`spec/warmup_rules.rs`, `python/rheon/_spec.py` around the `ridge`, `ridge_factor` and `evidence`
keywords. Changelog entries read in full: the relative default ridge with its notices, the bound
gate with the Kish first solve and the deflated `sigma`, and the two performance entries for
them. Not reached: `hawkes` and `vector_ar` (only `ar` was run), the `evidence` path, the grid.

Run: every earlier script named below, unchanged, under the `2e11f39` build and the `2e0494b`
build (`run_old.sh`, logs `run_old.b3.log`, `run_old.b4.log`; outputs `<script>.b3.out` for
`2e11f39` and `<script>.b4.out` for `2e0494b`), and thirteen scripts of my own (`rdg_*.py`), each
under both builds except `rdg_sparse_trace.py` (`2e0494b` only) and the two numpy-only
simulations `rdg_fold_sim.py` and `rdg_worstcase.py`. Two earlier scripts stop with an index
error under `2e0494b` (`ewr01_sigma.py`, `ewr04_pattern.py`): both read a row that is now
withheld, which is the fix showing, not a fault of the library.

### RDG: the change's own claims, tested

- "The default ridge of `ewridge`, `huber`, and `quantile` scales with each feature's
  variance …": equivariance across feature, target and weight scales: `rdg_scale.py`,
  `ewr02_scale.py`: held to 6e-14 for all three specs (served output of `huber` and `quantile`
  aside, [RDG-06](REVIEW-2026-12-11-UPDATE-2.md#rdg-06)).
- Same entry, zero-variance columns take the dropped-column rule: `rdg_dead_col.py`,
  `rdg_notice.py`: held for `ewridge` (a flat column keeps its last slope, revives within the
  noise, and a constant column is named by the notice). Did not hold for `quantile` on a column
  with no band support ([RDG-01](REVIEW-2026-12-11-UPDATE-2.md#rdg-01)).
- Same entry, notices under `half_life=inf`: `rdg_notice.py`: held; silent under
  `ridge_scale="sum"` as stated.
- "The noise gate … reads a row the fit has not seen …": first served row near `sqrt(2)`:
  held (1.417, `ewr01_gate.py`; 1.342 for `ar`).
- Same entry, "equal weights are the worst case at a given Kish size": `rdg_worstcase.py`:
  held on eleven profiles (ratio of truth to bound 0.22 to 1.00).
- Same entry, first solve at Kish's size at weights from 1e-3 to 100: `ewr04_weights.py`,
  `rdg_weights.py`: held (row 24 at every scale).
- Same entry, "`sigma` and `zscore` on scale from the first fit": `rdg_sigma.py`: held at equal
  weights and the default ridge; did not hold under `ridge=1`, `ridge=10` or lognormal weights
  ([RDG-02](REVIEW-2026-12-11-UPDATE-2.md#rdg-02)).
- "Variance-relative default ridge … adds zero measurable per-row overhead on default
  cadences": `rdg_time.py`, one thread, two runs at `2e0494b`, default against `ridge=1e-6`,
  best of seven: 673.7 against 679.4 and 697.2 against 696.5 ns a row at five features; 1053.8
  against 1032.2 and 1160.9 against 1113.3 at twenty; solving every row 4140.8 against 3887.3
  and 3931.5 against 3890.2. Not contradicted; the two runs differ from each other by more than
  the variants do, so shared cores cannot resolve it further.
- "The bound noise gate and the deflated `sigma` cost `ewridge` about 14 to 18 ns a row at one
  target": `rdg_time.py`, `2e11f39` against `2e0494b` at an explicit ridge: 668.1 against
  679.4 and 696.5 ns a row at five features, 1019.4 against 1032.2 and 1113.3 at twenty. Could
  not test: the claimed size is about 2% of a row and the run-to-run spread here is 3% to 10%.

### RDG: checked and found sound

- A feature flat at a non-zero value for 200 to 4,000 rows, then moving, at half-lives 5 to 20
  (`rdg_dead_col.py`): the relative default keeps the slope (0.22 to 0.29 against 0.25) and the
  first moving row errs within the noise; the absolute default at `2e11f39` forgot the slope
  and erred by 250 when the flat value was 1000.3.
- Rows of weight zero carrying wild values learn nothing and do not move the first served row
  (`rdg_weights.py`, 23 rows of positive weight, 1.393).
- The factor 1e-6: in correlation coordinates the condition number is at most about `k/f`,
  1e7 at ten features, far inside double precision; the penalty matters only for pairs
  correlated above about 0.9999. I found no derivation that fixes 1e-6 over 1e-8 (the root of
  machine epsilon is 1.5e-8), and no input where the difference shows.
- `ridge_factor` of 1 or more is named by the notice (0.333 / 0.667 at 2.0).
- The gate under `ar` (`rdg_ar.py`) and at three features (`lead_checks.py`).

### RDG: leads not confirmed

- Notice rates in `huber` (21 of 200 streams) and `quantile` (115 of 200) with t(3) features
  and an explicit ridge placed at an `ewridge` share of 0.5 to 0.55: their own systems have
  lower shares (0.4748, 0.3628), so these are not shown to be false alarms.
- Whether `se_coef` and the robust `se_coef_*` columns are scale-equivariant under the relative
  default: `rdg_scale.py` compares predictions and coefficients only; the bread's penalty
  (`ewridge/bread_penalty.rs`) reads as matching the solved matrix.
- A no-intercept fit with a user's own column of ones: by reading, its raw second moment is
  positive, so it is penalised like any feature on both builds; not run.
- `hawkes` and `vector_ar` under the new gate: not run.
- The first served row with t(3) features (1.520 against a limit of 1.414): one configuration,
  2,000 streams; the size at other tail weights was not measured.
- `rdg_gate_decay.py` labels one column "gate reading"; it is the median of the per-row
  `error_inflation_y` column, not the gate's own average. The figures quoted above as the
  gate's are the "bound form" column.

<a id="area-grd"></a>
## Grid selection, priors and the bounded fit (GRD)

*8 entries. The area covers grid selection's scoring memory, priors and their label timing, the bounded fit. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-grd).*

*Scripts and outputs are in `scratch/u5-grid-prior/`; `<script>.b3.out` is the build at `2e11f39` (before), `<script>.b4.out` the build at `2e0494b` (after).*

<a id="str-01"></a>
### STR-01: fixed

Filed as [STR-01](REVIEW-2026-12-11.md#str-01): `emit_selected` ranks a half-life grid by errors averaged over different memories, so the shortest half-life wins by noise; one common scoring memory removes almost all of the loss

- **Checked:** re-ran the finding's script `str01_grid.py` unchanged under both builds; rebuilt
  the new score in numpy from the bank's own columns and compared row by row (`grid_rules.py`).
- **What the finding said, what changed:** each slot of a half-life grid was ranked on its own
  `sigma²`, an average over its own memory, so the shortest half-life won by noise. The entry
  **A grid's `emit_selected` and `emit_averaged` rank every slot on one memory, and read among
  the slots that predict** gives each slot a score at one memory for the spec
  (`crates/rheon-polars/src/stream/selection.rs:28-41`, default at
  `spec/warmup_rules.rs:226-258`, ranking at `bank/assembly.rs:557-600`).
- **Evidence** (stationary stream, grid 25/100/400, the finding's seeds):

  | | before | after |
  |---|---|---|
  | selected MSE, best fixed slot 1.0243 | 1.0434 | 1.0244 |
  | share of rows served from the shortest slot | 41% | 0.1% |
  | slot changes per 1,000 rows | 88.2 | 6.6 |
  | excess of the selection over the best fixed slot, x1e-4, 4 seeds | 190.2 ± 3.3 | 1.9 ± 2.0 |
  | same, switching stream, 3 seeds | +224.9 ± 40.1 | -138.5 ± 5.5 |

  The after column equals the finding's own "common memory 400" numpy rows (1.8). In
  `grid_rules.py` the library's `selected_<t>` equals the rebuild on 11,995 of 11,995 rows and
  `pred_<t>__selected` to the bit.
- **What is left:** the default memory in two corners, filed as [GRD-01](REVIEW-2026-12-11-UPDATE-2.md#grd-01) and [GRD-02](REVIEW-2026-12-11-UPDATE-2.md#grd-02) below.

<a id="str-02"></a>
### STR-02: fixed

Filed as [STR-02](REVIEW-2026-12-11.md#str-02): `average_eta = 1` ignores how much evidence the scores hold, so the default average is worse than hard selection; the likelihood gives `eta = W/2`, which helps only once the scores share a memory

- **Checked:** re-ran `str02_eta.py` unchanged under both builds; derived the weight's
  exponent under precision weights; compared `pred_<t>__averaged` with a numpy rebuild.
- **What the finding said, what changed:** `average_eta = 1` ignored how many rows the scores
  hold. The default is now half the rows the least-scored ranked slot holds
  (`bank/assembly.rs:579-600`), applied to the score relative to the best one.
- **Evidence** (excess over the best fixed slot, x1e-4, 4 seeds): default average before
  247.6 ± 47.5, after -4.0 ± 1.6 (the finding's "common memory, eta W/2" row: -3.8). Under the
  after build a given `average_eta` of 1, 10, 72, 289 costs 176.2 ± 21.5, 33.9, -0.6,
  -3.7 ± 1.0: the default sits at the flat end. `pred_<t>__averaged` equals the rebuild to
  8.9e-16.
- **What is left:** nothing found. The row count counts a row whatever its weight; that is the
  likelihood's exponent when weights are inverse variances (checked on paper), and was not
  tested for weights that mean something else.

<a id="str-03"></a>
### STR-03: fixed

Filed as [STR-03](REVIEW-2026-12-11.md#str-03): `pred_<t>__selected` is null on every row where the slot with the lowest `sigma` is withheld by a gate, although other slots predict and `pred_<t>__averaged` is filled

- **Checked:** re-ran the gated cases of `str01_grid.py` and `str02_eta.py` under both builds.
- **What the finding said, what changed:** the selection was null wherever the lowest-`sigma`
  slot was withheld. The ranking now runs over the slots whose prediction is finite on the row
  (`bank/assembly.rs:531-600`).
- **Evidence:** `min_weight = 100`: `pred_<t>__selected` null while the 400 slot predicts on
  2,768 of 4,890 rows before, 0 after; default gates: 1 row before, 0 after. In
  `grid_rules.py` (default gates, five half-lives) the selection is null on 5 of 12,000 rows:
  the four rows before any slot predicts, and the first row every slot predicts, where no
  score holds an error yet.
- **What is left:** nothing found. A null on the one row with no evidence is the honest
  answer.

<a id="str-04"></a>
### STR-04: fixed in part

Filed as [STR-04](REVIEW-2026-12-11.md#str-04): Under a long memory `sigma` is the plain mean of squared warm-up errors, which are several times the noise, so `zscore`, the drift scale and the ranking read 6 to 40% too wide for the first thousand rows; the tree already holds the unbiased estimator

- **Checked:** re-ran `str04_sigma.py` (modes `inf` and `h200`) unchanged under both builds.
- **What the finding said, what changed:** under a long memory `sigma` averaged warm-up errors
  that are several times the noise. The grid entry names this finding, but the change that
  moves the numbers is the entry **The noise gate of `ewridge`, `ar`, `vector_ar` and `hawkes`
  reads a row the fit has not seen, their first solve waits on Kish's size, and their `sigma`
  folds each residual over its row's deflator** (`crates/rheon-polars/src/stream.rs:616`).
  The grid no longer ranks on `sigma` at all unless `selection_half_life = "own"`.
- **Evidence** (median of `sigma` over the true one-step scale):

  | case, row | before | after |
  |---|---|---|
  | `half_life = inf`, k = 3, rows 30 / 100 | 1.37 / 1.15 | 1.03 / 1.01 |
  | `half_life = inf`, k = 10, rows 30 / 100 / 300 / 1000 | 2.11 / 1.41 / 1.16 / 1.06 | 1.23 / 1.06 / 1.02 / 1.01 |
  | `half_life = inf`, k = 30, rows 100 / 300 | 2.09 / 1.43 | 1.20 / 1.05 |
  | `half_life = 200`, k = 10, `sigma` median at rows 30 / 100 / 300 (true scale 1.27 / 1.06 / 1.02) | 1.79 / 1.27 / 1.09 | 1.23 / 1.06 / 1.02 |
  | sd of `zscore` over 50 rows, `half_life = 200`, rows 100 / 300 | 0.81 / 0.92 | 1.02 / 1.00 |

- **What is left:** at k = 10 and k = 30 `sigma` still reads 20 to 23% wide over the first
  three times k rows under an infinite memory, and is right within 6% from ten times k. The
  size is a fifth of what it was; the deflator's area owns the remainder.

<a id="gap-01"></a>
### GAP-01: fixed

Filed as [GAP-01](REVIEW-2026-12-11.md#gap-01): a column `coef_prior` under `label_clock` hands the fit labels that are not yet known

- **Checked:** re-ran `gap01_check.py`, `causal_prior3.py`, `causal_prior3b.py` unchanged under
  both builds; wrote `prior_causal.py`, which perturbs labels and counts the cells of the
  reading fit that move before each label's own time, over eight delay patterns.
- **What the finding said, what changed:** a row's value in a column `coef_prior` was applied
  at the row's release although it may hold later rows' targets. The entry **A column
  `coef_prior` under a label time that differs by row no longer hands the fit labels that are
  not yet known** applies a row's value only where its label time is the newest seen so far
  (`crates/rheon-polars/src/bank/prior.rs:602-640`).
- **Evidence** (cells moved before the perturbed label's time, before -> after):
  `gap01_check.py` case A 102 -> 0; `causal_prior3.py` 135 and 99 -> 0 and 0; delays of
  0/1/5/40 rows 79 -> 0; grouped and weighted with zero weights 68 -> 0; two labels 500 and
  300 late 382 -> 0; 40-late labels in a frame that also has labels that never arrive
  45 -> 0; delays 0/4/25 with ties 37 -> 0; controls 0 -> 0. The prior is not inert: cells
  moved after the label's time stay in the thousands (3,114 in the first pattern). Chunks of
  1 and 7 rows give the same cells in every case.
- **What is left:** a label that never arrives still reaches the reader ([GRD-03](REVIEW-2026-12-11-UPDATE-2.md#grd-03)). The rule
  drops the row's own value on 76% of rows in the 0/1/5/40 pattern and 56% in the two-late
  pattern; the value used then trails by at most one out-of-order stretch, which is the price
  of knowing only the column and not what is in it.

<a id="gap-02"></a>
### GAP-02: fixed

Filed as [GAP-02](REVIEW-2026-12-11.md#gap-02): under `prior_weight` a prediction is made at the weight of the last learned row, not decayed to the row predicted

- **Checked:** re-ran `prior_gap.py` and `prior_gap_embargo.py` unchanged under both builds;
  wrote `prior_age.py`, which compares every prediction with a direct weighted least squares
  that carries the prior as pseudo-rows of weight `prior_weight`, the data weights decayed to
  the predicted row's clock.
- **What the finding said, what changed:** the fit was solved at the last learned row's
  weight, so after a gap the prior's share was too small. The entry **`ewridge` with
  `prior_weight` under a finite decay settles its fit at the predicted row's clock** adds the
  read-time decay and a re-solve when the clock alone has moved the data share
  (`crates/rheon-core/src/ewridge/settle.rs:172`, `:207`, `:327`).
- **Evidence:**

  | | before | after |
  |---|---|---|
  | `prior_gap.py`, prediction after a gap of 5,002 (decayed reference -0.161170) | -0.750931 | -0.161170 |
  | `prior_age.py`, solve every row: largest gap between library and direct fit, gap of 150 | 1.50 | 4.9e-15 |
  | same: capped gap of 5,000; uneven steps; embargo 10; weights 0/0.5/1/3; prior without the intercept | 1.52; 0.50; 2.05; 1.30; 1.47 | 4.9e-15; 1.9e-15; 1.7e-15; 1.3e-15; 4.4e-15 |
  | default solve schedule, gap of 150; uneven steps | 1.50; 0.50 | 4.9e-15; 1.9e-15 |
  | `solve_every = 5` clock units: largest gap, share of rows above 1e-6 | 0.78, 98% | 0.79, 74% |

  Two zero-weight rows inside the gap are predicted at their own clock exactly and change no
  other row's bits. Chunks of 1 and 7 rows: 0 cells differ. A perturbed row first moves the
  row after it.
- **What is left:** under a slow `solve_every` the fit is as stale as that schedule allows,
  by the entry's own design (the re-solve fires on the share's movement, not on every read).
  `weight_sum` keeps reading the undecayed weight on rows inside a gap (14.9 across the gap in
  `prior_gap_embargo.py`), which the entry records.

<a id="gap-03"></a>
### GAP-03: fixed

Filed as [GAP-03](REVIEW-2026-12-11.md#gap-03): the prior's delay check compares the delays but not everything their clocks are counted on

- **Checked:** re-ran `causal_prior4.py` and `causal_prior2.py` unchanged under both builds;
  wrote `delay_clock_pairs.py`, which builds parent and child pairs that differ in one delay
  clock setting at a time, including settings that cannot act on the data given.
- **What the finding said, what changed:** two embargoes were compared by length and clock
  but not by what the clock is counted on. The entry **A `prior_from` parent, or a `seqtest`,
  whose embargo is counted on a delay clock that runs another way than its reader's is refused
  for a new bank** compares `session`, `session_gap`, `restart_after_step_back`,
  `on_step_back`, and `weight` where there is no clock
  (`crates/rheon-polars/src/bank/prior.rs:236-315`).
- **Evidence:** parent `session_gap` 50 with child 1: before, the child moved 3 clock units
  after the label under an embargo of 10; after, refused ("session_gap is 50 on "p" and 1 on
  "c""). Parent unweighted with a weighted child on a row embargo of 5: before, 3 cells early;
  after, refused.
- **What is left:** the comparison is for equality, so it also refuses the direction in which
  the parent can only learn later ([GRD-04](REVIEW-2026-12-11-UPDATE-2.md#grd-04)).

<a id="lin-01"></a>
### LIN-01: fixed

Filed as [LIN-01](REVIEW-2026-12-11.md#lin-01): The bounded solver's tolerances have an absolute floor in the target's units, so on a small-scale target it reports `Converged` with coefficients left on their bounds

- **Checked:** re-ran `lin01_qp.py` and `lin01_warn.py` unchanged under both builds; wrote
  `bounded_scale.py`, which scales target and features over 26 and 12 decades against a
  reference solver on the unit-scale problem; read the solver's remaining constants.
- **What the finding said, what changed:** the stopping tolerances were floored at 1 in the
  target's units. The entry **A bounded fit on a target of very small scale is solved, not
  left on its bounds** takes the scales from the problem
  (`crates/rheon-core/src/qp.rs:870-920`: no floor of 1 on the gradient's scale).
- **Evidence:**

  | | before | after |
  |---|---|---|
  | `coef_min = 0`, target sd 1e-11: coefficients over the scale | `[0, 0.4012, 0, 0, 0, 0]` | `[0.644, 0.3899, 0.1971, 0, 0, 0.0886]`, as at scale 1 |
  | non-negative fit, relative error at target scales 1e-14 / 1e-12 / 1e-10 | 1.0 / 1.0 / 1.4e-2 | worst 1.8e-14 over 1e-14 to 1e12, feature scales 1e-6, 1, 1e6 |
  | box scaled with the problem | 1.33 at 1e-14 and 1e-12 | worst 1.4e-14 |
  | `coef_min = 0, coef_sum = 1`, target and features scaled together, 1e-12 | all coefficients 0, sum 0 | sum 1.000000000000, within 2.6e-10 of the reference |
  | powers of two (2^-40, 2^40, 2^-400) | 2^-40 differs | same bits after dividing by the scale |

- **What is left:** nothing found. The constants that remain absolute sit on quantities with
  no unit (eigenvalues of the unit-diagonal matrix) or on a degenerate all-zero equality row
  (`qp.rs:836`).

### GRD: what was read and run

- Changelog entries read in full: **A grid's `emit_selected` and `emit_averaged` rank every slot
  on one memory, and read among the slots that predict**; **A grid's one scoring memory adds a
  score a slot**; **`ewridge` with `prior_weight` under a finite decay settles its fit at the
  predicted row's clock**; **A bounded fit on a target of very small scale is solved, not left on
  its bounds**; **A column `coef_prior` under a label time that differs by row no longer hands the
  fit labels that are not yet known**; **A `prior_from` parent, or a `seqtest`, whose embargo is
  counted on a delay clock that runs another way than its reader's is refused for a new bank**.
- Code read closely: `crates/rheon-polars/src/stream/selection.rs` (whole),
  `spec/warmup_rules.rs:196-340` (the scoring memory's default and checks),
  `bank/assembly.rs:531-640` (`absorb_derived`: the ranking and the average),
  `stream.rs:4960-5065` (where a score is read and folded), `rheon-core/src/ewridge/settle.rs`
  (whole), `ewridge/prior.rs:1-330`, the diff of `rheon-core/src/qp.rs` and its remaining
  constants, the diff of `rheon-polars/src/bank/prior.rs` (`delay_clocks_differ`,
  `mark_stale_priors`, `restore_latest_label`, `known_no_earlier`).
- Skimmed: `stream/label_delay.rs`, `stream/chunk_out.rs`, `ewridge/bounded.rs` (4 changed lines).
- Run under both builds: the earlier findings' own scripts unchanged (through `run_earlier.sh`), and
  `bounded_scale.py`, `prior_age.py`, `prior_causal.py`, `delay_clock_pairs.py`,
  `weight_dir.py`. Run under the
  after build only: `grid_rules.py`, `grid_fair.py`, `grid_inf_member.py`, `grid_long_best.py`,
  `grid_catchup.py`.
- Not reached: the Rust unit tests of these files, `spec/pinned.rs` (another area's), the
  `seqtest` half of the delay-clock refusal beyond its message.

### GRD: the change's own claims, tested

| Claim (entry) | Result |
|---|---|
| "on a stationary stream 41% of rows were served from it" and the fix (grid entry) | held: 41% before, 0.1% after (`str01_grid.py`) |
| selection null on 2,768 of 4,890 rows under a weight gate, now filled (grid entry) | held: 2,768 before, 0 after |
| about 2.8e-4 on a steadily drifting stream at the default memory (grid entry) | held: 2.8 ± 1.6 x1e-4 over 8 seeds of 40,000 rows (`grid_long_best.py`) |
| the score is out of sample, the same in any chunking, untouched by zero-weight rows (grid entry) | held: 0 cells at or before a perturbed row; 0 cells differ for chunks of 1, 7, 500; 0 cells differ with 150 zero-weight rows inserted (`grid_rules.py`) |
| the default average is the weight's own `eta` and beats `eta = 1` (grid entry) | held: -4.0 ± 1.6 against 176.2 ± 21.5 x1e-4 |
| the bounded fit matches a reference from 1e-14 upward (bounded-fit entry) | held, and wider: within 1.8e-14 relative from 1e-14 to 1e12 at three feature scales |
| "a row whose label never arrives is never learned and changes nothing" (column-prior entry) | held for the reader's own learning; not for what the column carries ([GRD-03](REVIEW-2026-12-11-UPDATE-2.md#grd-03)) |
| the column prior moves no cell before a label's time (column-prior entry) | held on eight patterns of delay, one of them grouped and weighted |
| refusal messages name the setting and both values (delay-clock entry) | held ("session_gap is 50 on "p" and 1 on "c"") |
| fits without `prior_weight` are unchanged to the bit (prior-clock entry) | not tested |
| the score's cost per row (timing entry) | not tested |

### GRD: checked and found sound

- The score as defined: the library's chosen slot equals a numpy rebuild from the bank's own
  prediction columns on every one of 11,995 rows, the selected prediction to the bit, the
  average to 8.9e-16.
- Ties and order: read in the code, the comparison is a strict less-than over slots in slot
  order, so the first slot wins an exact tie whatever the chunking; no tie was constructed.
- Weight scale: every weight times 1,000 leaves the chosen slot unchanged on every row and
  the average within 3e-14.
- `eta` as half the least row count: under inverse-variance weights this is the exponent of
  the Gaussian likelihood ratio of two slots, so the average is the posterior mean it claims.
- Under `embargo = 5` a label first moves the selection 5 rows later, never sooner.
- The aged prior's algebra: equal to direct weighted least squares with the prior as
  pseudo-rows to 5e-15 across a gap, a capped gap, uneven steps, an embargo, uneven and zero
  weights, with and without the intercept in the prior.
- The re-solve threshold on the clock alone is a tolerance on how far the fit can have
  moved, tied to the solve schedule; under the default schedule no row was off by more than
  5e-15.
- The bounded solver's scale: no constant left that carries the target's or a feature's unit.
- The column prior's rule is within one out-of-order stretch of the best any rule can do
  that sees only label times.

### GRD: leads not confirmed

- Slots that start scoring on different rows (different warm-ups or gates): in every grid
  kind tried the slots share one first predicting row, and a withheld slot is simply not
  ranked on that row. Not shown to bias the ranking; a grid whose slots are gated on and off
  at different rates was not built.
- `eta` under weights that are not inverse variances: not tested.
- The feature-set and ridge grid under a finite model memory (the default then reads the
  model's half-life): the catch-up of [GRD-01](REVIEW-2026-12-11-UPDATE-2.md#grd-01) is bounded by that memory; size not measured.
- `ridge_scale = "sum"` beside `prior_weight`: the comparison differs by 5.8e-8, traced to
  the reference holding the ridge constant where the library scales it; not a defect.
- The `seqtest` half of the delay-clock refusal, old state files (`restore_latest_label`, a
  spec pinned to `"own"`), and `rheon.gram.solve` under bounds called directly: not run.

<a id="area-lrv"></a>
## Long-run variances under a horizon, and the robust sandwich's bread (LRV)

*7 entries. The area covers long-run variances under a declared horizon, the window, and the sandwich's bread under a ridge. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-lrv).*

<a id="lin-02"></a>
### LIN-02: fixed for `ewridge`, `rls` and `huber`; over-corrected for `quantile` (see LRV-01)

Filed as [LIN-02](REVIEW-2026-12-11.md#lin-02): The robust standard errors use a bread without the ridge, so on a ridge fit they describe least squares, not the coefficients beside them

- Checked: run (`lin02_sandwich.py`, `lin02_default.py` of the first review, both builds;
  `bread_models.py`, both builds).
- The finding: `se_coef_*` read `B⁻¹ M B⁻¹` with the Gram alone beside coefficients a ridge had
  shrunk. The owner's change: the bread is `B + P`, `P` the fit's penalty in the bread's units
  (`crates/rheon-core/src/sandwich.rs:1527`, `ewridge/bread_penalty.rs:21`,
  `robust/bread_penalty.rs:26`; "The robust sandwich's bread is the matrix the fit inverts").
- Evidence, mean `se_coef_hc0` over the spread of the library's own slopes:

  | `lin02_sandwich.py`, ridge | `2e11f39` | `2e0494b` |
  |---|---|---|
  | 1e-6 | 1.15-1.21 | 1.01-1.07 |
  | 0.03 | 1.31-1.38 | 1.00-1.05 |
  | 0.3 | 3.54-3.83 | 1.00-1.03 |
  | 3 | 12.5-13.3 | 1.04-1.08 |

  `lin02_default.py` (default ridge, feature sd 2e-3, 1e-3, 5e-4): 1.26-1.28, 2.03-2.05,
  5.06-5.25 before; 1.00-1.03 at all three after (the default ridge is now relative to the
  feature's variance, so that route to the fault is closed too). `bread_models.py` (800
  streams, half-life 200, heteroskedastic noise, 4 features correlated 0.9), slopes, before to
  after: ridge 0.3 with a weight column 3.35-3.75 to 0.94-1.01; features times 5 with
  `standardize` 3.40-3.77 to 0.97-1.03; `ridge_scale="sum"` at 300 1.28-1.31 to 0.96-0.98;
  no intercept 3.51-3.76 to 0.96-1.01; `se_coef_hc2` 3.34-3.75 to 0.95-1.01; `se_coef_hac`
  at 4 lags 3.43-3.93 to 0.97-1.04; `rls` `delta=100` on 150 rows 5.98-6.88 to 1.08-1.12;
  `rls` `delta=1e4` on 1,000 rows 26.8-28.0 to 1.09-1.10; `huber` ridge 0.3 4.16-4.41 to
  0.99-1.00; `huber` on the sums at 300 1.51-1.55 to 1.05-1.09.
- What is left: `quantile` with a ridge that matters went from 3.2-4.2 times too wide to 3 to
  4 times too narrow (0.25-0.33): [LRV-01](REVIEW-2026-12-11-UPDATE-2.md#lrv-01). With `robust_se_half_life` other than the fit's the
  sandwich describes a fit at that other memory (1.9 at 50 against 200, both builds, with or
  without the ridge); that is older and was not judged here.

<a id="lin-03"></a>
### LIN-03: fixed

Filed as [LIN-03](REVIEW-2026-12-11.md#lin-03): With a known horizon, Bartlett weights at `2h` lags under-read the standard error by 8 to 15% on a persistent feature; a flat-top window on the same lags does not

- Checked: run (`lin03_hac.py`, both builds; `lrv_level.py`, both builds).
- The finding: Bartlett at `2h` under-reads the standard error by about a tenth on a
  persistent feature. The change: `hac_kernel`, default `"truncated"`
  (`crates/rheon-core/src/hac_kernel.rs:61-118`, `crates/rheon-polars/src/spec/hac_kernel.rs:33-40`),
  Bartlett's variance kept as each coefficient's floor (`sandwich.rs:1790`).
- Evidence (`lin03_hac.py`, default, mean `se_coef_hac` over the slope's spread and its relative
  RMSE): n 4000, h 10, phi 0.98: 0.889 (0.145) before, 0.967 (0.102) after; n 600: 0.908 (0.266)
  to 0.985 (0.258); phi 0.5: 1.012 (0.094) to 1.033 (0.075). `lrv_level.py` (400 streams, h 10,
  phi 0.98, half-life 500): slope 0.945 to 1.033, `|t| > 1.96` 6.0% to 4.2%; intercept 0.929 to
  1.018, 8.2% to 5.0%. With a weight column (3 features, 300 streams): slopes 0.84-0.93 to
  0.90-0.99, `|t|` 7.7-9.3% to 5.3-7.7%.
- What is left: nothing of the finding. The floor makes the estimate the larger of two, biased
  up where the memory holds few horizon-lengths (+8% in variance at 11 horizon-lengths, 0 at
  143, `lrv_exact.py`), which errs on the safe side.

<a id="hsp-04"></a>
### HSP-04: fixed

Filed as [HSP-04](REVIEW-2026-12-11-UPDATE.md#hsp-04): Bartlett's triangle at `2H` reads five sixths of the lag part of an `H`-span overlap whatever the memory, so the level has a floor near 7%; a flat-top window on the same ring and bucket sums has none

- Checked: run (`taper_lib.py 400` of the update, both builds).
- The finding: the triangle at `2H` reads five sixths of the overlap's lag part whatever the
  memory. The change: as [LIN-03](#lin-03), on the clock `1{dt < H}` (`hac_kernel.rs:111`,
  `clock_kernel.rs`, the `lagged_w` sums).
- Evidence: default bandwidth, intercept: se over sd 0.916 before, 0.994 after; `|t| > 1.96`
  6.8% before, 5.0% after (400 streams, Monte-Carlo error 1.1 points). A written
  `robust_se_span` reads Bartlett's as before, to the digit (0.831, 0.916, 0.954, 0.964 at
  `H`, `2H`, `4H`, `8H` on both builds), as the entry says.
- What is left: nothing. `lrv_exact.py` (numpy, the true scores of an MA(h-1) error, equal
  and exponential weights, with and without a weight column) gives Bartlett at `2h` 0.84-0.85 of
  the exact long-run variance and the truncated window 1.000 by construction; the trapezoid
  is unbiased too and 15 to 30% noisier, which supports the default chosen.

<a id="fac-01"></a>
### FAC-01: fixed

Filed as [FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01): The 6 to 7% the CUSUMs hold under the declared overlap is Bartlett's taper bias in closed form, and inverting that form holds 4.4 to 5.0% from the same sums

- Checked: run (`lab_size.py` of the update, both builds; `lab_shift.py 20/20 200`, both builds).
- The finding: the CUSUMs held 6 to 7% under the declared overlap because nothing undid the
  taper. The change: Bartlett's ratio inverted in closed form onto the overlap's width
  (`hac_kernel.rs:195`, `breaks.rs:682-701`).
- Evidence, `|cusum| > 1.96` on quiet streams, cells 20/4/2, 200/4/2, 50/10/5, 200/20/10:
  6.09, 6.08, 6.31, 6.34% before; 5.01, 4.82, 4.55, 4.35% after. `cusum_sq`: 5.72, 5.64, 6.46,
  6.56% before; 5.37, 5.00, 5.48, 5.44% after. Detection of a shift within 100 rows
  (`lab_shift.py`, shifts 0.5, 1, 2, 5): 66.8, 82.8, 85.8, 96.0% before; 66.5, 80.2, 83.2,
  94.0% after, so the correction costs about 2 points of power.
- What is left: `break_wald` passes `chi2`'s 5% value on 2.2, 2.0, 1.4 and 1.3% of rows (2.9,
  2.9, 2.2, 2.1% before): it was conservative and is more so. The entry says so and gives the
  reason (one factor for every coefficient).

<a id="fac-05"></a>
### FAC-05: fixed

Filed as [FAC-05](REVIEW-2026-12-11-UPDATE.md#fac-05): The factor's sums carry the weights to the fifth power, so under a horizon the fields are null above a weight scale of about 1e50 and silently different below about 1e-50, where the old build was invariant

- Checked: run (`lab_edges.py` of the update, both builds).
- The finding: the factor's sums carried `w^5`, so the fields were null above a weight scale of
  about 1e50 and silently different below 1e-50. The change: each group divides by the power of
  two of its first positive weight (`breaks/factor.rs:124`, `breaks.rs:576-640`).
- Evidence: at `2e11f39` weights times 1e60, 1e62, 1e70 gave 935 of 935 rows null and 1e-60 to
  1e-80 gave rows off by more than 1%; at `2e0494b` every scale from 1e-80 to 1e70 agrees with
  scale 1 within 3e-11 (`cusum_sq`) with no null. At 1e100 the model itself has nothing to read
  on about half the rows on both builds, with or without a horizon: not the factor.
- What is left: nothing.

<a id="hsp-03"></a>
### HSP-03: fixed

Filed as [HSP-03](REVIEW-2026-12-11-UPDATE.md#hsp-03): The kernel is measured on the capped clock and emptied at every gap past `gap_cap`, while the overlap it corrects for lives on the elapsed clock; with `gap_cap` under `2 * horizon_span` the tests lose their level

- Checked: run (`gap_clear.py weekday 150 21` of the update, both builds).
- The finding: the lags were emptied at every capped gap and the pairs weighed on the capped
  clock. The change: the lags go on and the pairs are weighed on the elapsed clock; only a
  reset empties them ("A capped gap or a session change no longer empties a long-run variance").
- Evidence (weekday clock, horizon 21 days, 150 streams, Monte-Carlo error 1.8 points), share
  past the 5% value at `gap_cap` 50 and at 1.5:

  | field | `2e11f39`, cap 50 | `2e11f39`, cap 1.5 | `2e0494b`, cap 50 | `2e0494b`, cap 1.5 |
  |---|---:|---:|---:|---:|
  | `cusum` | 5.3% | 22.7% | 3.3% | 2.7% |
  | `cusum_sq` | 6.0% | 19.3% | 3.3% | 4.0% |
  | `break_wald` | 2.0% | 31.3% | 1.3% | 1.3% |
  | `breusch_pagan` | 9.3% | 16.0% | 8.7% | 8.0% |
  | `ramsey_reset` | 4.7% | 18.0% | 3.3% | 6.0% |
  | `t` of `se_coef_hac` (se over sd) | 8.0% (1.00) | 20.0% (0.67) | 5.3% (1.07) | 5.3% (1.07) |

- What is left: nothing of the finding. Carrying the lags is also right where a gap really
  cuts the dependence: on the clock a pair further apart than the horizon weighs 0 by the
  window itself, and on rows a pair across the cut has no covariance to read, so its product
  adds noise and no bias.

<a id="hsp-08"></a>
### HSP-08: fixed where the window is read; stands in the floor

Filed as [HSP-08](REVIEW-2026-12-11-UPDATE.md#hsp-08): On a unit clock `horizon_span = H` and `horizon_rows = H` are different estimators (reach `2H` against `2H + 1`), about 1% apart in standard error

- Checked: run (`hsp08.py`, the build at `2e0494b`, every row read with `coef_every=1`;
  `small_checks.py` of the update, both builds, compares one row only).
- The finding: on a unit clock `horizon_span = H` and `horizon_rows = H` were different
  estimators (reach `2H` against `2H + 1`). The change: under the default both weigh the lags
  below `H` at 1.
- Evidence: under an `H`-row look-ahead residual the two forms agree within 1e-12 on 95.4, 98.9
  and 95.5% of rows at `H` = 4, 5, 8; under `hac_kernel="bartlett"` on 0%. On a white residual
  they agree on 40 to 46% of rows.
- What is left: the rows that differ are those where Bartlett's floor binds, and the two floors
  still reach `2h + 1` and `2H` (largest difference 3 to 6% of the standard error on a row;
  mean ratio within 0.25%). Making the rows floor `1 - l / (2h)` would close it; Low.

### LRV: what was read and run

Changelog entries read in full: "Under a declared horizon every long-run variance reads the
overlap whole", "A capped gap or a session change no longer empties a long-run variance", "The
robust sandwich's bread is the matrix the fit inverts", "The `emit_breaks` long-run factor
rescales weights per group so extreme weight scales no longer underflow silently or overflow to
null", "The window under a horizon reads its floor from the same lag sums, and every robust read
factors its bread once a row"; `docs/records/STATE-CONTINUATION.md`, the sixty-sixth to
sixty-eighth exceptions.

Code read closely at `2e0494b`: `crates/rheon-core/src/hac_kernel.rs` (all),
`crates/rheon-polars/src/spec/hac_kernel.rs` (all), the changed parts of
`crates/rheon-core/src/sandwich.rs` (the lag reads, the penalty in the bread, the floor, `wald`),
`crates/rheon-core/src/clock_kernel.rs`, `crates/rheon-core/src/calibration.rs`,
`crates/rheon-core/src/specification.rs`, `crates/rheon-core/src/breaks.rs` (`factor_of`),
`breaks/factor.rs` (`pow2_ref`), `crates/rheon-core/src/ewridge/bread_penalty.rs` and
`crates/rheon-core/src/robust/bread_penalty.rs`. Skimmed:
`crates/rheon-polars/src/bank/old_horizon.rs`, `crates/rheon-core/src/calibration/clock_hac.rs`,
`crates/rheon-polars/src/spec/diagnostics.rs` (the lag rule). Not reached: the Rust unit tests,
the quantile fit's own solve in `robust.rs` ([LRV-01](REVIEW-2026-12-11-UPDATE-2.md#lrv-01)'s mechanism is from the measurement and the
module comment, not from the solve), the timing claims of the last entry.

Run: every script below under the build at `2e11f39` (outputs `*.b3.out`) and the build at
`2e0494b` (`*.b4.out`), dev-wheel builds, 2 threads. The seven earlier findings' own scripts were
run unchanged by their full paths from this area's scratch folder (`run_b3.sh` is the runner).
New scripts: `lrv_level.py`, `lrv_exact.py`, `wald_rule.py`, `bread_models.py`,
`quantile_pen.py`, `kernel_api.py`, `hsp08.py`, `lrv_state.py`, `lrv_state2.py`.

### LRV: the change's own claims, tested

- "the slope's `|t| > 1.96` read 5.1% (6.4% under Bartlett's)" (800 streams, 10-row target,
  AR(0.98) feature): `lrv_level.py`, 400 streams, half-life 500: 4.2% against 6.0%. Held.
- "`calibration_wald` 3.8% (6.5%)": the same run reads 0.5% under both windows; this script's
  setting is not the entry's (calibration memory, stream length), so: could not test as stated.
- "on the breaks' overlap cells `|cusum| > 1.96` held 4.5% to 5.0% (4.6% to 6.9%)":
  `lab_size.py`: 4.35 to 5.01% (6.08 to 6.34%). Held.
- "A spec saved without the keyword keeps 2.1.0's Bartlett (`pinned`), so a saved bank's outputs
  do not move through it": holds for states of the build at `47f0246` (16 of 16 load with the
  notice; `se_coef_*` within 1.1e-6 of the saving build's continuation, the bread's penalty).
  Did not hold for states of `52bab89` and `2e11f39`: refused ([LRV-02](REVIEW-2026-12-11-UPDATE-2.md#lrv-02)).
- "the slope's test rejected 28% where the same stream uncapped rejected 13% ... the two now
  agree within Monte-Carlo error": `gap_clear.py`: 20.0% against 8.0% before, 5.3% against 5.3%
  after. Held.
- "1.3 to 13 times their spread at ridges of 0.03 to 3": 1.31-1.38 to 12.5-13.3 before, 1.00 to
  1.08 after. Held for `ewridge`, `rls`, `huber`. For `quantile`, "its errors scale with the
  target": held (the same at the target times 100); that its errors are the coefficients'
  spread: did not hold ([LRV-01](REVIEW-2026-12-11-UPDATE-2.md#lrv-01)).
- "a saved least-squares sandwich with an intercept takes the penalty from the load, a saved
  `rls` ... keeps reading none" (`lrv_state.py`): the `ewridge` ridge-0.3 state's `se_coef_hc0`
  moves by 28% at the load and equals a fresh bank's to the bit; the `rls` state equals the
  old build's continuation to the bit and differs from a fresh bank by 9e-4. Held.
- "weight scales across `1e-80..1e70` match `c = 1` within `1e-10` while ordinary weights keep
  every output bit-identical": `lab_edges.py`: within 3e-11. Held (bit identity at ordinary
  weights not tested).
- "Outputs and saved states are unchanged to the bit" and the timings of the last entry:
  could not test (they compare with a commit inside the change, for which there is no build).

### LRV: checked and found sound

- The truncated window is exactly unbiased for a declared overlap under any present weights
  and decay, because each lag product carries both rows' weights: `lrv_exact.py`, equal
  weights, half-life 500, and a weight column.
- The default: of the three windows the truncated one has the lowest spread among the
  unbiased two (trapezoid 15 to 30% noisier and indefinite more often), as the module says.
- "The larger of the two" for one coefficient: bias +0 to +8% in variance, never the wrong
  side; in the replica it brings a slope's `|t| > 1.96` from 19.2% (window alone) to 11.8%
  (Bartlett alone 12.8%) at 11 horizon-lengths.
- The inversion for the breaks is exact for an equal-weight overlap of any width up to the
  lags kept, so it also covers a horizon declared too short, which the truncated window does
  not; for the squared terms' overlap (autocorrelation `(1 - l/q)²`) it reads 6.59 against 6.70
  at `q = 10` (derived).
- Zero-weight rows and chunks under the new window, rows form and clock form: dropping the
  weight-0 rows changes no field on the rows kept, and one frame against chunks of 97 rows
  differs nowhere (`kernel_api.py`, parts (d) and (e), both builds).
- `hac_kernel` refuses an unknown name, and refuses where no horizon is read (`kernel_api.py`).
- A horizon read from `embargo` past 64 lags: the window then reads the lags kept at 1 (87% of
  a 100-row overlap's lag part against 51% for the triangle on the same lags, derived); the
  existing notice covers the cap.

### LRV: leads not confirmed

- With `robust_se_half_life` other than the fit's, the sum-form ridge and `prior_weight` are
  added in the fit's sum units while the bread is at the sandwich's own weight
  (`ewridge/bread_penalty.rs`); read only, and the spread test cannot isolate it because
  the sandwich then describes a fit at another memory.
- The clock form in 64 buckets drops a pair within one bucket of the horizon at weight 0; the
  loss is of order 1/32 squared of the lag part. Not measured.
- The breaks' degrees of freedom `ν` are Bartlett's while the inverted factor is about 1.27
  times as noisy in relative terms; the measured sizes (4.4 to 5.0%) do not show a cost.

<a id="area-kal"></a>
## Kalman filter and smoothers (KAL)

*8 entries. The area covers the filter's ageing on every row and its cap at `p0`, the smoothers. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-kal).*

<a id="ts-01"></a>
### TS-01: fixed

Filed as [TS-01](REVIEW-2026-12-11.md#ts-01): `kalman`'s drift is charged as `q·D²`, which is a half-life only at regular spacing; one gap in a dense stream discards most of what the filter knows

- Checked: run (`ts01_gap_info.py`, `ts01_pred.py` under both builds; `ref_discount.py`).
- The finding: the drift under `coef_half_life` was charged as `(ln 2 / h)^2 D^2`, a half-life
  only at regular spacing. The change ("`kalman` uses the multiplicative discount form ..."):
  `P <- S P S`, `S_ii = min(2^(d / (2 h_i)), sqrt(cap / P_ii))`, on every row
  (`kalman.rs:2504-2711`, `:2798-2883`).
- Evidence, information kept across one gap (`ts01_gap_info`), `2e11f39` / `2e0494b` / `rls`:
  `h = 50`, gap 5: 0.7444 / 0.9330 / 0.9330; gap 25: 0.1043 / 0.7071 / 0.7071; gap 50:
  0.0283 / 0.5000 / 0.5000; `h = 390`, gap 195: 0.0146 / 0.7071 / 0.7071; all 15 rows of the
  table equal `rls` to four digits. First-row gain after a gap of 50 at `h = 50`: 0.3309 /
  0.0264 / 0.0264. Excess squared error after gaps (`ts01_pred`, `h = 200`): constant truth,
  gap 200: `kalman` over `rls` 29 times before, 1.0 after (0.00255 against 0.00255); gap
  1,050: 7.7 times before, 1.0 after; all 16 rows 1.0.
- Against an independent numpy filter (`ref_discount.py`, part A2: irregular clock with bursts
  and long gaps, null targets, 800 rows, 12 cases with a scalar half-life, per-coefficient
  half-lives and an `inf` slot): predictions and coefficients agree to 1.8e-15, including the
  rows on which the cap binds. With equal stamps in the stream (part A) the two differ by up to
  0.05: the library measures the prior and its cap at the instants' weight scale
  (`kalman.rs:1839`, older than this change), which the reference does not carry; `dbg_a.py`
  shows the first difference on a row where the cap binds.
- What is left: the cap itself, [KAL-01](REVIEW-2026-12-11-UPDATE-2.md#kal-01).

<a id="run-10"></a>
### RUN-10: fixed

Filed as [RUN-10](REVIEW-2026-12-11.md#run-10): In `kalman`, a run of null targets has no gap cap at all

- Checked: run (`ts01_pred.py` part C under both builds; `ref_discount.py` part C; `nonlin.py`).
- The finding: a run of null targets was charged as one gap with no cap. Now a null-target row
  ages by its own clock step (`kalman.rs:2798`, `covariance_now` `:2946`).
- Evidence: no clock, `h = 50`, information kept across 5 / 25 / 50 null rows: `2e11f39`
  0.6691 / 0.0972 / 0.0272; `2e0494b` 0.9202 / 0.6974 / 0.4931; `rls` 0.9202 / 0.6974 /
  0.4931. A gap of `D` against the same gap filled with 1, 9 and 99 null-target rows: the
  coefficients afterwards agree to 1e-15 (linear; EKF and UKF Poisson under `q`, with and
  without reversion: 5e-16).
- What is left: a state saved by an older build in the middle of such a run, [KAL-02](REVIEW-2026-12-11-UPDATE-2.md#kal-02).

<a id="gap2-05"></a>
### GAP2-05: fixed in part (item (c) only, as the entry says)

Filed as [GAP2-05](REVIEW-2026-12-11.md#gap2-05): Values that cannot mean anything are accepted and yield a stream of nulls or nonsense with no word

- Checked: run (`gap205.py`, `reason.py`, both builds).
- The finding's Kalman row: `revert_half_life <= 1e-3` gave 600 null predictions, 596 with a
  null `withheld_reason`. Evidence, `revert_half_life = 1e-3`: under `coef_half_life`,
  `2e11f39` 600 null (596 with no reason), `2e0494b` 4 null, all `below_min_weight`; under
  `q`, `2e11f39` 600 null (596 with no reason), `2e0494b` 600 null, none without a reason
  (`below_min_weight`, then `below_warm_rows` to the end). The same at 1e-4, 5e-4 and 1e-300.
- What is left: (1) under `q` the stream is still null from the first row to the last with no
  refusal and no notice, and `below_warm_rows` names a warm-up that never ends; items (a), (b)
  and (d) of the finding (durations below the clock's resolution, magnitudes) were not part of
  this entry, though `smooth_span` now has the resolution rule ([SSP-09](#ssp-09)). (2) The entry's wider
  sentence, that every null prediction of `kalman` carries a reason, does not hold on two
  kinds of row: see "The change's own claims".

<a id="ssp-01"></a>
### SSP-01: fixed (and INV-03, the same defect)

Filed as [SSP-01](REVIEW-2026-12-11-UPDATE.md#ssp-01): Under `hmm`, a row of weight 0 straight after a break carries every open observation, and the next learned row writes them again

- Checked: run (`hmm_clear2.py`, `b_once5.py`, both builds).
- Evidence (`hmm_clear2`): gap past `gap_cap` before row 30, row 30 of weight 0: `2e11f39` 59
  values for 54 observations, 5 written twice, row 30 carries values; `2e0494b` 54 for 54, none
  twice, no row of weight 0 carries a value; rows 30..33 of weight 0: 71 for 51 before, 51 for
  51 after; the same with a session change, and in chunks of 1 and 7. `b_once5`: 49 values for
  45 stamps before, 45 for 45 after.

### INV-03: see its own entry

- Counted under [SSP-01](#ssp-01); `b_once5.py` above is its own script.
- Its own entry, [INV-03](#inv-03), is in the area on pinned defaults and older saved states.

<a id="ssp-03"></a>
### SSP-03: fixed in part

Filed as [SSP-03](REVIEW-2026-12-11-UPDATE.md#ssp-03): A reset drops the observations still open without a value, and `hmm` has no read of the tail at all

- Checked: run (`reset_cap.py`, `tail.py`, both builds).
- The reset half is fixed: `session_gap="reset"` at row 60 with `smooth_span = 5`:
  observations 55..59 had no value anywhere before; after, all five are written, on the
  resetting row (or, where that row has weight 0, on the next row of weight above 0), once,
  for `kalman` and `hmm`.
- What is left: `hmm` still has no read of its tail. `tail.py` under `2e0494b`: the last stamp
  written is 74 of 79 and `ModelBank.smoothed_tail` answers that only a `kalman` spec keeps a
  smoother (`crates/rheon-polars/src/bank/smoothed.rs:46`). The entry does not claim this part.

<a id="ssp-04"></a>
### SSP-04: fixed on temporal clocks

Filed as [SSP-04](REVIEW-2026-12-11-UPDATE.md#ssp-04): Under `embargo`, whether the row released exactly `D − E` after `p(n)` is in the value hangs on how `D − E` rounds in doubles, also on a temporal clock

- Checked: run (`embargo_tie.py` under `2e11f39`; `embargo_tie5.py`, the same with the renamed
  field, under `2e0494b`).
- Evidence, the newest row inside the value against the exact rule, `Datetime` clock on a
  100 ms grid: `D` = 1.1 s, `E` = 0.2 s: 29 against 28 before, 28 after; `D` = 0.9 s,
  `E` = 0.3 s: 26 against 25 before, 25 after; all seven pairs follow the rule after
  (`kalman/smooth/span.rs:337`, `hmm/smooth.rs:250`, `cmp_span_ns`).
- What is left: on a float clock `D` = 1.1, `E` = 0.2 still takes row 29 where the exact rule
  gives 28. The stamps of a float grid of 0.1 are themselves rounded, so there is no exact
  answer to hold it to; the entry claims temporal clocks only.

<a id="ssp-07"></a>
### SSP-07: fixed

Filed as [SSP-07](REVIEW-2026-12-11-UPDATE.md#ssp-07): With `m` targets each closed observation is an inner list of `m·k` numbers, `(m−1)·k` of them null

- Checked: run (`multi.py` under `2e11f39`; `multi5.py` under both).
- Evidence, bytes a row in the smoothed coefficients under `smooth_span = 5`, 11 coefficients a
  target: 4 targets 1,468 before, 422 after (four fields, each one list of 11); 8 targets
  5,785 before, 843 after (88 numbers, none null, where it was 704 with 616 null).
  `kal_oracle5.py` reads an inner width of `k` on every value.
- Note for users: the field `smoothed_coef` no longer exists under `smooth_span`; a script
  that reads it stops with a column error (five of this review's own did).

<a id="ssp-09"></a>
### SSP-09: fixed

Filed as [SSP-09](REVIEW-2026-12-11-UPDATE.md#ssp-09): Small mismatches between the text and the behaviour

- Checked: run (`bounds.py`, `tail_consistency5.py`), read (the builder's text).
- Item 1: the refusal now reads "neither `smooth_lag` nor `smooth_span` is". Item 2: the
  sentence on the row clock now carries its condition ("where every row of weight above 0 has
  its target", `python/rheon/_spec_kalman.py:250-253`). Item 3: `smooth_span="1ns"` on a
  microsecond clock is refused with `gap_cap`'s reason; a float clock still takes 5e-324 (a
  numeric clock declares no step). Item 4: "smooth_span = 2s is no longer than embargo =
  2000ms". Item 5: every value the stream writes equals the tail read just before its carrier,
  to the bit, including the 2, 6 and 6 withheld observations whose standard errors the tail
  gave as 0.0 before (251, 245 and 240 values, 0 differ).

### KAL: what was read and run

- Changelog entries read in full: "`kalman` uses the multiplicative discount form for
  `coef_half_life`, linear `q * D` with exact Ornstein-Uhlenbeck reversion variance ...",
  "`kalman` under `smooth_span` writes per-target `smoothed_coef_<t>` and
  `smoothed_se_coef_<t>` lists ...", "Time-span smoothing (`smooth_span`) and
  `ModelBank.smoothed_tail` fix double writes past breaks ...". The seventy-third exception in
  `docs/records/STATE-CONTINUATION.md` read in full.
- Read closely at `2e0494b`: `crates/rheon-core/src/kalman.rs` (the discount: `prior_cap`
  `:2470`, `discount_factors_with_f` `:2504-2711`, `apply_discount_with_f` `:2744`, `age_state`
  `:2798-2883`, `add_process_noise` `:2889`, `weight_scale` `:1839`, the loader's use of the
  retired `elapsed` `:1210-1235`, `:1370-1376`, `:1415-1429`, `own_reason` `:4003`);
  `kalman/nonlinear.rs` (`ou_factor_portable` `:896`); `kalman/horizons.rs:200-298`;
  `kalman/smooth.rs` (`gain` `:760`, `repair_discount_gain` `:805-1019`);
  `crates/rheon-polars/src/bank/smoothed.rs`; the parameter text of
  `python/rheon/_spec_kalman.py`.
- Skimmed: `kalman/forms.rs` (`current_diag_of`), `kalman/smooth/span.rs`, `hmm/smooth.rs`.
  Not reached: the square-root form's discount (`FACTOR = true`) beyond one run, the UKF's
  sigma-point code, `stream/span_smooth.rs` line by line (judged by run).
- Runs, all with 2 threads, under the `2e11f39` build (`*.b3.out`) and the `2e0494b` build
  (`*.b4.out`), scripts in `scratch/u5-kalman/`:
  - the earlier findings' own scripts, unchanged and by their full path (`run_earlier.sh`):
    `ts01_gap_info.py`, `ts01_pred.py`, `hmm_clear2.py`, `kal_break.py`, `reset_cap.py`,
    `tail.py`, `embargo_tie.py`, `multi.py`, `bounds.py`, `rowclock.py`,
    `tail_consistency.py`, `b_once5.py`, `kal_oracle.py`. Five of them stop under the new
    build with `ColumnNotFoundError: "smoothed_coef" not found` (the field was renamed by the
    [SSP-07](#ssp-07) fix); adapted copies that read `smoothed_coef_y` are `embargo_tie5.py`, `multi5.py`,
    `tail_consistency5.py` (its `stream` helper inlined) and `kal_oracle5.py`;
  - new: `common5.py` (numpy references: the discount filter as read from the code, the same
    without the cap, the cap on eigen-directions, forgetting toward the prior in the
    information form, explicit `q` with the exact Ornstein-Uhlenbeck step, a whole-prefix RTS
    smoother), `ref_discount.py`, `collinear_np.py`, `collinear_eig.py`, `collinear.py`,
    `qd.py`, `nonlin.py`, `kal_oracle5.py`, `gap205.py`, `reason.py`, `xload.py`, `dbg_a.py`,
    `timing.py`, `manyk.py` (stopped part-way, partial output under the older build).

### KAL: the change's own claims, tested

- "matches exponentially weighted least squares and `rls(half_life=h)` across regular and
  irregular clocks": `ts01_gap_info.py`, `ts01_pred.py`, `ref_discount.py`: held wherever the
  cap does not bind (to four digits against `rls`, to 1.8e-15 against numpy); did not hold
  where it binds ([KAL-01](REVIEW-2026-12-11-UPDATE-2.md#kal-01)).
- "so `P` stops at `p0` after long silences": `ref_discount.py` parts D and E: held for each
  slot's variance (a feature at 0 for 100 to 20,000 rows: its standard error rises from 0.25
  to 0.95 to 0.99 of the prior's and stays, where the older build reached 12 times the
  prior's; a gap of 1e8 gives finite coefficients and the same gain as a gap of 1e4); did not
  hold for the matrix, whose correlations survive ([KAL-01](REVIEW-2026-12-11-UPDATE-2.md#kal-01)).
- "exact over any split gap", "runs of null targets age `P` identically to an equal clock
  gap": `ref_discount.py` part C, `nonlin.py`: held, to 1e-15 (linear, EKF, UKF, with and
  without reversion).
- "random-walk slots now add `q * d` ... reverting slots add the exact Ornstein-Uhlenbeck
  discretization": `qd.py` against numpy on an irregular clock with equal stamps and null
  targets, `revert_half_life` none, 30 and 3: held, predictions and coefficients to 3.8e-15
  (the older build differs by 0.5 to 8).
- "the smoother guards non-uniform discount steps ... so smoothed variances stay
  non-negative": `kal_oracle5.py` part C (half-lives 10 and 100): held; no negative or
  missing standard error, and the values equal the plain numpy RTS to 1.1e-15 there.
- Smoother under the new law against a numpy whole-prefix RTS (`kal_oracle5.py` part A, spans
  0.3 to 200, null targets, rows of weight 0): coefficients to 1.5e-15, standard-error ratios
  to 4.4e-15, no wrong carrier, none twice, none missing, none on a row of weight 0: held.
  Chunk invariance of the filter (`ref_discount.py` part B, chunks of 1, 7, 64) and of the
  smoothed lists (`kal_oracle5.py` part B, chunks of 1, 13): identical to the bit.
- "Every null prediction emitted by `kalman` ... now carries a non-null `withheld_reason`":
  `gap205.py`, `reason.py`: held for the reversion case; did not hold for the first row at
  `min_weight = 0` and for rows with a null feature ([KAL-03](REVIEW-2026-12-11-UPDATE-2.md#kal-03)).
- "`kalman` (`k = 20`, ...) `547.7 -> 689.2` ns/row": `timing.py`, dev-wheel build, shared
  cores at a load of 18: medians 3,023 and 2,103 ns a row before, 2,325 and 2,305 after:
  could not test (the machine's noise is larger than the claimed difference).
- "Outputs of released specs: unchanged to the bit" (the two smoother entries): the earlier
  `kal_break.py` and the cases of `hmm_clear2.py` without a row of weight 0 print the same
  counts under both builds: held as far as those go; not compared to the bit.

### KAL: checked and found sound

- The mapping from the half-life: information times `2^(-d/h)` is `P` times `2^(d/h)`, so
  `F = 2^(d / (2h))` on rows and columns; at regular spacing the steady-state gain is
  `1 - 2^(-d/h)` at unit leverage, the same as an additive walk of variance
  `P (2^(d/h) - 1)` a step, so the two forms agree in steady state and differ only in how a
  gap is charged.
- The discount acts per unit of clock, not per row: a row at an equal stamp (`d = 0`) ages
  nothing (`kalman.rs:2517`, `:2799`); a step is cut at `gap_cap` before it reaches the model.
- The per-slot rule is exact over a split step: `min(min(P f1^2, c) f2^2, c) =
  min(P f1^2 f2^2, c)`; the 1e-12 margins move it by rounding only.
- No blow-up without data: every diagonal entry stops at `p0`, so the largest eigenvalue is
  at most `k p0`; `2^(d / (2h))` overflowing to infinity is caught (`f2.is_finite()`), and a
  gap of 1e8 at `h = 8` leaves finite numbers.
- `ou_factor_portable` (`kalman/nonlinear.rs:896`): `(1 - e^(-a d)) / (1 - e^(-a))`,
  `a = 2 ln 2 / r`, by `expm1` both ways, with the walk's `d` as the limit; additive since
  `phi^(2 d2) ou(d1) + ou(d2) = ou(d1 + d2)`.
- The nonlinear forms take `q` only: `coef_half_life` with a Poisson target is refused at the
  call under both builds, so the discount's cap does not reach them.
- The horizon forecasts apply the same discount and cap to a copy of `P`
  (`kalman/horizons.rs:281`), so a forecast's variance follows the filter's law.

### KAL: leads not confirmed

- More features than the effective sample (`k = 30`, `h = 10` or 20, independent features):
  the numpy cap rule and `rls` recover the same fraction to three digits (`manyk.b3.out`,
  partial: the script was stopped part-way), so the cap does not bind there; not rerun.
- The square-root form's discount (`FACTOR = true`, the cap compared on `sqrt`): one run only
  (`reason.py`), not compared with the covariance form number by number.
- `repair_discount_gain`: no input found on which the repair changes a value (part C of
  `kal_oracle5.py` equals the plain smoother); its `1e-11` tolerance and the eigen step were
  read, not exercised.
- With rows at one instant the prior and the cap are measured at the instants' weight scale
  (`p0 / w_bar`); whether the cap should follow that scale was not worked out.
- The memory of the per-target smoothed lists inside the state (as against the output frame)
  was not measured.

<a id="area-seq"></a>
## Breaks and correlation change (SEQ)

*10 entries. The area covers the sequential correlation-change test, the breaks' statistics. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-seq).*

<a id="time-02"></a>
### TIME-02: fixed

Filed as [TIME-02](REVIEW-2026-12-11.md#time-02): `sup_inflation` uses a 400-point quadrature that cannot resolve small tails, so Bonferroni-sized sequential levels are under-inflated; an exact closed form through Student's t exists

**Checked:** run, both builds (`time02_fwer.py`, `seq_size.py`, `infl_check.py`, `sup_series.py`); code read.

**What the finding said and what the owner changed.** The sequential test's small-sample inflation was read from a 400-point quadrature and a 25-point table whose error grew in the tail, and the family-wise rate of unchanged streams ran over its level on heavy-tailed rows. The entry **"`corrchange(kind="sequential")` replaces its 400-point `sup_inflation` quadrature with exact Student-`t` series inversion ..."** replaces it with the alternating series of the supremum of a Student-t bridge, accelerated (`boundary.rs:412`), inverted exactly (`boundary.rs:444`) and stored as a five-panel Chebyshev curve per level (`boundary.rs:692`); the variance under it is the new pooled one (see [RUN-04](#run-04)).

**Evidence.**

- The series against an independent reference, no library (`sup_series.py`): equal to a gamma-normal mixture quadrature to 1e-16 relative over ν from 1.5 to 50 and c from 0.05 to 40, up to my quadrature's own limits. Monte Carlo of sup|W|/S on 1,024 steps and 200,000 paths, at the series' critical value: 0.0501 / 0.0102 / 0.0010 at ν = 3, 0.0496 / 0.0101 / 0.0010 at ν = 8, 0.0500 / 0.0098 / 0.0009 at ν = 20 for levels 0.05 / 0.01 / 0.001 (standard errors 0.0005 / 0.0002 / 0.00007).
- The library's inflation, recovered as a ratio of statistics at two levels, against an independent exact solve (`infl_check.py`, after build): 48 cases, pooled degrees of freedom 3.7 to 85, levels 0.05, 1e-4 and 1e-9; worst relative difference 1.2e-13.
- The finding's own script (`time02_fwer.py`), share of unchanged streams flagged at a nominal 0.05:

| case | before | after |
|---|---|---|
| 2 features, m = 100, Gaussian | 0.0398 | 0.0377 |
| 20 features, m = 100, Gaussian | 0.0413 | 0.0340 |
| 20 features, m = 40, Gaussian | 0.0523 | 0.0280 |
| 20 features, m = 100, t(4) | 0.1267 | 0.0320 |
| 20 features, m = 40, t(4) | 0.2020 | 0.0367 |
| 40 features, m = 40, Gaussian | 0.0580 | 0.0190 |

**What is left.** Nothing of the finding. The Bonferroni family is now conservative by a third to a half on independent rows, which is the expected side.

<a id="reg-04"></a>
### REG-04: fixed

Filed as [REG-04](REVIEW-2026-12-11.md#reg-04): `sup_inflation`'s 400-point quadrature cannot resolve the tails `corrchange` asks it for; at the degrees of freedom the library uses, the realised level is 1.0 to 1.3 times the nominal

**Checked:** run, both builds (`seq_size.py fwer`, `seq_size.py pair`).

**What the finding said and what the owner changed.** The same over-rejection seen from the regression side: 20 features under the default adjustment flagged unchanged streams far over 5% at short histories and heavy tails. Same entry, same code as [TIME-02](#time-02).

**Evidence.** 20 features, default settings, share of unchanged streams flagged (1,500 streams a cell, 300 at m = 200):

| history, rows | before | after |
|---|---|---|
| m = 12, Gaussian | 0.1960 | 0.0233 |
| m = 12, t(4) | 0.3513 | 0.0180 |
| m = 40, Gaussian | 0.0513 | 0.0273 |
| m = 40, t(4) | 0.1927 | 0.0340 |
| m = 40, GARCH | 0.0453 | 0.0273 |
| m = 40, AR(0.5) | 0.1847 | 0.1040 |
| m = 200, Gaussian | 0.0200 | 0.0067 |
| m = 200, t(4) | 0.0833 | 0.0400 |

The entry's own "before" figures (16.8%, 20.8% to 23.2%) and "after" figures (2.4% to 4.4%) are reproduced within sampling error.

**What is left.** The AR(0.5) row: see [RUN-04](#run-04).

<a id="run-04"></a>
### RUN-04: fixed for independent rows; stands, smaller, under serial dependence

Filed as [RUN-04](REVIEW-2026-12-11.md#run-04): Sequential `corrchange` is four to five times too liberal at small pair levels, for a reason other than TIME-02

**Checked:** run, both builds (`time02_pair_mc.py`, `seq_size.py pair | long | scalar`, `seq_power.py`, `seq_state.py`, `seq_scale.py`); code read.

**What the finding said and what the owner changed.** At one pair and a small level the realised rate was about five times nominal, because the monitored variance was read on the history's scale alone and its degrees of freedom ignored the monitored rows. The entry pools the debiased lag-0 variances of history and monitored rows by their information, carries the history's autocorrelation factor over (`corrchange.rs:2495-2640`), and reads the inflation at pooled degrees of freedom (`corrchange.rs:2349`). The monitored side's fourth co-moments are kept online (`corrchange.rs:1018`).

**Evidence.**

- The finding's own script, one pair at the pair level of 20 features (2.63e-4), "flagged by the library": t(4), m = 40: 53 of 40,000 (5.04 times nominal) before, 9 of 40,000 (0.85 times) after. Gaussian, m = 12: 74 of 60,000 (4.69 times) before, 6 of 60,000 (0.38 times) after. The script's other lines re-judge the path with the old table and mean nothing under the after build.
- One pair at 0.05, 2,000 streams (`seq_size.py pair`), before → after:

| rows | m = 12 | m = 40 | m = 100 |
|---|---|---|---|
| Gaussian | 0.0480 → 0.0215 | 0.0465 → 0.0410 | 0.0415 → 0.0425 |
| t(4) | 0.0625 → 0.0230 | 0.0735 → 0.0530 | 0.0615 → 0.0465 |
| t(3) | 0.0745 → 0.0245 | 0.0835 → 0.0425 | 0.0775 → 0.0520 |
| GARCH | 0.0590 → 0.0305 | 0.0445 → 0.0420 | 0.0495 → 0.0450 |
| true ρ = 0.8 | 0.0500 → 0.0245 | 0.0380 → 0.0295 | 0.0340 → 0.0315 |
| AR(0.5) | 0.0825 → 0.0495 | 0.0755 → 0.0630 | 0.0715 → 0.0675 |
| AR(0.8) | 0.1555 → 0.1015 | 0.1950 → 0.1875 | 0.1765 → 0.1615 |

- The scalar form (`seq_size.py scalar`): at m = 12 and level 1e-3, 9.0 times nominal before, 0.6 times after (12 of 20,000 against 20 expected; the entry says 1.00); at 0.05 and m = 12, 0.0645 → 0.0293; at m = 40, 0.0500 → 0.0305.
- Longer monitoring (T = 5) and γ = 0.25 at m = 40: Gaussian 0.0585 → 0.0530 and 0.0475 → 0.0380; t(4) 0.0700 → 0.0625 and 0.0780 → 0.0550.
- Power is kept (`seq_power.py`, share flagged before → after): 0 → 0.5 at m = 250: 0.960 → 0.960, median delay 58 → 59 rows; 0.2 → 0.7: 0.950 → 0.950; 0 → 0.7 at m = 40: 0.852 → 0.866 (t(4): 0.806 → 0.807); 0 → 0.5 at m = 100: 0.875 → 0.890; a change 30 rows into monitoring: 0.565 → 0.539; 0 → 0.3 at m = 100: 0.464 → 0.465.
- Scale (`seq_scale.py`, both builds alike): the statistic is unchanged to 3e-13 relative when one column is multiplied by 1e6 and the other by 1e-6, to 1e-11 at 1e80 and 1e-80, and to 1e-11 when only the monitored rows are multiplied by 100. Adding 1e8 to both columns moves it by 1e-7 to 1e-5 relative.

**What is left.**

1. Serial dependence. With the default bandwidth of `floor(ln m)` lags the test still runs at 1.3 to 3.8 times its level on AR(0.5) and AR(0.8) rows, and 20 features on AR(0.5) rows flag in 10.4% of unchanged streams. This part is older than the change and the change reduced it; the reference page says the bandwidth is the user's to raise. It is the reason for "stands, smaller".
2. At very short histories the test is now conservative by about half (m = 12: 0.022 at 0.05; 0.38 times nominal at 2.63e-4). Power at m = 12 was not measured.
3. The new code's cost where the pair is nearly collinear: [SEQ-02](REVIEW-2026-12-11-UPDATE-2.md#seq-02).

<a id="brk-01"></a>
### BRK-01: fixed at its own input; fixed in part beside it

Filed as [BRK-01](REVIEW-2026-12-11-UPDATE.md#brk-01): `cusum_sq` is still read as a normal, but it is a centred chi-square: it passes +3 five to fifteen times too often young and at short memories, and it cannot pass -3 there at all

**Checked:** run, both builds (`lib_null_rates.py`, `lib_var_fall.py`, `lib_young_streams.py`, `cusq_rebuild.py`, `cusq_null.py`); `hbe_replica.py` without the library.

**What the finding said and what the owner changed.** `cusum_sq` standardized a chi-square-like sum linearly, so `> +3` fired on 1% to 2% of clean young or short-memory rows and `< −3` could not be reached. The entry **"`cusum_sq` (`emit_breaks`) maps onto the standard normal through an exact chi-square transform"** reads the weighted mean square through a chi-square with Satterthwaite degrees of freedom and maps its probability onto the normal (`breaks.rs:727-772`, `breaks/pit.rs:180`), with a uniform expansion for large shape (`breaks/pit.rs:144-145`) and logarithmic tails.

**Evidence.**

- The transform is what the entry says (`cusq_rebuild.py`): the before build equals the linear form to 1.1e-16; the after build equals the chi-square score computed at 40 digits to 1.8e-14 relative, over degrees of freedom from 1.0 to 11,885 and scores from −37.7 to +21.9 (a clean stream, spread times 30, times 0.02, times 3). All finite.
- Gaussian rows, equal weights (`lib_null_rates.py gauss`, 2,000 streams), share of rows past +3 / under −3, nominal 0.135% each, before → after:

| memory, rows | before | after |
|---|---|---|
| half-life 2, rows 1 to 5 | 2.062 / 0.000 | 0.275 / 0.237 |
| half-life 2, rows 300 on | 1.150 / 0.000 | 0.174 / 0.032 |
| half-life 5, rows 300 on | 0.708 / 0.000 | 0.151 / 0.060 |
| half-life 20, rows 300 on | 0.359 / 0.018 | 0.142 / 0.109 |
| default, rows 1 to 5 | 2.138 / 0.000 | 0.175 / 0.200 |
| default, rows 300 on | 0.289 / 0.037 | 0.156 / 0.098 |
| half-life 200, rows 300 on | 0.252 / 0.062 | 0.154 / 0.161 |

- A fall in the spread (`lib_var_fall.py`), share of streams past the matching 3 within 100 rows: half-life 5, spread times 0.25: 2.3% → 82.1%; half-life 2: 0.0% → 16.7%; default: 59.1% → 72.8%. A doubled spread at half-life 5: 93.3% → 73.2% and at half-life 2: 86.7% → 39.7%: the old `+3` was oversized there, so this is the honest figure, but it is a loss of reported power a user will see.
- Clean young streams with a flag in their first 30 scored rows (`lib_young_streams.py`), `cusum_sq > +3`: Gaussian, half-life 5: 14.2% → 3.1%; default: 7.1% → 1.5%.

**What is left.** Away from Gaussian rows at equal weights the upper side is still over its level and the lower side under it: [SEQ-03](REVIEW-2026-12-11-UPDATE-2.md#seq-03) has the numbers (uneven row weights 0.2% to 0.5% past +3; t(3) rows 1.2% to 1.6%). The reference page states the 0.135% without that condition.

<a id="brk-04"></a>
### BRK-04: fixed

Filed as [BRK-04](REVIEW-2026-12-11-UPDATE.md#brk-04): Student's t at the Kish size is exact only at equal weights; under a short memory the score is conservative, and the module says "exactly `N(0, 1)` at every `nu > 0`"

**Checked:** read.

**What the finding said and what the owner changed.** The module's words called the studentized score exact at every memory; it is exact only where the spread's weights are equal. `breaks/pit.rs:14-28` and `docs/DIAGNOSTICS.md:283` now say exact at equal weights and conservative under a short memory, with the measured rates.

**Evidence.** The rates the page now quotes (4.45% at half-life 2, 4.92% at 5, 5.02% at 50) agree with `lib_null_rates.py gauss` under the after build (4.5% to 5.0% past 1.96 on rows 300 on).

**What is left.** Nothing.

<a id="brk-02"></a>
### BRK-02: stands; its `cusum_sq` part changed in size

Filed as [BRK-02](REVIEW-2026-12-11-UPDATE.md#brk-02): Read from the first row with a spread, the normal score rests on the spread having a Gaussian density near zero; on a target on a grid the first scored rows read `|z| > 3` on 1.4 to 6.8% of rows where the removed 10-row wait read 1.0 to 1.6%

**Checked:** run, both builds (`lib_null_rates.py tick1 | tick05`, `lib_young_streams.py`).

**What the finding said and what the owner changed.** On a target that moves on a price grid the first scored rows flag far over their level. The change does not touch `studentized` (`breaks.rs:472`); only `cusum_sq` moved.

**Evidence.** Studentized columns are identical in both builds: first scored row past 1.96 on 12.20% (tick 1) and 16.75% (tick 0.5); rows 1 to 5 past 3 on 1.425% and 6.788%; streams with `|z| > 4` in their first 30 rows 15.8% at tick 0.5. `cusum_sq > +3` on rows 1 to 5 fell from 5.900% to 0.725% (tick 1) and from 13.025% to 2.312% (tick 0.5); the lower side, unreachable before, now fires on 1.038% and 4.200%. Streams with a `cusum_sq > +3` in their first 30 rows at tick 0.5, default memory: 44.5% → 14.7%, and 10.4% now show a `< −3`.

**What is left.** The finding as written for `studentized`; for `cusum_sq` about a third of it, moved partly to the lower side.

<a id="brk-03"></a>
### BRK-03: stands

Filed as [BRK-03](REVIEW-2026-12-11-UPDATE.md#brk-03): Every scored row pays an incomplete beta and a normal quantile for the score, while the closed form the same change added for the factor reads costs a logarithm and a square root

**Checked:** run, both builds (`e14_beta_cost.py`); read.

**What the finding said and what the owner changed.** Every scored row pays an incomplete beta for the exact Student-t transform. Not addressed: `studentized` still calls it (`breaks.rs:478`), and `cusum_sq` now adds an incomplete gamma beside it.

**Evidence.** The incomplete beta costs 237 to 370 ns a call before and 242 to 384 ns after; the inverse normal 67 and 74 ns.

**What is left.** All of it, plus the new transform's cost (see the claims section).

<a id="brk-05"></a>
### BRK-05: stands

Filed as [BRK-05](REVIEW-2026-12-11-UPDATE.md#brk-05): The transform's stated accuracy, 4.4e-13 relative in `z`, does not hold in two bands: just past the incomplete beta's side switch at large `nu` below 5e5 (6.8e-12, on ordinary rows) and in the far tail's log branch (1.7e-11, port)

**Checked:** (a) run, both builds (`e12_side_switch.py`, `e6b_any_build.py`); (b) read.

**What the finding said and what the owner changed.** (a) A small discontinuity where the Student-t tail switches method; (b) the log tail forms a difference that cancels at extreme arguments. Neither is touched by this change.

**Evidence.** `e12_side_switch.py` prints the same numbers under both builds (at ν = 499,999: relative errors −2.53e-12, +7.92e-13, +5.22e-12). `e6b_any_build.py` under the after build: no case past 1e-12, as before. The log tail's form in `special.rs` is unchanged.

**What is left.** All of it; it remains small.

<a id="time-01"></a>
### TIME-01: stands

Filed as [TIME-01](REVIEW-2026-12-11.md#time-01): Hard windows of the eight snapshot models evict by subtraction, so accuracy falls with stream length and memory is one k² snapshot per row; the project's own merge-based windows have neither cost

**Checked:** run, both builds (`time01_edge.py`, `time01_window.py`, `time01_extra.py`).

**What the finding said and what the owner changed.** The sliding-window correlation loses digits on long streams with a small spread. The change's diff to `window.rs` adds a cut key only.

**Evidence.** The same numbers in both builds: at 1,000,000 rows and a 100-row window, error 2.98e-13 at spread 1, 1.87e-07 at 1e-3, 1.89e-03 at 1e-4. Only the saved state's size moved (137,752 → 137,810 bytes).

**What is left.** All of it.

<a id="time-03"></a>
### TIME-03: fixed in part

Filed as [TIME-03](REVIEW-2026-12-11.md#time-03): The feature KS p-value is exact only for independent rows; on persistent features it rejects most of the time, and the reference note in DIAGNOSTICS does not say so

**Checked:** run, both builds (`time03_ks.py`); read.

**What the finding said and what the owner changed.** The feature KS check's p-value assumes independent samples and rejects far too often on persistent features. The numbers are unchanged; `docs/DIAGNOSTICS.md:633` now states that the null is two independent samples and quotes the rejection rates.

**Evidence.** Identical in both builds: p < 0.05 on 4.3% / 12.3% / 27.6% / 70.2% / 95.2% of clean streams at AR(1) coefficients 0 / 0.3 / 0.6 / 0.9 / 0.98. The page's figures (4.3 / 12 / 28 / 70 / 95) match.

**What is left.** The p-value itself: there is still no effective-size correction, so the documented limit is the whole of the fix.

### SEQ: what was read and run

**Entries read.** `[Unreleased]`, Changed: **"`corrchange(kind="sequential")` replaces its 400-point `sup_inflation` quadrature with exact Student-`t` series inversion and calibrates its finite-sample variance by pooling debiased history and monitoring lag-0 variances"** and **"`cusum_sq` (`emit_breaks`) maps onto the standard normal through an exact chi-square transform"**; Performance: **"`cusum_sq`'s chi-square probability integral transform adds 70 to 182 ns a row on `emit_breaks`"**. The continuation records they cite (`docs/records/STATE-CONTINUATION.md:1992` and `:2153`) were read with them.

**Code read closely (at `2e0494b`).** `crates/rheon-core/src/boundary.rs:280-735` (the supremum series, its acceleration, the exact inversion, the Chebyshev curve); the whole diff of `crates/rheon-core/src/corrchange.rs` (pooled variance, online co-moments, the two-pass fallback, the rebuild on load); `crates/rheon-core/src/breaks.rs:465-810`; `crates/rheon-core/src/breaks/pit.rs:150-334`.

**Skimmed.** `special/gamma.rs` (`log1pmx`, `temme_eval`, `ln_gamma_p`, `ln_gamma_q`, `gamma_pq`), `special.rs` (the Student-t tails), `window.rs` and `health_ks.rs` (their diffs touch only a cut key and a clock span), `docs/DIAGNOSTICS.md:283-306` and `:633`, `python/rheon/_spec_changepoint.py:1190-1232`.

**Not reached.** The Rust unit tests added with the change; `breaks/factor.rs`; `special/beta.rs`. No test of the repository was run.

**Run.** Every number below was computed here unless it says "read". Each script was run under the build of `2e11f39` ("before") and of `2e0494b` ("after"), on 2 threads, from the scratch folder; outputs are `<name>.b3.out` (before) and `<name>.b4.out` (after). The earlier findings' own scripts were run unchanged from their own folders (`verify-v3-statespace-regimes-time/time0*.py`, `upd-breaks-pit/lib_*.py`, `upd-breaks-pit/e12_side_switch.py`, `e14_beta_cost.py`, `scratch/ext-status-a/e6b_any_build.py`); for some of them the "before" numbers are the outputs stored at the last pass (`scratch/ext-status-a/*.b3.out`), made with the same build. The `lib_*.py` scripts print the label "old 47f0246" under both builds (their label is keyed on a folder name); the file suffix says which build a number is from. Three checks use no library at all (`sup_series.py`, `hbe_replica.py`, `fast_xi2_accuracy.py`).

**Could not do.** No Rust was compiled, so nothing inside the crate was timed or called directly; the Chebyshev curve and the gamma routines were checked through the public statistic only. The timing claim was made on arm64; this machine is x86-64 and shared, so its timing is indicative.

### SEQ: the change's own claims, tested

- The series inversion agrees with an exact reference to 2.33e-13: **held** (worst 1.2e-13 over 48 cases; `infl_check.py`).
- Family-wise rate of 20 unchanged features falls from 16.8% to 23.2% to 2.4% to 4.4%: **held** for independent rows (0.7% to 4.0% here); **did not hold** on AR(0.5) rows (10.4%), which the entry does not claim.
- The scalar form at m = 12 and level 1e-3 sits at 1.00 times nominal: **held within sampling error**, on the low side (0.6 times; 12 flags where 20 are expected, standard error about 4.5).
- Power is preserved (0.930 / 0.939 / 0.857 quoted): **held** (differences of at most 0.03 either way across ten cases; the designs differ from the entry's, so its three figures were not reproduced exactly).
- The monitored co-moments cost O(1) a row: **did not hold** where 1 − r² ≤ 1e-3 ([SEQ-02](REVIEW-2026-12-11-UPDATE-2.md#seq-02)); held elsewhere (691 to 1,001 ns a row against 561 to 984 before).
- States saved before the change load and continue: **held** (`seq_state.py`: four states written mid-cycle by the before build load under the after build; `crit` and the weight sums are identical; the statistic differs from a from-start run of the after build by at most 2.2% and 5.2% for pairs and 16.2% for the scalar form, which falls back to no autocorrelation factor; no flag differed; a state saved during the history continues exactly).
- `cusum_sq` equals the chi-square score: **held** to 1.8e-14 relative (`cusq_rebuild.py`).
- Both tails near 0.135% from the first row: **held** for Gaussian rows at equal weights at the default memory (0.14% to 0.20% each); rows 1 to 5 at short memories read 0.24% to 0.28% a tail, within about two to three standard errors given the dependence between rows; **did not hold** under row weights or heavy tails ([SEQ-03](REVIEW-2026-12-11-UPDATE-2.md#seq-03)).
- A fourfold fall in spread at half-life 5 crosses −3 on about 88% of streams against about 3%: **held** (82.1% within 100 rows against 2.3%). At half-life 2 the entry's 19.3% reads 16.7% here.
- The transform adds 70 to 182 ns a row: **held in proportion; could not test in absolute terms** (the entry is timed on arm64 and says x86 is owed). On this x86-64 machine, process time on one thread, two alternated runs a build, mean of the medians of 5 (`cusq_cost.py`): no breaks 934 → 964 ns a row; `emit_breaks` at half-life 200: 5,955 → 6,096 (+141 ns, +2.4%); at half-life 5: 5,934 → 6,422 (+488 ns, +8.2%; by minima +575); under `horizon_rows=5`: 6,800 → 7,018 (+218 ns, +3.2%). The percentages match the entry's (+5.5%, +8.7%, +3.8%); the nanoseconds are two to three times its figures on a machine that is about three times slower a row. The 20-feature cell was not run.

### SEQ: checked and found sound

- The accelerated alternating series and its exact inversion (`boundary.rs:412`, `:444`): no library, against quadrature and Monte Carlo, and through the library's statistic to 1.2e-13.
- The pooled degrees of freedom: recovered values of 3.7 to 5.8 at m = 12, 10 to 16 at m = 40 Gaussian, 6 to 10 at m = 40 t(4), 65 to 85 at m = 300, in line with `2/((κ̂−1)/(I_h+I_k) + 4Σw²/I_h)`.
- The incomplete gamma, the uniform expansion at large shape, and the logarithmic tails, through `cusum_sq` to 1.8e-14 over shapes 0.5 to 5,900 and both far tails.
- Invariance of the sequential statistic to the columns' scales, including a scale change between history and monitoring.
- Schema 74's optional field: older states load without it and behave as documented.
- `studentized` and `cusum` are untouched: their columns are identical in both builds in every table above.

### SEQ: leads not confirmed

- Young rows of `cusum_sq` at short memories on Gaussian rows read 1.3 to 2 times nominal on both sides (0.24% to 0.28%). With 2,000 streams and five dependent rows each this is two to three standard errors; not established.
- One column multiplied by 1e160 yields no sequential statistic at all (no rows), in both builds. Not followed: whether this is the documented overflow guard or a silent drop was not read.
- Power of the sequential test at m = 12 after the change (the test is conservative by half there) was not measured.
- The Chebyshev curve between its nodes was checked only at the 48 pooled-degree values the statistic happened to produce, not on a grid inside the crate.

<a id="area-drf"></a>
## Drift detectors, `bocpd` and `gmm` (DRF)

*4 entries. The area covers the drift detectors' default thresholds, `bocpd`, `gmm`. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-drf).*

<a id="reg-01"></a>
### REG-01: fixed

Filed as [REG-01](REVIEW-2026-12-11.md#reg-01): `bocpd` goes blind once the level has moved away from the first rows (one prior mean, kept for life, at `mean_precision_prior = 1`)

- Checked: run (`reg01_stairs.py` unchanged under both builds -> `reg01_stairs.b3.out`, `reg01_stairs.b4.out`; `bocpd_birth.py` under both)
- The finding: every run of `bocpd` shared one prior mean from the first rows at `mean_precision_prior = 1`, so once the level had travelled 25 to 30 sd the detector stopped dating changes. The change (`crates/rheon-core/src/bocpd/birth.rs:56-177`, `crates/rheon-core/src/bocpd.rs:2660-2689`, `crates/rheon-polars/src/spec/pinned.rs:1695-1714`; "`bocpd` centers each newborn run on the level at its birth ..."): each run keeps its own prior mean, set when it is born to the mixture's predictive mean over the surviving runs after the row just absorbed, and the default `mean_precision_prior` is 0.01. This is the finding's options (b) and (c) together.
- Evidence, the finding's own script (40 streams, `+5 sd` every 200 rows), share of steps dated within 50 rows, steps 1 to 12:

  | build | dated | `p_change > 0.5` within 50 rows | short-run rows per 1,000 quiet rows |
  |---|---|---|---|
  | `2e11f39` | 1.00 1.00 1.00 1.00 0.95 0.47 0.05 0.15 0.00 0.00 0.00 0.00 | 0.38 0.17 then 0.00 | 0.04 |
  | `2e0494b` | 1.00 twelve times | 0.80 0.80 0.88 0.88 0.85 0.82 0.85 0.93 0.78 0.95 0.80 0.93 | 0.73 |

  Steps of 3 sd: 1.00 at every step but one (0.97 at step 11), against 0.53 at step 6 and 0.00 at step 12 before. A single `+4 sd` shift at level `L`: 1.00 at `L` = 0, 10, 20, 30, 50, 100 and 1,000, against 1.00, 1.00, 0.88, 0.03, 0.00, 0.00, 0.00 before. The wall the finding's option (b) left at `L = 1,000` is gone.
- Is the birth level a proper prior, and is the predictive still out of sample? Read and run. The prior mean of the run born after row `t` is `E[x_{t+1} | x_{1:t}, no change]` (`birth.rs:96-177`, called at `bocpd.rs:2687-2689` after the row is absorbed and the runs are pruned); that run first scores row `t+1` (`bocpd.rs:2073-2115` reads `run.prior_mean` before the row is added). So the centre is a function of rows up to `t` only and is fixed for the run's life: each factor `p(x_{t+1} | run, x_{1:t})` is a proper conditional density and the product is a proper joint model (no longer a product-partition model, which the entry does not claim). Run: replacing rows 900 onward of a 1,500-row stream leaves `p_change` and `run_mode` of rows 0 to 899 unchanged to the bit (`bocpd_birth.b4.out`, section A).
- Invariance (section A): `p_change` moves by at most 7.7e-14 under `x + 1e3`, 6.2e-11 under `x + 1e6`, 7.3e-13 under `x * 1e-6` and `x * 1e6`, 1.7e-10 under `x * 1e-6 + 1`, 0 under `-x`; `run_mode` is the same row for row in all six. The entry's "shift-invariance of `p_change` within 1e-9" holds.
- The default 0.01 against its neighbours (section B; 40 streams a cell; short-run rows per 1,000 rows of a flat 2,000-row stream, then share dated / median rows to the first dating / share with `p_change > 0.5` for one shift of `D` sd at level 0):

  | prior | quiet | `D = 1` | `D = 2` | `D = 4` | the same at level 1,000 |
  |---|---|---|---|---|---|
  | fixed, 1 (the default before) | 2.53 | 0.60 / 16 / 0.00 | 0.85 / 5 / 0.00 | 1.00 / 2 / 0.17 | 0.00 in all three |
  | fixed, 0.01 | 0.87 | 0.60 / 19 / 0.00 | 0.93 / 4 / 0.10 | 1.00 / 1 / 0.47 | 0.00 in all three |
  | birth, 0.001 | 0.44 | 0.60 / 24 / 0.00 | 0.93 / 4 / 0.05 | 1.00 / 2 / 0.40 | the same as at level 0 |
  | birth, 0.01 (the default now) | 0.86 | 0.60 / 19 / 0.00 | 0.93 / 4 / 0.07 | 1.00 / 1 / 0.47 | the same as at level 0 |
  | birth, 0.1 | 1.74 | 0.60 / 16 / 0.00 | 0.93 / 4 / 0.07 | 1.00 / 2 / 0.38 | 0.65 / 14, 0.93 / 4, 1.00 / 1 |
  | birth, 1 | 2.28 | 0.60 / 16 / 0.00 | 0.90 / 5 / 0.00 | 1.00 / 2 / 0.12 | 0.60 / 14, 0.90 / 5, 1.00 / 2 |

  On a level that does not travel the new default is the fixed prior at 0.01 to the printed digit, a third of the old default's quiet restarts, and no worse at dating any of the three sizes; the cost the entry records (a 1 sd shift dated 3 rows later in the median) reproduces. Nothing in this grid argues for another value: 0.001 halves the quiet restarts for 5 more rows of delay at 1 sd, 0.1 doubles them for 3 fewer.
- What is left (none of it a defect of the fix):
  1. A trend. The fixed prior went blind on a ramp; the birth prior follows it by restarting. Short-run rows per 1,000 on `x_t = s t + noise` (section D), `s` = 0.005 / 0.02 / 0.1 sd a row: 3.8 / 1.5 / 0.2 before, 23.8 / 66.6 / 544 now. That is the right reading of a ramp for a piecewise-constant model, and it is what the entry reports for the two `quality_control` series; a user with a trending series should difference it, and the docstring could say so.
  2. The scale has the same life-long prior the mean had. After the sd falls 300-fold at a fixed level, a shift of 4 of the new sd is dated in 0 of 40 streams under every prior tried, old and new (section C; 0.90 after a 30-fold fall; after a 300-fold rise 0.88 now against 0.30 before). The first rows' scale term stays in every run's variance estimate and is diluted only as `1/n`, so a run cannot learn a variance orders below it within its life. Older, outside this fix, and on record in general terms (the docstring's note that the prior's scale decides what counts as a break).
  3. One 15 sd outlier still starts a run in every stream under every prior (`p_change > 0.5` at the outlier in 40 of 40; about 19 short-run rows after it). Unchanged by this fix.

<a id="reg-02"></a>
### REG-02: fixed

Filed as [REG-02](REVIEW-2026-12-11.md#reg-02): Page-Hinkley's default (`drift_delta = 0.5`, `drift_threshold = 20`) buys heavy-tail safety with almost all of its power; a capped score does both

- Checked: run (`reg02_ph.py 100` and `reg02_cap.py` unchanged under both builds -> `reg02_ph.b3.out`, `reg02_ph.b4.out`, `reg02_cap.b3.out`, `reg02_cap.b4.out`; `delay_lib.py`, `far_lib.py`)
- The finding: Page-Hinkley's default threshold of 20 was safe on heavy tails and caught almost nothing; a capped score with a threshold near 8 does both. The change (`crates/rheon-core/src/drift.rs:72-80`, `:136`; `crates/rheon-core/src/drift/calibrate.rs:33-38`; "Page-Hinkley caps its increment score (`cap=4.0`, `drift_threshold=8.0`) ..."): each score is `min(|r|/sigma, cap)`, default cap 4 and threshold 8. This is the finding's own proposal.
- Evidence, the finding's own script (100 runs a cell; its column "caught@20" is the default of the build it runs under), share of breaks caught at the default, `2e11f39` -> `2e0494b`:

  | half-life | step | before | after |
  |---|---|---|---|
  | 50 | sd x3 / sd x5 / mean +4 sd | 0.00 / 0.37 / 0.46 | 0.72 / 0.95 / 1.00 |
  | 100 | sd x2 / sd x3 / mean +2 sd | 0.00 / 0.34 / 0.00 | 0.28 / 0.96 / 0.94 |
  | 200 | sd x2 / sd x3 / mean +1 sd / mean +2 sd | 0.01 / 0.98 / 0.00 / 0.74 | 0.71 / 1.00 / 0.00 / 1.00 |
  | 500 | sd x2 / mean +1 sd | 0.43 / 0.00 | 0.99 / 0.05 |

  No flag before the break in any cell, on either build. The new default reproduces the numbers the review measured for its own emulation of the proposal (`reg02_cap.b4.out`, column "default": 0.06, 0.72, 0.28, 0.96, 0.71, 1.00 against the emulation's 0.06, 0.82, 0.31, 0.98, 0.75, 1.00).
- False alarms at the new default (`far_lib.b4.out`, 1,000,000 rows a cell, half-life 50 / 100 / 200): Gaussian 0 / 0 / 0 flags; Student-t(3) 0.5 / 0.8 / 1.1 per 100,000 (5.7 to 6.3 before); AR(1) 0.3: 0 / 0.3 / 0.2. The run's earlier worry that an uncapped threshold of 8 flagged 3 of 300 healthy stretches at half-life 50 does not carry over to the capped default: none in 1,000,000 rows.
- What the cap does to a large real shift (`delay_lib`, median rows to the flag, half-life 50 / 200, before -> after): mean +5 sd: 12 / 7 -> 4 / 3; mean +20 sd: 2 / 2 -> 4 / 3. A capped row adds at most `4 - 0.80 - 0.5 = 2.7`, so three rows is the floor (`8 / 2.7 = 2.96`): one or two rows slower than before on a shift of 20 sd, faster everywhere below that. Two consecutive wild rows cannot flag; that is the point of the cap.
- What is left: a doubled sd at half-life 50 is still caught in 0.03 to 0.06 of runs (the scale absorbs it in about the time the sum needs); mean shifts of 1 sd or less are not seen at any half-life, by construction ([DRF-03](REVIEW-2026-12-11-UPDATE-2.md#drf-03)); the threshold does not follow `drift_delta` or `cap` ([DRF-01](REVIEW-2026-12-11-UPDATE-2.md#drf-01)).

<a id="reg-03"></a>
### REG-03: fixed in part

Filed as [REG-03](REVIEW-2026-12-11.md#reg-03): the drift detectors' defaults sit at false-alarm rates seven or more orders of magnitude apart, and two of them restart a healthy model every 500 to 700 rows

- Checked: run (`reg03_far.py` unchanged under both builds -> `reg03_far.b3.out`, `reg03_far.b4.out`; `far_lib.py`, `delay_lib.py`, `kswin_size.py`)
- The finding: the drift kinds' defaults sat seven or more orders of magnitude apart in false-alarm rate, and CUSUM and KSWIN flagged a healthy stream every 460 to 800 rows. The change (`crates/rheon-core/src/drift/calibrate.rs:30-38`, `:179-239`; `crates/rheon-core/src/drift/kswin.rs:63-73`; `crates/rheon-polars/src/spec/pinned.rs:1787-1819`; `crates/rheon-polars/src/spec/drift.rs:268-291`; "Page-Hinkley caps its increment score ... and drift detectors share one `false_alarm_rate` calibration target"): CUSUM's default threshold is Siegmund's for `1e-4` (8.05 at `drift_delta = 0.5`), KSWIN's `alpha` is `1e-4`, and `drift_options["false_alarm_rate"]` sets the threshold, `alpha` or ADWIN's `delta`.
- Evidence, the finding's own script (1,000,000 healthy Gaussian rows a cell, half-life 200), false flags per 100,000 rows at the defaults. The script's rows that set a value by hand now coincide with the defaults, which shows the defaults are what the entry says:

  | kind at its default | `2e11f39` | `2e0494b` |
  |---|---|---|
  | `page_hinkley` | 0.00 (Student-t(3): 5.70) | 0.00 (Student-t(3): 1.10) |
  | `cusum` | 215.80 | 11.20 (the row "h 8.05": 10.70 before, 11.10 now) |
  | `kswin` | 124.90 | 7.00 (the row "alpha 1e-4": 7.00 on both) |
  | `adwin` | 0.00 | 0.00 |
  | `ddm`, `error_above_sigma` 1 / 2 | 2.90 / 6.20 | 0.30 / 1.60 |
  | `eddm`, `error_above_sigma` 1 / 2 | 27.00 / 22.60 | 18.80 / 18.00 |

  CUSUM and KSWIN are within a factor of 1.6 of each other and of the target. The two that restarted a healthy model every few hundred rows no longer do. (`ddm` and `eddm` moved although their code did not: most of their flags fell in the first five half-lives, and the early residuals and scale of the `ewridge` the harness feeds them through moved with other entries of this change. Not followed further here.)
- What is left:
  1. The spread at the defaults is now four orders, not seven: Page-Hinkley's implied Gaussian rate is 4.25e-8 a row (derived; none in 1,000,000 rows here) against 1.1e-4 for CUSUM, by the owner's recorded choice to keep Page-Hinkley safe on heavy tails.
  2. `false_alarm_rate` is a rate only for two of the four kinds that take it (`far_lib.b4.out`, realized over target on Gaussian rows): Page-Hinkley 0.87 / 0.56 / 0.40 at half-life 50 and 0.96 / 0.86 / 0.90 at half-life 200 for targets 1e-3 / 1e-4 / 1e-5 ([DRF-04](REVIEW-2026-12-11-UPDATE-2.md#drf-04)); CUSUM 1.04 / 1.12 / 2.10 at half-life 200; KSWIN 0.25 / 0.59 / 0.70 / 0.50 for 1e-2 / 1e-3 / 1e-4 / 1e-5; ADWIN 0 flags in 1,000,000 rows at 1e-4, 1e-3 and 1e-2 and 2 flags at 0.1 (a rate of 2e-6 for a "target" of 0.1). `docs/DIAGNOSTICS.md:400-406` says "~0" for ADWIN, so this is on record; the option's name promises more than it does there.
  3. The rate is for white Gaussian residuals: [DRF-02](REVIEW-2026-12-11-UPDATE-2.md#drf-02) (serial correlation), and Student-t(3) costs CUSUM 12.7 to 13.9 times its target and Page-Hinkley at an explicit 1e-4 13.0 times (documented for CUSUM as "~100").
  4. KSWIN's power at the new level: [DRF-06](REVIEW-2026-12-11-UPDATE-2.md#drf-06).
  5. Page-Hinkley's default does not follow `drift_delta`: [DRF-01](REVIEW-2026-12-11-UPDATE-2.md#drf-01).

<a id="reg-05"></a>
### REG-05: fixed (the edge that remains is a ratio, documented, and is DRF-05)

Filed as [REG-05](REVIEW-2026-12-11.md#reg-05): `gmm`'s `reg_covar = 1e-6` is an absolute number in squared feature units, and it is also the identifiability test, so small-scale features never start

- Checked: run (`reg05_gmm.py` unchanged under both builds -> `reg05_gmm.b3.out`, `reg05_gmm.b4.out`; `gmm_scale.py` under both)
- The finding: `reg_covar = 1e-6` was an absolute variance and also the identifiability test, so features with sd under about 1e-3 never started. The change (`crates/rheon-core/src/cluster/gmm.rs:142-156`, `:1201-1267`; "`gmm` defaults to per-feature variance-relative regularization `reg_covar="scale"`"): the default floor is `1e-6` times each feature's variance in the start buffer (the mean of them for `spherical`), fixed at the start and stored; k-means++ distances are standardised by the same buffer sd.
- Evidence, first scored row of 6,000 (never = no row scored), the finding's own script. The script passes no `reg_covar`, so under the newer build it exercises the new default (its printed column "reg_covar" still says 1e-06 for those rows: that label is the script's, not the library's):

  | cluster sd | `full` before / after | `diag` | `spherical` | `tied` |
  |---|---|---|---|---|
  | 1, 1e-2, 2e-3, 1e4 | 64 / 64 | 16 / 16 | 32 / 32 | 128 / 128 |
  | 1e-3 | never / 64 | 128 / 16 | 32 / 32 | 2,048 / 128 |
  | 5e-4 | never / 64 | 2,048 / 16 | 2,048 / 32 | never / 128 |
  | 1e-4 | never / 64 | never / 16 | never / 32 | never / 128 |

  Accuracy 0.997 in every started cell, both builds. An explicit `reg_covar=1e-14` at sd 1e-4 and `1e2` at sd 1e4 give the same rows as before (the absolute meaning is kept).
- Equivariance beyond the changelog's powers of two (`gmm_scale.py` (a)): features rescaled by (1e-3, 1e3), (3.7e-5, 2.2e4), (1e-4, 1e-4), (0.3, 0.3), (1e5, 1e5): `full`, `diag`, `tied`: same first scored row and zero rows of 5,936 / 5,984 / 5,872 with a different cluster in all five; `spherical`: identical under the three isotropic rescalings, 145 of 5,968 rows differ under the two anisotropic ones (as the entry says: isotropic only for `spherical`).
- What is left: the floor is relative to the buffer's total variance, so the limit is now "a component's sd above a thousandth of the feature's" (documented in the builder). [DRF-05](REVIEW-2026-12-11-UPDATE-2.md#drf-05) has the input and a better reference. The floor is fixed at the start: by the formula a later change of the data's scale by a factor `g` changes the floor's share of the variance to `1e-6 / g^2`, which matters only for a shrink of about a thousandfold (derived, not run).

### DRF: what was read and run

Read closely (at `2e0494b`): `crates/rheon-core/src/drift/calibrate.rs` (all),
`crates/rheon-core/src/drift.rs` (the Page-Hinkley recursion and the diff),
`crates/rheon-core/src/drift/detector.rs:60-110` (what each kind is fed),
`crates/rheon-core/src/drift/cusum.rs:1-80`, `crates/rheon-polars/src/spec/drift.rs` (the diff),
`crates/rheon-polars/src/spec/pinned.rs:1775-1820` (how the default threshold is resolved),
`crates/rheon-core/src/bocpd/birth.rs` (all), the diff of `crates/rheon-core/src/bocpd.rs`,
the diff of `crates/rheon-core/src/cluster/gmm.rs`, the `bocpd` part of the diff of
`python/rheon/_spec_changepoint.py`. Changelog entries read in full: "Page-Hinkley caps its
increment score ...", "`bocpd` centers each newborn run on the level at its birth ...",
"`gmm` defaults to per-feature variance-relative regularization ...".

Skimmed: `drift/kswin.rs` (the diff only). Not reached: `drift/adwin.rs`, `ddm.rs`, `eddm.rs`
(unchanged in this range), the Rust unit tests, `spec/pinned.rs` beyond the two functions above
(the saved-state side belongs to another area), `_spec_regimes.py`, `_spec_cluster.py`.

Scripts (all in this area's scratch folder; `*.b3.out` is the build at `2e11f39`, `*.b4.out`
the build at `2e0494b`):

- the earlier findings' own scripts, run unchanged by their full path:
  `reg01_stairs.py`, `reg02_ph.py`, `reg02_cap.py`, `reg03_far.py`, `reg05_gmm.py` (they live
  in `verify-v3-statespace-regimes-time/`; `drift_harness.py` was copied here for my own
  scripts);
- `ph_theory.py` (numpy only, no library): the Wald exponent by quadrature and a simulation of
  the two recursions under the null;
- `far_lib.py`, `delay_lib.py`: realized false-alarm rates and detection delays through the
  library; `bocpd_birth.py`; `gmm_scale.py`.

Under the build at `2e11f39` the five earlier scripts reproduce their stored outputs byte for
byte (`reg05_gmm` after sorting its lines, which print dictionaries in hash order). Further
scripts of mine: `ph_delta_theory.py`, `ph_delta_lib.py`, `ph_decay_fix.py`, `kswin_size.py`,
`claims_small.py`; `run_b4.sh` is the runner that started the newer build's runs.

Builds compared: `2e11f39` and `2e0494b`, dev-wheel profile, shared 4 cores, one or two threads.
Three runs took longer than two minutes while the machine was loaded (`far_lib.py` 181 s,
`bocpd_birth.py` 198 s under the newer build; `ph_theory.py`, numpy only on one thread, about
four minutes). Nothing was built or installed; no checkout was written to.

### DRF: the change's own claims, tested

- "null Gaussian rates near `4e-8` per row" (Page-Hinkley entry): `exp(-8 theta*)/5.56 = 4.25e-8` by quadrature (`ph_theory.out`, section 1), and the formula itself reproduces by simulation at thresholds 3 to 6.3 (section 2). With the decaying mean the re-implementation gives 1 and 2 flags in 2e8 rows at half-lives 50 and 200; the library none in 3,000,000 rows. Held (the realized rate is at or below the stated one).
- "Student's `t(3)` rates to `0.1-1.2 / 100k` across half-lives 50 to 200": library 0.5, 0.8, 1.1 per 100,000 at half-lives 50, 100, 200 (`far_lib.b4.out`). Held.
- "improving break detection power over the uncapped `threshold=20` default across doubled spread, tripled spread, and `+2 sigma` mean shifts": `reg02_ph` under both builds, table under [REG-02](#reg-02). Held in every cell.
- "`"cusum"` ... `h ≈ 8.05` ... cutting Gaussian false alarms from ~`215 / 100k` to ~`10 / 100k`": 215.8 -> 11.2 (`reg03_far`); Siegmund's value 8.0454 re-derived (`ph_delta_theory.out`) and the ideal recursion realizes 1.007e-4 (`ph_theory.out`, section 5). Held.
- "`"kswin"` defaults to `alpha=1e-4` ... from ~`130 / 100k` to ~`6-8 / 100k`": 124.9 -> 7.0. Held.
- "`"page_hinkley"` accepts explicit `false_alarm_rate` via the capped half-normal Wald exponent" (3.93, 5.14, 6.34 in `docs/DIAGNOSTICS.md`): 3.9298, 5.1372, 6.3445 by quadrature. Held; the realized rate is 0.40 to 0.96 of the target depending on half-life ([DRF-04](REVIEW-2026-12-11-UPDATE-2.md#drf-04)).
- "drift detectors share one `false_alarm_rate` calibration target" / "One `false_alarm_rate` knob calibrates detectors to a shared Gaussian null rate": held for CUSUM (1.04 to 2.1 times the target) and Page-Hinkley (0.40 to 0.96); KSWIN 0.25 to 0.70; did not hold for ADWIN (no flag in 1,000,000 rows at 1e-4 to 1e-2, a rate of 2e-6 at 0.1), which the same table records as "~0".
- "`"ddm"` and `"eddm"` refuse `false_alarm_rate` pointing to `drift_sigmas` and `beta`": both refuse with that text; `false_alarm_rate` beside `drift_threshold` is refused; 0 and 1 are refused, 0.5 is refused as too large for a positive threshold (`claims_small.b4.out`). Held.
- "`float("inf")` leaves scores uncapped" and 2.1.0's default is `cap="inf"`, threshold 20: `cap=inf, drift_threshold=20` on the newer build flags the same four rows of a 60,000-row Student-t(3) stream as the older build's default (`claims_small.b3.out`, `claims_small.b4.out`). Held on that stream.
- "dating every step of a 12-step `+5 sd` staircase and `+4 sd` shifts at levels `0..1,000 sd`" (`bocpd` entry): `reg01_stairs.b4.out`. Held.
- "keeping quiet restarts at or below the fixed `kappa_0=1.0` baseline": 0.86 against 2.53 short-run rows per 1,000 on flat streams (`bocpd_birth.b4.out`, section B). Held. (On the staircase stream the same count reads 0.73 against 0.04, because the old prior was blind there.)
- "shift-invariance of `p_change` within `1e-9`": 6.2e-11 at a shift of 1e6. Held.
- "`delay_1sd` 35/26 to 43/37" (the direction: a later dating of a 1 sd shift): median 16 -> 19 rows on my streams. Held in direction; the ledger's own numbers were not rerun.
- "Assignments and start rows are equivariant under independent per-feature power-of-two rescaling ... for `diag`, `tied`, and `full` (and isotropic rescaling for `spherical`)" (`gmm` entry): held, and also for factors that are not powers of two ([REG-05](#reg-05) above).
- "small return scales (`sd = 1e-3`, `1e-4`) start cleanly": held (`reg05_gmm.b4.out`).
- "explicit numeric `reg_covar=1e-6` reproduces 2.1.0": not tested as a whole; `reg_covar=1e-14` and `1e2` give the older build's rows on the finding's data.
- The saved-state claims of the three entries (pins, schema 74, older states continuing to the bit): could not test here; they belong to the saved-state area.

### DRF: checked and found sound

- `C0 = 5.56` and `theta*(4, 0.5) = 1.9071506`: independent quadrature and 6e8 simulated rows agree with both to 1 to 3% (`ph_theory.out`, sections 1 and 2).
- Siegmund's two-sided inversion in `cusum_threshold`, including the three numerical branches: 8.0454 at (1e-4, 0.5) re-derived by bisection; realized 1.007e-4 with a known scale and 0.88 to 0.98 of the target with the scale estimated at half-lives 50 and 200.
- `page_hinkley_capped_mean`: `E min(|Z|, 4) = 0.797870` by quadrature against the closed form's use in the root.
- The birth prior is causal and proper ([REG-01](#reg-01) above): the centre of a run is a function of the rows before its first one, fixed for its life; rows before a change of later rows are unchanged to the bit.
- `bocpd`'s default is unit-free and level-free in the run (`x + c`, `a x`, `-x`).
- `gmm`'s buffer variance is computed about the buffer's mean after dividing by the largest deviation (`gmm.rs:1222-1243`), so it does not overflow or underflow at the scales tried (1e-6 to 1e5), and a constant feature gives `not_identified`, as before.
- The cap on a real shift: three rows at least to a flag, measured 3 to 4 rows at +5 and +20 sd.
- Refusals around `false_alarm_rate`: beside the value it replaces, with a clock column (read at `spec/drift.rs`, not run), out of (0, 1), and too large for a positive threshold.

### DRF: leads not confirmed

- `ddm` and `eddm` false-flag counts moved between the builds (2.9 / 6.2 -> 0.3 / 1.6 and 27.0 / 22.6 -> 18.8 / 18.0 per 100,000) although `drift/ddm.rs` and `eddm.rs` did not change; most of their flags are in the first five half-lives, so the cause is probably the early residuals and scale of the `ewridge` in the harness. Not traced.
- `bocpd`'s scale prior is kept for life as the mean prior was: after a 300-fold fall of the sd no 4-sd shift is dated under any prior ([REG-01](#reg-01), what is left, item 2). Shown by run; the remedy (a per-run scale prior at birth, as for the mean) was not worked out or tested, and a conjugate variance prior that follows the data needs care to stay proper.
- `gmm` in `tied` with one tight feature reads `not_separated` on 5,984 rows where `full` and `diag` read `not_identified` (`gmm_scale.b4.out`, (d)): the reason differs by covariance type for the same cause. Not followed.
- A folded run (`max_run`) keeps the prior mean of its birth for good while its mean follows the stream; by the formula the inflation is `kappa_0 L^2 / n` with `L` the travel since birth in sd, negligible at 0.01 unless a level travels about `10 sqrt(max_run)` sd without one restart. Derived only; on a ramp the model restarts long before ([REG-01](#reg-01), what is left, item 1).
- Whether a cap other than 4 with its own threshold does better on both tails at equal power was not searched; the review's earlier grid (cap 3 against cap 4 at threshold 8) is the only evidence, and it favours 4.
- KSWIN at `false_alarm_rate = 1e-6`: no flag in 1,000,000 rows, which a rate of 1e-6 cannot be told from.

<a id="area-glf"></a>
## `glm`, `ftrl` and `sgd` (GLF)

*9 entries. The area covers `glm`'s gate and level rule, `ftrl`'s and `sgd`'s new defaults. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-glf).*

<a id="gate-01"></a>
### GATE-01: fixed in part

Filed as [GATE-01](REVIEW-2026-12-11-EXTENSION.md#gate-01): the gate serves rows while the capped recursion is still climbing from a linear predictor of 0 to the target's level

- Checked: run (`g10_coldstart.py`, 100 streams of 200 rows a case, both builds; `n7_misc.py`,
  after build; `g10b_warn.py`); read (`glm.rs:2104-2262`, `:3022`, `glm/level.rs:106-141`).
- What the finding said and what the owner changed: the gate served rows while the capped
  recursion was still climbing from a linear predictor of 0 to the target's level. The entry
  **`glm` gates its pre-refit first rows…** withholds rows as `not_identified` until the level is
  identified (`glm/level.rs:106`), starts the fit from the waiting rows (`glm.rs:2196-2262`,
  `identify`), and withholds the row after a step that met the cap while a refit is pending
  (`glm.rs:3022`, `cut_step`).
- Evidence (rows of the first 200 whose served prediction is off the true mean by more than a
  factor e; median over streams, then the largest stream; target means 1, 20, 500, 1e4, 1e6):

  | case | `2e11f39` median | `2e0494b` median | `2e11f39` max | `2e0494b` max |
  |---|---|---|---|---|
  | Gamma | 0, 1, 11, 23, 39 | 0, 0, 0, 0, 0 | up to 49 | 2 at every mean |
  | Poisson | 1, 1, 9, 16, 28 | 1, 0, 0, 0, 0 | 12, 6, 48, 48, 49 | 15, 4, 26, 30, 48 |

  The Gamma's rows are now identical across the five means (unit-free). Gamma at 1e6 with
  `standardize=False`: median 42 to 0, max 51 to 4. Half-life 50: median 37 to 0.
- What is left: (1) the Poisson's tail. Under `2e0494b` at mean 500, 8 of 100 streams still serve
  a row off by more than e (3 by more than e³); at mean 1e6, 13 of 100 (5 by more than e³). The
  largest served error in log units by mean: 2.36, 2.12, 5.15, 11.40, 20.09. The worst stream
  (mean 1e6) serves row 4 at a log error of −20.1, withholds rows 5, 6, 8 and 10, and serves rows
  11 to 63 at log errors between −7.2 and +13.2 until the refit at row 64. Read in the code: when
  the fit of the waiting rows is not accepted (a clipped row, or leverage-dominated;
  `glm.rs:2215-2262`) the start falls back to the bounded one-pass step from `g(ȳ)`, the
  recursion then climbs under the cap again, `cut_step` covers only the one row after a capped
  step, and the gate's `s²` holds nothing about the distance still to travel. A guard that would
  close it: withhold while the last step met the cap *or* while the buffer's own deviance at the
  current coefficients is above its value at the accepted start by more than the family's
  chi-square bound; or simply withhold until the refit when the fallback was taken. (2)
  `refit_rows=0` under the Poisson at mean 1e6 is unchanged: up to 164 rows off by more than e
  and a largest log error of 32.36 in both builds. (3) `g10b_warn.py` stops under `2e0494b`
  because its input no longer has a served row off by more than e; its question (does the warning
  name such rows) was not asked again on the tail streams above.

<a id="gate-02"></a>
### GATE-02: fixed

Filed as [GATE-02](REVIEW-2026-12-11-EXTENSION.md#gate-02): `emit_error_inflation` changes a glm's `emit_breaks` outputs

- Checked: run (`g07_isolation.py`, both builds).
- What the finding said and what the owner changed: `emit_error_inflation` changed a glm's
  `emit_breaks` outputs. The entry **`glm` gates its pre-refit first rows…** names the coupling
  as fixed.
- Evidence: `2e11f39`: turning the output on moved `studentized_y` on 165 rows, `cusum_y` on 164
  and `cusum_sq_y` on 164. `2e0494b`: "other columns that moved: none".
- What is left: nothing found.

<a id="gate-03"></a>
### GATE-03: fixed in part

Filed as [GATE-03](REVIEW-2026-12-11-EXTENSION.md#gate-03): with the dispersion fixed at 1, the gate moves with a Tweedie target's units and is off by the dispersion for the Gamma

- Checked: run (`g02_units.py`, `n1_gate_cov.py`, `n6_theory.py`); read (`glm.rs:1654-1770`,
  `:2604-2840`).
- What the finding said and what the owner changed: with the dispersion fixed at 1 the gate moved
  with a Tweedie target's units and was off by the dispersion for the Gamma. The entry **`glm`'s
  gate reads the estimator's whole error under decay…** estimates the dispersion from the
  out-of-sample unit deviances (`dispersion_of`, `glm.rs:2604`), takes an upper confidence bound
  (`upper_bound_factor`, `glm.rs:1695`) and floors it with a Pearson estimate from precise rows.
- Evidence: Tweedie `p = 1.5`, rows withheld as `not_identified` when the target is multiplied by
  1e-4, 1e-2, 1, 1e2, 1e4: `2e11f39` 408, 16, 8, 5, 5 (no decay) and 1961, 16, 7, 4, 4 (half-life
  100); `2e0494b` 10, 13, 22, 24, 24 and 9, 12, 21, 23, 23. Gamma with a coefficient of variation
  of 3: served rows whose true `φ s²` is above 1: 49 to 0; rows withheld 7 to 66 (no decay), 6 to
  74 (half-life 100). At a coefficient of variation of 0.1: 7 to 3 withheld. Coverage of the
  Gamma's served rows: see "The change's own claims, tested".
- What is left: the Tweedie's count still moves with the units (9 to 24), and the fit itself
  still does (largest relative difference of prediction over unit, 3.6). Where zeros dominate,
  the Tweedie's estimate reads a fraction of the true dispersion: [GLF-03](REVIEW-2026-12-11-UPDATE-2.md#glf-03).

<a id="gate-04"></a>
### GATE-04: fixed

Filed as [GATE-04](REVIEW-2026-12-11-EXTENSION.md#gate-04): on a direction the penalty alone holds, the gate reads the feature's raw units and halves under any decay

- Checked: run (`g03_firstmove.py`, `g04_gap.py`, both builds).
- What the finding said and what the owner changed: on a direction only the penalty holds, the
  gate read the feature's raw units and halved under any decay. The entry **`glm`'s gate reads
  the estimator's whole error under decay…** adds the prior's term at full weight under decay
  (`s² = ρ q + (1−ρ) x̃'APAx̃`) and withholds the first move of a flat feature (`departs_flat`,
  `glm.rs:2643`).
- Evidence: a flat indicator's first move is `not_identified` under `2e0494b` in every coding
  tried (0/0.5, 0/1, 0/2, 0/1000), at half-lives infinite, 400 and 100, and at `ridge=4`; under
  `2e11f39` it was served or withheld by coding and by decay. A stretch of K rows with a null
  target at half-life 50, emitted inflation at a probe row: `2e11f39` falls from 1.23365 to
  1.22905 over 100 rows (uncertainty shrinking while nothing is learned); `2e0494b` rises from
  1.23514 to 1.26933 (K = 100), 2.52 (250), 11.3 (1000). Rows of weight 0 leave it at 1.23514.
- What is left: nothing found.

<a id="gate-05"></a>
### GATE-05: fixed

Filed as [GATE-05](REVIEW-2026-12-11-EXTENSION.md#gate-05): at `min_weight=0` the row before any data is served at `g^-1(0)` and the next rows are withheld

- Checked: run (`g05_edges.py`, both builds).
- What the finding said and what the owner changed: at `min_weight=0` the row before any data was
  served at `g⁻¹(0)`. The entry **`glm` gates its pre-refit first rows…** names it.
- Evidence: row 0 at `min_weight=0`: `2e11f39` serves 1.0 (Poisson), 0.5 (binomial), 1.0 (Gamma);
  `2e0494b` withholds it as `not_identified`. The first row of a new group likewise.
- What is left: nothing found.

<a id="gate-06"></a>
### GATE-06: stands

Filed as [GATE-06](REVIEW-2026-12-11-EXTENSION.md#gate-06): two refactorizations a row that the cache does not cover

- Checked: run (`g09b_cost.py`, the earlier script with its emit variants enabled for both builds,
  one clean round a build one after the other; `g09_cost.py`).
- What the finding said and what the owner changed: two refactorizations a row that the factor
  cache does not cover. No entry names it.
- Evidence (microseconds a row, 40 features, Poisson, `2e11f39` then `2e0494b`): (a)
  `standardize=False` alone 18.1 and 16.6; with `emit_error_inflation` 28.3 and 28.4; with
  `max_error_inflation` too 39.4 and 41.4. (b) a target on one row in ten: default 13.8 and 14.2
  against 3.6 and 3.2 with `standardize=False`.
- What is left: all of it, at the same size.

<a id="gate-07"></a>
### GATE-07: fixed in part

Filed as [GATE-07](REVIEW-2026-12-11-EXTENSION.md#gate-07): the constant's doc states two bounds that its own formulas do not reach, and the emitted inflation is first order where the gate's reasoning is not

- Checked: read (`glm.rs:1620-1632`).
- What the finding said and what the owner changed: the constant's doc stated two bounds its own
  formulas do not reach, and the emitted inflation is first order where the gate's reasoning is
  not. The entry **`glm` gates its pre-refit first rows…** corrects the docstring.
- Evidence: the doc at `2e0494b` states 1.6487 (`E[μ̂/μ]` at `s² = 1`) and 2.2565 (root mean
  square relative error), which are `e^{1/2}` and `√(e²−2e^{1/2}+1)`.
- What is left: the second half (the emitted column is a first-order reading) was not checked in
  this pass.

<a id="glm-01"></a>
### GLM-01: fixed

Filed as [GLM-01](REVIEW-2026-12-11.md#glm-01): `ftrl` under a half-life keeps a prior that does not age against evidence that does; at the defaults a 5% event is predicted at 17-23% and a unit-variance logit slope keeps 54-69% of itself

- Checked: run (`glm01_ftrl_rate.py`, `glm01_ftrl_slope.py`, both builds); read
  (`ftrl.rs:17-150`, `:446-480`, `:660-695`).
- What the finding said and what the owner changed: under a half-life the prior did not age while
  the evidence did, so a 5% event was predicted at 17-23% and a unit logit slope kept 54-69% of
  itself. The entry **`ftrl` ages its opening proximal prior…** seeds `beta/alpha` into the
  decaying proximal sum, decays the squared-gradient sum by `λ²`, takes the intercept out of `l1`
  and `l2`, and changes the defaults to `standardize=True`, `l2=0.0`.
- Evidence (mean prediction over the last half of 60,000 rows, defaults):

  | true rate | half-life | `2e11f39` | `2e0494b` |
  |---|---|---|---|
  | 5% | 50 | 0.2314 | 0.0395 |
  | 5% | 100 | 0.1700 | 0.0451 |
  | 5% | 1000 | 0.0699 | 0.0500 |
  | 1% | 50 | 0.2103 | 0.0014 |
  | 1% | 100 | 0.1448 | 0.0046 |
  | 1% | 1000 | 0.0353 | 0.0097 |

  Slopes kept (truth 1): `2e11f39` 0.545 to 0.961, and 0.026 at a feature sd of 0.1; `2e0494b`
  1.008 to 1.099 (logistic 1.099, 1.055, 1.012 at half-lives 50, 100, 1000; squared 1.018,
  1.008), the same at every feature scale.
- What is left: the pull toward 0.5 the finding described is gone. The table also shows the new
  reading is *low* at short half-lives (a 1% event at 0.14% and 0.46%): that is a property of the
  step the fix keeps, not of the prior, and is filed as [GLF-01](REVIEW-2026-12-11-UPDATE-2.md#glf-01). The first review's own correction
  note on this finding had measured it (`beta=0, l2=0`: 0.48% and 0.15%).

<a id="glm-03"></a>
### GLM-03: fixed

Filed as [GLM-03](REVIEW-2026-12-11.md#glm-03): `sgd`'s default `learning_rate=0.01`, constant, is tied to neither the spec's half-life nor the number of features: memory is about 100 rows whatever `half_life` says, and the excess error is `0.01(k+1)/(2 − 0.01(k+1))` of the noise

- Checked: run (`glm03_sgd_rate.py 5 20 50`, `glm03_sgd_corr.py`, `n4_sgd.py`, both builds;
  `n7_misc.py`); read (`spec/pinned.rs:1559-1612`, `sgd.rs:2004-2033`, `:2328`).
- What the finding said and what the owner changed: the default `learning_rate=0.01`, constant,
  was tied to neither the half-life nor the number of features. Under a finite half-life the
  default is now `schedule="inv_scaling"`, `power=1`, `learning_rate=1`, a gain of `1/(1+λW)`.
- Evidence (excess squared error over the noise, 5, 20, 50 features):

  | half-life | `2e11f39` | `2e0494b` | `ewridge` |
  |---|---|---|---|
  | 100 | 0.0297, 0.1183, 0.3418 | 0.0202, 0.0788, 0.2119 | 0.0201, 0.0760, 0.1849 |
  | 1000 | 0.0299, 0.1194, 0.3456 | 0.0020, 0.0073, 0.0173 | 0.0020, 0.0073, 0.0170 |

  Row weights (10 features, half-life 200; weights 0.05, 0.2, 1, 100): excess `2e11f39` 0.0031,
  0.0117, 0.0590, 1.1906; `2e0494b` 0.0186, 0.0196, 0.0198, 0.0199 (`ewridge` 0.0197). Rows to
  recover from a break: 2214, 420, 59, 19515 to 251, 244, 242, 242 (`ewridge` 241). Drift:
  `sgd` and `ewridge` within 1.5% of each other in three cases. Short half-lives, where the
  least-mean-squares stability number `(1−λ)(k+3)/2` is not small: 5 features at half-life 10,
  0.247 (`ewridge` 0.228; the entry's formula 0.274); 20 at 20, 0.532 (0.409; 0.588); 50 at 50,
  0.549 (0.411; 0.553); 100 at 200, 0.213 (0.186; 0.213). No divergence in any served case; cases
  with `(1−λ)(k+1)` near 1 are withheld by `min_weight` in both models.
- What is left: the recorded caveat on correlated features stands, changed in size (correlation
  0.9, 20 features, half-life 1000: early error 0.1381 to 0.2667 against `ewridge` 0.0083, late
  error 0.1300 to 0.0098; correlation 0.99: 0.1989 and 0.1323 to 0.1533 and 0.0911). At row
  weights of 1e3 and above the match is lost again: [GLF-06](REVIEW-2026-12-11-UPDATE-2.md#glf-06).

### GLF: what was read and run

Read: the changelog entries for this area (**`ftrl` ages its opening proximal prior, leaves the
intercept unpenalized, and defaults to `standardize=True` and `l2=0.0`; `sgd` matches its default
learning rate to `half_life`**; **`glm` gates its pre-refit first rows, fixes `min_weight=0` and
`emit_breaks` + `emit_error_inflation` coupling, and corrects the `s² = 1` docstring ratio**;
**`glm`'s gate reads the estimator's whole error under decay, takes no scale from a flat feature,
and estimates the Gamma's and the Tweedie's dispersion** (plan entry 693); **`glm`'s gate takes
three settings**; **`glm`'s gate under decay costs up to 13% of a row**); the earlier findings
[GATE-01](#gate-01) to [GATE-07](#gate-07), [GLM-01](#glm-01) and [GLM-03](#glm-03) as filed, with their run records; at `2e0494b`
`crates/rheon-core/src/ftrl.rs` (module docs, `weight_of`, the teach step, the standardized read),
`crates/rheon-core/src/glm.rs` (the gate's constants, `dispersion_at`, `upper_bound_factor`,
`read_of`, `waits`, `identify`, `decay_share`, `dispersion_of` to `seed_dispersion`, `learn`'s cap
and `cut_step`, the refit commit, the row step), `crates/rheon-core/src/glm/level.rs`,
`crates/rheon-core/src/sgd.rs` (the scaler helpers the diff touches, `step_cap`, the clip, the
shared rate) and `crates/rheon-polars/src/spec/pinned.rs:1559-1612` (`sgd`'s default under decay).

Run, under both builds (the `2e11f39` build as "before", the `2e0494b` build as "after", outputs
`<script>.b3.out` and `<script>.b4.out`): the earlier gate scripts `g01_stat`, `g02_units`,
`g03_firstmove`, `g04_gap`, `g05_edges`, `g06b_early`, `g07_isolation`, `g08_chunks`, `g09_cost`,
`g10_coldstart`, `g10b_warn`, `g11_claims` (copied into this pass's folder because they import a
helper from their own folder; the helper has one line added so that it names the new build, nothing
else is changed); the earlier `glm01_ftrl_rate`, `glm01_ftrl_slope`, `glm03_sgd_rate`,
`glm03_sgd_corr` (run unchanged from their own folder); and this pass's `n1_gate_cov.py` (coverage
of the gate by simulation, 300 streams of 150 rows a case, eleven cases, half-lives infinite and
30), `n2_se_direct.py` (the library's `s²` against three direct computations), `n3_ftrl.py`,
`n8_ftrl_rare.py` (ftrl: separable rows, drift, target and feature units, hard rules, an emulation
of the rare-event step), `n4_sgd.py`, `n7_misc.py`, `n9_sgd_clip.py` (sgd: short half-lives, row
weights with and without the clip, a break, drift; the worst Poisson cold-start streams), `n5_cost.py`, `g09b_cost.py` (time a row),
`n6_theory.py` (numpy and scipy only: the bound's cube against the exact chi-square quantile, the
Gamma's closed form, the Tweedie's mean deviance at the true mean, the stopped Poisson level).

Not run: `g02b_fit_units`, `g05b_w0`, `g06_calib`, `g06c_one`, `g12*` of the earlier scripts; the
Rust unit tests (no build tool was used); the state-continuation exceptions the entries name (another area's ground). `g01_stat`, `g06b_early` and `g11_claims` were rerun and their
outputs differ between the builds as the entries say they must (the statistic and the first rows
changed); the differences were not gone through line by line. [GLM-04](#glm-04) and later of the first
review are not touched by this change and were not looked at.

All timings are on a shared machine with a development build; they are given as read and no
conclusion rests on a difference under about a tenth.

### GLF: the change's own claims, tested

- "Under a half-life the read is `ρ q + (1−ρ) x̃'APAx̃`": holds. `n2_se_direct.py` computes both
  forms from the library's own coefficients and state: the `2e0494b` library equals the new form
  to 4e-14 (half-lives 50, 5, and 20 with `ridge=25`, with a trending feature); the `2e11f39`
  library equals `ρ q` to 4e-14. The two differ by a median of +0.9% (half-life 50), +8% (5),
  +26% (20, ridge 25). Against the exact sandwich with the squared-weight matrix in place of the
  scalar `ρ`: median +1.2%, +15%, +1.5%, and −4.3% and +7.3% with a trend. The scalar is an
  approximation of modest size; it is not a finding.
- "The bound is a 95% bound" (`dispersion_confidence`): holds for the Gamma. Share of rows whose
  read dispersion is under the truth: 1.1% to 4.0% (coefficient of variation 0.5), 0.3% to 3.0%
  (2). Read over truth, median: 7.5 at row 10, 1.96 at row 30, 1.33 at row 100, 1.25 at row 149.
  It does not hold for a sparse Tweedie: [GLF-03](REVIEW-2026-12-11-UPDATE-2.md#glf-03).
- The bound's factor "8.5 at 3 degrees of freedom, 2.5 at 10, 1.44 at 50": holds. Wilson-Hilferty
  cube against the exact `ν/χ²(ν, 0.05)`: 9.14 and 8.53 at 3, 4.43 and 4.37 at 5, 2.544 and 2.538
  at 10, 1.438 and 1.438 at 50; conservative below 3 (95.5 against 45.1 at 1.5).
- "The Gamma's closed form is within 1.4%": holds; largest error 1.25% over `φ` from 0.01 to 50.
- Coverage by simulation (realised squared error of the linear predictor over the read `se²`, by
  bin of read `se²`: (0, 0.05], (0.05, 0.25], (0.25, 0.5], (0.5, 1]), `2e0494b`:

  | case | no decay | note |
  |---|---|---|
  | Poisson, mean 5 | 1.19, 1.10, 0.88, 0.75 | half-life 30: 1.07, 1.08, 0.88, 0.86 |
  | Poisson, mean 0.2 | 2.45, 1.16, 1.01, 0.95 | first 20 rows mean squared z 1.8 to 2.0 |
  | Poisson, mean 0.02 | –, 11.60, 2.59, 0.92 | [GLF-04](REVIEW-2026-12-11-UPDATE-2.md#glf-04) |
  | binomial, rate 0.5 | 0.86 to 0.94 | sound |
  | binomial, rate 0.05 | 1.73, 0.95, 0.78 (three bins with rows) | [GLF-04](REVIEW-2026-12-11-UPDATE-2.md#glf-04) |
  | Gamma, cv 0.5 | 0.76, 0.52, 0.33, 0.19 | conservative |
  | Gamma, cv 2 | 0.95, 0.91, 0.85, 0.81 | sound |
  | Tweedie 1.5, φ 1, mean 5 | 0.67 falling to 0.26 | conservative |
  | Tweedie 1.5, φ 1, mean 0.01 | 1.27, 1.32, 1.26, 1.05 | [GLF-03](REVIEW-2026-12-11-UPDATE-2.md#glf-03) |
  | Tweedie 1.1, φ 4, mean 0.1 | 15.2, 3.60, 2.28, 1.62 | [GLF-03](REVIEW-2026-12-11-UPDATE-2.md#glf-03) |

  Share of served rows off by more than 1 in log units, `2e11f39` to `2e0494b` (same streams):
  Gamma cv 2, 15.9% of 42,778 to 5.6% of 33,864; Tweedie 1.5 mean 0.01, 50% of 40,451 to 10.7%
  of 29,171; Poisson 0.02, 46% of 22,906 to 25% of 10,372; Tweedie 1.1, 27% of 35,635 to 24% of
  11,591; Poisson 0.2, 5.4% of 39,914 to 6.7% of 37,924; binomial 0.05, 11.9% of 24,530 to 14.3%
  of 19,726.
- The three settings' defaults. `dispersion_confidence = 0.95`: supported by the Gamma rows
  above. `max_se = 1`: a round number, at which the doc's own figures are a mean over-read of
  1.65 and a root mean square relative error of 2.26; where the estimate is unbiased and the
  read is honest that is what it buys, and [GLF-03](REVIEW-2026-12-11-UPDATE-2.md#glf-03) and [GLF-04](REVIEW-2026-12-11-UPDATE-2.md#glf-04) are the two places it is not
  honest. `emit_se_eta` off by default: no evidence against.
- "The gate under decay costs up to 13% of a row": could not be resolved here. Two alternating
  rounds a build (`n5_cost.py`, 10 features, nanoseconds a row, `2e11f39` then `2e0494b`): Gamma
  at half-life 200, 2587 and 2419 against 2634 and 2747 (+7% on the means); Tweedie, 2590 and
  2568 against 2820 and 2858 (+10%); Poisson, 2607 and 3252 against 2259 and 2404, which shows
  the noise (25% between two rounds of one build). Nothing read contradicts the claim.
- "`sgd` tracks `ewridge`'s misadjustment across half-lives 100 to 1000 and 5 to 50 features":
  holds ([GLM-03](#glm-03) above); at half-life 100 and 50 features `sgd` is at 0.2119 against 0.1849, and
  the entry's formula describes `sgd` better than it describes `ewridge` at short half-lives.
- "Every single-row step is bounded by `alpha`": holds by derivation from the identity the entry
  states, and no step above it was seen in the emulation. It is also the cause of [GLF-01](REVIEW-2026-12-11-UPDATE-2.md#glf-01).
- "Eliminates rare-event logistic intercept shrinkage": holds for the shrinkage toward 0.5; a
  shrinkage toward 0 replaces it at short half-lives ([GLF-01](REVIEW-2026-12-11-UPDATE-2.md#glf-01)).

### GLF: checked and found sound

- The gate keeps the hard rules after the change: `g08_chunks.py` under `2e0494b` gives identical
  columns for every chunking and rows up to 520 do not move when later rows change.
- Default `ftrl` keeps them (`n3_ftrl.py` part d, both builds): rows of weight 0 with wild
  features kept or dropped leave the served rows identical to the bit; rows 0 to 1500 are
  unchanged when later targets and features change; chunks equal one frame to the bit.
- `sgd`'s default gain `1/(1+λW)` equals the decay's own gain at unit weights and is free of the
  weights' scale from 0.05 to 100; no divergence wherever a row is served, including where the
  stability number is near 1.
- The Gamma is unit-free at the cold start (identical rows at means 1 to 1e6) and its gate is
  calibrated or conservative.
- A flat feature's first move is withheld in every coding; rows with a null target raise the read
  error under decay and rows of weight 0 do not.
- The feature-level sensitivity of `ftrl`'s default is gone (0.00701 at levels 0, 100, 1e4). The
  scaler's own wander costs 0.7 noise variances at half-life 50 in that case, against `ewridge`'s
  0.00013; the cost is documented.

### GLF: leads not confirmed

- Whether the warning text names the cold-start tail rows of [GATE-01](#gate-01): the earlier script for it
  has no input left under the new build and was not rewritten.
- The Tweedie's "same rows from the refit on" under a change of units: the count of withheld rows
  over all rows still moves (9 to 24); whether the rows after the refit are the same was not
  separated out.
- Row weights as counts in the dispersion's degrees of freedom (`ν = W/ρ`): a stream with all
  weights at 100 would claim 100 times the degrees of freedom. Read only; not run.
- The second half of [GATE-07](#gate-07) and the scripts listed as not run under Coverage.
- The saved-state exceptions the entries name (old `ftrl` and `sgd` states continuing under
  pinned defaults) were left to the reviewer of pinned states.

<a id="area-spl"></a>
## Trees: split rules and observers (SPL)

*4 entries. The area covers the classifier's split tests, the regressor's observer grid and radius. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-spl).*

<a id="tree-01"></a>
### TREE-01: fixed (in the Python-reachable classifier; stands in the two core-only classifiers)

Filed as [TREE-01](REVIEW-2026-12-11.md#tree-01): Under `merit_preprune` the tie rule still splits pure noise as soon as two features are scored

- Checked: run (`tree01_noise.py` of the verification pass, unchanged, 40 streams, both builds:
  `tree01_noise.b3.out`, `tree01_noise.b4.out`); read.
- The finding: under `merit_preprune` the tie rule `eps < tau` split pure noise as soon as two
  features were scored. The change ("... enforces the null split on every attempt ...") makes
  the null test a separate condition, `beats_null && ranks_above`
  (`hoeffding_tree_classifier/split.rs:264-278`, called at `hoeffding_tree_classifier.rs:2001`).
- Evidence, streams that split out of 40 (16,000 rows of N(0,1) noise):

  | setting | `2e11f39` | `2e0494b` |
  |---|---|---|
  | defaults, 1 feature | 0 | 0 |
  | defaults, 2 features | 40 (row 3,400) | 0 |
  | defaults, 5 features | 40 (row 3,400) | 0 |
  | 2 features, label 30/70 | 40 | 0 |
  | 2 features, 3 classes | 40 (row 8,200) | 0 |
  | 2 features, Gini | 40 | 0 |
  | 2 features, `merit_preprune=False` | 40 | 40 (river's rule, kept on purpose) |

- What is left: (a) the two core-only classifiers the finding also cited still carry the old
  rule (`hat/classifier.rs:1355`, `arf/classifier.rs:940`: `Some(s) if !merit_preprune || s > 0.0
  => (best_m - s) > eps || eps < tau`); read only. (b) Normal noise is the only law on which
  the level now holds: see [SPL-01](REVIEW-2026-12-11-UPDATE-2.md#spl-01) (heavy tails, one bad value) and [SPL-04](REVIEW-2026-12-11-UPDATE-2.md#spl-04) (a rare class).

<a id="tree-03"></a>
### TREE-03: fixed for the features' unit; the fix brings SPL-02

Filed as [TREE-03](REVIEW-2026-12-11.md#tree-03): The regression tree's observer radius `0.25` is an absolute feature unit; the builder's own text reports a sixfold error from it

- Checked: run (`tree03_radius.py` of the verification pass, unchanged: `tree03_radius.b3.out`,
  `tree03_radius.b4.out`; `reg_scale.py`, `reg_start.py`, `reg_robust.py`).
- The finding: the observer radius `0.25` was an absolute feature unit, so a feature of small
  spread gave a stump. The change resolves `radius=None` to about `(8 / max_slots) * sd_f` per
  feature, frozen at a leaf's first split attempt (`qo.rs:872-944`), inherited by children from
  the parent's buckets (`qo.rs:949-972`, `hoeffding_tree_regressor.rs:1186-1200`).
- Evidence, tail RMSE (leaves), noise sd 0.1, same target at every unit:

  | feature unit | `2e11f39` default | `2e0494b` default | either build, `radius=0.25*unit` |
  |---|---|---|---|
  | 1e-4 | 0.643 (3) | 0.133 (76) | 0.125 (41) |
  | 1e-2 | 0.643 (3) | 0.130 (83) | 0.125 (41) |
  | 1e-1 | 0.498 (13) | 0.128 (76) | 0.125 (41) |
  | 1 | 0.125 (41) | 0.117 (74) | 0.125 (41) |
  | 1e2 | 0.117 (80) | 0.123 (80) | 0.125 (41) |
  | 1e4 | 0.116 (77) | 0.130 (76) | 0.125 (41) |

  `reg_scale.py` adds units that are not powers of ten and shifts of the origin: under
  `2e0494b` the tail RMSE stays between 0.116 and 0.144 over units 6e-5 to 1e4 and origins 0 to
  1e9 (under `2e11f39`: 0.116 to 0.643). The spread that remains (0.117 at unit 1, 0.144 at
  units 0.7 and 1.4, 0.139 at origin 0.1) is an artefact of this target, whose two kinks (at 0
  and at 0.5) sit exactly on bucket edges `floor(x / 2^k)` at some units and not at others; it
  is not a defect.
- What is left: the scale is now the feature's sample standard deviation over the leaf's first
  grace period, which one bad value sets: [SPL-02](REVIEW-2026-12-11-UPDATE-2.md#spl-02) (a stump again, RMSE 0.68, from one row).

<a id="tree-04"></a>
### TREE-04: fixed in part

Filed as [TREE-04](REVIEW-2026-12-11.md#tree-04): The split-versus-null test uses the Hoeffding radius `1/sqrt(n)` where the null merit is `O(1/n)`; and Gini's range is taken as 1

- Checked: run (`clf_power.py`, `clf_null.py`, `clf_t3.py`, `clf_outlier_noise.py`, both
  builds); reproduced (`anova_level.py`); read.
- The finding had two points: against the null the Hoeffding radius `1/sqrt(n)` is used where
  the null merit is `O(1/n)` and the bound is not valid for a merit; and Gini's range was 1.
  The owner chose a different remedy from the one proposed (a G-test on the gain): a one-way
  ANOVA of the best feature's class means at `delta / n_features`, with `best > eps` kept as a
  second way to pass (`split.rs:138-230`, `:276`), and Gini's range `1 - 1/C` (`split.rs:245`).
- Evidence, rows to the first split on `N(0,1)` against `N(0.53,1)`, `grace_period=100`,
  median of the seeds (5 under `2e11f39`, 9 under `2e0494b`):

  | features | `2e11f39` | `2e0494b` | `2e0494b`, `split_test="hoeffding"` |
  |---|---|---|---|
  | 1 | 8,500 | 500 | 8,200 |
  | 2 (one is noise) | 3,300 (the tie rule) | 3,300 | 8,200 |
  | 5 (four are noise) | 3,300 | 3,300 | not run |
  | 2, Gini | 3,300 | 900 | not run |

  The one-feature figure reproduces the entry's "median of 500 rows (vs 8,600 before)". Gini's
  range is right: 900 is the first attempt after `eps < tau` at `0.5² ln(1e7) / (2·0.05²)` = 806
  rows.
- What is left: (a) with two or more scored features the gain does not arrive: [SPL-03](REVIEW-2026-12-11-UPDATE-2.md#spl-03). (b) The
  second way to pass, `best > eps`, is the part of the finding that said the bound is not valid
  for the statistic; it is now the main source of false splits: [SPL-01](REVIEW-2026-12-11-UPDATE-2.md#spl-01). (c) The ANOVA's level is
  not `delta` when a class is rare: [SPL-04](REVIEW-2026-12-11-UPDATE-2.md#spl-04). (d) `tau` is still in merit units while `eps` scales
  with the range, so the tie horizon is 806 rows for binary Gini, 3,224 for binary information
  gain and 8,098 for three classes (computed from the formula above; the first two seen in the
  runs).

<a id="tree-05"></a>
### TREE-05: fixed in part; the remedy opens SPL-01

Filed as [TREE-05](REVIEW-2026-12-11.md#tree-05): Candidate thresholds are equally spaced between a feature's observed minimum and maximum

- Checked: reproduced (`grid_clip.py`: the finding's own table from
  `ht_threshold_grid.py`, extended with the new grid; no build); run (`clf_acc.py`,
  `clf_outlier_noise.py`, both builds).
- The finding: the 10 cuts were equally spaced between the observed minimum and maximum. The
  change spaces them over the pooled `mean ± 3 sd` clipped to `[min, max]`
  (`split.rs:16`, `:84-120`, `hoeffding_tree_classifier.rs:1772`), the cheaper of the two
  remedies the finding named.
- Evidence (`grid_clip.out`; 3,400 rows, 300 runs; cuts passing `min_branch_fraction` / cuts
  between the 10% and 90% quantiles, medians of 10):

  | feature law | min/max (before) | mean ± 3 sd (after) | i/11 quantiles |
  |---|---|---|---|
  | normal | 7 / 4 | 8 / 4 | 10 / 8 |
  | Student t(3) | 3 / 1 | 10 / 4 | 10 / 8 |
  | Student t(2) | 1 / 0 | 9 / 2 | 10 / 8 |
  | lognormal(0,1.5) | 1 / 0 | 10 / 2 | 10 / 8 |
  | normal + one 50 sd value | 1 / 0 | 7 / 4 | 10 / 8 |
  | normal + one 1000 sd value | 0 / 0 | 1 / 0 | 10 / 8 |
  | normal + ten 1000 sd values | 0 / 0 (no usable cut in every run) | 0 / 0 (the same) | 10 / 8 |

  On the library, out-of-sample accuracy over 20,000 rows (`clf_acc.py`, mean of 5 seeds,
  label a step on one of three features, flipped 10%): lognormal(0,1.5) feature, step at the
  median, 0.813 before and 0.868 after; step at the 20% quantile, 0.802 and 0.857; t(2)
  feature, 0.852 and 0.864; normal feature, 0.886 and 0.887.
- What is left: the standard deviation is itself not robust, so the grid step is about
  `6 M / (11 sqrt(n))` for one value of size `M` sd in `n` rows (9.4 sd at `M = 1000`,
  `n = 3,400`): the entry's "a single outlier no longer empties the bulk of the cut grid" holds
  at 50 sd, not at 1,000. The lead that the 3 sd clip would hide a class that separates in a
  tail was not confirmed (see "Leads not confirmed"). And where the old grid made a feature with
  a bad value unusable, the new grid makes it split on that value alone: [SPL-01](REVIEW-2026-12-11-UPDATE-2.md#spl-01).

### TREE-11, TREE-12, TREE-13 (see also)

- Not rerun. `sgt.rs` changed only in its observers' radius (the same adaptive rule); nothing
  in its split test's level was seen to move (read of the diff's lines that mention `delta` or
  a sided test: none). The boosting and bagging files are another reviewer's.
- Their own entries are [TREE-11](#tree-11), [TREE-12](#tree-12) and [TREE-13](#tree-13).

### SPL: what was read and run

- Changelog entries read in full: "`hoeffding_tree_regressor` (and core `AmRules`, `ArfRegressor`,
  `HatRegressor`, and `SgtRegressor` / `SgtClassifier` root observers) adapt their quantization
  observer `radius` per feature ..."; "`hoeffding_tree_classifier` enforces the null split on
  every attempt, adds the one-way ANOVA class-means null test ..."; the
  `hoeffding_tree_regressor` part of "Bit-identical hot-path and SIMD recovery ...".
- Read closely at `2e0494b`: `crates/rheon-core/src/hoeffding_tree_classifier/split.rs` (all);
  `hoeffding_tree_classifier.rs` (`best_candidate_of`, `attempt_split`, the whole diff from
  `2e11f39`); `hoeffding_tree_classifier/observer.rs` (`split_merit`);
  `hoeffding_tree_regressor/qo.rs` (the power-of-two helpers, `slots_x_sd`, the provisional
  grid, `freeze_if_provisional`, the child radii); `hoeffding_tree_regressor.rs` (`learn`,
  `attempt_split`); the two builders' text in `python/rheon/_spec_tree.py`.
- Skimmed: where `amrules.rs`, `sgt.rs`, `hat/regressor.rs` and `arf/regressor.rs` call the same
  freeze and child-radius functions (no Python builder reaches them; not run); the tie rule in
  `hat/classifier.rs` and `arf/classifier.rs`.
- Not reached: the `slot_index` fast path and the other hot-path edits line by line, the new
  Rust tests, `special/beta.rs`, `docs/records/STATE-CONTINUATION.md` (saved states of these two
  models were not loaded across builds here).
- Run: every script below under the build at `2e11f39` (outputs `*.b3.out`) and the build at
  `2e0494b` (`*.b4.out`), dev-wheel builds, 2 threads, on a machine shared with other runs (load
  average about 17 during the timing run). Two scripts are numpy or scipy re-implementations and
  use no build (`grid_clip.py`, `reg_radius_sim.py`, `anova_level.py`).

### SPL: the change's own claims, tested

- "Multiplying any feature by any power of two from `2^-14` to `2^14` keeps the grown tree and
  predictions identical to the bit": `reg_scale.py` at `2^-14` and `2^10`, largest absolute
  difference of 30,000 predictions 0 and 0, same leaves: held (at the two factors tried).
- "tail RMSE drops from `0.699` to `0.135` at `s = 1e-4` ... while staying flat across all
  eight orders of magnitude": `tree03_radius.py`, 0.643 to 0.133 at 1e-4, 0.117 to 0.133 over
  1e-4 to 1e4: held (another seed and row count than the entry's).
- "Passing an explicit positive float `radius` stays an absolute override (`radius=0.25`
  reproduces 2.1.0 to the bit)": `reg_cost.py` (10 features, 200,000 rows): predictions under
  `2e0494b` with `radius=0.25` equal those of `2e11f39` at its default to the bit, same bytes
  (258,864): held against `2e11f39`. `reg_start.py` and `reg_robust.py` agree in every case.
- "0/5 splits by 20,000 rows on 1-, 2-, and 5-feature normal and `t(3)` noise streams":
  normal: 0 of 20 (1, 2, 5 features), 0 of 60 (5 features): held. t(3): 3 of 60 (1 feature),
  8 of 60 and 2 of 20 (5 features), 0 of 20 (2 features): did not hold beyond a few seeds
  ([SPL-01](REVIEW-2026-12-11-UPDATE-2.md#spl-01)).
- "a 0.032-bit location split ... splits in a median of 500 rows (`grace_period=100`, vs 8,600
  before)": `clf_power.py`, one feature: 500 against 8,500: held; with a second feature 3,300
  against 3,300 ([SPL-03](REVIEW-2026-12-11-UPDATE-2.md#spl-03)).
- "an outlier at `x = 50` splits on 5/5 seeds by 400 rows (vs 1/5 before)": not rerun in the
  entry's set-up; on pure noise the same value splits 15 of 40 (information gain) and 36 of 40
  (Gini) streams, and a value of 300 splits 40 of 40 ([SPL-01](REVIEW-2026-12-11-UPDATE-2.md#spl-01)).
- "River mode (`merit_preprune=False`) is untouched": `tree01_noise.py`, 40 of 40 streams split
  at row 3,400 with 6 (7) leaves on both builds: held on that case.
- `hoeffding_tree_regressor` 117.64 to 79.20 ns a row (macOS arm64): could not test. On this
  shared x86-64 machine (load average about 17) two interleaved runs of `reg_cost.py` gave, at
  `radius=0.25`, 938 and 942 ns a row under `2e11f39` and 925 and 833 under `2e0494b`
  (10 features, a tree at its byte cap): no slower; the size of the gain is inside the noise.
  The adaptive default cost 898 and 827 ns a row and 260,409 bytes against 258,864 (+0.6%).
- "`SAME_BITS`" for the hot-path edits: held for the one case above (predictions only; state
  bytes equal in size, not compared byte for byte).

### SPL: checked and found sound

- `should_split` requires the null test on every attempt; river's rule is the old one, arm for
  arm (`split.rs:272-277` against the removed `match`).
- Gini's merit is the impurity reduction (`observer.rs:288-290`), so its largest value is
  `1 − 1/C` and the new range is right; the first Gini split at 900 rows matches the formula.
- The ANOVA with Kish sizes reduces to the usual F at unit weights, and its statistic is
  bounded near 1 when one value grows without limit (the value enters both sums of squares), so
  one bad value does not pass the ANOVA; its level fault is the one in [SPL-04](REVIEW-2026-12-11-UPDATE-2.md#spl-04) only.
- The adaptive radius under a change of unit that is not a power of two, and under a shift of
  origin up to 1e9: no loss beyond the target's own alignment ([TREE-03](#tree-03) above).
- A start that is unrepresentative but not an outlier (quiet, loud, or constant first rows):
  the children's radii recover ([SPL-02](REVIEW-2026-12-11-UPDATE-2.md#spl-02)'s table).
- A constant feature keeps no radius and is not scored; a 0/1 feature gets two buckets
  (`reg_scale.py`, the binary `x1` is split in every run).
- [TREE-05](#tree-05)'s grid on skewed features: more usable cuts and better accuracy than before in every
  case run.

### SPL: leads not confirmed

- That the 3 sd clip hides a class which separates in a tail: with `min_branch_fraction` = 0.01
  a branch needs 1% of the weight, the between-class spread widens the pooled sd, and the top
  cut sits at `mean + 2.45 sd`; in the one case run (exponential feature, label above its 97%
  quantile, flipped 10%) accuracy is 0.8963 before and 0.8966 after. Worked by hand for a
  lognormal feature too (one extra level at most). Not tested for more than two classes.
- That heavy-tailed features lose under the adaptive radius without a bad value: the simulation
  shows fewer root buckets, the library shows no loss at 30,000 rows.
- Unequal class variances and the ANOVA: with equal means and unequal spreads the feature does
  carry information, so a split is not a false one; not pursued.
- The core-only users of the adaptive radius (AMRules, HAT, ARF, SGT) and the two core-only
  classifiers' tie rule: read, not run.
- Whether a saved state from `2e11f39` continues with `radius` pinned to 0.25 and `split_test`
  pinned to `hoeffding`: not run here (another area's).
- Timings: see above; not testable under the load.

<a id="area-ens"></a>
## Tree ensembles and half-space trees (ENS)

*5 entries. The area covers `half_space_trees`' learned limits, the pools' calibration. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-ens).*

<a id="tree-08"></a>
### TREE-08: fixed in part

Filed as [TREE-08](REVIEW-2026-12-11.md#tree-08): Half-space trees: the score's scale is set by `height`, the guide's formula is not the code's, and `limits` default to (0, 1) although a learning window is already withheld

- Checked: run (`tree08_hst.py`, unchanged, by its own path, under `2e11f39` and `2e0494b`: outputs `tree08_hst.b3.out`, `tree08_hst.b4.out`; `hst_learned.py` under both)
- What the finding said: the score's scale is set by `height`, the guide's formula is not the code's, and `limits` default to (0, 1) although a learning window is already withheld. What the owner changed ("`half_space_trees` learns omitted feature `limits` from the first window by default ..."): omitted limits are learned from the first window (`crates/rheon-core/src/hst.rs:339-365`, `:750-817`), explicit limits exceeded in the first window raise a notice (`:704-748`), and the builder's text and the guide now state the path sum.
- Evidence, the finding's own script (median score, ordinary row / outlier, height 8, default limits):

  | features | `2e11f39` | `2e0494b` |
  |---|---|---|
  | inside (0, 1) | 0.5456 / 0.9926, 846 distinct | 0.8565 / 0.9928, 1,377 distinct |
  | times 100 | 0.0000 / 0.0000, 1 distinct | 0.8565 / 0.9928, 1,377 distinct |
  | z-scored | 0.9506 / 0.8802 (inverted) | 0.8565 / 0.9928 |
  | centred | 0.1781 / 0.9893 | 0.8565 / 0.9928 |

  The limits part is fixed at the finding's input, and the four units now give one answer. The formula part is fixed: the library's two scores on the one-tree case, 0.3067 and 0.3600, are the path sum `1 - (250 + 2 m) / 750` at `m` = 135 and 115, which is what both documents now say (the script's own search prints "no cut reproduces" only because it looks for a cut inside (0, 1) and the box is now learned).
- What is left: (1) the scale by `height` stands, and at the defaults it is more visible than it was. Ordinary rows on uniform data read 0.626, 0.930 and 0.995 at heights 4, 8 and 12; on the clustered data 0.408, 0.857 and 0.974, with a gap to the outlier of 0.50, 0.14 and 0.026 (0.72, 0.45 and 0.21 at `2e11f39`, where the fixed box was 33 of the cluster's standard deviations wide). With a learned box the bulk fills the middle half of the workspace, so an ordinary row at the default height scores about 0.85 and everything of interest lies between 0.85 and 0.99; no height-free score was added. (2) What the learned limits themselves leave: [ENS-01](REVIEW-2026-12-11-UPDATE-2.md#ens-01), [ENS-02](REVIEW-2026-12-11-UPDATE-2.md#ens-02), [ENS-08](REVIEW-2026-12-11-UPDATE-2.md#ens-08).

<a id="run-09"></a>
### RUN-09: fixed at its input; the inversion is still reachable at the defaults by another route

Filed as [RUN-09](REVIEW-2026-12-11.md#run-09): `half_space_trees` at the default `limits` scores outliers below ordinary rows on z-scored features

- Checked: run (`tree08_hst.py` and `hst_learned.py` part A under both builds)
- What the item said: at the default limits, outliers on z-scored features score below ordinary rows with no warning. What the owner changed: as [TREE-08](#tree-08).
- Evidence: the item's own case 0.9506 / 0.8802 under `2e11f39`, 0.8565 / 0.9928 under `2e0494b`. Rank AUC over 5 streams of standard-normal features with 1% of rows at -6 sd on every feature: 0.126 -> 1.000 at two features and 0.042 -> 1.000 at four; on one feature only: 0.308 -> 0.994 and 0.365 -> 0.980; at +4 sd on one feature: 0.619 -> 0.999 and 0.703 -> 0.931 (explicit limits of (-8, 8): 1.000, 1.000, 1.000, 0.999, 0.994, 0.919). With explicit limits of (0, 1) on z-scored features the new build raises one `ReadinessWarning` that names the feature and its range.
- What is left: a feature that is constant through the first window and varies afterwards scores outliers below ordinary rows again at the defaults (AUC 0.357, [ENS-02](REVIEW-2026-12-11-UPDATE-2.md#ens-02)), silently.

<a id="tree-07"></a>
### TREE-07: stands (as at `2e11f39`: fixed in part)

Filed as [TREE-07](REVIEW-2026-12-11.md#tree-07): `grace_period` counts raw weight while the bound counts Kish rows

- Checked: run (`tree07_grace.py` of the extension's status pass, unchanged, under both builds: `tree07_grace.b3.out`, `tree07_grace.b4.out`); `sgt.rs` read
- What the finding said: `grace_period` counts raw weight while the bound counts Kish rows. What the owner changed: nothing on the schedule in this change.
- Evidence: under `merit_preprune=True` the first split comes at row 200 at weights of 1, 1e-3 and 1e3 and at row 450 under lognormal weights at any scale, on both builds (the leaves at row 20,000 differ, 6 against 2 for the classifier, from the split rule's changes, which another area covers). Under `merit_preprune=False` the schedule follows the weights' scale on both builds: no split in 20,000 rows at weights of 1e-3, the first at row 50 at 1e3 (1,638 leaves). `sgt.rs:1027` still holds `grace_period` against the raw `n`.
- What is left: the `merit_preprune=False` paths and SGT, as at the extension.

<a id="tree-09"></a>
### TREE-09: stands (as at `2e11f39`: fixed in part)

Filed as [TREE-09](REVIEW-2026-12-11.md#tree-09): Aggregated Mondrian forest: at the default cap the partition is fixed by roughly the first 90 rows

- Checked: run (`tree09_amf.py` of the extension's status pass with its row count argument set to 10,000 to keep the run short, under both builds: `tree09_amf_10000.b3.out`, `tree09_amf_10000.b4.out`, `tree09_amf_10000.diff`)
- What the finding said: at the default cap the partition is fixed by roughly the first 90 rows. What the owner changed: nothing (`amf.rs` and `amf/` have no diff).
- Evidence: the two outputs are identical apart from the timing column (the diff with times removed is empty). Default cap (64 MiB): every tree still cutting at row 10,000, tail RMSE 0.3681; `max_state_bytes=262144` written: no tree grew after row 100, tail RMSE 0.8726.
- What is left: the first-come rule under a small cap, as at the extension.

<a id="tree-06"></a>
### TREE-06: stands (as at `2e11f39`: fixed in part); one part is now a recorded decision

Filed as [TREE-06](REVIEW-2026-12-11.md#tree-06): HAT and ARF classifiers carry three rules that review 584 fixed in the plain classifier (core-only)

- Checked: read (core-only: no Python builder reaches the HAT and ARF classifiers)
- What the finding said: the HAT and ARF classifiers keep three rules the plain classifier dropped (a leaf deactivated for good past a majority share of 0.99, a Hellinger range of `log2(C)`, and a bound that counts weight, not Kish rows). What the owner changed: nothing in `hat/classifier.rs` or `arf/classifier.rs` (no diff over `2e11f39..2e0494b`); the two rules left at the extension are where they were (`hat/classifier.rs:1302`, `:1346`).
- Evidence: `git diff --stat` over the two files is empty. The third part (a resampling count carried as a frequency) is now stated as a decision in the ensemble module's text ("Resampling counts are rows of evidence": a count `k` is `k` rows, so under leveraging bagging's `lambda = 6` a split `delta` of 1e-4 "acts as about 0.2", "the method as published"). That is a recorded choice with its consequence written down; this pass does not reopen it.
- What is left: the permanent deactivation at 0.99 and the `log2(C)` range in the two adaptive classifiers.

### ENS: what was read and run

- Changelog entries read in full: "`half_space_trees` learns omitted feature `limits` from the first window by default, warns once when explicit `limits` are exceeded, and documents its path-sum formula"; "A tree ensemble leans between its members' pooled shares and pooled naive Bayes, fitted on the stream" (plan entry 608); "A tree ensemble's pooled probabilities are calibrated before they are emitted" (plan entry 608); "The tree ensembles' calibration costs 0.18 to 0.24 us a row".
- Read closely at `2e0494b`: `crates/rheon-core/src/hst.rs` (all non-test code); `crates/rheon-core/src/ensemble/pool_calibrator.rs` (all); the new parts of `crates/rheon-core/src/ensemble.rs` (`PoolLean`, `finish_pool`, `read_member`, the module text); the read and learn path of `ensemble/bagging.rs`; the diffs of `crates/rheon-polars/src/spec/anomaly.rs` and `python/rheon/_spec_anomaly.py`; `crates/rheon-polars/src/stream/hst_limits.rs`; the guide `docs/models/bandits-anomalies.md` (the half-space trees part).
- Skimmed: `ensemble/boosting.rs` (only where it uses the lean and the calibration); `sgt.rs` (only the grace-period test, for [TREE-07](#tree-07)).
- Not reached: the Rust unit tests; `python/rheon/_spec_tree.py`; the pinned limits for older saved states (`spec/pinned.rs`), which another area covers; the members' own `predict_pair_into`.
- Unchanged over `2e11f39..2e0494b` (checked by diff): `hat/classifier.rs`, `arf/classifier.rs`, `amf.rs`, `amf/`.
- Run on the built library, builds `2e11f39` and `2e0494b` (dev-wheel, 2 threads): the earlier scripts `tree08_hst.py`, `tree07_grace.py`, `tree09_amf.py` (10,000 rows), unchanged and by their own paths; this pass's `hst_learned.py`, `hst_extra.py`, `hst_wscale.py` (both builds) and `hst_qbox.py` (`2e0494b` only). Outputs are `<script>.b3.out` and `<script>.b4.out`.
- Reviewer's own implementations (numpy; not the library): `hst_rules.py` (half-space trees under other rules for the limits; output `hst_rules.out`), `pool_cal.py` (the calibration and the lean on synthetic pools; output `pool_cal.out`) and `pool_lean_alt.py` (the lean against two alternatives; output `pool_lean_alt.out`). The ensemble wrappers have no Python builder, so nothing of theirs could be run; their findings are labelled "reproduced" or "read".

### ENS: the change's own claims, tested

- "Its log loss is never more than `ln 105 + ln T` above the best of the 105 maps ... the identity among them" (calibration entry): re-implemented, calibrated pools of 50 to 20,000 rows: 1.5 to 11.1 extra nats against bounds of 8.6 to 14.6 (`pool_cal.py` part 1). Held (re-implementation, not the library).
- "`(ln 105 + ln T) / T` a row, 0.006 at 2,000 rows" (calibrator's text): `(4.654 + 7.601) / 2000 = 0.0061`. Held (arithmetic).
- The calibrated probabilities sum to one for any class count (implied by the map): derived (`sum_j A_j + G = sum pi = 1`) and measured at seven classes, largest `|sum_k q_k - 1|` 1.1e-15 over 20,000 rows (`pool_cal.py` part 4). Held.
- "108 `f64`, 864 packed bytes a wrapper whatever the class count": `8 * (15 * 7 + 3) = 864` (`pool_calibrator.rs:29`). Held (read).
- The calibration follows "a pool whose right temperature moves": a fourfold change is followed in 31 to 54 rows at stream ages 2,000 to 100,000 for 4 to 6 extra nats (`pool_cal.py` part 5). Held (re-implementation).
- The E1, Phishing and ImageSegments log losses, "confidence within 3 standard errors of accuracy", and "The tree ensembles' calibration costs 0.18 to 0.24 us a row": could not test. The wrappers are reachable only from Rust, and nothing was compiled in this pass.
- "the same `-6 sd` outlier medians rise to `0.9963 > 0.7875` for `k = 2` and `0.9958 > 0.6341` for `k = 4`" (half-space trees entry): on the reviewer's streams with such rows also in the first window, 0.9929 > 0.7661 and 0.9917 > 0.6342 (first stream), AUC 1.000 over 5 streams (`hst_learned.py` part A). Held in pattern (other seeds).
- "per-feature `1e-4..1e4` shift/scale transforms produce `0.0` score difference": 0 of 1,750 scored rows differ under three per-feature transforms and under a shift of 1e9 (`hst_learned.py` part E); also for the learned feature of a partial `limits` mapping (`hst_extra.py` part 2). Held. (A negative scale changes the scores, by up to 0.15: the entry claims positive scales only.)
- "Passing explicit `limits` preserves ..." the earlier numbers: the score column's hash under `limits=(-8, 8)` is the same under `2e11f39` and `2e0494b` (`hst_extra.py` part 1). Held against the earlier build; river itself was not run.
- "emits a one-time `ReadinessWarning` if any explicit feature's first-window values fall outside its configured bounds": one warning, naming the feature, the range seen and the limits (`hst_extra.py` part 1). Held. Values that leave the limits after the first window raise nothing ([ENS-02](REVIEW-2026-12-11-UPDATE-2.md#ens-02)).
- "zero-weight rows leave learned bounds unchanged": a zero-weight row of (1e6, -1e6) inside the first window leaves every other row's score the same, and is itself withheld (`hst_learned.py` part F). Held.
- "scores begin from the second window onward": first scored row 250 at `window_rows=250`, on the row form and the clock form, which agree to the bit (`hst_extra.py` part 3). Held.
- One frame or many chunks (cuts at 100, at 249/1/1/249, every row, 250, 251; the clock form cut across its first period): identical scores. Held.
- "weight-scale invariant under arbitrary positive weights" (module text and guide): did not hold on either build ([ENS-04](REVIEW-2026-12-11-UPDATE-2.md#ens-04)).
- "strictly bounded within `max_state_bytes`" (the first-window buffer): held by reading (`hst.rs:168-179`); its consequence at a forest near its cap is [ENS-08](REVIEW-2026-12-11-UPDATE-2.md#ens-08).

### ENS: checked and found sound

- **The margin of half the span.** In the reviewer's own implementation (`hst_rules.py`, 8 streams a case) a margin of 0, 0.25, 0.5 and 1 span gives AUC 0.949, 0.991, 0.998, 1.000 on Gaussian rows with outliers at -6 sd, and 0.660, 0.956, 0.991, 0.992 on uniform rows with outliers just outside the support. No margin is clearly wrong (the edge cells of a bounded support are dense, so an outside value is not told apart); one half is on the plateau. A margin of one span also survives a 12 sd shift (1.000 against 0.56) at a small cost under a contaminated first window (0.920 against 0.939 at a 30 sd value), which is not enough to call the default wrong.
- **Out of sample.** A row's score is read before the row is learned, the first window emits no score, and the limits and the profile a second-window row is read against come from first-window rows only (`hst.rs:950-1043`).
- **A value outside the learned box is not clamped into the ordinary range.** It falls in the outermost cell on that feature, which is empty in the reference unless a whole window has moved there ([ENS-02](REVIEW-2026-12-11-UPDATE-2.md#ens-02)): a zero-weight row of (1e6, -1e6) read in a later window scores 0.991 where ordinary rows have a median of 0.85 (`hst_learned.py` part F).
- **The unit-cube build.** With learned limits every feature has the same chance of a cut whatever its units, and the cuts map linearly onto the box (`hst.rs:431-447`): this is what makes the score equivariant, and it was measured to the bit.
- **The reservoir** past the buffer's cap is the standard uniform one, keyed to the row count, so it is the same under any chunking (`hst.rs:769-788`).
- **The calibration is fitted out of sample.** The pool is read, the lean learns, then the calibration learns the tempered pools of the forecast it read, all before any member learns the row; a zero-weight, unlabelled or unread row returns before either (`ensemble/bagging.rs:692-736`, `ensemble.rs:779-806`). `min_weight` withholds the read and not the learning, as the entry says.
- **The lean excludes the row it is applied to** (`bagging.rs:608` reads with the sums as they stood; `:729` adds the row afterwards).
- **The calibration under change.** The share `eta / (1 + N)` gives a bound of `ln(105 t)` on what a change at row `t` costs; measured, a fourfold change of temperature is followed in 31 to 54 rows at ages 2,000 to 100,000.
- **The temperature family fits a vote share**, the defect the entry describes, under imbalance too: within 0.007 to 0.011 nats of the exact inverse at base rates 0.50, 0.71 and 0.87, with the class's mean forecast within 0.005 of its frequency and confidence within 0.02 of accuracy (0.14 to 0.20 below before).
- **`eta = min(1, w W1 / W2)`** is free of the weights' scale, 1 at equal weights, and never above 1, as the bound needs.
- **More than two classes.** `sum_k q_k = sum_j A_j + G = sum pi = 1` exactly; measured 1.1e-15.

### ENS: leads not confirmed

- The continuation of a state saved inside the first window was not tested here (another area carries the saved states). Look-ahead was checked once at `limits=None`: replacing every row from 1,000 on leaves the scores before row 1,000 identical (`hst_qbox.py`).
- The size of [ENS-05](REVIEW-2026-12-11-UPDATE-2.md#ens-05) and [ENS-06](REVIEW-2026-12-11-UPDATE-2.md#ens-06) on the library's own ensembles could not be measured: the wrappers are reachable only from Rust and nothing was compiled. Both rest on synthetic pools.
- A calibration fed weights below about 1e-162 never learns (`w^2` underflows to 0 and the row is dropped at `pool_calibrator.rs:299-301`) while the lean does; read only, and not a realistic weight.
- Whether a first window that is unrepresentative in shape (bimodal later, unimodal first) matters beyond its range was not separated from [ENS-02](REVIEW-2026-12-11-UPDATE-2.md#ens-02).
- The timing claims for the wrappers (plan entry 608 and "The tree ensembles' calibration costs 0.18 to 0.24 us a row") were not testable.

<a id="area-bkr"></a>
## Bandit and KRLS (BKR)

*4 entries. The area covers the bandit's `sigma_hat` and `alpha`, `krls`'s scale freeze. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-bkr).*

<a id="tree-02"></a>
### TREE-02: fixed

Filed as [TREE-02](REVIEW-2026-12-11.md#tree-02): The bandit's exploration constant `alpha = 1.0` is in the reward's unit, with no estimate of the reward's scale

- Checked: run (`tree02_bandit_alpha.py` and `tree02_logged.py`, unchanged, both builds; `bandit_equiv.py`)
- The finding: `alpha = 1.0` was a number of reward units, with no estimate of the reward's scale.
  The change: the width is `alpha * sigma_hat * sqrt(u' A^-1 u)` (`bandit.rs:1118-1144`), `sigma_hat`
  a pooled running mean of out-of-sample recursive residuals (`bandit.rs:1393-1414`), and `linucb`
  defaults to `alpha="auto"` (`bandit.rs:1057-1062`).
- Evidence, closed loop, 2 arms, means 0 and 0.2, 6 runs of 3,000 rounds, default `alpha`:

  | reward unit | b3: share of pulls on the worse arm, runs over 40% | b4 |
  |---|---|---|
  | 1 | 0.168, 16.7% | 0.072, 0% |
  | 0.001 | 0.496, 100% | 0.072, 0% |
  | 1000 | 0.453, 50% | 0.072, 0% |

  Logged stream (`tree02_logged.py`): right arm recommended 0.894 at unit 1e-3 on b3, 0.998 at
  every unit on b4. My closed loop with three arms and two context features (`bandit_equiv.py`,
  1,200 rounds): on b4 the arm sequence is the same on every round (0 rounds differ) when
  rewards are multiplied by 1e-6, 1e-3, 2^-20, 1e3, 1e6 or shifted by 1e3 or 1e6, for `linucb`
  (default and `alpha=2`), `lints`, `epsilon_greedy`, and `linucb` at `half_life=300`; on b3 the
  same transforms change 295 to 847 of the 1,200 rounds. A control (rewards negated) changes
  1,150 or more rounds on both, so the test can tell.
- What is left: with `fit_intercept=False` a reward shift is not equivariant (393 of 1,200 rounds
  differ on b4); the entry and the module header say "under an intercept", so this is the stated
  limit, not a defect. The scale `sigma_hat` itself has a defect at large signal: [BKR-02](REVIEW-2026-12-11-UPDATE-2.md#bkr-02).

<a id="cen-01"></a>
### CEN-01: fixed

Filed as [CEN-01](REVIEW-2026-12-11.md#cen-01): The bandit's `ridge = 1.0` is in the features' squared units and is never forgotten; on features at the scale of a return the context is ignored for the whole stream

- Checked: run (`cen01_bandit_ridge.py`, unchanged, both builds; `bandit_equiv.py`)
- The finding: `ridge = 1.0` was in the features' squared units and never forgotten. The change:
  the prior is `ridge * I` in pooled standardized coordinates, formed when the factor is read
  (`bandit.rs:407-497`), with the pooled mean and variance in `EquiState` (`bandit.rs:612-626`).
- Evidence: regret per row and fitted slope over true slope at the defaults:

  | feature unit | b3 | b4 |
  |---|---|---|
  | 1 | 0.0000, 1.0032 | 0.0000, 1.0032 |
  | 0.1 | 0.0000, 0.9368 | 0.0000, 1.0032 |
  | 0.01 | 0.2309, 0.1230 | 0.0000, 1.0032 |
  | 1e-3 | 0.9808, 0.0014 | 0.0000, 1.0032 |
  | 1e-4 | 0.9808, 0.0000 | 0.0000, 1.0032 |

  In the closed loop, rescaling one feature at a time (x0 by 1e-4, x1 by 1e5), shifting one by
  1e3, and scaling and shifting together (x1 by 1e5 plus 1e7) change 0 of 1,200 rounds on b4 for
  every policy; on b3 they change 43 to 522.
- What is left: nothing at the finding's input. With `fit_intercept=False` a feature shift moves
  the choices (513 of 1,200 rounds), again the stated limit: a model through the origin is not
  shift-equivariant in any form.

<a id="tree-10"></a>
### TREE-10: stands (kept on purpose; the recorded reason is incomplete)

Filed as [TREE-10](REVIEW-2026-12-11.md#tree-10): Discounted LinUCB's width uses `A^-1` where the cited analysis needs `A^-1 Ã A^-1`

- Checked: read and derived
- The finding: under decay the width uses `A^-1` where the weighted estimate's sampling
  covariance is `A^-1 A~ A^-1`, so the width is about `sqrt 2` too wide in steady state. The
  owner kept `A^-1` on purpose (module header `bandit.rs:51-56`; the entry: "keeps the
  discount-model covariance `sigma_hat^2 A_a^-1` rather than the sandwich so neglected arms widen
  back toward the prior").
- Evidence: the recorded reason holds only for a sandwich with no prior term in its middle. In
  the form of the paper the header cites, both matrices carry the regulariser:
  `V = lambda I + sum gamma^(t-s) z z'`, `V~ = lambda I + sum gamma^(2(t-s)) z z'`. For one
  constant context and an arm with decayed counts `n1 = g n` and `n2 = g^2 n`:
  width^2 is `1/(lambda + n1)` in the code and `(lambda + n2)/(lambda + n1)^2` in the sandwich.
  As the arm is neglected (`g -> 0`) both tend to `1/lambda`: the sandwich also returns to the
  prior. While the arm is pulled (`n2` about `n1/2`) the ratio is about 1/2. So the choice is
  between two forms that both re-explore abandoned arms; the code's is wider by `sqrt 2` on the
  arms in use.
- What is left: the `sqrt 2` stands, and it now multiplies a larger default: under a finite
  half-life `alpha="auto"` settles at `sqrt(2 ln(1 + W))` with `W` about `half_life / ln 2` rows
  (3.6 at a half-life of 500 rows), so the default width on an arm in use is about 5 sampling
  standard errors. [BKR-04](REVIEW-2026-12-11-UPDATE-2.md#bkr-04) measures it: at `half_life=500` the default has 2.1 times the regret of
  `alpha=1`.

<a id="cen-02"></a>
### CEN-02: fixed in part

Filed as [CEN-02](REVIEW-2026-12-11.md#cen-02): `krls` defaults `gamma = 1 / k`, which is a width in the features' squared units; the dictionary is 1 atom at spread 1e-3 and the cap at spread 1 and above, and the scale-free width costs one variance

- Checked: run (`cen02_krls.py`, unchanged, both builds; `krls_freeze.py`, `krls_serial.py`)
- The finding: `gamma = 1/k` was a width in the features' squared units. The change: with `gamma`
  unset the kernel is evaluated on `x_j / sd_j` (`krls/kernel.rs:100-131`), `sd_j` frozen once
  `sqrt((beta*_j - 1)/n_kish) <= 0.25` for every feature (`krls/scale.rs:192-226`).
- Evidence: atoms at the end and tail RMSE at the default (target sd 1.235, noise 0.1):

  | feature spread | b3 | b4 |
  |---|---|---|
  | 1e-3 | 1 atom, 1.304 | 100, 0.557 |
  | 1e-2 | 3, 1.304 | 100, 0.557 |
  | 0.1 | 15, 1.208 | 100, 0.557 |
  | 1 | 100, 0.541 | 100, 0.557 |
  | 10 | 100, 1.301 | 100, 0.557 |
  | 1000 | 100, 1.304 | 100, 0.557 |

  The scale failure is gone for independent, stationary features, at a cost of 3% at unit scale
  (0.557 against 0.541, the scale read from about 32 rows instead of being exact). Predictions
  are the same to the bit in one frame and in chunks of 7 rows (`krls_freeze.py` (c)).
- What is left: the scale is frozen for good on the first 25 to 52 rows by a test that assumes
  independent rows. On serially correlated features, or when the first rows are not
  representative, the frozen scale is wrong and the model is back at the finding's failure (tail
  RMSE 0.83 to 1.28 against 0.16 to 0.41): [BKR-01](REVIEW-2026-12-11-UPDATE-2.md#bkr-01). One early outlier or one rare-event feature
  withholds every prediction for thousands of rows: [BKR-03](REVIEW-2026-12-11-UPDATE-2.md#bkr-03).

### BKR: what was read and run

Read closely: `crates/rheon-core/src/bandit.rs` (all of it: the scale-free prior, the pooled
moments, `sigma_hat`, `alpha="auto"`, the unidentified path, the legacy path),
`crates/rheon-core/src/krls/scale.rs` (all), `breaks/pit.rs:285-313` (`shrunk_excess`, which the
freeze test calls), `krls/kernel.rs:98-131` (the scaled kernels), the two changelog entries
(**Contextual bandits (`bandit`) are equivariant to reward scale, reward level, and per-feature
scaling or shifting...** and **`krls` with unset `gamma` uses per-feature standardized
coordinates frozen by a fourth-moment precision test (`scale_precision=0.25`)**), and the
builders' docstrings in `python/rheon/_spec_bandit.py` and `_spec_krls.py`.

Skimmed: `crates/rheon-polars/src/spec/bandit.rs:140-245` (how `alpha` and `scale_free` resolve),
`krls.rs` around `:840-880` and `:960-1075` (the warm-up branch).

Not reached: `krls/ald.rs`, `krls/window.rs`, `krls/digits.rs`, the Rust unit tests, the pinned
defaults for older saved states (`spec/pinned.rs`: another area's), `tests/test_bandit_equivariance.py`,
the `mabwiser` oracle claim, the allocation claim, a saved state written mid warm-up.

Ran, under the `2e11f39` build (b3) and the `2e0494b` build (b4), 2 threads, dev-wheel builds on a
machine shared with other work: the four earlier scripts unchanged (`run_old.sh`), and
my own `bandit_equiv.py`, `bandit_sigma.py`, `bandit_snr.py`, `bandit_regret.py`, `krls_freeze.py`,
`krls_serial.py` (the closed loop is `loop.py`). Outputs are `<script>.b3.out` and `<script>.b4.out`.
No result below rests on a timing.

### BKR: the change's own claims, tested

- "identical worse-arm rate across reward scales `1e-3`, `1`, `1e3` and `+100 sd` shift" (bandit
  entry): `tree02_bandit_alpha.py` at units 0.001, 1, 1000 gives 0.072 three times on b4;
  `bandit_equiv.py` gives 0 differing rounds under scale and shift: held (my inputs, not the
  entry's 20-seed test).
- "identical contextual rate at feature scale `1` and `1e-4`": `bandit_equiv.py`, one feature at
  a time, 0 differing rounds; `cen01_bandit_ridge.py` identical at five units: held.
- "0/20 lock-in": 0 of 6 runs over 40% on the worse arm in `tree02_bandit_alpha.py` on b4 (b3:
  1, 6 and 3 of 6): held at this size.
- "Before `sigma_hat` is identified, exploratory policies pull arms in turn": read
  (`bandit.rs:1159-1162`); the first pulls of `bandit_equiv.py` are consistent with it: held by
  reading.
- "Gaussian features freeze around `n_kish ~ 32`": first prediction at rows 32, 52, 32, 40, 32
  (three Gaussian features, all must pass): held. "`scale_precision=0.125` waits ~4x longer":
  128, 154, 128, 136, 129: held. "`~128` at kurtosis 9": Student t with 3 degrees of freedom
  froze at 32 to 102, lognormal at 32 to 810: the row depends on the sample's largest value, not
  on a population kurtosis ([BKR-03](REVIEW-2026-12-11-UPDATE-2.md#bkr-03)).
- "After the freeze, atom counts and tail RMSE match across `1e-3`, `1.0`, `1e3`":
  `cen02_krls.py`, six spreads, 100 atoms and 0.557 at each: held.
- "Explicit `gamma` stays absolute and bit-identical": the explicit-`gamma` column of
  `cen02_krls.py` prints the same six values on b3 and b4 to the digits shown: held to 3 digits
  (bits not compared).
- The `mabwiser` and `Ridge` oracles, the allocation count, and "every saved state loads and
  continues to the bit": could not test in the time (the last belongs to another area).

### BKR: checked and found sound

- Exact equivariance of the arm sequence with an intercept: 0 of 1,200 rounds differ under twelve
  transforms for four policies and under decay, including scale factors that are not powers of
  two and shifts of 1e6 (the centred per-arm moments and the compensated means do what the
  header says).
- `sigma_hat` is out of sample: the residual is taken from the scores computed before the row is
  learned (`bandit.rs:1302-1322`); the first row under an intercept is skipped, having no centre.
- Zero-variance rewards: `sigma_var = 0` leaves the model unidentified and the width policies
  pull the least-weighted arm (`bandit.rs:680-690`, `:1159-1162`), which is the right action when
  nothing separates the arms.
- An arm never logged: its mean is the pooled reward mean and its width the prior's
  (`bandit.rs:430-439`), so an upper-bound policy recommends it; that is optimism working, and the
  same in kind as before.
- The reward centre under selection: the pooled mean of pulled arms drifts to the best arm's
  mean in a closed loop, so the prior of a little-pulled arm is optimistic by
  `(m_r - mu_a) ridge / (ridge + W_a)`, which vanishes after a few pulls and errs toward
  exploring. No lock-in seen.
- `scale_precision = 0.25` on independent features: tail RMSE, mean of 8 seeds, 12,000 rows:
  0.221 at 0.25, 0.216 at 0.125, 0.215 at 0.05, 0.208 with the exact width (`krls_serial.py`,
  second table). The differences are inside the seed-to-seed spread (0.17 to 0.28): for
  independent rows the default precision costs little, and tightening it buys nothing measurable.
- The default width in standardized coordinates, `gamma = 1/k`: the expected squared distance of
  two rows is `2k`, so a typical kernel value is `exp(-2)`; the median heuristic
  (`gamma = 1/(2 median d^2)`) gives about `1/(4k)`. Both are conventions of the right order;
  the run gives no reason to prefer one.
- Chunk invariance of `krls` with `gamma` unset across the freeze: the same bits in one frame and
  in chunks of 7 rows.

### BKR: leads not confirmed

- `sigma_hat` is called identified after one residual (one degree of freedom): with
  probability about 8% it is under a tenth of the noise sd at that point. It recovers within a
  few rows in my runs; a Student quantile in place of the Gaussian width, or a minimum Kish count
  on the residuals, would be the principled guard. Not measured.
- `bandit_snr.py` for `lints` at `S` = 10 and 100, `bandit_regret.py` for `lints` and
  `epsilon_greedy` on b4: cut off after two minutes a run. [BKR-02](REVIEW-2026-12-11-UPDATE-2.md#bkr-02)'s closed-loop numbers and
  [BKR-04](REVIEW-2026-12-11-UPDATE-2.md#bkr-04)'s are for `linucb` only. Under a half-life of 2,000 rows [BKR-02](REVIEW-2026-12-11-UPDATE-2.md#bkr-02)'s excess is forgotten
  with the data (`bandit_sigma.b4.out`: ratio 1.51 at 10,000 rows and 1.006 at 30,000, `S = 100`).
- With `fit_intercept=False` the first learned row's residual is taken with leverage 0 against a
  prediction of 0 (`bandit.rs:1209-1211`, `:1314-1318`), so `sigma_hat^2` starts at the first
  reward squared. Read only; it is one term of [BKR-02](REVIEW-2026-12-11-UPDATE-2.md#bkr-02)'s sum.
- `alpha="auto"` reads the weight sum, not a Kish count, so it is not invariant to a common
  factor on the row weights. Read only.
- A `krls` state saved while the scales are still warming, and the pinned `gamma` of older
  states: not run.

<a id="area-shr"></a>
## Covariance, shrinkage and dependence (SHR)

*5 entries. The area covers shrinkage targets and intensity, `mi_mm`. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-shr).*

<a id="cov-01"></a>
### COV-01: fixed (at its own input and beside it); the Ledoit-Wolf form of the fix over-shrinks, see SHR-01

Filed as [COV-01](REVIEW-2026-12-11.md#cov-01): `ew_cov` and `ew_class` shrinkage pulls toward `mu * I`, so one feature in other units wrecks `std`, `corr`, `partial_corr`, `mahal` and the components

- Checked: run (`cov01_shrink_units.py` under both builds; `shr_ref.py`, `shr_zero_w.py`,
  `shr_risk.py` under the after build)
- The finding: shrinkage toward `mu * I` let one feature in larger units wreck `std`, `corr` and
  everything read from the shrunk matrix. The owner added `shrinkage_target="diagonal"` and made it
  the default (`crates/rheon-core/src/shrink.rs:10-21`, `:87-96`, `:306-317`, `:1742-1763`): the
  intensity is computed on the correlation matrix and the result is `(1 - s) S + s diag(S)`; entry
  "`ew_cov` and `ew_class` shrink toward the feature-variance diagonal `diag(S)` by default".
- Evidence, the finding's own script (true correlation 0.9, column `b` multiplied by `unit`):

  ```text
                       before (2e11f39)                 after (2e0494b)
     n   unit   OAS s   OAS corr  std_a ratio  LW corr | OAS s   OAS corr  std_a ratio  LW corr
   250      1  0.0094   0.9162      1.00       0.9102  | 0.0094   0.9162      1.00       0.9102
   250     10  0.0080   0.7738      1.19       0.7032  | 0.0094   0.9162      1.00       0.9102
   250    100  0.0080   0.1414      6.50       0.1088  | 0.0094   0.9162      1.00       0.9102
   250   1000  0.0080   0.0143     64.27       0.0110  | 0.0094   0.9162      1.00       0.9102
  2000    100  0.0010   0.3646      2.45       0.2631  | 0.0013   0.8923      1.00       0.8912
  2000   1000  0.0010   0.0399     22.37       0.0275  | 0.0013   0.8923      1.00       0.8912
  half-life 100, unit 100: corr 0.1488 (oas) 0.1066 (lw) 0.1242 (0.01), std_a 6.0 / 8.4 / 7.2
                    after: corr 0.8869        0.8798       0.8857,       std_a 1.010 in all three
  ```

  The answer no longer depends on the unit, to every printed digit.
- Against an independent numpy reference (`shr_ref.py`: exponential weights, user weights, a
  column in units of 1e-4 or 1e6, 2 to 20 features): the library's intensity equals OAS Eq. 23 on
  `R` and Ledoit-Wolf on `R` with the weighted standardized fourth moment `E_w ||D^-1 (x - m)||^4`
  and Kish's size `W^2/Q`, to 1e-15 in every case; the emitted correlations equal `(1 - s) R` and
  the variances are the unshrunk ones to 2e-15. So the code does what the entry says, with the
  weights and the Kish size in the right places.
- Zero-weight rows (`shr_zero_w.py`): half the rows at weight 0 and a run of 39 at the end; the
  intensity equals the reference with those rows dropped (0.055799960392468 for OAS, both), and
  the outputs over the 39 trailing zero-weight rows are one bit pattern. Rule 9 holds.
- Risk against the truth (`shr_risk.py`, numpy, 400 draws a case; 5 features, equicorrelation 0.5,
  60 rows, three features in units 100 times larger): the off-diagonal squared error of the
  correlation matrix is 3.29 (OAS) and 3.30 (Ledoit-Wolf) under the old target and 0.245 and 0.255
  under the new one (0.197 unshrunk); the median Stein loss 11.2 and 11.3 against 0.218 and 0.214
  (0.288 unshrunk). In one unit the two targets are within 7% of each other on both losses.
- What is left: nothing of COV-01 itself. The diagonal Ledoit-Wolf intensity has its own defect
  ([SHR-01](REVIEW-2026-12-11-UPDATE-2.md#shr-01)), and a state saved before schema 74 keeps the identity target by design (pinned).
- `ew_class` (not run at the first review): `cls_few.py`, two classes, one with 6% of 400 rows,
  5 features, full covariance, 20 streams, out-of-sample log loss of the posterior over rows 150
  on. Before: 0.321 unshrunk, 0.190 (OAS) and 0.197 (Ledoit-Wolf) in one unit, and 0.389 and 0.378
  with two features in units 100 times larger, worse than no shrinkage. After: 0.209 and 0.210 in
  both unit settings, the same to four digits. In one unit the new target is a little weaker for
  the small class than the old one (0.209 against 0.190: it leaves the variances alone) and still
  far better than none. `covariance_type="tied"` moves in the third digit only, both builds.

<a id="cov-02"></a>
### COV-02: fixed

Filed as [COV-02](REVIEW-2026-12-11.md#cov-02): the default `dependence` reading is plug-in MI, whose upward bias the default bin rule pins at 0.04 to 0.09 nats for independent columns

- Checked: run (`cov02_mi_bias.py`, `cov02_probe.py` under both builds; `mi_mm.py` under the after build)
- The finding: the default `dependence` reading was plug-in MI, biased up by 0.04 to 0.09 nats for
  independent columns. The owner made `measures=["mi_mm"]` the default
  (`crates/rheon-core/src/dependence.rs`, the default measure list; `python/rheon/_spec_dependence.py:124-137`)
  and left negative readings unclamped; same entry as [COV-01](#cov-01).
- Evidence: `cov02_probe.py`, the pure-default spec: before, the one column is `mi_x_y` = 0.0663
  (half-life 200) and 0.0472 (window of 300 rows); after, the one column is `mi_mm_x_y` = -0.0039
  and -0.0128 on the same data. `cov02_mi_bias.py` stops under the after build with
  `ColumnNotFoundError: "mi_x_y" not found` on the default spec: the default output column was
  renamed with the default measure, which is the fix and also breaks any reader of the default
  column by name. `mi_mm.py` is that script adapted (it reads `mi_mm_x_y` from the default spec):

  ```text
  independent columns   before: default = mi     after: default = mi_mm, mean (sd) [se]   share < 0   min
  window_rows=100            0.0481               +0.0034 (0.0224) [0.0013]                0.50     -0.040
  window_rows=300            0.0605               +0.0009 (0.0156) [0.0009]                0.51     -0.036
  window_rows=1000           0.0887               +0.0051 (0.0102) [0.0006]                0.32     -0.025
  half_life=50               0.0577               +0.0022 (0.0198) [0.0011]                0.49     -0.039
  half_life=200              0.0721               +0.0019 (0.0103) [0.0006]                0.45     -0.024
  half_life=1000             0.0390               +0.0000 (0.0036) [0.0002]                0.50     -0.010
  ```

  Gaussian pair at half-life 200: `mi_mm` reads 0.0200, 0.1288, 0.7017 at rho 0.2, 0.5, 0.9, where
  the continuous value is 0.0204, 0.1438, 0.8304 (the shortfall at high rho is the binning's, not
  the correction's: the plug-in reads 0.7627 at rho 0.9).
- Negative readings are emitted as they are (minimum -0.040 above), which keeps the mean at 0 and
  is documented in the builder. The spread matches the chi-squared null value
  `sqrt(2) (B - 1) / (2 n_e)` (0.0212, 0.0141, 0.0092, 0.0196, 0.0110, 0.0037, at the bin counts the first review's table gives, not read from the library) to within 11%.
- What is left: a second-order residual of +0.005 nats at `window_rows=1000` (8 standard errors,
  about 6% of the bias removed); a small over-correction under a `weight` column ([SHR-02](REVIEW-2026-12-11-UPDATE-2.md#shr-02)); the
  null mean and standard deviation the finding offered as an output were not added.

<a id="cov-05"></a>
### COV-05: fixed

Filed as [COV-05](REVIEW-2026-12-11.md#cov-05): the module header and the design record still say Chatterjee's xi breaks ties in `x` by arrival order

- Checked: read
- The finding: the module header and the design record said xi breaks ties in `x` by arrival
  order. Both now state the expectation over random tie breaks
  (`crates/rheon-core/src/dependence.rs:52-58`, `docs/records/DEPENDENCE-DESIGN.md:54-57`), which is
  what `dependence/ranks.rs` does. Nothing left.

<a id="cov-03"></a>
### COV-03: stands

Filed as [COV-03](REVIEW-2026-12-11.md#cov-03): `rheon.corr.mp_edge` is the equal-weight edge; an exponentially weighted matrix read at Kish's `n` has a wider noise band

- Checked: read, and run (`cov03_mp_ew.py` under both builds)
- `python/rheon/corr.py` changed in this range only inside `nearest`; `mp_edge` and `mp_density`
  are as they were. The script's output is the same under both builds as far as it got: part (a)
  and the first row of (b) (0.55 noise eigenvalues above the edge at 100 features, Kish 400; exact
  weighted edge 2.358 against 2.250). The run was cut after 170 seconds under both builds on
  the shared machine, so the two larger rows were not re-timed here.

<a id="cov-04"></a>
### COV-04: stands

Filed as [COV-04](REVIEW-2026-12-11.md#cov-04): `ew_cov` refreshes its principal components on every row by default, an `O(k^3)` step beside an `O(k^2)` update

- Checked: read
- `crates/rheon-core/src/ewcov.rs:4545` still reads `by_clock = self.cfg.pca_every <= 0.0 || ...`:
  with `pca` set and no cadence the components are refreshed on every learned row. No entry in
  this change addresses it.

### SHR: what was read and run

- Changelog entries read in full: "`ew_cov` and `ew_class` shrink toward the feature-variance
  diagonal `diag(S)` by default ... and `dependence` defaults to Miller-Madow bias-corrected mutual
  information", and "Bit-identical SIMD and hot-path recovery for `ew_cov` diagonal shrinkage,
  `kalman` discount/nonlinear/smoother steps, and `huber`/`quantile` variance-relative ridge" (the
  `ew_cov` part only; the `kalman` and `huber` parts belong to other areas).
- Read closely: `crates/rheon-core/src/shrink.rs` (the target kinds, `ledoit_wolf`, `oas`,
  `shrink_into`, `corr_frobenius`, `corr_frob2_and_fourth_in` and its slow path, `DiagFourth`
  `learn_plain`, `ShrinkState`, `intensity`, `intensity_in`); the changed lines of
  `crates/rheon-core/src/ewcov.rs` (the inline diagonal readout, the intensity call, the Kish size).
- Read as diffs: `crates/rheon-core/src/ewclass.rs` (the pooled fourth cross-moments under `"tied"`),
  `crates/rheon-core/src/dependence.rs`, `dependence/mi.rs` (the correction), `python/rheon/_spec_dependence.py`,
  `docs/records/DEPENDENCE-DESIGN.md`.
- Skimmed: the SIMD lanes in `shrink.rs` and `ewcov.rs`, `ewcov/lower.rs`, `DiagFourth::learn_scaled`.
- Not reached: `crates/rheon-polars/src/spec/shrink.rs` and the pinning of `shrinkage_target` for
  older states (the pinned-states area has it), `Fourth`/`DiagFourth` at their power-of-two scales
  (inputs beyond 1e77), the rolling-window path of the diagonal target, `ew_class` under a window.
- Ran, under the build at `2e11f39` ("before") and at `2e0494b` ("after"): the earlier scripts
  `cov01_shrink_units.py`, `cov01_probe.py`, `cov02_mi_bias.py`, `cov02_probe.py`, `cov03_mp_ew.py`
  unchanged (outputs `*.b3.out`, `*.b4.out`); and the new scripts named under each entry.

### SHR: the change's own claims, tested

- "a 100x scale spread drove `corr` from 0.506 to 0.033 at `n = 200`" under the identity target
  (diagonal-target entry): not rerun at that exact input; the same effect at my input is 0.916 to
  0.141 at 100x before, 0.916 at every scale after (`cov01_shrink_units.py`): held in kind.
- "making correlations invariant to per-feature rescaling and scaling covariances by `D Sigma D`":
  `cov01_shrink_units.py`, `shr_ref.py` (a column in units of 1e-4, 1e6, 1000): intensity and
  correlations the same to 1e-15, variances unshrunk: held.
- "removing the `(occupied - 1) / (2 n_e)` positive plug-in bias on independent streams; negative
  `mi_mm` readings are left unclamped": `mi_mm.py`: means within 0.005 nats of 0, share below 0
  from 0.32 to 0.51, minimum -0.040: held.
- Kish's size in the intensity (`shrink.rs` header): `shr_ref.py` with exponential decay and
  random weights: held to 1e-15. Zero-weight rows learn nothing: `shr_zero_w.py`: held to the bit.
- Intensity in `[0, 1]`: `pn_time.py`, 20 features at a 5-row half-life with `min_weight=2`:
  0.46 to 1.0000 (OAS), 0.38 to 1.0000 (Ledoit-Wolf): held. At the default `min_weight` (21 for 20
  features) the model withholds there and says why.
- "an inline diagonal-shrinkage readout path ... without copying `EwCov`" being bit-identical
  (recovery entry): `paths_bits.py`: `var`, `std`, `cov`, `corr`, `shrinkage` on every row with
  elementwise stats alone against the same stats beside `partial_corr` (which forces the copy),
  3, 8, 9, 12 and 20 features, OAS, Ledoit-Wolf and a fixed 0.2: 0 cells differ of up to 505,200;
  one frame against 7 chunks: 0 differ: held on x86-64 for these inputs.
- The recovery entry's timings (macOS arm64, against a commit that is not one of the four builds):
  could not test. What a run can say (`pn_time.py`, dev-wheel build, 200,000 rows through the
  Python API, best of 5, shared machine, noisy): Ledoit-Wolf at the default target, 20 features:
  7,518 ns/row before and 4,798 after; OAS: 5,914 and 3,362; no shrinkage: 3,469 and 3,073. At 5
  features: 1,263 and 1,230; 1,072 and 647; 887 and 641. So the new default is not slower than
  the old one end to end here; the single figures are not reliable to better than about 30%.
- "Every saved schema-73 and earlier state loads and continues to the bit": not tested here (the
  pinned-states area has it).

### SHR: checked and found sound

- OAS on `R` and Ledoit-Wolf on `R` are computed as documented, with the weighted standardized
  fourth moment about the current mean at the current variances and Kish's size (`shr_ref.py`).
- A constant feature: counted out of `q` (`shrink.rs:328-349`); the intensity equals numpy OAS on
  the remaining three features to the six digits printed (0.022664), its variance stays 0 and its correlations are
  null (`paths_bits.py`).
- `ew_class` `"tied"` pools the classes' fourth cross-moments linearly before standardizing by
  the pooled variances, which is exact for the pooled standardized moment (`ewclass.rs`, read).
- Heavy tails without a fourth moment (multivariate t3, `shr_risk.py`): the Ledoit-Wolf intensity
  rises (0.19 at 250 rows against 0.025 for OAS) and its Stein loss is the lowest of the forms
  (0.327 against 0.432 OAS, 0.475 unshrunk); no instability seen in 400 draws at equal weights.
  Not tried under a short half-life, where one outlier carries a large share of `F_Z`.
- `shrink_into` under the diagonal target with a NaN intensity fills the matrix with NaN rather
  than passing an unshrunk one off as shrunk (`shrink.rs:306-310`).

### SHR: leads not confirmed

- Miller-Madow under decay counts a cell as occupied while its decayed weight is above 0 (first
  review's lead, now on the default reading). `mi_mm.py` part D, rho 0.95, half-life 200: the
  correction grows from 0.0386 (rows 3,000 to 13,000) to 0.0472 (rows 300,000 to 400,000), a drift
  of 0.009 nats on a reading near 1.0. Same size as before; not a finding.
- `corr_frobenius` and `corr_frob2_and_fourth_in` use `x * (1/sd)` products on the fast path and
  `x / sd` on the slow path taken when any feature has zero variance; the intensity therefore
  moves in its last bits when a feature becomes constant. Read only; no output seen to depend on it.
- The SIMD lanes sum in scalar order (read), so 2-lane and 4-lane machines should agree; only
  x86-64 could be run.
- The 100x example in the entry (0.506 to 0.033 at `n = 200`) was not reproduced at its own input.

<a id="area-rvl"></a>
## Volatility: `rcov`, `realized`, `garch`, `dcc` (RVL)

*6 entries. The area covers `rcov`'s bandwidth, `realized`'s factors, `garch`'s start, the jump test. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-rvl).*

<a id="vol-01"></a>
### VOL-01: fixed in part

Filed as [VOL-01](REVIEW-2026-12-11.md#vol-01): `rcov`'s automatic bandwidth reads a noise-contaminated integrated variance, so the realized kernel's bandwidth is too small and its rate falls from n^(3/5) to n^(1/5)

- Checked: run (`vol01_rcov.py` of the first review's verifier, unchanged, under the `2e11f39`
  and `2e0494b` builds: `vol01_rcov.b3.out`, `vol01_rcov.b4.out`; then `rvl_rcov_floor.py` under
  `2e0494b`)
- The finding: the automatic Parzen bandwidth read `xi^2 = omega^2 / IV` with a sparse realized
  variance that carries `2 n_sparse omega^2` of noise, so the bandwidth was too small and the
  kernel read high. The owner's change (entry "`rcov` de-biases its sparse integrated variance
  when sizing automatic kernel bandwidths and exposes `iv_floor`"): `bandwidth` now reads
  `max(RV_sparse - 2 n_sparse omega^2, iv_floor * RV_sparse)`, `iv_floor` default 0.05
  (`crates/rheon-core/src/rcov.rs:1314-1345`, `:281-294`, `:360-364`).
- Evidence, the finding's own script, IV = 1 (mean estimate, RMSE, mean H used; the rule's H at
  the true noise in the second column):

  | n | xi2 | rule's H | `2e11f39`: estimate (RMSE), H | `2e0494b`: estimate (RMSE), H |
  |---|---|---|---|---|
  | 4,680 | 1e-4 | 15 | 1.014 (0.073), 18.9 | 1.013 (0.074), 19.7 |
  | 4,680 | 1e-3 | 36 | 1.060 (0.108), 32.1 | 1.050 (0.107), 38.1 |
  | 4,680 | 1e-2 | 89 | 1.286 (0.305), 45.1 | 1.108 (0.180), 92.2 |
  | 23,400 | 1e-4 | 37 | 1.024 (0.058), 37.1 | 1.021 (0.059), 41.2 |
  | 23,400 | 1e-3 | 93 | 1.089 (0.111), 58.1 | 1.045 (0.087), 95.5 |
  | 23,400 | 1e-2 | 233 | 1.649 (0.655), 65.4 | 1.092 (0.142), 214.4 |

  At every cell of the finding the estimate is now within a point of the one a fixed bandwidth
  at the true noise gives (1.113 and 1.082 in the last cell of each block), and the changelog's
  numbers (45 against 89, 65 against 233) are the `2e11f39` column. `rcov_iv_sparse` and
  `rcov_omega2` are unchanged, as the entry says.
- What is left: the floor is a fraction of the *noisy* variance, so once the noise term passes
  19 times the signal (`n * xi2 > 9.5 * iv_stride`, 190 at the default stride) the floor binds on
  every block and the bandwidth is again a function of `n` alone, as before the fix but 3.3
  times larger. The finding's last cell (n = 23,400, xi2 = 1e-2, `n * xi2` = 234) is already on
  the floor (214 against 233). Three times that noise reads 1.19, ten times reads 1.65. Filed as
  [RVL-01](REVIEW-2026-12-11-UPDATE-2.md#rvl-01).

<a id="vol-03"></a>
### VOL-03: fixed

Filed as [VOL-03](REVIEW-2026-12-11.md#vol-03): `realized`'s jump statistic is biased upward by about 1.28/√W in a window, because bipower variation has W − 1 products against W returns; the weight form of n/(n − 1) is already in state

- Checked: run (`vol03_bns.py` of the verifier, unchanged, both builds: `vol03_bns.b3.out`,
  `vol03_bns.b4.out`)
- The finding: bipower variation sums one product fewer than realized variance sums returns, so
  the jump statistic's mean under no jumps was `1.28 / sqrt(W)`. The owner's change (entry
  "`realized` multiplies bipower variation by `NW / PW` in both `bv` and `bns`").
- Evidence (iid normal returns, no jumps; library `bns`):

  | W | windows | `2e11f39`: mean, P(> z.99), P(> z.95) | `2e0494b`: mean, P(> z.99), P(> z.95) |
  |---|---|---|---|
  | 20 | 150,000 | +0.2815, 0.0214, 0.0832 | -0.0008, 0.0153, 0.0591 |
  | 78 | 60,000 | +0.1460, 0.0163, 0.0671 | +0.0032, 0.0128, 0.0543 |
  | 390 | 15,000 | +0.0736, 0.0130, 0.0588 | +0.0094, 0.0109, 0.0523 |

  The new library value equals the finding's proposed form (numpy, BV times `W/(W-1)`) in mean
  and tail rate to the digits printed. Settled decay: unchanged between the builds (mean -0.0179
  at a half-life of 20, +0.0307 at 100). Early rows of an all-history stream: +0.395 / +0.281 /
  +0.198 after 10 / 20 / 40 returns before, -0.005 / -0.001 / -0.001 after.
- What is left: the tail rate above 1% that the finding already attributed to skewness (0.0153
  at W = 20). On an uneven grid, or with zero returns, the test is still
  biased ([RVL-05](REVIEW-2026-12-11-UPDATE-2.md#rvl-05)), and `tv` keeps its own shortfall ([RVL-03](REVIEW-2026-12-11-UPDATE-2.md#rvl-03)).

<a id="vol-02"></a>
### VOL-02: fixed (at a cost in power that RVL-04 measures)

Filed as [VOL-02](REVIEW-2026-12-11.md#vol-02): GARCH's start gates assume a Gaussian fourth moment under quasi-likelihood, so iid heavy-tailed returns pass the "GARCH effect" test five to nine times more often than its stated level at the defaults

- Checked: run (`vol02_garch_start.py` of the verifier, unchanged, both builds, at 300 series a
  cell: `vol02_small.sh`, `vol02_small.b3.out`, `vol02_small.b4.out`; one cell at the original
  1,000 series under `2e0494b`: `vol02_garch_start.b4.out`); read (`garch/fit.rs`)
- The finding: the start's likelihood-ratio and standard-error gates assumed a Gaussian fourth
  moment under `dist="normal"`, so independent heavy-tailed returns opened a start several
  times more often than the stated 0.001. The owner's change (entry "`garch` Gaussian QML start
  gates scale for innovation kurtosis, and `dcc` records Engle's correlation targeting"): the
  statistic is divided by `max(c_z, c_satt)`, `c_z = max(1, (kappa_z - 1) / 2)` from the
  fitted standardized residuals and `c_satt = max(1, tr(M^2) / tr(M))` from the score's outer
  product, and the gate's standard errors are multiplied by `sqrt(c_z)`
  (`crates/rheon-core/src/garch/fit.rs:223-238`, `:256-362`, `:1432-1442`, `:1488-1498`,
  `:1532-1543`, `:1617-1633`, `:944-951`).
- Evidence (series that were given a variance, of the series run; independent returns unless
  said):

  | returns, settings, rows | `2e11f39` | `2e0494b` |
  |---|---|---|
  | t(3), defaults, 4,096 | 15 of 300 | 0 of 300 |
  | t(5), defaults, 4,096 | 3 of 300 (4 of 1,000 on record) | 0 of 300, and 0 of 1,000 |
  | t(5), `warm_rows=512`, 4,100 | 12 of 300 (39 of 1,000 on record) | 0 of 300 |
  | normal, defaults, 4,096 | 0 of 200 | 0 of 200 |
  | GARCH(0.08, 0.90), normal, defaults, 4,096 | 264 of 300 | 259 of 300 |

  The reading of the derivation: under Gaussian quasi-likelihood with conditionally
  independent innovations the score's variance is `(kappa - 1) / 2` times the information, so
  the statistic's null law is that multiple of the Gaussian one and the errors are its root;
  the code's two factors are that scalar and its matrix form restricted to the tested
  parameters (the Satterthwaite scale `sum(lambda^2) / sum(lambda)` of a weighted sum of
  chi-squares is at least the mean weight, so dividing by it and comparing with the unweighted
  cut is conservative). The floor of 1 on each keeps Gaussian data from loosening the gate.
  Run times were the same between the builds within the machine's noise (80.7 s and 82.6 s,
  13.9 s and 13.9 s for the same cell, load average about 30 on 4 cores), so the extra outer
  product costs nothing visible.
- What is left: no false start remains in these runs (300 series cannot tell 0.1% from 0.3%).
  The price is on series that do have a process: with t(5) innovations the median start moves
  from row 2,048 to row 4,096, and one extreme return holds a start back by an order of
  magnitude in rows. [RVL-04](REVIEW-2026-12-11-UPDATE-2.md#rvl-04). The same gate serves `dcc`'s margins; not run.

<a id="vol-06"></a>
### VOL-06: stands; the choice is now recorded (the finding's second option)

Filed as [VOL-06](REVIEW-2026-12-11.md#vol-06): `dcc` targets Q̄ at the mean of z zᵀ, which is not the model's own long-run Q (Aielli 2013); the effect on one-step correlations is small

- Checked: read
- The finding: `dcc` targets the intercept at the mean of `z z'`, which under the recursion
  estimates the mean correlation, not the recursion's own long-run matrix (Aielli 2013). The
  owner recorded the choice instead of changing the recursion: a module note
  (`crates/rheon-core/src/dcc/rows.rs:20-27`) and a paragraph in the builder
  (`python/rheon/_spec_dcc.py:279-291`, "The long-run target is Engle's"), with the corrected
  form "planned as an opt-in later". The recursion (`advance`) is unchanged.
- Evidence: the builder's paragraph repeats the finding's simulated gaps (0.69, 0.66, 0.58
  against 0.7) and its `(1 - alpha - beta) / (1 - beta)` pass-through, and matches the code.
  One sentence is slightly too strong: the module note says the gap "shifts one-step
  correlations by less than 0.01 even at high persistence"; at the finding's
  `(0.10, 0.89)` the pass-through is `0.01 / 0.11 = 0.091` of a gap of 0.115, that is 0.0105.
- What is left: the estimator's inconsistency for the long-run matrix and for the fitted
  `(alpha, beta)`, as filed (Low), now documented.

<a id="vol-04"></a>
### VOL-04: stands

Filed as [VOL-04](REVIEW-2026-12-11.md#vol-04): The GARCH family's per-row step makes about eight heap allocations for a 3 × 3 problem

- Checked: read. `garch/linalg.rs` is unchanged between the commits and `garch/series.rs`
  changed by one `#[inline]`; `step` (`crates/rheon-core/src/garch/series.rs:579-600`) still
  unpacks into a new vector, solves with a fresh factor and collects the move and the
  proposal into new vectors on every learned row. Not timed.

<a id="vol-05"></a>
### VOL-05: stands

Filed as [VOL-05](REVIEW-2026-12-11.md#vol-05): The scaled Bessel K's continued fraction takes 90 iterations just above its switch at x = 2, where `nig` evaluates it per row

- Checked: read. `special/bessel.rs` and `dist_fit/nig.rs` are unchanged between the commits
  (series below 2 at `special/bessel.rs:66`, the continued fraction above it).

### RVL: what was read and run

- Changelog entries read in full: "`rcov` de-biases its sparse integrated variance when sizing
  automatic kernel bandwidths and exposes `iv_floor`", "`realized` multiplies bipower variation
  by `NW / PW` in both `bv` and `bns`", "`garch` Gaussian QML start gates scale for innovation
  kurtosis, and `dcc` records Engle's correlation targeting", "Documents corrected after the
  review of 2026-12-11" (the sentence on `garch` and `dcc` only; the rest belongs to other
  areas).
- Read closely (the combined change): `crates/rheon-core/src/rcov.rs` (the strided grids,
  `bandwidth`, the checks, `restore`), `realized.rs`, `realized/series.rs` (`read`),
  `realized/paper.rs`, `garch/fit.rs` (the two new factors, the likelihood evaluations that
  carry them, the standard-error gate, the four start branches), `dcc/rows.rs` (the note),
  `docs/records/REALIZED.md`, the builders' changed text in `_spec_regimes.py` (`rcov`),
  `_spec_realized.py`, `_spec_garch.py`, `_spec_dcc.py`.
- Skimmed: `dcc.rs` (a rearrangement of the null-residual path that runs the null read only
  when a margin waits at its bound; read for equivalence, not run), the header of
  `power_variation.rs`.
- Not reached: the new Rust tests (`rcov_vol01_tests.rs`, `realized/vol03_tests.rs`,
  `garch/vol02_tests.rs`), which were not run; `gjr`, `egarch`, `figarch` and the
  variance-targeted start (the same factors, read only); `dcc` end to end; the pinned-state
  paths (`iv_floor = 1.0` and `unscaled_bv` for older states), which another area carries;
  the parameter error at the moment a start opens.
- Ran: the first review's three verifier scripts unchanged under the `2e11f39` and `2e0494b`
  builds (the `garch` one at 300 series a cell instead of 1,000, see below), and seven scripts
  of this pass, all in `scratch/u5-vol/`. The machine was shared and heavily loaded (load
  average about 30 on 4 cores), so no conclusion here rests on a time except the remark that
  the `garch` cells took the same time under both builds. Three runs took more than two minutes and were stopped: the original 1,000-series `garch` batch after
  its first cell (256 s), the two n = 100,000 library cells of `rvl_rcov_floor.py noise`, and
  a first numpy run that was slow only because its linear algebra was multi-threaded.

### RVL: the change's own claims, tested

- "`H = 45` vs BNHLS `89` at `n = 4,680, xi^2 = 1e-2` and `H = 65` vs `233` at `n = 23,400`,
  biasing the realized kernel upward by `26%` to `65%`" (the `rcov` entry): `vol01_rcov.py`
  under `2e11f39` gives 45.1 and 65.4, 1.286 and 1.649. Held.
- "leaving the reported `rcov_iv_sparse` field unchanged" (the `rcov` entry): the column is
  identical between the builds in `vol01_rcov.*.out` (1.05, 1.47, 5.66, 1.23, 3.34, 24.35).
  Held.
- "passing `iv_floor=1.0` restores raw `iv_sparse`" (the `rcov` entry):
  `rvl_rcov_floor.py stride` with `iv_floor=1.0` gives the `2e11f39` bandwidths (15 at
  `iv_stride=1`, 32.2 at the default against 32.1 on other paths). Held as far as tested (not
  compared bit for bit).
- "a positive BNS null mean of `+0.29` at `window_rows=20` (`+0.15` at `78`, `+0.06` at
  `390`)" and "mean `bns` now holds within `+-0.02` of `0` at `W = 20, 78, 390`" (the
  `realized` entry): before +0.2815, +0.1460, +0.0736; after -0.0008, +0.0032, +0.0094
  (`vol03_bns.*.out`). Held (the third "before" figure is 0.07 here, 0.06 in the entry).
- "under exponential decay settled `bv` and `bns` match the unscaled form" (the `realized`
  entry): the settled-decay block of `vol03_bns.py` prints the same mean, sd and tail rate
  under both builds to the digits shown. Held at that precision.
- "false starts drop from 9.8% / 28.8% / 28.4% (`t(3)` ...) to 0.0% / 0.1% / 0.1%, from 0.4% /
  5.6% / 5.0% (`t(5)`) to 0.0%" (the `garch` entry): after the change, 0 of 300 for t(3) at
  defaults, 0 of 300 and 0 of 1,000 for t(5) at defaults, 0 of 300 for t(5) at
  `warm_rows=512`. Held for the "after" rates. The "before" rates did not reproduce at
  `2e11f39` in two cells: t(3) at defaults is 5.0% here (15 of 300; 56 of 1,000 on record)
  against the entry's 9.8%, and t(5) at `warm_rows=512` is 4.0% (12 of 300; 39 of 1,000 on
  record) against 5.6%; t(5) at defaults agrees (0.4%). The entry does not say which build or
  generator its "before" is; the direction and the fix are not in doubt.
- "normal-innovation GARCH(0.05, 0.08, 0.90) power stays 100.0% (150/150, mean start row
  unchanged at default ...)" (the `garch` entry): 120 of 120 under both builds by 8,192 rows
  with the same first rows (`rvl_garch_power.*.out`). Held. On the verifier's seeds at 4,096
  rows 264 of 300 became 259 of 300: five series start one try later, so "unchanged" is not
  exact for every series.
- "`dist="t"` and `dist="skewt"` ... are bit-identical" (the `garch` entry): not tested (read:
  the likelihood evaluation returns a factor of 1 and no outer product whenever shape
  parameters are present, and the branch that serves both is guarded by `dist`,
  `garch/fit.rs:1619-1633`; a division by exactly 1 changes no bit).
- "That holds the null start rate within three times the stated level even on heavy-tailed
  returns down to Student's t with 3 degrees of freedom" (the `garch` builder): consistent
  with 0 of 300 and 0 of 1,000 here; these counts cannot resolve 0.1% from 0.3%. Could not
  test to that precision.
- "The 2.1.0 entry that claimed Bollerslev-Wooldridge sandwich standard errors for `garch` and
  `dcc` together applied to `dcc` alone in 2.1.0 (fixed for `garch` in the [VOL-02](#vol-02) entry
  above)" (the documents entry): held, with one precision. `garch`'s gate reads the expected
  information's standard errors times `sqrt(c_z)`, which is the sandwich only when the
  innovations are conditionally independent with one kurtosis (the scalar case); the score's
  outer product is formed but used for the likelihood-ratio factor alone
  (`garch/fit.rs:944-951`, `:1432-1442`). `dcc`'s builder text on its own sandwich is
  unchanged.

### RVL: checked and found sound

- The two-scale algebra on an uneven or partly stale grid: `RV_s - 2 n_s w2` is
  `RV_s - (n_s / n_d) RV_d`, an identity in the rows fed, so rows with zero returns in one
  feature shift the noise estimate and the count together and the difference keeps its
  meaning on the row clock.
- `mean_count` averages over the offsets that have completed a step, the same set `mean_rv`
  averages over, so the two terms of the difference refer to the same grids, also after a
  break pools stretches.
- The ring's depth is unchanged and still bounds the bandwidth; a floor that binds cannot
  ask for more lags than are held.
- `iv_floor` is refused beside a fixed `bandwidth`, under the other kinds, and outside
  `(0, 1]`; a state from before the change is pinned to 1.0 in `restore` (read only).
- `NW / PW` with missing rows: with every tenth return null at random on an iid stream the
  mean statistic is +0.003 at W = 20 and +0.004 at W = 78 (`rvl_bns_gaps.b4.out`), so the
  weight form counts the products actually held; at the second return the factor is 2 on one
  product, which is unbiased.
- The jump test's power: one jump of 4 sd in a window is flagged at the 1% level in 17.3% of
  windows at W = 20 and 11.9% at W = 78, against 20.8% and 13.6% before; the difference is the
  removed upward shift, not a loss of the test.
- The Satterthwaite scale divides by at least the mean weight of the chi-square mixture, so
  the scaled statistic compared with the unweighted cut is conservative; both factors are
  floored at 1; the standardizing by the information's diagonal makes the matrix factor free
  of the returns' unit.
- `dcc.rs`'s shortcut (skip the null read when no margin waits at its bound, and start
  afresh if a series is still marked): on a usable row with no margin at its bound every
  residual is the margin's own, so the marks the older path would have set are unchanged.
  Read only.

### RVL: leads not confirmed

- The size of `c_satt` against `c_z` on real GARCH data (which of the two binds, and how
  often): not separated; the Python API does not expose either.
- The parameter error (alpha, beta) at the row a start opens, before and after: not
  measured.
- Whether the automatic bandwidth's average over features (one H for all) is the right
  pooling when the features' noise ratios differ by orders of magnitude after de-biasing: not
  examined.
- `rcov`'s pre-averaging kind does not read the de-biased variance (its window comes from
  `theta` and the block); read only, not run.
- The `gjr`, `egarch`, `figarch` and variance-targeted starts under heavy tails, and `dcc`'s
  margins: the same factors by reading; not run.

<a id="area-tkt"></a>
## Python toolkit: forecast comparison, `gram`, `corr`, `sim`, `ops.ewm_quantile`, `aicc` (TKT)

*10 entries. The area covers forecast comparison, `gram`, `corr`, `sim`, `ops.ewm_quantile`. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-tkt).*

<a id="py-07"></a>
### PY-07: fixed in part

Filed as [PY-07](REVIEW-2026-12-11.md#py-07): `gram.solve(ridge=0)` on an exactly collinear system returns finite coefficients that depend on rounding, where its comment promises NaN

- Checked: run (`py07_solve.py` unchanged, both builds; `gram_detect.py`, both builds;
  `gram_eig.py`, after build)
- The finding: `gram.solve(ridge=0)` on an exactly collinear system returned finite
  coefficients that depended on rounding. The owner's change (headline "Python toolkit
  correctness fixes for `rheon.gram.solve`, `rheon.corr.nearest`, and `rp.sim.regimes`";
  `python/rheon/gram.py:1900-1949`, `_solve_singular_zero_ridge`, called from `:1984-2019`):
  an equilibrated eigenvalue at or below `d_max * k * eps` marks the system singular; the
  identified coefficients keep their least-squares value, the others are `nan`.
- Evidence, the finding's own script (5,000 rows, `ridge=0`, intercept and three slopes):

  | case | before | after |
  |---|---|---|
  | `x2 = x0 + x1` | 0.00095, 15.89, 15.40, -14.90 | 0.00095, nan, nan, nan |
  | same, rows shuffled | 0.00095, -1.51, -2.00, 2.51 | 0.00095, nan, nan, nan |
  | `x1 = x0` | 0.00088, 0.567, 0.933, 0.00033 | 0.00088, nan, nan, 0.00033 |
  | `x2 = 100 x0 + 3` | 0.00089, 0.568, 0.00275, 0.00935 | **0.00089, 0.568, 0.00275, 0.00935 (unchanged)** |
  | same, rows shuffled | 0.157, 5.77, 0.00275, -0.0427 | nan, nan, 0.00275, nan |

  The identified coordinate (0.00275 and 0.00033) and the intercept are right where the system
  is recognised. The fourth row is not recognised: the same exactly collinear data in another
  row order is.
- What is left: the recognition is a coin toss once the Gram holds more than a few hundred
  rows, unless the dependent column is a bit-exact copy or power-of-two multiple. See [TKT-01](REVIEW-2026-12-11-UPDATE-2.md#tkt-01)
  (60 seeds a cell: `x2 = x0 + x1` is recognised on 59, 50 and 37 of 60 Grams at 300, 3,000 and
  30,000 rows; `x2 = 100 x0 + 3` on 57, 32 and 30).

<a id="py-06"></a>
### PY-06: fixed

Filed as [PY-06](REVIEW-2026-12-11.md#py-06): `corr.nearest` returns the unit-diagonal iterate, which is indefinite by about `tol`; the other iterate, rescaled, is positive semidefinite and has a unit diagonal at the same distance

- Checked: run (`py06_cen03_nearest.py` and `py06_cholZ.py` unchanged, both builds)
- The finding: `corr.nearest` returned the unit-diagonal iterate, indefinite by about `tol`.
  The change returns the rescaled cone iterate `Z = D^{-1/2} X_k D^{-1/2}` (same headline as
  [PY-07](#py-07)).
- Evidence: smallest eigenvalue of the returned matrix, before and after: `-3.8e-9` and
  `-4.7e-17` (k = 3), `-1.1e-8` and `-3.8e-16` (k = 20), `-5.6e-8` and `-2.5e-15` (k = 60) at
  `tol=1e-8`; `-3.4e-5` to `-4.4e-4` before and `-1.3e-16` to `-2.1e-15` after at `tol=1e-4`.
  Over 50 inputs at k = 20 the range moves from `-2.08e-8 .. -4.03e-9` to
  `-1.02e-15 .. -2.80e-16`; the distance to the input is the same to the six digits printed.
  The entry's bound "eigenvalues `>= -1e-14`" held on every input run here but one: the
  stressed input of `py06_cen03_nearest.py` at k = 200 reads `-1.07e-14`, a rounding-sized
  miss of a bound that has to grow with the width.
- What is left: nothing of the finding. As the first run recorded, the matrix is singular by
  construction, so a Cholesky still fails on 50 of 50 (and passes on 50 of 50 with a `1e-12`
  jitter); that is the nature of the nearest matrix, not a defect.

<a id="cen-03"></a>
### CEN-03: fixed

Filed as [CEN-03](REVIEW-2026-12-11.md#cen-03): `rheon.corr.nearest` caps a linearly convergent iteration at 100 whatever the size; past roughly 60 to 100 columns the defaults return an unconverged matrix with nothing to tell it from a converged one

- Checked: run (`cen03_nearest.py` and `py06_cen03_nearest.py` unchanged, both builds)
- The finding: a bare cap of 100 iterations stopped wide matrices unconverged with nothing
  said. The change (headline "`rheon.corr.nearest` scales its default iteration limit with the
  matrix width and warns when a run stops unconverged"): `max_iter=None` resolves to
  `max(100, 4 k)` and a run that reaches the limit without meeting `tol` warns.
- Evidence: at k = 100 the default returned after 100 iterations with a smallest eigenvalue of
  `-3.7e-6` to `-1.1e-4` before; after, it runs the 128 to 179 iterations the tolerance needs
  and returns `-3.2e-15` to `-5.8e-15`. The harder input of `py06_cen03_nearest.py` needs 184,
  292 and 546 iterations at k = 60, 100 and 200; the new limits are 240, 400 and 800, and all
  three converge (before: `-1.3e-4`, `-2.5e-3`, `-2.4e-2` at the cap). No warning is raised on
  any of these because none stops at the limit.
- What is left: see "Checked and found sound" for the warning's trigger.

<a id="run-07"></a>
### RUN-07: stands (now documented)

Filed as [RUN-07](REVIEW-2026-12-11.md#run-07): A `6h` bandwidth is withheld whenever the sample is at most `24h + 4` rows

- Checked: run (`run07_gate.py` unchanged, both builds: identical output)
- The gate `n > 4 (lags + 1)` is unchanged: at `lags=120` Diebold-Mariano is null at 250, 483
  and 484 rows and has a value at 485. The change carries the limit into the advice, which is
  what the item asked: the docstrings now give
  `min(max(2 h, ceil(1.3 sqrt(n))), n / 4 - 1)`.

<a id="win-01"></a>
### WIN-01: fixed as an option; stands at the default

Filed as [WIN-01](REVIEW-2026-12-11.md#win-01): `ewm_quantile` is accurate relative to zero, so a quantile of a level (a price, a yield, an index) is quantised in steps many times the data's spread

- Checked: run (`win01_quantile.py` and `win_lab_confirm_asleft.py` unchanged, both builds:
  identical output; `win_center.py`, after build)
- The finding: `ewm_quantile` is accurate relative to zero, so a level far from zero is
  quantised in steps many times its spread. The change (headline "`rp.ops.ewm_quantile` takes
  `center=`"): a number or `"first"` anchors the buckets; the default stays `0.0`.
- Evidence: the finding's script calls the operator without `center`, so its output is the
  same under both builds (price 100 with sd 0.05: 8.5, 10.1 and 8.4 sd at q = 0.05, 0.50,
  0.95). `win_center.py` on the after build, largest error in units of the local spread:

  | series | q | `center=0.0` | `center="first"` |
  |---|---|---|---|
  | price 100, sd 0.05 | 0.05 / 0.50 / 0.95 | 8.9 / 10.4 / 8.8 | 0.019 / 0.010 / 0.005 |
  | index 10,000, sd 5 | same | 11.8 / 10.1 / 8.4 | 0.025 / 0.012 / 0.001 |
  | price walk from 100, step 0.05 | same | 1.02 / 0.97 / 0.87 | 0.12 / 0.11 / 0.12 |
  | price 100, sd 0.05, first row 103 | same | 9.0 / 10.4 / 8.8 | 0.21 / 0.32 / 0.17 |
  | lognormal, sigma 1 | same | 0.001 / 0.008 / 0.029 | 0.001 / 0.004 / 0.031 |
  | lognormal, sigma 3 | same | 0.000 / 0.001 / 0.177 | 0.000 / 0.001 / 0.174 |

  `center=100.0` equals `100 + ewm_quantile(x - 100)` exactly (largest difference 0.0). The
  entry's "under 0.01 sd" for the median of `100 + 0.05 N(0,1)` holds (0.0098).
- What is left: the default. A caller who writes `ewm_quantile("mid", quantile=0.5, ...)` on a
  price still reads 99.4975 or 100.4975. The docstring now says so and names the remedy. The
  owner kept `0.0` on the user's word (the entry says so); see [TKT-03](REVIEW-2026-12-11-UPDATE-2.md#tkt-03) for what the run adds to that decision.

<a id="py-02"></a>
### PY-02: fixed for `diebold_mariano` and `clark_west` at `lags > 0`; stands for `giacomini_white`, for the decayed forms and at the default `lags=0`

Filed as [PY-02](REVIEW-2026-12-11.md#py-02): the HAC statistics of `diebold_mariano`, `clark_west` and `giacomini_white` are read against `N(0,1)` / `χ²(q)`; fixed-b critical values and a wider bandwidth hold the level the docstring says cannot be held

- Checked: run (`py02_dm_small.py`, both builds, five of six cells; `fixedb_mc.py`, after
  build; `dm_cw_size.py`, both builds)
- The finding: the HAC statistics were read against the normal law. The change (headline
  "Forecast comparison tests adopt Kiefer-Vogelsang fixed-b p-values and horizon-scaled
  `giacomini_white` default lags"): `reference=None` resolves to `"fixed-b"` at `lags > 0`
  (`python/rheon/polars/_eval_compare.py:796-797`, `:857-858`), read from an 18 x 21 table of
  the Bartlett limit law at `b = (lags + 1) / n` (`:61-118`, `:536-572`); the statistic is
  unchanged.
- Evidence 1, the table against my own Monte Carlo (`fixedb_mc.py`: 200,000 draws of the
  library's own statistic on 1,024 independent normal values, the Bartlett sum by FFT; Monte
  Carlo error 0.05 points at 5%). Rejection by the library's p-value at a nominal 10 / 5 / 1%
  two-sided and 5% one-sided, at fifteen ratios of which twelve are off the table's grid:
  9.97 to 10.09 / 4.97 to 5.05 / 0.97 to 1.03 / 4.96 to 5.03. The simulated 95% point of `|t|`
  is 2.236 at `b = 0.10`, 3.475 at `b = 0.5` and 4.768 at `b = 1` (the table's header quotes
  4.771), and the library's p-value at each simulated 95% point is 0.0495 to 0.0503. At 256
  values the same rates are 5.07 to 5.12%: the limit is reached early. So the table, its
  linear interpolation in `b` and in the normal score, and the one-sided reading by symmetry
  are right.
- Evidence 2, the finding's script at `lags = 2h` (percent of true nulls rejected at 5%; the
  first column is the library's default p-value, which is the normal law before and fixed-b
  after; every other column is the same on both builds):

  | n | case | default p-value, before | default p-value, after | `reference="t"` (both) |
  |---|---|---|---|---|
  | 250 | ma h=5 | 9.3 | 7.0 | 9.1 |
  | 250 | ma h=20 | 15.1 | 8.9 | 14.8 |
  | 250 | sq h=20 | 12.7 | 6.1 | 12.4 |
  | 500 | ma h=20 | 11.4 | 8.7 | 11.3 |
  | 2000 | ma h=5 | 8.2 | 8.0 | 8.2 |

  (1,500 streams a cell, 600 in the last; Monte Carlo error 0.6 and 0.9 points.) What is left
  at `2h` is the truncation bias the finding derived (a level of about 7.4% at any `n`), which
  no reference law removes.
- Evidence 3, at the bandwidth the docstring now recommends, `L* = min(max(2h, ceil(1.3
  sqrt(n))), n/4 - 1)` (`dm_cw_size.py`, 2,000 streams a cell, Monte Carlo error 0.5 points):

  | test, null | n | `lags=0` (both builds) | `L*`, before | `L*`, after |
  |---|---|---|---|---|
  | DM, AR(1) 0.5 | 60 / 120 / 250 | 26.4 / 26.9 / 26.6 | 13.8 / 11.8 / 9.2 | 6.9 / 6.5 / 6.0 |
  | DM, MA(4) | 60 / 120 / 250 | 39.5 / 40.6 / 39.2 | 15.3 / 12.6 / 10.5 | 7.3 / 7.4 / 7.0 |
  | CW one-sided, MA(4) | 60 / 120 / 250 | 18.7 / 19.7 / 19.1 | 9.7 / 8.5 / 8.3 | 5.7 / 5.3 / 6.2 |

  At the widest bandwidth the gate allows at 250 rows (`lags=61`, `b = 0.25`) the before build
  rejects 13.6 / 15.8 / 11.2% and the after build 5.9 / 6.7 / 6.2%: under fixed-b a wide
  bandwidth is safe, which is the finding's point (b). The entry's claim "near 5% to 8%" holds
  in these cells.
- What is left. (1) `giacomini_white` still reads `χ²(q)`; at its new default it rejects 7.2
  to 10.2% (see [PY-01](#py-01)). The docstring and the guide now say so. (2) The `half_life` forms emit
  a statistic with no p-value and no fixed-b reading; documented. (3) `lags` still defaults to
  0 on `diebold_mariano` and `clark_west`: a caller who never sets it rejects a true null on
  26 to 40% of streams with serially correlated differentials (the `lags=0` column above, the
  same on both builds). The finding's point (d), a default bandwidth from `n`, was not taken;
  the docstring carries the warning. (4) The n = 1,000 cells of `dm_cw_size.py` did not finish
  inside the run limit and are not claimed.

<a id="py-01"></a>
### PY-01: fixed in part

Filed as [PY-01](REVIEW-2026-12-11.md#py-01): `giacomini_white(horizon=h)` keeps `lags=0`, and at that default it rejects a true null on about half the streams at `h = 5` and five in six at `h = 20`

- Checked: run (`py01_gw.py` unchanged, both builds)
- The finding: `giacomini_white(horizon=h)` kept `lags=0`. The change: `lags=None` resolves to
  0 at `horizon=1` and `2 * horizon` above it (`python/rheon/polars/_eval_compare.py:1365-1366`),
  and an explicit `lags < horizon - 1` warns.
- Evidence (percent of true nulls rejected at 5%, default `lags`; 2,000 streams at 500 rows,
  1,000 at 2,000):

  | n | h | before | after |
  |---|---|---|---|
  | 500 | 1 | 4.5 | 4.5 |
  | 500 | 5 | 50.9 | 8.2 |
  | 500 | 20 | 85.8 | 7.3 |
  | 2000 | 5 | 49.1 | 7.2 |
  | 2000 | 20 | 84.8 | 10.2 |

  With `instrument_lags=0` at 500 rows: 38.8 and 66.5 before, 6.6 and 5.8 after. The columns at
  an explicit `lags` are identical on both builds.
- What is left: 7 to 10% where 5% is stated, and it does not shrink with `n` (the 10.2 is at
  2,000 rows). Two causes remain, both named in [PY-02](#py-02): Bartlett at `2h` leaves a sixth of the
  overlap's variance out, and the Wald statistic is read against `χ²(q)` at a bandwidth ratio
  where the variance estimate's own noise matters. `diebold_mariano` and `clark_west` were
  given the fixed-b law; this test was not, and its uncentred `Ω` needs a table of its own
  (see "Leads not confirmed").

<a id="py-08"></a>
### PY-08: fixed (by the documentation remedy)

Filed as [PY-08](REVIEW-2026-12-11.md#py-08): the Harvey-Leybourne-Newbold factor under `half_life` is taken at `W2²/W4`, its helper documents Kish's `W1²/W2`, and neither is the factor the decayed variance needs

- Checked: read
- The finding: the helper documented Kish's `W1²/W2` while the call passes `W2²/W4`. The
  docstring of `hln_ew_factor_expr` now says what the call passes
  (`python/rheon/polars/_eval_compare.py:966-975`), and `diebold_mariano`'s
  `harvey_correction` text says the same (`python/rheon/polars/eval.py:5193-5195`). The factor
  itself is unchanged, so the finding's 0.9654 against an exact 0.9711 at a half-life of 20
  stands as measured then; the finding offered either remedy.

<a id="py-10"></a>
### PY-10: fixed (the documentation); the two further suggestions not taken

Filed as [PY-10](REVIEW-2026-12-11.md#py-10): `sim.regimes`' `truth_blocks["corr"]` is documented in one place as "the block's true correlation matrix" and in another as the innovations'; with unequal `phi` the two differ by up to 43%, and the first rows are not stationary

- Checked: read (the diff of `python/rheon/polars/sim.py`)
- The output's text now reads "innovation correlation matrix ... which is the return
  correlation only where the series' `phi` are equal", and the example's comment says
  "innovation corr". The closed form for the returns' correlation (`corr_returns`) and a
  stationary first row were not added; the first is a convenience, the second would move the
  seeded output, and the record had decided the truth is the innovations'.

<a id="ts-02"></a>
### TS-02: fixed as an option

Filed as [TS-02](REVIEW-2026-12-11.md#ts-02): `ar` and `vector_ar` choose the order by the large-sample AIC at a sample size that a half-life keeps small

- Checked: run (`ts02_aic.py` unchanged, both builds; `ts02_aicc.py`, after build)
- The finding: `select="aic"` uses the large-sample penalty at a Kish size a half-life keeps
  small. The change (headline "`select="aicc"` on `ar` and `vector_ar`") adds `"aicc"`;
  `"aic"` is unchanged and `select=None` stays the default.
- Evidence: the first part of `ts02_aic.py` (the library, 200,000 rows a cell) prints the same
  five lines on both builds (`aic` 0.1759, 0.0777, 0.0830, 0.0289, 0.0072), which is the
  entry's "unchanged"; the whole output, second part included, is identical on both builds.
  `ts02_aicc.py` is that script with `"aicc"` in the list, 80,000 rows a cell and
  four cells, after build (excess one-step squared error; share of rows at an order above the
  true one):

  | half-life (Kish n) | max order | `aic` | `aicc` | `bic` | true order | above the truth: `aic` / `aicc` / `bic` |
  |---|---|---|---|---|---|---|
  | 10 (28.9) | 10 | 0.1742 | 0.1273 | 0.1351 | 0.0703 | 24% / 11% / 7% |
  | 20 (57.7) | 10 | 0.0762 | 0.0599 | 0.0480 | 0.0335 | 26% / 19% / 5% |
  | 20 (57.7) | 20 | 0.0815 | 0.0599 | 0.0480 | 0.0335 | 26% / 19% / 5% |
  | 50 (144.3) | 10 | 0.0283 | 0.0256 | 0.0146 | 0.0131 | 27% / 24% / 3% |

  The library's `aicc` lands on the first review's emulated AICc (0.1265 and 0.0591 on 40,000
  rows of the same series), and it no longer degrades when the search widens from 10 to 20.
- What is left: nothing of the finding. The `vector_ar` formula was checked on paper only:
  Bedrick and Tsai's `n (ld + k) + 2 b T`, `b = n / (n - m - k - 1)`, less the constant
  `n k + k (k + 1)` and over `n`, is `ld + 2 f / n + 2 T (m + k + 1) / (n (n - m - k - 1))`,
  which is what `crates/rheon-core/src/vector_ar/fit.rs:343` states, and at `k = 1`
  (`T = K`) it is Hurvich and Tsai's `n ln RSS + 2 K n / (n - K - 1)` up to a constant.

### TKT: what was read and run

Read closely: the changelog entries for this area (five headlines: the `corr.nearest` iteration
limit, the fixed-b p-values, the toolkit correctness fixes, `select="aicc"`, `ewm_quantile`'s
`center=`); `python/rheon/polars/_eval_compare.py` (the fixed-b table's header, the p-value
function, the option checks, the Diebold-Mariano and Clark-West p-value paths);
`python/rheon/polars/eval.py` (`_hac_test`, the docstrings of `diebold_mariano` and
`clark_west`); `python/rheon/gram.py` (the diff: `_solve_singular_zero_ridge`,
`_ridge_solves_with_intercept`); the diff of `python/rheon/polars/ops.py`.

Skimmed: `python/rheon/corr.py` (the docstring and the returned iterate), the diff of
`python/rheon/polars/sim.py`, `crates/rheon-core/src/vector_ar/fit.rs:334-390` (the `aicc`
formula), the `aicc` text of `python/rheon/_spec_ar.py`.

Not reached: `crates/rheon-polars/src/window_quantile.rs` (the anchor's state and its resets
were tested only through one run, not read), `crates/rheon-core/src/ar.rs` (the `aicc` branch
was run, not read), the lazy and chunked paths of the three tests, the `half_life` (per-row)
forms, `giacomini_white`'s body, weights in `corr.nearest`, `vector_ar` under `aicc` (formula
derived from the comment, not run).

Run, under the `2e11f39` build ("before", outputs `*.b3.out`) and the `2e0494b` build ("after",
`*.b4.out`), one thread each on a machine shared with other work: the earlier findings' own
scripts unchanged (`py07_solve.py`, `py06_cholZ.py`, `run07_gate.py`, `win01_quantile.py`,
`win_lab_confirm_asleft.py`, `cen03_nearest.py`, `py06_cen03_nearest.py`, `py01_gw.py`,
`ts02_aic.py`; drivers `rerun.sh`, `rerun2.sh`; `rerun.sh` was stopped by me part-way when
`py02_dm.py` overran, and `rerun2.sh` ran the rest), and scripts of my own named under each entry.
One earlier script was not run unchanged, for its length:
`py02_dm.py` (8,000 streams a cell) passed 170 seconds on its first argument under the before
build and was stopped after one cell; `py02_dm_small.py` is the same file with 1,500 streams a
cell (600 at 2,000 rows), and it too was cut after 150 seconds, before its last cell, on both builds. The numbers below are from the cells that finished.

### TKT: the change's own claims, tested

- "Fixed-b p-values interpolate an 18 x 21 Bartlett limit-law quantile table ... verified
  against ... Brownian-bridge Monte Carlo": `fixedb_mc.py`, 200,000 draws at fifteen ratios:
  held (4.97 to 5.05% at 5%; 95% point 4.768 at `b = 1` against the quoted 4.771).
- "leaving `lags == 0` bit-identical": `dm_cw_size.py`'s `lags=0` column is the same on both
  builds to the digit printed (rates, not bits): held as far as tested.
- "simulated 5% null rejections ... hold near 5% to 8%" under fixed-b at the rule's bandwidth:
  `dm_cw_size.py` (5.3 to 7.4%) and `py02_dm_small.py` at `2h` (6.1 to 8.9%): held, with one
  cell at 8.9.
- "`giacomini_white` now defaults `lags=None` to `0` at `horizon=1` and `2 * horizon`":
  `py01_gw.py`: held (the default column equals the explicit `2h` column up to Monte Carlo
  error; `h = 1` unchanged).
- "staying inside the `n > 4 (lags + 1)` gate" (the bandwidth rule): `edges.py`: did not hold
  where 4 divides `n` ([TKT-02](REVIEW-2026-12-11-UPDATE-2.md#tkt-02)).
- `corr.nearest`: "`max(100, 4 * k)`", "emits a `RuntimeWarning`", "non-positive integer
  raises `ValueError` ... boolean or non-integer raises `WrongTypeError` ... numpy integers are
  accepted": `edges.py`, `py06_cen03_nearest.py`: held. A run that meets `tol` on the very
  step of the limit does not warn; one step fewer does.
- "`Z = D^{-1/2} X_k D^{-1/2}` (exact unit diagonal, eigenvalues `>= -1e-14`)":
  `cen03_nearest.py`, `py06_cen03_nearest.py`: held on all but one input, which reads
  `-1.07e-14` at k = 200 (at the bound; rounding grows with the width).
- "`rheon.gram.solve` ... invariant to row order" on a singular Gram: `py07_solve.py`,
  `gram_detect.py`: did not hold in general ([TKT-01](REVIEW-2026-12-11-UPDATE-2.md#tkt-01)); held for bit-exact copies.
- "non-singular systems just above tolerance stay bit-identical": the nearly collinear control
  of `gram_detect.py` prints the same numbers on both builds: held as far as tested.
- `aicc`: "Existing `"aic"` ... outputs ... unchanged": `ts02_aic.py` identical on both
  builds: held. "matching `statsmodels.tools.eval_measures.aicc` at unit weights": could not
  test in the time.
- `ewm_quantile`: "At `center=0.0` ... outputs ... unchanged to the bit": `win01_quantile.py`
  and `win_lab_confirm_asleft.py` print identical files on both builds: held as far as
  printed. "reducing median error on `100 + 0.05 N(0, 1)` from ~8 sd to under 0.01 sd":
  `win_center.py`: 10.4 to 0.0098: held.

### TKT: checked and found sound

- The fixed-b ratio `b = (lags + 1) / n`: Bartlett weights `1 - l / (lags + 1)` vanish at
  `lags + 1`, which is Kiefer and Vogelsang's `M`; the statistic demeans (`eval.py:4385-4389`),
  which is what the bridge in the limit law assumes.
- Clark-West's one-sided p-value `p2 / 2` for `z >= 0`, `1 - p2 / 2` below: the limit law is
  symmetric; 4.96 to 5.03% one-sided in `fixedb_mc.py`.
- Refusing `harvey_correction=True` beside fixed-b: the factor rescales for the rectangular
  window's bias, which the fixed-b law already holds; stacking would under-reject.
- A differential that is constant, or constant but for one value of `1e-300`: `dm` and
  `p_value` are null at `lags` 0 and 5 (`edges.py`); a Bartlett sum cannot be negative, and a
  zero one is caught by `s > 0` and `min < max`.
- `corr.nearest` stopped early (3 iterations) now still returns a valid correlation matrix
  (smallest eigenvalue `-1.2e-15`, unit diagonal exactly), only not the nearest one; before
  the [PY-06](#py-06) change an early stop returned an indefinite matrix. The warning is therefore about
  distance, and its text says so.
- `center=c` is exactly the hand recipe `c + ewm_quantile(x - c)` (difference 0.0); a leading
  null does not become the `"first"` anchor.
- The `vector_ar` `aicc` formula against Bedrick and Tsai's, on paper (under [TS-02](#ts-02)).

### TKT: leads not confirmed

- A fixed-b reference for `giacomini_white`. Its `Ω` is uncentred, so its limit law is a
  functional of the Brownian motion itself, not of the bridge, and for `q` instruments it is a
  Wald form; neither the scalar table added here nor Kiefer and Vogelsang's `F`-type tables
  apply as they stand. The 7 to 10% at the new default says a reference is needed; I did not
  simulate one.
- Whether a bandwidth of `max(2h, ceil(1.3 sqrt(n)))` as `giacomini_white`'s default (it knows
  `n` only after the pass) would bring the 7 to 10% down without the reference: not run.
- The fixed-b reading on keys with nulls inside the series (the lag products skip a null row,
  the count `n` is of rows with a value): the law assumes a gapless series; not tested.
- The table's extrapolation past its last column (p below about `2e-9`): read, plausible,
  immaterial; not checked.
- `aicc` on `vector_ar` by simulation, and the excluded-candidate edge `n - m - k - 1 <= 0`
  when every candidate is excluded: not run.
- `center="first"` across a gap past `gap_cap`, a session change, zero-weight first rows,
  chunked feeding and `reverse=True`: the entry describes each; only the leading null was run.
- [TKT-01](REVIEW-2026-12-11-UPDATE-2.md#tkt-01)'s constant under exponential weights and on merged or pooled Grams: not run.

<a id="area-clk"></a>
## Clock rings, state caps, bank checks and the command line's commit order (CLK)

*7 entries. The area covers clock rings and the pre-filter, state caps, the temporary-file sweep. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-clk).*

<a id="hsp-02"></a>
### HSP-02: fixed

Filed as [HSP-02](REVIEW-2026-12-11-UPDATE.md#hsp-02): The exact ring's cap is not always refused "whole, before any row is learned": with two clock rings under a given `max_state_bytes`, or on a `quantile` fit, the bank learns part of the chunk and then cannot go on

- Checked: run (`cap_live.py`, `cap_atomic2.py`, `cap_atomic2.py two`, the finding's own scripts,
  unchanged, under the `2e11f39` and `2e0494b` builds; outputs `cap_live.b3.out`,
  `cap_live.b4.out`, `cap_atomic2.b3.out`, `cap_atomic2.b4.out`, `cap_atomic2_two.b3.out`,
  `cap_atomic2_two.b4.out`).
- What the finding said: the estimate of what a row adds to a clock ring was short for a
  second ring under a given `max_state_bytes` and for a `quantile` fit's five-score ring (64
  bytes assumed, 72 held), so a chunk that passed the cap was stopped part-way and the bank
  could not go on. What the owner changed: each ring reports its own marginal row bytes
  (`crates/rheon-core/src/clock_kernel.rs:204-206`, `ClockKernel::row_bytes`), and both
  estimates read them ring by ring (`crates/rheon-polars/src/checks.rs:1289-1345`,
  `ring_specs`, `clock_could_pass`, `clock_row_bytes`); changelog entry "Exact per-ring row
  bytes in clock-ring pre-pass checks and true-cap reporting in ring notices and refusals".
- Evidence, the finding's own table:

  | case | `2e11f39` | `2e0494b` |
  |---|---|---|
  | live feed, `emit_breaks` + `emit_specification`, `max_state_bytes=60000` | row 22,099: "stopped after learning part of the chunk"; `save_bytes` raises | row 22,097: "refused the chunk and learned none of it"; the bank still saves |
  | `quantile` + `emit_breaks`, cap 60,000, chunks that pass the cap by one row with room for 1 to 100 | 8 of 9 part-way, bank cannot go on | 9 of 9 refused whole, state unchanged to the byte |
  | `quantile` + `emit_breaks`, default cap, room for 8 to 1,000 | 6 of 9 part-way | 9 of 9 refused whole |
  | `ewridge` two rings, cap 60,000 (`cap_atomic2.py two`) | 8 outcomes "cannot go on" | 0; all 18 chunks refused whole, state unchanged |

  Lines reading "CANNOT GO ON": 14 and 8 in the two `2e11f39` outputs, 0 in the `2e0494b`
  outputs.
- What is left: nothing at the finding's inputs. The live feed's refusal moved two rows earlier
  (22,097 against 22,099) because the group's counter now counts the two rings' true widths.

<a id="hsp-01"></a>
### HSP-01: fixed in part

Filed as [HSP-01](REVIEW-2026-12-11-UPDATE.md#hsp-01): A state saved before this change with a clocked `embargo` and `emit_breaks`, `emit_specification` or `emit_robust_se` is refused on load as "damaged"; with `emit_arch_lm` or `emit_white` it is refused by the spec check

- Checked: run. The finding's own script (`migrate.py`) keeps its states beside itself, so its
  cases were rebuilt in `hsp01.py`, which adds what the entry promises and the finding did not
  test: the old build's own continuation of each state over the next 200 rows, kept at the
  save and compared field by field after the load; a save and a second load; a grouped spec; a
  temporal clock with a duration `embargo`; `quantile` beside `ewridge`. States were written
  under the builds at `47f0246` (schema 73, before the horizon was read on the clock), `52bab89`
  and `2e11f39` (schema 74), and loaded under `2e11f39` and `2e0494b`
  (`hsp01_load_b1.b3.out`, `hsp01_load_b1.b4.out`, `hsp01_load_b2.b3.out`,
  `hsp01_load_b2.b4.out`, `hsp01_load_b3.b4.out`).
- What the finding said: a state saved before the diagnostics read a clocked `embargo` as the
  target's horizon was refused as "damaged" (or by the spec check, with `emit_arch_lm` or
  `emit_white`). What the owner changed: the load pins `horizon_span=0` on such a spec and says
  so once; where the state's calibration already read the horizon it keeps the horizon and
  restarts the readers the horizon moved; changelog entry "A state saved by 2.1.0 or earlier
  from a clocked spec with an `embargo` and the breaks, specification or robust-SE diagnostics
  loads again".
- Evidence, 29 states written at `47f0246` (19 `ewridge` cases, 10 `quantile`):

  | loaded under | load | of those that load: same to the bit as the old build's continuation |
  |---|---|---|
  | `2e11f39` | 18 of 29 refused (13 "it is damaged", 5 by the spec check) | 6 of 11 |
  | `2e0494b` | 1 of 29 refused | 15 of 28 |

  Under `2e0494b` every pinned state loads, continues, saves, and loads again. With
  `emit_specification`, `emit_robust_se`, `emit_arch_lm` or `emit_white` (alone, on a number
  clock or a temporal one, `ewridge` or `quantile`) every numeric field of the 200 continued
  rows equals the old build's own continuation to the bit, which is the entry's claim. With
  `emit_breaks` three fields differ from the old build's continuation (`cusum_*`, `cusum_sq_*`,
  `studentized_*`), but the control with no `embargo`, which no pin touches, differs in the
  same three fields under both `2e11f39` and `2e0494b`: that movement is the long-run factor's
  restart for a schema-73 state and belongs to the change before this one, not to the pin.
  The one combination the entry sets apart behaves as written: with `emit_calibration` and
  `emit_breaks` the state keeps the horizon, `break_wald_*`, `cusum_*` and `cusum_sq_*` go null
  for 8 rows after the load and restart, and a notice names them; with `emit_calibration`,
  `emit_specification` and `emit_robust_se`, `breusch_pagan_*` and `ramsey_reset_*` restart.
- What is left:
  1. The one refusal: a state with `emit_calibration` and `emit_arch_lm` (and by the entry's
     words `emit_white` or `emit_spiegelhalter`) is refused, with the cause and the remedy
     "build the bank again ... and fit it on its input". This is recorded in the entry, so it
     is a decision, and it is reopened here on one argument: in the same load `ljung_box_*` is
     kept as a field and written null under a notice ("ljung_box is null under a horizon of 5
     on the clock"), which shows the loader already has the gentler path. Writing
     `arch_lm_*` and `white_*` null under the same kind of notice keeps the fit, the calibration
     and every other sum for a user whose input is gone; the refusal loses all of them over a
     diagnostic. In that case `ljung_box_*` is null on all 200 continued rows (17 null rows in
     the old build's continuation), so the entry's "Ljung and Box's lags ... restart at the
     load" reads more hopefully than the output: the field does not come back.
  2. A state written by a build between `52bab89` and `2e11f39` from the same kind of spec is
     now refused as damaged, where `2e11f39` loaded all of them: [CLK-01](REVIEW-2026-12-11-UPDATE-2.md#clk-01) below.

<a id="inv-02"></a>
### INV-02: fixed in part

Filed as [INV-02](REVIEW-2026-12-11-UPDATE.md#inv-02): The new ring warning prints one ring's bytes as "past half of `max_state_bytes`", and the refusal names a default of 262143

- Checked: run (`a_cap.py`, `a_cap2.py`, the finding's own scripts, unchanged, both builds;
  `a_cap.b3.out`, `a_cap.b4.out`, `a_cap2.b3.out`, `a_cap2.b4.out`); the size of the remaining
  gap derived from the ring widths.
- What the finding said: the ring warning printed one ring's bytes as "past half of
  `max_state_bytes`", and the refusal named a default of 262143. What the owner changed:
  `Checks::learn` raises one warning a group once any ring passes half of its share, printing
  that ring's bytes times the number of rings, and the refusal's cap is no longer rebuilt from
  the floored shares (same changelog entry as [HSP-02](#hsp-02)).
- Evidence:

  | case | `2e11f39` | `2e0494b` |
  |---|---|---|
  | four diagnostics, `embargo=400`: warning | "hold 43696 bytes, past half of max_state_bytes (262144)", then again with 43744 | once: "hold 131232 bytes, past half of max_state_bytes (262144)" |
  | calibration + breaks, `embargo=600`: warning | 65592 | 131184 |
  | four diagnostics, `embargo=800`: refusal | "above the default max_state_bytes of 262143" | "above the default max_state_bytes of 262144" |

  The refusal is right, the warning is raised once, and the figure printed is now past half of
  the cap it is compared with.
- What is left (Low): the figure is not the bytes the rings hold. It is the widest ring's
  bytes times the ring count. The three rings of the first case hold 48, 56 and 64 bytes a row
  for the same rows, so when the 64-byte ring holds 43,744 bytes (683 rows) the three hold
  about 683 x (48 + 56 + 64) = 114,744 bytes plus their fixed parts, not 131,232, and are not
  yet past half of 262,144 (131,072). In the second case (48 and 56 bytes a row, 1,171 rows)
  the rings hold about 121,800 bytes where the notice says 131,184. The sentence "hold N
  bytes" should print the sum of the rings' own `state_bytes()`, and say what trips the
  warning ("one ring is past half of its share of ..."), or keep the scaled figure and call it
  what it is.

<a id="gap2-01"></a>
### GAP2-01: fixed

Filed as [GAP2-01](REVIEW-2026-12-11.md#gap2-01): `bank.check()` fails with "a defect in rheon" for any spec with a one-sided coefficient bound

- Checked: run (`check_json.py`, `validate3.py`, the finding's own scripts, unchanged, both
  builds; `check_json.b3.out`, `check_json.b4.out`, `validate3.b3.out`, `validate3.b4.out`);
  and `gap201.py` (31 further cases, both builds; `gap201.b3.out`, `gap201.b4.out`).
- What the finding said: `bank.check()` raised "a setting does not read back from its JSON ...
  a defect in rheon" for a one-sided `coef_min` or `coef_max` and for an infinite Huber cut.
  What the owner changed: the settings that may be infinite are written through the
  human-readable float form on JSON and keep their binary bytes; changelog entry
  "`ModelBank.check` and spec default resolution handle one-sided bounds and infinite settings
  without raising an internal JSON error".
- Evidence: the finding's five raising cases (`ewridge` `coef_min=0`, `coef_max=1`; `sgd`
  `coef_min=0`; `sgd` Huber with an infinite cut; `pa` `coef_min=0`) raise under `2e11f39` and
  pass `check()` before and after a fit under `2e0494b`. In `gap201.py`, 8 of 31 cases raise
  the internal error under `2e11f39` and none under `2e0494b`. Each case there is either
  refused at the build with a message that names the setting and the remedy (a lower bound of
  `inf`, an upper bound of `-inf`, NaN in a scalar or in a list, `coef_min` above `coef_max`,
  `coef_sum` infinite, NaN, or outside what the bounds allow, `huber_delta` of 0 or NaN, `c`
  NaN) or passes `check()`, the fit, `write_json`, save and load, and `check()` again
  (`-inf`/`inf` given outright on either or both sides, mixed lists, bounds of +-1e308, equal
  bounds, `coef_sum` with a bound, `sgd` and `huber` with an infinite cut, `pa` with `c=inf`,
  `lasso` with `select_half_life=inf`). Equal bounds pin the coefficient (`coef_min = coef_max
  = 0.5` gives slopes of exactly 0.5), and one-sided list bounds leave the free side free.
- What is left: nothing found.

<a id="hsp-05"></a>
### HSP-05: fixed

Filed as [HSP-05](REVIEW-2026-12-11-UPDATE.md#hsp-05): Under the default cap a chunk of more than about 4,096 rows divided by the clock rings is run twice, because the estimate lets every row of the chunk into the ring whatever the bandwidth

- Checked: run (`timing4.py new`, the finding's own script, under both builds:
  `timing4.b3.out`, `timing4.b4.out`); the new code read.
- What the finding said: under a clocked `embargo` with `emit_breaks` and
  `emit_specification`, a chunk large enough to trip the eviction-free bound was copied and
  run twice, about doubling the cost a row. What the owner changed: when the O(1) bound trips,
  a two-pointer scan of the chunk's raw stamps bounds the most rows one span can hold, and
  the copy pass runs only if that bound could pass the cap
  (`crates/rheon-polars/src/stream/clock_shadow.rs:254-272`, `:430`); changelog entry "Sound
  O(n) clock-stamp shadow pre-filter across all clock-bounded rings plus zero-allocation flat
  CSR buffers and split backward passes for `smooth_span`".
- Evidence (CPU microseconds a row, clock rates 1 and 10):

  | layout | `2e11f39` | `2e0494b` |
  |---|---|---|
  | three diagnostics, chunks of 1,000 | 10.53 / 12.51 | 12.03 / 13.20 |
  | three diagnostics, one chunk of 40,000 | 21.05 / 24.15 | 11.40 / 13.90 |
  | the same with `max_state_bytes` of 8 MiB | 23.46 / 27.62 | 11.44 / 13.73 |

  The one-chunk cost is now that of small chunks (ratio 0.95 and 1.05, inside the noise),
  where it was 2.0 and 1.9 times.
- What is left: where a ring that keeps its rows across a capped gap has a span above
  `gap_cap` the filter still gives up ([CLK-03](REVIEW-2026-12-11-UPDATE-2.md#clk-03)), and at a span equal to `gap_cap` it is not
  sound ([CLK-02](REVIEW-2026-12-11-UPDATE-2.md#clk-02)). Neither is the diagnostics' case of this finding: those rings empty at a
  capped gap.

<a id="ssp-06"></a>
### SSP-06: fixed in part

Filed as [SSP-06](REVIEW-2026-12-11-UPDATE.md#ssp-06): The cap's pre-pass counts a chunk's rows as if all stayed open, so a whole-frame call runs twice under `smooth_span` however short the span

- Checked: run (`prepass.py`, the finding's own script, and `fallback.py`, new, under both
  builds: `prepass.b3.out`, `prepass.b4.out`, `fallback.b3.out`, `fallback.b4.out`).
- What the finding said: `kalman` and `hmm` with `smooth_span` at the default cap ran a large
  chunk twice. What the owner changed: the same pre-filter, applied to the smoother's span
  (`clock_shadow.rs:254-272`; `crates/rheon-core/src/kalman.rs:4662`), in the same
  changelog entry.
- Evidence (`kalman`, `smooth_span=10`, 40,000 rows, CPU seconds):

  | layout | `2e11f39` | `2e0494b` |
  |---|---|---|
  | one call of 40,000 rows, default cap | 0.463 | 0.219 |
  | calls of 700 rows | 0.259 | 0.212 |
  | one call, `max_state_bytes` of 64 MiB | 0.306 | 0.175 |
  | `gap_cap=5` (span above `gap_cap`), one call / calls of 700 | 0.175 / 0.104 (1.68) | 0.149 / 0.081 (1.83) |

- What is left: the last row of the table. With `smooth_span` above `gap_cap` the filter
  falls back to the full row count and the chunk still runs twice ([CLK-03](REVIEW-2026-12-11-UPDATE-2.md#clk-03)). The changelog
  says so ("falling back conservatively on ... `span > gap_cap` on non-clearing rings"), so
  the limit is on record; the finding's cost remains for those specs.

<a id="gap2-03"></a>
### GAP2-03: fixed

Filed as [GAP2-03](REVIEW-2026-12-11.md#gap2-03): Only the pipeline checkpoint syncs its directory; `bank.save`, the CLI's output and `--save-state`, and the stream states do not, so the CLI's "commit strictly together" order is not crash-safe

- Checked: read (the runner's commit path and `atomic.rs` at `2e0494b`); run for the parts
  that can run without the command (a system-call trace of `save_steps.py` under both builds,
  `strace.b3.out`, `strace.b4.out`; `sweep.py`, `sweep.b3.out`, `sweep.b4.out`). The command
  itself could not be run (see Coverage).
- What the finding said: the command wrote its state durably before its output was durable,
  so a power loss could leave a state that had moved past an output never written; temporaries
  left by a killed run under dated file names were never swept. What the owner changed: the
  output and the closed-groups file are committed with file sync, rename and directory sync
  (`crates/rheon-polars/src/runner.rs:2258`) before the state is
  (`runner.rs:1181`, `save_durable`); the sweep takes any tokened temporary in the folder
  unmodified for a week (`crates/rheon-polars/src/atomic.rs:137-177`); the contract is stated
  in `docs/explanation/state-and-resuming.md:115`. Changelog entry "The CLI commits outputs
  durably before state, sweeps cross-name stale temps, and documents the exact durability
  contract".
- Evidence: by reading, each step of a crash. Before the output's rename: old output, old
  state. Between the output's directory sync and the state's rename: new output, old state,
  and a rerun from the old state writes the same output again (nothing lost, one batch
  repeated, which the document says). After the state's directory sync: both new. Output and
  state on two file systems: the order holds, since the output's directory sync returns
  before the state save starts. A file system that refuses a directory sync (`EINVAL`,
  `ENOTSUP`) is passed over without a word, which the module header says. By trace:
  `bank.save` is temporary, `fsync` of the file, `rename`, no directory sync, the same in both
  builds and as documented; `save_checkpoint` adds the directory sync in both. By `sweep.py`:
  `2e11f39` removes only its own destination's 8-day-old temporary; `2e0494b` also removes
  another name's.
- What is left: the widened sweep has an edge of its own ([CLK-04](REVIEW-2026-12-11-UPDATE-2.md#clk-04)). The order of commits is
  covered by a unit test in `runner.rs` that this review may not run.

### CLK: what was read and run

- Read closely at `2e0494b`: `crates/rheon-polars/src/stream/clock_shadow.rs` (whole file),
  `crates/rheon-core/src/clock_kernel.rs` (ring bytes, eviction, admission),
  `crates/rheon-core/src/clock_span.rs`, the capped-step and separation code of
  `crates/rheon-core/src/clock.rs`, the ring and fit checks of
  `crates/rheon-polars/src/checks.rs`, `crates/rheon-polars/src/atomic.rs` (whole file bar
  its tests), the commit path of `crates/rheon-polars/src/runner.rs`, the schema gate of
  `crates/rheon-polars/src/spec/pinned.rs`, each model's `state_clock_span`.
- Skimmed: `crates/rheon-polars/src/stream/counter.rs` (the counter's follow-up and its
  message), `bank/file_encoding.rs` (`save_durable`), `docs/explanation/state-and-resuming.md`.
- Not reached: `stream/last_row.rs`, `stream/last_accepted.rs`, `bank/old_horizon.rs` (judged
  by its behaviour on files, not read line by line), `bank/assembly.rs`, `bank/arrays.rs`, and
  the smoother's allocation work the changelog calls Tiers 2 to 4 (judged by timing and by
  bit-equality of outputs only). The entry on the breaks' long-run factor under extreme
  weights, which sits between this area's entries, belongs to another area.
- Not run: the `rheon` command itself. It is a compiled binary that the "after" environment
  does not hold, and nothing was compiled, so the runner's commit order was judged by
  reading and by a system-call trace of `bank.save` and `save_checkpoint`.
- All timings were taken on a machine shared with other work (load average near 28); they
  are CPU seconds, best of three, and good for ratios near two, not for a few per cent.

### CLK: the change's own claims, tested

| claim (entry) | tested how | result |
|---|---|---|
| each ring's exact row bytes; a chunk passing the cap by one row is refused whole ("Exact per-ring row bytes ...") | `cap_live.py`, `cap_atomic2.py`, both modes | held: 0 part-way stops where `2e11f39` had 22 |
| refusals report the true cap, "never `262143`" (same entry) | `a_cap.py`, `a_cap2.py` | held: 262144 printed |
| the half-cap warning is raised once a group, with the bytes scaled by the ring count (same entry) | `a_cap.py` | held as written; the printed bytes are the widest ring times the count, above what is held (see [INV-02](#inv-02)) |
| "A file whose accumulators hold the clock forms ... loads as before" (the 2.1.0 load entry) | `hsp01.py`, states of `52bab89` and `2e11f39` loaded under `2e0494b` | did not hold: 16 of 22 refused as damaged ([CLK-01](REVIEW-2026-12-11-UPDATE-2.md#clk-01)) |
| a pinned state "goes on to the bit as it would have" (same entry) | `hsp01.py`, against the writing build's own continuation | held for specification, robust SE, ARCH and White; the breaks' columns differ, as they do in the control without an `embargo` (an earlier change's restart, not this one's) |
| the pre-filter is "sound" (the pre-filter entry) | `fuzz_shadow.py` (1,715 chunks, six kinds), `edge_shadow.py` | held on the fuzz; did not hold at a span equal to `gap_cap` ([CLK-02](REVIEW-2026-12-11-UPDATE-2.md#clk-02)) |
| "Every output and saved state is bit-identical" (same entry) | `fuzz_shadow.py`: each accepted chunk run whole and in pieces of 7 | held on every accepted chunk; no state changed by a refused one |
| 40,000 rows, clocked `embargo` + breaks + specification, 1.96 to 1.99 times faster (same entry) | `timing4.py` | held within the noise here: 1.85 and 1.74 times |
| `kalman` `smooth_span` 2.05 to 2.27 times faster (same entry) | `prepass.py` | held: 0.463 to 0.219 s, 2.1 times |
| `smooth_span` "now faster than `smooth_lag`" (same entry) | `prepass.py` | not confirmed here: 0.219 against 0.192 s for `smooth_lag=9`, with the noise of a loaded machine either way |
| `ModelBank.check` no longer raises an internal JSON error (the bounds entry) | `check_json.py`, `validate3.py`, `gap201.py` (31 cases) | held: 8 internal errors at `2e11f39`, none at `2e0494b`; invalid inputs are refused in words |
| output committed durably before state (the commit-order entry) | reading; trace of `bank.save` | held by reading; the command could not be run |
| state-cap warnings still raised with the per-row call skipped ("Keeping inherited-window checks ... out of `run_instance`'s per-row loop") | `warn_path.py` | held: one warning in each of four layouts for `kalman` and `hmm`, the same text in both builds |
| that entry's instruction counts and timings | not tested | another area's |

### CLK: checked and found sound

- A ring's admission subtracts the rows the new stamp expires before it tests the cap
  (`clock_kernel.rs:327-343`), and the edge is the filter's: a row exactly one span old has
  left. `edge_shadow.py` case E put equal stamps exactly on the span and swept 50 caps; no
  disagreement between the filter and the run in either build.
- Rings that empty at a capped gap (the diagnostics', `hmm`'s span smoother) with a span
  above `gap_cap`, and with rows of zero weight, null targets and null features between the
  counted ones (`edge_shadow.py` cases A and B): refused whole or run, never part-way.
- The embargo's held rows under `max_held_rows` with zero-weight and null rows in the buffer
  (case D): the bound counts them.
- The fuzz: 2,287 trials on `2e0494b` over `ewridge` with two and three rings, `quantile`,
  `kalman` (span below and equal to `gap_cap`) and `hmm`, with ties, bursts, capped gaps,
  zero weights and nulls. 1,715 chunks accepted, every one the same to the bit whole and in
  pieces of 7; 572 refused, every one whole with the state unchanged.
- States of `47f0246` load again (28 of 29) and those that are pinned re-save and load a
  second time under the pin.
- `commit_durable` opens the directory before the rename, so a directory that cannot be
  opened fails before anything is published; the sweep reads entries with `symlink_metadata`
  and skips directories, so a link is judged as itself.
- `bank.save` makes the same calls in both builds (exclusive create, `fsync`, `rename`).
- The half-cap warning is raised once after a save and load and once for a group first met
  late, in both builds.

### CLK: leads not confirmed

- [CLK-02](REVIEW-2026-12-11-UPDATE-2.md#clk-02) on a temporal or integer clock: the capped step is rounded to whole nanoseconds
  there, and whether a span equal to `gap_cap` can read short was not tested.
- The filter's other fallbacks (a session change inside the chunk, `label_clock`, a stamp
  that steps back or is not finite) were read, not measured; the fuzz did not include
  stepping-back stamps.
- The two schema-74 states with `emit_breaks` and no `embargo` that load without notice and
  continue with `cusum_sq_*` off the writing build's (-0.912895 against -0.908939 on
  the last row) are noted under [CLK-01](REVIEW-2026-12-11-UPDATE-2.md#clk-01); whether that is the intended effect of another entry
  of this change on unreleased states was left to the area that owns the pinned defaults.
- The session case of `fallback.py` was refused for a missing `session_gap` and not rewritten.

<a id="area-pin"></a>
## Pinned defaults, older saved states and the hard rules (PIN)

*5 entries. The area covers pinned defaults at a load, older states, the hard rules on the whole catalogue. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-pin).*

<a id="bank-04"></a>
### BANK-04: fixed in part

Filed as [BANK-04](REVIEW-2026-12-11.md#bank-04): a default written out is a different spec at load, fixed one field at a time; and a default left out is pinned by the state for some settings and re-read from the code for others

- Checked: run (`bank04_defaults.py`, `bank04b.py`, `bank04_tree.py` unchanged under `2e11f39`
  and `2e0494b`; `bank04c.py`, `respec.py`, `era.py`, `newgroup.py` of this pass).
- The finding said: a default written out is refused at a load as another spec, and a default
  left out is held by the state for some settings and read again from the code for others. The
  owner changed: the bank writes each default it resolves into the saved spec as `pinned`
  (`crates/rheon-polars/src/spec/pinned.rs`, 36 keys at `:448`), compares specs with every pin
  spelled out (`canonical`, `bank.rs:5236`), and gives a state below schema 74 the defaults of
  2.1.0 (`pin_released`, `pinned.rs:772`). Entry: **A saved bank keeps the defaults it was built
  under**.
- Evidence, the finding's own scripts (`bank04b.py`):

  | written out at the load | `2e11f39` | `2e0494b` |
  |---|---|---|
  | `min_settled_frac=0.0` | refused | accepted, continues identically |
  | `drift_delta=0.5` | refused | accepted, continues identically |
  | `resid_autocorr_lag=1` | refused | accepted, continues identically |
  | `ridge=1e-06` | refused; same fresh outputs as the default | refused; **no longer the default** (fresh outputs differ) |
  | `average_eta=1.0` (grid) | refused; same fresh outputs | refused; **no longer the default** (fresh outputs differ) |
  | `nb_prior_odds=1.0` (`bank04_tree.py`) | refused | refused (same line) |
  | `leaf_conformal_window_rows=1000` (`bank04_tree.py`) | refused | refused (same line) |

  The two `ridge` and `average_eta` rows no longer exercise the fix: both defaults moved in this
  change. `bank04c.py` writes the current default out instead, in both directions (plain state
  with the written-out spec, written-out state with the plain spec): `ewridge` and `huber`
  `ridge_factor=1e-6`, `min_settled_frac=0.0`, `max_error_inflation=sqrt(2)`, `ftrl` `l2=0.0`
  and `standardize=True`, `sgd` `power=1.0`, `gmm` `reg_covar="scale"`, `bandit` `alpha="auto"`,
  `bocpd` `mean_precision_prior=0.01`, `hoeffding_tree_classifier` `split_test="class_means"`:
  all accepted both ways, all continue as the plain spec. That half is fixed for the pinned keys.
- What is left:
  1. A model default that is not one of the 36 keys is still refused when written out:
     `nb_prior_odds=1.0` and `leaf_conformal_window_rows=1000` give the plain spec's outputs on
     a fresh bank and "differs at model.nb_prior_odds: nothing in the file, 1.0 in the bank"
     at the load, the same line under both builds. The entry leaves these out on purpose ("the
     models' other defaults, which each group's saved model holds already"), which answers the
     finding's second half for them and not its first.
  2. Two pinned defaults cannot be written out through the builder at all, so the user has no
     way to "give the setting in the spec to choose", which is what the load's notice tells
     them to do: `half_space_trees(limits="learned")` and `limits={"x0": "learned"}` ("must be
     a mapping from strs to lists of numbers"), and `hoeffding_tree_regressor(radius="auto")`
     ("must be a number"). Run: `bank04c.py`. See [PIN-04](REVIEW-2026-12-11-UPDATE-2.md#pin-04).
  3. The pinning itself does not reach a state written by `52bab89` or `2e11f39`: see [PIN-01](REVIEW-2026-12-11-UPDATE-2.md#pin-01).

<a id="inv-01"></a>
### INV-01: fixed for the states it named (those of `47f0246`); the same refusal now meets the states of `52bab89` and `2e11f39`

Filed as [INV-01](REVIEW-2026-12-11-UPDATE.md#inv-01): A state saved before the update by a clocked spec with an `embargo` and `emit_breaks`, `emit_specification` or `emit_robust_se` is refused as "damaged", and no spec given at the load takes it

- Checked: run (`crossload4.py` over the catalogue, `x4_report_b1.b4.out`;
  `horizon_refused.py`, four builds).
- The finding said: 138 catalogue states of `47f0246` with a clocked `embargo` and a reader of
  it were refused by the next build as "damaged". The owner changed: a state below 74 is read
  through `bank/old_horizon.rs` (the sixty-fifth exception: one whose calibration read the
  embargo keeps it, and its moved readers restart on the clock).
- Evidence, states of `47f0246` loaded under `2e0494b` with no spec (1,354 tried, as in the
  last pass):

  | | count |
  |---|---:|
  | refused as "damaged" (138 in the last pass) | 0 |
  | refused, naming the cause | 8 |
  | same bits as the writer and as `2e0494b` | 354 |
  | the writer's numbers, to the bit (where `2e0494b` from scratch differs) | 428 |
  | other numbers than both | 558 |
  | `2e0494b`'s numbers, not the writer's | 6 |

  The 8 (`ewridge`, `kalman`, `quantile`, `rls`, two each) are a clocked `embargo` with
  `emit_calibration` and `emit_arch_lm` or `emit_white`, and the message names the cause and
  the way out: "it cannot go on, because its emit_calibration reads the embargo as the target's
  horizon on the clock ... emit_arch_lm and emit_white would reject an exact fit ... Build the
  bank again without emit_arch_lm and emit_white, or with horizon_span=# ...". That refusal is
  a recorded decision (the sixty-fifth exception); it is not reopened here.
  Of the 558 that move: in the linear kinds only the diagnostics' fields move (the cusum pair,
  `studentized`, the break statistic, the specification tests, the sandwich's errors), each
  under a recorded exception; fit fields move in `ftrl` (63 states, the seventieth exception),
  `kalman` (95, see [PIN-03](REVIEW-2026-12-11-UPDATE-2.md#pin-03) for the part not on record), the trees (28) and the forests (15),
  `glm`'s reason column (5) and 4 `ewridge` cases with `prior_from`, all with a notice
  (`x4_fields_b1.b4.out`). Notices given: `ridge` on 477 states, `hac_kernel` 359,
  `error_inflation_form` 354, `drift_options` 150, `l2` 63, `standardize` 63.
  One-spec cases (`horizon_refused.py`): clocked `embargo=2.5` with `emit_calibration`,
  `emit_breaks` or `emit_robust_se` all load, with no spec and with the same spec; the
  calibration case continues as the writer to the bit, the other two with other numbers.
- What is left: the message INV-01 objected to is unchanged and is now what every state of
  `52bab89` or `2e11f39` with a horizon and a reader gets: [PIN-02](REVIEW-2026-12-11-UPDATE-2.md#pin-02).

<a id="hard-02"></a>
### HARD-02: stands

Filed as [HARD-02](REVIEW-2026-12-11-EXTENSION.md#hard-02): Every `hoeffding_tree_regressor` state written by `52bab89` is refused by `2e11f39` as "damaged" (this area's count of KISH-02)

- Checked: run (`crossload4.py` over the catalogue; `newgroup.py`; `era.py`).
- The finding said every `hoeffding_tree_regressor` state written by `52bab89` is refused by
  `2e11f39` as "damaged". Under `2e0494b`: 22 of 22 are still refused with the same words
  ("it is damaged, since its trees have the wrong shape", 17 ungrouped, 5 naming a group;
  `x4_report_b2.b4.out`). The states `47f0246` and `2e11f39` wrote for the same kind load.
  Nothing in this change addresses it; it is now one case of [PIN-02](REVIEW-2026-12-11-UPDATE-2.md#pin-02)'s pattern (a layout that
  moved under the number 74).

<a id="hard-01"></a>
### HARD-01: stands

Filed as [HARD-01](REVIEW-2026-12-11-EXTENSION.md#hard-01): The adaptive leaf of `hoeffding_tree_classifier` still picks between its two predictors by rounding noise where a fresh leaf has a zero-inflated feature; the change that removed the other cases moved unit-weight outputs the changelog calls bit-identical

- Checked: run (`a_htc_count.py` and `a_htc_unit.py` unchanged under `2e11f39` and `2e0494b`;
  `a_htc_count.b3.out`, `a_htc_count.b4.out`, `a_htc_unit.b3-b4.out`).
- The finding said: the adaptive leaf of `hoeffding_tree_classifier` picks between its two
  predictors by rounding noise where a fresh leaf has a zero-inflated feature. This change
  moved the split test's default to `class_means` and did not touch the leaf's choice.
- Evidence, rows where the choice is made on a difference below 1e-15 between two error sums
  and the two candidate predictions differ:

  | setting | `2e11f39` | `2e0494b` |
  |---|---|---|
  | 4 features, `grace_period=50` | 1 row (row 456, sums differ by 1.56e-32) | 1 row (row 456; 7.45e-17 and 1.54e-32; reads naive Bayes; the two predictions 0.0929 apart) |
  | 3 features, `grace_period=50` | 0 | 0 |
  | 4 features, `grace_period=200` | 1 row (row 962, 4.81e-35) | 1 row (row 925; 2.45e-20 and 3.01e-36; naive Bayes; 0.0314 apart) |

  Between the two builds the outputs of most settings move broadly (4 features,
  `grace_period=50`, adaptive: 2,550 rows of the probability, largest 0.918), which the entry
  on the split test announces; with `merit_preprune=False` and where no split occurs, the same
  bits.
- What is left: all of it; the row moved in one setting and stayed in the other.

<a id="inv-03"></a>
### INV-03: fixed (counted under SSP-01)

Filed as [INV-03](REVIEW-2026-12-11-UPDATE.md#inv-03): Under `hmm` with `smooth_span` and a weight column, a row of weight 0 that follows a gap past `gap_cap` carries the pending smoothed values, and the next row of weight above 0 carries them again

- Checked: run (`b_once5.py` unchanged under `2e11f39` and `2e0494b`).
- With a gap past `gap_cap` before a row of weight 0, `hmm` with `smooth_span=4`: `2e11f39`
  wrote 49 smoothed values for 45 stamps and the row of weight 0 carried four; `2e0494b` writes
  45 for 45 and the row of weight 0 carries none. The other seven settings of the script: the
  same output under both. The kalman area of this pass reports the same from its own run.

### PIN: what was read and run

Read closely: the changelog entry **A saved bank keeps the defaults it was built under**;
`crates/rheon-polars/src/spec/pinned.rs:1-97` (the module's account and `Era`), `:448-490`
(`PINNED_KEYS`), `:765-830` (`pin_released`, `aligned`, `PINNED_FROM_SCHEMA`, `pin`);
`crates/rheon-polars/src/bank.rs:5185-5300` (the load: header, `old_horizon::pin`, `pin_released`,
alignment, the comparison of specs); `crates/rheon-core/src/lib.rs:1359-1371` (the schema number
and what "also at 74" lists); the seventieth exception of `docs/records/STATE-CONTINUATION.md`
and the opening lines of the sixty-fifth to seventy-fifth; rule 5 of the repository's rules.
Skimmed: the rest of `pinned.rs` (the per-key `ex_*`, `put_*`, `d_*` functions were not read one
by one); `crates/rheon-polars/src/bank/old_horizon.rs:1-45` and `:204-215` (the constants and
`saved_without`). Not reached: `spec.rs`, `bank/fields.rs`, `checks.rs`, the `kalman` loader.

Run, all four builds (`47f0246`, `52bab89`, `2e11f39`, `2e0494b`), one thread a process, two
processes at a time:

- The last pass's catalogue (`catalog.py`, `newopts.py`, `ext3.py`, `dump.py`, copied unchanged
  into this folder with their data): 1,597 cases, each fed in chunks of 257 rows with its state
  saved after row 1,285 (771 on the 1,500-row frame). The catalogue was run afresh under
  `2e0494b` (`out/b4`); the states and streams of the three earlier builds are the ones the
  earlier passes stored. `crossload4.py` (new) loads each earlier state under `2e0494b` with no
  spec, continues it, and compares the continuation bit for bit with the writer's own
  uninterrupted run and with `2e0494b`'s own; `x4_report.py`, `refused_keys.py` make the tables
  (`x4_report_b3.b4.out`, `x4_report_b2.b4.out`, `x4_report_b1.b4.out`, `refused_keys_*.b4.out`).
- `era.py` (`era.b4.out`): which defaults `2e0494b` pins on a default-settings state of each
  build, read from the state it saves after the load, for 25 kinds.
- `newgroup.py`, `ng_table.py` (`newgroup.b4.out`, `ng_table.b4.out`): 25 grouped specs at
  default settings, a state saved after a first half in which only one group has rows; the second
  half holds that group and one the bank has not met.
- `horizon_refused.py` (`horizon_refused.b4.out`): 15 one-spec cases of a declared horizon with
  one reader.
- `kal_null.py` (`kal_null.write.out`, `kal_null.b4.out`): `kalman` saved inside a run of null
  targets.
- `respec.py` (`respec.b3.out`, `respec.b4.out`), `bank04c.py` (`bank04c.b4.out`), and the
  earlier `bank04_defaults.py`, `bank04b.py`, `bank04_tree.py` unchanged under `2e11f39` and
  `2e0494b` (`bank04*.b3.out`, `bank04*.b4.out`).
- `x4_fields.py` (`x4_fields_b1.b4.out`, `x4_fields_b3.b4.out`): which output fields move in the
  cross-load, by kind.
- Hard rules under `2e0494b`: `hard_new.py` (new; 27 specs on the new and moved defaults and
  options: `hard_new.b4.out`, `hard_new_drift.b4.out`); the last pass's `b3_zero.py`,
  `b3_causal.py`, `b_zero.py`, `b_causal.py`, `b_once5.py`, `a_htc_unit.py`, `a_htc_count.py`
  unchanged (`*.b4.out`, and `a_htc_count.b3.out` for the side by side); `cmpdumps.py` over the
  whole catalogue fed as one frame against chunks of 257 (`cmp_b4_one_states.b4.out`) and over
  the `min:` cases in chunks of 7 and with a save and load every 13 rows
  (`cmp_b4_cs7min.b4.out`, `cmp_b4_sl13min.b4.out`).
- `sigs.py` (`sigs.b3.json`, `sigs.b4.json`): the builders' keywords and defaults under both
  builds, to find what is new.

Not run: the calibrated bagging and boosting ensembles (no Python builder reaches them); two
targets with nulls at different rows for `kalman`; weights other than 0 and 1 for
`random_cut_forest` (the builder refuses them, as documented).

### PIN: the change's own claims, tested

| claim (entry **A saved bank keeps the defaults it was built under**) | result |
|---|---|
| "A state of schema 73 or earlier loads with 2.1.0's values pinned" | Held for every kind tried (`era.py`, 25 kinds; `newgroup.py`: both groups continue as the `47f0246` writer to the bit for `ewridge`, `huber`, `quantile`, `sgd`, `krls`, `gmm`, `bandit`, `half_space_trees`, `bocpd`, `ew_cov` with shrinkage, `hoeffding_tree_regressor`). `ftrl` moves for every writer, which the seventieth exception records. |
| "a spec that writes a default out matches a file that pinned it" | Held for the ten pinned keys tried, both directions (`bank04c.py`). |
| "one that gives another value is refused, as before" | Held (`respec.py`: `ridge=0.5` on a default file, another `half_life`, `emit_sigma` dropped). |
| "a spec that leaves out a setting the file holds, given or pinned, goes on with the file's value, and the load says so where the code's default is now another" | Held for a file that holds pins or is below 74 (`respec.py`: `ridge=0.5`, `min_settled_frac=0.5`, `max_error_inflation=1.1`, `l2=1.0`, `standardize=False`, `schedule="constant"` all go on at the file's value with a notice; `2e11f39` refused each of the first four). **Not held for a file of `52bab89` or `2e11f39`**: [PIN-01](REVIEW-2026-12-11-UPDATE-2.md#pin-01). A dependent default follows the file as well: an `sgd` file at defaults loaded with `learning_rate=1.0` alone runs `inv_scaling` (the file's), where a fresh bank of that spec runs `constant`; a notice says so. |
| "`ModelBank.specs` shows the specs as given, without the pins" | Held; after the load above `specs` shows `learning_rate=1.0` and no schedule. |
| "58 to 358 bytes a spec in the state file" | `ewridge` at defaults, one group: 3,928 bytes from `2e11f39`, 4,096 from `2e0494b` (168). Within the range. |
| "Also at 74" for the `kalman` change (`lib.rs:1361`) and the unchanged number for the diagnostics and the pins | The number 74 now covers three layouts (`52bab89`, `2e11f39`, `2e0494b`); rule 5 says to bump it on any layout change. [PIN-01](REVIEW-2026-12-11-UPDATE-2.md#pin-01), [PIN-02](REVIEW-2026-12-11-UPDATE-2.md#pin-02), [HARD-02](#hard-02). |
| The catalogue accepts and refuses the same specs | 1,597 cases: 148 refused at build and 2 at run under `2e0494b`, the same sets as under `2e11f39`. |

### PIN: checked and found sound

Hard rules under `2e0494b`. No failure in any of them.

- Zero-weight rows learn nothing. `hard_new.py`: 27 specs on the new and moved defaults and
  options (`ewridge` relative ridge and the "bound" gate, `ridge_factor`, a half-life grid
  averaged and selected, `embargo` with breaks, specification tests and robust errors, `huber`,
  `quantile`, `ftrl`, `sgd`, `krls` at its default and `scale_precision=1.0`, `gmm`, `bandit`,
  `half_space_trees` with learned limits and with one limit given, `bocpd` "birth" and "fixed",
  `hoeffding_tree_classifier` `class_means` on a zero-inflated feature and `hoeffding`,
  `hoeffding_tree_regressor` at the automatic radius and with a conformal leaf interval, `glm`
  Poisson at defaults and with `max_se` and `emit_se_eta`, `ew_cov` Ledoit-Wolf, `ew_class`,
  `kalman` on a clock, `amf_classifier`, `ewridge` with drift and conformal on a clock): 27 of
  27 pass. `b3_zero.py`: 336 specs, 672,552 rows of weight above 0, 2,235 fields, the model's
  part of the end state the same bits in all 336 (113 with no weight column skipped), the same
  summary as under `2e11f39`. `b_zero.py` over both catalogues: 52 and 209 specs, 66,300 and
  475,794 rows, 554 and 3,000 fields, no difference.
- No look-ahead. `hard_new.py`: 27 of 27 (targets replaced after cuts at rows 300 and 900).
  `b3_causal.py`: 127 pass, 0 fail, 1 skipped, the same as under `2e11f39`; its controls fail
  as they must. `b_causal.py`: 55 pass, 0 fail.
- Chunk invariance. `hard_new.py`: chunks of 7, 97 and 1 against one frame, 27 of 27. The
  whole catalogue as one frame against chunks of 257: 1,447 cases, 3,370,800 rows, 17,699
  fields, no difference, and all 1,447 end states the same bytes. The `min:` cases in chunks of
  7 and with a save and load every 13 rows: 49 cases, 303 fields each, no difference.
- A state `2e0494b` wrote loads under `2e0494b` and continues to the bit in every one-spec case
  of `horizon_refused.py`, `kal_null.py`, `newgroup.py` and `respec.py`.
- The kinds whose defaults did not move (`rls`, `lasso`, `pa`, `holt`, `kmeans`, `tdigest`,
  `expectile`, `ew_class`) continue from every earlier build's state to the bit, both groups.

### PIN: leads not confirmed

- `kalman` with `smooth_span=40` and two targets, state of `2e11f39`: refused with "it is
  damaged, since the last row it saved does not match spec" (1 catalogue state). Not traced;
  it may be the kalman area's layout change under the unchanged number, as [PIN-02](REVIEW-2026-12-11-UPDATE-2.md#pin-02).
- `kalman` with two targets whose nulls fall on different rows ([PIN-03](REVIEW-2026-12-11-UPDATE-2.md#pin-03)'s wider case): not run.
- The 231 and 243 states of `2e11f39` and `52bab89` that continue with numbers of neither
  build were not split into "on record" and "not on record" field by field; the split was done
  for `47f0246` only (`x4_fields_b1.b4.out`).
- The calibrated bagging and boosting ensembles named in the changelog have no Python builder;
  none of the hard rules was run on them.
- `glm`'s group first met after the load differs from the writer for every earlier build (16
  cells null) and equals `2e0494b`'s; that this is wholly the gate change on record was read
  from the entry and not checked cell by cell.

<a id="area-stc"></a>
## The extension's tree and forest findings (STC)

*21 entries. The area covers the extension's 21 findings on the trees' weights, the leaf intervals and the forests' cap, run again. Its new findings are in [the other record](REVIEW-2026-12-11-UPDATE-2.md#area-stc).*

The 21 findings the extension filed on the trees' weights ([KISH-01](#kish-01) to [KISH-07](#kish-07)), on the regressor tree's leaf intervals and the classifier's two-part prior ([LEAF-01](#leaf-01) to [LEAF-08](#leaf-08)) and on the Mondrian forests' memory cap ([AMF-01](#amf-01) to [AMF-06](#amf-06)). The changelog of this change names none of them. This area says what the combined change did to each, by rerunning each finding's own scripts under the build at `2e11f39` (called b3 below) and the build at `2e0494b` (b4).

### STC: status table

| id | status | checked | deciding numbers (b3, then b4) |
|---|---|---|---|
| [KISH-01](#kish-01) | stands | run | growing weights, `tau = 300` and `1000`: regressor and classifier never split under either build; tail RMSE 1.573 and 1.572 under both |
| [KISH-02](#kish-02) | stands, changed in size (wider) | run | states of `52bab89`: 12 of 26 refused as "damaged" under both; b4 also continues every `merit_preprune` classifier state of `47f0246` and of `2e11f39` as neither build did ([STC-01](REVIEW-2026-12-11-UPDATE-2.md#stc-01)) |
| [KISH-03](#kish-03) | stands | run | constant weight 0.1 against unit weights, largest difference in an output: regressor 1.83 then 1.83; classifier 0.907 then 0.725; with `grace_period = 200.5` 1.6e-15 then 1.3e-15 |
| [KISH-04](#kish-04) | stands | read | the changelog sentence is unchanged |
| [KISH-05](#kish-05) | stands; now a recorded decision | read | `repeated_weights` unchanged; the ensemble module now states the consequence |
| [KISH-06](#kish-06) | stands | run | perceptron leaf, constant weight 1,024: tail RMSE 0.835 then 0.830, against 0.600 then 0.580 at unit weights |
| [KISH-07](#kish-07) | stands | read, run | weight `k` against `k` copies: 10 against 22 leaves, then 12 against 22; no new option; the gradient trees still read raw weight |
| [LEAF-01](#leaf-01) | stands | run | outputs identical: level 0.5 emitted on no row after 1,000 in a Gaussian leaf, 0.8 on none after 20,000 |
| [LEAF-02](#leaf-02) | stands | run | adaptive child's coverage at nominal 0.90, rows 1, 2, 3 of its life: 0.495, 0.487, 0.580 then 0.500, 0.481, 0.573 |
| [LEAF-03](#leaf-03) | stands | run | error of the child's first 20 rows in noise units: 3.4 to 4.1 then 3.5 to 4.2, against about 1 under mean leaves |
| [LEAF-04](#leaf-04) | stands | run | rows covered at nominal 0.90 under inverse-variance weights: 0.6444 under both |
| [LEAF-05](#leaf-05) | stands | run | outputs identical: log loss at odds 1 over 0 to 1,000 noise columns 0.1653 to 0.2503 |
| [LEAF-06](#leaf-06) | stands | read; run for the window limit | window code has no diff; timings not remeasured |
| [LEAF-07](#leaf-07) | stands | read | default window 1,000, no diff |
| [LEAF-08](#leaf-08) | stands | run (point 4), read | weights times 4, adaptive leaves: 1,399 then 1,362 of 4,999 predictions move |
| [AMF-01](#amf-01) | stands | run | outputs identical to the last digit: raised after a stand 0.7136, a new forest from the raise 0.4523 (seed 1) |
| [AMF-02](#amf-02) | stands | run, read | 2 features, seed 1: 0.1022 at 4 MiB, 0.1024 at the default, 0.1097 uncapped, under both |
| [AMF-03](#amf-03) | stands | run | outputs identical: refused at 35,842,452 bytes under a 32 MiB total; one call learns to 107,522,452 |
| [AMF-04](#amf-04) | stands | read | node count and layout have no diff; resident memory not remeasured |
| [AMF-05](#amf-05) | stands | run | outputs identical: one notice after loading the `52bab89` state, none for the `2e11f39` state |
| [AMF-06](#amf-06) | stands | run, read | outputs identical; the three stale sentences are where they were |

Count: 19 stand as filed; [KISH-02](#kish-02) stands and is wider; [KISH-05](#kish-05) stands and is now a recorded decision. None is fixed, fixed in part or worse in its own mechanism. One new finding, [STC-01](REVIEW-2026-12-11-UPDATE-2.md#stc-01).

<a id="kish-01"></a>
### KISH-01: stands

Filed as [KISH-01](REVIEW-2026-12-11-EXTENSION.md#kish-01): The split schedule waits for the leaf's whole-life Kish size to grow by `grace_period`; under weights that grow with time it stops for good, and the tree never splits again

- Checked: run (`kish/decay.py`, `kish/decay2.py`, unchanged, both builds)
- What the finding said: the split schedule waits for the leaf's whole-life Kish size to grow by `grace_period`; under weights that grow with time the Kish size stops at `2 tau` and the tree never splits again. What the owner changed: nothing in the rule. The comparison is the same line, now inside `check_kish_split` (`hoeffding_tree_regressor.rs:937`, `(n_obs - last) >= cfg.grace_period`; classifier `hoeffding_tree_classifier.rs:2337-2343`). New around it: a guard that skips the per-row scan of the observer while a bound shows no attempt can be due (`hoeffding_tree_regressor/qo.rs:1001-1016`), which by its own statement changes no attempt.
- Evidence (14,000 rows, a step on one feature from row 6,000, `w_t = exp(t / tau)`):

  | | b3 | b4 |
  |---|---|---|
  | regressor, mean leaf, `tau = 300`: leaves; tail RMSE | 1; 1.573 | 1; 1.573 |
  | regressor, `tau = 1000` | 1; 1.572 | 1; 1.572 |
  | regressor, `tau = 5000` | 3; 0.584 | 3; 0.564 |
  | regressor, unit weights | 3; 0.584 | 4; 0.559 |
  | classifier, `tau = 300` and `tau = 1000`: leaves | 1 and 1 | 1 and 1 |

  The `decay.py` lines for growing weights are identical in the two outputs (first split "never", `last_split_attempt` 400.1 and 1,802.9); only its unit-weight lines moved (the classifier's first split from row 3,400, on noise, to row 6,600, on the step: the null split now enforced).
- What is left: all of it. A weight column that grows with time still stops the default trees for good.

<a id="kish-02"></a>
### KISH-02: stands, changed in size (wider)

Filed as [KISH-02](REVIEW-2026-12-11-EXTENSION.md#kish-02): Schema 74 names two tree layouts: a tree state written by `52bab89` is refused as "damaged" (regressor) or loaded onto the wrong schedule without a word (classifier)

- Checked: run (`kish/xsave.py` under b4; `kish/xload5.py`, a copy of `xload.py` that also compares with b3's own uninterrupted run, under b4 on the states `47f0246`, `52bab89` and `2e11f39` wrote at the extension; outputs `xload5.from<build>.b4.out`)
- What the finding said: schema 74 names two tree layouts, so a tree state of `52bab89` is refused as "damaged" (regressor) or loaded onto the wrong schedule (classifier). What the owner changed: nothing on this; `SCHEMA_VERSION` is still 74 (`lib.rs:1371`), both loaders still translate only below 74 (`hoeffding_tree_regressor.rs:1766`, `hoeffding_tree_classifier.rs:2452`), and this change added a third meaning to the number (the classifier's `split_test`, pinned by the same `< 74`).
- Evidence, 26 tree states saved after row 2,000 of 6,000:

  | written by | loaded by | refused | loaded | continue bit for bit as b3's own run | as the writer's own run |
  |---|---|---|---|---|---|
  | `52bab89` | b3 (extension) | 12 | 14 | 2 | 2 |
  | `52bab89` | b4 | 12 | 14 | 2 | 2 |
  | `47f0246` | b3 (extension) | 0 | 26 | 12 | 9 |
  | `47f0246` | b4 | 0 | 26 | 8 | 9 |
  | `2e11f39` | b4 | 0 | 26 | 14 | 14 |

  Under b4 every regressor state of `52bab89` is still refused with "it is damaged, since its trees have the wrong shape", and its `merit_preprune` classifier states still load with `last_split_attempt` on the old scale ((1048.84 of total 1209.84, observed 361.0), the same triple as at the extension). The regressor states of `47f0246` and of `2e11f39` continue under b4 exactly as under b3 (12 of 12 from `2e11f39` bit for bit; from `47f0246` the same 6 of 12 as before), so the pinned `radius = 0.25` does what its entry says. The classifier states do not: see [STC-01](REVIEW-2026-12-11-UPDATE-2.md#stc-01).
- What is left: the finding as filed, and one more layout-free meaning riding on the same number.

<a id="kish-03"></a>
### KISH-03: stands

Filed as [KISH-03](REVIEW-2026-12-11-EXTENSION.md#kish-03): The grace-period comparison is an exact `>=` on a rounded quotient, so a constant weight of 0.1 on every row moves split attempts and grows a different tree; the documented scale invariance holds for powers of two only

- Checked: run (`kish/slip.py`, `kish/slip2.py`, `kish/sched.py`, unchanged, both builds)
- What the finding said: the grace-period comparison is an exact `>=` on a rounded quotient, so a constant weight of 0.1 moves split attempts and grows a different tree. What the owner changed: nothing in the comparison (`hoeffding_tree_regressor.rs:937`, `hoeffding_tree_classifier.rs:2337`); the order in which the regressor's observer sums its slots changed with the adaptive radius, so which weights slip changed.
- Evidence (6,000 rows, against the same stream at unit weights; leaves, largest difference in an output):

  | constant weight | regressor b3 | regressor b4 | classifier b3 | classifier b4 |
  |---|---|---|---|---|
  | 0.5, 2 | 12, 0 | 14, 0 | 3, 0 | 5, 0 |
  | 0.1 | 12, 1.83 | 13, 1.83 | 4, 0.907 | 5, 0.725 |
  | 0.3 | 12, 1.83 | 13, 0.503 | 3, 0.629 | 5, 0.701 |
  | 1/3 | 13, 1.83 | 13, 1.83 | 4, 0.907 | 5, 0.752 |
  | 0.001 | 12, 8.9e-16 | 14, 1.3e-15 | 4, 0.907 | 5, 0.752 |
  | 0.1 with `grace_period = 200.5` | 13, 1.6e-15 | 13, 1.3e-15 | 3, 6.2e-14 | 5, 1.1e-14 |

  The root's `last_split_attempt` after 199, 200 and 201 rows at weight 0.1 is `0, 0, 200.99999999999986` (b3) and `0, 0, 200.99999999999991` (b4) for the regressor, and `0, 0, 200.999999999999` for the classifier under both: the attempt still comes a row late. At weight 0.3 the regressor's attempt now comes at row 200 (`199.99999999999997` is stored, so the quotient rounded up at the comparison and down after it), where under b3 it came at row 201; the tree at 0.3 still differs from the unit-weight tree (13 against 14 leaves) because a later tie falls the other way. `sched.py`: first split of the mean-leaf regressor at a constant weight of 0.1 at row 250 against 200 at weight 1, and of the classifier at row 1,650 against 1,600, under both builds.
- What is left: all of it; the sentences that promise "bit-identical under arbitrary constant weight scaling" and "moves no split" are unchanged (`python/rheon/_spec_tree.py:212`, `:514`).

<a id="kish-04"></a>
### KISH-04: stands

Filed as [KISH-04](REVIEW-2026-12-11-EXTENSION.md#kish-04): The changelog says unit-weight outputs did not move; the default classifier's did, from the first attempt of any child leaf

- Checked: read (the changelog at `2e0494b`), run (`kish/stc_split_pin.py` for the newer build's own movement)
- What the finding said: the changelog of plan entry 695 says unit-weight outputs did not move, and the default classifier's did. What the owner changed: nothing; the sentence "Unit-weight outputs and `river` oracles are bit-identical" stands in that entry as it did.
- Evidence: the entry's text is the same at both commits. This change moves the default classifier's unit-weight outputs again, and says so in its own entry ("Moves: `hoeffding_tree_classifier.class`, `hoeffding_tree_classifier.p_*`"), so the newer entry is accurate where the older one is not.
- What is left: the older entry's sentence.

<a id="kish-05"></a>
### KISH-05: stands; now a recorded decision

Filed as [KISH-05](REVIEW-2026-12-11-EXTENSION.md#kish-05): A bootstrap draw of `k` is counted as `k` rows of evidence, so the Hoeffding bound in HAT and ARF runs at about `1.6e-2` where `delta` says `1e-7` (core-only)

- Checked: read (core-only)
- What the finding said: a bootstrap draw of `k` is counted as `k` rows of evidence, so the Hoeffding bound in HAT and ARF members runs far above `delta`. What the owner changed: `repeated_weights` is unchanged (`hoeffding_tree_classifier.rs:707-716`, `(k w, k w^2)`), and so are its callers (`hat/classifier.rs:1438`, `arf/classifier.rs:1746`, `hat/regressor.rs:970`). New: the ensemble module's text states the choice and its size (`ensemble.rs:55-64`: a count `k` is `k` rows, under `lambda = 6` "a split `delta` acts as `delta^(1/6)` would on a single tree (`1e-4` as about `0.2`)", "the method as published").
- Evidence: no diff in the function; the record's own figure (`1e-4` acting as about 0.2) is of the same order as the finding's simulated level (0.053 at `delta = 1e-4`, 0.127 at `1e-2`, for `lambda = 6`).
- What is left: the level itself. It is now a stated choice with its consequence written down, for the wrappers; the same sentence is not beside `repeated_weights`, where the comment still reads the draw "is an importance" in one clause and counts it as a frequency in the formula.

<a id="kish-06"></a>
### KISH-06: stands

Filed as [KISH-06](REVIEW-2026-12-11-EXTENSION.md#kish-06): Inside the leaf models a weight is still a count: the linear leaves' standardization, step and ridge penalty all move with a constant factor on the weights

- Checked: run (`kish/leafscale.py`, `kish/inv.py`, unchanged, both builds)
- What the finding said: inside the leaf models a weight is still a count: the linear leaves' standardization, step and ridge penalty move with a constant factor on the weights. What the owner changed: nothing; `leaf_linear.rs` has no diff (`std_of` at `:373-375`, `pen = cfg.ridge / self.w_sum` at `:739`).
- Evidence (constant weight `c` on every row, 6,000 rows, tail RMSE; the tree is the same in every column of a row, 13 leaves under b3 and 14 under b4):

  | leaf | b3: `c = 1` | 0.001 | 1024 | b4: `c = 1` | 0.001 | 1024 |
  |---|---|---|---|---|---|---|
  | mean | 0.623 | 0.623 | 0.623 | 0.598 | 0.598 | 0.598 |
  | adaptive (the Python default) | 0.606 | 0.625 | 0.623 | 0.582 | 0.600 | 0.602 |
  | model, perceptron | 0.600 | 0.738 | 0.835 | 0.580 | 0.722 | 0.830 |
  | model, ridge | 0.675 | 0.607 | 0.761 | 0.767 | 0.583 | 0.893 |

  Largest move of a single prediction against unit weights: 16, 38 and 40 (adaptive, perceptron, ridge) under b3; 16, 38 and 28 under b4. The whole level moved with the new radius (the mean leaf from 0.623 to 0.598); the dependence on the weights' scale did not.
- What is left: all of it. Under b4 the ridge leaf at unit weights (0.767) is worse than the mean leaf (0.598) on this stream and better at a factor of 0.001 (0.583), which says again that its penalty is small for unit weights.

<a id="kish-07"></a>
### KISH-07: stands

Filed as [KISH-07](REVIEW-2026-12-11-EXTENSION.md#kish-07): The weight's reading has no option of its own: it rides on `merit_preprune` in four kinds, is fixed on in AMRules, and was not applied to SGT

- Checked: read (`sgt.rs`, `python/rheon/_spec_tree.py`), run (`kish/inv.py`, `kish/sched.py`, both builds)
- What the finding said: the weight's reading (importance or count) has no option of its own: it rides on `merit_preprune`, is fixed on in AMRules, and was not applied to SGT. What the owner changed: nothing on this. The classifier's new `split_test` is refused under `merit_preprune=False`, so one more choice hangs on the same switch. `sgt.rs` changed much (the adaptive radius) and still holds `grace_period` against the raw weight (`sgt.rs:1027`), gates on `total_w > 1.0` (`:721`, `:1049`) and tests on `F(1, total_w - 1)` (`:1094`).
- Evidence: weight `k` against `k` copies of the row, default `merit_preprune`: 10 against 22 leaves (regressor) under b3, 12 against 22 under b4. `merit_preprune=False`, mean-leaf regressor, weights times 0.001 and times 1,000: 1 and 484 leaves under b3, 1 and 446 under b4. `sched.py` under `merit_preprune=False`: first split at row 2,050, 200 and 50 at constant weights 0.1, 1 and 10, both builds.
- What is left: all of it.

<a id="leaf-01"></a>
### LEAF-01: stands

Filed as [LEAF-01](REVIEW-2026-12-11-EXTENSION.md#leaf-01): The default leaf interval goes null for central levels once a leaf has a few thousand rows

- Checked: run (`leaf/sk_collapse.py`, unchanged, both builds)
- What the finding said: the default leaf interval (`leaf_interval_kind="quantile"`) goes null for central levels once a leaf has a few thousand rows, because the leaf's sketch merges the buckets the levels read. What the owner changed: nothing; `leaf_linear.rs` and `ddsketch.rs` have no diff, and the builder's `leaf_relative_accuracy` and `leaf_max_bins` defaults are the same.
- Evidence: the two outputs are identical byte for byte (and identical to the three builds' tables at the extension): on one N(0,1) leaf of 200,000 rows the level 0.5 is emitted on 0.392 of the first 1,000 rows and on none after; 0.8 on 0.328 of rows 5,000 to 20,000 and on none after; on a t(3) leaf 0.9 is emitted on no row after 5,000 and 0.99 on none after 50,000. The adaptive radius cannot reach this script (one leaf).
- What is left: all of it.

<a id="leaf-02"></a>
### LEAF-02: stands

Filed as [LEAF-02](REVIEW-2026-12-11-EXTENSION.md#leaf-02): After a split, a leaf-model child's interval scale restarts from two residuals

- Checked: run (`leaf/nc_young.py 400`, `leaf/nc_young_pred.py 150 60`, unchanged, both builds)
- What the finding said: after a split, a leaf-model child's interval scale restarts from two residuals, so its first intervals under-cover badly. What the owner changed: nothing; `LeafLinear::inherit` (`leaf_linear.rs:1033`) and `residual_scale` have no diff; `leaf_scale_at` only moved (`hoeffding_tree_regressor.rs:751`).
- Evidence (400 streams that split at row 200 under both builds, nominal 0.90, standard error about 0.011 a cell; coverage of the row at index j in its new leaf):

  | j | adaptive leaves, b3 | b4 | mean leaves, b3 | b4 |
  |---|---|---|---|---|
  | 1 | 0.495 | 0.500 | 0.844 | 0.851 |
  | 2 | 0.487 | 0.481 | 0.861 | 0.863 |
  | 3 | 0.580 | 0.573 | 0.823 | 0.818 |
  | 5 | 0.736 | 0.738 | 0.849 | 0.856 |
  | 8 | 0.796 | 0.804 | 0.851 | 0.856 |

  At j = 3 the share of intervals under a quarter of the proper width is 0.125 (b3) and 0.124 (b4). The later over-cover is there too: 0.98, 0.99, 0.99 at j = 35, 40, 50 in the low-noise child under b3 and 0.98, 0.99, 1.00 under b4. The differences between the builds are inside the standard error; they come from the split's threshold, which the new radius moves slightly.
- What is left: all of it.

<a id="leaf-03"></a>
### LEAF-03: stands

Filed as [LEAF-03](REVIEW-2026-12-11-EXTENSION.md#leaf-03): An adaptive child predicts with its parent's model for about its first 25 rows

- Checked: run (`leaf/nc_young_pred.py 150 60`, unchanged, both builds)
- What the finding said: an adaptive child predicts with its parent's model for about its first 25 rows, because the children copy the parent's two faded errors. What the owner changed: nothing (`leaf_linear.rs` has no diff).
- Evidence: root-mean-square of `(y - pred) / sigma` in the low-noise child at j = 1, 5, 12, 20, 25, 30, 40, 50: 3.98, 4.00, 3.69, 4.01, 3.51, 2.58, 1.46, 1.03 under b3 and 3.94, 3.89, 3.75, 3.89, 3.32, 2.36, 1.23, 1.03 under b4, against 0.92 to 1.14 under mean leaves in both. Coverage of the child's first two rows at nominal 0.90: 0.27 and 0.23 (b3), 0.28 and 0.21 (b4).
- What is left: all of it.

<a id="leaf-04"></a>
### LEAF-04: stands

Filed as [LEAF-04](REVIEW-2026-12-11-EXTENSION.md#leaf-04): With weights, the interval covers a share of the weight, not of the rows

- Checked: run (`leaf/nc_weights.py`, unchanged, both builds)
- What the finding said: with unequal weights the conformal interval covers a share of the weight, not of the rows. What the owner changed: nothing; `normalized_conformal.rs` has no diff.
- Evidence: the script's part 3 (one leaf, inverse-variance weights 1 and 16, six seeds of 27,000 rows) prints the same lines under both builds: rows covered 0.5513, 0.6444, 0.7133, 0.9229 at nominal 0.80, 0.90, 0.95, 0.99; weight-weighted coverage 0.7994, 0.9001, 0.9501, 0.9909; rows of weight 1 covered 0.2694, 0.3537, 0.4442, 0.8456; with the weight column left out 0.7999, 0.8998, 0.9500, 0.9898 of rows.
- What is left: all of it.

<a id="leaf-05"></a>
### LEAF-05: stands

Filed as [LEAF-05](REVIEW-2026-12-11-EXTENSION.md#leaf-05): The two-part prior's fixed odds leave a penalty that still grows with the number of noise columns

- Checked: run (`leaf/nb_stream.py 5 1`, `leaf/nb_exact.py`, unchanged, both builds)
- What the finding said: the two-part prior's fixed odds (default 1) leave a penalty that grows with the number of noise columns. What the owner changed: nothing; `hoeffding_tree_classifier/nb_prior.rs` has no diff (`DEFAULT_NB_PRIOR_ODDS = 1.0` at `:43`). The classifier's new split test cannot reach these scripts (one leaf).
- Evidence: both outputs of `nb_stream.py` are identical byte for byte. Log loss at odds 1 over 0, 100, 300 and 1,000 noise columns: 0.1653, 0.1707, 0.1860, 0.2503; at odds 100: 0.1700, 0.1699, 0.1699, 0.1705; rare-class loss at odds 1: 2.376, 2.574, 2.938, 4.335 nats. `nb_exact.py` is identical too (the library's probabilities within 1.22e-15 of the exact model's).
- What is left: all of it.

<a id="leaf-06"></a>
### LEAF-06: stands

Filed as [LEAF-06](REVIEW-2026-12-11-EXTENSION.md#leaf-06): The score window costs O(W) per learned row, and with unequal weights two more passes per level per row

- Checked: read (`normalized_conformal.rs` has no diff); run for the window limit only (`leaf/nc_maxwindow.py`, both builds, output `nc_maxwindow_q.*`). The timing scripts (`nc_cost.py`, `nc_cost2.py`) were not rerun: the code they time is unchanged and the machine was too loaded for a timing to mean anything.
- What the finding said: the conformal score window costs O(W) per learned row, and with unequal weights two more passes per level per row. What the owner changed: nothing in the window. The regressor leaf grew by a few bytes (the adaptive radius's fields), so the largest window the default cap accepts moved slightly.
- Evidence: largest `leaf_conformal_window_rows` accepted at the default 256 KiB cap with 1, 5 and 50 features: 16,279, 15,895, 11,569 rows under b3; 16,279, 15,892, 11,541 under b4.
- What is left: all of it (by reading). The per-row figures of the extension stand as measured there, not remeasured.

<a id="leaf-07"></a>
### LEAF-07: stands

Filed as [LEAF-07](REVIEW-2026-12-11-EXTENSION.md#leaf-07): The window default is not tied to the level asked for

- Checked: read. `DEFAULT_LEAF_CONFORMAL_WINDOW_ROWS = 1000` (`normalized_conformal.rs:44`) and `min_window_for_coverage` have no diff; the builder's default is the same. `nc_rank_fp.py` is arithmetic on the window alone and does not run the library; `nc_drift.py` was not rerun (time).
- What the finding said: the window default is not tied to the level asked for (at 0.99 nine scores set the bound; at 0.999 the window's maximum does). What the owner changed: nothing.
- What is left: all of it.

<a id="leaf-08"></a>
### LEAF-08: stands

Filed as [LEAF-08](REVIEW-2026-12-11-EXTENSION.md#leaf-08): What the guarantee wording leaves out: one window for the whole tree, a scale that never forgets, and locality only across leaves

- Checked: run for point 4 (`leaf/wscale_pred.py`, `leaf/nc_weights.py` part 2, both builds); read for points 1 to 3 (the guide's conformal paragraph and the builder's docstring are unchanged in the diff; `nc_coverage.py` and `nc_drift.py` were not rerun, for time)
- What the finding said: the guarantee wording leaves out that locality is the tree's partition, that a split leaves the window's scores as they are, that the leaf scale never forgets, and that "scaling every weight by a constant moves no bound" holds under mean leaves only. What the owner changed: nothing in the text or the code.
- Evidence: every weight times 4, default (adaptive) leaves: 1,399 of 4,999 predictions move by more than 1e-9, 0.181 root-mean-square (b3); 1,362 of 4,999, 0.183 (b4). Under `leaf_prediction="model"`: 4,997 of 4,999 under both. Conformal bounds under mean leaves, weights times `k`: bit-equal at 4; within 3.8e-12 (b3) and 1.3e-11 (b4) at 1e6; the one-row tie at 1e-6 (a bound 13% wider on that row) under both.
- What is left: all of it.

<a id="amf-01"></a>
### AMF-01: stands

Filed as [AMF-01](REVIEW-2026-12-11-EXTENSION.md#amf-01): A forest that has stood at its cap for long barely gains from a larger cap: after the raise it is worse than a new forest started at the row of the raise, while the notice, the refusal and the how-to all say to raise the cap and go on

- Checked: run (`cap/raise_cap.py 10 20000 5000`, `cap/raise_fresh.py 10 20000 5000 5000`, unchanged, both builds)
- What the finding said: a forest that has stood at its cap for long barely gains from a larger cap and ends worse than a new forest started at the row of the raise, while the notice, the refusal and the how-to all say to raise the cap and go on. What the owner changed: nothing; `amf/regressor.rs`, `amf/classifier.rs` and the how-to have no diff, and the notice's words are the same.
- Evidence: the two builds print the same numbers to the last digit. 10 features, 256 KiB for 5,000 rows, then the default, 20,000 rows, three seeds, tail RMSE: stood then raised 0.7136, 0.6749, 0.6909; the default from row 1 0.4565, 0.4205, 0.4368; 256 KiB throughout 0.7347, 0.6928, 0.7126; a new forest started at the row of the raise 0.4523, 0.4899, 0.4560. Bytes held at the end by the raised forest 12,870,474, 12,659,466 and 12,831,050, where the forest free from row 1 added 44,710,400 over the same rows.
- What is left: all of it.

<a id="amf-02"></a>
### AMF-02: stands

Filed as [AMF-02](REVIEW-2026-12-11-EXTENSION.md#amf-02): One byte figure is the default for every width; it was set on the 10-feature curve, and at 2 features it buys nothing over 4 MiB for 16 times the bytes and about 3 times the time

- Checked: run (`cap/width.py 2 100000 268435456`, unchanged: b4 finished all three seeds; b3 was stopped after two, on a loaded machine, and its third seed is the extension's stored output), read (`amf.rs`, `amf/regressor.rs`, the builder and the how-to have no diff: the default is still 64 MiB at every width)
- What the finding said: one byte figure is the default for every width; at 2 features it buys nothing over 4 MiB for 16 times the bytes and about 3 times the time. What the owner changed: nothing.
- Evidence (2 features, 100,000 rows, tail RMSE by seed):

  | cap | b3 | b4 | bytes held (both) |
  |---|---|---|---|
  | 4 MiB | 0.1022, 0.1017, 0.1015 (third seed: stored) | 0.1022, 0.1017, 0.1015 | 4,194,038 |
  | default (64 MiB) | 0.1024, 0.1019, 0.1020 (stored) | 0.1024, 0.1019, 0.1020 | 67,108,594 |
  | never reached (256 MiB) | 0.1097, 0.1094, 0.1094 (stored) | 0.1097, 0.1094, 0.1094 | 192,000,758 |

  Time a row under b4 on this run: 41 to 73 microseconds at 4 MiB against 104 to 142 at the default, a ratio of 2 to 2.5 (the extension measured 18 to 28 against 65 to 88 under b3 on a quieter machine). The absolute times of the two builds were taken under different load and say nothing about the builds.
- What is left: all of it.

<a id="amf-03"></a>
### AMF-03: stands

Filed as [AMF-03](REVIEW-2026-12-11-EXTENSION.md#amf-03): The forests' default is not held to the bank's total: a written total below 64 MiB is accepted, the first long call learns past it, and the next call is refused where a cap of the total's share would have stopped cutting and gone on

- Checked: run (`cap/total_share.py`, `cap/total_chunk.py`, unchanged, both builds)
- What the finding said: the forests' unwritten 64 MiB default is not held to the bank's total, so a written total below it is accepted, one long call learns past it and the next call is refused. What the owner changed: nothing that reaches it (`bank/total.rs` gained a paragraph of comment; `amf.rs` has no diff).
- Evidence: identical lines under both builds apart from the build's name. `max_total_bytes = 32 MiB`, two groups of default forests: refused at 4,000 rows a group with 35,842,452 bytes held; with `max_state_bytes = 16,000,000` written the same bank runs all rows, holds 31,998,620 bytes and raises the two cap notices. One call of 24,000 rows: learned, 107,522,452 bytes against the 33,554,432 written.
- What is left: all of it.

<a id="amf-04"></a>
### AMF-04: stands

Filed as [AMF-04](REVIEW-2026-12-11-EXTENSION.md#amf-04): A forest at its 64 MiB holds 100 to 200 MB of real memory; the count leaves out 56 bytes of every node and the rounding of its two box allocations

- Checked: read. `AmfRegNode` and `amf_reg_node_bytes` (`amf/regressor.rs:149-153`: still `64 + 16k` counted for a node that takes 152 to 280 bytes) have no diff, and the bank's docstring still gives "1.1 to 2.2 times" (`python/rheon/polars/_bank.py:495`). `fill.py` and `groups.py` were not rerun: they measure resident memory, which on a machine shared with other work would not have been a measurement, and they take too long under this load.
- What the finding said: a forest at its 64 MiB holds 100 to 200 MB of real memory; the count leaves out 56 bytes of every node and the rounding of its two box allocations. What the owner changed: nothing in the forest. Related and new: `bank/total.rs:18-24` now records that the fixed part of a group (6 to 8 KB) is not counted, which is the small-group side ([MEM-01](#mem-01)) and does not touch a node's count.
- Evidence: the counted bytes are the same under both builds wherever a forest script ran (67,111,626 for a full default forest at 10 features in `raise_cap.py`).
- What is left: all of it (by reading; the resident figures are the extension's).

<a id="amf-05"></a>
### AMF-05: stands

Filed as [AMF-05](REVIEW-2026-12-11-EXTENSION.md#amf-05): A forest saved at its cap by the `52bab89` build raises the cap notice again after a load, because the restore shim is keyed on a schema number that did not change

- Checked: run (`cap/loadnotice.py` on the states the `52bab89` and `2e11f39` builds wrote at the extension, both builds)
- What the finding said: a forest saved at its cap by the `52bab89` build raises the cap notice again after a load, because the restore shim is keyed on a schema number that did not change. What the owner changed: nothing (`amf/regressor.rs:1166`, `amf/classifier.rs:1052`: still `if s.schema_version < 74`).
- Evidence: the two outputs are identical byte for byte. The `52bab89` state at a written 1 MiB cap: one notice on the first learned row after the load; the `2e11f39` state: none.
- What is left: all of it (development states only, as filed). It is the same number [KISH-02](#kish-02) turns on.

<a id="amf-06"></a>
### AMF-06: stands

Filed as [AMF-06](REVIEW-2026-12-11-EXTENSION.md#amf-06): Whether a forest is full cannot be read from a run: no output field, one warning a group with nothing to count them by, and three stale sentences around the cap

- Checked: run (`cap/notice.py`, unchanged, both builds), read
- What the finding said: whether a forest is full cannot be read from a run: no output field, one warning a group, a notice that counts bytes held against the cap for a forest that is full, and three stale sentences. What the owner changed: nothing on any of the four.
- Evidence: the two outputs differ in the build's name only. The notice still reads "the forest at 18512 of the 20000 bytes max_state_bytes allows" for a full forest. The stale sentences are where they were: `crates/rheon-polars/src/spec/amf.rs:39` and `:68` ("default 256 KB"), `crates/rheon-core/src/model.rs:1541-1544` ("past half of its cap" on a hook the forests raise at the cap), `bank/refusals.rs:464` ("Reduce n_estimators or set max_nodes", never printed by the load refusal).
- What is left: all of it.

### STC: what was read and run

Read at `2e0494b`: the changelog entries on the adaptive observer radius and on the classifier's split test (for what moved under the trees), the diff `2e11f39..2e0494b` of `crates/rheon-core/src/hoeffding_tree_regressor.rs` (the schedule, `check_kish_split`, the loader), `hoeffding_tree_regressor/qo.rs` (`kish_n`, the new `ObsKishGuard`), `hoeffding_tree_classifier.rs` (the schedule, `repeated_weights`, `restore`), `sgt.rs` (the weight reads only), `ensemble.rs` (the module text on resampling counts), `crates/rheon-polars/src/stream/state_cap.rs`, `bank/total.rs`, `bank/refusals.rs`. Files the findings cite that have **no diff** over the change: `leaf_linear.rs`, `normalized_conformal.rs`, `ddsketch.rs`, `hoeffding_tree_classifier/nb_prior.rs`, `hat/classifier.rs`, `arf/classifier.rs`, `amf.rs`, `amf/regressor.rs`, `amf/classifier.rs`, `crates/rheon-polars/src/spec/amf.rs`, `python/rheon/_spec_amf.py`, `docs/how-to/choose-a-forests-memory-cap.md`. `lib.rs`: `SCHEMA_VERSION` is still 74 (`lib.rs:1371`).

Run: every script named below, copied unchanged from the extension's three scratch folders into `kish/`, `leaf/` and `cap/` of this pass's scratch folder (copied, not run in place, because several write files beside themselves), each under b3 and b4; outputs are `<name>.b3.out` and `<name>.b4.out` beside the script. One helper was changed: `kish/kutil.py` got one more entry in its table of build names, so that the new build's files go to `states/2e0494b/` (unchanged, the script would have written into the new build's checkout). `runs.log` holds each run's exit code and seconds. The machine was shared with other work, so every time and every resident-memory figure below is noisy; no status rests on one.

Not reached or not possible: HAT, ARF, AMRules and SGT have no Python builder, so [KISH-05](#kish-05) and the core-only parts of [KISH-01](#kish-01) and [KISH-07](#kish-07) are read, as at the extension. Rust unit tests were not run.

What moved under these findings without touching their mechanism: the regressor tree's observer radius is adaptive by default (`radius=None`), so every regressor tree below differs between the builds (for example 12 leaves, then 14, on the `slip.py` stream); the classifier requires the null split on every attempt and tests class means by default, so its trees differ too (first split of pure noise at row 3,400 under b3, none before the signal under b4 in `decay.py`). To separate the two, three scripts were also run under b4 with the old values set (`old_defaults.py`, which sets `radius=0.25` and, on request, `split_test="hoeffding"` wherever a script leaves them unset, and runs the script unchanged): with `radius=0.25` the regressor's lines of `leafscale.py`, `slip.py` and `decay2.py` under b4 are identical to b3's, character for character (`kish/leafscale.r025.b4.out`, `kish/slip.old.b4.out`, `kish/decay2.r025.b4.out`), so for the regressor every difference between the builds in the Kish entries below is the new radius and nothing else. With `split_test="hoeffding"` the classifier's lines still differ from b3's ([STC-01](REVIEW-2026-12-11-UPDATE-2.md#stc-01)).

### STC: the change's own claims, tested

- "Passing an explicit positive float `radius` stays an absolute override (`radius=0.25` reproduces 2.1.0 to the bit)" (the adaptive-radius entry): `old_defaults.py` on `kish/leafscale.py`, `kish/slip.py`, `kish/decay2.py` under b4 against b3's stored outputs (regressor lines identical, mean, adaptive, perceptron and ridge leaves, constant and growing weights), and the 12 regressor states of `2e11f39` continued under b4 (bit for bit as b3's own run). Held, against `2e11f39`; no released 2.1.0 build was at hand.
- "`spec::pinned` pins `split_test` to `"hoeffding"` for schema ≤ 73 / 2.1.0 saved banks" (the classifier entry): the pin is applied (a `47f0246` state loads and runs), but the pinned test does not reproduce the older classifier: [STC-01](REVIEW-2026-12-11-UPDATE-2.md#stc-01). Held as worded; what a reader would take it to mean did not hold.
- "River mode (`merit_preprune=False`) is untouched" (the classifier entry): the four river-mode classifier states of `47f0246` and `2e11f39` continue under b4 bit for bit as both older builds' own runs, and `kish/sched.py`'s river-mode classifier lines have the same first-split rows under both builds. Held on these.
- The `ObsKishGuard`'s "remaining bit-identical to scanning on every row" (`hoeffding_tree_regressor/qo.rs:1001-1002`): with `radius=0.25` the regressor's outputs under b4, where the guard is active, equal b3's, where every row scanned, on the three scripts above (unit, constant non-dyadic, and exponentially growing weights). Held on these; not a proof.

### STC: checked and found sound

- Regressor states of `2e11f39` and `47f0246` under b4: 24 of 24 loaded. The 12 of `2e11f39` continue bit for bit as their writer's own run; for the 12 of `47f0246` every comparison line (rows differing from b3's run and from the writer's, largest difference, first row) is the same as when b3 loaded them.
- The leaf scripts that run one leaf (`sk_collapse.py`, `nb_stream.py`, `nb_exact.py`, `nc_weights.py` part 3) are identical between the builds, as they should be when neither the radius nor the split test can act.
- Every forest script that finished under both builds printed the same numbers to the last digit, consistent with no diff in the forest code.

### STC: leads not confirmed

- Not rerun, for time and load: `leaf/nc_cost.py`, `nc_cost2.py` (timings), `nc_drift.py`, `nc_coverage.py`, `cap/fill.py`, `cap/groups.py`, `cap/curve.py`, `cap/raise_dose.py`, `cap/clf.py`. The code each exercises has no diff, so the findings they support are marked from reading; their numbers are the extension's.
- `cap/width.py` reached two of its three seeds under b3 before it was stopped; b4 finished.
- The classifier lines of `kish/decay2.py` at `tau = 5000` moved from 4 leaves to 2 (error 0.076 to 0.073): the new split rule on a stream with slowly growing weights. Not followed; it belongs to the split area.
- Whether a state of the released 2.1.0 continues under `2e0494b` as under 2.1.0 could not be tested (no such build); the `47f0246` rows of [STC-01](REVIEW-2026-12-11-UPDATE-2.md#stc-01) are the nearest evidence.
- The earlier pass's own cross-checks of these findings (`lead_kish.py` and the files beside it, copied to `lead/`) were not rerun; each of the findings they checked was rerun here from its original script.

<a id="area-rest-1"></a>
## The findings the changelog does not name, first part (REST-1)

*26 entries. The area covers 26 findings of the review and of its first update that no changelog entry names.*

Items: [RUN-06](#run-06), [RUN-08](#run-08), [LIN-04](#lin-04) to [LIN-07](#lin-07), [STR-05](#str-05), [BANK-01](#bank-01), [BANK-02](#bank-02), [BANK-03](#bank-03), [BANK-05](#bank-05), [GAP2-02](#gap2-02),
[GAP2-04](#gap2-04), [GAP2-06](#gap2-06), [TIME-04](#time-04), [TS-03](#ts-03), [TS-04](#ts-04), [TS-05](#ts-05), [HSP-06](#hsp-06), [HSP-07](#hsp-07), [HSP-09](#hsp-09), [FAC-02](#fac-02), [FAC-03](#fac-03), [FAC-04](#fac-04),
[FAC-06](#fac-06), [FAC-07](#fac-07). None of the 26 ids appears in the lines the changelog gained (searched). Each
finding's own script was run under the build at `2e11f39` ("before") and the build at `2e0494b`
("after"); items with no script were read against `git diff 2e11f39 2e0494b` of the files they
cite. Checked on 2026-12-13.

Counts: fixed 4; fixed in part 4; stands, changed in size 1; cited code moved only 1; stands 16;
worse 0. The machine was shared (load average 5 to 37 on 4 cores through the pass), so times and
memory are given as ranges or ratios and no status rests on a difference in time or memory
between the two builds.

### REST-1: status table

"Before" is the build at `2e11f39`, "after" the build at `2e0494b`. The entries below are in the
order they were finished, not this order.

| id | status | checked | what decides it (before / after) |
|---|---|---|---|
| [RUN-06](#run-06) | stands | run | `dist="t"` costs 17 / 16 times the normal fit on 12 series that never start |
| [RUN-08](#run-08) | fixed | run, read | the forward window's text corrected; output the same 18 lines |
| [LIN-04](#lin-04) | stands | read | `tol` default still `1e-10`; `gramfit/cd.rs` not changed |
| [LIN-05](#lin-05) | stands | read | lasso `penalties` still absolute; no relative form |
| [LIN-06](#lin-06) | stands | read | `leverage_in` still substitutes from row 0 for each `i` |
| [LIN-07](#lin-07) | stands | read | the free block is still factorised afresh each iteration |
| [STR-05](#str-05) | fixed in part | run, read | guide now states both halves; rejections 0.047 to 0.115, the same digits |
| [BANK-01](#bank-01) | stands | run, read | busiest thread's share beside two narrow specs 0.57 / 0.56, as under `gram_threads=1` |
| [BANK-02](#bank-02) | cited code moved only | read | the two loops over the ridge grid are the same text 111 lines lower |
| [BANK-03](#bank-03) | stands | run, read | default chunk peaks at about twice `chunk_size=10000` (1,561 against 814 / 1,615 against 845 MiB) |
| [BANK-05](#bank-05) | stands | read | `fnv1a` and `session_hash` not changed |
| [GAP2-02](#gap2-02) | fixed in part | run, read | documented; one eager call still 4.45 / 4.72 s with no signal check |
| [GAP2-04](#gap2-04) | stands | run | 77 of 84 lines the same; 7 differ in byte counts only |
| [GAP2-06](#gap2-06) | fixed | run, read | docstring and how-to say which order is causal; outputs the same |
| [TIME-04](#time-04) | stands | read | KS read path not changed |
| [TS-03](#ts-03) | stands | read | the smoother still walks all `L` slots each observation |
| [TS-04](#ts-04) | stands | read | `P` still copied once a horizon; scratch vectors 5 / 8 |
| [TS-05](#ts-05) | fixed | read | `holt.rs` header now gives the damped slope the code computes |
| [HSP-06](#hsp-06) | stands | run, read | a row at 10,000 rows inside `B` costs 31 to 49 times a row at 10, on both |
| [HSP-07](#hsp-07) | stands | run | 0.4026 below the clock's resolution; overflowing `horizon_span` runs with 0 warnings, on both |
| [HSP-09](#hsp-09) | stands | run, read | rows form 685,918 / 686,180 bytes against the span form's 68,452 / 78,510 |
| [FAC-02](#fac-02) | stands, changed in size | run, read | slope on a white feature 0.06% / 0.04%; on a persistent one 3.44% / 2.16%, at a 5% level |
| [FAC-03](#fac-03) | fixed in part | run | `47f0246` states: refused / load; states of `52bab89` and `2e11f39`: load / refused |
| [FAC-04](#fac-04) | fixed in part | run, read | guide now says it; first `cusum` at row 6 / 9, early shift seen on 9.2% / 6.0% |
| [FAC-06](#fac-06) | stands | read | `breaks/read.rs` not changed |
| [FAC-07](#fac-07) | fixed | read, run | all five texts corrected; the runs behind them agree |

<a id="run-08"></a>
### RUN-08: fixed (the text; the operator is unchanged, as the finding accepted)

Filed as [RUN-08](REVIEW-2026-12-11.md#run-08): The forward `ewm_mean` at its default leaves out the row's own standing value

- Checked: run (`win03_held.py`, both builds) and read.
- The finding: the forward `ewm_mean` at the default `closed="right"` reads `(t, t + w]` and so
  leaves out the row's own standing value; that is a documented convention, but
  `python/rheon/polars/ops.py` called the forward operator "the mirror" of the backward one in
  two places. What changed: the docstrings no longer say "the mirror" and now state that the
  default window "leaves out the stretch from the row to the next one, where the row's own value
  stands", and that `closed="left"` or `"both"` keeps it (`python/rheon/polars/ops.py:59-62`, the
  table row, and `:641-645`, the `ewm_mean` text; `docs/WINDOWS.md` gained the same paragraph). Changelog
  entry: "Documents corrected after the review of 2026-12-11" (it names no id).
- Evidence: `run08_win03_held` is the same 18 lines, byte for byte, under both builds (stored
  `2e11f39` output against this pass's `2e0494b` run): "silent 55 s then a tick to 101: library
  ewm_mean 100.4703 ... path average 100.0000" on both. So no output moved and the text now says
  what the run shows.
- Left: nothing of the finding. The default itself (`closed="right"` for a forward window) is
  the recorded convention.

<a id="lin-04"></a>
### LIN-04: stands

Filed as [LIN-04](REVIEW-2026-12-11.md#lin-04): The lasso's default `tol = 1e-10` buys accuracy three to six orders below the coefficients' own standard error

- Checked: read.
- The finding: the lasso's default `tol = 1e-10` is three to six orders tighter than the
  coefficients' standard error warrants. `crates/rheon-core/src/gramfit/cd.rs` has an empty diff;
  `crates/rheon-core/src/lasso.rs` changed by 6 lines (how `select_half_life` is written to
  JSON). The builder's text still reads "``tol`` defaults to ``1e-10``"
  (`python/rheon/_spec.py:2881`). `tol` is not among the 36 defaults this change pins
  (`crates/rheon-polars/src/spec/pinned.rs:448-485`), so no default moved under it.
- Left: all of it.

<a id="lin-05"></a>
### LIN-05: stands

Filed as [LIN-05](REVIEW-2026-12-11.md#lin-05): Lasso penalties are absolute numbers in the target's units, so the same grid selects a different sparsity as volatility moves

- Checked: read.
- The finding: lasso `penalties` are absolute numbers in the target's units, with no relative
  form. `gramfit/cd.rs` empty diff; no `relative`, `lam_max` or `lambda_max` in `lasso.rs` or
  `cd.rs` (searched); the builder still takes `penalties: list[float]` with no default
  (`python/rheon/_spec.py:2801`). The relative ridge this change gives `ewridge`
  (`ridge = {"relative": 1e-6}`) has no counterpart for the lasso path.
- Left: all of it.

<a id="lin-06"></a>
### LIN-06: stands

Filed as [LIN-06](REVIEW-2026-12-11.md#lin-06): `rls` rebuilds `diag(A^-1)` with `k` full forward substitutions per row for DFBETAS, three times the work a triangular inverse needs

- Checked: read.
- The finding: `rls` rebuilds `diag(A^-1)` with `k` full forward substitutions (`k^3/2`
  multiply-adds) where starting each at row `i` needs `k^3/6`. `crates/rheon-core/src/rls.rs`
  gained 24 lines, all for the new `faded` field (the prior's share left in `A`, which the
  robust sandwich's bread reads). `leverage_in` (`rls.rs:840-861`) still walks `v[0..i]` for
  every `i` with no start index, and the two loops that feed it unit vectors are the same text
  (`rls.rs:1068-1072`, `:1105-1111`; 11 and 9 lines lower than at `2e11f39`).
- Left: all of it.

<a id="lin-07"></a>
### LIN-07: stands

Filed as [LIN-07](REVIEW-2026-12-11.md#lin-07): The active-set solver refactorises the free block from scratch at every iteration

- Checked: read.
- The finding: the active-set solver factorises the free block from scratch at every iteration.
  `crates/rheon-core/src/qp.rs` changed by 38 lines, all of them the stopping rules' scales (the
  answer to [LIN-01](#lin-01): tolerances relative to `max |c_i|` and the iterate, in place of `1 + |y|`).
  `solve_subproblem` still calls `cholesky_strict` on `H_FF` on each call (`qp.rs:1367`,
  `:1425`, `:1703`); no bordered or downdated factor was added.
- Left: all of it. The new scale-free tolerances do not change how many factorisations a solve
  takes at ordinary scales.

<a id="bank-02"></a>
### BANK-02: cited code moved only

Filed as [BANK-02](REVIEW-2026-12-11.md#bank-02): a ridge grid in `rheon.gram.solve_subsets` pools every subset's Grams again for each ridge value

- Checked: read.
- The finding: a ridge grid in `rheon.gram.solve_subsets` pools every subset's Grams again for
  each ridge value. `python/rheon/gram.py` changed by 177 lines, all inside `solve` and the two
  `_ridge_solves` helpers (hunks at old lines 1506 to 1917). The two loops the finding cites are
  the same text 111 lines lower: `job_grids = [fit_jobs(r) for r in ridges]` at `gram.py:3215`
  and `grids = [fit(r) for r in ridges]` at `:3240`. `crates/rheon-polars/src/gramfit.rs` and
  `crates/rheon-core/src/gramfit/merge.rs` have empty diffs; the native job still takes one
  value (`Ridge { ridge: f64, .. }`, `gramfit.rs:168`, `:263`).
- Left: all of it.

<a id="bank-05"></a>
### BANK-05: stands

Filed as [BANK-05](REVIEW-2026-12-11.md#bank-05): text group keys are hashed a byte at a time on every row

- Checked: read.
- The finding: text group keys are hashed a byte at a time (FNV-1a) on every row.
  `crates/rheon-polars/src/bank/groups.rs` has an empty diff. `bank.rs` changed by 138 lines
  elsewhere; `fnv1a` and `session_hash` are the same text at the same lines
  (`crates/rheon-polars/src/bank.rs:236-245`, `:263-268`).
- Left: all of it.

<a id="gap2-02"></a>
### GAP2-02: fixed in part (documented, by the finding's second remedy; the call still cannot be interrupted)

Filed as [GAP2-02](REVIEW-2026-12-11.md#gap2-02): One `fit_predict(DataFrame)` call cannot be interrupted, and an interrupt that arrives during it discards output the bank has already learned

- Checked: run (`gil_test.py`, `gil2.py`, both builds one after the other) and read.
- The finding: one `fit_predict(DataFrame)` call checks for no signal, so Ctrl-C waits for the
  whole frame, the bank learns every row, and the exception then replaces the frame. It offered
  two answers: check signals between runs of rows (the better one), or document that the eager
  call is atomic to Ctrl-C and that the `LazyFrame` path is the interruptible one. The owner
  took the second: `fit_predict`'s docstring now says the call "does not look for Ctrl-C while
  it runs", that the predictions are lost and the bank has moved on, that feeding the frame
  again is a step back on a clocked spec, and names `lf.rheon.fit_predict` and
  `fit_predict_batches` as the way to stop a long run (`python/rheon/polars/_bank.py:1385`, in the
  docs-correction commit). Changelog entry: "Documents corrected after the review of
  2026-12-11" ("an eager `fit_predict`'s atomicity under Ctrl-C").
- Evidence: `check_signals` still appears 0 times in the five files of the binding crate
  (counted at `2e0494b`). `gil_test.py`, `2e11f39` / `2e0494b` (load-dependent figures; the
  machine's load average was 14 to 22 during these runs): "DataFrame in one call: 4.45 s /
  4.72 s with no point at which a signal is checked; LazyFrame fed in batches: 15 batches,
  longest 0.34 s / 0.41 s between returns to Python"; during one native call of 5.55 s / 7.70 s
  the other thread ran at 63% / 59% of its speed alone. `gil2.py`: the same five lines but for
  the call's seconds (5.04 / 4.86). Return code 1 at the script's last step on both, as in every
  earlier pass (the script feeds the same rows twice and the bank refuses the step back).
- Left: the behaviour. What the text now says is what the run shows, so a user is no longer
  surprised; a signal check between runs of rows would still be the better answer, at the cost
  the finding gave.

<a id="gap2-04"></a>
### GAP2-04: stands

Filed as [GAP2-04](REVIEW-2026-12-11.md#gap2-04): Out-of-range and wrong-typed arguments at the Python boundary reach the user as raw conversion errors, or are quietly accepted

- Checked: run (`pyargs.py`).
- The finding: out-of-range and wrong-typed arguments at the Python boundary reach the user as
  raw conversion errors or are quietly accepted.
- Evidence: 84 lines under both builds; 77 are the same bytes. The 7 that differ are byte
  counts inside the same refusals: "would hold 1884 bytes" at `2e11f39` against "1914 bytes" at
  `2e0494b` (5 lines; a group's state grew by 30 bytes), and "256 a row" against "264 a row" in
  the two `max_held_rows` refusals. Every row of the finding's table is unchanged, among them
  "ACCEPT  check_lookahead(n=2.5) -> (2, 5)" and "ACCEPT  check_lookahead(n=True) -> (1, 5)".
- Left: all of it.

<a id="gap2-06"></a>
### GAP2-06: fixed (by the finding's first remedy, a paragraph in both places)

Filed as [GAP2-06](REVIEW-2026-12-11.md#gap2-06): Whether a merged trade may use a quote stamped at the same instant is set by listing order, and the guide does not say which order is the causal one

- Checked: run (`merge_test.py`, `bars_test.py`) and read.
- The finding: whether a merged trade may use a quote stamped at the same instant is set by the
  order the streams are listed in, and neither the docstring nor the how-to said which order is
  the causal one. What changed: `merge`'s docstring (`python/rheon/polars/stream.py:2172-2182`) now says
  that the listing order decides it, gives both orders with their `join_asof` equivalents, says
  that with coarse stamps a same-stamp quote is often the quote after the trade, and gives the
  two ways out ("list the stream that is read from after the stream that reads it, or filter on
  the age (`pl.col("bid_age") > 0`)"). `docs/how-to/merge-streams-by-the-clock.md` step 3 says
  the same in three sentences. Changelog entry: "Documents corrected after the review of
  2026-12-11" ("the order of tied streams in `merge`").
- Evidence: `gap2_merge_test` (42 lines) and `gap2_bars_test` (35 lines) are the same bytes
  under both builds, so the merge's order at a tie is what it was, and the text now says which
  order reads what.
- Left: nothing of the finding as filed. A named argument (`carry_ties`) was its optional
  second remedy and was not taken.

<a id="time-04"></a>
### TIME-04: stands

Filed as [TIME-04](REVIEW-2026-12-11.md#time-04): Each KS read copies and sorts both samples, O(W log W) per feature per row

- Checked: read.
- The finding: each KS read copies and sorts both samples, `O(W log W)` a feature a row.
  `crates/rheon-core/src/health_ks.rs` gained 5 lines, one accessor (`clock_span`); the read
  path is untouched.
- Left: all of it.

<a id="ts-03"></a>
### TS-03: stands (cited code moved)

Filed as [TS-03](REVIEW-2026-12-11.md#ts-03): the fixed-lag smoother walks all `L` slots on every observation; composing the slots' maps makes the cost independent of the lag

- Checked: read.
- The finding: the fixed-lag smoother walks all `L` slots on every observation where a
  two-stack composition of the slots' affine maps would make the cost independent of the lag.
  `crates/rheon-core/src/kalman/smooth.rs` changed by 579 lines in this change (the filter's
  discount form and the span form's repairs). The lag form's pass is the same design:
  `pass_one` at `smooth.rs:1096` (was `:775`), `pass` at `:1135`, and `smooth_observe_in` still
  runs `Smoother::pass(w, s.rings[pi].slots.iter().rev(), ..)` on each observation that
  completes a lag (`:1385`, was `:1036`). The module's own cost line is unchanged: "`O(L k²)` a
  target for the means and `O(L k³)` with the variances" (`smooth.rs:45-46`). No composite of
  slots is kept (searched for it).
- Left: all of it.

<a id="ts-04"></a>
### TS-04: stands

Filed as [TS-04](REVIEW-2026-12-11.md#ts-04): `kalman`'s horizon forecasts copy `P` once per horizon and allocate per target per row

- Checked: read.
- The finding: `kalman`'s horizon forecasts copy `P` once a horizon and allocate scratch a
  target a row. `crates/rheon-core/src/kalman/horizons.rs` changed by 128 lines (the horizon's
  variance now follows the filter's two forms: under `coef_half_life` the covariance is scaled
  slot by slot up to the prior's cap, under an explicit `q` it takes the Ornstein-Uhlenbeck
  noise). `let mut pt = p.to_vec();` is still the first statement inside the loop over horizons
  (`horizons.rs:223`), and the scratch a call allocates went from five `vec![..; k]` to eight
  (`sized_slots`, `q`, `phi`, `bar`, `g`, `v`, `diag`, `scale`, `horizons.rs:213-220`), with the
  full `O(k²)` quadratic form taken on the copy for each horizon (`:286-295`).
- Left: all of it, and the finding's formula needs one more case. Under an explicit `q` the
  aged covariance is still `P` plus a diagonal, so `zᵀPz` can be shared by every horizon as the
  finding says. Under the default discount form it is `S P S` with `S` diagonal, so the form is
  `(Sz)ᵀ P (Sz)`: still no copy of `P`, but one `O(k²)` product a horizon (derived from the new
  header, `horizons.rs:10-13`; not timed).

<a id="ts-05"></a>
### TS-05: fixed

Filed as [TS-05](REVIEW-2026-12-11.md#ts-05): `holt.rs`'s header gives the damped-trend update the code no longer uses

- Checked: read.
- The finding: `holt.rs`'s header gave the damped-trend update as
  `b' = h·(l' − l)/s + (1 − h)·φ^s·b`, the formula the code had replaced. The header now reads
  `b' = h·(l' − l)·φ^s/φ_s + (1 − h)·φ^s·b` and adds that the slope "is `(l' − l)/s` for an
  undamped trend, and for a damped one it is the carried trend `φ^s·b` when the row was forecast
  exactly" (`crates/rheon-core/src/holt.rs:109`, `:113-116`). That is the finding's proposed
  text. The code it describes is unchanged: `ri = decay(s, ..) / damped_steps(s)` under damping,
  `1 / s` otherwise, then `h * slope + (1 - h) * carried_b` (`holt/ets.rs:801-820`, no diff in
  that file). Changelog entry: "Documents corrected after the review of 2026-12-11" ("several
  formulas and ranges in comments (`holt`, ...)").
- Left: nothing.

<a id="hsp-07"></a>
### HSP-07: stands

Filed as [HSP-07](REVIEW-2026-12-11-UPDATE.md#hsp-07): A bandwidth below the clock's resolution makes the bucket form weigh every pair at 1, and a `horizon_span` whose double overflows is dropped without a word

- Checked: run (`small_checks.py` part 3, `boundaries.py`).
- The finding: a `robust_se_span` below the clock's resolution makes the bucket form weigh
  every pair at 1 (the grid index saturates), and a `horizon_span` whose double overflows is
  dropped without a word.
- Evidence, `2e11f39` / `2e0494b`. `small_checks.py` part 3 is the same seven lines:
  `se_coef_hac / se_coef_hc0` = 1.0000 at `robust_se_span` 1e-9 and 1e-14, and 0.4026 at 1e-16,
  1e-17, 1e-18 and 1e-300, the value at 1e300 ("every pair at weight 1": 0.4026) on both.
  `boundaries.py`, 40 lines: "horizon_span=1.7e308 (2H overflows)  runs; se_hac/se_hc0 None;
  cusum -0.7055; ... warnings 0" on both (the no-horizon cusum, no notice). 20 of its 40 lines
  differ, in two ways that are not the finding's: the state's size (for example 1,251 against
  1,444 bytes), and `cusum` wherever a horizon is read on a clock (−0.3762 against −0.3721 under
  `embargo=5`; −0.6591 against −0.6567 under `horizon_span=5`), which is the new default window
  (`hac_kernel="truncated"`, changelog entry "Under a declared horizon every long-run variance
  reads the overlap whole"). In part 1 of `small_checks.py` the unit-clock check of
  `horizon_span = H` against `robust_se_lags = 2H − 1` went from 2.2e-16 and 1.1e-16 to exactly 0
  at `H` = 4 and 8.
- Left: all of it. Both boundaries are still accepted silently.

<a id="fac-03"></a>
### FAC-03: fixed in part (fixed for the states it was filed on; the same refusal now meets states written by the two builds in between)

Filed as [FAC-03](REVIEW-2026-12-11-UPDATE.md#fac-03): A state saved at 47f0246 on a clocked spec with an `embargo` and `emit_breaks`, `emit_specification` or `emit_robust_se` is refused at 52bab89 as "damaged"

- Checked: run (`lab_state2.py load`, `lab_state.py load`, on states the `47f0246` build wrote,
  both builds; and `lab_state2.py save` under the builds at `52bab89` and `2e11f39`, then `load`
  under `2e11f39` and `2e0494b`).
- The finding: a state saved at `47f0246` on a clocked spec with an `embargo` and `emit_breaks`,
  `emit_specification` or `emit_robust_se` was refused as "damaged". What changed: the load now
  pins `horizon_span=0`, the meaning the file was saved under, and says so once (the first of
  the finding's two remedies). Changelog entry: "A state saved by 2.1.0 or earlier from a
  clocked spec with an `embargo` and the breaks, specification or robust-SE diagnostics loads
  again".
- Evidence, `lab_state2.py load`:

  | spec (saved by `47f0246`) | `2e11f39` | `2e0494b` |
  |---|---|---|
  | clock, `embargo`, `emit_breaks` | REFUSED: "it is damaged" | loads and runs |
  | clock, `embargo`, `emit_specification` | REFUSED | loads and runs |
  | clock, `embargo`, `emit_robust_se` | REFUSED | loads and runs |
  | clock, `embargo`, no diagnostics | loads and runs | loads and runs |
  | clock, `embargo`, `emit_breaks`, `horizon_rows=3` | loads and runs | loads and runs |
  | clock, no `embargo`, `emit_breaks` | loads and runs | loads and runs |

  `lab_state.py load`: the clocked state, refused at `2e11f39`, loads at `2e0494b` and reads
  `cusum`, `cusum_sq` and `break_wald` from the first row after the load.
- A note on reading `lab_state.py` under the new build: it compares the loaded bank with a bank
  of the same spec built fresh and never saved. At `2e11f39` the rows form's studentized
  residuals agreed to 0.00e+00; at `2e0494b` they differ by 7e-9 to 2e-7, and the clocked form's
  `cusum` by up to 1.06. That is not a fault of the load. The loaded bank keeps the three
  defaults its file was written under and says so in three notices (`ridge` at `1e-6` where a
  new bank takes `{"relative": 1e-6}`, `hac_kernel` at `"bartlett"` where a new bank takes
  `"truncated"`, `error_inflation_form` at `"in_sample"` where a new bank takes `"bound"`), and
  the clocked state keeps `horizon_span=0` where the fresh bank reads the embargo as its
  horizon. The script's comparison no longer isolates the restart; the files on saved states
  and on the clock test the continuation against the old build's own.
- The same script on states the two later builds wrote (`fac03_state2_b2saved_load`,
  `fac03_state2_b3saved_load`; the states are in `states_b2/` and `states_b3/`):

  | spec | saved by `52bab89`, loaded by `2e11f39` / `2e0494b` | saved by `2e11f39`, loaded by `2e11f39` / `2e0494b` |
  |---|---|---|
  | clock, `embargo`, `emit_breaks` | loads / REFUSED: "it is damaged" | loads / REFUSED |
  | clock, `embargo`, `emit_specification` | loads / REFUSED | loads / REFUSED |
  | clock, `embargo`, `emit_robust_se` | loads / REFUSED | loads / REFUSED |
  | clock, `embargo`, `emit_breaks`, `horizon_rows=3` | loads / REFUSED | loads / REFUSED |
  | clock, `embargo`, no diagnostics | loads / loads | loads / loads |
  | clock, no `embargo`, `emit_breaks` | loads / loads | loads / loads |

  So the answer covers the released layout (the entry's "2.1.0 or earlier") and not the layout
  the two unreleased builds wrote, where a horizon's reader is saved in a form `2e0494b` no
  longer reads. This is filed in this update as [LRV-02](REVIEW-2026-12-11-UPDATE-2.md#lrv-02) in the area on the long-run variance under a horizon, which has the cause; it is noted here because it is this finding's symptom ("it is
  damaged", on a file that is not) and this finding's own script shows it.
- Left: nothing for a state written by a release. For a state written by a build between
  `52bab89` and `2e11f39` (a user who installed from the repository in that window), the
  finding's symptom stands under another cause: see [LRV-02](REVIEW-2026-12-11-UPDATE-2.md#lrv-02).

<a id="fac-06"></a>
### FAC-06: stands

Filed as [FAC-06](REVIEW-2026-12-11-UPDATE.md#fac-06): The reads do more work than their own notes say: the Wald map takes an incomplete beta function at `k` of 1 and 2 where it has a closed form in `w`, and the factor is formed three times a row

- Checked: read.
- The finding: the Wald map takes an incomplete beta function at `k` of 1 and 2 where the tail
  has a closed form, and the group's factor is reduced three times a row.
  `crates/rheon-core/src/breaks/read.rs` has an empty diff: `f_upper` is still called first and
  the closed forms applied to its result (`read.rs:388-405`). `breaks/factor.rs` changed by 33
  lines (the header's range, and `pow2_ref`, which divides each group's weights by a power of
  two: the answer to [FAC-05](#fac-05)); `special.rs` changed by 54 (the far tails of `student_t_sf`).
  Neither touches the route the finding describes. Not timed, as before.
- Left: all of it.

<a id="str-05"></a>
### STR-05: fixed in part (both halves are now stated in the guide; the test's level is unchanged)

Filed as [STR-05](REVIEW-2026-12-11.md#str-05): `ljung_box`, `breusch_pagan` and `ramsey_reset` fold the raw residual although the guide says they consume the recursive residual; and under a finite memory with persistent features the residuals are autocorrelated by construction, so `ljung_box` rejects a correct model up to 12% of the time at a 5% level

- Checked: run (`str05_ljung.py`) and read.
- The finding had two halves. (a) `ljung_box`, `breusch_pagan` and `ramsey_reset` fold the raw
  residual although the guide said they consume the recursive residual. (b) Under a finite
  memory with persistent features the raw residuals are autocorrelated by construction, so
  `ljung_box` rejects a correct model on up to 12% of streams at a 5% level. What changed is the
  guide (`docs/DIAGNOSTICS.md:113-115`): it now says that CUSUM, CUSUM of squares and
  Jarque-Bera consume `v_t` and that "Ljung-Box, Breusch-Pagan and RESET consume the raw
  out-of-sample residual `resid` instead", and a new paragraph gives (b) with this finding's own
  rates (9.3% at `half_life=20`, 11.5% at 50, against 4.7% and 3.3% with independent features)
  and concludes that a trigger on persistent features under a short memory "is therefore weaker
  evidence than its level says". The code still folds `row.resid`
  (`crates/rheon-polars/src/checks.rs:1591-1593`).
- Evidence: `v2_str05_ljung` is the same 6 lines, byte for byte, under both builds: rejections at
  the 5% level 0.047, 0.093, 0.033, 0.115, 0.080 (mean `Q` 9.46, 10.82, 9.62, 11.60, 11.48). The
  default ridge moved from `1e-6` to `{"relative": 1e-6}` under this script and no printed digit
  moved.
- Left: (a) nothing. (b) the level itself: a user is now told, and the statistic still rejects a
  correct model on 8 to 12% of streams in the three persistent cells. The guide's sentence gives
  no corrected reading (no size the user can apply), so the remedy is a warning, not a fix.

<a id="run-06"></a>
### RUN-06: stands

Filed as [RUN-06](REVIEW-2026-12-11.md#run-06): A `garch(dist="t")` series that never starts costs about twenty times a normal one

- Checked: run (`vol02_garch_start.py t5 4100 <series> 31`, with and without `dist=t`, both
  builds one after the other).
- The finding: a `garch(dist="t")` series that never starts costs about twenty times a normal
  one while its start waits and retries. `crates/rheon-core/src/garch/fit.rs` gained 464 lines
  in this change, for the kurtosis scaling of the Gaussian start's gate (changelog entry
  "`garch` Gaussian QML start gates scale for innovation kurtosis", which says `dist="t"` is
  "bit-identical"); nothing in it is about the cost of a start that waits.
- Evidence (seconds inside the script; the machine's load average was 25 to 35, so read the
  ratio and not the digits):

  | run | `2e11f39` | `2e0494b` |
  |---|---|---|
  | 60 series, `dist=t` | stopped by the 240 s limit (return code 124) | stopped by hand after the `2e11f39` run timed out |
  | 60 series, normal | 14.4 s, started 1 of 60 | 14.5 s, started 0 of 60 |
  | 12 series, `dist=t` (`run06_garch_t_12`) | 44.7 s, started 0 of 12 | 48.5 s, started 0 of 12 |
  | 12 series, normal (`run06_garch_normal_12`) | 2.6 s, started 0 of 12 | 3.1 s, started 0 of 12 |

  So `dist=t` costs 17 times the normal fit at `2e11f39` and 16 times at `2e0494b` on the same
  12 series. The last pass, under less load, had 100.5 s against 4.7 s at 60 series (21 times).
  The 60-series runs were cut to 12 because the `dist=t` side passed the run limit on the loaded
  machine; same script, same seed, only the count changed.
- One output did move: with the normal distribution the one false start among the 60
  Student-t(5) series at `2e11f39` (first variance at row 2,048) is gone at `2e0494b`
  ("not_identified" on all 60). That is the new gate doing what its entry says, and is not this
  finding.
- Left: all of it.

<a id="fac-02"></a>
### FAC-02: stands, changed in size (more conservative under the new default window; now stated in the builder and the guide)

Filed as [FAC-02](REVIEW-2026-12-11-UPDATE.md#fac-02): `break_wald` scales every coefficient's variance by the intercept's factor; for a slope on a feature that does not persist, declaring the horizon takes the test from 5% to 0.06% and a slope break from 99.8% detected to 3.4%

- Checked: run (`lab_wald.py 50 5 500`, both builds; and under `2e0494b` with the old window
  written out through `olddef.py`).
- The finding: `break_wald` scales every coefficient's variance by the residuals' one long-run
  factor, so for a slope on a feature that does not persist, declaring the horizon takes the
  test far below its level and hides a slope break. What changed: nothing in the test's form.
  The entry "Under a declared horizon every long-run variance reads the overlap whole" says so
  in terms ("`break_wald` still scales every coefficient by the residuals' one factor, so it is
  conservative for a slope whose feature has little memory: the guide and the builder say so"),
  and the builder's text now advises "do not declare a horizon for a test of a slope break
  alone on such a feature" (`python/rheon/spec.py:1443-1447`). The default window under a
  horizon moved from Bartlett's to the truncated one, which reads a larger factor.
- Evidence, memory 50, a 5-row overlap, `horizon_rows=5`, 500 streams. Share of steady rows past
  `chi2(k)`'s 5% value with the horizon declared:

  | feature | k | `2e11f39` | `2e0494b` | horizon not declared (both builds) | slope's own factor |
  |---|---|---:|---:|---:|---:|
  | white | 1 (slope) | 0.06% | 0.04% | 7.24% | 1.00 |
  | white | 2 | 2.31% | 1.42% | 33.56% | 1.00 |
  | AR(1) 0.9 | 1 (slope) | 3.44% | 2.16% | 31.83% | 4.26 |
  | AR(1) 0.9 | 2 | 4.37% | 2.64% | 49.22% | 4.26 |

  A slope break of `d` on the white feature, share of streams past the 0.1% value within 4
  half-lives, horizon declared (`2e11f39` / `2e0494b`; not declared in brackets, the same on
  both): `d = 0.25`, `k = 1`: 0.0% / 0.0% (47.6%); `d = 0.5`, `k = 1`: 3.4% / 2.0% (99.8%);
  `d = 0.5`, `k = 2`: 4.8% / 3.6% (100%); `d = 1`, `k = 1`: 99.6% / 97.8% (100%); `d = 1`,
  `k = 2`: 96.8% / 91.8% (100%). The columns without a horizon are the same digits on both
  builds.
- Why it moved: the default window alone. The same script under `2e0494b` with
  `hac_kernel="bartlett"` written into the spec (`fac02_wald_oldhac.b4.out`) prints the stored
  `2e11f39` output again, every line but the one that names the build. The other two defaults
  that moved under this spec (`ridge`, `error_inflation_form`) change no printed digit here.
- Left: all of it, and one more cell than before. At `2e11f39` the persistent feature was the
  case the scalar suited (3.44% and 4.37% at a 5% level). At `2e0494b` it reads 2.16% and
  2.64%: the truncated window gives the residuals' factor at its full size, 5, while the slope's
  own is 4.26, so the test is now about half its level for the persistent feature too. The
  texts call the factor "near exact for persistent features"; on this stream it is not any
  more (`docs/DIAGNOSTICS.md:535` still says so). The file on the long-run variance under a
  horizon reports the same from its own runs (`break_wald` past the 5% value on 1.3 to 2.2% of
  rows). A factor for each tested coefficient's own score, as the finding proposed, is still the
  answer.

<a id="fac-04"></a>
### FAC-04: fixed in part (stated in the guide, with the earlier window's numbers; the early blindness stands and starts a little later)

Filed as [FAC-04](REVIEW-2026-12-11-UPDATE.md#fac-04): "No row-count gate" has an implicit one: for about `2L` rows the fields are present and never pass, and `nu` is three to four times below the young ratio's real degrees of freedom

- Checked: run (`lab_young.py`, `lab_early.py`, `lab_floor.py early`, both builds; and under
  `2e0494b` with the earlier defaults written out through `olddef.py`) and read.
- The finding: "no row-count gate" has an implicit one. For about `2L` rows the breaks' fields
  are present and never pass, because `nu` is 1 to 3 while the young ratio's real degrees of
  freedom are three to four times that. Its first remedy was to say so in numbers. What changed:
  the guide now does (`docs/DIAGNOSTICS.md:487`: "There is no count of rows below which the
  fields are null, but at `L` lags the factor needs a few bandwidths of rows before it has the
  degrees of freedom to pass anything", with the finding's own table for 4 and 20 lags, and "the
  `cusum` of the first `2L` rows of a stream or a group, and of the `2L` rows after a reset, is
  present but reads as no evidence"). Changelog entry: "Documents corrected after the review of
  2026-12-11". The code is unchanged: `nu = phi * n * n / (2.0 * q)`
  (`crates/rheon-core/src/breaks/factor.rs:393`, the same statement 27 lines lower), and
  `CHANGELOG.md:980-981` still reads "there is no row-count gate".
- Evidence, quiet streams at a memory of 20, `|cusum| > 1.96`, `2e11f39` / `2e0494b`:

  | rows | 4 lags | 20 lags |
  |---|---:|---:|
  | first row with a `cusum` | 6 / 9 | |
  | 5-10, share null | 20% / 80% | |
  | 10-20 | 0.91% / 0.35% | 0.00% / 0.00% |
  | 20-40 | 4.04% / 3.54% | 0.00% / 0.00% |
  | 40-60 | 4.92% / 4.85% | 0.72% / 0.55% |
  | 60-120 | 5.13% / 5.03% | 3.04% / 2.88% |
  | 120-240 | 4.99% / 4.92% | 4.21% / 4.20% |

  A shift `t0` rows into a stream, share of 400 streams past 3 within 100 rows and the median
  first row (`lab_early.py`), `2e11f39` / `2e0494b`: memory 200, 20 lags, `t0` 40, 2 sd: 9.2%,
  157 / 6.0%, 160; 5 sd: 1.0%, 176 / 0.2%, 194. 4 lags, `t0` 40, 2 sd: 99.8%, 26 / 99.5%, 27;
  5 sd: 100%, 17 / 100%, 19 (with no horizon the median went from 7 to 8). 64 lags, `t0` 100:
  0.0% and never on both. `lab_floor.py early` (the finding's second remedy tried on the
  library's own output) gives the same picture: with the floor a 5 sd shift at 20 lags passes
  on 11.2% of streams at `2e11f39` and 8.0% at `2e0494b`.
- Why the numbers moved (attributed by writing the earlier defaults into the spec under
  `2e0494b`): with `hac_kernel="bartlett"` alone the first row is still 9 and the null share
  80%, and the 20-lag shift reads 8.5%, 152 and 1.0%, 172; with
  `error_inflation_form="in_sample"` as well, every column of `lab_young.py` but `cusum_sq`
  equals the `2e11f39` output and `lab_early.py` is the stored `2e11f39` output but for the line
  naming the build (`fac04_young_oldhacform`, `fac04_early_oldhacridgeform`); `ridge=1e-6`
  changes nothing here. So the later first row (6 to 9) is the new noise gate of
  `error_inflation_form="bound"`, which withholds the first residuals, and the smaller early
  shares are the truncated window, which reads a larger factor from the same few rows.
- Left: the behaviour, as the finding expected (it recommended neither of its two code
  remedies). In the text: the guide's table is the `2e11f39` build's and under the defaults of
  `2e0494b` the 4-lag row for rows 10 to 20 is 0.35%, not 0.91%, and rows 20 to 40 3.54%, not
  4.04%; its sentence two lines down, "The fields are null only where ... on the first rows of
  a stream", now covers 9 rows where it covered 6. The conclusion the guide draws ("the first
  `2L` rows read as no evidence") holds on both.

<a id="fac-07"></a>
### FAC-07: fixed

Filed as [FAC-07](REVIEW-2026-12-11-UPDATE.md#fac-07): Five statements about the factor that the code or a run does not bear out

- Checked: read (all five texts); run (`lab_bigshift.py`, `lab_outlier.py`, `lab_misc.py`,
  `lab_size.py`, both builds and with the earlier defaults written out).
- The finding: five statements about the factor that the code or a run did not bear out. All
  five are corrected, in the docs-correction commit (changelog entry "Documents corrected after
  the review of 2026-12-11": "several formulas and ranges in comments"):
  1. The module header of `crates/rheon-core/src/breaks.rs` no longer describes the earlier
     estimator; it gives `f = (1 + 2 Be / Ge) / φ` (`breaks.rs:85`), the form the code has.
  2. The range reads `(0, (L + 1) / phi]` with the three values of `phi` and "24.1" in all four
     places (`CHANGELOG.md:976`, `crates/rheon-core/src/breaks/factor.rs:24`,
     `python/rheon/spec.py:1434`, `docs/DIAGNOSTICS.md:483`).
  3. `CHANGELOG.md:1004-1006` now says "A shift that stands at 1,000 spreads now holds `cusum`
     past 1.96 for the 180 rows after it ... (99.5% of 200 streams); a single row at 1,000
     spreads does not, and its weight after 180 rows is 2^-9".
  4. The builder's docstring has the level in the centring and the shipped sizes
     (`python/rheon/spec.py:1420-1451`).
  5. The changelog's table reads 6.1 for 200/4/2 "now" (`CHANGELOG.md:988-990`).
- Evidence that the corrected statements are the build's. Statement 3, `lab_bigshift.py`,
  `2e11f39` / `2e0494b`: share of 200 streams with `cusum > 1.96` on all 180 rows 0.995 / 0.995;
  median `cusum` over those rows 3.2066 / 3.1505, least 1.8526 / 1.8218; with the three earlier
  defaults written out the `2e0494b` output is the `2e11f39` output. Statement 5, `lab_size.py`
  at 200/4/2 under `2e0494b` with `hac_kernel="bartlett"`: 6.08% past 1.96, the same as
  `2e11f39` (`fac01_size_2004_oldhac`); the table's row is headed as the Bartlett form's, and
  the default window of `2e0494b` reads 4.82% in that cell (the next entry of the changelog
  gives the new sizes). `lab_outlier.py` and `lab_misc.py`: with the earlier defaults written
  out only `cusum_sq` differs from `2e11f39` (for example 5.681 against 3.391 on the row after
  the outlier), which is the new chi-square map of `cusum_sq` and has no keyword that restores
  the old form; `lab_misc.py` part (a) reads 100%, 0%, 0%, 0% on both.
- Left: nothing of the five. One of the new texts is already behind the code by one default:
  see [FAC-04](#fac-04) (the guide's young-factor table) and [FAC-02](#fac-02) (`docs/DIAGNOSTICS.md:535`).

<a id="hsp-06"></a>
### HSP-06: stands

Filed as [HSP-06](REVIEW-2026-12-11-UPDATE.md#hsp-06): The exact ring is walked twice a row, so a row costs in proportion to the rows inside `B`; the triangle's lag sum has an `O(d)` sliding form

- Checked: run (`timing3.py`, part A, two rounds a build, the builds one after the other) and
  read.
- The finding: on a clock the exact ring is walked twice a row (once to age every held score,
  once for the weights), so a row costs in proportion to the rows inside the bandwidth `B`, and
  each entry owns a heap vector. `crates/rheon-core/src/clock_kernel.rs` gained 192 lines in
  this change (a second lag sum for the new window, and the loader's checks). The walk is the
  same: `age` multiplies every entry's scores (`clock_kernel.rs:346-356`, now also a second lag
  sum, `lagged_w`), `weigh` walks the ring again (`:367-382`), and an entry is still
  `{ stamp, u: Vec<f64> }` (`:77-80`). No running sums `S0`, `S1` were added (searched).
- Evidence, microseconds a row at 10 and at 10,000 rows inside `B`, rounds 1 and 2 (load average
  10 to 20; read the ratio):

  | | `2e11f39` | `2e0494b` |
  |---|---|---|
  | `emit_breaks`, 10 rows in `B` | 12.76, 8.86 | 10.74, 8.91 |
  | `emit_breaks`, 10,000 rows in `B` | 592.10, 315.39 | 485.33, 271.86 |
  | `emit_specification`, 10 | 9.16, 4.54 | 8.91, 6.81 |
  | `emit_specification`, 10,000 | 451.59, 188.73 | 385.63, 291.78 |
  | state, `emit_breaks`, 10 / 10,000 rows in `B` (bytes) | 5,958 / 604,431 | 6,250 / 604,723 |

  At 10,000 rows inside `B` a row costs 31 to 49 times the row at 10 on both builds. The two
  builds' times cross between rounds, so no difference between them is claimed. The state is
  292 bytes larger at both sizes (not a function of the rows held).
- Left: all of it.

<a id="hsp-09"></a>
### HSP-09: stands

Filed as [HSP-09](REVIEW-2026-12-11-UPDATE.md#hsp-09): The rows form of `se_coef_hac` keeps a `d x d` matrix for each lag; the new bucket form shows the same estimate needs one

- Checked: run (`timing.py new`, the unit-clock rows, two rounds a build) and read.
- The finding: the rows form of `se_coef_hac` keeps a `d x d` matrix for each lag where the
  bucket form shows one is enough. `crates/rheon-core/src/sandwich.rs` gained 657 lines in this
  change (the bread's penalty, the truncated window, the loader). The rows form still holds
  `gammas: Vec<Vec<f64>>`, `lags` matrices of `d * d` (`sandwich.rs:532`, `:649`), updates each
  on every row (`:1284`) and weighs them at the read (`:1487`, `:1811`).
- Evidence, `2e11f39` / `2e0494b`. State in bytes (exact, the same in both rounds):

  | features, horizon | rows form | span (bucket) form | no robust SE |
  |---|---|---|---|
  | 8, 32 | 59,336 / 59,598 | 13,406 / 14,392 | |
  | 32, 5 | 140,298 / 140,560 | 68,454 / 78,512 | |
  | 32, 32 | 685,918 / 686,180 | 68,452 / 78,510 | 18,641 / 18,809 |

  The rows form is 262 bytes larger at each size and the span form 10,058 bytes larger at 32
  features (986 at 8), so the ratio at 32 features and a 32-row horizon went from 10.0 to 8.7.
  Microseconds a row at 32 features and a 32-row horizon, rounds 1 and 2: rows form 83.38, 47.37
  / 90.83, 44.14; span form 17.53, 8.60 / 29.99, 16.62. The rows form costs 2.7 to 5.5 times
  the span form's row on both. (The span form's row reads slower at `2e0494b` in both rounds and in
  one of two at a 5-row horizon, 17.12, 12.92 / 31.65, 13.65; on this machine that is a lead
  and not a result. Its growth in bytes is of the size of one more `d x d` sum, 8,192 bytes at
  32 features, which the truncated window's second lag sum would explain; the size was read,
  the cause was not traced.)
- Left: all of it.

<a id="bank-01"></a>
### BANK-01: stands

Filed as [BANK-01](REVIEW-2026-12-11.md#bank-01): `"auto"` Gram threads counts every task as equal, so one narrow spec beside a wide one takes the wide Gram's threads away

- Checked: read, and run (`bank01_gram.py`, one and two narrow specs beside a wide one, pool of
  4, no thread limit as the script needs the pool; one round a build).
- The finding: `"auto"` Gram threads counts every task as equal, so a narrow spec beside a wide
  one takes the wide Gram's threads away. `crates/rheon-polars/src/pool.rs` has an empty diff
  (`gram_share`, `pool.rs:117-123`: 1 once `2 * tasks > pool`), and the bank still calls it with
  the count of tasks (`crate::pool::gram_share(work.len(), ..)`,
  `crates/rheon-polars/src/bank.rs:1081`, 15 lines lower).
- Evidence: the share of the call's CPU time on its busiest thread (a count of work, steadier
  than wall time under load; load average 13 to 15), `2e11f39` / `2e0494b`, wide spec of 2,000
  features:

  | configuration | busiest thread's share |
  |---|---|
  | wide alone, auto | 0.36 / 0.39 |
  | wide beside 1 narrow, auto (rule gives 4) | 0.33 / 0.38 |
  | wide beside 2 narrow, auto (rule gives 1) | 0.57 / 0.56 |
  | wide beside 2 narrow, `gram_threads=1` | 0.55 / 0.58 |
  | wide beside 2 narrow, `gram_threads=4` | 0.37 / 0.37 |

  So beside two narrow specs the wide Gram runs as it does under `gram_threads=1`, on both
  builds. The wide spec's `pred_y` is identical to the bit in every configuration on both. Wall
  times are within the machine's noise (the ratio of the auto run to the `gram_threads=4` run
  beside two narrow specs read 1.40 at `2e11f39` and 0.94 at `2e0494b`, one round each) and are
  not used.
- Left: all of it.

<a id="bank-03"></a>
### BANK-03: stands

Filed as [BANK-03](REVIEW-2026-12-11.md#bank-03): the default chunk is 100,000 rows at every width, so memory in flight grows with the columns read while the cost it guards against does not

- Checked: read, and run (`bank03_run.py 500 bank <chunk>`, 500 columns, 2 threads, peak
  resident memory of the process; 11 rounds a build).
- The finding: the default chunk is 100,000 rows at every width, so the memory in flight grows
  with the columns read. `crates/rheon-polars/src/runner.rs` gained 139 lines in this change,
  none on the chunk: `pub const DEFAULT_CHUNK_SIZE: usize = 100_000;` (`runner.rs:433`, the same
  line).
- Evidence, peak resident memory in MiB, median of 11 rounds (range), `2e11f39` / `2e0494b`:

  | chunk | `2e11f39` | `2e0494b` |
  |---|---|---|
  | default (100,000 rows) | 1,561 (1,140 to 1,700) | 1,615 (1,323 to 1,701) |
  | `chunk_size=10000` | 814 (494 to 901) | 845 (607 to 927) |

  The default costs about twice the small chunk's peak on both builds. The spread between
  rounds (up to 560 MiB on one build at one setting) is larger than the difference between the
  builds; see "Leads not confirmed" for the order effect that looked like a rise.
- Left: all of it.

### REST-1: what was read and run

- Builds: the wheel at `2e11f39` and the wheel at `2e0494b`, both the development profile, on a
  shared 4-core machine. The build at `47f0246` was not run in this pass; the states it wrote
  in the last pass were copied into this pass's folder and read. The builds at `52bab89` and
  `2e11f39` were each run once more to write states (`lab_state2.py save`).
- Every earlier script was run unchanged from the folder it was written in, through `run.sh`
  (2 threads, a timeout, the load average logged in `runs.log`); the batches are
  `det_batch.sh` (outputs with no times), `alt_batch.sh` and `alt2_batch.sh` (timed scripts,
  the two builds one after the other), `time_batch.sh` (rounds) and `old_batch.sh` (the same
  scripts with earlier defaults written out). `cmp.sh` and `ndiff.py` compare a `.b4.out` with
  the stored or fresh `.b3.out`.
- One adaptation: `olddef.py <hac|ridge|form> <script>` runs an earlier script unchanged with
  the `ewridge` builder wrapped so that `hac_kernel="bartlett"` (only where a diagnostic reads
  the horizon, since the keyword is refused elsewhere), `ridge=1e-6` and
  `error_inflation_form="in_sample"` are written into each spec. It is what separates a default
  that moved from a form that moved in [FAC-02](#fac-02), [FAC-04](#fac-04) and [FAC-07](#fac-07).
- Run under both builds in this pass: [RUN-06](#run-06), [GAP2-02](#gap2-02), [BANK-01](#bank-01), [BANK-03](#bank-03), [HSP-06](#hsp-06), [HSP-09](#hsp-09),
  [FAC-03](#fac-03)'s states of the later builds. Run under `2e0494b` and compared with the stored
  `2e11f39` output (outputs with no time or memory in them): [RUN-08](#run-08), [STR-05](#str-05), [GAP2-04](#gap2-04), [GAP2-06](#gap2-06),
  [HSP-07](#hsp-07), [FAC-02](#fac-02), [FAC-03](#fac-03), [FAC-04](#fac-04), [FAC-07](#fac-07). Read only: [LIN-04](#lin-04) to [LIN-07](#lin-07), [BANK-02](#bank-02), [BANK-05](#bank-05),
  [TIME-04](#time-04), [TS-03](#ts-03), [TS-04](#ts-04), [TS-05](#ts-05), [FAC-06](#fac-06).
- Runs that did not end normally: `gil_test.py` returns 1 at its last step on both builds, as
  in every pass; the 60-series `dist=t` run passed the 240 s limit at `2e11f39` and its
  `2e0494b` twin was stopped by hand (both rerun at 12 series); two runs of `olddef.py` given
  by a relative path ended at once with return code 2 and were rerun by full path.
- Not done: [BANK-03](#bank-03) at 1,000 columns; `bank01_par.py`; a timing of [FAC-06](#fac-06), [TS-04](#ts-04) or [LIN-06](#lin-06) (the
  cited code is unchanged in each); the cause of the span form's 10,058 added bytes ([HSP-09](#hsp-09)).

### REST-1: the change's own claims, tested

- "Documents corrected after the review of 2026-12-11 ... No output moves." Held on the four
  scripts tied to its texts: `win03_held.py` (18 lines), `merge_test.py` (42), `bars_test.py`
  (35) and `str05_ljung.py` (6) print the same bytes under both builds.
- "A state saved by 2.1.0 or earlier from a clocked spec with an `embargo` and the breaks,
  specification or robust-SE diagnostics loads again." Held on the three states the `47f0246`
  build wrote (all three refused at `2e11f39`, all three load at `2e0494b`). It says nothing of
  states written by the two builds after that, and those are refused ([FAC-03](#fac-03) above).
- "`break_wald` still scales every coefficient by the residuals' one factor, so it is
  conservative for a slope whose feature has little memory" (in "Under a declared horizon every
  long-run variance reads the overlap whole"). Held: 0.04% at a 5% level on a white feature.
  It understates the case: on an AR(1) 0.9 feature the test reads 2.16% (one coefficient) and
  2.64% (two) under the new default, where it read 3.44% and 4.37% under Bartlett's window.
- The builder's sizes, "`|cusum| > 1.96` held 4.6-5.5% with no overlap and 4.5-5.0% under one
  (4.6-6.9% under Bartlett's window)" (`python/rheon/spec.py:1448-1450`). Measured with
  `lab_size.py` at `2e0494b`, 1,000 to 2,000 streams a cell: no overlap 4.51, 4.99, 4.49, 5.01
  (9/4/1, 20/4/1, 20/20/1, 50/10/1); under an overlap 5.01, 4.48, 4.55, 4.82, 4.35 (20/4/2,
  20/20/2, 50/10/5, 200/4/2, 200/20/10). Held to within 0.15 of a point at the low end of each
  range. Under `hac_kernel="bartlett"` 200/4/2 reads 6.08, inside the bracketed range.
- "`dist="t"`" unchanged by the Gaussian start's new gate (in "`garch` Gaussian QML start gates
  scale for innovation kurtosis"). The script prints the count of series that start: 0 of 12 on
  both builds. That is consistent with the claim and is not a bit-level test of it.

### REST-1: checked and found sound

- The pinning of the three `ewridge` defaults at load: a `47f0246` state loaded at `2e0494b`
  names `ridge`, `hac_kernel` and `error_inflation_form` in three notices and continues under
  the old values (`lab_state.py load`).
- Every output that moved between the two builds under [FAC-02](#fac-02), [FAC-04](#fac-04) and [FAC-07](#fac-07) was traced to
  a named default or a named form: with the three earlier defaults written out, `lab_wald.py`,
  `lab_early.py` and `lab_bigshift.py` print the `2e11f39` output again, and `lab_young.py`,
  `lab_outlier.py` and `lab_misc.py` differ only in `cusum_sq`, whose map this change replaced.
- `small_checks.py` part 1: on a unit clock `horizon_span = H` and `robust_se_lags = 2H − 1`
  now agree exactly (0.0 at `H` = 4 and 8; 2.2e-16 and 1.1e-16 before).
- The wide spec's predictions are the same bits under every `gram_threads` setting on both
  builds (`bank01_gram.py`).

### REST-1: leads not confirmed

- [BANK-03](#bank-03), a rise in peak memory at `2e0494b`. With the `2e11f39` run always first, the later
  build read higher in 12 of 14 pairs (7 rounds, two chunk settings). With the order reversed
  for 4 more rounds the earlier build read higher in 6 of 8. So it is the order of the runs on
  this machine and not the build.
- [HSP-09](#hsp-09), the span form's time: 17.53 and 8.60 microseconds a row at `2e11f39` against 29.99
  and 16.62 at `2e0494b` (32 features, 32-row horizon), but 17.12, 12.92 against 31.65, 13.65
  at a 5-row horizon. Two rounds on a loaded machine; the new window does keep a second lag
  sum, so a real cost is possible, and a quiet machine would settle it.
- [FAC-07](#fac-07), `lab_misc.py` part (b): `cusum_sq` past 1.96 on 7.6% and 5.8% of one stream's rows at
  `2e0494b` against 6.7% and 4.4% at `2e11f39`. One stream each; the sizes of the new
  `cusum_sq` map belong to the file that reviews it.
- [RUN-06](#run-06): the one false start in 60 heavy-tailed series under the normal distribution at
  `2e11f39` is gone at `2e0494b`. One series; consistent with the new gate and not measured
  further here.

### REST-1: no finding of its own

None of this area's own. Two things seen while rerunning are already filed in this update by the area on the long-run variance under a horizon and are not counted again: states written by the
builds at `52bab89` and `2e11f39` under a horizon are refused at `2e0494b` (its [LRV-02](REVIEW-2026-12-11-UPDATE-2.md#lrv-02); this area's [FAC-03](#fac-03) entry has the table from [FAC-03](#fac-03)'s own script), and `break_wald` under the new
default window is conservative for a persistent feature as well (this area's [FAC-02](#fac-02) entry).

<a id="area-rest-2"></a>
## The findings the changelog does not name, second part (REST-2)

*39 entries. The area covers 39 more that no changelog entry names: the review's, the first update's and the extension's caps.*

"b3" is the build at `2e11f39` (before), "b4" the build at `2e0494b` (after).
Script and output names are relative to this area's scratch folder, `scratch/u5-status-b/`; a name
that starts `../` is an earlier pass's script, run unchanged from where it lies. An output is
`<script>.b3.out` or `<script>.b4.out`.

### REST-2: status table

31 stand, 4 are fixed, 4 are fixed in part; none is worse.

| ID | Status at `2e0494b` | Checked | Deciding numbers or text, b3 against b4 |
|---|---|---|---|
| [GLM-04](#glm-04) | stands | read; run (`ring_cap.py time`) | the scan still takes one `exp2` a stored score; 104.8 and 109.5 ns a stored entry a row against 112.6 and 98.8 (under load) |
| [GLM-05](#glm-05) | fixed | read | the header's formula now matches the code |
| [REG-06](#reg-06) | stands | read | no change to the cited code |
| [TREE-11](#tree-11) | stands | read | no change to the cited code |
| [TREE-12](#tree-12) | stands | read | no change to the cited code |
| [TREE-13](#tree-13) | stands | read | `hat/classifier.rs` has no diff |
| [WIN-02](#win-02) | fixed | run, read | outputs the same bytes; the recipes now use `closed="left"` |
| [WIN-03](#win-03) | fixed in part | run, read | outputs the same bytes (default 100.977, recipe 100.023, under both); the guides now say so; no option added |
| [PY-03](#py-03) | stands | run | outputs the same bytes |
| [PY-04](#py-04) | stands | run | outputs the same bytes |
| [PY-05](#py-05) | stands | read | `corr.py:705` unchanged |
| [PY-09](#py-09) | stands | read | `_eval_compare.py:1628`, `:1700` unchanged |
| [PERF-01](#perf-01) | stands | run, read | default cadence unchanged; solve share at half-life 100, k = 50: 0.68 to 0.78 against 0.78 to 0.80 |
| [PERF-02](#perf-02) | stands | read | one `#[inline(always)]` added |
| [PERF-03](#perf-03) | stands | read | `ewridge.rs:6167` still folds every row; `held.rs` no diff |
| [PERF-04](#perf-04) | fixed in part | read; run cannot resolve it | a four-slot cache of the factor on `ftrl`, `ew_class`, `ew_cov`, `kalman`, the robust fits; none at the three cited sites |
| [PERF-05](#perf-05) | stands | read | two new counted cases, both on other paths |
| [PERF-06](#perf-06) | fixed in part | read | the how-to now states the cost and the setting; the pool is unchanged |
| [CEN-04](#cen-04) | stands | run, read | `inf` against `1e15`: 2.5 / 5.1 / 11.3 times against 3.1 / 5.6 / 10.0 times |
| [CEN-05](#cen-05) | stands | read | the literals are unchanged; four more copies |
| [SSP-02](#ssp-02) | stands | read, run | the walk is unchanged; k = 3 with standard errors at D = 1,600: 157 to 186 against 163 to 200 microseconds a row |
| [SSP-05](#ssp-05) | fixed | run (adapted copy) | variance ratio at a gap of one half-life: 0.938 against 0.691 (the documented rule gives 0.667) |
| [SSP-08](#ssp-08) | fixed | run, read | outputs the same bytes; the builders now say which clock `D` counts |
| [MEM-01](#mem-01) | fixed in part | run, read | resident 5.4 against 5.5 times the count (`ewridge`), 25.6 against 25.1 (`seqtest`); the three texts now say so |
| [MEM-02](#mem-02) | stands | read | `scripts/budgets.py` has no diff |
| [MEM-03](#mem-03) | stands | read | `tests/test_scaling.py` has no diff |
| [CAP-01](#cap-01) | stands | run | edited state files abort or panic the same way |
| [CAP-02](#cap-02) | stands | run | 93 cases, same outcomes |
| [CAP-03](#cap-03) | stands | run | peak 4.0 against 3.7 times the count (`half_space_trees`), 5.9 against 5.9 (`hmm`) |
| [CAP-04](#cap-04) | stands | run | the same abort on 17,179,869,168 bytes |
| [CAP-05](#cap-05) | stands | run | the same refusals |
| [CAP-06](#cap-06) | stands | run | `hmm` at 2,048 components: 96.0 against 97.6 ms a row |
| [CAP-07](#cap-07) | stands | run | microseconds a row at three warm-up sizes: 18.4 / 28.6 / 42.9 against 18.4 / 26.1 / 43.1 |
| [LIM-01](#lim-01) | stands | run | 60 lines of four scripts, 0 differ |
| [LIM-02](#lim-02) | stands | run | rings of 1,921,280 bytes counted as 16,060 against 16,260 |
| [LIM-03](#lim-03) | stands | run | 20.4 against 21.0 times the total in one chunk; 2.8 against 2.8 in chunks of 50 |
| [LIM-04](#lim-04) | stands | run | the refusals' texts are the same |
| [LIM-05](#lim-05) | stands | run | peak 5.7 times the counted state under both |
| [LIM-06](#lim-06) | stands | run | lines the same apart from times |

<a id="glm-04"></a>
### GLM-04: stands

Filed as [GLM-04](REVIEW-2026-12-11.md#glm-04): the conformal p-value scans its whole window with one `exp2` per stored score per row

- Checked: read (the scan); run (`caps-bank/ring_cap.py time`, both builds, back to back under a
  load of 31 to 33; both runs were stopped at 170 seconds, after the first two window
  sizes)
- What the finding said: the conformal p-value walks its whole window on every scored row and
  takes one `exp2` for each stored score, where one factor a row would do. What the owner changed:
  nothing in the scan. `crates/rheon-core/src/conformal_variants.rs` gained 13 lines and lost 2
  between the commits: the header's formula ([GLM-05](#glm-05)) and a reader of the clock window's span
  (`:624-630`).
- Evidence: `p_value_at` at `conformal_variants.rs:729-771` still runs `for e in &self.entries`,
  tests each entry for expiry and computes `e.weight * decay.factor(age)` (`:745-751`);
  `Decay::factor` is still one `exp2` a call (`clock.rs:79-98`; the file's one change is a new
  `decays()` reader at `:58-65`). A full-ring row costs, a stored entry: window 2,000, 104.8 ns
  (b3) and 112.6 ns (b4); window 20,000, 109.5 and 98.8 (`caps-bank/ring_cap.time.b3.out`,
  `.b4.out`; last pass's quieter b3 run gave 46.9 to 58.5). Linear in the window under both.
- What is left: all of it.

<a id="glm-05"></a>
### GLM-05: fixed

Filed as [GLM-05](REVIEW-2026-12-11.md#glm-05): two records state a formula or a figure the code no longer has

- Checked: read
- What the finding said: the header of the conformal module gave the p-value with `+ 1` where the
  code uses the test row's weight, and the isotonic design record said the cap holds "about 8,000"
  points where 40 bytes a point gives 6,553. What the owner changed: both texts, in the commit
  the changelog files under **Documents corrected after the review of 2026-12-11** (the entry
  names "the conformal p-value" among "several formulas and ranges in comments", not the id).
- Evidence: `conformal_variants.rs:35` now reads `p_t = (Σ ω 1{a_i ≥ a_t} + w_t) / (Σ ω + w_t)`
  and `:38-41` says what `w_t` is for a weightless row, which is what `:763-770` computes.
  `docs/records/ISOTONIC-DESIGN.md:154` now reads "about 6,553 distinct scores at 256 KB, 40 bytes
  a point" and `:175` "10 us at 6,000 values, near the cap's 6,553". `isotonic.rs:99` is still
  `ISOTONIC_POINT_BYTES: u64 = 40`, and 262,144 / 40 = 6,553 (computed).
- What is left: nothing.

<a id="reg-06"></a>
### REG-06: stands

Filed as [REG-06](REVIEW-2026-12-11.md#reg-06): `gmm` allocates and refactorises on every row

- Checked: read
- What the finding said: `gmm` allocates four buffers and factorises every component's
  covariance on every row. What the owner changed: `cluster/gmm.rs` gained 294 lines and lost 59
  for `reg_covar="scale"` ([REG-05](#reg-05)'s answer); the per-row read was not reworked.
- Evidence: at `2e0494b` the four `vec!` are at `cluster/gmm.rs:851-854` (were `:764-767` at the
  review's commit) and `SpdFactor::of(&m, k)` for each component is at `:887`. The file's one
  `serde(skip)` field (`:424`) is not a scratch for this read.
- What is left: all of it.

<a id="tree-11"></a>
### TREE-11: stands

Filed as [TREE-11](REVIEW-2026-12-11.md#tree-11): Online boosting's vote weight has no finite-sample term, and mixes SAMME's vote with M1's bound and reweighting (core-only)

- Checked: read (core-only: no Python builder reaches the boosted ensemble)
- What the finding said: a boosted member's vote is the log odds of its running error with a
  floor of 1e-12 and no sample-size term, and mixes SAMME's vote with M1's bound. What the owner
  changed: `ensemble/boosting.rs` gained 192 lines and lost 29 (the pool calibrator of [TREE-06](#tree-06) and
  [TREE-07](#tree-07)'s answers), not the vote.
- Evidence: `MIN_VOTE_EPS = 1e-12` at `ensemble/boosting.rs:28`, `error_bound: 0.5` at `:81`,
  `eps.max(MIN_VOTE_EPS)` at `:428`.
- What is left: all of it.

<a id="tree-12"></a>
### TREE-12: stands

Filed as [TREE-12](REVIEW-2026-12-11.md#tree-12): SGT's split test is described as one-sided but runs at a two-sided level, on the weight sum (core-only)

- Checked: read (core-only)
- What the finding said: the split test of `sgt` is described as one-sided but its level is the
  two-sided one, and its degrees of freedom are the raw weight sum. What the owner changed:
  `sgt.rs` gained 478 lines and lost 71, none of them in the test's level or its count.
- Evidence: the header still says "exact one-sided `F_{1, W - 1}` survival probability"
  (`sgt.rs:30`) and the call is `f_sf(f_stat, 1.0, total_w - 1.0)` (`:1094`, was `:725`). No Kish
  count appears in the file (`grep -n kish`: none).
- What is left: all of it.

<a id="tree-13"></a>
### TREE-13: stands

Filed as [TREE-13](REVIEW-2026-12-11.md#tree-13): Per-row heap allocations in HAT and the bagging step (core-only)

- Checked: read (core-only)
- What the finding said: the adaptive tree and the bagging step allocate small vectors on every
  row. What the owner changed: `hat/classifier.rs` has no difference between the commits;
  `ensemble/bagging.rs` gained 178 lines and lost 29 elsewhere.
- Evidence: `let mut probs = vec![0.0; nc];` at `hat/classifier.rs:1030` and `:1411` (same lines
  as at `2e11f39`); in `ensemble/bagging.rs`, `oos_preds = Vec::new()` at `:691` and `:1333`,
  `y_clean = Vec::with_capacity(nt)` at `:1357`, a fresh `Step::default()` a row at `:743`,
  `:561`, `:1243`.
- What is left: all of it.

<a id="win-02"></a>
### WIN-02: fixed

Filed as [WIN-02](REVIEW-2026-12-11.md#win-02): the documented z-score recipe includes each row in its own mean and spread, so its size is capped and it collapses for a row that arrives after a pause

- Checked: run (`win02_zscore.py`, `win_lab_confirm_asleft.py`, both builds) and read
- What the finding said: the documented z-score recipe, `(x - ewm_mean(x)) / ewm_std(x)`, has the
  row in its own mean and spread, which caps the score a far-out row can read. What the owner
  changed: the recipe, in both places the finding cites and in the how-to's example
  (**Documents corrected after the review of 2026-12-11**: "the z-score recipes use
  `closed="left"`"). The module guide in `python/rheon/polars/ops.py` now writes
  `(x - ewm_mean(x, closed="left")) / ewm_std(x, closed="left")` and gives the finding's own
  number (a 10-unit row after 299 s reads 2.7 at the default and about 10 with `closed="left"`);
  `docs/how-to/scale-a-feature-by-its-spread.md` step 1 and its code use `closed="left"`.
- Evidence: the operators did not move, as the entry says ("No output moves"): both scripts'
  outputs are identical byte for byte under b3 and b4 (`WIN-02.win02_zscore.b3.out` and `.b4.out`,
  `WIN-01-02.win_lab_confirm_asleft.*`). They show the recipe now documented reading 5.00 / 10.00 /
  30.00 for rows placed 5 / 10 / 30 spreads out, and the old recipe 5.45 after a 60 s pause and
  2.72 after 299 s. A search of the docs for a z-score written with `ewm_std(` and no
  `closed="left"` finds none (the three remaining uses of `ewm_std` without it are not z-scores:
  a spread column, the comparison with Polars, a robust-scale example).
- What is left: nothing of the finding. The how-to's validation table was recomputed under the
  new recipe (`z_x0` 1.76 where it read 1.81); not rerun here.

<a id="win-03"></a>
### WIN-03: fixed in part

Filed as [WIN-03](REVIEW-2026-12-11.md#win-03): looking back, `ewm_mean` gives a row's value the time before its stamp; for a value that stands until the next row (a quote, a position, a state) that is not the path's time average, and it disagrees with the library's own forward operator

- Checked: run (`win03_held.py`, both builds) and read
- What the finding said: looking back, `ewm_mean` weighs a value by the interval before its row,
  which for a quote is not the path's average, and the guide described it as a time-weighted mid
  and as the mirror of the forward operator. It proposed a `hold="previous"` option and, until
  then, to say which quantity the operator is and give the recipe. What the owner changed: the
  text (**Documents corrected after the review of 2026-12-11**). `docs/WINDOWS.md` no longer says
  "time-weighted mid-price", states that "the backward operator credits each value with the
  interval before its row, which is not how a quote stands", gives the recipe
  `ewm_mean(x - increment(x))`, and states that the forward window at `closed="right"` leaves out
  the row's own stretch; the `ewm_mean` docstring says the same with the finding's numbers.
- Evidence: `WIN-03.win03_held.b3.out` and `.b4.out` are identical byte for byte. The numbers the
  new text quotes are the run's: default `ewm_mean` 100.977, the previous-value recipe 100.023
  (the path's decayed average, 100.0230 by hand), forward at the default 100.023 and at
  `closed="left"` 100.0116. On the Brownian case the recipe is within 3.4e-10 of the path's
  average at every tick rate.
- What is left: the operator itself. No `hold="previous"` (or other named form) was added, so the
  path average of a held value is still a recipe the user must know to write, and at their
  defaults the backward and forward `ewm_mean` still read one path 0.954 apart on the 1-point
  flicker. That is the recorded convention; the documents now state it.

<a id="py-03"></a>
### PY-03: stands

Filed as [PY-03](REVIEW-2026-12-11.md#py-03): `metrics`, `from_sums` and `compare_specs` report `ic`, `r2` and `hit_rate` with a row count and no standard error; with a forward target and a persistent prediction the count overstates the evidence by 1.5 to 3.8 times

- Checked: run (`py03_ic.py`, both builds)
- What the finding said: `rp.eval.metrics` gives `ic` with no standard error, and under an
  overlapping target the naive `1/sqrt(n)` is far too small. What the owner changed: nothing here
  (the fixed-b work of this change is in `diebold_mariano`, `clark_west` and `giacomini_white`).
- Evidence: `PY-03.py03_ic.b3.out` and `.b4.out` identical byte for byte: columns `slot, target,
  g, n, r2, ic, hit_rate, mse, rmse`; sd(ic) x sqrt(n) = 0.98 / 1.46 / 2.10 / 1.66 / 3.76 over the
  five cases under both builds.
- What is left: all of it.

<a id="py-04"></a>
### PY-04: stands

Filed as [PY-04](REVIEW-2026-12-11.md#py-04): `interval_metrics`' `ssc` is a minimum over bins, so an exactly calibrated 90% interval reads 0.82 at the defaults, with nothing to compare it with

- Checked: run (`py04_ssc.py`, both builds)
- What the finding said: `interval_metrics`' `ssc` is a minimum over bins and reads 0.82 for an
  exactly calibrated 90% interval at 30 rows, with no reference value beside it. What the owner
  changed: nothing here.
- Evidence: `PY-04.py04_ssc.b3.out` and `.b4.out` identical byte for byte: mean `ssc` 0.8203 at
  3 bins and n = 30, 0.5984 at 10 bins, under both builds.
- What is left: all of it.

<a id="py-05"></a>
### PY-05: stands

Filed as [PY-05](REVIEW-2026-12-11.md#py-05): `corr.shrink` builds `(T, k, k)` arrays for the Ledoit-Wolf moments; the same numbers come from `k × k` matrix products

- Checked: read
- What the finding said: `corr.shrink` builds `(T, k, k)` arrays for the Ledoit-Wolf moments.
  What the owner changed: `python/rheon/corr.py` gained 78 lines and lost 28 for `nearest`
  ([CEN-03](#cen-03), [PY-06](#py-06)), not for `shrink`.
- Evidence: `prod = d[:, :, None] * d[:, None, :]  # (T, k, k)` at `python/rheon/corr.py:705`.
- What is left: all of it.

<a id="py-09"></a>
### PY-09: stands

Filed as [PY-09](REVIEW-2026-12-11.md#py-09): `mean_seqtest`'s betting path runs one Python iteration per row

- Checked: read
- What the finding said: `mean_seqtest`'s betting path runs one Python iteration a row. What the
  owner changed: `_eval_compare.py` gained 685 lines for the fixed-b tests; the loop moved.
- Evidence: `for i in range(n_rows):` at `python/rheon/polars/_eval_compare.py:1628` and `:1700`.
- What is left: all of it.

<a id="perf-01"></a>
### PERF-01: stands

Filed as [PERF-01](REVIEW-2026-12-11.md#perf-01): The default solve cadence fixes staleness and lets the solve's share of a row grow without bound; at half-life 100 the solve is 60 to 77% of the row on the test build

- Checked: run (`perf01_cpu.py 1`, three times a build in `timing_batch.sh`, under load); read
  (the default cadence)
- What the finding said: the default solve cadence fixes staleness and lets the solve's share of
  a row grow without bound; at half-life 100 the solve is 60 to 77% of a row. What the owner
  changed: nothing in the cadence. `DEFAULT_SOLVE_SHARE` is `LN_2 / 50` at both commits
  (`crates/rheon-core/src/lib.rs:1377`, was `:1354`), and `solve_every_default` and
  `solve_share_default` (`crates/rheon-polars/src/spec.rs:3669-3686`) read as before. The entry
  **"The bound noise gate and the deflated `sigma` cost `ewridge` about 14 to 18 ns a row at one
  target ..."** adds to the part of a row that is not the solve.
- Evidence, the solve's share of a default row at half-life 100 from CPU time, three runs a
  build (`timing/PERF-01.perf01_cpu.<build>.r<n>.out`, taken under load 12 to 16):

  | k | b3 | b4 |
  |---|---|---|
  | 5 | 0.41, 0.47, 0.38 | 0.44, 0.63, 0.20 |
  | 20 | 0.59, 0.62, 0.27 | 0.61, 0.55, 0.62 |
  | 50 | 0.68, 0.78, 0.76 | 0.79, 0.78, 0.80 |

  One solve at k = 50 (every-row minus sparse): 11.2 to 14.2 microseconds under b3, 11.7 to 12.1
  under b4. The quiet run (`timing-quiet/`, load average about 1) gives, in the same order:
  k = 5: 0.37, 0.44, 0.40 against 0.39, 0.40, 0.52; k = 20: 0.61, 0.61, 0.60 against 0.61, 0.63,
  0.59; k = 50: 0.77, 0.78, 0.72 against 0.77, 0.78, 0.78; a default row at k = 50 costs 5,924
  to 6,106 ns under b3 and 5,795 to 6,229 under b4.
- What is left: all of it. The label does not wait on an idle rerun: the cadence is unchanged
  and the quiet run agrees.

<a id="perf-02"></a>
### PERF-02: stands

Filed as [PERF-02](REVIEW-2026-12-11.md#perf-02): Under the default `target_gaps = "own_rows"`, each target recomputes the Gram's deviations and re-accumulates the Gram's feature mean on every row

- Checked: read (the diff of `gaps.rs`)
- What the finding said: under the default `target_gaps = "own_rows"` each target recomputes the
  Gram's deviations and re-accumulates the Gram's feature mean on every row. What the owner
  changed: one line, `#[inline(always)]` on `Cross::learn` (`crates/rheon-core/src/gaps.rs:197`).
- Evidence: the diff of `gaps.rs` between the commits is that one attribute; the per-target
  recomputation is the same text. Last pass's timing script for this item (`measure.py
  targets`) ends at once with the same error under every build since, so there is no run.
- What is left: all of it. Whether the inlining moved the cost of the path is a number only an
  idle machine and the crate's own benchmark can give; neither was open to me.

<a id="perf-03"></a>
### PERF-03: stands

Filed as [PERF-03](REVIEW-2026-12-11.md#perf-03): The stream brings the whole triangle up to date on every row though nothing reads it between solves; the bit-identical held steps already in the tree are used only by the robust refit

- Checked: read
- What the finding said: the stream brings the whole triangle up to date on every row though
  nothing reads it between solves; the bit-identical held steps are used only by the robust
  refit. What the owner changed: nothing in this.
- Evidence: `crates/rheon-core/src/ewridge.rs:6167` still calls `self.acc.learn(z, y, lam,
  weight, gaps)` on every row; `ewcov/held.rs` has no diff; `HeldSteps` is named in `ewcov.rs`,
  `ewcov/held.rs` and `robust.rs` only, as before. `ewridge.rs` changed a great deal elsewhere
  (+425 -331), which is why the line moved from `:6079`.
- What is left: all of it.

<a id="perf-04"></a>
### PERF-04: fixed in part

Filed as [PERF-04](REVIEW-2026-12-11.md#perf-04): One `exp2` per row is computed twice for the same step and half-life, and again per half-life, with no memo on the model path

- Checked: read (the three cited sites and the new cache); run (`perf04_clock.py`, three times a
  build, under load: it cannot resolve one `exp2` a row from Python, see below)
- What the finding said: one `exp2` a row is computed twice for the same step and half-life, and
  again for each half-life, with no memo on the model path. What the owner changed: a memo, but
  on other paths. The entry **"Bit-identical hot-path and SIMD recovery for
  `hoeffding_tree_regressor`, `ftrl`, `ar`, `ew_class`, and `ewridge`"** adds a four-slot cache
  of the decay factor (`ExpCache`, `crates/rheon-core/src/shrink.rs:442`), held by `ftrl`
  (`ftrl.rs:296`), `ew_class` (`ewclass.rs:625`), and named in `ewcov.rs`, `ewcov/settle.rs`,
  `kalman.rs`, `kalman/innovation.rs`, `kalman/nonlinear.rs` and `robust.rs`.
- Evidence: the three sites the finding cites still compute the factor directly:
  `crates/rheon-polars/src/stream.rs:4964` (`inst.decay.factor(d_clock)`),
  `crates/rheon-core/src/ewridge.rs:6032` and `:5721` (`cfg.decay.factor(d_clock)`), and
  `crates/rheon-polars/src/checks.rs:1453`, `:1468`, `:1483` (`cfg.calibration.factor`, three
  times), with one more for each of breaks (`:1504`), health (`:1541`), influence, tails,
  specification and the robust errors. `ExpCache` is not named in `ewridge.rs`, `stream.rs` or
  `checks.rs`. The run: CPU nanoseconds a row for `ewridge`, a regular clock minus a clock whose
  every step is new, three runs: b3 -91, -17, +15; b4 +159, +412, +41 under load, and b3 -94, +4,
  +13; b4 -1, -50, -21 in the quiet run (a row costs about 600 ns from Python, so one `exp2` is
  inside the spread). With eight half-lives in one spec the quiet run does resolve it: the
  irregular clock costs 246, 276 and 304 ns a row more than the regular one under b3 and 332,
  416 and 529 under b4, so nothing was saved on this path. For `ftrl`, which has the cache, a
  regular clock, a clock of four steps and a clock whose every step is new cost the same within
  the spread under b4 (382 to 402, 388 to 408, 381 to 397 CPU ns a row).
- What is left: the stream's own factor, `ewridge`'s, and every check's, which are the ones a
  plain `ewridge` with checks pays; a bank of several half-lives still pays one a half-life.
  The cache holds four steps, so a clock whose every step is new (any real timestamp clock)
  misses it on the kinds that have it. This label rests on reading, not on the timing.

<a id="perf-05"></a>
### PERF-05: stands

Filed as [PERF-05](REVIEW-2026-12-11.md#perf-05): The budgets miss the paths above, and instruction counts alone cannot see a memory-bound regression in the wide cases

- Checked: read (`budgets.toml`, `crates/rheon-bench/src/lib.rs`, `docs/PERFORMANCE.md`)
- What the finding said: the budgets miss the paths of [PERF-01](#perf-01) to [PERF-04](#perf-04), and instruction
  counts alone cannot see a memory-bound regression in the wide cases. What the owner changed:
  two new counted cases, both for other findings' paths.
- Evidence: `budgets.toml` gains `bank_clock_embargo_breaks_spec_40k` and
  `bank_kalman_smooth_span` (`crates/rheon-bench/src/lib.rs:313-320`; the first is clocked
  `embargo` with breaks and specification on a 40,000-row chunk, the second `kalman` with
  `smooth_span` over a 2,000-row chunk, both at the default 256 KiB cap). Neither is a
  short-half-life solve share ([PERF-01](#perf-01)), `own_rows` with several targets ([PERF-02](#perf-02)), a wide
  triangle between solves ([PERF-03](#perf-03)) or an irregular clock with checks ([PERF-04](#perf-04)). No cache-miss
  or wall-time measure was added; `docs/PERFORMANCE.md` has no diff.
- What is left: all of it.

<a id="perf-06"></a>
### PERF-06: fixed in part

Filed as [PERF-06](REVIEW-2026-12-11.md#perf-06): faer's x86 packing buffer is twice L3 per multiplying thread and never released; on a 64- or 128-core Windows server the default pool can commit tens of GiB

- Checked: read
- What the finding said: faer's x86 packing buffer is twice L3 for each multiplying thread and
  never released; on a 64- or 128-core Windows server the default pool can commit tens of GiB.
  What the owner changed: the document (entry **"Documents corrected after the review of
  2026-12-11"**: "The Windows packing buffer of the default threads"). The pool is as it was.
- Evidence: `docs/how-to/use-more-cores.md` gained a paragraph that states the cost as threads
  times twice L3 (520 MiB a thread and 33 GiB at 64 threads in its example), says where it bites
  (Windows, strict overcommit) and what to set (`RHEON_MAX_THREADS` or `threads=n`).
  `Cargo.toml`, `Cargo.lock`, `crates/rheon-core/Cargo.toml` and `pool.rs` have no diff.
- What is left: the default itself (the pool still takes every core and the buffers are still
  never released); a user who does not read the how-to meets it as before.

<a id="cen-04"></a>
### CEN-04: stands

Filed as [CEN-04](REVIEW-2026-12-11.md#cen-04): The default solve schedule is discontinuous at `half_life = inf` (and under `lam`): every row, where the weight-share rule the finite case uses would give about 72 ln N solves at the same staleness

- Checked: run (`cen04_inf.py`, one pair, load average 1.4 to 9); read (the default schedule)
- What the finding said: `half_life = inf` solves on every row by default, 2.4 to 8.7 times the
  cost of a very large finite half-life whose predictions differ by 0.09 of the fit's own
  estimation error. What the owner changed: nothing in the schedule
  (`crates/rheon-polars/src/spec.rs:3681-3686`: "lam decay / infinite half_life: solve every
  row").
- Evidence, ns a row at `half_life=inf` against `half_life=1e15`, k = 5 / 20 / 50
  (`CEN-04.cen04_inf.b3.out`, `.b4.out`): b3 1,656 / 667 (2.5 times), 4,181 / 818 (5.1), 15,530 /
  1,380 (11.3); b4 1,856 / 596 (3.1), 4,228 / 749 (5.6), 13,925 / 1,392 (10.0). The prediction
  difference in units of the fit's estimation error is 0.089 / 0.088 / 0.086 under both, and
  `half_life=1e15, max_rows_between_solves=1` still reproduces the `inf` predictions to 2e-12 at
  the `inf` cost. With the time columns blanked (`cen04_cols.py`) 15 of 19 lines differ, all in
  one field: the first served row is 13 / 43 / 103 under b4 for every configuration, where b3
  served from row 6 or 7 / 21 or 22 / 51 or 52. That is the later first solve of the owner's
  answer to [EWR-01](#ewr-01) (named in the changelog), and with it the run entry's side note, that `inf`
  served one row earlier than the finite half-life, no longer holds: both start on the same row.
- What is left: all of it (a documented discontinuity, as the finding said).

<a id="cen-05"></a>
### CEN-05: stands

Filed as [CEN-05](REVIEW-2026-12-11.md#cen-05): Thirteen mathematical constants are not the nearest double to the value they name (one by 24 ulp), and two constants are written as two different doubles in different files

- Checked: read (the literals at both commits, counted with `git grep`)
- What the finding said: thirteen numeric constants are written 1 to 24 ulp from the nearest
  double (the largest, the chi-square(1) 0.90 point at `dist_fit/t_fit.rs:92`, by 24 ulp); no
  result a user could see moves. What the owner changed: nothing; no changelog entry names the
  constants.
- Evidence: `crates/rheon-core/src/dist_fit/t_fit.rs:92` is still
  `const WALD_95: f64 = 2.705_543_454_095_404;`. Files under `crates/` and `python/` holding each
  spelling, b3 / b4: `3.841_458_820_694_124` 3 / 3; `5.991_464_547_107_979` 1 / 1;
  `1.959_963_984_540_054` 2 / 2; `1.482_602_218_505_602` and `1.837_877_066_409_345` unchanged
  sets; `1.6448536269514722` 2 / 3 and `3.841458820694124` 0 / 1 (both new in
  `breaks/pit_tests.rs:896`); `1.644_853_626_951_472` 1 / 2 (new in
  `glm/gate_read_tests.rs`); `0.918_938_533_204_672` 9 / 10 (new in `breaks/pit.rs`).
- What is left: all of it. The change adds four more copies of the short spellings (three in
  tests), which is the finding's second half: the constants are typed where they are used, not
  taken from one place.

<a id="ssp-02"></a>
### SSP-02: stands

Filed as [SSP-02](REVIEW-2026-12-11-UPDATE.md#ssp-02): Each row that closes a span walks every open observation, so the cost of a row grows with the rows inside `D`; composing the slots' maps (TS-03's answer) holds on the clock too

- Checked: read (`span_values_into`); run (`ssp02_cost_small.py`, a sized-down copy of the
  finding's `cost.py`, three times a build in `timing_batch.sh`; `cost.py kalman` itself does
  not fit the batch: one run of it under b3 was stopped at 45 seconds with three of its four
  lines written)
- What the finding said: a row that closes a span walks every observation still open, so a row's
  cost grows with the rows inside `D` and a span of data costs `O(n^2)`; composing the slots'
  maps would make a close cost what it closes. What the owner changed: not this. The entry
  **"Sound O(n) clock-stamp shadow pre-filter across all clock-bounded rings plus
  zero-allocation flat CSR buffers and split backward passes for `smooth_span`"** reports
  `kalman` `smooth_span` 2.05 to 2.27 times faster, but its case (`bank_kalman_smooth_span`:
  a span of 12.5 clock units, a 2,000-row chunk, the default 256 KiB cap) measures the chunk
  that used to be run twice by the cap's pre-pass ([SSP-06](#ssp-06)), with about a dozen observations
  open. The walk is untouched.
- Evidence: `crates/rheon-core/src/kalman/smooth/span.rs:389-396` at `2e0494b`: one
  `Smoother::pass_one` for every slot from the newest down (`slots.range(cut..).rev()`, then the
  `count` being closed), as before. CPU microseconds a row, regular clock, a 64 MiB cap so the
  pre-pass is not in play, three runs a build (`timing/SSP-02.cost_small.*`, under load 13 to
  21):

  | case | D | b3 | b4 |
  |---|---|---|---|
  | k = 3, standard errors | 100 | 11.8, 12.9, 13.3 | 12.8, 13.0, 12.6 |
  | | 400 | 41.6, 42.9, 45.1 | 42.9, 45.7, 42.2 |
  | | 1,600 | 170.5, 157.4, 185.7 | 162.8, 162.6, 200.0 |
  | k = 11, no standard errors | 1,600 | 136.7, 134.2, 153.8 | 126.4, 132.7, 160.5 |
  | k = 11, standard errors | 100 | 84.0, 84.9, 93.8 | 82.4, 83.9, 162.9 |
  | | 400 | 328.2, 330.3, 470.0 | 338.7, 325.2, 341.2 |

  The cost a row is about four times higher at four times the `D` under both builds, and the
  two builds agree within the runs' spread. The quiet run (`timing-quiet/`) says the same: k = 3
  with standard errors at D = 1,600, 156.4, 162.0, 171.9 against 156.7, 193.5, 160.1; k = 11
  with standard errors at D = 400, 346.1, 331.0, 339.2 against 336.3, 311.1, 323.4.
- What is left: all of it. The entry's speed-up is real for its case and is not a speed-up of
  this walk; a reader of the changelog could take "`kalman` `smooth_span` 2.05-2.27x" as
  covering long spans, which it does not (see "The change's own claims, tested").

<a id="ssp-05"></a>
### SSP-05: fixed

Filed as [SSP-05](REVIEW-2026-12-11-UPDATE.md#ssp-05): The how-to's rule for choosing `D` holds at regular spacing only; on an irregular clock the filter's `q·g²` charge (TS-01) cuts the smoother's reach well below it

- Checked: run (`gap_lib.py` under both builds; under b4 it stops with
  `ColumnNotFoundError: "smoothed_se_coef" not found`, because `smooth_span` now writes one set
  of fields a target, `smoothed_se_coef_<t>`; `gap_lib_u5.py` is a copy that reads whichever
  name is there, nothing else changed, run under both builds)
- What the finding said: the how-to's rule for choosing `D` (a later row's correction shrinks
  about as `2 ** (-D / coef_half_life)`) held at regular spacing only, because the filter charged
  a gap `g` as `q g^2`. What the owner changed: the filter, under the entry **"`kalman` uses the
  multiplicative discount form for `coef_half_life`, linear `q * D` ..."** (its answer to
  [TS-01](#ts-01)), and the how-to (`docs/how-to/choose-a-kalman-drift-speed.md:115`) now says the decay
  across a gap is `2 ** (-g / coef_half_life)` however the clock's steps split it.
- Evidence, smoothed variance over filtered variance at a row (lower is more gain), rows spaced
  `g` apart, from `gap_lib_u5.b3.out` / `gap_lib_u5.b4.out`:

  | `coef_half_life` | g | b3 | b4 | `1 / (1 + 2^(-g/h))` (my derivation of the documented rule's steady value) |
  |---|---|---|---|---|
  | 20 | 1 | 0.509 | 0.509 | 0.509 |
  | 20 | 5 | 0.653 | 0.553 | 0.543 |
  | 20 | 10 | 0.819 | 0.603 | 0.586 |
  | 20 | 20 | 0.938 | 0.691 | 0.667 |
  | 50 | 5 | 0.574 | 0.521 | 0.517 |
  | 50 | 12.5 | 0.761 | 0.554 | 0.543 |
  | 50 | 25 | 0.907 | 0.604 | 0.586 |
  | 50 | 50 | 0.973 | 0.689 | 0.667 |

  The cause is the filter change, read in the diff of `kalman/smooth.rs` and the builder's text,
  not a change to the smoother's reach itself.
- What is left: nothing of the finding. The b4 values sit 0.01 to 0.02 above the last column;
  that column is my own steady-state algebra for a scalar state, not a number the document
  gives, so the difference is not a finding.

<a id="ssp-08"></a>
### SSP-08: fixed

Filed as [SSP-08](REVIEW-2026-12-11-UPDATE.md#ssp-08): `D` is counted on the capped clock, which the text does not say; across a capped gap `kalman` keeps an observation open long past `D` of the clock column

- Checked: run (`capclock.py`, both builds: outputs identical); read (the builders' text)
- What the finding said: `D` is counted on the clock the model ages by (a gap counts at most
  `gap_cap`), which the text did not say; across a capped gap `kalman` keeps an observation open
  long past `D` of the clock column. What the owner changed: the text. Behaviour is the same.
- Evidence: `capclock.b3.out` and `capclock.b4.out` are the same bytes (with `gap_cap = 10` and
  `smooth_span = 50`, the value of clock 49 is written 1,040 clock units later). At `2e0494b`,
  `python/rheon/_spec_kalman.py:241-249` says "`D` counts the clock the model ages by, not the
  clock column's: each step counts at most `gap_cap`, and a session change counts
  `session_gap`", says a capped gap does not close the open observations, and gives this very
  case (clock 49 written at clock 1,089 = 49 + 1,040, the script's number);
  `python/rheon/_spec_regimes.py:134` says the same of `hmm`.
- What is left: nothing; the finding asked for the text or the behaviour, and the text now
  matches the code.

<a id="mem-01"></a>
### MEM-01: fixed in part

Filed as [MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01): The byte count that `max_total_bytes` enforces is a fifth to a twenty-seventh of what a small group holds; the docstring says the heap is 1.1 to 2.2 times the count

- Checked: run (`cap_vs_rss.py 32`, `cap_vs_rss.py 8 seqtest`, `mem_groups.py 25000 20 ewridge`,
  `mem_groups.py 25000 20 seqtest`, both builds); read (the three texts)
- What the finding said: the count `max_total_bytes` enforces is a fifth to a twenty-seventh of
  what a small group holds, and the docstring said the heap was 1.1 to 2.2 times the count.
  What the owner changed: the documents (entry **"Documents corrected after the review of
  2026-12-11"**: "`total_bytes` states the fixed cost of a group that it leaves out (5 to 30
  times the count for small groups)"). The count is as it was.
- Evidence, bytes a group:

  | | b3 | b4 |
  |---|---|---|
  | grouped `ewridge`, counted (`cap_vs_rss.py 32`) | 1,326 | 1,336 |
  | grouped `ewridge`, resident (`cap_vs_rss.py 32`) | 7,220 (5.4 times) | 7,299 (5.5 times) |
  | grouped `ewridge`, resident (`mem_groups.py`) | 9,478 | 9,467 |
  | `seqtest`, counted | 249 | 249 |
  | `seqtest`, resident (`mem_groups.py`) | 6,365 (25.6 times) | 6,250 (25.1 times) |
  | grouped `ewridge`, saved state | 3,170 | 3,223 |

  The module text of `crates/rheon-polars/src/bank/total.rs`, the docstring in
  `python/rheon/polars/_bank.py` and `docs/how-to/bound-memory.md` now state the uncounted fixed
  part (6 to 8 KB a group; 5.5 times the count for a grouped `ewridge`, 27 times for `seqtest`),
  which are the numbers these runs give.
- What is left: the enforcement. A bank of many small groups still passes its written total
  while holding 5 to 27 times it; the reader is now told so. `cap_vs_rss.py 8 seqtest` under b4
  gave 128.1 MiB resident twice and 193.7 MiB once (b3: 190.6 to 190.8 MiB three times); I could
  not attribute the lower reading and do not count it as a change (see Leads).

<a id="mem-02"></a>
### MEM-02: stands

Filed as [MEM-02](REVIEW-2026-12-11-UPDATE.md#mem-02): A budget raise re-bases the budget to the measured count, so drift that rode inside the tolerance is forgiven with it; seven budgets were raised to the count before a fix made in the same commit

- Checked: read (`scripts/budgets.py`: no diff between the commits; `budgets.toml`: +18 -2)
- What the finding said: a budget raise re-bases the budget to the measured count, so drift
  inside the tolerance is forgiven with it. What the owner changed: nothing in the rule.
- Evidence: `scripts/budgets.py` is byte for byte the same. `budgets.toml` at `2e0494b` has one
  new `[[raised]]` record (`memory.hawkes.withheld_reason`, 4.0 to 4.125, reason "restoring"),
  two budgets lowered after the speed work (`window_clock_step_running` 1,819,234 to 1,536,565
  instructions; the windows' resident figure 128.8321 to 103.8204) and two new cases.
- What is left: all of it.

<a id="mem-03"></a>
### MEM-03: stands

Filed as [MEM-03](REVIEW-2026-12-11-UPDATE.md#mem-03): The scaling check's floor makes its docstring's claim false: a purely quadratic cost passes from a fixed cost of 119 units, and a quadratic term passes until it is 62% of the largest run

- Checked: read (`tests/test_scaling.py`: no diff between the commits)
- What the finding said: the scaling check's floor lets a purely quadratic cost pass from a fixed
  cost of 119 units, against its docstring. What the owner changed: nothing.
- Evidence: the file is the same at both commits (`git diff --stat` empty).
- What is left: all of it.

<a id="cap-01"></a>
### CAP-01: stands

Filed as [CAP-01](REVIEW-2026-12-11-EXTENSION.md#cap-01): A state file's own counts and cap now size an allocation before anything outside the file bounds them; a file with a large count aborts the loading process

- Checked: run (`caps-core/st_hst.py`, `caps-core/st_more.py` under b4, against last pass's
  stored b3 outputs; `caps-core/c_sat.py`)
- What the finding said: a state file's own counts and cap size an allocation before anything
  outside the file bounds them, so an edited file aborts the loading process. What the owner
  changed: nothing I can find on the load path for these kinds.
- Evidence: with times removed, `st_hst.b4.out` and `st_more.b4.out` equal the stored b3 outputs
  line for line. Under b4: `half_space_trees` height 30 with a cap of 2^36 in the file aborts
  ("memory allocation of 4294967292 bytes failed") under the default total and under
  `max_total_bytes=inf`; height 58 with 33 trees gives `PanicException: capacity overflow`;
  `ar` with 2^40 lags aborts on 8 TiB; `vector_ar` with 2^31 - 2 lags aborts on 17,179,869,168
  bytes; `hmm` with 2^20 components aborts on 8 TiB. Height 24 with a cap of 2^30 is refused as
  damaged only after the child's peak reached 1,384.5 MiB.
- What is left: all of it.

<a id="cap-02"></a>
### CAP-02: stands

Filed as [CAP-02](REVIEW-2026-12-11-EXTENSION.md#cap-02): A size that the cap allows but no machine can supply is accepted and the process aborts; the new upper limits are what fits a 64-bit integer, not what can be allocated

- Checked: run (`caps-core/c_ceil.py` 37 cases, `c_sat.py` 30, `c_edge.py` 26, b4 against the
  stored b3 outputs, compared by `caps-core/cmp_caps.py`: case, outcome, counted bytes, output
  hash)
- What the finding said: a size the cap allows but no machine can supply is accepted and the
  process aborts; the new upper limits are what fits a 64-bit integer. What the owner changed:
  nothing in these limits.
- Evidence: every case has the same outcome under both builds. The aborts and panics are the
  same ones (`half_space_trees` height 58 `capacity overflow`; height 40 abort on 4 TiB; `hmm`
  2^20 abort on 8 TiB; `ar` 2^60 `capacity overflow`; `ew_cov` and `audit` with a saturated
  count accepted, counted 18,446,744,073,709,551,615). Two aborts name a different allocation:
  `half_space_trees` height 30 under a cap of 2^36 fails on 8,589,934,584 bytes in b3 and on
  4,294,967,292 in b4; `hmm` with 2^28 components fails on "16 bytes" in b3 and on 1,711,276,032
  in b4. Both still abort. Counted bytes differ by 9 or 10 in the `ewridge` and `ar` cases (see
  Leads).
- What is left: all of it.

<a id="cap-03"></a>
### CAP-03: stands

Filed as [CAP-03](REVIEW-2026-12-11-EXTENSION.md#cap-03): The bytes a model checks against its cap are 1.4 to 2.2 times under what the process holds, and 3.5 to 4 times under what building it takes; the lifted cap turns the gap from megabytes into gigabytes

- Checked: run (`caps-core/c_mem.py` and `c_order.py`, both builds; `c_mem2.py`, both builds)
- What the finding said: the bytes a model checks against its cap are 1.4 to 2.2 times under
  what the process holds and 3.5 to 4 times under what building takes. What the owner changed:
  nothing in the counts ([MEM-01](#mem-01)'s answer documents the bank's fixed part, not this).
- Evidence (`c_mem.py`, both builds run back to back; counted bytes, then the process's peak
  growth in MiB, b3 / b4): `half_space_trees` height 22, 150,995,238 (144 MiB): 570.1 / 535.1,
  4.0 and 3.7 times; height 20, 37,749,030 (36 MiB): 180.9 / 181.6, 5.0 times; `hmm` with 2,048
  components, 38,101,396 (36 MiB): 213.4 / 214.4, 5.9 times; `audit` with `distinct_cap = 2^21`,
  67,120,509 (64 MiB): 246.1 / 244.4, 3.8 times; `ar` with lags `[1, 2^22]` counts 747 / 756
  bytes while the process grows 123.4 / 148.6 MiB (a two-feature `ewridge` on the same frame
  grows 19.5 / 20.6). `c_order.py`: height 23, counted 301,990,182 under both, child peak 964.4
  / 1,057.5 MiB.
- What is left: all of it.

<a id="cap-04"></a>
### CAP-04: stands

Filed as [CAP-04](REVIEW-2026-12-11-EXTENSION.md#cap-04): `vector_ar` allocates by its lag count before it checks its bytes, and its byte count wraps

- Checked: run (`caps-core/c_var.py`, 12 cases, b4 against stored b3)
- What the finding said: `vector_ar` allocates by its lag count before it checks its bytes, and
  its byte count wraps. What the owner changed: nothing here.
- Evidence: the 12 outcomes are the same; at 2^31 - 2 lags both builds abort on an allocation of
  17,179,869,168 bytes before any refusal. The one difference is the counted figure at 4,096
  lags, 151,413,064 against 151,413,073.
- What is left: all of it.

<a id="cap-05"></a>
### CAP-05: stands

Filed as [CAP-05](REVIEW-2026-12-11-EXTENSION.md#cap-05): Three refusals name a raise that is then refused: `corrchange`'s row window cannot be raised at all, and the lag refusal asks for a fifth to a four-millionth of what is needed

- Checked: run (`caps-core/corr_raise.py` both builds; the lag refusals in `c_ceil.py` and
  `c_edge.py`)
- What the finding said: three refusals name a raise that is then refused. What the owner
  changed: nothing in these messages.
- Evidence: `corr_raise.b3.out` and `corr_raise.b4.out` differ only in the build label: the same
  two refusals, the second refusing the raise the first names. The lag refusals' texts in
  `c_ceil.b4.out` and `c_edge.b4.out` equal the stored b3 texts.
- What is left: all of it.

<a id="cap-06"></a>
### CAP-06: stands

Filed as [CAP-06](REVIEW-2026-12-11-EXTENSION.md#cap-06): Two per-row costs grow with the counts the lift frees, and nothing tells the user: `half_space_trees` copies its whole state every `window_rows`, and `hmm` does K^2 work and emits K columns a row

- Checked: run (`caps-core/c_cost.py`, both builds, back to back under load)
- What the finding said: two per-row costs grow with the counts the lift frees and nothing tells
  the user: `half_space_trees` copies its state every `window_rows`, `hmm` does K^2 work a row.
  What the owner changed: nothing in either.
- Evidence, milliseconds a row, b3 / b4 (under load): `hmm` with 16 / 64 / 256 / 1,024 / 2,048
  components 0.0063 / 0.069 / 2.16 / 26.3 / 96.0 against 0.0062 / 0.070 / 1.72 / 21.9 / 97.6;
  `half_space_trees` at height 16 / 20 / 22: 0.0009 / 0.022 / 0.152 against 0.0010 / 0.025 /
  0.135. The growth is the same; neither build warns.
- What is left: all of it.

<a id="cap-07"></a>
### CAP-07: stands

Filed as [CAP-07](REVIEW-2026-12-11-EXTENSION.md#cap-07): `kmeans` ages every buffered weight on every warm-up row, so a warm-up of n rows costs n^2; and a written cap below 256 MiB does not hold the warm-up at all

- Checked: run (`caps-core/c_km.py`, both builds, back to back under load)
- What the finding said: `kmeans` ages every buffered weight on every warm-up row, so a warm-up
  of n rows costs n^2, and a written cap below 256 MiB does not hold the warm-up. What the owner
  changed: nothing.
- Evidence, microseconds a row with a clock at `warm_rows` 31,250 / 62,500 / 125,000: b3 18.4 /
  28.6 / 42.9, b4 18.4 / 26.1 / 43.1 (the cost a row doubles as the warm-up doubles, under
  both). `warm_rows = 5,500,000` under a written cap of 1 MiB builds and runs under both with
  717 bytes counted.
- What is left: all of it.

<a id="lim-01"></a>
### LIM-01: stands

Filed as [LIM-01](REVIEW-2026-12-11-EXTENSION.md#lim-01): A written per-group cap above the run's total is now refused at build, so calls that ran at `52bab89` stop; the same spec with the default left unwritten runs, and three layers draw the line in three places

- Checked: run (`caps-bank/caps_build.py` 22 lines, `ops_caps.py` 23, `lifts_json.py` 10,
  `ar_order.py` 5, `load_caps.py` save and both loads, b4 against the stored b3 outputs)
- What the finding said: a written per-group cap above the run's total is refused at build, so
  calls that ran at `52bab89` stop, while the same spec with the default unwritten runs, and
  three layers draw the line in three places. What the owner changed: nothing here.
- Evidence: 0 lines differ in `caps_build`, `ops_caps`, `lifts_json` and `ar_order` between the
  stored b3 outputs and b4's. `load_caps.py` loading the b3-written state files under b4 gives
  the same outcomes (counted 776,809 against 776,819).
- What is left: all of it. (`caps-bank/util.py` is last pass's file with one line added so that
  it knows the new build's label; under b4 `load_caps.py` skips writing its 128 MiB case, which
  it writes only under the b3 label, and b4 loaded b3's file for that case.)

<a id="lim-02"></a>
### LIM-02: stands

Filed as [LIM-02](REVIEW-2026-12-11-EXTENSION.md#lim-02): The bank's total does not count a row-counted conformal p-value ring: 20 groups holding 1.9 MB of rings are counted at 16 KB and run under a total of 100,000 bytes; with the ceiling gone one group's ring may be 1 GiB and still count as 803 bytes

- Checked: run (`caps-bank/ring_total.py`, `ring_default.py`, `ring_cap.py`,
  `ring_total_clocked.py`, b4 against stored b3)
- What the finding said: the bank's total does not count a row-counted conformal p-value ring.
  What the owner changed: nothing in the count.
- Evidence: 20 groups each holding a 4,000-entry ring: counted 16,060 bytes (b3) and 16,260
  (b4) against 1,921,280 bytes in the rings themselves, and the bank still runs under
  `max_total_bytes = 100000`. The clocked ring is counted (1,937,520 / 1,937,720) and refused
  under the same total. One group's ring by default: counted 4,015 / 4,065 with a state file of
  324,170 / 324,577 bytes.
- What is left: all of it.

<a id="lim-03"></a>
### LIM-03: stands

Filed as [LIM-03](REVIEW-2026-12-11-EXTENSION.md#lim-03): Under a written total the rows a bank learns depend on where the chunks fall: one 1,000-row chunk leaves a bank at 20 times its total, the same rows 50 at a time stop at 2.8 times

- Checked: run (`caps-bank/total_midstream.py`, b4 against stored b3)
- What the finding said: under a written total the rows a bank learns depend on where the chunks
  fall. What the owner changed: nothing.
- Evidence, total 5,067 bytes: one 1,000-row chunk leaves the bank at 103,185 bytes, 20.4 times
  the total (b3), and 106,395, 21.0 times (b4); the same rows 50 at a time stop at 13,985 and
  14,395, 2.8 times. The 10 bytes a group more in b4 are the count's (785 against 775).
- What is left: all of it.

<a id="lim-04"></a>
### LIM-04: stands

Filed as [LIM-04](REVIEW-2026-12-11-EXTENSION.md#lim-04): Several refusals of plan entry 700 name a remedy or a size that is not the one the spec needs

- Checked: run (`caps-bank/lifts.py` both builds, 52 lines; `gw_cap.py`)
- What the finding said: several refusals name a remedy or a size that is not the one the spec
  needs. What the owner changed: nothing in these texts.
- Evidence: 23 of the 52 lines of `lifts.b3.out` and `lifts.b4.out` differ, every one in a time
  or a resident figure only; each refusal's text is the same. `gw_cap` differs in times only.
- What is left: all of it.

<a id="lim-05"></a>
### LIM-05: stands

Filed as [LIM-05](REVIEW-2026-12-11-EXTENSION.md#lim-05): Building a bank whose settings size a large state takes about four to six times that state in resident memory before the first row, and the multiple now applies to any cap

- Checked: run (`caps-bank/probe_cost.py` four cases, `big_group_rss.py 262144 4 2000`, both
  builds)
- What the finding said: building a bank whose settings size a large state takes four to six
  times that state in resident memory before the first row. What the owner changed: nothing.
- Evidence, counted against peak growth, b3 / b4: `ewridge` with `emit_breaks` and a horizon of
  1,048,576 rows, 96.0 MiB counted, peak +545 / +549 MiB (5.7 times); horizon 524,288, 48.0 MiB,
  +315 / +316 MiB (6.6 times); `half_space_trees` height 21, 72.0 MiB, +321 / +310 MiB; `hmm`
  with 2,000 components, 34.6 MiB, +203 / +176 MiB.
- What is left: all of it.

<a id="lim-06"></a>
### LIM-06: stands

Filed as [LIM-06](REVIEW-2026-12-11-EXTENSION.md#lim-06): `giacomini_white`'s `max_state_bytes` is documented as a group's and enforced per target

- Checked: run (`caps-bank/gw_cap.py`, b4 against stored b3); the signature (`sig_all.py`)
- What the finding said: `giacomini_white`'s `max_state_bytes` is documented as a group's and
  enforced per target. What the owner changed: `giacomini_white` gained a default for `lags`
  (`None`) in this change, but not this.
- Evidence: `gw_cap`'s lines are the same under both builds apart from times.
- What is left: all of it.

### REST-2: what was read and run

Builds compared: the `dev-wheel` builds of `2e11f39` (b3) and `2e0494b` (b4), through the Python
API, 2 threads. Every run was made from an empty working folder outside the checkouts.

Read closely at `2e0494b`, and in the diff between the commits: the code each of the 39
findings cites (listed in each entry), `budgets.toml`, `scripts/budgets.py`,
`tests/test_scaling.py`, `crates/rheon-bench/src/lib.rs` (the new cases only),
`crates/rheon-core/src/shrink.rs` (`ExpCache`), `kalman/smooth/span.rs` (the close loop),
`python/rheon/_spec_kalman.py` (the span text), `docs/how-to/choose-a-kalman-drift-speed.md`,
`docs/how-to/use-more-cores.md`, `docs/how-to/bound-memory.md`. Changelog entries read closely:
"Documents corrected after the review of 2026-12-11", "Bit-identical hot-path and SIMD recovery
...", the two entries of plan entry 698 (`window_clock_step_running`, `bank_seqtest`), "Sound
O(n) clock-stamp shadow pre-filter ...", "`kalman` uses the multiplicative discount form ...".
Skimmed: the rest of the changelog's added lines, for a mention of any of the 39 (none found
by ID). Not reached: the diff of `ewridge.rs`, `checks.rs` and `stream.rs` beyond the lines the
findings cite; the Rust test suites (not run, so every "core-only"
item is a reading).

Run: last pass's runners copied into `scratch/u5-status-b/` and pointed at b4, with b3 rerun where the
output holds times or memory or was not stored (`run1.sh`, `batch.sh` with `manifest.txt`;
`caps-core/run_all.sh`; `caps-bank/run_all.sh`; logs in `runs.log` of each folder). Scripts were
run unchanged except three, each said in its entry: `gap_lib_u5.py` (a column was renamed),
`caps-bank/util.py` (one line, the new build's label) and `ssp02_cost_small.py` (the finding's
cost script sized to fit the timing batch). The state files `caps-bank/load_2e11f39_*.state`
are links to last pass's files. New scripts: `bitid_windows.py`, `bitid_seqtest.py`,
`bitid_kinds.py`, `ewr_cols.py` (bit-identity across builds), `claims_time.py`,
`perf04_clock.py`, `robust_cost.py` (timing), `timing_batch.sh` with `timing_summary.py`.

Timing. `timing_batch.sh` reruns the timing scripts under both builds, 2 threads, three repeats
each, builds interleaved, and stops starting runs that could not finish inside ten minutes. It
was run twice: once under load (load average 12 to 22 on 4 cores; outputs in `timing/`, 268
seconds) and once more when the machine had gone quiet (load average about 1; outputs in
`timing-quiet/`, 188 seconds). A first start of the batch was stopped by me after 90 seconds,
because the finding's own `cost.py` took too long (its partial outputs are in
`timing-aborted-first-try/`). `PERF-04.clock` in `timing/` was rerun alone after the batch, because its
second case first named an argument that does not exist. Numbers from `timing/` and from every
other timed run in this section (`c_km`, `c_cost`, `ring_cap time`, `probe_cost`) were taken under
load and are marked so where quoted; the quiet run's are marked "quiet". To rerun on an idle
machine: `OUT=timing-idle ./timing_batch.sh`. No label in this section waits on that rerun: each
PERF label rests on the code read, and the timings are given as support. What an idle rerun
would add is said under [PERF-02](#perf-02) and in the claims section.

Could not do: run the crate's own benchmark or Callgrind cases (no `cargo`), so the changelog's
instruction counts are untested; last pass's `measure.py` for [PERF-02](#perf-02) and [PERF-04](#perf-04) still ends at
once with an error under every build.

### REST-2: the change's own claims, tested

Timings are CPU or wall time through the Python API on x86-64, three runs a build, builds
interleaved; "quiet" is the run at a load average of about 1 (`timing-quiet/`), "loaded" the run
at 12 to 22 (`timing/`). A Python call carries frame handling that the crate's benchmark cases
do not, so read differences and ratios, not the absolute ns a row. The instruction counts
themselves could not be tested (no `cargo`, no Callgrind).

- **"Inlining `IncrUndo::save`'s fast path, cold-splitting zero-weight row evaluation, and
  resolving ungrouped increment slots once cuts `window_clock_step_running` by 15.45% in
  instructions"**, "Every output the same to the bit": `bitid_windows.py` under both builds, 138
  lines (six `clock_step` formulas, three `increment` formulas, thirteen `ewm_*` formulas, each
  alone and all in one call; ungrouped, 7 groups and 2,000
  groups; one frame and chunks of 1,000 rows; repeated stamps, capped gaps, 3% nulls), each a
  hash of the raw output bytes: 0 lines differ. **Held.**
- The same entry's speed, "227 to 119 ns/row" on Linux x86-64: `claims_time.py`, ungrouped
  `clock_step` over 200,000 rows, wall ns a row, quiet: 342.9, 399.3, 345.9 under b3 against
  238.1, 344.1, 232.5 under b4, a drop of 110 ns a row between the best runs; the entry's own drop
  is 108. `increment` ungrouped: 208.4, 237.9, 239.5 against 96.5, 115.6, 94.8.
  Controls: running `ewm_mean` 96.8, 94.4, 109.0 against 86.3, 97.9, 103.6; `clock_step` over
  1,000 groups 270.2, 284.0, 280.0 against 284.5, 274.8, 284.9 (the entry claims the ungrouped
  case only). Loaded, CPU ns a row: 342.6, 357.8, 531.3 against 193.5, 261.6, 218.6. **Held**
  (direction and size; the percentage in instructions untested).
- **"Keeping inherited-window checks, counter traces, and state-cap warnings out of
  `run_instance`'s per-row loop cuts `bank_seqtest` by 3.28% in instructions"**, "Every output
  the same to the bit": `bitid_seqtest.py` (`seqtest` ungrouped and over 13 groups, one frame
  and chunks of 997 rows; every output field hashed) and the `seqtest` lines of
  `bitid_kinds.py`: the same hashes under both builds, and 249 bytes counted under both.
  **Held** for the outputs. The speed (219 to 213 ns a row, 3%) is below what a Python run
  resolves here: quiet CPU ns a row 273.9, 396.3, 280.0 against 283.2, 271.3, 292.5. **Could not
  test.** The entry's companion `bank_ewridge_k5` cannot be the same to the bit across the whole
  change and is not: `ewr_cols.py` shows `pred_y` differing on every served row (largest
  difference 8.7e-07) and the first served row 8 rows later, which are the owner's named changes
  to `ewridge` (the ridge and the first solve), not this entry's.
- **"Bit-identical hot-path and SIMD recovery for `hoeffding_tree_regressor`, `ftrl`, `ar`,
  `ew_class`, and `ewridge`"** ("every output bit and every serialized state byte"): the
  entry's baseline is a commit inside the change and its timings are arm64 only ("Linux x86-64
  ... owed on CI"), so neither its bits nor its times can be tested between the two builds I
  have. What a Python run can say (`bitid_kinds.py`, the arguments whose defaults moved written
  out at their old values, regular and four-step clocks, four chunks): outputs are the same
  bytes under both builds for `hoeffding_tree_regressor` (two leaf settings), `ew_class` (full
  and diagonal) and `sgd`; they differ for `ftrl` (three settings) and `ar` (two), both of
  which the change also alters on purpose under other entries ("`ftrl` ages its opening
  proximal prior ...", "The noise gate of `ewridge`, `ar`, `vector_ar` and `hawkes` ..."). The
  saved state differs in length for every kind tried (58 to 127 bytes longer under b4), so
  "every serialized state byte" holds against the entry's own baseline at most, not across the
  change. **Could not test** as stated; **consistent** where testable. One number for the
  record: over the whole change `ftrl` (logistic, two features, `standardize=False`) costs 343
  to 372 CPU ns a row under b3 and 382 to 402 under b4 (quiet, `PERF-04.clock`), so on x86-64
  the net of the change's `ftrl` work is not a saving at this size; the entry's 0.459x is
  against its own baseline and on arm64.
- **"Sound O(n) clock-stamp shadow pre-filter ... and split backward passes for
  `smooth_span`"**, "`kalman` `smooth_span` 2.05-2.27x": the case behind the figure holds about
  a dozen observations open and measures a chunk the cap's pre-pass used to run twice. With the
  pre-pass out of play and 100 to 1,600 observations open (`ssp02_cost_small.py`), a row costs
  the same under both builds (numbers under [SSP-02](#ssp-02)). **Held for its case as far as I can see
  (not rerun: it needs the crate's benchmark); does not extend to long spans**, where the cost
  is the walk [SSP-02](#ssp-02) names. The entry would read truer with the span and chunk size beside the
  figure.
- **"Documents corrected after the review of 2026-12-11"**, "No output moves": the five scripts
  of [WIN-02](#win-02), [WIN-03](#win-03), [PY-03](#py-03), [PY-04](#py-04) and [SSP-08](#ssp-08) give the same bytes under both builds. **Held** for
  what they cover.
- **"The bound noise gate and the deflated `sigma` cost `ewridge` about 14 to 18 ns a row at one
  target"** (arm64): `claims_time.py`, `ewridge` with five features, quiet CPU ns a row 630.1,
  781.9, 627.2 against 653.3, 705.3, 674.4: 26 ns between the best runs on x86-64, the same
  order. **Consistent**; not a test of the arm64 figure.

### REST-2: checked and found sound

- Window operators across the change: 138 hashed outputs equal (above).
- `seqtest`, `hoeffding_tree_regressor`, `ew_class`, `sgd` outputs equal with moved defaults
  pinned (above).
- Chunking: a default `ewridge` and an every-row `ewridge` give the same numeric columns in one
  frame and in chunks of 997 rows, under both builds (`ewr_cols.py`: 0 values differ in
  `pred_y`, `resid_y`, `weight_sum`, `settled_frac`).
- The cost of `emit_robust_se` at a large lag count did not move. `caps-core/c_hsp.py` showed
  43.0 ms a row under b4 against a stored 23.1 under b3 at 1,048,576 lags, which looked like a
  doubling; a back-to-back pair at 65,536 lags (`robust_cost.py`, two runs a build, outputs `robust_cost.<n>.b3.out` and `.b4.out`) gives 291.0
  and 340.8 CPU microseconds a row under b3 against 312.1 and 295.9 under b4. The doubling was
  the machine's load.
- The documents that answer [WIN-02](#win-02), [WIN-03](#win-03), [GLM-05](#glm-05), [MEM-01](#mem-01), [PERF-06](#perf-06) and [SSP-08](#ssp-08) say what the
  runs show: each number they give (the recipe's side, 5.5 and 27 times, 520 MiB a thread,
  clock 1,089) matches the code or my output.

### REST-2: leads not confirmed

- The counted bytes of a group rose by 10 for `ewridge` (775 to 785, 1,326 to 1,336) and by 9
  for `ar` and `vector_ar` (747 to 756), and every saved state tried is 58 to 127 bytes longer.
  The size fits one or two newly kept settings (the change adds arguments such as `ridge_factor`
  and `select="aicc"`); I did not trace it to a line. It changes no status above.
- `../upd-bank-memory/cap_vs_rss.py 8 seqtest` under b4 gave 128.1 MiB resident in two runs and
  193.7 MiB in one; b3 gave 190.6 to 190.8 in three. `mem_groups.py` shows no such gap (6,250
  against 6,365 bytes a group). Possibly the allocator returning memory at a different moment;
  not attributed.
- Two aborts name a different failed allocation under b4 (`half_space_trees` height 30:
  8,589,934,584 to 4,294,967,292 bytes; `hmm` with 2^28 components: "16 bytes" to 1,711,276,032
  bytes). Something in the order or size of the first allocations changed; both still abort,
  and I did not find the line.
- In `bitid_seqtest.py` an `ewridge` bank's whole-output hash differs between one frame and
  chunks of 997 rows under both builds, while every numeric column is equal (`ewr_cols.py`). The
  difference is in the list-valued fields, most likely the coefficients being written at each
  chunk's last row; the same under b3, not looked at further.
- [PERF-04](#perf-04)'s eight-half-life case costs more on an irregular clock than on a regular one by 30 to
  65 ns a half-life a row under both builds. With no memo on that path a regular clock should
  pay the same `exp2`, so some of this is something else an irregular clock costs (the solve
  schedule by weight is one candidate); not separated.

### REST-2: no finding of its own

None. Nothing I ran or read in this area showed a new defect in the changed code. Two
things I would not leave unsaid are under "The change's own claims, tested" (the reach of the
`smooth_span` speed figure) and under "Leads not confirmed".
