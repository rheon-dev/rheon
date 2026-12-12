# Review 2026-12-11: the user's decisions (ALL ACCEPTED by the user 2026-12-12, with the parameters rule below)

Settled without the user (principle, Fable A/B/C agree): sigma = FABLE-A pairing (bound deflator, all readers on the row scale); grid ranking = separate raw-error accumulator on one common memory (FABLE-B F1); kalman discount form + q*D, rule-5 exception under the blanket grant; HSP-01 form A; PY-07 = NaN for unidentified coefficients; TREE-04 = class-means (ANOVA) null, not G-test; TREE-10 keep A^-1; REG-02 cap 4 / threshold 8 not half-life-dependent; bandit prior centred on pooled mean reward.

| # | Item | Recommendation | When |
|---|---|---|---|
| 1 | HAC kernel (Q11 reopened; HSP-04/FAC-01/LIN-03) | truncated at H, Bartlett as floor; f* for breaks; a user bandwidth stays Bartlett | before |
| 2 | FAC-02 per-coefficient factor, 8(L+8) B a tested feature | adopt in 74 if measured per-row cost is small (<5%) | before |
| 3 | kalman `q` name | keep `q`; unit per unit of clock (identical on a row clock) | before |
| 4 | S3 deflator for 0.44<H/edf<0.69 | not now; add if such a spec appears | after |
| 5 | ftrl `standardize=True`, unset `l2=0` | yes (scale-free rule); aging + intercept fix regardless | before |
| 6 | ew_cov / ew_class default shrinkage target | diagonal (intensity on the correlation matrix); `identity` for sklearn parity | before |
| 7 | krls width | fix now (per-feature standardized distance) | before |
| 8 | CEN-04 `half_life=inf` share schedule (2.4-8.7x faster) | after the release (moves outputs, loses RLS parity) | after |
| 9 | LIN-04 lasso tol | after | after |
| 10 | LIN-05 `penalties_relative` | after (new option) | after |
| 11 | COV-04 PCA refresh budget | after | after |
| 12 | GAP2-02 Ctrl-C mid-frame | document now; signal checks later | doc before |
| 13 | GAP2-05 extreme magnitudes | warn, not refuse | before |
| 14 | GAP2-06 merge ties | doc paragraph now; `carry_ties` argument later | doc before |
| 15 | COV-03 `mp_edge(weights="exponential")` | after | after |
| 16 | CEN-03 `corr.nearest` cap | `max(100, 4k)` + warning now; Newton later | before |
| 17 | CEN-05 constants | keep the scipy-bit-equal literals | - |
| 18 | SSP-07 multi-target `smoothed_coef` shape (unreleased) | a field per target, like other per-target outputs | before |
| 19 | HST `limits` (TREE-08/RUN-09) | learned limits by default; explicit limits give river parity | before |
| 20 | MEM-01 group fixed bytes | document the gap now; count them after | doc before |
| 21 | MEM-02 budget raises held to the traced move | yes | before |
| 22 | PERF-01 solve cadence | after (design: factor every 8th + refinement) | after |
| 23 | PY-03/04 `ic_se`, `ssc_expected` | after | after |
| 24 | PY-10 `corr_returns`, stationary start | after | after |
| 25 | PERF-06 Windows threads | document now | doc before |
| 26 | BANK-03 chunk by a 64 MiB byte budget | after | after |
| 27 | REG-03 one false-alarm target across drift detectors | yes, with Page-Hinkley cap 4 / threshold 8 | before |
| 28 | TIME-01 merge-based windows | after | after |
| 29 | WIN-03 `hold="previous"` | after (new feature) | after |
| 30 | bocpd prior (REG-01) | birth-level prior, kappa 0.01, now (one default move) | before |
| 31 | tree split test (TREE-01/04) | TREE-01 + class-means null test now | before |
| 32 | linucb `alpha` | `sqrt(2 ln W)` | before |
| 33 | ewm_quantile `center=` | option, default 0; docs now | before |
| 34 | gmm spelling | `reg_covar="scale"` | before |

## The user, 2026-12-12: "Some of the recos look like calibrations that should be parameters"
Rule for every batch: a recommended constant ships as a keyword with the recommended value as its default (refused outside its domain, named in the refusal, docstring states what it trades), never as a literal. Already keywords (only the default moves): linucb `alpha`, gmm `reg_covar`, krls `gamma`, `corr.nearest` `max_iter` (default None = max(100, 4k)), ew_cov/ew_class shrinkage target, ftrl `standardize`/`l2`, HST `limits`, ewm_quantile `center`. New keywords: HAC kernel (`hac_kernel="truncated"|"bartlett"|"trapezoid"`), bocpd prior (`prior_level="birth"`, `prior_kappa=0.01`), drift detectors' one `false_alarm_rate` (Page-Hinkley cap/threshold derived from it, also settable), tree split test (`split_test="class_means"|"hoeffding"`), krls scale-freeze precision (1/4), unset ridge's relative factor (1e-6), ewridge gate's warm-up form (candidate 2; S3 later as a value). Each also goes on PLAN 702's audit list.

## Model and effort per batch (memory: worker-effort-levels; pass both on every spawn)
- Sonnet medium: docs batches (A-B2 doc parts, B-B1, C-B9), CEN-03 corr.nearest cap + warning (A-B11), kalman refusal reason (A-B12), budget cases, sign-off entries, timing tables.
- Sonnet high: Python toolkits with an oracle (C-B6 forecast tests, C-B7 fixed-b / PY-07 NaN, PY-08 doc), mechanical bit-identical speedups.
- Opus medium: core default changes Fable fully specified, pinned by a cfg marker (A-B5 scale-free ridge, A-B8 ftrl/sgd, A-B9 cov target/mi_mm, B-side REG-05 gmm, TREE-03, WIN-01 center, linucb alpha, drift false_alarm_rate), A-B6 sandwich bread, synthesis write-ups.
- Opus high: state layout / rule-5 exceptions / derivations not yet settled: A-B4 ewridge warm-up gate + sigma rule, HAC kernel across readers (HSP-04/FAC-01/LIN-03/HSP-03), TS-01 kalman discount, A-B10 bandit/krls, TREE-01/04 class-means test, REG-01 bocpd birth prior, A-B7 glm GATE follow-ups, C-B3 smoother, C-B5 breaks.
- Fable: only checks of output moves > 5 ulps and principled questions.

## Missed from the list put to the user, adopted as a correctness fix (told the user 2026-12-12)
- BANK-04 (triage B U2): pin every resolved stream-level default in the saved spec (schema 74 field; the v73 loader fills 2.1.0's values). Reason: an unwritten default re-read from code is how HSP-01 broke released files; with it, this release's default changes need no per-item exception. Opus high (state layout). Batch B4, before B9/B10 and the default-changing batches.
