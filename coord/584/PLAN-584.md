# PLAN 584: the big review, split for a close read

The user, 2026-11-30: "deep review of changes in the next revision using fable high effort. Check all my decisions and look for
better answers from first principals. Fold in task 552 and 537. Check concepts from First principals as well as code and api
docs, missing test cases." 2026-12-01: "Make sure that it is split into enough parts that it gets a very close read."

Scope: v2.0.0..main after WAVE-19 (1,284+ commits; Rust src 246k -> 456k lines; ~193k Rust src lines added, 77k Rust test,
23k Python package, 67k Python tests, 27k docs; ~199k generated fixtures, not reviewed line by line).

## Sizing rule

Each part is about 5-9k changed lines of source (with its inline tests), so one Fable reviewer can read every changed line,
not sample. A part covers its model end to end: the rheon-core module, its rheon-polars wiring (spec, config, output names,
withheld names), its Python spec builder and docstrings, its tests (Rust + Python), its MODELS/OUTPUTS/FEATURES rows and its
CHANGELOG entries. Read each with `git diff v2.0.0..main -- <paths>` and the files themselves.

## Lenses every part applies (in its own scope)

1. Concept: the math against the paper and the oracle library; derive the update from first principles; is the model's
   choice (start, guard, decay, window, withheld reason) the right one?
2. Decisions: every user decision and rule-5 exception touching the part, re-derived; propose a better answer where one exists.
3. Code: correctness, NaN/zero-weight (rule 9), n_eff (rule 8), chunk invariance (rule 3), out-of-sample (rule 2), state
   save/load (rule 5), no unsafe, f64, error paths.
4. API and docs: names match Polars where Polars has the concept; docstrings state the math; no plan/record references in
   reader-facing docs; first-principles explanations.
5. Tests: both sides of every threshold; non-degenerate realistic cases in goldens, fixtures and oracle tests; third-party
   oracle where one computes the quantity; missing cases.
6. 552: every fixed row count (start at N, minimum N rows, trimming that is a row count) -> replace by its condition.
7. 537: every data-dependent part of the state named, bounded by a stated cap, checked at call or as it runs.

## Parts (30)

Models (rheon-core module + its wiring, Python, tests, docs):
| # | Part | Core lines added |
|---|---|---|
| M1 | kalman (state space, smoothers, EKF/UKF/particle) | 12.5k |
| M2 | hmm | 9.2k |
| M3 | garch family | 8.7k |
| M4 | dcc, realized, power_variation | 9.7k |
| M5 | dist_fit (six families, the shared guard) + special functions. Carried in: the guard's re-anchor cost near the skew bound (radius in information that grows as eta nears its bound?); Johnson SU and NIG adopting GED's two fixes via the shared module | 9.7k+ |
| M6 | sgd, pa, ftrl | 8.8k |
| M7 | lasso, bandit, marginal, marglag, margbins | 2.7k + bandit |
| M8 | glm, expectile | 9.6k |
| M9 | ewridge, solve, gramfit, exact, ewdiag, sqsum | 9.0k |
| M10 | qp, qp_tests, lincon, constraint, shrink, sandwich, root, family, influence | 7.6k |
| M11 | ewm_moments, ewcov, ewclass, rcov, window_moments | 8.4k |
| M12 | sarima, ar | 6.4k |
| M13 | vector_ar, holt, stl (+ring, tests), spectral | 9.9k |
| M14 | dependence, deco | 5.5k |
| M15 | corrchange (+ all its test modules) | 6.3k |
| M16 | hawkes, bocpd, run_length | 6.8k |
| M17 | audit | 6.2k |
| M18 | drift, calibration, conformal(+variants), class_metrics, health_ks, breaks, scores | 6.6k |
| M19 | cluster, krls, streampca, robust, huber_refit | 9.4k |
| M20 | trees and forests: hoeffding regressor/classifier, rcf, hst, isotonic | 7.1k |
| M21 | sketches: ddsketch(+model), tdigest(+model), psquared, held_median, tails | 4.5k |
| M22 | clock and core plumbing: clock, clock_span, clock_steps, clock_drift, gaps, since, warmup, window, tagged, philox, humanfloat, hasher, bars, model, lib, oracle, comp, stats, specification, seqtest | 6.5k |

Plumbing:
| # | Part | Lines added |
|---|---|---|
| P1 | rheon-polars windows/ (incl. profile, cross) + windows.rs, window_quantile | ~14k: split P1a operators, P1b profile/cross/quantile |
| P2 | rheon-polars windows_frame + formula (+scalar) | ~7.5k |
| P3 | rheon-polars spec/ + spec.rs + checks | ~10k |
| P4 | rheon-polars stream/ + stream.rs + merge + bars + refresh | ~15k: split P4a stream/merge, P4b bars/refresh |
| P5 | bank/ + bank.rs, checkpoint, envelope, runner, checksum, atomic, arrow, the rheon-bank crate, rheon-py, rheon-cli | ~12k |
| P6 | Python package: ops, stream, _formula, _basis, gram | ~7k |
| P7 | Python package: eval (+compare, intervals, classification), _bank, _spec* builders | ~8k |

Cross-cutting (read across the whole diff, not line by line):
| # | Part |
|---|---|
| X1 | Every user decision since 2.0.0 (PLAN decisions, CLAUDE.md rule-5 exceptions 1-37, records under docs/records) re-derived from first principles |
| X2 | Task 552: grep-driven audit of every fixed row count across rheon-core and rheon-polars, each replaced by its condition |
| X3 | Task 537: every model's state bounded: name each data-dependent part, its cap, where it is checked |
| X4 | Reader-facing docs and API: README, guides, llms.txt, OUTPUTS, MODELS, CHANGELOG accuracy against the code, Polars naming |
| X5 | Tests, CI and scripts: oracle coverage map, both-sides thresholds, gate/quick/budgets/oracles scripts, workflows |

(M-parts 22 + P-parts 9 with splits + X-parts 5 = 36 reviewers.)

## Running it

- Model: Fable, high effort, one agent per part, read-only (no builds); 3-4 at once, in the order M5, M1, M2, M3, ... so the
  newest and largest code is read first; X1-X5 after the M/P parts so they can use their findings.
- Each writes `.claude/coord/584/REVIEW-<part>.md`: findings, each with file:line, the failure scenario, the first-principles
  answer, and a class: BUG (fix), PRINCIPLE (better answer; adopt per the user's 2026-11-30 word), TEST (missing case),
  DOC, or USER (a pure taste or cost trade-off with no principled answer).
- The coordinator fixes BUG/PRINCIPLE/TEST/DOC with Opus-high workers in slots (2 at once), batched by part; one full gate
  for the fix wave; brings only USER items to the user in one summary.
- Starts after WAVE-19 (558 + W18 + sign-offs + the two pre-release items) is gated and pushed.
