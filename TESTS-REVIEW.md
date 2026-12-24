**From the coordinator.** Your finished batch F was read by a second reader and its tests are being merged; thank you, sound work.
One thing is owed: the endless-loop mutants in your TIMEOUT lines have no `loop` entry, so the report counts them as hung. In one commit,
before going on with your current list: add those entries to `scripts/mutants_tolerated.toml` (kind `loop`, each with the reason it never
ends), check `fit.rs:409` as the report says, and take the optional items you agree with. The `n_rows <= 2 * k` question is filed as
PLAN 1020: leave that test and the code. On the merged branch `hold_row_age` takes `(age, clock)`; no need to change yours.
Delete this file in that commit.

---

# Review f: 11f7ce7e2 against 0ab74ae5b

Production code: unchanged. `glm/refit.rs` gains `Look`, `LOOKS` and two pushes, all four `#[cfg(test)]`; `glm.rs` and
`multinomial.rs` gain a `#[cfg(test)] mod` each; `risk_tests.rs` (a test file) widens visibility. No behaviour moves.
BRIEF.md, strip_tests.py, survivors-*.txt: not for merge.

## Findings

- scripts/mutants_tolerated.toml:1226 | kind: ledger | must | The loop mutants in survivors-f.txt's TIMEOUT lines have no `loop`
  entry, so scripts/mutants_report.py counts them as `hung` and fails on them. Add: multinomial/start.rs 399 (`<` -> `<=`), 406
  (`+=` -> `*=`); gate.rs 97, 113 (`<` -> `<=`), 104, 120 (`+=` -> `*=`); multinomial.rs 1449, 1531 (`<` -> `<=`), 1456, 1538
  (`+=` -> `*=`) (line numbers at the base). Each repeats a zero-width solve for ever on any model with a finite max_se or a step.
  fit.rs:409 `tri_strip -> 0` too, unless a CI run shows the strip test stops it before the hung tests fill the threads (not checked).
- glm/survivor_tests.rs:172 | kind 3 (question) | optional | Pins refit.rs:160 `n_rows <= 2 * k` (install whatever the
  leverage), a row count; CLAUDE.md "No row counts as solutions to early-data problems". Pre-existing production code. The
  coordinator to decide: keep the test, or task the condition.
- multinomial/mutant_tests.rs:972, :1014 | kind 3 (note) | optional | Feed the core weights 1e-113 and 2^-540, below
  WEIGHT_FLOOR (1e-100), which the plumbing treats as missing (rule 9). The core's `usable` takes them. Say so in the comment,
  or reach the underflow by aging, as :972 does for one of its two sums.
- glm/survivor_tests.rs:869, :894 | kind 5 | optional | Assert only `converged`; the fit could also be held to its score
  equations. Each does notice its mutant (checked in Python: 694 `+` -> `-`/`*`, 707 `*` -> `+`//).

Kind 2: none. Kind 4: none. Kind 6: 0.

## Toml entries and timeouts

No equivalent or tolerated entry found whose ordinary input gives a difference past rounding.
- risk.rs tolerated, Python transcription: narrow at eta = +-0, 60,000 draws, 1.97e-15 of 1+R; `wide` mid `%` 1.74e-15, `*`
  1.71e-15, `delete !` 2.0e-16 (40,000 draws each, s in [1,40] and [40,1e6]). All inside 3e-14. (At s ~ 1e-8, narrow's two forms
  differ by 3e-8 of R ~ 3e-17: rounding, outside the claimed range.)
- Equivalents read against the source, including identify's `df > 0` (only Gamma/Tweedie reach it, whose `identified` branch
  divides by the same df) and serves_by_risk's `a0 > 0` (NaN either way).
- Non-loop TIMEOUT lines (start.rs 427, 434, 437, 438, 441): each is caught by the two Firth-centre tests (numpy transcription).
  gate.rs 87:26 is caught by the pointer test; 87:31 is listed equivalent; refit.rs 136:51 by the leverage test (by reasoning).

## Fragility checked

refit_fit_with is scalar code, so a Python transcription on this arm64 Mac uses the same libm as a native build. The
at-the-rounding, edge, beside-frozen, overshoot, line-search (54 counted, 2 near), sliding-passes (6 cold, 1 warm) and
refit-from-level (`again` = 1 pass) assertions hold, and still hold with exp/ln jittered by 1 ulp (200-400 trials).
exp(ln 4) == 4 here, so `replay == 0.25` is exact. Windows' libm is modelled only by the jitter.

## Numbers recomputed

survivor_tests: G00 = 72*decay*100; ln 100; the clip at 30; the leverage split 40/4 against 40/16; df 57; the Gamma deviance
inverse 2phi(phi+3)/(phi+6) (derived); ln 3; replay 0.25; levels 0.05, 4.0, 0.75, 3.125; W - edf = 2.82, 1.73, 1.41, 0.68, -0.33;
passes; line-search counts; risk cut = ln 2. mutant_tests: Firth's bias V p(1-p)(1/2-p); mult 2.5; the frozen matrix; the pivot
gap 1e-13; S ~ 1.4e-14; 2^-1080 = 0; the squared-decay sum 6e-328 -> 0 with class_w2 6e-228; factor_bytes' scratch count; room 40.

Not read: adaptive.rs's source beyond what the tests name (the branch says cargo mutants ran only shard 0 of 11 there, the rest
settled by hand or by argument, not checked); strip_tests.py past its head; survivors-ax.txt. No Rust built.
