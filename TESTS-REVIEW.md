**From the coordinator.** A second reader went through the tests your branch shares with six others (sha c632533d5). Do the lines marked must (the change to `tests/libm_audit.rs` is the coordinator's: leave it), and the optional ones that take a few minutes; leave out any you find wrong, with the reason in the commit message. One commit, on this branch only. Then go on with your batch.

# Review h-base: 0ab74ae5b..c632533d5, crates/ (65 files, +6191 -9)

Paths are under crates/rheon-core/src unless they start with crates/ or are at the repo root.

## Gate blocker
- sgd/mutant_tests.rs:402 — `let before = m.beta[0][1];` is never used; `cargo clippy --all-targets -- -D warnings` (gate.sh:182, ci.yml:140) fails on unused_variables. Use it (`assert!(before > 0.0 && m.beta[0][1] < 0.0)`) or delete it. Clippy was not run here. must

## 1. Production code
- All additions outside test files are `#[cfg(test)]` mods, counters and counter calls. The one production line deleted is breaks/read.rs `let general = |sf: f64| chi2_isf(sf.max(f64::MIN_POSITIVE), kf);`, now `|sf: f64| { #[cfg(test)] GENERAL.set(GENERAL.get() + 1); chi2_isf(sf.max(f64::MIN_POSITIVE), kf) }`. Behaviour cannot move. The other 8 deleted lines are in two kalman test files. none
- Side effect on crates/rheon-core/tests/libm_audit.rs:695-712: its parser keeps `cfg_pending` set after a brace-less `#[cfg(test)]` statement (`X.set(..);`, `costs::step();`), then skips the next braced block of PRODUCTION code. Simulating the parser at both shas, newly unaudited lines: special/gamma.rs 55 (from :250), breaks/read.rs 52 (:123), sgd.rs 43 (:3354), special/bessel.rs some (:74), hoeffding_tree_classifier.rs 14 (:1578), special/beta.rs 11 (:116), special/normal.rs 2 (:175). The audit still passes today (same libm sets), but a new libm call in those blocks would not be seen. Fix in the parser: clear `cfg_pending` on a line ending in `;` with no `{`; or wrap each call as `#[cfg(test)] { ... }`. must
- BRIEF.md, caught-h.txt, caught-i.txt, strip_tests.py, survivors-h.txt, survivors-i.txt at the repo root are on the branch. Do not merge them. must

## 2. Expected values from the code under test
- audit/mutant_tests.rs:93 — comment gives the wrong derivation: "Sums 7, 6 and 3: the third largest, 3". With cap 2, shard b has already decremented to {2:1, 3:1} (2 decrements), so the sums are 5, 4, 1 and 1 is taken; decrements 0+2+1. The asserted {1:4, 2:3}, 3 are right (by coincidence the same as the comment's). Rewrite the comment. must
- breaks/read/tests.rs:280 — `want` is `-ndtri_ln(ln_student_t_sf(1e200, 5.0))`, the expression `t_as_normal_kept` itself runs. mpmath (60 digits): 67.75248806227464. Use the constant. optional
- breaks/factor_tests.rs:768-769 — `phi` and `ratio` are factor::centred's own expressions, held to the bit (branch selection only). Say so, or compare with a tolerance against the other branch's value. optional
- sarima/mutant_tests.rs:62 — `(36 + 18k)·targets + 32` is state_bytes' formula copied. Hold the serialized growth of a decayed state at or under the difference, or say these are the bound's constants. optional
- special/inverse_tests.rs:28,61,87,159 and breaks/read/tests.rs:127,175 — step budgets are counts printed by the code. They are upper bounds (ratchets); say "measured". (The six in read/tests.rs:175 reproduce exactly with mpmath.) optional
- window/mutant_tests.rs:96-97 — the rounding floor `64ε(level + terms)` is the code's formula. optional
- corrchange_mutant_tests.rs:101 — `fixed_crit() == Some(sequential_crit(100, 200))`, both the code's; a wiring test only. optional

## 3. Pins a wrong behaviour
- None found that the plumbing can reach. Borderline: dependence/mutant_tests.rs:257 `the_smallest_normal_weight_is_a_row` pins that a weight of f64::MIN_POSITIVE is learned by the core model; hard rule 9 and model.rs's WEIGHT_FLOOR (1e-100) call it missing (the plumbing skips it, so only a direct core caller sees it). Say in the doc comment that this is the core's own guard below the floor, or rename. optional

## 4. Fragile
- None found. Exact comparisons are between two runs of the same build, basic arithmetic, or pure-Rust libm. sgd's lane test is x86_64 only (does not run on the Mac). No test times itself or looks slow. none

## 5. Weak
- corrchange_mutant_tests.rs:258-275 — name says the cap counts the window's rows; only "not over" is asserted (20, 21 rows), so an undercount passes. Add `capped(19)` → `over.is_some()`. optional
- corrchange_mutant_tests.rs:113 — `holm_reports_the_largest...` only asserts holm == bonferroni; compare with the max of the pairs run alone. optional
- corrchange_mutant_tests.rs:187 — `holm_counts_the_pairs_that_flag` only asks for count >= 1. Assert the count on a chosen row. optional
- hoeffding_tree_classifier/mutant_tests.rs:97 — "most probable one" is never compared with argmax(got[1..]). Add it. optional
- audit/mutant_tests.rs:55 — only the NaN side of the 3-pair threshold; add four values → finite. optional
- kalman/tests/internals.rs:453 — Merwe's k+κ > 0 tested at κ=0 and -10 only; add κ=-k (refused). optional
- ar/mutant_tests.rs:250 — asserts finiteness only; compare with `predict`. (:290 `let _ = full;` is a model fed and never read; delete.) optional
- influence/mutant_tests.rs:42 — DFBETAS only `is_finite`; by hand out[0] = 1.5/√3.5, out[1] = 0. optional
- kalman/tests/cov_forms.rs:389,409 — an EXISTING test changed: target 2 now starts at row 40 in every case and the floor fell 2500 → 2400. Limit the late start to the new `q` cases, or keep as is knowingly. optional

## 6. Names and comments
- 5: ar/mutant_tests.rs:58 (spacing not tested); gramfit/lars_mutant_tests.rs:7,13; bocpd/predictive_tests.rs:242 (omits the 64-slot floor); kalman/tests/internals.rs:50 (`b + a` does not overflow); corrchange :113 (counted above). optional

## Numbers recomputed (all agree)
mpmath: 9 far-tail z (breaks/pit_tests.rs); 71 values across special/value_tests.rs, special/gamma/prefix_tests.rs, special/beta/prefix_tests.rs; 6 Halley step counts and pass-zero claims, the Cauchy and ν=2 tails (breaks/read/tests.rs). By hand: audit merge and unit-root τ; class_metrics bins, ECE, AP, ROC; Cook's D; bisect points; truncated_scalar; HeldDevs weights; Kalman and dependence thresholds spot checks.

## Not read / not done
All 65 crates files' diffs were read. Not reviewed: scripts/mutants_*.toml, the root artifacts, whether each test kills its mutant. Nothing was built or linted.
