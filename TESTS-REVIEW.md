**From the coordinator.** Correct the "must" points; the rest is optional but cheap ones are welcome. Tests and lists only: faults of the library
are filed as PLAN tasks, leave that code alone. The counts' fault is PLAN 1059, being fixed in another session: a test may not pin it, so give those two tests rows the fault does not touch, or write the right counts and mark the test `#[ignore = "PLAN 1059"]`, and name them in the commit message. Inputs were derived by reading and a port: where the crate differs, trust the crate and say so.
Then delete this file and commit with "Done: AE review" in the message.

# REVIEW-j: batches J (dependence) and AE (hmm), `c632533d5..e38daddca`

`core/` is `crates/rheon-core/src/`. `eq` is `scripts/mutants_equivalent.toml`, `tol` is `scripts/mutants_tolerated.toml`. Nothing was built. "(port)" is a Python port of the code. The wave is `wave-2026-12-23-4`.

## 1. Production code changed
None that can move behaviour: `#[cfg(test)]` module lines, and a `#[cfg(test)]` thread-local counter `SPLIT_ROWS` in core/dependence/ranks.rs, raised in `update_against_ring`.

## Findings

**A. must (kind 3). core/hmm/ae_counts_tests.rs:58, `a_row_no_reachable_state_explains_adds_no_count`, pins the fault of PLAN 1059.**
- Means -100 and 100, both rows of the transition matrix `[1, 0]`, one row at x = 100 of weight 1. The test asserts `m.a == [0, 0, 0, 0]`.
- State 0 does give the row a density: its log is about -20,000, finite. It is the only state the chain can reach, so it has the row for certain, and the joint of the two states is `[0.5, 0, 0.5, 0]`. The code loses it by scaling by the density of state 1, which the chain cannot reach.
- Change: name it `a_row_far_from_the_only_reachable_state_is_still_counted`, assert `[0.5, 0.0, 0.5, 0.0]` within 1e-12, and land it with PLAN 1059's fix. Until then leave the test out, and put its mutant back in `survivors-ae.txt` with "waits for PLAN 1059". Name this test in PLAN 1059 beside `a_row_the_chain_cannot_reach_teaches_the_counts_nothing`.

**B. must (kind 3). core/hmm/switching/ae_tests.rs:1148, `a_seeding_whose_chain_cannot_give_its_rows_counts_both_failures`, pins the same fault in another function (library fault 1 below).**
- It asserts `solve_failures == 2` because `sw_forward_backward` returns `None`. The rows do have a density under regime 0: its log is about -7.3e9 on the last four (port).
- Change: test the `None` with rows that truly have none. Call `sw_forward_backward` directly with `var = [1e-200, 1e-200]` and a target of 1e90, where every log density is -inf, and assert `None`. Drop the present stream, or keep it to land with the fix, asserting that the pass gives a likelihood.

**C. must (kind 4). core/hmm/switching/ae_tests.rs:507, `a_fit_that_will_not_solve_is_counted`, passes by the last bit of a posterior.**
- The heavy row makes each regime's matrix `w [1, 3; 3, 9]` with `w = 1e100 p`. Whether its second pivot is above 0 is a matter of rounding: over 20,000 random `p` the factorisation succeeds for 32% (port). `p` comes from `exp` and `ln`, whose last bits differ between macOS and Windows; if both regimes factor, nothing is counted.
- Change: feed the heavy row at x = 3, 5, 7, 11, 13, 17, 19 and 23, each to its own clone of the model. Assert for each clone that either one failure was counted and `coef` is unchanged, or none was; and that at least one clone counted a failure.
- `a_seeding_that_cannot_solve_counts_each_failure` has the same shape, but its posteriors are exactly 1/2, so it is the same on every platform.

**D. must. `tol`, `Hmm::sw_seed`, `let tol = 1e3 * f64::EPSILON * (1.0 + ll.abs())`, `*` to `/` (jt line 1574): "within 7.5e-14 of their size" is false.**
- Over 14 ordinary streams of 72 to 288 rows (port), the tighter stop runs up to 66 more iterations, and the coefficients or variances part by up to 2.3e-9 (247 rows, levels 0.6 apart, 213 iterations against 279).
- Change: "within 2.3e-9 of their size over 14 streams of 72 to 288 rows, where EM is slow; the stop leaves its own error of that order". The kind stands. The `+` to `*` half gave no difference in any of the 14: give it its own reason, "1 is under the rounding of `|ll|`'s share of the stop".

**E. must. `tol`, `Hmm::sw_seed`, `switching: vec![true; m]` deleted (line 1563): "at most 4.8e-14 of their size over 2,000 problems" holds only for well-conditioned ones.**
- With two features proportional to one another at a level of 1e3 or more, and a ridge of 1e-6, the order of the unknowns decides whether the pooled fit factors at all: in 216 of 4,000 problems (levels 1 to 1e7) one order failed and the other did not (port). Then one seeding starts from the fit and the other from 0. Where both factor, a slope moves by 4% (level 1000: 0.00129 against 0.00124).
- Change: kind `below-error`, and "the coefficients move by at most 4.8e-14 of their size over 2,000 well-conditioned problems; where two regressors are collinear to the ridge's rounding, the order decides which digits are lost, or whether the system factors, in either form alike".

**F. optional. `tol`, `sw_forward_backward`, `xs > 0.0` and `ns > 0.0` (lines 1613, 1623).** They are underflows, not ties. They need a chain with a transition of 0 or near 1e-300, which only `tvtp` gives, and there `trans` is not read and the row's statistics are NaN in both forms. Change: say that in place of "every product ... to underflow".

**G. optional (kind 6). core/hmm/switching/ae_tests.rs, in `a_regression_state_no_stream_writes_is_refused`,** the case "one lag of two not finite" holds one lag. Call it "an infinite lag".

Kinds: 1: 0. 2: 0. 3: 2 (A, B). 4: 1 (C). 5: 0. 6: 1 (G). List entries: D, E, F.

`seeded_by_hand` uses the code's own `MStep::solve` and `sw_forward_backward`, but each has an independent test in the same file, so it is not counted as kind 2.

## Other entries tried and holding
- All 62 `eq` entries. Tried in particular: `evict_weights` (no decay under a window, so a remainder is finite and squares stay above 1e-200); `trim_clock_window` (the refresh writes every pair); `centered_avg_ranks` (used by the correlation alone); `kendall_slice` from `a`; `mm_n` at a square sum that decayed to 0; `sw_restored`'s guard (`is_valid` refuses a lag of 0).
- `tol`, `margin_ready`: it reads the raw weights, which do not decay, so `s2` is 0 only under a weight below the floor. `sw_replay`'s start: `k` is at least 2, so `1 % k` is 1.
- The wave's change to `(None, None)` under a span: no test here asserts the old acceptance.
- At the merge, `eq` entries move to `scripts/mutants_equivalent/rheon-core-dependence.toml` and `-hmm.toml`.

## Library faults

**1. Not in PLAN as such; the same cause as PLAN 1059, in a third place. `Hmm::sw_forward_backward` (core/hmm/switching.rs) scales each row by the largest density of all regimes, one the chain cannot reach among them.**
- Input: B's test. `tvtp` coefficients `[0, -1000, 0, -1000]`, four rows at 0 and four at 1000. Regime 0 is the only one reachable, its scaled density underflows to 0, and the pass returns `None`: the seeding stops at the bins' fit and counts two failures. Add it to PLAN 1059: take the largest over the regimes with a chance above 0.
- Related, minor, by reading: where a sticky `tvtp` chain gets rows some 30 sd apart, two for one regime and then two for the other, `alpha * beta` underflows for both, `gs` is 0, and the statistics are NaN. The next solve refuses them and a failure is counted.

Known faults met and not pinned here: PLAN 964, 993, 1044.

## Read and recomputed
- Read in full: the four dependence test files, the twelve hmm ones, and every list entry the range adds. Code read: the functions of dependence.rs, mi.rs, ranks.rs and switching.rs that the tests and entries name.
- Recomputed by hand: Miller-Madow's 0.125; xi 0.25 and 0.5; ln 2; the table's 60 cells, 11 edges, 7 offsets and 26 shares; the ring's and hold's row bytes; the three drift cases; the 1e8 cancellation cases; 391 warm-up rows; Kish's size passing 4 at the ninth row (4.45, from 3.93 at the eighth); the exact fit's variance `eps * 10 / 5`; the chain's 648 bytes; the smoother's span bytes; the transition joint in A. By port: B, C, D and E.

## Not read
hmm.rs outside the lines cited, and stabilized.rs, spherical.rs, smooth.rs and options.rs: their tests were judged against the definitions written in the tests, not the code. The refusal messages the cfg tests quote were not compared with the code; options.rs gained only a new function on the wave.
