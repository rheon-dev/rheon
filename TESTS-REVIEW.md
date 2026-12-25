**From the coordinator.** Correct the "must" points; the rest is optional. Tests and lists only: faults of the library are filed as PLAN tasks,
leave that code alone. Leave the three `v_shrunk` entries: the coordinator drops them when the fix of PLAN 1049 is merged. Inputs were derived by reading and a port: where the crate differs, trust the crate and say so. Then delete this file and
commit with "Done: AB and BL review" in the message.

# REVIEW-k2: the AB corrections and batch BL (marglag), `9eee27acd..25353bb8e`

`core/` is `crates/rheon-core/src/`. `eq` is `scripts/mutants_equivalent.toml`, `tol` is `scripts/mutants_tolerated.toml`. Nothing was built; "(port)" is a Python port of the code (`k2/iqr.py`).

## REVIEW-k's corrections
C, D, E, F and the optional items are in. C is only half settled: see A below. "Filed fault A" is **PLAN 1048** on `wave-2026-12-23-4`, and REVIEW-k's fault B is **PLAN 1049**.
Both have fixes on branch `task-1048-krls-digest` (def918173, 48b6e6e23), not yet on the wave.

## 1. Production code changed
None: `marglag.rs` gains a `#[cfg(test)]` module.

## Findings

**A. must. The last line of `survivors-ab.txt`, `const CAP: usize = MAX_BLOCK_CENTROIDS + 4` (`+` to `*`) in `pairwise_diff_iqr`, does not wait for the fault's fix, and has a test now.**
- PLAN 1048's fix bounds `compress` only. It leaves `pairwise_diff_iqr` as it was, so the capacity is still reached after it, and the mutant still differs.
- A test need not pin today's value, since the right one is known. Input (port):
  `sorted = [(0.0, 0.2), (1.0, 0.1), (2.0, 0.1), (3.0, 0.8)]`, then 23 centroids of weight 2e-17 at x = 4, 5, ..., 26; `w_sum = 0.8 + 0.1 + 0.1 + 0.2` (summed in that order: 1.2, where the sorted order gives 1.2000000000000002); lo 0, hi 26.
- By the definition, the light rows aside: P(D <= -2) = 26/144 and P(D <= -1) = 37/144, so the lower quartile of the difference of two draws is -1, the upper is +1, and the distance is 2.
- The code gives 2.000000000000006. The mutant (room for 52) gives 1.0000000000000036.
- Change: add that test to core/krls/scale_ab_tests.rs, `(got - 2.0).abs() < 1e-9`, with the derivation in its doc; then empty and delete `survivors-ab.txt`.

**B. must. core/krls/scale_ab_tests.rs, `the_pairwise_iqr_of_many_weightless_centroids_stays_in_its_room` (kind 5).**
- It asserts only `0 < got <= 48`, where the value is known. The weights are 1/6, 1/3, 1/2 at 0, 1, 2, so P(D <= -2) = 3/36 and P(D <= -1) = 11/36: the quartiles are -1 and +1, the distance 2. The port gives 2.0.
- Change: assert `(got - 2.0).abs() < 1e-9` and say why in the doc.

**C. must, at the merge. Three `eq` entries on `let v_shrunk = ...` (`ScaleWarmup::try_freeze`: `+` to `-`, `-` to `+`, `-` to `/`) lose their line once PLAN 1049's fix merges.**
- `tests/test_mutants_report.py` fails on an entry whose line is gone. Drop the three when `task-1048-krls-digest` and this branch are both in, and lower the count in docs/TESTING.md by 3 (699 to 696 on this branch's own count).
- Every other entry on the krls, arf and marglag files still finds its line on that branch (checked by script).

No other `must`. Kinds 2, 3 and 4: none. Kind 6: 0.

## List entries
- `LagMoments::matches`, guard replaced by `true`: holds. Without matched sides the origin's vector is empty, so both arms ask that the snapshot's be empty.
- `try_freeze` `>` to `>=`, `WindowState::solve` `denom`, and the two `%` shares: the new reasons say what was checked and over what range. Right.
- Counts: 699 equivalent and 164 tolerated entries, as docs/TESTING.md says. No entry is listed twice.

## Library fault, not in PLAN

**D. `marginal_lag_bytes` (core/marglag.rs:569) leaves out what a windowed spec keeps.** By reading, not run through a bank.
- Its doc says it is the bytes `with_origin` sets aside. Under `window_size` that also makes `LagOrigin`: `bx` (`l p t`), `by` (`l t`) and `matched` (`l p t + 4 l t + c p t`), all allocated before the first row.
- With `l` lags, a cross term at each, that is `3 l p t + 5 l t` doubles beside the `3 l p t + l t` counted: the lagged sums are about twice the figure.
- Input: `marginal` with `lags = [1, 2, 4]`, `window_size` set, 10,000 features, 10 targets: 7.2 MB counted for the sums, 14.4 MB held.
- The bank's check of `lags` before the first row reads this figure (`crates/rheon-polars/src/spec/count_caps.rs:54` and `spec/models.rs:1915`), and neither adds the origin's part. Same on the wave.
- Change (a task): take the window as an argument and count the origin. The test `the_lag_bytes_are_the_rings_and_the_sums` (bl_tests.rs:351) is right for a spec without a window; add the windowed case with the fix.

## Read and recomputed
- marglag/bl_tests.rs in full, against `marglag.rs` to its tests. The oracle forms every sum from the stored rows and shares no recursion with the code; the running means it hands over are wrong on purpose, so a read of them shows. The byte counts (352 for the rings, 28 and 40 doubles; the snapshot's count) are right.
- arf: `Phi(-0.7071) = 0.2397500611`; 100 doubles near `exp(-32)` give a bound of exactly 1, 83 to 85 steps away at the nearest, inside the 2,000 searched; 1.3e-14 gives a bound under 1. The code and the tests both take `libm::log`, so the ties do not depend on the platform.
- krls: the first quarter's distance is -1.1e-16 (port), plain arithmetic, the same on every platform; the resize inequality.

## Not read
The regressor's fixed tree was not rebuilt, so its merits' ratio is not recomputed (the test itself asserts that it lies between 1/2 and 1 and that a `delta` is found). The closing checks of the branch were still running. `caught-bl.txt` was seen in part.
