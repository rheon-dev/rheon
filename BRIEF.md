# Brief: what is left of ew_class (not for merging)

Model: Opus high. Push only to this branch, vm/fix-968, at least every 30 minutes. No merge, no `cargo mutants`, no full gate.

1. `REVIEW-FINAL2.md`, the last review. Everything is right but one line: `centre_scale` can loop for ever where the
   root is a denormal (n = 2 and t = 5e-324; a stream that does it is in `fable_hang.rs`). First the tests, seen to hang
   under a time limit of their own (run them with a limit, so your own run ends): the root at t of 5e-324 and 1e-320 for
   n of 2, 6 and 19, and the model stream. Then the repair, `exp(-shift)` returned before the loop where `level < -37`,
   with a test on each side of that condition. Say in the comment why -37: what the solve can still add there is under
   the rounding. Give the loop a bound that cannot be met as well only if you can show it never decides an answer.
2. The two texts the review names as untrue (`choose-a-covariance-type.md`'s speeds, with PERFORMANCE.md's table measured
   again; the far row's figure).
3. The 4 Python failures of your long run: read them, say what each is.
4. Push that as "Done: 968, the review's last items", with the counts of `scripts/quick.sh --extended` and the lints.
5. Then this fault, a commit of its own after that one:

   1040. **`ew_class` withholds after 540 half-lives without a label** (from the same reading). `label_kish` reads the sum of squared weights as a plain double, which is 0 once the squares fall below the doubles, so Kish's size reads 0 for 5 and the default `min_weight` withholds the classes. Read it in parts, as `EwCov::n_kish` does; `EwCovDiag` keeps no scale. The tolerated entry on `label_kish` (`>` with `>=`) goes with it. S.

   A failing test first, a test on each side of every condition, no new state; if a saved 2.2.0 state would go on
   differently beyond that fault's own case, write `EXCEPTION-1040.md` and stop there. Push "Done: 1040".
6. Delete this brief, the review and `fable_hang.rs` in the last commit.
