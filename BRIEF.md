# Brief: seven small faults, on top of the holt fix

Model: Opus high, because each is a correctness fault whose cause is known but whose right answer needs care.

`holt` (task 908 on this branch, tip 5a755fcaf) is finished here and is being reviewed; it will be merged at
that commit. Do not change its files or its commits: put the work below on top, a commit or more to each task.
If the review asks for a change to `holt`, it will come as a file `REVIEW-4.md` on this branch, and goes first.

Push only to this branch, vm/fix-holt, at least every 30 minutes (marked wip). Questions go in a commit message
or a file `QUESTION.md` here, never to the owner. No full gate, no `cargo mutants`, no merge of any other branch.

## For each task

1. First a test that fails on the code as it is, seen to fail; then the change. A test on each side of every
   condition the change adds.
2. Where a number is right or wrong, hold it to `crate::oracle`, scipy or a definition written out in the test,
   never to the crate's own arithmetic.
3. No row count as a guard, no new state unless the task says so, `SCHEMA_VERSION` stays as it is.
4. If a saved 2.2.0 state would go on differently, or a frozen fixture or a golden digest moves, do not
   regenerate it: write `EXCEPTION-<task>.md` with what moves, by how much and for whom, and go on to the next.
5. A CHANGELOG line under Fixed. These entries are not in this branch's docs/records/PLAN.md: leave the plan
   alone, the merge settles it. No reader-facing doc or error message names a task number.
6. At the end `scripts/quick.sh --extended` and the lints on the final commit, with its counts in the message;
   delete this brief in the last commit; begin that message with "Done: 1031, 1032, 1034 to 1038".

## The tasks, in this order

- 1031. **`dcc`'s fit can stop at the corner a = b = 0 below a better point** (from the reading of the survivors' tests, 2026-12-24; in 2.2.0). `b` has no information there, `solve_small` gives nothing and the fit breaks off, though the likelihood still rises in `a`; it goes on only where `project_into` leaves `a` a residue such as 1e-16, so the platform's last bits decide. A port: 37 of 400 short streams (12 to 80 rows), by up to 1.39 in the likelihood ratio. A start is delayed, none is wrong. Set a coordinate held at 0 to exactly 0, and step in the parameters that have information. S.

- 1037. **Labels that come past the window leave 21 bytes of state that depend on the chunks** (from the review of 998, 2026-12-24; older than it). Under `label_clock` and `window_size`, a label come too late to be learned: the state's bytes differ between one chunk and many. Find the field, see whether an output reads it, and make it the same (hard rule 3). S.

- 1034. **A `leaf_interval` very near 1 all but hangs validation** (from the reading of the survivors' tests, 2026-12-24). `min_window_for_coverage` steps down a row at a time over the rounding: 9,537 steps at a coverage of 1 - 1e-10, about 2.5e8 at 1 - 1e-12, 1e10 or more past it; its answer is also short (99,999,998 for 99,999,999 at 1 - 1e-8). Compute it exactly from the double's bits, without a loop. XS.

- 1035. **`hoeffding_tree_classifier`: a value clipped to 0 reads as a zero, and a mixed feature's statistics hang on when its first zero came** (from the same reading). (a) `first_mix` and `mix` read "all zero so far" off observers whose values were clipped, so a nonzero value clipped to exactly 0 counts as a zero, and a true one after it is not seen as a mix. (b) Before the first zero the nonzero statistics are copied from clipped observers, after it they take raw values, where the comments claim the two are the same: with one outlier of 1000 among 40 rows the class mean is 5.18 or 54.8. The clipped form is the one that keeps an outlier out of a leaf, and is the likely answer; settle it, one form before and after. S.

- 1036. **`PooledClipPlan` is not `clip_to_pooled_span` to the bit where the pooled sum of squares is subnormal** (from the same reading): values near 1e-162, no practical size. Take the exact path there, or correct the comment. XS.

- 1032. **The regression trees' split guard can come a row late** (from the same reading; in 2.2.0). `ObsKishGuard::arm` reads `dw2_0 > 0.0 && dw2_0 < min_dw2`: where the squared weights since the last attempt are lost in rounding, `dw2_0` is 0 and the guard arms, so a split is tried a row after a scan would, and a save and load just before that row moves it. One feature at 0, grace period 2, weights 1, 1, 400,000 of 1e-8, then 6e-3. Test `dw0 > 0.0` in its place. XS, with the tests of batch AI.

- 1038. **`hst` can withhold its whole second window at `window_rows` equal to `min_weight`** (from the reading of the survivors' tests, 2026-12-24; in 2.2.0). Where the first window holds more rows than the warm-up buffer, the replayed root mass can land a rounding under the weight learned, and `score_against` holds it to `min_weight`. Ten trees of height 8, 2 learned features, a buffer of 7,513 rows, `window_rows = min_weight = 10000`: a root of 9999.999999998701, and no score until the third window; 12,000 and 20,000 the same, 8,000 and 25,000 not. Hold the gate to the weight learned, which the state counts, or scale the replay so that its root is that weight. XS.

1032's change is one line in `ObsKishGuard::arm` (hoeffding_tree/qo.rs or beside it): `dw0 > 0.0 && dw2_0 < min_dw2`.
A survivors' session describes the input that shows it in the message of commit 623ab5b35 on vm/survivors-m.
For 1038, a test at window_rows = min_weight = 8,000, 10,000, 12,000, 20,000 and 25,000, and one where the
window is truly under min_weight and must still withhold.
For 1035 write down first which form is right and why (a leaf's statistics must not depend on when its first zero
came, and an outlier must not enter them unclipped), then make it; push that reasoning in the commit message.
Three of its mutants (`first_mix`, `mix`) are held by it: your tests should settle them.
For 1034, `min_window_for_coverage`'s mutants likewise.
