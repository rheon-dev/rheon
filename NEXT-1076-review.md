# The review of 1076 and 1057 (`REVIEW-1076.md`)

1057 is right as built, and 1076 is right for two classes. What is left, in this order:

1. **M1, softmax** (before 2.3.0; the model is in no release, so its fixture and golden may move):
   the row's condition is `h + lambda_value >= 0.5 * trees * c`, with the early return's bound a
   tree count. Test first (three classes, a certain start, then rows of two classes at 50/50 and
   70/30, at 0, 0.01 and 0.04). If the test passes on the present code, stop and write a
   "Question:" in the commit. Measure what moves at the default 0.1 and the log-loss on the oracle
   streams, before and after. The four `.py` files are the review's models of the rule.
2. **O1** with it (bring `c`, not `c - lambda_value`), before any fixture is regenerated: then
   regenerate the `sgt_*` fixtures and goldens that move, and no others.
3. **O2** (no `Vec` a learned row; pass the logits the caller has) and the cost a row, before and
   after, as instruction counts.
4. **M2, M3, M4**: the comment and margins at 4.46; the CHANGELOG, `clustering.md` and
   `_spec_sgt.py` under the new condition; the one clause in 1057's two texts, with O5 and O8.
5. **O7**: a row with the last walked bin at 8 and one at 9.
6. `sgt/tests.rs` `a_bin_without_hessians_holds_the_moments_of_one_that_has_them` fails on your
   machine on this branch and its base, and passes on arm64 macOS. Find why (x86's fused operations or
   the test's tolerance) and mend whichever side is wrong.

Tests on both sides of each condition. Leave EXCEPTION-1057.md's question as it is: the owner is
being asked. Finish as before, delete this file, the review and the four scripts, and end with
a commit titled "Done: 1076 review". Push at least every 30 minutes, to this branch only.
