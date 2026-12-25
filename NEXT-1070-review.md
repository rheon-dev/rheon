# After 1053: the review of 1070, 1074 and 1045 (`REVIEW-1070.md`, part A)

All three are sound. Finish the 1053 review first and push its "Done:", then:

1. **A1** (must): `lowest_along` takes the ray's own rounding for curvature. Test first, with the review's
   problem at slopes 1e-30 and 1e-33; the cure tried in the port is in the review (`qp.py`, `QP_CURE=2`).
   If the Rust solves the problem as it is, stop and write a "Question:" in the commit.
2. **A2** (must): the CHANGELOG's "all with `ridge=0`" and its `Moves:` line; the unstandardized case at a
   ridge of 0.01 as a test (the equal split, by symmetry).
3. **A4**: `solve_tests.rs`'s test of 7 iterations is on the merged branch and not on yours. Put the review's
   replacement problem (7 iterations on both codes) in a test file of your own, with the reason; I mend the
   old test at the merge.
4. **A5**: one sentence in EXCEPTION-1019.md naming 1070 as a second cause in the same fits. The owner has
   granted 1019's exception (rule 5's number 110); I tell the owner of the sentence.
5. A3's words (the status's docs, the test's comment) and A6 (name the one problem). A7: leave it, I file it.

Tests on both sides of each condition; `qp`'s and `ewridge`'s tests, frozen fixtures, golden, clippy, fmt.
Delete this file, the review and the `.py` files. End with a commit titled "Done: 1070 review". Push at least
every 30 minutes, to this branch only.
