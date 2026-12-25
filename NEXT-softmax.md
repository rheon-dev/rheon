# The softmax rule: E, with one change

The answer to "Question: E, or another of the rules?" (62d61788b). REVIEW-softmax.md has the whole judgement; read it first. Its text is a reviewer's: check
what it states before building on it, and write "Question:" where it does not hold.

**Ship E, with `2.0 * q` in place of `2.0 * q - h_mean`** in `GradHessStats::curvature` where `h_mean + lambda_value < q`. `2q - h` is safe but sits at the edge
near an even margin: a 50/50 leaf at lambda 0 does not settle in 400 attempts, where `2q` settles in one or two.

Do:

1. The change, with a test that a 50/50 leaf lands on margin 0 at lambda 0.
2. Tests on both sides of `h + lambda = q`, for a step up and a step down; all trees stepping at once on leaves of mixed scores; a leaf certain of its
   class with 1% of another; the values of lambda the review names.
3. Two classes follow the same rule by direction (h stands where the step moves the margin away from 0), as it costs no state. If that moves a two-class
   log-loss for the worse beyond its paired standard error, write "Question:" with the figures.
4. The schema stays 76, against the review's point 4: no release has carried 76, so its layout may change. Regenerate the current fixtures and golden that move, and
   say which. No `v72` or `v75` fixture may move.
5. The figures again, for B, C, E and E with `2q`: log-loss over the 50 seeds with **paired** standard errors of the differences, the swing cases, instructions
   a row. If E with `2q` is worse than C beyond them, ship C, which is as sound, and say so.
6. Read `loss_change(v, u)` where a cut's two sides step in different directions: each side must use the curvature of its own step. The review did not check it.
7. State the state's growth where the guide states the model's size (16 bytes a bin, 32 a leaf, more than two classes only) and in the CHANGELOG.
8. The claim that no step raises a leaf's loss: say in the docs what is proved (one leaf stepping alone) and what is only checked numerically (all trees at once).

Then close as NEXT-1076-review.md asks, with every other item of it: delete the softmax_*.py scripts, the patch, the counterexample file, EXCEPTION.md (its text goes to
`docs/records/STATE-CONTINUATION.md` as the 111th exception), these notes; `scripts/quick.sh --extended`, clippy on the workspace, fmt; a last commit titled "Done: 1057 and 1076".
Push at least every 30 minutes, to this branch only.
