# Batch DR: the second reading of your batch CV (tests and lists only, no library code)

Reset to this branch: your batch and all other read batches are merged in it. The tests are sound.
Five reasons in the glm lists are not (`REVIEW-j-cv.md` has each case and its numbers):

1. Equivalent, `join`'s `&&` -> `||`: false where `ridge * mean_square` underflows to 0. Write the
   review's case as a test (no intercept, ridge 1e-10, x = 1e-160), show that it catches the mutant,
   and delete the entry. If it cannot be reached through a learned row, move the entry to tolerated
   and say why.
2. Equivalent, `w2_sum > 0.0`: a late row's weight is decayed and has no floor. Test it on a weight
   near 1.5e-162, or move it to tolerated with that reason.
3. Tolerated, `d_i > d_max`: the review built two rows tied to the bit whose deletions move the fit by
   0.011 and 4.89, so the decision flips. Make that a test: with the right answer from the definition.
   If the original's own choice on the tie is the wrong one, do not change the code: write a
   "Question:" in the commit message with the case.
4. Tolerated, `moved > sqrt(CUT)`: catch it by a case at exactly 1/4 if you can build one; otherwise
   say how large the effect is and when it ends.
5. Tolerated, `capped`: state the size (last bits, and why).
Then the review's two optional items if they hold up.

Close with docs/TESTING.md's counts, `tests/test_mutants_report.py`, fmt and clippy on what you
touched. Delete this file and the review, and end with a commit titled "Done: DR". Push at least
every 30 minutes, to this branch only.
