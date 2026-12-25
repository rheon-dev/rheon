# After the review of `rls` without a prior and `center` (not for merging)

REVIEW-906-rls.md has the whole of it. `center` is accepted as it is. `rls` without a prior is sound, with two faults in the code to cure first:

1. **Must 1, the rounding cut.** `2^-26` reads real signal as rounding: a trend on epoch seconds at a half-life of 10 is 3.0 noise deviations off where 2.2.0 is 0.31 off. Put the cut at the
   rounding's own size, as the review gives it (code, tests on both sides, wording of the docstring, guide and CHANGELOG). The review ported it and did not build it: check in particular
   `W / m` as the count under very uneven weights and after a gap, and that no pivot is built from rounding over 20,000 rows. If one is, raise `FOLDS`, not the form.
2. **Must 2, a held feature past the range of a double.** `ran_out` as given, in the decay-only branch and the decay of a row that is not learned, with both sides tested.
3. Shoulds 1 (the CHANGELOG sentence only; the guard is filed here as PLAN 1136, file nothing), 3, 4 and 5. Should 2 (a wrapper's base holds no pin) if it is small: say if it is not.

Not yours: musts 3 and 4. The merge with the wave, the unit sweep and the nine fixtures written again on a Mac are done by the coordinator, so do not write the fixtures again; list the ones that
move after 1 and 2. The other half, 981, is still in review: leave it as it stands unless you find a fault of your own.

Push at least every 30 minutes, `(wip)` until done. Delete these two files in the last commit, whose message starts "Done: 906, reviewed" and says what moves, what you ran and what you did not.
