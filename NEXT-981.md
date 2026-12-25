# 981's review, and the order of work (not for merging)

REVIEW-981.md: not ready. The cure is exact for one wild value of one size, and wrong on an ordinary target that holds 0 (the window starts over, `weight_sum` 19 to 1, where 2.2.0 is right), on two
values of different sizes, past 1e14 spreads, and across a save. So the two halves of this branch part:

1. **First, 981 comes out.** In one commit take 981's code, tests, docs, CHANGELOG entries and list entries off this branch, and leave 906's (`rls`, `center`, and `holt`'s) whole. Nothing is lost: the
   parent commit keeps it, and reverting that one commit brings it back. Name the commit "981 taken out". `git diff` against the base should then touch no `window.rs`, `window/`, `gaps/rebase.rs`, or
   `*/settle.rs` file.
2. **Then NEXT-906.md**, and "Done: 906, reviewed". 2.3.0 waits for this one.
3. **Then, only then, 981's design, no build.** The review's should 8 is to be weighed first: a ring whose snapshots each stand on their own origin, a new one opened at the row whose deviation is
   2^26 of the window's, never adds a wild row to the ordinary ones, so there is no loss to detect, no window to start over, nothing to guess about a held column and no guard. Against it stand musts 1 to 4 of the
   review (a run a target, the rebuilt-from scale in the state, schema unreleased at 76). Compare both by port (PORT-981.py is the reviewer's, with an exact window beside it) on every stream of the
   review: errors against the exact window, state in bytes, instructions a row. Push DESIGN-981.md with "Design: 981" at the head of the message and stop there.

Push at least every 30 minutes, `(wip)` until done.
