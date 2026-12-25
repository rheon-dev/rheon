# Next: the review of 1053 (three musts)

"Done: 1070" (1070, 1074, 1045) is received; it is being reviewed. The review of 1053 is in
`REVIEW-1053.md`, with its scripts `review-1053-*.py`. The algorithm is accepted; please make
these changes, a test first for each, a test on each side of every condition you add.

1. **M1.** Where no set passes every check, `project_exact` returns the point of least
   objective among the sets that pass the slack check, whatever their multipliers. Correct the
   doc at `linalg.rs` 533-536. Tests: draws that land on an edge at conditions 1e6 to 1e10, and
   the review's problem by name.
2. **M2.** An exception to hard rule 5 is needed after all. Write it as `EXCEPTION-1053.md`,
   as `EXCEPTION-982.md` is written: the kept files `v72/` and `v75/` `garch_started` and
   `garch_skewt`, what continues, what moves, and the measurement on saved states that reach
   an exact solve. Give also the question for the owner, in plain words, under 80 words. The
   owner has not granted it: do not relax the check yourself. Correct the CHANGELOG's
   "at most 2.3e-7": it is what the streams tried showed, not a bound.
3. **M3.** Both cheap forms of the review, neither of which may change an answer: keep the
   elimination's factors and replay them on each residual (the same bits, one factorization a
   set), and try first the set of limits active at the sweeps' end point. Then count
   factorizations a call as the review's table does, before and after, and time GARCH-X with
   three inputs at 0. PLAN 1027 (another branch) sends many more projections through this path.
4. O1 to O3, where they are as cheap as they look.

Close with `quick.sh --extended` and the lints, delete this file, `REVIEW-1053.md` and
`review-1053-*.py`, and end with a commit titled "Done: 1053 review". Push at least every
30 minutes, to this branch only.
