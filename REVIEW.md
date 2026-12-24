# Review of `holt` at 25056b71d: not ready

What holds: at one weight the new trend is right (1.00 to 1.06 of the exact filter's error, where 2.2.0 is 1.2 times it to unbounded); an even clock
at one weight does not move; chunks, save and load, zero-weight rows, sessions, embargo and `gap_cap` are sound; the statsmodels oracles pass.
`review/` holds the reviewer's scripts (`lib.py` reads HOLT_PY, HOLT_REL and HOLT_NEW: an interpreter and two unpacked packages) and
`EXCEPTION-DRAFT.md`, which you complete. Not for merging: delete this file and `review/` in the last commit.

## Required, by weight

1. **The trend's weight must be the decayed clock alone.** In the exact filter and in discounted least squares the slope's gain over the level's is
   `P_bl / P_ll`, which does not hold the row's own weight; `V = sum(lam^age * w * s)` does. Tied or close rows of unequal weight run away, worse
   than 2.2.0 (half-life 50, error over the exact filter's, 2.2.0 -> yours: whole stamps with the light row first 1.01 -> 3.7e9; whole stamps, lognormal
   weights of sigma 2, 18 -> 1.6e7; pairs a stamp, light first, 1.5 -> 4e6; `exp3.py`). Take

       V' = lam_b * V + s,    b' = (lam_b * V * b + (l' - l)) / (lam_b * V + s)

   At one weight it is your recursion; tied rows no longer depend on their order; a row of weight 2 is two rows of weight 1; the same cases give 1.00 to 1.6
   (`exp2.py`, numpy only: derive it once more yourself and check it in the build). It moves outputs on an even clock at uneven weights (2.2.0 1.22 and 17
   times the exact error at sigma 1 and 2; this form 1.00 and 1.20): accepted, the CHANGELOG and the exception say so.
2. **The load must not read a row's weight as the history's.** On an even clock with uneven weights loaded forecasts move by up to 3 noise standard
   deviations (`exp6.py`, `exp9.py`). `(1 - lam_b^span) * s / (1 - lam_b^s)` from the next learned step, exact on even clocks (`exp12.py`).
3. **The level's weight in the known and heuristic starts** has the fault you cured for the trend, and is the larger one: hourly rows on a clock in seconds
   forecast with an error of 8.1 against 1.55 on a clock in hours (`exp5.py`). It is cured in this release, so that saved models move once. On an even
   clock it saturates at the first step between two learned rows. On an uneven clock one step cannot give the rows' rate: derive the form first (what a
   start claims about its past, in clock and in rows, and how the rows that come correct it, with no row count), put it in DESIGN.md with numbers from
   simulation, write "Question:" and go on with 1, 2 and 4. The answer comes within the hour.
4. **Finish.** A noise test at uneven weights and one at shared stamps with the light row first; `the_trend_is_the_levels_move...` pins the wrong
   definition; a fixture for the marked (negative) weight, a form new in schema 76; the CHANGELOG's "within 1%" holds only at one weight without shared
   stamps or long gaps (3 to 9% there); each fixture's move listed; `tests/test_released_state.py`'s entry for `holt` prepared and marked as waiting
   for the owner's grant; BRIEF.md and FINDING.md out of the tree at the end.

## Also do

- The warm start serves its third row from a slope through two rows: off by 2e4 standard deviations after a first step of 1e-4, in 2.2.0 too (`exp11.py`).
  Guard it by the slope's own uncertainty, never by a row count; if that is more than a small change, say so and it becomes a task.
- Restore accepts a NaN trend weight: refuse it.

Your own two points: the known and heuristic starts' new trend weight is right. The failing `sgt` test is not yours and is filed.
Then the closing checks and `Done:`. A fresh review reads the result, and only then the owner is asked.
