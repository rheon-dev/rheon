# Review m, batch EI: 1d07989a0..5b129bd6a (robust/older_squares.rs, 61 mutants)

By git only; nothing built, no mutant run. Script: l-m-o/ei.py (`step` and `sum_of_squares` ported to Python doubles). Read whole: older_squares.rs, older_squares_tests.rs, older_squares_edge_tests.rs, the entry, `pow_n`.
Not read: robust.rs's caller beyond a search for it.

## Must
1. scripts/mutants_equivalent/rheon-core-robust.toml, `if mid <= lo || mid >= hi {` (`||` to `&&`) | the value claim is true (below), but the reason itself says "the break only saves passes", and the batch's brief says a
   broken fast path with an exact fallback is not equivalent and is held by a cfg(test) counter. The mutant runs all 200 passes where the original takes 45 (n = 500, half-life 1000). Change: count the passes in `step`,
   and assert under 110 in `a_gram_that_took_every_row_gives_the_step_of_a_clock_of_other_units` (the most in 110,217 searches at rows >= 1 is 105); delete the entry; TESTING.md's count goes back to 2585.
   If the coordinator prefers to keep it, as kalman's and ordinal's "only saves the work" entries are kept, the reason needs no change.

## Optional
- none.

## Checked and fine
- Production: one cfg(test) module declaration. No behaviour can move.
- The entry's value claim: 200,000 random states, 110,217 of them searching, none differs. By reading: `mid == hi` fails the test as it did when `hi` was set (or at the start, for the first `hi`); `mid == lo` keeps `lo` or sets
  `hi = lo`, where both forms stop. Under rows < 1 neither form breaks. The line has one `||`: it covers that mutant only.
- Expected values come from the definition (`Σ λ²ᵃ` summed) or by hand, not from the code.
- Seven mutants of the search (the mean's `+` to `-`, `*`, both operators of `0.5 *`, the two comparisons of the stop, the test's `<=`) each miss by a relative 0.48 or more against the 1e-9 allowed; the original is within 2.2e-14.
- Exact equalities (no decay; one row) use sums, products and `pow_n` only, exact on every platform. Fast.
- TESTING.md's 2586 is the files' count; DW changes the same line from another base, so take the merged files' count.
- No test pins a wrong behaviour.

## Recomputed (25), all agree
The 12 of the first test, 3 with no decay, 3 of no weight or no rows (by hand), 1 of a Gram without squares, 6 of the 1e-9 share.

Names and comments that do not state the behaviour: 0.
