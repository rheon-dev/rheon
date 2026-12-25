# Batch CR, after BY: `Rls::merge_info`

`survivors-cr.txt` holds 1,440 mutants of one function: each replaces the whole return value of `Rls::merge_info` (`rls.rs`) by another
made-up tuple. No unit test of the module calls it, so all survive the module's tests. They need tests of what it returns, not 1,440
runs.

1. Write the tests first, in a file of their own: on a fitted `Rls` whose every part differs from 0 and 1 and from its neighbours
   (several features and targets, unequal weights, a decay), each of the parts it returns against its definition: a dense solve by
   `crate::oracle`, or sums over the rows written out. Hold every field on its own, both values of the flag, and each `Err` it can give.
2. Say in the commit message, field by field, why no tuple in the list can pass. Prove it on a sample: run cargo-mutants on 60 lines
   drawn evenly over the list, with both flags and all the lengths of the vectors among them. No other line needs a run of its own.
3. Then look for other callers' views of the same function (`gramfit`) that the tests should reach, and the 15 lines around it.

The rules are BRIEF.md's. Push at least every 30 minutes; "Done: CR" when it is finished. Delete this file and the list in the last
commit.
