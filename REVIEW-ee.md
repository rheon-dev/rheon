# Review r, batch EE: 1a61c00b1..267dad4ad (qp.rs, 108 mutants)

By git only; nothing built, no mutant run. Read whole: qp_start_choice_tests.rs, qp_start_tests.rs, the 2 new entries, `Gram`, `shifts_forget`, `solve_ridge_qp_of`, `forgets_its_start`,
`lower_is_definite`, `solve_with_fixed_columns`, `EwRidge::solve_bounded` to line 225. Read in part: constraint.rs (`project`), qp/solve_tests.rs. Not read: the active-set solver in qp.rs, qp_mutant_tests.rs,
qp_tests.rs, prior.rs. Script: ee_check.py.

## Must
1. scripts/mutants_equivalent/rheon-core-qp.toml, both new entries (`let asked = ...`, qp.rs:623, `&&` to `||` and `>` to `>=`) | not equivalent. `asked` is a cost guard ("Asked only where the answer
   chooses anything"): the mutants run an elimination, k^3/3, that no arm reads. The batch's brief says a broken fast path is not equivalent and is held by a counter. None is needed: `Gram.forgets` is
   `None` until asked, and a child module may read it. Change: a test through `solve_ridge_qp_of` with `let mut gram = Gram::new(false)` and no earlier fit: `gram.forgets` is `None` after ridge 0.1 with no
   prior (catches `||`) and after ridge 0 with a prior (catches both), and `Some(_)` after ridge 0.1 with a prior. Delete both entries; TESTING.md's count goes back to 2543. Not run: read from the code.
2. same entries, "`forgets` true implies definite" | false at the bottom of the subnormals. a = [18u, 0, 3u, u], u = 5e-324 (determinant 9u^2, definite), ridge 0, a prior, no earlier fit: `forgets_its_start`
   is true and `lower_is_definite` false (its l10^2 = u/2 rounds up to u), so `work.singular` is true in the original and false in both mutants. 29 of 20,000 random pairs at 1e-323, none from 1e-320 to
   1e300, none of 6,000 Grams of k 2 to 8 with scales over 280 decades. Of no weight in use, and the original is the wrong one there, so pin no test on it. Goes with item 1; if the entries stay, qualify them.
3. BRIEF.md, caught-ee.txt, survivors-ee.txt and strip_tests.py are at the root of the branch | delete before the merge.

## Optional
- qp_start_choice_tests.rs:1-5: "the earlier fit only where the answer forgets it, else the point the ridge and the prior pull to" is not what the first test holds: a curved system with a prior and no earlier
  fit starts from zero. Say "with no earlier fit, zero on a curved system". The module docs of qp.rs ("Elsewhere the start is the centre of the penalty") leave that case unsaid too.

## Checked and fine
- Production: one `#[cfg(test)] mod start_choice_tests;` block. No behaviour can move.
- Entries' match: the line has one `&&` (column 54, as given) and one `>` (column 48); each entry covers its one mutant only. The rest of the reasons holds: with no earlier fit the start is the same, and the
  cached answer is a function of the matrix and the shift, which every reader of one Gram shares.
- Lists: 105 caught + 2 + 1 unviable (`QpOutcome` has no `Default`) = 108, the brief's qp.rs lines exactly. 2545 entries counted in the files.
- The start choice was ported to Python with 23 mutants of lines 623 to 638: the new tests catch 21, all but the two entries above.
- Platform: only products, quotients and `sqrt`, correctly rounded everywhere; `2 * sqrt(s2)` is `sqrt(4 * s2)` to the bit. No `powf`, `ln` or `exp`. Fast.
- No expectation is copied from the code's output. The tests take `START_CURVATURE` from the code; qp_start_tests.rs holds it to `sqrt(4e-11)`.
- No test pins a wrong behaviour.

## Recomputed (31), all agree
The 15 starts, each side of the threshold decided by the exact smallest curvature (mpmath: 1e-9, 9.99e-4, 1, 0, 7.49994e-6 against 6.32456e-6); the 4 + 4 `want`s at 1.01 and 0.99 of the shortcut's
threshold; the 2 between the thresholds; the 6 of `every_shift_must_be_above_twice_the_bound_of_its_entry`.

Names and comments that do not state the behaviour: 1 (the file's header).
