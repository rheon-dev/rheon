# Batch EO's corrections (tests and lists only, as before)

The batch is read and merged, thank you. The two musts below, then the optional ones you agree with. The new test was not compiled: run it, and run its mutant (it must fail). Then the counts in docs/TESTING.md. The garch tests, tests/test_mutants_report.py, fmt and Clippy are enough. If a finding is wrong, say so with the reason. Delete this file; push "Done: EO corrections".

---

# Review l, batch EO: 723e5ed00..b4b9f772f (garch/linalg.rs, 180 mutants), merge base 7f294ec9c

Must 2, optional 5. No fault found in the crate. Nothing built or run in Rust. Scripts: eo-eq/lu.py, tie2.py, loops.py, pe.py (the functions ported to doubles).

## Must
1. scripts/mutants_tolerated/rheon-core-garch.toml, `lu_solve_refined`, `if nw > 0.5 * worst {` `> with >=` (kind "tie") | false. "None found", but such systems are easy to build (18,524 of 12,560,497
   drawn), and there the mutant can return an answer with no digit right. For `[[1, 0], [3, 7]] x = [1, 2^106]` the worst residual goes 1, 0.5, 0: the function returns `x1 = 1`, exact; the mutant returns
   `x1 = -6004799503160661`, its first equation not met at all. The doc comment settles the side: refined "while each step at least halves". Delete the entry and add to garch/linalg_lu_tests.rs:

   ```rust
   /// A step that exactly halves the worst residual is taken: here the first
   /// equation is missed whole, then by half of its terms, then met.
   #[test]
   fn a_step_that_exactly_halves_the_residual_is_taken() {
       let (a, b) = ([1.0, 0.0, 3.0, 7.0], [1.0, 2f64.powi(106)]);
       let alone = lu_solve(&a, 2, &b).unwrap();
       assert_eq!(backward_error(&a, &b, &alone), 1.0);
       let x = lu_solve_refined(&a, 2, &b).unwrap();
       assert_eq!(x[0], 1.0);
       assert_eq!(backward_error(&a, &b, &x), 0.0);
   }
   ```
   Only `+ - * /`, so it holds on every platform. The expected 1 is the first equation, `x1 = 1`.
2. same file, `size += (a * x).abs();` `+= with *=` | the kind (a loop) is right, the reason is not: a size "far too large" does not loop, it ends at the break or at 0. In 3,000 random systems all 508 loops had `worst`
   infinite. Replace the reason by: "an equation with a zero among its terms has a size of 0, so where it is not met to the bit `worst` is infinite; `nw > 0.5 * worst` is then false at every step, and the refinement
   repeats for ever".

## Optional
- same file, `project_exact` `< with <=` | input for it is easy to build (at a corner several sets often give one objective to the bit: 132 of the 205 random corner cases that reached `least`), so it is not
  "one no input can be built to reach". The two points then differ by at most 3.3e-17 of the start's size. Use `kind = "rounding"` and give that size.
- linalg_lu_tests.rs, `system` | `spread` is 0 in its only call. Drop the argument and the `powf`.
- linalg_lu_tests.rs, `the_elimination_is_the_oracles_solve` | the flat `1e-9 * size` is what docs/TESTING.md advises against; `oracle::solve_error(&a, &b, &got)` gives the derived bound for each entry.
- linalg_lu_tests.rs, `backward_error` | the same double expression as the code's `residual`. exact_tests.rs sums the terms by `oracle::sum`; do so here. (In exact rationals the three systems give 2.0e-9, 2.4e-9 and
  1.5e-9 alone, and 4.5e-17, 5.9e-17 and 2.3e-17 refined, so the assertions are true.)
- linalg.rs | a blank line before the next `#[cfg(test)]`.

## Checked and fine
- Production: only the `#[cfg(test)] mod lu_tests;` lines. The counter `FACTORED` was there.
- The four other loops: `>= 0` repeats at an exact solution; `==`, `0.5 + worst` and `0.5 / worst` repeat once the residual stops above 0 (over 1,800 of 3,000 draws each). A test can only time out on them. Columns 21 name the `*`.
- The walk's two tests by hand: multipliers 1 and 0 from both starts, so `None`; in the metric the sets are {2}, then {1}, at (0, 1/2) with a multiplier of 3/4: two solves, and three if a multiplier of 0 is kept.
- The five refused systems by hand. No equality goes through libm.

## Merge with wave-2026-12-23-4 (at 6f051bfd6)
- garch/linalg.rs, linalg_lu_tests.rs and the garch tolerated list: take the batch's. The wave changed nothing there, and no test file or module has the same name.
- ewclass (batch DW, in this branch's history): take the wave's; it holds DW with its corrections, and nothing in the batch's side is missing from it.
- mutants_equivalent/rheon-core-garch.toml: the wave's; it dropped two stale `collinear` entries that this branch still has. Git does this by itself.
- docs/TESTING.md conflicts: take the wave's and recount. With must 1 done: equivalent as the wave has it (2545), tolerated + 6.
- EQ appends to the end of the same tolerated file: keep both blocks.

Recomputed: the three systems' residuals before and after (6), the pivoting answer, the exact system, the walk's points, multipliers and solves (8), the five refusals.
Names and comments that do not state the behaviour: 0.
Not read: the older garch tests that the batch says catch most of the 180 (only exact_tests.rs's refinement and walk tests were); that they catch them is the batch's word.
