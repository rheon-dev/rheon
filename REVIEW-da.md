# Review DA: multinomial/fit.rs, 540b67197 against 584bd99fa

Production code: only `#[cfg(test)] mod arithmetic_tests;`. Nothing can move.

- must: scripts/mutants_tolerated/rheon-core-multinomial.toml:109-147, the `exact_scale` entries `&& with ||`, `> with >=` and `* with +` on `let t = if t > lo && t < hi ...`: the reason is false. The secant also lands on `lo` by underflow, and then the mutants return 1.0, 1.0 and 51 where the code returns `2^-40`. DH's `the_exact_step_of_a_root_under_its_width_halves_down_to_it` fails all three. Remove the three entries when DH is merged. (Recomputed in a Python port, not by a cargo run.)
- must: same file, the fourth entry, `< with <=`: DH does not catch it and it stays tolerated, but "every one ends at the same bits" holds for its seeds only. It differs where `ψ'(1)` is negative and tiny beside `g'Δ`, so `t` rounds onto `hi = 1`: z = (0, 0), dz = (36.72438391629121, 0), y = 0, w = 1, no top-up, gd = 18.362191958145605, h0 = 8.822112670096404e-15 gives 0.9999999977955267 against 1.0. Make it `kind = "below-error"`, with the size: `t` moved by at most 2.2e-9 in 200,000 one-row steps built to reach it (761 differ), both ends inside the stop `|ψ'| <= 1e-14 g'Δ`.
- must (merge): BRIEF.md, caught-da.txt, survivors-da.txt and strip_tests.py are still on the branch. Remove them.
- optional: fit/arithmetic_tests.rs, `a_root_at_the_brackets_width_stops_the_search`: the comment says a root within `1e-12` of 0; it is 1.7996e-12 (mpmath). Say "about 2e-12".
- optional: mutants_equivalent, `factor_in_place` `&& with ||` and `> with >=`: true for `m >= 1` only (at `m = 0` the mutants return true). Every caller has `m >= 1` (`C >= 2`, a coefficient a class); say so.
- optional: `a_direction_that_does_not_rise_is_taken_whole` repeats cost_tests.rs `the_exact_step_is_whole_without_a_root_inside`; it adds `h0 > 0`.

Equivalent entries, derived: all 4 true. `add_full_info`: the slice gains one element, at most index `b*kt <= (a-1)*kt` of the row, and `zip` stops at `x̃`. `factor_in_place`, both: the first pivot at or under 0, or the infinite pivot, is refused; no caller reads the buffer after a refusal. `exact_scale` `h0`: only -0.0 parts them, and adding `rest` gives the same sum.

Fragility: with `exp` moved at random by up to 3 ulps, every exact-step test still passes: 3000 roots within 9e-13 of bisection (1e-8 allowed), nearest `ψ'(1)` to 0 is 3e-5, 5.9 reads a root and 9 at most, bracket-width root under 2.7e-12 in at most 9 reads (under 10 allowed, the tightest). Blocks within 2.7e-15 (1e-14 allowed).

## Merging DA, DH and DB (the same section in all three files)

- must: `git merge-tree` conflicts, each pair, in docs/TESTING.md (the counts) and scripts/mutants_equivalent/rheon-core-multinomial.toml (all append at the end: keep every entry, 4 + 1 + 1). DA and DH also conflict at the end of multinomial/fit.rs: keep both module lines. DA and DB conflict in BRIEF.md; DH and DB in the two tobit lists, which comes from their bases, not from these batches.
- must: recount docs/TESTING.md from the merged lists (`test_testing_md_counts_the_lists_it_describes`). These batches add 6 equivalent entries, and 1 tolerated once DA's three are removed.
