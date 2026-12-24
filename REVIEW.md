# Review of the bounded solver at bebc0ebd5: not ready

An independent review compared `qp.rs` at bebc0ebd5 with the old file (4ea9419cb, the same as 2.2.0's) on 1.12 million problems against an exact
oracle (rationals, every active set). The rebuild is right in the main: "converged but wrong" falls from 22.7% to 9 problems in 600,000 of wide units,
and from 2.2% to none in ordinary ones; it does not cycle; ordinary fits that were right move by a few ulps, mostly towards the exact answer; the
brief's cases are cured; frozen states go on to the bit. What is left is below. This file and `review/` are not for merging: delete them in the last commit.

`review/`: `oracle.py` (the exact oracle and the bindings), `repro.py` (R1 to R4), `cases.jsonl` (182 failing problems: `why` says which way; `new`
and `old` hold both answers and the exact miss), `harness/` (both solvers as a cdylib: put your `qp.rs` over `src/qp_new.rs` without its test modules,
`cargo build --release`, and set `QPHARNESS` to the library's path).

## Required

1. **A marginal ray ends the solve at its start (R1).** Where a direction has no curvature and a slope between 1 and 100 times
   `GRAD_TOL * size`, nothing ends it and the solve breaks off before any step: H = [[1,.5,.5],[.5,1,1],[.5,1,1]], rhs = [1e5,1,1],
   coef_max = [2e5,inf,inf], no ridge: MaxIter at [0,0,0], where the old one gave the exact answer. At rhs[0] = 1e7 it is Failed. It depends on
   units (R3: columns rescaled by powers of 4 turn Converged into MaxIter). 139 of 200,000 ordinary collinear fits without ridge end unsolved, 23 of
   which the old solver had right. Every caller serves such a fit. A slope that rounding cannot tell from 0 is not evidence of an unbounded problem:
   go on over the other directions and leave the flat one where it is, or as you derive it. The test
   `a_slope_no_curvature_stops_is_unbounded_only_past_rounding` pins today's behaviour and must change with it.
2. **MaxIter at the exact optimum where `coef_sum = 0` (R2).** H = [[2,3],[3,5]], rhs = [3,-3], coef_min = [-1,-2], coef_max = [0,1]: the second
   correction leaves 5e-324 and `on_sum`'s relative tolerance underflows to 0. 30 of 20,000 zero-sum problems. The sum's tolerance needs the scale
   of its terms (|a_i| times the coordinates' own size, or the box), not only of what is left.
3. **Converged past the stated bound**: 9 of 600,000 (all collinear, no ridge, a sum, open bounds), a gradient's miss of 1e-9 to 7e-6, through
   `allow_step_rounding`, whose `y_max` counts the start. In `cases.jsonl` as "converged past the bound" (the ones from `out_deg*` are fully
   degenerate problems: cure those that share the cause, and say which do not).
4. **The CHANGELOG** says what was measured, and the search that measured it is in the repository or is not cited. "3 fail, each a 0 left at 1e-16"
   and "one problem is reported unsolved" are not what the review measures. State that right fits move, by how much (720 of 120,000 past 5 ulps, 592 of them
   nearer the exact answer, 57 further), with a test that holds the stated bound on a saved state that moves (rule 5, tier b; no exception is needed).

## Also do

- **What an outcome means.** MaxIter now covers "off the sum" and "the start, never optimised", and every caller serves it. An answer that is not
  feasible, or that no step improved while it is not optimal, is `Failed` (the caller then keeps its last fit); MaxIter stays for a feasible, improved, unfinished one.
- Failed where an optimum exists, coordinates without a moment under a sum: case 15607 in `cases.jsonl`; the old solver had 67 of 74.
- R4: a vertex start is accepted where the two moments agree to 1e-11 (rhs near 2e10: [1,0] for [0.8,0.2]).
- A coefficient whose optimum lies on its bound should be the bound itself, not 1e-16 beside it.
- The checker in `qp_optimality_tests.rs` tests the solver's own criterion with looser thresholds: add the distance to an optimum found another way (the
  active sets enumerated, as `oracle.py` does, on small problems), and seed it with `cases.jsonl`'s kinds.

Cost is fine: the same iterations, 5 to 13% faster cold, up to 20% slower on a warm simplex of 3; state that.
Done when all 182 cases and R1 to R4 are right or explained one by one, a fresh search of 200,000 problems of each kind finds no "converged but wrong" and no
unsolved problem the old solver had right, and the usual closing checks pass. Then `Done:`.
