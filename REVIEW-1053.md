# Review of PLAN 1053: garch's exact projection

Ref `refs/vm/fix-967` at 23c967c16; the 1053 commits are 9ee8f731f, b9ffe7f91,
1c119439c, 21c649ec8 and 23c967c16 (the last changes no file). Line numbers are
the branch's. No cargo command was run: everything below is from reading the
code and from a port of `garch/linalg.rs` to plain Python floats, operation for
operation (`port.py`), judged against the optimality conditions solved in exact
rational arithmetic (`exactref.py`: every double is a rational, so there is no
tolerance in the reference).

## Verdict

**Not ready to merge: three musts.** The algorithm is right wherever it
answers, and far better than 2.2.0's. But it gives no answer where a limit is
met with a multiplier at or a rounding from 0 under a metric of condition 1e4
and up, where 2.2.0 answered; the claim that no rule-5 exception is needed is
wrong; and its cost with 1027 on top is unmeasured and can be large.

## What was measured

Errors are in the metric, so in standard errors (se) of the fit; D is the
distance from the point to its projection.

| Problems | 2.2.0 | 1053 |
|---|---|---|
| 4,000 random, garch's own sets (5 processes, 0-2 inputs, 0-2 shape ranges, variances 1e-16 to 1, condition to 1e12, points to 1e4 se off): `project_exact` over 1e-6 of max(1, D) | 471 (11.8%; the commit's 640 of 5,596 is 11.4%), 3 without an answer | 2, both at condition 1e11.8, the worst 4.6e-5 se; none without an answer |
| 237 built from a face with multipliers of 0 or 1e-22 to 1e-10 | 15 wrong | 0 wrong, 0 without an answer |
| 323 generic sets, plain or with a repeated row, a row times 3, a row an ulp off, a slab, an equality as two rows, a sum of two rows, n + 1 to n + 3 planes through one point (19 more were empty by a rounding and are left out) | 2 wrong, 1 without an answer | 0 wrong, 0 without an answer |
| 175 points 1e4 to 1e12 se off | 14 wrong, 9 without an answer | 0 wrong (worst 1.8e-11 of D) |
| 157 at condition 1e12 to 1e16, past the callers' ridge | 96 wrong | 23 over 1e-6, 5 over 1e-3 se, worst 0.04 se at 1e15+; 1 without an answer |
| 25 of the largest form (n = 13, r = 16) | not run | 0 wrong (2 not certified: the reference took hints only) |
| **6,000 that land on an edge** (a second limit met with a multiplier of exactly 0), D from 1e-3 to 100 se | the 99 beside: all answered | **99 without an answer**: 0 of 1,979 under condition 1e4, 4 of 1,027 at 1e4-1e6, 26 of 988 at 1e6-1e8, 34 of 1,012 at 1e8-1e10, 35 of 971 at 1e10-1e12 |

The callers' whole path (`project_metric`, then the push back), 2,500 random
problems: 2.2.0 183 wrong; 1053 alone 20 (to 23.6 se, all from sweeps that
rest short, which is 1027's to mend); 1027 alone 167; both 2 (worst 6.5e-5 se,
at condition 1e11.8). The Euclidean `project`: 18 wrong to 20 se without 1027,
0 with it (worst 3e-11). So the two together are right on problems in general
position, and 1053 should not ship without 1027.

Scripts: `t1_garch.py`, `t2_degenerate.py`, `t3_extreme.py`, `t4_paths.py`,
`t7_edge.py`, `t7b.py`, `t9_cost.py`, `t11_singular.py`; outputs `t1_garch.out`,
`t3.out`, `t4.out`. Interpreter: `/Users/hgilde/rheon/.claude/slots/2/.venv/bin/python`.

## Findings

### M1 (must). `crates/rheon-core/src/garch/linalg.rs:569`, doc at 533-536, and `project_exact`'s `None` at 514: no answer on an edge

What is wrong. `kkt` refuses any multiplier below 0, and its doc says
"Rounding needs no allowance: where one is 0 but for it, the set without that
constraint gives the same point and is tried first." That holds in exact
arithmetic only. In doubles the set without the limit gives a point that breaks
it by the solve's own forward error, about `eps × condition` of its size, which
passes the `1e-12` slack check (line 564) only while the condition is under
about 1e4; and the set with the limit reads its multiplier with the same error
and so with either sign. Where both fail, every set fails and `project_exact`
returns `None`. 99 of 6,000 edge problems do (table above); 5 of 6,000 with a
multiplier scaled to a rounding from 0 do as well (`t5_none_hunt.py`).

One of them, on garch's own set with `floor = 3.05548109928301e-23`:

```
x = [7.516236075786404e-16, -0.17704380627445154, -1.0608372147805585]
m = [5.2154257128078144e+42, 1.7284930426578403e+28, -4.9457786616532327e+27,
     1.7284930426578403e+28, 57285635150119.05, -16391282727190.818,
     -4.9457786616532327e+27, -16391282727190.818, 4690080271145.518]
exact minimizer [3.0571848209950107e-23, 0.3532853743468276, 0.0], beta >= 0 active alone, D = 53 se
set [beta]:        omega's floor broken by 2.9e-10 of its size; its point is 3.9e-7 se from the minimizer
set [omega, beta]: omega's multiplier read as -5.0e5;           its point is 2.8e-8 se from the minimizer
```

Both points are the answer to a rounding, and neither is taken. `t10b.py`
prints this and four more.

What the caller does then (question 2). `project_metric` (line 468) returns
the sweeps' point instead, the one it had just judged unfinished, and the
three callers (`fit.rs:1268`, `optim.rs:152`, `series.rs:759`) push it into
the set in the Euclidean metric where it is outside by `1e-12`. Nothing
counts or reports it. On the 99: the sweeps had stopped in 87, so nothing was
lost; in 12 the exact solve was the only answer, and the caller ended up to
0.15 se off (2 over 0.1 se, 5 over 1e-3 se) where 2.2.0, whose rule excused
small multipliers, was within 0.014 se on all 99. With 1027 on top 13 end at the
unfinished point, with the same errors (`t7b.py`). Past 0.1 se is correctness by the project's yardstick,
and it is a case 2.2.0 got right. It is rare in general position: none in
about 7,000 random problems.

The cure. PLAN 1053's own text has it and the code leaves it out: "where no
set passes, take the least objective among those that pass the slack check".
While enumerating, keep the least `(y − x)ᵀ M (y − x)` among the sets whose
point passes line 564's check, whatever their multipliers, and return it where
no set passes all. That is the definition the tests' own oracle (`nearest`,
`exact_tests.rs:32`) holds the code to, and it costs nothing where a set
passes. On the 99 it answers every one, at most 7.2e-6 se off; on 300 random
problems it agrees with the first passing set to 4e-10 se
(`t12_fallback_agrees.py`). Correct the doc at 533-536. Test first: draws that
land on an edge at conditions 1e6 to 1e10 (the construction is in
`t7_edge.py`: a point on two planes, moved out along `M⁻¹` times one normal),
each answered and within the oracle's bound; and the problem above by name.

### M2 (must). Rule 5: an exception is needed, and the commit says none is

What is wrong. 23c967c16 says "Every kept garch fixture continues to the bit
... No exception is asked for", and that `garch_started` and `garch_skewt` are
to be regenerated. The regeneration breaks a frozen check the commit did not
run. `every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`
(`crates/rheon-core/tests/state_fixtures.rs:1994-2000`) holds each kept file,
loaded then saved, to the current fixture's bytes of the same case, where the
two share a writer. Today `v72/` and `v75/` `garch_started` and `garch_skewt`
do convert exactly: their state bytes differ from the current files' in the
schema byte alone (checked on the branch). Regenerated under 1053, the current
files hold another fit (`theta[0]` 4.7e-8 off, a coefficient 7.67e-19 against
7.81e-19), so the four kept files no longer save those bytes, and the test
fails on macOS. The VM could not see it: its writer is not the fixtures', so
that check is skipped there, and the fixtures were not regenerated.

The same branch's `EXCEPTION-982.md` asks for exactly this relaxation for
`v75/bank_hoeffding_tree_leaves`. 1053 needs the same for four files.

Answers to question 3:
- That every 2.2.0 state goes on from the fit it holds: true. No layout
  moves, nothing saved is read under another meaning, and a step is identical
  to the bit until one reaches `project_exact`, which only sweeps that do not
  stop do. Tier (a) holds.
- That regenerating the two current files is covered by schema 76 being
  unreleased: true for those two files alone, since no release wrote a state
  of 76. Not true for the four kept files of 72 and 75, which 2.1.0 and 2.2.0
  did write.
- Tier (b): the CHANGELOG entry (`CHANGELOG.md:1553-1557`) states "at most
  2.3e-7 of a coefficient on the streams tried". That is measured on fresh
  streams, and it is no bound: 2.2.0's point could be thousands of se off
  (table above), so a state whose next step is solved exactly can part from
  2.2.0's continuation by as much. No test holds anything on a saved state
  that reaches the exact solve, and no kept fixture reaches one.

The cure. Write the exception as 982's is written (number it, in
`docs/records/STATE-CONTINUATION.md`, and count it in CLAUDE.md's rule 5): the
four files held to tier (a), or to the current bytes but for floats within a
bound measured on macOS; what continues (every step until one is solved
exactly) and what moves (the fit from that step on, to the right point from a
wrong one, with no bound on the old error); the measurement on saved states
that reach an exact solve, which the streams with inputs that moved can
supply. Keeping the old solve for old states is no real alternative, since it
returned points outside the limits. The grant is the user's.

### M3 (must, at the merge with 1027). Cost per call is about three times 2.2.0's and unmeasured; with many limits active it is milliseconds

What is wrong. `lu_solve_refined` (`linalg.rs:154-184`) eliminates the whole
matrix again for each refinement, so a set costs 2.7 to 3.2 factorizations
where it cost 1 (`t9_cost.py`, 3,000 problems; the count of sets is about
what it was). Per call: GJR without inputs 13 sets and 41 factorizations of
order 4 to 8 (15 before); FIGARCH 37 sets and 101 (35 before). Under 1053
alone that path is rare. 1027 sends about 70 times more projections through
it, and the count of sets grows fast with the limits active at the answer,
since sets are tried fewest first: GARCH with 8 inputs (n = 11, r = 12) and 5
active limits, which is three inputs at 0 beside two of the process's, is
about 1,200 sets of order up to 16, by operation count some 5 to 10 ms a
call, against a row's ordinary microsecond; the largest form (n = 13, r = 16)
took a median of 22,700 factorizations a call on my draws and 197,586 at
most. None of this is timed in Rust: the machine was not to be built on.

The cure. Before the push, time the merged tree (1053 + 1027) against 2.2.0
on a GARCH-X stream whose inputs sit at 0, and read the Budgets run; a budget
that must rise needs its `[[raised]]` entry and a CHANGELOG Performance line.
Two cheap forms if it is over, both leaving every answer as it is: keep the
elimination's factors and replay them on each residual (bit-identical, one
factorization a set); and try first the set of limits active at the sweeps'
end point, since any set that passes is the minimizer.

### Optional

- O1. `linalg.rs:178`: `nw.is_nan()` cannot be true. `f64::max` at 165
  ignores a NaN, so `worst` is never one; a residual that is not a number
  makes line 175 return `None` instead, and discards a finite `x`. Drop the
  test, and break at 175 rather than return.
- O2. `exact_tests.rs`: both sides of each new condition are held, far from
  the threshold (`a_multiplier_is_judged_in_its_own_units` at 90: -5e-4
  refused, 4e-4 taken; `limits_with_no_common_point_give_none` at 115: rows
  0.9999 off their plane refused). No expected value comes from the code under
  test: the oracle is faer's LU over every set, reading no multiplier. Not
  held: a multiplier of exactly 0 through `kkt` itself (`>=` against `>` at
  569 is invisible through `project_exact`), the slack check a little under
  and over `1e-12`, and `project_exact` giving `None` on a set that is not
  empty, which M1's test adds. `against_the_nearest` (169) draws about corners
  in general directions, so it never lands on an edge.
- O3. `project_exact`'s doc (471-487) should say the metric must be positive
  definite. Given a singular one directly it returned a point outside the set
  by over 1e-9 in 63 of 600 and above the least objective in 22
  (`t11_singular.py`). No caller can: `project_metric` stops at Cholesky, and
  the callers ridge the matrix first.
- O4. The merge. The wave adds `KKT_SOLVES.set(...)` as `kkt`'s first line,
  beside the signature 1053 changes: a textual conflict, and without that line
  `an_exact_projection_solves_each_set_of_rows_once` reads 0 for 18. The
  oracle grids were not run (the commit says so), and the gate's guard will
  name garch's.

## Question 6: the wave's tests

Replayed in the port under 1053 alone and under 1053 with 1027's stop
(`t8_wave_tests.py`): all pass. In `garch/optim/bk_tests.rs`:
`the_metric_step_is_the_projection_in_the_metric_less_the_point`,
`a_metric_step_that_does_not_move_is_none` and
`a_metric_step_ends_inside_the_set`. The last asserts that `project_metric`'s
point is outside the set, which holds only while the sweeps' point is kept; it
is under both, since the sweeps stop and 1027's check passes them.
`a_fit_from_a_face_reaches_the_faces_optimum` was not replayed whole
(`maximize` is not ported): its projections are right to 1e-9 in the port.
The other bk tests read no projection. The wave's tests of the exact solve in
`linalg_oracle_tests.rs` and `linalg_tests_o.rs` (a row met twice, a slack
against its own terms, a large bound, the opposed pair, an empty set, the
count of sets, the sweeps' stop at 1e7) pass too, the count given O4.
