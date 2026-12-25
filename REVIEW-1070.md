# Review: refs/vm/fix-967 (1070, 1074, 1045) and refs/vm/fix-904 (1064/1065, 1077, 1079, 1080)

Reviewer: Fable 5.2, high. 2026-12-25. By git and Python only: no cargo, no checkout changed, nothing
pushed. Every number below that is not quoted from the branch comes from a Python port in this
directory, and is marked "port". Nothing here was run in Rust.

## Verdicts

| task | verdict |
|---|---|
| 1070 (a slope of any size) | sound for a slope alone or beside coordinates it shares no sum with; **one must** (A1): beside a curved coordinate on the same sum, slopes from about 1e-34 down are now left short where 23c967c16 solved them |
| 1074 (a sum of the least doubles) | sound |
| 1045 (reflection about the largest; a descent's lowest point) | sound on the three named problems and on 24,000 + 16,000 checked exactly; A1 is its `lowest_along`; **one must** on the CHANGELOG (A2); the reason recorded for the kept `Failed` is not the one that holds (A3, optional) |
| 1064/1065 as corrected | the clamp's value is right, **one must** (B1): it also acts at the curvature's probes outside the set |
| 1077 | sound; **one must** on the record (B2); the owner's word on the 2.2.0 answer |
| 1079 | sound; one optional |
| 1080 | sound |

## Part A: `solve_qp`, 23c967c16..e33bcb005

### How it was judged

- `a/qp.py`: a line-by-line port of `solve_qp` at both commits (`mode='old'|'new'`). It reproduces the
  branch's own figures: 7 and 3 iterations on the survivors-e problem; the statuses of every named case
  of `qp_scale_tests.rs`; on the 24,000 problems of `a_problem_of_uneven_scale_is_solved`, regenerated
  from its generator, 1 cut off (row 1e9, linear 1e2, seed 1293) where the old code cuts 49.
- `a/exact.py`: the reference, in rationals. The KKT conditions as the module docs state them (bounds
  8 eps, sum `8 (d + 2) eps` of its terms, gradient 4e-11 of its terms, one multiplier), an optimum by
  enumeration of active sets, and unboundedness by the extreme rays of `{Hv = 0, a'v = 0}` in the open
  cone.
- Problems: the session's 24,000; 16,000 of mine (`a/t_fuzz.py`: `H = D V'V D` exact in doubles, four
  families: ordinary, units 2^-30..2^30, slopes and sums down to 5e-324, closed boxes); 60,000 + 30,000
  fits built as `solve_ridge_qp_of` builds them (`a/t_ridge.py`, `a/t_equal.py`).

### What holds

- **No answer called `Converged` fails the exact check**, old or new: 0 of 24,000 (the session's), 0 of
  4,000 closed, 0 of 3,871 ordinary with open boxes. The CHANGELOG's sentence
  (`CHANGELOG.md:1577`) holds as scoped ("closed bounds").
- **New solves what old left**: uneven family, optimum exists: old 3,797 `Converged`, 61 `MaxIter`,
  15 `Failed`; new 3,870 and 3 `Failed`. Tiny family: old 3,062, new 3,634.
- **1070**: `c` of 1e-163 .. 5e-324 alone: old `Failed`, new at the bound; beside an ordinary coordinate
  old `MaxIter [0.5, 0]`, new `[0.5, 2]`. Both sides of 2^-500 and of 1.5e-162 are in
  `a_slope_is_followed_however_slight`.
- **1074**: old `MaxIter [1e-300, 4e-300]`, new `[0, 4.5e-300]`. The allowance `4 (d + 2)` least
  doubles (`qp.rs:1557`) is `sum_rounding`'s count of roundings in the least double's unit; from first
  principles `d / 2` would do, and the wider figure is harmless. 16 against 17 is tested.
- **1045, 1e5 beside 1e-3**: new `Converged` at `x1 = -0.01, x5 = 1e6` (hand value: `t = 1e-10 r^2`),
  exact gradient miss 1.7e-16. Old ran 200 steps.
- **The 7 to 3 iterations is a sound value.** Exact optimum of that problem:
  `[0.3833333205049442, 1.1166666791200557, -0.2666666413848884]`. Old answer after 7: x off by
  2.7e-4, gradient miss 2.7e-13. New after 3: x off by 3.8e-8, gradient miss 5.9e-17. See A4.
- **Does an ordinary fit move? No** (port). Of 60,000 fits (2 to 6 features, plain / equal / nearly
  equal / sums of others / fewer rows than features, units same, 1e3, 1e9 apart, ridge 0 to 1,
  standardized or not, five constraints): no status changes; no fit with plain columns moves by a bit;
  45 move, all unstandardized, with `coef_sum`, collinear columns and units 1e9 apart. Each pair of
  answers is optimal to rounding (objective gap under 3e-16 of its size). In the solver's own ordinary
  family 161 of 3,871 answers differ in some bit, 15 visibly (on problems whose minimisers are a set),
  all optimal by the exact check. A solve that
  Cholesky answers touches none of the changed lines.
- **Compatible with 1019: yes.** Where the start is taken (least scaled curvature at 6.3e-6 or more) a
  warm and a cold solve give the same bits, old and new, on 12,106 of 12,106 (`a/t_1019.py`); elsewhere
  both start at 0. 1070 changes which minimiser a singular system ends on, in the direction 1019
  states: of 30,000 fits with two equal columns, 43 go from an unequal split to the equal one and 2 the
  other way (`a/t_equal.py`; 5,140 are unequal before and after, at a bound, which is 1019's subject
  and not this change's). Every fit 1070 moves is one EXCEPTION-1019.md already names ("where features
  are collinear or nearly so"). See A5.
- **Tests**: each new condition has both sides (`lowest_along`'s two, `r.end < alpha`, `kept`, 16/17,
  2^-500). Expected values are hand values or closed forms; `Miss::of` is an exact check that shares
  nothing with the solver.

### Findings

**A1 (must). `lowest_along` reads the rounding of the ray's own coordinates as curvature.**
`crates/rheon-core/src/qp.rs:1626-1640`, used at `qp.rs:1278`.
The ray is reflected back through the sum's reflection, which leaves about 1e-17 of its size in the
curved coordinates. `curvature = p'Hp` is then that leak squared, and `size` is the same terms, so
`curvature > flat * size` holds at a ratio of 1. With a slope under about 1e-34 the "lowest point" is
nearer than any bound, the step is nothing, and the solve ends `MaxIter` short of the optimum.
Reproducer (port): `H = diag(0, 0, 1)`, `c = [1e-33, 0, 0]`, sum `x0 - x1 - x2 = 0`, box `[-2, 2]^3`,
from 0. Optimum by hand `[2, 2, 0]`. 23c967c16: `Converged [2, 2, 0]`. e33bcb005: `MaxIter
[1.093625, 1.093625, 0]`. Over 200 mantissas a decade (`a/t_slope2.py`), share left short where the old
code solved every one: 1e-34: 32%, 1e-40: 35%, 1e-80: 33% (sum `1, -1, -1`); 14%, 22%, 32% (sum
`0.3, 0.7, 1.9`). Above 1e-32: none. In my tiny family 7 of 4,000 go from `Converged` to `MaxIter`
(3 of them through this; one of the other 4 traced, to `leaked`, where the old code met an exact 0
by luck).
Why a must: it is a regression in the thing 1070 is about ("a slope of any size is followed"), in a
range the old code solved (1.5e-162 to 1e-34), and no test reaches it: the slope tests have no sum
tying a flat coordinate to a curved one. The status is honest (`MaxIter`), and no model reaches it:
it needs a slope under 1e-34 of a unit curvature.
Cure, tried in the port (`QP_CURE=2`): before `lowest_along`, read as 0 each coordinate of the ray
within its own rounding in the reflection, `sum_rounding(nf, |z_r| + |u_r| * beta * sum|u_i z_i|)`, the
measure `reflect_about_the_largest` already uses. Result: 0 left short in the scan; the session's
`a_slight_curvature_ends_a_descent` unchanged (r of 1e2, 1e7, 1e8); the 24,000 unchanged (1 cut); the
uneven family unchanged on problems with an optimum. A blunter floor on the whole curvature
(`QP_CURE=1`) costs 9 solves of the uneven family and is not the one to take. Test: the reproducer
above on both sides (1e-30 and 1e-33).

**A2 (must). The CHANGELOG says the moved fits all have `ridge=0`; fits with a ridge move too.**
`CHANGELOG.md:1581-1583` ("8 moved by any bit, all with `ridge=0`") and the `Moves:` line at
`CHANGELOG.md:1590-1592`.
Case (port, `a/t_case2.py`): moments `[[5.25e12, 5.25e12, 0], [5.25e12, 5.25e12, 0], [0, 0, 3.75]]`,
right-hand side `[0, 0, -4.25]`, `coef_sum = 1`, not standardized. At `ridge = 0.01`: old
`[7.628317e-13, 7.628825e-13, ..]`, new `[7.6285714285660e-13, 7.6285714285660e-13, ..]`, which is the
exact optimum with the ridge kept in rationals, to the last bit. It moves at ridge 0, 1e-12, 1e-6 and
1e-2, and not at 1 or more; standardized it moves only at 0. In `a/t_ridge.py` all 45 moved fits have a
ridge above 0 (1e-12 to 1); in `a/t_equal.py` they begin at units 1e6 apart.
The new answer is the right one. The entry is narrower than what moves. Cure: "with `coef_sum`,
collinear columns, and `ridge=0` or, unstandardized, a ridge under about 1e-12 of those columns'
second moments"; add this case as a test (expected value: the equal split, by symmetry).

**A3 (optional). The `Failed` kept for 1e9 beside 1e-9 is the right status, for another reason than
the one recorded.** The commit says the curvature along the open direction is "2.5e-14 of its terms,
which is rounding". Exactly (`a/t_1045.py`, `a/t_1045c.py`): the problem has no ray with `Hv = 0`; over
the open cone (x0 up, x1 and x3 down, on the sum) the least curvature is 269, **2.5e-11** of its terms,
five decades over rounding; the minimum is at `x0 = 1.1e17, x1 = -1.8e24`, 1.7e36 below the start. The
solver walks there (working coordinates 5.3e22, -1.3e23, -1.8e23, matching the exact point) and ends
`Failed` because the point is off its sum. So it is bounded, and nothing in `QpStatus::Failed`'s list
(`qp.rs:320-323`) names what happened. `Failed` is still right: the curvature is under `GRAD_TOL`
(4e-11) of its terms, so the lowest point is not known to any digit at the gradient's own tolerance,
`MaxIter` promises the sum, and a coefficient of 1e24 is no fit. Three problems of my uneven family, with optima at 1e11 to 3e15, also
end `Failed`, old and new. Cure: say so in the status's docs ("or the lowest point lies
where the sum cannot be held") and in the survivors-e test's comment; no code.

**A4 (optional, at the merge). Do not only change 7 to 3 in
`a_nearly_singular_block_is_refined_to_its_optimum`** (refs/vm/survivors-e,
`crates/rheon-core/src/qp/solve_tests.rs:1414-1418` at f01e66eb7). Its comment is "a pass that shrinks what is left
by less than half is the last". Old trace: refine, halved, refine, halved, halved, stalled. New trace:
refine, halved, done: the stall is no longer reached by this problem, so whatever mutant it was written
for may live. A problem of the same shape that stalls under both codes, 7 iterations each, optimal by
the exact check (port): `h = [8.0000000001, 0, 4, 0, 1e-7, 0, 4, 0, 2.0000001]`, `c = [1, 1, 1e-10]`,
sum `[1, -1, 1] = -1`, the same box and start. Either swap it in, or let CI's changed-lines mutants say
whether 3 is enough.

**A5 (optional; needs one sentence to the owner).** The commit says 1070 "asks for no exception"
because no fixture moves. Rule 5's tiers apply whether or not a fixture reaches the change, and a saved
`ewridge` state with a fixed sum and collinear features gives a different split on its first solve
after the load. These are fits EXCEPTION-1019.md already asks for. Cure: one sentence there naming
1070 as a second cause in the same fits, so one grant covers both.

**A6 (optional).** `qp_scale_tests.rs:337` asserts `cut.len() <= 1`, a count read from the code. Name
the one problem (row 1e9, linear 1e2, seed 1293) and assert the rest converge.

**A7 (optional, not from this change).** On an exactly unbounded problem whose slope is 1.4e-9 of its
own terms, old and new both answer `Converged` at a point where cancellation makes the gradient's terms
1e5 times larger (uneven family, problem 3193, open box). Within the stated rule (the terms at the
answer), and no closed box does it. A task, if one is wanted.

Not verified in part A: the 4.9 million, 3.2 million and 400,000 counts (I regenerated only the
24,000); the 2 to 7% timing; that the tests fail on the old code in Rust; mutants; A1 and A2 in Rust.
The commit lists as not run: the whole suite, `quick.sh --extended`, oracle grids, macOS, Windows.
What the commit leaves (49 of 3.2 million; 8% short where the target is a few least doubles) is in no
PLAN task on the branch.

## Part B: refs/vm/fix-904, 67015d2e2..47f8b7392

Detail: `b/FINDINGS-B.md` (ports and simulations in `b/`), and `GARCH-FIGARCH.md` for the fixture.

**B1 (must, 1065, both forms). The clamp acts at the curvature's probes, where the point is outside
the set.** `crates/rheon-core/src/garch/fit.rs:514-528` (47f8b7392; `lam.max(0.0)` in 67015d2e2), read
by `garch/optim.rs:114` (`curvature`). `curvature` differences the gradient at
`theta +- 1e-5 |theta_j|`. On the face `beta = phi + d` with `d` well above 0, one probe has a first
weight near -5e-6: its value is clamped and its derivative row is not, so the differenced matrix
differs from the Hessian by 27 to 31% of its largest entry (5e-7 without the clamp, as 2.2.0), and the
decrement reads 131.8 for 118.2 (`c/probe2.py`). Inside the set nothing moves. The fixture hides it:
at `d = 0` the `d - h` probe fails and the matrix falls back to Gauss-Newton. Keeping the derivative
row at a clamped weight is right at a point of the set (one-sided slopes 405.4572, 1081.5901, 416.1329
against the code's 405.4579, 1081.5913, 416.1333). Cure: read a weight as 0 only at a point the set
holds (`phi >= 0`, `d >= 0`, `2 phi + d <= 1`, `beta <= phi + d`, to the 1e-12 `in_metric` accepts);
keep 4a01d58a8's size condition beside it so `garch_figarch` keeps its bits. Test: `curvature` at a
face point equals second differences of the likelihood to 1e-5. `CHANGELOG.md:1692-1696`, "an ordinary
start does not move", is false until then for a fit that ends on that face. The effect on an end point
is not shown: the optimiser is not ported.

**B2 (must, 1077). The record gives its frequency without its setting.** `CHANGELOG.md:1703-1705`,
`EXCEPTION-1077.md:22-24`: "13 started, 11 waited of 24". The harness fits at truncation 100
(`garch/start_d_tests.rs:163-177`); the default is 1,000 (`garch.rs:340`), where my simulation does
not reach the case on those streams. Cure: name `truncation=100`, run the ignored test once at 1,000,
state both counts. The owner decides on this sentence.

1077 otherwise: right from first principles (the information is singular along
`(omega / (1 - psi), -1, 0, -1)`, in which `d` has no part); the new reading matches an 80-digit
inverse to 1.6e-14 on 72 cases; a regular information is bit-equal on 384 of 384; 1e-10 is 2.2.0's own
`PIVOT_FLOOR` on the unit-diagonal information, with rounding pivots at 1e-15, so a condition and not a
tuned constant; continuous across the floor (2.2e-6).

**Does 1077 change when a 2.2.0 state starts or withholds? Yes, one way.** A FIGARCH model saved while
waiting can start on a row where 2.2.0 would have waited: the fit ends at `phi = beta` with `omega` on
its floor, where 2.2.0 decided by a rounding sign. Never toward withholding. How often (the fork's own
constrained fit, not the Rust optimiser): truncation 100: 131 of 144 streams whose variance falls
1e-6-fold or more half way, 0 of 216 one-level streams, 0 of 192 smaller falls; default 1,000: 0 of 54,
0 of 36, 0 of 48. No layout change; no released state's reading changes otherwise. The exception is
not yet in STATE-CONTINUATION.md, rightly.

**The fixture `garch_figarch`** (the coordinator's question): cause, by mechanism and by the session's
own Linux bisect, is 67015d2e2's unconditional clamp, which 4a01d58a8 corrects; the wave has the first
and not the second. Neither end point is lower (5.8e-19 nats, ulp of the objective 2.7e-14). First
choice: relax nothing, merge 4a01d58a8..47f8b7392 and run
`cargo test -p rheon-core --test state_fixtures`. Bounds and owner wording if the constant-free form is
preferred: `GARCH-FIGARCH.md`.

Optional, part B (file:line in `b/FINDINGS-B.md`): no test at a pivot of exactly 1e-10
(`garch/start_d_tests.rs:113-160`); `CHANGELOG.md:1701` "0.061 to 0.071" against the PLAN's "0.08 to
0.09"; `CHANGELOG.md:1692-1696` should say "by a part in 1e10"; `kalman/gate.rs:351-365`: under
unequal weights a gate the mean held shut may open while the mean is no number (not reproduced; a test
or a guard).

1079: `is_normal` is the condition itself (a subnormal sum has lost digits); the gate is in no
release. 1080: the port agrees with mpmath to 3.4e-13 from 1e-1 to 1e-307; the tests' constants are
independent to 1.1e-16; `ordinal` is in no release.

## The two findings left for new tasks

**Ordinal's batch fit never converges at a small ridge beside an untaken class.** A real fault, cause
found: with the lowest class untaken the gap coordinates leave a pivot of about
`1.3e-6 * ridge / rows` of its diagonal, against `expectile::PIVOT_FLOOR = 1e-12` (`expectile.rs:311`
through `ordinal/fit.rs:1140`); refused at a ridge of 1e-10 from 256 rows, 1e-9 from 8,192. Likely in
use: no. It needs a ridge nine decades under the default of 1 and a listed class no row takes; it
fails toward the null fit and counts `solve_failures`. **After 2.3.0**, with a sentence in the docs
now.

**Under the cloglog the row's own risk withholds most rows beside an untaken top class from a ridge of
1e-2 down.** Real, on the safe side (rows withheld, none served wrong); reasoned from
`class_risk.rs:11-15`, not reproduced. The untaken class's level error passes its log-odds from about
1e-2 down, and the cloglog multiplies by `ln^2(3 rows / ridge)`, 137 at 400 rows. Likely in use: three
settings off the default at once, early in a stream; a grouped duration with a rare last bin is the
cloglog's own use, so not far-fetched. **After 2.3.0**, with a sentence in the docs; the cure is a
design task with a simulation.

## For the owner

1. 1077: "A FIGARCH model saved by 2.2.0 while still waiting to start may now start on a row where
   2.2.0 would have waited, where 2.2.0's choice was a rounding sign. Never the reverse. Seen only at
   truncation 100 after a million-fold fall in variance, not at the default 1,000. Grant?"
2. 1019 with 1070: "On fits with a fixed sum and collinear features, already in 1019's request, the
   first solve after a load may also split the collinear features differently, toward the equal split.
   Predictions on the rows seen stay the same to rounding. One grant for both?"
3. `garch` (1053 with 1065): only if the constant-free clamp is preferred; wording in
   `GARCH-FIGARCH.md`.
