# Part B: refs/vm/fix-904, 67015d2e2..47f8b7392, and the two left findings

Paths are on 47f8b7392 under `crates/rheon-core/src/` unless they start elsewhere. Every check is a
Python port in this directory, run with the root's `.venv` interpreter (numpy, scipy, mpmath). No
cargo, no checkout changed, nothing written outside this directory.

## Verdicts

| task | verdict |
|---|---|
| 1065 as corrected (4a01d58a8) | sound; two optionals |
| 1077 | sound, with one must (the record's wording) and the owner's word on the 2.2.0 answer |
| 1079 | sound; one optional |
| 1080 | sound |

## 1077: `figarch_d_se` without the direction the rows cannot tell

**Right from first principles: yes.** At `phi = beta = psi` the weight recursion gives
`s_beta = omega/(1 - psi) * s_omega - s_phi` row by row, so the information is singular along
`(omega/(1 - psi), -1, 0, -1)`, in which `d` has no part. `check_1077.py`:

- At `psi` of 0, 0.1, 0.25, 0.4, six seeds, units 1e-6, 1, 1e6: the new reading against an
  80-digit inverse of the `(omega, phi, d)` block and of the `(omega, d, beta)` block, worst
  relative difference 1.55e-14. One direction left out each time.
- The old reading on the same 72: infinite on 36, a number on 36. Where a number, it equals the
  new one (`check_1077_old_spread.py`: entries moved by two ulps, 400 times, nine cases; the old
  reading is infinite on 0 to 400 of 400 by case and otherwise the new value to five digits).
  So the old reading was never a different error, only present or absent.
- Regular information: new equals old to the bit on 384 of 384.
- Near `phi = beta` (gap 1e-2 down to 1e-12): the last pivot is about 0.8 gap^2. Across the floor
  the reading is continuous (worst relative step 2.2e-6 over 108 cases). Below it the reading
  moves over half a decade of gap from the whole inverse's value (0.0848 in the example) to the
  three-parameter value (0.0705). The exact whole inverse stays at 0.0848 for every gap above 0:
  it prices a move of `d` that `phi` and `beta` could offset only by leaving `[0, 0.5]`
  thousands of times over, which the docstring's argument covers. Over the floor the old value
  is kept, which is the larger one, so the regular side errs toward waiting, as 2.2.0 did.

**The threshold is a condition.** `PIVOT_FLOOR = 1e-10` (`garch/fit.rs:1231`) is 2.2.0's own
floor for `collinear`, on the unit-diagonal information, so it does not turn on units. The
rounding pivots sit at 1e-15, five decades under it, and the smallest regular pivot met was
8e-11 at a gap of 1e-5. Two platforms' last bits move a pivot by 1e-15 and the reading by 2e-6
of itself at the floor.

**Does a model saved by 2.2.0 start or withhold otherwise? Yes, in one case, and only toward
starting.** A `garch(vol="figarch")` saved while it waits for its start can start on a row where
2.2.0 would have waited, where the fit ends at `phi = beta` with `omega` on its floor and `d`'s
error within the cut. There 2.2.0 decided by a rounding sign. Nothing else moves:

- By the first-order conditions `phi = beta = 0` is an optimum with `omega` off its floor only
  where the slope in `phi` is exactly 0. Otherwise `phi = beta` happens on the ridge of constant
  variance, where `omega` is off its floor and its own error (still read from the whole inverse)
  refuses before and now. `sim_1077_offfloor.py`: 39 such fits of 140 on constant-variance rows,
  served by neither reading.
- How often (`sim_1077.py`, my own constrained fit of the ported likelihood, SLSQP from 12
  starts plus the vertex tested by its slopes):

  | streams | truncation 100 | truncation 1,000 (the default) |
  |---|---|---|
  | one level: FIGARCH (4 kinds), GARCH, IGARCH, t5, constant | 0 of 216 in the case | 0 of 54 |
  | variance falling 1e-6-fold or more half way | 131 of 144 | 0 of 36 |
  | variance falling up to 1e-4-fold, rising, or a smooth 1e-4 trend | 0 of 192 | 0 of 48 |

  At truncation 100 the session's 24 of 24 is reproduced. At 1,000 the vertex is not the
  optimum on the same streams: its slope in `beta` is +3,300 to +4,300, and the fit ends 2,700
  to 3,100 nats higher at `beta` of 0.19 to 0.50 with `d` at its ceiling (`sim_1077_vertex.py`,
  six streams).

**Layout and rule 5.** No field changes and no schema bump is needed. `EXCEPTION-1077.md` says
which states and what continues. It is not in `STATE-CONTINUATION.md`, whose count on the branch
is 105: it waits for the owner's word, which is right.

### Must

1. **The record states its frequency without its setting.** `CHANGELOG.md:1703-1705` and
   `EXCEPTION-1077.md:22-24` say that of 24 streams whose level falls to 1e-5 half way, 13
   started and 11 waited. The harness fits at truncation 100 (`garch/start_d_tests.rs:163-177`,
   fifth argument), and the default is 1,000 (`garch.rs:340`). In my port the default does not
   reach the case on these streams (table above). The owner decides the exception on this
   sentence. Cure: name `truncation=100` in both places, run the ignored test once at 1,000 and
   state that count beside it.

### Optional

2. `garch/start_d_tests.rs:113-160`: the floor is tested at 2e-10 and 0.5e-10, not at the floor
   itself, so `>` against `>=` at `garch/fit.rs:852-911` is not pinned. Harmless; one assert at
   a pivot of exactly 1e-10 pins it.
3. `CHANGELOG.md:1701` says the reading was "0.061 to 0.071 or infinite", the PLAN line "0.08 to
   0.09". Different samples, I think; make them one. Not verified.

## 1065 as corrected: a lag weight below 0

**Sound.** `garch/fit.rs:514-528` reads a weight as 0 where `-lam * largest > 1e-10 * omega`.
`check_1065.py`: on the face `beta = phi + d` the first weight rounds below 0 on 38% of 20,000
points (median 2.8e-17, largest 5.6e-17); inside the set no weight is below 0 on 3,000 points
of 1,000 lags. A weight left alone moves a variance by under 1e-10 of itself, so the likelihood
moves by under 0.5e-10 nats a row: 8e-7 at 16,000 rows, under the fit's stop. Where the clamp
engages on ordinary rows the likelihood is the same to 12 digits. The session's test compares
with the filter's own variance path, not with the code under test, and the fixture holds the
other side.

Optional:

4. The threshold is where it is so that `garch_figarch` does not move (`EXCEPTION-1064.md`
   says so). The form without a constant is the filter's, every weight below 0 read as 0. It
   moves that fixture by 1.5e-7 of `omega`. The owner's choice; the present form is right too.
5. `CHANGELOG.md:1692-1696`, "an ordinary start does not move", holds while `omega` is over
   about 3e-7 of the largest square. With `omega` near its floor the clamp engages on ordinary
   rows, at no measurable change. Say "does not move by a part in 1e10".

## 1079: kalman's `own_mean_weight`

**Sound.** `kalman/gate.rs:258-279` returns no number unless both the weight and the count are
normal doubles. `is_normal` is the condition itself: a subnormal sum has lost digits, and the
ratio of two is the weights' unit times noise. `StartGate::counted` and `count` already read a
mean that is no number as "the row counts whole", so the size is the rows as counted. The tests
reach both operands and both sides, and their expected values (100 rows, one size in six units)
are not from the code. The gate and both files are absent from v2.2.0: no released state.

Optional:

6. `kalman/gate.rs:351-365` (`open_starts`): with unequal weights the size in the lost-mean
   state is the count `N`, at or above `min(N, M / mean)`, so a gate that the mean held shut can
   open on a row in that state. The session's test bounds it (`before <= lost <= 60`) and does
   not test opening. Cure: a test that a gate shut before the gap stays shut on the first rows
   after it, or no opening while the mean is no number. Not reproduced.

## 1080: the share above a cut

**Sound.** `link_factor_check.py`: the port of `ordinal/pairs.rs:49-72` against mpmath at 60
digits, tails 1e-1 to 1e-307 on both sides, worst relative error 3.4e-13. The six constants of
`ordinal/end_share_tests.rs` agree with mpmath to 1.1e-16, so they are independent. The old form
at a share of 1.0 is 0/0, confirmed. Both branches of `f < s` and the `MIN_POSITIVE` clamp are
tested. `ordinal` is not in v2.2.0, so "in no release" holds.

## The two left findings

**(i) The batch fit never converges at a small ridge beside a class no row has taken.** A real
fault, and its cause is found (`ordinal_small_ridge.py`, logit, exact curvature). With the
lowest class untaken, the gap coordinates put the far cut's `kappa` pseudo-rows in a difference:
the second pivot over its own diagonal is about `1.3e-6 * ridge / rows`, against
`expectile::PIVOT_FLOOR = 1e-12` (`expectile.rs:311`, through `ordinal/fit.rs:1140`). Refused at
a ridge of 1e-10 from 256 rows, at 1e-9 from 8,192, at 1e-12 always; passes at 1e-8 to 1,024
rows, which is where the session's test stops. Both curvatures fail, so `ordinal/fit.rs:1634-1646`
breaks unconverged at every try. With the top class untaken the pivots are 1.0. A second cause
there: the cold start's quantile of a share that rounds to 1 is infinite (ridge 1e-13 from 512
rows, 1e-14 from 32; `ordinal.rs:1661`), not followed into the fit.
*How likely:* a ridge nine decades under the default of 1, and a listed class no row takes. At
the default it needs about 1e12 rows in the buffer. It fails toward the null fit and counts a
`solve_failures`.
*When:* after 2.3.0, with a sentence in the docs now. Cure: factor in the thresholds' own
coordinates, or anchor the gaps at the cut nearest the rows, and take the cold start's far
quantile from the tail share as 1080 did.

**(ii) Under the cloglog the row's own risk withholds most rows beside an untaken top class from
a ridge of 1e-2 down.** Real, and on the safe side: rows are withheld, none is served wrong.
Reasoned from `class_risk.rs:11-15`, not reproduced. `t = max(l - s_ab, 0)` uses the whole
`s_ab`. For the untaken class `s_ab` is about `sqrt(3 / ridge)`, its level known from the prior
alone, and `l` about `ln(3 * rows / ridge)`: at 400 rows, 17 against 11.7 at a ridge of 1e-2,
5.5 against 9.4 at 0.1. So from about 1e-2 down `t` is 0 and the slopes' part of the variance is
weighed at even odds. The share caps the level's part only. Under the cloglog that part carries
`(ln(3 * rows / ridge))^2`, 137 at 1e-2, where the logit's factor is at most 1. It fades as
`ln^2(rows) / rows`.
*How likely:* three settings off the default at once (cloglog, a ridge at or under 1e-2, a top
class listed and not yet taken), early in a stream. A grouped duration whose last bin is rare
is the cloglog's own use, so not far-fetched.
*When:* after 2.3.0, with a sentence in the docs. The cure is a design question for a task with
a simulation: whether the slopes' part should read `t` from a spread the share already bounds.

## Run, and not verified

Run: `link_factor_check.py`, `check_1077.py`, `check_1077_old_spread.py`, `check_1065.py`,
`sim_1077.py` (outputs `sim_1077_m100.out`, `sim_1077_m1000.out`), `sim_1077_offfloor.py`,
`sim_1077_vertex.py`, `ordinal_small_ridge.py`. `figarch_port.py` is the port they share.

Not verified:

- The Rust optimiser is not ported. The simulation says where the optimum is, by my fit. The
  likelihood-ratio gate is ported without its Kent-Satterthwaite factor, the try schedule not at
  all. Truncation 1,000 has 6 seeds a kind.
- No Rust test was run. That the tests fail on the old code is the session's word.
- 1079's opening in the lost-mean state and both ordinal findings' behaviour in the model are
  from reading and arithmetic, with no model run.
- The 2.2.0 wheel was not run. The session's 70 streams bit-equal to it is its own figure.
