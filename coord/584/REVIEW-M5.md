# REVIEW-M5: `dist_fit` (six families, the trusted-share guard) and the special functions

Read at `rheon/main` 3d174eac1: every line of `crates/rheon-core/src/dist_fit.rs`, `dist_fit/**` and `special.rs`,
`special/**` (11,183 lines, all new since 2.0.0), the wiring (`stream/dist_fit_rows.rs`, `model_cfgs.rs`, `bank/fields.rs`,
`spec.rs`), `python/rheon/_spec_dist.py`, the Rust and Python tests, the fixtures' cases, MODELS/OUTPUTS/FEATURES,
`docs/records/GED-GUARD.md` and the CHANGELOG entries.

**How the numbers below were made.** Nothing was built. Two instruments:

- *the build*: slot 1's extension (`.claude/slots/1/python/rheon/_rheon.abi3.so`, tree clean at 3d174eac1), driven through
  `rheon.polars` as a black box;
- *the ports*: Python ports of `trusted.rs`, `t_fit`/`student_t`, `skewt_fit`/`skew_t`, `fit4`/`johnson_su`/`nig`, kept in
  `.claude/coord/584/M5-port/` with every experiment script and its output. Each port was first held to the build on
  3,000 to 6,000 rows: every row's verdict equal (t 12,000 of 12,000 rows over three streams, skewed t 9,000 of 9,000,
  Johnson SU 16,000 of 16,000, NIG 8,000 of 8,000) and the reported parameters within 1e-7. The ports then give what the
  build cannot show: the exact whole-sample decrement in the box, scipy's maximum of the same decayed likelihood, and a
  changed guard or start run on the same stream.

## Verdict

The densities, scores, informations, quantiles and shortfalls are right wherever I could check them, the special
functions are careful, and the trusted-share guard does what its record says on the streams its tests use. The part is
not ready for release as it stands, for three reasons that are all upstream of the guard. (1) **Johnson's SU steps in
scipy's coordinates, where one ordinary row can throw the fit down the family's ridge**; it never comes back, and on
normal, near-normal and some t(4) streams the family ends `not_converged` for good. (2) **Every likelihood family starts
from moments (or from a fixed shape), and the one-pass recursion cannot recover from a far start**: one value of 1,000 in
the first rows of a t(4) stream leaves all five families `not_converged` on every later row; the skewed t's `λ₀ = 0` is
the whole of the "cost near the skew's bound" (carried-in item a: it is not the trust radius). (3) **Johnson's SU and
the NIG are judged in the wrong order and by a stale curvature**: on normal data both end 100% `not_converged`, the NIG's
guard calls fits converged beyond three times the bound, and while `shape_unidentified` both report a `loc` and `scale`
that are a point on an unidentified ridge (scale 2.5 to 5.4 for N(0, 1)). Three plain bugs besides (the GED's shortfall
above level ½ is NaN with no reason; a usable value past about 1.2e77 poisons the fourth moment for good; weights under
1.5e-154 make every row `not_converged`). The carried-in items are settled at the end of the findings, each with its
measurement. Tests: every `fit4` core test runs on a quantile grid, which hides all of (1) and (3), and the generated
contract test never reaches the GED or the NIG.

## Findings

### M5-1 · BUG · Johnson's SU: one ordinary row throws the fit along the ridge, for good
`crates/rheon-core/src/dist_fit/fit4.rs:303-351` (the row's step), `johnson_su.rs:1-13` (the coordinates `(ξ, ln λ, γ, ln δ)`).

**What is wrong.** A row's step is penalized by `½ λW dᵀ I(θ') d`, the quadratic of the information at the fit before the
row. Toward the normal the information in scipy's coordinates is all but singular (`ξ` and `γ` move the mean together,
`ln λ` and `ln δ` the standard deviation), and the ridge is curved, so that quadratic is a model of the earlier rows only
very near `θ'`. The halving accepts any step that raises the row's own objective, so a step far along the ridge costs
"almost nothing" by the quadratic and a great deal by the likelihood of the rows it stands for. This is the defect
`skewt_fit.rs:8-14` and `nig.rs:338-350` each describe and each fixed by a change of coordinates; Johnson's SU did not get one.

**Failure (port, verdict-identical to the build on these streams).** N(0, 1), no decay, seed 101: at row 3,345 the value
2.807 moves the fit from `(ξ 1.06, ln λ 2.28, γ 1.05, ln δ 2.27)`, δ = 9.7, to `(−2.79, 0.83, −2.74, 0.81)`, δ = 2.2: a step
of radius² 7.2e-4 by `I(θ')` (smallest eigenvalue 2.1e-5, largest 6.9). At row 5,000 the fit implies mean 0.75 and
standard deviation 1.93, and its log likelihood is 925 below the normal's; at row 30,000 it is still 809 below (exact
decrement 93 times the bound). Seed 103 does the same at row 6,746 (y = 2.84; 1,179 below at row 30,000). Two of four
normal streams, one of four JSU(0, 4) streams. On the build: JSU on N(0, 1), no decay, 100,000 rows, four seeds: every
row from 50,000 on is `not_converged` in all four; on plain t(4), 20,000 rows, one stream of three is `not_converged` on
every row from 1,000 on.

**First principles.** The quadratic prior is the second-order form of the divergence between the two fits; it is only
as good as the coordinates make the information constant along the step. A family whose normal limit is a ridge must be
stepped in coordinates where the identified directions (mean, standard deviation) are coordinates of their own.

**Fix.** Step Johnson's SU in `(mean, ln sd, Ω = γ/δ, ln δ)` (or `τ = 1/δ` for the tail), as `NigFamily` steps
`(mean, ln σ, τ₀, ln ζ)`; `Family4::natural` already carries the map back. Add the test M5-12a names. (A cap on the step
by the information at both ends does not cure it: measured, the ridge is flat by both; `M5-port/out_f4.txt`.)

### M5-2 · PRINCIPLE · Johnson's SU and the NIG on data the normal fits: the verdict's order, and what `shape_unidentified` reports
`fit4.rs:382-407` (`status`), `dist_fit.rs:399-404` and `571-576` (what a `shape_unidentified` row reports).

**What is wrong, two things.**
1. `status` asks first whether the four-parameter fit is converged, and only then whether the data reject the normal.
   The second question does not read the fit at all (it is the score test on the target's weighted skewness and
   kurtosis). On data the normal fits, the four-parameter likelihood has no interior maximum (its supremum is the ridge
   at `δ → ∞`, `ζ → ∞`), so "converged" is asked of a fit that has nothing to converge to.
2. On a `shape_unidentified` row the model reports `loc` and `scale` as the family's `(ξ, λ)` or scipy's `(loc, scale)`
   with the shape null. Those two numbers are exactly the ones the normal limit leaves unidentified (`λ ≈ σδ`), and
   without `γ, δ` (null on that row) nobody can turn them into a mean or a spread.

**Failure (the build).** N(0, 1), no decay, 100,000 rows, four seeds each. Johnson SU: rows 50,000 to 100,000 are 100%
`not_converged` in 4 of 4 streams. NIG: the same, 4 of 4. Before that, on the rows reported as `shape_unidentified`:
`scale_y` = 3.52, 4.29, 2.78 (JSU, row 999, seeds 0 to 2) and 5.21, 5.40 later; NIG 3.37, 3.99, 2.51, then 4.85, 2.71,
4.54; `loc_y` between −0.53 and +0.23, where the data's mean is 0 ± 0.03 and its standard deviation 1.00. So a user who
picks either family for a series that turns out near normal reads garbage, then nothing.

**First principles.** The normal is the null and it is nested as a limit. While the test cannot reject it, the honest
report is the null's own fit, which the state already holds exactly (the Welford mean and variance) and which needs no
convergence of the alternative. The alternative's convergence matters only once the null is rejected, and then its
maximum is interior.

**Fix.** In `Fit4::status`, test the normal first: not rejected is `ShapeUnidentified` whatever the fit's standing; and on
such a row report the normal's `loc` and `scale` (the mean and the standard deviation, `normal_params`). Measured on the
ports (`out_f4b.txt`): on eight normal streams of 20,000 rows (four seeds a family) the share `not_converged` goes from 12%, 95%, 88% and
97% (Johnson SU) and 1.5%, 27%, 65% and 94% (NIG) to 0, every row `shape_unidentified`. The
same reading applies, more mildly, to the GED (its `scale` on a `shape_unidentified` row is scipy's `s`, 1.409 for
N(0, 1): the family's coordinate of the null fit, which is defensible but should be said in the docstring) and to the t.
The cleaner end state for both `fit4` families is to report `loc` as the mean and `scale` as the standard deviation on
every row, as Hansen's skewed t does: identified under both regimes and continuous across the change of status. That is
an output change before the first release of the families; `(ξ, λ)` stay recoverable from `(mean, sd, γ, δ)` in closed form.

### M5-3 · PRINCIPLE (carried-in b) · `fit4` holds its curvature where the rows left it: converged beyond 3×, and withheld at 0.4×
`fit4.rs:364-376` (`moved: None`), `trusted.rs:31-33`.

**Measured (ports; 30,000 rows, no decay, a check every 500 rows against the exact box decrement; `out_f4.txt`).**

| stream | guard | checks converged with exact > 3× | rows 2,000+ `not_converged` | of 59 checks, withheld at exact ≤ 1× |
|---|---|---|---|---|
| NIG on N(0, 1), seed 101 (fit over the bound on 54 of 59) | as is | **9** (46 over 1×) | 20% | 3 |
| | curvature moves | 0 | 100% | 4 |
| NIG on N(0, 1), seed 102 (fit under the bound on 59 of 59) | as is | 0 | 82% | 44 |
| | curvature moves | 0 | 14% | 6 |
| JSU on N(0, 1), seeds 100 and 102 (fit under the bound on 59 of 59) | as is | 0 | 35%, 98.6% | 19, 55 |
| | curvature moves | 0 | 0.1%, 0.4% | 0, 0 |
| JSU on JSU(0, 4), seed 101 (fit over the bound on 56 of 59) | as is | **3** | 99% | 3 |
| | curvature moves | 0 | 100% | 2 |

On each family's own heavy streams (JSU(0.5, 1.5), NIG(1.5, 0.5), NIG(8, 1), t(8)) neither guard was ever beyond 1×,
and the moving curvature withheld the same or fewer rows.

**First principles.** The record's first criterion is that the guard never calls a fit converged beyond three times
the bound. A curvature left at the fits the rows were learned at is wrong by `W_T ∂I · (θ − θ_i)`, and `fit4`'s
families are the two whose information changes most along the path (it vanishes along the ridge), so the statistic
`G_Tᵀ I(θ)⁻¹ G_T` divides a stale `G_T` by an information that has moved. The trapezoid transport is exact to third order.

**Answer to (b).** *The moving curvature: yes, both families.* It is free: `State4` already keeps `I(θ')` and computes
`I(θ)` on every learned row, so `moved: Some((w_t·info, w_t·st.info))` costs no quadrature. *The stalled row's
first-order location score: no.* That fix is the extension of a score across a cusp (the GED's at `ν ≤ 1`). Johnson's SU
and the NIG are analytic in the location; where a row's update stops short (the iteration bound of a fixed-metric
scoring, a candidate that is not finite), the row's own score at the stopping point is the true term of `G_T`, and
replacing it would hide exactly the non-convergence the sum exists to carry. See M5-14 for the same point on the t.

### M5-4 · PRINCIPLE (carried-in c, e, and the cause of a) · The start: moments or a fixed shape, and a recursion that cannot recover from far away
`t_fit.rs:351-391`, `skewt_fit.rs:399-450`, `ged/fit.rs:251-288`, `fit4.rs:260-297`, `johnson_su.rs:186-188, 223-228`,
`nig.rs:334-336, 448-451`.

**What is wrong.** After the start each row moves the fit by about `I⁻¹ g / W`: a stochastic approximation with gain
`1/n`. Its path follows `dθ/d ln n = I(θ)⁻¹ E[g(θ)]`, so from a start a "time" `T` along that flow from the maximum it
needs `e^T` times the start's rows. Where the score saturates (a scale far too large: `∂/∂ln s → −1` whatever the
distance) or the path is a ridge, `T` is large and the fit never arrives. The start therefore has to be within noise of
the maximum of the rows in hand, and none of the five is:
- the t's and the skewed t's take the variance and the kurtosis, which do not exist (or have no finite variance) on
  the tails the families are for, and which one wild row owns;
- the skewed t's skew starts at 0 whatever the data;
- the GED starts at the normal's shape with the variance's scale;
- Johnson's SU and the NIG start at `δ₀ = 2`, `ζ₀ = 2` (an excess kurtosis of 1.5) whatever the data.

**Failures.**
- *The build.* t(4), no decay, 20,000 rows, the value 1,000 at row 5: `not_converged` on 100% of rows 1,000 to 20,000, in
  3 of 3 seeds, under each of the five families. Without the value, under the t and the skewed t: 0% in every seed;
  with the value 30: 0 to 4%. (Under the t and the skewed t one such row barely moves the maximum, so this is the
  start alone. Under the other three the row also moves the maximum; I did not separate the two shares.)
- *t, port (`out_t1.txt`; 20,000 rows, no decay, three seeds; exact box decrement every 50 rows).* Pareto index ½ (the
  record's stream): `ln scale` starts at 5.36, 9.96, 2.55 against a maximum near 1.55; rows `not_converged` 84%, 100%,
  3.5%; the first check at or under the bound is row 8,600, never, 100. Cauchy: 0.7%, 6.4%, 87% (first under the bound at
  row 100, 800, 14,700).
- *skewed t, port (`out_skt2.txt`, `out_skt3.txt`).* Hansen df 5, λ = 0.98, half-life 1,500: the fit's `λ` is 0.865 at row
  600 and 0.974 at row 5,700, still walking after four half-lives; twice scipy's log-likelihood gain over the fit, in
  units of the bound, is 3.9, 4.3, 4.2, 3.6, 3.3, 2.7, 2.5, 2.8, 2.6, 2.3, 1.8, 1.6, 1.2, 1.05, 0.9 … at rows 600, 900, ….

**First principles, and the repo's own rule.** CLAUDE.md's rule against row counts names `garch`'s start as the
pattern: buffer the rows, fit them by likelihood, judge the start by its own standard errors. The estimand is the
maximum of the weighted likelihood; the start should be that maximum for the rows in hand. Then the recursion begins
within noise of it, which is the only place a `1/n` gain is efficient, and the trusted sums can start as the start's
rows' exact scores and curvature instead of empty.

**Measured with that start (ports; the start on the same row as now, at scipy's maximum of the buffered rows).**

| stream | start | rows `not_converged` | checks at or under the bound |
|---|---|---|---|
| Pareto ½, three seeds | moments | 84%, 100%, 3.5% | 161, 0, 386 of 399 |
| | likelihood | 1.7%, 1.6%, 2.1% | 391, 394, 388 of 399 |
| Cauchy, three seeds | moments | 0.7%, 6.4%, 87% | 398, 384, 31 of 399 |
| | likelihood | 0.1%, 0.4%, 0.1% | 399, 399, 399 of 399 |
| t(4) with 1,000 at row 5 | moments | 100%, 100%, 100% | 0, 0, 0 of 399 |
| | likelihood | 0.9%, 4.6%, 0.9% | 399, 399, 393 of 399 |
| t(4), N(0, 1) (controls) | either | 0.1% to 2.7% | 399 of 399 |
| skewed t, λ = 0.98, hl 1,500 (by scipy's gain) | moments, `λ₀ = 0` | 28%, 43%, 84% | 2, 2, 0 of 11 |
| | likelihood | 7.7%, 13.5%, 9.9% | 11, 11, 11 of 11 |

Two cautions from the same runs, for whoever builds it. With the start's rows trusted, a t(4) stream holding one value
of 10⁶ had the guard call 3, 13 and 31 of 399 checks converged beyond 3× (one row whose score no quadratic carries), and
the skewed t at λ = 0.9 started on the bound `λ = 0.99` in two seeds and was withheld on 93% of rows while within 0.65
of the bound by scipy. Starting the sums empty, as now, avoids both and keeps today's wait after the start; that choice
needs its own measurement.

**Fix.** A buffered start by likelihood for the five families: keep the rows until the start's precision condition
(the same `START_SE` test, read at the maximum with the observed information), fit them by the row update's own Newton
iteration to convergence, free the buffer. For Johnson's SU and the NIG the start should also wait for the score test
to reject the normal (M5-2), so its maximum is interior. **Not validated for those two:** my one attempt took the start
at the test's first rejection with no precision condition, and 4 of 12 heavy streams (JSU(0, 4) twice, JSU(0.5, 1.5),
NIG(8, 1)) then sat over the bound on every check: the same far-start failure, from a maximum of too few rows
(`out_f4b.txt`). The precision condition is not optional. **The cost to raise with the user (CLAUDE.md, bounded state):** a
transient buffer of `(y, w)` per target until the start, 16 bytes a row, capped (about 19 to 35 equal-weight rows today;
a cap such as 256 rows is 4 KB a target against 152 to 288 bytes), and a few dozen Newton iterations once a target.
(Tried and dropped, so nobody repeats it: scaling the prior's weight down by the guard's own statistic while it is
over the bound. It rescued one stuck stream of three and ran another along the ridge; `exp_jsu2.py`.)

### M5-5 · PRINCIPLE (carried-in a) · The trust radius is not what withholds near the skew's bound; it does cost at short memories
`trusted.rs:74-75, 255-260`; `skewt_fit.rs:36-40`; MODELS.md "Where the skew nears its bound".

**Measured (skewed-t port; Hansen df 5, half-life 1,500, 6,000 rows, three seeds, 354 checks against the exact box decrement; `out_skt_098.txt`, `out_skt_0.txt`).**

| λ | radius | rows withheld | converged with exact > 1× (> 3×) | withheld with exact ≤ 1× |
|---|---|---|---|---|
| 0.98 (exact ≤ 1× on 176 of 354) | `dᵀI(θ)d > 0.2`, as is | 52% | 42 (0) | 50 |
| | by `I(θ_a)` | 25% | 96 (0) | 4 |
| | by the mean of the two | 48% | 53 (0) | 42 |
| | 0.8 | 37% | 100 (0) | 48 |
| | never re-anchor | 2% | 177 (0) | 2 |
| 0.9 (exact ≤ 1× on 324) | as is | 20% | 0 | 37 |
| | 0.8 | 14% | 4 (0) | 17 |
| 0 (exact ≤ 1× on 354) | any | 1.1 to 1.4% | 0 | 0 or 1 |

At λ = 0.98 the fit is over the bound on half the checks whatever the guard does, and by scipy's gain it is further over
than the quadratic decrement says (2.5 to 4.3 times the bound where the decrement reads 1.1 to 1.6: M5-4's third
failure). Every looser radius buys its fewer withheld rows by passing fits that are over the bound. So the record's guess
is refuted: the information at the fit growing near the bound is not the cause. The cause is the start at `λ₀ = 0` and
the walk from it; with the start at the maximum the fit is within the bound on 11 of 11 checks (M5-4). The one real
re-anchor cost in the record (rows 650 to 1,096 of `tests/test_dist_fit.py`'s skewed stream, withheld at 0.19 to 0.30 of
the bound) is the half rule after a re-anchor that the same walk caused.

**Where the radius does cost: short memories (`out_short.txt`).** At a half-life of 20 the weight is about 29 rows, and
sampling noise alone moves a fit by `Δᵀ I Δ ≈ 2p/W ≈ 0.2`: the fixed radius is the size of the noise, and the fit
re-anchors for good. t on t(4): 11 to 12% of rows withheld, 137 of 1,140 checks withheld at exact ≤ 1× (in the two-seed run
all 84 such checks were for a trusted share under a half), 73 re-anchors in 11,400 rows. Skewed t: 33%. Johnson SU 29%, NIG 57%; on the build the GED
48%, Johnson SU 25 to 98%. At a half-life of 100 it is 0 to 3% everywhere.

**A principled floor for the radius, and what it measured.** Two fits that the verdict itself calls converged can
differ by `Δᵀ (W I) Δ = 4B`, with `B = χ²_p(0.95) Σω²/W` the verdict's bound (each within `B` of the maximum, on opposite
sides). A radius under that re-anchors on moves the guard has just declared to be noise. That gives
`radius² = max(0.2, k · χ²_p(0.95) Σω²/W²)`, `k ≤ 4`: 0.2 wherever the Kish size `W²/Σω²` is over `4 χ²_p/0.2` (about 160
at `p = 3`, a half-life near 55 rows), and the noise's own size below. Measured (three seeds of 4,000 rows, 1,140
checks; `out_short2.txt`):

| stream, half-life | radius² | rows withheld | withheld at exact ≤ 1× | converged at exact > 1× (> 3×) | re-anchors |
|---|---|---|---|---|---|
| t on t(4), 20 | 0.2 | 12.3% | 137 | 8 (2) | 73 |
| | floor, k = 2 | 9.5% | 109 | 9 (1) | 56 |
| | floor, k = 4 | 1.2% | 13 | 10 (2) | 6 |
| skewed t on Hansen(5, 0.4), 20 | 0.2 | 32.2% | 293 | 18 (7) | 143 |
| | floor, k = 2 | 24.1% | 211 | 23 (9) | 78 |
| | floor, k = 4 | 21.6% | 186 | 28 (12) | 37 |
| t, 60; 200 | 0.2, then k = 4 | 1.6% to 1.1%; 0 | 18 to 12; 0 | 0 | 4 to 2; 0 |
| skewed t, 60; 200 | 0.2, then k = 4 | 1.1% to 2.1%; 2.1% to 3.3% | 12 to 24; 24 to 38 | 12 (2); 0 | 4 to 5; 3 |

So the floor is right for the t (a tenth of the rows withheld, no more fits passed over the bound) and not yet for the
skewed t: fewer rows withheld at a half-life of 20, but 12 checks beyond 3× against 7, and slightly more rows withheld
at longer half-lives, where the floor acts only in the rows just after the start (the weight is small there, so the
radius is wide while the fit is still walking from its moment start). **Recommendation:** keep 0.2 now; say in the
docstring that under a Kish size of about 160 the check withholds a large share of rows (the numbers above); and
measure the floor again once M5-4's start is in, since both act on the same early rows. With four parameters and 29
rows of weight the skewed t's guard is already beyond 3× on 7 of 1,140 checks, which the docs should also say.

### M5-6 · BUG · The GED's lower shortfall is NaN for every level above ½, and a NaN slot has no reason
`ged.rs:125-132`; `dist_fit.rs:548-557`.

`lower_es` solves `Q(g, t_c) = 2α`, which has no root for `α > ½`; `gamma_q_inv` returns NaN and the slot is NaN. The
config accepts any level in `(0, 1)` (`dist_fit.rs:222-238`), and the other five families answer there. **The build:**
`family="ged"`, `es_levels=[0.05, 0.5, 0.6, 0.95]` on 5,000 Laplace rows: `es0.05_y` −3.30, `es0.5_y` −0.97, `es0.6_y` null,
`es0.95_y` null, `withheld_reason_y` null. The mean below a quantile above the median is
`−Γ(2g) Q(2g, t_c) / (2α Γ(g))` with `Q(g, t_c) = 2(1 − α)`: the same incomplete gamma at the upper tail's point.
**Fix:** branch on `α ≤ ½` as `ppf` does; and in `read_into`, treat a slot that was computed and came out NaN on a
reporting target as the bug it is (a debug assertion, and the `infinite` path or a reason of its own in release), so "a
report is a number or nothing" holds with "and nothing has a reason". No test asks a shortfall above 0.1 (M5-12d).

### M5-7 · BUG · A usable value past about 1.2e77 makes the fourth moment infinite for good
`t_fit.rs:291-303` (`third_fourth`: `d2 * d2`), read by `t_fit.rs:356`, `skewt_fit.rs:404`, `fit4.rs:200-216`.

`INPUT_BOUND` is 1e100 and its contract is a finite state that returns to a clean twin's once the row has decayed
(`model.rs:621-633`). `d⁴` overflows at `|y − mean|` over about 1.2e77; `c4 = ∞` (then `a·∞`) never decays. **The build.**
t(4) data, half-life 20, 60,000 rows (3,000 half-lives after the row), the value 1e78 at row 5: the t and the skewed t
are `not_converged` on all of the last 5,000 rows (the start's kurtosis is never finite), against 651 and 1,199 with
the value 1e76 or without it. JSU(0, 1.2) data, half-life 20, 40,000 rows, the value 1e80 at row 300, under the NIG:
the 794 `shape_unidentified` rows of the last 5,000 become identified (`LM = ∞` on every row for good). **Fix:** carry the
third and fourth moments standardized (`c3/c2^{3/2}`, `c4/c2²`), updated from the same `a`, `b` and the ratio `d²/c2'`
to the new variance, which is at most `1/(ab)`; or refuse the row to the two moments where `d⁴` is not finite and say so. The recovery tests cannot see it (M5-12c).

### M5-8 · BUG · Weights under 1.5e-154: `Σω²` underflows, every row is `not_converged`, and the start fires early
`t_fit.rs:345`, `skewt_fit.rs:393`, `ged/fit.rs:243-245`, `fit4.rs:254` (`w2 += w * w`); read at `trusted.rs:280, 330`
and each `try_start`.

The docs promise "scaling every weight changes nothing but the weights" (`dist_fit.rs:85-86`, the Python docstring),
and the model takes any weight from the smallest normal double up (`dist_fit.rs:734-741`). `w²` is subnormal below 1.5e-154 and 0
below 2.2e-162, so the Kish factor is 0 (or a few bits), the noise bound is 0 and no statistic is under it; and `se2 = … · w2/w0 = 0` passes the t's, the
skewed t's and the GED's start test on the first row with a variance (`fit4` alone asks `se2 > 0`). **The build:** t(4),
4,000 rows, half-life 1,000, every weight 1e-200: `not_converged` on 3,998 of 4,000 rows under all five families (at
weight 1, 1e-100 or 1e90: 938, 66, 306, 258 and 44). The GED already at 1e-160 (a subnormal `w²`). **Fix:** carry the
scale-free ratio `κ = Σω²/W²` by `κ' = a² κ + b²` with the Welford `a = λW/W'`, `b = w/W'`; the Kish factor is `κ W`.

### M5-9 · TEST · The tests' "exact" decrement is itself lenient where the family is far from quadratic, and the guard with it
`trusted.rs:49-65`; the tests' `exact_decrement` (`t_fit.rs:246-265`).

The "exact" reference of the Rust tests is the quadratic decrement with the expected information. Near the skewed t's
bound it understates the real gap by a factor of 2 to 3 (M5-5: 1.1 to 1.6 against scipy's 2.5 to 4.3), because the few
rows left of the kink carry curvature of order `1/(1−λ)²` that the expectation averages away. The guard passed fits at
2.5 to 2.8 times the bound by scipy on rows 2,100 to 3,000 of that stream. The Python tests do use scipy's gain, on
moderate shapes only. **Fix:** add scipy's gain as the oracle at λ = 0.95 and 0.98 (and at the t's `df` near 1), asserting
no reported fit beyond 3×; with M5-4's start that is expected to pass.

### M5-10 · PRINCIPLE (carried-in f) · NIG: 133 µs a row, two thirds of it recomputed sweeps; no speed budget for any likelihood family
`nig.rs:233-293` (`ppf_tau`, `lower_es`), `297-332` (`expected_info`); `crates/rheon-bench/src/scaling.rs:334-336, 1670-1676`.

**Measured on the build** (20,000 rows, half-life 2,000, one target, the 1-minute load near 9, so read the ratios):

| family | no levels | 2 quantiles + 1 shortfall | 7 quantiles + 2 shortfalls |
|---|---|---|---|
| normal | 0.17 µs | 0.38 | 0.59 |
| t | 1.3 | 4.8 | 9.6 |
| skewed t | 4.2 | 8.3 | 14.6 |
| GED | 3.1 | 8.5 | 14.0 |
| Johnson SU | 1.7 | 1.7 | 2.2 |
| NIG | 43 | 133 | 259 |

The bench has three `dist_fit` cells and all three are the normal family; `budgets.toml` has only the memory fields.
So a slip in any of the five iterated families is unbudgeted. In the NIG: (1) each quantile is its own Newton solve
from the mode with its own tail integral (about 26 µs each), and each shortfall repeats its quantile's solve; one sweep
of the panels gives the cumulative mass and first moment at every panel edge, after which a level is a few Newton steps
inside one panel, and the information's sweep on a learned row visits the same nodes; (2) `expected_info` evaluates the
Bessel pair twice a node (`g.w(tau)` at `nig.rs:309`, then `standard` at 311). **Fix:** budget cases for the t, the skewed
t, the GED, Johnson SU and the NIG with levels, on heavy and on normal data (the box search of `converged_in` runs on
every row of a normal stream under the t); then the shared sweep and the single Bessel pair, measured in ulps (the
second is `cosh τ` against `hypot(1, sinh τ)`, last bits only).

### M5-11 · TEST · The generated contract test never runs the GED or the NIG
`crates/rheon-core/tests/model_contract/generated.rs:1634-1662`: `mode in 0usize..4`, with arms `0, 1, 5, 6, 4, 3, _`. Modes
4 (GED), 5 and 6 (NIG, fitted and fixed location) are unreachable; the doc comment above it lists all six families.
**Fix:** `0usize..7`.

### M5-12 · TEST · Realistic cases, both sides, and the forms the fixtures freeze
- **a. `fit4`'s core tests all run on quantile grids** (`fit4/tests.rs:9-20`, every test from line 117 on; the GED's
  `tests.rs:298-327` too). A grid is the ideal sample: `a_grid_sample_of_a_normal_leaves_the_jsu_shape_unidentified`
  passes, while random normal draws are `not_converged` on 35 to 100% of rows (M5-1, M5-2). Add random-draw cases held to
  scipy's gain: N(0, 1) at 30,000 rows over several seeds (no jump of `ln δ` over 0.5 in one row; no fit 10 below the
  normal's likelihood), JSU(0, 4), t(4).
- **b. No goldens for the GED, Johnson SU or the NIG** (`tests/golden.rs:5801-5860` has the normal, the t and the skewed
  t), and the Python golden pipeline runs the t only (`tests/test_golden_pipeline.py:650`).
- **c. The bounded-input recovery tests** (`model_contract/recovery_since_2_0.rs:79-101`) hold `dist_fit` to
  `stays_finite_over`, the form for a model that keeps every row, and only for the normal, Johnson SU and the NIG. Under
  a half-life `dist_fit` forgets, so it owes the clean-twin form, for all six families; the weak form passes with
  `c4 = ∞` (M5-7). Add a weight-scale case at 1e-200 (M5-8).
- **d. Shortfall and quantile levels across each internal switch.** Every test asks `es_levels` of 0.01 to 0.1. Switches
  untested from both sides: the GED's `α = ½` (M5-6), the skewed t's `x_α = 0` (`skew_t.rs:299`), the NIG's `p = ½`
  (`nig.rs:234`), the t's `lo = ¼` (`student_t.rs:351`).
- **e. The shape thresholds of the t (2.7055), the skewed t (5.1384) and the GED (3.8415) have no both-sides test**;
  only streams that land far on one side. `fit4`'s score test has one (`fit4/tests.rs:204`); copy its form.
- **f. Fixtures.** No re-anchored fixture for Johnson SU or the NIG (the t, skewed t and GED have one), none of Johnson
  SU under a fixed location, and every `dist_fit` fixture is the contract's generic stream saved at 60 to 120 rows: no
  realistic heavy-tailed case with a fit that has re-anchored and reports its shape.
- **g.** I found no test of the reset at `lam * n_eff < MIN_POSITIVE` for the five fits (`dist_fit.rs:755-772`), nor of a
  restored state whose fit holds a NaN (M5-16).

### M5-13 · DOC · Three of six families are missing from the guide, one from the docstring's math; two numbers are wrong
- `docs/MODELS.md:69` (the table row) and `4614-4616` (the entry's lead) say "a normal, Student's t or Hansen's skewed t";
  the entry has no section for the GED, Johnson SU or the NIG (FEATURES.md:78 lists all six).
- `python/rheon/_spec_dist.py`: the GED has no "Under `family="ged"`" section (density, start, row update, quantile,
  shortfall, its Wald test on `ν = 2`, its state size), against the style rule that a docstring states every model's
  math; line 71 calls its fit "the same guarded Fisher scoring as the t", and the t's is Newton on the observed information.
- `_spec_dist.py:418-422`: "34 more … another 272 bytes" for Johnson SU and the NIG. The fields it lists sum to 36
  (1 + 2 + 4 + 10 + 4 + 4 + 10 + 1): 288 bytes. The GED's 17 (136 bytes) is not stated.
- `ged.rs:1-3`: `#![allow(dead_code)]` under "the fit that calls these functions lands in the next part": it landed;
  the allow now hides real dead code. `ged.rs:14`: "with `σ` reported": the model reports scipy's `s`
  (`dist_fit.rs:396-398`). `dist_fit.rs:113-116`: "`loc` and `scale` as the normal's" for the GED: at `ν = 2` its `scale`
  is `√2 σ`.
- `dist_fit.rs:83-85` ("a row of weight 0 handed to the model ages every weight by its decay") is the core's
  convention, asserted by `tests.rs:125-147`; CLAUDE.md's rule 9 says such a row counts in no clock, and it is the
  bank that makes it so (checked on the build: three zero-weight rows leave `weight_sum` at 1.5 under a half-life of 1
  row). Say in the module doc that the plumbing hands the row no clock delta.
- The docstring's two limits ("Near the bound of the skew the fit converges slowly…", "On a stream the normal fits…
  the rows it drifts on are `not_converged`") describe M5-4 and M5-1/M5-2 as properties of the families; they go when
  those are fixed.

### M5-14 · PRINCIPLE (minor) · The stalled row's location score is replaced under the t and the skewed t, whose densities have no cusp
`t_fit.rs:470-474`, `skewt_fit.rs:521-525`; `trusted.rs:35-41` ("at a stationary update the two are equal, and at a
density's cusp it is that score's extension"). A row can also stop short on the iteration bound or a candidate that is
not finite; there the true score is neither of those two cases, and the replacement writes the stationary value into
`G_T` for a row that is not stationary. Both densities are C¹ in the location. **Fix:** make the replacement the GED's
alone and conditional on the cusp (`ν ≤ 1` and the row at `z ≈ 0`); elsewhere keep the row's score. I expect no output
to move on the test streams (the t's rows end on their decrement).

### M5-15 · PRINCIPLE (minor) · A seventh family would be wired silently wrong
`bank/fields.rs:2002-2032` maps the family string to the core family with `_ => Normal`, the shape count with `_ => 0`
and the names with `_ => &[]`; `stream/dist_fit_rows.rs:34-43` gives any unlisted family the normal's reasons, and
`code()` (47-55) turns a reason the list lacks into a null. `DistFamily` is `#[non_exhaustive]`. A new family would get
the normal's columns over its own slots and a null reason on withheld rows; only a `debug_assert_eq!` of two local
wildcards stands in the way. **Fix:** take the slot count from `DistFitCfg::shape_slots()`, match the family
exhaustively inside the crate that owns it (a `DistFamily::shape_names()` in rheon-core), and make an unlisted reason a
loud failure. EXTENDING.md's list for a new family should name these places.

### M5-16 · BUG (minor) · `restore` accepts a fit that holds a NaN
`t_fit.rs:515-519`, `skewt_fit.rs:576-582`, `ged/fit.rs:426-430` check the shape's range and `w_t ≥ 0` only; `fit4.rs:411-417`
also checks `theta` and `info` finite. None checks `w2`, `c3`, `c4`, `anchor`, `g_t` or `c_t`, and `DistFit::restore`
does not check `w_sum`. A damaged file with `theta[1] = NaN` under the t loads and reports NaN with no reason from then
on. **Fix:** one `sound` for all five that holds every number finite (after M5-7, the moments included).

### Carried-in items, each in one line
- **(a)** The radius is not the cause; the walk from `λ₀ = 0` is (M5-4, M5-5). Keep `dᵀ I(θ) d > 0.2`. The principled
  floor `k χ²_p(0.95) Σω²/W²` for short memories is right for the t and not yet for the skewed t; measure it again after the start changes.
- **(b)** The moving curvature: yes, for both, at no cost (M5-3). The stalled row's score: no; it belongs to the GED's cusp (M5-14).
- **(c)** The far start is one case of a general defect of every start here; start at the likelihood's maximum of the
  buffered rows (M5-4). Measured: Pareto ½ from 84%/100%/3.5% `not_converged` to about 2%.
- **(d)** Yes, `shape_unidentified`, and by construction: test the normal first, report the normal's fit (M5-2). The
  `not_converged` rows themselves come from the ridge jump (M5-1) and the stale curvature (M5-3).
- **(e)** Neither a moderate tail nor the normal: the start is the data's own maximum, taken once the score test rejects the normal (M5-2, M5-4).
- **(f)** 133 µs a row at three levels, 43 with none; budget cases for all five iterated families, then one shared sweep (M5-10).

**USER items:** none is a pure taste call. Two fixes carry a cost that CLAUDE.md says to raise before they land: the
start's transient buffer (M5-4) and the change of what `loc`/`scale` mean under Johnson SU and the NIG (M5-2).

## Checked and found sound
- Student's t: scores, observed and expected information re-derived (Lange, Little and Taylor's forms in `η`); the
  series switch; cdf/ppf by the incomplete beta; the shortfall formula at every level; `df ≤ 1` as −∞.
- Hansen's skewed t: the density against `arch`'s form; the two-piece cdf, quantile and shortfall (both pieces);
  `to_kernel`'s chain rule and the `−2 g_{ln σ}/v²` term; the port built from these formulas matches the build row for row.
- GED: scores, all four information entries re-derived from `T ~ Gamma(1/ν, 1)`; the observed `νν` entry; cdf/ppf; the
  shortfall for `α ≤ ½`.
- Johnson SU: scores, the ten observed entries, the quadrature's integrand and its step's error claim, the closed
  shortfall, the start's variance and kurtosis identities.
- NIG: the density's cancellation-free exponent, scores in scipy's coordinates, the `φ` map and its Jacobian entry by
  entry, the panel rule's cut and tails, the cdf's choice of tail.
- `trusted.rs`: the transport, the trapezoid, the half rule's derivation, the verdict's statistic, `box_step`'s active-set
  search (the maximum over feasible patterns is the box maximum for a concave quadratic), the oracle's independence.
- The shape tests' null laws and quantiles (2.7055, 5.1384 twice, 3.8415); the fixed-location forms of the score test.
- Hard rules: out-of-sample by construction (`read_into` before the update); chunk invariance (no state outside
  `DistFit`; `DistFitRows.reasons` is scratch); `n_eff` before the row and its decay, each target's `min_weight` on its
  own weight; a zero-weight first row; no `unsafe`; the state's size fixed per target (537: nothing data-dependent
  today); no fixed row count (552: `START_SE` is a precision; the loops' 64 and 200 are safety bounds).
- `Serialize`'s trailing-field rule against the positional form; `restore`'s length checks per family.
- `dist_fit_rows.rs`: the reason codes, the interleave, a refused row's reasons.
- Special functions: `ln Γ`, `ψ`, `ψ′` series and recurrences; the incomplete gamma's three regimes and its inverse's
  safeguards; the incomplete beta's switch and inverse; Temme's and Steed's Bessel forms; `ndtri`'s Halley steps. Read,
  not re-measured: the second-opinion tests hold them to scipy and mpmath.
- CHANGELOG entries against the code and the record: accurate as far as they go (the limits they state are M5-4's).
