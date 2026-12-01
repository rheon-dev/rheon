# The GED fit's convergence guard (task 558)

**Scope, 2026-11-30 (PLAN 584-pre):** the trusted-share decrement designed here is the
convergence guard of all five iterated `dist_fit` families: Student's t, Hansen's skewed t, the
GED, Johnson's SU and the NIG. Its code is one module, `crates/rheon-core/src/dist_fit/trusted.rs`.
The t and the skewed t adopted it, with both of the GED's fixes below, after the measurement in
the last section; Johnson's SU and the NIG use it without them (their curvature is held where the
rows left it, and no row's location score is replaced), bit for bit as before.

Branch read: `vm/task-558-rebased` at `9405add1d`. Beside this file: `ged_guard_sim.py` (a Python
port of the row update with each guard kept beside it), `batch.sh`, `batch_final.txt`, `summarize.py`.

## Recommendation

Keep the Newton decrement, but compute it only from rows whose linearization can still be
trusted, and scale it by the share of the weight those rows carry. Reject (a), (b) and (c).
Fix the start first: it is the larger defect.

## Two findings that change the question

1. **The start fires on row 2 with ν₀ = 200, every time** (24 of 24 streams). Two points have
   kurtosis 1, below κ(200) = 1.8, so `shape_for_kappa` returns `NU_MAX`; there the information on
   `ln s` is ν, so the `START_SE` check passes at once. The next rows are learned at `|z|^200`:
   that is the "early displacement". Starting at ν₀ = 2 under the same check (it passes at row 30)
   cut the exact decrement at 4,000 rows from a median 0.22 of the bound to 0.07. This is from the
   port; confirm in Rust with one assertion on the start's row and ν₀.
2. **The fits are not all converged.** With the branch's start the exact decrement at 4,000 rows
   is over the bound in 4 of 24 streams (one ν = 0.8 stream: scipy's likelihood-ratio form is 2.35
   times the bound). The guard must be able to say so.

## First principles

"Converged" is an in-sample statement: twice the log likelihood between the fit and the maximum
of the decayed sample is under the noise bound. A bounded state can learn that three ways.

- **Transport stored rows to the current fit** (the surrogate). A row's error is second order in
  the distance between the fit it was learned at and the fit now, so rows learned far away stay
  wrong, and nothing in the state says how wrong. Re-anchoring at the expected information is
  circular: the row's first-order condition then makes the gradient zero. A forgetting factor
  keeps garbage and forgets real gradient (0.005 to 25 times the bound where the exact was 0.2 to
  0.3). A cubic term fails outside the series' radius, where the early rows are.
- **Out-of-sample evidence**: the pre-update scores, or the fit's drift. They are one statistic,
  since the first-order condition makes the step `I⁻¹` times the score. Under a converged fit its
  noise is `χ²_p`, the size of the bound itself, and a stiff prior hides a gap from the drift
  form. This is (b); without decay it has no half-life to read.
- **Keep the data** (a quantile sketch): the only exact route, at roughly 100 centroids a target
  and a pass over them per status. It would have to be raised as state growth; not needed.

So: transport, restricted to where it is valid, with the rest accounted for.

## Design: trusted-share decrement

State per target: the anchor `θ_a`, and `G_T`, `C_T`, `W_T` (32 bytes more than now).

- Row, after the fit moves by `d` to `θ`: `G_T ← G_T − C_T d + w g(y; θ)`, `C_T ← C_T + w J(y; θ)`,
  `W_T ← W_T + w`; all decay by λ. For the GED, `J`'s location row is expected (`I_μμ`, zero cross
  terms): the observed cross terms are unbounded at a data point for ν < 1.
- Trust: if `(θ − θ_a)ᵀ I(θ) (θ − θ_a) > 0.2`, set `θ_a ← θ` and zero the three sums. The left side
  is twice the Kullback-Leibler divergence per row between the two fitted distributions.
- The start sets `θ_a = θ₀` with zero sums. No pseudo-row: it asserts the convergence under test.
- Converged iff `W_T ≥ W/2` and `(W / W_T²) G_Tᵀ I(θ)⁻¹ G_T ≤ χ²_p(0.95) Σω²/W`.

`G_T / W_T` is the mean score, so the statistic is the whole sample's decrement. At a converged
fit it is `χ²_p (1 − s)/s` times the Kish factor, `s = W_T / W`; at `s = ½` that is exactly the
bound's 5%, which is where the half comes from. After a move the status returns once the weight
learned since exceeds the weight before: one half-life under decay, a doubling without. That is
(b)'s stability, derived, with the gradient (b) lacks.

## Measured

90 streams (GED ν = 0.8 to 4 and t ν = 4; no decay, and half-life 500 with a scale and location
change), 1,430 checks against the exact decrement, which agreed with scipy's optimizer on the
likelihood-ratio form at the final rows.

| guard | identified beyond 3× the bound (of 108; want 0) | identified under 0.3× (of 789) |
|---|---|---|
| branch surrogate | 3 | 509 (5 of 87 on the branch's start) |
| pre-update scores, the class of (b) | 24 | 532 |
| trusted share, radius² 0.05 / 0.2 / 0.8, no half rule | 2 / 1 / 3 | 601 / 636 / 632 |
| trusted share, radius² 0.2, half rule (recommended) | 0 | 587 |

Recommended guard, identified under 0.3×, by group: GED ν > 1, 175 of 204; ν ≤ 1, 59 of 80; decay
with a change, 139 of 217; the branch's start, 57 of 87.

## t and skew-t

Not luck: the t's scores are bounded and its start has η₀ < ¼, so its remainders are small.
Without decay its surrogate's decrement was within about 3× of the exact one, both under 0.04 of
the bound. But its tracking test runs only under a half-life of 2,000, and it reported 4 of 16
not-converged checks as identified, where the new guard reported 0 of 16 and identified 157 of 201
clearly converged checks against 178. Replace both, as a separate change before `dist_fit` is
released, so the status means one thing. Skew-t was not simulated: measure it first.

## Test plan

- **Oracle, identified**: GED ν = 1.2 and 4, with and without decay. scipy maximizes the weighted
  `gennorm.logpdf` sum from the fit; twice the gain is under 0.3× the bound and the status is
  identified. In Rust: the exact-gradient helper `t_fit`'s tests have, solved by `crate::oracle`.
- **Oracle, withheld**: half-life 500, scale ×4 and location +3 at row 3,000. At row 4,000 the
  gain was 11× the bound (one seed): assert over 3× and `not_converged`.
- **Shape**: a normal sample is `shape_unidentified` and scipy's `gennorm` against `norm`
  likelihood ratio is under `χ²₁(0.95)`; a long ν = 1.2 sample is over it and identified.
- **Each threshold from both sides**, on constructed states: the radius, `W_T` against `W/2`, the
  statistic against the bound, ν at each search bound with the gradient pointing in and out.
- **Tracking without decay**, all three families: `G_T W/W_T` against the exact gradient.
- **Start**: its row and ν₀ on a random sample.
- **Property**: over seeds, never identified where the exact decrement is beyond 3× the bound.
- **State**: a fixture saved after a restart; a zero-weight row changes nothing.

## Limits

Unit weights, six seeds a scenario, one Fisher-scoring loop for both families. (b) was measured
in its score form, not as worded; the cubic term and the sketch were reasoned, not run. Below
ν = 1 the guard withholds more (59 of 80). The fit's own slowness is a separate matter.

## Amended 2026-11-30: the cusp and the stale curvature (task-558-mac)

`tests/test_ged_guard.py`'s heavy-tail case (ν = 1.2, 8,000 rows, no decay) was withheld as
`not_converged` from row 156 to the end, where scipy's likelihood ratio put the fit at 0.1 of the
bound (0.73 against 7.81 at row 7,500). It failed at `2b732c82` as well, on this Mac. Two defects
in the transport, both found by tracing `G_T` against the exact score sum over the trusted rows:

1. **The cusp.** The fit's shape passed through ν ≈ 0.82 early on. For ν < 1 the row's density
   has a cusp at `z = 0` with an unbounded location score `ν|z|^(ν−1)/s`, so a row near the fit
   pulls its own update onto the cusp. The halving stops at `|z| ≈ 10⁻¹⁰` with no ascent left,
   and the score stored there was ±40 (six such rows put `G_T,μ` at 96, where the exact sum was
   −2). No transport removes it, and without decay or a re-anchor it stays. Fix: where the row's
   update stopped short of its first-order condition (the loop did not end on its decrement),
   its location score is the subgradient that condition picks, the prior's pull
   `[λW I(θ') d]_μ / w`. Where the update is stationary the two are equal, so this is that score's
   extension to the kink.
2. **The stale curvature.** `C_T` held each row's curvature at the fit it was learned at. As the
   shape moved from 0.82 to 1.19, inside one anchor (radius² 0.12), `G_T,ν` drifted to −100 where
   the exact sum was +73. Fix: `C_T` moves with the fit by its expectation,
   `W_T [I(θ) − I(θ')]`, and `G_T` is carried by the mean of the curvature at the step's two ends.
   The observed part of `C_T` stays: its departure from the expected is kept.

Measured on 72 streams (ν = 0.8, 1.2, 2 and 4; no decay, half-life 2,000, and half-life 500 with
location +3 and scale ×4 at row 2,000; 3,000 rows, six seeds each; a check every 25 rows from
row 100), against the exact whole-sample decrement:

| guard | identified beyond 3× (want 0) | identified under 0.3× (of 6,500) |
|---|---|---|
| as before | 1 | 4,973 |
| cusp fix only | 6 | 5,930 |
| cusp fix and moving curvature (adopted) | 5 | 6,173 |

All five beyond-3× checks are ν = 0.8 streams. For ν < 1 the exact decrement is not a measure:
the likelihood's maximum sits on a data point's cusp, so the decrement at a fit near one is huge
(1,287 times the bound in one case). By scipy's likelihood ratio, maximized from the fit and from
each of the five data points nearest its location, the five are at 0.03, 0.21, 0.56, 0.65 and 1.06
times the bound: none is beyond 3×. On the heavy-tail stream the guard now identifies 7,899 rows,
where the exact decrement is under the bound on 7,895. Unit tests:
`a_shape_that_moves_from_the_start_is_tracked_within_the_sums_noise` (ν = 0.8's location was 17
noise units off, ν = 4's shape 1.4) and
`a_row_learned_onto_its_cusp_adds_the_first_order_conditions_location_score` fail on the old
build. What remains: at ν = 4 over 4,000 rows the shape moves about 1.7 inside one anchor, and
`G_T,ν` is still 1.6 noise units off (6.3 before), so the guard withholds a fit at 0.66 of the bound.

## Amended 2026-11-30: the t and the skewed t adopt it (PLAN 584-pre)

The section "t and skew-t" above asked for both to be replaced, skew-t measured first. Both
were measured, the surrogate and the trusted share kept side by side in one state on the same
fit (the guard does not feed the fit, so the two see the same `θ` path), against the exact
whole-sample decrement `gᵀ (W I(θ))⁻¹ g` over every learned row at its decayed weight, read
against `χ²_p(0.95) Σω²/W` over the coordinates not held at a bound. 15 scenarios, six seeds
each, 3,000 rows, unit weights, a check every 25 rows from row 50 (714 checks a scenario):
t of 1, 2, 3 and 6 degrees of freedom, the normal, and Hansen's skewed t (6, λ = 0.4), each
without decay and at a half-life of 1,000 (t2 at 300, t3 also at 200); t(4) with location +3 and
scale ×4 at row 2,000, without decay and at a half-life of 500; and the normal turning into
t(2) at row 1,500 at a half-life of 500. Every stream is drawn as `1 + 2 x`.

| family, guard | converged | beyond 3× (want 0) | beyond 1× | converged under 0.3× | withheld at or under 1× |
|---|---|---|---|---|---|
| t, exact | 10,593 at or under 1× | | | 10,008 under 0.3× | |
| t, surrogate | 9,863 | 9 | 73 | 9,300 | 803 |
| t, trusted share | 9,661 | **0** | 1 | 9,235 | 933 |
| skew-t, exact | 9,449 at or under 1× | | | 9,043 under 0.3× | |
| skew-t, surrogate | 8,866 | 19 | 100 | 8,488 | 683 |
| skew-t, trusted share | 8,426 | **0** | 6 | 8,199 | 1,029 |

Every check the surrogate called converged beyond 3× is on the Cauchy streams (t1, with and
without decay): 5 and 4 for the t, 10 and 9 for the skewed t, whose tail cannot reach a Cauchy
one. On the 13 other scenarios neither guard converged a fit beyond 1×. What the trusted share
costs is withholding: on streams the fit fits, it withholds after the start and after each
re-anchor until the rows learned since hold half the weight, where the surrogate (which took the
start's rows as a converged pseudo-row) did not. The largest costs are the skewed t on a normal
stream without decay (84 checks of 714 withheld at or under 1×, against 0) and on t(3) (32 and
27). Where the tail thickens it withholds less than the surrogate (276 and 329 against 348 and
347); after a change of location and scale, about as much (t: 230 against 224 without decay, 196
against 191 at a half-life of 500). On short heavy streams
under decay (`skewt_fit`'s `a_heavy_tail_does_not_collapse_the_scale`, 800 rows of skewed t(4)
at a half-life of 300), the rows withheld went from 29–66 to 127–278 a stream, the last re-anchor
between rows 82 and 198, the exact decrement at or under the bound on most of them.

Two more costs, found after the table. Near the skewed t's bound of the skew (df 5, half-life
1,500, 10 streams of 6,000 rows) the share of rows withheld rose from the surrogate's 0.6%,
2.5%, 6.1%, 10.3%, 26.0% and 31.8% (λ = 0, 0.5, 0.9, 0.95, 0.98, 0.99; measured before, on other
seeds) to 3.0%, 4.7%, 11.5%, 21.4%, 42.2% and 46.2%. Against the exact decrement at λ = 0.98
(three seeds, a check every 50 rows): 210 checks withheld, 64 of them at or under the bound; 150
converged, 41 of them over it (none was measured beyond 3× there). And on `tests/test_dist_fit.py`'s
skewed stream (t(5) folded 1.6/0.4, half-life 1,000), whose tail drifts toward the family's bound,
the fit re-anchored near row 650 and was withheld to row 1,096 at an exact decrement of 0.19 to
0.30 of the bound. A likely cause, not yet checked: the trust radius is measured in the
information at the fit, which grows fast as `η` nears its bound, so a drift the likelihood barely
notices there restarts the sums.

Adopted for both families: the trusted share is the only one of the two that never called a fit
converged beyond 3× the bound, the record's first criterion, and it makes the status mean one
thing across the five families. Its price, more rows withheld on the way in, is the one the GED
pays. Tests: the trusted gradient against the exact score of the trusted rows (with and without
decay, light and heavy tails); each condition from both sides; the re-anchor; the stationary row's
first-order location score; over seeds on the Cauchy and regime streams, never converged beyond
3× (extended); and `tests/test_t_guard.py` against scipy's `t` and arch's `SkewStudent`
likelihood maxima, with the regime change withheld.
