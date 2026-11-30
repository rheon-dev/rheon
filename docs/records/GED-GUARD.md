# The GED fit's convergence guard (task 558)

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
