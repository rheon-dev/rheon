# REVIEW M2: `hmm` (rheon/main 3d174eac1 against v2.0.0)

Read: every line of `crates/rheon-core/src/hmm.rs` outside its pre-2.0.0 tests, all of `hmm/stabilized.rs`,
`factor.rs`, `options.rs`, `conjugate.rs`, `smooth.rs`, `spherical.rs`, `review_tests.rs`, `tests_522.rs`,
`tests_stabilized.rs`; `tests_shape.rs`, `tests_factor.rs`, `tests_span.rs` by their doc comments and bounds; the diff
of `hmm.rs`'s test module; `hmm_cfg` and the `Hmm` spec variant in rheon-polars, `spec/smooth.rs`; the Python builder
and its docstring; MODELS.md's entry, the how-to, the CHANGELOG entries, rule 5's exceptions 20 and 22;
`tests/test_second_opinion_hmm.py` (head and the extensions oracle). No build was run. Where a number decides a
finding it comes from a numpy port of the documented rule, kept in `.claude/coord/584/M2-evidence/` (`stab.py` is the
port; it reproduces the how-to's printed 93% and 53%). A port is evidence, not the library: each such finding says so.

## Verdict

The code is careful and closely tested: the stabilized recursion and its factor form are the equations they state
(re-derived below), rules 2, 3, 8, 9 hold on every path I traced, the loaders for schemas before 70 do what exception
22 says, and the second-opinion test rebuilds the rule from hmmlearn and scipy. The defects are at the edges of the
new surface and in the decision itself. One output is wrong (the smoother under `tvtp`). Two parts of the stabilized
prior's design fall short from first principles: its target under `full` is a diagonal, which erases correlation the
regimes share, and its scale `ψ` takes one row at full weight, so an extreme row poisons every state's prior for ten
half-lives and the how-to's advice for that case does not work. **On the +18.2%**: the cost is real work (the scale's
tracker, a per-state shrink, the aged read) and I found no large bit-identical recovery, only small ones (M2-14). It
buys what the tests hold, the three NaN faults ended and a returning regime recovered, on streams whose features are
independent within a state. On features that share correlation the port shows it buying less than 2.0.0's read at
short half-lives and far less than a pooled-matrix target (M2-2). So sign the cost off together with M2-2 and M2-3,
not on its own. Separately, the factor form's width (13) was measured under the ridge; under the prior it pays a
refactorization every `1.5τh/ln 2` rows and by the docs' own figures no longer beats the exact form at 13 to about 20
features under short half-lives, while being approximate (M2-6).

Counts: BUG 4, PRINCIPLE 6, TEST 1, DOC 3, USER 1.

## Findings

### M2-1 BUG: the fixed-lag smoother reads every lagged step through the current row's `Π`, which is wrong under `tvtp`
`crates/rheon-core/src/hmm.rs:1580-1587` (`sm.read(pi, f_cur, ..)`), `:1877-1880` and `:1962-1965`
(`sm.advance(&work.pi, ..)`), `hmm/smooth.rs:108-148, 152-174`; nothing refuses the pair
(`hmm/options.rs:373-408`, `rheon-polars/src/spec/smooth.rs:127-160`).
Under `tvtp` the matrix is a function of each row's `z_t` by design. The smoother's backward pass uses row `t`'s
`Π(z_t)` for all `L` steps, and its forward anchor `α_{t−L}` is advanced with `Π(z_t)` too, where the right matrices
are `Π(z_{t−L+1}) .. Π(z_t)` and `Π(z_{t−L})`. The module claims agreement with batch forward-backward "at fixed
parameters"; under `tvtp` with fixed coefficients that is false.
Scenario (`M2-evidence/tvtp_smooth.py`, the algorithm as coded against exact forward-backward with each row's own
matrix; 2 states, `B = [[3,−3],[−3,3]]`, `z = ±1`, lag 3, 40 rows): the smoothed probability is off by up to 0.9997
and its argmax differs on 10 of 37 emitted rows.
First principles: the smoothed posterior is defined by the transition each step actually had. Under count-learned
`Π` the current matrix is a stated approximation of a drifting parameter; under `tvtp` the per-row matrix is the
model. Fix: keep each lagged row's `z` (8 bytes a row) or its `Π` in the ring and use it per step, or refuse
`smooth_lag` beside `tvtp_coef` until then. No test combines the two.

### M2-2 PRINCIPLE: under `full`, seeded states forget toward `diag(ψ)`; the principled target is the pooled within-state covariance
`hmm/stabilized.rs:11-26` (the choice), `hmm.rs:1256-1281, 2256-2275` (the read), docstring
`python/rheon/_spec_regimes.py:302-323`, MODELS.md "Under full and diag".
The user's own review found the diagonal prior erasing regimes that differ in correlation (C4-BD-GIVEN, 0.792 against
0.948 under the ridge) and fixed it for *given* states only. Seeded states, the default path, still read
`(W·M + P₀·diag(ψ))/(W + P₀)`. `P₀ = d` is a fixed share of every state's matrix in steady state,
`P₀/(W + P₀)` with `W ≈ h/(K ln 2)` (16% at `d = 4, K = 2, h = 30`; 35% at `d = 13, K = 3, h = 50`), and a diagonal
target shrinks every correlation by that share, including correlation all regimes share (a common factor in returns).
The variance along a low-variance direction is inflated most, and a state that falls behind holds more prior, so it
falls further.
Evidence (port, `M2-evidence/e2.py`, `e2c.py`; two regimes, equicorrelated features, means apart along the contrast
direction, states seeded from the true labels so the seeding is not what is measured; 10 seeds of 4,000 rows; share
of rows in the true state, mean (worst)):

| stream | `h` | 2.0.0-like ridge | `diag(ψ)` as coded | pooled matrix |
|---|---|---|---|---|
| d 4, ρ 0.8 | 30 | 0.797 (0.549) | 0.693 (0.351) | 0.956 (0.950) |
| d 8, ρ 0.8 | 30 | 0.562 (0.517) | 0.528 (0.485) | 0.920 (0.901) |
| d 8, ρ 0.8 | 60 | 0.814 (0.643) | 0.592 (0.519) | 0.934 (0.929) |
| d 4, ρ 0.5 | 30 | 0.774 (0.534) | 0.875 (0.709) | 0.913 (0.905) |
| d 4, ρ 0 | 30 | (n/a) | 0.890 (0.880) | 0.890 (0.878) |

At `h` of 100 and 400 the pooled target is within 0.011 of the better of the other two in every cell. A regime absent 20 half-lives and back for 300 rows (the study's design):
`diag` 0.19, 0.88, 0.50, 0.13, 0.40, 0.00 over six cells; pooled 0.99, 0.98, 0.96, 0.88, 0.90, 0.86.
First principles: shrinking class covariances toward the pooled covariance is Friedman's regularized discriminant
analysis (1989), is what `tied` already reads, is what scikit-learn's `BayesianGaussianMixture` uses as
`covariance_prior` under `full` (the data's covariance, a full matrix), and is affine-equivariant where `diag(ψ)` is
only scale-equivariant. With independent features it is the diagonal prior. Every test stream that seeds its states
draws independent features within a state, so the suite cannot see this (M2-13).
Fix: under `full`, target `diag(√ψ)·R·diag(√ψ)` with `R` the pooled within-state correlation (tracked slowly like
`ŝ`, or read from the states' co-moments at each move); the shaped machinery (`factor_shrunk_toward`,
`shift_prior_shaped`) already reads a full-matrix prior. Cost to state before it lands: `d(d+1)/2` numbers a model
and about `K·d²/2` flops a row if tracked. Reproduce on the library first (the study's grid plus a common-factor
stream); it moves outputs and the layout, so it is a rule-5 exception of its own.

### M2-3 PRINCIPLE: `ψ` takes one row at full weight, so an extreme row poisons every state's prior for ten half-lives
`hmm/stabilized.rs:541-571` (`observe`), `hmm.rs:2314-2390` (`e`).
`e_i = Σ p_l (x_i − μ_li)²` enters `ŝ` at `w/V` with no bound, and `ψ` is shared by every state and remembered ten
times longer than the data. Under the ridge an extreme row damaged the state that took it; now it also inflates the
prior of the states that did not, and the returning-state read `Σ → Ψ` is the inflated one, which is the case the
prior exists for.
Evidence (port; `M2-evidence/e1.py` on the how-to's own stream, one row at (1000, 1000)): `ψ` goes from 0.9 to 501
(`half_life = inf`) or 683 (`h = 200`) and is still 436 to 562 three hundred rows later. `e1b.py`, three regimes,
one row at 300, share in the true state over the three half-lives after it, 12 seeds: 0.757 as coded against 0.887
with `e_i` capped at `25ψ_i` (`h = 100`); 0.722 against 0.778 at `h = 400`; before the row 0.92.
First principles: a stabilizer must have bounded influence; the scale of a prior is a nuisance statistic and should
be a robust one (a winsorized or Huber-type update of `ŝ`, with its consistency factor, or a quantile-based scale;
the cap is a calibration, e.g. 95% Gaussian efficiency, not a row count). Fix: bound each row's contribution to `ŝ`
relative to `ψ`, and test the how-to's stream at three states.

### M2-4 BUG: `means_weight = 0` is accepted and collapses every state's mean onto the first learned row
`hmm/options.rs:411-417` (finite and at least 0), `hmm.rs:818, 832-868` (`from_moments(d, means_weight, ..)`),
`hmm.rs:2001-2004, 2030-2035` with `stabilized.rs:526-532, 508-523` (a pool of no weight seeds nothing).
At weight 0 a given state's first learned row has `a = 0, b = 1`, so its mean becomes the row (every state whose
posterior is above 0, in practice all of them): after one row all `K` means are equal. Where the given covariances
are the same multiple of the identity (no shape), `ŝ` is never seeded and the first row reads
`Σ = precision_prior·I`, not the covariance given: with `covs = I` and `precision_prior = 1e-2`, a variance a
hundred times too small, which is review HMM-2's fault through another door. `means_weight = 0` is hmmlearn's
default, so a ported configuration will pass it. Fix: require `means_weight > 0` and say why (a pair with no weight
is no starting point for an online step), or keep the given mean until the state has weight; add the test.

### M2-5 BUG (537): the `warm_rows` buffer has no cap
`hmm.rs:456-462` (only `warm_rows >= k`), `:1807-1813`. `kmeans` and `bocpd` hold `warm_rows × d` to 256 MiB when
the spec is built (`cluster/kmeans.rs:366-376`, `bocpd.rs:646`); `hmm` does not, and only its `warm_span` is capped
as rows come. `hmm(warm_rows=10**9)` with 50 features buffers 432 bytes a row a group (`KMeans::warm_mib`'s count), reporting
`below_warm_rows`, until memory runs out; the seeding then copies the buffer once more (`hmm.rs:1607`). `MAX_K`'s
comment names this very pair (`k = 2^62` with `warm_rows = 2^62`) and capped only `k`. Fix: refuse a `warm_rows`
whose buffer passes `KMeans::WARM_BUDGET_MIB` in `HmmCfg::validate`, in `kmeans`' words.

### M2-6 PRINCIPLE: the factor form's width was measured under the ridge; under the prior it is approximate and, at short half-lives, not faster
`hmm.rs:755-763` (`FACTOR_FROM = 13`), `stabilized.rs:45-79`, MODELS.md's last paragraph of "The update".
Exception 20 landed the form at 13 where it was exact to rounding and 0.93 of the co-moment form's time. Exception
22 made it hold the prior lazily: a quadratic form within `16/15`, posteriors off by up to 0.050 and a near density
by 0.33 nats (the tests' own bounds), plus one refactorization and a `d³/6` layout each `1.5τh/ln 2` rows (6.8 rows
at `h = 50`, 2.7 at `h = 20`). The docs' own two measurements multiply to 0.93 × (1.10 to 1.20) = 1.02 to 1.12 of the
co-moment row at 13 features and `h = 50` (0.75 × the same = 0.83 to 0.90 at 20); counting a move as one
factorization, an estimate and not a measurement, `h = 20` gives about 1.30 at 13 and 1.12 at 20. MODELS.md and the
CHANGELOG compare the form with "the decaying ridge it replaces", never with the exact stabilized recursion at the
same width, which is the choice a 13-feature user is given. An approximation has to buy something. Fix: measure stabilized factor against
stabilized co-moments at `h` of 20, 50, 500 and `d` of 13 to 32 on both platforms, and take the form only where it
wins by a stated margin at every half-life (by the figures above, nearer 24 to 32), or choose the form from the
measured rows between moves. Also cite both bounds wherever one is cited (the CHANGELOG gives 0.009 alone).

### M2-7 PRINCIPLE (552): `warm_rows = 1,000` is a row count standing in for "the buffer holds every regime"
`rheon-polars/src/stream/model_cfgs.rs:1427-1433`, docstring `:139-151, 463-475`. The docstring's own measurement
(worst share 0.95 from 1,000 rows, 0.81 from 500, 0.46 from 50, regimes lasting 50 rows) shows the number is tuned
to that stream's dwell time. The condition it stands for is checkable in the buffer: seed when a `K`-state split is
supported against `K − 1` (a likelihood-ratio or BIC comparison of the hard-assignment Gaussians, as `garch`'s start
waits on a likelihood-ratio test) and every state holds enough weight for its shape, withholding with a reason until
then, the buffer held to the warm-up budget. `warm_span` has the same nature on the clock.

### M2-8 BUG (low): a smoother step that underflows leaves a stale anchor and reports a label with no value
`hmm/smooth.rs:152-174, 236-259`. The ring keeps `exp(ln f − max ln f)`, which underflows to 0 where the filter,
in logs, does not. With a transition matrix that has exact zeros (`transition_prior = 0` and a left-to-right
`transition`) and a row 745 nats nearer an unreachable state, `advance_alpha` fails: `read` writes NaN, but
`advance` still pops the ring, keeps the old `alpha_old` (so every later smoothed row silently skips that row's
evidence), and sets `last_valid = emitted_ok`, so `smoothed_for` names a row whose `smoothed_state` is null. Fix:
keep the lagged filtered posterior the filter itself computed (it is `α_{t−L}` exactly) rather than re-deriving it,
and set `last_valid` from the read.

### M2-9 PRINCIPLE (537) / DOC: `max_state_bytes` caps two unrelated things with defaults a thousand apart
`hmm.rs:712-718`, `hmm/options.rs:382-408`, docstring `:105-114, 152-165`. The smoother's cap defaults to 256 KiB
and the warm-up span's to 256 MiB; one option sets both, and its ceiling (64 MiB) is below the warm-up's default.
`hmm(warm_span="1d", smooth_lag=5000, max_state_bytes=1_000_000)` sized for the smoother silently cuts the warm-up
from 256 MiB to 1 MB, and the run stops at about 5,200 buffered rows of 20 features (192 bytes a row). The docstring gives "default
262,144" for both. Each data-dependent part should have its own named cap; at least say what the one option does.

### M2-10 DOC: the how-to and the docstring say a larger `prior_rows` guards against a captured state; it does not
`docs/how-to/keep-hmm-states-on-their-regimes.md:98, 155`, `_spec_regimes.py:477-484`. `prior_rows` acts on
covariances; a capture is a mean dragged by `b·δ` and a co-moment blown up by `a·b·δδᵀ`, and the pooled variance the
prior pulls toward is itself inflated by the row (M2-3). Port, the how-to's stream: 0.53 of rows in their true state
at `prior_rows` of 2, 20 and 200, at `half_life` inf and 200 (clean: 0.93 and 0.96). The row replaced the old
`precision_prior` advice without a measurement. Drop the guard from the table and the Limits note, or measure one
that works.

### M2-11 DOC: the docstring was not updated for `"spherical"`
`_spec_regimes.py`: `precision_prior` (`:72-76`), `prior_rows` (`:166-175`), "The update" (`:302`) and the Notes say
`"full"` and `"diag"`; `spherical` takes the prior too (`hmm.rs:906-910`) and the core's refusal names all three.
`covs` (`:125-129`) is described as `n_components` matrices of `d × d`; under `spherical` the core requires
`n_components` scalars (`hmm.rs:357-367`), so the documented shape is refused. Raises (`:237-238`) lists "a
`covariance_type` other than full, tied or diag". `means_weight` and `covariance_prior` state no math: with given
means `μ₀`, `μ_l = (w_m μ₀ + Σ γx)/(w_m + Σ γ)` and `Σ_l = (Ψ₀ + scatter)/(max(w_c − c, 0) + Σ γ)`, `c = 1` under
diag and spherical and `d` under full and tied, and a scalar `covariance_prior` is the diagonal only (hmmlearn
broadcasts a scalar to every entry under `full`).

### M2-12 DOC: `options.rs` claims every combination round-trips in compact msgpack; a kept test says it does not
`hmm/options.rs:8-11, 634-641` against `hmm/review_tests.rs:369-399` (`should_panic`: `tied` with a `warm_span`
writes no prior and then its place). There is a principled answer, so this need not wait on the user: trim only a
suffix, that is, write a field whenever a later one is written (as the `has_extras` branch already does). Named
files of states with no hole keep their bytes; only the hole cases gain a nil. None of rheon-core's `hmm` fixtures has the hole
(`hmm_warm_span` is `diag`, which holds a prior; the bank fixtures were not checked). Otherwise correct the two comments.

### M2-13 TEST: missing cases
- `smooth_lag` beside `exog_tvtp` against forward-backward with per-row matrices (M2-1).
- A seeded `full` stream whose features share correlation, steady and with a returning regime, both sides of 13
  features (M2-2); every seeded stream in `tests_stabilized`, `tests_factor` and the fixtures is independent noise
  about a centre, which is the degenerate case for a covariance prior.
- One extreme row at three states: the other two states' share after it (M2-3).
- `means_weight = 0` (M2-4); `warm_rows` past the budget (M2-5).
- A frozen fixture of the factor form under a shape (given states at 13 features or more): `hmm_given` is 2 wide,
  so `shift_prior_shaped` and `refactor_shifted_full` continue under no fixture.
- Review fable2's fault streams (C2a to C3b) under `tied`, the one learning shape left on the decaying ridge; the
  jitter ladder probably carries it, and nothing says so.
- The factor form's row cost against the exact form at a short half-life (M2-6), as a budget case.

### M2-14 PRINCIPLE (cost): small recoveries in the stabilized row, and `predict` clones the model
`stabilized.rs:449-455`: `shrink` forms `p0 * p / t` per coordinate per state; `p0 * p` is the same for every state,
so caching `P₀ψ` when `ψ` moves is bit-identical and saves `K·d` products a row. `hmm.rs:2348-2357`: `e` recomputes
the `K·d` deviations the densities formed. `hmm.rs:2428-2438`: `predict_stabilized` clones the whole model for each
call, and the stream scores every zero-weight row by `predict`; outside the factor form the aged read needs only
`λ·W` in the shrink (as the conjugate path's `lam_age` does), to the bit, with no copy. None of these recovers the
+18%; I could not measure them.

### M2-15 USER: `τ = 1/16`
If the factor form stays under the prior at widths where it is clearly faster (M2-6), `τ` is a pure accuracy-for-time
dial: half of it halves the read's error and doubles the refactorizations. No principle picks 1/16 over 1/32 or
1/8; it should be chosen from the measurement M2-6 asks for.

## Checked and found sound
- Stabilized recursion: `ν̄ = λν + (1−λ)ν₀` gives `(W·M + P₀Ψ)/(W + P₀)` with `W ← λW` before the read; `P₀` stays `P₀`.
- Factor form algebra: `α = λ(W+P₀)/(λW+P₀)`; the learned step `σ' = σ(W+P₀)/(W'+P₀)`, `L'L'ᵀ = LLᵀ + (Ww/W')/((W'+P₀)σ')δδᵀ`; `shift_prior`'s `diag(q)/((W+P₀)σ)`; restarts at the prior and at the ridge; `lift_sigma` by exponent; `matrix()`'s column packing.
- `ages_out` and `age_stabilized` decide alike (same arithmetic), both sides tested.
- Rule 2: every output read before the update, `ψ` included. Rule 8: `out.n_eff` before decay on every path, failed and refused rows included. Rule 9 in the core: zero-weight rows age weights, counts, `V` and `f` only; the transient move is put back; the stream scores weightless rows by `predict` (`stream/weightless.rs`).
- Rule 3: no chunk-dependent state; `slow_at` and `Factors` are derived and bit-neutral.
- Rule 5: schema 69 and 70 loaders (`stabilize_loaded`, `take_up_factors`), the `shaped` flag and `kept_before`, restore's shape and weight checks, `Saved`'s trailing skip; exceptions 20 and 22 say what the code does.
- `predict` is the step's read to the bit (`λ·a + prior` against the stored product), in every form.
- Transition counts: decay before the read, `Π₀` as prior mean, `τ = 0` fallback, `tvtp` softmax about its maximum.
- Conjugate path against hmmlearn's `_do_mstep`: denominators `max(w_c − 1, 0)` and `max(w_c − d, 0)`, `data_w` apart from the pseudo-row, `1e-5` floor; the oracle test passes a matrix where hmmlearn would broadcast a scalar.
- `Shape::of`: none only for the same multiple of the identity; `fallback_of` is 1 under a shape.
- `seed_centres(.., allow_dup = true)` cannot return `None` at `warm_rows >= k`, so the buffer cannot grow past the seeding row.
- Warm span: cap admitted before any field moves, half-cap warning on the seeding row, refusal on load past the cap.
- Smoother at fixed `Π`: the recursion is forward-backward; ring bytes checked at build; zero-weight and `clear_lags` handled.
- `prior_rows = d` under `diag`: probed in the port on volatility regimes at `P₀ = d` against 1; no consistent difference, so no finding.
- No `unsafe`; no libm result is stored (the slow decay's `powf` is derived on load, `σ` is lifted by its exponent, the rest is `sqrt` and the four operations).
- Reader-facing docs cite no plan or record (docstring, MODELS entry, how-to). Rust module docs do cite tasks and reviews, which the rule allows for code comments; rustdoc of the public Rust interface is X4's question.
