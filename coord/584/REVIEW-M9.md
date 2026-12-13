# REVIEW M9: ewridge, solve, gramfit, exact, ewdiag, sqsum

Read at `rheon/main` 3d174eac1, every changed line of `crates/rheon-core/src/{ewridge.rs, ewridge/*, solve.rs,
solve/small_tests.rs, gramfit/*, exact.rs, ewdiag.rs, sqsum.rs}` against v2.0.0, with the Python builder
(`python/rheon/_spec.py`, `ewridge`), the `ewridge` rows of `docs/MODELS.md` and `docs/OUTPUTS.md`, the CHANGELOG
entries, and the tests named below. Nothing was built or run but the Python checks in
`.claude/coord/584/M9-evidence/` (scipy, scikit-learn, numpy). Where a finding rests on reading alone it says so.

## Verdict

The numerical floor of the part is sound: the column-loop and lane factorizations are held to faer bit for bit at
every order and on both sides of each switch, the jitter base, the shifted refactorizations, the definite solve, the
exact sum, `sqsum`'s arithmetic, `ewdiag`'s forgotten-history step and `gramfit`'s merge and LARS repairs all check
out against their derivations. The weak side is the four features added to `ewridge` in this release (`evidence`,
`prior_weight`, `constraints`, `coef_min/max/sum`). Their algebra is right where it was tested (the Schur form of
the pooled intercept, the standardized pooling, the MacKay fixed point all re-derive), but the readers around the
solve were not carried through: the row's Gram leverage ignores the constraint projection on one of its two paths
and the pooled intercept on both, two defaults are not scale-free (`evidence_prior = 1e-6` and `prior_weight` under
`standardize=False`), a review fix put an O(k²) window view back on every row under `pairwise`, and the solve's
record step now exists as a macro and a function with the same 110 lines. The code of these features also dropped
the solve's explanatory comments and writes its own Gaussian elimination in a test where `crate::oracle` has one.

Counts: BUG 3, PRINCIPLE 7, TEST 4, DOC 3, USER 0.

## Findings

### M9-1 (BUG) The row's Gram leverage ignores the constraint projection when DFBETAS is on, and the pooled intercept always

`crates/rheon-core/src/ewridge.rs:4680-4790` (`row_gram_leverage_into`), against `:4424-4532`
(`row_error_inflation_with_prior_into`) and `:4850-4905` (`coef_variance`).

What is wrong, by reading. Three arms of one omission: the function was written for the plain ridge system and the
three later features were carried into its two sibling readers but not into it.

1. `constraints`. At `:4738-4748` (`!need_vec`) the quadratic form is the projected one,
   `proj.projected_quad_spd(f, &v)`. At `:4750-4766` (`need_vec`, which the stream passes as
   `emit && emit_dfbetas`, `rheon-polars/src/stream.rs:4521-4530`) `h_unit`, `g_inv_x` and `diag_g_inv` are formed
   from `f.solve(&v)` and `factor.inverse_diagonal(kk)`, with `proj` never read. So `cooks_distance` changes value
   when `emit_dfbetas` is added to the spec, and DFBETAS under constraints is the unconstrained fit's.
2. `prior_weight` with the intercept pooled. The kept system then carries `intercept_weight = W/(W+τ)` and, under
   `standardize=False`, a `mean` of `W/(W+τ)·m` (`ewridge/prior.rs:311-316`, `:342`). The two sibling readers use
   both (`use_own`, `int_term`, `:4502-4523`, `:4877-4900`). This one adds `1.0` for a centred system (`:4746`,
   `:4754`, `:4767-4784`) and replaces the mean by the target's own under `pairwise` unconditionally (`:4734`,
   `:4771`, `:4781`).
3. `evidence`. Its slots set `system_of = usize::MAX` (`:2104`), so `kept_system` is `None` and every `h_unit`
   stays NaN: `cooks_distance` and `dfbetas` are null on every row, with no refusal.

Failure scenario. `ewridge(constraints=([[1,1,1]], [1.0]), emit_cooks_distance=True)`: adding
`emit_dfbetas=True` moves every `cooks_distance`. The right number is the projected one
(`M9-evidence/constrained_influence.py`: for `R β = r`, the leave-one-out change is `M x e/(1 − xᵀMx)` with
`M = A⁻¹ − A⁻¹Rᵀ(RA⁻¹Rᵀ)⁻¹RA⁻¹`, equal to a refit to 1e-9; the unprojected leverage is 1.49 times the projected at
the median of 60 rows and 27 times at the worst, and the unprojected DFBETAS has the wrong sign on one of three
slopes). With `prior_weight = 50` and a child of weight 2, the intercept term reads `1/W = 0.5` where the system's
is `1/(W+τ) = 0.019`, 26 times too large.

First principles. A row's influence is read from the system its fit was solved from: the projected inverse under
an equality constraint, the pooled intercept's share under a prior, the posterior `Σ` under evidence.

Fix. One helper forms the row's coordinates, the intercept term and the (projected) solve for all three readers,
so they cannot part again; `need_vec` then takes `P A⁻¹ v` and the projected diagonal. Under `evidence` either
read `Σ` or refuse the influence flags by name. Tests: Cook's distance and DFBETAS against a leave-one-out refit
under `constraints`, under `prior_weight`, with and without `emit_dfbetas` (the same `cooks_distance` both ways).
Pointer for M10/P3: the stream's `k_slot` in Cook's distance should be `k − q` under constraints.

### M9-2 (PRINCIPLE) `evidence_prior`'s default `1e-6` is a number in the target's squared units

`crates/rheon-core/src/ewridge/evidence.rs:42` (`DEFAULT_EVIDENCE_PRIOR`), `:258-279`;
`python/rheon/_spec.py:1720-1727`; `docs/MODELS.md:665-668`.

What is wrong. The Gamma rate `alpha_2` enters as `alpha = (n − γ + 2α₁)/(SSE + 2α₂)`, so `2e-6` is added to a sum
of squared residuals in the target's units; `lambda_2` likewise to `‖coef‖²`. It is scikit-learn's default and
uninformative only for a target near unit scale.

Failure scenario (`M9-evidence/evidence_scale.py`, scikit-learn's own fit, which the oracle test holds `ewridge`
to at 1e-9): the same rows with the target multiplied by a constant, the noise sd the fit reports over the true
one:

| rows | scale 1 | 1e-2 | 1e-3 | 1e-4 | 1e-5 |
|---|---|---|---|---|---|
| 50 | 1.10 | 1.10 | 1.17 | 4.31 | 41.7 |
| 200 | 1.00 | 1.00 | 1.02 | 2.25 | 20.2 |
| 2,000 | 1.03 | 1.03 | 1.03 | 1.21 | 6.41 |

With all four priors 0 the ratio is the first column's at every scale. A target in returns (noise sd 5e-5) at a
Kish size of 200 gets `pred_std` 2.25 times too wide, so a "90%" interval that covers nearly always. The oracle
grid uses unit-scale targets only, so nothing sees it.

First principles. A default must give the same fit in every unit of the target, as every other default in the
library does. Two answers do: `evidence_prior = 0.0` as the default (pure marginal likelihood; the code's caps at
`:255-279` already carry its degenerate cases), or the rates read in the stream's own units
(`α₂ = p·var(y)`, `λ₂ = p·var(y)` in the solve's standardized coordinates). The first is simpler and still an
exact scikit-learn match (the grid's `ml2` case).

Fix. Default 0.0; keep `1e-6` reachable and say in the docstring that a positive rate is in the target's squared
units. Add a scale-equivariance test: target times 1e-4 gives `pred_std` times 1e-4.

### M9-3 (PRINCIPLE) `prior_weight` is a pseudo-observation count only for unit-scale features

`crates/rheon-core/src/ewridge/prior.rs:221`, `:233-247`, `:254-262` (centred, unstandardized), `:655-676`,
`:709`, `:936`, `:1065`; docstring `python/rheon/_spec.py:1762-1771`, `:1894-1898`; `docs/MODELS.md:702-712`.

What is wrong. Under `standardize=False` (the default) the prior is `τ·I` added to `W·C`, the sum-scale
co-moments in the features' units. The docstring calls `τ` "pseudo-observation weight units" and says the fit
"converges to the child's own data" as `W_j` grows past it. That holds when a feature's variance is 1. For a
feature of variance `v` the crossover is at `W = τ/v`.

Failure scenario (`M9-evidence/prior_units.py`, longhand of the documented equations, `τ = 50`, 1,000 rows, one
feature, the child's slope twice the parent's in the feature's own units): the share of the way from the parent's
slope to the child's is 0.964 at a feature sd of 1, 0.157 at 0.1 and 0.002 at 0.01, against `W/(W+τ) = 0.952`.
The standardized path gives 0.94 to 0.965 at all three. A child of 1,000 rows on a feature in returns is still the
parent, with a prior the user set to "50 rows".

First principles. `τ` rows of prior information are `τ` rows of the stream's own design: a precision of
`τ·diag(var_i)` on the slopes and `τ` on the level at the child's mean, which is exactly what
`solve_centred_std_prior` and `solve_origin_std_prior` already solve. It is the form that is the same in every
unit of the features and under a shift of them (the module's own test holds the shift at 1e7).

Fix. Pool in the standardized centred coordinates whatever `standardize` says (the flag then decides only the
ridge's units, as it does today); a column with no spread takes the parent's slope, as there. The feature is
unreleased, so no state or output of a release moves. If the raw form is kept, the docstring must state the
crossover `W·var(x_i) = τ` (M9-15).

### M9-4 (BUG) Under `pairwise` the default gate builds the window's O(k²) view on every row

`crates/rheon-core/src/ewridge.rs:3438-3455` (`error_sizes`), `:3501-3506` (`inflation_with_prior_into`),
`:1531-1534` (`view`).

What is wrong, by reading (nothing measured). REG-13's fix reads each target's Kish size through
`error_sizes()`, which under `pairwise` calls `self.view()`: a fresh `RidgeView::default()` and the full
truncation of every Gram, then `mj.to_vec()` for every target. `inflation_with_prior_into` takes `.0` of it and
drops the rest, and the bank's gate calls it on every row (`max_error_inflation` is on by default at `sqrt(2)`;
`gram_kish`'s comment at `:3415-3416` says so). Before the fix this was `gram_kish()`, which allocates nothing
without a window and reads the weights alone with one. This is the cost review 2026-09-12 (P1) took out of
`predict` (`window_weights`'s comment, `:1572-1575`).

Failure scenario. `ewridge(target_gaps="pairwise", window_size=...)`: each row allocates and fills every
truncated Gram (about the row's own rank-one update again, plus the allocations) to read `m` numbers. Without a
window each row clones `m` vectors of `k` means and drops them.

Fix. A sizes-only reader: `tm.n_kish` written into a kept list from the live accumulators, and under a window a
weights-and-`q` cut beside `window_kish`; the means only where a row form reads them (`row_error_inflation`,
`coef_variance`), borrowed, not cloned. No output moves. Add `pairwise` (with and without a window) to the
benchmark cases so the budget sees it.

### M9-5 (PRINCIPLE) `pred_std` leaves the intercept out twice, and the model's other readers do not

`crates/rheon-core/src/ewridge/evidence.rs:169-178`, `:265-279`; against `ewridge.rs:4478`
(`row_error_inflation`: `α·q + 1/n`) and `:4836` (`coef_variance`: `1/(α n) + q`).

What is wrong. For a centred fit `pred_std² = 1/α + uᵀΣu` omits the intercept's own variance `1/(α n)`, and
`α = (n − γ)/SSE` counts no degree of freedom for the intercept (`n − 1 − γ`). scikit-learn omits both (it treats
the centring means as known), and the module says "exact posterior predictive standard deviation". The same
model's `error_inflation` and `se_coef` include the `1/n` term, so two outputs of one fit disagree on one
variance.

Failure scenario (`M9-evidence/evidence_pred_std.py`, 3,000 streams, 4 features): coverage of the 90% normal
interval at the next row is 0.720 at 8 rows, 0.800 at 12, 0.849 at 20, 0.881 at 50; with the intercept counted
in both places 0.783, 0.831, 0.875, 0.889. A short half-life holds the Kish size there for good.

Fix. `pred_std² = (1/α)(1 + 1/n) + uᵀΣu` and `α = (n − 1 − γ + 2α₁)/(SSE + 2α₂)` for a centred fit; the oracle
test adds the two terms to scikit-learn's numbers by hand (the definition by hand, the library's eigen-solve and
fixed point as they are). The docs say where it departs from `BayesianRidge` and why.

### M9-6 (PRINCIPLE) A cold-start row reads an error inflation of exactly 1, below the model's own limit

`crates/rheon-core/src/ewridge.rs:4441-4453` (`row_error_inflation_with_prior_into`), comment at `:3487-3488`.

What is wrong. For a target of no weight that predicts from the parent's coefficients the row's inflation is set
to `1.0` ("zero child estimation variance"). The same function's formula for a child of weight `W`,
`h = (W·vᵀA⁻¹v + W/(W+τ))/n`, tends to `(1 + ‖x‖²)/τ` as `W → 0` (unstandardized, intercept pooled:
`A → τI`, `v → x`, `n = W`), and to `1/τ` standardized. So the row with the least information reports the
smallest inflation, and the value jumps up on the first learned row.

Failure scenario. `prior_weight = 1`, three unit-variance features: the cold row reads 1.0; the limit of the
model's formula is `sqrt(1 + 4/1) = 2.24`, past the default gate at `sqrt(2)`. Under a loose prior
(`prior_weight = 1e-9`, the test's `c_loose`) the cold prediction is still the parent's and still reads 1.0.

First principles. The prior is `β ~ N(β_p, σ²/τ)` in the fit's coordinates; with no data the predictive variance
over the noise is `1 + z̃ᵀz̃/τ`. Fix: report that limit (`[1, x]` raw; the level alone where the child has no
scale yet), so the gate and the intervals treat a weak prior as weak. The stream-average statistic
(`sqrt(1 + edf/n)`, `edf → 0`) is right at 1 and stays.

### M9-7 (PRINCIPLE) The floor of 0 under `prior_weight` holds whether or not a prior stands behind the solve

`crates/rheon-polars/src/stream/build.rs:257-261`; `ewridge.rs:1254-1265` (`capped`), `ewridge/unread.rs:140-148`;
`solve_prior_combo_into` (`ewridge.rs:2288`, its `no_prior_idx` branch).

What is wrong, by reading. A spec with `prior_weight` and no explicit `min_weight` gets `min_weight = 0`. Where
the parent has no usable coefficients for the row (not past its own `min_weight` or `min_settled`, its fit
withheld as ill-conditioned, a null in a `coef_prior` column), `set_dynamic_prior_flat` stores NaN, the child's
solve takes the plain-ridge branch, and the fit of one or two rows against `k+1` unknowns is predicted from: the
case the default floor of a row per unknown exists for. The default error-inflation gate is the backstop and
withholds while `edf ≥ n_kish`, but with any `ridge > 0` an interpolating fit has `edf = n − ε` and passes.

Failure scenario, by reading. The module's own test 4 (`tests/test_parent_prior.py:876-920`): parent
`min_weight=500`, never ready; the child `cf` (`ridge=0.1`) has a floor of 0, so its third row is predicted from
a plain fit of two rows (`edf = 1 + e/(e + 0.1) < 2 = n_kish`, under the gate), where the same spec without
`prior_from` (`cr`, floor 3) withholds until its fourth. The test compares coefficients at row 99 only.

Fix. The floor follows the condition, not the configuration: a target whose last solve had no valid prior reads
the plain floor (decided from `valid_prior_of` at the solve, one bit a target beside the fit). Test both sides:
parent ready and not.

### M9-8 (PRINCIPLE) The evidence iteration stops on an absolute number and says nothing when it runs out

`crates/rheon-core/src/ewridge/evidence.rs:36-39`, `:227-298`.

`sum|coef − coef_old| < 1e-12` is in the target's units over the features' (`M9-evidence/evidence_tol.py`: the
same rows stop after 3 iterations at a target scale of 1e-6 and 6 at 1, so the small-scale fit is the less
converged one); the cap of 500 is reached in silence, with no count in `solve_failures`; and where
`n − γ + 2α₁ ≤ 0` (`:271-274`, reachable under an explicit low `min_weight` or `pairwise`) `α` stays at its start
`1/var(y)` and is reported as the evidence's. The rule of 2026-11-22 asks for the condition: stop on the relative
change of `(ln α, ln λ)` (or of `coef` over `‖coef‖`), count a cap hit as a failure, and withhold `pred_std` with
a reason while the noise has no residual degree of freedom.

### M9-9 (PRINCIPLE) The scale of a Kish sum never returns to 0, so one long gap sends every later row out of line

`crates/rheon-core/src/sqsum.rs:81-99`.

What is wrong. When a weight is out of range at the sum's scale, the scale moves to the weight's own binary
exponent (`:86-92`), which for a weight of 1 is 1, not 0. After that `add`'s inlined path (`*s == 0`, `:51`) is
never taken again and the state writes `[q, s]` for good.

Failure scenario (`M9-evidence/sqsum_port.py`, a port of `add`/`add_scaled`): a gap of 600 half-lives with a row
of weight 1 after it (a half-life of 5 minutes over a weekend is 786), or one row at `1e-200`, leaves the scale
at 1; all of the next 1,000 ordinary rows take `add_scaled`. Values and counts are the plain ones to the bit, so
this is cost and bytes only: a cold call a row a sum in `ew_cov`, `rls`, `sandwich` and `ewridge`'s Grams.

Fix. Where the weight is inside `[2⁻²⁵⁶, 2²⁵⁶]` at scale 0, move to scale 0 (`t = −s`), else to the weight's
exponent: exact, the same value, and the module's promise ("while the weights are near 1 the exponent is 0")
holds after a gap too. On M6's pointer (M6-6, item 3): an undecayed entry point is sound. With `lam = 1` the
guard `held ≥ MIN_POSITIVE || q == 0` can fail only on a sum loaded as a subnormal at scale 0, where the plain add
is exact as well, so `sgd`'s `Level` and `Warmup` may drop the compare; the bits are the same.

### M9-10 (PRINCIPLE) The solve's record step is a macro and a function with the same body

`crates/rheon-core/src/ewridge.rs:1753-1885` (`record_solved!`) and `:2145-2256` (`record_solved_into`).

A diff of the two shows one difference, `unwrap_or_else` against `unwrap_or`. The standard path calls the macro,
the prior path the function; both borrow only locals and `&self`. This is the hand-synchronised pair M6-7 named
in `sgd`: a change to the readiness bookkeeping (it was changed four times in this diff: `proj`, `lam_intercept`,
`inv_diag`, `intercept_weight`) must be made twice with no test holding the copies equal. Fix: one
`#[inline(always)]` function called from both; the macro goes. The move into the macro also deleted the block
comments that said why each branch exists (CC1, CA5, CA6, the readiness shares' account, the note that a withheld
fit names its system); they belong on the one copy that remains. `// Standard path (no prior_weight): untouched.`
(`:1952`) says nothing a reader can use.

### M9-11 (BUG) A loaded exact sum is not checked, though `from_parts` documents the refusal

`crates/rheon-core/src/exact.rs:75-79`, `:173-193`, `:218-231`; `crates/rheon-polars/src/bars.rs:849-857`.

`Expansion` derives a transparent `Deserialize`, and `Expansion::from_parts` ("a damaged list is refused rather
than read as another value") is called by tests only. `Crossing::from_parts` checks the kind and the sign of the
last part. A sealed state whose list holds a NaN or infinite part loads; the next row with a quantity runs
`canonicalize`, whose loop never empties the list, and indexes `tops[41]`: a panic in place of the "state is
damaged" refusal. A non-canonical finite list is read by `cmp_f64` as another value until the next `add`. Low
severity (the file's checksum catches random damage), but the fix is one line, `#[serde(try_from = "Vec<f64>")]`
through `from_parts`, as `EwDiag` does it, with the load test the doc already implies. `add` itself should
`debug_assert!(x.is_finite())`. Pointer for P4b.

### M9-12 (TEST) `llt_cols::<false>` runs on no machine CI has

`crates/rheon-core/src/solve.rs:1106`, `:1114`; `solve/small_tests.rs` (`the_column_loop_is_faers_to_the_bit_*`).

On x86-64 with AVX2 every order from 13 takes `llt_lanes`; on arm64 13 to 15 take `llt_cols::<true>`. The
unfused loop is reached only on x86-64 without AVX2 and FMA or another architecture, which the wheel supports and
no runner is. The small factor's unfused loop has direct tests (`small_tests.rs:529-531`, `:600-602`); this one
has none. Add the same: `llt_cols::<false>` called directly at every order 13 to 64 against faer's scalar path
(`pulp::Scalar`) or against `llt_loop::<N, false>`'s arithmetic, with a refused pivot at the first, a middle and
the last column and each side of the batch of eight.

### M9-13 (TEST) The solve's reused lists have no poison test

`crates/rheon-core/src/ewridge.rs:1627-1637`, `:3040-3049`, `:3067-3070`, `:3096-3098`;
`ewridge/solve_scratch_tests.rs:409-429`.

The solve no longer clears `beta`, `out`, `asub`, `bsub` or `s` when their length is unchanged; each is correct
only because every entry is written on every path, and the lists are the thread's, shared across models. I traced
every path and found each entry written before it is read (the strict upper triangle of `asub` is now stale, not
zero, and is read by nothing: the rungs read the lower triangle, `with_work` the diagonal). One such omission
already shipped and was caught (`sup0` by length, the test at `:409`). That test pollutes with one shape pair.
Add the general form: a test hook that fills every list in `SOLVE_BUFS` and `spare_fit` with NaN to its length
before each solve, and holds the state's bytes to the clean run's across the grid `solves_in_a_kept_scratch...`
already walks (standardized with a dropped column, kept factors, feature sets, sum scale, through the origin, a
window, an ill-conditioned solve before a sound one).

### M9-14 (TEST) `evidence` is held by one family of cases, and none of its guards by a Rust test

`tests/test_regression_variants.py:52-100`, `:389-432`; `crates/rheon-core/tests/regression_variants.rs:63-190`.

The oracle grid is three specs: an intercept, no standardization, four unit-variance features, 119 rows, a
unit-scale target. scikit-learn computes each of the missing cases directly: `fit_intercept=False`;
`standardize=True` (its fit on columns divided by their weighted sd); a target at 1e-4 and at 1e4 (M9-2, M9-8);
rows near the number of features; a constant column (the `kk == 0` branch, `evidence.rs:454-485`); `pairwise`
with a target present on a part of the rows; a window. In Rust, which is all `cargo mutants` sees, the two tests
are "recovers the truth and survives a restore" and a zero-weight row; no test reaches the caps at `:255`,
`:278`, the `n ≤ γ` branch, the `denom > 0` guards or the stop. Add unit tests in `evidence.rs` that check the
fixed point's own equations at the returned `(α, λ)` and each guard on both sides.

### M9-15 (TEST) `prior_tests.rs` computes its oracle with its own Gaussian elimination

`crates/rheon-core/src/ewridge/prior_tests.rs:40-90` (`dense_solve`, `dense_inv`).

CLAUDE.md's rule: a matrix result in a Rust test comes from `crate::oracle` (`solve`, `inverse`, faer's LU,
`oracle.rs:51-80`), not from the test module. Replace both. The same file's
`standardized_shift_and_scale_invariance_and_oracle` (`:312`) tests the shift only, at tolerances of 1e-7 and
1e-6; add the scale (feature times `c`, parent slope over `c`) and the unstandardized case M9-3 turns on.

### M9-16 (DOC) The prior's documentation states the unstandardized form for every configuration

`python/rheon/_spec.py:1762-1777`, `:1894-1898`; `docs/MODELS.md:702-728`.

Both say the prior "adds `prior_weight·D_prior·(β − β_parent)`" to the sum-scale normal equations. Under
`standardize=True` the code pools `[β₀ + m·β, s∘β]` toward the parent's (`prior.rs:347-352`, `:456-461`,
`:519-530`), which is another penalty: `τ·s_i²` on each slope and `τ` on the level at the child's mean, not on
the raw intercept. Neither text says that a column with no spread takes the parent's slope (`:404-412`), that a
target with no weight predicts the parent's coefficients from its first row and reads an inflation of 1 (M9-6),
that the default `min_weight` becomes 0 (M9-7), or that the child's fit moves only on its own solve cadence. Under
`standardize=False` state the units (M9-3).

### M9-17 (DOC) `evidence`'s docstring names the method and gives no equation

`python/rheon/_spec.py:1712-1727`, `:1790-1793`; `docs/MODELS.md:584-585`.

The rule is that a docstring states the update. It should give the fixed point (`γ`, `λ`, `α`), that `n` is
Kish's size and `X'X = n·C`, the start `α = 1/var(y)`, `λ = 1`, the stop and its cap, that the solve costs an
eigendecomposition and up to 500 passes a target, and that `z` in `sqrt(1/α + zᵀΣz)` is the row centred at the
column means and, under `standardize`, divided by the scales. `MODELS.md:584` says "on `S_j`'s eigenvalues"; the
decomposition is of the centred, scaled Gram.

### M9-18 (DOC) Four comments no longer say what the code does

- `ewridge.rs:2830`, `:3058`: "the upper stays 0". It is whatever the last solve of that order left (M9-13).
- `sqsum.rs:66`: `g` is in `[1/2, 2)`, not `[1/4, 1)` (`frexp`'s mantissa is in `[1/2, 1)` and `eq − 2t` is 0 or 1).
- `exact.rs:53`: a value below `2^334` holds at most 27 parts, not 28 (`parts_below(334) = ⌊1408/53⌋ + 1`).
- `ewridge.rs:5060`: "A zero-weight row is clock alone (hard rule 9)" is the rule's wording before 2026-11-21
  (the comment predates this diff; the rule it cites moved).

## Checked and found sound

- `llt_cols` and `llt_lanes`: each entry takes the earlier columns' products in the order `c = 0, 1, ...`; the
  moved-up last vector overlaps only the last full vector, both are loaded before either is stored and are held
  in the same pass (`last = min(full, group − 1)`), so the rows computed twice get the same bits; `lanes_pass`
  covers every count 1 to 16; the pivot test refuses NaN at its own column. Tests hold both to faer at every order
  13 to 64, on each side of 12/13, 64/65 and the NEON switch at 16, on a pool of four threads, strided views
  included.
- `jitter_base`, `jitter_of`, `diagonal_jitter`: a finite trace keeps its bits; the first rung adds exactly 0.
- `factorize_shrunk_into`, `factorize_shrunk_toward_into`, `refactor_with` (both shifts): the packed indices
  (`row_at(i) + j`, stepping by `i + 1`), the product order in the four-column pass, the refusal before `f` moves.
- `solve_definite_in`: a pivot of the unit-diagonal matrix is at least its least eigenvalue and its greatest is at
  least 1, so a pivot below `floor` does mean a condition above `1/floor`; tested on both sides of the floor and of
  `KEPT_ORDER`.
- `add_outer_in_place` and its fused twin: the same rotations; the fused check (`l·0` summed) is NaN exactly where
  an entry is not finite.
- `sqsum`: the range test on the bits, the decay taken into the scale (`λ²q·4^s = f²g·4^(s+e+t)`), the least
  scale −1022, `count` and `per_weight` at a scale, the wire form (plain while `s = 0`, a pair otherwise, either
  read), the bound on a loaded exponent. A weight of 0 moves no scale; a negative or NaN weight gives the general
  path's sum.
- `exact.rs`: `grow` and `round` are `math.fsum`'s loops; the canonical form's parts fall by at least 53 binades,
  so at most 40; `cmp_f64` reads two parts correctly; `floor_div`'s two loops correct any estimate; callers screen
  non-finite quantities and clocks before `add` (`bars.rs:1738`, `:1502`).
- `ewdiag`: the forgotten-history branch precedes the lanes, so the lanes' `comp::add` is right; `including_at`
  keeps `a + b = 1`, which `deviation_of`'s `a·d` needs; the load check refuses nothing a stream within the input
  bound of 1e100 writes (the centred sum is at most 4e200).
- `gramfit`: `young`'s root (`f(n−1)λ² + (n+1)(1−f)λ − (n−1) = 0`, rationalised) and `n_∞ = n(1+λf)/(1−λf)`
  re-derive, with `λf ≤ √f < 1`; LARS's power-of-two centring moves no bit and the penalties are multiplied back
  the right way (`λ = λ̃·c`); `merge`'s NaN Kish for a weighted part with no size, the first-weighted-part copies
  and `spread_weight`; `qp_solve` mirrors `solve_bounded`'s through-origin and centred calls.
- `prior.rs`: the Schur system (`α = Wτ/(W+τ)`, the right-hand side, the intercept), `edf0 = W/(W+τ) − τ·qᵀA⁻¹q`
  with `q = W/(W+τ)·m`, the standardized system and its intercept, the sum-scale system and its separate intercept
  penalty all re-derive from the stated normal equations; grouping by the weight's bits (and the means' under
  `pairwise`) is what lets several targets share one factor; the cold start is continuous with the first row.
- `evidence.rs`: the loop is scikit-learn 1.x's (`sw_sum`, the start, the order of the updates, the final
  recompute); `Σ`, `γ` and the shares follow from the eigenpairs; through the origin the raw cross-moment is
  `c + m_x·ȳ`.
- Hard rule 2: `pred_std`, the cold-start prediction (`pre`, the parent before the row) and every gate read the
  state before the row; `post` is committed only after the prediction. Hard rule 9: a zero-weight or refused row
  clears the armed priors and commits nothing; `σ²` is untouched to the bit. Hard rule 8: `n_eff` is unchanged by
  the four features.
- Hard rule 5 mechanics: `EwRidgeCfg` and `EwRidge` write their optional fields as a trailing chain with no gap
  (19 to 25 and 15 to 18), `System.intercept_weight` is last, the derived readers default each; fixtures exist for
  `ewridge_evidence`, `_bounded`, `_constrained`, `_parent_prior`, `_tiny_weights`, and tests hold the new forms
  non-empty.
- The centred solve's fast paths (packed copy, means slice) read the same numbers in the same order as the
  indexed ones; REG-10's `σ²` fallback takes neither branch on a finite mean.
- Lens 6: no fixed row count in the part but the floor M9-7 names and the default `min_weight` of a row per
  unknown (X2's). Lens 7: `evidence` adds `m·nc` slots of `kk²`, `dynamic_prior` `m·k`, an exact sum at most 40
  parts, a Kish sum two numbers: all bounded by shape.
- No plan, task or record reference in the `ewridge` docstring's new parameters or in the new refusals' text.

## Pointers for later parts

- M10: whether `solve_qp` reads only the lower triangle of `parts.a` (the callers zero the upper today); Cook's
  `k_slot` under constraints (M9-1).
- M11: `TargetMoments::learn` keeps `Σw²` plain (`ewcov.rs:1786`), without `sqsum`'s scale, so under `pairwise`
  the per-target Kish size is `None` at weights below 1e-154 where the Gram's is not (REG-12 fixed one of the two).
- P3: `emit_influence`, `emit_cooks_distance` and `emit_dfbetas` are not refused beside `constraints`,
  `prior_weight` or `evidence` (M9-1).
- P4b: `Expansion` on load (M9-11).
- X2: the default `min_weight` of `k_total` and the inflation gate passing an interpolating fit at any
  `ridge > 0` (`edf = n − ε`), noted under M9-7.
