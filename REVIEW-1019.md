**From the coordinator.** The review of 1019: the rule and its condition are right. To do, in this order, before 1053:

1. **M1**, the test in `scratch_split_test.rs` beside this file, with its prints made assertions, in `ewridge/bounded_start_tests.rs`.
2. **The cost, now and not later**: 2.3.0 may not be slower than 2.2.0 without need. Build savings 1, 2 and 3 of its question 2: the test
   once a Gram on the mean scale, the O(k) certificate (only where the matrix is a sum of outer products, never under a window's
   subtraction), and no test where nothing is decided. None may change a decision: hold that by a test that compares the certificate
   with the elimination on both sides of the threshold. Drop a saving that does not show in a release build, and say so.
   Then time a release build (k = 3, 8, 20, 50; half the coefficients at bounds, and none) and put the range in the CHANGELOG.
3. **M2** and **M4**: the CHANGELOG's sentence on saved models, and the exception's three corrections. Leave the EXCEPTION files at the root:
   the coordinator moves their text into the record at the merge. Write "the Nth" for the number.
4. O1 to O3, a few words each.

**M3 and the compile break of question 5 are the coordinator's**, done at the merge: do not touch `scripts/mutants_*`.
Then delete this file and `scratch_split_test.rs`, commit with "Done: 1019 review" in the message, and go on with NEXT-1053.md.

# Review of PLAN 1019 (refs/vm/fix-967 at bfa7d3e25)

Fable, 2026-12-24. Read: the six 1019 commits, `qp.rs` whole, `ewridge/bounded.rs`,
`ewridge/prior.rs` (`solve_bounded_with_prior`), `gramfit/qp.rs`, the tests, EXCEPTION-1019.md,
the CHANGELOG entries. Run: a trial merge onto `wave-2026-12-23-4` (at 2bfb4e6bd, and again at
8cdd7af59 after the wave moved), rheon-core's library tests under the filters named below, and
three scratch experiments (kept here as `scratch_qp_review_tests.rs`, `scratch_split_test.rs`;
logs `x1.log`, `x3.log`, `x3opt.log`, `x6.log`, `run3.log`, `hand1.log`, `hand2.log`).

**Verdict.** The rule is right and the condition is sound. The code of the start rule has no
defect I could find on any path. It is not ready to merge as it stands: four things below.

## Must fix

### M1. No test holds where a turned-away solve starts, on five of the six `ewridge` paths

Shown by hand, not by a mutation run: with `start()` in `ewridge/prior.rs` returning zeros in
place of `centre`, and the arm `(_, Some(c0)) if !forgets && ridge > 0.0` taken out of
`ewridge/bounded.rs`, all 560 library tests under `qp:: bounded prior iteration_limit
constraint gramfit sweep_af` pass, and `tests/bounded_start.rs` passes (`hand1.log`,
`hand2.log`). Every model-level test gives the two collinear features the same prior (0.05 and
0.05, or 0), and no `coef_prior`, so the centre and zero have the same split. Only
`qp_start_tests::the_split_no_row_decides_is_the_priors` holds it, for `solve_ridge_qp`.
CI's changed-lines mutants will report these lines.

The behaviour itself is right. Measured (`x6.log`): equal columns, a prior of `(0.1, 0.3)`,
on all six paths, the split read `-0.2` within 1e-6 at a penalty of 1e-9 and within 2.9e-3 at
1e-12 (rounding over that curvature), from `prior_from`, from `coef_prior`, and from both; and
a start of `(0.4, -0.1)` gave the cold solve's bits in all 30 cases.

Change: add to `ewridge/bounded_start_tests.rs` the test in `scratch_split_test.rs` with its
prints made assertions: for each of the six `(sum, intercept, standardize)` and each of
`prior_weight = 1e-9` with a dynamic prior `(0.1, 0.3)`, `coef_prior = (0.1, 0.3)` with
`ridge = 1e-9`, and both: `|b0 - b1 + 0.2| < 1e-5`, and the same bits from a start of
`(0.4, -0.1)`. A zero start reads a split of 0 there, so it fails each arm.

### M2. The CHANGELOG entry does not say what a saved model does, and the cost is understated

(a) Rule 5, tier (c), asks the entry to say what continues and what restarts. The 982 entry
beside it does; this one does not. Add to the *Fixed* entry:

> A state saved by 2.2.0 or earlier loads. It serves its saved coefficients until its next
> solve; that solve reads the saved moments, and where features are collinear it starts by
> this rule, so the split between them moves there. Every other bounded fit goes on from the
> same start as before. Nothing restarts and nothing saved changes.

(b) "8 to 32% of a warm-started solve" does not bound the cost. The test eliminates all `k x k`;
a warm solve factors only the free block. Where most coefficients sit on bounds the test costs
more than the solve. Measured here (arm64, the gate's `test-opt` profile, opt-level 1, load 10
to 18, best of 7; a warm solve that ends in one pass):

| case | free of k | test | warm solve | test / warm | cold / warm |
|---|---|---|---|---|---|
| box, k=3 | 1 | 16 ns | 106 ns | 15% | 2.4x |
| box, k=8 | 4 | 111 ns | 320 ns | 35% | 4.7x |
| box, k=20 | 8 | 0.86 us | 1.15 us | 74% | 13x |
| box, k=50 | 27 | 9.4 us | 6.3 us | 149% | 50x |
| simplex, k=3 | 3 | 16 ns | 209 ns | 8% | 1.9x |
| simplex, k=8 | 4 | 108 ns | 432 ns | 25% | 2.3x |
| simplex, k=20 | 7 | 0.88 us | 1.38 us | 64% | 3.6x |
| simplex, k=50 | 5 | 9.4 us | 5.0 us | 189% | 2.1x |

The test's own time agrees with the author's (10 to 20 us at 50). The ratio differs because
these solves do less. This is not a release build: time it in release on arm64 and x86 with a
case where most coordinates are bound, and state the range it gives. The entry should also
say that a solve the test turns away is a cold one (the last column).

### M3. The merge onto the wave breaks two ledgers' tests (found on the trial merge)

`tests/test_mutants_report.py` holds each entry's `line_has` to the source. After the merge
five entries name text 1019 removes (checked against 8cdd7af59):

- `scripts/mutants_equivalent/rheon-core-ewridge.toml`: the three entries of function
  `init_slopes`. Delete them. `docs/TESTING.md` then reads "Those files hold 1757 entries"
  (1760 at 8cdd7af59, less three; `test_testing_md_counts_the_lists_it_describes`).
- `scripts/mutants_tolerated.toml`: the two entries of `EwRidge::solve_bounded_with_prior`
  (`+=` with `-=`, with `*=`) whose `line_has` begins
  `let mut init = init_slopes(prev, Some(bp), off, kf);`. Replace that first line with
  `let mut init = start(prev, off, centre, &parts.a, qp);` in both. The rest of the anchor
  is unchanged, and `off` still tells it from the origin branch's.

The other 2,252 entries still match.

### M4. Two root files must not land, and the exception's text needs three corrections

`EXCEPTION-1019.md` and `EXCEPTION-982.md` are at the repository's root on the ref. Their text
belongs in `docs/records/STATE-CONTINUATION.md`, numbered, once granted.

In the 1019 text:

- "the fit is now a function of the moments alone": add "wherever the solve converges". A
  failed solve still serves the fit before it, and one stopped at its cap returns where it
  got to; both are counted, and neither is new.
- "What continues: every other bounded fit, to the bit": true of every solve that starts from
  an earlier fit, since its start is the one it was. One start did change above the
  threshold: a target's first solve under `prior_from` with a ridge above 0 began at the
  prior and now begins at `(r c0 + t bp) / (r + t)`. Its bits are expected to hold (the answer
  is a direct solve on the final working set) and no fixture moves, but say it.
- "What moves ... features correlated above about 0.99999": that is where the start changes.
  Where the answer changes is far narrower (question 1 below). Say "may move".

## The five questions

### 1. The rule, the condition, the discontinuity, the bound, the active set

**The rule is right**, and it is already the library's: `lasso` starts from its last solve
only where `face::definite` says the matrix tells every feature apart, with a floor of
`sqrt(eps)` and the same reason (`lasso/face.rs:63`: "it holds half its digits").

**The condition is sound.** `H - s diag(H)` positive definite is exactly `lambda_min` of the
unit-diagonal Hessian above `s`, and the solver works in those units. Pivots of an elimination
without pivoting decide definiteness exactly. Each caller hands it the matrix it then solves:
`A + ridge diag(A)` or `A + ridge I` in `solve_ridge_qp`, `parts.a` elsewhere. A column with no
usable variance has a diagonal of 0, a pivot of 0, and so a cold start. Where the mean scale
counted a singular solve it still does: a Cholesky pivot under `64 eps a_ii` implies the test
fails.

**The bound** `tolerance / eigenvalue` is right as a worst case, with a constant the docs
leave out: `g_abs` is up to about `2 |y|_1`, so the bound is nearer `2k * 4e-11 / lambda`.
That is why the author's own test needs 1e-4 and not 6.3e-6.

**The active set does not change the argument.** A free block is a principal submatrix, so
its smallest eigenvalue is at least the whole's (interlacing), and the reduced Hessian on the
sum's null space is a compression of it, so at least that again. The whole matrix's test is
sufficient for every face. It is not necessary: a face that leaves out one of two equal
columns is well conditioned and is turned away all the same. That costs time and no answer,
because the cold start is a function of the problem whatever face the answer lies on.

**The threshold** is the worst case's balance point and no measurement. What this solver
does is much better than its promise. Warm against cold, three kinds of start, k from 2 to
20, a box and a simplex (`x1.log`, `x3.log`):

| smallest eigenvalue | pairs | same bits |
|---|---|---|
| under 1e-13 | 576 | 469 (worst difference 11 times the coefficient) |
| 1e-13 to 6.3e-6 | 2,004 | all |
| 6.3e-6 to 1 | 2,460 | all |
| about 3e-12, intercept and features at a level of 1e5 | 60 | 31 |
| 3e-8 to 4e-6, levels of 100 to 1,000 | 180 | all |

The start is kept only where the solver leaves its direct solve (a pivot under 1e-13, or an
eigenvalue under `1e-12 lambda_max`). Between about 1e-11 and 6.3e-6 the rule changes the
start and not one bit of the answer.

**So no user sees a step at 6.3e-6 in any output.** What steps there is time: the solve goes
from warm to cold (2 to 50 times a warm solve above). The step a user can see is the solver's
own rank cut near 1e-12, where a direction goes from solved to left at the start. It was
there before, and 1019 makes it a function of the moments.

Keep `sqrt(4e-11)`: it follows from what the solver promises, not from how it is written
today. Reword its reason as `face.rs` does (optional, O1).

### 2. Cost

No exact form is cheaper for one matrix: the solver's own factor is of the free block only,
and a certified bound from a Cholesky factor needs its inverse, the same `k^3/6`. Three sound
savings, none of which changes a decision:

1. **Once a Gram, not once a target**, on the mean scale. `solve_bounded`'s centred and origin
   loops call `solve_ridge_qp` per reader with the same `parts.a`; the sum scale already
   shares. Pass the answer in.
2. **An O(k) certificate for the common case.** `H = A + diag(shift)` with `A` positive
   semidefinite gives `lambda_min >= min_i shift_i / (a_ii + shift_i)`. Above `2s` the test
   is settled with no elimination: every standardized mean-scale fit with a ridge above
   1.3e-5, and any prior or ridge above that share of the diagonal. Sound only where `A` is a
   sum of outer products; a window's subtraction can leave it indefinite, so eliminate there.
3. **Skip it where nothing is decided**: the sum scale's first solve with a ridge above 0.

A fourth to measure, not to assume: the unbounded solve of the same moments runs just before,
and `1 / sum_i d_i (M^-1)_ii <= lambda_min <= k / that` decides outside a band of width `k` if
that diagonal is at hand.

**Follow, do not block.** A coefficient that depends on rows with no weight left is a
categorical failure, where speed does not weigh. But M2(b) is owed first, and the saving
needs a PLAN task in the same change (nothing in `rheon-bench` runs a bounded fit, so no
budget will see this).

### 3. Paths

All covered: `solve_ridge_qp` (centred and origin, standardized, relative ridge, and the
reduced system of `solve_with_fixed_columns`, which recurses), the sum scale in `bounded.rs`,
the five branches of `solve_bounded_with_prior`, and its early return (a projection of the
prior, no earlier fit read). `rheon.gram.solve` (`gramfit/qp.rs`) passes no earlier fit and no
prior, so its start is zero as before; it is the only caller outside `ewridge`. `constraints=`
is a projection and has no start.

### 4. Saved models

The statement is accurate but for M4's three points and M2(a). No schema, field or fixture
moves, so no check is relaxed. There is no real alternative: the old split depends on rows
that have no weight left in the state, and the mean scale at a ridge of 0 already follows the
rule (review 584, M10-6). Nothing here is a matter of taste. The record's entries are each
"granted by the user", including the hundred-and-third, which also relaxes nothing, so ask
for the grant with the recommendation, and do not hold the merge onto the wave for it.

> When two inputs to a bounded ridge fit are copies of each other, or nearly, the data cannot
> say how to split a coefficient between them, and until now the model kept whatever split
> older rows had left, so two models holding the same sums could give different coefficients.
> The fix makes the split depend only on the current sums: an even split, or the one the ridge
> and the priors point to, which is what `gram.solve` already gives. A model saved by 2.2.0
> loads unchanged, and at its first solve its coefficients for such inputs move to the new
> split (in the test case from (0.1, 0.002) to (0.051, 0.051)); predictions change only on
> rows where the two inputs differ, and under `ridge_scale="sum"` with no ridge
> `solve_failures` starts to count these solves. Every other saved model goes on as before.
> May old saved models take the new split at their first solve (recommended), or should they
> keep the old one, which needs a new mark in the file and keeps the defect for them?

### 5. The merge

`git merge-tree` and a trial merge, at 2bfb4e6bd and at 8cdd7af59: three conflicts, all of two
sides adding beside each other.

- `crates/rheon-core/src/qp.rs`: `mod mutant_tests` and `mod start_tests`. Keep both, each
  under its own `#[cfg(test)]` and `#[path]`.
- `crates/rheon-core/src/window.rs` (998's): `mod mutant_tests` and `mod late_growth_tests`,
  the same way.
- `CHANGELOG.md`: two hunks, keep both.

`ewridge.rs`, `ewridge/bounded.rs` and `ewridge/prior.rs` merge by themselves.

**The merged tree does not compile its tests**, from 998 and not from 1019: 998 replaced
`EwRidge::next_snapshot` with `next_bytes` and made `WindowShadow::new` take the bytes, and the
wave's `ewridge/sweep_af_state_tests.rs:117` and `window/mutant_tests.rs:22` call the old
forms. With those two tests set aside, 862 library tests pass on the merge at 8cdd7af59
(`qp:: bounded prior iteration_limit constraint gramfit ewridge::`), among them the wave's
`iteration_limit_tests`, `sweep_af_bounded_tests`, `sweep_af_prior_tests` and
`prior_mutant_tests`, and `tests/bounded_start.rs` passes.

## Optional

- **O1.** `qp.rs`, "Where a solve starts": say it as `face.rs` does. The gradient is held to
  `4e-11`, so along a direction of curvature `lambda` the answer is known to `4e-11 / lambda`
  of the terms' size: at the root it holds half those digits, and fewer below. "The pivots of
  `H - 6.3e-6 I`" is of the scaled matrix; the code eliminates `H - 6.3e-6 diag(H)`. A blank
  line splits the module's docs before this section.
- **O2.** The CHANGELOG's "no more than about that much" leaves out the factor of about `2k` in
  question 1. "Measured: the same bits in 4,464 pairs above 1e-13" says more.
- **O3.** `asked` in `solve_ridge_qp` runs the elimination for `gram.solve` at a ridge of 0,
  where the start is zero either way and nothing reads `work.singular`.
- **O4.** A follow-up worth a PLAN line: between 1e-11 and 6.3e-6 a cold start replaces a
  warm one and the bits do not move. On systems with an intercept and features at a level the
  cold solve took fewer passes than my warm one (11 against 25 at k=21), so I measured no
  loss, but not on a stream.

## Not checked

- Python tests, the oracle grids and their hash guard, `state_fixtures` of either crate,
  `quick.sh`, clippy, fmt, Sphinx. Only rheon-core's library tests under the filters above and
  `tests/bounded_start.rs`.
- No mutation run (M1 is two edits by hand).
- Release-build timings, x86, Windows. My timings are opt-level 1 on a loaded arm64 machine.
- Warm against cold on a decayed stream fed row by row; my warm starts are the answer of a
  nearby problem, a random point and a vertex.
- The wave after 8cdd7af59. It moved twice during this review.
- 967, 982 and 998 themselves, beyond the compile break above.
- Other solvers that start from a last fit (`glm`, the evidence fixed point, `lasso` beyond
  reading `face::definite`).
