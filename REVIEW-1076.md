# Review of PLAN 1076 (`sgt_classifier`) and second look at PLAN 1057 (`dist_fit`), refs/vm/fix-968 at 425bf3fcc

Reviewer: Fable, high. Read by git only: no cargo, no maturin, no checkout changed.
Checks of my own are Python (mpmath 40 digits, scipy, numpy) in this folder, each
named beside the finding it supports. Line numbers are the files at 425bf3fcc.
What I could not run is listed at the end.

## Verdicts

- **1076, two classes: right. Merge.** The bound is the loss's own, the condition
  is one and not a constant, nothing else moves.
- **1076, more than two classes: the cure is right, its condition is half of what
  the same argument gives.** One "must" before 2.3.0 (M1); it moves default
  softmax outputs, so it is the coordinator's to schedule. Two small "must"s in
  texts and a test (M2, M3).
- **1057: every "must" of the first review is done and right**, M5's clipping and
  O1's lowest bins included, both checked against mpmath and an all-bins sum.
  One new "must", a clause in the exception's text (M4). The bound of 1e-6 is
  justified. The branch still fails one frozen check until the owner answers.

## 1076: what I derived and checked

Along a score, a row's log-loss is `L(f) = ln(1 + e^f) - y f`. The quadratic
`L(m) + g v + (c/2) v²` with `c(m) = tanh(m/2) / (2m)` lies over it everywhere
and touches it again at `-m` (Jaakkola and Jordan), so `c` is the least such
curvature. `sgt_bound.py`, mpmath: the room is at least 0 at margins 0.5 to 800,
0 at `-m` to 1e-40, and negative with `c (1 - 1e-6)`. A step `v = -G/D` over rows
of curvatures `c_i` changes the bound by `-(G²/D)(1 - C/2D)`, `C` the rows' mean
`c`: not above 0 exactly while `D >= C/2`, which holds where each row has
`h + lambda >= c/2`. So:

- **It is a condition.** `h + lambda >= c/2` is "this Newton step cannot raise
  the loss, whatever the rows' labels". At `lambda_value` 0 it turns at a margin
  of 2.17732 (`sgt_bound.py`), which is the classical point where Newton's
  method on the log-loss maps `m` to `-m` and stops converging: a second,
  independent derivation of the same number.
- **0.05 is not a tuned constant.** `sup (c/2 - h) = 0.043473`
  (`sgt_bound.py`), so from any constant above that the early return
  (sgt.rs:1281) decides nothing the comparison at 1287 would not: the outputs
  are the same for 0.0435 as for 0.05.
- **Nothing else moves, by reading.** At `lambda_value >= 0.05`, and below it
  where `h + lambda >= 1/8`, `step_hessian` returns `h` itself, the gradient is
  the same expression, and `row_hessian` (sgt.rs:1356) is `leaf_hessian` for the
  squared loss and under softmax. So `sgt_regressor`, and `sgt_classifier` from
  0.05 up, are to the bit; the fixtures (`sgt_classifier`,
  `sgt_classifier_softmax`, both at 0.1; `sgt_regressor_capped` at 1.0) and the
  golden (0.1) do not reach the new branch. The session reports them unmoved.
- **The regressor does not need it.** Its Hessian is 1: the squared loss is its
  own bound, and no step by it can raise the loss at any `lambda_value >= 0`.
- **Saved state.** No layout changes: the Hessian a row brings goes into the
  fields that held `p (1 - p)`. The model's source is in the 2.2.0 tree
  (`crates/rheon-core/src/sgt.rs`, exported from `lib.rs`), but 2.2.0 has no
  `ModelState` variant for it, no spec in `rheon-polars`, `rheon-py`, the CLI or
  the Python package, and the crate is `publish = false`. So no 2.2.0 state file
  and no 2.2.0 user can hold one; "new in 2.3.0" is right for every surface.
  2.2.0 is schema 75, this branch 76.
- **Tests.** `certain_tests.rs` holds the bound against the loss itself (it lies
  over, touches at `-m`), and a leaf's step against the loss at 13 margins and 6
  shares: neither takes its expectation from the code. The turn is tested on
  both sides at 2.177 and 2.178, values I confirm. `tests/sgt_certain.rs` holds
  the streams. Gaps: M1 (softmax with mixed rows) and M2.
- **The libm calls** (`tanh` in sgt.rs, `log` in classifier.rs) are audited
  (libm_audit.rs:547-558) under the case that applies: `c` is compared at
  sgt.rs:1287 for a discrete choice, and the Hessian accumulates into F tests.

## 1076: findings

### Must

**M1. sgt.rs:1287, with `trees = 2` (classifier.rs:457): under softmax the row
keeps its Hessian on the two-class condition, and brings the two-tree cure.**
The doc at sgt.rs:1270-1272 says why the cure is `2c`: two trees share the
slope and the margin moves by both steps. The same sentence gives the
condition: the trees' steps together cannot raise the loss while
`h + lambda >= c`, not `c/2`. `softmax_joint.py`: over 25 million random rows of
2 to 10 classes, `ln Σ p_k e^{v_k} - Σ p_k v_k <= Σ c(m_k) v_k²` always (tight
to 3e-7 at two classes), so curvature `2c` a tree bounds trees stepping
together, and `D >= c` is the condition that follows.

As coded, a row is kept wherever `lambda >= c/2`, which is every margin past
`1 / (4 lambda)`, and there the two trees move the margin by `2G / lambda`.
One attempt of a leaf, all trees stepping (`one_step.py`, `softmax_trace.py`;
a Python model of the rule, not the Rust):

| scores, shares of the rows, `lambda_value` | as coded: loss a row | with `h + lambda >= c` |
|---|---|---|
| (40, 0, 0), half class 0 and half class 1, 0.01 | 20.0 → 30.0, to (-10, 50, 0), and back: a 2-cycle for ever | 20.0 → 0.708 |
| (8, 0, 0), 30/70, 0.04 | 5.60 → 7.96 | 5.60 → 0.883 |
| (2, 0, -30), 50/50, 0 | 1.13 → 2.63 | 1.13 → 0.693 |

`softmax_map.py`, 10 mixes at 6 values of `lambda_value`, 400 attempts each: as
coded, up to 200 attempts raise the loss (by up to 10 nats a row) and 4 cases
never settle; with `h + lambda >= c` no attempt raises it in any case. With
sampled rows and the step's own F test (`softmax_trace.py`), 50/50 from
(40, 0, 0) at 0.04: mean excess loss 0.046 a row and up to 1.13, against 0.008
and 0.028.

So the task's own fault remains in one form: a softmax leaf that was certain,
whose rows come to be a mix of two classes, swings between them at a small
`lambda_value`. No test reaches it: the softmax streams
(sgt_certain.rs:41, 90) are of one class at a time, mixed shares are tested for
two classes only (sgt_certain.rs:67-69), and
`a_softmax_rows_steps_never_raise_its_loss` steps every tree by `2 c`
(certain_tests.rs:157), not by `step_hessian`, so it does not test the rule.
The commit's message says "can still overshoot a little, as before"; it is not
a little.

Cure: `if h + lambda_value >= 0.5 * trees * c`. Then:
- The early return needs its bound a tree count: 0.05 for one (sup 0.0435),
  0.11 for two (`sup (c - h) = 0.10643` at a margin of 3.28, `sgt_bound.py`),
  and `h + lambda >= 0.125 * trees`.
- **The default 0.1 moves under softmax**, on rows with a class margin of 2.52
  to 4.30 (a probability of 0.926 to 0.987, or its complement): they bring
  `2c - 0.1`, about twice the sum they had. That is where the default has its
  own fault: `softmax_default.py`, a leaf of two classes in equal parts started
  past a margin of 2.5 settles on a 2-cycle at ±4.3 in the population map
  (`h + 0.1 = c` there), and at 0.05 on ±10. Sampled rows leave the cycle at
  0.1, not at 0.05 (excess 3.9 a row). So `sgt_classifier_softmax`'s fixture and
  the golden's three-class half will move, and the bagging and boosting cases
  over a softmax base if they have one. The model is in no release and schema
  76 in none, so this costs a regeneration now and a rule-5 exception after
  2.3.0: do it before. Measure what moves and the log-loss on the oracle
  streams, as the session's brief asked for a move at the default.
- At the default a softmax row then reads its margins on most rows: pass the
  logits `score_into` already has instead of walking the trees again
  (classifier.rs:455), and state the cost a row.
- Test first: three classes, a certain start, then rows of two classes at 50/50
  and 70/30, at 0, 0.01 and 0.04, to the rows' shares. My evidence is a model of
  a root-only tree; if the test passes on 425bf3fcc, write that down and raise
  it, do not force it.

Two classes are not concerned: one tree, and `c/2` is exact for it.

**M2. sgt.rs:1238 and certain_tests.rs:20-22, 52: the greatest need is at a
margin of 4.46, not 3.6, and no test stands at it.** `c/2 - h` is 0.0399 at 3.6
and 0.043473 at 4.464 (`sgt_bound.py`). The table's margins near it are 3.4,
3.6 and 5.0, whose needs are 0.0375, 0.0399 and 0.0427, so the `lambda` of
0.0433 meant to stand "a little under the greatest need" keeps its Hessian at
every margin tried, as 0.05 does. Cure: correct the comment, add 4.46 to
`MARGINS`, and assert that 0.0434 brings the bound there and 0.0435 does not.

**M3. CHANGELOG.md:1251-1255: true of two classes only.** "Brings the least
curvature that cannot, `tanh(m/2) / (2m)`": for more classes the sum is twice
that, and what a row brings is the Hessian that makes the sum with
`lambda_value` that curvature. And "a row whose Newton step could raise its
log-loss" is one tree's step. Cure, with M1 in: "... a row brings the Hessian
that makes its sum with `lambda_value` the curvature of the least quadratic over
the loss, `tanh(m/2) / (2m)` at a margin `m`, twice that where a row has a tree
a class. Under 0.05 for two classes and 0.11 for more." `docs/models/clustering.md:656`
and `_spec_sgt.py:187-190` state the condition as `c/2` for both and follow M1.

### Optional

**O1. sgt.rs:1290: bring `c`, not `c - lambda_value`.** The penalised bound
`g v + (c/2) v² + (lambda/2) v²` has its least at `-g / (c + lambda)`. As coded
`lambda_value` does nothing to a row that brings the bound, and
`loss_change` (sgt.rs:441-444), which leaves the penalty out, costs a cut at
curvature `c - lambda`, which is no bound: up to `1 + lambda/c`, 1.5 at most, of
the fall the bound warrants. With `c` the step is shorter by `c / (c + lambda)`
and still never raises the loss. Both are safe; this one keeps the meaning of
`lambda_value` and makes a cut's loss change the bound's own. If taken, take it
with M1, before the fixtures are regenerated.

**O2. classifier.rs:445-459, 559: a `Vec` a learned row at every
`lambda_value`.** `row_hessians` allocates on the default path, where it
returns the Hessians the caller formed in place before. No instruction budget
covers `sgt_*` (budgets.toml has their memory only), so nothing will say so.
Form each Hessian inside the loop at 562-569.

**O3. An infinite or absurd score.** At a margin past about 1e154 the step's
square overflows in the test (the message says so); at an infinite one `c` is 0
and `0 >= 0` keeps `h = 0`. `init_pred` is the only way there. A refusal of an
`init_pred` whose sigmoid's complement is not a double would close it; not
needed for the task.

**O4. The turn is a jump.** At `h + lambda = c/2` the sum doubles (four times
under softmax as coded, twice with M1). Both sides lower the loss, so it is a
choice, not a fault: Newton's step where it is safe, the bound's elsewhere. A
leaf of two classes in exactly equal parts at exactly the turn lands on `-m`
(the bound touches there); any other share or margin leaves it.

## 1057, second look

**M1, M2 (texts): done.** EXCEPTION-1057.md:12-22 and CHANGELOG.md:1634-1647
name laws that start at `floc` and are wider than 81 steps, with the figures of
`old_wide.py`, and the gamma's bins over four spreads, in a row's own score.

**M3 (the question): done, and 1e-6 is justified.** The record is kept, a bound
is asked on one check, `still_holds` leaves the file, as
`PER_NODE_INFORMATION` does (state_fixtures_parts/per_node.rs:18-24). My 1e-7
was sized on the one parameter then measured (3e-8), and I asked for every
double to be measured and the bound rounded up. That is what was done: 12 of 46
doubles differ, the parameters by 4.5e-8 and 6.5e-9, the information by 1.0e-8,
and one sum of slopes that nearly cancels by 5.5e-7 of itself. The precedent's
bound is sized the same way, on an entry of the information near 0 (2.2e-7,
bound 2.5e-7), and is one relative bound over every double. A sum that nearly
cancels moves by more of itself than the parameter that moved it, so its 5.5e-7
is the same move as the parameters' 4.5e-8, not a larger one. 1e-6 is under
twice the measurement, taken on one platform. Two conditions when it goes in:
the constant's doc carries the measured figure and platform as `PER_NODE_STATE`'s
does, and the figure is read once on macOS arm64. That is the frozen file's
writer (`writer: "macos-aarch64"`), where the check compares the text itself;
the session measured on another platform, and a search that ends at the
rounding can end elsewhere.
I have not reproduced 5.5e-7: it needs a build.

**M4 (the run): done in substance.** 425bf3fcc's message reports the extended
Rust and Python suites at c82dfc064 and the frozen checks, lints and docs on the
final source. Two limits, both stated there: `quick.sh` was not available, and
the frozen checks stop at `ew_class` (908's pending exception), so they were
run again in a copy with it set aside. The coordinator's gate is the first run
of them whole.

**M5 (wide gamma bins): done and right.** `bulk_within` (gamma.rs:310-323): the
log density of `u = ln z` is concave, largest in the bin at `t = clamp(ln a)`,
and falls from it by `(a - A) d + A (e^-d - 1 + d)` on the left and
`(A - a) d + A (e^d - 1 - d)` on the right, `A = e^t`: I derive the same. Each
term is at least 0 and the code's four distances each make one term reach 40
(`e^d - 1 - d >= d²/2`; `e^-d - 1 + d >= d²/3` to `d = 1`, which holds, 0.368
against 0.333, and `>= d - 1` past it), so nothing within 40 nats of the largest
density is cut off. `gamma_clip.py`, the function ported, against mpmath at 40
digits, shapes 100 to 1e6, 32 bins each:
- Either side of 4 spreads (3.9 and 4.1): score within 2e-10 of a spread,
  `ln P` within 5e-10.
- Either side of 64 (62 and 66), and every clipped bin to 300 wide, the law
  inside, at an edge, or up to 40 spreads outside: score within 7e-10 of a
  spread, `ln P` within 1.1e-9. a06c95faa's 16 panels over the whole bin: up to 0.12 of a
  spread.
- The first bin's upper piece (gamma.rs:447-460) goes through the same
  function, so it has it too.
- The test's 30 expected bins (lattice/tests.rs:253-284) are true: my
  quadrature gives each within 4e-14 in `ln P` and 2e-14 of a spread.

**O1 (lowest bins): done and right.** lattice.rs:612-627: with the last walked
bin `k`, bins 0 to `min(k, 8) - 1` are summed and the integral runs from
`(k - 1/2) h` down to `7.5 h` only where `k > 8`; no bin is counted twice and
none left out, at `k` of 0, 1, 8 and 9. `lowest_bins.py`, the walk ported: the
table's ten new rows are true (my sum over every bin agrees to 4e-13), the new
walk is within 1.3e-5 on them, and over 70 laws of shape 1.05 to 1.5 with the
mode 81 to 200 bins up within 1.8e-5 an entry (2.3e-5 in the Loewner sense),
where a06c95faa had 6e-5 to 3e-4. O2 (the cheaper `ln P`), O3 (the cap and the
end of the integral above 0) and O4 (the comment's figure) are in as described.

### Must

**M4. EXCEPTION-1057.md:10-11 and CHANGELOG.md:1650-1651: "to the bit where
... a step is at most four of its spreads" is not exact.** The count is on the
bin's width in `ln z` (gamma.rs:337-338), and a bin at or below the mean is
wider there than at the mean. Counted from the code's own expression
(`one_step.py`): at a
step of 3.9 spreads a bin with a large share of the rows is read at 2 panels
where 2.2.0 took 1 (the bin that holds the mean at a shape of 400; the one
below it, about 3 rows in 10, at 1e4 and at 1e6 from 3.99), and at 3.5 spreads
for a shape of 400. Both counts are right there, so the score moves by 1e-10 of
a spread at most (measured 9e-15 to 1.2e-10). Cure, one clause in both texts:
"to the bit where no bin a row falls in is over `4/√a` wide in `ln z` (four
spreads at the mean, 3.5 for a bin 2.5 spreads under it at a shape of 400);
from there up to four spreads, within 1e-10 of a spread".

### Optional

**O5. CHANGELOG.md:1647: "right to 1e-6 of a spread at any width" holds for a
bin within about 15 spreads of the law.** A bin under 64 spreads wide is not
clipped, and where the law lies far outside it the 16 panels read a tail:
`gamma_clip.py`, 6e-9 of a spread at 12 spreads out, 2e-7 at 15, 1.4e-5 at 20,
5e-3 at 40 (chances of e^-74 to e^-640; as 2.2.0, to the bit). No row a fit can
meet is there. Say "for a bin that holds any of the law", or clip every bin
whose mode lies outside it, which moves last bits of a row's score and is a
task.

**O6. gamma.rs:341-347: a width of 0 after the clip.** Where `40 / (A - a)` is
under an ulp of `ln z` (a bin at 1e16 scale units, a step 2e16 times the scale)
the clipped bin has no width and the function returns `None` where it returned
a finite, wrong value. Unreachable by a fit; `if !(ub > ua)` after the clip,
keeping the unclipped bin, would close it.

**O7. No table row has the last walked bin at 8 or 9** (a mode 88 or 89 bins
up), the two sides of `LOWEST_BINS`. My sweep has both, within 3e-6.

**O8.** CHANGELOG.md:1642-1643, "where the first 81 bins hold the law, the sum
is the former one to the bit", is the gamma's only with the clause of M4.

## The owner's question, in final wording (89 words)

> 2.2.0's fits of a lognormal, gamma or weibull to rounded numbers were wrong
> unless the distribution lay within 81 rounding steps of its lower bound:
> prices near 100 moving by 1 got no fit or a stale one, waiting times recorded
> to a hundredth of their mean a fit on information a third off. Both are cured;
> saved models load and move to the right fit. One reference model, retrained,
> now ends 6e-7 from its record. May that check allow 1e-6, the record kept, as
> in the forty-eighth exception?

## Not verified

- Nothing was built. "To the bit at 0.05 and above" for `sgt` is by reading;
  the session reports the fixtures and goldens unmoved.
- M1's evidence is a Python model of a root-only classifier whose trees step at
  the same rows, not the Rust: the population map exactly, and sampled rows with
  the step's F test at `delta` 1e-7. It leaves out the splits and the rows a
  failed test keeps. The inequality behind it is checked numerically, not
  proved, for more than two classes.
- 5.5e-7 and the other moves of `dist_fit_gamma_resolution`, the 27 saved
  states, and every stream figure of 1057.
- `sgt/tests.rs:57`, `a_bin_without_hessians_holds_the_moments_of_one_that_has_them`,
  is reported failing on this branch and on its base. It is on
  wave-2026-12-23-4 too (tests.rs:61): someone should own it before the wave's
  gate.

## My scripts

`sgt_bound.py` (the bound, its turn and its greatest need), `softmax_joint.py`
(trees stepping together), `softmax_map.py`, `softmax_trace.py`,
`softmax_default.py`, `one_step.py` (the rule as coded against
`h + lambda >= c`; the last also counts the gamma's panels for 1057's M4),
`gamma_clip.py` (M5), `lowest_bins.py` (O1; it imports the first review's
`port.py`).
