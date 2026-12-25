# The softmax step of `sgt_classifier` (PLAN 1076): rules B, C, D, E judged

Reviewer: Fable, high, 2026-12-25. Read by git only (refs/vm/fix-968 at b1948688a, then
62d61788b): no build, no checkout changed. Checks are Python in this folder (numpy, scipy,
mpmath), each named beside what it supports. What I did not check is at the end.

## Verdict

**Ship E with one change: where the mean `h` does not stand, the step's curvature is `2 q`,
not `2 q - h`.** In `GradHessStats::curvature` (sgt.rs:430 at 62d61788b):

```text
q = the direction's sum (mean of h for a row the step moves away from an even margin,
    of c = tanh(m/2) / (2m) for one it moves toward it)
h_mean                 while h_mean + lambda_value >= q
2 q                    otherwise          (E has 2 q - h_mean here)
```

`lambda_value` is added to either, as now. Everything else of E stays: the two sums a set,
`RowHessian::of_class`, the direction read from the sign of the mean gradient, each side of a
cut by its own sums, 0.11 as the value from which no row needs `c`. I call this E2 below
(`D*` in the scripts).

Why, in one paragraph: E's condition is the right one and D's was not; but `2 q - h` is
neither Newton's step nor the bound's. The bound `G v + q v^2` (a tree's share of the loss
along all trees' steps) is least at `v = -G / 2q`. `2 q - h` is that only in a certain leaf;
at an even margin it is `q` itself, the edge of what is safe, where the guaranteed fall is 0.
A leaf of two classes in equal parts then swings about its optimum for hundreds of attempts
at a small `lambda_value`, which is the fault 1076 set out to cure in a milder form.

## 1. D: not sound for the trees together; sound for one leaf alone

Write `H` for the mean `h`, `H_a` and `H_t` for its parts over rows the step moves away from
and toward an even margin, `C_t` for the mean `c` over the latter, `D` for the step's
denominator. Two statements:

- **One leaf stepping alone: proved, exactly, for B, C, D, E and E2.** Along its own score a
  row's loss is the two-class loss in its margin. Moving away from 0 its curvature only
  falls, so `h` bounds it on the whole path; moving toward 0 the quadratic of curvature `c`
  lies over it everywhere (Jaakkola and Jordan). So the leaf's loss changes by at most
  `G v + (H_a + C_t) v^2 / 2`, which is not above 0 for `v = -G / D` whenever
  `D >= (H_a + C_t) / 2`. Every rule keeps `D >= H >= H_a/2 + H_t` or brings at least
  `H_a + C_t`. Any rows, any scores, any weights, `lambda_value >= 0`, each side of a cut the
  same (a side is a set with its own sums and its own direction). `G = 0` gives a step of 0;
  the direction is read from the sign of `G`, which is the sign the step has whatever the
  denominator, so the choice is self-consistent. At `p = 1/2` exactly `h = c = 1/4`, so
  nothing rides on which side `p > 0.5` puts the row.
- **All trees stepping at once** needs a bound on a row's loss along steps `v_k` of all its
  trees. The softmax Hessian is not diagonal; it is diagonally dominant, so at a point
  `v'Hv <= 2 sum_k h_k v_k^2`: a tree's share of the curvature is `2 h`, not `h`, and `2 c`
  toward 0. The inequality that carries this to a whole step is

  `ln sum_k p_k e^{v_k} - sum_k p_k v_k <= sum_k q_k v_k^2`, `q_k = h_k` where `v_k` moves
  margin `k` away from 0, `c_k` where toward. (**)

  Given (**), all rows' loss changes by at most `sum over leaves of -(G^2/D)(1 - q/D)`: not
  above 0 exactly while every leaf has `D >= q = H_a + C_t`. **D keeps `H` while
  `H + lambda >= H_a/2 + C_t`**, half of what the rows moved away ask, so it can step with
  `D < q`. C, E and E2 always have `D >= q` (C row by row, E and E2 at the set;
  `2q - H >= q` because `c >= h`).

  (**) is checked, not proved: `ineq_mp.py`, mpmath at 50 digits, 60,000 rows of 3 to 5
  classes built to press it (two scores moved against each other, near an even margin
  between them, others still or small): largest ratio 0.9999998, met at two classes'
  mirror point as the review's all-`c` form is. A float search of 12 million rows plus
  Nelder-Mead (`ineq2.py`) found nothing above 1 that mpmath confirmed; its float ratio is
  unreliable where a certain class moves (it reported 1.59 at a point mpmath puts at 1.0),
  so only the mpmath figure is evidence.

**The session's counterexample to D: its arithmetic is right, its leaf is not one this model
can hold.** 1.449 to 1.555 follows from the numbers (I get the same by hand). But it moves
both kinds of row by two equal steps, and with one tree a class, rows that share the leaf of
tree 0 and the leaf of the tree that answers it share both scores, hence the margin. Built
from real leaves (`directed.py`: three classes, trees 0 and 1 root only, tree 2 of two
leaves, the rows' margins 1.8 and 0), D takes 1.449 to 0.833. Supplying the second step from
other rows in a third leaf (`directed2.py`) and searching from there, and 8,000 random
layouts of 1 to 4 kinds of row over 1 to 3 leaves a tree with Nelder-Mead from the worst
(`search.py`), I found no layout where D raises all rows' loss (worst: a fall of 1e-4 of
what the slope promises). So: **D is refuted as a rule with an argument, not by an example I
could build.** It breaks the one condition the argument has, and its better figures at 5
classes come from the larger steps taken there. That is enough to drop it.

## 2. C, E and E2

- **C is sound on the same terms** (`D >= q` always; alone exactly, together given (**)).
  On a leaf whose rows share a score C and E2 are the same rule.
- **E is sound on the same terms, and slow.** `popmap.py`, a root-only leaf, all trees
  stepping on the rows' shares, attempts until the excess loss is under 1e-6, B / C / E / E2:

  | leaf, `lambda_value` | B | C | E | E2 |
  |---|---|---|---|---|
  | 50/50 of two of three, from (1,0,-30), 0 | 1 | 1 | not in 400 (2.6e-2 after 5, 5.7e-3 after 30) | 1 |
  | 50/50, from (40,0,0), 0 | 2 | 2 | not in 400 | 2 |
  | 50/50, from (8,0,-30), 0.01 | 21 | 21 | 82 (2.7e-2 after 5) | 21 |
  | 50/50, from (1,0,-30), 0.02 | 18 | 18 | 40 (3.0e-2 after 5) | 18 |
  | 45/45/10, from (3,0,0), 0 | 10 | 5 | 21 | 5 |
  | any of the seven leaves, 0.05 and 0.1 | the four within one or two attempts of each other | | | |

  At an even margin and `lambda_value` 0 E maps the margin `m` to `-m (1 - m^2/3)`. With
  `2 q` the 50/50 leaf lands on its optimum in one attempt: `G / c = m` exactly. E is
  quicker on three uneven cases at 0.02 (70/30 from (0,0,40): 3e-3 against 2e-2 after 5
  attempts), by the same larger step. No attempt raised the loss under any of the four.
- **The figures between C, D and E should not decide.** They differ by 0.0003 to 0.006 in
  both directions with no standard error given; the commit should carry the paired standard
  error over the 50 seeds if any figure is to be argued from. The rule is chosen on the
  argument and the population map; the streams only have to show E2 is no worse than C
  beyond that error.
- **E2 over C**: same state, same soundness; E2 holds pure functions of the rows (`h`, and
  `h` or `c` by direction) and decides at the set whose step it is, a cut's side included,
  with the exact condition the argument needs. C freezes a row's own decision into the sums.
  If E2's streams come out worse than C's beyond the standard error, ship C: it is equally
  right.

## 3. The state

Two sums is the least. The need `q` depends on the step's direction, which is the sign of a
sum not known when a row arrives, and a softmax leaf mixes rows on both sides of an even
margin. The forms with less:

- **One sum by the row's own slope** (h for a row that is right, c for one that is wrong):
  refuted. A leaf certain of class 0 at (40,0,0) with 1% of rows of class 1: all rows' loss
  0.400 to 0.905 in one attempt at `lambda_value` 0 (tree 1 steps by 40 on the 1%'s bound
  alone; the rows the step goes against brought next to nothing). E, E2, C, B: 0.392.
- **One sum, `c` for every row** (H while `H + lambda >= C`, else `2C`): sound, 8 bytes a
  bin, but it is B at the set and has B's cost (0.0732 against 0.0547 at the default).
- **The sums in the leaf only, a side bounded by the leaf's whole excess**: sound, 0 bytes a
  bin, unmeasured, and it damps every side of a cut in a leaf with any row moved toward 0.
  Not a rule to ship unmeasured.

16 bytes a bin (88 to 104) and 32 a leaf, under softmax only, in a model no release
carries, bounded by the tree's shape and by `max_state_bytes`. I judge it reasonable. The
coordinator states the size to the owner beside today's, as the rule asks; it does not wait
on taste.

## 4. Two classes: follow the same rule

For one tree the need is half of softmax's: `h/2` moved away, `c/2` moved toward. So `h`
always stands where the step leads away from an even margin, and the present rule (`h` while
`h + lambda >= c/2`, else `c`) holds toward it. The argument is the first bullet of 1,
exact. It costs no state: a leaf's rows share one margin, and a side of a cut knows its
direction from its own gradient. Today a pure two-class leaf at a margin of 5 steps by
`g / c`, 0.07, where Newton's safe step is 1: slower toward certainty for no reason. One
sentence then states both: *the mean `h` stands while `h + lambda` is at least the need, and
else twice the need is used; the need of a row is `t/2` times `h` moved away and `c` moved
toward, `t` the trees that move its margin (1 or 2).* At 0.05 and above nothing moves, so
`sgt_classifier`'s fixture (0.1) stands.

## 5. Tests and the saved state

Tests, each side of each condition, expectations from the loss and never from the code:

1. (**) itself over a grid and searched rows: holds; met at the two-class mirror to rounding;
   fails there with `q (1 - 1e-6)`.
2. `curvature`: just at and just under `h + lambda = q`, for a step up and a step down;
   `2 q` under it. A 50/50 leaf of two classes among three at margin `m`, `lambda_value` 0,
   both trees stepping, lands on margin 0 to rounding (fails under `2 q - h`).
3. Every tree at once on leaves whose rows have different scores (the layouts of
   `directed.py` and `directed2.py`), at 0, 0.01, 0.05, 0.1: all rows' loss does not rise;
   and each leaf alone, its own rows'.
4. The certain leaf with 1% of another class: 0.400 does not rise (a row the step goes
   against brings `c`).
5. A cut whose sides step opposite ways: neither side's loss rises.
6. `G = 0`: a step of 0, finite. `p = 1/2`: the same step from either reading.
   `lambda_value` 0.1064 and 0.1065 at a margin of 3.28; 0.1099 and 0.11 at `of_class`;
   from 0.11 up equal to the plain Newton step to the bit.
7. Weights: the sums are weighted means; a zero-weight row moves neither; `merge` and
   `columns.rs` carry both.
8. Two classes by direction: a pure leaf at margin 5 keeps `h` moving away; the bound
   toward 0 as now; 0.05 and above to the bit.
9. The swing streams of the first commit, for E2, with the 50/50 cases at 0 and 0.01.

Saved state: `RELEASED_SCHEMA_VERSIONS` is `[61, 62, 63, 64, 67, 72, 75]`; 2.2.0 (schema 75)
has no `sgt` state variant, spec or fixture, and `state_fixtures/v72` and `v75` hold no
`sgt` file. **No kept state is touched.** But `main` at schema 76 already has `SgtClassifier`
with the 88-byte bin, and this changes the layout: rule 5 asks a bump to 77 (the
coordinator's to confirm against whatever else is waiting on 76). Regenerate
`sgt_classifier_softmax` and any bagging or boosting fixture over a softmax base, and hold
in the fixture's decode test that `up`, `down` and `h_mean` differ somewhere.

## Not checked

- Nothing was built or run in Rust: E2's log-loss, swing streams and instruction counts are
  unmeasured. E2 computes what E computes, so the cost a row should be E's.
- (**) is numerical (60,000 rows in mpmath), not proved; the all-`c` form it sharpens is
  not proved either.
- I did not prove D can raise the loss in a real layout, nor that it cannot.
- `loss_change(v, u)` takes the curvature of `v`'s direction for both `v` and `u`; for a
  `u` of the other sign that is a score, not a bound. I did not follow what the cut's test
  makes of it.
- `slope`, the F tests and the held bins' shift by `u h` use the true `h_mean`; I read that
  as intended and did not check them.
- The texts (CHANGELOG, `clustering.md`, `_spec_sgt.py`) of 62d61788b.

## Scripts

`rules.py` (B, C, D, E, E2 as `D*`, the one-sum rule as `W`, on any layout of leaves),
`ineq_mp.py` and `ineq2.py` ((**)), `search.py`, `directed.py`, `directed2.py` (the
searches), `popmap.py` (the table).
