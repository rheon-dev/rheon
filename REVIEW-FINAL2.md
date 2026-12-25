# Second review of `ew_class` (task 908): vm/fix-968 at 9ef0a7002, what changed since afbeb3863

Read and run by me in my own worktree (`tree/`, detached at 9ef0a7002; `rheon-core` under
`--profile dev-wheel`, `CARGO_BUILD_JOBS=4`, load 9 to 12 when compiling). Not run: any Python
or bank-level test, `rheon-polars`, the lib's unit tests on this commit (read only), x86.

**Verdict: NOT READY, by one line.** The solver of the class size does not return on a size in
the denormal doubles: `EwClass::step` spins for ever. Everything else asked for is built and
right, and the worse regimes are honest prices. With the stop repaired and a test of it, READY.

## 1. My items

| item of the first review | at 9ef0a7002 |
|---|---|
| τ under a prior on its log | built: `centre_scale`, `predictive.rs` |
| the tight-class test back to its strict claim | done: loss lower and right higher, `full` and `diag`, 2, 3, 6 features |
| a class whose rows are all alike | `a_class_whose_rows_are_all_alike_is_scored`, 9,000 rows, with and without decay |
| the oracles' τ and `v > 0` | Rust by halving, Python by Wright's omega; both test `v > 0` now |
| the default under a window | Rust oracle with windows of 12 and 25 clock units; `test_a_window_scores_by_the_rows_inside_it` against scipy, with weights, a gap and chunks of 37 |
| a wild row | `a_wild_row_leaves_numbers_behind_it`, 1e2 to 1e160 |
| CHANGELOG names where it is worse, the far row, the cost | done (section 3) |
| a PLAN task for factors kept over rows that teach nothing | not on the branch; the coordinator's to file |

**The build against my reference again** (`work/ref.py`, its own Newton in `u`, scipy's t):
12 cells without a window, worst relative difference 1.2e-9 (most under 1e-13); 18 cells under
a window, worst 1.6e-13; `restore(state())` at every row, 0 differences in predictions or bytes.
The plug-in path still equals the 2.2.0 wheel (0.0 `full` and `diag`, 2.3e-15 `tied`).

### The solver

`v = u + (n−1)/3` turns the equation into `v + ln v = level`, `level = ln(n t/3) + (n−1)/3`, and
`τ = (n t/3)/v`. Checked by reading and by a step-for-step port (`work/solver.py`) against a
60-digit root on 4,680 pairs (n from 1 to 9e15, t from 5e-324 to the largest double, both sides
of `level = 1`):

- **The start is below the root in both branches**: `level − ln level` where `level > 1`
  (`f(v0) ≤ level` exactly when `ln level ≥ 0`), `w/(1+w)` otherwise (`e^x ≤ 1/(1−x)`). The
  left side is concave and rising, so Newton rises to the root. Confirmed: at most 4 steps, 1.7
  on average.
- **n at exactly 1**: `shift = 0`; with `t = 0` (one row has no spread) τ is 1 exactly. With a
  spread, which Kish's size held to 1 can meet, τ is continuous and above 1 (1.01 at t = 0.03).
- **t of 0**: `level = −∞`, `v = 0`, the loop is not entered, τ = `e^(−(n−1)/3)`. Right. It is
  exactly 0 past about 2,236 rows all alike; the fading ridge keeps the matrix positive (it is
  `precision_prior / n` without decay, and under decay n is bounded so τ is not 0), and
  `precision_prior > 0` is required on this path (`ewclass.rs` line 299).
- **t past the doubles**: `n t/3` is capped at the largest double, so τ is finite and too small
  by up to `n/3`. Harmless; nothing there has a right answer.
- **NaN**: no loop is entered; τ is NaN or the cap.
- **The stop.** `left = step²/(2(v+1))` is the relative error Newton leaves, correctly derived.
  **But the loop ends only on `step <= 0` or `left` under the rounding, and neither holds where
  `v` is a denormal that cannot take the step.** `exp(level)` then has few bits, `ln v` differs
  from `level` by far more than the rounding, `step` is positive (1e-8 to 0.3), `v + v·step`
  rounds back to `v`, and nothing changes again.

  - A verbatim copy of the function does not return at `(n, t)` = (1.0001, 1e-320), (2, 5e-324),
    (3, 1e-320), (19, 3e-321). Counted with a cap: for t from 1e-324 to 1e-300, 420 of 2,360
    sizes at n = 1.2, 389 at n = 2, 296 at n = 6, 161 at n = 19, 47 at n = 40, 0 at n = 58: all
    in t from 5e-324 to 3e-316.
  - **At the model** (`tree/crates/rheon-core/tests/fable_hang.rs`,
    `a_class_in_tiny_units_beside_a_wild_value`): one feature, `full`, no decay, two classes;
    class 0's six rows `1.58e-102 × {0.3, −0.7, 0.5, −0.1, 0.9, −0.4}`; class 1's rows 2.0, 2.5,
    1e60; then a row to predict. `step` does not return (4 of the first 34 scales tried; I
    stopped the search there).
  - How likely: it needs every feature's variance in one class under 1e-316 of the pool's,
    so about 160 decades between one class's units and a value learned in another. Values past
    about 1e100 are not learned, so it is not reached from ordinary units. It is absurd data,
    and it is finite doubles at weight 1 that hang a stream. The builder's test of the root
    stops at t = 1e-300, where the rounding is still fine.
  - Also there: just above 0 the result is coarse (0.333 at n = 4, t = 5e-324, where the limit
    is 0.368), a small step in τ where it should be continuous.
  - **The repair I checked in the port**: where `level < −37`, `w = e^level` is under the
    rounding of 1, `v = w` to that rounding and `τ = e^(−shift)`: return that before the loop.
    Then no pair fails to stop and the worst error over all 4,680, denormals included, is
    5e-15. Ending the loop when `v` does not rise also stops it, but leaves τ wrong by up to
    40% at the denormals (1.0 for 0.717 at n = 2, t = 5e-324), so the limit is the better form.
    Its test: the root at t of 5e-324, 1e-320 and 1e-310 for n of 1.2, 2, 6 and 19, and the
    model on the stream above.

The stop compares at the rounding, and `ln` differs in its last bit by platform, so the number
of steps can differ by one across platforms. What a step more changes is under the rounding, the
output is continuous in it, and τ is in no state: it is none of the four cases of the
math-library rule.

## 2. The regimes worse by rows called rightly

All three reproduced on this build (`work/regimes.py`, `wild2.py`, `text.py`).

**`diag`, 20 features at ρ = 0.3, a 3% class, half-life 20** (8 streams, rows 200 on):
0.9542 to 0.9261, log loss 0.690 to 0.425; naming the common class always is 0.969. Where it
comes from: the new form names the rare class on 7.0% of rows (2.2.0 2.2%, the true
probabilities 0.2%). The rare class has under 2 rows of size, so each feature's t has heavy
tails; twenty correlated features move together, and `diag` reads that as twenty independent
surprises. On the same streams with ρ = 0, where `diag`'s model holds, it is *ahead* of 2.2.0
(0.9801 against 0.9708), and on the correlated streams `full` is level (0.9683 against 0.9694)
and `tied` ahead (0.9668 against 0.9477). So it is the price of naive Bayes on correlated
features under an honest density, not something left in the predictive. The docs say `diag`
stays overconfident there.

**The 200 rows after a value of 1e4, 3 features, half-life 100** (80 streams): `full` 0.5027 to
0.4973 (difference −0.5 of a point, standard error 0.3), `diag` 0.5088 to 0.5059; log loss 2.47
to 1.20 and 2.38 to 1.25. At a half-life of 20: +2.2 and +0.5 points. The builder's −2.3 and
−2.7 points are larger than mine, same sign. The mechanism is as stated: rows of the classes
*not* hit fall from 0.753 to 0.728, because the wild value widens the pooled matrix and so every
class's in that feature; rows of the class hit go from 0.002 to 0.036. Both builds lose the hit
class almost wholly. It is what pooling costs; nothing is left to fix short of a robust pool,
which is another model. `tied` is the same in both builds (0.5896).

**The first 50 rows, variances 0.1, 1 and 10, 2 features** (60 streams, no decay): `full` 0.7322
to 0.7063, `diag` 0.7563 to 0.7215, log loss 1.94 to 0.70 and 1.48 to 0.67. Rows 50 to 200:
0.8289 to 0.8307. The same test where the prior is right or near it: one covariance, +1.6 and
+1.0 points; variances 0.5/1/2, +1.2; at 6 features even with 0.1/1/10, +8.8 points (0.751 to
0.839). So this is the prior's shrink in the one case built against it: classes a hundredfold
apart in spread, so few features that their raw moments already separate them, and too few rows
to overrule 3 + (k+2) rows of prior. The prior is the weakest proper one in its family
(`h = k + 2`); a weaker one does not exist there. Honest price.

Also confirmed: `diag`, 12 features, 0.1/1/10 with the tight class at 3%: 0.9726 to 0.9599
(the rare class's 2 rows cannot show it is tight). Lognormal, 3 features: 0.553 to 0.548 on my
streams.

None is a categorical failure, each has the lower log loss, and none points at a defect.

## 3. The texts

True by my own measurement: the CHANGELOG's three regimes above within 0.3 of a point (the wild
value's size excepted: mine is a fifth of it); the exception's largest regime (mine: the class
changes on 37.9% of rows and the probability by a median of 0.312; 2.2.0 at a log loss of 2.99
and 0.563 right, now 0.79 and 0.672; on closer classes 45.6% and 0.420); "what continues" and
"what restarts" (core reload to the bit; the first review's fixture regeneration showed every
`ew_class` state byte kept and bagging's moved); `reg_param=0.0` giving the former numbers on a
new model; the far row (0.9997 at 2 features, 0.984 at 3, median 0.947 at 6 but as low as 0.007
on one stream of six).

Not true as written, or not supported:

1. **`docs/how-to/choose-a-covariance-type.md`**: "`diag` runs roughly three times faster than
   `tied` and six times faster than `full`", with a link to PERFORMANCE.md's table, which still
   holds the former code's rates (677,429, 699,052 and 3,140,860 rows a second: 4.5 and 4.6
   times). By my timing of this build at 20 features and 3 classes: 0.91, 1.74 and 4.22 µs a
   row, so about 2 and 4.6 times. The table needs its re-measurement on its own machine and the
   sentence should then follow it.
2. **"where the Gaussians gave it 0.004"** (CHANGELOG, the far row): one stream's figure. Mine:
   medians of 1e-6 to 6e-5 at 2 and 3 features, anywhere from 3e-19 to 0.25 at 6. "next to
   nothing" is what holds.
3. **EXCEPTION.md, "`diag` takes 2.4 to 3.8 times as long"**: mine is 1.7 to 3.4 (arm64, wall
   time, load 10 to 19). Close enough to stand as the builder's machine's. `full`: 2.0 to 3.0 at
   20 features, 2.5 to 4.6 at 50, as it says.
4. Lognormal, 12 features: the docs' 1.21 against 1.18 without the size; on my streams 1.25
   against 1.12. Same sign, larger.

Not checked by me: the 64 settings, the 1,232 states and their medians, "the load refuses" a
saved model moved to `reg_param`, the 116 and 0.56 of the first rows.

## 4. Cost

Wall time a row against 2.2.0's path, this build: `full` ×2.07 at 20 features and 3 classes
(×2.77 where 1 row in 20 has a label), ×2.5 to ×3.0 at 8 classes, ×2.5 to ×4.6 at 50 features;
`tied` ×1.02 to ×1.11; `diag` ×1.7 to ×3.4. The size's solver is a few `ln` a class a row.

## 5. Required

1. The solver's stop (section 1). Failing input: `centre_scale(2.0, 5e-324)`; at the model, the
   stream in `fable_hang.rs`.
2. The how-to's "three times ... six times" once PERFORMANCE.md is measured again.
3. Optional: "0.004".

## 6. The question for the owner

> May models saved by 2.2.0 take `ew_class`'s new probabilities when they are next loaded?
>
> Nothing in a saved model is lost, refused or restarted. Only the probabilities, and so the
> class named, change, from the first row after the update.
>
> **Better.** 2.2.0 is badly overconfident wherever a class has few rows: at the start of a
> stream, and for good under a short half-life or window. The class that occurs was given under
> one in a million about fifteen times as often as it is now, and a class not yet seen was
> given 0. At a half-life of 20 with 12 features under the default `"full"`, the log loss falls
> from 3.0 to 0.8 and the class named is right on 67 rows in 100 where it was on 56.
>
> **How far a saved model moves.** With no decay and many rows, hardly: 0.001 to 0.01 in
> probability, the class named changing on under 1 row in 100. At a half-life of 100, by 0.004
> to 0.06. At a half-life of 20, by 0.02 to 0.3, and under `"full"` with 12 features the class
> named changes on about 4 rows in 10.
>
> **Worse.** The class named is right less often in four kinds of stream, each with a better
> log loss: `"diag"` on many correlated features with a rare class (95 rows in 100 to 93); the
> first 50 rows where classes differ a hundredfold in spread (73 to 71); the rows after one
> wild value, until it fades (by half a row to 2 rows in 100); very skewed features (by 1). A
> row far from every class now goes to the rarest class, not the commonest. A row takes 2 to 3
> times as long under `"full"` at 20 features, up to 4.5 times at 50, and 2 to 3 times under
> `"diag"`.
>
> The alternative is to keep the old numbers for models saved before. That needs a mark in the
> saved file and leaves the fault in the models that have run longest. A saved model cannot be
> switched to `reg_param=0.0`, which gives the old numbers only to a model started anew.
