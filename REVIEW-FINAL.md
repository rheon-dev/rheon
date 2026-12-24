# ew_class: the final review's changes (not for merging)

**From the coordinator.** Your build equals the reviewer's own derivation to 1.2e-9; well done. The answer to your question: the corner is a
defect of the design's prior on a class's size, not a price, and it is cured by putting that prior on the log of the size (section 2). Build
the four required items of section 8, with these notes:

1. The size `τ = e^u` solves `n t e^(-u) - (n - 1) - 3u = 0`: strictly monotone, one root. Judge its convergence by the step at the
   rounding floor, not a count; hold it on both sides at `n` of 0, 1, under 1 (decayed), large; `t` of 0 (a class whose first rows are
   identical), tiny, huge. No panic, no NaN, finite predictions in each. The reviewer measured the cure in Python alone: repeat its table on
   your build (all the 64 settings of your question, and section 3's), and say plainly where it is worse than 2.2.0 or than your first form.
2. State unchanged. Update the oracles' τ, the docs' formula, the figures, the budget case if it moves, and EXCEPTION.md with the largest
   moves measured again.
3. The factors kept over rows that teach nothing are filed as PLAN 1021: do not build them.

Push at least every 30 minutes, "Question:" for a decision, "Done:" at the end with what you ran.

---

# Review of `ew_class`'s predictive densities (task 908), refs/vm/fix-968

Reviewed at adbe77282 and again at the builder's final afbeb3863 (the two differ only in
`ewclass_first_rows.rs`, the CHANGELOG, EXCEPTION.md and two doc pages). Everything below was
run or read by me; no figure is taken from the branch unless it says "the builder's".

**Verdict: NOT READY, by one change to one function and three sentences of docs.** The build is
the design, exactly. The design has one wrong form in it (the prior on a class's own size), which
is what makes the builder's "corner", and a one-line cure that I measured. Because every later
change to the default moves every saved model's probabilities again and needs its own exception,
the cure belongs in this change, before the owner is asked.

How it was checked: my own worktree (`tree/`, detached), the branch's `rheon-core` under
`--profile dev-wheel`, an untracked harness test (`tree/crates/rheon-core/tests/fable_final.rs`)
that feeds a stream to `EwClass` and writes every probability, and an independent reference
(`work/ref.py`: the posterior written from my derivation over the raw rows, scipy's
`multivariate_t`). "2.2.0" in the tables is the same core in plug-in mode (`reg_param = 0`),
which I checked against the real 2.2.0 wheel: `full` and `diag` equal to 0.0, `tied` within
2.3e-15.

## 1. The build against the derivation

Derived from the conjugate normal-inverse-Wishart model, a flat prior on each class's mean, a
Wishart prior of `h = k + 2` rows at the pooled matrix taken to the class's size:

    n_c = W_c²/Q_c (>= 1),  N = W²/ΣQ,  π_c = W_c/W,  M_c = C_c + r_c I,  M = Σ π_c M_c
    P   = (N M + h diag M) / (N + h)
    t_c = mean over features with v_i > 0 of C_c,ii / v_i,   v_i = Σ π_c C_c,ii
    τ_c = (n_c t_c + 3) / (n_c + 2)
    full  ν = n_c + 2,                  S_c = (n_c M_c + h τ_c P)/ν · (1 + 1/n_c)
    tied  ν = N − N Σ π_c/n_c + 3,      S_c = (N M + h diag M)/ν · (1 + 1/n_c)
    diag  the `full` line at k = 1 (h = 3) in each feature
    share (N π_c + 1/C)/(N + 1);  a class with no row: its share, exactly

`predictive.rs` is this, term for term. Numerically: 12 cells (three shapes; k = 1, 2, 3, 5;
half-life none, 15, 40; four classes, one late, one leaving, unequal weights, rows of weight 0,
null labels, features in units from 1e-2 to 1e2), 159 rows each: worst relative difference
1.2e-9, most under 1e-14. Under a window (18 cells, W = 12 and 25, with and without decay,
messy weights): within 1.5e-13 of the reference over the rows of age under W.

One thing the comparison found in the design, not the build: `τ`'s test `v_i > 0` is a step. A
class of one row has variance exactly 0 in the build (its means are compensated), so `F` is
empty and τ = 1; my first reference left 1e-32 there and differed by a factor 1.7. The build is
right; the Rust oracle in `predictive_tests.rs` filters at `v > 1e-14` where the code tests
`v > 0.0`, which is not the same definition.

## 2. The corner: a defect of the design's prior on the size, curable in one function

The builder's question: equal shares, variances 0.1, 1 and 10, half-life 20, 1 to 3 features,
settled, 0.3 to 0.6 rows in 100 fewer right than 2.2.0, for good. I reproduced it (4 streams of
3,200 rows, rows 200 on; `work/corner.py`, `corner2.py`) and took the predictive apart:

| full, k = 2 | log loss | right | tight class | middle | wide |
|---|---|---|---|---|---|
| true probabilities | 0.4015 | 0.8406 | 0.957 | 0.781 | 0.784 |
| 2.2.0 | 0.4716 | 0.8179 | 0.918 | 0.736 | 0.800 |
| built | 0.4695 | 0.8166 | 0.985 | 0.706 | 0.758 |
| built, with the true size for τ | 0.4402 | 0.8252 | 0.952 | 0.756 | 0.768 |
| built, τ = the class's own size, no prior on it | 0.4432 | 0.8240 | 0.951 | 0.754 | 0.766 |
| built, plus the mean's prior row (second draft) | 0.4663 | 0.8170 | 0.987 | 0.695 | 0.768 |
| built, the size's prior on its log (below) | 0.4453 | 0.8239 | 0.968 | 0.741 | 0.762 |
| the class's own rows alone, no pooled prior | 0.4498 | 0.8216 | 0.948 | 0.750 | 0.766 |
| τ = 1 (the design before change 3) | 0.6038 | 0.7570 | 0.975 | 0.591 | 0.704 |

The other four cells read the same way (right: 2.2.0 / built / log prior):
`diag` k=1 0.6943 / 0.6892 / 0.6939; `diag` k=2 0.8227 / 0.8214 / 0.8265;
`full` k=3 0.8712 / 0.8668 / 0.8799; `diag` k=3 0.8857 / 0.8801 / 0.8882.
Log loss, same order: 0.7030 / 0.7067 / 0.6942; 0.4537 / 0.4560 / 0.4385;
0.3558 / 0.3437 / 0.3094; 0.3063 / 0.3129 / 0.2916.

So:

- **It is not the price of the right predictive.** With the size known, or with the class's own
  size and no prior on it, the predictive beats 2.2.0 on both measures in every cell.
- **It is not the pooled prior of `k + 2` rows.** With the right size that prior helps (0.4402
  against 0.4498 without it at k = 2; 0.3010 against 0.3182 at k = 3).
- **It is the form of τ.** `τ_c = (n_c t_c + 3)/(n_c + 2)` puts the size's 3 prior rows on the
  size itself, which adds 3 rows of the *pool's* scatter. No class can then be found tighter
  than `3/(n_c + 2)` of the pool however tight its rows are. At a half-life of 20 a class of
  three has `n_c` near 19, so the floor is 0.14 of the pooled variance, and the tight class
  (0.027 of it) is given a centre 6 times too wide and a matrix twice too wide (0.21 against
  0.1 at k = 2). It then takes the middle class's rows: the tight class's recall rises to
  0.985 and the middle's falls from 0.74 to 0.71. Variances of 0.5, 1 and 2 never meet the
  floor, which is why the builder found them level.
- **The mean's prior row does not cure it** (0.8170 against 0.8166, and no better in any cell);
  on top of the cure it adds nothing (k = 2 `full`: 0.8235 against 0.8253 without).

**The cure.** A size is a scale; its prior belongs on its log, where "3 rows" means the same
whether the class is 30 times tighter or 30 times wider than the pool. Per feature, the log size
`u` of a class has the likelihood `−((n_c − 1)/2) u − n_c t_c e^{−u}/2` from its own scatter
and a normal prior at 0 holding 3 rows' information (a row's Fisher information on a log
variance is 1/2), `−(3/4) u²`. Its mode solves

    n_c t_c e^{−u} − (n_c − 1) − 3u = 0,        τ_c = e^{u}

one root (the left side falls in `u`), found by Newton on a scalar. It is 1 at one row, tends to
the class's own size as rows come, shrinks to `e^{−(n_c − 1)/3}` (not 0) where a class's rows
are identical, and has no floor set by the pool. It costs a few `exp` a class a row, no state
and no matrix. (Its last bit differs by platform as any `exp` does; the output is continuous in
it. A stop by comparison should be a fixed number of steps.)

Measured against the built form (`work/tau*.py`, `early.py`; log loss / right):

| stream, half-life 20, settled | 2.2.0 | built | log prior |
|---|---|---|---|
| 0.1/1/10, `full` k=6 | 0.292 / 0.915 | 0.175 / 0.933 | 0.131 / 0.953 |
| 0.1/1/10, ρ = 0.3, `full` k=12 | 1.350 / 0.818 | 0.265 / 0.892 | 0.127 / 0.954 |
| 0.1/1/10, ρ = 0.3, `diag` k=12 | 0.149 / 0.966 | 0.161 / 0.956 | 0.111 / 0.969 |
| one covariance, `full` k=6 | 0.952 / 0.693 | 0.6251 / 0.7200 | 0.6252 / 0.7200 |
| 0.5/1/2, `full` k=12 | 1.696 / 0.751 | 0.3700 / 0.8538 | 0.3696 / 0.8548 |
| 3% class, 0.1/1/10, `diag` k=12 | 0.235 / 0.989 | 0.0115 / 0.9978 | 0.0124 / 0.9978 |
| lognormal, `full` k=12 | 3.986 / 0.545 | 1.2456 / 0.5753 | 1.2522 / 0.5753 |
| t of 3 degrees, `diag` k=12 | 1.768 / 0.734 | 1.3862 / 0.7323 | 1.3870 / 0.7325 |

Note the third row: under `diag` at 12 correlated features the built form is behind 2.2.0 on
*both* measures, so the corner is wider than "1 to 3 features". First 50 rows, no decay and
half-life 20: equal to the built form within 0.002 where the classes are alike; lower where they
are not (`full` k=2: 0.661 against 0.690); and where every row comes twice, so a class's first
rows are identical, equal or lower (1.104 against 1.105; the closed form `t^((n−1)/(n+2))`
I tried first fails there, 1.228). What it costs: 0.003 to 0.007 of log loss on lognormal
features, where a class's size is a noisy estimate.

Limits of this measurement: it is my Python reference (which equals the build to 1e-9 in the
built form), 3 to 12 streams a cell, not a build; not tried under a window, `shrinkage`, or after
a wild value.

## 3. Better and worse against 2.2.0 and the truth, as built

Sweep: 2, 3, 6 classes; even and one class at 3%; 2, 6, 20 features; one covariance (ρ = 0.3)
and differing ones; half-life none, 100, 20; three shapes; 6 streams of 2,000 rows a cell;
1,296 cell-ranges, 3.86 million rows. Then tight classes, a wild value, units, a late and a
leaving class, drift, heavy tails, constant and one-hot features.

**Better.** Log loss was never higher than 2.2.0's by more than 0.0003 in the sweep. Rows that
gave the class that occurred under 1e-6: 64,578 before, 4,313 now (what is left is `diag` on
correlated features). Exact zeros for the class that occurred at a late or returning class: 97
before, 0 now. Accuracy up by more than 0.3 of a point in 191 of 648 settled cell-ranges. No
NaN, no failed factorization anywhere, constant and near-constant features included.

**Worse** (each beside 2.2.0; every one is also below the truth):

| regime | what | by how much |
|---|---|---|
| unequal spreads (0.1/1/10), half-life 20, to 3 features, and `diag` to 12 | right; `diag` log loss | 0.1 to 0.6 pt to 3 features, 1.0 pt under `diag` at 12; +0.002 to +0.012. Section 2 cures it |
| `diag`, 20 correlated features, 2 classes, one at 3%, half-life 20 | right | 92.1% against 95.3% (always naming the common class: 97%); log loss 0.44 against 0.65, better |
| the rows after one wild value (1e4 or 1e6 in one feature), `full` and `diag` | right | 2 to 5 pt lower until it fades (0.513 against 0.548), log loss far better (1.1 to 1.3 against 1.9 to 3.5). A value of 100 at half-life 100: log loss +0.009, right 0.560 against 0.598 over the next 200 rows |
| the outlying row itself | where it goes | a row 10 sd out in one feature is given to the class with the fewest rows: 0.9999 for a class at 3% (2.2.0 gave the common class 1 and the rare one 1e-285). `tied` stays bounded |
| heavy tails (t of 3 degrees, lognormal), half-life 20 | right | 0.4 to 1.3 pt lower in several cells; log loss lower in every cell |
| features times 1e-3, `tied`, rows 0 to 50 | log loss | 1.150 against 1.113; both useless while the raw ridge swamps (see 5) |
| other settled cells at half-life 20 | right | 0.3 to 0.7 pt lower in 11 of 648 |

The wild value's mechanism is the design's: one class's wild row widens the pooled matrix, and
through the prior every class. 2.2.0 kept it to the one class. The outlier's is the t's: the
fewest rows give the heaviest tails. Both are what the model says and belong in the docs.

## 4. The cost

Wall time a row, arm64, `dev-wheel`, least of 5, 2.2.0's path against the new (the Callgrind
2.63 is x86 and I did not reproduce it as such):

| | every row labelled | 1 row in 20 labelled |
|---|---|---|
| `full` k=2, C=2 | ×1.47 | |
| `full` k=5, C=3 | ×1.72 | |
| `full` k=20, C=3 | ×1.94 (2.1 to 4.0 µs) | ×2.60 |
| `full` k=20, C=8 | ×2.38 | ×2.76 |
| `full` k=50, C=3 | ×2.50 | ×4.32 |
| `full` k=50, C=10 | ×3.65 (16 to 57 µs) | ×4.41 |
| `tied` | ×1.02 to 1.14 | |
| `diag` | ×1.3 to 2.7 | |

So "2 to 3 times at 20 features" is fair for that case and understates wide or mostly
unlabelled streams, where it is 4 times.

**Is the factorization needed at every row?** At every row that learns, yes: there is no exact
update of the factor. One labelled row changes every class's matrix by a reweighting of its own
part against the pooled one (`n_c`, `N`, `τ_c` all move), by a diagonal change of full rank
(`h diag M`, the ridges fading) and by the pooled rank-one; the sum has full rank, for every
class. It is not needed at a row that leaves the state's bits as they were: a row of weight 0,
always, and a row without a label where nothing decays. There the factors of the last learned
row are exactly what a loaded state would form, and keeping them would bring those rows back to
2.2.0's cost. Under decay the builder's reason holds (the shares' last bits move), and a saving
there needs either the factor's inputs kept free of the decay, which is a layout change, or a
stated bound in place of bit identity. That is a task, not a blocker, and the rule on what is
left out for its cost asks for it in PLAN; the branch adds none.

## 5. Rules

- **Rule 2**: a prediction is a function of the sums before the row's update; confirmed by the
  reference, which sees only earlier rows.
- **Rule 3, chunks**: not run at the bank. At the core a prediction reads no cache and no
  buffer that outlives the call, so it cannot depend on the chunking; `restore(state())` at
  every row of every harness check gave the same predictions and the same state bytes (0
  differences).
- **Rule 5**: section 7.
- **Rule 8**: `n_c` is Kish's size of the class's own rows, decayed and windowed as the sums
  are; `weight_sum` and `min_weight` are untouched.
- **Rule 9**: rows of weight 0 are in the 12-cell check; they are predicted and move nothing.
- **Row counts**: none. `PRIOR_DF_OVER_K = 2` and `PRIOR_NU = 3` are a prior's size (the fewest
  degrees at which the prior's own predictive has a variance), and nothing switches at a row.
- **A wild row**: values of 1e160 and beyond withhold that row only (both builds), with no NaN
  after it. Smaller ones: section 3.
- **Features times 1e-3**: not fixed and not made materially worse. The raw ridge still swamps
  both builds (log loss 1.14 and 1.11 against the shares' 1.10 and the truth's 0.75 through row
  2,000 with no decay); at a half-life of 20 it fades after about 200 rows and the new form is
  then better (0.93 against 1.29 to 1.38). Mixed units and times 1e3: better everywhere.
- `diag` keeps `Q` as one double: a class absent for about 10,700 rows at a half-life of 20
  loses it to underflow and its size drops to 1 in one step. Minor; `full` and `tied` scale it.

## 6. Tests

Run by me at afbeb3863: `ewclass` unit tests (72 pass), `ewclass_first_rows` (3 pass), hmm's
`a_uniform_chain_is_the_classifier` (passes), `state_fixtures` and `golden` (fail as the
builder lists, section 7). Not run: any Python test, `rheon-polars`.

- **`a_tight_class_is_not_swamped_by_the_others`.** At adbe77282 it claimed "right as often
  and the log loss lower" and **failed** when I ran it (`diag` k=2: loss 5409.95 against
  5383.50, right 9,643 against 9,683), having been committed unrun. At afbeb3863 it asserts
  within 1 row in 100 and 0.01 of log loss a row, says so in its comment, adds k = 6, and
  passes. That is honest, and it is a test of a defect's size. With section 2's cure it should
  go back to the strict claim, which then holds in every cell I measured but `diag` at k = 1,
  where right is level (0.6939 against 0.6943).
- About 12 unit tests in `ewclass.rs` and hmm's test moved to a `plug_in(cfg)` helper: each
  tests a property of the plug-in Gaussians (scikit-learn's equivalences, the factor cache, the
  large-prior limit, NaN scores withheld). Justified; they still guard `reg_param`'s path.
- Python oracles against scikit-learn moved to `reg_param=0.0`: justified, that is what
  scikit-learn computes. Shrinkage oracles moved to `tests/ew_class_reference.py` (scipy).
- The unseen-class test now asserts the share `(1/3)/(N + 1)`: the new definition.
- The weight-scale test uses 1e-100 where it used 1e-200 for `diag`: `diag`'s `Q` is one
  double and 1e-400 is not; 1e-100 is `WEIGHT_FLOOR`. Justified, and the bullet above is why.
- **Gaps.** No oracle test of the predictive path under `window_size` (the old window oracles
  now run the plug-in path; my check of it passes). No test of the predictive path on a wild
  or non-finite row (it withholds, by my run). The Rust oracle's `v > 1e-14` (section 1).

## 7. Saved 2.2.0 states

- The diff of `ewclass.rs` outside tests is docs and one arm in `score`; no serde, layout or
  learning change; `SCHEMA_VERSION` is as it was.
- Regenerating the fixtures in my worktree (then restored): all 10 Gaussian `ew_class`
  fixtures keep their **state bytes** and move only the continuation's numbers; the six under
  `reg_param`, `var_smoothing` or a discrete likelihood do not move at all;
  `online_bagging_leveraging_me` moves in its state bytes too, as EXCEPTION.md says (it learns
  from its members' predictions). `golden`: `ew_class`, `ew_class_windowed`, bagging and
  boosting fail, as listed.
- How far a saved model moves, the same sums scored both ways (`work/flips.py`, 4 streams of
  3,000 rows, spreads 0.5/1/2; median of the largest change among the classes, and how often
  the class named changes):

| settled (rows 1000 on) | `full` | `tied` | `diag` |
|---|---|---|---|
| k=3, no decay | 0.001, 0.3% | 0.001, 0.0% | 0.001, 0.1% |
| k=3, half-life 100 | 0.011, 1.4% | 0.004, 0.1% | 0.005, 0.6% |
| k=3, half-life 20 | 0.055, 7.1% | 0.021, 1.6% | 0.027, 3.8% |
| k=12, no decay | 0.009, 1.2% | 0.001, 0.0% | 0.000, 0.1% |
| k=12, half-life 100 | 0.062, 9.1% | 0.006, 0.8% | 0.001, 0.9% |
| k=12, half-life 20 | 0.315, 38.1% | 0.054, 7.1% | 0.007, 4.9% |
| 6 classes, k=6, half-life 20 | 0.318, 37.1% | 0.056, 5.0% | 0.070, 12.3% |

  Rows 20 to 80: 0.02 to 0.47, the class changing on 0.4% to 48% of rows. Single rows move by
  up to 1.00 in every regime with decay.
- **The draft exception's truth.** Its statements of what loads, what continues and what
  restarts are true by everything I could check at the core. Its medians (0.05, 0.03, 0.02
  from row 80) are a mix over its specs and consistent with the table; they hide the spread.
  The owner should hear the largest regime: at a half-life of 20 with 12 features under `full`,
  the class named changes on a third of the rows and the probability by a median of 0.3. That
  is also where 2.2.0 was worst (on those streams log loss 1.70 and right 0.75, against 0.37
  and 0.85 now). "The new
  probabilities have the lower log loss in every cell of that table" I did not check on its
  table; on mine it is not true of every cell (section 3). "`reg_param=0.0` brings the old
  numbers back" is true of a model fitted anew with it (to 0 for `full` and `diag`, 2.3e-15
  for `tied`). Whether a *saved* model can be moved to it I did not check, and a model under
  `shrinkage` cannot take `reg_param`. The alternative it names, old numbers for old states,
  is real, needs a mark in the state and so a schema and a loader, and under rule 5's tier (c)
  is the owner's choice. I would switch: the old numbers are the fault.

## 8. Required before merge

1. **τ on the log of the size** (section 2). Failing input: three classes of equal shares,
   variances 0.1, 1 and 10, no correlation, half-life 20, `full`, 2 features, rows 200 on:
   0.8166 right and 0.4695 log loss, against 2.2.0's 0.8179 and 0.4716 and against 0.8239 and
   0.4453 with the cure. Also `diag`, 12 features, ρ = 0.3: 0.956 and 0.161, behind 2.2.0's
   0.966 and 0.149 on both. Then the tight-class test back to its strict claim, a test where a
   class's first rows are identical, and the oracles' τ.
2. **The CHANGELOG's "level with the Gaussians or better, but in one corner" is not true of
   the class named.** Failing inputs: `diag`, 20 features at ρ = 0.3, two classes with one at
   3%, half-life 20 (92.1% against 95.3%); one value of 1e4 in one feature at row 800, 3
   features, `full` (0.513 against 0.548 over the rows after). Name both, and that a far row
   goes to the class with the fewest rows.
3. **An oracle test of the default path under `window_size`**, and one of a wild row.
4. EXCEPTION.md's owner text: the cost at 50 features and on unlabelled rows (4 times), and the
   largest move (above). A PLAN task for the factors kept over rows that teach nothing.

## 9. Not checked

Any Python or bank-level run (chunks at the bank, real 2.2.0 bank files, the 1,232 states, the
ensembles); the Callgrind figure and x86; `shrinkage` and `priors` under the new path beyond
reading; the cure as a build; real data; mutants. One 1-second rebuild of my harness ran at a
load of 19, above the limit I was given.
