# REVIEW M20: `hoeffding_tree_regressor`, `hoeffding_tree_classifier`, `random_cut_forest`, `half_space_trees`, `isotonic`

Code read at `rheon/main` 3d174eac1, every line: `crates/rheon-core/src/hoeffding_tree_regressor.rs` with `qo.rs`
and `tests.rs`; `hoeffding_tree_classifier.rs` with `observer.rs` and `tests.rs`; `rcf.rs`; `hst.rs`; `isotonic.rs`
with `fit.rs` (its `tests.rs` by name, and the bodies a finding turns on); `model.rs`'s `refused_step`, `usable`,
`predict_with`; `clock_span.rs`'s `HeldCap` and the cap constants; the wiring (`rheon-polars/src/spec/tree.rs` and
`spec/anomaly.rs` whole, `stream/any_model.rs`'s waits, `bank.rs` where it refuses a `random_cut_forest` weight and
where it stops a run past a state cap); `python/rheon/_spec_tree.py`, `_spec_anomaly.py`, `_spec_isotonic.py` whole;
the Python tests by name and the harnesses and departures by body (`tests/test_hoeffding_tree_classifier.py`,
`test_hoeffding_tree_regressor.py`, `test_random_cut_forest.py`, `test_half_space_trees.py`, `test_isotonic.py`);
the fixture cases and the list of forms (`tests/cases/mod.rs`, `tests/state_fixtures.rs`); MODELS, OUTPUTS,
FEATURES, CHANGELOG, `docs/records/HOEFFDING-TREES-DESIGN.md`, `ISOTONIC-DESIGN.md`. No build was run on purpose.
Numbers marked *port* come from Python ports of the split and cap paths, read from the source, and numbers marked
*reference* from the repo's own longhand test references exec'd from the commit's text; river 0.26.1, scikit-learn
1.9.1 and scipy 1.18.1 are the libraries. Every script and its `.out` is in `.claude/coord/584/M20-evidence/`
(run with `uv run --no-sync python -I` from the repo root). Findings marked *by reading* were traced and not run.

## Verdict

`isotonic` is sound: the PAVA is scipy's line for line, the pooling and the read are scikit-learn's, the decay's
origin, the windows, `n_eff` and the cap each do what the docstring says, and the tests hold it to scikit-learn on
seven forms. `half_space_trees` is river's algorithm transcribed correctly, and `random_cut_forest`'s insertion,
deletion and CoDisp are the paper's (a closed-form expectation agrees on the reference). The two Hoeffding trees are
where the defects are, and they are in the split decision, not the arithmetic. The classifier turns "no feature
could be scored" into "the null split won" and deactivates the leaf for good: a leaf the memory cap reactivates is
killed on its first row (8 to 10 of 12 to 15 leaves in the port, on the unit test's own stream), and a root whose
features are constant for the first `grace_period` rows never learns again, where river grows a tree on the same
stream. The same permanence makes `max_share_to_split = 0.99` kill the root of a rare-class stream with
probability 0.73 at 0.5% positives (river: 0 of 60). Under `"gini"` the null split's merit of 0 is not the merit
of not splitting, so pre-pruning does nothing. The regressor has no test of whether any split is better than
none: `merit_preprune` changes no prediction (identical on nine reference streams) and a tree on pure noise
splits at its first attempt. Both trees take the Hoeffding bound's `n` from weight their observers never saw.
None of this is caught, because the river parity tests run with `merit_preprune=False` and
`max_share_to_split=1.0`, the two defaults the defects sit behind. The two detectors have no quantitative oracle
for their headline claims: `random_cut_forest`'s scores are held only to an ordering, and "matches river to the
bit on shared trees" has no test.

## Findings

### M20-1 (BUG) A classifier leaf the memory cap reactivates is deactivated for good on its first learned row
`crates/rheon-core/src/hoeffding_tree_classifier.rs:794-800` (reactivation), `:1060-1066`, `:840-843`, `:859`,
`:864-869`.

`enforce_cap` reactivates a capped leaf with `active = true; capped = false; obs = None` and leaves
`last_split_attempt` where it was. The leaf kept adding to `counts` while capped, so on its first learned row
`total - last_split_attempt >= grace_period` already holds and `attempt_split` runs with observers that hold one
row. Every feature then has `min == max`, `best_candidate` returns `None`, and each is pushed as `(-inf, None)`.
With `merit_preprune` (the default) the list sorts to `[-inf, ..., 0.0 (null)]`, `best - second = inf > eps`, the
popped best is the null split, and the leaf goes `active = false, capped = false`: out of `enforce_cap`'s
eligible set for ever. Without `merit_preprune` the same happens once `eps < tau` (`NaN > eps` is false, the
tie-break is true), and with one feature at once (`len < 2` is "split").

Scenario (*port*, `clf_cap_reactivation.py`): the Rust unit test's own capped stream (`k = 5`, 2 classes,
`max_state_bytes = 1500`, `grace_period = 30`, `tau = 0.1`), 20,000 rows, three seeds: 15, 12 and 12 leaves, of
which 10, 8 and 10 are dead for good; 9, 8 and 10 of those were killed at their first attempt after a
reactivation, each with observer weight 1.0. One leaf stays active. The docstring's "reactivate with fresh
observers if their promise ranks back in" describes a leaf that is in fact removed.

First principles: a reactivated leaf has no evidence yet, so it must gather a grace period before it is tested;
and a feature with no candidate is no evidence that not splitting is better (M20-2). Fix: set
`last_split_attempt = total()` when `enforce_cap` reactivates a leaf, and apply M20-2's fix. The regressor is not
affected: its `best_m > 0.0` clause stops there (`hoeffding_tree_regressor.rs:491`).

### M20-2 (BUG) "No feature could be scored" is read as "the null split won", and the leaf is deactivated for good
`hoeffding_tree_classifier.rs:840-843`, `:847-860`, `:864-869`.

A feature whose observers hold one distinct value (`hi <= lo`), or whose every candidate fails
`min_branch_fraction`, enters the list at `-inf`. When that is every feature, the null split at `0.0` beats
`-inf` by more than any `eps` and the leaf is permanently deactivated at its first attempt, with 200 rows of
evidence about nothing.

Scenario (*port* and river, `clf_checks.py` (a)): the defaults, one feature (or two); the first 200 labelled rows
carry a constant feature (a window's warm-up filled with 0.0, a daily value joined onto intraday rows) and mixed
labels; then 20,000 rows of a perfectly separable signal. The root is deactivated at row 200
(`deactivated_null_won`) and the tree is one leaf at the end, predicting the class shares. river 0.26.1 with its
defaults on the same stream: 3 leaves, none inactive.

First principles: the null split wins when every feature was scored and none beat it by `eps`; a feature that
could not be scored says nothing either way. Fix: leave unscored features out of the list, and when no feature
was scored return `false` (try again after the next grace period) without deactivating. See M20-3 for whether
deactivation should be permanent at all.

### M20-3 (PRINCIPLE) Permanent deactivation at `max_share_to_split` kills the root of a rare-class stream
`hoeffding_tree_classifier.rs:823-828`; the decision is `docs/records/HOEFFDING-TREES-DESIGN.md` §2.3 ("Permanent
deactivation").

At an attempt with at least two classes seen and a majority share above 0.99, the leaf is deactivated and can
never be tested again. A share at one attempt says nothing about the rows to come, and a rare class is exactly
the case where the share is high and a split is needed.

Scenario (exact by dynamic programming over attempts with scipy's binomial, `clf_checks.py` (d)): the defaults,
positives at rate p. P(root deactivated for good before it ever reaches a split test) = 0.982 at p = 0.001, 0.729
at 0.005, 0.385 at 0.01, 0.079 at 0.02. *Port*: 200 streams of a perfectly separable 0.5% class (`x0 > 2.576`),
`split_criterion="hellinger"` (the criterion river documents for imbalanced data), defaults otherwise: the root is dead
in 140 of 200. river 0.26.1 with its defaults on the same streams (`river_rare.py`): 0 of 60, because river's
`_enforce_size_limit` reactivates the leaf in the same call that deactivated it, so in effect it skips the attempt.

First principles: the memory cap already bounds what an idle leaf's observers cost, and the cap manager already
ranks leaves by promise, so permanence buys only the CPU of a later attempt and costs the model. The better
answer is river's effective one: on a share above `max_share_to_split`, or a null split that truly won, skip the
attempt (`last_split_attempt = total`) and keep the leaf eligible. If a "stop for good" is wanted it should be
the cap's ranking that takes the observers, since that is reversible. This reverses the record's departure 3, and
`tests/test_hoeffding_tree_classifier.py::test_deactivated_leaf_is_not_reactivated_by_later_splits` (which checks
only tail accuracy) would need to assert the new rule.

### M20-4 (BUG) Under `split_criterion="gini"` the null split's merit is not 0, so `merit_preprune` does nothing
`hoeffding_tree_classifier.rs:830-833`; `hoeffding_tree_classifier/observer.rs:181`.

The Gini merit is river's `1 - (weighted child impurity)`, not a reduction: any binary split of two classes
scores at least 0.5. The null split is entered at `0.0`, which under this merit is the score of nothing; the
merit of not splitting is `1 - gini(parent)`. So the null never competes.

Scenario (*port*, `clf_checks.py` (b)): one feature, labels independent of it, `"gini"`, defaults otherwise. At
the first attempt (n = 200) best = 0.504, null = 0, `eps = sqrt(ln(1e7) / 400) = 0.2007`: the leaf splits on
noise at row 200 and holds 11 leaves after 3,000 rows. The same stream under `"info_gain"` does not split in
3,000 rows. The Python docstring promises the opposite for every criterion (`_spec_tree.py:149-152`), and the
enum's doc comment calls the merit an "impurity reduction" (`hoeffding_tree_classifier.rs:80`).

Fix: make the merit the reduction it is documented as, `gini(counts) - weighted child impurity` (the null is then
0 and differences between features are unchanged), or enter the null at `1 - gini(counts)`.

### M20-5 (PRINCIPLE) The regressor never tests whether any split beats none; `merit_preprune` changes nothing
`hoeffding_tree_regressor.rs:464-467`, `:485-492`; `_spec_tree.py:339-341`.

The split rule is FIMT-DD's ratio test, `VR(second) / VR(best) < 1 - eps`, which chooses between features. A null
split of merit 0 has ratio 0, which passes whenever `eps < 1`, and `best_m > 0.0` is already required, so the
null split can only matter when `eps >= 1` (n of 8 or less at the default `delta`). With one usable feature there is
no runner-up and the leaf splits on any positive variance reduction at its first attempt.

Scenario (*reference*, `reg_preprune_noop.py`, the class the Python test holds rheon to bit parity with): pure
noise, `y ~ N(0, 1)` independent of 1, 2 or 5 uniform features, the defaults, 20,000 rows, three seeds each. With
`merit_preprune` True and False the predictions are identical on all nine streams. The first split is at row 200
on eight of nine and 400 on the ninth; the trees end at 11 to 17, 39 to 51 and 64 to 67 leaves; the tail MSE is
above the running mean's on all nine (for example 1.0243 against 1.0149). The docstring says the null candidate
is included "so pure-noise leaves do not split on a tie".

First principles: this is the case CLAUDE.md's rule names (guard by the condition, as `garch` waits on a
likelihood-ratio test against the null model). The condition here is "the two sides' means differ", and the
statistic is in the observers already: `F = (W_l W_r / W)(mean_l - mean_r)^2 / ((S_l + S_r) / (W - 2))`, exact
for a fixed threshold at any sample size, held to `delta` over the number of candidates scored (Bonferroni).
Split only when the best candidate passes it; keep the ratio test to choose the feature. Then `grace_period` is
a cadence and not the row count that decides the first split, and `merit_preprune` either means this test or is
removed. Until then the docstring's claim should go.

### M20-6 (PRINCIPLE) The tie-break splits when the runner-up is the null split, so a noise leaf splits once `eps < tau`
`hoeffding_tree_classifier.rs:859`; `_spec_tree.py:149-152`.

`(best - second) > eps || eps < tau` treats the null like any feature. A tie between two features is a reason to
take either. A tie between the best feature and not splitting is the absence of evidence for the split, and the
two choices are not symmetric: a split cannot be undone and takes state, and waiting loses nothing.

Scenario (*port*, `clf_checks.py` (c)): one noise feature, the defaults. `eps < tau` first at n > 3,223.6; the
root splits at n = 3,400 on all three seeds, and the children go on to split or die the same way (8, 3 and 10
leaves after 30,000 rows). The docstring says the null candidate is there "so a single uninformative feature
cannot trigger a spurious split once the Hoeffding bound drops below `tau`", which is the reverse of the code;
the design record's wording ("while `eps >= tau`") and the Python test's (`n = 1000`, chosen so `eps` stays above
`tau`) are the accurate ones.

Fix: when the runner-up is the null split, split only on `best - 0 > eps`; apply `eps < tau` only between two
scored features. This is the EFDT rule for the null (Manapragada, Webb and Salehi 2018).

### M20-7 (PRINCIPLE) Both trees take `n` in the Hoeffding bound, and the classifier its parent entropy, from weight the observers never saw
Classifier: `hoeffding_tree_classifier.rs:726-727` (`&leaf.counts` as the parent), `:858` (`tot`). Regressor:
`hoeffding_tree_regressor.rs:488` (`pre.n`) against `qo.rs:258,271` (`pre_obs`).

A child starts with the split's estimated statistics and fresh observers; a reactivated leaf starts with all its
weight and fresh observers. The candidate merits are computed from the observers alone, but `eps` uses the
leaf's whole weight, and the classifier's parent entropy is of inherited plus observed counts while the
children's are of observed counts only. The regressor fixed the second half (its `pre_obs`); neither fixed the
first.

Scenario (`clf_checks.py` (e), arithmetic): a child that inherited `[9500, 500]` (a Gaussian-CDF estimate) and
then observed 200 rows at `[120, 80]`. `eps = 0.028` on n = 10,200, below `tau`, where the 200 rows the merit
comes from give 0.201. A feature worth 0.256 bits on those rows scores -0.400 as coded, the null "wins" on the
tie-break, and the leaf is deactivated for good. In the other direction (inherited more mixed than observed)
every feature gains the same positive offset and a one-feature leaf splits on noise. For the regressor, a child
that inherits more than about 3,000 of weight has `eps < tau` at its first attempt and splits on any positive
merit after one grace period.

Fix: compute `eps` from the observers' weight, and the classifier's parent entropy from the observers' own class
weights (the sum over one feature's per-class observers), as the regressor's merit already does.

### M20-8 (PRINCIPLE) The regressor's default `radius = 0.25` is in the feature's own units
`hoeffding_tree_regressor.rs:101`; `qo.rs:179-180`; `_spec_tree.py:328-331`.

`floor(x / 0.25)` puts a feature on the scale of a return in two buckets, and one on the scale of a price in
more than `max_slots`, where the first 32 buckets seen become the slots and the rest fold into the nearest.

Scenario (*reference*, `reg_radius_scale.py`): two features uniform on +-0.02, `y = 1[x0 > 0.01]` plus noise of
0.05, defaults. The tree ends with 5 leaves, every threshold on `x0` within 0.005 of 0, tail MAE 0.262; with
`radius = 0.0025` the MAE is 0.040, the noise floor. The docstring's "best suited to roughly unit-scale
features" is true, but the library's usual features (returns, spreads, prices) are not unit-scale and nothing
says so at the call.

First principles: the bucket width is a resolution relative to the feature's spread at the leaf. Take it from
the data: keep each feature's running `(n, mean, S)` at the leaf (24 bytes a feature) and bucket by
`radius * sd`, fixed at the leaf's first split attempt, or by the leaf's observed range over `max_slots`. If the
absolute default stays, the builder should say plainly that unscaled features need `radius` set, and a leaf
whose every feature holds fewer than 3 slots at an attempt is a condition worth a `ReadinessWarning`.

### M20-9 (PRINCIPLE) `half_space_trees`' default `limits = (0, 1)` gives one constant score on features outside it
`crates/rheon-polars/src/spec/anomaly.rs:77`; `_spec_anomaly.py:58-61`.

Scenario (river 0.26.1, whose build and score `hst.rs` transcribes; `rcf_hst_checks.py` (2)): four features
`N(0, 0.01)`, 30 outliers at -0.5, the defaults. After the first window every row scores exactly 0.0, outliers
included (one distinct value), because every row falls left of every split. With limits that cover the data the
normal rows average 0.148 and the outliers 0.998.

First principles: a default that is right only for inputs already scaled to `[0, 1]` and silently returns a
constant otherwise is not a default. Either require `limits` for every feature, or check the condition as the
rows go in: count the learned rows outside a feature's limits in each window (one counter a feature) and raise a
`ReadinessWarning` naming the feature when the share is material, as `isotonic` warns at half its cap.

### M20-10 (PRINCIPLE) Naive Bayes scores a class with no variance at density 1 for every feature
`hoeffding_tree_classifier.rs:570-576`, `:614-620`; `observer.rs:86-99`.

A class with one row in the leaf (or a constant feature) has `log_pdf = -inf`, which is skipped, so that class's
score is its log prior alone while the others add a log density per feature. The scores are then sums over
different numbers of terms.

Scenario (arithmetic): a leaf with 100 rows of class B (unit variance) and 1 row of class A, read at B's mean.
A scores `ln(1/101) = -4.62`; B scores `-0.01 - 0.919 k`. A wins for `k >= 6` features, with `p_A = 0.99` at
`k = 10`. Under `"naive_bayes"` it stays that way until A's second row; under `"adaptive"` it costs the rows
until the majority count overtakes. The outcome depends on the features' units (at variance `1e-4` the sign
flips). river does the same; that does not make it a likelihood.

Fix: for a row, score a feature only when every class with weight has a positive variance on it, and leave it
out of every class's sum otherwise. A `q` that overflows (`observer.rs:91-95`) should count as `-inf`, not be
skipped.

### M20-11 (PRINCIPLE) The Hellinger merit's range is `sqrt(2)`, the code uses 1, the docstring says `2 sqrt(2)`
`hoeffding_tree_classifier.rs:852-857`; `observer.rs:182-191`; `_spec_tree.py:121-122`; `docs/MODELS.md` (`R`
line of the classifier's update).

The merit is `sqrt(a^2 + b^2)` with `a, b` in `[-1, 1]`; a perfect split gives `sqrt(2)` (`clf_checks.py` (f)).
With `R = 1` the bound is `sqrt(2)` too small, which is `delta = 3.2e-4` where the user asked for `1e-7`. Use
`R = sqrt(2)`, and make the docstring and MODELS say so.

### M20-12 (TEST) `random_cut_forest`'s scores are held to no number
`tests/test_random_cut_forest.py:213-240`; `rcf.rs:161-205`; `docs/records/ORACLE-COVERAGE.md:406` (`[L]`).

The only comparison with the longhand reference is that five far outliers average more than 5 times the normal
rows, in each implementation separately. A cut dimension drawn uniformly, not in proportion to its span, or a
cut biased within its span, would pass every test. Two cases are missing.

- A closed form, in Rust where `cargo mutants` sees it: points `(0, 0)`, `(1, 0)`, then `(0, 3)`. The first cut
  isolates the third point with probability 3/4 (the box's `y` span is 3 of 4), so
  `E[CoDisp] = 3/4 * 2 + 1/4 * 1 = 1.75`. The repo's reference gives 1.7543 over 20,000 trees, s.e. 0.0031
  (`rcf_hst_checks.py` (1)). A forest of 4,000 trees has s.e. 0.007. A second configuration with unequal spans in
  three dimensions pins the proportional draw.
- A third-party one: the `rrcf` package (MIT) builds the same tree distribution (the paper's theorem that
  insertion preserves it), so the forest mean CoDisp of fixed probes against a fixed point set must agree with
  rheon's within Monte Carlo error. That is the oracle the rule asks for where a library computes the quantity.

### M20-13 (TEST) "Matches river's `HalfSpaceTrees` to the bit on shared trees" has no test
`CHANGELOG.md:705`; `docs/MODELS.md:7129-7130`; `hst.rs:219` (`build_trees_from`, called only by `build_trees`).

The Python tests compare ROC-AUC and bounds, since Philox and Mersenne Twister draw different trees. The hook
that takes a uniform source exists and nothing uses it. Missing: a test that gives both the same uniforms.
numpy's `Philox` is Philox4x64-10, so a Python test can reproduce rheon's stream from the documented key and
counter, hand river's `make_padded_tree` an `rng` whose `choices` and `uniform` read it, and compare scores to
the bit; or a Rust test feeds `build_trees_from` a fixed sequence and holds splits and scores to values river
produced from the same sequence.

### M20-14 (TEST) The trees' split decisions are tested on neither side of any threshold, and the defaults have no oracle
`hoeffding_tree_classifier/tests.rs`, `hoeffding_tree_regressor/tests.rs`;
`tests/test_hoeffding_tree_classifier.py:203-257` (the parity harness sets `merit_preprune=False,
max_share_to_split=1.0`).

Missing cases, each of which would have caught a finding above:
- a capped classifier whose reactivated leaf is still alive and splits later (M20-1);
- constant features over the first grace period, then a signal (M20-2);
- a rare class under the default `max_share_to_split` (M20-3), and the share exactly at and just past 0.99;
- one noise feature under `"gini"` with `merit_preprune` (M20-4), and under `"info_gain"` past n = 3,224 (M20-6);
- the regressor on pure noise, and `merit_preprune` True against False on a stream where they should differ
  (M20-5);
- in Rust, for `cargo mutants`: `best - second` just above and just below `eps`; `eps` on each side of `tau`;
  `lw / tot` at `min_branch_fraction`; `W_l` at `min_child_weight`; the QO fold's tie `d_lo == d_hi`; a slot
  count at and one past `max_slots`.
The regressor's "exact parity" is against a longhand reference in the test file that repeats the code's
decision rule, so it shares M20-5 and M20-7 with it; the river comparison is a tail-MAE band.

### M20-15 (TEST) `isotonic`: the rows a decay drops, and near-ties, have no case
`isotonic.rs:525-535`; `isotonic/tests.rs:319-352`; `docs/records/ISOTONIC-DESIGN.md:77-80`.

The decay test draws 9 levels of `x`, each refreshed, so no kept weight ever falls below `f64::MIN_POSITIVE` and
the removal at a rebase never runs; nothing holds a distinct `x` seen once to "kept just above, dropped just
below". The record says scikit-learn pools `x` within 1e-15 and rheon does not, and that "the tests draw `x`
that are equal or far apart": a test should pin the difference (`0.1 + 0.2` and `0.3` are one point to
scikit-learn 1.9.1, two here; checked).

### M20-16 (BUG, low) A regressor leaf created at `max_depth` is active and can take an observer slot from a leaf that uses it
`hoeffding_tree_regressor.rs:249-258`, `:505-507`, `:523`, `:432-438`. *By reading.*

`RegLeaf::new` sets `active = true` at any depth, and `enforce_cap` runs straight after the split with both
children eligible. Under a tight cap a child at `max_depth`, which will drop its observers on its first row,
can outrank a shallower leaf, whose observers (and the rows in them) are dropped to make room. The child can
also be marked `capped`, which keeps `any(capped)` true and the recheck running. Fix: `active = depth <
max_depth` at creation, as the Python reference in the test file already does
(`tests/test_hoeffding_tree_regressor.py:236-244`).

### M20-17 (PRINCIPLE, 552) The wide-regressor warning is a fixed feature count where the condition is computable
`_spec_tree.py:18-19`, `:455-464`.

It warns at 20 features under 1 MiB. The condition it stands for is how many leaves can hold observers at once,
`(cap / n_targets - struct) / (k (2 + 40 max_slots))`: 10 at `k = 20`, 5 at `k = 10, max_slots = 128` (no
warning), 4 at `k = 10` with five targets (no warning), 40 at `k = 20, max_slots = 8` (warns, and the message's
own remedy "lower max_slots" does not silence it). Compute the number, put it in the message, and warn on it.

### M20-18 (PRINCIPLE, 537) `half_space_trees`' default cap is 2 MiB where its default state is 82 KB
`hst.rs:50`; `_spec_anomaly.py:66-69`.

Every other model's default `max_state_bytes` is 256 KB; the default forest (10 trees of height 8) holds
`10 * 511 * 16 + 25 = 81,785` bytes. The larger default only lets a height of 12 pass without the user saying
so. Use the shared default; a taller forest then names its cap as any model does. (`state_bytes` also leaves
out the split arrays, 12 bytes an internal node, held in memory though not saved.)

### M20-19 (USER) `random_cut_forest`'s default forest holds 0.58 to 5.7 MB a group, under a default cap of 9 MiB
`rcf.rs:41-43`, `:73-93`.

The default (40 trees of 256 points) is `578,024` bytes at one feature, `1,075,688` at four and `5,720,552` at a
shingled width of 32, against 256 KB for every other model's default; 10,000 groups of four features are 10.8 GB.
The alternatives are a smaller default forest that fits 256 KB (16 trees of 256 at one feature, with a noisier
score), or the standard forest with its own larger default as built. Accuracy against memory, with no principle
that picks the point; CLAUDE.md asks that growth above the caps be raised, and I found no record that this
default was.

### M20-20 (DOC) What the docs say that the code does not
- `_spec_tree.py:149-152` and `:339-341`: the two `merit_preprune` claims (M20-4, M20-5, M20-6).
- `_spec_tree.py:121-122`: Hellinger's range (M20-11).
- `_spec_tree.py:153-154`, `:342-343` and `spec/tree.rs:51,85`: `max_depth` "(`>= 1`)"; 0 is accepted and tested
  (`test_max_depth_zero_never_splits`).
- `_spec_tree.py:111-114`, `:325-327`: `tau` "in `[0, 1]`"; any finite value from 0 up is accepted.
- `_spec_tree.py:336-338`: `min_child_weight` "finite and above 0"; the check and its message say at least 1.
- `CHANGELOG.md:701`: `min_samples_split = 5.0`, a name the same release renames to `min_child_weight` (`:198`).
- `CHANGELOG.md:702`: "rechecked every 1,000 learned rows"; it is `ceil(grace_period) * max(1, active leaves)`.
- `CHANGELOG.md:706`: "uniform cut dimension selection over bounding-box spans"; the dimension is drawn in
  proportion to its span.
- `docs/MODELS.md:7109`: `r <= 0.1 r_root`; the code and the docstring stop at `r < 0.1 r_root`.
- `docs/MODELS.md:7158-7160` and `_spec_anomaly.py:289-291`: "evicts its oldest point ... and inserts `x`"; the
  order is insert, score, then evict, as the same pages' notes say.
- `docs/OUTPUTS.md:889` and `_spec_anomaly.py:247-249`: the score is "unbounded above"; it is at most
  `tree_size`.
- `docs/OUTPUTS.md:756-758`: `hoeffding_tree_classifier`'s fields are null "on a row whose class covariance
  cannot be factorized", `ew_class`'s reason; the tree has no covariance.
- `_spec_anomaly.py` (`random_cut_forest`): say that every tree holds the same last `tree_size` rows, a sliding
  window with only the cuts differing; the paper's forest gives each tree its own reservoir sample, so a reader
  who knows it will assume a longer memory than 256 rows.
- `_spec_isotonic.py:35-37` and `docs/MODELS.md:53`: "scikit-learn's `IsotonicRegression` on the same rows"; add
  the one exception the record knows, that scikit-learn pools `x` within 1e-15 and rheon pools equal `x` only.
- `isotonic.rs:38-39`: "a kept weight that falls below the smallest normal double ... is no weight" holds without
  a window; under a window `fit.rs:113` drops only `w <= 0`, so a subnormal weight still pools with a rounded
  `y w`. Its knot stays between its neighbours' values, so no prediction is materially wrong; make the two
  paths agree (`wi < f64::MIN_POSITIVE`) or say so.
- `max_state_bytes` is called "packed" bytes for the two Hoeffding trees and "serialized" bytes for the two
  detectors. It is a count by formula;
  the saved msgpack is larger (a double is 9 bytes, a `NodeRef` carries its variant) and memory larger again.
  One sentence saying it is a nominal count would stop a reader sizing a disk from it.

## Checked and found sound

- `ceil_rows` (`hoeffding_tree_regressor.rs:277-289`): equals `ceil(x).max(1)` as a `u64` for fractions, exact
  integers, negatives, -0.0, the 4e18 switch, infinities and NaN, by reading; the cheap `is_multiple_of(grace)`
  pre-test is equivalent to the interval test, saturation included.
- Rule 2 in all five: the read precedes every update; `predict == step(w = 0)` by construction in `rcf` and
  `hst`, and through `read_ahead` in `isotonic`.
- Rule 3: no state depends on a chunk edge; `rows_learned`, `n_learned`, `counter` and the clock are state.
- Rule 8: `n_eff` is the weight before the row and before its decay in all five; `isotonic`'s is the window's
  after the trim and before `advance`; per-target weights gate `min_weight` in the regressor, the classifier
  (labelled weight) and `isotonic`.
- Rule 9: a weight below `f64::MIN_POSITIVE` (trees, `isotonic`) or not above 0 (`rcf`, `hst`) touches no count,
  observer, ring, shingle, Philox counter or window; a first row of weight 0 divides nothing. A negative weight
  is treated as 0.
- Rule 5: every restore validates its settings and its shape; the tree walks refuse cycles, shared nodes, depth
  past `max_depth`, bad feature indices, unsorted or over-long observers, `active && capped` and reserved bytes
  past the cap; `rcf`'s refuses bad links, counts, boxes, slots and FIFO accounting, and by reading no tampered
  box can make the insertion loop walk off a leaf; `hst` rebuilds its splits from the seed. No rule-5 exception
  names these models.
- `TargetVar` and `GaussianObs`: Welford updates and Chan's merge are right, with overflow clamped and never
  NaN; `variance_reduction` is river's.
- QO: bucket index saturates cleanly; the fold is to the nearest slot with ties to the lower; the scored
  partition is `{<= i-1} | {>= i}` with no subtraction; children get copies.
- `rcf`: the cut is uniform over the extended box's total span and always inside `[lo, hi)`; a leaf's cut always
  separates a distinct point; the three cases match the paper's `InsertPoint`; counts and boxes are right after
  insert, duplicate insert, forget, and forget of a duplicated leaf's representative; the read-only CoDisp
  equals insert-then-score term by term. The closed-form 1.75 holds on the reference.
- `hst`: `bisect_right` and the split draw are river's `choices` and `uniform`; the walk, the `0.1` stop, the
  normaliser and the pivot are river's; scaling every weight leaves the score.
- `isotonic`: `pava` is scipy's `_pava_pybind.cpp` line for line, the backward fill included; `pool_rows` is
  `_make_unique` in lexsort order; `interp` is `numpy.interp` with scikit-learn's bounds and its one-point case;
  the origin's move, the row and clock windows, the trim before the read, the cap's drop-bytes and the restore's
  refit continue to the bit by reading. The decayed fit keeps a stale knot wherever it does not break the order,
  which is the stated argmin, not a defect.
- 537: the trees' leaves and observers are bounded by `may_grow` and `enforce_cap` at every split and recheck;
  `rcf` and `hst` are sized by their settings and checked at the call; `isotonic`'s distinct `x` and clock-window
  rows are checked as rows go in, with the warning at half and the run stopped past the cap
  (`rheon-polars/src/bank.rs:1448`). `isotonic`'s `fixed_bytes` reads `size_of` of its own structs, as other
  models do: the cap's exact row then depends on the compiler's layout (for X3).
- 552: `grace_period` is a cadence (but see M20-5, where it becomes the row count that decides);
  `min_child_weight = 5` guards a child's variance and would be subsumed by M20-5's test; `nb_threshold` defaults
  to 0 with `"adaptive"` the condition-based default; `window_rows`, `tree_size` and `shingle_size` are the
  models' windows; the recheck cadence is a schedule.
- API names: `window_rows`, `window_size`, `closed` follow the library's use of Polars' words; `increasing`,
  `y_min`, `y_max`, `out_of_bounds` are scikit-learn's; the trees' are river's with the 2.x renames
  (`min_child_weight`, `"adaptive"`); `label` and `classes` are `ew_class`'s. No error message or docstring in
  the part cites the plan or a record.
- Wiring: `random_cut_forest` refuses a weight other than 0 or 1 naming the row; both detectors report
  `below_warm_rows` through `own_wait`; the trees refuse decay with the reason; the classifier's settings are
  validated through the core's `validate` with the spec's name.
