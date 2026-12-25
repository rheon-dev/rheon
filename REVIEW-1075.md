# Review of `refs/vm/fix-holt` (5e428e581): PLAN 1075, 1055, and the answers to the 1031 review

Reviewed 2026-12-25. Base: 5a755fcaf (merge base with `wave-2026-12-23-4`).
The wave moved twice while this was read (0537382eb, d19ec5bce, bd1a6324f);
every merge statement below is for **bd1a6324f**, by `git merge-tree`
(merged tree 182a82893). Read by git and by Python of my own. No cargo or
maturin command, no checkout changed, nothing pushed. Scratch beside this
file: `tip/`, `base/` (git archives), `p1034c.py`, `t1055_mse.py`,
`t1055_models.py`.

## Verdicts

| task | verdict |
| --- | --- |
| 1075 (lasso, ew_cov, ew_class, marginal) | **merge**, with M1 (one CHANGELOG sentence is wrong for `ew_cov`) |
| 1055 (log loss, calibration meat, metrics) | **merge**, with M2 (the wave's own metrics cure wins the conflict), M3 (`Moves:` lacks `fm`) and three wave tests in M5 |
| 1031 (dcc corner) | **merge**; the wave's dcc tests are to be run (M5, "to run") |
| 1032 (regression trees' guard) | **merge**, with one wave test in M5 |
| 1034 (conformal window) | **merge** |
| 1035 (classifier's nonzero statistics) | **merge**; granted by the owner for saved 2.2.0 models; one wave test in M5 |
| 1036 (clip edge at 1e-162) | **merge** |
| 1037 (late labels; now 978's block) | **merge**; `tests/test_label_window_chunks.py` has not run on any build |
| 1038 (hst second window) | **merge with a change** (M4): as written it fails two wave tests |

Nothing new needs the owner's word (section "The owner's word").

## PLAN 1075: the default floor at the window of the row

Commits cc5dbf5f1, f0be71762, 55e4e1f28, 6acf34a22. The change is the same
in four places (`lasso.rs:1908`, `ewcov.rs:4735`, `ewclass.rs:1940`,
`marginal.rs:3664` at the tip): `settle_for_step` now says whether the window
moved, and where it did, the step rewrites `out.target_kish`, which
`OnlineModel::step_into` had read before the cut.

**Against rule 8, to the letter.**

- *Field.* `weight_sum` (`out.n_eff`) was already read after the settle in all
  four. `target_kish` is now the size of the rows left. Right.
- *Gate.* `lasso` reads the floor from the sizes it was handed
  (`lasso/kish.rs:50-58`), so it did serve on the size before the cut, and now
  does not. `ew_cov` under a window never read the handed size:
  `floor_met_reported` takes it only `&& self.win.is_none()`
  (`ewcov.rs:3967`, the same line at the base), and otherwise reads
  `window_kish()` afresh, after the settle. Its gate was right before this
  change; only the reported field was not. `ew_class` and `marginal` likewise
  reported the earlier size and gated on a later read.
- *Accessor.* Unchanged, and right: between rows it reads the stored weight.
- *Zero-weight rows.* A no-stamp step settles before it looks at the weight
  (`lasso.rs:1908` sits above every weight branch; the same in the others), so
  a zero-weight row's size is the window's at its stamp. In the bank a scored
  row of weight 0 reads a cut copy (`stream/instance.rs`), unchanged.
- *Clock and row windows, `closed="both"`.* The cut is `Snapshots::settle`'s,
  one ring read for both window forms and both closures; the rewrite follows
  its `moved`. Nothing in the fix depends on the form.
- *Embargo and late labels.* These are the bank's. The bank hands every row
  its stamp (`advance_stamped`; the one caller is `step_sharded_into`), which
  settles first, so `moved` is false and the new branch is never taken. Every
  bank output is to the bit, as the entry says.

**Released states.** No layout, no fixture, no golden, no bank output moves.
Only a caller of `rheon-core` that steps a windowed model without a stamp sees
a change. Nothing here needs the owner.

**M1 (must, wording).** `CHANGELOG.md:1818-1825` (tip): "so `lasso` and
`ew_cov` could serve a row that `predict` withheld". Only `lasso` could.
`ew_cov` belongs in the next sentence with `ew_class` and `marginal`: it
reported the size of the rows before the cut. The wave's own test
`ewcov/read_tests.rs` `a_reported_size_is_used_without_a_window_alone` holds
that an `ew_cov` window reads its floor afresh. Cure: move `ew_cov` to the
second sentence; in `ewcov.rs:4733-4734` drop "and the floor that reads it".
Commit f0be71762's message says the same wrong thing; it cannot be changed,
the entry can.

Optional:

- O1. `predict_reported` / `report_read` on a windowed model with no stamp
  still fills `target_kish` from the uncut model in these four. PLAN 1082
  names `target_n_eff` and `vector_ar`'s reason, not this; add it there.
  `same_bits` (`tests/model_contract/unusable_values.rs:30`) does not compare
  `target_kish`, so no contract test would see it.
- O2. `tests/model_contract/settled_sizes.rs`: weights are 1 to 3, the decay
  flat, the closure the default. A row of weight 0, a `closed="both"` case and
  a decayed case would each hold what was only read here. The test is sound as
  it stands: the oracle is integer arithmetic (`ss_oracle`, :27-31), both sides
  of the floor are held (:83-88, with `short > 5` and `served > 20`), and
  `target_kish` is compared by bits (:69-70). The two fields it overwrites
  (:63-67) are PLAN 1082's, stated there.
- O3. The entry's example ("30 rows a unit apart under a window of 10 and one
  9.5 later") does not give the floor it was short of.

## PLAN 1055: three diagnostics a load refused

Commits b28bd389e, 55aa00f9a.

**The label's clip is right by definition.** `sgd` (`sgd.rs:2001`, `:2484`),
`ftrl` (`ftrl.rs:667`) and `fm` (`fm.rs:860`) learn a logistic label clamped
to `[0, 1]`, and the bank's `hit_rate` under a logistic fit already reads a
label by `y > 0.5`. Scored as it came, a label of 2 has no least loss. Clipped,
the loss is the cross-entropy of the class taught, never below 0, and a soft
label inside `[0, 1]` is untouched (`scores.rs` test, the entropy at 0.7).
`glm(family="binomial")` refuses such a label when the frame is read, so it
never reaches the score.

Run on the released 2.2.0 wheel (`t1055_models.py`, labels 2 and -1, 400
rows): `sgd` reads -2.46 and its saved state is refused; `ftrl` -0.30,
refused; `fm` reads 0.11 and loads (above 0 on this stream, but scored with the label
as 2); `glm` refuses the frame. So the defect is as stated, and `fm` is
scored on such labels too.

**`rp.eval.metrics(binary=True)`** refuses any target that is not 0 or 1
(`python/rheon/polars/eval.py:782-795`) and keeps doing so. That is
consistent: on the clipped column it equals the bank's figure, which
`tests/test_scores.py:311-338` holds to scikit-learn's `log_loss` within
1e-12. The fixer's question whether the refusal stays needs no one: it stays.

**A saved negative mean** loads and goes on, moving toward the later rows'
losses; with an infinite half-life it never washes out wholly. That is rule
5 (c)'s default, and the entry says it. Restarting the slot only where the
mean is below 0 would treat a mean of -0.01 and one of +0.01, equally
contaminated, differently. No one to ask.

**The meat.** Bartlett's kernel is positive semidefinite in exact arithmetic
only; `wald` goes through `chol2`, so a meat below 0 gives no Wald. Dropping
the sign from `ClockHac::has_shape` (`calibration/clock_hac.rs:339-349`) is
right. It also takes a meat of -1, which no rows leave; the state keeps no
scale to bound a rounding by, so that is accepted.

**M2 (must, at the merge).** `stats.rs` conflicts because the wave has cured
the same overflow already (374ed347d, PLAN 909 STA-02), and better: it takes
the mean without the sum, so the row is scored, and `mend_mse` rebuilds a
2.2.0 slot's mean from its joint moments at load. The branch's form stops
scoring such rows and leaves a 2.2.0 slot refused. I ran the stream of the
branch's own test on the 2.2.0 wheel (`t1055_mse.py`): 2.2.0 refuses the bytes
it saved at row 22, so that state exists, and rule 5 (a) owes it a load, which
only the wave's side gives. Cure: take the wave's side of both hunks in
`SlotMetrics::update_with`. Then:

- drop the branch's `stats.rs:1184-1208`
  `a_run_of_errors_whose_squares_sum_past_the_doubles_is_not_scored`: on the
  wave's form all 40 rows are scored and its `(4..40).contains(&scored)` fails;
- keep `bank/own_scores_load_tests.rs:188`
  `a_run_of_huge_predictions_leaves_metrics_a_load_takes` (it asserts only
  loads and equal outputs) and correct its comment at :185-187, "are not
  scored";
- drop the third bullet of the entry (`CHANGELOG.md:1811-1813`) and make the
  title "these two diagnostics" (:1797): the wave's entry covers `emit_metrics`.

**M3 (must, one line).** `CHANGELOG.md:1815-1816`: `Moves:` names
`sgd.log_loss_*` and `ftrl.log_loss_*`. `fm(loss="logistic")` is offered the
log loss (`spec/diagnostics.rs:404-414`), clamps the label the same way and is
scored through the same function, so `fm.log_loss_*` moves on such labels and
must be named. The bullet's "`sgd` and `ftrl`" (:1800) wants `fm` too.

Optional:

- O4. `tests/test_scores.py:311` and `own_scores_load_tests.rs`
  `a_label_outside_0_and_1_is_scored_as_it_is_learned` run `sgd` and `ftrl`;
  add `fm`.
- O5. `docs/DIAGNOSTICS.md:657` reads as if `rp.eval.metrics(binary=True)`
  clips the label too. Add that it refuses a label that is not 0 or 1.

Not rechecked: the fixer's claim that every other ranged diagnostic stays in
its range on every row.

## The answers to the 1031 review

**1031, dcc (ab6326f0c): merge.** `informed(theta, g, h)` (`dcc/fit.rs:393-411`)
is the structural rule asked for: it reads "no feedback" from `theta`, not
from a residue of 1e-31, and is used by the step and by `projected_gain`
alike. `corner_tests.rs` holds the premise on seed 1644's iterate, both sides
of the condition for two and three parameters, and 24 named streams. The entry
carries the saved-state sentence. Not reproduced: the entry's "68 of 400, by
up to 2.6" (the earlier port found 56; the commit message says the seeds are
the rounding's).

- O6. `CHANGELOG.md:1743-1745`: "one saved after it continues within 1e-15 of
  a correlation". Rule 5 (b) asks that a test hold a stated bound on a state
  that reaches it, and none does. Either add one (given parameters outside the
  set, projected each row, before and after) or, if no saved state can reach
  it, say it continues to the bit.

**1032 (967b04c0d): merge.** The assert asked for is there
(`kish_leftovers_tests.rs`).

**1034 (f92ba63d8): merge.** The loop-free form (`normalized_conformal.rs:246-266`)
is the least window that serves. My port (`p1034c.py`) checked 1,044,976
coverages against the serving condition in doubles on both sides, none wrong,
and 3,000 exhaustive searches found no shorter window. The entry now says no
window accepted before is refused. The wave's
`normalized_conformal/mutant_tests.rs` asks for the same least window.

**1035 (f0f777211, ef8a9e53a): merge.** The three additions asked for are
made: the cost (CHANGELOG Performance, `:2709-2718`), the legacy raw side
(`clip_tests.rs` `a_tree_on_the_old_split_rules_takes_nonzero_values_raw`),
and scipy (`clip_tests.rs` `the_span_is_the_t_prediction_interval`, whose six
constants I re-derived from `scipy.stats.t.isf(norm.sf(4), n - 1)` to 4e-12,
and `tests/test_second_opinion_hurdle.py`
`test_the_clips_expansion_is_scipys_t_quantile`, whose remainder I found
between 587.4 and 693.8 against its 580 to 700). ef8a9e53a's four speed
changes move no bit, by reading: `first_mix`'s zero branch is the old
`all_zero == Some(false)` given that an empty observer holds zeros;
`clip_to_nonzero_span`'s short cut (`split.rs:197-203`) fires only where the
full path returns `x`; `is_exact` by bits is the range test, both sides held in
`the_short_cut_trusts_a_normal_finite_half_span`. The oracle test moved out of
`tests/test_second_opinion.py` lost nothing: 78 of its 81 lines are verbatim in
the new file, the other three reworded for the clip, the tolerance the same.

- O7. `CHANGELOG.md:1762-1763`: "A saved state loads as before; a value past
  the span that it has already learned stays in it." True, and it is what the
  owner granted. It would be plainer with "and from its load on it learns by
  the new rule", and with the fixer's measured size (a class differs on 0.006%
  of rows at clean values; with 1 gross value in 1,000, accuracy 0.595 to
  0.620).
- O8. The cost is Valgrind's count on x86-64 alone. The CI budget case
  (`instructions.hoeffding_tree_classifier`, dense, 8 features) is the one
  that did not move. A timing on arm64 of a stream with zeros has not been
  made; the project's rule is both platforms.

**1036 (6c3d5c517): merge.** The sentence is there.

**1037 (9363d52de): merge.** `stream.rs`'s block is the wave's, line for line,
and merges clean. The wave's 978 entry already says the 2.2.0 panic came under
`emit_metrics`, so the sentence the fixer proposes for it is not needed.

**1038: merge with a change (M4).** See below.

## Item 4: the tests

- Each new condition has a test on each side: 1075's floor (above); the
  label's clip and the negative mean (`scores.rs` tests, `own_scores_load_tests.rs`);
  the meat (`a_meat_a_rounding_below_zero_is_sound`, with NaN and a negative
  bread still refused); `informed`; `is_exact`; `first_mix` per class; the
  legacy side of the clip; 1034's window on both sides of the serving
  condition.
- No expected value comes from the code under test: integer sums (1075),
  scikit-learn (log loss), scipy (the t quantile), the serving inequality
  (1034), sums written out by hand (the legacy clip).
- No existing test is weakened on the branch. Every assertion removed since
  068e94125 is in a test file the branch itself added and then reworked to the
  review's answer (`corner_tests.rs`, `window_tests.rs`, `clip_tests.rs`).

## Merging onto the wave (bd1a6324f)

Four files conflict:

1. `CHANGELOG.md`, the Performance section: the wave's `lasso` entry against
   the branch's 1035 cost entry. Keep both.
2. `crates/rheon-core/src/normalized_conformal.rs`: two `mod` lines
   (`mutant_tests`, `window_tests`). Keep both.
3. `crates/rheon-core/src/stats.rs`: M2. Take the wave's side.
4. `crates/rheon-core/src/hoeffding_tree_classifier.rs`: the wave's
   `switches::slow_read()` inside the old body of `first_mix` against the
   branch's new body and `hold_nonzero`. Take the branch's side.

**M4 (must, code).** `hst.rs:693-696` sets every tree's root to `w_sum`
whatever the buffer held. Two wave tests call `replay_warm_buf` where that is
wrong and will fail:
`hst/mutant_tests.rs:109-110` (`[4.0, 1.0, 3.0]` for a buffer that holds every
row, and `[0.0, 0.0, 0.0]` for a sample of no weight) and
`hst/sweep_p_tests.rs:626` and `:629`. Cure: set the root only where the
sample was scaled, that is under `(n_rows as u64) < n_learned` with a
`sample_w` above 0 and finite. That is the only case the rounding exists in,
the branch's own tests (`first_window_tests.rs`, 9,000 rows over a buffer of
7,513) are all in it, and the comment's claim that the unsampled root is
`w_sum` already then needs no proof.

**M5 (must, tests the wave added after the base that hold the old rules).**
Each fails after the merge, by reading; fix each in the merge commit.

- `crates/rheon-core/src/scores_bj_tests.rs:436`: a log loss of -1.0 is
  "broken". Under 1055 it loads. Take -1.0 out of that line's list (NaN and
  infinity stay); the branch's
  `a_saved_log_loss_may_be_negative_and_no_other_score` holds the new rule.
- `crates/rheon-core/src/calibration/clock_hac/mutant_tests.rs:304-305`: the
  two "negative meat" cases. Remove them; the branch's
  `a_meat_a_rounding_below_zero_is_sound` holds the new rule.
- `crates/rheon-core/src/hoeffding_tree_classifier/survivors_tests.rs:1050-1063`
  `a_first_mix_is_told_by_a_class_with_rows`: its five booleans still hold,
  its slow-read counts do not (the new `first_mix` counts none). Drop the
  counts, or count in `all_zero` and re-derive them.
- `crates/rheon-core/src/hoeffding_tree_regressor/qo/mutant_tests.rs:915-919`:
  `(100.0, true)` on the squares' side, weight since the attempt and no
  squares, expects the guard armed. That is the case 1032 disarms. The
  squares' side takes `(100.0, false)`; the weight's side stays.
- The branch's own `stats.rs` test named in M2.

To run after the merge, not decided by reading:

- `dcc/fit/mutant_tests.rs:333` `a_fit_with_no_shock_feedback_says_so`, `:346`,
  `:433` `a_fit_runs_to_its_optimum`, `:444` `a_fit_stops_at_100_steps`, `:454`.
  They were written on the old fit and name seeds by its road; two comments
  (`:330`, `:436`) say they wait on PLAN 1031 and want rewriting once it is in.
- `tests/test_label_window_chunks.py`, which has run on no build.
- The classifier's `survivors_tests.rs` and `mutant_tests.rs` streams with
  mixed features (their values are uniform, so I expect no value clipped).

**M6 (must, hygiene).** The branch adds `EXCEPTION-1031.md`, `-1032`, `-1035`,
`-1036`, `-1037` and `-1038.md` at the repository's root, each headed "not for
merging". A plain merge brings them in. Leave them out.

## The owner's word

Nothing new.

- 1035 changes how a saved 2.2.0 `hoeffding_tree_classifier` goes on. Granted
  2026-12-25.
- 1055's saved negative log loss continues under the new definition. Rule
  5 (c)'s default, stated in the entry; no real alternative treats equal
  states alike.
- 1055's infinite mean squared error in a 2.2.0 state: cured by the wave
  (M2), not refused. It would be the owner's only if the branch's side were
  kept.

## Not checked

- No Rust was built or run. Every "fails" and "passes" above about a Rust test
  is by reading. The fixer's last run was on 334f4e7f2: 8,204 Rust tests
  passed, 10 failed (9 holt fixtures and goldens, and `sgt`'s
  `a_bin_without_hessians_holds_the_moments_of_one_that_has_them`), and
  `test_golden_pipeline` failed on `holt.pred_y0`. Those are outside these
  tasks and I did not look for their cause. Not run by anyone: the oracle
  grids, the soak, mutants, the full gate, CI's Valgrind budgets,
  `tests/r_oracle`.
- The Python oracle for the hurdle leaf was read, not run against a build of
  the tip.
- The dcc entry's counts, and whether the wave's five dcc tests still pass.
- The holt commits below the branch's fixes.
