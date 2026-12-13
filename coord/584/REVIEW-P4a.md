# REVIEW P4a: rheon-polars' stream layer and merge

Scope read at 3d174eac1: `crates/rheon-polars/src/stream.rs` (every line), `stream/` (`any_model.rs`, `any_restore.rs`,
`build.rs`, `label_delay.rs`, `weightless.rs`, `run_parts.rs`, `score_rows.rs`, `dist_fit_rows.rs`, `prior.rs`,
`notified.rs`, `heavy_tail.rs`, `pre_row_sigma.rs` in full; `model_cfgs.rs` to line 800 in full and the rest by its
defaults and `read_floor`; `chunk_out.rs`, `last_row.rs`, `unmet_floor.rs`, `clock_dtype.rs` by their diff against
v2.0.0; `state_cap.rs` to line 120), `merge.rs` and `merge/state.rs` (every line), the tests' names and the bodies
named below. Read-only: nothing built or run but one Python replica (`P4a-evidence/label_clock_horizon.py`). Every
finding is by reading unless it says *replica*. The repo's venv holds no build of this revision (it has
`polars-online 1.6.0`), so no finding was run against the library.

## Verdict

The per-row loop is sound on the rules it was built around: one `run_instance` for learning and scoring, pass 1 on a
copy of the clock so a refusal leaves the stream untouched, every diagnostic read before its row's own residual
(rule 2), no per-chunk state but `coef`'s documented chunk-end placement (rule 3), a zero-weight row planned on copies
of the clock and learned by nothing (rule 9), `Persisted` saved as one value (rule 5). The merge is a clean k-way merge
whose order, ties and resumption I re-derived and found right. What is wrong sits at the seams the new work added.
A zero-weight row is promised to be scored "as `predict` scores it" and is not where a break clears lags. The
`label_clock` hand-off keeps the scored step as a running difference of two clocks' capped steps, which carries the
first label's delay for ever and can go below 0. The delays (`embargo`, `label_clock`, a formula target) are refused
for the lag models by one of the three names only, and not at all for `garch` and `dcc`. And the reason a row is
withheld is rebuilt by the stream from ten kind-specific probes read at three different moments, which is the root of
M21-2, M22-3's stream half and M12-10; the `Enum` those reasons are written in follows two opposite policies inside
this one release.

Counts: BUG 4, PRINCIPLE 8, TEST 3, DOC 1, USER 0.

## Findings

### P4a-1 BUG: a zero-weight row is not scored as `predict` scores it where a break clears lags
`stream/weightless.rs:50-58, 73-78` (the class is `Fresh`, `Blended` or `AsIs`; `capped: false`, `adv.capped` never
read); `stream.rs:4352-4363` (`Blended`: `copy.blend_toward_long_run()` and nothing else); against
`stream.rs:3311-3319` and `:3364-3393` (`predict_chunk`: four classes, `blended` clears lags, `unlagged` exists for a
gap past `gap_cap`); the rule in `weightless.rs:23-39` and the user's 2026-11-23 "Score as predict".

What is wrong. `predict` gives a row a copy of the model "in the state a learning stream would have reached before
reading it": lags cleared where the row follows a session change or a gap past `gap_cap` (PLAN 491). The zero-weight
path has three classes, `predict` has four; it never clears a lag ring.

Failure. `ar(lags=[1])`, `clock="t"`, `gap_cap=10`, rows at t = 0..5 learned, then a row of weight 0 at t = 1000.
`fit_predict` writes `pred = c + φ·y(5)`, the lag paired across a gap the next weighted row refuses (its step is
capped, `clear_lags` runs, its `pred` is null). `predict` on the same row against the same bank scores it with the
ring cleared. The same for a zero-weight first row of a new session under `session_gap` (class `Blended`): the last
session's lags predict it. Every kind with `clear_lags` is exposed: `ar`, `vector_ar`, `sarima`, `spectral`, `hmm`,
`ew_cov`'s `lag_corr`, `ewm_moments`' `x@k`, `corrchange`, `rcov`.

First principles. One rule was stated (score as `predict`), and `predict`'s classification already exists; a second
copy of it drifted when PLAN 491 added the fourth class.

Fix. One function classifies a scored row for both paths (`predict_chunk` and `weightless_plan`), returning the four
classes; `run_instance` clears the copy's lags for `Blended` and `Unlagged`. Test: P4a-13.

### P4a-2 BUG (in 2.0.0 too): under `label_clock` the scored step is the difference of two clocks' capped steps
`stream.rs:4457-4460` (`score_d = min(held + d_clock, cap)`), `:5523-5529` (`pending_clock += plan.d_clock` on a
buffered or parked row, `-= plan.d_clock` on a released one), `stream/label_delay.rs:662-671` (a released row's
`d_clock` is the step of the clock of labels learned), `:499-503, 713-714` (a held row's is the stream clock's step);
`stream.rs:4443` (`settled_frac` reads `decay_time + held`).

What is wrong. Rows go into the held clock by their arrival step and come out by their label-time step. Uncapped, the
held clock is then `(T_prev − T_0) − (L_last − L_first)`, so a scored row reads
`score_d = (T_now − L_last) + (L_first − T_0)`: its distance from the newest label learned plus the delay of the
first label ever released, for the rest of the stream. Under `gap_cap` the two sums are capped separately and the
held clock goes negative.

Failure (*replica*, `label_clock_horizon.out`). (a) First label 1,440 units late, every later one 1 unit late: every
row from the third on reads `score_d = 1440`, where its distance from the newest label is 0 and from the newest
learned row's own clock is 1. (b) `gap_cap = 60`, five rows at clock 0 with label times 30..150, next rows at 180,
185, 190, 230: `score_d = −60, −55, −50, −70`, and the held clock stays at −120 and lower from then on. At clock 180
`settled_frac` reads `decay_time + held = 120 − 120 = 0` on a model that has decayed through 120 units, so
`min_settled_frac` withholds its rows. With one delay for every row the sum reduces to the embargo's
`T_now − T_last`, which is the one case the tests hold (`label_clock.rs:257`, `gap_cap = 10`, delay 6).

Who reads it today. The kinds whose prediction reads the step are refused under `label_clock`
(`spec/label_clock.rs:174-207`), which hides most of it. Still reached: `sarima`'s slot count
`round(d_clock / spacing) − 1` (not refused: P4a-3), the influence diagnostics' decay `cfg.influence.factor(score_d)`
(`checks.rs:746`; a factor above 1 for a negative step), `conformal_p`'s read where no stamp is handed
(`conformal_variants.rs:675`), the row's error inflation, and `settled_frac` with its gate and notices.

First principles. A distance is the difference of two places, not a running sum of steps taken on two clocks. The
stream already keeps both places: the clock of labels learned (`Persisted::label_learned`) and the row's own clock.
The windowed read already uses them (`weightless::read_stamp(lr.learned, …, plan.clock)`, `label_delay.rs:604`), so
today the stamp and the step of one row disagree.

Fix. Under `label_clock` read the scored step from `label_learned` advanced to the row's clock on a copy
(`advance_scoring`), which caps it once and cannot be negative, and keep `settled_frac`'s clock as its own counter
(the capped clock since the first row, which the record asks for). Tests: P4a-14.

### P4a-3 BUG: the lag models refuse one delay of three, and `garch` and `dcc` none
`spec/models.rs:1360-1366, 1399-1405, 1416-1422` (`vector_ar`, `sarima`, `ar`: `if self.embargo.is_some()`);
`spec/label_clock.rs:174-207` (the kinds `label_clock` refuses: `holt`, `kalman`, `hmm`, `micro`, `hawkes`, a clock
`bocpd`, `audit`); `spec.rs:4255-4304` (the kinds a formula target refuses: none of these);
`rheon-core/src/garch.rs:981-1000` and `dcc.rs:1132-1140` (`predict` ignores the step);
`rheon-core/src/sarima.rs:724-733` (`missing_slots(d_clock)`).

What is wrong. The reason is written at `models.rs:1412-1415`: "a row learned under an embargo reads lags one row
back, but a row predicted reads the last values learned, the embargo's span back, so the fit and its predictions
would not be the same regression". It holds for every way a row is learned late. `label_clock` "generalizes"
`embargo` (its own refusal's words) and a formula target holds rows the same way, and neither is refused for `ar`,
`vector_ar` or `sarima`. Under `label_clock` it is worse than under an embargo: rows are learned in label-time
order, so with unequal delays `ar`'s lag ring is not even in the series' order, and `sarima`'s slots are counted
from label-time steps (and, for a scored row, from P4a-2's step).

`garch` and `dcc` are the same case and refuse nothing: their recursion is a row's, their `predict` reads no step,
so under `embargo = d` each row's `pred` is the one-step variance after the newest matured return, written on a row
`d` rows later.

Failure. `ar(lags=[1])` on an AR(1) with `φ = 0.9`, `label_clock = clock + 10` (or a forward-window formula target
ten rows long): the fit learns `y_s` on `y_{s−1}`, and row `t` is predicted as `c + φ̂·y_{t−11}`, where the series
gives `φ^11·y_{t−11}` (0.31 against 0.9). The spec is accepted; with `embargo = 10` it is refused by name.

First principles. One condition, "the row's prediction reads the newest learned rows as its own lags", decides it,
whatever names the delay. Where the model can forecast `h` rows ahead (`garch`'s `horizons` machinery, `sarima`'s
missing slots), the principled alternative to refusing is to forecast over the rows held.

Fix. One spec predicate, "learns late" (`embargo`, `label_clock` or a formula target), used by all three refusals and
by `label_clock`'s list; add `garch` and `dcc` to it, or have them forecast over the held rows. (The file is P3's;
the hand-off is this part's.)

### P4a-4 BUG (low): the last row drops `dfbetas`
`stream/last_row.rs:230-268` (`take`), `:278-325` (`to_chunk`'s shape check), `:333-411` (the copy back): every
`ChunkOut` field but `dfbetas` (`stream/chunk_out.rs:97-99, 445-450`). `bank.rs:3050-3058` promises "the row
`fit_predict` reported for that row, field for field".

Failure. A spec with `emit_dfbetas`: `ModelBank.last_row()` (and whatever else assembles from `LastRow::to_chunk`)
shows `dfbetas` null for a row that reported it. The HC1 to HC3 errors and the smoother's lists, added later, were
carried.

Fix. Carry `dfbetas` as the other per-row lists are, with the shape check and a test beside `tests/last_row.rs`'s.

### P4a-5 PRINCIPLE: the reason a row is withheld is reconstructed by the stream; the step should carry it
`stream.rs:4554-4574` (read before the step: `own_wait`, `ill_conditioned`, `unstable_targets`, `beyond_sample`,
`refuses_inputs`), `:4690, 4698` (read from the step's report: `withheld_by_its_row`, `not_identified_by_its_row`),
`:4892-4955` (the chain, with three more reads of the kind: `is_pca`, `is_isotonic || is_krls`, `Holt::not_positive`
after the step); `stream/any_model.rs:611-742`. Settles the P4 halves of M12-10, M21-2 and M22-3.

What is wrong. Ten probes, each for a few kinds, each with its own timing, stand between a model's null and the
name of its cause. The two timing defects other parts found are this design's:
- M21-2, confirmed: `beyond_sample()` reads `effective_rows` from the state as the last row left it
  (`ddsketch_model.rs:345-350`), and a clock window's step trims at the row's stamp before it reads (`:619` on), so
  the reason is decided on rows the read no longer has. The same holds for a row only scored (`predict_at` trims a
  copy).
- M22-3 (c), confirmed: the per-target weights are read at `stream.rs:4431`, before the stamp is handed at
  `:4629-4634`; the gate at `:4749-4771` compares those stored weights; a model that withheld on its trimmed weight
  is then named `not_identified` at `:4944`. `weight_sum_<t>` under `emit_target_weight` (`:5475-5484`) writes the
  same stale number beside a `weight_sum` taken from the step.
And a kind with no probe has no reason. By reading, nothing can name: `ar`'s rows before its ring is full or after a
break and `sarima`'s unknown slot (M12-10 a); `ewm_moments`' terms withheld by their own condition
(`any_model.rs:793-794` says so, and no branch of the chain is theirs); a windowed `ddsketch` (above).

First principles. The model is the only party that knows why it wrote a null, and it knows at the moment it writes
it. A second party inferring it from the state before the step, or from which slots are NaN after it, must
re-derive the model's decision and can only be right while the two copies agree. OUTPUTS says `withheld_reason` is
"why the row's predictions are null".

Fix. `Step` carries the model's own reason (one small enum, 0 for none) and the per-target weights it gated on (a
reused vector). The stream keeps what is its own (the three gates and their precedence) and takes the model's
reason where no gate fired. The ten probes, `trims_below` and the `waits()` list that must be "kept in step" go;
so does a dispatch or two a row. M12-10 (b)'s three names for `sarima` become the model's to say. Test: P4a-15.

### P4a-6 PRINCIPLE: `withheld_reason`'s `Enum` follows two opposite policies in one release, and its codes collide
`stream.rs:874-957` (the lists and codes), `:927-936` (`withheld_reasons`), `bank/fields.rs:850-857`,
`stream/last_row.rs:253` (the code is state); `CHANGELOG.md:290-293` ("The new reason is a new category of every
model's `withheld_reason` Enum … Moves: `*.withheld_reason`") against `:785-788` ("Only that form's `withheld_reason`
Enum holds the category, so every other spec's output … keeps its dtype").

What is wrong. v2.0.0's `Enum` has six categories. This release adds five to every spec's (`not_identified`,
`scale_ratio_moved`, `not_separated`, `level_beyond_sample`, `feature_negative`), so every spec's dtype moves, and
then gives a multiplicative `holt` a twelfth and `gmm` its own two "so every other spec's output keeps the dtype it
had". The price of the second policy: code 12 is `target_not_positive` in one spec and `not_converged` in another;
the three `Enum`s are three dtypes, so the `withheld_reason` columns of two specs' outputs do not concatenate or
compare in Polars without a cast; and the shared list cannot grow without renumbering, because a new shared reason
goes before `target_not_positive` and shifts 12 and 13, which saved last rows hold. The fix wave needs new shared
reasons (M12-10 asks `sarima` to say `not_converged`, which today exists only in `gmm`'s `Enum`).

First principles. "A dtype is part of what a reader's code checks" argues for one dtype for one field name, changed
at a release with its entry under Moves, which is what the first policy does. A category a spec can never name
costs a reader nothing; a dtype that depends on the kind and on one of `holt`'s options costs every reader who
stacks two outputs.

Fix. One append-only list for every spec, each reason's code fixed for good, written in the CHANGELOG as this
release's one move of `*.withheld_reason`. No released state holds a code above 6, so the codes can be settled now
at no loader's cost.

### P4a-7 PRINCIPLE: a skipped row is a row on the clock and not in a row-lag ring (the M11-14 pointer)
`stream.rs:4321-4346` (`if !plan.accept { … continue; }`: the model is never told), `:4308-4319` (`clear_lags` only
on a session change or a capped gap); `rheon-core/src/clock.rs:1264, 1355, 1440, 1680-1709` (a skipped row's step is
folded into the next accepted row's `d_clock`, on the row clock too).

What is wrong. For decay, a row skipped for an unusable feature happened: the next row's step is 2 on a row clock.
For everything lagged by rows (`ar`, `vector_ar`, `ew_cov`'s lags, `marginal`'s lags, `ewm_moments`' `x@k`, the
residual autocorrelation, Newey and West's lags) it did not: the ring pairs the rows either side of it as
neighbours. M11-2's measurement is the consequence (`ac1` reads 0.43 where the series' is 0.60 when half the rows
are skipped for another column's null).

First principles. A lag of `k` rows is a distance in the stream, and the stream's own row clock already says the
skipped row is one unit of it. The two must agree. A zero-weight row is the other case and stays as it is: rule 9
takes it out of the row clock, so pairing across it is consistent.

Fix. On a skipped row the stream tells a row-lagged model a slot passed (`OnlineModel::skip_row`, default no-op:
the ring takes a missing value, as `ar` already takes a null target), and the stream's own lagged diagnostics do the
same. M11-2's per-term weight then needs only the model's side.

### P4a-8 PRINCIPLE (537): the rows a stream holds have no cap
`stream.rs:607-632` (`Persisted::pending`, `score_pred`), `stream/label_delay.rs:499-517` (an `embargo` or a formula
target pushes every accepted row), `:130, 733-739` (`max_held_rows`, `label_clock` only, no bound when left out);
`merge.rs:1050-1065` and `merge/state.rs:139-165` (the rows at the last clock, held and saved), with
`merge/tests.rs:711` (`a_long_tie_is_read_on_and_held_whole`).

What is wrong. Each held row keeps its `k` features, its targets and, per instance, the prediction it was scored
with and whatever the conformal and inflation records add. Under `embargo = "5d"` the buffer is every row of five
days in every group, in memory and in the state file, with no cap, no half-cap notice and no refusal. Under
`label_clock` the bound exists and is off by default. The merge holds every row at the last clock read while a run
saves its state: an input with a long run of one timestamp (a snapshot stamped at midnight) is queued whole, so
"one chunk of each input" does not hold there, and is written into the state.

First principles. The 2026-11-20 rule bounds state by the model's shape or a window "never by the stream's length",
and asks that each data-dependent part be named, capped and checked as it runs. The held rows are a window whose
length the data sets, exactly the case `HeldCap` was built for.

Fix. A byte cap on the held rows (and their records) per group, admitted before a row is held, with the half-cap
notice; `max_held_rows` stays as the row form of it. The default's value is the same trade-off as P1a-4 (a cap
refuses calls that run today), so it rides with that decision.

### P4a-9 PRINCIPLE: a zero-weight row behind the watermark is scored under `"error"` and dropped under `"skip"`
`stream.rs:2408-2449` (the probe: a zero-weight row the clock would skip becomes a stale plan, unscored and counted
in the stale tally), against `:2332-2336` ("A row of weight 0 is in no step-back rule (hard rule 9)") and
`weightless.rs:50` (`advance_scoring`: scored at a step of 0); pinned by `tests/test_step_back_policy.py:369-411`.

What is wrong. Rule 9: such a row "is still predicted, and it counts in no clock: not … a step-back or session
rule". Under `on_step_back = "error"` that is what happens. Under `"skip"` the row gets an all-null struct and adds
to the "skipped N stale rows" notice, so the same row is predicted or not by a policy rule 9 says does not apply to
it, and `predict` on it gives a prediction either way.

Fix. Score it as `predict` does (a step of 0) under both policies and leave it out of the tally; move the test.

### P4a-10 PRINCIPLE: the merge infers a shared day from each input's own count of step backs
`merge.rs:12-18` (the key `(restarts, clock, input)`), `:797-824` (a restart is a step back past the setting, per
input); the docstring's "every stream must start again at the same places, each day in each stream"
(`python/rheon/polars/stream.py`, Notes).

What is wrong. The count is an ordinal of one input's own history and is compared across inputs. The precondition
cannot be checked from the data and fails for the streams the feature is for. A news stream with no rows on day 2
steps back once where quotes step back twice; from then on its day `d` rows carry quotes' day `d − 1` count and are
interleaved with them by time of day. No group's merged rows step back, so nothing is refused (the module doc's
"an input that did not start again where the others did" is caught only when it shows as a step back in one group),
and `carry` fills across the two days. One out-of-order row past the setting in one input does the same, for good.

First principles. A restarting clock is not a total order; the missing coordinate is the day, and only the data has
it. Counting step backs recovers it only when every input has rows on every day.

Fix. An `epoch` (or `session`) column as the leading key, `(epoch, clock, input)`, checked non-decreasing in each
input, with `restart_after_step_back` kept for the single-input and dense cases and its limit stated where the
parameter is documented. Until then the module doc's claim comes out, and a test pins what a sparse input does.

### P4a-11 PRINCIPLE (the design, in 2.0.0): `label_clock` dates a row's evidence at its label time
`stream/label_delay.rs:569-588, 637-693` (a released row is learned with the step from the label time before it);
`docs/records/TREE-FEATURES.md` §2.4 ("a released row is learned at its label time, not its own").

Re-derived. A row `(x, y)` observed at `T` whose label is known at `L` is evidence about the relationship at `T`.
At a later time `t` its weight under a half-life should be `λ^(t − T)`. Learned at `L` with the label clock's steps
it carries `λ^(t − L)`: a label thirty days late is weighed as a fresh row, against a row that matured in a minute.
`embargo` replays each row's arrival step, so its relative weights are the rows' own ages and it has the right
answer for the one case it covers. For every model that is a decayed sum (`ewridge`, `ew_cov`, `ew_class`,
`marginal`, the sketches) the exact one-pass answer exists for unequal delays as well: learn the row when its label
arrives, at weight `w·λ^(L − T)`. With one delay for every row that is a common factor, which a decayed mean does
not see, so it agrees with `embargo` there (the ridge's strength against the weight aside). The recursive kinds
(`sgd`, `pa`, `rls`) have no such form and keep today's.

Fix (moves a 2.0.0 feature's outputs where delays are unequal, so a CHANGELOG Moves entry): the pre-discounted
weight for the decayed-sum kinds; say in the docstring which kinds date a row at its label time.

### P4a-12 PRINCIPLE (low, in 2.0.0): after a drift reset under an embargo the fresh diagnostics fold the discarded model's residuals
`stream.rs:4036-4131` (`Instance::reset`: "Residual diagnostics restart with the model they describe"; it keeps
`score_pred`), `:5052-5064` (a released row's residual is formed from the prediction it was scored with),
`:5675-5680`.

Failure. `drift_action = "reset"`, `embargo` of 50 rows: the detector fires, the model and its `sigma`, quantiles,
metrics and conformal tracker restart, and the next 50 released rows fold residuals of predictions the old model
made after the break, the largest it ever made. `sigma` and the interval of the rebuilt model's first rows are
scaled by the regime the reset rejected.

Fix. Mark the records held at a reset; their release teaches the model and folds no diagnostic.

### P4a-13 TEST: "scored as `predict`" is held for `ewridge` alone
`crates/rheon-polars/tests/zero_weight.rs:1300-1346`. One kind, no lags, so P4a-1 passes it; the every-kind test
(`:1150`) compares the weighted rows of the two streams and never a zero-weight row's own output. Add: the
`predict` comparison for every kind in the file's list, with zero-weight rows on both sides of `gap_cap` (a gap of
the cap exactly, and one past it), at a session change under `session_gap` with and without `session_shrink`, and
for `hmm` with a smoother (its `smoothed_state` null, `smoothed_for` null).

### P4a-14 TEST: the delays are tested on the seventeen kinds of September
`crates/rheon-polars/tests/label_clock.rs:38-150` (`KINDS`, "the kinds `label_clock` takes": none of the kinds
added since). No test feeds a new kind under `label_clock`, `embargo` or a formula target, to accept or to refuse
(P4a-3 would have been one failing line for `ar`). And the unequal-delay oracle (`:522`) runs `ewridge` at
`gap_cap = 1e9`, so no test has a gap capped on one clock and not the other (P4a-2). Add: every kind in `KINDS` or
in a list of the refused, checked against `Spec::validate`; the doubled-stream oracle with a `gap_cap` below some
gaps, reading `settled_frac` and a step-reading diagnostic; `score_d >= 0` as a debug assertion.

### P4a-15 TEST: no sweep holds "a row whose values are all null says why"
`tests/test_readiness.py:415-426` holds it for the regressions; `crates/rheon-polars/tests/withheld.rs` names seven
cases by hand. A sweep over every kind on a realistic stream (the zero-weight file's frame serves), on a row clock
and a clock with a window where the kind takes one, asserting `all values null ⇒ withheld_reason not null`, is the
test that catches M12-10, M21-2 and M22-3's misnaming and keeps P4a-5 fixed.

### P4a-16 DOC
- `stream/weightless.rs:8-12`: "the three classes `predict` scores a row by"; `predict` has four (P4a-1).
- `stream/build.rs:25-28`: `draw_group_hash` "0 … when the spec's model does not consume a Philox stream (`bandit`,
  `random_cut_forest`, `half_space_trees`)" reads as if those three do not; they are the three that do.
- `merge.rs:20-30`: "one chunk of each input and nothing more" does not hold while a saving run reads on through a
  tie (P4a-8); `:41-45` overclaims what the group check catches (P4a-10); `:103` "which every run of a state must
  share" names settings (`restart`, `source`) that `restore` does not compare. Either compare them or say which may
  change between runs.
- `bank.rs:3050-3053` and `stream.rs:1457-1462`, `:1504-1508`: "the last row … learned from". `remember_last` takes
  the last accepted row, a zero-weight one included, which learned nothing and carries no `coef`
  (`zero_weight.rs:1568` says so in a comment). Say "the last row predicted".
- `stream.rs:846-873`: the doc of `WITHHELD_REASONS` is a history of when each reason was added; state the
  precedence rule and each reason's condition (it becomes short under P4a-5 and P4a-6).

## The pointers, settled

- **M2** (a zero-weight row and `hmm`'s `smoothed_state`). Traced. A zero-weight row has `learn = false`
  (`weightless.rs:83`), so the model is never stepped at weight 0 by the bank and the smoother's zero-weight path is
  unreachable from it; the row is read by `predict_at_with_prior_into` (`stream.rs:4671-4673`) and the stream then
  fills the last `k` slots with NaN (`:4675-4681`), so `smoothed_state` is null; `smoothed_for` is written only
  under `learn` (`:4825`), so it is null too. The ring and its labels count learned rows only, which is rule 9. The
  same holds for a held row and for `Bank::predict`. Sound; P4a-13 asks for the test.
- **M11-14** (row lags across skipped rows): P4a-7.
- **M12-10** (every null value names a reason): P4a-5, P4a-6 (the `Enum` must be able to hold the names), P4a-15.
- **M21-2**: confirmed, the mechanism as M21 wrote it; fixed at the root by P4a-5.
- **M22-3** (the stream's reason path): confirmed at the four lines M22 cites; P4a-5's per-target weights in the
  step are its fix (c).
- **M1** (the label hand-off under `embargo`): the held row carries its arrival step, stamp, break events and clock
  label (`label_delay.rs:499-517`); the smoother's label is the held row's own clock (`replay`'s `clock: row.clock`
  into `label_next`, `stream.rs:4638-4640`), and its emissions are written on the releasing row in release order
  (`run_parts.rs:375-414`). Sound.
- For X2 (552), set in this part's files: `kmeans`' default warm-up `max(k, 500)` (`stream/build.rs:664-670`) and
  `hmm`'s `max(k, 1000)` (`stream/model_cfgs.rs:1427-1433`), both row counts standing for a seeding condition
  (M2's and M19's). For X3 (537): `kmeans`', `bocpd`'s and `hmm`'s `warm_span` buffers are capped at "the 256 MiB a
  warm-up may hold", a thousand times every other default, which "no setting raises" (`stream/state_cap.rs:19-57`).

## Checked and found sound

- Rule 2: `own_weights`, `settled`, the gates' statistics, `own_reason`, `sigma`, every diagnostic's read and the
  capture's `pre` are taken before the step; `resid` is `y − pred` of the pre-step prediction; under a delay the
  release folds the score-time record, not the release-time prediction.
- Rule 3: pass 1 depends on the clock and the columns alone; `inst.steps`, `fed`, `rows_seen`, the cadence and the
  held clock are global counters kept in the state; the held clock is kept, not rebuilt, for the reason its doc
  gives; the only chunk-placed output is `coef` without a cadence, as documented.
- Rule 9 in the schedule: a zero-weight row moves no clock, count, cadence, fold, held buffer or wait
  (`weightless_plan`, `check_steps`, `check_clock`, `check_labels`, `last_accepted*`, `window_prepass`,
  `floor_withheld_for`, `withheld_for`); `swap_fresh` / `restore_fresh` set aside and put back everything `reset`
  rebuilds. Its exceptions are P4a-1 and P4a-9.
- Rule 5: `Persisted` is one value; every new field is `serde(default)` and skipped when empty; `restore` holds each
  per-instance vector to the spec's shape and refuses a wrong one as damage; held rows are checked for width, usable
  values, weight and step.
- Rule 8: the gate reads each target's own weight where the model keeps one, else the step's; `ew_cov`'s floor of 2
  is one number for the model and the gate (`gate_floors`).
- The gates' precedence and the `ungated` spread (`keep_ungated`, `read_floor`): the spread and the drift detector
  fold the prediction a gate withheld from the output, read once, before the first gate.
- `embargo`'s release on the elapsed clock (`Embargo::passed`, exact in nanoseconds), break events held with the
  row that learns them, a clock reset dropping the buffer, `front_cut` / `held_clock` after a drift reset, the
  `score_pred` queue kept in step with `pending` through inserts and `drop_oldest` (`places`).
- `settled_weight`'s rounding band re-derived from its comment; `Unmet::stays_shut` and `half_life_need` against
  Kish's size at a settled fraction `s`, `s/(2 − s)` of its ceiling.
- `CoefCadence::step` and `coef_origin` on the three clock kinds.
- `dist_fit_rows.rs`: the interleave from the last target back; the codes follow the family's list.
- `prior.rs`: `pre` strictly before the row, `post` after the learn, the restore and any reset; a held row's `post`
  lands on the releasing row and is overwritten by that row's own.
- `any_model.rs` / `any_restore.rs` / `build.rs`: every `ModelKind` has a build, a dispatch arm and a restore arm;
  `set_window_budget`, `set_gram_threads`, `set_window_closed` on every built and restored model.
- Merge: the heap order `(restarts, key, input)` equals the stable sort; `float_key` (signed zeros tie, NaN and
  infinity refused before it); UInt64 past `i64::MAX` refused; temporal steps in integer nanoseconds through `i128`;
  the tie held at a saving run's end and emitted first by the next; a slice's state; `restarts` overflow refused;
  `carry` (one value a group a column, dropped across a restart, the store compacted at twice the groups); the
  state's checks on load (names, clock, group, dtype, carry, policy, held rows at the input's last clock).
- No plan, task or record reference in any error message or notice of the part (checked by search).

## Evidence

`.claude/coord/584/P4a-evidence/label_clock_horizon.py` and `.out`: the replica of the held clock's bookkeeping
behind P4a-2.
