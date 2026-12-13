# REVIEW M22: the clock and the core's plumbing

Read at `3d174eac1` against `v2.0.0`: `clock.rs` (diff and the step it sits in), `clock_span.rs`, `clock_steps.rs`,
`clock_drift.rs`, `tagged.rs` and its tests, `philox.rs`, `bars.rs` and its tests, `comp.rs` (whole files);
`gaps.rs`, `since.rs`, `warmup.rs`, `window.rs`, `humanfloat.rs`, `hasher.rs`, `model.rs`, `lib.rs`, `oracle.rs`,
`stats.rs`, `specification.rs`, `seqtest.rs`, `boundary.rs`, `runs.rs` (every changed line, with the code around
it); `tests/model_contract.rs` and `model_contract/common.rs` whole, the other ten sections by their lists, roll
calls and shared checkers (they are 10,193 lines, most of them moved; I did not read every probe body); the three
clock operators' docstrings (`python/rheon/polars/ops.py:3138-3410`) and their CHANGELOG entries. The three sweeps
asked for are M22-3 (M16-5), M22-4 and M22-5 (M14-5, and M19's `krls` pointer) and M22-6 (the compact encoding).
Evidence is in `.claude/coord/584/M22-evidence/`. Nothing was built; a finding says *replica* where a script
reproduces the arithmetic and *by reading* otherwise.

## Verdict

The clock itself is sound: the `skip` policy leaves the state untouched and is decided by the same `step_back` as a
refusal, the product's new branch and the centred window mean are right, the JSON tagging is complete for every
float a typed field holds, Philox and AS 241 are the published algorithms to the last digit, and the bar crossing
is exact. What is not sound is the layer between the clock and the models. A model's place on the clock for a span
is written seven times (`Place`, five private `Clock` structs, `audit`'s `clock_ahead`) with three different
answers to "where is a row that was handed no stamp" and two to "what is a row on the row clock"; under a clock
window the library has three conventions for which rows a row's fit and its reported weight are read from, and the
stream gates on a fourth read; and the rule the crate states for its positional encoding is broken by 31 structs,
6 of them already at 2.0.0. One new operator has an arithmetic defect with a wrong number to show for it
(`clock_drift` after a long gap), and three defects the 2026-11-23 review confirmed in this part are still pinned
by `should_panic` tests. The contract test, which is this part's main instrument, never hands a model a stamp, so
none of the above is visible to it.

Counts: BUG 3, PRINCIPLE 4, TEST 2, DOC 2, USER 0.

## Findings

### M22-1 BUG: `clock_drift`'s slope is the stale slope, or rounding, on the first row after a gap of about 50 half-lives

`crates/rheon-core/src/clock_drift.rs:93-117` (the update), `:19-33` (the module's account of it);
`python/rheon/polars/ops.py:3216-3300`; `tests/test_second_opinion_clock_health.py:60-93`. *Replica*
(`clock_drift_gap.py`, `.out`): the update's operations in their order, against the weighted least-squares slope in
exact rationals.

What is wrong. West's form adds `w·δ·(a − ā')` to `C_aa`, with `ā'` the mean after the row. In exact arithmetic
`a − ā' = (fW/W')·δ`. Once the decayed history `fW` is below a rounding of the row's weight, `w/W'` is 1,
`ā + (a − ā)` rounds to `a` (or an ulp from it), and `a − ā'` is 0 or one ulp of either sign: the cross term, which
is the whole of the sum by then, is lost or is noise, and the same happens to `C_ad`. The operator reports the state
after its row, so the first row after the gap carries it.

Failure (the replica; rows a minute apart for 30 minutes, lag 50 ms + 1e-4 s/s, half-life one minute, then one row
after a gap of G half-lives; `gap_cap` is `None` by default, so nothing restarts the sums):

| G | reported slope | exact WLS slope |
|---|---|---|
| 40 | −3.2001e-06 | −3.2011e-06 |
| 50 | −5.00e-06 | −2.73e-06 |
| 53 | +5.4e-08 | −2.26e-06 |
| 60 | +9.5e-05 | −1.99e-06 |
| 960 (a night, at a one-minute half-life) | +1.014e-04 (the slope before the gap) | −1.36e-07 |

Where only one of the two rounding errors is zero the ratio is an ulp over `f·C_aa`, of any size; where `a − ā'`
rounds an ulp negative `C_aa` goes below 0 and the slope is withheld for a row. The next row with another arrival
restores both sums, so it is one row a gap, the row a monitor of a feed's lag reads first when the feed comes back.

First principles. The increment has a form with no subtraction of near-equal numbers: with `g = (f·W)·w / W'`,
`C_aa' = f·C_aa + g·δ_a²` and `C_ad' = f·C_ad + g·δ_a·δ_d`, both deviations from the means *before* the row. It is
the same quantity (the algebra is in the replica's docstring), it is never negative, it is exactly 0 while every
arrival is one value, which the docstring's condition needs, and in the replica it agrees with the exact slope to
15 digits at every G. This is the defect `comp::step_toward` was written for in the Gram's means (review 2026-11-23,
REG-7); the drift's sums were written the same week without it.

Fix: form both increments from the old means and `g`; add the gap cases to the statsmodels test with the exact
rational slope as the oracle (statsmodels in doubles is no oracle past 50 half-lives), both sides of the threshold
(G = 20 and G = 200).

### M22-2 BUG (carried): three defects confirmed on 2026-11-23 are still in the build, pinned by `should_panic`

`crates/rheon-core/src/stats.rs:906-936` with `stats/band_tests.rs:647-662` (DIAG-9);
`specification.rs:1890-1915` (DIAG-7) and `:1862-1883` (DIAG-3 (1));
`docs/records/REVIEW-2026-11-23-OUTCOMES.md:117,132,134`; `docs/PLAN.md:2349` ("remaining trade-offs/user calls").
*Replica* for DIAG-9 (`ew_autocorr_bias.py`, `.out`); the other two by the tests' own statements.

What is wrong. Each is recorded as "confirmed, deferred as a state change for a later batch", and a test asserts
the right answer under `#[should_panic]`, so the suite passes while the output is wrong.
- DIAG-9, `EwAutoCorr`: the cross moment is updated by Welford's step with one mean for both legs. That step is
  exact only where `Σ v (x − m) = 0` for each leg, and under a decay the lagged leg's weighted mean is the current
  leg's a step behind. The estimate is shrunk by the decay factor: `(−1)^t` reads −λ at every memory (−0.933 at a
  half-life of 10 rows, −0.871 at 5, −0.5 at 1; the definition gives −1.000 at each), and an AR(1) at 0.8 reads
  0.651 against the definition's 0.697 at a half-life of 10 rows. This is the bank's residual autocorrelation.
- DIAG-7, Ljung-Box from raw sums: at a residual bias of 1e8 on unit noise the denominator reads below 0 and the
  statistic `None`.
- DIAG-3 (1), RESET about a first prediction far from where the predictions settle: `None` at 1e4 and 1e5 from it,
  off at 1e3 and 1e6.

First principles. A confirmed wrong number is a bug whatever its fix costs, and the cost named ("state") is the
smallest it will ever be: schema 72 is unreleased, and a bank file is a named map, so a new field with a default
loads every released state. `EwAutoCorr` needs the lagged leg's own mean (two doubles a lag: the bivariate form of
West's update, `C' = λC + (λW·w/W')(x − m_x)(x_lag − m_lag)`); the two specification sums need to be kept about an
origin, which a state saved without one reads as 0 and so continues to the bit. `EwAutoCorr`'s change moves the
output of every stream that emits it, by about `1 − λ` of the value, so it goes through the output-move rule with
the definition (numpy on the decayed weights; statsmodels' `acf` at no decay) as its oracle, and a released state
continues under the new recursion from `m_lag = m` (a rule 5 exception to record, or a loader flag that keeps the
old recursion for a state saved without the field).

Fix: land the three, delete the three `should_panic` attributes with them; the release road puts every bug before
the release.

### M22-3 PRINCIPLE (settles M16-5): under a clock window the library reads a row's fit and its weight three ways, and the stream gates on a fourth

By reading. `hawkes.rs:1438-1444` (M16-5); `expectile.rs:1776-1806`; `isotonic.rs:441-451, 641-651`;
`ddsketch_model.rs:520-530`; `krls.rs:660-683`; `ewm_moments.rs:2166-2170`; `dependence.rs:1751-1756`;
`realized.rs:613-617` and `:133-135`; `power_variation.rs:616-619`; `window.rs:1-60` (the snapshot ring);
`rheon-polars/src/stream.rs:4431` (the per-target weights, read before the stamp is handed at `:4631`), `:4608`
(`trims_below`, for `isotonic` alone), `:4749-4771` (the gate), `:4944` (the reason);
`rheon-polars/src/spec/clock.rs:781-809`; `CHANGELOG.md:2044-2047`; CLAUDE.md rule 8.

M16-5 is right, and it is not `hawkes`' alone and not one rule either. For a learned row at stamp `t` whose
window's oldest rows have left by `t`:

| models | the fit is of | `weight_sum` in the step | the model's own floor | the stream's per-target floor |
|---|---|---|---|---|
| `ewridge`, `lasso`, `huber`, `quantile`, `ew_cov`, `ew_class`, `marginal`, `ar`, `vector_ar`, `spectral` (snapshot ring) | the window as the last learned row left it (the last solve) | the same window | the same | the same |
| `realized`, `power_variation` | the window as the last learned row left it ("the rows that have left by its own clock leave after it reports") | the same | the same | the same |
| `hawkes`, `expectile` | the window at `t` (trimmed) | the window before the trim | before the trim (since the 2026-11-23 fix) | before the trim |
| `isotonic`, `ddsketch`, `krls`, `ewm_moments`, `dependence` | the window at `t` | the window at `t` | at `t` | the stored weights, before the trim (`dependence`: M14-5's read) |

Failures. (1) M16-5's: `expectile` (and `hawkes`), `window_size = 10`, `min_weight = 5`, six rows in `(0, 5]`, then
a row at 14.9: it reports `weight_sum = 6`, passes both floors, and its prediction is the fit of the one row in
`(4.9, 14.9)`. The floor is the user's only statement of how many rows a fit must rest on, and it passes exactly
where the window has emptied. (2) The same rows on `krls` or `isotonic`: the model withholds on its trimmed weight
(1 < 5) and reports `weight_sum = 1`; the stream compares the stored weight, 6, with the floor, finds nothing below
it, and at `stream.rs:4944` names the null `not_identified`. The row says weight 1, floor 5, reason "not
identified". `isotonic` has a special case for one consequence of this (`trims_below`, for the ungated read); the
other four have none. (3) `realized`, `window_size = "5m"`, a halt from 9:00 to 10:00: the row at 10:00 reports
the 8:55 to 9:00 variance with a full `weight_sum`, so no floor can tell it from a live window.

First principles. Two models cite rule 8 for opposite readings: `isotonic.rs:876-877`, "the rows out of a clock
window by now leave before the row is read, and `n_eff` is the weight of the rows it reads (hard rule 8)", and
`expectile.rs:1777-1779`, "a clock window's before the rows that leave at the row, as `n_eff` is: hard rule 8".
Rule 8 gives its own reason for the window clause: `n_eff` is the weight inside the window
"because that is what the fit is read from". So the rule is one sentence: the weight a row reports, and every floor
it is held to, is the weight of the rows its reported fit is read from. The analogy to "before its own decay" that
`expectile.rs:1778-1780` draws does not carry, as M16-5 says: a decay scales every sum alike and moves no fit, a
trim changes which rows the fit is of. The 2026-11-23 defect ("a row reporting `weight_sum` 5 against a floor of 3
was withheld with no reason") was a report and a gate that disagreed; it was fixed by moving the gate to the
report, and the principle moves the report to the fit instead.

Which rows the fit is read from is then the one choice left, and the row-holding models should make it one way.
The window's stated guarantee is "nothing older than `window`" (`window.rs:4-5`), and a read at `t` of rows older
than `t − window` breaks it on the row the user reads; `realized`'s and `power_variation`'s rings hold the stamps
and can trim before the read as the other seven do. The snapshot-ring models read a fit solved on a cadence, whose
age is the cadence's and is documented; they stay, with fit and weight agreeing as they do today.

Fix. (a) `hawkes` and `expectile`: report and gate on the trimmed weight in `step` and in the read ahead (M16-5's
fix), keeping the report and the gate one number. (b) `realized` and `power_variation`: trim at the row's stamp
before the read, add both to `reads_at_stamp`, and say in the CHANGELOG which rows move (the rows after a gap
longer than the window). (c) The stream stops reading a second weight: the step carries the per-target weights the
model gated on (a reused vector in `Step`, or `target_n_eff_into` taking the row's stamp), which removes
`trims_below`, closes M14-5 at its root and makes the reason `below_min_weight` in failure (2). (d) Rule 8's text
gains the sentence above. Tests: failure (1) on each model of rows three and four, both sides of the floor;
failure (2)'s reason.

### M22-4 PRINCIPLE (settles M14-5): a model's place on the clock is written seven times, and the copies disagree

By reading. `clock_span.rs:85-117` (`Place`); `expectile.rs:642`, `isotonic.rs:280`, `ddsketch_model.rs:251`,
`krls.rs:467`, `corrchange.rs:942` (five private `Clock`/`SpanClock` structs: `own`, `counted`, `read`, `on_rows`);
`audit.rs:1792-1806` (`clock_ahead`, a `Place` with a last stamp kept beside it); `since.rs:35` (`Since`, the
cadences'); `model.rs:1000-1008` (`stamp_next`'s contract).

The sweep M14 asked for. Twenty-seven models implement `target_n_eff_into`; `dependence` is the only one that
calls `Place::peek` in it (`dependence.rs:2025-2040`), the rest return stored weights. The other reads that peek
with no stamp handed are `predict` in `ewm_moments.rs:2179` and `dependence.rs:1999`; the bank does not reach them
under a window (it calls `predict_at`, `stream/any_model.rs:333-352`), a direct caller of the trait does. So
M14-5 is one live defect, and its cause is `Place` itself: with no stamp handed, `peek` returns
`Stamp::from(own + d_clock)`, the clock summed from the steps, which starts at 0, while the ring it is compared
with holds the stream's stamps (`Raw(value, removed)`, `Int`, `Ns`). Nothing in the type says the two are other
units.

The five `Clock` copies answer the same question another way, and rightly: a read ahead is taken from the last
stamp handed, moved on by `d_clock` (`crate::since::back_by(last, -d_clock)`), and only a model never handed a
stamp reads its summed clock. `audit` rebuilt that answer around `Place`. And the copies have drifted:
`isotonic`, `expectile` and `ddsketch` record a zero-weight row's stamp and add its step to `own`
(`isotonic.rs:834-841`); `krls` under a clock window returns before either (`krls.rs:763-768`), so for a direct
caller its window's clock runs slow by every zero-weight row's step and its next read ahead is taken from the wrong
stamp.

First principles. The user's question of 2026-11-21 ("Should clocks and decay all be implemented in more shared
code so they all work the same way") was answered yes, and PLAN 539 says "models that keep a clock of their own
... read it from that type". Task 538 built `Place` and `HeldCap` as that type; the windows added after it did not
use it because its read ahead was the wrong one. One type, in `clock_span.rs`: the summed clock, the last stamp
handed, the stamp for the next row; `peek(d_clock)` is the stamp handed, else the last one moved on by `d_clock`,
else (never handed) the summed clock; a zero-weight row moves the clock and keeps nothing. The five structs and
`clock_ahead` become it.

Fix: that type, adopted by every model that holds a `Place` (19 fields today) and by the five copies; `Place`'s `own` is already state, and
the last stamp is a field written when set (the copies write theirs today, so `isotonic`, `expectile`, `ddsketch`,
`krls` and `corrchange` move no byte if the names are kept). M14-5's own fix is then M22-3 (c).

### M22-5 PRINCIPLE (settles M19's `krls` pointer): `window_size` on a stream with no clock column means two things

By reading. `isotonic.rs:455-464` (`window_key`: on the row clock "the count of the rows that counted"),
the same in `expectile.rs`, `ddsketch_model.rs`, `krls.rs:587-593`, `corrchange.rs:936-941`;
`clock.rs:656-657, 772-775` (the stream's row stamp: `Exact::rows` moves on every row, a skipped one too);
`dependence.rs:2016-2019`, `ewridge.rs:4576-4581`, `robust.rs:2960-2965` (the handed stamp is the key);
`rheon-polars/src/stream/model_cfgs.rs` (every kind's `window_size` becomes `window_clock`).

`krls` is not alone, and "`Isotonic`'s rule" is the departure: `isotonic`, `expectile`, `ddsketch`, `krls` and
`corrchange` ignore the stamp `stamp_next_on_rows` hands and key each row by their own count of the rows that
counted. Every other windowed model keys by the handed stamp, the stream's row number, which counts a skipped row
(a null feature or a null weight), as PLAN 539 rules ("a skipped row still moves the clock") and as the same
stream's decay does: the row after a skipped one is handed `d_clock = 2`.

Failure. No clock column, `window_size = 3`, rows 1 to 3 learned, row 4 with a null feature, row 5: `ewridge` and
`dependence` read row 5 against rows in `(2, 5)`, row 3 alone; `isotonic` and `krls` key row 5 as 4 and read
`(1, 4)`, rows 2 and 3. Where one of the five also decays, its weights decay over two rows and its window moves
one.

First principles. A stream has one clock. Rule 9 (a zero-weight row counts in no clock) is already kept by the
stream, which never steps such a row and never moves the row stamp for it, so the private count buys nothing
through the bank and differs from the row clock exactly where the row clock has a ruling. The reason the copies
give ("a row of weight 0 counts in no clock, so on the row clock it is no step") is about a direct caller who
steps zero-weight rows, and that caller hands the stamps.

Fix: on the row clock the key is the handed stamp, as on any clock (with M22-4 the `counted` field goes); a test
with a skipped row holding the five to `ewridge`'s rows. `krls`' reported weight under its window is the trimmed
one (rule 8's window clause holds there); what it lacks is in M22-3's last column.

### M22-6 PRINCIPLE (settles the compact-encoding rule, M1-8 and M17-3): 31 structs break it, 6 of them already at 2.0.0; retire the positional encoding rather than patch two

`crates/rheon-core/tests/state_encoding.rs:1-20` (the rule, "crate-wide"); the sweep
`M22-evidence/skip_sweep.py`, `skip_sweep.out` (3d174eac1) and `skip_sweep_v200.out` (v2.0.0), a syntactic pass
over every derived `Serialize` struct in `rheon-core/src` for a `skip_serializing_if` field that is not the last
written, or more than one; `bocpd/review_tests.rs:213-239` and `hmm/review_tests.rs:368-395` (two of them already
pinned, `should_panic`); `docs/records/REVIEW-2026-11-23-OUTCOMES.md:232-244` (left for the user, recommendation
(a) keep); `tests/model_contract/common.rs:163, 235`, `model_contract/generated.rs:533-541` (the contract restores
every model through the positional encoding). *By reading*, on serde's derive and the crate's own account of the
failure.

The sweep's list (struct, the skipping fields):
- already at 2.0.0: `clock.rs:892` `ClockState` (`skipped_elapsed`, `exact`, `pending_int`: every bank
  stream's clock, which holds `exact` and no skipped time, does not read back positionally), `clock.rs:578`
  `Exact`, `breaks.rs:109` `Breaks` (ten), `conformal.rs:87` `Conformal`, `specification.rs:136` `Specification`,
  `stats.rs:184` `EwQuantile` (2.0.0 had a seventh, `calibration.rs`'s `Coverage`, since changed);
- added since: `audit.rs:1466` `AuditHllState` (M17-3), `bocpd.rs:1311` `Bocpd` (five), `conformal_variants.rs:135`
  and `:561`, `corrchange.rs:873`, `:942`, `:991` (eight), `drift/adwin.rs:127`, `ewm_moments.rs:357` and `:1011`
  (five each), `expectile.rs:232` and `:493`, `ftrl.rs:245`, `garch/series.rs:24`, `glm.rs:356`, `:543`, `:621`,
  `kalman/smooth.rs:167` (M1-8), `robust.rs:873`, `scores.rs:79` and `:215`, `spectral.rs:164`, and the three
  hand-written `Out` tails of `ew_cov` and `ew_class` (`ewcov.rs:2179, 2632`, `ewclass.rs:195`; I did not trace
  their readers).

Where two skipping fields have one type (`Breaks`' `p1`/`p2`, `ring1`/`ring2`) the positional read does not fail:
it puts the later field's value in the earlier field.

First principles. A rule kept by one model's test and broken by 31 structs, among them the clock in every bank
file since 2.0.0, is not a rule the crate has. The two ways to make it one are to write every field always, or to
say that a state is read by name. Writing always costs bytes in every state for fields that are nearly always
empty (`ClockState` alone gains three named fields a group, about 60 bytes, 60 MB at a million groups), which is
why each of these fields skips; and it moves six released layouts. No file the library writes is positional,
`rheon-bench` only counts bytes with it, and `skip_serializing_if` is unsound in every non-self-describing format
by serde's own documentation, not in this one alone. So the principled answer is the record's (a), taken for the
whole crate and made a statement instead of a silence: a state is serialized by name (named msgpack, or JSON
through `tagged`), and the positional form is not supported.

Fix. Say so on `State` and in `state_encoding.rs`'s header in place of the rule; restore by name in
`common.rs:163, 235` and make `generated.rs`'s `contract` the named one (today a kind passes the positional
contract only while its probed configuration skips nothing in the middle, so `bocpd` is probed without a warm
span and `ewm_moments`' window needed `contract_named`); delete the two `should_panic` tests, which pin a form the
crate does not offer; keep `state_encoding.rs`'s named halves. For the two pointers: `Smoother::next` becomes
`#[serde(skip)]` as M1-8 says (it is never state, in any encoding); `AuditHllState` needs no change, and M17-3's
"write both always" should not be taken.

### M22-7 BUG (low): a refused row's `extra` is NaN for five variants and left as it was for `Huber`

`crates/rheon-core/src/model.rs:672-682` (`_ => {}`), against `:669-671` and the trait's rule 3 (`:839-842`: "NaN
in every slot and in `extra`"); `tests/model_contract/unusable_values.rs:170-181` (`Some(_) => false`);
`tests/model_contract/generated.rs:449-474` (`equal`: `_ => false`). *By reading.*

`reports_nothing` fills `Lasso`, `VectorAr`, `Kalman`, `Krls` and `EwRidge` and passes `Huber { scale }` through
its wildcard, so a `huber` with `emit_scale` stepped directly with a NaN feature reports a null prediction beside
a scale. The contract's own checker returns `false` for `Huber` and for `EwRidge`, and `equal` returns `false` for
two equal `EwRidge` extras, so the suite passing means neither variant is probed with an unusable feature, and
`ewridge` with `evidence` is in no proptest (no `evidence: Some` in the contract). The bank skips such rows before
the model, so this reaches a direct caller only.

Fix: match `Extra` exhaustively in `model.rs` (inside the crate `non_exhaustive` asks for no wildcard), fill
`Huber`; give both test helpers every variant and no wildcard; probe `huber` with `emit_scale` and `ewridge` with
`evidence` in `refuses_unusable_values` and the proptest.

### M22-8 DOC: the trait still says a zero weight "advances the clock", and what a directly stepped zero-weight row does differs by model

`crates/rheon-core/src/model.rs:822-823`, `:871-874` (the doctest), `:827-836` (rule 2: "its `d_clock` ages the
state as a zero weight does"); CLAUDE.md rule 9 as restated 2026-11-21 ("leave the clock where it was"; PLAN 539);
`realized.rs:634-646`, `krls.rs:763-768`, `isotonic.rs:834-841`.

The two are reconciled in the stream (`stream/weightless.rs`: a zero-weight row is scored by `predict` and never
stepped), and the trait says nothing of it. A user of the published crate who steps `(x, y, 1.0, 0.0)` on a row
clock gets the old rule: the state ages a row. And what else such a step does is each model's own: `realized`
trims its window at the row, `isotonic` moves its clock and counts no row, `krls` under a clock window moves
nothing.

Fix: state the core's contract in the trait once ("`step` with weight 0 ages the state by `d_clock` and learns
nothing; to give a zero-weight row no place in any clock, score it with `predict` and carry its step into the
next row's `d_clock`, as the stream does"), correct the two sentences, and hold it in the contract: for every
kind, a stream with zero-weight rows scored by `predict` and their steps carried equals the stream without them,
to the bit (the core-level half of `rheon-polars/tests/zero_weight.rs`).

### M22-9 TEST: the contract never hands a stamp, and three of its roll calls do not call the roll

`crates/rheon-core/tests/model_contract/` (no `stamp_next`, `stamp_next_on_rows` or `Stamp` in its 10,193 lines);
`more_models.rs:241-361`; `common.rs:163, 235`; `recovery_since_2_0.rs:404-410`.

1. Every probe steps a model on its own summed clock, a path no bank stream takes. So `stamp_next`,
   `stamp_next_on_rows`, `predict_at`, `clock_next`, `take_state_warning` and `state_over_cap` have no contract,
   and M14-5, M22-3's failures and M22-5 pass it. Add one stamped pass for every kind with a clock span: a number
   clock that starts below zero (M14-5's case), a temporal one (`Stamp::Ns`), and the row clock with a skipped
   row; under each, `predict_at` equals the step, the accessor and the per-target weights equal what the step
   reports and gates on, and a save at any row continues to the bit.
2. `every_per_target_weight_is_the_rows_that_carried_that_target` says "the list is held to the models that say
   they keep one, so a new one is not left out". The list is written by hand and holds 12 kinds; 27 implement
   `target_n_eff_into`. Not held: `tdigest`, `power_variation`, `realized`, both Hoeffding trees, `dist_fit`,
   `ew_class`, `vector_ar`, `ar`, `spectral`, `expectile`, `ddsketch`, `garch`, `sarima`, `glm`. Review S11's
   defect (the shared weight returned for every target) is open to each. Drive it from `PROBED`: a kind whose
   accessor returns `true` and is not in the list fails.
3. The probe's restore and the proptest's are positional (M22-6).
4. `RECOVERY_PENDING` holds `glm` with its numbers (a slot predicting 1.1e13 where its twin predicts 0.29,
   30,000 rows after a target at the bound). It is an open bug carried in a list; M8's fixer should confirm it
   leaves the list.

### M22-10 TEST: cases this part's own tests lack

- `clock.rs`: `skip` is tested on accepted rows of one session. Not tested: a stale row that is not accepted
  (`accept = false`, with time already pending), a stale row after a session change, a stale row while a gap
  past `gap_cap` is pending, and `refusal` under `skip` held to `advance_stamped` over a stream (the test holds
  only `last_clock`).
- `clock_drift.rs`: no gap past a few half-lives (M22-1); the oracle in Rust is a two-pass sum in doubles, which
  fails with the code past 50 half-lives, so the gap case needs exact arithmetic (`crate::oracle`'s big floats).
- `clock_steps.rs`: the Kish threshold `64 ε` is copied into the brute force (`:244`), so both sides of it are
  not held by anything independent; one case just inside and one just outside, from the definition.
- `bars.rs`: `Crossing::step` adds with `Expansion::add`, which overflows in its two-sum past `2^1020`, where
  the aggregates beside it use `add_checked` (`rheon-polars/src/bars.rs:310`). The caller passes no quantity past
  1e100 (`usable`), so no stream reaches it; a `debug_assert` on the quantity in `step` and a case at the input
  bound would hold that, where today only the caller's filter does.
- `tagged.rs`: a state with an `#[serde(untagged)]` enum holding a NaN (`drift/detector.rs:144`,
  `garch/horizons.rs:145`, `sqsum.rs:194`) is the case the module says the wrapper cannot reach; no test shows
  the export's read-back refusing it, or those fields annotated.

### M22-11 DOC: smaller statements

- `clock.rs:1749-1754` (`StepBack`'s doc) and `:1565-1571` (the step's comment) describe two policies; there are
  four since `skip`.
- `clock_span.rs:1-24`, `clock_steps.rs:1`, `clock_drift.rs:1` and `philox.rs` cite PLAN tasks and "rule 8/9" in
  module docs of a published crate; whether Rust module docs fall under the no-plan rule is X4's (M16's pointer
  asks the same of `bocpd.rs`).
- `philox.rs:5-6`: "matches `numpy.random.Philox` to the bit" is true of the block function at a given counter
  and key; numpy increments the counter before its first block, so say which counter reproduces which draw.
- `hasher.rs:17-22` says nothing may compare two keys by this hash alone; `rheon-polars/src/stream/build.rs:19-39`
  makes the Philox slot and group coordinates from it. The consequence is two groups whose keys differ by a
  trailing byte equal to a short tail's length sharing a draw stream, which no text key does; say in `build.rs`
  that a draw stream's identity is the hash, with that collision named (pointer for M7's fixer, beside M7-1).
- `python/rheon/polars/ops.py:3190`: the comment "the lag grows by 0.5 a row: 0.5, 1, 1.5, 2" sits over an output
  of `[0.5, 0.75, 1.0, 1.25]`; say that the output is the running mean of those lags.

## Checked and found sound

- `clock.rs`, `skip` and `skip_or_reset`: the skip returns before the exact clock, the pending time and the
  previous row are touched; the decision is `step_back`'s, on the integers where the clock is one; `refusal`
  puts the previous clock and session back; a repeat is a step of 0 under all four policies.
- `Decay::past_half_life` against `factor < 1/2` on both spellings; `portable_factor`'s special cases are
  `factor`'s; `Stamp::since` on each form; `removed_times`.
- `advance_scoring` leaving the last clock on a late row: right, and reached only by tests (the stream scores on a
  copy of the clock, `stream.rs:3237`).
- `window.rs`: `Product::take`'s new branch keeps `m` in `(2⁻⁵¹², 1]` for every normal factor (derived); the
  centred `truncated_mean` is the uncentred form's algebra.
- `comp.rs`: `step_toward`'s two forms are one quantity; at `a = 0` the pair is the first row's to the bit;
  `Cross::advance` forms `a` only where `b ≥ 1/2`.
- `clock_span.rs`: `span_reached` on the three stamp forms, both sides; `HeldCap` (warn once past half, refuse
  past the cap, nothing after); `check_max_state_bytes`. The "`D` is `D + 1` rows on a unit clock" convention is
  stated in every builder that takes a span and is the fencepost of a span that begins at a row.
- `clock_steps.rs`: the five statistics against the definition; a count is the weight of a moments state that
  learns only its steps; rule 9 (no division at `W = 0`); the state is one fixed summary. 552: every withholding
  is a condition (`W = 0`, Kish's denominator), no row count.
- `clock_drift.rs`: West's update is the weighted least-squares sums in exact arithmetic (derived); rule 9 at the
  head of a stream; 56 bytes, fixed. Its one defect is M22-1.
- `tagged.rs`: every serializer and deserializer method forwards through the wrapper (options, newtypes, the four
  compound kinds, maps' keys and values, enums' four variant kinds); msgpack is untouched; a string that spells a
  tag stays a string; `serde_json` has `float_roundtrip`, so a finite float reads back to the bit.
- `humanfloat.rs`: the NaN tags are exact to the bit and read back; `cautious` bounds a claimed length's
  reservation; the new nested-option module against the bare type's msgpack bytes.
- `philox.rs`: the round function, multipliers and Weyl constants are Random123's; the three known-answer vectors
  are its `kat_vectors`; AS 241's 48 coefficients are Wichura's; `ppnd16` agrees with `scipy.stats.norm.ppf` to
  4.6e-16 over the test's points and both ends of the open-uniform grid (`ppnd16_check.py`); `u01_open` is an odd
  multiple of `2⁻⁵³`, so `1 − p` is exact. The draw counter's design is M7-1's.
- `bars.rs`: the three kinds against their definitions; a refusal leaves the state as it was (the expansion's form
  is canonical, `exact.rs:28-45`, so adding back is exact); a missing quantity adds 0; 537: at most 40 parts.
- `model.rs`: the new trait hooks default to no-ops and are documented; `ModelState`'s new variants are appended
  and each has a `kind`; `every_model_state_variant_is_probed_here` holds the enum to the probes.
- `gaps.rs`, `stats.rs`, `specification.rs` (the 2026-11-23 fixes): a row whose powers overflow only ages; the
  autocorrelation's mean after a forgetting step is the row; the weight checks on a restored accumulator.
- `warmup.rs`: `w2_scale` is one skipping field and last; the count at weights whose squares underflow.
  `WARMUP_ROWS` as a row count is M6-3's.
- `oracle.rs`: `project_qp` by its KKT systems through faer's LU, `decayed_error`, the 512-bit `Recursion`,
  `standardized` at 2,048 bits and `ks_equal_tail` in integers share no arithmetic with what they check.
- `boundary.rs`, `runs.rs`, `seqtest.rs`, `hasher.rs`, `lib.rs`: the changes are a test tolerance with its
  derivation, a shape check, two test configurations, a documented collision with a test, and exports.
