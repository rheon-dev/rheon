<!-- kind: record -->
# TIME-RULES

The user, 2026-12-09: "Agreed with the fable time decisions". This record is Fable's suggestion of 2026-12-08, adopted whole: the eight rules for time and its answers on PLAN 669-672, the running-sum models (option A), the second age clock, `gap_cap` and `label_clock` on a float clock. Probes and the theory it was read against: `.claude/coord/time-theory/`.


Fable, 2026-12-08. Analysis only: no repo file changed, nothing built. Read: THEORY.md and its
probes, both literature notes, my note of 5 December (`.claude/coord/667/DESIGN.md`), PLAN 667 to 672 on rheon/main 863fdfda4, the
decisions page, CLAUDE.md rules 2, 3, 8, 9 and "no row counts".

## The suggestion

**A row's age is counted up to the row being predicted. A delay decides when a row is learned, and
nothing else.** A window then needs no rule of its own under a delay: it holds the learned rows
younger than `window_size`. Under an embargo that is the rows aged from `embargo` to `window_size`,
and a `window_size` no longer than the embargo is refused.

Rule 8 already says this where there is no delay, and 670 and 671 are worded this way. 669 is not,
and I now think my advice to build it was a mistake.

## A row's three times

- **Predict time `p`**: the row's own clock value.
- **Known time `k`**: when its target may be used. `p` with no delay, `p + embargo`, or the row's
  `label_clock` value. It is an input only.
- **Learn time `l`**: the first row of positive weight at or after `k`. The row is learned just
  before that row is predicted. With no delay, a row is learned just after it is predicted.
- **Age** of row `r` when row `s` is predicted: `p(s) - p(r)`, where a step longer than `gap_cap`
  counts as `gap_cap`. Neither `k` nor `l` is part of an age.

## The rules

1. **Known.** A prediction uses a row's target only if that row has been learned, and no row is
   learned before its `k`. A `k` equal to the predicted row's `p` counts as known. A row's own
   target never counts.
2. **Order.** Rows are learned in order of `k`, and rows with equal `k` in the order they arrived.
   With no delay, each row of one instant is learned before the next is predicted.
3. **Decay.** A learned row counts `weight * 0.5 ** (age / half_life)`. On `rls` one step's decay
   stops where it would take the rows held, `n = W / m` at their mean weight `m`, through
   `L = min((k - q) / 4, (n_kish - 1) / 2)`: it is then `L / n`, for every sum of the fit, and
   `weight_sum` is no less than the fit's own weight. An even clock at equal weights never reaches it. On
   `dynamic_factor` it stops where Kish's count of the rows held, the new one of weight `w` in it,
   would fall under the smaller of `K`, the count its start is first tried on, and the count already
   held: `(f V + w)² = k (f² V₂ + w²)`, `k = min(K, V² / V₂)`; `weight_sum` takes the same factor.
   Only a model that has started at estimated parameters stops: while the start buffers, and at
   given `params`, a step's decay is whole. `weight_sum` leaves out the
   part of the age every learned row shares, because `min_weight` reads the weight before the row's
   own decay (hard rule 8) and that shared factor cancels out whenever every term in the fit scales
   with `W` (including `ridge_scale="sum"`, whose `prior_scale` decays with `W` just like `rls`).
   When `ewridge` carries a non-decaying `prior_weight` beside a finite decay (`half_life` finite
   or `lam < 1`), the shared factor does not cancel: the fit a row is predicted with is the
   documented system at `W` decayed to that row's `p`. Due solves defer to the next read and solve
   at the decayed `W`, and a read also re-solves whenever the clock alone moves the data's share
   `W / (W + tau)` by more than the schedule's share since the last solve; `weight_sum` is
   untouched.
4. **Window.** A window holds the learned rows whose age is under `window_size` (or equal to it
   under `closed="both"`). `weight_sum` is their weight. When it holds no row, the prediction is withheld with a reason.
5. **Weight 0.** A row of weight 0 is predicted by rules 3 and 4 at its own `p`. It teaches
   nothing, releases no held row, and moves no clock.
6. **Reach.** A model that forecasts ahead (`holt`, `kalman`) forecasts from the newest learned
   row's `p` to the predicted row's `p`.
7. **Breaks.** A step longer than `gap_cap`, or a session change, is a break. Across it a fit keeps
   what it learned and ages by `gap_cap`. Lags and window operators, which describe the last few
   rows, start over.
8. **Floats.** A delay is checked as a difference of two clock values, never by forming
   `p + delay`.

For a model that is a sum over rows, a test can check one sentence: the fit under any delay is the
fit with no delay, less the rows not yet learned.

## Example

Clock `t = 0..7`, equal weights, `window_size=4`. The model is the mean of `y`, which is 0 except
row 1 (10) and row 2 (100). Labels are known at `t + 0.5`, except row 1's at 3.5 and row 2's at 6.5.

| row predicted | rows learned by then | of those, under 4 old | these rules: `weight_sum`, `pred` | today |
|---|---|---|---|---|
| 4 | 0, 1, 3 | 1, 3 | 2, 5.0 | 3, 3.33 |
| 5 | 0, 1, 3, 4 | 3, 4 | 2, 0.0 | 3, 3.33 |
| 6 | 0, 1, 3, 4, 5 | 3, 4, 5 | 3, 0.0 | 4, 2.5 |
| 7 | 0 to 6 | 4, 5, 6 | 3, 0.0 | 6, 18.33 |

Row 1 is learned late, at 3 old: it is in the fit at row 4 and gone at row 5. Row 2 is learned at
5 old and never enters. Until PLAN 670 a window kept a row by its label time, so row 7 was
predicted from six rows in a 4-unit window, three of them 4, 5 and 6 old; since 670 it is
predicted from the rows the table names.

With `embargo=2` in place of the label times, row 7 has learned rows 0 to 5, and the fit holds
rows 4 and 5. Today `krls` holds those 2 and `ewridge` holds 4 (rows 2 to 5). With no delay the fit
holds rows 4, 5, 6. Today `krls` holds those 3 and `ewridge` 4.

## Answers

"Running-sum models" cut a window by subtracting an older copy of their sums (`ewridge`, `lasso`,
`ar`, `vector_ar`, `ew_cov`, `ew_class`, `marginal`, `spectral`). "Row-keeping models" keep the
window's rows (`krls`, `isotonic`, `expectile`, `ddsketch`, `ewm_moments` and six more).

- **669: don't build it.** The row-keeping models are already right under `embargo`: they hold the
  rows aged from `embargo` to `window_size`. Their fault is silence when that span is empty. So
  refuse a `window_size` no longer than the `embargo` when the bank is built, and say to lengthen
  it. *Cost:* a small check. No output moves, no state field, and the 52nd exception lapses.
- **Running-sum models: option A.** Cut their window at the row predicted: move the step that drops
  old rows, and any solve that is due, from after a row is learned to before the next row is
  predicted. Rule 8
  says so today. Under an embargo, B leaves the two groups a whole delay apart (4 rows against 2
  above), and C brings back the stale fit after a halt. *Cost:* every windowed spec of these eight
  models moves, by one row on an even clock with no delay and by the delay under `embargo`. A spec
  with `window_size` no longer than `embargo` that fits today is refused. A rule-5 exception for
  the fixtures. Work in the shared window code and the eight models' prediction code. Speed not measured.
- **671: do.** It is rule 4's last sentence, under every delay. The no-delay build on `win-669` can
  land now, and the rest comes with A. *Cost:* outputs move after a halt longer than the window.
  No state.
- **670: do, as you answered,** with the window cut at the row predicted like every other. A label
  learned after its row is `window_size` old never enters, and `summary()` should count it. Your
  first answer (keep label time) goes. *Cost:* every windowed spec under `label_clock` moves. The
  large build PLAN 670 describes, a rule-5 exception, not measured. Rows with slow labels count for
  less, as under `half_life` today. Where the delay depends on the target, the fit leans toward
  fast labels, and the guide should say so.
- **672: do.** It was never put to you. Three edits: the rule text is the eight rules above. Drop
  the `model_clock` field, which would always equal the row's own clock. The test that the delays
  agree becomes "`embargo=d` equals `label_clock = clock + d` to the bit, windows included", beside
  a statsmodels weighted fit over the rows learned and under `window_size` old. *Cost:* tests, docs,
  one field. `rp.stream.embargo` dates a row at its known time, so its window holds one delay more.
  Its docs should say so.
- **Second age clock: keep deferred, build after these rules.** It then adds one column and no
  rule: order, `k` and `l` stay on the real clock, and age reads the age column. Under 669 it would
  also need a lookup, because 669 subtracts a real-time delay from an age. *Cost:* the page's
  estimate, not re-estimated.
- **`gap_cap` in operators and bank: change neither, keep the name, fix the docs.** A fit describes
  a relation that outlasts a halt. A window feature describes the last few minutes, which a halt
  interrupts. State rule 7 in both places. *Cost:* docs.
- **`label_clock` on a float clock: no guard.** The rounding happens in the user's column. To the
  bank, a rounded `clock + d` is a label truly known early, and a guard would also hold back honest
  labels that equal a clock value. Keep the doc rule and show the check (print `label - clock`).
  *Cost:* none.

Order: 672's tests first, then the refusal and 671, then A with its measured cost, then 670.

## Where I disagree

- **My note of 5 December, on 669.** I wanted `window_size` and `embargo` not to affect each other.
  That gives the delay a second job, which only has a meaning when every row shares one delay.
  With one shared delay the two readings are the same fits with `window_size` written longer by the
  delay, so nothing is lost. With a delay per row, only "age up to the row predicted" means
  anything. It also needs no stored field.
- **My note, on label-time windows.** You re-opened it and you were right: under this rule it is
  no exception.
- **THEORY's rule 4** ends a window at the newest learned row's clock value plus the time since
  its label arrived. Rows at 0 to 9, then one at 14, `window_size=4`: if row 9's label came at 9.5
  the window ends at 13.5 and is empty, and if it came at 14 it ends at 9 and holds rows 6 to 9.
  The model has learned the same rows in both.
- **THEORY's option B** changes rule 8's text to fit the models. I would change the models.
- **THEORY on `gap_cap`.** Not opposite meanings: both treat a long step as a break, and differ in
  what a break leaves standing.
- **Note A** says ending a window one delay back has no precedent. Walk-forward splitters do it
  (scikit-learn's `TimeSeriesSplit(max_train_size=, gap=)`). Both readings are in use. I choose the
  one that still works with a delay per row, as Pham 2022 and Prati 2026 do.
- **Note B** says stream systems support 669 because they read a window once all its rows have
  arrived. With one shared delay both windows hold only learned rows, so that does not choose.

If you keep 669: store the field, still cut `label_clock` windows at the row predicted, and accept
that `embargo=d` and `label_clock = clock + d` differ by one delay under a window.

## Not verified

- No cost is measured. "A needs no new state and no extra solve per learned row" is my reading of
  `crates/rheon-core/src/window.rs`. Whether a row that is only predicted re-solves is open.
- 670's cost is my arithmetic of 5 December. I did not read `win-669`.
- The example's "today" numbers were run today, read-only, on the 863fdfda4 wheel (`ewridge`,
  `krls`), with
  `/private/tmp/claude-501/-Users-hgilde-dev-polars-online/1500c11d-aa39-4246-b368-45247642bebb/scratchpad/fable-time/ex.py`.
  The other column is by hand. Six running-sum and six row-keeping models are taken from
  shared code, not run.
- Pham's equation 5 and Prati's sizing rule were checked in the extracted text. Tecton's pages were
  not re-read, and the scikit-learn signature is from memory.
