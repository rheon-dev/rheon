<!-- kind: reference -->
# Glossary

Canonical vocabulary for reading and writing rheon documentation, docstrings, and diagnostic messages (errors and warnings). Look up unfamiliar terms here, and choose these exact words when writing about the library.

Examples use three import aliases: `rp` for `from rheon import polars as rp`, `rheon` for `import rheon`, and `pl` for `import polars as pl`.

| section | what it covers |
|---|---|
| [The model bank and what it reads](#the-model-bank-and-what-it-reads) | specs, model banks, streams, queries, frames, chunks, targets, features, weights, groups, nulls, and skipped rows |
| [Time](#time) | clocks, clock units, decay, `gap_cap`, half-lives, `lam`, sessions, steps back, resets, clock breaks, and embargoes |
| [Fitting a model](#fitting-a-model) | models, fits, learning, out-of-sample predictions, residuals, coefficients, running sums, Grams, solves, refits, hard windows, window operators, bounded EWMAs, formula targets, and diagnostics |
| [Warm-up and readiness](#warm-up-and-readiness) | warm-up, gates, withheld predictions, readiness warnings, `weight_sum`, `settled_frac`, and seeding |
| [Grids](#grids) | grids, grid points, instances, and slots |
| [What a bank writes](#what-a-bank-writes) | output columns, fields, and evaluation scores |
| [Saving and serving](#saving-and-serving) | states, saved states, resuming, serving, closed groups, and the command line |
| [Words kept out of user-facing text](#words-kept-out-of-user-facing-text) | internal Rust, test, and Polars terms replaced in user-facing writing |
| [Why the contested words were chosen](#why-the-contested-words-were-chosen) | naming rules and rationale for every chosen term |
| [Spelling](#spelling) | American spelling rule and retired British variants |

**Use the canonical words from the topic tables on every page** (from [The model bank and what it reads](#the-model-bank-and-what-it-reads) through [Saving and serving](#saving-and-serving)). Varying terms for style misleads readers into looking for distinct concepts.

*Every page* covers the README, `llms.txt`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, every guide and map under `docs/`, Sphinx pages under `docs/reference/`, docstrings, and messages. Guides include user guides ([docs/README.md](README.md#guides): *Start here*, *Tutorials*, *How-tos*, *Reference*, *Explanations*) and contributor guides ([docs/contributing/README.md](contributing/README.md): *Changing the library*, *Writing the documentation*, plus `CONTRIBUTING.md`, `SECURITY.md`, and `CODE_OF_CONDUCT.md`). Two document classes keep their original wording: `CHANGELOG.md` and historical records (the archive linked from [docs/README.md](README.md#records)).

**Avoid every retired word in a *replaces* column in the retired sense.** Readers encountering two words assume two concepts. Non-retired senses noted in each row stay allowed. Parenthesized numbers in a *replaces* column (and under [Why the contested words were chosen](#why-the-contested-words-were-chosen)) count occurrences of that retired sense across the README, user guides, public docstrings, messages, prose, and code comments. Search the docs before assuming an uncounted term is unused.

**Retired words and terms [kept out of user-facing text](#words-kept-out-of-user-facing-text) remain valid in six specific contexts:**

- **Code identifiers in backticks:** parameters, fields, columns, classes, methods, functions, modules, crates, and filenames (`lam`, `settled_frac`, `fit_predict_batches`, `RUNNER.md`).
- **Polars calls in code and paired prose:** code calls Polars functions like `pl.scan_parquet`, `collect`, and `collect_batches`. Prose instructing readers to call one names it in backticks beside its action: *end the query with `sink_parquet`, which writes the result to a file without holding it all in memory*.
- **Contributor guides:** internal code terms (such as *runner* or *accumulator*) stay allowed where a row marks them as code terms.
- **Direct quotations:** quoted passages retain their source wording.
- **Style examples:** guides illustrating retired phrasing may quote the retired word.
- **Anchored headings:** existing headings keep retired words until all incoming links are updated, because heading text defines the anchor.

**Error and warning messages may use only topic-table terms permitted by the *in a message* column.** Define any other library concept in plain words, because readers see messages without documentation open. Identifiers supplied by the user — such as a parameter name and its value — may always appear verbatim. The *in a message* column allows four forms:

| value | what it allows |
|---|---|
| yes | use the term directly in a sentence |
| yes, glossed | use the term with the short gloss in its row, since messages cannot assume familiarity |
| as `name` | use only the backticked code name (parameter, field, or column), never the everyday word |
| as `name`, if set | use `name` only when the reader set that parameter on the [spec](#the-model-bank-and-what-it-reads); otherwise name the parameter they set (such as `half_life`) |

## The model bank and what it reads

A model bank reads rows in arrival order, and each spec specifies which columns its model consumes.

| word | what it means | replaces (uses on 2026-11-05) | in a message |
|---|---|---|---|
| **spec** | the definition of one model fitted per group by a bank: model family, input columns, and time settings. `rheon.spec.ewridge("m", ...)` builds one whose name (`m`) becomes its output column name | *specification* (4), which is kept for the specification test (`emit_specification`), the [diagnostic](#fitting-a-model) that tests for structure the model's form misses; *model spec*; *configuration* of a model | yes |
| **model bank**, then **bank** | a collection of models (one per spec and [group](#the-model-bank-and-what-it-reads)) fitted together over the same rows, managed by `ModelBank`. Use *model bank* on first mention per page and *bank* thereafter. Use *a bank that starts with nothing learned* for a brand-new bank | *fresh bank* (8), since *fresh* does not say what the bank lacks | yes |
| **stream** | the sequence of rows a bank reads, in arrival order, regardless of total length | *source* (128) for the rows themselves. `source` stays where the API uses it, as a parameter of `rp.eval.grid_search` and other calls, and in `ConsumedSourceWarning`. There it names what a call reads from, such as a query, a frame, files or a saved state. *Stream* for the rows of one model: say *the model's rows* | yes |
| **query** | a Polars `LazyFrame`: a deferred chain of steps executed only when results are requested | *plan* (110), a word of Polars' own internals; *LazyFrame* in a sentence, where it is not naming the type | yes |
| **expression** | a Polars expression computing column values (such as `pl.col("x") + 1`). Query steps accept expressions, and [window operators](#fitting-a-model) return them. Gloss on first use per page or in a message: *an expression (a column computation, such as `pl.col("x") + 1`)* | | yes, glossed |
| **frame** | an in-memory Polars `DataFrame`. Parameters named `frame` (such as `rp.fit_predict`'s) accept either a query or a frame | *DataFrame* in a sentence, where it is not naming the type | yes |
| **chunk** | one slice of rows processed at once by a bank or `rp.stream`: `chunk_size` rows of a query or frame (`100,000` by default), or one frame from an iterator. Without `chunk_size`, a bank processes an in-memory frame in one chunk | *batch* (109), kept only in the name `fit_predict_batches`, in the parameter `batches` of `fit` and `fit_predict_batches`, and in code that calls Polars' `collect_batches` | yes |
| **target** | a column predicted by a model, or a [formula target](#fitting-a-model), listed in `targets=` | *outcome* (21), *response* (17), *label* where it means a target (12, as in *labels that arrive late*). *Label* stays in the API's names: `ew_class`'s `label=`, the column of its categories; `label_clock`, the column of the time each row's target becomes known; `bank.summary()`'s `labels_missing`, `labels_dropped` and `labels_outside_window`; and the `label=` of the internal helper for gradient-boosted trees, XGBoost's and LightGBM's word | yes |
| **feature** | an input column read by a model to predict a target, listed in `features=` | *signal* (10), *regressor* (7), *predictor* (1), *covariate* | yes |
| **weight** | how strongly a row counts in a fit: the column named by `weight=`, or `1` when omitted. In models storing [running sums](#fitting-a-model), weight `2` moves the fit identically to two weight-`1` rows at the same clock value, while Kish's effective sample size (`n_kish`, used by `max_error_inflation` in `ewridge`, `rls`, and `lasso`) counts it as one row. A weight-`0` row receives a prediction without the model learning from it or advancing its [clock](#time). Learned row weights decay along the clock ([decay](#time)) | | yes |
| **group**, **group key** | rows sharing one value of `group=`, each fitted by its own independent model. That value is the group key (matching Polars) | *partition* (3), since the API says `group=`; *key* alone, for a group's value | yes |
| **null** | Polars' empty-entry marker matched by `is_null()`. In features, targets, and weights, `NaN`, ±inf, magnitudes above `1e100`, and nonzero weights below `1e-100` count as null ([the range of numbers](DATA-QUALITY.md#the-range-of-numbers)). A null target still emits a prediction and advances the clock without learning that target (any model that still learns feature statistics states so in its docstring) | *missing value* | yes |
| **skipped row** | a row with a null feature or null weight. The model emits all-null outputs, learns nothing, and does not advance its clock — measuring the next non-skipped row's step from the previous non-skipped row. Counted in `bank.summary()` as `rows_skipped` | | yes |

## Time

Time-based parameters are expressed in clock units, while row-based parameters (such as `warm_rows`) always count rows regardless of the clock. Exponential decay runs along the clock.

| word | what it means | replaces (uses on 2026-11-05) | in a message |
|---|---|---|---|
| **clock** | the column named by `clock=` measuring distance between rows. Without a clock, consecutive rows in a group sit one clock unit apart | *timestamp column*; *time column* (1), as names for the clock, since the API says `clock=`. *Timestamp column* stays as a description of a clock that holds times, as in *a clock (timestamp column `ts`)* | yes |
| **clock units** | the unit used by clock-based parameters: numeric column units, duration strings such as `"5m"` for temporal clocks, or group row counts without a clock | | yes |
| **decay** | how a model down-weights older rows. Models keeping [running sums](#fitting-a-model) multiply accumulated weights by `0.5 ** (Δclock / half_life)` at each step, where `Δclock` is elapsed clock since the group's last non-skipped row (capped at `gap_cap`, or replaced by `session_gap` at a [session](#time) boundary). Step-based models (`sgd`, `pa`) decay only accumulated weights and feature scales, not coefficients | *forgetting factor* (1), since the API sets decay by `half_life` or `lam`. *Forget* stays an ordinary verb in an explanation, not a second name | yes |
| **`gap_cap`** | maximum single-step clock decay, required whenever `clock=` is set. Longer pauses (such as weekends) decay as `gap_cap` so one gap never erases history | | as `gap_cap` |
| **half-life** | elapsed clock distance over which a learned row's weight halves (`half_life=`). Setting `half_life=float("inf")` disables decay | *halflife* (54), an old spelling of the parameter | yes |
| **`lam`** | multiplicative per-clock-unit decay factor used in place of `half_life`, where `lam = 0.5 ** (1 / half_life)` | *λ* outside a docstring's update equation; *lam* as a bare word in a sentence (write `lam`); *lambda* for the decay (55), since *lambda* is also the lasso's penalty | as `lam`, if set |
| **session** | column named by `session=` marking boundaries such as trading days. Unless `group_close="session"` closes the span, crossing a boundary steps the clock by `session_gap` (or resets under `session_gap="reset"`). Rows between consecutive session changes form a *session span*, which emits as a [closed group](#saving-and-serving) under `group_close="session"` | | yes |
| **step back** | a row whose clock precedes the previous row in the same group and session. When `restart_after_step_back` is set and exceeded, the model resets (`bank.summary()` counts this in `clock_backwards`); otherwise the bank refuses the chunk upfront with an error naming the row. `predict` never learns, so steps back do not affect it | *goes backwards* (24) in a sentence; *out of order* (12) for a clock step. *Out of order* stays for a query whose row order Polars does not promise, the case `OrderNotGuaranteedWarning` reports | yes |
| **reset** | clearing a model back to an empty state. Triggered at session boundaries under `session_gap="reset"`, on steps back exceeding `restart_after_step_back` (counted in `resets` of `bank.summary()`), or by built-in drift detectors under `drift_action="reset"` | *restart* (50), kept only in the name `restart_after_step_back` | yes |
| **clock break** | a row where `gap_cap` clipped the clock step or a session boundary occurred. Lag-based models clear positional buffers here because the prior row is no longer immediately adjacent | *break* alone for this, since the API's `emit_breaks` and `break_wald` give *break* to a change in the process a model fits | yes |
| **embargo** | fixed clock delay between predicting a row and learning its target. Under `embargo="5m"`, rows wait five minutes after prediction before learning. When arrival times vary per row, use `label_clock` instead | *label delay* | yes |
| **known time** | the clock value from which a row's target may be used: the row's own clock, that clock plus `embargo`, or its `label_clock` value. A row is learned just before the first row of weight above 0 at or after its known time is predicted, and `emit_clocks=True` writes it as `known_clock` | | yes |
| **age** | the clock between a learned row and the row being predicted, each step counted at most `gap_cap`. Decay and a hard window read a row's age; its known time is no part of it | | yes |

## Fitting a model

Every model predicts a row before learning from it, and most models store compact running sums rather than raw rows.

| word | what it means | replaces (uses on 2026-11-05) | in a message |
|---|---|---|---|
| **model** | either a model family (`ewridge`, `kmeans`) or the fitted per-spec, per-[group](#the-model-bank-and-what-it-reads) object inside a bank, holding one [instance](#grids) per configured half-life. Matches scikit-learn's usage: name the family when it matters (*an `ewridge` model*), and say *the model* for the bank's live object | | yes |
| **fit** | noun: estimated model parameters (such as coefficients); verb: estimate a model across rows. Learning calls (`bank.fit`, `bank.fit_predict`, query `rheon.fit_predict`) fit all models in a bank, continuing from existing [state](#saving-and-serving) or `load_state=` (starting empty when omitted). Use *learn* for processing one row | | yes |
| **learn** | fold one row into a model's state (typically running sums) after predicting it, so it shapes subsequent predictions until dropped by a [hard window](#fitting-a-model) or a reset | *update* for this step, though *update* stays in *update equation*, the docstring section that states the step's equations; *train*; *teach*, as in *teaches the model nothing* | yes |
| **out-of-sample** | computed before learning the current row, so predictions and residual diagnostics never see the row's own target. Always hyphenate: *an out-of-sample residual*, *every prediction is out-of-sample* | *out of sample* unhyphenated (12); *honest* (10); *prequential* (5), a statistics term the reader is not assumed to know, except where a docstring names the prequential score and defines it | yes |
| **prediction** | a model's pre-learning estimate of a target on a row, written to `pred_<target>` | *forecast* (25); *score* as a noun for a prediction; *scored* for a row that is predicted, though the field `scored_clock`, the clock a row was predicted at, keeps the word | yes |
| **residual** | observed target minus its pre-learning prediction, written to `resid_<target>` | *error* where it means one row's residual | yes |
| **coefficient** | a regression weight on a feature or intercept, read from `bank.coef()` or the `coef` field | *beta* (83), apart from a finance example that defines *beta* itself. `beta` stays as the name of a column of `bank.marginal()`, a slope | yes |
| **running sums** | decayed sums and means stored in place of raw rows — all most models retain aside from [hard window](#fitting-a-model) snapshots and [refit](#fitting-a-model) buffers. Rows awaiting an embargo, `label_clock`, or [formula target](#fitting-a-model) window live in the bank rather than inside the model | *accumulator* (51), a word of the code | yes |
| **Gram** | sufficient co-moment sums kept by `ewridge`, `lasso`, and `ew_cov`: total weight, column means, feature co-moments, and target cross-moments, which determine every least-squares fit on those columns. Accessed via `bank.gram()` and fitted via `rheon.gram` | *sufficient statistics* (9) as a second name, kept only in a docstring's Notes as the statistics term; *running sums* where it means a least-squares model's Gram | yes |
| **solve** | computing regression coefficients from a Gram matrix on the `solve_every` schedule | | yes |
| **refit** | one-time exact re-estimation on a target's first learned rows (configured by `*_refit_rows`, such as `huber_refit_rows`) before continuing online learning. Each group reserves buffer memory on first sight; once `refit_budget` fills, subsequent groups skip refitting | *re-solve* for this step | yes |
| **local fit** | a fit with a finite half-life in a running-sums model, tracking recent behavior row by row — unlike `half_life=float("inf")` with no hard window, which weights all historical rows equally | | yes |
| **hard window** | a strict cutoff (`window_size=`) beyond which rows carry zero weight (rows at exact age `window_size` are excluded under default `closed="right"` and included under `closed="both"`). Implemented by subtracting stored running-sum snapshots taken per row or every `snapshot_every` clock units | *window* alone for this, since *window* also names a window operator's span; *windowed* for a model under `window_size`: say *under a hard window* | yes |
| **window operator** | an `rp.ops` function evaluated over each row's clock neighborhood: exponentially weighted `ewm_mean`, `ewm_sum`, `ewm_rate`, `ewm_quantile`, `ewm_var`, `ewm_std`, `ewm_moments`, plus unweighted `rolling_max`, `rolling_min`, `rolling_quantile`, `rolling_rank` (matching Polars' `rolling_*_by` names). Under default `closed="right"`, windows look backward (including tied timestamps), or forward under `reverse=True`, decaying exponentially for `ewm_*` and cutting off at `window_size` when set. `rp.ops.increment` (difference from prior value) is not a window operator | *rolling* (37) for the `ewm_*` operators, which weigh the rows | yes |
| **bounded EWMA** | an exponentially weighted moving average capped at a maximum clock age (`rp.ops.ewm_mean` with `window_size`), looking backward for features or forward (`reverse=True`) for targets ([WINDOWS.md](WINDOWS.md)). Gloss on first use per page or in a message: *a bounded EWMA (an exponentially weighted mean whose rows drop out past a window)* | | yes, glossed |
| **window run** | one `rp.stream.with_windows` execution streaming window operators chunk by chunk with its own savable, resumable state | | yes |
| **formula target** | an expression in `targets=` containing at least one forward-looking window operator (`reverse=True`), converted to a `FormulaTarget` so the bank holds each row until its forward window closes and embargo clears | | yes |
| **diagnostic** | an optional per-row statistic (such as calibration slope or break test) computed mainly from out-of-sample residuals and emitted in its own output fields | | yes |
| **break** | a structural change in the underlying process (such as a coefficient jump), tested by `emit_breaks` | | yes |
| **switch** | a spec parameter enabling a diagnostic or optional output (such as `emit_calibration=True`) | | yes |

## Warm-up and readiness

Models learn from warm-up rows immediately, while withholding predictions until readiness conditions are satisfied.

| word | what it means | replaces (uses on 2026-11-05) | in a message |
|---|---|---|---|
| **warm-up** | initial rows (or first rows after a reset) learned by a model while gates withhold its predictions. Hyphenated as a noun; *warm up* is the verb | *warmup* (1), since the noun is hyphenated as *warm-up*; *burn-in* | yes |
| **gate** | a parameter withholding predictions until met: `min_settled_frac`, `min_weight`, `max_error_inflation`, or `warm_rows` | | yes |
| **withheld** | a prediction held back by a gate or an untrustworthy fit (`ill_conditioned`, `unstable_rate`, `not_identified`, `scale_ratio_moved`, `level_beyond_sample`, `feature_negative`, `not_converged`, `above_max_state_bytes`; `target_not_positive` keeps the prediction but skips multiplicative `holt` learning). Predictions and fit-derived fields are null ([OUTPUTS.md](OUTPUTS.md)), while readiness fields (`weight_sum`, `settled_frac`, `withheld_reason`) remain populated | *gated* (5), *suppressed* (1) | yes |
| **ready** | all gates are satisfied and the fit is trustworthy on a row, so predictions are emitted | *settled* (52) and *settles* (45) for this; *converged* for this, since *converged* is kept for a fit approaching its limit | yes |
| **readiness warning** | `ReadinessWarning`, emitted once on first occurrence (and printed by the command line) when a fit may be unreliable — such as ridge shrinkage dominating a coefficient, a gate staying unmet, or non-convergent `rheon.gram.lasso_path` descent. See `ReadinessWarning`'s docstring for all codes | *notice* (30), a word of the code | yes |
| **`weight_sum`** | accumulated weight before learning the current row and before applying that row's decay (`0` on the first row or right after a reset; window weight under a hard window). Identical in meaning across all models, so one `min_weight` applies uniformly across specs (checked per target where tracked per target) | *n_eff* (7); *effective weight*; *effective sample size* as its name. The term stays for Kish's effective sample size, `n_kish`, a different number | as `weight_sum` |
| **`settled_frac`** | progress toward steady state under decay: `1 - 0.5 ** (T / half_life)`, where `T` is cumulative decayed clock steps since start or last reset (under `embargo`, `T` also includes the clock spanned by held rows). Equals `0.5` after one half-life and `0.75` after two regardless of row rate, and null when decay is off | | as `settled_frac` |
| **seeding** | initializing starting values from the first `warm_rows` rows before predicting (`kmeans` centers, `hmm` states, `bocpd` priors). Those rows count as warm-up and withhold predictions (`kalman` takes no `warm_rows` but emits `below_warm_rows` until one row sizes each target's prior) | *seed* as a noun for these rows (the verb, as in *the model seeds its centers*, is fine). *Seed* stays for a random seed | yes |

## Grids

Specs given lists of parameter values fit all combinations together in a single streaming pass.

| word | what it means | replaces (uses on 2026-11-05) | in a message |
|---|---|---|---|
| **grid** | parameter combinations fitted in parallel inside one spec (`half_life`, `ridge`, `lasso` `penalties`, `feature_sets`), or the `param_grid` passed to `rp.eval.grid_search` (where each combination becomes a separate spec) | *sweep*, for a spec's grid. *Grid* alone for the times `rp.stream.refresh_time` puts series on: say *the refresh grid* | yes |
| **grid point** | one parameter combination in a spec's grid or `rp.eval.grid_search`'s `param_grid` (such as `half_life=500` with `ridge=0.1`) | *grid combination* (4), *grid slot* (3), since *slot* names a prediction; *grid point* for one of the times `rp.stream.refresh_time` puts series on: say *refresh time*; *setting* for a whole combination; *candidate* (27), scikit-learn's word, for a grid point. `"candidate"` stays as a value of `rp.eval.grid_search`'s `kind` column | yes |
| **instance** | the stateful sub-model inside a per-spec, per-group model corresponding to one half-life. Because Python uses *instance* for class objects, gloss on first use per page or in a message: *the instance for half-life 500 (the part of the model that fits that half-life)*. Specs with one half-life or `lam` have one instance. Reported in the `instance` column/key of `bank.coef()`, `bank.marginal()`, `bank.closed_groups()`, `bank.gram()`, and `rheon.spec.output_index()` (suffix like `"@h500"`, `""` for single-instance specs, or null on cross-instance selectors and `emit_clocks`). Grid points differing only in `ridge`, `feature_sets`, or `penalties` share one instance | *decay instance* | yes, glossed |
| **slot** | one prediction series emitted per row by a spec: one target at one grid point, or an online selection/blend (`emit_selected`, `emit_averaged`), scored in the `slot` column of `rp.eval.metrics` and `rp.eval.grid_search` | *prediction slot*; *candidate* where it means a slot; *slot* for a coefficient's position | yes |

## What a bank writes

Each spec appends one output column to incoming rows, and `rp.eval` scores the predictions inside those columns.

| word | what it means | replaces (uses on 2026-11-05) | in a message |
|---|---|---|---|
| **output column** | the single column added per spec to the stream (named after the spec), holding a record of named fields on each row | *struct column* (43), except where it names Polars' `Struct` type | yes |
| **field** | one named entry inside a spec's output column (such as `pred_y` or `weight_sum`), listed by `rheon.spec.output_fields(spec)` and [OUTPUTS.md](OUTPUTS.md) | | yes |
| **pre-target field** | a field that uses nothing from its row's target, such as `pred`, an interval or `weight_sum`, so it may be read on its own row. [OUTPUTS.md](OUTPUTS.md) classes each field | | yes |
| **post-target field** | a field that reads its row's target, such as `resid`, `zscore` or a `coef` written after the row is learned, so it may be used only from the row's [known time](#time) | | yes |
| **score** | an evaluation metric comparing predictions against targets (such as MSE), computed by `rp.eval` and chosen via `scoring=` in `rp.eval.grid_search` (matching scikit-learn). Never use *score* to mean a prediction or serving ([serve](#saving-and-serving)) | | yes |

## Saving and serving

A bank's state persists to disk and reloads either to continue learning or to serve frozen predictions.

| word | what it means | replaces (uses on 2026-11-05) | in a message |
|---|---|---|---|
| **state** | everything a bank remembers across specs and groups: learned model parameters, rows buffered for embargoes, `label_clock`, or formula targets, and unread closed-group rows. [Window runs](#fitting-a-model), `rp.stream.refresh_time`, and `rp.stream.merge` maintain analogous savable states | *checkpoint* (11), kept only for the checkpoints of Pathway, a Python framework for streaming pipelines; *snapshot* for a state. The word *snapshot* stays for the snapshots a hard window takes (`snapshot_every`) | yes |
| **saved state** | state serialized to disk via `save_state=` or `bank.save` and restored via `load_state=` or `ModelBank.load`. Refer to the file itself (path or bytes) as a *state file* | | yes |
| **resume** | load a saved state and continue processing from the row following the last row already read by the bank or `rp.stream` operator | | yes |
| **serve** | predict new rows from a saved or live state without learning, via `bank.predict` or query `rheon.predict` | *score rows* (24), meaning predict them without learning | yes |
| **closed group** | a group whose rows have ended (or one session span under `group_close="session"`, a group silent for more than `group_idle` under `group_close=["idle"]`, or a group whose flagged row ends it under `group_close=["flag"]`), whose final learned summary is emitted by `bank.closed_groups()` and whose live state is freed | *finished group* (12) | yes |
| **command line** | the standalone `rheon` executable running a bank from a TOML config without Python across Parquet, Arrow IPC, CSV, or NDJSON files | *CLI* (31); *runner* (61), a word of the code | yes |

## Words kept out of user-facing text

*User-facing text* covers the README, `llms.txt`, `docs/README.md`, user guides, Sphinx API pages, public docstrings, and messages. Keep internal Rust, test, and Polars terms out of user-facing text. Contributor guides may use them where relevant to the codebase.

| word | what it means | say instead |
|---|---|---|
| *settled* | progress toward steady state under decay | use the field `settled_frac`, or say *how far the model has come toward its steady state* |
| *cfg*, *ModelKind*, *ModelState*, *AnyModel* | Rust internal types for model settings, spec kind, serialized model state, and model enum | *the spec*, *the model* |
| `Span` | internal Rust representation of a clock parameter | *a value in clock units* |
| *O(state)*, *O(data)* | internal shorthand for memory growth | *memory grows with the model's state, and never with the number of rows that have passed* |
| *O(window)* | internal shorthand for hard-window or window-operator memory | *memory grows with the snapshots a hard window keeps, or the rows a window operator holds* |
| *sink*, `sink_parquet` | Polars method writing streaming output to disk | *runs the query and writes the result to a file without holding it all in memory* |
| *collect* | Polars method materializing a lazy query | *runs the query and returns its result* |
| `collect_batches` | Polars method streaming chunks from a query | *gives the result one chunk at a time* |
| *scan*, `scan_parquet` | Polars function opening a file lazily | *reads the file as a query* |
| *morsel*, *streaming engine* | Polars' internal row blocks and streaming executor | *the blocks of rows Polars works on*; *Polars, when it runs a query* |
| *row group* | Parquet storage unit | *a block of a parquet file* |
| *prefetch* | row groups Polars' reader decodes ahead of consumers | *Polars reading ahead in the file* |
| *pipeline*, *lane* | one parallel worker copy inside Polars' streaming engine | *Polars, when it runs a query* |
| *distributor*, *linearizer* | internal stages fanning row blocks out to lanes and re-ordering results | *Polars, when it runs a query* |
| *peak footprint* | peak physical memory reported by macOS `/usr/bin/time -l` (distinct from RSS, which includes memory-mapped file pages) | *the most memory the process held* |
| *the pool* | the bank's worker thread pool | *the bank's threads* |
| *task*, meaning the work the bank gives one thread | the bank's unit of parallel work | *the work each thread does* |
| *stream*, meaning one spec over one group's rows | internal parallel unit (one spec over one group, or whole input when ungrouped) | *the model's rows*; *a piece of work*, as [Use more cores](how-to/use-more-cores.md) says |
| *slot*, meaning one value an instance writes | one field emitted per row by an [instance](#grids) in output buffers | *a field* |
| *run*, meaning `ChunkOut::run_rows` | rows one spec/group processes per output-buffer pass | *the rows the bank writes at once* |
| *section*, meaning a part of a chunk's work | one of the four stages timed by `RHEON_TIMING=1`: `extract`, `group`, `process`, and `assemble` | name the stage directly: *reading the columns*, *finding each group's rows*, *running the models*, *building the output* |
| *stride*, *gather* | reading interleaved group values in place every n-th row versus copying them into contiguous memory first | *reading a group's rows in place*, *copying a group's rows together first* |
| *solve cadence* | regression solve frequency: every `solve_every` clock units, or by default once new weight reaches `ln 2 / 50` of accumulated weight (`half_life / 50` in steady state) | *how often the model solves* |
| *bit-identical*, *bit-exact* | matching 64-bit IEEE float representations (`u64` bit equality plus validity) | *the same to the bit* |
| *golden*, *oracle*, *the gate*, *mutants* | stored reference outputs, independent verification checks, pre-commit test runs, and mutation testing | *a stored reference result*, *an independent check of the value*, *the tests run before each commit*, *mutation testing* (contributor guides may use *the test gate* to avoid colliding with readiness [gates](#warm-up-and-readiness)) |
| *golden number* | reference value pinned in `rheon-core`'s `golden.rs` and `tests/test_golden_pipeline.py` (within `1e-12`); exceeding tolerance is a bug, whereas arithmetic reordering within tolerance is accepted | *a stored reference result* |
| *worktree slot* | reusable git worktree under `.claude/slots/<n>` acquired with `scripts/slot.sh take` and released with `scripts/slot.sh give` (unrelated to prediction [slots](#grids)) | omit in user-facing text; allowed in contributor guides such as [Use a worktree slot](contributing/use-a-worktree-slot.md) |
| *wave* | finished branches merged onto a `wave-YYYY-MM-DD` branch from `main`, verified by one essentials test run, and fast-forwarded onto `main` (single-branch waves merge directly; full suite always runs before push) | omit in user-facing text; allowed in contributor guides such as [Merge a wave of branches](contributing/merge-a-wave-of-branches.md) |

## Why the contested words were chosen

**Three ordered rules settle naming choices.** First, match the public API, because documentation cannot rename parameters. Second, adopt Polars' or scikit-learn's term when the concept matches. Third, keep the most common existing usage. Two categories are rejected regardless: overloaded terms (unless glossed or unambiguous in context) and praise words that obscure mechanism (such as *honest*):

| chosen | over (the main variants) | why |
|---|---|---|
| *spec* | *specification* | matches `rheon.spec` and `specs=`, reserving *specification* for `emit_specification` |
| *stream* | *source* | API `source` names the input object (query, frame, files, saved state), never the rows; *stream* dominates existing text (947 uses vs. 128) and matches `rp.stream` |
| *query* | *plan* | Polars' user guide uses lazy *query* for users and *query plan* for internals |
| *chunk* | *batch* | matches `chunk_size` in both rheon and Polars' `collect_batches`, keeping `batch` only in `fit_predict_batches` and `batches` |
| *target* | *label*, *outcome*, *response* | matches `targets=` and scikit-learn; *label* remains only in fixed API names (`ew_class`'s `label=`, `label_clock`) |
| *feature* | *signal*, *regressor*, *predictor* | matches `features=` and scikit-learn |
| *half-life* | *halflife* | matches `half_life` in rheon and Polars' `ewm_mean` |
| *step back* | *goes backwards*, *out of order* | matches the user-facing `restart_after_step_back` parameter and dominates usage (74 uses vs. 24 and 12; `clock_backwards` only counts events in `bank.summary()`), keeping *out of order* for unguaranteed Polars query order |
| *reset* | *restart* | matches `resets` in `bank.summary()` and `session_gap="reset"`, while `restart_after_step_back` keeps its parameter name |
| *clock break* and *break* | *break* for both | `emit_breaks` and `break_wald` reserve *break* for process shifts, so clock gaps take the compound term |
| *model*, for a kind and for the one a bank keeps | a word for each | see [Model, for a kind and for the one a bank keeps](#model-for-a-kind-and-for-the-one-a-bank-keeps) |
| *out-of-sample* | *honest*, *out of sample* | *out-of-sample* names the mechanism where *honest* merely praises it; hyphenated form dominates (69 uses vs. 12) |
| *prediction*, and *score* only for a metric | *forecast*, and *score* for a prediction | matches `pred_<target>`, `predict`, and scikit-learn's `predict`/`score` split (with `rp.eval` scoring predictions) |
| *coefficient* | *beta* | matches `bank.coef()`, `coef`, and scikit-learn's `coef_` |
| *running sums* | *accumulator* | describes what is stored instead of exposing an internal Rust type name |
| *Gram* | *sufficient statistics*, *running sums* | matches `bank.gram()` and `rheon.gram`, leaving *running sums* for general models |
| *window operator* | *rolling* | Polars' `rolling_*` weights rows uniformly or by position (`weights`), never with clock-time decay, so *rolling* would overload two distinct semantics |
| *warm-up*, *withheld*, *ready* | *settled*, and *gated* and *suppressed* for *withheld* | see [Warm-up, withheld and ready](#warm-up-withheld-and-ready) |
| *readiness warning* | *notice* | matches `ReadinessWarning` |
| `weight_sum` | *n_eff*, *effective sample size* | matches `weight_sum` and `min_weight`, keeping *effective sample size* exclusively for Kish's `n_kish` |
| *instance*, *slot* and *grid point*, three words | one word for all three, or scikit-learn's *candidate* | see [Instance, slot and grid point](#instance-slot-and-grid-point) |
| *output column* | *struct column* | named for its role rather than Polars' `Struct` dtype, pairing naturally with `rheon.spec.output_fields` |
| *state* | *checkpoint* | matches `save_state=` and `load_state=` |
| *serve* | *score rows* | keeps *score* for metrics (`scoring=`), while *predict* alone is ambiguous because learning calls also predict |
| *closed group* | *finished group* | matches `group_close` and `bank.closed_groups()` |
| *command line* | *CLI*, *runner* | most common existing term (80 uses vs. 31 and 61) |

### Model, for a kind and for the one a bank keeps

Like scikit-learn, rheon uses *model* for both a family and a fitted object. Context keeps them distinct because `rheon.spec` builders name families while `ModelBank` manages live fitted models.

### Warm-up, withheld and ready

The API uses `warm_rows`, `withheld_reason`, and `ReadinessWarning` consistently across warm-up and readiness. `settled_frac` keeps *settled* inside its field name, whereas prose calling a model *98% settled* forces readers to recall the field's formula.

### Instance, slot and grid point

Three distinct concepts keep three distinct names:

- **`instance`:** one half-life's independent state, named in the `instance` column or key of `bank.coef()`, `bank.gram()`, `bank.marginal()`, `bank.closed_groups()`, and `rheon.spec.output_index()`. Although Python terms normally keep their Python meaning ([WRITING.md §5](WRITING.md#5-sentences)), the API's `instance` column locks this name in, so docs gloss it on first mention.
- **`slot`:** one emitted prediction stream (one target at one grid point), scored in the `slot` column of `rp.eval.metrics` and `rp.eval.grid_search`.
- **grid point:** one parameter combination. Grid points differing only in `ridge`, `feature_sets`, or `penalties` share one instance while producing one slot per target. Using scikit-learn's *candidate* would blur grid points with scored slots.

## Spelling

**Use American spelling on every page** ([WRITING.md §12](WRITING.md#12-one-word-for-one-thing)). Every public function, parameter, and field uses American spelling. One legacy alias remains: `rheon.gram.from_row` still forwards `cross_centred` to `cross_centered` with a deprecation warning. Direct quotations keep their source spelling, while `CHANGELOG.md` and records use American spelling outside quotations.

On 2026-11-05, the README, user guides, public docstrings, and messages contained 364 British spellings (contributor guides and records held additional forms such as *catalogue* and *labelling*, replaced by *catalog* and *labeling*). Replace every British variant with its American equivalent:

| British | uses | American |
|---|---:|---|
| *centred*, *centre*, *centres*, *centring*, *uncentred* | 240 | *centered*, *center*, *centers*, *centering*, *uncentered* |
| *standardised*, *standardiser*, *standardisation*, *standardisations* | 36 | *standardized*, *standardizer*, *standardization*, *standardizations* |
| *realised* | 19 | *realized* |
| *labelled* | 14 | *labeled* |
| *neighbour*, *neighbours*, *neighbouring* | 10 | *neighbor*, *neighbors*, *neighboring* |
| *penalised*, *linearised*, *materialises*, *optimiser*, *optimising*, *minimised*, *maximising* | 9 | *penalized*, *linearized*, *materializes*, *optimizer*, *optimizing*, *minimized*, *maximizing* |
| *behaviour*, *favour*, *favours*, *honour* | 6 | *behavior*, *favor*, *favors*, *honor* |
| *parametrise*, *parametrisation*, *reparameterisation* | 5 | *parametrize*, *parametrization*, *reparameterization* |
| *symmetrised*, *synchronised*, *randomises*, *parallelises*, *pessimisation* | 5 | *symmetrized*, *synchronized*, *randomizes*, *parallelizes*, *pessimization* |
| *towards* | 4 | *toward* |
| *normalised*, *normalisation* | 4 | *normalized*, *normalization* |
| *vectorise*, *vectorised*, *vectorises* | 4 | *vectorize*, *vectorized*, *vectorizes* |
| *summarise*, *summarised*, *recognise* | 4 | *summarize*, *summarized*, *recognize* |
| *artefact*, *licence* | 3 | *artifact*, *license* |
| *cancelling* | 1 | *canceling* |
