# Review: `hmm`'s start in units of each feature's spread (PLAN 906, `477bb48fb..199479348`)

Reviewed on macOS arm64 in slot 4, beside the released 2.2.0 wheel. Everything below was run unless it says
otherwise; "Not checked" at the end lists what was not.

## Verdict

**Not ready as it stands. The saved-model side is right; the exception is not needed; the new default is a trade,
not an improvement, and that part is the owner's to decide.**

1. **Saved models: right.** A bank saved by any release keeps the old start, bit for bit: 1,800 continuations of
   2.2.0 banks and 27 of 2.1.0 banks against the release's own rows, saved before any row, inside the warm-up and
   after the start, with groups first met after the load; banks of ten releases (1.0.0 to 2.2.0) all load with the
   pin `"raw"`.
2. **The exception: not needed.** The branch as committed fails four tests of
   `cargo test -p rheon-polars --test state_fixtures` on this Mac. Regenerated as the draft says, two kept files
   fail, as the draft says. But the usual way of this suite (`kept_bank` pins the released value in the current
   fixtures, and a new case freezes the new rule) passes all 61 tests with no check relaxed. Patch and files are
   here (M1).
3. **The metric: correct, in no unit, and clearly worse on ordinary streams whose features share a unit.** It is
   what it says (powers of two to the bit, a shift moves no row). Where a feature that tells nothing is in a larger
   unit, 2.2.0 finds no regime and the new start does (0.53 to 0.83–0.96). Where the features are in one unit
   already, the new start is worse: with four or nine noise features, with one regime rarer than the other, with a
   0/1 feature, with one far value in a quiet feature. Of 82 kinds of simulated stream, 27 are clearly better (by
   over 0.05 of state accuracy), 21 clearly worse. There is no setting to get the old start back, and the
   CHANGELOG states only the gains.

## Musts

### M1. Make the state fixtures pass without an exception

As committed, on macOS (`fixtures-baseline.log`): 56 pass, 4 fail —
`every_fixture_loads_goes_on_to_the_bit_and_saves_its_bytes_again` (bank_diagnosed saves other bytes),
`extra::every_pinned_default_is_frozen_by_a_fixture` (no fixture pins `hmm_seed_metric`),
`extra::the_committed_fixtures_are_what_this_build_writes` (the four files),
`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes` (`v72/bank_hmm_bocpd_ext`).

Apply `no-exception.patch` (applies to 199479348, formatted), add the five files of `regenerated-no-exception/` to
`crates/rheon-polars/tests/state_fixtures/`, and delete `EXCEPTION-906-hmm.md`. Result here: **61 passed, 0
failed**, the conversion test as committed, nothing relaxed (`fixtures-C-test3.log`). What the patch does:

- `state_fixtures_extra/warmup_kept.rs`, `kept_bank`: an `hmm` with no `means` and no `target` gets
  `"hmm_seed_metric": "raw"` in its `pinned`, as that function already does for `ridge`, the drift thresholds,
  `gamma`, `reg_covar` and the rest. The four current fixtures (`bank_diagnosed`, `bank_hmm_bocpd_ext`,
  `bank_smoothed_embargo`, `bank_smooth_span`) then hold the released metric, and every kept file converts to
  them exactly, `v72/` and `v75/bank_hmm_bocpd_ext` included.
- `state_fixtures.rs`: a new current case `bank_hmm_spread`, built with `Bank::new`, so it freezes the new start:
  grouped, three groups started at the save, one still holding its first rows (it starts in the continuation, from
  the file), one first met after the load. `the_hmm_spread_fixture_freezes_its_forms` holds the pin `"spread"`,
  `seed_spread: true` in a group's configuration and a held buffer non-empty, and that the same rows under the raw
  pin go on otherwise. With the old metric forced in `seed()` this test, the bytes test and the committed-fixtures
  test fail (`t-old-fixtures.log`).
- `state_fixtures_extra/envelope.rs`: the count of bank fixtures, 63 to 64.

### M2. Give the start a setting

Today a user whose stream the new start makes worse has one way out, to compute `means` and `covs` themselves:
rescaling the features cannot bring the old start back, because the new one is in no unit. And whether the
features share a unit is something only the user knows. So, whichever default the owner picks (Q1):

- `rp.spec.hmm(..., <name>="spread" | "raw")` (name: Q2; `init_metric` below). Refused with `means` (nothing is
  seeded) and with `target` (the regression's start reads no distances).
- Rename the pin to the keyword's name and give it the spec's value: in `plain_keys!`,
  `$m!(init_metric, ex_init_metric, put_init_metric, d_init_metric);`, and take it out of `NO_KEYWORD`. The load's
  note then reads `Give init_metric in the spec to choose.` through the code that is already there. Schema 76 is
  unreleased, so the rename costs nothing.
- `tests/api_surface.txt`, the docstring, `docs/models/regimes.md`, and a test on both values: `"raw"` on a new
  bank gives the rows a 2.2.0 bank gives (the stream of
  `a_schema_75_hmm_saved_before_its_start_seeds_on_the_raw_metric` serves), `"spread"` gives the others.

Not built or tried here.

### M3. State the cost beside the gain

The CHANGELOG entry and the docstring say what got better and not what got worse. Add to the CHANGELOG entry
(figures are this review's, state accuracy after the warm-up, mean over seeds, 2.2.0 then this build; rerun them
on the final build before quoting):

> - What it costs. A feature that tells the regimes apart is wider for it, and dividing by its spread takes that
>   width away. Among features that were in one unit already, the start is less sure than it was. Two regimes 3
>   standard deviations apart in one feature: beside four features of noise in the same unit, 0.96 became 0.84,
>   and beside nine, 0.96 became 0.62; beside one, with a fifth of the rows in the rarer regime, 4 of 16 streams
>   started on the noise where none had (0.95 to 0.83, the mean over the two regimes). A feature of two values
>   that tells nothing now takes the partition (0.96 to 0.51), as does one far value in an otherwise quiet
>   feature (0.95 to 0.53). `init_metric="raw"` reads the features in their own units, as before.

And in `python/rheon/_spec_regimes.py`, after "a feature that is constant there counts for nothing.":

> Dividing by the spread also divides away the width a feature has because it tells the regimes apart: among
> features already in one unit the start is less sure than in raw units when several of them tell nothing, when
> one regime is rare, or when a feature takes few values. ``init_metric="raw"`` reads the features' own units.

Same file, line 446: "55% accuracy seeded" is now 58% (`docs/REGIMES.md` was updated to 0.582, this line was not).

### M4. `docs/VERSIONS.md`, where a user looks for a moved default

The table "to set the old default" has a row for every other move and none for this one. Add (if the default
moves, Q1):

> | `hmm`'s `init_metric` | 2.3.0 | `"raw"`, the features' own units | `"spread"`, each feature in units of its weighted spread over the warm-up rows | `init_metric="raw"` |

Without M2 the last cell would have to read "no setting", and this table has no such row: "no setting" appears
only under *Meanings changed in 2.1.0*, for changes the owner chose to make that way.

## Shoulds

- **S1. Drop the flag from a model once it has started** (`should-drop-flag-once-started.patch`, eight lines in
  `Hmm::seed`). The flag is read in `seed()` and nowhere else, and no path starts a model over. With the patch a
  started group is the size it was in 2.2.0 and only a group still holding its first rows carries the flag. Tried
  with M1: the 342 `hmm` tests of `rheon-core`, the 881 lib tests of `rheon-polars` and the 61 state-fixture tests
  pass; `bank_hmm_spread` regenerated is in `regenerated-no-exception-flag-dropped/` (the other four files do not
  change). The Python suite was not run with it. Without it: say the bytes in the CHANGELOG (see Q4 below).
- **S2. Two tests** (`tests-to-add.patch`, both pass): `a_switching_regression_takes_no_seed_metric`
  (`spec/pinned.rs`; the doc of `a_schema_75_hmm_keeps_the_raw_seed_metric` says "or a target" and tests only
  `means`), and `a_shift_leaves_the_partition` (`hmm/tests_seed.rs`: four shifts up to 1e9 under the four rules,
  the regimes' weights to the bit).
- **S3. A task for a better start, before 2.3.0 if it can be.** Emulated here, not built: take as candidates the
  partition under the spread metric and the partition by each feature alone, and keep the one whose mixture
  (weights, means, full covariances of its parts) gives the warm rows the highest likelihood. Each candidate is in
  no unit, and the judge is the model's own. Against the new start it is clearly better in 30 of the 82 kinds of
  stream and clearly worse in 4; against 2.2.0, better in 29 and worse in 13 (`sim/scores_cand.txt`). It still
  loses to raw units on a 0/1 feature, a far value in a quiet feature and at low separation. A start by the
  spread *within* the regimes, which looked best on balanced regimes, is worse than the new start when one regime
  is rare (`sim/scores3.txt`), so that one is not the answer. Once `"spread"` is in a release, a third value costs
  another round of moved outputs.
- **S4.** `docs/VERSIONS.md` (lines 160, 318) and `docs/STATE-WORKFLOW.md` (line 53) say a saved bank records
  "thirty-seven" defaults; the branch has 39 keys, the merge with the wave 40.
- **S5. Outside this change, found on the way:**
  - `cargo test -p rheon-core --test state_fixtures` fails on 199479348:
    `the_committed_fixtures_are_what_this_build_writes`, `hmm_switching.rs`. It fails the same with this change's
    `rheon-core` files reverted (`t-core-fix-without-906.log`), so it comes from the commits before 477bb48fb
    (the other reviewer's range), and it is still there after the merge with the wave.
  - A feature that is constant but for one ulp of rounding at a level (100 ± 1.4e-14) breaks the *filter* in
    2.2.0 too, though 2.2.0's start on it is right (accuracy 0.52; 0.97 with the feature exactly constant). Its own
    task.
  - `explain()` prints "the the row's place".

## Questions only the owner can answer

**Q1. Which start should a new bank use by default?**

> An `hmm` that is given no starting means sorts its first rows into regimes by distance. Until now the distance
> was in the features' own units, so a feature in a large unit decided the regimes whether or not it told them
> apart: with noise three times as wide beside the feature that matters, 2.2.0 finds nothing (0.53, where 0.5 is
> chance). The change divides each feature by its spread. That fixes those streams (0.83 to 0.96), and it makes
> streams whose features were in one unit already worse: several noise features (0.96 to 0.84 with four, to 0.62
> with nine), one regime rarer than the other (4 of 16 streams lost where none had), a 0/1 feature (0.96 to
> 0.51). Of 82 kinds of simulated stream, 27 are clearly better and 21 clearly worse. Saved models are not
> touched either way. Which should a new bank do?
>
> (a) The new start by default, with a setting for the old one.
> (b) The old start by default, with a setting for the new one, until a start that is better on both kinds is
>     built; one was emulated and looks it, but is not built.
> (c) Hold the change until then.

Reviewer's recommendation: **(b)**. Nothing gets worse for anyone, the fix is one keyword away for streams in
mixed units, and the default then moves once instead of twice. Under (b) there is no moved default, so no pin
and no change to any existing fixture: only the keyword, the flag where it is set, and the new fixture case of
M1 built with the keyword. (a) is defensible if a default that depends on units is judged the worse fault; it
then needs M1–M4 as written.

**Q2. The setting's name and words.** `init_metric="spread" | "raw"` beside `init` is this review's guess;
`kmeans` calls a related thing `standardize`.

## The seven questions

**1. Is the metric right?** It is the weighted population variance of the held rows, about the first row of
weight above 0, inverted; 0 where the inverse is not finite. Checked by hand and by the branch's test.

State accuracy after the warm-up, best labelling, mean of 8 seeds (16 for unequal shares, where the figure is the
mean over the two regimes), 2.2.0 then this build. Full tables: `sim/scores.txt`, `scores2.txt`, `scores3.txt`.

| stream (two regimes 3 sd apart in one feature unless said) | 2.2.0 | new |
|---|---|---|
| one noise feature, same unit | 0.961 | 0.961 |
| one noise feature, 3× / 1000× the unit | 0.537 / 0.540 | 0.961 / 0.961 |
| 3 and 4 regimes, units differ | 0.671 / 0.510 | 0.964 / 0.960 |
| 3 and 4 regimes, noise 30× | 0.384 / 0.280 | 0.928 / 0.732 |
| uneven weights (lognormal; half-life 200), noise 3× | 0.536 / 0.555 | 0.950 / 0.959 |
| warm-up of 20 / 50 / 150 rows, noise 3× | 0.576 / 0.517 / 0.516 | 0.802 / 0.856 / 0.863 |
| four noise features, spreads 0.5 to 2 | 0.643 | 0.796 |
| **four / nine noise features, same unit** | 0.961 / 0.964 | **0.836 / 0.617** |
| **same, regimes 2 sd apart** | 0.888 / 0.887 | **0.637 / 0.549** |
| **one noise feature, regimes 2 / 1.5 sd apart** | 0.890 / 0.806 | **0.846 / 0.696** |
| **one noise feature, 80% / 20% of rows, same unit** | 0.951 (0 of 16 lost) | **0.831 (4 of 16 lost)** |
| **same, 90% / 10%** | 0.813 (4 lost) | **0.678 (11 lost)** |
| the last two with the noise 3× wide | 0.529 / 0.525 | 0.831 / 0.678 |
| **a 0/1 feature that tells nothing (half ones; rare ones)** | 0.964 / 0.913 | **0.514 / 0.535** |
| **one value of 1.0 in a noise feature of sd 0.01** (with that feature in the telling one's unit, the value 60, both fail: 0.533) | 0.952 | **0.533** |
| **`init="k-means++"` / `"farthest"`, same unit** | 0.956 / 0.744 | **0.789 / 0.626** |
| persistent (AR 0.95) noise, same unit | 0.962 | 0.906 |
| warm-up of 20 rows, same unit | 0.867 | 0.802 |
| a few heavy weights, same unit | 0.834 | 0.789 |
| a noise feature rounded to whole numbers | 0.964 | 0.950 (one seed 0.854) |
| a constant feature beside signal and noise | 0.964 | 0.913 (one seed 0.565) |
| correlated features; regimes in variance or correlation only; t(3) noise; a wild value in the telling feature | same | same |

Why: k-means keeps the split that takes most off the sum of squares. A split of pure Gaussian noise takes 0.64 of
that feature's variance. In raw units the true split of a feature whose regimes are 3 sd apart takes 3.8 times
what a noise split takes; after dividing by the total spread it takes 1.17 times as much, at 80/20 shares 1.06
times, and at 90/10 less than the noise split (0.95; still 0.98 at 4 sd). `sim/margin.py` prints this. So with
one regime rare the noise partition is the better k-means answer under the new metric however many rows there
are. A feature of two values splits with nothing left over, so it always wins.

Near-constant features: the guard catches only a variance whose inverse overflows (under about 5.6e-309). A
feature that is constant but for rounding is scaled up to unit spread and takes a full part.

**2. In no unit?** Yes. Powers of two to the bit under all four rules (branch's test; it fails on the old
metric). A shift: weights of the regimes to the bit under four shifts up to 1e9 and four rules, means off by
rounding of the shifted rows only (S2).

**3. Rows given to centres by the same metric?** Yes, consistent: the replay uses the `mw` the centres were found
under. Raw is `1.0 * t * t` in the old order with the same strict `<`, and the 1,827 bitwise continuations
confirm it.

**4. The pin.**

| saved by | spec | pin after the load | started groups | groups in their warm-up | groups met after the load |
|---|---|---|---|---|---|
| 1.0.0 … 2.2.0 (schemas 61–75; ten wheels tried) | `hmm`, no `means`, no `target` | `"raw"` | no longer matters | raw (their configuration holds no flag) | raw (built from the pinned spec) |
| this build (76) | same | `"spread"` | — | spread | spread |
| any | `means` and `covs` given | none | never seeds | | |
| any | `target` (switching regression) | none | does not call `seed()` (S2's test) | | |

- Against the release's own rows, to the bit: 2.2.0, 1,800 of 1,800 (520 + 80 streams, three save points: 2 to
  10 features, 2 to 4 regimes, weights, a half-life, the four `init`, the four covariance forms, and 8 grouped
  streams); 2.1.0, 27 of 27. Banks of 1.0.0, 1.4.0 and 2.0.0 go on to the bit as the same bank does when 2.2.0
  loads it (27 each); they differ from their own release by up to 2.4e-4 in the filtered probabilities, which is
  older than this change.
- A bank of schema 76 saved by `main` before this change holds no pin and is read as `"spread"` for new groups
  while a group it holds in its warm-up seeds raw. No release wrote one.
- Only an `hmm` spec builds an `hmm` (`stream/build.rs`, one place); a spec with several half-lives builds each
  from the same `hmm_cfg`.
- Is the absence of a keyword said where a user looks? In the load's warning, clearly, and in the CHANGELOG. Not
  in the `hmm` docstring, not in `docs/VERSIONS.md`, not in `docs/models/regimes.md`. And after the load nothing
  shows it: `bank.specs` gives `pinned: None`, `check()` is empty, `describe()` and `explain()` do not name it.
  The warning also fires for a bank whose groups have all started, where the pin matters only to a new group. M2
  makes this ordinary.
- 121 bytes a group: right where the spec had no optional `hmm` setting (measured 121.0 over 20 groups: the
  `extras` map, its key, and a `warm_clock` nil that the writer adds with it), **13** where it had one already
  (`smooth_lag`: measured 13.0). On the smallest model (2 features, 2 regimes) that is 2,186 to 2,307 bytes a
  group. Avoidable: S1.

**5. The exception.** Not needed (M1). The draft's statements, checked:

| the draft says | found |
|---|---|
| two kept files no longer convert | True on macOS after regenerating as it says: exactly `v72/` and `v75/bank_hmm_bocpd_ext`, both "loaded, the state does not save the current schema's fixture bytes" (`fixtures-after-regenerate-all.log`). Each continues to the bit and saves bytes that load back the same. 16 bytes differ: the pin's word, and `seed_spread` in one group |
| "fails on macOS once the four … are regenerated" | True, and before that the branch fails four tests as committed, which the draft does not say |
| four current fixtures | True; the files as regenerated are in `regenerated-as-drafted/` |
| "banks of 2.1.0 and 2.2.0" | Too few: every release from 1.0.0 gets the pin |
| "to the bit … what moves: nothing" | True, as counted under 4 |
| the grouped bank at row 120 of 150 | Not rerun as such; 8 grouped streams here do the same |
| 0.88 and 0.83 against 0.52 and 0.71 | No script found; not reproduced. The figures above stand in |
| 121 bytes "whatever its size" | 121, or 13 where the spec had an optional setting |
| "The alternative: none that keeps the bytes" | False: M1 |
| tier (a) and no more | It asks for less than tier (a) alone: the two files would still continue to the bit |
| the two tests named | Exist, pass, and the first fails on the old metric |

If the owner is asked all the same (M1 refused), the corrected text:

> An `hmm` that is given no starting means now sorts its first rows into regimes with each feature measured in
> units of its own spread. A model saved by any release so far keeps the old way, bit for bit, even where it had
> not started yet; only new banks change. What keeps it on the old way is a mark saved with it. Two old test
> files, each a 2.1.0 or 2.2.0 bank with such a model, therefore no longer save as the very bytes of the new test
> file of the same case: theirs say "old way", the new one says "new way" (16 bytes). They still load, carry on
> exactly, and save a state that loads back the same. May those two files be checked for that, and not for the
> new file's bytes?
>
> It can also be avoided: the new test file can be made to say "old way" like every other changed default's
> file, with one more file for the new way. Then nothing is relaxed. The reviewer recommends that.
>
> The files: `v72/bank_hmm_bocpd_ext`, `v75/bank_hmm_bocpd_ext`. Which saved models: every bank from 1.0.0 to
> 2.2.0 with an `hmm` that is given no `means` and no `target`. What continues, to the bit: every row, before the
> start, after it, and in a group first met after the load (1,800 runs of 2.2.0 banks, 27 of 2.1.0). What moves
> or restarts: nothing. Cost to a new model: 121 bytes a group, or 13 where it already had an optional setting.
> To regenerate, on macOS arm64: `PRINT_STATE_FIXTURES=bank_diagnosed,bank_hmm_bocpd_ext,bank_smoothed_embargo,bank_smooth_span cargo test -p rheon-polars --test state_fixtures`.
> Tests: `a_schema_75_hmm_saved_before_its_start_seeds_on_the_raw_metric`, `a_schema_75_hmm_keeps_the_raw_seed_metric`.

**6. The tests.** With the old metric forced in `seed()`: `a_features_unit_does_not_decide_the_states` and
`a_power_of_two_leaves_the_start_to_the_bit` fail (`rheon-core`),
`a_schema_75_hmm_saved_before_its_start_seeds_on_the_raw_metric` fails (`rheon-polars`), and 17 Python tests fail
(`tests/test_hmm.py` 5, `test_second_opinion_seeding.py` 11, `test_regimes_doc.py` 1; `pytest-old.log`). With the
guard for a constant feature removed, `a_constant_feature_is_left_out_of_the_start` and the by-hand test fail.
As committed, all pass: the 5 seed tests, 18 `pinned` tests, 103 Python tests of the four files, 66 of
`tests/test_released_state.py`. Missing: S2. `docs/REGIMES.md`'s figures are the same on this Mac: 0.582 and
0.552, means up to 0.62, 0.454 and 0.451, 24 of 24.

**7. The merge with the wave** (tried against `wave-2026-12-23-4` at 5bb1e09e9; it moved twice during the review).
One conflict, `crates/rheon-polars/src/spec/pinned.rs`, 11 hunks; the wave's side adds the pin
`window_lags_origin`. Resolved file: `merged-pinned-resolved.rs`. Keep both sides in every hunk, the wave's
first, and:

- `PINNED_KEYS: [&str; 39]` → **40**; `SPECS: [&str; 20]` → **21**; `MOVED: [&str; 28]` → **29**. Git leaves the
  three lengths as each side raised them, and none conflicts.
- `NO_KEYWORD: [&str; 5]` → **6**, with `"window_lags_origin"` before `"hmm_seed_metric"`: the wave's pin is
  `ex_none` too and the test compares the list with the `$m!` lines in order. (With M2: 5, without
  `hmm_seed_metric`.)
- The `hmm` spec in `SPECS` becomes the 21st, named `"u"`; the wave's `marginal` keeps `"t"` at 19. In
  `a_schema_75_hmm_keeps_the_raw_seed_metric` and `a_moved_default_without_a_setting_names_none_to_give`,
  `SPECS[19]` → `SPECS[20]` (two places; `SPECS[18]` stays). `RELEASED` takes both lines, the `hmm` one as
  `u: {"hmm_seed_metric":"raw","max_error_inflation":"inf","min_settled_frac":0.0}`.
- Hunks 4, 6 and 10 each need the closing braces of the first block added between the two.
- `state_fixtures_extra/envelope.rs` merges clean and is then wrong with M1: the wave already has 64 bank
  fixtures, so the count is **65**.
- Regenerate the five fixtures on the merged tree. At 5bb1e09e9 they came out byte for byte the files of
  `regenerated-no-exception/` (copies in `regenerated-merged-no-exception/`).

On the merged tree with M1: `rheon-polars` lib 893 pass, state fixtures 61 pass, `rheon-core` `hmm` 342 pass;
`rheon-core`'s `hmm_switching.rs` fixture fails as it does on the branch (S5).

## Not checked

- Any platform but macOS arm64. No Linux, Windows or x86 run; no state moved between systems.
- No gate, no `quick.sh`, no clippy, mypy, ruff or docs build. `cargo fmt` was run over M1's and S2's patches
  only. On the merged tree no Python test was run.
- M2 (the setting) and option (b) of Q1 are specified, not built.
- The other starts in S3 are emulations: the partition found in numpy and scikit-learn, the stream rescaled so
  that 2.2.0's raw start lands on it. They are not builds, and their figures are a direction.
- All accuracy figures are simulations with Gaussian noise (one family with t(3), one with AR noise), 6,000 to
  8,000 rows, 8 or 16 seeds a family. No real data. Unequal shares were tried with two regimes and two features
  only. The 82 families are this review's choice; the counts of better and worse depend on it.
- The draft's own accuracy figures (0.88, 0.83, 0.52, 0.71) and its grouped example.
- `warm_span` (a warm-up in clock units), `exog_tvtp`, the CLI, `LazyFrame` plans, a checkpoint, and a merge of
  two banks whose pins differ.
- Banks of 1.1.0 to 1.3.0, 1.5.0 and 1.6.0 were loaded and their pin read, but their rows were not compared with
  2.2.0's load of the same bank (1.0.0, 1.4.0 and 2.0.0 were).
- S1 with the Python suite.
- Commits up to 477bb48fb (1059, 955): not reviewed, beyond the one failing fixture reported in S5.

## In this directory

- `no-exception.patch`, `regenerated-no-exception/` (five files): M1. `regenerated-merged-no-exception/`: the same
  five from the merged tree.
- `regenerated-as-drafted/` (four files): the fixtures regenerated exactly as the draft says, with which the two
  kept files fail.
- `should-drop-flag-once-started.patch`, `regenerated-no-exception-flag-dropped/`: S1.
- `tests-to-add.patch`: S2. `merged-pinned-resolved.rs`, `merged-pinned-conflicted.rs`: question 7.
- `sim/`: generators (`gen.py`, `gen2.py`, `gen3.py`), runner, scorers, `margin.py`, the emulations
  (`alt.py`, `alt3.py`), and the tables `scores*.txt`. Logs of every run are beside this file.

Slot 4 is back at 199479348 on `task-906-hmm-review` with a clean tree. Its `python/rheon/_rheon.abi3.so` was
rebuilt from that commit (the one found there did not hold `hmm_seed_metric`). The 2.2.0 cache was only read.
