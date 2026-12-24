**From the coordinator.** The independent review of 904 (at 49c18ea59) is below. It goes before the five small faults: finish the
command you are in, then this. Adopted, and not open:

- **R1: the share caps the variance of the class's level only, never the part its slopes add at the row.** The gate promises a limit on the
  expected excess log loss, and a count of rows bounds a level alone, so the present cap breaks the promise on exactly the rows where a
  rare class is likely. Derive the split (the level's variance, `1/n_a + 1/n_b` with the counts the fit holds, Kish's, against the rest) and
  write it in `class_risk.rs`. If the split you derive is better founded than the reviewer's scratch form, take yours and show both.
- The same for `ordinal`, whose slope is shared by all cuts: derive it there; two classes is the failing case, four is sound today.
- Hold it by tests on the crate at fixed probe rows, as the review did (its inputs are below, with the limit), and with 5 and 10 features,
  which it did not try. Served rows at a probe must average no more than the limit within the simulation's error, except where the
  statistic is known to read low, stated with figures.
- Fewer rows are served at short half-lives (its table: a 1% class 75% to 63% at a half-life of 20). That is the price of the promise. Give
  the table in the guide, and name `se_gate="probability"` or a larger `max_se` as the way to have them.
- **R2:** say in both docstrings and the guide where the statistic reads low, with figures.
- O1: leave the fixtures; the coordinator regenerates them on the Mac at the merge. O2 and O3: do them. O4 to O6: do them if quick.

---

# Review of PLAN 904 (`refs/vm/fix-904`, 49c18ea59 on 4ea9419cb)

Reviewer: Fable, 2026-12-24. Worktree `.claude/coord/fable-904-review/tree` (detached, restored clean, `target/` deleted).
Scratch, with every output quoted here: `.claude/coord/fable-904-review/scratch/`.

## Verdict: NOT READY

The build is what the design asked for, and it is built correctly. One thing in the design itself does not hold at the
row: the share cap on a pair's weight. It serves, under the default gate, the rows where a rare class with slopes of its
own is likely, at 3 to 15 times the limit, and it picks the worse fits to serve. One documentation change is required
beside it. Everything else passed.

## Required

### R1. The share cap covers the slope's part of the variance (`crates/rheon-core/src/class_risk.rs:158-159`, used at `:136`)

`c = max(p_a p_b, min(π_a, π_b) m)` caps the pair's weight on the whole of `s²_ab`. The reason given (`:57-61`) is an
average over the stream's rows: the lesser probability averages at most the lesser share. A count bounds a class's
*level*. It says nothing of the class's *slopes*, and at a row far out along them the class can be likely while the fit
has seen one or two of its rows. There the fitted `p` is small, `s²` is large, and the cap reads `½ π s²`: small because
the class is rare, whatever the row. `E_share` does not catch it: a class at 1% may have `s` up to 5 there, at 0.1% up
to 16.

Measured on the crate itself (scratch tests in `multinomial/gate_tests.rs`; fixed probe rows read every 25 rows over 150
streams, so the mean over every read is the row's true expected excess log loss; limit 0.125 nats).

`multinomial`, 2 classes, 2 features `N(0, I)`, class 1 at logit `−5.6 + 1.5 x0` (1.0% of rows), defaults:

| half-life | row | true `p_1` | every read | served by default | fitted `p_1` where served |
|---|---|---|---|---|---|
| 100 | (3, 0) | 0.25 | 0.146 | 69.6% at 0.181 | 0.13 |
| 100 | (3.5, 0) | 0.41 | 0.280 | 31.8% at **0.625** | 0.13 |
| 100 | (4, 0) | 0.60 | 0.437 | 16.9% at **1.294** | 0.24 |
| 30 | (3, 0) | 0.25 | 0.217 | 40.1% at 0.364 | 0.04 |
| 30 | (3.5, 0) | 0.41 | 0.426 | 23.8% at **0.961** (98% of them past 0.5) | 0.07 |
| 30 | (4, 0) | 0.60 | 0.689 | 14.7% at **1.713** | 0.15 |
| none, rows 100 to 1,500 | (4, 0) | 0.60 | 0.313 | 56.4% at 0.425 | 0.49 |
| none | (5, 0) | 0.87 | 0.450 | 47.1% at 0.517 | 0.82 |

A class at 0.1% (logit `−8 + 1.5 x0`), half-life 300: row (5, 0), true `p` 0.38, served 65.4% at **1.536** nats, every
one of them past 0.5, fitted `p` 0.008. No half-life: 41.4% at 1.83.

The served reads cost two to three times what every read at the same row does: the gate opens when the fit has not yet
seen the class's slope (small fitted `p`, so the share's weight) and shuts when it has. `"probability"` gives the same
numbers; `E_share` binds on none of these.

On the stream's own rows the average hides it, as the design's tables did: half-life 100, served 99.7% at 0.0038. The
rows with true `p_1 > 0.2` are 58 of 25,600; half are served, at 0.293.

`ordinal` has it where the slope is learned from the rare class alone: 2 classes, cut 6, slope 1.5, half-life 100, row
(4, 0): 36.8% at 1.300; (5, 0): 21.4% at 2.737. With 4 classes (top class 0.5%, the slope placed by the common classes)
it does not: served rows at most 0.077 at half-lives of 100 and none.

A rare class that is a step in a feature (class 2 exactly where `x0 > 2.33`, 3 classes) is served at 1.2 to 1.9 nats
just past the step, at half-lives of 100 and none. That is the model's bias, which no sampling-error gate reads; it is
recorded here, not counted against the build.

The same picture from a stand-in that shares no code with the crate (`scratch/batch2.py`: batch penalised fit in
numpy, the gate from its definition): 150 rows, row (3.5, 0): 33% served at 1.43 against 0.59 on every fit.

**A form that cures most of it, measured, not proposed as final.** Let the share cap hold only the level's variance,
which the counts do bound, and read the rest one standard error nearer to even odds as the other pairs are:

```text
lev   = 1/n_a + 1/n_b            Kish counts of the two classes, the prior's floor under each (levels_placed's n)
E_row = ½ Σ [ min(r, c) min(s², lev) + r max(s² − lev, 0) ]
```

No state, and nearly free. In scratch on the crate (`multinomial` only):

| | as built | level-only cap |
|---|---|---|
| 1% class, half-life 100, row (3.5, 0) / (4, 0) | 31.8% at 0.625 / 16.9% at 1.29 | 3.8% / 0.8% |
| 1% class, half-life 30, row (3.5, 0) | 23.8% at 0.96 | 0.2% |
| 0.1% class, half-life 300, row (5, 0) | 65.4% at 1.54 | 0.5% |
| 1% class, no half-life, row (4, 0) | 56.4% at 0.425 | 38.8% at 0.175 |
| 4 classes, one at 0.1%, half-life 100, the stream's rows (the case 904 exists for) | 99.9% | 98.6% |
| 4 classes, one at 1%, half-life 100 / none | 99.6% / 99.9% | 98.8% / 99.6% |
| 4 classes, one at 1%, half-life 20 | 74.8% at 0.044 | 63.4% at 0.041 |
| a class that vanishes, 4 classes, half-life 20 | 81.2% at 0.046 | 61.9% at 0.041 |
| 4 even classes, half-life 20 | 68.9% | 68.8% |
| a 1% class with no slope in truth, half-life 100, row (3.5, 0) | 93.5% at 0.010 | 55.7% at 0.008 |
| a class first seen at row 1,500, the next 30 rows, half-life 100 | 83.1% at 0.41 | 73.4% at 0.39 |
| 3 classes listed, one ever comes, no half-life / half-life 20 | 99.5% / 98.4% | 91.6% / 58.4% |

So it keeps the cure and costs served rows at short half-lives (11 points with a 1% class at 20 rows, 19 on the
vanished class, whose Python test holds 0.6, and 40 where two listed classes never come: with the floor `R m/C` as
such a class's count the level's variance is small beside the prior's, so that count wants a better reading). It does not cure a class's first rows. `ordinal` would need the same
split; it was not tried there. The variance at the mean row could stand for `lev` at the cost of a second set of solves.

What is required is one of two things. Either the cap is restricted so that a row's leverage is not read at the class's
share (this or a better form, with the tables and tests redone). Or, if the owner prefers the build as it is, the
docstrings and the CHANGELOG's "Worse than before" say it with these numbers: a rare class's own rows, far out along
slopes its few rows have not placed, are served at the class's share and cost 0.6 to 1.7 nats. The first is my
recommendation: the gate's contract is the row's expected loss, and a gate that serves the worse fits at a row fails it
in kind, not in degree. The costs above are a real trade-off, so the choice of form may be the owner's.

### R2. The reader-facing text does not say where the statistic reads low, and the internal text understates it

`python/rheon/_spec_multinomial.py:229-253`, `_spec_ordinal.py:227-257`, `docs/models/clustering.md` (both *Serving*
paragraphs), `docs/explanation/warm-up-and-readiness.md` and `docs/OUTPUTS.md` say a row is served where its expected
excess log loss is at most `max_se²/8`. None says the reading is under the expectation anywhere. `class_risk.rs:35-55`
does, for Rust readers of a private module, and its summary ("served at twice the limit") is the table's one cell, not
the bound: along a ray from the mean row `ℓ/s` is constant, so wherever a fitted log-odds is more than one standard
error from 0, `E_row` falls to 0 as the row moves out while the loss grows with the distance.

Measured under `"probability"` (2 even classes, slopes (1, −0.8), probes across the slope, where the truth is even
odds): half-life 20, 6 / 10 / 20 / 40 spreads out: 1.2% / 1.9% / 5.4% / 10.9% of reads served at 1.8 / 3.2 / 6.2 / 11.3
nats; half-life 100: 2.3% at 1.1 from 10 out, 5.7% at 5.5 at 40; none (rows 30 to 400): 7.4% at 7.5 at 40. By
quadrature under the gate's own normal error the worst served two-class row is 4.1 nats at `ℓ = 40`, `s = 31.5`, and
without bound further out (`scratch/stat1.py`). The default serves none of these rows between common classes.

Is a guard needed? For `"probability"`, stating it is enough: it is the opt-in, and `glm`'s gate of the same name has
the same character. But it must be stated in `se_gate`'s docstring for both models, beside the dying signal: far rows
along a direction the rows barely place are served confidently, on a few percent of such rows, at whole nats. For the
default no guard beyond R1 is needed: between common classes `E_share` holds `s` to `max_se`, and the only route left
is the rare class's, which is R1 (by quadrature, served at up to 5.8 times the limit at a 1% share and 21 times at
0.1%).

## Optional

- O1. The eight regenerated fixtures say `writer: "linux-x86_64"`; the other 496 say `macos-aarch64`. On the Mac they
  are now held to the golden tolerance, not to the bit. They pass here (`cargo test -p rheon-core --test
  state_fixtures`: 89 passed). Regenerating them on the Mac at the merge puts them back with the rest.
- O2. `ordinal_predict_is_the_step` (`tests/model_contract/ordinal.rs:53`) and `ordinal_golden` (`tests/golden.rs:652`)
  now run at `max_se: 1e3`. The parity of `predict` and `step` on a row the default gate withholds, and the golden's
  withheld row, are no longer held there. A second leg at the default would keep them.
- O3. Seven `ordinal` tests that follow a fit moved to `model_by_probability` in e353cb98b, before the link-scale
  `E_share` (bdbbc8ac4) made the default serve a sound probit and cloglog fit. They may be able to go back to the
  default, which is what users run.
- O4. `tests/test_class_gate.py`, the weight-0 leg: it holds that the other rows do not move, not that the row itself
  is predicted.
- O5. `ordinal/gate_tests.rs`' oracle inverts by LU and differentiates numerically, but takes the prior's information
  from `Prior::info_into` and the probabilities from `Cats::eval`, the code's own. `multinomial`'s builds its prior by
  hand.
- O6. The CHANGELOG entry could name the half-life 5 line of its own table: served rows at 0.132 and 0.184 nats there,
  past the limit (`docs/models/clustering.md` shows it; fine as a fact, worth a clause).

## The five questions

1. **The statistic.** Right as specified. `½ δ'(diag p − pp')δ = ½ Σ_{a<b} p_a p_b (δ_a − δ_b)²` holds, and for
   `ordinal` in `ln p`; `p_a p_b = m² σ'(ℓ)`; the limit is `s²/8` at even odds. The covariance is the sandwich the
   code already held, now full for `ordinal`'s cuts; `g_c = B_c e_c − A_c e_{c−1}` and the four-term form in
   `pairs.rs` are right, the shared cut included. Independent numbers: the docs' table of seven `(ℓ, s)` cells
   reproduced to 1% by quadrature; the link factors at P = .01, .5, .99 and all ten `E_share` cases of ANSWER.md at 40
   digits (mpmath), equal to the tests' constants. Where it reads low: R1 and R2.
2. **Rows served that should not be.** R1. Otherwise none that this change brings (`scratch/sim_degenerate.txt`,
   share served and the realised excess of those rows): 4 even classes on 10 features with no half-life, nothing
   before the first batch fit and 6.9% of rows 0 to 150 at 0.073; the same at a half-life of 10, none; three collinear
   features (`x1 = 2 x0`, `x2 = x0 + 1e-9` noise), 85% at 0.031 at a half-life of 20 and 97% at 0.008 with none; one
   class of three ever seen, 99.5% at 0.004 and 98.4% at 0.023. A class first seen late is served and badly predicted
   for some 30 rows (0.41 nats at half-life 100, 0.80 with none), as the docs say. Two even classes split exactly by
   the sign of a feature: 53% served at 0.239 at a half-life of 20 and 76% at 0.130 with none, more than every row's
   0.144 and 0.102. That is the fit's bias at the step (the rows near it are the sure ones by `s` and the wrong ones),
   and at two even classes the default is the old test `s <= max_se`, so it is not this change's; it is not a
   sampling error and no gate here reads it.
3. **Rules.** Read: the gate reads only the state before the row. Run on the crate, 3 classes with a 2% class,
   half-lives 15, 60, none, both gates, 7,200 rows: a save and load every 97 rows continues to the bit; rows of weight
   0 (far rows, wrong labels) leave every later row to the bit and are themselves predicted; features in other units
   (`1000 x + 50`) flip no verdict and move no probability past 1.3e-15. Weights times 1,000 is held by the existing
   `the_weights_scale_out`, verdicts included. No row count guards anything in the new code.
4. **Tests.** The statistic's and both models' gate tests hold both sides (`turns_at` brackets each sum to 1e-6;
   worked cases either side of the limit). Restated older tests: none lost its point about the fit; what moved is O2
   and O3. The two models' unit tests and the statistic's pass on this Mac (133).
5. **Docs, releases, saved states.** No reader-facing text cites the plan or a record. The text matches the code but
   for R2 (and R1's consequence). **Neither `multinomial` nor `ordinal` is in 2.2.0**: `git ls-tree -r v2.2.0` holds
   no file of either, `ModelState` there has neither variant, no spec function, no fixture; so `se_gate` for them is
   new too. The CHANGELOG says so ("Neither model is in a release, and a saved state's layout is unchanged"), and that
   is all a released user needs: nothing changes for them. **No saved 2.2.0 state moves, and hard rule 5 needs no
   exception.** The layout is unchanged (`SCHEMA_VERSION` 76 on both sides); `se_gate` is absent from a file at its
   default and defaults on load, so a development state of either model loads and continues under the new gate.

## What I ran

- `scratch/stat1.py`, `ord1.py`: the statistic against quadrature and mpmath.
- `scratch/batch2.py`, `batch3.py`: the stand-in fit, the gate as built, the level-only cap and the old test.
- Scratch tests on the crate (patch kept as `scratch/review_scratch.patch`; outputs `sim_rare_slope.txt`,
  `sim_probes.txt`, `sim_fix.txt`, `sim_ordinal.txt`, `sim_degenerate.txt`): `rheon-core` built alone, debug profile, 4 jobs, 2 test threads.
- `cargo test -p rheon-core --test state_fixtures` on macOS: 89 passed.
- `cargo test -p rheon-core --lib class_risk multinomial:: ordinal::` on macOS: 133 passed, 13 ignored (the extended
  ones and my scratch).

## Not checked

- No wheel was built, so no Python test ran here: chunk invariance, `label_clock`, `embargo`, groups and the bank's
  save were read, not run. Windows of rows or clock units, offsets, `fit_intercept=False` and `min_weight` beside the
  gate: not run.
- Cost and budgets: the session's Callgrind figures were not repeated.
- R1's probes are at 2 features; more features, correlated features and more than 2 classes with a sloped rare class
  were not probed (one 4-class stream had no row with the rare class likely).
- The level-only cap: `multinomial` only, count-based `lev` only, no test redone, `ordinal` not tried.
- Probit and cloglog streams; heavy-tailed features beyond one case (1% class, `t3`, half-life 100: served rows with
  the rare class likely cost 0.040, sound, as far rows are common there).
- The old gate was not built: "old" figures are the design's, or the old test evaluated in the stand-in.
- Windows, Linux, the full gate, mutation tests.
