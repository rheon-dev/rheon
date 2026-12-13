# REVIEW X1: every user decision since v2.0.0, re-derived

Read-only, `rheon/main` at 3d174eac1. Sources: the coordinator's log (`.claude/coord/rheon-plan/PLAN.md`, every line
quoting the user from 2026-11-19), `docs/PLAN.md` §27 and the tasks it points to, CLAUDE.md, `docs/records/STATE-CONTINUATION.md`
(exceptions 19 to 37 are this release's), `docs/VERSIONS.md`, `docs/TESTING.md`, the trade-off review the user accepted on
2026-11-29 (`.claude/coord/tradeoffs/REVIEW.md`), the 28 REVIEW files present and TRACKER.md. P5, P6, P7 and X2 to X5 were
not written when I read. Scripts and outputs: `.claude/coord/584/X1-evidence/`. *Replica* marks a numpy or scipy
computation of mine; *by reading* marks a conclusion from the text of the code or a review, not run.

## Verdict

The library-wide rules hold up. Rule 8 with the CC1 sentence, rule 9 as a definition, the state rule, the budgets
ratchet, the gate and CI policies and the oracle rules each follow from a stated principle, and I found no better
answer for them. The problems are at the edges of the rules and in three of the adoptions. Three adopted reversals do
not survive an independent check as adopted: `deco`'s inverted mean of `u` is inconsistent for the model's own
estimand as soon as the rows are not equicorrelated (X1-1), `ewm_rate`'s interval form is unbiased for sampled
increments and biased for point events, the reverse of today's form (X1-2), and the late-label weight as stated
shrinks `weight_sum` by the common delay (X1-3). One decision is owed and has a determinate answer: by the published
versioning rule this release is a major one, and the tree assumes 2.1.0 (X1-4). The rest are rules that say less than
the practice needs: the no-row-count rule does not say that a start tried until it passes is a sequential test
(X1-6), the state rule does not say what happens at a cap (X1-7), the libm rule the user restated on 2026-11-29 is
written nowhere a worker reads while the pure-Rust copy has spread from one test file to 29 modules (X1-8), the 5-ulp
bullet predates the yardstick the user accepted (X1-9), and rule 5 as written is not the rule that is enforced
(X1-10).

Counts: BUG 0, PRINCIPLE 10, TEST 1, DOC 3, USER 1.

## Findings

### X1-1 PRINCIPLE: the adopted `deco` level (M14-6) is inconsistent for the average correlation once rows are not equicorrelated; the user's ratio is the one consistent level
`crates/rheon-core/src/deco.rs:3-8` ("**one** number, the average pairwise correlation"), `:37-71` (the level);
TRACKER.md, M14 ("M14-6 ADOPTED"); `REVIEW-M14.md:166-204`; `M14-evidence/deco_tails.py:44-50` (every stream is
`sqrt(rho) f + sqrt(1 − rho) e`: exactly equicorrelated). *Replica*: `X1-evidence/deco_nonequi.py`,
`deco_tyler.py`, `deco_blocks_stream.py` (the last runs M14's own `run()` unchanged).

What is wrong. M14-6's argument is exact, and its table is right, for rows that are exactly equicorrelated: `u` is
scale-free, so `E[u] = g_n(ρ)` under every elliptical law. But `g_n⁻¹` is a nonlinear map applied to a mean, and the
average pairwise correlation is a linear functional of the second moments. With pairs that differ, `g_n⁻¹(E[u])` is
not their average. The ratio `E[A]/E[V]` is, under any law with second moments, which is what the module's first paragraph says the
number is.

Failure (population values, 400,000 rows; then M14's replica, half-life 100, 30 streams of 6,000 rows, error against
the average pairwise correlation):

| rows | average correlation | ratio (today) | `g_n⁻¹(mean u)` (adopted) |
|---|---|---|---|
| two blocks of 5, 0.8 within, 0.1 between | 0.411 | 0.410 | 0.486 |
| equity and bond, 6 + 4, 0.6 and 0.7 within, −0.3 between (stream) | 0.133 | bias −0.001 | bias +0.046 |
| three sectors of 10, 0.6 within, 0.2 between | 0.324 | 0.324 | 0.341 |
| one factor, loadings 0.3 to 0.95 | 0.386 | 0.386 | 0.388 |

| stream rmse / worst | ratio | `g_n⁻¹(mean u)` |
|---|---|---|
| two blocks, Gaussian | 0.029 / 0.104 | 0.079 / 0.195 |
| two blocks, t(5) | 0.044 / 0.236 | 0.077 / 0.184 |
| two blocks, t(3) | 0.082 / 0.446 | 0.075 / 0.192 |
| equity and bond, Gaussian | 0.018 / 0.089 | 0.051 / 0.139 |
| three sectors, Gaussian | 0.021 / 0.079 | 0.030 / 0.115 |
| three sectors, t(3) | 0.058 / 0.322 | 0.027 / 0.095 |

The bias does not shrink with rows or half-life. On the two-block rows the adopted level is 2.7 times the ratio's
error on Gaussian rows and no better at t(3). A radius-weighted ratio (Tyler's weights under the working
equicorrelation, the other bounded form I tried) is worse still (+0.103). The summary line in TRACKER ("costs about a
fifth more error on Gaussian rows") holds only for M14's streams.

First principles. Any bounded, scale-free level inverts a nonlinear map and so estimates the equicorrelation
parameter of an equicorrelated law, not the average of unequal pairs. Linearity in the row's second moments is what
buys consistency for the average, and its price is the fourth moment. So the user's 2026-11-22 decision is the right
default, and the 26th exception stands as written.

Fix. Do not flip the default. Keep the ratio; say in the docstring that its variance needs a finite fourth moment of
the rows, with M14's t(3) and t(4) figures. If the bounded level is wanted, add it as a named option whose docstring
states its assumption (every pair equal) and the block figures above, and whose tests include a block stream.
M14-15's heavy-tailed test is owed either way.

### X1-2 PRINCIPLE: the adopted `ewm_rate` form (P1a-3) is unbiased for sampled increments and biased for point events; today's form under `closed="left"` is the reverse, so the move is not forced
`crates/rheon-polars/src/windows/read.rs:252, 280-282`; `python/rheon/polars/ops.py:701-842`; `REVIEW-P1a.md:88-119`
(whose own fix says "the move itself is the user's to approve"); TRACKER, P1a ("fix to the time-weighted mean of
x/step, moves 2.0.0 outputs"). *Replica*: `X1-evidence/rate_forms.py`.

What is wrong. P1a's table is an evenly spaced stream. `ewm_rate` as shipped is the exponential-kernel intensity
estimator of a point process: each row a point mass at its stamp. Read at event stamps on Poisson arrivals of rate 1
(400,000 events, no window):

| half-life, in mean gaps | stream | point masses, `closed="right"` | point masses, `closed="left"` | interval form (adopted) |
|---|---|---|---|---|
| 1 | even | 1.386 | 0.693 | 1.000 |
| 1 | Poisson | 1.692 | 0.999 | 1.285 |
| 3 | even | 1.120 | 0.889 | 1.000 |
| 3 | Poisson | 1.230 | 0.999 | 1.107 |
| 10 | even | 1.035 | 0.966 | 1.000 |
| 10 | Poisson | 1.069 | 1.000 | 1.034 |

The 2.0.0 form with `closed="left"` is exactly unbiased on point events (the row's own event is left out, which is
the standard correction when an intensity is read at an event). The interval form reads 28% high at a half-life of
one gap. So the adoption trades one input's bias for the other's and moves a released operator to do it.

First principles. The two forms answer two inputs. A mark at an instant (a trade) is a point mass. An amount
accumulated since the row before (a bar, `increment` of a running total) has a density over the interval. Neither
is "the rate" of both.

Fix. Keep `ewm_rate`'s numbers. State in its docstring and WINDOWS.md that it reads point events, with the bias under
each `closed` on both kinds of stream (the table), and that `closed="left"` is the unbiased read at an event. Add the
interval form as its own operator or as a named option of `ewm_rate` whose default is today's, held to P1a's
known-answer test. No 2.0.0 output moves.

### X1-3 PRINCIPLE: the adopted late-label weight (P4a-11) shrinks `weight_sum` by the delay every row shares; only the differences in delay should discount
`crates/rheon-polars/src/stream/label_delay.rs:569-588, 637-693`; `REVIEW-P4a.md:256-271`; CLAUDE.md:120-134 (rule 8).
*By reading*, with the arithmetic below.

What is right. A row observed at `T` and learned at `L` should weigh `λ^(t − T)` at a later `t`; P4a-11's
`w·λ^(L − T)` on a clock of label times gives that for the fit, and unequal delays are weighed correctly.

What is wrong. The same factor multiplies the weight the model reports and gates on. With one delay `d` for every
row the fit equals `embargo`'s, as P4a-11 says, but `weight_sum` is `λ^d` times `embargo`'s. At a half-life of 10
rows and a delay of 30 the settled weight is `14.9 / 8 = 1.87`. `ew_cov` on two features (default `min_weight` 3),
`ew_class`, `marginal`, and `lasso` at three features (default 4; the defaults are `docs/PLAN.md` §3's) then report
nothing for good, where `embargo` on
the same stream reports every row. A `prior_weight` or a sum-form ridge is eight times stronger against the data.
Rule 8 excludes exactly this: `n_eff` is taken "before its own decay", and the common delay is the fit's own age.

First principles. The fit's weight is measured at the fit's own newest row, as `embargo`'s is. A late row is older
than that row by the difference of their delays, and that difference is all it should be discounted by.

Fix. Discount a released row relative to the newest row already learned: run the decayed-sum kinds' clock on the
rows' own times, step by `λ^(T − T*)` and add `w` where `T` is newer than the newest learned `T*`, and add
`w·λ^(T* − T)` with no decay where it is older. Read each age on the stream's capped clock (the product of the decay
factors the stream applied between the two rows), so `gap_cap` and sessions mean what they mean under `embargo`.
Tests: a constant delay equals `embargo` in `weight_sum` to the bit; two delays against the definition; the case
above on both sides of `min_weight`.

### X1-4 PRINCIPLE: by the published versioning rule this release is a major one, and the tree assumes 2.1.0
`docs/VERSIONS.md:258-270` ("a default or a meaning changed … | major"), `:221` (stable: "the columns, and their
types, of the frames a bank … return"), `:245` (a default: "it silently changes your numbers, which is worse than
breaking your code"), `:190-195` (`rheon~=2.0`), `:272-284` (the list of defaults changed in a minor, each with a way
back); `tests/test_released_state.py:94-121` (`INTRODUCED`: every new kind `"2.1.0"`); `scripts/release_version.py:18-22`;
`docs/PLAN.md` §27 ("The next version number was not chosen"). `CHANGELOG.md` [Unreleased], Changed: `:219` (`deco`'s
`rho` is another statistic), `:252` (`corrchange`'s `monitor` and `sequential` are other statistics), `:325` (a number
`hazard` on a row or numeric clock is another parameter with the same spelling), `:382` (a row of weight 0 on every
model), `:430` (`hmm`'s default forgetting under `full` and `diag`), and `withheld_reason`'s `Enum`, six categories in
2.0.0 and eleven now (`docs/OUTPUTS.md:108`).

What is wrong. Each of those is a changed meaning, default or column type of a 2.0.0 feature. None is "a number that
disagrees with the model's stated definition": 2.0.0's docstrings gave the equations these replace. Three have no way
back to the old numbers (`deco`, `corrchange`, weight 0), which the minor-release precedent at `:272` always gave.
The 584 adoptions add more of the same kind if taken (P4a-11 `label_clock`; `withheld_reason` again). A reader who
followed `:190` and pinned `rheon~=2.0` receives all of them as 2.1.0.

First principles. The rule is the project's own published promise, and the user's decisions since 2.0.0 chose the
better statistic over the old numbers each time. Both stand if the version says so.

Fix. Release as 3.0.0: `INTRODUCED`, `PARAMETER_INTRODUCED`, the CHANGELOG heading "Changed (breaking)" for those
entries, VERSIONS.md's pin example and a migration section listing each change with what a 2.0 user must do. If the
user prefers 2.1.0, the rule itself must change first, and each entry needs its row in the table at `:272` with the
way back or the statement that there is none. The number is the user's word at 585; which number the rule gives is
not open. This also settles half of the USER items P1a-4, P4a-8 and P1b-11: a new default cap that refuses calls
2.0.0 ran is a changed default, so in a major it may bind and in a minor it must default to off with the half-cap
notice.

### X1-5 PRINCIPLE: the adopted single `Enum` for `withheld_reason` (P4a-6) still changes every spec's dtype at each release that adds a reason; `Categorical` does not
`crates/rheon-polars/src/stream.rs:874-957`; `docs/OUTPUTS.md:108, 716`; `python/rheon/polars/ops.py:3468` (`invert`'s
`withheld_reason` is a `String`); `docs/VERSIONS.md:221`; `REVIEW-P4a.md:161-183`. *Run*: `X1-evidence/enum_dtype.py`
on polars 2.0.0.

What is wrong. P4a-6's principle is "a dtype is part of what a reader's code checks", and its fix makes one list for
every spec. An appended list is another dtype. With `Enum([a, b])` and `Enum([a, b, c])`: `pl.concat` fails under
`vertical`, `vertical_relaxed`, `diagonal` and `diagonal_relaxed` (`SchemaError`), a join on the column fails, and a
comparison fails. A filter by a reason outside the older list returns 0 rows with no error.

Failure. The CLI writes parquet a day. After an upgrade that appends one reason, `pl.scan_parquet("out/*.parquet")`
over files from both builds fails on every spec's `withheld_reason`, at every such release for good. The same name
is also a `String` in `rp.ops.invert`.

First principles. The reasons are an open set that grows with the models. A dtype that lists its values is the wrong
type for an open set. `Categorical` is one dtype whatever the values: the same script concatenates and filters it
across the two lists.

Fix. Emit `withheld_reason` (and `invert`'s) as `Categorical`; keep the fixed append-only codes inside the state
(`stream/last_row.rs:253`), where P4a-6's fix is right. It is one last move of the column's type, in the release
X1-4 already calls a major. Check the floor Polars leg, since the result above is 2.0.0's.

### X1-6 PRINCIPLE: the no-row-count rule does not say that a start tried until it passes is a sequential test
CLAUDE.md:157-168 ("`garch`'s start is the pattern: it waits on a likelihood-ratio test"); `crates/rheon-core/src/garch.rs:110-121`
(χ² at 0.999 a try), `:144-150` ("the next comes once as many new rows have come as it held … and from then on the
latest rows the share holds … no count of tries ends the wait"); `REVIEW-M3.md:82-111` (16,372 rows a try for one
target at 256 KB, 8,181 for two), `REVIEW-M4.md:142-162` (`dcc`: 2,696 rows for ten series, a try every `bound`
rows). No REVIEW file measures a start's chance of opening on a stream with nothing to find. *Replica*:
`X1-evidence/start_level.py`, `garch_lr_per_row.py`.

What is wrong. The rule replaces a count by a condition, and the condition is a test at a fixed level. A start is a
one-way door: once open, the recursion runs for good. At the cap each try reads fresh rows, so on a stream with no
process the tries are near independent and the chance the door ever opens is `1 − (1 − α)^tries`. Taking each try at
its documented 0.001:

| rows fed | 100,000 | 1,000,000 | 10,000,000 | 100,000,000 |
|---|---|---|---|---|
| `garch`, one target | 0.013 | 0.066 | 0.461 | 0.998 |
| `garch`, two targets | 0.018 | 0.120 | 0.707 | 1.000 |
| `dcc`, ten series | 0.041 | 0.313 | 0.976 | 1.000 |

So "a start reports only a process its rows identify" holds a try, not a stream, and the smaller the cap the faster
it fails. The rule's own list names the remedy ("a statistic valid at every sample size") and its own pattern does
not use it.

First principles. A level is a statement about the whole wait. A withholding that is re-read every row needs
nothing more, since a pass can be taken back. A one-way start needs a level that holds over its tries.

Fix, in the rule and then in the starts. (1) CLAUDE.md gains three sentences: a count the statistic's own definition
gives (degrees of freedom, a moment's existence) is a condition, written in effective rows; a condition's cut is one
level with a stated meaning, a parameter, the same for every gate of a model (M3-3 and M4-4 found five and three);
and a gate that opens once is held to its level over all its tries. (2) For `garch` and `dcc`, spend the level:
`α_j = α / (j(j + 1))` sums to `α` and needs no independence. The j-th try's cut for two degrees of freedom is 15.2,
17.4, 23.2, 32.3, 41.4, 50.7 at tries 1, 2, 10, 100, 1,000, 10,000. A GARCH(1,1) at ordinary parameters offers 286
to 775 at one buffer of 16,372 rows (`2(l₁ − l₀)` at the true parameters, a lower figure for the fitted one; median of
8 streams each; 48 at `α = 0.02, β = 0.90`), so the cost is confined to
processes at the edge of detection late in a wait. (3) X2 and the fixers ask the same of every other one-way start
(`sarima`'s gate, `gmm`'s start, the adaptive refit's commit in `glm` and `expectile`, `dist_fit`'s start).

### X1-7 PRINCIPLE: the state rule says a part is capped, not what happens at the cap; five behaviours are in the build
CLAUDE.md:144-151; `crates/rheon-polars/src/bank.rs:1446-1451` (a state past its cap is an error and the segments
stop); `crates/rheon-core/src/garch.rs:144-149` (a start's buffer keeps its latest rows); `STATE-CONTINUATION.md`,
the tenth exception (`ew_class`'s `window_budget` "thins or refuses"); and, from the parts: `sarima`'s buffer raises
(`REVIEW-M12.md:80-99`), `gmm` withholds with `above_max_state_bytes` (same), a default `bocpd` on a quiet stream
raises at rows 5,461 to 6,789 (`REVIEW-M16.md:40-74`), an extremum operator takes the row and then refuses the run
with no warning where a cross operator warns and refuses before the row (`REVIEW-P1a.md:180-188`). *By reading.*

What is wrong. The user's 2026-11-21 words fixed the check ("warn at half, refuse at the cap") for exact lags, where
the held rows are the output's definition. Models built since applied "refuse" to holdings that are only a sample,
and a refusal is an error that ends the run for every group. Three parts found the consequence separately (M12-3,
M16-1, M3-3's starved start) and each fixed its own.

First principles. What a cap may do depends on what is held. (a) A size the settings fix is refused at the call.
(b) A sample of the stream (a start's buffer, a run vector, a sketch's ring, a dictionary) can lose its oldest or
least part and remain a valid, smaller sample: it slides or prunes, never raises, and where the smaller sample
cannot support the output the row is withheld as `above_max_state_bytes`, not as `not_identified` or
`below_warm_rows`. (c) Rows that are the output's definition (an exact lag, an exact window, rows held for a label)
cannot be dropped without changing the answer: the group's output is withheld with that reason and one notice, and
the stream goes on. An error for one group's data-sized state stops every group at a row the data picks, with no
wrong number avoided that a null with a reason would not avoid. In no case does a cap pick the estimate silently.

Fix. Put the three cases in CLAUDE.md's state bullet and EXTENDING.md's 537 step; X3 files each model's holdings
under (a), (b) or (c) and the fixers of M3, M12, M16 and P1a apply the one policy. If the user wants an error kept
for (c), make it a setting beside the withholding, as `on_step_back` is; the default follows from "withhold with a
reason while it fails".

### X1-8 PRINCIPLE: the user's libm rule is written nowhere a worker reads, and the pure-Rust copy has spread from one test file to 29 modules, several for bit identity alone
CLAUDE.md:152-156 (the bullet covers only a state field's tolerance); `docs/TESTING.md:1043-1056` ("was declined.
`garch` alone calls the `libm` crate's"); the coordinator's log, 2026-11-29 20:25 ("usually a precise match between
platforms is not worth a performance degradation unless there are other factors involved or the difference is very
large"; "D6 … REVISE my earlier ruling. Use the platform math unless measured costless or a factor applies");
`crates/rheon-core/src/krls/kernel.rs:3-5` ("so kernel evaluations are identical to the bit across macOS, Linux and
Windows"), `scores.rs:23`, `kalman/nonlinear.rs:296-301, 712-719`;
`docs/records/NONLINEAR-FILTERS-DESIGN.md:48, 380` ("The same bits on every platform (ruled)"). Counted with
`git grep -c "libm::"`: v2.0.0 has one file, a test; 3d174eac1 has 53 non-test files in 29 modules (`dist_fit` 95
lines, `special` 40, `vector_ar` 12, `hoeffding_tree_classifier` 11, `power_variation` 9, `krls` 7, `kalman` 6,
`garch` 5, and 21 more).

What is wrong. The library has two policies. The kinds of 2.0.0 call the platform and compare within stated ulps.
The kinds since call the pure-Rust copy, and several give bit identity itself as the reason, which is the reason the
user's rule says is not enough. The 11-29 revision for the EKF and UKF is not in the record or, as far as I could
read, the code. TESTING.md's sentence is false at this commit, and M3-12 found the guard test no longer reads the
code `garch` calls. Each new kind's budget is "CI's first count", so whatever the copy costs was never a
measurement anyone saw.

First principles. A last-bit difference between platforms is harmless where the output is a continuous function of
it. It matters in three cases, which are the user's "other factors" and "very large" written out: a comparison built
to be at rounding decides a discrete outcome (a convergence stop at an optimum, a selection between fits that tie, a
split test); the difference accumulates with the rows (`spectral`'s phase, 140,000 ulps); or bytes are compared
(`clock_drift`'s held rows). A special function with no platform counterpart is a fourth, separate reason.

Fix. Write the rule and the cases into CLAUDE.md's bullet and correct TESTING.md. For each module in the count, its
module doc names its case, or it moves to the platform's function unless a timing shows the copy costs nothing; the
per-row sites to look at first are `krls`' kernel `exp`, `robust/norms.rs`, `kalman/nonlinear.rs` and `scores.rs`.
One test replaces the per-module `no_platform_math_library_is_called` copies: a table of module, case, and which
library it may call.

### X1-9 DOC: the 5-ulp bullet measures the wrong quantity for a cancelling output and predates the yardstick the user accepted
CLAUDE.md:169-170; `scripts/compare_outputs.py:16-25, 481-515` (ulps of the output itself, no floor);
`.claude/coord/tradeoffs/REVIEW.md:363-374` (accepted 2026-11-29: "Accept the fable recos"); the user, 2026-11-20
(a fix past 5 ulps is settled by oracle first). *By reading.*

What is wrong. An output formed by subtraction (`resid`, a z-score near 0, a windowed mean at a level) moves by
thousands of its own ulps when its inputs move by one: at `pred = 100`, `resid = 1e-7`, one ulp of `pred` is about 1e9
ulps of `resid` (`2⁻⁴⁶` against `2⁻⁷⁶`). So "above 5 ulps … is the user's call" sends to the user changes that are within rounding, and says
nothing of whether a move is toward the exact value. The practice already differs (CWIN-3 by exact rationals, WIN-1
against an 80-digit value), and the accepted yardstick is the principled measure: the error removed or added against
the statistic's own standard error.

Fix. Restate the bullet in three steps. At most 5 ulps of the output and faster: take it. Otherwise compute both
forms' error against an exact evaluation of the same doubles: no worse and faster, take it. A real loss of accuracy
for speed is read on the yardstick: under about 1e-3 of a standard error it is cosmetic and speed decides, a
categorical failure or more than about 0.1 is correctness and speed does not weigh, and between the two it is the
user's.

### X1-10 PRINCIPLE: rule 5 as written is not the rule that is enforced; M7-13's unnumbered `lasso` state is one of about twenty
CLAUDE.md:99-117; `STATE-CONTINUATION.md` (exceptions 7, 10, 11, 12: "No frozen fixture reaches it", numbered all the
same); `CHANGELOG.md:4167-4172` (a 2.0.0 `lasso` state of 40 features or more continues within 61,000 ulps: no
number, M7-13); `CHANGELOG.md:1681-3629`, Fixed, entries with `Moves:` on 2.0.0 kinds and no exception: REG-4, 5, 6,
7, 8, 9, 10, 12, 13 and 19, COV-1, COV-4, LASSO-2, LASSO-3, CLUST-1, CLUST-2, MARG-3, DECO-1 and the two
`standardize` gap fixes; `docs/VERSIONS.md:486-500` (the reader's promise: "apart from the states of a model whose
computation a release changed … described in the CHANGELOG entry"); `tests/test_released_state.py:26-30` (`DECLARED`).
Listing: `X1-evidence/changelog_moves.py` and `.out`: 76 unreleased entries end with `Moves:`, 6 name an exception,
and 59 of the others are under Fixed.

What is wrong. The rule says every state continues to the bit unless a numbered exception, each the user's. What is
enforced is narrower and sound: the frozen fixtures and the released-state probe must pass, and where one cannot the
relaxation is brought to the user. A change no fixture meets gets a number or not by accident. In 37 cases the user
approved every one, and in most there was nothing to choose ("no loader can restore rows never written"). The
reader-facing promise in VERSIONS.md is already the right contract and does not mention numbers.

First principles. Three things are owed to a saved state, and they differ in who can decide them. (1) Always, with
no exception possible: it loads, re-saves bytes that load back the same, and no field is read under another
meaning. M15-4 (a released `corrchange` state that no longer loads) breaks this and is a bug whatever the record
says. (2) A change that alters no definition (an order of sums, a kernel) continues within a measured bound, stated
in the CHANGELOG entry and held by a test on a state that reaches it. That is a measurement, not a decision. (3) A
change of definition continues under the new definition from what the state holds; the record says what continues
and what restarts. The user's word is needed where there is a real alternative (keep the old form for old states or
switch: exceptions 22, 26 and 27 were such choices), not where there is none.

Fix. Rewrite rule 5 to those three tiers and keep STATE-CONTINUATION.md as the ledger of tiers 2 and 3, no count in
CLAUDE.md. For M7-13: add a 40-feature `lasso` spec to the release probe, written by 2.0.0's wheel, held to the
measured bound with a `DECLARED` entry; do the same for any tier-2 entry above that a probe can reach. Who approves
tier 3 without an alternative is governance and the user's to confirm; the tiers themselves follow from what a
reader is promised.

### X1-11 DOC: rule 9 is a definition with a discontinuity at weight 0, and on a row clock it removes the row from every lag and season
CLAUDE.md:135-143; `crates/rheon-polars/src/stream/weightless.rs:23-41`; `docs/how-to/hold-a-row-back.md:22-40` (the
table of null target, weight 0 and `predict`) and `:25-26` (a skipped row "takes no clock step");
`docs/how-to/weight-rows.md:12-15`; `REVIEW-M12.md:176-190` (M12-7), `REVIEW-M7.md:47-51`. *By reading.*

Re-derived. The rule is coherent: a row of weight 0 is a query, scored over its own step and seen by nothing, and a
null target is the other choice (predicted, the clock moves, nothing learned). With a clock column the two differ
only under `gap_cap`, sessions and step backs. I found no better definition; the earlier "advance the clock" was the
limit of small weights, and the user chose the query reading knowingly.

What the rule and the guides do not say. (1) Weight 0 is not the limit of small weights. On a row clock a row of
weight `1e-300` is a row: it decays every sum by one step and takes a slot in every lag. At a half-life of 10 rows,
alternating with rows of weight 1, the fit's memory is 5 learned rows with `1e-300` and 10 with 0. A computed weight
that underflows to exactly 0 (X1-3's discount of a very late label is one) changes kind. (2) On a row clock a
zero-weight row is in no lag ring, season or phase: `ar`, `vector_ar`, `sarima`, `holt`'s season, `stl`, the lag
moments. M12-7 found `sarima`'s docstring saying the opposite; the statement belongs once, where weights are
explained. (3) A randomised policy gives a zero-weight row no draw of its own under M7-1's fix. (4) The guide's
table has no row for a skipped row, whose step is carried into the next row and which P4a-7 now gives a slot; "takes
no clock step" reads as weight 0's "no".

Fix. One paragraph in `weight-rows.md` and a fourth row in `hold-a-row-back.md`'s table: a zero-weight row is a
query; on a row clock it is not a row (lags and seasons pass over it; use a null target to keep its place); any
weight above 0, however small, is a row. A sentence in rule 9 that the cut is at exactly 0.

### X1-12 TEST: no test stands on both sides of weight 0
`crates/rheon-polars/tests/zero_weight.rs` (every case compares a stream with its zero-weight rows removed; a search
of the file for a smallest positive weight finds none; other test files were not swept).
The project's rule is both sides of every threshold, and X1-11 (1) is one. Add, per clock kind, a case that feeds
the same stream with the marked rows at weight 0 and at the smallest positive double: equal to the stream without
them in the first, a row's step and slot in the second (row clock: the next row's decay, an `ar` lag, a `holt`
season). Add the underflow case of X1-3 once it is built.

### X1-13 USER: M8-10's exact step is the trade-off the user ruled on with its cost in hand
`crates/rheon-core/src/glm.rs:1246-1259`; `REVIEW-M8.md:263-275`; TRACKER, M8 ("if the principled fix is the exact
step the user declined on 11-30, adopt it"); the log, 2026-11-30 00:00 (measured +31% a row at 4 coefficients, +11%
at 9, +2% at 21) and 00:20 ("DON'T take it"); `.claude/coord/W581/GLM4-STUDY.md:53` (clamping at `ln y` without the
root: 22 of 40 runaways at `p = 2.5`); `.claude/coord/tradeoffs/REVIEW.md:372-374` ("GLM's exact step (about 0.15
se) is in between").

M8-10's new argument is right: at the guard's threshold a larger target takes a smaller step (I reproduce its
figures: at `η = 0`, `q = 1` the Fisher step is `(y − 1)/2 = 1.2545` at 3.509 and the root of `u + eᵘ = 3.516` is
0.945). The exact root on every upward row is continuous and monotone, and the study measured it the most accurate
recursion below `p = 2`. The one cheaper form with both properties, a clamp at `ln y`, was measured unsafe at `p = 2.5` (22 of 40
runaways) and is not reported below 2, so it is unproven where it would be used. So the choice is the exact step at
its measured cost or today's step with a drop of a quarter to two fifths at one threshold, and on the yardstick the user accepted the day before it sits "in between"
(0.15 of a standard error, not a categorical failure). That is a cost against accuracy, which the user decided with
the cost known and without the monotonicity argument. No principle moves it out of the user's hands. Bring it once,
with both facts and one more: `glm` is unreleased, so the move is free now and a changed meaning after the release.
My recommendation is to take it.

### X1-14 PRINCIPLE (low): the budgets ratchet guards steady rows; the new kinds put their cost in starts and waits, which no budget reads
`budgets.toml` [meta] (`rows = 1000`, after 2,000 rows of warm-up) and its 88 instruction cases: `garch`, `dcc`,
`sarima` and `dist_fit` are each counted "after its start"; `REVIEW-M4.md:142-162` (a `dcc` that never starts costs
14 to 211 passes over its buffer every `bound` rows), `REVIEW-M5.md:298` (NIG 133 µs a row, no speed budget),
`REVIEW-M3.md:210` (a try's work unstated). The rule is sound for what it measures and the release sign-off bounds
the sum of raises. A rule that tightens only what is counted says nothing where nothing is counted. Fix (for X5 and
the M3, M4, M5 fixers): one budget case a buffered kind on a stream that never starts (cost a row amortised over a
full buffer), and one for the start itself.

### X1-15 DOC: two records the decisions left behind
- `docs/PLAN.md` §7 still says "Standardization uses S's own means/variances; a feature with ~0 variance is dropped
  from the solve"; the user's REG-18 decision ("Scales from every row", 2026-11-23) changed it for `huber` and
  `quantile`, and §27.3 B notes the amendment was owed. Amend §7.
- `docs/VERSIONS.md:210-223` lists the Rust crates as not stable and does not name `rheon-bank`, which task 591 (the
  user, 2026-11-30) made a supported surface in two forms. Say which of its items are stable and that the Arrow-typed
  form follows the pinned Polars. (For X4 and P5; I did not read the crate's surface.)

## The adopted reversals, each checked independently

| adoption (TRACKER) | the user's decision it reverses | my check | verdict |
|---|---|---|---|
| M14-6: `deco`'s level as `g_n⁻¹` of the mean of `u` | 2026-11-22 "replace deco rho with the ratio" | replica on block and factor rows | not as the default: X1-1 |
| P1a-3: `ewm_rate` as the time-weighted mean of `x/step` | a 2.0.0 operator's definition | replica on Poisson arrivals | not as a replacement: X1-2 |
| P4a-11: a late label weighs `w·λ^(L − T)` | 2.0.0's `label_clock` design | arithmetic against rule 8 | direction right, form refined: X1-3 |
| P4a-6: one append-only `withheld_reason` list | the per-kind `Enum`s of this release | run on polars 2.0.0 | half the principle: X1-5 |
| M8 (conditional): the exact log-link step | 2026-11-30 "DON'T take it" | figures reproduced; the study's clamp result read | the user's: X1-13 |
| M16-4: solve the reduced system, withhold only the absent node's `alpha` terms | the "no fit" half of the 2026-11-23 HAWKES fix | by derivation: with `R_j ≡ 0` the column is 0, `b_j = 0`, and every `λ_i` is a function of the reduced system alone | sound. The absent node's own intensity reads 0, the least-squares and likelihood value for no event in the stretch; say so in OUTPUTS |
| M18-7: ADWIN's default `range = "window"` | 2026-11-23 "allow both by parameter" (the default only) | by reading `drift/adwin.rs:36-48`: the bound's first term already scales with the values, the second does not under a fixed `R` | sound: a verdict should not depend on the target's unit. ADWIN is new since 2.0.0, so no released default moves. `max − min` is set by one extreme row for the window's life, which is the 135-row delay at t(3) in M18's table; state it |
| M18-5: DDM's minimum only where `s > 0` | river's form | by reading | sound: a binomial deviation of 0 at `p = 0` is no estimate at any count |
| P1b-3: withhold mean and variance where `c(φ) ≤ 0` | 2026-11-30 "KEEP reading them (match statsmodels WLS)" | by derivation: `c = 1 − h`, `h` the read's leverage; `E v = cσ²` | sound: at `c ≤ 0` the unbiased variance has a non-positive expectation and the fitted mean is noisier than one row; the cut at leverage 1 is unit-free and not tuned |
| P1b-10: `origin` to `offset` | part of PLAN 588's rename | Polars' `group_by_dynamic(offset=)`, pandas' `resample(origin=, offset=)` | sound: the user's own naming rule gives it |
| P4a-9: a zero-weight row behind the watermark is scored under `"skip"` too | none (rule 9 applied) | by reading | sound |
| P2-5: a `norm_cdf` node | none | | sound |
| M17-15: keep `closed` | none (settled) | Polars' name for a window's closure | sound |
| M4-7, second half: a margin with no GARCH effect standardises by its constant variance | none (the library's "withheld is null" for the margin is kept) | by reading | sound, on one condition: a stage still buffering when that margin later starts must not fit a buffer standardised two ways. Take the margin's replayed `z` for the buffered rows, or start the stage's buffer again at that row |
| CC3: retire the positional encoding | the 2026-11-23 outcome left it to the user | by reading M22-6 | sound: a form that cannot read back a valid state is not a form. The memory budgets and `rheon-bench` count bytes with it, so they move in the same change with their entries |
| CC1: one weight under a clock window | the 2026-11-23 fix that moved the gate to the report | by derivation (below, rule 8) | sound |
| M18-3 (not marked adopted; re-derives the 31st exception's fallback) | 2026-11-23 "the seed and its decay, with the fallback form" | by reading its table | sound: a long-run factor formed from one set of terms is non-negative and continuous, the null's level keeps a break from dividing itself out. The 31st exception's text is rewritten with it |

## Decisions since v2.0.0, re-derived and found sound (one line each)

Library-wide rules:
- Rule 8, "before its own decay". A uniform decay scales every sum and leaves a mean-form fit and its Kish size where
  they were, so the weight before the row's decay is the weight of the fit that is read; the row after a gap then
  reads a small weight because one new row dominates, which is true of the fit. `sgd`'s scaled step size reads the same
  decayed weight (`sgd.rs:1975`), so its decaying `n_eff` is consistent with how it learns.
- Rule 8 under a window (CC1, M22-3): "the weight a row reports and every floor it is held to is the weight of the
  rows its fit is read from". A trim changes which rows the fit is of; a decay does not. One rule covers both.
- 568, `weight_<target>` beside `weight_sum`: the number the gate reads is emitted. Sound, and the precedent X1-3
  relies on.
- Rule 9 as restated 2026-11-21, and STRM-1 "Score as predict": a definition, coherent with a null target as its
  complement (X1-11 for what is unsaid). Releasing held rows at a zero-weight row would move the rows after it, so
  "releases nothing" follows from "as if absent".
- CC2 (one span clock keyed by the handed stamp) and P4a-7 (a skipped row takes a slot in a row-lag ring): one clock
  a stream, and a lag of `k` rows is a distance on it. M11-14's pointer is settled by P4a-7; I agree.
- The state rule (2026-11-20), 537's per-group cap and the bank-wide cap with `inf`: sound; X1-7 for the missing half.
  "Nothing keeps a window of rows" is PLAN 532's (features held in a bank's state), not the models': CLAUDE.md's "or a
  window" governs them, and no conflict follows.
- A libm result may sit in the state, compared across OSes within stated ulps: sound. The other half of the policy is
  X1-8.
- Budgets only tighten, with `[[raised]]` and the release's `drift_signoff`: sound; a fixed number bounds silent
  drift at the tolerance, and the sign-off bounds the sum of raises. X1-14 for its reach.
- 583's classes A to D and "a slowdown counts only across two layouts": sound.
- The gate (full tier on the exact sha before every push to main, one gate a wave), workers on `quick.sh --extended`,
  mutants in CI only, round completion (every mutant, oracle coverage, review before performance): sound.
- macOS off per-push CI (2026-11-30): sound, because the gate itself runs on macOS arm64 on the pushed sha; CI keeps
  it weekly, on dispatch and in a release (`ci.yml:7-20, 200-206`).
- Third-party oracles, non-degenerate cases (550), both sides of every threshold: sound; X1-12 is one threshold missed.
- No reader-facing plan references; the doc rule of 2026-11-24: sound.
- Rule 12's three raises (rustfft approved and then not needed, time-zone data, the `libm` crate): each answered.
- Naming: Polars' name where Polars has the concept; `rheon.polars.ops` for everything that makes a feature;
  589's one standard across oracle libraries; `forecast_rows` against `forecast_spans` (the suffix states the unit);
  `max_se`, `period`, `abs_tol` and `rel_tol`: sound.
- Randomness on the output path, counter-based and keyed: sound; the key (M7-1) is the part's.

Scope and feature decisions:
- 528 sharding parked (exact merges need raw sums, 34 times the bytes): sound under the state rule.
- 497's particle filter dropped (5,461 particles at the cap against 50,000 needed): sound; EKF and UKF only.
- 570 parked; 590 after the release; 591 in this release: scope, the user's.
- `hmm`'s stabilized forgetting as default (22nd exception): sound as a fix of the ridge's three NaN faults; it is a
  changed default (X1-4), and M2-2 refines its target.
- `hmm`'s factor form from 13 features, `lasso`'s split from 40, each on both platforms: sound by the two-platform
  rule; the split's state consequence is X1-10.
- `corrchange`'s linear CUSUM and Fisher-z detector (553), the window's clock form: sound in principle; M15 found
  their defects.
- `bocpd`'s `hazard_rows` and `hazard` as a span ("Allow both"): sound as a pair; the number form's changed meaning is
  in X1-4.
- GARCH on the `libm` crate, kept after study 549 (a stop at rounding decided the path): the first of X1-8's cases.
- The fixed-lag smoother as a ring under a per-group cap; trees' 256 KB default and 64 MiB ceiling: sound.
- MARG-1 (a) exact lag re-centring at +50% lag state: raised with its size, as the state rule asks.
- REG-18 "Scales from every row", CLUST-3 "full fix", DRIFT-3 (keep `d·(z − k)`, state the run length): sound.
- GLM: no default cap after a refit, finished refits return their reservations (37th exception): sound.
- `break_wald` null under an infinite half-life, `seqtest` refused with the remedy, `gmm`'s held-out start guard,
  garch's per-coordinate stop (the 2026-11-29 recommendations): sound.
- holt's platform `exp2` and libm values in look-ahead rows kept (2026-11-29): sound under X1-8's cases; neither is
  one of the three.

Rule 5's exceptions since 2.0.0, by X1-10's tiers:
- Tier 2, a measured bound: 20 (`hmm` factor), 30 (`w_mean`, one ulp), 34 (centred mean, exact rationals). Sound.
- Tier 3 with a real choice, rightly the user's: 22 (`hmm` prior), 26 (`deco`: switch and restart; it stands under
  X1-1), 27 (`corrchange`).
- Tier 3 with nothing to choose: 19, 21, 23, 24, 25 and its widening, 29, 31, 32, 33, 35, 37. Each continues under
  the fix from what the state holds; sound. 31 is rewritten if M18-3 lands, 32 is re-derived by M11-1, 33's code
  still refuses by `n < 2m` (M11-4), 23's unit of weight is refined by M6-2: the parts own these.
- No release wrote the state: 28 (`garch`'s start), 36 (the two `glm` fixtures). The standing answer of 2026-11-24
  ("No concern for continuing differently here") covers both; they need no number.
- Missing: the `lasso` split (M7-13) and the Fixed entries listed in X1-10.

The pointers left for X1:
- M7-13: X1-10.
- M11-14 (row lags count learned rows): settled by P4a-7; agreed above.
- M12's rulings: a break keeps the parameters and clears what is indexed by slots (M12-2), agreed, it is
  `clear_lags`' own contract; a start that cannot open withholds (M12-3), agreed, it is X1-7 (b); the gate holds only
  what the output reads (M12-4), agreed, and the hidden 200 rows are X1-6's second sentence; a null target is not a
  zero weight (M12-9), agreed, it is X1-11's pair.
- M16-5 and M22-3 to M22-6: CC1, CC2 and CC3, checked above.

## What I did not do
- I did not read P5, P6, P7 or X2 to X5 (not written).
- The records under `docs/records/` were read only where a decision pointed to one (STATE-CONTINUATION,
  REVIEW-2026-11-23-OUTCOMES, SPAN-INVENTORY, NONLINEAR-FILTERS-DESIGN); each design record's own rulings belong to
  its part.
- X1-7 and X1-8 rest on reading and on the parts' reports; no cap was driven and no call timed (no builds).
- X1-5 was run on polars 2.0.0 only, not on the 1.37 floor.
