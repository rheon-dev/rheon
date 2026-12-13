# REVIEW M16: `hawkes`, `bocpd`, `run_length`

Code read at `rheon/main` 3d174eac1: every line of `crates/rheon-core/src/hawkes.rs` and `run_length.rs` (both new);
every changed line of `bocpd.rs` (`git diff v2.0.0 3d174eac1`, 1,628 diff lines, saved as
`M16-evidence/bocpd.diff`) with `prune`, `learn`, `read_into`, `hold`, `DataPrior::of` and `restore` read whole;
`bocpd/extras.rs`, `bocpd/hazard.rs`, `bocpd/span.rs` whole, `bocpd/held.rs`'s prune rule; `special/lanczos.rs`;
`solve.rs`'s `solve_definite_in` and `factorize_into` (what `hawkes` calls); `clock_span.rs`'s `Place` and `HeldCap`;
the wiring (`rheon-polars/src/spec.rs`'s `Hawkes` variant and checks, `spec/kind.rs`, `spec/clock.rs`,
`stream/model_cfgs.rs`'s `hawkes_cfg` and `bocpd_cfg`, `stream/any_model.rs`, `stream/state_cap.rs`, `stream.rs`
where it names `not_identified`, `bank.rs` where it stops a run past a cap, `windows_frame/rows.rs` for
`run_length`); `python/rheon/_spec_point.py`, `_spec_changepoint.py` (`bocpd`), `polars/ops.py`'s `run_length`;
the tests by name and the ones a finding turns on by body (`hawkes/{tests,window_tests,review_tests,mutant_tests}.rs`,
`bocpd/{tests_523,review_tests,tests_span,mutant_tests,tests_cache}.rs`, `tests/test_hawkes.py`,
`tests/test_second_opinion_hawkes.py`, the new parts of `tests/test_bocpd.py` and
`tests/test_second_opinion_bocpd.py`), the fixture cases (`tests/cases/mod.rs`, `state_fixtures.rs`'s list of forms);
MODELS, OUTPUTS, CHANGELOG, `docs/records/HAWKES.md`. No build was run. Numbers marked *replica* come from
numpy/pure-Python ports of the code's arithmetic in `.claude/coord/584/M16-evidence/` (each script with its `.out`;
run with `uv run python -I`), not from the Rust build. Findings marked *by reading* were traced and not run.

## Verdict

`hawkes`' arithmetic is right: the by-parts read of `G` from `b`, `Q` and `R`, the window's two-block removal and
its clocks each equal their definitions as I re-derived them, and tick holds the fit. `run_length` is sound. The
negative-binomial hazard equals scipy's `nbinom` to 9e-14. The defects are in what was put around the arithmetic.
In `bocpd`: the new run-time byte cap (256 KiB) is below what the default `max_run` (10,000) lets a quiet stream
hold, so a default one-feature `bocpd` on a stream that does not break stops the run with an error (6 of 24
replica streams within 8,000 rows), where `max_run` already bounded the state by a setting; and the known-variance
emission takes the prior variance of a regime's mean from the sample variance of the first two rows, which is
`2^-52` when they are equal (27% of streams of data rounded at its own spread) and then never finds a break. In
`hawkes`: without a window, the row that shares its clock with a node's first event reads that node's column of
`G` as rounding, and reports intensities of 1e15 to 1e17 on 17% of replica streams with sized marks (the window
path was fixed for exactly this on 2026-11-23; the unwindowed path was not); one node with no event blanks every
node's intensity though the others' are identified; and the docstring never says that `gap_cap` cuts the
observation the base rate is read from (`mu` reads 0.85 for 0.5 at a cap of 2.5 mean gaps).

Counts: BUG 3, PRINCIPLE 6, TEST 3, DOC 2, USER 0.

## Findings

### M16-1 BUG: a default `bocpd` on a quiet one-feature stream passes its new byte cap and the run stops
`crates/rheon-core/src/bocpd.rs:2556-2564` (the check in `learn`), `bocpd/extras.rs:170-187` (`run_bytes`,
`run_cap`), `:245-290`; `clock_span.rs:33` (256 KiB); `rheon-polars/src/stream/model_cfgs.rs:1043-1044` (the
defaults `prune_below = 1e-6`, `max_run = 10_000`); `rheon-polars/src/bank.rs:1446-1450` (the run stops);
`bocpd.rs:53-58` and `:3460-3466` (the module's own measurement); `python/rheon/_spec_changepoint.py:186-193`,
`:212-215`, `:516-526`; `docs/MODELS.md:6498-6500`. *Replica* (`bocpd_runs.py`, `bocpd_runs_d1.py`).

What is wrong. PLAN 523 added a run-time cap on the live runs: `run_bytes(runs) > max_state_bytes` (default
262,144) sets `over`, the row is not learned and the bank refuses the run. A run is `8 (3 + 3d)` bytes under
`"diag"`, so the default cap admits 5,461 runs at one feature. The default `max_run` admits 10,000. On a stream
that does not break, pruning at `1e-6` drops little: a run's share of the mass is about `H` times its Bayes factor
against the run in progress (the `(1 − H)^r` both pay cancels), which stays above `1e-6` for thousands of run
lengths. The module's own figures say so (`bocpd.rs:55-56`: "2,001 kept after 2,000 rows and 7,036 at most by
20,000 under the defaults"; 7,036 runs are 337,728 bytes), as does the docstring's 60,000-row timing of the
defaults at one feature (120 µs a row is thousands of runs).

Failure. `rp.spec.bocpd("b", features=["x"])` on independent standard normal rows. Replica, 24 seeds, 8,000 rows,
the prior from the first three rows as the default sets it: 6 streams pass the cap (rows 5,461 to 6,789) and the
run ends in an error naming `max_state_bytes`; at least 11 raise the half-cap warning. Which streams do is decided
by the three-row prior (a prior variance of 0.009 holds 10 runs, one of 5.4 holds every run). Before the cap these
streams ran, held to `max_run`. With two features or more the replica held at most 507 runs, so it is the
one-feature default that fails. No test runs the defaults on a long quiet stream (M16-11).

First principles. The run vector was already bounded by a setting: at most `max_run` runs, so the state is at
most `run_bytes(max_run)`, known at the call (PLAN 537's "checked at call"). A refusal as the rows go in is for a
state only the data can size; here it turns the model's most ordinary input, a stream with no break, into an
error at a row the data picks. And where the bytes must be held below what `max_run` gives, the model has its own
tool: dropping the runs of least mass is the approximation `prune_below` already is, with the same bound (the
share of mass dropped, as `test_second_opinion_bocpd.py` accounts it).

Fix. Take the cap as a count of runs, `N = floor(max_state_bytes / run_bytes(1))`, refused at the call where it
is under 2; when a row would leave more than `N` runs after the prune and the fold, drop the runs of least mass
down to `N` (never `r = 0`, never the heaviest), and remove the run-time refusal and its warning. The bank's
advice for this error, "Raise prune_below or lower max_run" (`state_cap.rs:222-226`), is the same statement: a
setting bounds it.

### M16-2 BUG: under `obs_var`, the prior variance of a regime's mean is the sample variance of the first two rows
`crates/rheon-core/src/bocpd/extras.rs:189-202`, `:206-240` (`tau2 = psi0[i,i]`); `bocpd.rs:389-400` (warm-up of 2
rows), `:680-739` (`DataPrior::of`, the floor at `:712-716`); `rheon-polars/src/stream/model_cfgs.rs:982-988`
(`mean_precision_prior` refused beside `obs_var`); `python/rheon/_spec_changepoint.py:205-211`, `:216-226`;
`docs/MODELS.md:6491-6496`. *Replica* (`bocpd_known_var.py`).

What is wrong. The known-variance emission reads `covariance_prior` as `τ₀²`, the prior variance of the unknown
mean, and where it is left out the warm-up sets it as it sets `Ψ₀` for the other emissions: the sample variance of
the warm rows, here two. That statistic estimates the observation variance `s²`, which is the one thing the user
has just given, with one degree of freedom (`τ₀²/s²` is χ²₁: under 0.1 on 25% of streams, under 0.01 on 8%). It
says nothing of how far apart regimes' means lie. And every run's posterior mean is `μ₀ + nτ₀²/(s² + nτ₀²)·(x̄ −
μ₀)`: a small `τ₀²` pins every run, old or new, to the first two rows' mean.

Failure (replica; `obs_var=1`, a level of 10 stepping to 15 at row 300 of 600, `hazard_rows=250`).
- First two rows equal (27% of streams of `N(10, 1)` rounded to integers; any feed in ticks or counts): `τ₀²`
  takes the floor `2^-52·max(x̄², 1) = 2.2e-14`, `pred` reads 10.00 on every row to the end, and `run_mode` never
  dates the break.
- First two rows 0.03 apart: the break is dated 38 rows late, and `pred` reads 10.59 at row 599 beside data at 15.
- First two rows 0.3 apart (as drawn): the break is dated at row 302, but `pred` reads 12.4 twenty rows after it.
With `τ₀² = s²` and the same `μ₀`: dated at row 301, `pred` 14.7 twenty rows after, in all three.

First principles. The conjugate prior of the other emissions is `μ | σ² ~ N(μ₀, σ²/κ₀)`: the prior's weight in
rows. With `σ²` known that prior needs no scale at all: `τ₀² = s²/κ₀`, an empty run's predictive is `N(μ₀, s²(1 +
1/κ₀))`, and `obs_var` is exactly `"diag"` with its variance known in place of learned. `mean_precision_prior`
then keeps its meaning (it is refused today), and the warm-up has only the mean to set.

Fix. Under `obs_var`, default `τ₀² = obs_var / mean_precision_prior` (default 1) and accept
`mean_precision_prior`; keep `covariance_prior` as an explicit `τ₀²` for a user who knows the spread of regime
means (refuse both together); the warm-up sets `mean_prior` alone.

### M16-3 BUG: without a window, `hawkes` reads a node's column of `G` as rounding on the rows at the clock of its first event, and reports 1e15 and up
`crates/rheon-core/src/hawkes.rs:664-678` (`gram_into`: `(jump − r[a]·r[c]) / (…)`), `:799-808` (`excited`:
"without one, the solve decides, since a node's sums are 0 exactly until its first event"), `:512-531` (the
window's exact test, which this path lacks); `solve.rs:1411-1433` (each pivot against its own diagonal).
*Replica* (`hawkes_same_clock.py`, the arithmetic in the code's order of operations; faer's factorization not
run).

What is wrong. While every event of node `j` is at the read's own clock, `R_j` has been above 0 for no time, so
`j`'s rows and columns of `G` are 0 by definition and its kernels are not identified. The state gives them as
`β_aβ_c Q − R_a R_c` plus the `b` terms, which cancel exactly only in exact arithmetic: with a mark that is not 1,
`(β·β)·(m·m)` and `(m·β)·(m·β)` differ in the last bit. A diagonal of `+1.9e-16` factorizes, and
`solve_definite_in` holds each pivot against `floor × G_ii`, the rounding itself, so it passes. Another node's
event on a later row at that clock has put `m_i m_j β` in `b_i[(j,u)]`, and `α = b / G` is that over `1e-16`. The
window path was fixed for the same defect on 2026-11-23 (CHANGELOG `:2265-2280`) by counting each node's rows;
the reason given for leaving the unwindowed path (`:802-803`) holds before a node's first event, not on the rows
that share its clock.

Failure. Two nodes; node 0 has fired 40 times; then three rows at one clock value: node 1's first event (mark
3.0), an event of node 0, and a third row. `kernel_decays=[0.3]`: the third row reports `intensity` 4.4e15 for
node 0. Over 3,840 replica streams (eight sets of decays, marks from 0.1 to 250, 20 seeds) 660 report a number,
every one past 1e6 and the largest 1e17; the definition's answer on all is `not_identified`. With unit marks the
diagonal cancels exactly and none reports (0 of 480), which is why the tests, whose tied rows come from the
window cases, do not see it. Trades with sizes as marks and several prints at one timestamp are this stream, at
each group's start.

First principles. A quantity formed by a subtraction is 0 to working precision when it is within the rounding of
its terms; a pivot test must hold it against the size of what was subtracted, not against itself (`bocpd`'s
`definite` does this with `γ_{d+1}·a_ii`). Or decide it exactly, as the window does.

Fix. One of: (a) in `gram_into`, return each diagonal's uncancelled size (`2β_a|b_j[a]| + β_a²Q_jj + R_a²`) and
refuse a pivot under a few `ε` of it; (b) keep, per node, whether clock has passed since its first event (`D`
booleans of state, cleared by the first step of `d > 0` after it) and withhold while any is unset. (b) is exact
and a layout change; (a) needs none.

### M16-4 PRINCIPLE: one node with no event withholds every node's intensity, though the others' are identified
`crates/rheon-core/src/hawkes.rs:512-515` (`held.contains(&0)`), `:804-808`, `:874-906` (every node `NaN`),
`:840-867` (`coefficients`); `docs/OUTPUTS.md:845`; `tests/test_hawkes.py:339-372`,
`hawkes/tests.rs:465-475`. *By reading.*

What the choice does. Before a node's first event, and under a window while it holds no event of a node, the
whole system is called singular and every node reports null. With a node that fires at rate 0.01 beside one at
rate 1 and `window_size = 50`, the window holds no event of the slow node with probability `e^-0.5`, so 61% of
rows report nothing for the fast node either; a node that never fires blanks the model for good.

First principles. With no event of `j` in the observation, `R_j ≡ 0` over it and at the read: `φ_j(t) = 0`. The
contrast does not depend on `α_{·j·}`, so those are not identified, but `λ_i(t) = θ_iᵀφ(t)` multiplies them by 0:
every intensity is identified by the system with `j`'s rows and columns struck out. Node `j`'s own row has `b_j =
0`, so its fit is 0: no event in an observed stretch is a rate of 0 by least squares. What is not identified is
the case the window test's second half finds (`:516-530`): `j`'s events are all at the read's clock, so `φ_j(t) >
0` with a zero column. That one is rightly withheld.

Fix. Solve the reduced system over the nodes that have excited (the count test already says which), report every
intensity from it, and give `NaN` only to the `alpha_<j>_*` terms of `coef`; withhold all only where a node's
excitation is above 0 at the read and 0 over the observation. This reverses the "no fit" half of the 2026-11-23
HAWKES fix while keeping what it was for: the rounding is never fitted.

### M16-5 PRINCIPLE: under a clock window the weight a row reports and gates on is not the weight its fit is read from (pointer for X1 and M22)
`crates/rheon-core/src/hawkes.rs:1438-1444`, `:159-167`; `python/rheon/_spec_point.py:140-145`;
`CHANGELOG.md:2044-2047` (the library's rule, `expectile` too). *By reading.*

`n_eff` is read before `advance` trims the window at the row's stamp, and the intensity after. `window_size = 10`,
`min_weight = 5`, six events in `(0, 5]`, then a row at 14.9: it reports `weight_sum = 6`, passes the gate, and
its fit is of the events in `(4.9, 14.9]`, one or none. The analogy drawn to decay ("weight a decay takes at this
row is still undecayed") does not carry: a decay scales every sum alike and leaves the fit where it was, so the
pre-decay weight describes the fit read; a trim changes which rows the fit is of. Rule 8's own reason for the
window clause is "because that is what the fit is read from". The defect the 2026-11 change fixed (a row
reporting 5 against a floor of 3, withheld with no reason) is fixed as well by reporting the trimmed weight in
all three places. For `hawkes` the gate is the only guard on how many events a fit rests on (M16-8), so it
matters here more than elsewhere. Fix: read `n_eff` for the report and the gate after the trim at the row's
stamp, in `step` and in `read_ahead`; the accessor between rows stays the stored sum. X1 to settle it for every
clock-window model at once.

### M16-6 PRINCIPLE (552): `bocpd`'s prior rests on `d + 2` rows (2 under `obs_var`), and what it decides is large
`crates/rheon-core/src/bocpd.rs:389-400`; `python/rheon/_spec_changepoint.py:216-226`, `:490-496`. *Replica*
(`bocpd_runs_d1.out`).

The warm-up is a count of rows chosen as the least whose covariance exists, not as what the prior's scale needs.
The docstring states the cost for one feature ("a 3-row variance lies between 0.05 and 3 times the truth nine
times in ten") and the prior is then kept for the stream's life. In the replica the three-row prior alone moves
the live runs on the same kind of stream from 10 (variance 0.009) to every run ever made (5.4): a factor of
hundreds in a row's cost, the difference between M16-1 firing or not, and, by the docstring's own Notes, between
a model that calls every row a break and one that goes quiet. The condition behind the count is the precision of
the scale: its relative standard error is `sqrt(2 / (n_kish − 1))`, 1.0 at three rows. Fix: hold the rows until
that error is at a stated bound (1/2 is 9 rows of equal weight, 1/4 is 33; Kish's size carries the weights, and
`"full"` needs `n > d + 1` besides), with `warm_rows` and `warm_span` still overriding. Under `obs_var` with
M16-2's fix there is no scale to wait for.

### M16-7 PRINCIPLE: a `hawkes` intensity can be reported below 0
`crates/rheon-core/src/hawkes.rs:86-88`, `:907-914`; `python/rheon/_spec_point.py:162-163`;
`docs/records/HAWKES.md` ("Unconstrained"). *Replica* (`hawkes_early.out`: negative on 6 of 200 streams before
the fifth event).

The record's reason is about `α` (inhibition is reported as the data give it), and holds. The output is another
thing: an intensity is a rate, at or above 0 by definition, and a model with inhibition is `λ = (θᵀφ)₊`. For any
true intensity `max(λ̂, 0)` is at least as near as `λ̂`, and what a reader does with the column (a compensator,
`ln λ` in a likelihood, a rescaled clock) breaks below 0. Fix: report `max(θᵀφ, 0)` in `intensity_<t>`; leave
`coef` unconstrained.

### M16-8 PRINCIPLE: `hawkes`' only gate is numerical, and its default `min_weight` is 0
`crates/rheon-core/src/hawkes.rs:178-183`, `:889-903`; `docs/MODELS.md:311`. *Replica* (`hawkes_early.py`: the
docstring's process, one node, one decay, 200 streams).

A fit is reported as soon as `G` factorizes with pivots above `1e-10`, which two events give. Before the fifth
event 41 of 200 streams report an intensity outside a third to three times the truth; before the tenth, 12;
before the twentieth, 2. That is two parameters; a spec of two nodes and three decays fits seven a node and was
not measured. The floor of `1e-10` says the solve kept digits, not that the events identify the fit to any
precision. The library's condition for this elsewhere is an error inflation read from the fit (`sqrt(1 + edf /
n_kish)` under `max_error_inflation`). Fix: give `hawkes` that gate, with the parameters a node (`1 + D U`) over
the Kish count of that node's event rows as its statistic, so the default withholds a fit with no more events
than terms; not a row count.

### M16-9 PRINCIPLE: the Student-t's gamma term is a difference of two Lanczos values and loses digits with the run's length
`crates/rheon-core/src/bocpd.rs:1389-1391`; `special/lanczos.rs:10-36`. *Replica* (`lanczos.py`, against the
closed forms `ln(x(x+1)(x+2)(x+3))` and the half-step series).

`gamma_diff(ν, a) = lnΓ((ν+a)/2) − lnΓ(ν/2)` is of order `ln ν` and is formed from two values of order `ν ln ν`:
its error is 4e-13 at `ν = 1e3`, 1e-11 at `1e4` (the default `max_run`), 2e-10 at `1e6` and 1e-6 at `1e9` (a
`max_run` `hazard.rs:27-28` names as supported). It enters every run's log predictive on every row, so it is in
the persisted joint. At the defaults it is far below anything read. The move to `special` kept the function to
the bit (checked against the removed lines), which the state rule needs. First principles: a small difference of
large values is computed as the difference (for `ν/2` past about 50, `a/2·ln x` plus the series in `1/x`; exact
products for whole `a/2`). Fix only with the next change that moves `bocpd`'s outputs anyway, since this one
moves them by up to 1e-11.

### M16-10 DOC: `hawkes` does not say that `gap_cap` cuts the observation its base rate is read from
`python/rheon/_spec_point.py:54-62`, `:89-91`, `:231-234`; `docs/MODELS.md:6938-6940`;
`crates/rheon-core/src/hawkes.rs:1173-1186`. *Replica* (`hawkes_gap_cap.py`).

`gap_cap` is required with a clock, and everywhere else it only bounds how far a quiet stretch ages a fit. In
`hawkes` the step is the process's time: `G₀₀`, the observation, and every `R`'s decay read the capped step. On
the docstring's own process (`mu = 0.5`, `alpha = 0.6`, `beta = 2`; mean gap 0.8) a cap of 5 cuts 6% of the clock
and reads `mu = 0.55`; a cap of 2 reads `mu = 0.85`, `alpha = 0.52`; a cap of 1 reads 1.55 and 0.36. For a
Poisson stream `mu` is read as `mu / (1 − e^{−mu·c})`. Both examples pass `gap_cap=1e9` and neither says why. A
cap is right where the clock ran with the process stopped (a close, an outage) and wrong for a quiet stretch,
which is data. Fix: say so in the docstring's Parameters and in MODELS.md, with the figures, and say what the
example's `1e9` is for.

### M16-11 TEST: `bocpd` at its defaults, and the known-variance warm-up, have no test that would have caught M16-1 and M16-2
- No test steps a default spec (`prune_below = 1e-6`, `max_run = 10,000`, no `max_state_bytes`) through a quiet
  stream longer than the cap's 5,461 runs at one feature; `a_long_stationary_stream_…` (`bocpd.rs:3472-3511`) sets
  `max_run = 1,000`, the cap's tests set `max_state_bytes` to 2,048 (`tests/test_bocpd.py:1769-1806`,
  `bocpd/tests_523.rs:220`). Add 20,000 quiet rows at the defaults over several seeds of the three-row prior, the
  run completing and the runs held within the bytes.
- Every oracle of `obs_var` gives both priors (`tests/test_bocpd.py:1680-1725`,
  `tests/test_second_opinion_bocpd.py:613-638`); the warm-up path is held only to its length
  (`test_known_variance_high_d_warms_up_in_two_rows`, `tests_523.rs:367`). Add a level step found within a few
  rows from a warm-up whose first two rows are equal, and one whose rows are 0.03 σ apart.
- The negative-binomial hazard with `k > 1` is held to a hand enumeration over 10 rows, which is right for the
  recursion; add the hazard table itself against `scipy.stats.nbinom` in Python (`nb_hazard.py` here does it:
  9e-14 over 186 cells), since the Rust reference `exact_nb_hazard` (`tests_523.rs:12`) is another hand formula.

### M16-12 TEST: `hawkes` has no stream with tied clocks and sized marks at a node's first event without a window, and no real events
`hawkes/tests.rs:18-47` (the generator: ties and sized marks, but every node fires from the first rows),
`hawkes/window_tests.rs:281` (the tied case, window only), `tests/test_second_opinion_hawkes.py:13-17` ("the
nodes' clocks never meet"). The case of M16-3 is in none: a node whose first event shares its clock with later
rows, marks that are not 1, no window, held to `not_identified`. And every stream is simulated: a day of public
trades (sizes as marks, a node a side, many prints a millisecond) is the input the docstring names first and has
each of ties, sized marks, bursts and quiet stretches past any sensible `gap_cap` (M16-10) at once. Add both; the
second also where M16-4's reduced fit and M16-5's weight are decided.

### M16-13 TEST: rule 5, forms no fixture freezes
`crates/rheon-core/tests/state_fixtures.rs:2039-2075`, `:2295-2297`; `tests/cases/mod.rs:3734-3794`, `:3930-3990`.
- `hawkes`: no case is saved with `warned = true` or `over` set (a clock window past half its cap, and past it);
  `realized` has both (`state_fixtures.rs:2825-2828`).
- `bocpd`: `over`, `warned` and `warm_first` are written only when set and no case sets `over` or `warned`; the
  list of forms held non-empty has nothing for `bocpd_nb_known_var` (`cfg.extras.nb_hazard`, `obs_var`,
  `max_state_bytes`, and a run with an empty `m2`), so a regenerated fixture that lost them would pass.
  (With M16-1's fix `over` and `warned` leave the live-run path and stay for `warm_span` alone.)

### M16-14 DOC: statements the code does not keep
- `hawkes.rs:386-390` and `rheon-polars/src/spec.rs:4028-4041`: a spec with no window whose sums pass the cap
  (97 nodes at three decays: 266,960 bytes) is told "its window keeps 3120 bytes for each of its 0 rows … Lower
  window_events". Name the targets and decays there, as the `window_size` branch does (`spec.rs:4020-4027`).
- `_spec_changepoint.py:234-238`: a `warm_span`'s rows "are held to 256 MiB"; with `max_state_bytes` set they are
  held to that (`bocpd/span.rs:51-55`), and `:212-215` says `max_state_bytes` bounds the live runs only.
- `_spec_changepoint.py:196-204`: "`hazard_k = 1` recovers a constant per-row hazard of `1 / hazard_p`" reads as a
  chance above 1; it is `hazard_rows = 1 / hazard_p`. The entry gives neither the support (a run of at least
  `hazard_k` rows; no break can follow a run shorter than `hazard_k − 1`) nor the mean, `hazard_k / hazard_p`,
  which is what a user sets it by. MODELS.md `:6484-6489` has the support and the same wording of `k = 1`.
- `docs/OUTPUTS.md:804-809`: the warm-up is "by default the feature count plus 2"; it is 2 under `obs_var`, and
  a span under `warm_span`.
- `docs/records/HAWKES.md` ("keeps only the clock it stepped over, `carry`"): the model has no `carry`; the
  stream scores a zero-weight row by `predict` and hands it to no model (`hawkes.rs:90-96`). A record, so low.

## Checked and found sound

- M14's pointer: neither `hawkes` nor `bocpd` implements `target_n_eff_into` or calls `Place::peek`. `hawkes`
  keeps its own `ClockTrack`; every read uses the stamp the step was handed, or the last handed stamp moved by
  `d_clock` (`stamp_ahead`), or its own summed clock where no stamp was ever handed, so no read compares the
  summed clock with the stream's stamps. (A step with no stamp after stamped steps would; the stream stamps every
  step of a clock window.) `bocpd` steps its `Place` only while the warm-up runs, on the stamps it is handed.
- `hawkes`: `G₀ₐ` and `Gₐᵦ` by parts, re-derived with marks, forgetting and several nodes on one row (`Q`'s
  cross term); the recursion's order (decay, read, learn); `g0_step`; the left limit (rule 2).
- `hawkes` window: `drop_oldest` takes back `b_j[0]`, `Q`, `R` and `b_i[(j,u)]` through `F_e = fwd + e^{−β(t_m −
  t_e)}·B`; `form_old_block`'s backward recursion, refit and times (also at one row and at `window_events = 1`);
  `gap_before` in all three positions; the emptied window's reset; `G₀₀` in both windows; `predict` equal to the
  step on both paths; the cap checked before any field moves.
- `hawkes`: zero-weight first row leaves no NaN in the state (rule 9); `rate` and the 0.1% refusal; state shape
  and cap checks on load; `rebase` of a state saved before the gaps.
- `bocpd`: the negative-binomial hazard's reduction (re-derived; scipy 9e-14), its use at the run's length before
  the row, `H = 0` below `k − 1` rows and the empty run of no mass, the clamp at the folded run; `grow_into`'s
  weight-0 guard; `Branches::over` at a step past the doubles; `scatter`/`pull`'s overflow forms; the `d ≤ 8`
  product path against the block path; the known-variance predictive and posterior mean against the normal-normal
  pair; `count_runs_after` against `prune`; `check_loaded`; `Serialize for BocpdCfg` (suffix order kept).
- `ln_gamma_lanczos` is the removed `ln_gamma` to the character, on the platform's `ln` as before.
- `run_length`: the definition against Polars' `rle` (nulls, `0.0`/`-0.0`), `abs_tol` inclusive and Polars' name
  (`is_close`), integers whole with the tolerance converted to nanoseconds by the plan, weight 0, restart, 48
  bytes, never null from the window engine (weight is always 1 there).
- Oracles: tick's least-squares models for `hawkes` (fit, loss, window, clock window); the package's whole
  posterior and the pruning bound for `bocpd`; both are third-party where one exists.

## Pointers for other parts

- X1, M22: M16-5 (the weight under a clock window) is the library's rule, not `hawkes`' alone.
- X2: M16-6 (`bocpd`'s `d + 2` and 2).
- X3: M16-1 (`bocpd`'s runs are bounded by `max_run` at the call; the run-time refusal is the wrong instrument).
- X4: `bocpd.rs`'s module docs cite `docs/PLAN.md` tasks and `docs/ENHANCEMENTS.md` throughout; whether Rust
  module docs are reader-facing under the no-plan rule is X4's to say.
