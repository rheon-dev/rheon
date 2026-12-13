# REVIEW M14: `dependence`, `deco`

Code read at `rheon/main` 3d174eac1: every line of `crates/rheon-core/src/dependence.rs`, `dependence/mi.rs`,
`dependence/ranks.rs` and `dependence/tests.rs` (all new), every changed line of `deco.rs`
(`git diff v2.0.0 3d174eac1`, 19 hunks) with the code around each; the wiring (`rheon-polars/src/spec/dependence.rs`,
`bank/dependence.rs`, `bank/fields.rs`'s dependence block, `stream/any_model.rs`, `stream/state_cap.rs`, `defaults.rs`,
`spec/clock.rs`, `spec/models.rs`, and `stream.rs` where it reads a model's per-target weight, stamps a row and names
a wait); `python/rheon/_spec_dependence.py`, `_spec_deco.py`, `ModelBank.dependence`'s docstring;
`tests/test_dependence.py`, `tests/test_second_opinion_deco.py` (header and oracles), `tests/test_deco.py` (outline);
the contract cases (`model_contract/generated.rs`), the fixture cases (`tests/cases/mod.rs`,
`state_fixtures.rs`'s decode list, `rheon-polars/tests/state_fixtures.rs`'s `bank_dependence`); MODELS, OUTPUTS,
CHANGELOG and STATE-CONTINUATION (the twenty-sixth exception) for the part. No build was run. Numbers marked
*replica* come from numpy/scipy ports of the formulas (`.claude/coord/584/M14-evidence/`: `xi_ties.py`, `mi_bias.py`,
`mm_weights.py`, `deco_tails.py`, `deco_eu.py`, `doc_example.py`, each with its `.out`; run with
`uv run python -I`), not from the Rust build. Findings marked *by reading* were traced through the code and not run.

## Verdict

The arithmetic of both models is sound where it was tested: MI's ratio form, Miller-Madow's sign, tau-b's counters,
the midrank Spearman, eq. 1.2 of Chatterjee and `deco`'s ratio level and Kish warm-up each equal their definitions,
and `deco`'s stated expectations of `u` are exact (replica, six of six to four digits). The defects are in choices
around the arithmetic. In `dependence`: `xi` breaks ties in `x` by arrival order, which on a serially dependent target
reads 0.4 to 0.9 for independent columns; the clock-window read recomputes Kendall by brute force (`O(W²)` a pair) on
every row whose stamp expires another, where the docs say `O(W)`; the bin warm-up counts rows, so a target absent
while it runs gets no edges and reads an MI of exactly 0 for the rest of the stream; a throttled rank is a two-row
value that passes `min_weight`; and the per-target weight the stream gates on compares the model's own summed clock
with the stream's stamps, which on a number clock that starts below zero reads every row as expired. The defaults
(16 x 16 bins whatever the window or half-life) put the plug-in MI of independent columns above that of a
correlation of 0.5 at a half-life of 200, and the one correction offered (`mi_mm`) is refused exactly there, though
it extends to any weights through Kish's size. `deco`'s change is correct for Gaussian rows, which is all it was
tested on; on heavy-tailed rows the ratio of means gives up the bounded, scale-free row estimate it replaced, and
the bias it was built to remove can be removed without giving that up.

Counts: BUG 5, PRINCIPLE 8, TEST 3, DOC 2, USER 0.

## Findings

### M14-1 BUG: `xi` breaks ties in `x` by arrival order, so a serially dependent target reads as dependence
`crates/rheon-core/src/dependence/ranks.rs:414-417` (the stable sort), `:468-474` (the adjacent differences),
`:394-396`; `python/rheon/_spec_dependence.py:227-229`; `docs/MODELS.md:5576-5578`; `docs/OUTPUTS.md:529`;
`tests/test_dependence.py:101-116` (the rule pinned as the reference).

What is wrong. Chatterjee's statistic sorts by `x` and sums `|r_{i+1} − r_i|` over neighbours; among equal `x` he
breaks ties uniformly at random, so that neighbours inside a tie group are unrelated. Here they are left in arrival
order. In a stream the rows are a time series, and inside a tie group arrival order is time order: if `y` is
serially dependent, neighbours in time have close ranks, the sum is small, and `xi` is large whatever `x` is.

Failure (*replica*, `xi_ties.py`, window 500, 200 streams each, `x` independent of `y`):

| `x` | `y` | arrival-order `xi` (the code's rule) | mean over random tie breaks |
|---|---|---|---|
| constant | random walk | +0.888 | 0.000 |
| 5 levels | random walk | +0.770 (min +0.541) | 0.000 |
| 20 levels | random walk | +0.560 | 0.000 |
| 100 levels | random walk | +0.170 | −0.002 |
| 5 levels | AR(1), 0.9 | +0.432 | 0.000 |
| constant | a trend | +0.994 | 0.000 |

The null's standard deviation at 500 rows is 0.028. A feature rounded to a tick, a count, a flag or a regime label
against a price level, a volatility or any smoothed series reads as strongly dependent. The docstring and OUTPUTS
say a measure is null "when a column is constant in the window"; `xi` of a constant `x` is a number near 1.

First principles. The estimator is defined with random ties because the statistic must not depend on an order that
carries information; determinism was the reason for arrival order, and it does not need it. The numerator is a sum
of adjacent differences, so its expectation over uniformly random tie breaks is exact and closed: inside a tie group
of `m` rows, `(2/m)·Σ_{a<b}|r_a − r_b|`; between consecutive groups `g`, `h`, the mean of `|r_a − r_b|` over
`a ∈ g, b ∈ h`. Both come from the group's sorted ranks and prefix sums, `O(n log n)` in all, a function of the
window's multiset (deterministic, chunk invariant), equal to today's value where `x` has no ties, and exactly 0 for a
constant `x` with distinct `y`. `xi_ties.py` checks the closed form against 400 random tie breaks (0.00279 against
0.00297). scipy's note calls the average "computationally infeasible" because it thinks of enumerating; it is not.

Fix. Compute the tie-averaged numerator (or return null for a constant `x`, as the docs already say); move the
Python reference from `_plain_xi_arrival_order` to the mean of scipy's `chatterjeexi` over jittered `x`, which is
the oracle scipy's own docstring gives. Output-moving on any window with ties in `x`.

### M14-2 BUG: under `window_size` the read is brute force: Kendall `O(W²)` a pair on every row that expires another
`crates/rheon-core/src/dependence.rs:1750-1756` (the step's read at the row's stamp), `:923` (`skip`), `:1030-1039`
(Kendall), `:980-1020` (MI), `:960-961`, `:1046-1055` (Spearman and xi); `ranks.rs:322-351` (`kendall_slice`, whose
comment says "used only by non-mutating `predict_at`"); `mi.rs:616-668` (a `vec![0.0; bx*by]` a pair a read);
`ranks.rs:2`, `dependence.rs:36-38`, `_spec_dependence.py:226`, `CHANGELOG.md:678-679` ("`O(W)`").

What is wrong. `step_into` reads at the row's stamp before it trims the window, so whenever the stamp has expired at
least one row (`skip > 0`) every measure is recomputed from the ring: Kendall by the double loop over the surviving
rows, MI by re-binning the ring into a freshly allocated table, Spearman and xi by a fresh sort (then sorted again by
the refresh after the row is learned). On a clock window in steady state about one row leaves for each that enters,
so this is the common row, not `predict_at`'s rare one.

Failure. `measures=["kendall"]`, `window_size` holding 1,000 rows, ten features: 4,995,000 comparisons a row in the
read, against 20,000 in the incremental update the docs describe (250x). At the 4,681 rows the default 256 KB cap
admits for one pair with stamps, 10.9 million a row for that pair (1,170x); at a raised cap the model does not
finish. The benchmark and the CHANGELOG's timings cover `window_rows` only (`budgets.toml:354`), where `skip` is
always 0, so no budget sees it. "0 steady-state allocs/row" does not hold on this path either.

First principles. The counters are exact integers, so the read at a later stamp is the counters less the pairs the
expiring rows form with the rows after them: `O(skip · W)`, to the bit of both the brute force and the counters
after the eviction. Simpler still: rows leave the window at the row's stamp whatever the row's weight or label, so
trimming is not learning; trim first, then read at `skip = 0` (`O(1)` Kendall, `O(B_x·B_y)` MI, held or one fresh
sort for the ranks), and keep the non-mutating subtraction for `predict_at`, written with the eviction's own
arithmetic so `predict == step` holds to the bit.

Fix. Trim before the read in `step_into`; give `predict_at` the counter subtraction and a table copy less the
expired rows; add a `window_size` case to the benchmark.

### M14-3 BUG: the bin warm-up counts rows, so a target absent while it runs reads an MI of 0 for good
`crates/rheon-core/src/dependence.rs:1930-1939` (freeze on `h.rows` / `rows_learned`), `:1518-1532` (a target's
edges from its finite values), `crates/rheon-core/src/margbins.rs:1986-1989` (fewer than 2 values: no edges),
`mi.rs:47-52`.

What is wrong. The warm-up closes after `bin_warm_rows` learned rows (or its span), whatever each column held on
them. A target that is null on those rows has fewer than two finite values, `edges_from` returns no edge, and the
target gets one bin. Edges never move again, so every later row of that target falls in bin 0 and
`MI = Σ_a (n_a/N)·ln 1 = 0.0`: a number, not a null, with no reason beside it. `mi_mm` reads 0 as well.

Failure. `rp.spec.dependence("d", targets=["y", "y_fwd"], features=[...])` where `y_fwd` (a forward return, a label
that starts late, a second instrument) is null for the first 1,280 rows: `mi_<f>_y_fwd` is `0.0` on every row of
the stream after it. Present on 3 of the 1,280 rows, it gets at most two edges for good. Under `window_rows` with
ranks the edges come from the ring at `rows_learned >= warm`, with the same result.

First principles (552). The warm-up's condition is each margin's own: its edges rest on enough of its own values
(M7-5 gives the count in Kish's size). A count of rows stands in for it and fails when a column is not on every row.
Fix: freeze a margin when its own finite weight meets the condition, start a pair's table when both of its margins
are frozen (replaying the held rows for that pair), and report null with `below_warm_rows` for a pair still waiting.
At the least, a margin that ends the warm-up without the values to place an edge must read null, never 0.

### M14-4 BUG: a throttled rank is a two-row value, and it passes `min_weight`
`crates/rheon-core/src/dependence.rs:1952-1985` (`rows_learned == 2` at `:1959` and `:1969`), `:971` (the gate, on
the live weight), `:1056-1065` (the held value).

What is wrong. Under `rank_every_rows = D > 1` or `rank_every`, the first refresh is at the second learned row and
the next `D` rows later. Between them the read returns the held value, and the gate beside it compares the *current*
weight with `min_weight`. The held value's own sample is not kept.

Failure. `measures=["spearman"], window_rows=500, rank_every_rows=100, min_periods=30`: rows 31 to 102 report the
Spearman of the first two rows, `+1.0` or `−1.0`, with `weight_sum` 30 to 101 beside it. The first refresh also
counts learned rows, not the pair's: a target null on one of the first two rows holds null for the whole first
period although the window has up to `D` complete pairs.

First principles (552). `rows_learned == 2` stands for "the first row a rank is defined", and a throttle's promise
is bounded staleness. Both are conditions on the pair's sample: a held value must have been computed from a sample
that met the gate, and must not rest on less than a stated share of the rows in hand. Fix: keep each held value's
pair count; refresh when the cadence is due, when the held value was computed below the gate and the pair is now at
it, or when the pair's sample has doubled since (a handful of extra sorts while the window fills, none after).

### M14-5 BUG: the per-target weight compares the model's summed clock with the stream's stamps
`crates/rheon-core/src/dependence.rs:2025-2040` (`p.peek(0.0)`), `crates/rheon-core/src/clock_span.rs:107-109`,
`crates/rheon-core/src/clock.rs:380-385`, `crates/rheon-polars/src/stream.rs:4431` (read before `stamp_next` at
`:4631`), `:4749-4766` (the gate). *By reading.*

What is wrong. `target_n_eff_into` is called before the row's stamp is handed, so `Place::peek(0.0)` returns
`Stamp::Raw(own, 0)`, the sum of the steps the model has taken, which starts at 0. The ring holds the stream's
stamps, on a number clock `Raw(value, removed)` (or `Int`), the column's own value. `expired_count` then reads each
row's age as its true age less the clock's first value.

Failure. A float clock running −100, −99, ..., `window_size = 10`, `min_periods = 5`: every row's computed age is
its age plus 100, every row reads as expired, the stream is handed weights of 0 and withholds every row
(`below_min_weight`) while the core's own read, at the true stamp, has ten rows. With a first value in (−10, 0) the
weights are under-read by the rows that many units from the edge. On a temporal clock under `closed="both"` with
steps that are not whole seconds the summed doubles pass the span by an ulp (0.1 + 0.1 + 0.1 > 0.3) and the edge row
is dropped from the weight. With `min_periods` unset (0) nothing is withheld, which is why no test sees it.

First principles. A read that is not given a stamp must not invent one in other units. The state already stands
trimmed at the last learned row. Fix: return `target_w` as it stands (the hold's sum while warming), with no
`expired_count`; the core's read gates the row at its true stamp. Pointer for X3/M22: any other model whose
`target_n_eff_into` or accessor calls `Place::peek` without a handed stamp has the same mismatch.

### M14-6 PRINCIPLE (the 2026-11-22 decision): `deco`'s ratio level gives up the bounded, scale-free row estimate; the bias can go without that
`crates/rheon-core/src/deco.rs:37-71` (the level), `:1052-1090`, `:1093-1166`; `docs/records/STATE-CONTINUATION.md:633-679`.

What the decision did. The mean of `u` is biased toward 0 (exactly as stated: `deco_eu.py` reproduces all six of the
test's `E[u]` values to four digits), so the level became `EW(A)/EW(V)`. That is the Gaussian maximum-likelihood
estimate and is unbiased for Gaussian rows. But `u = A/V` is self-normalised: it is unchanged by any common scale on
the row and bounded in `[−1/(n−1), 1]`, so one row moves the mean of `u` by at most its share of the weight. `A` and
`V` are quadratic in the row and unbounded: a row three times too large counts nine times. The module's own warm-up
argument ("its fourth moment ... exists only for ν > 4; below it one row's square can outweigh the window") is the
argument against averaging `A` and `V` on rows whose own tails are that heavy, and returns commonly are.

Evidence (*replica*, `deco_tails.py`: 10 series, true 0.5, half-life 100, the model's pre-row standardiser and
`n_e > 5` gate, 30 streams of 6,000 rows; rmse and worst error of the level over rows 1,000 on):

| rows | ratio level (today) | `g_n⁻¹(EW mean of u)` |
|---|---|---|
| Gaussian | 0.025 / 0.086 | 0.031 / 0.134 |
| multivariate t, 5 df | 0.037 / 0.253 | 0.030 / 0.111 |
| multivariate t, 4 df | 0.043 / 0.231 | 0.030 / 0.120 |
| multivariate t, 3 df | 0.073 / 0.501 | 0.031 / 0.132 |
| Gaussian with a persistent common volatility | 0.051 / 0.357 | 0.036 / 0.264 |

First principles. Because `u` does not see the row's scale, its expectation is the same function `g_n(ρ)` under
every elliptical law with that correlation, the Gaussian's: `u = (n/(n−1))·a/(a+b) − 1/(n−1)` with
`a = (1 + (n−1)ρ)·χ²₁`, `b = (1−ρ)·χ²_{n−1}`, so `E[u]` is a one-dimensional Beta integral, monotone in `ρ`.
Reading the level as `g_n⁻¹` of the weighted mean of `u` removes the bias the decision was after and keeps a
statistic valid whatever the tails (CLAUDE.md's "self-normalised" case). Its cost is stated in the table: about a
fifth more error on exactly Gaussian rows. It also needs `g_n` (a table or a series per `n`, the count of columns
with a spread), and between two blocks `E[u_AB]` depends on the two within levels as well, so the pair's map is not
one-dimensional (keep the ratio there, or tabulate). The spikes case (a 15 sd print in one cell) is left out of the
table on purpose: there the two estimate different things, the ratio the Pearson correlation of the contaminated
rows (0.235) and the other the bulk's.

Fix. Adopt the inverted mean of `u` for the within-block level, or offer it as the level under a named option and
state in the docstring what the ratio costs on heavy tails. It is a layout change (the old state's `rho_bar` is nearly
the mean it needs, taken over every row and not the warm ones, so a schema-71 state could continue instead of restarting). If it is not adopted, the docstring
should say the level assumes a finite fourth moment of the rows, and M14-15 asks for the test either way.

### M14-7 PRINCIPLE: the default 16 x 16 bins ignore the sample the table is read from, so the plug-in bias is the reading
`crates/rheon-core/src/dependence.rs:87` (`DEFAULT_BINS`), `:89-97`, `:272-275` (the warm-up shrunk to the window);
`crates/rheon-polars/src/spec/dependence.rs:197-198`.

What is wrong. Plug-in MI is biased up by about `(B_x − 1)(B_y − 1)/(2·N_e)`, `N_e` Kish's size of the weights in
the table. The default asks for 5 rows a joint cell to size the *warm-up* (Cochran's rule), then reads the table
from a window or a decay that may never hold that many, and shrinks the warm-up to the window in silence.

Evidence (*replica*, `mi_bias.py`, independent columns, true MI 0): at the default bins a half-life of 200 reads
0.193 nats, a half-life of 50 reads 0.672, `window_rows=300` reads 0.440; a bivariate normal at correlation 0.5 has
0.144 and at 0.7 has 0.337. The first-order formula gives 0.195 for the half-life of 200.

First principles. The condition the code already adopts belongs to the sample MI is read from:
`5·B_x·B_y ≤ N_e`, with `N_e = window_rows` or `(1+λ)/(1−λ)` on a row clock, known when the spec is built. Fix:
derive the default bins from it (the largest `B ≤ 16` with `5B² ≤ N_e`: 7 at a window of 300, 5 at a half-life of
50), leave an explicit `bins` alone, and raise a notice when explicit bins break the condition; under a clock the
same check runs on the live weight. With M14-8 the corrected measure is available wherever the plain one is.

### M14-8 PRINCIPLE (decision re-derived): `mi_mm` extends to any weights and to decay through Kish's size
`crates/rheon-core/src/dependence.rs:470-476` (refused beside a decay), `:975`, `:1024-1026` (null under a weight
other than 1); `mi.rs:158-165`.

Miller and Madow's term is the first-order bias of the plug-in entropy, `−½·Σ Var(p̂_i)/p_i`. For weighted
proportions `Var(p̂_i) = p_i(1−p_i)·Σw²/(Σw)²`, so the term is `(B−1)/(2·N_e)` with `N_e = (Σw)²/Σw²`: the same
correction with Kish's size for the count. Evidence (*replica*): independent columns under a half-life of 200 at
16 x 16 read 0.193 plug-in and −0.002 corrected, at 8 x 8 under a half-life of 50, 0.164 and −0.006 (`mi_bias.py`);
under weights uniform on (0.25, 2.5), 500 rows, 8 x 8: plug-in 0.062, corrected with `N = Σw` +0.026, with the row
count +0.013, with Kish's size +0.002 (`mm_weights.py`). Fix: keep `Σw²` beside each target's weight (one double,
decayed by `λ²`, subtracted on eviction as the weight is), use `N_e` in the correction, and drop the refusal and the
unit-weight null. Unit weights without decay are unchanged to the bit (`N_e = N`).

### M14-9 PRINCIPLE: edges are learned once while the table forgets, so drift empties the bins
`crates/rheon-core/src/dependence.rs:1495-1534`; `docs/MODELS.md:5549-5551` ("learned once").

A decay or a window is asked for because the stream moves; the quantile edges are those of the first
`bin_warm_rows` rows for ever. A feature whose level drifts (a price, a count, a volatility) ends with its mass in
one or two bins, and MI falls toward 0 whatever the dependence, with nothing in the output to say so. MI is
invariant to monotone maps of each margin, so the natural bins are equal-mass bins of the sample being read. Fix,
in order of cost: where the value ring is kept (any rank measure), re-learn the edges from the window on the rank
cadence and rebuild the table from the ring (`O(W)` a refresh, exact); elsewhere report each margin's occupancy (its
entropy against `ln B`, free from the row and column sums the read already forms) as a field, and withhold with a
reason when a margin has collapsed to one occupied bin, where MI is 0 by construction. M7-5 asks for the same notice
on `marginal`'s edges.

### M14-10 PRINCIPLE (537): each group keeps scratch as large as its window outside the cap, and `state()` clones it
`crates/rheon-core/src/dependence.rs:626-634`, `:775-797`, `:2050-2052`; `ranks.rs:356-367`.

`RankScratch` holds eight vectors of the window's length (64 bytes a row) in every model, so in every group and
instance, and none of it is in `state_bytes`. For one pair the ring is 24 bytes a row: at the default cap the window
admits 10,900 rows and the scratch is 699 KB beside a 256 KB cap; at the 64 MiB ceiling, 171 MiB a group. The
derived `Clone` copies it into every `state()` and `restore`. The cap's reason is memory held "beside every other
group's". Fix: hold one scratch per caller (the bank's worker), passed into the step, so it is `O(W)` once and not
per group; or count it. Drop it from `Clone`.

### M14-11 PRINCIPLE (rule 8, S2): `deco` gates `rho` on the standardiser's weight, not the level's
`crates/rheon-core/src/deco.rs:876-886`; `:1093-1166` (`rho_w`, each value's own weight).

Since the warm-up and the restart, a level's weight is no longer the standardiser's. `min_weight` still reads
`diag.n_eff()`. Failure: a schema-71 state at a half-life of 20 loads with `weight_sum` 29.4 and its level
restarted; with `min_weight = 25` the gate is open, and the first `rho` after the cold rows is one row's `A/V`,
reported as resting on 29.4. The same for a block whose second column starts moving late: its level's first rows
report under a `weight_sum` in the hundreds. Fix: withhold each value below `min_weight` by its own `rho_w` (and
say in OUTPUTS that `weight_sum` is the standardiser's).

### M14-12 PRINCIPLE: a derived default and a state's validity depend on `size_of::<Dependence>()`
`crates/rheon-core/src/dependence.rs:327-329` (`base_bytes`), `:276-300` (the warm-up clamp), `:1648-1663`,
`:573-580` (`validate` on restore).

`resolved_bin_warm_rows` is recomputed from the cfg on every call and, where the cap clamps it (from 24 features at
the defaults), depends on the in-memory size of the struct in the running build. A later build that adds a field
moves it: a state saved in mid warm-up then closes its warm-up on another row than its own continuation, or fails
`has_valid_state` (`h.rows >= warm`) as damaged; a state within a few hundred bytes of its cap fails `validate`.
None of that is a layout change, so no schema bump or fixture would catch it. Fix: resolve the warm-up once, at
`new`, and keep it in the state; count the struct by a constant written in the source. The clamp is also silent
where the precision the default was derived for is not delivered (M7-5): say so in a notice.

### M14-13 PRINCIPLE: smaller ones
- `dependence.rs:1761-1769` (core callers only; the stream scores a zero-weight row by `predict_at`): a zero-weight
  step under `window_size` trims the window and leaves the held Spearman and xi as they were, so the next row at the
  default cadence reads ranks over rows that have left. Fix with M14-2: a zero-weight row moves the place and trims
  nothing (the read handles expiry), or refreshes after trimming.
- `deco.rs:592-600`: a decay whose steady state holds five effective rows or fewer never warms (a half-life of
  `"1m"` on minute bars), and `rho` is null with `below_warm_rows` for the whole stream. On a row clock that is
  known when the spec is built: refuse it or raise the unreachable-floor notice the stream has for `min_weight`.
- `dependence.rs:423-428`: `window_rows = 1` is accepted (the docstring says at least 2); with a rank measure it can
  never report. Refuse it.
- Rank measures count rows and ignore the `weight` column, while `weight_sum` and the gate beside them sum it.
  Either refuse a weight other than 0 or 1 beside a rank measure or say it in the docstring and OUTPUTS.
- `deco.rs:1096-1101`, `:1142-1145`: dead branches (`learn_ratio` is only reached with `w > 0`); they leave
  unkillable mutants. Remove them.

### M14-14 TEST: no test holds a value read through a clock window to an oracle
`tests/test_dependence.py:537-575` (asserts `weight_sum` and the reason only), `dependence/tests.rs:703-748` (six
rows of `x = y`), `model_contract/generated.rs:2985-3000`. The whole `skip > 0` path (`kendall_slice`,
`read_pair_from_value_ring`, `read_pair_from_bin_ring`, `gather_pair` at a skip, the live weights) is held only to
itself (`predict == step`, chunk invariance). Add: an irregular clock, all five measures, `closed` both ways, MI-only
and with ranks, each row against scipy and scikit-learn on the rows whose clock lies in the window; and the cases
that would have caught M14-5 (a number clock starting below zero with `min_periods` set) and M14-4.

### M14-15 TEST: `deco` is tested on Gaussian and uniform rows only
`crates/rheon-core/src/deco.rs` tests (`gaussian`, `stream`), `tests/test_second_opinion_deco.py:37-45`,
`tests/test_deco.py:33`. Its use is returns. Add a multivariate t stream (4 and 3 df) and one cached public return
panel, holding the level to the truth (or to the dense DCC on the panel) with the tolerance the tails allow; today
the table in M14-6 is what such a test would record.

### M14-16 TEST: smaller ones
- Rule 5: no core or bank fixture freezes `bin_ring` (MI alone under a window, by rows or by clock), nor a hold with
  `lams` (warm-up under a decay), `stamps` or `first_stamp` (`bin_warm_span`); `state_fixtures.rs:2441-2472` lists
  the forms held non-empty and these are not among them.
- `dependence/tests.rs:459-496`: the decayed MI's reference is `mi::mi_from_slice`, the code under test; use
  `plain_mi_and_mm` on the decayed table, as the Python test does.
- `dependence/tests.rs:631-633`: Spearman has no reference in Rust, only its range; add the midrank Pearson by
  hand (the only tests `cargo mutants` sees).
- No test where a target is null through the warm-up (M14-3), nor xi on a constant or tied `x` beside a trend (M14-1).

### M14-17 DOC: statements the code does not keep
- `_spec_dependence.py:125`, `spec/dependence.rs:19-22`: bins "from 2 to 256"; the code takes up to 65,534
  (`mi.rs:36`, `dependence.rs:481-496`).
- `_spec_dependence.py:150`: `window_rows` "at least 2"; the code refuses only 0.
- `_spec_dependence.py:186-189`, `_bank.py:2830-2834`: null "when a column is constant in the window": `mi` of a
  constant column is `0.0` and `xi` of a constant `x` is a number (M14-1); OUTPUTS.md:529 is right for `xi` and
  silent for `mi`.
- `_spec_dependence.py:223-226`: "`MI_MM` subtracts ... (matching `sklearn.metrics.mutual_info_score` ...)": it is
  `MI` that matches scikit-learn; nothing there computes Miller-Madow.
- `CHANGELOG.md:682-684`: the 510 entry still gives the default warm-up as `min(1000, window_rows)`, which line 170
  of the same unreleased section replaces.
- `docs/MODELS.md:5586-5593`: the ring is `8·(k+T+1)` bytes a row (not `16 + 8(k+T)`), the bin ring
  `8 + 2(k+T)` (not 12), and at the stated shape the code gives 60.9 KiB windowed MI, 94.2 KiB ranks and 125.9 KiB
  for all five, where the text says 53, 105 and 157 (the CHANGELOG's 64.1, 98.2 and 130.6 are the code's with the
  struct).
- `withheld_reason` reads `below_warm_rows` on rows where the rank fields report (ranks beside an MI still warming);
  OUTPUTS should say the reason is MI's.

### M14-18 DOC: code comments
`ranks.rs:394-395` cites `STUDY-510-DEPENDENCE.md`, which is not in the repository; `ranks.rs:322-323` and
`mi.rs:616-617`, `:642-643` say "used only by ... `predict_at`" (M14-2); `dependence.rs:964-966` is a note to self
("wait: ..."), and `:891-892` binds `h` to discard it.

## Checked and found sound

- MI: the ratio form equals `H_x + H_y − H_xy`; Miller-Madow's sign and cell counts; the clamp at 0 on `mi` only.
- The decayed table: undecayed cells against one scale, the fold at `1e-50`, the hold's per-row decay with the
  zero-weight rows' pending factor, replayed in order; `n_eff` read before the row's decay (rule 8).
- Windowed tables: per-cell counts zero a cell exactly; the resum on cancellation rebuilds from the ring in order.
- Kendall: the four counters under insert and evict are the brute force's integers, both layouts of the ring's
  slices; tau-b's denominator and its null on a constant column.
- Spearman: centred midranks `(lo + hi − n)/2` are exact half-integers; Pearson on them is scipy's.
- xi: `r_i`, `l_i` and eq. 1.2 as written, in integers; equal to scipy on distinct `x`.
- Out-of-sample (rule 2): every read precedes the row's update; the cap check precedes any mutation.
- Chunk invariance and restore (rules 3, 5): nothing reads a `VecDeque`'s layout; scratch is skipped and out of
  `PartialEq`; `has_valid_state` holds each form's shape and the cap.
- Rule 9: a first row of weight 0 divides nothing; a refused row goes back at weight 0.
- 537 (apart from M14-10): ring, hold, tables, counters and held values are each sized by the spec or checked by
  `HeldCap` as rows come; Kendall's `i64` and xi's `i128` sums cannot overflow below the ceiling.
- 552 (apart from M14-3, M14-4): `n < 2`, `bin_warm_rows >= 2` and `start_due`'s 2 are definitions, not tuned
  counts; `deco`'s `n_e > 5` is the existence of the fourth moment, in Kish's size.
- `deco`: `A`, `V`, `C_AB` and both dynamics against their definitions; the bounds by Cauchy-Schwarz with each
  pair's own denominators; `age_w2_share`'s recursion is `Σw²/(Σw)²`; the half-life of 1.71 rows; the six stated
  `E[u]` values and "about 0.41" for a wide row (replica: 0.4052 to 0.4083); the restart of a schema-71 state as
  the twenty-sixth exception words it.
- The docstring's example for `dependence` prints what a replica prints (`mi=1.34, xi=0.87, spearman=+0.04`).
- No reader-facing text of the part cites the plan, a task or a record.
