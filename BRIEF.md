# Brief: defaults in the data's units (PLAN 906), then 981

Your merge is in, thank you. This commit is on the merged branch. Read `CLAUDE.md`'s hard rules (5, 8, 9, and "No row counts") and PLAN 906 and 981.

**Model:** Opus at high effort does the work, because these move released defaults and saved models. Haiku may coordinate, never do it.

Three parts, in this order, one commit or more each, a push at each:
1. **`rls` at its defaults has no prior** (design 4.2).
2. **`ewm_profile(stat="quantile")` anchors each bin** (design 4.3).
3. **981**: a window without a half-life keeps a wild value's rounding for good. First list the models that keep a window as running sums less a snapshot and measure each; derive
   the condition for a rebuild (the rounding left by what was taken off, against what is left); one shared helper if it fits. State the worst case's cost.

The designs are a reviewer's and were not built: check each claim you rest on, above all the ones it says it did not read, and say in the commit message where it was wrong.
`hmm`'s part (4.4) belongs to another session, and the sweep (4.1) to a third: leave both. That session holds the ledger; you delete nothing from it.

- Test first, a test on each side of every condition you add, oracles as the design names them. No tuned constant, no fixed row count.
- A frozen fixture that moves, a model saved by 2.2.0 that would go on otherwise, state growth beyond the design's, or a row more than about 1% dearer: write "Question:" in a commit
  message with exact figures and go on with the next part. The coordinating session reads the branch; ask the owner nothing.
- CHANGELOG and the docstrings with each part. PLAN entries stay where they are.

Close with `scripts/quick.sh --extended --base <this commit>`, workspace clippy, fmt, ruff and mypy; delete this file; last commit "Done: 906 and 981", saying what changed for a user, what was
measured and what was not checked. Push at least every 30 minutes, marked (wip) while unfinished, to this branch only.

## 2. Two rules every design below uses

**The rule for a default.** A default may hold no number in the units of the features, the
target or the weights, and no count of rows. Where a model needs a size it has not been
given, it takes the size from the rows it has learned (a spread, a curvature, a density),
and until those rows give one it takes no step in that direction or withholds with a
reason. Where no size is needed at all, the default is none (see `rls`).

**A model saved by 2.2.0, for every default moved here.** The policy already exists and
needs no new decision: `crates/rheon-polars/src/spec/pinned.rs`, "A default that moves".
Each default moved gets a pinned key whose `Era::Released` value is 2.2.0's. A bank saved by
2.2.0 then goes on under the rule it was built with, to the bit, including groups first met
after the load. That is hard rule 5's tier (b) in its strict form. No frozen fixture's check
is relaxed, no exception is added to `STATE-CONTINUATION.md`, and the owner need not be
asked. Two things the builder must check and I did not read: how a key that a schema-75 file
lacks is filled at load (it must get the `Released` value, as `krls`'s `gamma` did), and that
the v75 fixture of each touched kind still re-saves to the schema-76 bytes of the same case
(the schema-76 fixtures regenerate; 76 is unreleased, so no new loader and no new set).

**A user who set the parameter.** The reader takes the spec's value before the pin and the
code, so an explicit value is untouched. Each design's test: the old default written out
(`delta=1.0`, `learning_rate=...`) gives output bit-identical to 2.2.0's on a kept stream.

### 4.2 SLV-01: `rls` at its defaults has no prior

**Fault.** `rls("m", targets=["y"], features=[...], half_life=inf)`, 20,000 rows,
`y = x·(1, -0.5, 0.25) + 0.05 e`. With `y + 100`, the prediction is `100/(n+1)` low: 47.8
noise sds over rows 20-100. With the features × 1e-4, the prior is worth 1e8 rows and the
slopes stay at 0 for the whole stream. Every row is served.

**The right default.** `delta` states a prior of `delta` rows in which every coordinate,
intercept included, is 1 and the target is 0. That is a statement about the units. The
review's proposal, `delta` rows of each feature's own spread with the intercept free,
removes the units and I simulated it (`sim_rls.py`): 1.15 noise sds over rows 20-100 on all
four streams, against least squares' 0.97. The reason is general: a prior of one row biases
a slope by `slope/(n+1)`, which is small against the noise only when the signal is. No
count of pseudo-rows is right at every signal-to-noise ratio, so `delta = 1` is a tuned
constant even in the data's own units. The prior that says nothing in any unit is none:
`delta = 0`, plain decayed least squares. It is also the only choice unchanged by every
invertible linear map of the features, not only by a factor on each. `rls` under a
half-life already runs there in the long run, since the prior fades with the sums; what
protected the first rows is now the noise gate, which withholds until `N > 2e + 1`.
Simulated (`sim_flat.py`): 0.97, 0.98, 1.00, 1.00 on all four streams, `ewridge`'s digits.

**Equations.** Unchanged, with `A_0 = 0`, `b_0 = 0`:

```text
A <- lam A + w z z'      b <- lam b + w y z      beta = argmin, read from R beta = u
```

`R` starts as zeros. Nothing is ever re-sized (`delta T m = 0`), so the hyperbolic
rotations never run at the default. The one new piece is the read while `R` is not of full
rank, on the first `k` rows, for a feature that has not moved, or for two that are copies:

```text
pivot j is absent   where   |R_jj| <= (k + 1) · eps · ||R[0..=j, j]||     eps = 2^-52
beta_j = coef_prior_j (0)   where pivot j is absent; the rest by back-substitution
```

This is the rounding floor of the column's own norm, so a factor on a feature moves neither
side; it is no tuned number. A feature held at one value reads slope 0 and the intercept
carries its level, which is the limit of a prior going to 0. `se_coef` and `zscore` of an
absent pivot are null. With no learned row there is no intercept pivot and the row is
withheld as today. The gate needs no change: its `e` is `k(1 − kα/‖R‖²)` with
`α = delta · faded · sized = 0`, so `e = k`. The builder checks three places I did not read:
that the Givens step on a zero pivot is the identity and not 0/0; that the constraint
projection reports `ProjState::Singular` rather than dividing while pivots are absent; and
that the long-step rule (`L = min((k−q)/4, …)`) reads `n` the same.

**Surface.** `delta=None` and `coef_prior=None`: no prior. `delta` given: today's
`delta·T·m·I`, to the bit. `coef_prior` given without `delta`: `delta = 1` as today, since a
prior mean needs a weight and that user chose one. `delta=0` is accepted (today refused), so
the default can be written out. Validation becomes `delta >= 0`, and `delta = 0` with a
`coef_prior` is refused.

**Saved by 2.2.0.** New pinned key `rls_delta`: `Released` 1.0; `Current` 0.0, or 1.0 with a
`coef_prior`. A 2.2.0 bank keeps `delta = 1` and continues to the bit. No layout change in
`Rls`'s state (`delta` is already a field; zeros in `R` are values). No fixture check moves.
Owner not asked.

**State.** 0 bytes more. **Cost a row.** One comparison a pivot at the read, `O(k)`; the
re-size check goes quiet. Expect instructions at or under today's; `scripts/budgets.py`
decides.

**Tests, both sides of each condition.**
- The four streams of section 1 at the defaults: each band within 2% of `ewridge`'s.
- Sweep (4.1): `rls` leaves the ledger for features and level.
- Pivot floor: a feature constant from row 0 that moves at row 300 (the row it moves is
  predicted within the gate's bound); a feature equal to another; a column of exact zeros;
  and just above the floor, a feature with spread `1e-6` of its level, which must keep its
  slope (0.97 band).
- `delta=1.0` written out: bit-identical to 2.2.0 on a kept stream. `delta=0`: bit-identical
  to the default. `coef_prior` alone: bit-identical to 2.2.0.
- Zero-weight first row, then rows (hard rule 9): no NaN in `R`.
- Chunk invariance over the first `k + 2` rows, one row a chunk.
- A bank saved by 2.2.0 mid-stream (the v75 fixture): continues to the bit.

**Oracle.** `numpy.linalg.lstsq` and `statsmodels` WLS on the same decayed rows, each row
from `2k + 2` on; in Rust, `crate::oracle`'s LU on the normal equations. `ewridge` at its
defaults agrees to its `ridge_factor` of 1e-6.

**CHANGELOG, in the entry.** `rls` with no `delta` now fits with no prior; give `delta=1.0`
for the old fit. The gate now counts every coefficient (`e = k`, no prior credited), so it
withholds one or two rows more at the start (8 of 20,000 today at three features; the
builder measures the new count and states it).

### 4.3 SKT-02: each bin of `ewm_profile(stat="quantile")` anchors its buckets

**Fault.** `x = 100 + 0.2 sin(2π phase) + 0.05 e`, 96 rows a day, `bins=24`: the buckets are
1.57% of the distance from 0, so 1.57 wide at 100; the day reads two values, 7.6 sds off.

**Design.** The fault is the anchor, and `ewm_quantile` already has the cure:
`QuantileCenter::First`. Give the profile's operator a `center` field of the same type and
pass it at the eight sites that pass `QuantileCenter::default()` today. Under `First`, each
bin of each group anchors at its own first finite value of weight above 0, and clears the
anchor when the bin's sketch empties (a reset, a window that drains). Values are bucketed as
`x − c` and read as `q + c`. The first value is in the series' own units and is no constant.
Why per bin: the bins differ by the seasonal pattern, so each bin's `|x − c|` is of the size
of its own spread, and the error is 1.57% of that.

**Surface.** `rp.ops.ewm_profile(..., center="first")`, the same keyword, values and default
as `ewm_quantile`; refused unless `stat="quantile"`. The Python builder writes the key. The
Rust serde default stays `Fixed(0.0)`, left out of the bytes when it is 0, so a saved window
state and a formula written before keep their buckets and their bytes. There is no
parameter today, so no user has set one. A formula written by hand without the key still
means 0.0, which is SKT-05's fault and stays with it.

**Saved by 2.2.0.** A window state holds its operator; it has no `center`, reads
`Fixed(0.0)` and continues to the bit. The kept fixtures do not move. One field more in the
state when the anchor is not the default, so the schema-76 window fixtures gain a case with
`center="first"`, mid-anchor and anchored (rule 5: freeze every form).

**State.** 9 bytes a bin a group (an optional f64): 216 bytes at 24 bins. **Cost.** One
subtraction a push, one addition a read.

**Limit, to state in the docstring.** A bin whose level drifts far from its first value
loses accuracy as `ewm_quantile` does (SKT-03); the remedy there (re-anchoring) will serve
both.

**Tests.** The stream above: error under 0.05 sd at base 100, and the base-100 output minus
100 equals the base-0 output within the rounding of the subtraction; `center=0.0` reproduces
today's bits; `center=100.0`; a bin that drains under `window_size` and refills at another
level re-anchors; a first value that is null, NaN or of weight 0 does not anchor; chunk
invariance across the anchoring row; `center` with `stat="mean"` refused.
**Oracle.** The exact decayed weighted median of each bin's earlier rows (numpy, and
Polars' `group_by` over the phase as `tests/test_ewm_profile.py` does for the mean).

