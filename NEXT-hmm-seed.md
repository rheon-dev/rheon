# After 1059 and 955: `hmm` seeds in units of each feature's spread (part of PLAN 906)

**1059's question is with the owner.** Go on: finish 1059 and 955 with the new counts for saved models, fill EXCEPTION-1059.md's two placeholders with the figures, and say so in
"Done: 1059 and 955". Nothing is merged before the owner answers. A review of the finished build follows.

Then this, without waiting. **Model:** Opus at high effort, because it moves a released default's output. The design below is a reviewer's and was not built: check each claim you
rest on, above all how a pinned key that a saved bank lacks is filled at load, and say where it was wrong.

- Test first; a test on each side of every condition you add; the oracle as named. No tuned constant, no fixed row count.
- A moved frozen fixture, or a model saved by 2.2.0 that would go on otherwise: "Question:" in a commit message with exact figures, and go on with the rest.
- CHANGELOG and docstring in the same commit. The unit sweep and its ledger belong to another session.
- Close as before; delete this file; last commit "Done: hmm seeding".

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

### 4.4 CHG-02: `hmm` seeds in units of each feature's spread

**Fault.** Two states, feature `a` with means 0 and 3, feature `b` pure noise. With `b` in
a unit three times `a`'s the partition is taken on `b` and accuracy is 0.51 for 20,000 rows.

**Design.** `Hmm::seed` passes the centre search metric weights `mw = vec![1.0; d]`
(`hmm.rs:1892`). Pass instead `mw_j = 1 / v_j`, with `v_j` the weighted variance of feature
`j` over the held rows, and `mw_j = 0` where `v_j = 0` (a feature that has not moved cannot
tell states apart). Nothing else changes: centres, covariances and the filter are computed
from the raw rows as now, so only the partition moves.

I checked the one objection: dividing by the total spread deflates exactly the feature that
carries the states. It does not matter. Two-means on a mixture of two Gaussians removes more
of its variance than on one Gaussian (68% against 64% at means 2 sds apart), so the split
still falls on the feature that carries the states. `sim_hmm.py`, scikit-learn's k-means,
six seeds: at means 3, 2 and 1.5 apart, standardized 0.932, 0.832, 0.753 in any unit; raw
with equal units 0.932, 0.834, 0.763; raw with the noise at 3 units 0.51. The margin is thin
at small separations and short warm-ups, where the raw metric is no better.

**Limit.** A factor on each feature and a shift leave the seed unchanged, to the bit for
powers of two. A rotation of the features does not; that needs the start chosen by
likelihood, which belongs with CHG-01's design.

**Surface.** No keyword today, none added. `means=` and `covs=` given: no seeding, nothing
moves.

**Saved by 2.2.0.** A seeded model is untouched. A model saved while still holding its warm
rows would seed differently, so: pinned key `hmm_seed_metric`, `Released` `"raw"`, `Current`
`"spread"`; the 2.2.0 bank seeds as 2.2.0 would. No fixture check moves. Owner not asked.

**State.** 0 bytes (the weights are formed at the seeding and dropped). **Cost.** `O(rows·d)`
once, at the seeding.

**Tests.** The review's stream at units 1, 3, 1,000 and 0.001 for `b`: accuracy within 0.01
of unit 1's in each. Units × `2^±10` on one feature: the seed's assignment identical, row
for row. A feature constant over the warm rows: no division by 0, the seed equals the one
without that feature. Every held row of weight 0 but `k`. A v75 state saved mid-warm-up:
seeds on the raw metric. **Oracle.** scikit-learn's `KMeans` on the standardized held rows
for the partition; `hmmlearn` is no oracle here, since its start has the same fault.

