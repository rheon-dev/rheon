# 1027: what a saved 2.2.0 `garch` reads otherwise

**The change.** A projection onto the parameters' region (`ω` at its floor or above, the weights at 0 or above, the
persistence at its bound or under) is kept where its sweeps stop only if the point meets the optimality conditions. Otherwise
it is solved exactly, as one whose sweeps ran to their cap already was in the step's own metric.

**Which saved models.** Every `garch` saved by 2.2.0 or before, any `vol` and `dist`: each learned row may take a
projection. The layout is unchanged; the state holds nothing of it.

**What moves.** A `figarch` whose parameters lie at a bound can move by what the old sweeps stopped short of it. The
frozen state `garch_figarch` moves, and no other of `rheon-core`'s 90 fixtures:

| `theta` as saved | 2.2.0's sweeps | now |
|---|---|---|
| first state, `omega` | 0.032652316418177584 | 0.03265231436931037 |
| first state, `phi` and `beta` | 0.49999988382306626 | 0.4999999151970684 |
| first state, `d` | 6.16e-20 | 7.51e-26 |
| second state, `omega` | 0.12697024403766471 | 0.12697024333494977 |
| second state, `phi` and `beta` | 0.4999999972327572 | 0.4999999999999999 |
| second state, `d` | 1.03e-24 | 0 |

The second state lands on the face `2 phi + d = 1`, which the old sweeps left it 5.5e-9 short of. The first moves by
3e-8 in `phi`, and `omega` by 6.3e-8 of its value. Loaded, the
file's states continue to the bit: what moves is the fit a stream makes, not what a saved state holds.

Nothing else was seen to move. Against 2.2.0, 30 `garch`, `gjr` and `egarch` streams of 3,000 rows (normal shocks,
and Student-t's for the first two) give the same bits in every output. Six `figarch` streams were run too and
show nothing: their start had not ended by row 3,000, so they gave no variance to compare. @@FIG@@

**What it cures.** Far points under ill-conditioned metrics: `β = 0.99944` for a nearest point at 0.

**What gets worse.** The projections solved again cost the exact solve, at most 36,860 small systems at the largest
form (a skewed t and eight inputs); three active constraints are found within the first 697.

**Fixtures.** `crates/rheon-core/tests/state_fixtures/garch_figarch.rs` is regenerated. @@POLARS@@
