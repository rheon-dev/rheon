# 1027: what a saved 2.2.0 `garch` reads otherwise

**The change.** A projection onto the parameters' region (`ω` at its floor or above, the weights at 0 or above, the
persistence at its bound or under) is kept where its sweeps stop only if the point meets the optimality conditions. Otherwise
it is solved exactly, as one whose sweeps ran to their cap already was in the step's own metric.

**Which saved models.** Every `garch` saved by 2.2.0 or before, any `vol` and `dist`: each learned row may take a
projection. The layout is unchanged; the state holds nothing of it.

**What moves on ordinary streams.** Nothing measured. Against 2.2.0, 36 streams of 3,000 rows (`garch`, `gjr`,
`egarch` and `figarch`, normal shocks; `garch` and `gjr` with Student-t's) give the same bits in every output.
On 48 further streams of 6,000 rows, some with their parameters on the region's faces (no effect, `beta` 0,
persistence 0.9999), 2,617 projections were taken and none failed the conditions.

**What it cures.** Far points under ill-conditioned metrics: `β = 0.99944` for a nearest point at 0.

**What gets worse.** The projections solved again cost the exact solve, at most 36,860 small systems at the largest
form (a skewed t and eight inputs); three active constraints are found within the first 697.

**Fixtures.** None was regenerated.
