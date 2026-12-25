# 1027: what a saved 2.2.0 `garch` reads otherwise

**The change.** A projection onto the parameters' region (`ω` at its floor or above, the weights at 0 or above, the
persistence at its bound or under) is kept where its sweeps stop only if the point meets the optimality conditions. Otherwise
it is solved exactly, as one whose sweeps ran to their cap already was in the step's own metric.

**Which saved models.** Every `garch` saved by 2.2.0 or before, any `vol` and `dist`: each learned row may take a
projection. The layout is unchanged; the state holds nothing of it.

**What moves.** Nothing seen. No fixture of `rheon-core` moves, `garch_figarch` included. Against 2.2.0, 30 `garch`,
`gjr` and `egarch` streams of 3,000 rows (normal shocks, and Student-t's for the first two) give the same bits in
every output. Six `figarch` streams were run too and show nothing: their start had not ended by row 3,000, so
they gave no variance to compare. On 12 further `figarch` streams of 6,000 rows, whose starts did end, none of 8,135
projections was solved again, so none can have moved; nor was one of 2,617 on 48 streams of the other three.

An earlier form of the check did move `garch_figarch`, by 6.3e-8 of `omega`. It read a bound at 0 against no size of
its own, so it sent points the sweeps had right to 1e-14 to the exact solve, and those last bits turned the fit's path.
The check now reads slack at the sweeps' own resolution.

**What it cures.** Far points under ill-conditioned metrics: `β = 0.99944` for a nearest point at 0.

**What gets worse.** The projections solved again cost the exact solve, at most 36,860 small systems at the largest
form (a skewed t and eight inputs); three active constraints are found within the first 697.

**Fixtures.** None was regenerated. No fixture of `rheon-polars` moves (59 of 59 pass, the kept set of
schema 75 included).
