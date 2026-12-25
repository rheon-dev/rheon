# 1064 and 1065: what a saved 2.2.0 `garch` reads otherwise

**The change.** Two readings of the batch fit that a start is judged by. (1064) The check that the rows tell each input
from `omega` scales the information to a unit diagonal without a product of two diagonal entries that can leave the
doubles. (1065) A FIGARCH lag weight that rounding leaves below 0 is read as 0, as the filter reads it, at a point inside
the parameters' region (outside it, where the optimizer's curvature is probed, a weight is truly below 0 and is left as
2.2.0 left it), and where the largest square of the start's rows makes it more than a part in 10^10 of `omega`.

**Which saved models.** `garch` saved while it still waits for its start, with inputs (1064) or under `vol="figarch"`
(1065). A model that has started reads neither. The layout is unchanged and no state is refused.

**What moves on ordinary streams.** Nothing seen. Where the product is an ordinary number the pivots are the same to the
bit, and a weight at or above 0, or below that part, is itself. An earlier form read every such weight as 0. Fits on the
face `beta = phi + d` are ordinary, and it moved one saved fixture (`garch_figarch`, 1.5e-7 of `omega`), which is why the
size is asked.

Against the 2.2.0 wheel, 70 `garch` streams of 2,500 rows (the four processes, with an input and without on the three that
take one, the default start and `warm_rows=400`, five seeds each) give the same output to the bit in all 350 columns.

**What it cures.** With inputs, a model at returns times 1e50 or 1e-39 (weights of 1), or times 1e18 at weights of
1e-100, waited for good. It now starts on the same row in every unit. Under FIGARCH, a point on the face `beta = phi + d`
was refused after a return 1e10 times the others at a weight of 1e-20, and misread after one of 1e8.

**What gets worse.** Nothing found.

**Fixtures.** No fixture of `rheon-core` moves (90 of 90 tests pass).
