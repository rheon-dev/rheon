# 1064 and 1065: what a saved 2.2.0 `garch` reads otherwise

**The change.** Two readings of the batch fit that a start is judged by. (1064) The check that the rows tell each input
from `omega` scales the information to a unit diagonal without a product of two diagonal entries that can leave the
doubles. (1065) A FIGARCH lag weight that rounding leaves below 0 is read as 0, as the filter reads it.

**Which saved models.** `garch` saved while it still waits for its start, with inputs (1064) or under `vol="figarch"`
(1065). A model that has started reads neither. The layout is unchanged and no state is refused.

**What moves on ordinary streams.** Nothing: where the product is an ordinary number the pivots are the same to the bit,
and a weight at or above 0 is itself.

**What it cures.** With inputs, a model at returns times 1e50 or 1e-39 (weights of 1), or times 1e18 at weights of
1e-100, waited for good. It now starts on the same row in every unit. Under FIGARCH, a point on the face `beta = phi + d`
was refused after a return 1e10 times the others at a weight of 1e-20.

**What gets worse.** Nothing found.

**Fixtures.** No `garch` fixture of `rheon-core` moves.
