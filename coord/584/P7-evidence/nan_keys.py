"""P7: classification_metrics, reliability_bins, giacomini_white and mean_seqtest key their per-group
state by a Python tuple of the group columns' values (_eval_classification.py:307-311,
_eval_compare.py:556-560). A NaN key is a new float object on each read, and NaN != NaN, so each
batch (or, in the row loops, each row) of a NaN group opens a state of its own."""
import polars as pl

df = pl.DataFrame({"g": [float("nan")] * 6 + [1.0] * 6, "p": [0.1] * 12})
accs = {}
for chunk in df.iter_slices(4):                       # three batches, as _iter_batches yields them
    for key, part in chunk.group_by(["g"], maintain_order=True):
        accs.setdefault(tuple(key), 0)
        accs[tuple(key)] += part.height
print("per-batch group_by keys ->", len(accs), "accumulators:", list(accs.items()))
rows = {}
for v in df["g"].to_list():                           # the row loops' key = tuple(kc[i] ...)
    rows.setdefault((v,), 0)
    rows[(v,)] += 1
print("per-row keys ->", len(rows), "states")
print("polars' own group_by:", df.group_by("g", maintain_order=True).len().rows())
