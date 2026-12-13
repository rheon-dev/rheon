"""What `rp.stream.bars` writes as the state check's text of its aggregates
(`call["aggregates"]`, stream.py:1360-1362 at 3d174eac1), run through the
package's own pure-Python `_bar_aggregates` and `_formula`, with the native
module stubbed (nothing native is called on this path)."""
import sys, types, importlib.util, json
WT = ".claude/coord/584/wt-P4b/python"
class _Any(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: 0
sys.modules["rheon._rheon"] = _Any("rheon._rheon")
sys.path.insert(0, WT)
import polars as pl
try:
    from rheon.polars import stream
except Exception as e:  # the stub was not enough
    print("import failed:", type(e).__name__, e); raise SystemExit(1)

def text(**aggs):
    outer, specs, inputs, texts = stream._bar_aggregates(aggs, stream._BAR_HIDDEN)
    return ";".join(texts), specs

cases = [
    ("open=bid.first()", dict(open=pl.col("bid").first())),
    ("open=ask.first()", dict(open=pl.col("ask").first())),
    ("open=bid.last()", dict(open=pl.col("bid").last())),
    ("open=bid.max()", dict(open=pl.col("bid").max())),
    ("open=bid.nan_max()", dict(open=pl.col("bid").nan_max())),
    ("v=(price*size).sum()", dict(v=(pl.col("price") * pl.col("size")).sum())),
    ("v=(price*size*2).sum()", dict(v=(pl.col("price") * pl.col("size") * 2).sum())),
]
for name, a in cases:
    t, specs = text(**a)
    print(f"{name:26s} call['aggregates'] = {t!r:38s} aggregates = {json.dumps(specs)}")
