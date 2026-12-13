import sys; sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
from rt import *
import warnings, tempfile, os
warnings.simplefilter("always")
def show(label, fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            r = fn()
            print(f"[{label}] ok:", r if not isinstance(r, pl.DataFrame) else r.rows()[:8])
        except Exception as ex:
            print(f"[{label}] {type(ex).__name__}: {str(ex)[:400]}")
        for x in w: print(f"   warning {x.category.__name__}: {str(x.message)[:200]}")
rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0, 4.0], "day": [1,1,1,2,2], "x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [1.0,2.0,3.0,4.0,5.0]})
op = rp.ops.ewm_mean("x", half_life=1.0)
# 1. like= with a spec carrying a numeric session_gap (valid on a spec)
s1 = rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=5.0, clock="t", gap_cap=10.0, session="day", session_gap=1.0)
show("like numeric session_gap", lambda: rp.stream.with_windows(rows, m=op, like=s1))
s2 = rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=5.0, clock="t", gap_cap=10.0, session="day", session_gap="reset")
show("like reset session_gap", lambda: rp.stream.with_windows(rows, m=op, like=s2))
# like= with specs of kinds that may have no features
for name, mk in [("garch", lambda: rp.spec.garch("g", targets=["y"], clock="t", gap_cap=10.0)),
                 ("ewm_moments", lambda: rp.spec.ewm_moments("mm", terms={"v": {"x": 2}}, half_life=5.0, clock="t", gap_cap=10.0)),
                 ("ar", lambda: rp.spec.ar("a", targets=["y"], clock="t", gap_cap=10.0)),
                 ("tdigest", lambda: rp.spec.tdigest("td", targets=["y"], clock="t", gap_cap=10.0)),
                 ("hawkes", lambda: rp.spec.hawkes("h", clock="t", gap_cap=10.0)),
                 ]:
    try:
        sp = mk()
        print(name, "features" in sp, repr(sp.get("features"))[:60], {k: sp.get(k) for k in ("clock","gap_cap","on_step_back")})
        show(f"like {name}", lambda: rp.stream.with_windows(rows, m=op, like=sp).height)
    except Exception as ex:
        print(name, "builder:", type(ex).__name__, str(ex)[:200])
# 2. save_checkpoint with a folder path
d = tempfile.mkdtemp()
bank = rp.ModelBank([rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=5.0)])
show("checkpoint folder", lambda: rp.stream.save_checkpoint(d, {"bank": bank}))
show("checkpoint empty path", lambda: rp.stream.save_checkpoint("", {"bank": bank}))
show("checkpoint no stages", lambda: rp.stream.save_checkpoint(os.path.join(d, "c"), {}))
show("checkpoint empty name", lambda: rp.stream.save_checkpoint(os.path.join(d, "c"), {"": bank}))
show("checkpoint missing folder", lambda: rp.stream.save_checkpoint(os.path.join(d, "nope", "c"), {"bank": bank}))
# 3. bars spans of inf
show("bars gap_cap inf", lambda: rp.stream.bars(rows, clock="t", kind="count", threshold=2, gap_cap=float("inf"), n=pl.len()))
show("bars max_span inf", lambda: rp.stream.bars(rows, clock="t", kind="count", threshold=2, max_span=float("inf"), n=pl.len()))
show("bars gap_cap 0", lambda: rp.stream.bars(rows, clock="t", kind="count", threshold=2, gap_cap=0, n=pl.len()))
show("bars gap_cap nan", lambda: rp.stream.bars(rows, clock="t", kind="count", threshold=2, gap_cap=float("nan"), n=pl.len()))
# 4. a single-use python source
print("scan_arrow_c_stream" in dir(pl))
def once_source():
    used = {"n": 0}
    def gen(with_columns, predicate, n_rows, batch_size):
        if used["n"] == 0:
            used["n"] += 1
            yield rows
    from polars.io.plugins import register_io_source
    return register_io_source(gen, schema=rows.schema)
lf = once_source(); lf.collect()
show("with_windows spent", lambda: rp.stream.with_windows(lf, m=op, clock="t", gap_cap=10.0).collect().height)
lf = once_source(); lf.collect()
show("bars spent", lambda: rp.stream.bars(lf, clock="t", kind="count", threshold=2, n=pl.len()).collect().height)
lf = once_source(); lf.collect()
show("merge spent", lambda: rp.stream.merge({"a": lf, "b": rows.lazy()}, clock="t").collect().height)
lf = once_source(); lf.collect()
show("fit_predict spent", lambda: lf.rheon.fit_predict([rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=5.0)]).collect().height)
# 5. bars final + head + save_state
p = os.path.join(d, "bars.state")
big = pl.DataFrame({"t": list(range(10)), "g": [0,1]*5, "q": [1.0]*10})
show("bars final head", lambda: rp.stream.bars(big.lazy(), clock="t", kind="count", threshold=4, group="g", final=True, save_state=p, n=pl.len()).head(3).collect())
show("bars final nohead", lambda: rp.stream.bars(big.lazy(), clock="t", kind="count", threshold=4, group="g", final=True, n=pl.len()).collect())
show("resume after final+head", lambda: rp.stream.bars(pl.DataFrame({"t": [10, 11], "g": [0, 1], "q": [1.0, 1.0]}).lazy(), clock="t", kind="count", threshold=4, group="g", final=True, load_state=p, n=pl.len()).collect())
