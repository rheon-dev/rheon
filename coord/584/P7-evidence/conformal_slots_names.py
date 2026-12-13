"""P7: `_conformal_slots` finds a lo field's prediction by a regex on the field's name,
`^lo_c([^_]+)_(.+)$`, tried before the single-level form. A single-level spec whose target
begins with `c` and holds a later underscore (`close_px`, `cpi_yoy`, `cum_ret`) matches it.
`output_index` is stubbed with the rows the bank's own index gives such a spec (field, kind,
coverage); `slots_fn` with the slots `eval._slots` gives."""
import pathlib, sys, types
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import polars as pl
from load_intervals import load

m = load()

def case(targets, written=True):
    fields = []
    for t in targets:
        fields += [(f"pred_{t}", "pred", None), (f"lo_{t}", "lo", 0.9), (f"hi_{t}", "hi", 0.9)]
    idx = pl.DataFrame(fields, schema={"field": pl.String, "kind": pl.String, "coverage": pl.Float64}, orient="row")
    m._spec_mod = types.SimpleNamespace(output_index=lambda spec: idx)
    probe = pl.DataFrame({
        **{t: [0.0] for t in targets},
        "m": [{f: 0.0 for f, _, _ in fields}],
    })
    slots_fn = lambda probe, spec, targets_, who: ("m", [(f"pred_{t}", t, pl.col(t)) for t in targets])
    try:
        got = m._conformal_slots(probe, "m", {"name": "m"} if written else None, None,
                                 None if written else [0.9], "rp.eval.interval_metrics", slots_fn)
        print(f"targets={targets} spec={'dict' if written else 'name'}:",
              [(slot, target, lo, str(y)) for slot, target, _, lo, _, y in got])
    except Exception as e:
        print(f"targets={targets} spec={'dict' if written else 'name'}: RAISES {type(e).__name__}: {e}")

case(["y"])
case(["close_px"])
case(["close_px", "y"])
case(["close_px", "px"])          # lo_close_px is scored against px's target
case(["cpi_yoy"])
case(["c_ret"])                   # no char between c and _, so not caught
case(["close_px"], written=False)
case(["close_px", "px"], written=False)
case(["c0.9_y"])                  # a target that names a level itself
