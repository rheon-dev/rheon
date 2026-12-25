"""An indicator that turns on for good at row 1,500 (0 before, 1 after), its
effect 5 on a noise of 0.5, on an installed build: the default cadence and a
solve on every row. If a solve on every row is thrown too, the fault is not
the sum of steps between two solves, and 1017's bound does not reach it."""
import warnings, numpy as np, polars as pl, rheon
from rheon import polars as rp
warnings.simplefilter("ignore")
F = ["x0", "x1", "x2"]
def run(s, effect, tau, hl, kind="quantile", n=3000, at=1500, **kw):
    rng = np.random.default_rng(100 + s)
    x = rng.standard_normal((n, 3)); x[:, 0] = 0.0; x[at:, 0] = 1.0
    line = 1.0 + effect * x[:, 0] - 0.5 * x[:, 1] + 0.3 * x[:, 2]
    y = line + 0.5 * rng.standard_normal(n)
    df = pl.DataFrame({f: x[:, i] for i, f in enumerate(F)} | {"y": y})
    lv = {"quantile": tau} if kind == "quantile" else {}
    spec = getattr(rp.spec, kind)("m", targets=["y"], features=F, half_life=hl, **lv, **kw)
    p = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy()
    off = np.abs(p - line)
    return off, at
print(rheon.__version__, rheon.__file__)
for hl in (500.0, float("inf")):
    for name, kw in (("default cadence", {}), ("a solve every row", {"max_rows_between_solves": 1})):
        for effect in (1.0, 2.0, 5.0):
            w = []
            for s in range(10):
                off, at = run(s, effect, 0.5, hl, **kw)
                w.append((np.nanmax(off[at + 50:]), np.nanmean(off[-300:]), int(np.isnan(off[at:]).sum())))
            w = np.array(w)
            print(f"quantile 0.5, half-life {hl}, {name}, effect {effect}: past 50 on {int((~(w[:,0] < 50)).sum())}/10; worst {np.nanmax(w[:,0]):.3g}; mean error last 300 rows, median stream {np.nanmedian(w[:,1]):.3g}; nulls after {int(w[:,2].max())}")
off, at = run(0, 5.0, 0.5, 500.0)
print("stream 0, default, effect 5: |error| at rows after the switch", {k: float("%.3g" % off[at + k]) for k in (0, 1, 5, 10, 20, 50, 100, 200, 400, 700, 1000, 1499)})
w = [np.nanmax(run(s, 5.0, 0.5, 500.0, kind="huber")[0][1550:]) for s in range(10)]
print("huber, same streams, effect 5: worst", "%.3g" % max(w))
