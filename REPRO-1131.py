"""The real build before the change, after a shift at a half-life of 500: the
signed error of the served prediction against the true quantile by rows since
the shift, solved on every row (where the branch's rule changes nothing, to
the bit) and at the default cadence on the streams it did not throw."""
import warnings, numpy as np, polars as pl
warnings.simplefilter("ignore")
from streams import make, true_q
from rheon import polars as rp
edges = [0, 20, 50, 100, 200, 400, 700, 1000]
at, ns = 1500, 60
for tau in (0.5, 0.9, 0.99, 0.1):
    rows = {"every row": [], "default, not thrown": []}
    for s in range(ns):
        x, y, line = make("normal", 3, at + 1000, 1000 + s, at=at)
        q = true_q(line, tau)
        df = pl.DataFrame({f"x{i}": x[:, i] for i in range(3)} | {"y": y})
        for name, kw in (("every row", {"max_rows_between_solves": 1}), ("default, not thrown", {})):
            spec = rp.spec.quantile("m", targets=["y"], features=["x0", "x1", "x2"], quantile=tau, half_life=500.0, **kw)
            e = (rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy() - q)[at:]
            if np.nanmax(np.abs(e[50:])) < 5:
                rows[name].append([np.nanmean(e[a:b]) for a, b in zip(edges, edges[1:])] + [np.nanmean(np.abs(e[a:b])) for a, b in zip(edges, edges[1:])])
    print(f"quantile {tau}, rows since the shift:", "  ".join(f"{a}-{b}" for a, b in zip(edges, edges[1:])))
    for name, v in rows.items():
        v = np.array(v); nb = len(edges) - 1
        print(f"  {name:20s} n {len(v):2d} signed", " ".join(f"{u:+.3f}" for u in v[:, :nb].mean(0)), "| abs", " ".join(f"{u:.3f}" for u in v[:, nb:].mean(0)))
