"""pa's Notes, 'The margin': the out-of-sample error above the noise, in noise variances,
y = 2x + e, x ~ N(0,1), 30k rows, MSE over rows 10k-30k, no decay, median over seeds 0-4
(0-19 for the eps=0.1 cell at R² 0.99998), as task 207's sweep and tests/test_pa.py."""
import numpy as np, polars as pl
from rheon import polars as rp
def excess(r2, seed, **kw):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(30_000)
    e = np.sqrt(4.0 * (1.0 - r2) / r2) * rng.standard_normal(30_000)
    df = pl.DataFrame({"x": x, "y": 2.0 * x + e})
    spec = rp.spec.pa("m", targets=["y"], features=["x"], half_life=float("inf"), **kw)
    p = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy().astype(float)[10_000:]
    noise = np.mean(e[10_000:] ** 2)
    return (np.mean((df["y"].to_numpy()[10_000:] - p) ** 2) - noise) / noise
for r2 in (0.978, 0.99998):
    for name, kw in (("defaults", {}), ("c=0.1", {"c": 0.1}), ("eps=0.1", {"eps": 0.1}), ("eps=0.5", {"eps": 0.5})):
        seeds = range(20) if (r2 == 0.99998 and name == "eps=0.1") else range(5)
        v = [excess(r2, s, **kw) for s in seeds]
        print(f"R2 {r2} {name:9s} median {np.median(v):.3g}  min {min(v):.3g} max {max(v):.3g}  seeds {len(v)}")
