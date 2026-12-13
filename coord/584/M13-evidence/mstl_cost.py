"""One MSTL fit of the default window docs/WINDOWS.md names: a daily and a weekly season of hourly rows,
W = 2,353 (statsmodels' MSTL, the operations the operator runs on every row, once per component asked for)."""
import time, numpy as np
from statsmodels.tsa.seasonal import MSTL
rng = np.random.default_rng(0)
W = 2353
t = np.arange(W)
y = 100 + 10 * np.sin(2 * np.pi * t / 24) + 5 * np.sin(2 * np.pi * t / 168) + rng.standard_normal(W)
t0 = time.perf_counter(); MSTL(y, periods=(24, 168)).fit(); dt = time.perf_counter() - t0
print(f"one MSTL fit of {W} rows: {dt*1e3:.0f} ms; a year of hourly rows (8,760) is {dt*8760/60:.0f} minutes a component")
