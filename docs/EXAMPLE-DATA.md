<!-- kind: reference -->
# Example data

This reference script generates the synthetic frames and Parquet files used across the how-to, explanation, reference, and API docstring examples. Whenever an example depends on these objects, the line above it links here. (The README's first fit and the tutorials generate their own data and do not need this setup.)

| dataset | rows & clock | files & lazy queries | what it demonstrates |
|---|---|---|---|
| `df` | 400 rows, 1 minute apart (`t`, `ts`) | `ticks.parquet` (`lf`), `ticks/part-0.parquet`, `ticks/part-1.parquet` | known regression coefficients, a midpoint coefficient break, and two volatility regimes |
| `today` | 400 rows immediately after `df` on `t` | `today.parquet` (`later`) | serving or resuming a saved model bank on unseen future rows |
| `trades` | 3,000 quote and trade rows (~2 rows/s on `ts`) | `trades.parquet` | irregular timestamps and nullable trade columns for window operators |

Run this script once before executing any example that reads `df`, `today`, `trades`, or their Parquet files. Each dataset is written to disk so streaming examples can scan it lazily with `pl.scan_parquet`, just as you would scan a stream too large for memory:

```python
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from rheon import polars as rp

# 1. Build df: 400 minute-spaced rows with numeric features, group keys, and planted ground truth.
rng = np.random.default_rng(0)
x0, x1, x2, signal_a, signal_b, noise_y, noise_ret = rng.standard_normal((7, 400))
row = np.arange(400)
df = pl.DataFrame({
    "t": np.arange(400.0),                                       # numeric clock matching the row index
    "ts": pl.datetime_range(datetime(2024, 1, 2, 9, 30), datetime(2024, 1, 2, 16, 9), "1m", eager=True),   # 1-minute spacing
    "x0": x0, "x1": x1, "x2": x2, "signal_a": signal_a, "signal_b": signal_b,
    "y": 1.0 + 2.0 * x0 - 1.0 * x1 + 0.5 * noise_y,              # true model: intercept 1, x0=2, x1=-1; x2 is noise
    "ret": np.where(row < 200, 0.8, -0.8) * signal_a             # coefficient break: signal_a flips from 0.8 to -0.8 at row 200
    + np.where(row // 100 % 2 == 1, 2.0, 0.5) * noise_ret,       # two noise regimes: calm (0.5), volatile (2.0) on rows 100-199 and 300-399
    "stock_id": [f"b{i % 4}" for i in range(400)],               # four stocks cycling row by row
    "group": [f"g{i % 3}" for i in range(400)],
    "session": ["m"] * 200 + ["a"] * 200,                        # morning ("m") and afternoon ("a") sessions
    "venue": ["X", "Y"] * 200,
})
# 2. Write df and its continuation (today) to Parquet and open lazy queries over them.
df.write_parquet("ticks.parquet")                                # full df as a single Parquet file
lf = pl.scan_parquet("ticks.parquet")                            # lazy query over ticks.parquet
today = df.with_columns(pl.col("t") + 400.0)                     # next 400 rows immediately after df on clock t
today.write_parquet("today.parquet")
later = pl.scan_parquet("today.parquet")                         # lazy query over today.parquet
Path("ticks").mkdir(exist_ok=True)                               # split df into two files for ticks/*.parquet examples
df.head(200).write_parquet("ticks/part-0.parquet")
df.tail(200).write_parquet("ticks/part-1.parquet")

# 3. Build trades: 3,000 irregular quote and trade rows (~2 rows/s).
rng = np.random.default_rng(7)
is_trade = rng.random(3000) < 0.3                                # ~30% trades, ~70% quotes
micros = np.cumsum(rng.exponential(5e5, 3000)).astype(int)       # irregular inter-arrival times (~0.5 s mean)
mid = 100 + np.cumsum(rng.normal(0.0, 0.01, 3000))               # random-walk mid-price present on every row
trades = pl.DataFrame({
    "ts": [datetime(2024, 1, 2, 9, 30) + timedelta(microseconds=int(u)) for u in micros],
    "symbol": rng.choice(["AAA", "BBB"], 3000),
    "mid": mid,
    "side": rng.choice(["buy", "sell"], 3000),
    "quantity": rng.integers(1, 10, 3000).astype(float),
    "price": mid + rng.normal(0.0, 0.02, 3000),
}).with_columns(
    pl.when(pl.Series(is_trade)).then(pl.col("side", "quantity", "price"))   # keep trade fields null on quote rows
)
trades.write_parquet("trades.parquet")                           # save for lazy window examples
```

**Planted ground truth.** `df` embeds known structure so you can verify model outputs directly against exact values:

- **`y` (stable linear relation):** `1 + 2·x0 − x1` plus Gaussian noise with standard deviation 0.5. The remaining numeric features (`x2`, `signal_a`, and `signal_b`) have zero true effect.
- **`ret` (coefficient break and volatility regimes):** the true coefficient on `signal_a` is 0.8 during the 200 morning-session rows and −0.8 during the 200 afternoon rows. Its noise standard deviation alternates between calm (0.5 on rows 0 to 99 and 200 to 299) and volatile (2 on rows 100 to 199 and 300 to 399).
- **`trades` (no planted relation):** `mid` follows a plain random walk, with trade-only columns (`side`, `quantity`, and `price`) null on quote rows.
