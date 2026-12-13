"""P7: giacomini_white's lagged-differential instrument starts at lag 1 whatever the target's
horizon. On a target that looks h rows ahead, d_{t-1} is not known when row t is forecast, and
d_t d_{t-1} has a non-zero mean under equal conditional accuracy (the overlap's), so the default
instrument_lags=1 rejects by construction. `_GwState` is the file's own class, fed row by row as
`giacomini_white`'s summary mode feeds it.

Null: y_t = sum of the next h shocks (unpredictable at t); forecast a = +delta, b = -delta.
d_t = (y+delta)^2 - (y-delta)^2 = 4 delta y_t, so E[d_t | F_t] = 0 at every t: equal conditional
predictive ability holds exactly."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from scipy import stats
from load_compare import load

m = load()
rng = np.random.default_rng(584)

def gw(d, lags, instrument_lags, exog=None):
    q = 1 + instrument_lags + (0 if exog is None else 1)
    st = m._GwState(q=q, lags=lags, instrument_lags=instrument_lags)
    for i, v in enumerate(d):
        st.step(float(v), [] if exog is None else [float(exog[i])], 1.0)
    s = st.stat(30)
    return None if s is None else float(stats.chi2.sf(s, q))

def run(n, h, lags, reps=400, delta=0.5):
    out = {"lag1 (default)": 0, "unconditional (instrument_lags=0)": 0, f"d lagged h={h} (as a column)": 0}
    for _ in range(reps):
        eps = rng.standard_normal(n + h + 1)
        c = np.cumsum(eps)
        y = c[h + 1:] - c[1:-h] if h > 0 else eps[:n]          # sum of the next h shocks
        y = y[:n]
        d = 4 * delta * y
        p = gw(d, lags, 1)
        out["lag1 (default)"] += p is not None and p < 0.05
        p = gw(d, lags, 0)
        out["unconditional (instrument_lags=0)"] += p is not None and p < 0.05
        # the instrument a reader of the paper means: the newest differential known at row t
        lagged = np.concatenate([np.zeros(h), d[:-h]])
        p = gw(d[h:], lags, 0, exog=lagged[h:])
        out[f"d lagged h={h} (as a column)"] += p is not None and p < 0.05
    return {k: v / reps for k, v in out.items()}

for n, h, lags in [(500, 1, 0), (500, 5, 4), (500, 5, 10), (2000, 5, 10), (2000, 20, 40)]:
    print(f"n={n} horizon={h} lags={lags}: share rejected at 5% ->", run(n, h, lags))
