"""Even clock at unit weight: bits against 2.2.0, each start; ulps where they move."""
import sys, numpy as np
sys.path.insert(0, "./sim")
from models import *; from lib import call
N, K = 3000, 3
rng = np.random.default_rng(5)
t0 = np.arange(N, dtype=float)
base = 50 + 0.05 * t0[:, None] + np.cumsum(rng.standard_normal((N, K)) * 0.1, axis=0) + rng.standard_normal((N, K))
seas = 5 * np.sin(2 * np.pi * t0 / 12)[:, None]
def ulps(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if (np.isfinite(a) != np.isfinite(b)).any(): return "NULL PATTERN DIFFERS"
    d = np.abs(a[m] - b[m]) / np.spacing(np.abs(b[m]))
    return f"max {d.max():.3g} ulp, {np.mean(d > 0)*100:.1f}% rows moved, max rel {np.max(np.abs(a[m]-b[m])/np.abs(b[m])):.2e}"
cases = {
 "warm": dict(half_life=20.0),
 "warm thl=inf": dict(half_life=20.0, trend_half_life=float("inf")),
 "warm horizons": dict(half_life=20.0, forecast_spans=[1.0, 5.0]),
 "known": dict(half_life=20.0, start="known", initial_level=[50.0]*K, initial_trend=[0.05]*K),
 "known damped": dict(half_life=20.0, start="known", initial_level=[50.0]*K, initial_trend=[0.05]*K, damping_half_life=30.0),
 "heuristic": dict(half_life=20.0, start="heuristic"),
 "heuristic damped": dict(half_life=20.0, start="heuristic", damping_half_life=30.0),
 "heuristic add season": dict(half_life=20.0, start="heuristic", seasonal="add", seasonal_periods=12, seasonal_half_life=100.0),
 "heuristic mul season": dict(half_life=20.0, start="heuristic", seasonal="mul", seasonal_periods=12, seasonal_half_life=100.0),
}
for step in ("noclock", 1.0, 0.25, 3.0, 0.1, 3600.0):
    for name, kw in cases.items():
        kw = dict(kw)
        y = base + (seas if "season" in name else 0)
        if step == "noclock":
            kw["_noclock"] = True; t = t0
        else:
            t = t0 * step
            # half-lives are in clock units: scale them with the step so the model is the same one
            for key in ("half_life", "trend_half_life", "damping_half_life", "seasonal_half_life"):
                if key in kw and np.isfinite(kw[key]): kw[key] = kw[key] * step
            if "forecast_spans" in kw: kw["forecast_spans"] = [v * step for v in kw["forecast_spans"]]
            if "initial_trend" in kw: kw["initial_trend"] = [v / step for v in kw["initial_trend"]]
            if "seasonal_periods" in kw: kw["period"] = 12 * step
        try:
            a = call("rel", "run", t, y, kw=dict(kw)); b = call("new", "run", t, y, kw=dict(kw))
        except RuntimeError as e:
            print(f"step {step!s:8} {name:22s} ERROR {str(e).strip().splitlines()[-1][:150]}"); continue
        extra = ""
        fc = [c for c in a["cols"] if c.startswith("forecast")]
        if fc: extra = " | forecasts: " + ulps(np.stack([b[c] for c in fc]), np.stack([a[c] for c in fc]))
        print(f"step {step!s:8} {name:22s} pred: {ulps(b['pred'], a['pred'])}{extra}", flush=True)
