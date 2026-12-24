"""Clock-unit invariance on an even clock: the same rows under a clock in other units, half-lives scaled, must forecast alike."""
import sys, numpy as np
sys.path.insert(0, "./sim")
from lib import call
N, K = 1500, 3
rng = np.random.default_rng(5)
t0 = np.arange(N, dtype=float)
y = 50 + 0.05 * t0[:, None] + np.cumsum(rng.standard_normal((N, K)) * 0.1, axis=0) + rng.standard_normal((N, K))
truth = y
cases = {
 "warm": dict(half_life=20.0),
 "known": dict(half_life=20.0, start="known", initial_level=[50.0]*K, initial_trend=[0.05]*K),
 "known damped": dict(half_life=20.0, start="known", initial_level=[50.0]*K, initial_trend=[0.05]*K, damping_half_life=30.0),
 "heuristic": dict(half_life=20.0, start="heuristic"),
 "heuristic damped": dict(half_life=20.0, start="heuristic", damping_half_life=30.0),
}
def scaled(kw, step):
    kw = dict(kw)
    for key in ("half_life", "trend_half_life", "damping_half_life"):
        if key in kw: kw[key] = kw[key] * step
    if "initial_trend" in kw: kw["initial_trend"] = [v / step for v in kw["initial_trend"]]
    return kw
for name, kw in cases.items():
    for bd in ("rel", "new"):
        one = call(bd, "run", t0, y, kw=scaled(kw, 1.0))["pred"]
        line = f"{name:18s} {bd}: rmse(pred-y) rows 12..300 at step 1: {np.sqrt(np.nanmean((one[12:300]-y[12:300])**2)):.4f};"
        for step in (0.01, 60.0, 3600.0):
            p = call(bd, "run", t0 * step, y, kw=scaled(kw, step))["pred"]
            m = np.isfinite(p) & np.isfinite(one)
            d = np.abs(p - one)[m]
            # rows until the two agree within 1e-3
            idx = np.where(np.nanmax(np.abs(p - one), axis=1) > 1e-3)[0]
            line += f"  step {step:g}: max|diff| {d.max():.3g}, rmse {np.sqrt(np.nanmean((p[12:300]-y[12:300])**2)):.4f}, last row off by >1e-3: {idx.max() if len(idx) else '-'};"
        print(line, flush=True)
