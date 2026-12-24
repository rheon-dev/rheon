"""The documented limits of a known start, on the library: a warm fit of 1,500 rows hands its level and trend over; the
start's forecast error over that fit's own, rows 1-10 / 11-50 / 51-200 after; and how far the order of a stamp's rows moves
a forecast. Half-life 20 rows, SEEDS x 8 series a line. Run from the directory above sim/, as the other scripts."""
import sys; sys.path.insert(0, "./sim")
import numpy as np; from models import *; from lib import call
hl = 20.0; r, ql, qb = matched(hl); K = 8; N0 = 1500; N1 = 200; SEEDS = 12
def run(first, weights, seed):
    rng = np.random.default_rng([seed, int(1000 * first)]); n = N0 + N1; w = np.ones(n)
    if weights == "light": w[N0] = 0.01
    if weights == "heavy": w[N0] = 100.0
    if weights == "logn1": w = rng.lognormal(-0.5, 1.0, n)
    l, b, y = llt_paths(np.ones(n), K, r, ql, qb, rng, w=w); u = 1.0 / first; t = np.arange(n) * u  # u: clock units a row
    kw = {"half_life": hl * u, "trend_half_life": 4 * hl * u, "min_weight": 0.0}
    o = call("new", "run", t, y, w=w, kw=dict(kw, forecast_spans={"far": 10 * u})); fit = o["pred"][N0:]
    far = np.array([o[f"forecast_far_y{j}"][N0] for j in range(K)])  # row N0's, from the level and trend before it
    slope = (far - fit[0]) / (10 * u); level = fit[0] - slope * u
    kw2 = dict(kw, start="known", initial_level=list(level + slope * (u - 1.0)), initial_trend=list(slope))
    p = call("new", "run", t[N0:], y[N0:], w=w[N0:], kw=kw2)["pred"]; lv = l[N0:]
    return [[np.mean((q[a:b_] - lv[a:b_]) ** 2) for q in (p, fit)] for a, b_ in ((0, 10), (10, 50), (50, 200))]
for first, weights in ((1, "one"), (1 / 3600, "one"), (60, "one"), (1, "light"), (1, "heavy"), (1, "logn1")):
    a = np.array([run(first, weights, s) for s in range(SEEDS)]).mean(0)
    print(f"first step {first:9.4g} rows, weights {weights:6s}: " + " / ".join(f"{np.sqrt(x[0] / x[1]):.2f}" for x in a), flush=True)
worst = np.zeros(3)
for seed in range(SEEDS):
    rng = np.random.default_rng([seed, 9]); n = 5 * 120; t = np.repeat(np.arange(120) * 5.0, 5); y = rng.standard_normal((n, K))
    kw = {"half_life": hl, "min_weight": 0.0, "start": "known", "initial_level": [0.0] * K, "initial_trend": [0.0] * K}
    turned = y.reshape(120, 5, K)[:, ::-1].reshape(n, K)
    d = np.abs(call("new", "run", t, y, kw=dict(kw))["pred"] - call("new", "run", t, turned, kw=dict(kw))["pred"])[::5]
    worst = np.maximum(worst, [d[1:6].max(), d[6:21].max(), d[60:].max()])
print("five rows a stamp, reversed: the largest move of the next stamp's forecast, stamps 1-5, 6-20, 60 on:", np.round(worst, 6))
