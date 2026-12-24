"""The heuristic start on the library, the last build against this one, per form: rms of forecast against the signal
over seasons (or tens of rows) after the start. argv: slice of the forms."""
import sys, os; sys.path.insert(0, "sim")
import numpy as np
from lib import call
import lib
lib.PKG["prev"] = os.environ["HOLT_PREV"]
M, K = 6, 100
forms = [(k, d) for k in (None, "add", "mul") for d in (0, 1)]
grid = [(k, d, h, per) for (k, d) in forms for h in (0.5, 2.0, 8.0) for per in (1, 4)]
a, b = int(sys.argv[1]), int(sys.argv[2])
for kind, damp, h, per in grid[a:b]:
    H = h * M  # the level's half-life in buckets
    acc = []
    for seed in range(2):
        rng = np.random.default_rng([seed, per, int(10 * h)])
        S = 26; n = S * M * per; dt = 1.0 / per; t = np.arange(n) * dt
        # a truth the settled gains are the best forecast of, its innovation 1 a row
        al = 1 - 0.5 ** (dt / H); be = 1 - 0.5 ** (dt / (4 * H)); phi = 0.5 ** (dt / (10 * M)) if damp else 1.0
        l = np.full(K, 60.0); bb = np.zeros(K); lv = np.empty((n, K)); y = np.empty((n, K))
        wave = np.sin(2 * np.pi * (np.floor(t) % M) / M)
        e = rng.standard_normal((n, K))
        for i in range(n):
            big = l + phi * bb; f = 1 + 0.05 * wave[i]
            lv[i] = big + 3 * wave[i] if kind == "add" else big * f if kind == "mul" else big
            y[i] = lv[i] + e[i]; l = big + al * e[i]; bb = phi * bb + al * be * e[i]
        kw = dict(half_life=H, trend_half_life=4 * H, start="heuristic", min_weight=0.0)
        if kind: kw |= dict(seasonal=kind, seasonal_periods=M, period=float(M), seasonal_half_life=max(3.0, 1.5 * h) * M)
        if damp: kw["damping_half_life"] = 10.0 * M
        p = [call(x, "run", t, y, w=np.ones(n), kw=dict(kw))["pred"] for x in ("prev", "new")]
        first = np.flatnonzero(np.isfinite(p[0][:, 0]))[0]; row = []
        for i, j in ((0, 2), (2, 6), (6, 14)):
            u, v = first + i * M * per, min(n, first + j * M * per)
            row += [np.nanmean((q[u:v] - lv[u:v]) ** 2) for q in p]
        acc.append(row)
    m = np.sqrt(np.mean(acc, 0)); r = m[1::2] / m[::2]
    print(f"{str(kind):4s} damped={damp} level hl {h:3g} seasons, {per} a bucket | " + "  ".join(f"{m[2*i]:.3f}->{m[2*i+1]:.3f}" for i in range(3)) + ("   WORSE x%.3f" % r.max() if r.max() > 1.02 else ""), flush=True)
