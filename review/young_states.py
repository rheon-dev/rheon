"""A 2.2.0 state saved young, loaded by a build: error of the forecast against the signal over rows 11-50 / 51-200 after the load.
argv: builds to load with (new, prev), start"""
import sys, os; sys.path.insert(0, "sim")
import numpy as np, lib
from lib import call
from models import matched, llt_paths
lib.PKG["prev"] = os.environ["HOLT_PREV"]
K, hl = 40, 20.; r, ql, qb = matched(hl)
builds = sys.argv[1].split(","); start = sys.argv[2]
cuts = [int(c) for c in sys.argv[3].split(",")]
for name, unit, w in (("unit", 1, 1), ("60 a unit", 1/60, 1), ("w 1000", 1, 1000), ("w 30", 1, 30), ("hourly s", 3600, 1), ("w 0.001", 1, .001), ("poisson", 1, 1), ("3 a stamp", 1, 1), ("lognormal w", 1, 1)):
    for cut in cuts:
        acc = []
        for seed in range(3):
            rng = np.random.default_rng([seed, cut, len(name)]); N = cut + 200
            s = rng.exponential(1, N) if name == "poisson" else np.where(np.arange(N) % 3 == 0, 3., 0.) if name == "3 a stamp" else np.ones(N); s[0] = 0
            l, b, y = llt_paths(s, K, r, ql, qb, rng); t = np.cumsum(s) * unit
            ww = np.full(N, float(w)) if name != "lognormal w" else rng.lognormal(0, 1, N)
            kw = dict(half_life=hl * unit if unit > 1 else hl * unit if False else hl * (unit if unit != 1/60 else 1/3 * 1), trend_half_life=0., start=start, min_weight=0.0)
            kw["half_life"] = hl * unit; kw["trend_half_life"] = 4 * hl * unit
            if start == "known": kw |= dict(initial_level=[0.] * K, initial_trend=[0.] * K)
            st = f"tmp/y{start}{cut}{seed}{os.getpid()}.state"
            call("rel", "run", t[:cut], y[:cut], w=ww[:cut], kw=dict(kw), state_out=st)
            row = []
            res = [call(x, "run", t[cut:], y[cut:], w=ww[cut:], kw=dict(kw), state_in=st)["pred"] for x in ["rel"] + builds]
            res.append(call(builds[0], "run", t, y, w=ww, kw=dict(kw))["pred"][cut:])
            e = lambda q, i, j: np.nanmean((q[i:j] - l[cut:][i:j]) ** 2)
            acc.append([v for q in res for v in (e(q, 0, 10), e(q, 10, 50), e(q, 50, 200))] + [np.nanmax(abs(res[1][0] - res[0][0])), np.nanmax(abs(res[1] - res[0]))])
        a = np.array(acc); m = np.sqrt(a[:, :-2].mean(0)).reshape(-1, 3)
        print(f"{start} {name:12s} after {cut:4d} | " + " | ".join(n + " " + " ".join(f"{v:.3f}" for v in q) for n, q in zip(["2.2.0"] + builds + ["never"], m)) + f" | first {a[:, -2].max():.1g} largest {a[:, -1].max():.3g}", flush=True)
