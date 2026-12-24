"""The costs against 2.2.0 the final review names, measured again. argv: a part."""
import sys; sys.path.insert(0, "sim")
import numpy as np
from lib import call
from models import matched, llt_paths
part = sys.argv[1]; K = 32; hl = 20.
def rms(q, l, a, b): return float(np.sqrt(np.nanmean((q[a:b] - l[a:b]) ** 2)))
def line(name, rows):
    m = np.sqrt((np.array(rows) ** 2).mean(0)); n = len(m) // 2
    print(f"{name:42s} " + "  ".join(f"{x:.3f}->{y:.3f} (x{y/x:.2f})" for x, y in zip(m[:n], m[n:])), flush=True)
if part == "gap":
    r, ql, qb = matched(hl)
    for g in (2.5, 30, 100, 1000):
        for still in (1, 0):
            out = []
            for seed in range(6):
                rng = np.random.default_rng([seed, int(g)]); s = np.ones(1100); s[0] = 0
                l, b, y = llt_paths(s, K, r, ql, qb, rng)
                gap = g * 4 * hl; c = 400
                if not still:
                    s2 = s.copy(); s2[c] = gap; l, b, y = llt_paths(s2, K, r, ql, qb, rng)
                s[c] = gap; t = np.cumsum(s); kw = dict(half_life=hl, trend_half_life=4 * hl, min_weight=0.0)
                p = [call(x, "run", t, y, w=np.ones(len(t)), kw=dict(kw))["pred"] for x in ("rel", "new")]
                out.append([rms(q, l, c + i, c + j) for q in p for i, j in ((1, 11), (11, 51), (51, 201), (201, 601))])
            line(f"warm, gap {g:g} trend hl, {'still' if still else 'wandering'}", out)
if part.startswith("season"):
    M, P = 6, 24.
    kind = part[6:]
    for name in ("12 a bucket", "3 a bucket", "1, lognormal w", "3, lognormal w", "3 at random times"):
        out = []
        for seed in range(6):
            rng = np.random.default_rng([seed, len(name)]); per = 12 if name[:2] == "12" else 1 if name[0] == "1" else 3
            n = 16 * M * per; t = np.arange(n) * (P / M / per)
            if "random" in name: t = np.sort(rng.uniform(0, 16 * P, n))
            w = rng.lognormal(0, 1, n) if "lognormal" in name else np.ones(n)
            wave = np.sin(2 * np.pi * (np.floor(t / (P / M)) % M) / M)[:, None]
            lv = 60 + np.cumsum(rng.normal(0, .1 / np.sqrt(per), (n, K)), 0)
            l = lv + 3 * wave if kind == "add" else lv * (1 + .05 * wave)
            y = l + rng.standard_normal((n, K)) / (np.sqrt(w)[:, None] if "lognormal" in name else 1)
            kw = dict(half_life=2 * P, trend_half_life=8 * P, seasonal=kind, seasonal_periods=M, period=P, seasonal_half_life=3 * P, start="heuristic", min_weight=0.0)
            p = [call(x, "run", t, y, w=w, kw=dict(kw))["pred"] for x in ("rel", "new")]
            f = np.flatnonzero(np.isfinite(p[0][:, 0]))[0]; q = M * per
            out.append([rms(z, l, f + i * q, f + j * q) for z in p for i, j in ((0, 1), (1, 3), (3, 10))])
        line(f"heuristic {kind}, {name}", out)
if part == "level":
    r, ql, qb = matched(hl)
    for name, w, trend in (("level only, weight 1,000", 1000., False), ("level only, weight 1", 1., False), ("trend, weight 1,000", 1000., True)):
        out = []
        for seed in range(6):
            rng = np.random.default_rng([seed, 5]); s = np.ones(250); s[0] = 0
            l, b, y = llt_paths(s, K, r, ql, 0. if not trend else qb, rng); t = np.cumsum(s)
            kw = dict(half_life=hl, start="heuristic", min_weight=0.0, trend=trend)
            if trend: kw["trend_half_life"] = 4 * hl
            p = [call(x, "run", t, y, w=np.full(250, w), kw=dict(kw))["pred"] for x in ("rel", "new")]
            out.append([rms(z, l, 10 + i, 10 + j) for z in p for i, j in ((0, 10), (10, 50), (50, 200))])
        line("heuristic " + name, out)
    rng = np.random.default_rng(3); s = np.ones(250); s[0] = 0; l, b, y = llt_paths(s, K, r, ql, qb, rng); t = np.cumsum(s)
    y2 = y.copy(); y2[10] += 1000
    for st in ("warm", "heuristic"):
        kw = dict(half_life=hl, trend_half_life=4 * hl, start=st, min_weight=0.0)
        for x in ("rel", "new"):
            a, c = (call(x, "run", t, z, w=np.ones(250), kw=dict(kw))["pred"] for z in (y, y2)); d = abs(a - c).max(1)
            print("a value 1,000 off at row 11,", st, x, "moves forecasts 1, 10, 20, 50, 140 after:", np.round(d[[11, 20, 30, 60, 150]], 1))
