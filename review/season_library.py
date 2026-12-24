"""A known seasonal start on the library, 2.2.0 against this build: the error of the forecast's signal over the first three
seasons and the next seven, the largest move of a forecast, and a state saved by 2.2.0 after three seasons and loaded.
Run from the directory above sim/, as the other scripts; two arguments take a slice of the six forms."""
import sys; sys.path.insert(0, "./sim")
import numpy as np; from lib import call
M, P, K = 6, 24.0, 8
def rows(kind, per, seasons, seed):
    rng = np.random.default_rng([seed, per]); n = seasons * M * per; t = np.arange(n) * (P / M / per)
    wave = np.sin(2 * np.pi * (np.floor(t / (P / M)) % M) / M)[:, None]
    lv = 60 + np.cumsum(rng.normal(0, 0.1 / np.sqrt(per), (n, K)), 0)
    sg = lv + 3 * wave if kind == "add" else lv * (1 + 0.05 * wave)
    return t, sg + rng.standard_normal((n, K)), sg
print("form, rows a bucket, weight | error, seasons 1-3 then 4-10: 2.2.0; new | largest move | loaded after 3 seasons: first forecast's move, largest; error over the next 3, then 7 seasons: 2.2.0, loaded, never stopped | nulls")
for kind, start, damp in (("add", "known", 0), ("mul", "known", 0), ("add", "known", 1), ("mul", "known", 1), ("add", "heuristic", 0), ("mul", "heuristic", 0))[int(sys.argv[1]) if len(sys.argv) > 1 else 0 : int(sys.argv[2]) if len(sys.argv) > 2 else 6]:
    for per, weight in ((1, 1.0), (3, 1.0), (12, 1.0), (1, 1000.0), (1, 0.001), (3, 0.001)):
        acc = []
        for seed in range(3):
            t, y, sg = rows(kind, per, 14, seed); w = np.full(len(t), weight); season = M * per
            wave = np.sin(2 * np.pi * np.arange(M) / M); sea = (3 * wave if kind == "add" else 1 + 0.05 * wave).tolist()
            kw = dict(half_life=2 * P, trend_half_life=8 * P, seasonal=kind, seasonal_periods=M, period=P, seasonal_half_life=3 * P, start=start, min_weight=0.0)
            if start == "known": kw |= dict(initial_level=[60.0] * K, initial_trend=[0.0] * K, initial_seasonal=[sea] * K)
            if damp: kw["damping_half_life"] = 10 * P
            e = lambda p, a, b, off=0: np.nanmean((p[a * season - off : b * season - off] - sg[a * season : b * season]) ** 2)
            p = {b: call(b, "run", t, y, w=w, kw=dict(kw))["pred"] for b in ("rel", "new")}
            c = (3 if start == "known" else 6) * season; st = f"tmp/s{kind}{start}{damp}{seed}.state"; q = c // season
            call("rel", "run", t[:c], y[:c], w=w[:c], kw=dict(kw), state_out=st)
            ld = {b: call(b, "run", t[c:], y[c:], w=w[c:], kw=dict(kw), state_in=st)["pred"] for b in ("rel", "new")}
            a0 = 0 if start == "known" else 6
            acc.append([e(p["rel"], a0, a0 + 3), e(p["rel"], a0 + 3, 14), e(p["new"], a0, a0 + 3), e(p["new"], a0 + 3, 14), np.nanmax(abs(p["new"] - p["rel"])),
                        abs(ld["new"][0] - ld["rel"][0]).max(), np.nanmax(abs(ld["new"] - ld["rel"])), *[e(z, q + i, q + j, o) for i, j in ((0, 3), (3, 14 - q)) for z, o in ((ld["rel"], c), (ld["new"], c), (p["new"], 0))], np.isnan(ld["new"]).sum()])
        a = np.array(acc); m = np.sqrt(a.mean(0)); x = a.max(0)
        print(f"{kind} {start}{' damped' if damp else ''} {per:2d} {weight:g} | {m[0]:.3f} {m[1]:.3f}; {m[2]:.3f} {m[3]:.3f} | {x[4]:.3g} | {x[5]:.2g} {x[6]:.3g}; {m[7]:.3f} {m[8]:.3f} {m[9]:.3f}, {m[10]:.3f} {m[11]:.3f} {m[12]:.3f} | {int(a[:, 13].sum())}", flush=True)
