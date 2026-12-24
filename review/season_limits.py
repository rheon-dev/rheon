"""The documented limits of a seasonal start, on the library: a fit of 60 seasons handed over, the start's error over that
fit's own, by seasons 1 / 2-3 / 4-10 / 11-40, over every phase and in the odd ones. Run from the directory above sim/."""
import sys; sys.path.insert(0, "./sim")
import numpy as np; from lib import call
M, P, K, N0, N1, SEEDS = 6, 24.0, 8, 60, 40, 10
def run(case, seed):
    rng = np.random.default_rng([seed, len(case)]); n = (N0 + N1) * M; t = np.arange(n) * P / M; ph = np.arange(n) % M; w = np.ones(n); c = N0 * M
    if case == "2 of 6 phases at weight 10": w[ph < 2] = 10.0
    if case == "2 of 6 phases at weight 0.1": w[ph < 2] = 0.1
    if case == "first row at weight 0.01": w[c] = 0.01
    if case == "first row at weight 100": w[c] = 100.0
    hs = 3 * P; g = 1 - 0.5 ** (P / hs); q = g * g / (1 - g); al = 1 - 0.5 ** (1 / (2 * M)); sg = np.empty((n, K)); lv = np.full(K, 10.0); se = (3 * np.sin(2 * np.pi * np.arange(M) / M))[:, None] * np.ones(K); s0 = se.copy()
    for i in range(n):
        lv = lv + al / np.sqrt(1 - al) * rng.standard_normal(K); se[ph[i]] += np.sqrt(q) * rng.standard_normal(K); sg[i] = lv + se[ph[i]]
    y = sg + rng.standard_normal((n, K)) / np.sqrt(w)[:, None]
    kw = dict(half_life=2 * P, trend=False, seasonal="add", seasonal_periods=M, period=P, seasonal_half_life=hs, start="known", min_weight=0.0, coef_every=0)
    fit = call("new", "run", t, y, w=w, kw=dict(kw, initial_level=[10.0] * K, initial_seasonal=s0.T.tolist())); own = fit["pred"][c:]
    lvl, sea = handed(t, y, w, c, dict(kw, initial_level=[10.0] * K, initial_seasonal=s0.T.tolist()))
    p = call("new", "run", t[c:], y[c:], w=w[c:], kw=dict(kw, initial_level=lvl, initial_seasonal=sea))["pred"]; b = np.arange(N1 * M) // M; odd = ph[c:] < (1 if "row" in case else 2)
    return [[[np.mean((z[k] - sg[c:][k]) ** 2) for z in (p, own)] for lo, hi in ((0, 1), (1, 3), (3, 10), (10, 40)) for k in [(b >= lo) & (b < hi) & sel]] for sel in (odd | True, odd)]
def handed(t, y, w, c, kw):
    import polars as pl; sys.path.insert(0, __import__("os").environ["HOLT_NEW"]); from rheon import polars as rp
    kw = dict(kw); names = [f"y{j}" for j in range(K)]; bank = rp.ModelBank([rp.spec.holt("m", targets=names, clock="t", weight="w", gap_cap=1e12, **kw)])
    bank.fit(pl.DataFrame({"t": t[:c], "w": w[:c], **{nm: y[:c, j] for j, nm in enumerate(names)}})); st = {(r["target"], r["term"]): r["coef"] for r in bank.coef().iter_rows(named=True)}
    return [st[nm, "level"] for nm in names], [[st[nm, f"seasonal_{i}"] for i in range(M)] for nm in names]
for case in ("one weight", "2 of 6 phases at weight 10", "2 of 6 phases at weight 0.1", "first row at weight 0.01", "first row at weight 100"):
    a = np.array([run(case, s) for s in range(SEEDS)]).mean(0); f = lambda r: " / ".join(f"{np.sqrt(x[0] / x[1]):.2f}" for x in r)
    print(f"{case:28s} every phase {f(a[0])}; the odd phases {f(a[1])}", flush=True)
