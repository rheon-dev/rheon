"""Chunks, saves, zero weights, nulls, sessions and late labels in the new build."""
import sys, os, numpy as np
sys.path.insert(0, "./sim")
from models import *; from lib import call, TMP
N, K = 1500, 3
rng = np.random.default_rng(42)
t = np.floor(np.cumsum(rng.exponential(0.4, N)) * 4) / 4      # quarter stamps, many ties, uneven steps
s = np.diff(t, prepend=0.0)
w = rng.lognormal(0, 1, N); w[rng.random(N) < 0.15] = 0.0; w[0] = 0.0      # zero weights, the first row's too
y = 10 + 0.03 * t[:, None] + rng.standard_normal((N, K))
null = rng.random((N, K)) < 0.1
def same(a, b, cols=None):
    bad = []
    for c in a["cols"]:
        if c in a and c in b and a[c].dtype.kind == "f":
            if not np.array_equal(a[c], b[c], equal_nan=True): bad.append(c)
    return "bit-equal" if not bad else f"DIFFERS in {bad}"
cases = {"warm": dict(half_life=20.0, forecast_spans=[2.0], emit_sigma=True),
         "known damped": dict(half_life=20.0, start="known", initial_level=[10.0]*K, initial_trend=[0.03]*K, damping_half_life=40.0),
         "heuristic add": dict(half_life=20.0, start="heuristic", seasonal="add", seasonal_periods=4, period=8.0, seasonal_half_life=60.0)}
for name, kw in cases.items():
    whole = call("new", "run", t, y, w=w, y_null=null, kw=dict(kw))
    for ch in (1, 7, 400):
        print(name, f"chunks of {ch}:", same(whole, call("new", "run", t, y, w=w, y_null=null, kw=dict(kw), chunk=ch)))
    st = os.path.join(TMP, "mid.state")
    call("new", "run", t[:700], y[:700], w=w[:700], y_null=null[:700], kw=dict(kw), state_out=st)
    rest = call("new", "run", t[700:], y[700:], w=w[700:], y_null=null[700:], kw=dict(kw), state_in=st)
    ok = all(np.array_equal(rest[c], whole[c][700:], equal_nan=True) for c in rest["cols"] if c in rest and rest[c].dtype.kind == "f")
    print(name, "save and load at row 700:", "bit-equal" if ok else "DIFFERS")
    # rule 9: the stream without its zero-weight rows forecasts the kept rows alike (steps fold: quarter stamps, exact)
    keep = w > 0
    thin = call("new", "run", t[keep], y[keep], w=w[keep], y_null=null[keep], kw=dict(kw))
    a, b = whole["pred"][keep], thin["pred"]
    m = np.isfinite(a) & np.isfinite(b)
    print(name, "zero-weight rows removed: null pattern same:", np.array_equal(np.isfinite(a), np.isfinite(b)), "max|diff|", np.abs(a[m]-b[m]).max() if m.any() else None)
    print(name, "all finite where served:", np.isfinite(whole["pred"][5:]).mean(), "max|pred|", np.nanmax(np.abs(whole["pred"])))
# written-out check with zero weights and ties (warm, no nulls)
kw = dict(half_life=20.0)
lib = call("new", "run", t, y, w=w, kw=kw)["pred"]
ref = holt(s, y, w=w, hl=20.0, mode="ws")
m = np.isfinite(lib) & np.isfinite(ref)
print("warm vs written-out 'ws' with zero weights and ties: max rel", np.max(np.abs(lib[m]-ref[m])/np.abs(ref[m])), "null pattern same", np.array_equal(np.isfinite(lib), np.isfinite(ref)))
# sessions and late labels: new against 2.2.0, where the two should and should not agree
sess = (np.arange(N) // 300).astype(np.int64)
for label, extra, kw2 in [("session breaks, session_gap=5", {"sess": sess}, dict(session="sess", session_gap=5.0)),
                          ("label_clock, labels up to 3 late", {"avail": t + rng.uniform(0, 3, N)}, dict(label_clock="avail")),
                          ("embargo 2", {}, dict(embargo=2.0)),
                          ("gap_cap 0.5", {}, dict(gap_cap=0.5))]:
    for nm in ("warm",):
        kw = dict(cases[nm]); kw.update(kw2)
        try:
            a = call("rel", "run", t, y, w=w, y_null=null, kw=dict(kw), extra=extra); b = call("new", "run", t, y, w=w, y_null=null, kw=dict(kw), extra=extra)
            c = call("new", "run", t, y, w=w, y_null=null, kw=dict(kw), extra=extra, chunk=13)
        except RuntimeError as e:
            print(label, "ERROR", str(e).strip().splitlines()[-1][:200]); continue
        pa, pb = a["pred"], b["pred"]
        print(f"{label}: null pattern same as 2.2.0: {np.array_equal(np.isfinite(pa), np.isfinite(pb))}; max|pred| 2.2.0 {np.nanmax(np.abs(pa)):.3g}, new {np.nanmax(np.abs(pb)):.3g}; rms(pred-y) 2.2.0 {np.sqrt(np.nanmean((pa-y)[200:]**2)):.3f}, new {np.sqrt(np.nanmean((pb-y)[200:]**2)):.3f}; chunks of 13: {same(b, c)}")
