"""The per-row step after the start (est.rs Run::slot, 975-1034) under one
bad value, and with the invertibility transform off.

(a) ARMA(1,1) phi 0.5 theta 0.3, 20,000 rows, the start accepted at row 243.
    One additive outlier of A sigma in y at row 1,000 (a wrong tick), then
    clean rows. Reported: the parameters just before, just after, and at rows
    2,000 / 5,000 / 20,000; the clean stream's at the same rows; the mean
    squared one-step error over the last 5,000 rows against the clean run's.
(b) IMA(1,1) theta -0.4 (the differenced value's), an additive outlier in the
    level y at row 1,000: w gets +A then -A.
(c) MA(1) theta 0.9 with enforce_invertibility off (x is theta itself), an
    outlier of A sigma at row 1,000: whether the step leaves the invertible
    region and what the residual recursion does then.
"""

import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import sarima_port as sp  # noqa: E402

np.set_printoptions(precision=4, suppress=True)
N = 20000
MARKS = (999, 1000, 1001, 1002, 2000, 5000, N - 1)


def follow(shape, w, label):
    """Buffer and start as the model does, then step, recording the
    parameters after the rows in MARKS."""
    n = len(w)
    floor = shape.n + 1
    next_try, run, opened = 0.0, None, None
    rec, preds = {}, np.full(n, np.nan)
    for t in range(n):
        if run is None:
            k = t + 1.0
            if k > floor and k >= next_try:
                acc, why, _ = sp.fit(shape, w[: t + 1], np.ones(t + 1))
                if acc is not None:
                    run, opened = sp.RunState(shape, acc), t + 1
                else:
                    next_try = k * sp.RETRY_GROWTH
        else:
            with np.errstate(all="ignore"):
                preds[t] = run.slot(w[t], 1.0)
        if t in MARKS and run is not None:
            rec[t] = (run.params().copy(), run.x.copy(), run.sigma2)
    print(f"-- {label}: opened {opened}")
    for t in MARKS:
        if t in rec:
            par, x, s2 = rec[t]
            print(f"   after row {t:6d}: par={par} x={x} sigma2={s2:.4g}")
    return preds


def mse_tail(preds, w):
    d = (w - preds)[-5000:]
    return float(np.mean(d * d))


shape = sp.Shape(1, 1, 0, 0, 0)
y, _ = sp.simulate([0.5], [0.3], [], [], 0, N, 0)
clean = follow(shape, y, "(a) arma11 clean")
print(f"   tail MSE {mse_tail(clean, y):.4f}")
for A in (10.0, 30.0, 100.0, 1000.0):
    bad = y.copy()
    bad[1000] += A
    p = follow(shape, bad, f"(a) arma11, +{A:g} sigma at row 1000")
    print(f"   tail MSE {mse_tail(p, bad):.4f}")

shape_ima = sp.Shape(0, 1, 0, 0, 0)
wv, _ = sp.simulate([], [-0.4], [], [], 0, N, 3)
lvl = np.cumsum(wv)
clean = follow(shape_ima, np.diff(lvl, prepend=0.0), "(b) ima11 clean")
print(f"   tail MSE {mse_tail(clean, np.diff(lvl, prepend=0.0)):.4f}")
for A in (30.0, 100.0):
    bad = lvl.copy()
    bad[1000] += A
    wbad = np.diff(bad, prepend=0.0)
    p = follow(shape_ima, wbad, f"(b) ima11, level +{A:g} sigma at row 1000")
    print(f"   tail MSE {mse_tail(p, wbad):.4f}")

shape_ma = sp.Shape(0, 1, 0, 0, 0, invertible=False)
wv, _ = sp.simulate([], [0.9], [], [], 0, N, 5)
clean = follow(shape_ma, wv, "(c) ma1 0.9, invertibility off, clean")
print(f"   tail MSE {mse_tail(clean, wv):.4f}")
for A in (10.0, 30.0):
    bad = wv.copy()
    bad[1000] += A
    p = follow(shape_ma, bad, f"(c) ma1 0.9, invertibility off, +{A:g} sigma at row 1000")
    tail = p[-5000:]
    print(f"   tail MSE {mse_tail(p, bad):.4g}; finite preds in tail: {int(np.isfinite(tail).sum())} of 5000")
