"""Which condition of the start's gate binds (est.rs:857-891).

(a) ARMA(1,1), phi 0.5, theta 0.3 (tests/test_sarima.py's `arma11`): the
    coefficients' standard errors and sigma2's relative one at each fit tried.
(b) AR(1) phi = 0.95, Gaussian: the coefficient's se is under 0.1 from a few
    rows, so what holds the start is sigma2's relative se, sqrt((kurt-1)/n).
(c) the same AR(1) with Student-t(3) innovations (finite variance, infinite
    fourth moment): rows at which the gate opens, against the Gaussian case.
(d) the same Gaussian AR(1) with ONE innovation of 50 sigma at row 60, up to
    the default cap's slots (256 KiB / 18 bytes a slot, 14,5xx slots).
"""

import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import sarima_port as sp  # noqa: E402

np.set_printoptions(precision=4, suppress=True)


def show(name, shape, y, upto=None):
    run, opened, tries, _ = sp.stream(shape, y[:upto] if upto else y)
    print(f"-- {name}: opened at {opened}")
    for n, why, info in tries:
        if n >= 30:
            print(f"   n={n:6d} {why:15s} se={np.round(info['se'], 4)} rel_sigma2={info['rel']:.4f}")
    return opened


shape11 = sp.Shape(1, 1, 0, 0, 0)
y, _ = sp.simulate([0.5], [0.3], [], [], 0, 3000, 0)
show("(a) arma11 seed 0", shape11, y)

shape1 = sp.Shape(1, 0, 0, 0, 0)
y, _ = sp.simulate([0.95], [], [], [], 0, 3000, 1)
show("(b) AR(1) 0.95 Gaussian", shape1, y)

# (c) heavy tails: t(3) innovations scaled to unit variance
opens = []
for seed in range(8):
    rng = np.random.default_rng(100 + seed)
    e = rng.standard_t(3, 20000) / np.sqrt(3.0)
    yy = np.zeros(20000)
    for t in range(1, 20000):
        yy[t] = 0.95 * yy[t - 1] + e[t]
    run, opened, tries, _ = sp.stream(shape1, yy[500:15000])
    last = tries[-1]
    opens.append(opened)
    print(f"-- (c) t(3) seed {seed}: opened {opened}; last fit n={last[0]} {last[1]} "
          f"se={np.round(last[2]['se'], 4)} rel={last[2]['rel']:.3f}")
print("   (c) opened:", opens)

# (d) one 50-sigma innovation in the buffer
rng = np.random.default_rng(7)
e = rng.standard_normal(16000)
e[560] = 50.0
yy = np.zeros(16000)
for t in range(1, 16000):
    yy[t] = 0.95 * yy[t - 1] + e[t]
slots = (256 * 1024 - 600) // 18
print("default cap's slots, one target, no regressors:", slots)
show("(d) AR(1) with one 50-sigma innovation at buffered row 60", shape1, yy[500:], upto=slots)
