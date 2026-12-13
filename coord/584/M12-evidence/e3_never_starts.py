"""Ordinary series on which the start's gate never opens, up to the slots the
default max_state_bytes holds (256 KiB, 18 bytes a slot: 14,530 slots), after
which the bank raises (bank.rs:1448, over_state_cap).

(a) white noise under order=(1,0,1): phi and theta cancel, the information is
    singular along phi = -theta.
(b) a stationary series differenced once, order=(0,1,1): the differenced
    value's theta is -1, on the invertibility bound.
(c) (b) with enforce_invertibility off: what the step does at theta near -1.
"""

import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import sarima_port as sp  # noqa: E402

np.set_printoptions(precision=4, suppress=True)
SLOTS = 14530

print("(a) white noise, order (1,0,1)")
for seed in range(5):
    y = np.random.default_rng(seed).standard_normal(SLOTS)
    run, opened, tries, _ = sp.stream(sp.Shape(1, 1, 0, 0, 0), y)
    tail = [(n, why, np.round(info["se"], 3)) for n, why, info in tries[-4:]]
    print(f"   seed {seed}: opened {opened}; last fits {tail}")

print("(b) white noise differenced once, order (0,1,1), invertibility enforced")
for seed in range(5):
    y = np.random.default_rng(seed).standard_normal(SLOTS + 1)
    w = np.diff(y)
    run, opened, tries, _ = sp.stream(sp.Shape(0, 1, 0, 0, 0), w)
    tail = [(n, why, np.round(info["par"], 4)) for n, why, info in tries[-3:]]
    print(f"   seed {seed}: opened {opened}; last fits {tail}")

print("(c) the same, enforce_invertibility off")
for seed in range(5):
    y = np.random.default_rng(seed).standard_normal(SLOTS + 1)
    w = np.diff(y)
    with np.errstate(all="ignore"):
        run, opened, tries, preds = sp.stream(sp.Shape(0, 1, 0, 0, 0, invertible=False), w)
    if run is None:
        print(f"   seed {seed}: never opened; last {tries[-1][0]} {tries[-1][1]} par={tries[-1][2]['par']}")
        continue
    after = preds[opened:]
    err = (w[opened:] - after)
    bad = np.flatnonzero(~np.isfinite(after))
    print(
        f"   seed {seed}: opened {opened}, theta at end {run.params()}, sigma2 {run.sigma2:.4g}, "
        f"first non-finite pred at {opened + bad[0] if len(bad) else None}, "
        f"max |e| {np.nanmax(np.abs(err)):.4g}, tail MSE {np.nanmean(err[-3000:] ** 2):.4g}"
    )
