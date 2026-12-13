"""Longhand of sgd's held step (module docs of sgd.rs at 3d174eac1: squared loss, constant rate 0.01,
standardize, unit weights, intercept by its gradient) for a feature that has no spread until row T0,
after the scaler's warm-up has switched the fit to the caller's units.
x1 ~ N(0,1) throughout; x2 = 0 before T0, N(0,1) from it; y = x1 + x2 + 0.1 e."""
import numpy as np

def run(hl, T0=3000, n=6000, lr=0.01, seed=1, clip=1e3, invariant=False):
    rng = np.random.default_rng(seed)
    lam = 0.5 ** (1 / hl) if np.isfinite(hl) else 1.0
    x = rng.standard_normal((n, 2)); x[:T0, 1] = 0.0
    y = x[:, 0] + x[:, 1] + 0.1 * rng.standard_normal(n)
    W = 0.0; m = np.zeros(2); c = np.zeros(2)
    b = np.zeros(3)  # caller's units (the fit is long past the switch by T0; before it we use the same held step)
    q_sum = q2_sum = n_sum = 0.0
    worst_b2 = 0.0; errs = []; first = None; unstable_rows = 0
    for t in range(n):
        # the read: the row admitted at weight 1, the history keeping at least 1
        l = lam
        if l * W < 1.0 and W > 0: l = max(l, min(1.0 / W, 1.0))
        wn = l * W + 1.0
        a, bb = l * W / wn, 1.0 / wn
        d = x[t] - m
        ci = a * c + a * bb * d * d
        mi = m + bb * d
        s = np.where(ci > 0, np.sqrt(np.where(ci > 0, ci, 1.0)), 1.0)
        z = (x[t] - mi) / s
        p = b[0] + b[1:] @ x[t]
        r = p - y[t]
        if t >= T0: errs.append((p - (x[t, 0] + x[t, 1])) ** 2)
        zz = 1.0 + z @ z
        q = lr * zz
        # StepGain::learn with its bound (GAIN_BOUND 4, NEUTRAL_GAIN 2), awake on every row
        qb = min(q, max(2.0, 4.0 * q_sum / n_sum)) if n_sum > 0 else q
        q_sum = 0.993092495437 * q_sum + qb; q2_sum = 0.993092495437 * q2_sum + qb * qb; n_sum = 0.993092495437 * n_sum + 1.0
        if t >= T0 and q2_sum > 2 * q_sum: unstable_rows += 1
        g = np.clip(r * z, -clip, clip)
        rate = (-np.expm1(-lr * zz) / zz) if invariant is True else (min(lr, 1.0 / zz) if invariant == 'cap' else lr)
        db = -rate * g / s
        b0 = -rate * np.clip(r, -clip, clip) - mi @ db
        b[1:] += db; b[0] += b0
        if t == T0: first = (z[1], s[1], q, b[2])
        if t >= T0: worst_b2 = max(worst_b2, abs(b[2]))
        # the update at the row's weight
        c = ci; m = mi; W = wn
    e = np.array(errs)
    return first, worst_b2, e[:50].mean(), e[50:500].mean(), e[2000:].mean(), unstable_rows

import sys
INV = {1: False, 2: True}.get(len(sys.argv), 'cap') if len(sys.argv) < 2 or sys.argv[1] != 'cap' else 'cap'
print({False: "plain step, the gate's sums with its bound", True: 'invariant step', 'cap': 'rate capped at 1/|z|^2 (q <= 1)'}[INV])
for hl in (20, 100, 300, 1000, float("inf")):
    f, wb, e0, e1, e2, u = run(hl, invariant=INV)
    print(f"half-life {hl}: first active row z2 {f[0]:+.1f}, scale {f[1]:.4f}, gain q {f[2]:.2f}, slope after it {f[3]:+.3g} (truth 1); "
          f"largest |b2| {wb:.3g}; error rows 1-50 {e0:.3g}, 51-500 {e1:.3g}, 2001+ {e2:.3g} (noise 0.01); rows the gate's rule calls unstable {u}")
