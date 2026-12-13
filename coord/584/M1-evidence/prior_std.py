# kalman, linear, obs_var given (proper intercept), coef_prior = the truth [0, 2], x ~ N(10, 1), y = 2x + N(0, 0.1^2).
# standardize=True as coded (innovation.rs initial_beta + seed_standardized_slot_prior): b0 starts at prior[0],
# the slope is 0 and unsized until its scale is usable (row 2), then b1 = prior[1] * s at the anchor (m, s), b0 unmoved.
# The anchor then holds the coordinates (the re-map moves no prediction), so the filter is the plain one on
# z = (1, (x - m)/s) from there. standardize=False: b = prior, P = p0 R I, on z = (1, x).
import numpy as np
rng = np.random.default_rng(5)
n = 2000; R = 0.01; p0 = 0.01
x = rng.normal(10, 1, n); y = 2*x + rng.normal(0, 0.1, n)
def kf(b, P, z, yv):
    Pz = P@z; s = z@Pz + R; e = yv - z@b
    return b + Pz/s*e, P - np.outer(Pz,Pz)/s
# standardized, as coded
b = np.array([0.0, 0.0]); P = np.diag([p0*R, 0.0]); err_std = np.full(n, np.nan); c0 = np.full(n, np.nan)
m = s = None
for t in range(n):
    if t == 2:
        m, s = x[:2].mean(), x[:2].std()          # the moments of the rows before (any positive scale will do)
        pred = b[0]                                # the row's prediction is made before the slot is sized
        b[1] = 2.0*s; P[1,1] = p0*R                # seeded at the anchor; b0 is left as it is
    z = np.array([1.0, 0.0 if m is None else (x[t]-m)/s])
    if t != 2: pred = z@b
    if t > 0: err_std[t] = pred - 2*x[t]
    b, P = kf(b, P, z, y[t])
    c0[t] = b[0] - (0 if m is None else b[1]/s*m)
# unstandardized
b = np.array([0.0, 2.0]); P = np.eye(2)*p0*R; err_raw = np.full(n, np.nan)
for t in range(n):
    z = np.array([1.0, x[t]])
    if t > 0: err_raw[t] = z@b - 2*x[t]
    b, P = kf(b, P, z, y[t])
for t in (1, 3, 10, 100, 1000, 1999):
    print(f"row {t:4d}: pred - truth  standardize=True {err_std[t]:9.3f} | standardize=False {err_raw[t]:8.4f};  reported intercept (prior 0, truth 0): {c0[t]:8.3f}")
