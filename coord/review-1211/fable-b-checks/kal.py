# TS-01: the discount form P- = P 2^(D/h) is EW least squares at half-life h at every spacing; today's q D^2 charge is not.
import numpy as np
rng = np.random.default_rng(2)
k = 3; h = 50.0; T = 600
gaps = rng.choice([0.2, 1.0, 1.0, 1.0, 3.0, 25.0], size=T)      # irregular clock
x = rng.standard_normal((T, k)); beta = np.array([1.0, -0.5, 0.3]); y = x @ beta + rng.standard_normal(T)
p0 = 1e6
# (1) discount Kalman, unit noise
P = np.eye(k) * p0; b = np.zeros(k)
# (2) EW-WLS in information form with the same prior, decayed with the data
A = np.eye(k) / p0; r = np.zeros(k)
# (3) today's rule: P += (ln2 D / h)^2 I
P3 = np.eye(k) * p0; b3 = np.zeros(k)
worst = 0.0
for t in range(T):
    g = 2.0 ** (-gaps[t] / h)
    P = P / g
    K = P @ x[t] / (1.0 + x[t] @ P @ x[t]); b = b + K * (y[t] - x[t] @ b); P = P - np.outer(K, x[t] @ P)
    A = g * A + np.outer(x[t], x[t]); r = g * r + x[t] * y[t]; bw = np.linalg.solve(A, r)
    P3 = P3 + np.eye(k) * (np.log(2) * gaps[t] / h) ** 2
    K3 = P3 @ x[t] / (1.0 + x[t] @ P3 @ x[t]); b3 = b3 + K3 * (y[t] - x[t] @ b3); P3 = P3 - np.outer(K3, x[t] @ P3)
    if t > 20: worst = max(worst, np.abs(b - bw).max())
print("discount Kalman vs EW-WLS on an irregular clock: largest coefficient gap after row 20:", worst)
print("          trace(P) discount %.4f, EW-WLS inverse %.4f, q D^2 rule %.4f" % (np.trace(P), np.trace(np.linalg.inv(A)), np.trace(P3)))
# information kept across one gap D after a dense stretch at spacing 1 (scalar)
print("information kept across a gap D in a dense stream at spacing 1, h=50:  D | 2^(-D/h) | discount | q D^2 rule | discount capped at p0=1 (prior of one row's noise)")
for D in (5, 25, 50, 200, 1000):
    Pd = np.log(2) / h    # steady state of the scalar filter at spacing 1, approx
    # iterate to the steady state of each rule
    Pa = Pb = 1.0
    for _ in range(4000):
        Pa = Pa * 2 ** (1 / h); Pa = Pa / (1 + Pa)
        Pb = Pb + (np.log(2) / h) ** 2; Pb = Pb / (1 + Pb)
    kept_a = Pa / (Pa * 2 ** (D / h)); kept_b = Pb / (Pb + (np.log(2) * D / h) ** 2)
    capped = Pa / min(Pa * 2 ** (D / h), 1.0)
    print(f"   {D:5d} | {2 ** (-D / h):.4f} | {kept_a:.4f} | {kept_b:.4f} | {capped:.4f}")
