# hmm smoother under tvtp: as coded (the current row's Pi for every lagged step)
# against exact forward-backward with each row's own Pi(z_t).
import numpy as np
from scipy.stats import norm
rng = np.random.default_rng(0)
K, L, n = 2, 3, 40
A = np.zeros((K, K)); B = np.array([[3.0, -3.0], [-3.0, 3.0]])   # z>0 sticky, z<0 switching
def Pi(z):
    lg = A + B * z
    e = np.exp(lg - lg.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
z = np.where(rng.random(n) < 0.3, -1.0, 1.0)
s = np.zeros(n, int)
for t in range(1, n):
    s[t] = rng.choice(K, p=Pi(z[t])[s[t-1]])
mu = np.array([-1.0, 1.0]); x = mu[s] + rng.standard_normal(n)
f = norm.pdf(x[:, None], mu[None, :], 1.0)
# exact filter
alpha = np.zeros((n, K)); p = np.full(K, 0.5)
for t in range(n):
    a = (p @ Pi(z[t])) * f[t]; p = a / a.sum(); alpha[t] = p
def exact(t):   # gamma_{t-L | t}
    beta = np.ones(K)
    for u in range(t, t - L, -1):
        beta = Pi(z[u]) @ (f[u] * beta); beta /= beta.sum()
    g = alpha[t - L] * beta; return g / g.sum()
# as coded: alpha_old advanced with the Pi of the row that pops it; read uses current Pi throughout
alpha_old = np.full(K, 0.5); ring = []; worst = 0.0; flips = 0; rows = 0
for t in range(n):
    P = Pi(z[t])
    if len(ring) == L:
        a = (alpha_old @ P) * ring[0]; a /= a.sum()
        beta = np.ones(K)
        beta = P @ (f[t] * beta); beta /= beta.sum()
        for fs in ring[:0:-1]:
            beta = P @ (fs * beta); beta /= beta.sum()
        g = a * beta; g /= g.sum()
        e = exact(t); worst = max(worst, abs(g - e).max()); rows += 1
        flips += int(g.argmax() != e.argmax())
        alpha_old = a; ring.pop(0)
    ring.append(f[t])
print("worst |smoothed - exact|:", worst, " argmax differs on", flips, "of", rows)
