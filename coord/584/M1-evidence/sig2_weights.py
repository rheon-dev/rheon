# Same recursion as sig2_bias.py, with a weight column. Two readings of a weight:
#  precision: y's noise variance is sigma^2 / w      (the gain's reading: s = z'Pz + 1/w)
#  replication: every row's noise variance is sigma^2 (the reading under which sum(w e^2)/sum(w) estimates sigma^2)
# Emitted: mahal = |e| / sqrt(sig2 * (z'Pz + 1/w)),  se_coef^2 = sig2 * P.
import numpy as np
def run(k, h, wfun, reading, H=200.0, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    q = 0.0 if h is None else (np.log(2)/h)**2
    beta = rng.standard_normal(k); b = np.zeros(k); P = np.eye(k)
    lam = 0.5**(1/H); s2a = ws = 0.0; s2b = wb = 0.0
    ma = []; mb = []
    for t in range(n):
        z = rng.standard_normal(k); w = wfun(rng)
        sd = 1/np.sqrt(w) if reading == "precision" else 1.0
        y = z@beta + sd*rng.standard_normal()
        if t > 0: P = P + q*np.eye(k)
        Pz = P@z; zpz = z@Pz; s = zpz + 1/w; e = y - z@b
        if t > 2000:
            ma.append(e*e/(s2a*s)); mb.append(e*e/(s2b*s))
        b = b + Pz/s*e; P = P - np.outer(Pz,Pz)/s
        ws = lam*ws; s2a = (ws*s2a + w*e*e)/(ws+w); ws += w        # as coded
        wb = lam*wb; s2b = (wb*s2b + e*e/s)/(wb+1); wb += 1        # e^2/s, one count a row
    err2 = np.sum((b-beta)**2); 
    return s2a, s2b, np.mean(ma), np.mean(mb), err2/ (s2a*np.trace(P)), err2/(s2b*np.trace(P))
cases = [("all w = 4", lambda r: 4.0), ("w = 1 or 100, half each", lambda r: 100.0 if r.random()<0.5 else 1.0), ("w uniform 0.3..3", lambda r: r.uniform(0.3,3.0))]
for name, wf in cases:
    for reading in ("precision", "replication"):
        r = np.array([run(3, None, wf, reading, seed=s) for s in range(8)]).mean(0)
        print(f"{name:26s} {reading:11s}: sigma2 coded {r[0]:.3f} | e^2/s {r[1]:.3f} (unit-weight noise 1); mean mahal^2 coded {r[2]:.2f} | e^2/s {r[3]:.2f}; coef MSE / se^2 coded {r[4]:.2f} | e^2/s {r[5]:.2f}")
