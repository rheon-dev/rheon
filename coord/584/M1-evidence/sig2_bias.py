# kalman in units of the noise (kalman.rs step_as): P += (ln2/h)^2 per unit clock on each observing row,
# s = z'Pz + 1/w, gain = Pz/s; sigma2 = EW mean of (y - pred)^2 (half_life H) -- as coded.
# Compare with the conjugate estimate, the EW mean of e^2 / (z'Pz + 1/w)  (West & Harrison 4.5).
import numpy as np
def run(k, h, H=200.0, n=20000, sigma=1.0, walk=False, seed=0):
    rng = np.random.default_rng(seed)
    q = (np.log(2)/h)**2
    beta_true = rng.standard_normal(k)
    b = np.zeros(k); P = np.eye(k)*1.0
    lam = 0.5**(1/H)
    s2a = ws = 0.0; s2b = wb = 0.0
    cover = []; hs = []
    for t in range(n):
        if walk: beta_true = beta_true + sigma*np.sqrt(q)*rng.standard_normal(k)
        z = rng.standard_normal(k)
        y = z@beta_true + sigma*rng.standard_normal()
        if t > 0: P = P + q*np.eye(k)
        Pz = P@z; zpz = z@Pz; s = zpz + 1.0
        e = y - z@b
        if t > 2000:
            # pred_var as variance_of(): own*(quad+1)
            cover.append(e*e/(s2a*s)); hs.append(zpz)
        b = b + Pz/s*e; P = P - np.outer(Pz, Pz)/s
        ws = lam*ws; s2a = (ws*s2a + e*e)/(ws+1); ws += 1
        wb = lam*wb; s2b = (wb*s2b + e*e/s)/(wb+1); wb += 1
    return s2a, s2b, np.mean(cover), np.mean(hs)
for (k,h) in [(1,50),(5,50),(10,50),(20,50),(20,20),(50,50)]:
    for walk in (False, True):
        r = [run(k,h,walk=walk,seed=s) for s in range(3)]
        a = np.mean([x[0] for x in r]); b = np.mean([x[1] for x in r]); c = np.mean([x[2] for x in r]); hh=np.mean([x[3] for x in r])
        print(f"k={k:2d} coef_half_life={h:3d} truth {'walks' if walk else 'fixed'}: sigma2 as coded {a:.3f}, conjugate {b:.3f} (true 1.000); mean z'Pz {hh:.3f}; mean e^2/pred_var {c:.3f} (1 if calibrated)")
