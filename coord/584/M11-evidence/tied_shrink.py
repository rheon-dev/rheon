# Tied covariance: shrink each class then pool (ew_class, sklearn LDA's _class_cov)
# against pool the class-centred rows then shrink once. Frobenius error to the truth.
import numpy as np
from sklearn.covariance import OAS, LedoitWolf
rng = np.random.default_rng(584)
def run(p, C, nc, est, reps=200):
    e_each = e_pool = s_each = s_pool = 0.0
    for _ in range(reps):
        A = rng.standard_normal((p, p)); S = A @ A.T / p + 0.2*np.eye(p)
        L = np.linalg.cholesky(S)
        Xs = [rng.standard_normal((nc, p)) @ L.T + rng.standard_normal(p)*3 for _ in range(C)]
        each = np.zeros((p,p)); ss=[]
        for X in Xs:
            m = est().fit(X); each += m.covariance_/C; ss.append(m.shrinkage_)
        Z = np.vstack([X - X.mean(0) for X in Xs])
        m = est(assume_centered=True).fit(Z)
        e_each += np.linalg.norm(each - S)**2; e_pool += np.linalg.norm(m.covariance_ - S)**2
        s_each += np.mean(ss); s_pool += m.shrinkage_
    return e_each/reps, e_pool/reps, s_each/reps, s_pool/reps
for est in (OAS, LedoitWolf):
    for (p,C,nc) in [(10,3,20),(10,5,15),(20,4,30),(5,2,50)]:
        a,b,sa,sb = run(p,C,nc,est)
        print(est.__name__, f"p={p} C={C} n_c={nc}: err each-then-pool {a:.3f} (s={sa:.3f})  pool-then-shrink {b:.3f} (s={sb:.3f})  ratio {a/b:.2f}")
