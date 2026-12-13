"""M19: ALD admission (krls/ald.rs: admit when m < max_atoms and delta > max(nu, 1e-12) k(x,x)) under the
default RBF gamma = 1/k, at three feature scales, y = sin(x0/s) + 0.5 (x1/s)^2. Reports atoms kept and the
held-out R^2 of the ALD fit written out (Nystroem features on the dictionary + ridge, intercept), on the last
100 of 400 rows."""
import numpy as np
def run(scale, n=400, k=2, nu=1e-3, max_atoms=100, ridge=0.01, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.uniform(-2, 2, (n, k)); x = u * scale
    y = np.sin(u[:, 0]) + 0.5 * u[:, 1] ** 2
    gamma = 1.0 / k
    kern = lambda a, b: np.exp(-gamma * ((a[:, None, :] - b[None]) ** 2).sum(2))
    atoms = []; L = np.zeros((0, 0))
    for i in range(n - 100):
        if not atoms:
            atoms.append(i); L = np.ones((1, 1)); continue
        z = np.linalg.solve(L, kern(x[atoms], x[i:i+1])[:, 0])
        d = 1.0 - z @ z
        if len(atoms) < max_atoms and d > max(nu, 1e-12):
            m = len(atoms); Ln = np.zeros((m + 1, m + 1)); Ln[:m, :m] = L; Ln[m, :m] = z; Ln[m, m] = np.sqrt(d)
            L = Ln; atoms.append(i)
    D = x[atoms]; Ld = np.linalg.cholesky(kern(D, D) + 0 * np.eye(len(atoms))) if len(atoms) > 1 else np.ones((1, 1))
    psi = lambda q: np.linalg.solve(Ld, kern(D, q)).T
    tr, te = slice(0, n - 100), slice(n - 100, n)
    P = psi(x[tr]); pm = P.mean(0); ym = y[tr].mean()
    th = np.linalg.solve((P - pm).T @ (P - pm) + ridge * np.eye(P.shape[1]), (P - pm).T @ (y[tr] - ym))
    pred = ym + (psi(x[te]) - pm) @ th
    r2 = 1 - ((y[te] - pred) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
    return len(atoms), r2
for s in (1e-3, 1.0, 1e3):
    print("feature scale", s, "-> atoms %d, held-out R^2 %.3f" % run(s))
