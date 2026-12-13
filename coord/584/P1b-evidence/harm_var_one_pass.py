"""P1b: the residual variance profile (estimator B) is a one-pass statistic of fixed size.

B(phi) = z(phi)' G^-1 q,  q_a = sum_i w_i z_ia (x_i - z_i'beta)^2, and its share
c_B(phi) = sum_i a_i (1 - 2 h_ii + z_i' M z_i), M = G^-1 G2 G^-1.
Both are rebuilt here from sums that do not depend on beta:
  S  = sum w   y3(phi)      (3K harmonics, 6K+1 numbers)   -> G, the K x 2K cross Gram, sum w z z z
  S2 = sum w^2 y3(phi)      (6K+1)                        -> G2, sum w^2 z z z
  T  = sum w x y2(phi)      (2K harmonics, 4K+1)          -> r1, sum w z z x
  U  = sum w x^2 z(phi)     (K harmonics, 2K+1)           -> r2
18K + 4 numbers, against today's (2K+1)(2K+2) + 2(2K+1) + 3 for a variance.
The product-to-sum constants P (z_a z_j = sum_m P_ajm y_m) are found numerically here; in code they are
the identities cos a cos b = (cos(a-b) + cos(a+b))/2 and so on.
"""
import numpy as np
rng = np.random.default_rng(5842)

def basis(phi, K):
    phi = np.atleast_1d(phi)
    cols = [np.ones_like(phi)]
    for h in range(1, K + 1):
        cols += [np.cos(2 * np.pi * h * phi), np.sin(2 * np.pi * h * phi)]
    return np.stack(cols, axis=1)

def product_constants(Ka, Kb):
    """P[a, j, m]: z^Ka_a z^Kb_j = sum_m P_ajm y^(Ka+Kb)_m, exact (solved on a grid of more points than terms)."""
    grid = (np.arange(8 * (Ka + Kb) + 5) + 0.3) / (8 * (Ka + Kb) + 5)
    A, B, Y = basis(grid, Ka), basis(grid, Kb), basis(grid, Ka + Kb)
    prod = np.einsum("ia,ij->iaj", A, B).reshape(len(grid), -1)
    P, res, *_ = np.linalg.lstsq(Y, prod, rcond=None)
    assert np.abs(Y @ P - prod).max() < 1e-12
    return P.T.reshape(A.shape[1], B.shape[1], Y.shape[1])

worst = 0.0
for K in [1, 2, 3]:
    p = 2 * K + 1
    for n in [p + 2, 40, 400]:
        phi = rng.random(n); w = 0.2 + rng.random(n) * 0.5 ** (rng.random(n) * 6)
        x = 100 + 3 * np.cos(2 * np.pi * phi) + rng.standard_normal(n)
        at = rng.random()
        Z = basis(phi, K); z = basis(at, K)[0]
        # direct, from the rows
        G = Z.T @ (w[:, None] * Z); G2 = Z.T @ ((w**2)[:, None] * Z)
        beta = np.linalg.solve(G, Z.T @ (w * x)); e = x - Z @ beta
        g = np.linalg.solve(G, z); Ginv = np.linalg.inv(G); M = Ginv @ G2 @ Ginv
        a = w * (Z @ g)
        B_direct = g @ (Z.T @ (w * e * e))
        cB_direct = np.sum(a * (1 - 2 * w * np.einsum("ij,jk,ik->i", Z, Ginv, Z) + np.einsum("ij,jk,ik->i", Z, M, Z)))
        # one pass: the four sums
        S = basis(phi, 3 * K).T @ w; S2 = basis(phi, 3 * K).T @ (w**2)
        T = basis(phi, 2 * K).T @ (w * x); U = Z.T @ (w * x * x)
        Pkk = product_constants(K, K)            # z z -> y2
        Pk2 = product_constants(K, 2 * K)        # z y2 -> y3
        n2, n3 = 4 * K + 1, 6 * K + 1
        Gm = Pkk @ S[:n2]; G2m = Pkk @ S2[:n2]
        assert np.allclose(Gm, G) and np.allclose(G2m, G2)
        r1 = T[:p]; H = Pkk @ T                               # H_aj = sum w z_a z_j x
        C = Pk2 @ S                                           # C_am = sum w z_a y2_m   (p x n2)
        C2 = Pk2 @ S2
        bm = np.linalg.solve(Gm, r1)
        gamma = np.einsum("j,k,jkm->m", bm, bm, Pkk)          # (z'beta)^2 = gamma . y2
        q = U - 2 * H @ bm + C @ gamma
        gm = np.linalg.solve(Gm, z); Gi = np.linalg.inv(Gm); Mm = Gi @ G2m @ Gi
        B_moments = gm @ q
        # c_B = 1 - 2 sum_i w_i^2 (z_i'g)(z_i'Gi z_i) + sum_i w_i (z_i'g)(z_i'M z_i)
        quad = lambda Q: np.einsum("jk,jkm->m", Q, Pkk)       # z'Qz = quad(Q) . y2
        cB_moments = 1 - 2 * gm @ (C2 @ quad(Gi)) + gm @ (C @ quad(Mm))
        worst = max(worst, abs(B_moments - B_direct) / max(abs(B_direct), 1e-9), abs(cB_moments - cB_direct))
        print(f"K={K} n={n:4d}: B rows {B_direct:.12f} sums {B_moments:.12f} | c_B rows {cB_direct:.12f} sums {cB_moments:.12f} | c {1 - g @ G2 @ g:.6f}")
print("worst gap", worst)
print("numbers kept for a variance, today (G, G2, r1, r2, n, tau, c) against the four sums + 3:")
for K in [1, 2, 3, 8]:
    p = 2 * K + 1
    print(f"  K={K}: today {p*(p+1) + 2*p + 3} ({8*(p*(p+1) + 2*p + 3)} B), sums {18*K + 4 + 3} ({8*(18*K+7)} B); P1a's 2K fit kept as Grams {(4*K+1)*(4*K+2)//2 + p*(p+1)//2 + p + 4*K+1 + 3}")
