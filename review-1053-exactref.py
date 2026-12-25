"""The projection in exact rational arithmetic, read from the optimality
conditions alone (KKT): stationarity M (y - x) = A_S' lam, A_S y = b_S,
A y >= b, lam >= 0. Every double is an exact rational, so there is no
tolerance: the answer is the minimizer of the problem the doubles pose.
"""

from fractions import Fraction as F
from itertools import combinations


def solve_exact(K, rhs):
    """Gauss-Jordan over the rationals; None where singular."""
    q = len(rhs)
    A = [row[:] + [rhs[i]] for i, row in enumerate(K)]
    for c in range(q):
        p = next((i for i in range(c, q) if A[i][c] != 0), None)
        if p is None:
            return None
        A[c], A[p] = A[p], A[c]
        inv = 1 / A[c][c]
        A[c] = [v * inv for v in A[c]]
        for i in range(q):
            if i != c and A[i][c] != 0:
                f = A[i][c]
                A[i] = [vi - f * vc for vi, vc in zip(A[i], A[c])]
    return [A[i][q] for i in range(q)]


class Exact:
    def __init__(self, a, b, n, m, x):
        self.n = n
        self.r = len(b)
        self.A = [[F(a[i * n + j]) for j in range(n)] for i in range(self.r)]
        self.b = [F(v) for v in b]
        self.M = [[F(m[i * n + j]) for j in range(n)] for i in range(n)]
        self.x = [F(v) for v in x]

    def slack(self, i, y):
        return sum(self.A[i][j] * y[j] for j in range(self.n)) - self.b[i]

    def kkt(self, S):
        """(y, lam) of the equality problem on S, or None where singular."""
        n = self.n
        q = n + len(S)
        K = [[F(0)] * q for _ in range(q)]
        rhs = [F(0)] * q
        for i in range(n):
            for j in range(n):
                K[i][j] = self.M[i][j]
            for c, row in enumerate(S):
                K[i][n + c] = -self.A[row][i]
                K[n + c][i] = self.A[row][i]
        for c, row in enumerate(S):
            rhs[n + c] = -self.slack(row, self.x)
        sol = solve_exact(K, rhs)
        if sol is None:
            return None
        y = [self.x[j] + sol[j] for j in range(n)]
        return y, sol[n:]

    def certify(self, S):
        got = self.kkt(S)
        if got is None:
            return None
        y, lam = got
        if any(l < 0 for l in lam):
            return None
        if any(self.slack(i, y) < 0 for i in range(self.r)):
            return None
        return y, lam

    def minimizer(self, hints=(), enumerate_all=True):
        """The minimizer, its multipliers and an active set that certifies it."""
        seen = set()
        for S in hints:
            S = tuple(sorted(S))
            if S in seen or len(S) > self.n:
                continue
            seen.add(S)
            got = self.certify(S)
            if got is not None:
                return got[0], got[1], S
        if not enumerate_all:
            return None
        for size in range(0, min(self.n, self.r) + 1):
            for S in combinations(range(self.r), size):
                if S in seen:
                    continue
                got = self.certify(S)
                if got is not None:
                    return got[0], got[1], S
        return None

    def dist2(self, y, z):
        """(y - z)' M (y - z), exactly."""
        d = [F(a) - F(b) for a, b in zip(y, z)]
        return sum(d[i] * self.M[i][j] * d[j] for i in range(self.n) for j in range(self.n))

    def worst_violation(self, y):
        """The largest breach of a limit at the doubles y, over its size
        sum |a_j y_j| + |b| (0 where none is broken)."""
        worst = 0.0
        yf = [F(v) for v in y]
        for i in range(self.r):
            s = self.slack(i, yf)
            if s < 0:
                size = sum(abs(self.A[i][j] * yf[j]) for j in range(self.n)) + abs(self.b[i])
                worst = max(worst, float(-s / size) if size != 0 else float("inf"))
        return worst
