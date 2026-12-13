"""hawkes.rs without a window, ported in its own order of operations
(advance, learn_marks, gram_into, and solve_definite_in's test: a Cholesky of
G as it stands, each pivot L_ii^2 >= 1e-10 * G_ii). Python floats are the same
IEEE doubles and no product is fused.

Stream: node 0 fires for a while; then, on three rows at ONE clock value:
row A is node 1's first event (mark m), row B an event of node 0, row C reads.
Node 1 has excited nothing yet (no clock has passed since its only event), so
its columns of G are 0 by definition and the row should report nothing
(`not_identified`). They are rounding instead."""
import math, itertools, random

PIVOT_FLOOR = 1e-10

class Hawkes:
    def __init__(self, n, betas):
        self.n, self.betas = n, betas
        self.u = len(betas); self.k = n * self.u; self.p = 1 + self.k
        self.r = [0.0] * self.k; self.b = [0.0] * (n * self.p)
        self.q = [0.0] * (n * (n + 1) // 2); self.g0 = 0.0
    @staticmethod
    def tri(j, l):
        hi, lo = (j, l) if j >= l else (l, j)
        return hi * (hi + 1) // 2 + lo
    def advance(self, d):
        for u, beta in enumerate(self.betas):
            e = math.exp(-beta * d)
            for j in range(self.n):
                self.r[j * self.u + u] *= e
        self.g0 = self.g0 + d          # gamma = 0: f = 1
    def learn(self, marks):
        p, u = self.p, self.u
        for j, m in enumerate(marks):
            if m > 0:
                self.b[j * p] += m
                for a in range(self.k):
                    self.b[j * p + 1 + a] += m * self.r[a]
                for l in range(j + 1):
                    if marks[l] > 0:
                        self.q[self.tri(j, l)] += m * marks[l]
        for j, m in enumerate(marks):
            if m > 0:
                for uu, beta in enumerate(self.betas):
                    self.r[j * u + uu] += m * beta
    def gram(self):
        p, u, k = self.p, self.u, self.k
        g = [0.0] * (p * p); g[0] = self.g0
        for a in range(k):
            ja, ba = a // u, self.betas[a % u]
            v = (ba * self.b[ja * p] - self.r[a]) / (ba - 0.0)
            g[a + 1] = v; g[(a + 1) * p] = v
            for c in range(a + 1):
                jc, bc = c // u, self.betas[c % u]
                jump = ba * self.b[ja * p + 1 + c] + bc * self.b[jc * p + 1 + a]
                jump += ba * bc * self.q[self.tri(ja, jc)]
                v = (jump - self.r[a] * self.r[c]) / (ba + bc - 0.0)
                g[(a + 1) * p + c + 1] = v; g[(c + 1) * p + a + 1] = v
        return g
    def read(self):
        """The intensities, or None where solve_definite_in says false."""
        p = self.p; g = self.gram()
        L = [[0.0] * p for _ in range(p)]
        for i in range(p):
            for j in range(i + 1):
                s = g[i * p + j] - sum(L[i][t] * L[j][t] for t in range(j))
                if i == j:
                    if not s > 0.0: return None, g
                    L[i][i] = math.sqrt(s)
                    if L[i][i] * L[i][i] < PIVOT_FLOOR * g[i * p + i]: return None, g
                else:
                    L[i][j] = s / L[j][j]
        out = []
        for node in range(self.n):
            rhs = self.b[node * p:(node + 1) * p]
            y = [0.0] * p
            for i in range(p):
                y[i] = (rhs[i] - sum(L[i][t] * y[t] for t in range(i))) / L[i][i]
            x = [0.0] * p
            for i in reversed(range(p)):
                x[i] = (y[i] - sum(L[t][i] * x[t] for t in range(i + 1, p))) / L[i][i]
            out.append(x[0] + sum(t * ra for t, ra in zip(x[1:], self.r)))
        return out, g

def case(betas, m_new, m_other, seed):
    rnd = random.Random(seed)
    h = Hawkes(2, betas)
    h.advance(0.0)
    for _ in range(40):                    # node 0 alone, sized marks
        h.advance(rnd.expovariate(1.5)); h.learn([round(rnd.uniform(0.5, 9.5), 1), 0.0])
    h.advance(rnd.expovariate(1.5)); h.learn([0.0, m_new])   # row A: node 1's first event
    h.advance(0.0); h.learn([m_other, 0.0])                   # row B: same clock, node 0
    h.advance(0.0)                                            # row C: same clock, reads
    return h.read()

n = reported = wild = 0
worst = 0.0
for betas in ([1.0], [0.3], [0.7], [2.3], [0.05], [1.0, 5.0], [0.7, 4.0], [0.3, 2.3]):
    for m_new, m_other in itertools.product((1.0, 2.0, 3.0, 3.7, 12.5, 250.0, 0.1, 7.3), (1.0, 3.0, 0.4)):
        for seed in range(20):
            lam, g = case(betas, m_new, m_other, seed)
            n += 1
            if lam is not None:
                reported += 1
                big = max(abs(v) for v in lam)
                worst = max(worst, big)
                wild += big > 1e6
                if reported <= 4:
                    p = 1 + 2 * len(betas)
                    diag = [g[i * p + i] for i in range(1 + len(betas), p)]
                    print(f"decays {betas}, node 1's first mark {m_new}, node 0's mark {m_other}, seed {seed}: "
                          f"reported {['%.3g' % v for v in lam]}; node 1's diagonal of G {['%.2e' % v for v in diag]}")
print(f"{n} streams; a number reported on {reported} ({wild} of them past 1e6 in size; the largest {worst:.3g}); "
      f"the definition's answer on every one is no report")
# unit marks alone
n = reported = 0
for betas in ([1.0], [0.3], [0.7], [2.3], [0.05], [1.0, 5.0], [0.7, 4.0], [0.3, 2.3]):
    for seed in range(60):
        rnd = random.Random(seed); h = Hawkes(2, betas); h.advance(0.0)
        for _ in range(40):
            h.advance(rnd.expovariate(1.5)); h.learn([1.0, 0.0])
        h.advance(rnd.expovariate(1.5)); h.learn([0.0, 1.0]); h.advance(0.0); h.learn([1.0, 0.0]); h.advance(0.0)
        n += 1; reported += h.read()[0] is not None
print(f"unit marks: {reported} of {n} report")
