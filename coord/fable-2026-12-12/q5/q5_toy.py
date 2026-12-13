"""Toy for Q5: Oza online boosting over one-leaf members (class shares s, Gaussian naive
Bayes b), the member's read being majority, NB, the Brier switch (2A > B) or the Brier
lean clamp(A/B). Linear pool of member probabilities by ln((1-eps)/eps), as rheon and
river pool. Not rheon's code: it tests the mechanism's direction only."""
import math, random, sys

def stream(seed, n=2000):
    r = random.Random(618001 + seed)
    for _ in range(n):
        x = [r.uniform(-1, 1) for _ in range(4)]
        y = int(x[0] * x[1] + 0.6 * x[2] - 0.3 * x[3] > 0)
        if r.random() < 0.05:
            y = 1 - y
        yield x, y

class Member:
    def __init__(self, rule):
        self.rule = rule
        self.n = [0.0, 0.0]
        self.m = [[0.0] * 4, [0.0] * 4]
        self.s2 = [[0.0] * 4, [0.0] * 4]
        self.A = self.B = 0.0
    def shares(self):
        t = self.n[0] + self.n[1]
        return [0.5, 0.5] if t <= 0 else [self.n[0] / t, self.n[1] / t]
    def nb(self, x):
        s = self.shares()
        if min(self.n) <= 0:
            return s
        lp = []
        for c in (0, 1):
            v = math.log(s[c])
            for f in range(4):
                var = self.s2[c][f] / self.n[c] + 1e-6
                v += -0.5 * math.log(var) - 0.5 * (x[f] - self.m[c][f]) ** 2 / var
            lp.append(v)
        mx = max(lp)
        e = [math.exp(v - mx) for v in lp]
        return [e[0] / (e[0] + e[1]), e[1] / (e[0] + e[1])]
    def lean(self):
        if self.rule == "majority": return 0.0
        if self.rule == "nb": return 1.0
        if self.B <= 0: return 0.0
        r = self.A / self.B
        if self.rule == "switch": return 1.0 if r > 0.5 else 0.0
        return min(max(r, 0.0), 1.0)
    def read(self, x):
        s, b, a = self.shares(), self.nb(x), self.lean()
        return [s[c] + a * (b[c] - s[c]) for c in (0, 1)]
    def learn(self, x, y, w, w_lean):
        if w_lean > 0:
            s, b = self.shares(), self.nb(x)
            for c in (0, 1):
                d = b[c] - s[c]; r = (1.0 if c == y else 0.0) - s[c]
                self.A += w_lean * d * r; self.B += w_lean * d * d
        if w <= 0: return
        n0 = self.n[y]; self.n[y] = n0 + w
        for f in range(4):
            d = x[f] - self.m[y][f]
            self.m[y][f] += d * w / self.n[y]
            self.s2[y][f] += w * d * (x[f] - self.m[y][f])

def poisson(r, lam):
    if lam > 50:
        return max(0, int(round(r.gauss(lam, math.sqrt(lam)))))
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= r.random()
        if p <= L: return k
        k += 1

def run(rule, seed, stream_lean=False, M=10):
    r = random.Random(7_000 + seed)
    ms = [Member(rule) for _ in range(M)]
    cw, ww = [0.0] * M, [0.0] * M
    acc = ll = conf = 0.0; cnt = 0; leans = [0.0] * M
    for i, (x, y) in enumerate(stream(seed)):
        num = [0.0, 0.0]; tot = 0.0; uni = [0.0, 0.0]
        for j, m in enumerate(ms):
            p = m.read(x); uni[0] += p[0]; uni[1] += p[1]
            t = cw[j] + ww[j]
            if t > 0 and ww[j] / t < 0.5:
                a = math.log((1 - max(ww[j] / t, 1e-12)) / max(ww[j] / t, 1e-12))
                num[0] += a * p[0]; num[1] += a * p[1]; tot += a
        p = [num[0] / tot, num[1] / tot] if tot > 0 else [uni[0] / M, uni[1] / M]
        if i >= 500:
            cnt += 1; acc += (p[1] > p[0]) == (y == 1)
            ll -= math.log(min(max(p[y], 1e-15), 1 - 1e-15)); conf += max(p)
            for j, m in enumerate(ms): leans[j] += m.lean()
        lam = 1.0
        for j, m in enumerate(ms):
            k = poisson(r, min(max(lam, 1e-9), 1e4))
            m.learn(x, y, float(k), 1.0 if stream_lean else float(k))
            q = m.read(x); ok = (q[1] > q[0]) == (y == 1)
            if ok:
                cw[j] += lam; lam *= (cw[j] + ww[j]) / (2 * cw[j])
            else:
                ww[j] += lam; lam *= (cw[j] + ww[j]) / (2 * ww[j])
            lam = min(max(lam, 1e-9), 1e4)
    return acc / cnt, ll / cnt, conf / cnt, [v / cnt for v in leans]

S = int(sys.argv[1]) if len(sys.argv) > 1 else 20
for name, rule, sl in (("majority", "majority", False), ("nb", "nb", False), ("switch", "switch", False),
                       ("lean (boosted weights)", "lean", False), ("lean (stream rows)", "lean", True),
                       ("switch (stream rows)", "switch", True)):
    out = [run(rule, s, sl) for s in range(S)]
    a = sum(o[0] for o in out) / S; l = sum(o[1] for o in out) / S; c = sum(o[2] for o in out) / S
    sd = math.sqrt(sum((o[1] - l) ** 2 for o in out) / (S - 1)) / math.sqrt(S)
    le = [sum(o[3][j] for o in out) / S for j in range(10)]
    print(f"{name:24s} acc={a:.4f} ll={l:.4f} (se {sd:.4f}) mean max p={c:.4f} lean by member: " + " ".join(f"{v:.2f}" for v in le))
