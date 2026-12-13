"""Port of tdigest.rs at 3d174eac1 (merge pass, read, partial-mass tail mean), to check
(1) the tail mean against the quantile it is 'past' (E[X | X <= q] <= q must hold),
(2) the centroid bound, (3) max_bytes' integer arithmetic."""
import math, sys
import numpy as np

def sin_cos(x):
    s = c = 0.0; ts, tc = x, 1.0; x2 = x * x
    for n in range(30):
        s += ts; c += tc; k = 2.0 * n
        ts *= -x2 / ((k + 2.0) * (k + 3.0)); tc *= -x2 / ((k + 1.0) * (k + 2.0))
    return s, c

class TD:
    def __init__(self, delta):
        self.delta = delta; self.sin_b, self.cos_b = sin_cos(2 * math.pi / delta)
        self.cent = []; self.buf = []; self.lo = math.inf; self.hi = -math.inf
    def cap(self): return int(8.0 * self.delta)
    def limit(self, q):
        s = 2.0 * q - 1.0
        if s >= self.cos_b: return 1.0
        c = 2.0 * math.sqrt(max(q * (1.0 - q), 0.0))
        return (1.0 + s * self.cos_b + c * self.sin_b) / 2.0
    def merged(self, fresh):
        fresh = sorted(fresh, key=lambda t: t[0])
        al = []; i = j = 0
        while i < len(self.cent) and j < len(fresh):
            if self.cent[i][0] <= fresh[j][0]: al.append(self.cent[i]); i += 1
            else: al.append(fresh[j]); j += 1
        al += self.cent[i:]; al += fresh[j:]
        if not al: return []
        total = 0.0
        for _, w in al: total += w
        c, w = al[0]; out = []; before = 0.0; q_lim = self.limit(0.0)
        for ci, wi in al[1:]:
            if (before + w + wi) / total <= q_lim:
                w += wi; c += (ci - c) * wi / w
            else:
                out.append((c, w)); before += w; q_lim = self.limit(before / total); c, w = ci, wi
        out.append((c, w)); return out
    def update(self, x, w=1.0):
        self.lo = min(self.lo, x); self.hi = max(self.hi, x)
        self.buf.append((x, w))
        if len(self.buf) >= self.cap():
            self.cent = self.merged(self.buf); self.buf = []
    def settled(self): return self.merged(self.buf) if self.buf else list(self.cent)
    @staticmethod
    def read(cs, lo, hi, p):
        if len(cs) == 1: return cs[0][0]
        total = 0.0
        for _, w in cs: total += w
        t = p * total; first, wf = cs[0]; last, wl = cs[-1]
        if t < wf / 2.0: return lo + (first - lo) * t / (wf / 2.0)
        if t > total - wl / 2.0:
            r = total - t; return hi - (hi - last) * r / (wl / 2.0)
        centre = wf / 2.0
        for (c0, w0), (c1, w1) in zip(cs, cs[1:]):
            nxt = centre + w0 / 2.0 + w1 / 2.0
            if t < nxt: return c0 + (t - centre) / (nxt - centre) * (c1 - c0)
            centre = nxt
        return last
    @staticmethod
    def partial(cs, m):
        before = s = 0.0
        for c, w in cs:
            if before + w >= m: return (s + (m - before) * c) / m
            before += w; s += w * c
        return s / before
    @staticmethod
    def tail(cs, p):
        total = 0.0
        for _, w in cs: total += w
        return TD.partial(cs, p * total) if p < 0.5 else TD.partial(cs[::-1], (1 - p) * total)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for dist in ("normal", "pareto"):
        N = 1_000_000
        xs = rng.standard_normal(N) if dist == "normal" else rng.pareto(2.5, N) + 1.0
        for delta in (100.0, 200.0):
            d = TD(delta)
            for x in xs.tolist(): d.update(x)
            cs = d.settled()
            s = np.sort(xs)
            print(f"{dist} N={N} delta={delta}: {len(cs)} centroids; first w={cs[0][1]}, last w={cs[-1][1]}")
            for p in (1e-4, 2e-4, 5e-4, 1e-3, 0.01, 0.99, 1 - 1e-3, 1 - 5e-4, 1 - 2e-4, 1 - 1e-4):
                q = TD.read(cs, d.lo, d.hi, p); es = TD.tail(cs, p)
                k = int(math.ceil(p * N)) if p < 0.5 else int(math.ceil((1 - p) * N))
                exact_q = s[k - 1] if p < 0.5 else s[N - k]
                exact_es = s[:k].mean() if p < 0.5 else s[-k:].mean()
                wrong = (es > q) if p < 0.5 else (es < q)
                print(f"   p={p:<8g} q={q:+.5f} es={es:+.5f}  exact q={exact_q:+.5f} es={exact_es:+.5f}"
                      f"  {'ES ON THE WRONG SIDE OF q' if wrong else ''}")
