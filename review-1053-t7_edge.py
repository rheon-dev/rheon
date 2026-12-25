"""A multiplier of exactly 0 at a moderate distance: y on two limits' planes,
x = y + t M^-1 a_j, so limit k is met with no multiplier. D from 1e-3 to 1e2 se."""
import sys, math, time, pickle
import numpy as np
from gen import *
N = int(sys.argv[1]); rng = np.random.default_rng(int(sys.argv[2]))
def minv_at(m, n, v):
    l = cholesky(m, n); return backward(l, n, forward(l, n, v))
tried = 0; bins = {}; keep = []; t0 = time.time(); worst = {}
while tried < N:
    s, x0, m, u, tag = garch_problem(rng)
    n = s.n
    if n > 6 or not is_pd(m, n): continue
    r = s.rows(); j, k = (int(v) for v in rng.choice(r, size=2, replace=False))
    eye = metric(rng, np.array(u), 0.0)  # a well-conditioned metric in the same units, to find a point on both planes
    inner = s.project_exact(x0, eye, "new")
    if inner is None: continue
    got = s.kkt_new([], inner, eye)
    # the point of planes j and k nearest to a feasible point
    kq, q = s._system([j, k], eye); rhs = [0.0] * q; rhs[n] = -s.slack(j, inner); rhs[n + 1] = -s.slack(k, inner)
    sol = lu_solve_refined(kq, q, rhs)
    if sol is None: continue
    y = [a + d for a, d in zip(inner, sol[:n])]
    if not s.holds(y, 1e-13): continue
    aj = s.row(j); step = minv_at(m, n, [-v for v in aj])  # outward: against the normal
    norm = math.sqrt(sum(aj[i] * -step[i] for i in range(n)))  # sqrt(a M^-1 a): the plane's distance per unit t
    if not (norm > 0 and math.isfinite(norm)): continue
    D = 10.0 ** rng.uniform(-3, 2); t = D / norm
    x = [yi + t * si for yi, si in zip(y, step)]
    if s.holds(x, 1e-15): continue
    tried += 1; logc = float(tag.split("cond1e")[1].split()[0]); b = int(logc) // 2 * 2
    bins.setdefault(b, [0, 0, 0, 0.0]); bins[b][0] += 1
    z = s.project_exact(x, m, "new")
    if z is None:
        bins[b][1] += 1; keep.append((tag + f" D~{D:.1e} j{j} k{k}", x, m, s.a, s.b, s.n)); continue
    ex = Exact(s.a, s.b, n, m, x); g = ex.minimizer([active_hint(s, z), [j], [j, k]])
    e = math.sqrt(float(ex.dist2(z, g[0]))); De = math.sqrt(float(ex.dist2(x, g[0])))
    if e > 1e-6 * max(1.0, De): bins[b][2] += 1
    bins[b][3] = max(bins[b][3], e)
print("cond bin: [tried, none, wrong>1e-6, worst err se]"); 
for b in sorted(bins): print("  1e%d-1e%d" % (b, b + 2), bins[b])
print("time %.0f" % (time.time() - t0))
pickle.dump(keep, open("none_edge.pkl", "wb"))
for kcase in keep[:12]: print("  none:", kcase[0])
