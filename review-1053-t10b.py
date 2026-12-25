import pickle, math
from gen import *
cases = pickle.load(open("none_edge.pkl", "rb"))
pick = [c for c in cases if c[5] == 3 and "garch q0" in c[0]]
for tag, x, m, a, b, n in pick[:6]:
    s = HalfSpaces(a, b, n); ex = Exact(a, b, n, m, x); ystar, lam, S = ex.minimizer(); D = math.sqrt(float(ex.dist2(x, ystar)))
    print("==", tag); print("  b =", b); print("  x =", x); print("  m =", m)
    print("  exact minimizer", [float(v) for v in ystar], "active", S, "multipliers", [float(l) for l in lam], "D = %.4g se" % D)
    print("  slack of every limit at the minimizer:", [float(ex.slack(i, ystar)) for i in range(len(b))])
    for T in ([S[0]] if len(S) == 1 else [list(S)]) + [[i for i in range(len(b)) if abs(float(ex.slack(i, ystar))) < 1e-18]]:
        T = list(T) if not isinstance(T, int) else [T]
        kq, q = s._system(T, m); rhs = [0.0] * q
        for c, row in enumerate(T): rhs[n + c] = -s.slack(row, x)
        sol = lu_solve_refined(kq, q, rhs); y = [xi + di for xi, di in zip(x, sol[:n])]
        br = []
        for i in range(len(b)):
            size = sum(abs(s.a[i * n + j]) * (abs(y[j]) + abs(x[j])) for j in range(n)) + abs(s.b[i]); br.append("%.1e" % (s.slack(i, y) / size))
        print("  set", T, "-> slack/size per limit", br, "multipliers", ["%.2e" % l for l in sol[n:]], "err %.1e se" % math.sqrt(float(ex.dist2(y, ystar))))
    print("  new exact:", s.project_exact(x, m, "new"), "| old exact:", s.project_exact(x, m, "old"))
    for name, stop, kk in (("2.2.0", "rest", "old"), ("1053", "rest", "new"), ("1053+1027", "kkt", "new")):
        info = {}; yy = in_metric(s, x, m, stop, kk, info); print("  caller", name, info, yy, "err %.2e se" % math.sqrt(float(ex.dist2(yy, ystar))))
