import numpy as np, math
from fractions import Fraction
rng = np.random.default_rng(5)
n, H = 2000, 5
e = rng.standard_normal(n)
c2 = [2*(1 - h/(H+1)) for h in range(1,H+1)]
for mean in (0.0, 1e2, 1e4, 1e6, 1e7, 1e8):
    x = mean + e
    # the online form's six sums, each exact to double (math.fsum stands for the compensated pairs)
    S = math.fsum([x[j]*x[j] for j in range(n)] + [c2[h-1]*(x[j]*x[j-h]) for h in range(1,H+1) for j in range(h,n)])
    A = math.fsum([x[j] for j in range(n)] + [c2[h-1]*x[j] for h in range(1,H+1) for j in range(h,n)])
    B = math.fsum([x[j] for j in range(n)] + [c2[h-1]*x[j-h] for h in range(1,H+1) for j in range(h,n)])
    C = math.fsum([1.0]*n + [c2[h-1] for h in range(1,H+1) for j in range(h,n)])
    m = math.fsum(x)/n
    got = S - m*(A+B) + (m*m)*C
    # the definition, exactly (rationals), about the same rounded mean m
    X = [Fraction(float(v)) for v in x]; M = Fraction(m)
    want = sum((X[j]-M)**2 for j in range(n)) + sum(Fraction(c2[h-1])*(X[j]-M)*(X[j-h]-M) for h in range(1,H+1) for j in range(h,n))
    want = float(want)
    print(f"mean {mean:8.0e}: online {got:.6f}  definition {want:.6f}  rel err {abs(got-want)/abs(want):.2e}")
