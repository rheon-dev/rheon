"""Reproductions for the review of the bounded solver (PLAN 967).

    OMP_NUM_THREADS=1 python repro.py

`new` is qp.rs at bebc0ebd5, `old` is qp.rs at 4ea9419cb (the same file as v2.2.0),
both compiled by path into libqpharness.dylib (harness/). The exact figures are
rationals (oracle.py): `miss` is (|a'x - rhs| / its terms, the gradient's miss in
units of its own terms, the excursion from the box).
"""
import math

import numpy as np

import oracle as O

INF = math.inf


def show(tag, r):
    print(f"   {tag}: {r[0]:9s} x = {np.asarray(r[1]).tolist()}  iterations {r[2]}")


print("R1. A marginal ray ends the solve at its start: features 1 and 2 are one column,")
print("    coef_max on feature 0 only (never active), ridge 0, no sum, cold start.")
A = [1, 0.5, 0.5, 0.5, 1, 1, 0.5, 1, 1]
for r in (1e4, 1e5, 1e6, 1e7):
    rhs = [r, 1.0, 1.0]
    lo, hi = [-INF] * 3, [2 * r, INF, INF]
    print(f"  rhs = [{r:g}, 1, 1]")
    for std in (False, True):
        n = O.ridge_qp(O.NEW, A, rhs, 0.0, std, lo, hi, None)
        o = O.ridge_qp(O.OLD, A, rhs, 0.0, std, lo, hi, None)
        show(f"new standardize={std}", n)
        show(f"old standardize={std}", o)
        if o[0] == "Converged":
            print("      old's exact miss", O.miss(A, rhs, lo, hi, None, o[1]))

print()
print("R2. coef_sum = 0, coef_min = [-1, -2], coef_max = [0, 1]: the exact optimum is [0, 0]")
A, rhs = [2.0, 3.0, 3.0, 5.0], [3.0, -3.0]
lo, hi = [-1.0, -2.0], [0.0, 1.0]
print("   exact", [float(v) for v in O.exact_optimum(A, rhs, lo, hi, ([1.0, 1.0], 0.0))[0]])
for warm in (None, [-0.25, 0.25]):
    show(f"new warm={warm}", O.ridge_qp(O.NEW, A, rhs, 0.0, False, lo, hi, 0.0, warm))
    show(f"old warm={warm}", O.ridge_qp(O.OLD, A, rhs, 0.0, False, lo, hi, 0.0, warm))

print()
print("R3. The same problem with its columns in other units (each scaled by a power of 4, exact):")
h = np.array([0.1984159621607717, 0.08614147859622728, 0.19841596212902887, 0.08614147859622728, 0.1570974685806804,
              0.08614147858244628, 0.19841596212902887, 0.08614147858244628, 0.19841596209728607]).reshape(3, 3)
c = np.array([0.07565128753382014, 0.23023627401096103, 0.07565128752171735])
lo = np.array([-0.9124368594504321, -INF, -INF])
hi = np.array([INF, 0.7232460644468054, INF])
total = -0.07519965315973837
x0 = np.array([0.8317859659860078, -0.3284483643806937, -0.5785372547650525])
s = 4.0 ** np.array([8.0, 28.0, -26.0])
for which, name in ((O.NEW, "new"), (O.OLD, "old")):
    b = O.solve_qp(which, h, c, lo, hi, (np.ones(3), total), x0)
    t = O.solve_qp(which, h * np.outer(s, s), c * s, lo / s, hi / s, (s.copy(), total), x0 / s)
    show(f"{name}, as given ", b)
    show(f"{name}, rescaled ", (t[0], t[1] * s, t[2]))
    if t[0] != "Failed":
        print(f"      sum of the rescaled answer {float(np.sum(t[1] * s)):.6f}, asked {total:.6f}")

print()
print("R4. A warm start on a vertex is called converged where the two moments agree to 1e-11:")
H = [1.0, 0.0, 0.0, 1.0]
for r in (2e10, 1e11, 1e13):
    cc = [r + 0.3, r - 0.3]
    ex = O.exact_optimum(H, cc, [0, 0], [1, 1], ([1.0, 1.0], 1.0))
    print(f"  rhs = [{r:g} + 0.3, {r:g} - 0.3], box [0, 1], sum 1; exact {[float(v) for v in ex[0]]}")
    for warm in (None, [1.0, 0.0], [0.0, 1.0]):
        show(f"new warm={warm}", O.ridge_qp(O.NEW, H, cc, 0.0, False, [0, 0], [1, 1], 1.0, warm))
        show(f"old warm={warm}", O.ridge_qp(O.OLD, H, cc, 0.0, False, [0, 0], [1, 1], 1.0, warm))
