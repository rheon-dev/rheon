"""A port of exact.rs's grow / round / canonicalize (3d174eac1), to trace
what `add` does to a loaded list that holds a NaN or an infinite part, and
what `cmp_f64`/`value` read from a finite list that is not canonical.
`tops` is the fixed array `[0.0; MAX_PARTS + 1]` of canonicalize: an index
of 41 is the Rust panic."""
import math
MAX_PARTS = 40

def grow(p, x):
    kept = 0
    for j in range(len(p)):
        y = p[j]
        if abs(x) < abs(y):
            x, y = y, x
        hi = x + y
        lo = y - (hi - x)
        if lo != 0.0:
            p[kept] = lo
            kept += 1
        x = hi
    del p[kept:]
    if x != 0.0:
        p.append(x)

def rnd(p):
    n = len(p)
    if n == 0:
        return 0.0
    n -= 1
    hi = p[n]; lo = 0.0
    while n > 0:
        n -= 1
        x = hi; y = p[n]
        hi = x + y
        yr = hi - x
        lo = y - yr
        if lo != 0.0:
            break
    if n > 0 and ((lo < 0.0 and p[n-1] < 0.0) or (lo > 0.0 and p[n-1] > 0.0)):
        y = lo * 2.0; x = hi + y; yr = x - hi
        if y == yr:
            hi = x
    return hi

def canonicalize(p):
    if len(p) <= 1:
        return "ok"
    tops = [0.0] * (MAX_PARTS + 1)
    n = 0
    while p:
        h = rnd(p)
        grow(p, -h)
        if n >= len(tops):
            return f"PANIC: index {n} out of bounds for tops[{len(tops)}]"
        tops[n] = h
        n += 1
    p.extend(reversed(tops[:n]))
    return "ok"

def add(p, x):
    if x == 0.0:
        return "ok"
    grow(p, x)
    return canonicalize(p)

for bad in ([float("nan")], [float("inf")], [1.0, float("nan")], [float("-inf"), 5.0]):
    p = list(bad)
    print("loaded parts", bad, "-> add(1.0):", add(p, 1.0))

# A finite list that is not canonical: the value 3 held as [2.0, 1.0] (parts overlap).
p = [2.0, 1.0]
print("non-canonical [2.0, 1.0]: value() reads", p[-1], "true sum", math.fsum(p),
      "| cmp_f64(theta=2.5) reads h=1.0 < 2.5 -> Less; the exact sum 3 >= 2.5 would close a bar")
# sign check of Crossing::from_parts reads the last part only:
p = [-5.0, 1.0]
print("non-canonical [-5.0, 1.0]: signum reads last part", p[-1], "> 0, true sum", math.fsum(p), "(a negative remainder under 'sum' passes)")
