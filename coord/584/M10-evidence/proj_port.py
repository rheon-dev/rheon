"""Replica of constraint.rs's project_with / project_in_units / project_by_groups / project_group (3d174eac1),
against bisection on the multiplier in r_i = (s_min/s_i)^2 (the definition of the weighted projection)."""
import math, numpy as np
def clamp(x, lo, hi): return min(max(x, lo), hi)
def project_with(b, s, bound):
    k = len(b)
    if s is None:
        for i in range(k):
            _, _, lo, hi = bound(i); b[i] = clamp(b[i], lo, hi)
        return True
    t_hi = lambda i, bi: (bi - bound(i)[3]) / bound(i)[0]
    t_lo = lambda i, bi: (bi - bound(i)[2]) / bound(i)[0]
    breaks = []; sound = True
    for i in range(k):
        _, _, lo, hi = bound(i)
        for t, edge in ((t_hi(i, b[i]), hi), (t_lo(i, b[i]), lo)):
            if math.isfinite(t): breaks.append(t)
            else: sound &= not math.isfinite(edge)
    breaks.sort()
    def g(mu):
        acc = 0.0
        for i in range(k):
            t, a, lo, hi = bound(i); acc += a * clamp(b[i] - mu * t, lo, hi)
        return acc - s
    # partition_point(|t| g(t) > 0)
    lo_i, hi_i = 0, len(breaks)
    while lo_i < hi_i:
        mid = (lo_i + hi_i) // 2
        if g(breaks[mid]) > 0.0: lo_i = mid + 1
        else: hi_i = mid
    j = lo_i
    if j < len(breaks): t, below = breaks[j], True
    else: t, below = (breaks[-1] if breaks else 0.0), False
    num = den = 0.0
    for i in range(k):
        ti, a, lo, hi = bound(i)
        at_hi = below and t <= t_hi(i, b[i])
        at_lo = (t > t_lo(i, b[i])) if below else (t >= t_lo(i, b[i]))
        if at_hi: num += a * hi
        elif at_lo: num += a * lo
        else: num += a * b[i]; den += a * ti
    mu = (num - s) / den if den > 0.0 else t
    for i in range(k):
        ti, _, lo, hi = bound(i); b[i] = clamp(b[i] - mu * ti, lo, hi)
    return sound and math.isfinite(mu)
def on_sum(c, total):
    s = sum(c); size = abs(total) + sum(abs(x) for x in c)
    return abs(s - total) <= size * 2.0 ** -40
def project_group(v, want, lo, hi, group, r):
    t_hi = lambda i: (v[i] - hi[i]) / r(i); t_lo = lambda i: (v[i] - lo[i]) / r(i)
    breaks = sorted(t for i in group for t in (t_hi(i), t_lo(i)) if not math.isnan(t))
    g = lambda mu: sum(clamp(v[i] - mu * r(i), lo[i], hi[i]) for i in group) - want
    a, b_ = 0, len(breaks)
    while a < b_:
        mid = (a + b_) // 2
        if g(breaks[mid]) > 0.0: a = mid + 1
        else: b_ = mid
    j = a
    if j < len(breaks): t, below = breaks[j], True
    else: t, below = (breaks[-1] if breaks else 0.0), False
    num = den = 0.0; softest = None
    for i in group:
        at_hi = below and t <= t_hi(i)
        at_lo = (t > t_lo(i)) if below else (t >= t_lo(i))
        if at_hi: num += hi[i]
        elif at_lo: num += lo[i]
        else:
            num += v[i]; den += r(i)
            if softest is None or r(i) > r(softest): softest = i
    mu = (num - want) / den if den > 0.0 else t
    steps = [r(i) for i in group]
    for i, ri in zip(group, steps): v[i] = clamp(v[i] - mu * ri, lo[i], hi[i])
    order = sorted(group, key=lambda i: -r(i))
    if softest is not None:
        order.remove(softest); order.insert(0, softest)
    for p in order:
        others = sum(v[i] for i in group if i != p)
        take = want - others
        v[p] = clamp(take, lo[p], hi[p])
        if v[p] == take: break
def project_by_groups(v, total, lo, hi, scales):
    group = list(range(len(v))); want = total
    while group:
        s_min = min(scales[i] for i in group)
        r = lambda i: (s_min / scales[i]) ** 2
        soft = [i for i in group if r(i) >= 1.232595164407831e-32]; stiff = [i for i in group if not r(i) >= 1.232595164407831e-32]
        if not soft:
            for i in group: v[i] = clamp(v[i], lo[i], hi[i])
            return
        held = sum(clamp(v[i], lo[i], hi[i]) for i in stiff); rest = want - held
        low = sum(lo[i] for i in soft); high = sum(hi[i] for i in soft)
        if not stiff or (low <= rest <= high):
            project_group(v, rest, lo, hi, soft, r)
            for i in stiff: v[i] = clamp(v[i], lo[i], hi[i])
            return
        edge, pinned = (lo, low) if rest < low else (hi, high)
        for i in soft: v[i] = edge[i]
        want -= pinned; group = stiff
def project_in_units(b, lo, hi, total, scales):
    v = list(b); a = [1.0 / (s * s) for s in scales]
    sound = project_with(b, total, lambda i: (a[i], 1.0, lo[i], hi[i])) and all(x != 0 and math.isfinite(x) and abs(x) >= 2.2250738585072014e-308 for x in a)
    if total is not None and not (sound and on_sum(b, total)):
        project_by_groups(v, total, lo, hi, scales); b[:] = v
    return b
def reference(v, lo, hi, total, scales):
    s_min = min(scales); r = [(s_min / s) ** 2 for s in scales]
    f = lambda nu: sum(clamp(v[i] - nu * r[i], lo[i], hi[i]) for i in range(len(v))) - total
    a, b = -1.0, 1.0
    while f(a) < 0 and abs(a) < 1e300: a *= 2
    while f(b) > 0 and abs(b) < 1e300: b *= 2
    for _ in range(300):
        m = 0.5 * (a + b)
        if f(m) > 0: a = m
        else: b = m
    nu = 0.5 * (a + b)
    return [clamp(v[i] - nu * r[i], lo[i], hi[i]) for i in range(len(v))]
if __name__ == "__main__":
    rng = np.random.default_rng(5); worst = 0.0; worst_sum = 0.0; n = 0
    for trial in range(20000):
        k = int(rng.integers(1, 8))
        lo = [(-math.inf if rng.random() < 0.3 else float(rng.uniform(-1, 1))) for _ in range(k)]
        hi = [(math.inf if rng.random() < 0.3 else max(l, -1.0) + 2 * abs(float(rng.uniform(-1, 1)))) for l in lo]
        span = float(rng.choice([1.0, 3.0, 8.0, 30.0]))
        scales = [10 ** float(rng.uniform(-span, span)) for _ in range(k)]
        inside = [clamp(float(rng.normal()), max(l, -3), min(h, 3)) for l, h in zip(lo, hi)]
        total = sum(inside); v = [4 * float(rng.uniform(-1, 1)) for _ in range(k)]
        got = project_in_units(list(v), lo, hi, total, scales); want = reference(v, lo, hi, total, scales)
        cost = lambda c: sum(((scales[i] / min(scales)) ** 2) * (c[i] - v[i]) ** 2 for i in range(k))
        err = max(abs(g - w) / (1 + abs(w)) for g, w in zip(got, want))
        worst_sum = max(worst_sum, abs(sum(got) - total) / (1 + abs(total)))
        if err > 1e-7:
            n += 1
            if n <= 6: print("trial", trial, "span", span, "scales", [f"{s:.1e}" for s in scales], "\n  got ", got, "\n  want", want, "\n  cost got/want", cost(got), cost(want), "lo", lo, "hi", hi, "total", total, "v", v)
        worst = max(worst, err)
    print("worst rel coordinate difference", worst, "cases over 1e-7:", n, "worst sum miss", worst_sum)
