"""One discount step of ``kalman`` under unequal ``coef_half_life``s, from its
definition, in as many digits as the gap needs.

With ``f_i = 2^(d / 2h_i)`` for the slots of a finite half-life ``h_i``, and
``phi_i`` for those of an infinite one (``F`` and ``I`` below)::

    A = f P_FF f = Q L Q'
    l' = l  where l <= cap,  else min(l, max(cap, q' P_FF q))
    T = diag(phi_I) on I,  Q diag(sqrt(l' / l)) Q' f on F
    P <- T P T'

mpmath's symmetric eigensolver is absolute in the largest eigenvalue, as any
is, so the digits cover the whole spread of ``A``'s entries and 60 beyond it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from mpmath import eigsy, matrix, mp, mpf, sqrt


def digits(h: Sequence[float], d: float, smallest: float) -> int:
    """Enough for ``A``'s largest entry beside its smallest eigenvalue."""
    most = max((d / x for x in h if math.isfinite(x)), default=0.0)
    return int(0.302 * most - 2 * math.log10(min(smallest, 1.0))) + 60


def step(
    p: Sequence[Sequence[float]],
    h: Sequence[float],
    phi: Sequence[float],
    d: float,
    cap: float,
) -> list[list[float]]:
    """``P`` after a gap ``d``, rounded once to doubles."""
    k = len(h)
    with mp.workdps(digits(h, d, min(p[i][i] for i in range(k)))):
        fin = [i for i in range(k) if math.isfinite(h[i])]
        whole = matrix(k, k)
        for i in range(k):
            for j in range(k):
                whole[i, j] = (mpf(float(p[i][j])) + mpf(float(p[j][i]))) / 2
        f = [mpf(2) ** (mpf(d) / (2 * mpf(h[i]))) for i in fin]
        n = len(fin)
        a = matrix(n, n)
        for i in range(n):
            for j in range(n):
                a[i, j] = f[i] * whole[fin[i], fin[j]] * f[j]
        values, q = eigsy(a)
        t = matrix(k, k)
        for i in range(k):
            if i not in fin:
                t[i, i] = mpf(phi[i])
        for m in range(n):
            lam = values[m]
            if lam <= 0:
                continue
            held = sum(
                q[i, m] * whole[fin[i], fin[j]] * q[j, m] for i in range(n) for j in range(n)
            )
            new = lam if lam <= cap else min(lam, max(mpf(cap), held))
            s = sqrt(new / lam)
            for i in range(n):
                for j in range(n):
                    t[fin[i], fin[j]] += q[i, m] * s * q[j, m] * f[j]
        out = t * whole * t.T
        return [[float(out[i, j]) for j in range(k)] for i in range(k)]
