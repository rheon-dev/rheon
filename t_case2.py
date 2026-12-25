import math, t_ridge as T
INF = math.inf
A = [5250000000000.0, 5250000000000.0, 0.0, 5250000000000.0, 5250000000000.0, 0.0, 0.0, 0.0, 3.75]; r = [0.0, 0.0, -4.25]
for ridge in (0.0, 1e-12, 1e-6, 1e-2, 1.0, 100.0, 1e4):
    for std in (False, True):
        o = T.ridge_qp(A, r, 3, ridge, std, [-INF] * 3, [INF] * 3, 1.0, None, 'old')
        n = T.ridge_qp(A, r, 3, ridge, std, [-INF] * 3, [INF] * 3, 1.0, None, 'new')
        print('ridge', ridge, 'standardize', std, '| old', o[0], o[2][:2], [t for t in o[3].trace][:3], '| new', n[0], n[2][:2], n[3].trace[:3], '' if o[2] == n[2] else '  MOVED')
