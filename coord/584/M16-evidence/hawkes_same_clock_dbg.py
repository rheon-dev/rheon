import importlib.util, sys, itertools
src = open(sys.argv[1]).read().split("\nn = reported = wild = 0")[0]
ns = {}; exec(compile(src, "h", "exec"), ns)
case = ns["case"]
pos = neg = zero = 0
for betas in ([1.0], [1.0, 5.0], [0.7, 4.0], [0.3]):
    for m_new, m_other in itertools.product((1.0, 2.0, 3.0, 3.7, 12.5, 250.0, 0.1, 7.3), (1.0, 3.0, 0.4)):
        for seed in range(5):
            lam, g = case(betas, m_new, m_other, seed)
            p = 1 + 2 * len(betas)
            d = g[(1 + len(betas)) * p + 1 + len(betas)]
            pos += d > 0; neg += d < 0; zero += d == 0
            if seed == 0 and m_other == 1.0:
                print(betas, m_new, "diag", d, "col0", g[1 + len(betas)], "row", [g[(1 + len(betas)) * p + c] for c in range(p)])
print("node 1's first diagonal entry of G: positive", pos, "negative", neg, "zero", zero)
