"""X1: M14's own replica (deco_tails.py: pre-row EW standardiser, n_e > 5 gate,
half-life 100, rows 1000.., 30 streams of 6000 rows), run on rows that are NOT
equicorrelated. Error is against the average pairwise correlation, deco's estimand."""
import numpy as np, importlib.util, sys, io, contextlib
spec = importlib.util.spec_from_file_location("m14", ".claude/coord/584/M14-evidence/deco_tails.py")
src = open(".claude/coord/584/M14-evidence/deco_tails.py").read().split("rng = np.random.default_rng(584)")[0]
ns = {}; exec(src, ns)
run, g_inv_table = ns["run"], ns["g_inv_table"]

def blocks(sizes, within, between):
    n = sum(sizes); C = np.full((n, n), between); i = 0
    for s, w in zip(sizes, within):
        C[i:i+s, i:i+s] = w; i += s
    np.fill_diagonal(C, 1.0); return C

rng = np.random.default_rng(5843)
hl, T, reps = 100, 6000, 30
cases = [("two blocks 5+5: 0.8 / 0.1", blocks([5, 5], [0.8, 0.8], 0.1)),
         ("equity/bond 6+4: 0.6, 0.7 / -0.3", blocks([6, 4], [0.6, 0.7], -0.3)),
         ("three sectors of 10: 0.6 / 0.2", blocks([10, 10, 10], [0.6, 0.6, 0.6], 0.2))]
print(f"{'rows':44s} {'ratio: mean err / rmse / worst':34s} {'g^-1(mean u): mean err / rmse / worst'}")
for name, C in cases:
    n = C.shape[0]; L = np.linalg.cholesky(C); avg = (C.sum() - n) / (n * (n - 1)); table = g_inv_table(n)
    for kind, nu in (("gaussian", None), ("t5", 5.0), ("t3", 3.0)):
        R, I = [], []
        for _ in range(reps):
            x = rng.standard_normal((T, n)) @ L.T
            if nu: x = x * np.sqrt(nu / rng.chisquare(nu, T))[:, None]
            r, i, _ = run(x, hl, table); R.append(r[1000:]); I.append(i[1000:])
        R, I = np.concatenate(R) - avg, np.concatenate(I) - avg
        row = lambda e: f"{e.mean():+.3f} / {np.sqrt(np.mean(e ** 2)):.3f} / {np.max(np.abs(e)):.3f}"
        print(f"{name + ', ' + kind + f' (mean corr {avg:.3f})':44s} {row(R):34s} {row(I)}")
