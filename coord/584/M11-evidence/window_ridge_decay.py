# ew_class 'full', window of 6 rows, with decay: the ridge a windowed model reads
# (s*W/W_R, ewcov.rs window_precision_scale) against a fresh model on the window's rows.
# s*W in sum form is lam^(rows since the class's first row): of the whole stream for the
# windowed model, of the window for the fresh one (commit_scalars: s=1 at the class's first
# row, s*=a on its rows; decay() leaves s and multiplies W by lam).
import numpy as np
def post(rows, labels, lam, prior, sW, probe):
    T = len(rows); ell = []
    w = lam ** (T - 1 - np.arange(T))
    Ws = [w[labels == c].sum() for c in (0, 1)]
    for c in (0, 1):
        X, wc = rows[labels == c], w[labels == c]
        m = (wc[:, None] * X).sum(0) / wc.sum(); D = X - m
        C = (wc[:, None, None] * D[:, :, None] * D[:, None, :]).sum(0) / wc.sum()
        M = C + prior * sW[c] / wc.sum() * np.eye(2)
        d = probe - m
        ell.append(np.log(Ws[c] / sum(Ws)) - 0.5 * np.linalg.slogdet(M)[1] - 0.5 * d @ np.linalg.solve(M, d))
    e = np.exp(np.array(ell) - max(ell)); return e / e.sum(), [prior * sW[c] / Ws[c] for c in (0, 1)]
rng = np.random.default_rng(11)
n, width, prior = 400, 6, 1.0
labels = np.arange(n) % 2
rows = np.column_stack([np.where(labels == 0, -0.5, 0.5) + 0.3 * rng.uniform(-1, 1, n), 0.4 * rng.uniform(-1, 1, n)])
probe = np.array([0.1, 0.05])
for hl in (np.inf, 200.0, 50.0, 10.0):
    lam = 0.5 ** (1 / hl)
    R, L = rows[-width:], labels[-width:]
    first_in_window = [np.flatnonzero(L == c)[0] for c in (0, 1)]
    sW_fresh = [lam ** (width - 1 - first_in_window[c]) for c in (0, 1)]
    sW_stream = [lam ** (n - 1 - c) for c in (0, 1)]        # class c first seen at row c
    pf, rf = post(R, L, lam, prior, sW_fresh, probe)
    pw, rw = post(R, L, lam, prior, sW_stream, probe)
    print(f"half_life {hl}: fresh p={pf.round(4)} ridge={np.round(rf,4)} | windowed p={pw.round(4)} ridge={np.array(rw)}")
