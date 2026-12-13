"""One sigma rule. Prequential residuals of EW least squares (intercept + k features, tiny ridge),
noise sd 1. Folds compared, each read as the error scale of the row shown:
 A today: plain EW mean of e^2 from n >= p rows.
 B mean-deflated: S = EW mean of e^2/(1+V_s), V the gate statistic edf/(n_kish-edf-1), folded where V finite; sigma_t = sqrt(S (1+V_t)).
 C as B, each term weighted w/(1+V_s) (inverse of the term's scale).
 D per-row exact: S = EW mean of e^2/(1+h_s), h the row's own out-of-sample variance ratio; sigma_t = sqrt(S (1+h_t)).
Reported: sigma_t / (true rms error of that row over streams), and sd of zscore = e_t/sigma_t (pre-row sigma)."""
import numpy as np, sys
rng = np.random.default_rng(3)
def run(k, H, N, reps, rows):
    p = k + 1; lam = 1.0 if np.isinf(H) else 0.5 ** (1 / H)
    out = {v: {r: [] for r in rows} for v in "ABCD"}; zs = {v: {r: [] for r in rows} for v in "ABCD"}; e2 = {r: [] for r in rows}
    for _ in range(reps):
        X = np.c_[np.ones(N), rng.standard_normal((N, k))]; y = X @ rng.standard_normal(p) + rng.standard_normal(N)
        A = np.zeros((p, p)); G2 = np.zeros((p, p)); b = np.zeros(p); W = Q = 0.0
        S = dict.fromkeys("ABCD", 0.0); Ws = dict.fromkeys("ABCD", 0.0)
        for t in range(N):
            x = X[t]; n = W * W / Q if Q > 0 else 0.0
            ok = t >= p
            if ok:
                Ai = np.linalg.inv(A + 1e-9 * np.eye(p)); beta = Ai @ b; e = y[t] - x @ beta
                h = x @ Ai @ G2 @ Ai @ x
                V = p / (n - p - 1) if n > p + 1 else np.inf
                sig = {"A": np.sqrt(S["A"]) if Ws["A"] > 0 else np.nan,
                       "B": np.sqrt(S["B"] * (1 + V)) if Ws["B"] > 0 and np.isfinite(V) else np.nan,
                       "C": np.sqrt(S["C"] * (1 + V)) if Ws["C"] > 0 and np.isfinite(V) else np.nan,
                       "D": np.sqrt(S["D"] * (1 + h)) if Ws["D"] > 0 else np.nan}
                if t in rows:
                    e2[t].append(e * e)
                    for v in "ABCD":
                        out[v][t].append(sig[v]); zs[v][t].append(e / sig[v])
            for v in "ABCD":
                S[v], Ws[v] = S[v], lam * Ws[v]
            if ok:
                terms = {"A": (e * e, 1.0), "B": (e * e / (1 + V), 1.0) if np.isfinite(V) else None,
                         "C": (e * e / (1 + V), 1 / (1 + V)) if np.isfinite(V) else None, "D": (e * e / (1 + h), 1.0)}
                for v, tm in terms.items():
                    if tm is None: continue
                    val, a = tm; wn = Ws[v] + a; S[v] = (Ws[v] * S[v] + a * val) / wn; Ws[v] = wn
            A = lam * A + np.outer(x, x); G2 = lam * lam * G2 + np.outer(x, x); b = lam * b + x * y[t]; W = lam * W + 1; Q = lam * lam * Q + 1
    print(f"k={k} H={H} reps={reps}")
    for r in rows:
        true = np.sqrt(np.median(e2[r]) / 0.4549)  # robust scale of the row's error (median of chi2_1 = 0.4549)
        line = f"  row {r:5d} true row error scale {true:5.2f} |"
        for v in "ABCD":
            a = np.array(out[v][r]) / true; z = np.array(zs[v][r])
            zsd = (np.nanquantile(z, .75) - np.nanquantile(z, .25)) / 1.349
            line += f" {v}: med {np.nanmedian(a):5.2f} 90% {np.nanquantile(a,.9):5.2f} z-iqr-sd {zsd:4.2f} |"
        print(line)
run(10, np.inf, 1001, 400, (14, 16, 23, 30, 100, 300, 1000))
run(10, 200.0, 1001, 300, (23, 30, 100, 300, 1000))
run(30, np.inf, 1001, 150, (40, 63, 100, 300, 1000))
