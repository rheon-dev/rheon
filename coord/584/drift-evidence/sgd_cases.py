"""The 11 sgd ledger numbers, per seed, on whichever build this interpreter imports.

Run once under the main checkout's venv (polars_online 1.6.0, built 2026-11-18
19:54 from the 1.6.0 release tree; v2.0.0 is that tree renamed, no sgd change)
and once under slot 2's (rheon at cc-D, the Rust of head 03d2579e9). Writes
<tag>-<part>.json: every seed's value, so the two builds are compared seed by
seed, not by the worst seed alone.

The designs are transcribed from tests/convergence.py, tests/test_convergence.py
and tests/test_learning_rate.py at cc-D.
"""
import json, sys, warnings
import numpy as np
import polars as pl
import statsmodels.api as sm

try:
    from rheon import polars as rp
    TAG = "new"
except ImportError:
    import polars_online as rp
    TAG = "old"

warnings.simplefilter("ignore")
INF = float("inf")
OUT = sys.argv[1]
PARTS = sys.argv[2].split(",")
FEATURES = ["x0", "x1"]
TRUTH = np.array([1.0, 2.0, -1.0])
NOISE = 0.5

def cv_noise(rng, n, kind):
    return rng.standard_normal(n) if kind == "normal" else rng.laplace(size=n)

def linear(n, seed, kind="normal", level=0.0, coef=TRUTH, scale=NOISE):
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal(n)
    x1 = 0.5 * x0 + np.sqrt(0.75) * rng.standard_normal(n)
    y = level + coef[0] + coef[1] * x0 + coef[2] * x1 + scale * cv_noise(rng, n, kind)
    return pl.DataFrame({"x0": x0, "x1": x1, "y": y}), coef + np.array([level, 0.0, 0.0])

def design(frame):
    return np.column_stack([np.ones(frame.height), frame.select(FEATURES).to_numpy()])

def decay_weights(n, h):
    return np.ones(n) if np.isinf(h) else 0.5 ** ((n - 1 - np.arange(n)) / h)

def fit(spec, frame, cuts):
    bank = rp.ModelBank([spec]); out = {}; start = 0
    for cut in sorted(cuts):
        bank.fit_predict(frame.slice(start, cut - start)); start = cut
        out[cut] = np.array(bank.coef("m")["coef"].to_list(), dtype=float)
    return out

def gap(a, b):
    return float(np.max(np.abs(a - b)))

def save(part, obj):
    with open(f"{OUT}/{TAG}-{part}.json", "w") as f:
        json.dump(obj, f)
    print(TAG, part, "written", flush=True)

# --- convergence.sgd_squared.wild_inf_at_{2000,8000}: the first three targets 1e4 off -------
def wild(cuts=(2000, 8000), part="wild"):
    cuts = list(cuts)
    spec = rp.spec.sgd("m", targets=["y"], features=FEATURES, half_life=INF, loss="squared",
                       schedule="inv_scaling", power=1.0, learning_rate=2.0)
    res = {str(c): {"to_ols": [], "to_truth": [], "ols_to_truth": [], "clean_to_ols": [], "coef": [], "ols": []} for c in cuts}
    for seed in range(50):
        frame, truth = linear(cuts[-1], seed)
        y = frame["y"].to_numpy().copy(); y[:3] += 1e4
        hard_frame = frame.with_columns(y=pl.Series(y))
        hard, easy = fit(spec, hard_frame, cuts), fit(spec, frame, cuts)
        X = design(frame); yc = frame["y"].to_numpy()
        for c in cuts:
            o = np.linalg.lstsq(X[:c], y[:c], rcond=None)[0]
            oc = np.linalg.lstsq(X[:c], yc[:c], rcond=None)[0]
            r = res[str(c)]
            r["to_ols"].append(gap(hard[c], o)); r["to_truth"].append(gap(hard[c], truth))
            r["ols_to_truth"].append(gap(o, truth)); r["clean_to_ols"].append(gap(easy[c], oc))
            r["coef"].append(hard[c].tolist()); r["ols"].append(o.tolist())
    save(part, res)

# --- convergence.sgd_quantile.break_level_at_12 ------------------------------------------------
def brk(KS=(0, 1, 2, 4, 6, 8, 12), part="break_level"):
    H, AT, KS = 200.0, 4000, list(KS)
    cuts = [AT + int(round(k * H)) for k in KS]
    spec = rp.spec.sgd("m", targets=["y"], features=FEATURES, half_life=H, loss="quantile",
                       quantile=0.5, schedule="inv_scaling", power=1.0, learning_rate=2.0)
    res = {str(k): {"to_oracle": [], "to_truth": []} for k in KS}
    for seed in range(50):
        near, _ = linear(AT, seed, kind="laplace")
        far_coef = TRUTH + np.array([10 * NOISE, 0, 0])
        far, far_truth = linear(cuts[-1] - AT, seed + 50_000, kind="laplace", coef=far_coef)
        frame = pl.concat([near, far])
        path = fit(spec, frame, cuts)
        X = design(frame); y = frame["y"].to_numpy()
        for k, c in zip(KS, cuts):
            v = decay_weights(c, H)
            o = np.asarray(sm.QuantReg(v * y[:c], v[:, None] * X[:c]).fit(q=0.5, max_iter=5000, p_tol=1e-10).params)
            res[str(k)]["to_oracle"].append(gap(path[c], o)); res[str(k)]["to_truth"].append(gap(path[c], far_truth))
    save(part, res)

# --- learning_rate.schedules.sgd_quantile_0p9_inv_scaling ---------------------------------------
K = 5
LF = [f"x{j}" for j in range(K)]
BETA = np.array([1.5, -2.0, 0.5, 0.0, 1.0]); SCALE = np.array([1.0, 2.0, 0.5, 1.0, 3.0]); SHIFT = np.array([0.0, 1.0, -1.0, 2.0, 0.0])

def lr_stream(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, K)) * SCALE + SHIFT
    return x, 0.3 + x @ BETA + rng.standard_normal(n)

def lframe(x, y, names):
    return pl.DataFrame({**{f: x[:, j] for j, f in enumerate(names)}, "y": y})

def coefficients(spec, x, y, marks):
    bank = rp.ModelBank([spec]); df = lframe(x, y, spec["features"]); out = []; prev = 0
    for m in marks:
        bank.fit(df.slice(prev, m - prev)); prev = m
        out.append(bank.coef()["coef"].to_numpy())
    return out

def check(c, x, y, tau):
    r = y - (c[0] + x @ c[1:])
    return float(np.mean(np.maximum(tau * r, (tau - 1.0) * r)))

def q09(tau=0.9, part="q09"):
    marks = [1000, 10000, 100000]
    spec = rp.spec.sgd("m", targets=["y"], features=LF, half_life=INF, loss="quantile", quantile=tau,
                       learning_rate=0.5, schedule="inv_scaling")
    res = {str(m): {"excess": [], "coef": [], "opt": []} for m in marks}
    for seed in range(50):
        x, y = lr_stream(seed, marks[-1])
        cs = coefficients(spec, x, y, marks)
        for m, c in zip(marks, cs):
            opt = np.asarray(sm.QuantReg(y[:m], sm.add_constant(x[:m])).fit(q=tau, max_iter=5000, p_tol=1e-10).params)
            res[str(m)]["excess"].append(check(c, x[:m], y[:m], tau) - check(opt, x[:m], y[:m], tau))
            res[str(m)]["coef"].append(np.asarray(c, float).tolist()); res[str(m)]["opt"].append(opt.tolist())
    save(part, res)

# --- learning_rate.libsvm_passes.abalone_sgd_inv_scaling ------------------------------------------
def abalone():
    text = open("/Users/hgilde/dev/polars-online/.cache/benchmarks/libsvm-regression-abalone").read()
    rows = [l.split() for l in text.splitlines() if l.strip()]
    y = np.array([float(r[0]) for r in rows]); x = np.zeros((len(rows), 8))
    for i, r in enumerate(rows):
        for item in r[1:]:
            j, v = item.split(":"); x[i, int(j) - 1] = float(v)
    names = [f"x{j}" for j in range(8)]
    A = np.column_stack([np.ones(len(y)), x])
    opt = np.linalg.lstsq(A, y, rcond=None)[0]
    best = float(np.mean((y - A @ opt) ** 2))
    epochs = 16
    out = {"best": best, "opt": opt.tolist(), "n": len(y)}
    for label, kw in (("inv_scaling", dict(learning_rate=0.5, schedule="inv_scaling")),
                      ("adagrad", dict(learning_rate=0.5, schedule="adagrad"))):
        spec = rp.spec.sgd("m", targets=["y"], features=names, half_life=INF, **kw)
        ex, coefs = [], []
        for s in range(10):
            order = np.random.default_rng(s).permutation(len(y))
            bank = rp.ModelBank([spec]); df = lframe(x[order], y[order], names); e = []; cc = []
            for _ in range(epochs):
                bank.fit(df); c = bank.coef()["coef"].to_numpy()
                e.append(float(np.mean((y - A @ c) ** 2)) - best); cc.append(np.asarray(c, float).tolist())
            ex.append(e); coefs.append(cc)
        out[label] = {"excess": ex, "coef": coefs}
    save("abalone", out)

for p in PARTS:
    {"wild": wild, "wild128k": lambda: wild((2000, 8000, 32000, 128000), "wild128k"), "break": brk, "break48": lambda: brk((0, 1, 2, 4, 6, 8, 12, 24, 48), "break_level48"), "q09": q09, "abalone": abalone,
     "q05": lambda: q09(0.5, "q05")}[p]()
