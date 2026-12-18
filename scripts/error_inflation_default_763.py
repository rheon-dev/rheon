"""PLAN 783: measure the two doubts on 763's sqrt(2) default for
`max_error_inflation` on `rls` and `kalman`.

Each case is run twice: today's default (`max_error_inflation` unset, which is
inf for rls and kalman) and the proposed default (sqrt(2)).  Both runs keep
the default `min_weight` (753's Kish floor).  A row the gate adds to the
withheld set is a row null under sqrt(2) and served today; its ungated
prediction is today's.

Synthetic streams carry their true mean, so for every row the realized
estimation error over the noise, (pred - mu)^2 / sigma^2, is known: the
oracle the gate's ratio, error_inflation^2 - 1, claims to bound.

The realistic stream is ten days of BTCUSDT one-minute bars from the
public dump that ``tests/data.py`` downloads and caches under ``.cache/``
(run the test suite once, or ``tests.data.public_intraday()``, to fetch it).

    uv run python scripts/error_inflation_default_763.py [synthetic] [precision] [btc]
"""

from __future__ import annotations

import glob
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl

from rheon import polars as rp

warnings.filterwarnings("ignore")
SQ2 = math.sqrt(2.0)


def fit(kind, df, k, *, gate, weight="w", **kw):
    feats = [f"x{i}" for i in range(k)]
    kw.setdefault("gap_cap", 1e12)
    if gate is not None:
        kw["max_error_inflation"] = gate
    mk = rp.spec.rls if kind == "rls" else rp.spec.kalman
    spec = mk(
        "m",
        targets=["y"],
        features=feats,
        clock="t",
        weight=weight,
        emit_error_inflation=True,
        **kw,
    )
    return rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()


def synth(
    seed, n, k, *, w_scale=1.0, uneven=False, drift=0.0, gap_at=None, gap=0.0, precision=False
):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, k))
    beta0 = np.linspace(1.0, -1.0, k)
    if drift > 0:
        beta = beta0 + np.cumsum(rng.standard_normal((n, k)) * drift, axis=0)
    else:
        beta = np.broadcast_to(beta0, (n, k))
    mu = 0.5 + np.einsum("ij,ij->i", x, beta)
    sigma = 1.0
    e = rng.standard_normal(n)
    w = rng.lognormal(0.0, 1.0, n) if uneven else np.ones(n)
    if precision:
        # Weights as precision (kalman's reading): a row of weight w has noise
        # variance sigma^2 / w; sigma is returned per row so the oracle reads
        # each row against its own noise.
        sigma = 1.0 / np.sqrt(w)
    y = mu + sigma * e
    t = np.arange(n, dtype=float)
    if gap_at is not None:
        t[gap_at:] += gap
    d = {f"x{i}": x[:, i] for i in range(k)}
    d.update(y=y, t=t, w=w * w_scale)
    return pl.DataFrame(d), mu, sigma


def compare(kind, df, k, mu=None, sigma=None, late_from=None, gap_at=None, **kw):
    t0 = time.perf_counter()
    a = fit(kind, df, k, gate=None, **kw)
    ta = time.perf_counter() - t0
    t0 = time.perf_counter()
    b = fit(kind, df, k, gate=SQ2, **kw)
    tb = time.perf_counter() - t0
    pa = a["pred_y"].to_numpy()
    pb = b["pred_y"].to_numpy()
    infl = a["error_inflation_y"].to_numpy()
    na, nb = np.isnan(pa), np.isnan(pb)
    extra = nb & ~na
    idx = np.flatnonzero(extra)
    n = len(pa)
    late_from = n // 3 if late_from is None else late_from
    r = {
        "today": int(na.sum()),
        "gate": int(nb.sum()),
        "extra": int(extra.sum()),
        "extra_late": int(extra[late_from:].sum()),
        "last_extra": int(idx[-1]) if len(idx) else -1,
        "t_today": ta,
        "t_gate": tb,
    }
    if gap_at is not None:
        r["extra_after_gap"] = int(extra[gap_at:].sum())
        r["today_after_gap"] = int(na[gap_at:].sum())
    if mu is not None:
        e = (pa - mu) ** 2 / sigma**2
        served = ~na
        h = infl**2 - 1.0
        ok = served & np.isfinite(h)
        # Oracle: the realized estimation error over the noise against the
        # gate's claim, on the rows the gate withholds and the ones it serves.
        r["oracle_extra"] = float(np.mean(e[extra])) if extra.any() else float("nan")
        r["claim_extra"] = float(np.mean(h[extra])) if extra.any() else float("nan")
        kept = ok & ~nb
        r["oracle_kept"] = float(np.mean(e[kept]))
        r["claim_kept"] = float(np.mean(h[kept]))
        late = np.zeros(n, bool)
        late[late_from:] = True
        r["oracle_late"] = float(np.mean(e[ok & late]))
        r["claim_late"] = float(np.mean(h[ok & late]))
    return r


def fmt(r):
    keys = [
        "today",
        "gate",
        "extra",
        "extra_late",
        "last_extra",
        "extra_after_gap",
        "today_after_gap",
        "oracle_extra",
        "claim_extra",
        "oracle_kept",
        "claim_kept",
        "oracle_late",
        "claim_late",
    ]
    out = []
    for key in keys:
        if key in r:
            v = r[key]
            out.append(f"{key}={v:.3g}" if isinstance(v, float) else f"{key}={v}")
    return " ".join(out)


def mean_runs(rs):
    out = {}
    for key in rs[0]:
        vals = [x[key] for x in rs]
        if key == "last_extra":
            out[key] = max(vals)
        elif isinstance(vals[0], int):
            out[key] = sum(vals) / len(vals)
        else:
            vals = [v for v in vals if not math.isnan(v)]
            out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


SEEDS = range(5)
N = 3000


def run_synth(label, kind, k, data_kw, fit_kw, gap_at=None):
    rs = []
    for s in SEEDS:
        df, mu, sigma = synth(s, N, k, gap_at=gap_at, **data_kw)
        rs.append(compare(kind, df, k, mu, sigma, gap_at=gap_at, **fit_kw))
    m = mean_runs(rs)
    print(f"{label:<58} {fmt(m)}", flush=True)
    return m


def section(title):
    print(f"\n== {title}", flush=True)


def synthetic():
    k = 5
    section(f"Doubt 1, weight scale (synthetic, k={k}, n={N}, 5 seeds, means; stationary truth)")
    for kind, fkw in [
        ("rls", dict(half_life=float("inf"))),
        ("rls", dict(half_life=50.0)),
        ("kalman", dict(half_life=50.0, coef_half_life=float("inf"))),
        ("kalman", dict(half_life=50.0, coef_half_life=200.0)),
        ("kalman", dict(half_life=50.0, coef_half_life=50.0)),
        ("kalman", dict(half_life=50.0, q=[1e-4] * (k + 1))),
    ]:
        for uneven in (False, True):
            for ws in (1.0, 1e-3, 1e3):
                lab = f"{kind} {fkw} {'uneven' if uneven else 'unit'} x{ws:g}"
                run_synth(lab, kind, k, dict(w_scale=ws, uneven=uneven), fkw)

    section(f"Doubt 2, process noise: steady-state withholding (synthetic, n={N})")
    for kk in (5, 10, 20):
        for chl in (500.0, 50.0, 20.0, 10.0, 5.0):
            lab = f"kalman k={kk} coef_half_life={chl:g} stationary"
            run_synth(lab, "kalman", kk, {}, dict(half_life=50.0, coef_half_life=chl))
    for kk in (5, 10):
        for chl, dr in ((200.0, 0.005), (50.0, 0.02), (10.0, 0.1)):
            lab = f"kalman k={kk} coef_half_life={chl:g} drift sd {dr:g}/row"
            run_synth(lab, "kalman", kk, dict(drift=dr), dict(half_life=50.0, coef_half_life=chl))
    for kk in (5, 10):
        for q in (1e-4, 1e-3, 1e-2):
            lab = f"kalman k={kk} q={q:g} stationary"
            run_synth(lab, "kalman", kk, {}, dict(half_life=50.0, q=[q] * (kk + 1)))

    section(f"Uneven weights read as precision: noise var 1/w (synthetic, k={k}, n={N})")
    for chl in (float("inf"), 200.0, 50.0, 20.0):
        for ws in (1.0, 1e-3, 1e3):
            lab = f"kalman coef_half_life={chl:g} precision-weights x{ws:g}"
            run_synth(
                lab,
                "kalman",
                k,
                dict(uneven=True, precision=True, w_scale=ws),
                dict(half_life=50.0, coef_half_life=chl),
            )

    section(f"Gap: clock jump of 1000 at row 1500 (synthetic, k={k}, n={N})")
    for kind, fkw in [
        ("rls", dict(half_life=50.0)),
        ("rls", dict(half_life=50.0, gap_cap=10.0)),
        ("kalman", dict(half_life=50.0, coef_half_life=200.0)),
        ("kalman", dict(half_life=50.0, coef_half_life=50.0)),
        ("kalman", dict(half_life=50.0, coef_half_life=50.0, gap_cap=10.0)),
    ]:
        for uneven in (False, True):
            lab = f"{kind} {fkw} {'uneven' if uneven else 'unit'} gap"
            run_synth(lab, kind, k, dict(gap=1000.0, uneven=uneven), fkw, gap_at=1500)


def btc():
    cache = Path(__file__).resolve().parent.parent / ".cache"
    files = sorted(glob.glob(str(cache / "BTCUSDT-1m-2024-01-*.parquet")))
    if not files:
        print("no BTCUSDT cache; skipped")
        return
    raw = pl.concat([pl.read_parquet(f) for f in files]).sort("t")
    lr = (pl.col("close").log().diff() * 1e4).alias("r")
    d = raw.with_columns(lr).with_columns(
        rng=((pl.col("high") / pl.col("low")).log() * 1e4),
        lv=pl.col("volume").log(),
    )
    feats = {
        "x0": pl.col("r"),
        "x1": pl.col("r").shift(1),
        "x2": pl.col("r").shift(2),
        "x3": pl.col("r").shift(3),
        "x4": pl.col("rng"),
        "x5": pl.col("lv") - pl.col("lv").shift(1),
        "x6": pl.col("lv") - pl.col("lv").rolling_mean(60),
        "x7": pl.col("r").rolling_sum(15),
    }
    d = d.with_columns(**feats, y=pl.col("r").shift(-1), t=(pl.col("t") - pl.col("t").min()) / 60.0)
    d = d.drop_nulls(["x0", "x1", "x2", "x3", "x5", "x6", "x7", "y"])
    # Uneven weights: the minute's volume over its daily mean (realistic,
    # heavy-tailed).
    d = d.with_columns(wv=pl.col("volume") / pl.col("volume").mean())
    n = d.height
    gap_at = n // 2
    # A real clock gap: six hours of rows removed at the middle.
    dg = pl.concat([d[:gap_at], d[gap_at + 360 :]])
    k = 8
    days = len(files)
    section(f"Realistic: BTCUSDT 1m, {days} days, n={n}, k={k}, target next-minute return (bp)")
    cases = [
        ("rls", dict(half_life=float("inf"))),
        ("rls", dict(half_life=1440.0)),
        ("rls", dict(half_life=60.0)),
        ("kalman", dict(half_life=1440.0, coef_half_life=float("inf"))),
        ("kalman", dict(half_life=1440.0, coef_half_life=10080.0)),
        ("kalman", dict(half_life=1440.0, coef_half_life=1440.0)),
        ("kalman", dict(half_life=1440.0, coef_half_life=60.0)),
        ("kalman", dict(half_life=1440.0, coef_half_life=15.0)),
    ]
    for kind, fkw in cases:
        for wcol, ws in (("one", 1.0), ("wv", 1.0), ("wv", 1e-3), ("wv", 1e3)):
            df = d.with_columns(w=(pl.col(wcol) * ws) if wcol != "one" else pl.lit(1.0))
            r = compare(kind, df, k, late_from=n // 3, **fkw)
            # Realized: today's out-of-sample squared residual on the rows the
            # gate adds, over the same on the rows it serves, late in the run.
            a = fit(kind, df, k, gate=None, **fkw)
            b = fit(kind, df, k, gate=SQ2, **fkw)
            ra = a["resid_y"].to_numpy()
            extra = np.isnan(b["pred_y"].to_numpy()) & ~np.isnan(a["pred_y"].to_numpy())
            served = ~np.isnan(b["pred_y"].to_numpy())
            late = np.arange(n) >= n // 3
            num = np.mean(ra[extra & late] ** 2) if (extra & late).any() else float("nan")
            den = np.mean(ra[served & late] ** 2)
            lab = f"{kind} {fkw} w={wcol}x{ws:g}"
            print(
                f"{lab:<70} {fmt(r)} mse_extra/mse_served(late)={num / den:.3g} "
                f"t_today={r['t_today']:.3f}s t_gate={r['t_gate']:.3f}s",
                flush=True,
            )
    section("Realistic with a 6-hour clock gap at the middle")
    for kind, fkw in cases[1:2] + cases[4:7]:
        for wcol in ("one", "wv"):
            df = dg.with_columns(w=pl.col(wcol) if wcol != "one" else pl.lit(1.0))
            r = compare(kind, df, k, late_from=n // 3, gap_at=gap_at, **fkw)
            lab = f"{kind} {fkw} w={wcol} gap"
            print(f"{lab:<70} {fmt(r)}", flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["synthetic", "btc"]
    if "precision" in which:
        k = 5
        for chl in (float("inf"), 200.0, 50.0, 20.0):
            for ws in (1.0, 1e-3, 1e3):
                run_synth(
                    f"kalman coef_half_life={chl:g} precision-weights x{ws:g}",
                    "kalman",
                    k,
                    dict(uneven=True, precision=True, w_scale=ws),
                    dict(half_life=50.0, coef_half_life=chl),
                )
    if "synthetic" in which:
        synthetic()
    if "btc" in which:
        btc()
