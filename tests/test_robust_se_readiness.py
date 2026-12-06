"""The robust standard errors on both sides of readiness (PLAN 622).

A fit's coefficients are learned from every row, so the sandwich that
estimates their spread folds every row the fit learns into its bread. Its
meat folds a row's residual only once the stream is 95% settled, since a
residual from before then carries the fit's warm-up (a prior's pull, a young
fit's error) as well as the noise; each meat is read over the share of the
squared weight it folded, the ratio estimator of the meat of every learned
row. Folded from readiness, bread and meat alike, the sandwich was a fit's of
the rows since readiness, not the fit's: 2.1.0 read ``se_coef_hc0**2`` at 39
times the coefficients' variance three rows after readiness, 9 times twelve
rows after it and 1.2 times two hundred rows after it (half-life 50).

Held to:
- the coefficients' true spread over seeded streams, from the first rows
  after readiness, and statsmodels ``WLS(..., weights=λ^age)`` with
  ``cov_type="HC0"`` on the same decayed rows as a second opinion;
- ``rls`` with a target far from its prior, whose early residuals are the
  prior's pull, not noise;
- ``huber`` and ``quantile``, read at their own level from readiness;
- nothing before readiness, every row from it;
- chunk invariance, and save and load on both sides of readiness, to the bit.
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from rheon import polars as rp

TIER = "essential"

HL = 50.0
LAM = 0.5 ** (1.0 / HL)


def _streams(seed: int, streams: int, n: int, *, het: bool, offset: float = 0.0, t3: bool = False):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((streams, n))
    noise = rng.standard_t(3, (streams, n)) if t3 else rng.standard_normal((streams, n))
    sd = (0.5 + np.abs(x)) if het else 1.0
    y = offset + 0.5 * x + sd * noise
    df = pl.DataFrame(
        {
            "g": np.repeat(np.arange(streams), n),
            "t": np.tile(np.arange(n), streams).astype(float),
            "x": x.ravel(),
            "y": y.ravel(),
        }
    )
    return df, x, y


def _run(df: pl.DataFrame, spec) -> pl.DataFrame:
    return rp.ModelBank([spec]).fit_predict(df).unnest("m")


def _by_row(out: pl.DataFrame, col: str, streams: int, n: int, i: int = 1) -> np.ndarray:
    return out[col].list.get(i).to_numpy().reshape(streams, n)


def _ready_row(out: pl.DataFrame, n: int) -> int:
    """The first row the diagnostics fold: its settled fraction, read before
    it, at 95%."""
    settled = out["settled_frac"].to_numpy()[:n]
    return int(np.argmax(settled >= 0.95))


@pytest.mark.parametrize("het", [False, True])
def test_the_robust_errors_read_the_true_spread_from_readiness(het):
    """``se_coef_hc0**2`` over the slope's variance across 1,000 streams,
    half-life 50 (ready at row 218), 3, 12, 42 and 182 rows after
    readiness: 0.96 to 1.10 measured (2026-12-05, macOS arm64), held in 0.75
    to 1.3, where 2.1.0 read 39, 9.3, 3.2 and 1.1 on the unequal-variance
    streams. statsmodels' weighted HC0 over every row at its decayed
    weight, the in-sample sandwich, on 200 of the streams: the bank's
    out-of-sample residuals read it from above, 1.07 to 1.20 measured,
    held in 0.95 to 1.25."""
    streams, n = 1000, 401
    df, x, y = _streams(622 + het, streams, n, het=het)
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x"],
        half_life=HL,
        group="g",
        emit_robust_se=True,
        coef_every=0.0,
    )
    out = _run(df, spec)
    t0 = _ready_row(out, n)
    coef = _by_row(out, "coef", streams, n)
    hc0 = _by_row(out, "se_coef_hc0", streams, n)
    for t in (t0 + 3, t0 + 12, t0 + 42, t0 + 182):
        var = coef[:, t].var(ddof=1)
        ratio = float(np.mean(hc0[:, t] ** 2) / var)
        sm_hc0 = []
        for s in range(200):
            w = LAM ** (t - np.arange(t + 1))
            fit = sm.WLS(y[s, : t + 1], sm.add_constant(x[s, : t + 1]), weights=w).fit(
                cov_type="HC0"
            )
            sm_hc0.append(fit.bse[1] ** 2)
        second = float(np.mean(hc0[:200, t] ** 2) / np.mean(sm_hc0))
        print(
            {"het": het, "row": t, "ratio": round(ratio, 3), "over_statsmodels": round(second, 3)}
        )
        assert 0.75 < ratio < 1.3, (t, ratio)
        assert 0.95 < second < 1.25, (t, second)


def test_rls_far_from_its_prior_reads_no_warm_up_into_its_errors():
    """``rls`` learns from a prior at 0, so on a target at 5,000 its first
    residuals are thousands of noise deviations: folded into the meat, they
    read 87 times the slope's variance at row 230 and 57 at row 300 (the
    replay, 2026-12-05). The meat folds from readiness, the bread from the
    first row: 1.27 and 1.86 measured, held under 2.5; what remains at row
    300 is the prior's pull still in the ready rows' residuals, which the
    fit forgets as it forgets the prior. 2.1.0 read 15 and 3.6."""
    streams, n = 1000, 301
    df, _, _ = _streams(6221, streams, n, het=False, offset=5000.0)
    spec = rp.spec.rls(
        "m",
        targets=["y"],
        features=["x"],
        half_life=HL,
        group="g",
        emit_robust_se=True,
        coef_every=0.0,
    )
    out = _run(df, spec)
    coef = _by_row(out, "coef", streams, n)
    hc0 = _by_row(out, "se_coef_hc0", streams, n)
    for t in (230, 300):
        ratio = float(np.mean(hc0[:, t] ** 2) / coef[:, t].var(ddof=1))
        print({"row": t, "ratio": round(ratio, 3)})
        assert ratio < 2.5, (t, ratio)


@pytest.mark.parametrize(("kind", "tau"), [("huber", None), ("quantile", 0.5), ("quantile", 0.2)])
def test_m_estimators_read_their_own_level_from_readiness(kind, tau):
    """``huber``'s bread folds a row once it is scored with a cut, its
    ``ψ'`` read from the row's residual; ``quantile``'s bread reads no
    residual and its density folds every row with one, before readiness
    too. Either is read at the level it reads once settled from the first
    rows after readiness: t(3) noise, 2,000 streams, the ratio of
    ``se_coef_hc0**2`` to the slope's variance 12 rows after readiness over
    the same ratio 580 rows after it, 0.95 (``huber``), 1.18 and 1.04
    (``quantile`` at 0.5 and 0.2) measured, held in 0.7 to 1.4. With its
    density folded from readiness only, the quantile fit read 4.1 times its
    settled level 12 rows in (an interim build, 2026-12-05)."""
    streams, n = 2000, 801
    df, _, _ = _streams(6222, streams, n, het=False, t3=True)
    common = dict(targets=["y"], features=["x"], half_life=HL, group="g", emit_robust_se=True)
    if kind == "huber":
        spec = rp.spec.huber("m", coef_every=0.0, **common)
    else:
        spec = rp.spec.quantile("m", quantile=tau, coef_every=0.0, **common)
    out = _run(df, spec)
    t0 = _ready_row(out, n)
    coef = _by_row(out, "coef", streams, n)
    hc0 = _by_row(out, "se_coef_hc0", streams, n)

    def ratio(t: int) -> float:
        return float(np.nanmean(hc0[:, t] ** 2) / np.nanvar(coef[:, t], ddof=1))

    early, settled = ratio(t0 + 12), ratio(n - 1)
    print({"kind": kind, "tau": tau, "early": round(early, 3), "settled": round(settled, 3)})
    assert 0.7 < early / settled < 1.4, (early, settled)
    assert 0.8 < settled < 1.5, settled


def _mixed_specs():
    common = dict(
        targets=["y"],
        features=["x"],
        clock="t",
        gap_cap=5.0,
        half_life=20.0,
        group="g",
        emit_robust_se=True,
        coef_every=0.0,
    )
    return [
        rp.spec.ewridge("ew", robust_se_types=["hc0", "hc2"], robust_se_lags=2, **common),
        rp.spec.rls("rls", robust_se_lags=3, **common),
        rp.spec.huber("hub", **common),
        rp.spec.quantile(
            "q",
            quantile=0.3,
            robust_se_types=["hc0", "cluster"],
            session="s",
            session_gap=1.0,
            **common,
        ),
    ]


def _mixed_frame() -> pl.DataFrame:
    df, _, _ = _streams(6223, 3, 200, het=True, t3=True)
    return df.with_columns(s=(pl.col("t") // 17).cast(pl.Int64))


def test_nothing_before_readiness_and_every_row_from_it():
    """Before readiness the bread holds rows and the meat none: no standard
    error, as before. From the first ready row every member reads one."""
    df = _mixed_frame()
    out = rp.ModelBank(_mixed_specs()).fit_predict(df)
    for name in ("ew", "rls", "hub", "q"):
        m = out[name].struct.unnest()
        settled = m["settled_frac"].to_numpy()
        for col in [c for c in m.columns if c.startswith("se_coef_") and c != "se_coef"]:
            se = m[col]
            before = settled < 0.95
            assert se.filter(pl.Series(before)).null_count() == int(before.sum()), (name, col)
            after = se.filter(pl.Series(~before & (np.arange(len(se)) % 200 > 100)))
            assert after.null_count() == 0, (name, col)


def test_chunks_and_saves_on_both_sides_of_readiness_change_nothing():
    """One chunk, chunks of 7 rows, and a save and load before readiness
    (row 60 of each group's 200, ready near row 87) and after it (row 120):
    every output to the bit."""
    df = _mixed_frame().sort("t", "g")
    whole = rp.ModelBank(_mixed_specs()).fit_predict(df)
    bank = rp.ModelBank(_mixed_specs())
    parts = [bank.fit_predict(df.slice(i, 7)) for i in range(0, df.height, 7)]
    assert pl.concat(parts).equals(whole, null_equal=True)
    for cut in (60, 120):
        k = int(df["t"].search_sorted(float(cut)))
        first = rp.ModelBank(_mixed_specs())
        head = first.fit_predict(df.slice(0, k))
        buf = io.BytesIO()
        first.save(buf)
        buf.seek(0)
        again = rp.ModelBank.load(buf)
        tail = again.fit_predict(df.slice(k))
        assert pl.concat([head, tail]).equals(whole, null_equal=True), cut
