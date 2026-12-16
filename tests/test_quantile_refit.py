"""The refit of ``quantile``'s first rows, ``quantile_refit_rows`` (task 278,
D-Q2): once a target's count of learned rows is reached, its rows are refit
to the minimum of the smoothed check loss at the band its own residuals
draw, the sums are rebuilt at that fit and the scale from its residuals, and
the stream goes on online.

One pass takes each row as the fit before it sees it: its warm-up's rows as
least squares, then a row inside the band as a least-squares row. Without
decay those rows stay in the sums at full weight, so wild targets in the
first rows keep pulling where the batch fit reads them as outliers.

Held here: the refit lands near statsmodels' ``QuantReg`` on the same rows
(the third-party oracle; the refit's fit is the smoothed loss's, within the
band's smoothing of it), it frees the stream the wild rows held, chunk
invariance (hard rule 3), a save and a load before, at and after the refit,
the weight it reports (hard rule 8), the default count, the refusals and the
budget. That the fit is the smoothed loss's stationary point is held in
Rust, against ``crate::oracle``'s LU (``robust/quantile_refit_tests.rs``).
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from scipy.optimize import linprog

from rheon import polars as rp

TIER = "essential"
INF = float("inf")


def _stream(n: int, seed: int, wild: int = 0) -> pl.DataFrame:
    """``y = 1 + 2x - z + 0.5 Laplace``, its first ``wild`` targets 1e4 off."""
    rng = np.random.default_rng(seed)
    x, z = rng.standard_normal(n), rng.standard_normal(n)
    y = 1.0 + 2.0 * x - z + 0.5 * rng.laplace(size=n)
    y[:wild] += 1e4
    return pl.DataFrame({"x": x, "z": z, "y": y})


def _spec(**kw) -> dict:
    c = dict(targets=["y"], features=["x", "z"], half_life=INF, quantile=0.5, solve_every=0.0)
    return rp.spec.quantile("m", **{**c, **kw})


def _coef(spec: dict, df: pl.DataFrame) -> np.ndarray:
    bank = rp.ModelBank([spec])
    bank.fit_predict(df)
    return np.array(bank.coef("m")["coef"].to_list())


def _quantreg(df: pl.DataFrame) -> np.ndarray:
    X = sm.add_constant(df.select("x", "z").to_numpy())
    return np.asarray(sm.QuantReg(df["y"].to_numpy(), X).fit(q=0.5, p_tol=1e-10).params)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_refit_lands_near_quantreg_on_the_buffer(seed):
    """The stream ends on the row the buffer fills, so the fit read after it
    is the refit's, of 400 rows whose first five are 1e4 off: within the
    band's smoothing of statsmodels' ``QuantReg`` on the same rows, where the
    one pass, its warm-up's least squares still in its sums, is far off.
    Measured 0.014-0.017 against the one pass's 12-25."""
    n = 400
    df = _stream(n, seed, wild=5)
    oracle = _quantreg(df)
    refit = _coef(_spec(quantile_refit_rows=n), df)
    one_pass = _coef(_spec(quantile_refit_rows=0), df)
    gap, before = np.max(np.abs(refit - oracle)), np.max(np.abs(one_pass - oracle))
    print(f"seed {seed}: refit {gap:.2e}, one pass {before:.2e}")
    assert gap < 0.03
    assert before > 5 * gap


def test_the_refit_frees_the_stream_its_first_rows_held():
    """Without decay, after 4,000 rows: five wild first rows leave the one
    pass well off ``QuantReg`` on every row, and the refit of the first 500
    rows leaves it where a clean start would be."""
    df = _stream(4000, 3, wild=5)
    oracle = _quantreg(df)
    on = np.max(np.abs(_coef(_spec(), df) - oracle))
    off = np.max(np.abs(_coef(_spec(quantile_refit_rows=0), df) - oracle))
    clean = _stream(4000, 3)
    floor = np.max(np.abs(_coef(_spec(), clean) - _quantreg(clean)))
    print(f"refit {on:.2e}, one pass {off:.2e}, clean {floor:.2e}")
    assert off > 0.05
    assert on < 3 * max(floor, 0.003)


def _frame(n: int = 1400) -> pl.DataFrame:
    rng = np.random.default_rng(9)
    x = rng.standard_normal(n)
    y0 = 1000.0 + 2.0 * x + 0.5 * rng.laplace(size=n)
    y0[:4] += 1e3
    y1 = -3.0 * x + rng.standard_t(3, n)
    y1[rng.random(n) < 0.1] = None
    w = np.where(np.arange(n) % 11 == 5, 0.0, rng.uniform(0.5, 1.5, n))
    t = np.cumsum(rng.integers(1, 4, n)).astype(float)
    return pl.DataFrame({"x": x, "y0": y0, "y1": y1, "w": w, "t": t})


def _specs() -> list[dict]:
    c = dict(
        targets=["y0", "y1"],
        features=["x"],
        clock="t",
        gap_cap=50.0,
        coef_every=1,
        weight="w",
        quantile_refit_rows=200,
    )
    return [
        rp.spec.quantile("m", quantile=0.5, half_life=INF, **c),
        rp.spec.quantile("m", quantile=0.8, half_life=300.0, standardize=True, **c),
    ]


IDS = ["median", "0.8 decayed standardized"]


@pytest.mark.parametrize("spec", _specs(), ids=IDS)
def test_one_chunk_or_many_give_one_run(spec):
    """Hard rule 3: the buffer ends on a count of learned rows, never at a
    chunk's end, so chunks of 1, 7 and 600 rows give the one chunk's output
    to the bit."""
    df = _frame()
    whole = rp.ModelBank([spec]).fit_predict(df)
    for rows in (1, 7, 600):
        bank = rp.ModelBank([spec])
        parts = [bank.fit_predict(df.slice(i, rows)) for i in range(0, df.height, rows)]
        assert pl.concat(parts).equals(whole, null_equal=True), rows


@pytest.mark.parametrize("spec", _specs(), ids=IDS)
def test_a_bank_saved_before_at_or_after_the_refit_resumes_to_the_bit(spec):
    """The buffer is state: saved and loaded mid-buffer, around the refit's
    row and after it, a bank goes on as the one that never stopped."""
    df = _frame()
    whole = rp.ModelBank([spec]).fit_predict(df)
    for cut in (1, 37, 150, 220, 250, 1001):
        bank = rp.ModelBank([spec])
        head = bank.fit_predict(df.slice(0, cut))
        loaded = rp.ModelBank.load_bytes(bank.save_bytes(), specs=[spec])
        tail = loaded.fit_predict(df.slice(cut))
        assert pl.concat([head, tail]).equals(whole, null_equal=True), cut


def _with_rows(spec: dict, rows: int | None) -> dict:
    model = {k: v for k, v in spec["model"].items() if k != "quantile_refit_rows"}
    if rows is not None:
        model["quantile_refit_rows"] = rows
    return {**spec, "model": model}


@pytest.mark.parametrize("spec", _specs(), ids=IDS)
def test_the_refit_moves_the_fit_after_its_row_and_not_the_weight(spec):
    """The activation check: with the refit on, the predictions part from
    those of a run whose refit waits past the data -- its scale read from
    the same buffered ``|e|`` -- only after a target's buffer fills, its
    200th learned row, a row of weight above 0 with its target, and the
    weight the bank reports and gates on is the run without a refit's (hard
    rule 8). A spec that does not name the count is the spec at 500, the
    default at one feature."""
    df = _frame()
    on = rp.ModelBank([spec]).fit_predict(df)["m"]
    off = rp.ModelBank([_with_rows(spec, 0)]).fit_predict(df)["m"]
    waits = rp.ModelBank([_with_rows(spec, df.height)]).fit_predict(df)["m"]
    default = rp.ModelBank([_with_rows(spec, None)]).fit_predict(df)["m"]
    at_500 = rp.ModelBank([_with_rows(spec, 500)]).fit_predict(df)["m"]
    assert default.equals(at_500, null_equal=True)
    assert not default.equals(on, null_equal=True), "500 rows refit after 200"
    assert on.struct.field("weight_sum").equals(off.struct.field("weight_sum"))
    learned = df.with_row_index("i").filter(pl.col("y0").is_not_null() & (pl.col("w") > 0))
    fills = int(learned["i"][199])
    a = on.struct.field("pred_y0").to_numpy()
    b = waits.struct.field("pred_y0").to_numpy()
    differ = np.flatnonzero(~((a == b) | (np.isnan(a) & np.isnan(b))))
    assert differ.size > 0
    assert differ[0] > fills, (differ[0], fills)


def test_a_count_inside_the_warm_up_is_refused():
    """The count is at least the warm-up's three rows a coefficient (six at
    one feature and an intercept), and the budget above 0."""
    df = _frame(50)
    c = dict(targets=["y0"], features=["x"], half_life=INF, quantile=0.5)
    rp.ModelBank([rp.spec.quantile("m", quantile_refit_rows=6, **c)]).fit_predict(df)
    with pytest.raises(
        ValueError,
        match="quantile_refit_rows must be 0 or at least 6, three rows for each coefficient",
    ):
        rp.ModelBank([rp.spec.quantile("m", quantile_refit_rows=5, **c)])
    with pytest.raises(ValueError, match="refit_budget must be above 0 MiB"):
        rp.ModelBank([rp.spec.quantile("m", refit_budget=0.0, **c)])


def test_the_refit_budget_gives_up_the_later_groups_and_counts_them():
    """``refit_budget`` bounds the buffers of all the spec's groups, as for
    ``huber``: at 50 rows, one feature and two targets a group reserves
    21,600 bytes, so 0.07 MiB holds three groups' buffers; the fourth to
    appear and every later one keep their one-pass fits, one notice names
    ``quantile_refit_rows``, and ``summary()`` counts their targets. Each
    admitted group is the group a bank with no bound fits, to the bit, and
    each given-up group the group with the refit off."""
    rng = np.random.default_rng(6)
    groups, rows = 8, 120
    n = groups * rows
    x = rng.standard_normal(n)
    df = pl.DataFrame(
        {
            "g": np.tile(np.arange(groups), rows).astype(str),
            "x": x,
            "y": 10.0 + 2.0 * x + 0.5 * rng.laplace(size=n) + 8.0 * (rng.random(n) < 0.1),
            "z": -x + rng.standard_normal(n),
        }
    )
    c = dict(targets=["y", "z"], features=["x"], group="g", half_life=INF, coef_every=0)

    def bank(**kw) -> tuple[rp.ModelBank, pl.DataFrame, list[str]]:
        b = rp.ModelBank([rp.spec.quantile("m", quantile=0.5, quantile_refit_rows=50, **c, **kw)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = b.fit_predict(df)
        return b, out, [str(w.message) for w in caught if "refit_budget" in str(w.message)]

    bounded, out, notices = bank(refit_budget=0.07)
    free, out_free, none = bank(refit_budget=INF)
    off_spec = rp.spec.quantile("m", quantile=0.5, quantile_refit_rows=0, **c)
    out_off = rp.ModelBank([off_spec]).fit_predict(df)
    assert len(notices) == 1 and 'at group "3"' in notices[0], notices
    assert "quantile_refit_rows" in notices[0], notices
    assert none == []
    given = dict(bounded.summary().select("group", "refit_given_up").iter_rows())
    assert given == {str(g): (0 if g < 3 else 2) for g in range(groups)}, given
    assert set(free.summary()["refit_given_up"]) == {0}
    for g in range(groups):
        mine = out.filter(pl.col("g") == str(g))["m"]
        like = (out_free if g < 3 else out_off).filter(pl.col("g") == str(g))["m"]
        assert mine.equals(like, null_equal=True), g


def test_a_binary_feature_keeps_its_coefficient_under_standardize():
    """Review 2026-11-23, REG-18 (the user's decision: "Scales from every
    row"). ``y = 2 x0 + 20 x1``, ``x1`` in {0, 1}, two outliers, refit on
    the last of 80 rows. The smoothing band held ``x1`` constant, so under
    ``standardize`` its variance there was 0, it was dropped and its
    coefficient read 0 (the fit ``[16.67, 0.29, 0.0]``). Standardized by its
    spread over every row, the fit is statsmodels' ``QuantReg`` and the
    unstandardized fit at the data, within the band's half-width ``h``.

    The bound is the band's half-width ``h``, the resolution the smoothed
    loss works at: it is the check loss outside ``|r| < h`` and within
    ``h/4`` of it inside, so its fitted line may sit up to about ``h`` from
    the exact one at the rows the exact fit interpolates. It is checked at
    every row of the data. ``h = max(eps, (k/n)**0.4)`` times the residual
    scale, here ``(3/80)**0.4`` times 1.4826 times the median absolute
    residual of ``QuantReg``'s fit, 0.0023."""
    rng = np.random.default_rng(41)
    n = 80
    x0 = rng.uniform(-1, 1, n)
    x1 = (rng.uniform(-1, 1, n) > 0).astype(float)
    y = 2 * x0 + 20 * x1 + 0.01 * rng.laplace(size=n)
    y[[5, 11]] += 500.0
    df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})
    design = sm.add_constant(np.column_stack([x0, x1]))
    qr = sm.QuantReg(y, design).fit(q=0.5)
    h = (3 / n) ** 0.4 * 1.4826 * np.median(np.abs(y - design @ qr.params))
    fits = {}
    for standardize in (False, True):
        spec = rp.spec.quantile(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            quantile=0.5,
            standardize=standardize,
            half_life=float("inf"),
            quantile_refit_rows=n,
            coef_every=1,
        )
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("coef").to_list()
        fits[standardize] = np.array(out[-1], dtype=float)
    for standardize, b in fits.items():
        gap = np.abs(design @ (b - qr.params)).max()
        assert gap <= h, (standardize, b, qr.params, gap, h)
    assert np.abs(design @ (fits[True] - fits[False])).max() <= h
    assert fits[True][2] == pytest.approx(20.0, abs=0.01)


def _exact_weighted_qr_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, tau: float) -> float:
    n, p = X.shape
    Z = np.column_stack([np.ones(n), X])
    k = p + 1
    c = np.concatenate([np.zeros(k), w * tau, w * (1.0 - tau)])
    A_eq = np.hstack([Z, np.eye(n), -np.eye(n)])
    bounds = [(None, None)] * k + [(0.0, None)] * (2 * n)
    res = linprog(c, A_eq=A_eq, b_eq=y, bounds=bounds, method="highs")
    assert res.success, res.message
    return float(res.fun / np.sum(w))


def _weighted_check_loss(r: np.ndarray, w: np.ndarray, tau: float) -> float:
    return float(np.sum(w * np.where(r >= 0.0, tau * r, (tau - 1.0) * r)) / np.sum(w))


def test_refit_converges_against_lp_oracle_on_sparse_zero_inflated_and_binary_streams():
    """Zero-inflated targets (scale collapse), binary tail quantiles (zero-MAD
    OLS reset guard), and sparse-band tail quantiles under a short half-life
    all converge with zero ``solve_failures`` and stay near the exact weighted
    check-loss linear program."""
    # 1. Zero-inflated (65% exact zero): exact quantile plane is 0 at tau <= 0.5.
    rng = np.random.default_rng(0)
    n, p = 200, 3
    X = rng.standard_normal((n, p))
    bt = rng.standard_normal(p) * 0.5
    y = np.where(rng.random(n) < 0.65, 0.0, 1.0 + X @ bt + rng.standard_normal(n))
    df = pl.DataFrame({**{f"x{i}": X[:, i] for i in range(p)}, "y": y})
    feats = [f"x{i}" for i in range(p)]
    for tau in (0.1, 0.25, 0.5):
        spec = rp.spec.quantile(
            "m", targets=["y"], features=feats, quantile=tau, quantile_refit_rows=n, half_life=INF
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        assert bank.summary()["solve_failures"][0] == 0, tau
        yhat = bank.predict(df)["m"].struct.field("pred_y").to_numpy()
        w = np.ones(n)
        loss = _weighted_check_loss(y - yhat, w, tau)
        oracle = _exact_weighted_qr_loss(X, y, w, tau)
        assert loss - oracle <= 1e-4 * max(1.0, oracle), (tau, loss, oracle)

    # 2. Binary target at p=7, tau=0.99 (previously hit cap + OLS fallback with
    # 178x excess check loss).
    rng = np.random.default_rng(1)
    n_bin, p_bin = 100, 7
    Xb = rng.standard_normal((n_bin, p_bin))
    bb = rng.standard_normal(p_bin) * 0.5
    yb = (rng.random(n_bin) < 1.0 / (1.0 + np.exp(-Xb @ bb))).astype(float)
    dfb = pl.DataFrame({**{f"x{i}": Xb[:, i] for i in range(p_bin)}, "y": yb})
    feats_b = [f"x{i}" for i in range(p_bin)]
    spec_b = rp.spec.quantile(
        "m",
        targets=["y"],
        features=feats_b,
        quantile=0.99,
        quantile_refit_rows=n_bin,
        half_life=INF,
    )
    bank_b = rp.ModelBank([spec_b])
    bank_b.fit_predict(dfb)
    assert bank_b.summary()["solve_failures"][0] == 0
    yhat_b = bank_b.predict(dfb)["m"].struct.field("pred_y").to_numpy()
    wb = np.ones(n_bin)
    loss_b = _weighted_check_loss(yb - yhat_b, wb, 0.99)
    oracle_b = _exact_weighted_qr_loss(Xb, yb, wb, 0.99)
    assert loss_b <= 4.0 * max(oracle_b, 0.005), (loss_b, oracle_b)

    # 3. Sparse tail band under half_life=50 on clean Gaussian data.
    rng = np.random.default_rng(0)
    n_g, p_g = 500, 15
    Xg = rng.standard_normal((n_g, p_g))
    bg = rng.standard_normal(p_g) * 0.5
    yg = 1.0 + Xg @ bg + rng.standard_normal(n_g)
    dfg = pl.DataFrame({**{f"x{i}": Xg[:, i] for i in range(p_g)}, "y": yg})
    feats_g = [f"x{i}" for i in range(p_g)]
    lam = 0.5 ** (1.0 / 50.0)
    wg = lam ** np.arange(n_g - 1, -1, -1)
    for tau in (0.01, 0.99):
        spec_g = rp.spec.quantile(
            "m",
            targets=["y"],
            features=feats_g,
            quantile=tau,
            quantile_refit_rows=n_g,
            half_life=50.0,
        )
        bank_g = rp.ModelBank([spec_g])
        bank_g.fit_predict(dfg)
        assert bank_g.summary()["solve_failures"][0] == 0, tau
        yhat_g = bank_g.predict(dfg)["m"].struct.field("pred_y").to_numpy()
        loss_g = _weighted_check_loss(yg - yhat_g, wg, tau)
        oracle_g = _exact_weighted_qr_loss(Xg, yg, wg, tau)
        assert loss_g <= 1.25 * oracle_g + 0.05, (tau, loss_g, oracle_g)


def test_a_refit_off_past_100_features_is_said():
    """``quantile``'s default refit, ``max(500, 10 * features)`` rows, is off
    past 100 features: the bank says so once, and not at 100 features or
    where a count is given."""
    rng = np.random.default_rng(751)

    def said(k: int, **kw) -> list[str]:
        cols = [f"x{i}" for i in range(k)]
        df = pl.DataFrame({c: rng.standard_normal(30) for c in cols + ["y"]})
        spec = rp.spec.quantile(
            "m", targets=["y"], features=cols, quantile=0.5, half_life=INF, **kw
        )
        b = rp.ModelBank([spec])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            b.fit(df)
        return [str(w.message) for w in caught if "refit" in str(w.message)]

    notices = said(101)
    assert len(notices) == 1 and "off past 100 features" in notices[0], notices
    assert said(100) == []
    assert said(101, quantile_refit_rows=400) == []
