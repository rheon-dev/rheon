"""Prior-weighted ``ewridge`` decays ``W`` to the predicted row's clock (TIME-RULES rule 3).

Under ``prior_weight``, the prior strength ``tau`` does not decay while the
data weight ``W`` decays across the step from the last learned row to the row
being predicted. Rule 3's exemption ("the shared part of the age changes no
fit") holds only when every term in the system scales with ``W`` (plain
``ewridge``, and ``ridge_scale="sum"`` without ``prior_weight``, where
``prior_scale`` decays alongside ``W`` as in ``rls``). Under ``prior_weight``
with finite decay, the scheduled solve runs at the read with ``W`` decayed to
the predicted row, and a clock step alone brings a fit due once it moves the
data's share ``W / (W + tau)`` by more than the schedule's share since the
last solve. Rule 8 is untouched: ``weight_sum`` and ``min_weight`` still read
the weight before the row's own decay.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

import rheon.polars as rp

TIER = "essential"

DEFAULT_SOLVE_SHARE = math.log(2.0) / 50.0


def _numpy_prior_solve(
    x: np.ndarray,
    y: np.ndarray,
    times: np.ndarray,
    weights: np.ndarray,
    t_pred: float,
    half_life: float,
    beta_prior: np.ndarray,
    tau: float,
    *,
    ridge: float = 0.0,
    fit_intercept: bool = True,
    standardize: bool = False,
    prior_include_intercept: bool = True,
    ridge_scale: str = "mean",
    t_origin: float | None = None,
) -> np.ndarray:
    """Direct numpy solve of the documented system with row weights decayed to ``t_pred``."""
    dt = t_pred - times
    row_w = weights * np.power(0.5, dt / half_life)
    w_sum = float(np.sum(row_w))
    n, k = x.shape

    if ridge_scale == "sum":
        t0 = float(times[0]) if t_origin is None else t_origin
        ps = 0.5 ** ((t_pred - t0) / half_life)
        z = np.column_stack([np.ones(n), x]) if fit_intercept else x
        d = z.shape[1]
        d_prior = np.ones(d)
        if fit_intercept and not prior_include_intercept:
            d_prior[0] = 0.0
        a = (z.T * row_w) @ z + np.diag(ps * ridge * np.ones(d) + tau * d_prior)
        b = z.T @ (row_w * y) + tau * (d_prior * beta_prior)
        return np.linalg.solve(a, b)

    if fit_intercept:
        w_norm = row_w / w_sum
        mx = w_norm @ x
        xc = x - mx
        if standardize:
            s = np.sqrt(np.sum((xc * xc) * w_norm[:, None], axis=0))
            z_tilde = np.column_stack([np.ones(n), xc / s])
            d_ridge = np.concatenate([[0.0], np.full(k, w_sum * ridge)])
            d_prior = np.concatenate([[tau if prior_include_intercept else 0.0], np.full(k, tau)])
            gamma_p = np.concatenate(
                [[beta_prior[0] + float(mx @ beta_prior[1:])], s * beta_prior[1:]]
            )
            a = (z_tilde.T * row_w) @ z_tilde + np.diag(d_ridge + d_prior)
            b = z_tilde.T @ (row_w * y) + d_prior * gamma_p
            gamma = np.linalg.solve(a, b)
            slopes = gamma[1:] / s
            return np.concatenate([[float(gamma[0] - mx @ slopes)], slopes])

        z = np.column_stack([np.ones(n), x])
        d_ridge = np.concatenate([[0.0], np.full(k, w_sum * ridge)])
        d_prior = np.concatenate([[tau if prior_include_intercept else 0.0], np.full(k, tau)])
        a = (z.T * row_w) @ z + np.diag(d_ridge + d_prior)
        b = z.T @ (row_w * y) + d_prior * beta_prior
        return np.linalg.solve(a, b)

    if standardize:
        w_norm = row_w / w_sum
        s = np.sqrt(np.sum((x * x) * w_norm[:, None], axis=0))
        z_tilde = x / s
        pen = w_sum * ridge + tau
        a = (z_tilde.T * row_w) @ z_tilde + pen * np.eye(k)
        b = z_tilde.T @ (row_w * y) + tau * (s * beta_prior)
        return np.linalg.solve(a, b) / s

    a = (x.T * row_w) @ x + (w_sum * ridge + tau) * np.eye(k)
    b = x.T @ (row_w * y) + tau * beta_prior
    return np.linalg.solve(a, b)


def _gap_frame(n_pre: int = 30, gap: float = 25.0, seed: int = 7) -> pl.DataFrame:
    """Regular stream at step 1 followed by a halt of ``gap`` clock units."""
    rng = np.random.default_rng(seed)
    n = n_pre + 5
    t = np.concatenate([np.arange(float(n_pre)), float(n_pre - 1) + gap + np.arange(5.0)])
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n)
    y = 0.5 + 1.5 * x0 - 0.8 * x1 + 0.05 * rng.standard_normal(n)
    bp = [-0.2, -0.4, 0.3]
    return pl.DataFrame(
        {
            "t": t,
            "x0": x0,
            "x1": x1,
            "y": y,
            "pc": [bp for _ in range(n)],
        },
        schema_overrides={"pc": pl.List(pl.Float64)},
    )


@pytest.mark.parametrize(
    ("fit_intercept", "standardize", "prior_include_intercept"),
    [
        (True, False, True),
        (True, False, False),
        (True, True, True),
        (True, True, False),
        (False, False, True),
        (False, True, True),
    ],
)
def test_prior_after_clock_gap_matches_decayed_numpy_solve(
    fit_intercept: bool,
    standardize: bool,
    prior_include_intercept: bool,
) -> None:
    """First row after a halt and every regular row match the numpy solve at decayed W."""
    df = _gap_frame(n_pre=30, gap=20.0, seed=11)
    hl = 5.0
    tau = 10.0
    ridge = 0.02
    bp_full = np.array([-0.2, -0.4, 0.3])
    bp = bp_full if fit_intercept else bp_full[1:]
    df_run = df.with_columns(pl.lit(bp.tolist()).cast(pl.List(pl.Float64)).alias("pc"))

    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        half_life=hl,
        gap_cap=100.0,
        ridge=ridge,
        fit_intercept=fit_intercept,
        standardize=standardize,
        coef_prior="pc",
        prior_weight=tau,
        prior_include_intercept=prior_include_intercept,
        solve_every=0.0,
        max_rows_between_solves=1,
        max_error_inflation=float("inf"),
    )
    out = rp.ModelBank([spec]).fit_predict(df_run)["m"]
    preds = out.struct.field("pred_y").to_numpy()
    wsums = out.struct.field("weight_sum").to_numpy()

    x = np.column_stack([df["x0"].to_numpy(), df["x1"].to_numpy()])
    y = df["y"].to_numpy()
    t = df["t"].to_numpy()
    ones = np.ones(len(t))

    # Check both regular rows before the halt and the first row after the halt (row 30).
    for row in (5, 15, 29, 30, 31):
        ref_beta = _numpy_prior_solve(
            x[:row],
            y[:row],
            t[:row],
            ones[:row],
            float(t[row]),
            hl,
            bp,
            tau,
            ridge=ridge,
            fit_intercept=fit_intercept,
            standardize=standardize,
            prior_include_intercept=prior_include_intercept,
        )
        z = np.concatenate([[1.0], x[row]]) if fit_intercept else x[row]
        ref_pred = float(z @ ref_beta)
        assert preds[row] == pytest.approx(ref_pred, rel=1e-11, abs=1e-11), (
            f"row {row}: got {preds[row]} vs decayed oracle {ref_pred}"
        )

    # Rule 8 untouched: weight_sum on the post-gap row is still W before row 30's own decay.
    w_before_gap = float(np.sum(np.power(0.5, (t[29] - t[:30]) / hl)))
    assert wsums[30] == pytest.approx(w_before_gap, rel=1e-12, abs=1e-12)


def test_prior_from_parent_after_clock_gap_matches_decayed_numpy_solve() -> None:
    """``prior_from`` child shrinks toward parent at decayed W on the first row after a halt."""
    df = _gap_frame(n_pre=30, gap=25.0, seed=19)
    hl = 5.0
    tau = 10.0
    parent = rp.spec.ewridge(
        "parent",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        half_life=1000.0,
        gap_cap=100.0,
        ridge=0.01,
        solve_every=0.0,
        max_rows_between_solves=1,
        coef_every=0.0,
        max_error_inflation=float("inf"),
    )
    child = rp.spec.ewridge(
        "child",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        half_life=hl,
        gap_cap=100.0,
        ridge=0.0,
        prior_from="parent",
        prior_weight=tau,
        solve_every=0.0,
        max_rows_between_solves=1,
        max_error_inflation=float("inf"),
    )
    out = rp.ModelBank([parent, child]).fit_predict(df)
    bp = np.asarray(out["parent"].struct.field("coef")[29].to_list(), dtype=float)
    got = float(out["child"].struct.field("pred_y")[30])

    x = np.column_stack([df["x0"].to_numpy(), df["x1"].to_numpy()])
    y = df["y"].to_numpy()
    t = df["t"].to_numpy()
    ref_beta = _numpy_prior_solve(x[:30], y[:30], t[:30], np.ones(30), float(t[30]), hl, bp, tau)
    ref_pred = float(np.concatenate([[1.0], x[30]]) @ ref_beta)
    assert got == pytest.approx(ref_pred, rel=1e-11, abs=1e-11)


def test_both_sides_of_share_threshold_and_negligible_prior() -> None:
    """A clock step alone triggers a solve iff it moves W/(W+tau) past the schedule share.

    ``tau`` is ``prior_weight`` rows of the learned rows' decayed mean weight,
    which a row of weight 100 moves off 1."""
    rng = np.random.default_rng(23)
    hl = 200.0
    n = 120
    t = np.arange(float(n))
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n)
    y = 1.0 + 2.0 * x0 - 1.5 * x1 + 0.05 * rng.standard_normal(n)
    bp = np.array([-2.0, -3.0, 2.5])
    df_fit = pl.DataFrame(
        {
            "t": t,
            "x0": x0,
            "x1": x1,
            "y": y,
            "pc": [bp.tolist() for _ in range(n)],
        },
        schema_overrides={"pc": pl.List(pl.Float64)},
    )

    def make_bank(tau: float) -> rp.ModelBank:
        # Default weight-share schedule: solve_share = ln(2)/50.
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            clock="t",
            half_life=hl,
            gap_cap=5000.0,
            ridge=0.0,
            coef_prior="pc",
            prior_weight=tau,
            max_error_inflation=float("inf"),
        )
        b = rp.ModelBank([spec])
        b.fit(df_fit)
        return b

    # 1. Material prior: pick one gap below the share threshold and one above it.
    tau = 50.0
    # Force a clean baseline read at t_last (d = 0) so the last solve is at W_last.
    x_probe = np.array([1.2, -0.7])
    t_last = float(t[-1])
    w_last = float(np.sum(np.power(0.5, (t_last - t) / hl)))
    # Advance with one row at t_last to ensure the bank has a settled fit at W_last,
    # or probe directly via fit_predict after a gap right after a non-solving row.
    # Find the exact gap d_crit where share(w_last) - share(lam * w_last) == DEFAULT_SOLVE_SHARE.
    s0 = w_last / (w_last + tau)
    s_target = s0 - DEFAULT_SOLVE_SHARE
    w_crit = tau * s_target / (1.0 - s_target)
    d_crit = -hl * math.log2(w_crit / w_last)

    # Probe via a fresh fit + 1 extra learned row that does NOT trigger weight-share
    # (weight_since_solve = 1 << 0.01386 * w_last ≈ 1.4, so fit_age is behind / None),
    # then a gap row on either side of d_crit!
    # First find a prefix length n_pre where the last row solves (so row n_pre settles at d=1
    # and does not bring a solve due on its own).
    # Even simpler: check via bank.predict after settling at t_last (d=0), OR append two rows:
    # row n at t_last + 0.0 (after settling) and row n+1 at t_last + d.
    # Let's test directly via a continuation of the bank after a guaranteed solve row!
    def eval_gap(d: float, tau_val: float) -> tuple[float, float, float]:
        # Make row n-1 trigger a solve (weight=100), row n learn weight=1e-4 at d=0
        # (so row n settles at W_n-1 and does NOT bring a solve due -> fit_age is None),
        # then row n+1 arrives after gap `d`!
        extra_t = [t_last + 1.0, t_last + 1.0, t_last + 1.0 + d]
        extra_x0 = [0.5, -0.3, float(x_probe[0])]
        extra_x1 = [-0.4, 0.8, float(x_probe[1])]
        extra_y = [1.0 + 2.0 * 0.5 - 1.5 * (-0.4), 1.0 + 2.0 * (-0.3) - 1.5 * 0.8, 0.0]
        extra_w = [100.0, 1e-4, 1.0]
        df_all = pl.DataFrame(
            {
                "t": np.concatenate([t, extra_t]),
                "x0": np.concatenate([x0, extra_x0]),
                "x1": np.concatenate([x1, extra_x1]),
                "y": np.concatenate([y, extra_y]),
                "w": np.concatenate([np.ones(n), extra_w]),
                "pc": [bp.tolist() for _ in range(n + 3)],
            },
            schema_overrides={"pc": pl.List(pl.Float64)},
        )
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            clock="t",
            weight="w",
            half_life=hl,
            gap_cap=5000.0,
            ridge=0.0,
            coef_prior="pc",
            prior_weight=tau_val,
            max_error_inflation=float("inf"),
        )
        res = rp.ModelBank([spec]).fit_predict(df_all)["m"]
        got_pred = float(res.struct.field("pred_y")[n + 2])
        # Reference at stale W (before gap `d`, after row n-1 + row n, solved at row n's read)
        x_all = np.column_stack([df_all["x0"].to_numpy(), df_all["x1"].to_numpy()])
        y_all = df_all["y"].to_numpy()
        t_all = df_all["t"].to_numpy()
        w_all = df_all["w"].to_numpy()
        z = np.array([1.0, x_probe[0], x_probe[1]])

        def tau_of(rows: int) -> float:
            """The prior's weight over the first ``rows`` rows."""
            aged = np.power(0.5, (t_all[rows - 1] - t_all[:rows]) / hl)
            return tau_val * float(np.sum(aged * w_all[:rows]) / np.sum(aged))

        # Stale fit was solved at row n+1's read (rows 0..n+1, i.e., up to index n inclusive).
        stale_beta = _numpy_prior_solve(
            x_all[: n + 1],
            y_all[: n + 1],
            t_all[: n + 1],
            w_all[: n + 1],
            float(t_all[n + 1]),
            hl,
            bp,
            tau_of(n + 1),
        )
        decayed_beta = _numpy_prior_solve(
            x_all[: n + 2],
            y_all[: n + 2],
            t_all[: n + 2],
            w_all[: n + 2],
            float(t_all[n + 2]),
            hl,
            bp,
            tau_of(n + 2),
        )
        return got_pred, float(z @ stale_beta), float(z @ decayed_beta)

    # Recompute exact d_crit at W after the weight=100 row.
    aged = float(np.sum(np.power(0.5, (t_last + 1.0 - t) / hl)))
    w_after = aged + 100.0
    tau_after = tau * w_after / (aged + 1.0)
    s0 = w_after / (w_after + tau_after)
    s_t = s0 - DEFAULT_SOLVE_SHARE
    d_crit = -hl * math.log2((tau_after * s_t / (1.0 - s_t)) / w_after)

    # Below threshold: must NOT re-solve (matches stale fit to machine precision).
    got_lo, stale_lo, decayed_lo = eval_gap(d_crit * 0.7, tau)
    assert abs(decayed_lo - stale_lo) > 1e-2, "sanity: gap moves the oracle appreciably"
    assert got_lo == pytest.approx(stale_lo, rel=1e-11, abs=1e-11)

    # Above threshold: MUST re-solve at the read (matches decayed oracle to machine precision).
    got_hi, stale_hi, decayed_hi = eval_gap(d_crit * 1.3, tau)
    assert abs(decayed_hi - stale_hi) > 1e-2
    assert got_hi == pytest.approx(decayed_hi, rel=1e-11, abs=1e-11)

    # Negligible prior: even a 2-half-life gap moves W/(W+tau) by ~1e-8 << share, so NO re-solve.
    got_neg, stale_neg, _ = eval_gap(2.0 * hl, 1e-6)
    assert got_neg == pytest.approx(stale_neg, rel=1e-11, abs=1e-11)


def test_embargo_10_every_embargoed_row_matches_decayed_oracle() -> None:
    """Under ``embargo = 10``, every embargoed row predicts at W decayed by its true age."""
    rng = np.random.default_rng(31)
    # Include a quiet stretch (rows 0..24 at t=0..24, then jump to t=30..45)
    # so we test both steady embargo=10 AND held rows where no new row is released.
    t = np.concatenate([np.arange(25.0), 30.0 + np.arange(16.0)])
    n = len(t)
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n)
    y = 0.4 + 1.8 * x0 - 0.9 * x1 + 0.1 * rng.standard_normal(n)
    bp = np.array([-0.5, 0.2, 0.4])
    hl = 6.0
    tau = 8.0
    emb = 10.0

    df = pl.DataFrame(
        {
            "t": t,
            "lt": t + emb,
            "x0": x0,
            "x1": x1,
            "y": y,
            "pc": [bp.tolist() for _ in range(n)],
        },
        schema_overrides={"pc": pl.List(pl.Float64)},
    )
    common = dict(
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        half_life=hl,
        gap_cap=100.0,
        ridge=0.01,
        coef_prior="pc",
        prior_weight=tau,
        solve_every=0.0,
        max_rows_between_solves=1,
        max_error_inflation=float("inf"),
    )
    out_emb = rp.ModelBank([rp.spec.ewridge("m", embargo=emb, **common)]).fit_predict(df)["m"]
    out_lc = rp.ModelBank([rp.spec.ewridge("m", label_clock="lt", **common)]).fit_predict(df)["m"]

    p_emb = out_emb.struct.field("pred_y").to_numpy()
    p_lc = out_lc.struct.field("pred_y").to_numpy()
    # TIME-RULES T2: embargo=d equals label_clock=t+d to the bit.
    assert np.array_equal(p_emb.view(np.uint64), p_lc.view(np.uint64))

    x = np.column_stack([x0, x1])
    w_emb = out_emb.struct.field("weight_sum").to_numpy()
    for i in range(n):
        learned = t <= t[i] - emb
        if not np.any(learned):
            # Column coef_prior has no cold-start pre_row before the first learned row.
            assert np.isnan(p_emb[i]), f"row {i}: expected NaN before first learned row"
            assert w_emb[i] == 0.0
            continue
        # Rule 8: weight_sum is the weight at the newest learned row, before this row's decay.
        t_learned = t[learned]
        expected_w = float(np.sum(np.power(0.5, (t_learned[-1] - t_learned) / hl)))
        assert w_emb[i] == pytest.approx(expected_w, rel=1e-12)
        ref_beta = _numpy_prior_solve(
            x[learned],
            y[learned],
            t_learned,
            np.ones(int(np.sum(learned))),
            float(t[i]),
            hl,
            bp,
            tau,
            ridge=0.01,
        )
        ref_pred = float(np.array([1.0, x0[i], x1[i]]) @ ref_beta)
        assert p_emb[i] == pytest.approx(ref_pred, rel=1e-11, abs=1e-11), (
            f"row {i} (t={t[i]}): got {p_emb[i]} vs decayed oracle {ref_pred}"
        )


def test_ridge_scale_sum_with_and_without_prior_across_gap() -> None:
    """``ridge_scale="sum"`` decays ``prior_scale`` alongside ``W``: invariant alone (matching RLS),
    and decays both ``W`` and ``prior_scale`` beside non-decaying ``tau`` under ``prior_weight``."""
    df = _gap_frame(n_pre=30, gap=20.0, seed=41)
    hl = 5.0
    ridge = 2.0
    tau = 10.0
    bp = np.array([-0.2, -0.4, 0.3])

    # 1. ridge_scale="sum" WITH prior_weight: W and prior_scale decay across gap, tau does not.
    spec_with_prior = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        half_life=hl,
        gap_cap=100.0,
        ridge=ridge,
        ridge_scale="sum",
        coef_prior="pc",
        prior_weight=tau,
        solve_every=0.0,
        max_rows_between_solves=1,
        max_error_inflation=float("inf"),
    )
    out_p = rp.ModelBank([spec_with_prior]).fit_predict(df)["m"]
    preds_p = out_p.struct.field("pred_y").to_numpy()
    x = np.column_stack([df["x0"].to_numpy(), df["x1"].to_numpy()])
    y = df["y"].to_numpy()
    t = df["t"].to_numpy()
    for row in (5, 29, 30, 31):
        ref_beta = _numpy_prior_solve(
            x[:row],
            y[:row],
            t[:row],
            np.ones(row),
            float(t[row]),
            hl,
            bp,
            tau,
            ridge=ridge,
            ridge_scale="sum",
        )
        ref_pred = float(np.array([1.0, x[row, 0], x[row, 1]]) @ ref_beta)
        assert preds_p[row] == pytest.approx(ref_pred, rel=1e-11, abs=1e-11), (
            f"ridge_scale=sum+prior row {row}: got {preds_p[row]} vs {ref_pred}"
        )

    # 2. ridge_scale="sum" WITHOUT prior_weight: every term scales with lam (matches RLS,
    # across a gap that leaves RLS more than the quarter row a coefficient it stops at).
    df = _gap_frame(n_pre=30, gap=10.0, seed=41)
    common = dict(
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        half_life=hl,
        gap_cap=100.0,
        max_error_inflation=float("inf"),
    )
    out_sum = rp.ModelBank(
        [rp.spec.ewridge("m", ridge=ridge, ridge_scale="sum", max_rows_between_solves=1, **common)]
    ).fit_predict(df)["m"]
    out_rls = rp.ModelBank([rp.spec.rls("m", delta=ridge, **common)]).fit_predict(df)["m"]
    p_sum = out_sum.struct.field("pred_y").to_numpy()
    p_rls = out_rls.struct.field("pred_y").to_numpy()
    fin = np.isfinite(p_sum) & np.isfinite(p_rls)
    assert fin[30], "post-gap row predicted"
    assert np.max(np.abs(p_sum[fin] - p_rls[fin])) < 1e-10


def test_chunk_invariance_save_load_and_zero_weight_across_gap() -> None:
    """Whole vs chunked vs save/load across a gap and embargo are bit-identical,
    and zero-weight rows predict at their own decayed W while leaving the stream untouched."""
    df = _gap_frame(n_pre=30, gap=20.0, seed=53)
    hl = 5.0
    tau = 10.0

    for extra in (
        {"solve_every": 0.0, "max_rows_between_solves": 1},
        {},  # default weight-share schedule
        {"embargo": 10.0, "solve_every": 0.0, "max_rows_between_solves": 1},
        {"window_size": 15.0, "solve_every": 0.0, "max_rows_between_solves": 1},
    ):
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            clock="t",
            half_life=hl,
            gap_cap=100.0,
            ridge=0.01,
            coef_prior="pc",
            prior_weight=tau,
            coef_every=0.0,
            max_error_inflation=float("inf"),
            **extra,
        )
        whole = rp.ModelBank([spec]).fit_predict(df)["m"]

        # Chunk split right before the gap (at row 30) with save/load round-trip.
        b = rp.ModelBank([spec])
        p1 = b.fit_predict(df.slice(0, 30))["m"]
        b2 = rp.ModelBank.load_bytes(b.save_bytes())
        p2 = b2.fit_predict(df.slice(30, df.height - 30))["m"]
        reloaded = pl.concat([p1.to_frame(), p2.to_frame()])["m"]
        assert whole.equals(reloaded), f"save/load mismatch for {extra}"

        # Row-by-row chunks of 1.
        b1 = rp.ModelBank([spec])
        parts = [b1.fit_predict(df.slice(i, 1))["m"].to_frame() for i in range(df.height)]
        one_by_one = pl.concat(parts)["m"]
        assert whole.equals(one_by_one), f"1-row chunk mismatch for {extra}"

    # Zero-weight row inside the gap: predicted at its own decayed W, leaves later rows bit-exact.
    df_pos = df.with_columns(pl.lit(1.0).alias("w"))
    zw_row = df_pos.slice(30, 1).with_columns(
        pl.lit(float(df["t"][29]) + 10.0).alias("t"),
        pl.lit(0.0).alias("w"),
    )
    df_with_zw = pl.concat([df_pos.slice(0, 30), zw_row, df_pos.slice(30, df_pos.height - 30)])
    spec_w = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        weight="w",
        half_life=hl,
        gap_cap=100.0,
        ridge=0.01,
        coef_prior="pc",
        prior_weight=tau,
        solve_every=0.0,
        max_rows_between_solves=1,
        max_error_inflation=float("inf"),
    )
    out_pos = rp.ModelBank([spec_w]).fit_predict(df_pos)["m"]
    out_zw = rp.ModelBank([spec_w]).fit_predict(df_with_zw)["m"]

    # Zero-weight row at t = t[29] + 10 matches decayed oracle at that clock.
    x = np.column_stack([df["x0"].to_numpy(), df["x1"].to_numpy()])
    y = df["y"].to_numpy()
    t = df["t"].to_numpy()
    bp = np.array([-0.2, -0.4, 0.3])
    ref_zw_beta = _numpy_prior_solve(
        x[:30], y[:30], t[:30], np.ones(30), float(t[29]) + 10.0, hl, bp, tau, ridge=0.01
    )
    ref_zw_pred = float(np.array([1.0, x[30, 0], x[30, 1]]) @ ref_zw_beta)
    assert float(out_zw.struct.field("pred_y")[30]) == pytest.approx(
        ref_zw_pred, rel=1e-11, abs=1e-11
    )
    # Every positive-weight row after the zero-weight row is bit-identical to the stream without it.
    tail_pos = out_pos.struct.field("pred_y").slice(30).to_numpy()
    tail_zw = out_zw.struct.field("pred_y").slice(31).to_numpy()
    assert np.array_equal(tail_pos.view(np.uint64), tail_zw.view(np.uint64))


def test_multi_target_bank_predict_and_three_level_chain_across_gap() -> None:
    """Multi-target differing W_j, non-mutating Bank.predict after a gap, and 3-level prior_from."""
    rng = np.random.default_rng(77)
    n_pre = 35
    gap = 40.0
    t_pre = np.arange(float(n_pre))
    t_post = np.array([n_pre - 1.0 + gap, n_pre + gap])
    t = np.concatenate([t_pre, t_post])
    n = len(t)
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n)
    y0 = 0.5 + 2.0 * x0 - 1.0 * x1 + 0.05 * rng.standard_normal(n)
    y1_raw = -0.4 - 1.5 * x0 + 0.8 * x1 + 0.05 * rng.standard_normal(n)
    # Target y1 is missing on every odd pre-gap row so W_0 != W_1!
    y1: list[float | None] = [
        None if (i < n_pre and i % 2 == 1) else float(y1_raw[i]) for i in range(n)
    ]
    bp0 = np.array([-0.2, -0.3, 0.4])
    bp1 = np.array([0.8, 0.5, -0.6])
    hl = 8.0
    tau = 10.0

    # 1. Multi-target with differing per-target weights + Bank.predict non-mutation.
    df_mt = pl.DataFrame(
        {
            "t": t,
            "x0": x0,
            "x1": x1,
            "y0": y0,
            "y1": y1,
            "pc": [bp0.tolist() + bp1.tolist() for _ in range(n)],
        },
        schema_overrides={"pc": pl.List(pl.Float64)},
    )
    spec_mt = rp.spec.ewridge(
        "mt",
        targets=["y0", "y1"],
        features=["x0", "x1"],
        clock="t",
        half_life=hl,
        gap_cap=1000.0,
        ridge=0.05,
        coef_prior="pc",
        prior_weight=tau,
        solve_every=0.0,
        max_rows_between_solves=1,
        max_error_inflation=float("inf"),
    )
    bank = rp.ModelBank([spec_mt])
    bank.fit(df_mt.slice(0, n_pre))
    saved_before = bank.save_bytes()
    pr = bank.predict(df_mt.slice(n_pre, 1))["mt"]
    assert bank.save_bytes() == saved_before, "Bank.predict must not mutate state"

    x_pre = np.column_stack([x0[:n_pre], x1[:n_pre]])
    z_gap = np.array([1.0, x0[n_pre], x1[n_pre]])
    b0_ref = _numpy_prior_solve(
        x_pre, y0[:n_pre], t_pre, np.ones(n_pre), float(t[n_pre]), hl, bp0, tau, ridge=0.05
    )
    even = np.arange(0, n_pre, 2)
    b1_ref = _numpy_prior_solve(
        x_pre[even],
        y1_raw[even],
        t_pre[even],
        np.ones(len(even)),
        float(t[n_pre]),
        hl,
        bp1,
        tau,
        ridge=0.05,
    )
    assert float(pr.struct.field("pred_y0")[0]) == pytest.approx(float(z_gap @ b0_ref), rel=1e-11)
    assert float(pr.struct.field("pred_y1")[0]) == pytest.approx(float(z_gap @ b1_ref), rel=1e-11)

    # 2. Three-level chain (gp -> sec -> tick) where sec itself has prior_weight:
    # whole vs chunked + save/load across the gap is bit-identical!
    df_chain = pl.DataFrame(
        {
            "t": t,
            "sector": ["s0"] * n,
            "ticker": ["a" if i % 2 == 0 else "b" for i in range(n)],
            "x0": x0,
            "x1": x1,
            "y": y0,
        }
    )
    specs_chain = [
        rp.spec.ewridge(
            "gp",
            targets=["y"],
            features=["x0", "x1"],
            clock="t",
            half_life=hl,
            gap_cap=1000.0,
            ridge=0.1,
            solve_every=0.0,
            max_rows_between_solves=1,
            max_error_inflation=float("inf"),
        ),
        rp.spec.ewridge(
            "sec",
            targets=["y"],
            features=["x0", "x1"],
            clock="t",
            group="sector",
            half_life=hl,
            gap_cap=1000.0,
            ridge=0.05,
            prior_from="gp",
            prior_weight=6.0,
            solve_every=0.0,
            max_rows_between_solves=1,
            max_error_inflation=float("inf"),
        ),
        rp.spec.ewridge(
            "tick",
            targets=["y"],
            features=["x0", "x1"],
            clock="t",
            group="ticker",
            half_life=hl,
            gap_cap=1000.0,
            ridge=0.05,
            prior_from="sec",
            prior_weight=6.0,
            solve_every=0.0,
            max_rows_between_solves=1,
            max_error_inflation=float("inf"),
        ),
    ]
    b_whole = rp.ModelBank(specs_chain)
    o_whole = b_whole.fit_predict(df_chain)["tick"].struct.field("pred_y").to_numpy()
    b_ch = rp.ModelBank(specs_chain)
    c1 = b_ch.fit_predict(df_chain.slice(0, n_pre))["tick"].struct.field("pred_y").to_numpy()
    b_ch = rp.ModelBank.load_bytes(b_ch.save_bytes())
    c2 = (
        b_ch.fit_predict(df_chain.slice(n_pre, n - n_pre))["tick"].struct.field("pred_y").to_numpy()
    )
    assert np.array_equal(np.concatenate([c1, c2]).view(np.uint64), o_whole.view(np.uint64))
    assert b_ch.save_bytes() == b_whole.save_bytes()
