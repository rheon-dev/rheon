"""Linear equality constraints (R beta_slopes = r) on ewridge, rls, and gram.solve.

Holds constrained fits to:
- statsmodels ``GLM(Gaussian).fit_constrained`` and ``RecursiveLS(constraints=)``
  over a 50-seed oracle grid recorded in the oracle ledger;
- exact KKT optimality and exact projected covariance ``se_coef``,
  ``error_inflation``, and ``support_coef``;
- exact ``rls`` <-> ``ewridge(ridge_scale="sum")`` parity (<= 1e-12);
- ``gram.solve`` (single & multi-ridge, standardized, through-origin, within);
- hard rules: chunk invariance, save/load bit-identity, singular ``R A R'``
  withholding, and eager validation refusals.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

import ledger
from rheon import gram as rg
from rheon import polars as rp

TIER = "mixed"
GRID_SEEDS = range(50)


def _linear_frame(seed: int, n: int = 400, k: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(20_516 + seed)
    x = rng.normal(size=(n, k))
    x[:, 1] += 0.4 * x[:, 0]
    x[:, 2] += -0.3 * x[:, 1]
    beta_true = np.array([0.45, 0.35, 0.20]) if k == 3 else np.full(k, 1.0 / k)
    y = 0.8 + x @ beta_true + 0.35 * rng.normal(size=n)
    cols = {f"x{j}": x[:, j] for j in range(k)}
    cols["y"] = y
    return pl.DataFrame(cols)


def _sm_glm_constrained(
    x: np.ndarray,
    y: np.ndarray,
    r_mat: np.ndarray,
    rhs: np.ndarray,
    *,
    fit_intercept: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if fit_intercept:
        x_des = sm.add_constant(x, has_constant="add")
        r_full = np.hstack([np.zeros((r_mat.shape[0], 1)), r_mat])
    else:
        x_des = x
        r_full = r_mat
    res = sm.GLM(y, x_des, family=sm.families.Gaussian()).fit_constrained((r_full, rhs))
    return np.asarray(res.params, dtype=float), np.asarray(res.bse, dtype=float)


def _kkt_ridge_constrained(
    x: np.ndarray,
    y: np.ndarray,
    r_mat: np.ndarray,
    rhs: np.ndarray,
    ridge: float,
    *,
    fit_intercept: bool = True,
    ridge_scale: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Direct KKT solution for constrained ridge regression and projected A_c."""
    n, k = x.shape
    if fit_intercept:
        z = np.column_stack([np.ones(n), x])
        d = k + 1
        r_full = np.hstack([np.zeros((r_mat.shape[0], 1)), r_mat])
    else:
        z = x
        d = k
        r_full = r_mat
    q = r_mat.shape[0]
    if ridge_scale == "sum":
        h = z.T @ z + ridge * np.eye(d)
        b = z.T @ y
    else:
        h = (z.T @ z) / n
        pen = np.eye(d)
        if fit_intercept:
            pen[0, 0] = 0.0
        h = h + ridge * pen
        b = (z.T @ y) / n
    kkt = np.block([[h, r_full.T], [r_full, np.zeros((q, q))]])
    sol = np.linalg.solve(kkt, np.concatenate([b, rhs]))
    beta = sol[:d]
    h_inv = np.linalg.inv(h)
    m = r_full @ h_inv @ r_full.T
    a_c = h_inv - h_inv @ r_full.T @ np.linalg.solve(m, r_full @ h_inv)
    if ridge_scale == "mean":
        a_c = a_c / n
    return beta, a_c


@pytest.mark.parametrize("fit_intercept", [True, False])
def test_ewridge_matches_statsmodels_glm_constrained_and_rls_parity(fit_intercept: bool):
    df = _linear_frame(1, n=350, k=3)
    r_mat = np.array([[1.0, 1.0, 1.0], [1.0, -2.0, 0.0]])
    rhs = np.array([1.0, 0.1])
    x = df.select(["x0", "x1", "x2"]).to_numpy()
    y = df["y"].to_numpy()

    # Unpenalized ewridge (ridge=0, half_life=inf) matches statsmodels GLM.fit_constrained to 1e-12.
    spec_ols = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1", "x2"],
        half_life=float("inf"),
        ridge=0.0,
        fit_intercept=fit_intercept,
        constraints=(r_mat, rhs),
        solve_every=0.0,
        max_rows_between_solves=1,
        coef_every=0.0,
        emit_se_coef=True,
        emit_error_inflation=True,
    )
    bank_ols = rp.ModelBank([spec_ols])
    out_ols = bank_ols.fit_predict(df).unnest("m")
    got_beta = np.asarray(out_ols["coef"].drop_nulls()[-1].to_list(), dtype=float)
    sm_beta, _ = _sm_glm_constrained(x, y, r_mat, rhs, fit_intercept=fit_intercept)
    np.testing.assert_allclose(got_beta, sm_beta, rtol=1e-11, atol=1e-11)

    # Verify projected se_coef = sigma * sqrt(diag(A_c)).
    kkt_beta, a_c = _kkt_ridge_constrained(
        x, y, r_mat, rhs, 0.0, fit_intercept=fit_intercept, ridge_scale="mean"
    )
    np.testing.assert_allclose(got_beta, kkt_beta, rtol=1e-11, atol=1e-11)
    # Under default `error_inflation_form="bound"` (RDG-03), `sigma_y` carries
    # predictive scale `eps_bound * sqrt(S)` while `se_coef` carries noise scale
    # `sqrt(S) * sqrt(diag(A_c))`, with constrained `edf = k_total - n_constraints`.
    spec_sig = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1", "x2"],
        half_life=float("inf"),
        ridge=0.0,
        fit_intercept=fit_intercept,
        constraints=(r_mat, rhs),
        solve_every=0.0,
        max_rows_between_solves=1,
        coef_every=0.0,
        emit_sigma=True,
        emit_se_coef=True,
    )
    out_sig = rp.ModelBank([spec_sig]).fit_predict(df).unnest("m")
    sigma_last = float(out_sig["sigma_y"].drop_nulls()[-1])
    edf = (x.shape[1] + int(fit_intercept)) - r_mat.shape[0]
    n_prev = float(df.height - 1)
    eps_bound = float(np.sqrt(1.0 + edf / (n_prev - edf - 1.0)))
    noise_sd_last = sigma_last / eps_bound
    se_last = np.asarray(out_sig["se_coef"].drop_nulls()[-1].to_list(), dtype=float)
    np.testing.assert_allclose(
        se_last, noise_sd_last * np.sqrt(np.maximum(np.diag(a_c), 0.0)), rtol=1e-11, atol=1e-12
    )

    # Exact parity between rls and ewridge(ridge_scale="sum") under decay & weights.
    # Use matching warm-up gates (`min_weight=0.0`, no error-inflation gate) so both
    # models fold the exact same residuals into `sigma` from the same first row,
    # and `ewridge`'s in-sample form, which folds them raw and solves first at a
    # weight, as `rls`, which keeps no such form, does. The weight is constant
    # (not 1): both priors are `0.5` rows of the rows' mean weight, which
    # `ewridge` adds at the solve and `rls` holds in its factor, re-sized only
    # once the mean has moved by about 0.001 of a prediction's standard error
    # (task 788), so the two are one system to the rounding where the mean
    # does not move; at uneven weights they agree within that lag
    # (`tests/test_rls.py`).
    df_w = df.with_columns(w=pl.lit(1.75))
    s_ew = rp.spec.ewridge(
        "ew",
        targets=["y"],
        features=["x0", "x1", "x2"],
        half_life=45.0,
        ridge=0.5,
        ridge_scale="sum",
        fit_intercept=fit_intercept,
        weight="w",
        min_weight=0.0,
        max_error_inflation=float("inf"),
        error_inflation_form="in_sample",
        constraints=(r_mat, rhs),
        solve_every=0.0,
        max_rows_between_solves=1,
        coef_every=0.0,
        emit_se_coef=True,
        emit_error_inflation=True,
    )
    s_rls = rp.spec.rls(
        "rls",
        targets=["y"],
        features=["x0", "x1", "x2"],
        half_life=45.0,
        delta=0.5,
        fit_intercept=fit_intercept,
        weight="w",
        min_weight=0.0,
        constraints=(r_mat, rhs),
        coef_every=0.0,
        emit_se_coef=True,
        emit_error_inflation=True,
    )
    both = rp.ModelBank([s_ew, s_rls]).fit_predict(df_w)
    ew = both.select("ew").unnest("ew")
    rl = both.select("rls").unnest("rls")
    # Compare after warm-up (row 20 onward).
    np.testing.assert_allclose(
        ew["pred_y"].to_numpy()[20:], rl["pred_y"].to_numpy()[20:], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        ew["error_inflation_y"].to_numpy()[20:],
        rl["error_inflation_y"].to_numpy()[20:],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ew["coef"].drop_nulls()[-1].to_list(),
        rl["coef"].drop_nulls()[-1].to_list(),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ew["se_coef"].drop_nulls()[-1].to_list(),
        rl["se_coef"].drop_nulls()[-1].to_list(),
        rtol=1e-12,
        atol=1e-12,
    )
    ew_sup = np.asarray(ew["support_coef"].drop_nulls()[-1].to_list(), dtype=float)
    slope_sup = ew_sup[int(fit_intercept) :]
    if fit_intercept:
        assert np.isnan(ew_sup[0])
    assert np.all(np.isfinite(slope_sup))
    assert np.all((slope_sup >= -1e-12) & (slope_sup <= 1.0 + 1e-12))
    assert slope_sup.sum() <= (3 - r_mat.shape[0]) + 1e-9


def test_rls_matches_statsmodels_recursive_ls_constrained():
    """Undecayed RLS with small delta matches statsmodels RecursiveLS(constraints=)."""
    import pandas as pd

    df = _linear_frame(5, n=300, k=3)
    r_mat = np.array([[1.0, 1.0, 1.0]])
    rhs = np.array([1.0])
    x = df.select(["x0", "x1", "x2"]).to_numpy().copy()
    y = pd.Series(df["y"].to_numpy().copy())
    x_des = sm.add_constant(x, has_constant="add")
    r_full = np.hstack([np.zeros((1, 1)), r_mat])

    sm_rls = sm.RecursiveLS(y, x_des, constraints=(r_full, rhs)).fit()
    spec = rp.spec.rls(
        "m",
        targets=["y"],
        features=["x0", "x1", "x2"],
        half_life=float("inf"),
        delta=1e-10,
        constraints=(r_mat, rhs),
        coef_every=0.0,
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    got = np.asarray(out["coef"].drop_nulls()[-1].to_list(), dtype=float)
    np.testing.assert_allclose(got, sm_rls.params.to_numpy(), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_gram_solve_constraints_matches_ewridge_and_kkt(standardize: bool, fit_intercept: bool):
    df = _linear_frame(9, n=250, k=3)
    r_mat = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0]])
    rhs = np.array([1.0, 0.25])
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1", "x2"],
        half_life=float("inf"),
        ridge=[0.0, 0.2],
        standardize=standardize,
        fit_intercept=fit_intercept,
        constraints=(r_mat, rhs),
        solve_every=0.0,
        max_rows_between_solves=1,
        coef_every=0.0,
    )
    bank = rp.ModelBank([spec])
    bank.fit(df)
    g = bank.gram("m")[0]
    solved = rg.solve(
        g,
        ridge=[0.0, 0.2],
        standardize=standardize,
        constraints=(r_mat, rhs),
    )
    live = bank.coef("m")
    for idx, r_val in enumerate((0.0, 0.2)):
        sub_l = live.filter(pl.col("ridge") == r_val).sort("position")
        assert g["columns"] == sub_l["term"].to_list()
        np.testing.assert_allclose(solved[idx], sub_l["coef"].to_numpy(), rtol=1e-11, atol=1e-11)


def test_chunk_invariance_save_load_and_singular_constraint():
    df = _linear_frame(12, n=250, k=3)
    r_mat = [[1.0, 1.0, 1.0]]
    rhs = [1.0]
    for builder, extra in (
        (rp.spec.ewridge, {"ridge": 0.05, "solve_every": 0.0, "max_rows_between_solves": 1}),
        (rp.spec.rls, {"delta": 0.5}),
    ):
        spec = builder(
            "m",
            targets=["y"],
            features=["x0", "x1", "x2"],
            half_life=40.0,
            constraints=(r_mat, rhs),
            coef_every=0.0,
            emit_se_coef=True,
            emit_error_inflation=True,
            **extra,
        )
        whole = rp.ModelBank([spec]).fit_predict(df).unnest("m")
        b_c = rp.ModelBank([spec])
        chunked = pl.concat(
            [b_c.fit_predict(df.slice(i, 29)) for i in range(0, df.height, 29)]
        ).unnest("m")
        cols = ["pred_y", "coef", "se_coef", "error_inflation_y"]
        if "support_coef" in whole.columns:
            cols.append("support_coef")
        for col in cols:
            assert chunked[col].equals(whole[col], null_equal=True), col

        b1 = rp.ModelBank([spec])
        p1 = b1.fit_predict(df.slice(0, 140))
        b2 = rp.ModelBank.load_bytes(b1.save_bytes())
        p2 = b2.fit_predict(df.slice(140))
        resumed = pl.concat([p1, p2]).unnest("m")
        for col in cols:
            assert resumed[col].equals(whole[col], null_equal=True), col

    # Constant constrained column under standardize=True -> R A R' singular -> withheld!
    df_const = df.with_columns(pl.lit(3.0).alias("x0"))
    spec_sing = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1", "x2"],
        half_life=float("inf"),
        standardize=True,
        constraints=([[1.0, 0.0, 0.0]], [1.0]),
        solve_every=0.0,
        max_rows_between_solves=1,
    )
    bank_sing = rp.ModelBank([spec_sing])
    out_sing = bank_sing.fit_predict(df_const).unnest("m")
    assert out_sing["pred_y"].null_count() == df_const.height


def test_constraints_validation_refusals():
    base = dict(targets=["y"], features=["x0", "x1", "x2"], half_life=50.0)
    # Empty constraint matrix.
    with pytest.raises(ValueError, match="at least 1 row"):
        rp.spec.ewridge("m", **base, constraints=([], []))
    # Shape mismatch.
    with pytest.raises(ValueError, match="must have 3 entries"):
        rp.spec.ewridge("m", **base, constraints=([[1.0, 1.0]], [1.0]))
    with pytest.raises(ValueError, match="one entry per row"):
        rp.spec.ewridge("m", **base, constraints=([[1.0, 1.0, 1.0]], [1.0, 2.0]))
    # Rank-deficient rows.
    with pytest.raises(ValueError, match="full row rank"):
        rp.spec.ewridge("m", **base, constraints=([[1.0, 2.0, 0.0], [2.0, 4.0, 0.0]], [1.0, 2.0]))
    # Zero row.
    with pytest.raises(ValueError, match="zero"):
        rp.spec.rls("m", **base, constraints=([[0.0, 0.0, 0.0]], [0.0]))
    # q > k.
    with pytest.raises(ValueError, match="at most"):
        rp.spec.rls(
            "m",
            **base,
            constraints=(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
                [0.0, 0.0, 0.0, 1.0],
            ),
        )
    # Refused beside feature_sets.
    with pytest.raises(ValueError, match="feature_sets"):
        rp.spec.ewridge(
            "m",
            **base,
            feature_sets={"a": ["x0", "x1"]},
            constraints=([[1.0, 1.0, 1.0]], [1.0]),
        )
    # Also validated in gram.solve.
    df = _linear_frame(0, n=50, k=3)
    bank = rp.ModelBank([rp.spec.ewridge("m", **base)])
    bank.fit(df)
    g = bank.gram("m")[0]
    with pytest.raises(ValueError, match="full row rank"):
        rg.solve(g, constraints=([[1.0, 2.0, 0.0], [2.0, 4.0, 0.0]], [1.0, 2.0]))


def test_gram_solve_constraints_on_a_feature_subset_is_the_kkt_solve():
    """Review 584, P6-15: ``constraints`` beside ``features=`` (a subset of
    the Gram's columns) and a ridge grid, held to the KKT system of the
    constrained least squares on the rows themselves (numpy's LU, no
    arithmetic shared with the Gram's Cholesky)."""
    df = _linear_frame(21, n=300, k=3)
    spec = rp.spec.ewridge("m", targets=["y"], features=["x0", "x1", "x2"], half_life=float("inf"))
    bank = rp.ModelBank([spec])
    bank.fit(df)
    g = bank.gram("m")[0]
    x = df.select("x0", "x2").to_numpy()
    y = df["y"].to_numpy()
    r_mat = np.array([[1.0, 2.0]])
    rhs = np.array([0.5])
    a = np.column_stack([np.ones(len(y)), x])
    kkt = np.zeros((4, 4))
    kkt[:3, :3] = a.T @ a
    kkt[3, 1:3] = r_mat[0]
    kkt[1:3, 3] = r_mat[0]
    want = np.linalg.solve(kkt, np.concatenate([a.T @ y, rhs]))[:3]
    got = rg.solve(g, ridge=[0.0, 0.0], features=["x0", "x2"], constraints=(r_mat, rhs))
    assert g["columns"][1:] == ["x0", "x1", "x2"]
    for beta in got:
        # Over all the Gram's columns, the intercept first, x1 left out at 0.
        coef = np.asarray(beta, dtype=float)
        assert coef[2] == 0.0
        kept = coef[[0, 1, 3]]
        np.testing.assert_allclose(kept[1:] @ r_mat[0], rhs[0], atol=1e-12)
        np.testing.assert_allclose(kept, want, rtol=1e-9, atol=1e-10)


_ONE_RULE_CASES = [
    # (R, r): rows a hair apart are independent to a spec, and so to the solve.
    ([[1.0, 1.0, 0.0], [1.0, 1.0, 1e-15]], [1.0, 1.0]),
    # Booleans are not numbers to a spec's annotation.
    ([[True, False, False]], [1.0]),
    # One axis of R, a scalar r, text.
    ([1.0, 1.0, 0.0], [1.0]),
    ([[1.0, 1.0, 0.0]], 1.0),
    ("R", [1.0]),
    # A row and its right-hand side at any scale are one constraint.
    ([[1e200, 1e200, 0.0]], [1e200]),
    ([[1e-200, 1e-200, 0.0]], [1e-200]),
    ([[float("nan"), 1.0, 0.0]], [1.0]),
    ([[0.0, 0.0, 0.0]], [0.0]),
]


@pytest.mark.parametrize("case", range(len(_ONE_RULE_CASES)))
def test_gram_solve_and_a_spec_check_constraints_by_one_rule(case: int):
    """Review 584, P6-9: ``gram.solve`` checked ``constraints`` with a second
    implementation, which refused rows a spec accepts and accepted Booleans
    a spec refuses. Now one rule: each pair is refused by both, as the same
    exception type, or accepted by both; and a row at 1e200 or 1e-200, whose
    norm is finite though its square is not, is one constraint for both."""
    pair = _ONE_RULE_CASES[case]
    base = dict(targets=["y"], features=["x0", "x1", "x2"], half_life=50.0)
    df = _linear_frame(0, n=50, k=3)
    bank = rp.ModelBank([rp.spec.ewridge("m", **base)])
    bank.fit(df)
    g = bank.gram("m")[0]
    spec_error: type[Exception] | None = None
    try:
        rp.spec.ewridge("c", **base, constraints=pair)
    except (TypeError, ValueError) as e:
        spec_error = TypeError if isinstance(e, TypeError) else ValueError
    solve_error: type[Exception] | None = None
    try:
        beta = rg.solve(g, constraints=pair)
    except (TypeError, ValueError) as e:
        solve_error = TypeError if isinstance(e, TypeError) else ValueError
    assert spec_error == solve_error, (pair, spec_error, solve_error)
    if solve_error is None and case in (5, 6):
        unit = rg.solve(g, constraints=([[1.0, 1.0, 0.0]], [1.0]))
        np.testing.assert_allclose(np.asarray(beta), np.asarray(unit), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 50-seed oracle grid + ledger guard against statsmodels GLM.fit_constrained
# ---------------------------------------------------------------------------

_GRID_R = np.array([[1.0, 1.0, 1.0], [1.0, -2.0, 0.0]])
_GRID_RHS = np.array([1.0, 0.15])


def _grid_rheon_outputs() -> list[tuple[list[float], list[float], list[float]]]:
    out = []
    for seed in GRID_SEEDS:
        df = _linear_frame(seed, n=400, k=3)
        s_ew = rp.spec.ewridge(
            "ew",
            targets=["y"],
            features=["x0", "x1", "x2"],
            half_life=float("inf"),
            ridge=0.0,
            constraints=(_GRID_R, _GRID_RHS),
            solve_every=0.0,
            max_rows_between_solves=1,
            coef_every=0.0,
        )
        s_rls = rp.spec.rls(
            "rls",
            targets=["y"],
            features=["x0", "x1", "x2"],
            half_life=float("inf"),
            delta=1e-10,
            constraints=(_GRID_R, _GRID_RHS),
            coef_every=0.0,
        )
        bank = rp.ModelBank([s_ew, s_rls])
        res = bank.fit_predict(df)
        ew_beta = res.select("ew").unnest("ew")["coef"].drop_nulls()[-1].to_list()
        rls_beta = res.select("rls").unnest("rls")["coef"].drop_nulls()[-1].to_list()
        g_beta = rg.solve(bank.gram("ew")[0], ridge=0.0, constraints=(_GRID_R, _GRID_RHS)).tolist()
        out.append((ew_beta, rls_beta, g_beta))
    return out


ledger.guard(
    "linear_constraints_oracle",
    _grid_rheon_outputs,
    oracles=["statsmodels"],
    bits=52,
)


@pytest.mark.oracle_grid(
    reason="50 seeds of 400 rows comparing constrained ewridge, rls, and gram.solve to statsmodels"
)
def test_linear_constraints_match_statsmodels_over_50_seeds():
    rheon_vals = _grid_rheon_outputs()
    ew_errs, rls_errs, gram_errs = [], [], []
    for seed, (ew_b, rls_b, g_b) in zip(GRID_SEEDS, rheon_vals, strict=True):
        df = _linear_frame(seed, n=400, k=3)
        x = df.select(["x0", "x1", "x2"]).to_numpy()
        y = df["y"].to_numpy()
        want, _ = _sm_glm_constrained(x, y, _GRID_R, _GRID_RHS, fit_intercept=True)
        scale = float(np.linalg.norm(want))
        ew_errs.append(float(np.linalg.norm(np.asarray(ew_b) - want)) / scale)
        rls_errs.append(float(np.linalg.norm(np.asarray(rls_b) - want)) / scale)
        gram_errs.append(float(np.linalg.norm(np.asarray(g_b) - want)) / scale)

    ledger.record("linear_constraints_oracle", "ewridge_rel_err", ew_errs, floor=1e-12)
    ledger.record("linear_constraints_oracle", "rls_rel_err", rls_errs, floor=1e-8)
    ledger.record("linear_constraints_oracle", "gram_solve_rel_err", gram_errs, floor=1e-12)

    assert max(ew_errs) < 1e-11
    assert max(rls_errs) < 1e-7
    assert max(gram_errs) < 1e-11
