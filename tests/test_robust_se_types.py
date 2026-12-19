"""Heteroskedasticity-consistent standard errors' two members on ewridge
and rls, and huber's M-estimator sandwich (review 584, M10-3 to M10-5,
M10-10).

``se_coef_hc0`` is 2.0.0's column on every spec: the sandwich at the raw
out-of-sample residual's meat, HC3's numbers in MacKinnon and White's
taxonomy. ``se_coef_hc2`` divides each residual by the row's own error
inflation, unbiased for the noise under the fit as it is. Held to:
- the definitions replayed from the stream's own residuals and inflations
  (to 1e-11), and ``hc0`` the same column with or without ``robust_se_types``;
- a Monte Carlo of the coefficients' true spread under decay, where
  statsmodels has no member to compare: ``hc2`` reads it, ``hc0`` above it;
- statsmodels ``OLS.fit(cov_type="HC3")`` and ``"HC2"`` over a 50-seed grid
  of 3,000 rows (where the members are within 0.5% of each other, so the
  grid holds the level and the Monte Carlo tells the members apart; at
  high leverage the online residuals part from the batch fit's by tens of
  percent, members aside);
- huber's sandwich against statsmodels ``RLM``'s ψ and ψ' at its fit;
- quantile's sandwich against statsmodels ``QuantReg``'s ``vcov="robust"``
  (Epanechnikov kernel, Hall and Sheather's bandwidth);
- the cluster member against statsmodels ``OLS``'s ``cov_type="cluster"``,
  each session a cluster;
- chunk invariance, save/load, feature sets, HAC beside both members, and
  ``max_state_bytes``.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

import ledger
from reference import own_size_after, resize_due
from rheon import polars as rp

TIER = "mixed"
GRID_SEEDS = range(50)


def _heteroskedastic_frame(seed: int, n: int = 1_500, k: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(10_512 + seed)
    x = rng.normal(size=(n, k))
    beta = np.linspace(1.5, -0.8, k)
    sigma = 0.4 + 0.8 * np.abs(x[:, 0]) + 0.3 * x[:, 1] ** 2
    y = 0.5 + x @ beta + sigma * rng.normal(size=n)
    cols = {f"x{j}": x[:, j] for j in range(k)}
    cols["y"] = y
    return pl.DataFrame(cols)


def _last_list(col: pl.Series) -> np.ndarray:
    vals = col.drop_nulls()
    assert vals.len() > 0
    return np.asarray(vals[-1].to_list(), dtype=float)


def _run_variants(
    df: pl.DataFrame,
    *,
    kind: str = "ewridge",
    types: list[str] | None = None,
    **kw,
) -> pl.DataFrame:
    features = [c for c in df.columns if c.startswith("x")]
    builder = rp.spec.ewridge if kind == "ewridge" else rp.spec.rls
    extra = {"ridge": 0.0} if kind == "ewridge" else {"delta": 1e-6}
    extra.update(kw)
    if types is not None:
        extra["robust_se_types"] = types
    spec = builder(
        "m",
        targets=["y"],
        features=features,
        half_life=extra.pop("half_life", float("inf")),
        emit_robust_se=True,
        coef_every=0.0,
        **extra,
    )
    return rp.ModelBank([spec]).fit_predict(df).unnest("m")


def test_hc0_is_2_0_0s_column_with_or_without_robust_se_types():
    """``se_coef_hc0`` is one quantity on every spec: 2.0.0's out-of-sample
    meat, to the bit, whether ``robust_se_types`` is left out, lists
    ``"hc0"`` alone, or lists it beside ``"hc2"`` (review 584, M10-4: on the
    build before, ``["hc0"]`` named another quantity by the same column)."""
    df = _heteroskedastic_frame(0, n=400, k=3)
    legacy = _run_variants(df, half_life=80.0, ridge=1e-6)
    named = _run_variants(df, half_life=80.0, ridge=1e-6, types=["hc0"])
    both = _run_variants(df, half_life=80.0, ridge=1e-6, types=["hc0", "hc2"])
    assert "se_coef_hc2" not in legacy.columns and "se_coef_hc2" not in named.columns
    assert "se_coef_hc2" in both.columns
    for other in (named, both):
        assert legacy["se_coef_hc0"].equals(other["se_coef_hc0"], null_equal=True)


@pytest.mark.parametrize("kind", ["ewridge", "rls"])
def test_hc0_and_hc2_are_their_definitions(kind: str):
    """On a weighted, decayed stream, ``hc0`` and ``hc2`` match the sandwich
    replayed from the stream's own out-of-sample residuals and error
    inflations to 1e-11: the bread ``B = Σ λ^age w z z'`` over every row the
    fit learned, the meats ``M₀ = Σ λ^(2 age) w² e² z z'`` and ``M₂`` the
    same at ``(e / ε)²`` over the rows from readiness with a residual (and
    an inflation), each read times the squared weight of the bread's rows
    over its own; ``hc2`` below ``hc0`` (every inflation is above 1). The
    bread is the matrix the fit inverts: ``rls``'s carries what is left of
    its prior, ``δ`` times the decays it has aged by (review 1211, LIN-02),
    in rows of the mean weight its factor's prior was sized at (task 788)."""
    rng = np.random.default_rng(51201)
    n, k = 300, 3
    x = rng.normal(size=(n, k))
    y = 0.4 + x @ np.array([1.2, -0.7, 0.5]) + (0.5 + np.abs(x[:, 0])) * rng.normal(size=n)
    w = rng.uniform(0.5, 2.0, size=n)
    w[::23] = 0.0
    df = pl.DataFrame({f"x{j}": x[:, j] for j in range(k)} | {"y": y, "w": w})

    hl = 60.0
    lam = 0.5 ** (1.0 / hl)
    out = _run_variants(
        df,
        kind=kind,
        half_life=hl,
        weight="w",
        types=["hc0", "hc2"],
        emit_error_inflation=True,
    )
    resids = out["resid_y"].to_numpy()
    infl = out["error_inflation_y"].fill_null(np.nan).to_numpy()
    settled = out["settled_frac"].to_numpy()
    p = k + 1
    bread = np.zeros((p, p))
    m0 = np.zeros((p, p))
    m2 = np.zeros((p, p))
    s_all = s0 = s2 = 0.0
    # The prior's share left: one decay a learned row after the first.
    faded, seen = 1.0, False
    held, mean, sized, taught = 0.0, 1.0, 1.0, False
    for i in range(n):
        wi, ei = w[i], resids[i]
        # Every learned row of positive weight folds into the bread; the
        # meats fold once ready (95% settled), a row with a residual.
        if wi == 0.0:
            continue
        bread *= lam
        faded *= lam if seen else 1.0
        seen = True
        m0 *= lam * lam
        m2 *= lam * lam
        s_all, s0, s2 = (lam * lam * v for v in (s_all, s0, s2))
        z = np.concatenate([[1.0], x[i]])
        bread += wi * np.outer(z, z)
        aged = lam * held
        held = aged + wi
        mean = own_size_after(mean, aged, wi)
        if not taught or resize_due(1e-6, faded, mean, sized, held / mean):
            sized = mean
        taught = True
        s_all += wi * wi
        ready = np.isfinite(settled[i]) and settled[i] >= 0.95 - 1e-15 and np.isfinite(ei)
        if ready:
            m0 += (wi * ei) ** 2 * np.outer(z, z)
            s0 += wi * wi
            if np.isfinite(infl[i]) and infl[i] >= 1.0:
                m2 += (wi * ei / infl[i]) ** 2 * np.outer(z, z)
                s2 += wi * wi

    if kind == "rls":
        bread += 1e-6 * faded * sized * np.eye(p)
    binv = np.linalg.inv(bread)
    ref = {
        "hc0": np.sqrt(np.diag(binv @ m0 @ binv) * s_all / s0),
        "hc2": np.sqrt(np.diag(binv @ m2 @ binv) * s_all / s2),
    }
    got = {t: _last_list(out[f"se_coef_{t}"]) for t in ("hc0", "hc2")}
    for t in ("hc0", "hc2"):
        np.testing.assert_allclose(got[t], ref[t], rtol=1e-11, atol=1e-12)
    assert np.all(got["hc2"] < got["hc0"])


@pytest.mark.extended(reason="2,000 streams of 300 rows through the bank")
def test_hc2_reads_the_coefficients_true_spread_under_decay():
    """**Under decay ``hc2`` is unbiased for the coefficients' variance**,
    which statsmodels has no member for (review 584, M10-5, M10-10). 2,000
    streams of 300 rows, an intercept and three features, one noise
    variance, a half-life of 20 rows, every-row unpenalized solves: the
    mean of each ``se_coef_hc2**2`` over the variance of the final
    coefficients across the streams is 0.97 to 1.01 (measured 2026-12-01,
    macOS arm64), held within 10% (the variance's own sampling error is
    about 3%); ``hc0``'s is 1.07 to 1.09, above it in every coefficient.
    The in-sample members the build before offered read 0.77 (HC0), 0.83
    (HC1) and 0.92 (HC2) of it on the review's replica."""
    n, k, reps = 300, 3, 2000
    rng = np.random.default_rng(584)
    frames = []
    for r in range(reps):
        x = rng.normal(size=(n, k))
        y = 0.5 + x @ [1.0, -0.5, 0.3] + rng.normal(size=n)
        frames.append(pl.DataFrame({f"x{j}": x[:, j] for j in range(k)} | {"y": y, "g": [r] * n}))
    df = pl.concat(frames)
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=[f"x{j}" for j in range(k)],
        group="g",
        half_life=20.0,
        ridge=0.0,
        solve_every=0.0,
        max_rows_between_solves=1,
        emit_robust_se=True,
        robust_se_types=["hc0", "hc2"],
        coef_every=0.0,
        min_weight=0.0,
        max_error_inflation=float("inf"),
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m").with_columns(g=df["g"])
    last = out.group_by("g", maintain_order=True).last()
    coef = np.array(last["coef"].to_list())
    true = coef.var(axis=0, ddof=1)
    hc0 = (np.array(last["se_coef_hc0"].to_list()) ** 2).mean(axis=0) / true
    hc2 = (np.array(last["se_coef_hc2"].to_list()) ** 2).mean(axis=0) / true
    print({"hc0": np.round(hc0, 3).tolist(), "hc2": np.round(hc2, 3).tolist()})
    assert np.all(np.abs(hc2 - 1.0) < 0.1), hc2
    assert np.all(hc0 > hc2), (hc0, hc2)


def test_hubers_sandwich_is_rlms_at_its_fit():
    """huber's ``se_coef_hc0`` is its M-estimator's sandwich (review 584,
    M10-3): ``B = Σ ψ'(r) z z'``, ``M = Σ (s ψ(r))² z z'`` at ``r = e/s``,
    computed by hand from statsmodels ``RLM``'s fit, scale and its
    ``HuberT`` norm's ``psi`` and ``psi_deriv``, on 5,000 rows of t(3)
    noise with no decay: the definition's three lines by hand and the rest
    the library's. The bank scores each row out of sample at the cut it had
    then, and folds no row before its target has a scale; the two agree to
    1.4% (measured 2026-12-01), held at 5%. Under t(2) noise, of infinite
    variance, the first rows' cuts (a scale of 21 at row 10, read from an
    unfit model's residuals) leave the online fit's sandwich up to 14% above
    the batch fit's: that is the online fit's own variance, whose first
    rows keep their weights. The least-squares sandwich on the same rows
    reads above both, which the test holds too, so it cannot pass on a
    model that ignored the loss."""
    rng = np.random.default_rng(5843)
    n, k = 5_000, 2
    x = rng.normal(size=(n, k))
    y = 0.3 + x @ [1.0, -0.6] + rng.standard_t(3, size=n)
    df = pl.DataFrame({f"x{j}": x[:, j] for j in range(k)} | {"y": y})
    spec = rp.spec.huber(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=float("inf"),
        emit_robust_se=True,
        coef_every=0.0,
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    got = _last_list(out["se_coef_hc0"])
    # The builder's default cut under the default norm, statsmodels' too.
    delta = 1.345
    X = sm.add_constant(x)
    norm = sm.robust.norms.HuberT(t=delta)
    fit = sm.RLM(y, X, M=norm).fit()
    r = fit.resid / fit.scale
    bread = (X * norm.psi_deriv(r)[:, None]).T @ X
    meat = (X * ((fit.scale * norm.psi(r)) ** 2)[:, None]).T @ X
    binv = np.linalg.inv(bread)
    want = np.sqrt(np.diag(binv @ meat @ binv))
    ols = sm.OLS(y, X).fit(cov_type="HC0").bse
    rel = np.abs(got - want) / want
    print({"rel": np.round(rel, 4).tolist(), "ols_over": np.round(ols / want, 3).tolist()})
    assert np.all(rel < 0.05), rel
    assert np.all(ols > 1.1 * want), (ols, want)


@pytest.mark.parametrize("tau", [0.5, 0.25, 0.8])
def test_quantiles_sandwich_is_quantregs(tau):
    """quantile's ``se_coef_hc0`` is statsmodels ``QuantReg``'s
    ``vcov="robust"`` sandwich (review 584, M10-3): the scores ``τ − 1{e ≤
    0}`` over the Gram, the whole over the errors' density at the quantile,
    an Epanechnikov kernel at Hall and Sheather's bandwidth. 5,000 rows of
    heteroskedastic t(3) noise, no decay. The bank's density is the
    recursive kernel estimate of its out-of-sample residuals, each row's
    term at the bandwidth of the rows up to it, and its quartiles are read
    from sketches; statsmodels' is the final fit's in-sample residuals at
    one bandwidth. The two agree within 3.4% at the levels 0.5, 0.25 and
    0.8 (measured 2026-12-02), held at 10%; the least-squares sandwich of
    the same rows, held apart at ``tau`` = 0.5, keeps the test from passing
    on a model that ignored the loss."""
    rng = np.random.default_rng(5844)
    n, k = 5_000, 2
    x = rng.normal(size=(n, k))
    y = 0.3 + x @ [1.0, -0.6] + (1.0 + 0.3 * np.abs(x[:, 0])) * rng.standard_t(3, size=n)
    df = pl.DataFrame({f"x{j}": x[:, j] for j in range(k)} | {"y": y})
    spec = rp.spec.quantile(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        quantile=tau,
        half_life=float("inf"),
        emit_robust_se=True,
        coef_every=0.0,
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    got = _last_list(out["se_coef_hc0"])
    X = sm.add_constant(x)
    from statsmodels.regression.quantile_regression import QuantReg

    want = QuantReg(y, X).fit(q=tau, vcov="robust", kernel="epa", bandwidth="hsheather").bse
    rel = np.abs(got - want) / want
    print({"tau": tau, "rel": np.round(rel, 4).tolist()})
    assert np.all(rel < 0.10), rel
    if tau == 0.5:
        ols = sm.OLS(y, X).fit(cov_type="HC0").bse
        assert np.all(np.abs(ols / want - 1.0) > 0.12), (ols, want)


def _clustered_frame(seed: int, n: int = 4_000) -> tuple[pl.DataFrame, np.ndarray]:
    """Rows in sessions of 1 to 30 rows, each sharing a shock and a level of
    the first feature: the errors correlate within a session."""
    rng = np.random.default_rng(10_513 + seed)
    sizes = []
    while sum(sizes) < n:
        sizes.append(int(rng.integers(1, 31)))
    g = np.repeat(np.arange(len(sizes)), sizes)[:n]
    shock = rng.normal(size=len(sizes))[g]
    level = rng.normal(size=len(sizes))[g]
    x0 = level + 0.5 * rng.normal(size=n)
    x1 = rng.normal(size=n)
    y = 0.5 + 1.2 * x0 - 0.7 * x1 + shock + 0.5 * rng.normal(size=n)
    return pl.DataFrame({"x0": x0, "x1": x1, "y": y, "s": g}), g


def test_cluster_member_is_statsmodels_cluster():
    """``se_coef_cluster`` is the cluster-robust sandwich, each session a
    cluster (review 584, M10-3): statsmodels ``OLS.fit(cov_type="cluster",
    cov_kwds={"groups": g, "use_correction": False})`` on the same rows,
    sorted by session. ewridge at ridge 0, no decay, 4,000 rows in sessions
    of 1 to 30 rows sharing a shock and a feature's level. The bank's meat
    is of the out-of-sample residuals, statsmodels' of the final fit's;
    they agree within 1.6% (measured 2026-12-02), held at 5%. A session that
    shares its shock makes the cluster member read well above ``hc0``,
    which the test holds too, so it cannot pass on a meat that ignored the
    clusters."""
    df, g = _clustered_frame(0)
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        ridge=0.0,
        half_life=float("inf"),
        session="s",
        session_gap=1.0,
        emit_robust_se=True,
        robust_se_types=["hc0", "cluster"],
        coef_every=0.0,
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    got = _last_list(out["se_coef_cluster"])
    hc0 = _last_list(out["se_coef_hc0"])
    X = sm.add_constant(df.select(["x0", "x1"]).to_numpy())
    want = (
        sm.OLS(df["y"].to_numpy(), X)
        .fit(cov_type="cluster", cov_kwds={"groups": g, "use_correction": False})
        .bse
    )
    rel = np.abs(got - want) / want
    print({"rel": np.round(rel, 4).tolist(), "over_hc0": np.round(got / hc0, 2).tolist()})
    assert np.all(rel < 0.05), rel
    assert got[0] > 2.0 * hc0[0] and got[1] > 2.0 * hc0[1], (got, hc0)


def test_quantile_and_cluster_chunk_invariance_and_save_load():
    """The quantile sandwich and the cluster member are chunk invariant and
    continue to the bit through a save and load, with sessions that cross
    the chunks' edges; the cluster member under decay and beside HAC
    lags."""
    df, _ = _clustered_frame(1, n=600)
    specs = [
        rp.spec.quantile(
            "q",
            targets=["y"],
            features=["x0", "x1"],
            quantile=0.3,
            half_life=30.0,
            session="s",
            session_gap=1.0,
            emit_robust_se=True,
            robust_se_types=["hc0", "cluster"],
            coef_every=0.0,
        ),
        rp.spec.ewridge(
            "c",
            targets=["y"],
            features=["x0", "x1"],
            half_life=30.0,
            session="s",
            session_gap=1.0,
            emit_robust_se=True,
            robust_se_types=["cluster", "hc2"],
            robust_se_lags=2,
            coef_every=0.0,
        ),
    ]
    whole = rp.ModelBank(specs).fit_predict(df)
    bank = rp.ModelBank(specs)
    chunked = pl.concat([bank.fit_predict(df.slice(i, 41)) for i in range(0, df.height, 41)])
    b1 = rp.ModelBank(specs)
    p1 = b1.fit_predict(df.slice(0, 317))
    p2 = rp.ModelBank.load_bytes(b1.save_bytes()).fit_predict(df.slice(317))
    resumed = pl.concat([p1, p2])
    for name, cols in (
        ("q", ["se_coef_hc0", "se_coef_cluster"]),
        ("c", ["se_coef_cluster", "se_coef_hc2", "se_coef_hac"]),
    ):
        w = whole[name].struct.unnest()
        for c in cols:
            assert w[c].drop_nulls().len() > 100, (name, c)
            assert chunked[name].struct.unnest()[c].equals(w[c], null_equal=True), (name, c)
            assert resumed[name].struct.unnest()[c].equals(w[c], null_equal=True), (name, c)


def test_chunk_invariance_save_load_and_feature_sets():
    """Chunk invariance, save/load bit-identity, feature sets, and HAC
    alongside both members."""
    df = _heteroskedastic_frame(3, n=350, k=3)
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1", "x2"],
        half_life=50.0,
        feature_sets={"sub": ["x0", "x2"]},
        emit_robust_se=True,
        robust_se_types=["hc0", "hc2"],
        robust_se_lags=3,
        coef_every=0.0,
    )
    whole = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    # Chunk invariance across small uneven chunks.
    b_chunk = rp.ModelBank([spec])
    parts = [b_chunk.fit_predict(df.slice(i, 37)) for i in range(0, df.height, 37)]
    chunked = pl.concat(parts).unnest("m")
    cols = ["se_coef_hc0", "se_coef_hc2", "se_coef_hac"]
    for c in cols:
        assert chunked[c].equals(whole[c], null_equal=True), c

    # Save/load continuation bit-identity.
    b1 = rp.ModelBank([spec])
    p1 = b1.fit_predict(df.slice(0, 200))
    b2 = rp.ModelBank.load_bytes(b1.save_bytes())
    p2 = b2.fit_predict(df.slice(200))
    resumed = pl.concat([p1, p2]).unnest("m")
    for c in cols:
        assert resumed[c].equals(whole[c], null_equal=True), f"save/load {c}"

    # Feature-set subset [x0, x2] must match a standalone 2-feature spec.
    spec_2 = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x2"],
        half_life=50.0,
        emit_robust_se=True,
        robust_se_types=["hc0", "hc2"],
        coef_every=0.0,
    )
    out_2 = rp.ModelBank([spec_2]).fit_predict(df).unnest("m")
    for t in ("hc0", "hc2"):
        v_sub = _last_list(whole[f"se_coef_{t}"])
        v_2 = _last_list(out_2[f"se_coef_{t}"])
        assert np.isnan(v_sub[2])
        np.testing.assert_allclose([v_sub[0], v_sub[1], v_sub[3]], v_2, rtol=1e-12, atol=1e-13)


def test_max_state_bytes_cap_refusal_warning_and_raise():
    """At k=100 with HAC lags, robust SE state exceeds 256 KiB: refused where
    the reader gives ``max_state_bytes`` at that, said in a notice where no
    cap is given (a cap a 2.0.0 spec did not set is not turned on under it);
    raising ``max_state_bytes`` allows it; crossing half of a given cap
    warns once."""
    f100 = [f"x{i}" for i in range(100)]
    df100 = pl.DataFrame({c: [0.1, 0.2] for c in f100} | {"y": [1.0, 2.0]})

    def spec(**kw):
        return rp.spec.ewridge(
            "m", targets=["y"], features=f100, half_life=50.0, emit_robust_se=True, **kw
        )

    # k=100, intercept=True -> d=101; 2 HAC lags are ~328 KB.
    with pytest.raises(ValueError, match="past max_state_bytes of 262144"):
        spec(robust_se_types=["hc0"], robust_se_lags=2, max_state_bytes=262144)
    uncapped = spec(robust_se_types=["hc0"], robust_se_lags=2)
    with pytest.warns(rp.ReadinessWarning, match="no max_state_bytes caps it"):
        rp.ModelBank([uncapped]).fit_predict(df100)
    # Raising max_state_bytes permits the same spec.
    spec_big = spec(robust_se_types=["hc0"], robust_se_lags=2, max_state_bytes=2 * 1024 * 1024)
    assert spec_big["max_state_bytes"] == 2 * 1024 * 1024

    # k=100, lags=0, both members is ~245 KB: past half of 256 KiB, so it
    # warns under that cap; at 200 KB it is refused.
    with pytest.raises(ValueError, match="past max_state_bytes of 200000"):
        spec(robust_se_types=["hc0", "hc2"], max_state_bytes=200_000)
    spec_half = spec(robust_se_types=["hc0", "hc2"], max_state_bytes=262144)
    with pytest.warns(rp.ReadinessWarning, match="past half of max_state_bytes"):
        rp.ModelBank([spec_half]).fit_predict(df100)


def test_robust_se_types_and_max_state_bytes_refusals():
    base = dict(targets=["y"], features=["x0", "x1"], half_life=50.0)
    with pytest.raises(ValueError, match="emit_robust_se"):
        rp.spec.ewridge("m", **base, robust_se_types=["hc0"])
    with pytest.raises(ValueError, match="empty"):
        rp.spec.ewridge("m", **base, emit_robust_se=True, robust_se_types=[])
    with pytest.raises(ValueError, match="more than once"):
        rp.spec.ewridge("m", **base, emit_robust_se=True, robust_se_types=["hc2", "hc2"])
    with pytest.raises(ValueError, match='"hc0"'):
        rp.spec.ewridge("m", **base, emit_robust_se=True, robust_se_types=["hc4"])  # type: ignore[list-item]
    # The taxonomy's other spellings are not offered: the builder's words
    # are "hc0", "hc2" and "cluster" (a spec read from JSON is refused with each one's
    # reason, `spec/diagnostics.rs`).
    for retired in ("hc1", "hc3"):
        with pytest.raises((ValueError, TypeError), match='"hc0", "hc2" or "cluster"'):
            rp.spec.ewridge("m", **base, emit_robust_se=True, robust_se_types=[retired])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="huber keeps none"):
        rp.spec.huber("m", **base, emit_robust_se=True, robust_se_types=["hc2"])
    with pytest.raises(ValueError, match="quantile keeps none"):
        rp.spec.quantile("m", **base, quantile=0.5, emit_robust_se=True, robust_se_types=["hc2"])
    with pytest.raises(ValueError, match="session is not set"):
        rp.spec.ewridge("m", **base, emit_robust_se=True, robust_se_types=["cluster"])
    with pytest.raises(ValueError, match="max_state_bytes"):
        rp.spec.ewridge("m", **base, max_state_bytes=100_000)
    with pytest.raises(ValueError, match="max_state_bytes"):
        rp.spec.ewridge("m", **base, emit_robust_se=True, max_state_bytes=0)
    big = rp.spec.ewridge("m", **base, emit_robust_se=True, max_state_bytes=(1 << 30) + 1)
    with pytest.raises(ValueError, match="Raise max_total_bytes"):
        rp.ModelBank([big])
    rp.ModelBank([big], max_total_bytes=float("inf"))
    # `lasso`'s penalty path is a part its settings size, held to the cap
    # where one is given, and refused past it.
    rp.ModelBank([rp.spec.lasso("m", **base, penalties=[0.1], max_state_bytes=100_000)])
    with pytest.raises(ValueError, match="penalties sizes"):
        rp.ModelBank([rp.spec.lasso("m", **base, penalties=[0.1], max_state_bytes=8)])


# ---------------------------------------------------------------------------
# 50-seed oracle grid + ledger guard against statsmodels HC0-HC3
# ---------------------------------------------------------------------------


def _grid_rheon_outputs() -> list[tuple[list[float], list[float]]]:
    out = []
    for seed in GRID_SEEDS:
        df = _heteroskedastic_frame(seed, n=3_000, k=3)
        res = _run_variants(df, types=["hc0", "hc2"])
        out.append(
            (
                _last_list(res["se_coef_hc0"]).tolist(),
                _last_list(res["se_coef_hc2"]).tolist(),
            )
        )
    return out


ledger.guard(
    "robust_se_members_oracle",
    _grid_rheon_outputs,
    oracles=["statsmodels"],
    bits=52,
)


@pytest.mark.oracle_grid(
    reason="50 seeds of 3,000 heteroskedastic rows: streaming hc0 and hc2 against statsmodels"
)
def test_robust_se_members_match_statsmodels_over_50_seeds():
    """``hc0`` against statsmodels' HC3 and ``hc2`` against its HC2, no
    decay, 3,000 rows: within 5%. At this size the members are within 0.5%
    of each other, so the grid holds the level; the Monte Carlo above tells
    them apart."""
    rheon_vals = _grid_rheon_outputs()
    errs: dict[str, list[float]] = {"hc0": [], "hc2": []}
    for seed, (g0, g2) in zip(GRID_SEEDS, rheon_vals, strict=True):
        df = _heteroskedastic_frame(seed, n=3_000, k=3)
        x = sm.add_constant(df.select(["x0", "x1", "x2"]).to_numpy())
        y = df["y"].to_numpy()
        for name, got, cov in (("hc0", g0, "HC3"), ("hc2", g2, "HC2")):
            want = sm.OLS(y, x).fit(cov_type=cov).bse
            errs[name].append(float(np.max(np.abs(np.asarray(got) - want) / want)))

    for name in ("hc0", "hc2"):
        ledger.record("robust_se_members_oracle", f"{name}_rel_gap", errs[name])
        assert max(errs[name]) < 0.05, f"{name}: max rel gap {max(errs[name])}"
