"""``rls``'s and ``kalman``'s default noise gate, held to the true mean.

Each stream is ``y = 0.5 + x b + N(0, 1)`` with ``k`` standard normal
features, so a served row's realized estimation error over the noise is
``(pred - mu)²``, ``mu`` the true mean. The gate withholds a row while
``k_total / (n_kish - k_total - 1) >= 1`` (``max_error_inflation =
sqrt(2)`` on the bound), ``n_kish`` Kish's size of the rows the fit
remembers: ``rls``'s at its ``half_life``, ``kalman``'s at its filter's own
retention, ``2 ** (-d / coef_half_life)`` under a scalar ``coef_half_life``.

On unit weights the first rows it serves read an error under the noise
(0.6 to 0.75 of it), where the floor of ``k_total`` rows that came before
served rows of 1.3 to 2.5; it withholds no settled row of a fit whose
memory clears ``2 k_total + 1``, and every row of one whose memory cannot,
saying so before the first row on ``rls`` (``kalman``'s prior cap can hold
its memory past ``coef_half_life``'s ceiling, so it is told nothing); after
a gap long enough for ``rls``'s prior to fade it withholds the rows that
would read 1.6 to 6.5, and after
a clock jump under ``coef_half_life = inf``, where the filter forgets
nothing, it withholds none.

``kalman`` and ``rls`` read the bound at ``e`` in place of ``k_total``,
the coefficients their rows have determined: ``kalman`` counts ``min(1,
s₁ P_ii)`` per slope in standardized noise units, and unconstrained ``rls``
counts ``k_total (1 - k_total α / ‖R‖²_F)`` (Cauchy-Schwarz upper bound on
the hat trace ``tr(G A⁻¹)`` from ``tr(A) = ‖R‖²_F``, exact on an isotropic
design, conservative ``k_total - q`` under equality constraints), so a
confident prior is served earlier. Held against a truth drawn from the
stated prior, the rows the credit adds read under the noise; with no prior
(``p0 = 1e9``, ``delta = 1e-9``) both withhold the count's rows, row for
row; both are scale-free across weight scalings; a settled capped
``kalman`` counts every coefficient again; and a prior three of its own
deviations off is served on rows above the noise, the limit the docs state
as "given the prior". The gate's claim against the realized error on the
added rows, which needs ``e`` itself, is held in ``kalman/tests/gate.rs``
and ``rls/gate_tests.rs``.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

SQ2 = math.sqrt(2.0)
SHUT = "can never be met, so every prediction stays withheld"
INFLATION = "above_max_error_inflation"


def make(
    groups: int, rows: int, k: int, *, seed: int = 0, gap_at: int | None = None, gap: float = 0.0
):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((groups, rows, k))
    mu = 0.5 + x @ np.linspace(1.0, -1.0, k)
    y = mu + rng.standard_normal((groups, rows))
    t = np.broadcast_to(np.arange(rows, dtype=float), (groups, rows)).copy()
    if gap_at is not None:
        t[:, gap_at:] += gap
    data = {f"x{i}": x[:, :, i].ravel() for i in range(k)}
    data.update(y=y.ravel(), t=t.ravel(), g=np.repeat(np.arange(groups), rows))
    return pl.DataFrame(data), mu


def fit(
    model: str, df: pl.DataFrame, k: int, **kw
) -> tuple[np.ndarray, list[list[str | None]], list[str]]:
    """Each group's predictions (NaN where withheld) and reasons, and the
    warnings that say the gate is shut."""
    build = rp.spec.rls if model == "rls" else rp.spec.kalman
    spec = build("m", targets=["y"], features=[f"x{i}" for i in range(k)], group="g", **kw)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
    groups = df["g"].n_unique()
    pred = out["pred_y"].fill_null(float("nan")).to_numpy().reshape(groups, -1)
    reason = out["withheld_reason"].cast(pl.String).to_list()
    rows = len(reason) // groups
    reasons = [reason[g * rows : (g + 1) * rows] for g in range(groups)]
    told = [str(w.message) for w in caught if SHUT in str(w.message)]
    return pred, reasons, told


def first_served(pred: np.ndarray) -> np.ndarray:
    return np.array([np.flatnonzero(np.isfinite(p))[0] for p in pred])


@pytest.mark.parametrize(
    ("model", "kw"),
    [
        ("rls", {"half_life": float("inf")}),
        ("kalman", {"coef_half_life": float("inf"), "half_life": 200.0}),
    ],
)
@pytest.mark.parametrize("k", [5, 10])
def test_the_first_rows_served_read_under_the_noise(model, kw, k):
    groups = 40
    df, mu = make(groups, 6 * (k + 1), k, seed=k)
    pred, reasons, told = fit(model, df, k, **kw)
    assert not told
    # Undecayed and of unit weights, Kish's size before row i is i: without
    # prior credit the gate withholds through n = 2 k_total + 1 and serves
    # row 2 k_total + 2. ``rls``'s default ``delta = 1`` earns about a row of
    # credit, opening slightly earlier while still reading under the noise.
    k_total = k + 1
    first = first_served(pred)
    if model == "kalman":
        assert (first == 2 * k_total + 2).all(), first
    else:
        assert (first <= 2 * k_total + 2).all(), first
        assert first.mean() < 2 * k_total + 2, first.mean()
    assert all(r[0] is not None for r in reasons)
    assert {r[f - 1] for r, f in zip(reasons, first, strict=True)} == {INFLATION}
    rows = first[:, None] + np.arange(3)
    err = (np.take_along_axis(pred, rows, 1) - np.take_along_axis(mu, rows, 1)) ** 2
    assert np.isfinite(err).all()
    assert err.mean() < 0.9, err.mean()
    # The gate off, as before: the floor of a row a coefficient served from
    # k_total rows (``kalman`` one later, its first row learning only the
    # standardizer's moments), and its first three rows read above the noise.
    old, _, _ = fit(model, df, k, max_error_inflation=float("inf"), **kw)
    first_old = first_served(old)
    assert (first_old == k_total + (model == "kalman")).all(), first_old
    rows = first_old[:, None] + np.arange(3)
    err_old = (np.take_along_axis(old, rows, 1) - np.take_along_axis(mu, rows, 1)) ** 2
    assert err_old.mean() > 1.0, err_old.mean()


@pytest.mark.parametrize(
    ("model", "kw"),
    [
        ("rls", {"half_life": 10.0}),
        ("kalman", {"coef_half_life": 10.0, "half_life": 50.0}),
    ],
)
def test_a_memory_past_the_need_withholds_no_settled_row(model, kw):
    # k = 5: the need is 13 rows and a half-life of 10 rows holds 28.9.
    df, mu = make(20, 300, 5, seed=3)
    pred, reasons, told = fit(model, df, 5, **kw)
    assert not told
    settled = pred[:, 100:]
    assert np.isfinite(settled).all()
    assert ((settled - mu[:, 100:]) ** 2).mean() < 0.5


def test_a_memory_short_of_the_need_is_told_and_never_served():
    # k = 10: the need is 23 rows and a half-life of 5 rows holds 14.5.
    setting = "half_life"
    df, _ = make(4, 200, 10, seed=4)
    pred, reasons, told = fit("rls", df, 10, half_life=5.0)
    assert np.isnan(pred).all()
    assert all(r is not None for rs in reasons for r in rs)
    assert len(told) == 1, told
    msg = told[0]
    assert f"{setting} 5 keeps the rows' effective number (Kish's size) below 14.5" in msg, msg
    assert f"Increase {setting} above" in msg, msg
    assert "ridge" not in msg, msg


@pytest.mark.parametrize(
    ("k", "coef_half_life", "p0", "served"),
    [
        # A ceiling of 14.5 against a need of 23, and of 28.9 against 81.
        (10, 5.0, None, False),
        (10, 5.0, 0.01, True),
        (40, 10.0, None, False),
        (40, 10.0, 0.05, True),
    ],
)
def test_kalman_is_told_nothing_at_build_as_its_cap_can_lift_the_ceiling(
    k, coef_half_life, p0, served
):
    # ``(1 + λ)/(1 - λ)`` at ``coef_half_life`` is under the need in every
    # case, but a prior ``p0`` small enough for its cap to bind holds the
    # filter's retention nearer 1, its Kish size passes the need, and every
    # settled row is served, at an error under the noise. Whether the cap
    # binds depends on the rows, so the bank says nothing before them.
    df, mu = make(4, 600, k, seed=9)
    kw = {} if p0 is None else {"p0": p0}
    pred, _, told = fit("kalman", df, k, coef_half_life=coef_half_life, half_life=50.0, **kw)
    assert not told, told
    settled = pred[:, 300:]
    if served:
        assert np.isfinite(settled).all()
        assert ((settled - mu[:, 300:]) ** 2).mean() < 0.6
    else:
        assert np.isnan(settled).all()


def test_after_rls_prior_has_faded_the_gate_withholds_the_bad_rows():
    # A gap of 20 half-lives: the fit's weight and its prior fade alike, so
    # the rows after it are a new warm-up with no prior to carry it.
    k, hl, groups = 5, 20.0, 40
    df, mu = make(groups, 200, k, seed=6, gap_at=150, gap=20 * hl)
    pred, reasons, _ = fit("rls", df, k, half_life=hl, clock="t", gap_cap=1e9)
    old, _, _ = fit(
        "rls",
        df,
        k,
        half_life=hl,
        clock="t",
        gap_cap=1e9,
        max_error_inflation=float("inf"),
    )
    after = slice(150, 170)
    withheld_now = np.isnan(pred[:, after])
    served_old = np.isfinite(old[:, after])
    # The old floor serves rows the gate withholds, and those rows are bad.
    moved = withheld_now & served_old
    assert moved.sum() >= groups
    err_old = (old[:, after] - mu[:, after]) ** 2
    assert err_old[moved].mean() > 1.5, err_old[moved].mean()
    served = np.isfinite(pred[:, after])
    err = (pred[:, after] - mu[:, after]) ** 2
    assert err[served].mean() < 1.0, err[served].mean()


def test_kalmans_memory_is_its_filters_not_the_specs_decay():
    # coef_half_life = inf: the filter forgets nothing over a clock jump of
    # 1,000 half-lives of the spec's own decay, and its gate withholds no
    # row after it (sums aged at the spec's half-life withheld 13).
    k, groups = 5, 20
    df, mu = make(groups, 200, k, seed=7, gap_at=100, gap=1000 * 5.0)
    pred, _, _ = fit(
        "kalman", df, k, coef_half_life=float("inf"), half_life=5.0, clock="t", gap_cap=1e9
    )
    assert np.isfinite(pred[:, 100:]).all()
    assert ((pred[:, 100:] - mu[:, 100:]) ** 2).mean() < 0.2


def test_the_per_row_form_reads_each_rows_own_ratio():
    k = 5
    df, _ = make(4, 300, k, seed=8)
    spec = rp.spec.kalman(
        "m",
        targets=["y"],
        features=[f"x{i}" for i in range(k)],
        group="g",
        coef_half_life=30.0,
        half_life=50.0,
        error_inflation_form="per_row",
        max_error_inflation=SQ2,
        emit_error_inflation=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
    ratio = out["error_inflation_y"].to_numpy()
    reason = out["withheld_reason"].cast(pl.String).to_list()
    by_ratio = np.isfinite(ratio) & (ratio >= SQ2)
    gated = np.array([r == INFLATION for r in reason])
    # The per-row form withholds settled rows of high leverage too.
    assert gated[100:].any()
    # Off the bound, the floor of a row a coefficient returns and is read
    # first; past it, the per-row ratio alone decides.
    read = np.isfinite(ratio) & np.array([r != "below_min_weight" for r in reason])
    assert (gated[read] == by_ratio[read]).all()


def make_prior(
    groups: int, rows: int, k: int, slope_var: float, *, seed: int, weights: float | None = None
) -> tuple[pl.DataFrame, np.ndarray]:
    """Each group's slopes drawn ``N(0, slope_var)`` on standard normal
    features, unit noise; uneven weights times ``weights`` where given."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((groups, rows, k))
    b = rng.standard_normal((groups, k)) * math.sqrt(slope_var)
    mu = 0.5 + np.einsum("grk,gk->gr", x, b)
    y = mu + rng.standard_normal((groups, rows))
    data = {f"x{i}": x[:, :, i].ravel() for i in range(k)}
    data.update(y=y.ravel(), g=np.repeat(np.arange(groups), rows))
    if weights is not None:
        data["w"] = rng.uniform(0.3, 3.0, groups * rows) * weights
    return pl.DataFrame(data), mu


def count_pattern(pred: np.ndarray, k: int) -> np.ndarray:
    """The count's served rows at unit weights: Kish's size is the row's
    index while the filter forgets nothing, past ``2 k_total + 1``."""
    return np.broadcast_to(np.arange(pred.shape[1]) >= 2 * (k + 1) + 2, pred.shape)


@pytest.mark.parametrize("coef_half_life", [float("inf"), 50.0])
@pytest.mark.parametrize("p0", [0.1, 0.01])
@pytest.mark.parametrize("k", [5, 10])
def test_kalman_credits_a_right_prior_and_the_rows_it_adds_read_under_the_noise(
    k, p0, coef_half_life
):
    groups, need = 400, 2 * (k + 1) + 2
    df, mu = make_prior(groups, need + 6, k, p0, seed=k)
    pred, _, _ = fit("kalman", df, k, p0=p0, coef_half_life=coef_half_life, half_life=200.0)
    served = np.isfinite(pred)
    # Kish's size never passes the row's index, so the count withholds every
    # row before ``need`` under either memory: the rows served there are the
    # credit's.
    added = served[:, :need]
    assert added.sum() >= groups, added.sum()
    err = ((pred - mu) ** 2)[:, :need][added]
    assert err.mean() < 0.8, err.mean()
    assert served[:, need:].all()
    first = first_served(pred)
    if p0 == 0.01:
        # About 100 rows a slope: the diffuse intercept takes the first row,
        # the slopes are sized on the third, and the earliest row served is
        # the fourth (the bound is infinite through n = e + 1, e above 1).
        assert first.min() == 4, first.min()
        assert first.mean() < need - 6, first.mean()


@pytest.mark.parametrize("k", [5, 10])
def test_kalman_without_a_prior_withholds_the_counts_rows(k):
    # With no prior to speak of (``p0 = 1e9``), and at the default ``p0 =
    # 1`` on these streams, every slope counts whole: the rows' own
    # information on a standardized slope is at least ``s₁``. Not on every
    # seed: where a feature's first two values lie within about 2e-3 of its
    # spread, the standardizer's first usable scale is past what the next
    # row's re-map carries (a factor over 1024), the re-map is refused, and
    # the filter holds that slope pinned at its prior mean whatever ``p0``
    # (a fault of the filter's first rows, not of the gate, which reads the
    # filter's own variance and credits the pin).
    groups = 200
    df, _ = make_prior(groups, 2 * (k + 1) + 8, k, 1.0, seed=90 + k)
    for kw in ({"p0": 1e9, "covariance_form": "square_root"}, {}):
        pred, _, _ = fit("kalman", df, k, coef_half_life=float("inf"), half_life=200.0, **kw)
        assert (np.isfinite(pred) == count_pattern(pred, k)).all(), kw


@pytest.mark.parametrize("k", [5, 10])
def test_kalmans_credit_is_the_same_at_every_scale_of_the_weights(k):
    patterns = []
    for scale in (1.0, 1e-3, 1e3):
        df, _ = make_prior(100, 40, k, 0.01, seed=30 + k, weights=scale)
        pred, _, _ = fit("kalman", df, k, p0=0.01, coef_half_life=30.0, half_life=200.0, weight="w")
        patterns.append(np.isfinite(pred))
    assert all((p == patterns[0]).all() for p in patterns[1:])
    assert patterns[0][:, : 2 * (k + 1) + 2].any()


@pytest.mark.parametrize("k", [19, 99])
def test_a_settled_capped_kalman_counts_every_coefficient(k):
    # coef_half_life = 10 forgets the prior as it forgets the rows, and the
    # cap at p0 = 0.01 holds the filter's memory past the need: every
    # settled row is served, and the gate's claim, the stream's own
    # ``error_inflation`` squared less 1, reads the realized error within
    # 15% (2% and 8% here). Counted whole for good, as ``1 - P_ii / p0``
    # would count it, the prior would have the claim 25 to 90 times under.
    real, claim = [], []
    for seed in range(4):
        df, mu = make_prior(1, 1000, k, 0.01, seed=100 + seed)
        spec = rp.spec.kalman(
            "m",
            targets=["y"],
            features=[f"x{i}" for i in range(k)],
            coef_half_life=10.0,
            half_life=200.0,
            p0=0.01,
        )
        bank = rp.ModelBank([spec])
        pred = bank.fit_predict(df.drop("g"))["m"].struct.field("pred_y").to_numpy()
        assert np.isfinite(pred[500:]).all()
        real.append(((pred[500:] - mu[0, 500:]) ** 2).mean())
        claim.append(float(bank.summary("m")["error_inflation"][0]) ** 2 - 1.0)
    ratio = np.mean(claim) / np.mean(real)
    assert 0.85 < ratio < 1.15, (np.mean(claim), np.mean(real))


@pytest.mark.parametrize("k", [5, 10])
def test_kalmans_credit_is_given_the_prior(k):
    # The truth three prior deviations off (p0 = 0.1, slopes of variance
    # 0.9): the gate takes the prior at its word, and the rows it adds read
    # about twice the noise. The docs state the credit "given the prior".
    groups, need = 400, 2 * (k + 1) + 2
    df, mu = make_prior(groups, need + 6, k, 0.9, seed=40 + k)
    pred, _, _ = fit("kalman", df, k, p0=0.1, coef_half_life=float("inf"), half_life=200.0)
    added = np.isfinite(pred[:, :need])
    assert added.sum() >= groups // 2, added.sum()
    err = ((pred - mu) ** 2)[:, :need][added]
    assert err.mean() > 1.2, err.mean()


def make_rls_prior(
    groups: int, rows: int, k: int, coef_var: float, *, seed: int, weights: float | None = None
) -> tuple[pl.DataFrame, np.ndarray]:
    """Each group's intercept and slopes drawn ``N(0, coef_var)`` on standard
    normal features, matching ``rls``'s isotropic zero-centered prior
    ``A_0 = delta * I`` (unit noise); uneven weights times ``weights`` where
    given."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((groups, rows, k))
    b0 = rng.standard_normal((groups, 1)) * math.sqrt(coef_var)
    b = rng.standard_normal((groups, k)) * math.sqrt(coef_var)
    mu = b0 + np.einsum("grk,gk->gr", x, b)
    y = mu + rng.standard_normal((groups, rows))
    data = {f"x{i}": x[:, :, i].ravel() for i in range(k)}
    data.update(y=y.ravel(), g=np.repeat(np.arange(groups), rows))
    if weights is not None:
        data["w"] = rng.uniform(0.3, 3.0, groups * rows) * weights
    return pl.DataFrame(data), mu


@pytest.mark.parametrize("half_life", [float("inf"), 50.0])
@pytest.mark.parametrize("delta", [1.0, 10.0, 100.0])
@pytest.mark.parametrize("k", [5, 10])
def test_rls_credits_a_right_prior_and_the_rows_it_adds_read_under_the_noise(k, delta, half_life):
    groups, need = 400, 2 * (k + 1) + 2
    df, mu = make_rls_prior(groups, need + 6, k, 1.0 / delta, seed=200 + k)
    pred, _, _ = fit("rls", df, k, delta=delta, half_life=half_life)
    served = np.isfinite(pred)
    added = served[:, :need]
    assert added.sum() >= groups // 2, added.sum()
    err = ((pred - mu) ** 2)[:, :need][added]
    assert err.mean() < 0.95, err.mean()
    assert served[:, need:].all()
    first = first_served(pred)
    if delta == 100.0:
        # A 100-row prior serves from row 2 (two learned rows; one formula
        # everywhere withholds rows 0 and 1).
        assert first.min() == 2, first.min()
        assert first.mean() < need - 8, first.mean()


@pytest.mark.parametrize("k", [5, 10])
def test_rls_without_a_prior_withholds_the_counts_rows(k):
    groups, rows = 200, 2 * (k + 1) + 8
    df, _ = make_rls_prior(groups, rows, k, 1.0, seed=250 + k)
    # Under a finite half-life, Kish's size never hits an exact integer tie
    # at `2 k_total + 1`, so `delta = 1e-9` matches the pure count bound row
    # for row.
    hl = 200.0
    lam = 2.0 ** (-1.0 / hl)
    k_total = k + 1
    n_kish = np.array(
        [
            0.0
            if i == 0
            else (1.0 - lam**i) ** 2 * (1.0 - lam**2) / ((1.0 - lam) ** 2 * (1.0 - lam ** (2 * i)))
            for i in range(rows)
        ]
    )
    want_decayed = np.broadcast_to(n_kish > 2 * k_total + 1, (groups, rows))
    pred_dec, _, _ = fit("rls", df, k, delta=1e-9, half_life=hl)
    assert (np.isfinite(pred_dec) == want_decayed).all()
    # Undecayed at unit weights: `delta = 1e-9` gives `e = k_total - O(1e-10)`,
    # which breaks only the exact mathematical tie `bound_ratio(k_total, 2 k_total + 1) == sqrt(2)`
    # (just as `ewridge(ridge=1e-9)` does), while `delta = 1e-18` holds the tie too.
    pred_inf, _, _ = fit("rls", df, k, delta=1e-9, half_life=float("inf"))
    assert (first_served(pred_inf) == 2 * k_total + 1).all()
    pred_tiny, _, _ = fit("rls", df, k, delta=1e-18, half_life=float("inf"))
    assert (np.isfinite(pred_tiny) == count_pattern(pred_tiny, k)).all()


@pytest.mark.parametrize("k", [5, 10])
def test_rls_credit_is_the_same_at_every_scale_of_the_weights(k):
    patterns = []
    for scale in (1.0, 1e-3, 1e3):
        df, _ = make_rls_prior(100, 40, k, 0.01, seed=280 + k, weights=scale)
        pred, _, _ = fit("rls", df, k, delta=100.0, half_life=30.0, weight="w")
        patterns.append(np.isfinite(pred))
    assert all((p == patterns[0]).all() for p in patterns[1:])
    assert patterns[0][:, : 2 * (k + 1) + 2].any()


@pytest.mark.parametrize("k", [5, 10])
def test_rls_credit_is_given_the_prior(k):
    # Truth three prior deviations off (delta = 10, coef_var = 0.9): the gate
    # takes the prior at its word and the added rows read above the noise.
    groups, need = 400, 2 * (k + 1) + 2
    df, mu = make_rls_prior(groups, need + 6, k, 0.9, seed=310 + k)
    pred, _, _ = fit("rls", df, k, delta=10.0, half_life=float("inf"))
    added = np.isfinite(pred[:, :need])
    assert added.sum() >= groups, added.sum()
    err = ((pred - mu) ** 2)[:, :need][added]
    assert err.mean() > 1.2, err.mean()
