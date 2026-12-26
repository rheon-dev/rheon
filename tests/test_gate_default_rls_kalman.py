"""``rls``'s and ``kalman``'s default noise gate, held to the true mean.

Each stream is ``y = 0.5 + x b + N(0, 1)`` with ``k`` standard normal
features, so a served row's realized estimation error over the noise is
``(pred - mu)²``, ``mu`` the true mean. The gate is a start gate: it
withholds a row while ``e / (N - e - 1) >= 1`` (``max_error_inflation =
sqrt(2)`` on the bound), ``N`` the rows learned since the fit started, each
counting ``min(1, w / w̄)``, and once open it stays open until the fit
starts again. So a fit of any memory is served, one whose own Kish size
never reaches ``2 k_total + 1`` among them, and the rows right after its
start, which a floor of ``k_total`` rows serves at 1.3 to 5 times the
noise, are not. Beside ``rls``'s stands the default ``min_weight`` floor of a
row a coefficient, read at the fit's own memory, which holds the rows after a
gap that has faded the fit away. ``kalman``'s default floor is 0: its weight
fades at the noise estimate's memory, not the coefficients'.

Rows count at the mean weight now, so weights that rise after the first rows
do not open the gate on the light ones, and under ``share_p`` each target
counts its own rows.

``e`` is the coefficients the rows have determined: ``kalman`` counts
``min(1, s₁ P_ii)`` per slope in standardized noise units, and
unconstrained ``rls`` counts ``k_total (1 - k_total α / ‖R‖²_F)``
(Cauchy-Schwarz upper bound on the hat trace ``tr(G A⁻¹)`` from ``tr(A) =
‖R‖²_F``, exact on an isotropic design, conservative ``k_total - q`` under
equality constraints), so a confident prior opens the gate earlier. Held
against a truth drawn from the stated prior, with the floor off, the rows
the credit adds read under the noise; with no prior (``p0 = 1e9``, ``delta
= 1e-9``) both withhold the count's rows, row for row; both are scale-free
across weight scalings; and a prior three of its own deviations off is
served on rows above the noise, the limit the docs state as "given the
prior". The gate's claim against the realized error on the added rows,
which needs ``e`` itself, is held in ``kalman/tests/gate.rs`` and
``rls/gate_tests.rs``; a filter at the truth's own parameters, the drift
test's oracle, is in ``test_second_opinion.py``.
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
    # Least squares on n rows of k normal features errs by (n + 1) (n - 2) / (n
    # (n - k - 2)) - 1 of the noise on average: 0.74 over these three rows at
    # k = 5, with a heavy tail, so over many streams.
    groups = 400
    df, mu = make(groups, 6 * (k + 1), k, seed=k)
    pred, reasons, told = fit(model, df, k, **kw)
    assert not told
    # Undecayed and of unit weights, Kish's size before row i is i: with no
    # prior to credit, ``rls``'s default or ``kalman``, the gate withholds
    # through n = 2 k_total + 1 and serves row 2 k_total + 2.
    k_total = k + 1
    first = first_served(pred)
    assert (first == 2 * k_total + 2).all(), first
    if model == "rls":
        # A prior of a row's weight earns about a row of credit.
        some, _, _ = fit(model, df, k, delta=1.0, **kw)
        assert first_served(some).mean() < 2 * k_total + 2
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


@pytest.mark.parametrize(
    ("model", "k", "kw"),
    [
        # Kish's size of each memory tops out short of ``2 k_total + 1``: 14.5
        # rows at a half-life of 5 against 23, 40.4 at 14 against 43.
        ("rls", 10, {"half_life": 5.0}),
        ("rls", 10, {"half_life": 7.0}),
        ("kalman", 10, {"coef_half_life": 2.0, "half_life": 200.0}),
        ("kalman", 10, {"coef_half_life": 5.0, "half_life": 50.0}),
        ("kalman", 20, {"coef_half_life": 5.0, "half_life": 50.0}),
        ("kalman", 20, {"coef_half_life": 14.0, "half_life": 200.0}),
        ("kalman", 40, {"coef_half_life": 14.0, "half_life": 200.0}),
    ],
)
def test_a_short_memory_is_served_once_its_start_is_past(model, k, kw):
    df, mu = make(100, 200, k, seed=4)
    pred, reasons, told = fit(model, df, k, **kw)
    assert not told, told
    first = first_served(pred)
    assert (first >= k + 1).all() and (first <= 2 * k + 4).all(), first
    # Not withheld again once open, and the first ten rows served are at
    # most twice the error the memory itself settles at.
    after = np.arange(200)[None, :] >= first[:, None]
    assert (np.isfinite(pred) == after).all()
    err = (pred - mu) ** 2
    rows = first[:, None] + np.arange(10)
    start = np.take_along_axis(err, rows, 1).mean()
    settled = err[:, 100:].mean()
    assert start < 2.0 * settled, (start, settled)
    assert settled < 1.6, settled


def test_after_a_long_gap_rls_is_held_by_its_floor_alone():
    # A gap of 20 half-lives leaves the fit a quarter row a coefficient. The
    # start gate stays open, as it does with the gate off, and the floor of a
    # row a coefficient withholds a row where Kish's size of what is left and
    # the new rows is under it. What is served is as near as the noise, where
    # a fit of the new rows alone was served at 14 times it.
    k, hl, groups = 5, 20.0, 40
    df, mu = make(groups, 200, k, seed=6, gap_at=150, gap=20 * hl)
    kw = {"half_life": hl, "clock": "t", "gap_cap": 1e9}
    pred, reasons, _ = fit("rls", df, k, **kw)
    off, _, _ = fit("rls", df, k, max_error_inflation=float("inf"), **kw)
    np.testing.assert_array_equal(pred[:, 150:], off[:, 150:])
    # The gap's own first row is still predicted from the fit before it.
    assert np.isfinite(pred[:, 150]).all()
    assert np.isnan(pred[:, 152]).all()
    assert {r[152] for r in reasons} == {"below_min_weight"}
    assert np.isfinite(pred[:, 153:]).all()
    err = (pred - mu) ** 2
    assert err[:, 153:158].mean() < 1.0, err[:, 153:158].mean()
    assert err[:, 170:].mean() < 1.0, err[:, 170:].mean()


def test_kalman_withholds_nothing_after_a_gap():
    # coef_half_life = inf: the filter forgets nothing over a clock jump of
    # 1,000 half-lives of the spec's own decay. The gate stays open, and no
    # floor reads that decay, so every row after it is served, as well as the
    # rows before it were.
    k, groups = 5, 20
    df, mu = make(groups, 200, k, seed=7, gap_at=100, gap=1000 * 5.0)
    kw = {"coef_half_life": float("inf"), "half_life": 5.0, "clock": "t", "gap_cap": 1e9}
    pred, _, _ = fit("kalman", df, k, **kw)
    assert np.isfinite(pred[:, 50:]).all()
    err = (pred - mu) ** 2
    assert err[:, 100:].mean() < 0.2, err[:, 100:].mean()
    assert err[:, 100:120].mean() < 1.5 * err[:, 80:100].mean()


@pytest.mark.parametrize(
    ("k", "coef_half_life", "half_life", "most"),
    [
        # Kish's size at ``half_life`` tops out at 14.5 and 8.7 rows: under a
        # row a coefficient, so a floor there would serve no row, ever.
        (20, 20.0, 5.0, 0.6),
        (20, 5.0, 5.0, 1.8),
        (10, 5.0, 3.0, 1.2),
    ],
)
def test_kalman_is_served_whatever_the_noise_estimates_memory(k, coef_half_life, half_life, most):
    df, mu = make(60, 300, k, seed=19)
    kw = {"coef_half_life": coef_half_life, "half_life": half_life}
    pred, _, told = fit("kalman", df, k, **kw)
    assert not told
    assert (first_served(pred) <= 2 * k + 4).all()
    assert np.isfinite(pred[:, 2 * k + 4 :]).all()
    err = (pred - mu) ** 2
    assert err[:, 100:].mean() < most, err[:, 100:].mean()
    first = np.nanmean(err[:, : 2 * k + 14])
    assert first < 2.0, first
    # With the gate off the floor is back, and withholds them all.
    off, _, _ = fit("kalman", df, k, max_error_inflation=float("inf"), **kw)
    assert np.isnan(off).all()


RISING = [
    ("rls", {"half_life": float("inf")}),
    ("rls", {"half_life": 20.0}),
    ("kalman", {"coef_half_life": 20.0, "half_life": 1000.0}),
]


@pytest.mark.parametrize(("model", "kw"), RISING)
def test_weights_that_rise_do_not_open_it_on_the_light_rows(model, kw):
    # 15 rows of weight 1e-6, then weight 1: ten features cannot be fitted
    # from the first 8 of those, on which a count of each row at its own
    # time opened, reading 2.8 (rls) and 54 (kalman) times the noise.
    k, groups, light = 10, 60, 15
    df, mu = make(groups, 300, k, seed=20)
    row = pl.int_range(pl.len()).over("g")
    step = df.with_columns(w=pl.when(row < light).then(1e-6).otherwise(1.0))
    pred, _, _ = fit(model, step, k, weight="w", min_weight=0.0, **kw)
    first = first_served(pred)
    assert (first >= light + 2 * (k + 1)).all() and (first <= light + 45).all(), first
    err = (pred - mu) ** 2
    rows = first[:, None] + np.arange(10)
    assert np.take_along_axis(err, rows, 1).mean() < 1.0
    # A rise of 2% a row leaves some 50 rows' worth behind the fit, and is
    # served. One of 10% a row leaves Kish's size at 21 for good with no
    # decay, and less with one, under the need of 23.
    for growth, served in ((1.02, True), (1.1, False)):
        grown = df.with_columns(w=pl.lit(growth).pow(row))
        pred, _, _ = fit(model, grown, k, weight="w", min_weight=0.0, **kw)
        assert np.isfinite(pred[:, 200:]).all() == served, growth
        assert np.isfinite(pred).any() == served, growth


@pytest.mark.parametrize(
    ("model", "kw", "growth"),
    [
        # Kish's size of the rows held settles at 24.0 in the first, 29.6 in
        # the second: past the 23 needed, where the count since the start
        # stops at 21 and 15 and opened none of these.
        ("rls", {"half_life": 20.0}, 1.05),
        ("rls", {"half_life": float("inf")}, 1.07),
        ("kalman", {"coef_half_life": 20.0, "half_life": 5.0}, 1.05),
        ("kalman", {"coef_half_life": 20.0, "half_life": 20.0}, 1.05),
    ],
)
def test_weights_that_keep_rising_are_served_at_the_size_of_the_rows_held(model, kw, growth):
    k, groups = 10, 60
    df, mu = make(groups, 300, k, seed=23)
    df = df.with_columns(w=pl.lit(growth).pow(pl.int_range(pl.len()).over("g")))
    pred, _, _ = fit(model, df, k, weight="w", **kw)
    first = first_served(pred)
    assert (first <= 60).all(), first
    assert np.isfinite(pred[:, 60:]).all()
    err = (pred - mu) ** 2
    rows = first[:, None] + np.arange(10)
    assert np.take_along_axis(err, rows, 1).mean() < 0.9
    assert err[:, 100:].mean() < 0.9


def test_a_sparse_target_of_a_shared_covariance_waits_for_its_own_rows():
    # ``y`` on every row and ``z`` on 40% of them. One covariance is both
    # targets', and it narrows on ``y``'s rows too.
    k, groups, rows = 10, 100, 400
    df, _ = make(groups, rows, k, seed=21)
    rng = np.random.default_rng(22)
    x = df.select(f"x{i}" for i in range(k)).to_numpy().reshape(groups, rows, k)
    nu = np.einsum("grk,gk->gr", x, rng.standard_normal((groups, k)))
    seen = rng.random((groups, rows)) < 0.4
    z = np.where(seen, nu + rng.standard_normal((groups, rows)), np.nan)
    df = df.with_columns(z=pl.Series(z.ravel()).fill_nan(None))

    def run(**kw):
        spec = rp.spec.kalman(
            "m",
            targets=["y", "z"],
            features=[f"x{i}" for i in range(k)],
            group="g",
            coef_half_life=20.0,
            half_life=1000.0,
            share_p=True,
            **kw,
        )
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct
        return [
            out.field(f"pred_{t}").fill_null(float("nan")).to_numpy().reshape(groups, rows)
            for t in "yz"
        ]

    y_pred, z_pred = run()
    own = np.cumsum(seen, axis=1) - seen
    need = 2 * (k + 1) + 2
    assert (first_served(y_pred) == need).all()
    first = first_served(z_pred)
    at = own[np.arange(groups), first]
    assert (at == need).all(), at
    assert np.isfinite(z_pred[np.arange(rows)[None, :] >= first[:, None]]).all()
    # The rows served are nearer the truth than those the covariance's own
    # count would have opened on, from row ``need`` of the stream. They are
    # not under the noise yet: ``z`` still carries its start, which the
    # covariance has forgotten (the ``share_p`` docstring).
    every = (run(max_error_inflation=float("inf"), min_weight=0.0)[1] - nu) ** 2
    ten = np.arange(10)
    opened = np.take_along_axis(every, first[:, None] + ten, 1).mean()
    before = every[:, need : need + 10].mean()
    assert opened < 0.6 * before, (opened, before)
    assert every[:, 300:].mean() < 0.5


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
    """The count's served rows at unit weights: ``N`` is the row's index,
    served past ``2 k_total + 1``."""
    return np.broadcast_to(np.arange(pred.shape[1]) >= 2 * (k + 1) + 2, pred.shape)


@pytest.mark.parametrize("coef_half_life", [float("inf"), 50.0])
@pytest.mark.parametrize("p0", [0.1, 0.01])
@pytest.mark.parametrize("k", [5, 10])
def test_kalman_credits_a_right_prior_and_the_rows_it_adds_read_under_the_noise(
    k, p0, coef_half_life
):
    groups, need = 400, 2 * (k + 1) + 2
    df, mu = make_prior(groups, need + 6, k, p0, seed=k)
    kw = {"p0": p0, "coef_half_life": coef_half_life, "half_life": 200.0}
    pred, _, _ = fit("kalman", df, k, **kw)
    served = np.isfinite(pred)
    # The count withholds every row before ``need`` under either memory: the
    # rows served there are the credit's.
    added = served[:, :need]
    assert added.sum() >= groups // 2, added.sum()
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
    # A floor given holds the first of them back, and no other row.
    pred, _, _ = fit("kalman", df, k, min_weight=k + 1, **kw)
    floor = np.arange(need + 6) >= k + 2
    assert (np.isfinite(pred) == (served & floor)).all()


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
        kw = {"p0": 0.01, "coef_half_life": 30.0, "half_life": 200.0, "min_weight": 0.0}
        pred, _, _ = fit("kalman", df, k, weight="w", **kw)
        patterns.append(np.isfinite(pred))
    assert all((p == patterns[0]).all() for p in patterns[1:])
    assert patterns[0][:, : 2 * (k + 1) + 2].any()


@pytest.mark.parametrize("k", [5, 10])
def test_kalmans_credit_is_given_the_prior(k):
    # The truth three prior deviations off (p0 = 0.1, slopes of variance
    # 0.9): the gate takes the prior at its word, and the rows it adds read
    # about twice the noise. The docs state the credit "given the prior".
    groups, need = 400, 2 * (k + 1) + 2
    df, mu = make_prior(groups, need + 6, k, 0.9, seed=40 + k)
    kw = {"p0": 0.1, "coef_half_life": float("inf"), "half_life": 200.0, "min_weight": 0.0}
    pred, _, _ = fit("kalman", df, k, **kw)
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
    pred, _, _ = fit("rls", df, k, delta=delta, half_life=half_life, min_weight=0.0)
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
    k_total = k + 1
    # Undecayed at unit weights: `delta = 1e-9` gives `e = k_total - O(1e-10)`,
    # which breaks only the exact mathematical tie `bound_ratio(k_total, 2 k_total + 1) == sqrt(2)`
    # (just as `ewridge(ridge=1e-9)` does), while `delta = 1e-18` holds the tie too.
    pred_inf, _, _ = fit("rls", df, k, delta=1e-9, half_life=float("inf"))
    assert (first_served(pred_inf) == 2 * k_total + 1).all()
    # The count is of rows, not of their decayed weight: the same rows at a
    # half-life whose Kish size never reaches 23.
    for half_life in (float("inf"), 200.0, 7.0):
        pred_tiny, _, _ = fit("rls", df, k, delta=1e-18, half_life=half_life)
        assert (np.isfinite(pred_tiny) == count_pattern(pred_tiny, k)).all(), half_life


@pytest.mark.parametrize("k", [5, 10])
def test_rls_credit_is_the_same_at_every_scale_of_the_weights(k):
    patterns = []
    for scale in (1.0, 1e-3, 1e3):
        df, _ = make_rls_prior(100, 40, k, 0.01, seed=280 + k, weights=scale)
        pred, _, _ = fit("rls", df, k, delta=100.0, half_life=30.0, weight="w", min_weight=0.0)
        patterns.append(np.isfinite(pred))
    assert all((p == patterns[0]).all() for p in patterns[1:])
    assert patterns[0][:, : 2 * (k + 1) + 2].any()


@pytest.mark.parametrize("k", [5, 10])
def test_rls_credit_is_given_the_prior(k):
    # Truth three prior deviations off (delta = 10, coef_var = 0.9): the gate
    # takes the prior at its word and the added rows read above the noise.
    groups, need = 400, 2 * (k + 1) + 2
    df, mu = make_rls_prior(groups, need + 6, k, 0.9, seed=310 + k)
    pred, _, _ = fit("rls", df, k, delta=10.0, half_life=float("inf"), min_weight=0.0)
    added = np.isfinite(pred[:, :need])
    assert added.sum() >= groups, added.sum()
    err = ((pred - mu) ** 2)[:, :need][added]
    assert err.mean() > 1.2, err.mean()


FAST = [
    ("rls", {"half_life": 5.0}),
    ("kalman", {"coef_half_life": 5.0, "half_life": 50.0}),
    ("kalman", {"coef_half_life": 5.0, "half_life": 50.0, "covariance_form": "square_root"}),
    ("kalman", {"q": [0.0] + [0.01] * 5, "half_life": 50.0}),
    ("kalman", {"coef_half_life": [3.0, 5.0, 9.0, 5.0, 5.0, 20.0], "half_life": 50.0}),
    ("kalman", {"coef_half_life": 5.0, "half_life": 50.0, "revert_half_life": 40.0}),
]


def same(a: pl.DataFrame, b: pl.DataFrame) -> None:
    a, b = (f["m"].struct.unnest().drop("coef") for f in (a, b))
    assert a.equals(b, null_equal=True)


@pytest.mark.parametrize(("model", "kw"), FAST)
def test_chunks_do_not_move_it(model, kw):
    df, _ = make(3, 60, 5, seed=12)
    df = df.with_columns(w=pl.Series(np.random.default_rng(1).uniform(0.0, 3.0, df.height)))
    df = df.with_columns(w=pl.when(pl.int_range(pl.len()) % 7 == 3).then(0.0).otherwise("w"))
    build = rp.spec.rls if model == "rls" else rp.spec.kalman
    spec = build(
        "m", targets=["y"], features=[f"x{i}" for i in range(5)], group="g", weight="w", **kw
    )
    whole = rp.ModelBank([spec]).fit_predict(df)
    bank = rp.ModelBank([spec])
    parts = pl.concat([bank.fit_predict(df[i : i + 1]) for i in range(df.height)])
    # ``coef`` is written on each chunk's last row, by its default schedule.
    same(whole, parts)
    served = whole["m"].struct.field("pred_y").is_not_null()
    assert served.any() and not served.all()


@pytest.mark.parametrize(("model", "kw"), FAST)
@pytest.mark.parametrize("limit", [None, 1.1, 2.0])
def test_a_save_on_either_side_of_the_opening_moves_nothing(model, kw, limit, tmp_path):
    # At a limit of the user's own, the gate reads it again after a load.
    df, _ = make(1, 90, 5, seed=13)
    build = rp.spec.rls if model == "rls" else rp.spec.kalman
    given = {} if limit is None else {"max_error_inflation": limit}
    spec = build("m", targets=["y"], features=[f"x{i}" for i in range(5)], **given, **kw)
    whole = rp.ModelBank([spec]).fit_predict(df)
    first = int(whole["m"].struct.field("pred_y").is_not_null().arg_max())
    # ``N > 1 + e m² / (m² - 1)``, ``e`` at most the six coefficients.
    m2 = (limit or SQ2) ** 2
    assert first <= math.floor(1 + 6 * m2 / (m2 - 1)) + 2, first
    assert first >= math.floor(1 + 5 * m2 / (m2 - 1)), first
    for at in (3, first - 1, first, first + 20):
        bank = rp.ModelBank([spec])
        head = bank.fit_predict(df[:at])
        bank.save(tmp_path / "s")
        tail = rp.ModelBank.load(tmp_path / "s").fit_predict(df[at:])
        same(whole, pl.concat([head, tail]))


def two_targets(rows: int, seed: int) -> pl.DataFrame:
    df, _ = make(1, rows, 5, seed=seed)
    # ``b``'s target is missing on two rows in three.
    late = pl.when(pl.int_range(pl.len()) % 3 == 0).then("y")
    return df.with_columns(b=late)


def test_each_kalman_target_waits_for_its_own_rows_and_rls_for_the_rows_with_both():
    df = two_targets(90, 14)
    x = [f"x{i}" for i in range(5)]

    def first(spec, field):
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field(field)
        served = out.is_not_null().to_numpy()
        at = int(np.flatnonzero(served)[0])
        assert served[at:].all()
        return at

    kw = {"targets": ["y", "b"], "features": x, "coef_half_life": 5.0}
    own = rp.spec.kalman("m", half_life=500.0, **kw)
    assert first(own, "pred_y") in (13, 14)
    # Fourteen rows of its own, one in three of the stream's.
    assert 36 < first(own, "pred_b") <= 42
    shared = rp.spec.kalman("m", half_life=500.0, share_p=True, **kw)
    assert first(shared, "pred_y") in (13, 14)
    assert 36 < first(shared, "pred_b") <= 42
    both = rp.spec.rls("m", targets=["y", "b"], features=x, half_life=15.0)
    assert first(both, "pred_y") == first(both, "pred_b")
    assert 33 < first(both, "pred_y") <= 42


def test_a_reset_starts_the_gate_again():
    # A session whose fits start afresh: the second waits as the first did.
    df, _ = make(1, 120, 5, seed=15)
    df = df.with_columns(day=pl.int_range(pl.len()) // 60)
    x = [f"x{i}" for i in range(5)]
    kw = {"targets": ["y"], "features": x, "session": "day", "session_gap": "reset"}
    kw |= {"clock": "t", "gap_cap": 5.0}
    for spec in (
        rp.spec.rls("m", half_life=5.0, **kw),
        rp.spec.kalman("m", coef_half_life=5.0, half_life=50.0, **kw),
    ):
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").is_not_null()
        first = int(out.arg_max())
        assert 12 <= first <= 14 and out[first:60].all()
        again = 60 + int(out[60:].arg_max())
        assert 72 <= again <= 74 and out[again:].all(), again


def test_labels_that_come_late_count_when_they_are_learned():
    # Ten rows late, under a label's own clock or an embargo: the gate opens
    # on the rows learned, not the rows seen.
    df, _ = make(1, 80, 5, seed=16)
    df = df.with_columns(known=pl.col("t") + 10.0)
    x = [f"x{i}" for i in range(5)]
    for build, kw, delay in (
        (rp.spec.rls, {"half_life": 5.0}, {"label_clock": "known"}),
        (rp.spec.rls, {"half_life": 5.0}, {"embargo": 10.0}),
        (rp.spec.kalman, {"coef_half_life": 5.0, "half_life": 50.0}, {"embargo": 10.0}),
    ):
        kw = {"targets": ["y"], "features": x, "clock": "t", "gap_cap": 1e9, **kw}
        plain = rp.ModelBank([build("m", **kw)]).fit_predict(df)["m"].struct.field("pred_y")
        late = rp.ModelBank([build("m", **delay, **kw)]).fit_predict(df)["m"]
        late = late.struct.field("pred_y")
        first = int(plain.is_not_null().arg_max())
        assert int(late.is_not_null().arg_max()) == first + 9, delay
        assert late[first + 9 :].is_not_null().all()


def test_the_summary_reads_the_start_then_the_fits_own_memory():
    # Closed, the gate's ratio; open, what the fit's memory costs it, the
    # statistic the other form gates on.
    df, _ = make(1, 200, 5, seed=17)
    x = [f"x{i}" for i in range(5)]
    for build, kw, other in (
        (rp.spec.rls, {"half_life": 5.0}, "in_sample"),
        (rp.spec.kalman, {"coef_half_life": 5.0, "half_life": 50.0}, "per_row"),
    ):
        kw = {"targets": ["y"], "features": x, **kw}
        gate = rp.ModelBank([build("m", **kw)])
        plain = rp.ModelBank([build("m", error_inflation_form=other, **kw)])

        def read(bank):
            return float(bank.summary("m")["error_inflation"][0])

        for b in (gate, plain):
            b.fit(df[:9])
        assert read(gate) > SQ2 and read(gate) != read(plain)
        for b in (gate, plain):
            b.fit(df[9:])
        assert read(gate) == read(plain) > 1.0


def test_predict_and_groups_read_the_gate_as_the_next_row_would():
    df, _ = make(1, 40, 5, seed=18)
    x = [f"x{i}" for i in range(5)]
    for build, kw in (
        (rp.spec.rls, {"half_life": 5.0}),
        (rp.spec.kalman, {"coef_half_life": 5.0, "half_life": 50.0}),
    ):
        spec = build("m", targets=["y"], features=x, clock="t", gap_cap=5.0, **kw)
        whole = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y")
        bank = rp.ModelBank([spec])
        for i in range(df.height):
            if i:
                got = bank.predict(df[i : i + 1])["m"].struct.field("pred_y")
                assert got.is_null()[0] == whole.is_null()[i], i
                assert bank.groups(at=float(i))["ready"].item() is not whole.is_null()[i], i
            bank.fit(df[i : i + 1])
