"""Task 10: lasso path + online lambda selection (docs/PLAN.md section 4.3)."""

import numpy as np
import polars as pl
import pytest

from data import synthetic
from rheon import polars as rp

TIER = "essential"


def _spec(path, **kw):
    defaults = dict(
        targets=["y0"],
        features=["x0", "x1", "x2"],
        penalties=path,
        half_life=1e9,
        max_rows_between_solves=1,
        min_weight=10.0,
    )
    defaults.update(kw)
    return rp.spec.lasso("m", **defaults)


def test_output_fields_include_lam_selected():
    spec = _spec([1.0, 0.1, 0.0])
    fields = rp.spec.output_fields(spec)
    assert "penalty_selected_y0" in fields
    assert "pred_y0__p1" in fields and "pred_y0__p0" in fields


def test_zero_penalty_matches_ewridge():
    # lambda = 0 lasso == unpenalized least squares == ewridge with tiny ridge.
    df, _ = synthetic(seed=31, n_groups=1, n_rows=300, k=3, null_frac=0.0)
    common = dict(
        targets=["y0"],
        features=["x0", "x1", "x2"],
        half_life=1e9,
        max_rows_between_solves=1,
        min_weight=10.0,
    )
    a = rp.ModelBank([rp.spec.lasso("m", penalties=[0.0], **common)]).fit_predict(df)
    b = rp.ModelBank([rp.spec.ewridge("m", ridge=1e-12, standardize=True, **common)]).fit_predict(
        df
    )
    # a path of one point writes no suffix, as a single ridge writes none
    pa = a["m"].struct.field("pred_y0").to_numpy().astype(float)
    pb = b["m"].struct.field("pred_y0").to_numpy().astype(float)
    m = np.isfinite(pa) & np.isfinite(pb)
    assert m.sum() > 200
    assert np.max(np.abs(pa[m] - pb[m])) < 1e-6


def test_heavy_penalty_predicts_the_mean():
    df, _ = synthetic(seed=32, n_groups=1, n_rows=200, k=3, null_frac=0.0)
    out = rp.ModelBank([_spec([1e6, 0.0])]).fit_predict(df)
    # All slopes zeroed => prediction is the running EW mean of y, so it must be
    # constant across rows with very different x.
    pred = out["m"].struct.field("pred_y0__p1000000").to_numpy().astype(float)
    finite = pred[np.isfinite(pred)]
    assert finite.std() < 0.5 * df["y0"].std()


def test_lam_selected_is_on_the_path():
    df, _ = synthetic(seed=33, n_groups=2, n_rows=250, k=3, null_frac=0.0)
    path = [1.0, 0.3, 0.1, 0.0]
    out = rp.ModelBank([_spec(path, group="group", half_life=200.0)]).fit_predict(df)
    sel = out["m"].struct.field("penalty_selected_y0").to_numpy().astype(float)
    assert set(np.unique(sel[np.isfinite(sel)])).issubset(set(path))


def test_selection_prefers_penalty_when_features_are_noise():
    # y is pure noise: no feature helps, so a penalty that zeroes everything
    # must beat lambda = 0 on out-of-sample error most of the time.
    rng = np.random.default_rng(5)
    n = 3000
    df = pl.DataFrame(
        {
            "x0": rng.standard_normal(n),
            "x1": rng.standard_normal(n),
            "x2": rng.standard_normal(n),
            "y0": rng.standard_normal(n),
        }
    )
    out = rp.ModelBank([_spec([10.0, 0.0], half_life=300.0)]).fit_predict(df)
    sel = out["m"].struct.field("penalty_selected_y0").to_numpy().astype(float)
    sel = sel[np.isfinite(sel)]
    assert (sel == 10.0).mean() > 0.8


def test_an_infinite_select_halflife_selects_on_the_plain_mean():
    """``select_half_life = inf`` scores each penalty by its plain mean
    squared out-of-sample error over every row so far (review 2026-09-12,
    S27); the builder refused it. numpy over the bank's own residual columns:
    the selection a row reports is the argmin coming into it."""
    rng = np.random.default_rng(5)
    n = 900
    x = rng.standard_normal((n, 3))
    # Signal, then none: the unpenalized fit leads, and the plain mean hands
    # the lead to a penalty long after an EW mean would have.
    y = np.where(np.arange(n) < 300, 1.5 * x[:, 0], 0.0) + rng.standard_normal(n)
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y0": y})
    path = [1.0, 0.1, 0.0]
    # `min_weight` that lets out the rows from the model's floor, four rows
    # (a row per coefficient), from which the selection counts whatever
    # `min_weight` says: the rows the output scores are then the rows the
    # selection does.
    # (3.5, as the decay of a half-life of 1e9 leaves four rows' weight
    # short of 4.)
    spec = _spec(path, select_half_life=float("inf"), min_weight=3.5)
    out = rp.ModelBank([spec]).fit_predict(df)["m"]
    resid = np.array(
        [out.struct.field(f"resid_y0__p{lab}").to_numpy() for lab in ("1", "0.1", "0")], float
    )
    sel = out.struct.field("penalty_selected_y0").to_numpy().astype(float)
    counted = np.isfinite(resid[0])
    e2 = np.where(counted, resid, 0.0) ** 2
    before_sum = np.concatenate([np.zeros((3, 1)), np.cumsum(e2, axis=1)[:, :-1]], axis=1)
    before_n = np.concatenate([[0], np.cumsum(counted)[:-1]])
    picked = []
    for i in np.flatnonzero((before_n > 0) & np.isfinite(sel)):
        mean = before_sum[:, i] / before_n[i]
        lo, second = np.sort(mean)[:2]
        if second - lo <= 1e-9 * second:
            continue  # a near tie: the running mean's rounding may break it
        assert sel[i] == path[int(np.argmin(mean))], i
        picked.append(sel[i])
    assert len(picked) > 500 and len(set(picked)) > 1, set(picked)


def test_chunk_invariance():
    df, _ = synthetic(seed=34, n_groups=2, n_rows=180, k=3, null_frac=0.0)
    spec = _spec([0.5, 0.0], group="group", half_life=200.0)
    one = rp.ModelBank([spec]).fit_predict(df).select("m").unnest("m")

    bank = rp.ModelBank([spec])
    many = (
        pl.concat([bank.fit_predict(df.slice(i, 25)) for i in range(0, df.height, 25)])
        .select("m")
        .unnest("m")
    )
    keep = [c for c in one.columns if not c.startswith("coef")]
    assert one.select(keep).equals(many.select(keep), null_equal=True)


def test_path_must_be_decreasing():
    with pytest.raises(
        ValueError,
        match="penalties must run from the largest to the smallest, each once, but 0.1 comes "
        "before 1",
    ):
        _spec([0.1, 1.0])


class TestEachTargetsSelectionCountsFromTheFloor:
    """A target's ``penalty_selected`` counts its errors from the row the fit
    holds a row of it per coefficient, the model's floor, whatever
    ``min_weight`` says: the gate withholds the output alone (task 278, D10).
    They counted from the row where its own weight reached its own
    ``min_weight`` (review 2026-10-05, CA3), and before that from the model's
    first prediction, which the list's smallest threshold gates, so one
    target's choice moved with another's threshold: ``[0, 60]`` and ``[60,
    60]`` chose apart for ``y1`` on 84 rows from row 60."""

    @staticmethod
    def _out(min_weight) -> pl.DataFrame:
        rng = np.random.default_rng(4)
        n = 300
        x = rng.normal(size=(n, 3))
        y0 = 0.5 + 2.0 * x[:, 0] + 0.3 * rng.normal(size=n)
        y1 = -1.0 + x[:, 1] + 0.5 * x[:, 2] + 0.6 * rng.normal(size=n)
        df = pl.DataFrame(
            {"t": np.arange(n, dtype=float), "x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2]}
            | {"y0": y0, "y1": y1}
        )
        spec = rp.spec.lasso(
            "l",
            targets=["y0", "y1"],
            features=["x0", "x1", "x2"],
            clock="t",
            gap_cap=5.0,
            half_life=float("inf"),
            penalties=[0.5, 0.1, 0.01, 0.0],
            select_half_life=float("inf"),
            min_weight=min_weight,
            solve_every=0.0,
            max_rows_between_solves=1,
        )
        return rp.ModelBank([spec]).fit_predict(df)["l"].struct.unnest()

    def test_another_targets_threshold_does_not_move_a_targets_choice(self):
        a, b = (
            self._out(mw)["penalty_selected_y1"].to_numpy() for mw in ([0.0, 60.0], [60.0, 60.0])
        )
        wrong = np.flatnonzero((a != b) & ~(np.isnan(a) & np.isnan(b)))
        assert wrong.size == 0, f"{wrong.size} rows differ, the first {wrong[:5]}"
        # From the floor's row, 4, where its errors start to count.
        low = self._out([0.0, 0.0])["penalty_selected_y1"].to_numpy()
        assert len(set(low[4:])) > 1, "the choice never moves, so this compares nothing"

    def test_no_threshold_moves_a_choice_or_a_prediction_it_shows(self):
        low = self._out([0.0, 0.0])
        for mw in ([0.0, 60.0], [60.0, 60.0], 200.0):
            gated = self._out(mw)
            for j in ("y0", "y1"):
                col = f"penalty_selected_{j}"
                assert gated[col].equals(low[col], null_equal=True), (mw, col)
            # A prediction the gate lets out is the ungated one, and it
            # withholds rows the selection scored.
            withheld = 0
            for c in (c for c in gated.columns if c.startswith("pred_")):
                shown = gated[c].is_not_null()
                withheld += int((~shown & low[c].is_not_null()).sum())
                assert gated[c].filter(shown).equals(low[c].filter(shown)), (mw, c)
            assert withheld > 0, f"{mw}: the gate withheld nothing"
        assert len(set(low["penalty_selected_y1"].to_list()[4:])) > 1, "the choice moves"

    def test_a_scalar_and_a_list_of_equal_values_agree(self):
        assert self._out(30.0).equals(self._out([30.0, 30.0]), null_equal=True)


def test_on_the_row_clock_solve_every_is_its_row_cap():
    """Without a clock column the clock is the row's number, the first row
    being 1, so ``solve_every=n`` solves on the rows
    ``max_rows_between_solves=n`` does: the first period ends on the
    ``n``-th row, solving on the default weight-share schedule before it --
    every row at this half-life -- and then every ``n``-th row (task 278,
    "Default cadence first"; until then both counted from the first solve,
    on the third row, the floor of a row per coefficient). Measured from the
    first row, whose step is 0, it solved a row later, the whole stream
    long, which ``coef`` showed (task 278, D13)."""
    import warnings

    rng = np.random.default_rng(0)
    n = 60
    x = rng.standard_normal(n)
    df = pl.DataFrame({"x0": x, "x1": rng.standard_normal(n), "y0": 2.0 * x})

    def run(**kw):
        spec = rp.spec.lasso(
            "m",
            targets=["y0"],
            features=["x0", "x1"],
            penalties=[0.01],
            half_life=20.0,
            min_weight=1e9,
            max_rows_between_coefs=1,
            **kw,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", rp.ReadinessWarning)
            return rp.ModelBank([spec]).fit_predict(df).unnest("m")

    clock = run(solve_every=7.0)
    assert clock.equals(run(solve_every=1e9, max_rows_between_solves=7), null_equal=True)
    c = clock["coef"].to_list()
    assert [i for i in range(1, n) if c[i] != c[i - 1]] == [1, 2, 3, 4, 5, *range(6, n, 7)]


# ---- the keywords against each other (task 278, batch 27) ----


def _relations_frame(seed: int = 278, n: int = 2000) -> pl.DataFrame:
    """Three features of unlike scales and means, a slope that changes half
    way, a second target null where ``x0`` is high, uneven weights with a
    zero on the first row and every 37th, and a clock that is the row
    number."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    x = rng.standard_normal((n, 3)) * [1.0, 2.0, 0.5] + [0.5, -1.0, 3.0]
    beta = np.array([2.0, -1.0, 0.5])
    y = 1.0 + x @ beta + np.where(t < n / 2, 0.0, 1.5) * x[:, 0] + rng.standard_normal(n)
    z = 0.5 - x @ beta[::-1] + rng.standard_normal(n)
    z[x[:, 0] > 1.2] = np.nan
    w = rng.uniform(0.5, 1.5, n)
    w[::37] = 0.0
    return pl.DataFrame(
        {"t": t, "x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y, "w": w}
        | {"z": pl.Series(z).fill_nan(None)}
    )


_REL = dict(
    targets=["y", "z"],
    features=["x0", "x1", "x2"],
    clock="t",
    gap_cap=1e9,
    weight="w",
    half_life=200.0,
    min_weight=10.0,
    coef_every=0,
    max_rows_between_solves=1,
)
#: A descent run to the double's rounding, so two routes to one optimum can
#: be compared at a bound far under the default rule's.
_TIGHT = dict(tol=1e-14, max_iter=100_000)


def _rel_run(build, df, **kw) -> tuple[pl.DataFrame, rp.ModelBank]:
    bank = rp.ModelBank([build("m", **{**_REL, **kw})], threads=1)
    return bank.fit_predict(df).unnest("m"), bank


def _diff(a: pl.Series, b: pl.Series) -> float:
    pa, pb = a.to_numpy().astype(float), b.to_numpy().astype(float)
    np.testing.assert_array_equal(np.isnan(pa), np.isnan(pb))
    assert np.isfinite(pa).sum() > 1500
    return float(np.nanmax(np.abs(pa - pb)))


@pytest.mark.parametrize("penalty", [0.5, 0.05])
def test_an_elastic_net_with_no_l1_is_the_standardized_ridge(penalty):
    """``l1_ratio=0`` leaves the penalty ``l |b|^2 / 2`` on the standardized
    slopes, which is ``ewridge(standardize=True, ridge=l)``: the descent
    reaches the ridge's closed form. Measured 2026-10-26 at ``tol=1e-14``:
    5.3e-15 and 2.0e-14 apart in a prediction for the two penalties, no
    descent short of its rule; held to 1e-12."""
    df = _relations_frame()
    net, bank = _rel_run(rp.spec.lasso, df, penalties=[penalty], l1_ratio=0.0, **_TIGHT)
    # The net's noise gate reads `edf / n`, the ridge's in-sample form.
    ridge, _ = _rel_run(
        rp.spec.ewridge, df, ridge=penalty, standardize=True, error_inflation_form="in_sample"
    )
    assert int(bank.solve_failures()["solve_failures"].sum()) == 0
    for t in ("y", "z"):
        d = _diff(net[f"pred_{t}"], ridge[f"pred_{t}"])
        print(f"l1_ratio 0 at {penalty}, {t}: {d:.3g}")
        assert d < 1e-12, t


@pytest.mark.parametrize("l1_ratio", [1.0, 0.5])
def test_a_path_point_is_the_lone_penalty(l1_ratio):
    """Each point of the path is its own fit from the same sums. The first
    point's descent starts where a lone spec's does, so it is that spec, to
    the bit; a later one warm-starts from the point before it, so it
    reaches the same optimum by another route: 3.4e-14 (lasso) and 3.6e-14
    (elastic net) apart at ``tol=1e-14``, measured 2026-10-26; held to
    1e-12."""
    df = _relations_frame()
    kw = dict(l1_ratio=l1_ratio, **_TIGHT)
    path, _ = _rel_run(rp.spec.lasso, df, penalties=[0.5, 0.05], **kw)
    first, _ = _rel_run(rp.spec.lasso, df, penalties=[0.5], **kw)
    later, _ = _rel_run(rp.spec.lasso, df, penalties=[0.05], **kw)
    for t in ("y", "z"):
        assert path[f"pred_{t}__p0.5"].equals(first[f"pred_{t}"]), t
        d = _diff(path[f"pred_{t}__p0.05"], later[f"pred_{t}"])
        print(f"l1_ratio {l1_ratio}, {t}: the later point {d:.3g} from its lone spec")
        assert d < 1e-12, t
    # The two points are two fits.
    assert _diff(path["pred_y__p0.5"], path["pred_y__p0.05"]) > 1e-3


def test_one_sweep_is_a_failure_for_each_target_point_and_solve():
    """``max_iter=1`` with a ``tol`` no move can be under: every descent that
    moves a coefficient runs out of sweeps, and ``solve_failures`` counts
    one per target and path point, in each group. On this stream every
    coefficient clears at every point, so on each row whose solve moved the
    fit (``coef`` holds every target's every point) all of them moved: the
    count is targets x points x those rows, per group. A group's first row
    runs no descent (one row gives no slope), so its fit is not counted."""
    rng = np.random.default_rng(0)
    n = 400
    a, b, c = rng.normal(size=(3, n))
    x = np.column_stack([2.0 + a, 2.0 + a + 0.3 * b, -1.0 + c])
    df = pl.DataFrame(
        {"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "g": np.arange(n) % 2}
        | {
            "y": 0.7 + x @ np.array([1.0, -2.0, 0.5]) + 0.1 * rng.normal(size=n),
            "z": -0.3 + x @ np.array([0.5, 1.0, -1.0]) + 0.1 * rng.normal(size=n),
        }
    )
    points = [0.01, 0.001, 0.0]
    spec = rp.spec.lasso(
        "m",
        targets=["y", "z"],
        features=["x0", "x1", "x2"],
        penalties=points,
        half_life=float("inf"),
        max_iter=1,
        tol=1e-300,
        group="g",
        coef_every=0,
    )
    bank = rp.ModelBank([spec], threads=1)
    out = bank.fit_predict(df).unnest("m")
    got = dict(bank.solve_failures().select("group", "solve_failures").iter_rows())
    for g in (0, 1):
        coef = out.filter(pl.col("g") == g)["coef"].to_list()
        moved = sum(
            1
            for i, cf in enumerate(coef[1:], start=1)
            if cf is not None and (coef[i - 1] is None or cf != coef[i - 1])
        )
        print(f"group {g}: {moved} solves moved the fit, {got[str(g)]} counted")
        assert moved > n // 2 - 5
        assert got[str(g)] == 2 * len(points) * moved, g


def test_select_half_life_given_as_the_half_life_is_the_default():
    """The selection's memory defaults to the model's half-life: naming it
    is the same model, to the bit; another memory chooses otherwise."""
    df = _relations_frame()
    path = [0.5, 0.05, 0.0]
    default, _ = _rel_run(rp.spec.lasso, df, penalties=path)
    named, _ = _rel_run(rp.spec.lasso, df, penalties=path, select_half_life=200.0)
    assert default.equals(named, null_equal=True)
    other, _ = _rel_run(rp.spec.lasso, df, penalties=path, select_half_life=20.0)
    assert not other["penalty_selected_y"].equals(default["penalty_selected_y"])


def test_a_wide_lasso_is_the_same_in_chunks_after_a_save_and_in_a_window():
    """Fifty features, past the floor of the descent's sweep in parts (40):
    one chunk or many, and a save and load at any row, give the same
    numbers, coefficients included, decayed and in a window (PLAN 578j,
    TEST-5: no Python test of the lasso had more than eight features)."""
    rng = np.random.default_rng(5785)
    n, k = 260, 50
    x = 0.5 * rng.standard_normal((n, 1)) + rng.standard_normal((n, k))
    y = x[:, :6] @ np.array([2.0, -1.0, 0.5, 0.0, 1.5, -0.7]) + 0.3 * rng.standard_normal(n)
    names = [f"x{j}" for j in range(k)]
    df = pl.DataFrame({**{c: x[:, j] for j, c in enumerate(names)}, "y": y})
    for kw in ({"half_life": 100.0}, {"half_life": float("inf"), "window_size": 80.0}):
        spec = _spec([0.2, 0.02], targets=["y"], features=names, min_weight=60.0, **kw)
        one = rp.ModelBank([spec]).fit_predict(df)["m"]
        assert one.struct.field("pred_y__p0.02").is_not_null().sum() > 100, kw
        bank = rp.ModelBank([spec])
        many = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, n, 37)])
        coef = one.struct.field("coef")
        keep = coef.is_not_null()
        assert many.struct.field("coef").filter(keep).equals(coef.filter(keep)), kw
        assert (
            one.struct.unnest()
            .drop("coef")
            .equals(many.struct.unnest().drop("coef"), null_equal=True)
        ), kw
        for split in (61, 199):
            a = rp.ModelBank([spec])
            a.fit_predict(df.slice(0, split))
            b = rp.ModelBank.load_bytes(a.save_bytes(), specs=[spec])
            rest = df.slice(split)
            assert a.fit_predict(rest)["m"].equals(b.fit_predict(rest)["m"]), (kw, split)


def _factor_frame(k: int, rho: float, n: int, seed: int) -> pl.DataFrame:
    """Rows of ``k`` features correlated ``rho`` through one common factor, the
    target's slopes a ramp from -1 to 1: what the common factor carries is
    near 0, so the fit is all in the directions descent is slowest along."""
    rng = np.random.default_rng(seed)
    x = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1 - rho) * rng.standard_normal((n, k))
    y = x @ np.linspace(-1.0, 1.0, k) + rng.standard_normal(n)
    cols = {f"x{i}": x[:, i] for i in range(k)}
    return pl.DataFrame({"t": np.arange(n, dtype=float), "y": y, **cols})


@pytest.mark.parametrize(("k", "rho"), [(20, 0.9), (50, 0.7)])
@pytest.mark.parametrize("l1_ratio", [1.0, 0.5])
def test_correlated_features_are_solved_at_every_penalty(k, rho, l1_ratio):
    """Each penalty's fit over correlated features is scikit-learn's, run to
    a duality gap of 1e-14, at the defaults' 100 sweeps and with none counted
    out of sweeps past the warm-up. Cyclic descent alone closes by about a
    hundredth a sweep here, and each penalty but the first started again from
    its neighbour's fit at every solve, so the smaller ones stopped short by
    several standard errors, on settled streams as on new ones."""
    from sklearn.linear_model import ElasticNet

    n, path = 1500, [0.3, 0.1, 0.03, 0.01]
    df = _factor_frame(k, rho, n, 90820 + k)
    names = [f"x{i}" for i in range(k)]
    spec = rp.spec.lasso(
        "m",
        targets=["y"],
        features=names,
        penalties=path,
        l1_ratio=l1_ratio,
        half_life=float("inf"),
        max_rows_between_solves=50,
    )
    bank = rp.ModelBank([spec])
    bank.fit_predict(df)
    assert bank.solve_failures()["solve_failures"].sum() == 0
    x, y = df.select(names).to_numpy(), df["y"].to_numpy()
    sd = x.std(axis=0)
    coef = bank.coef()
    for penalty in path:
        want = ElasticNet(alpha=penalty, l1_ratio=l1_ratio, tol=1e-14, max_iter=1_000_000).fit(
            (x - x.mean(axis=0)) / sd, y
        )
        rows = coef.filter(pl.col("penalty") == penalty)
        slopes = dict(zip(rows["term"], rows["coef"], strict=True))
        got = np.array([slopes[c] for c in names]) * sd
        assert np.abs(got - want.coef_).max() < 1e-6, penalty


def test_correlated_features_are_the_same_in_chunks_and_after_a_save():
    """The exact step keeps nothing between solves: one chunk, chunks of 37
    rows, and a bank saved and loaded mid-stream give the same bits."""
    df = _factor_frame(20, 0.9, 900, 90830)
    spec = rp.spec.lasso(
        "m",
        targets=["y"],
        features=[f"x{i}" for i in range(20)],
        penalties=[0.1, 0.01, 0.0],
        half_life=200.0,
    )
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    parts = []
    for at in range(0, 900, 37):
        if at == 37 * 12:
            bank = rp.ModelBank.load_bytes(bank.save_bytes())
        parts.append(bank.fit_predict(df[at : at + 37])["m"])
    many = pl.concat(parts)
    coef = whole.struct.field("coef")
    keep = coef.is_not_null()
    assert many.struct.field("coef").filter(keep).equals(coef.filter(keep))
    assert many.struct.unnest().drop("coef").equals(whole.struct.unnest().drop("coef"))


@pytest.mark.parametrize("rho", [0.0, 0.9])
def test_an_elastic_net_on_fewer_rows_than_features_is_solved(rho):
    """60 features on 40 rows under ``l1_ratio=0.5``: the ridge part tells
    every feature apart, so each penalty has one optimum, scikit-learn's at a
    duality gap of 1e-14, reached in the defaults' 100 sweeps. The exact step
    there meets many slopes that change sign on the way."""
    from sklearn.linear_model import ElasticNet

    n, k, path = 40, 60, [0.3, 0.1, 0.03, 0.01, 0.005]
    df = _factor_frame(k, rho, n, 90860)
    names = [f"x{i}" for i in range(k)]
    spec = rp.spec.lasso(
        "m",
        targets=["y"],
        features=names,
        penalties=path,
        l1_ratio=0.5,
        half_life=float("inf"),
        min_weight=0.0,
        solve_every=1,
    )
    whole = rp.ModelBank([spec])
    out = whole.fit_predict(df)["m"]
    x, y = df.select(names).to_numpy(), df["y"].to_numpy()
    sd = x.std(axis=0)
    coef = whole.coef()
    for penalty in path:
        want = ElasticNet(alpha=penalty, l1_ratio=0.5, tol=1e-14, max_iter=1_000_000).fit(
            (x - x.mean(axis=0)) / sd, y
        )
        rows = coef.filter(pl.col("penalty") == penalty)
        slopes = dict(zip(rows["term"], rows["coef"], strict=True))
        got = np.array([slopes[c] for c in names]) * sd
        assert np.abs(got - want.coef_).max() < 1e-7, penalty
    bank = rp.ModelBank([spec])
    parts = []
    for at in range(0, n, 7):
        bank = rp.ModelBank.load_bytes(bank.save_bytes())
        parts.append(bank.fit_predict(df[at : at + 7])["m"])
    many = pl.concat(parts).struct.unnest().drop("coef")
    assert many.equals(out.struct.unnest().drop("coef"))
    assert bank.coef().equals(coef)


def test_a_lone_penalty_over_a_full_one_hot_set_is_near_its_optimum():
    """Every level of a category given its own column is singular at any row
    count. At ``window_size=300`` a lone 0.01 predicts within half a noise
    standard deviation of scikit-learn's fit of the window's rows, at the
    defaults."""
    from sklearn.linear_model import Lasso

    rng = np.random.default_rng(90870)
    n, k, window = 420, 30, 300
    x = np.sqrt(0.9) * rng.standard_normal((n, 1)) + np.sqrt(0.1) * rng.standard_normal((n, k))
    level = np.eye(4)[rng.integers(0, 4, n)]
    y = x @ np.linspace(1.0, -1.0, k) + level @ np.array([0.5, -0.5, 1.0, 0.0])
    y += rng.standard_normal(n)
    x = np.column_stack([x, level])
    names = [f"x{i}" for i in range(k + 4)]
    df = pl.DataFrame({"y": y, **{c: x[:, i] for i, c in enumerate(names)}})
    spec = rp.spec.lasso(
        "m",
        targets=["y"],
        features=names,
        penalties=[0.01],
        half_life=float("inf"),
        window_size=window,
        solve_every=1,
    )
    out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
    pred = out[next(c for c in out.columns if c.startswith("pred_y"))].to_numpy()
    gaps = []
    for i in range(window + 20, n, 10):
        # A row as old as the window is out of it.
        rows = slice(i - window + 1, i)
        mean, sd = x[rows].mean(axis=0), x[rows].std(axis=0)
        fit = Lasso(alpha=0.01, tol=1e-10, max_iter=1_000_000).fit((x[rows] - mean) / sd, y[rows])
        gaps.append(pred[i] - fit.predict(((x[i] - mean) / sd)[None])[0])
    assert np.sqrt(np.mean(np.square(gaps))) < 0.5


@pytest.mark.parametrize("penalties", [[0.1, 0.01, 1e-4, 0.0], [0.01], [1e-4], [0.0]])
@pytest.mark.parametrize("window", [12, 21, 30, 60])
def test_a_windows_fit_reads_nothing_of_the_rows_it_dropped(window, penalties):
    """A model run over 400 rows and one fed only the last ``window`` of them
    predict the next row alike, at the default ``max_iter``. The fit is of the
    ``window - 1`` rows in the window at that row: under, at and over the 20
    features. The first penalty's own last solution, which
    holds rows the window has dropped, once decided the fit of a window of
    fewer rows than features."""
    df = _factor_frame(20, 0.7, 401, 90850)
    spec = rp.spec.lasso(
        "m",
        targets=["y"],
        features=[f"x{i}" for i in range(20)],
        penalties=penalties,
        half_life=float("inf"),
        window_size=window,
        min_weight=5.0,
        solve_every=1,
    )
    long, fresh = rp.ModelBank([spec]), rp.ModelBank([spec])
    long.fit_predict(df[:400])
    fresh.fit_predict(df[400 - window : 400])
    got, want = (b.fit_predict(df[400:])["m"].struct.unnest() for b in (long, fresh))
    preds = [c for c in got.columns if c.startswith("pred_y")]
    assert preds
    for c in preds:
        assert got[c][0] == pytest.approx(want[c][0], abs=1e-6), c


@pytest.mark.parametrize("mode", ["decayed_weighted", "positive", "no_intercept"])
@pytest.mark.parametrize("l1_ratio", [1.0, 0.5])
def test_correlated_features_decayed_positive_and_no_intercept_match_sklearn(mode, l1_ratio):
    """Correlated features reach scikit-learn's optimum at the default 100
    sweeps (0 solve failures) across decayed/weighted streams, ``positive=True``
    sign constraints, and ``fit_intercept=False`` raw-moment scaling (PLAN 908,
    SLV-02)."""
    from sklearn.linear_model import ElasticNet

    k, rho, n = 20, 0.9, 1000
    path = [0.3, 0.1, 0.03, 0.01]
    names = [f"x{i}" for i in range(k)]
    rng = np.random.default_rng(
        {"decayed_weighted": 90891, "positive": 90892, "no_intercept": 90893}[mode]
    )
    shift = 2.5 if mode == "no_intercept" else 0.0
    x = (
        shift
        + np.sqrt(rho) * rng.standard_normal((n, 1))
        + np.sqrt(1 - rho) * rng.standard_normal((n, k))
    )
    slopes_true = (
        np.concatenate([np.full(k // 2, -0.5), np.linspace(0.2, 2.0, k - k // 2)])
        if mode == "positive"
        else np.linspace(-1.0, 1.0, k)
    )
    y = x @ slopes_true + rng.standard_normal(n)
    cols: dict[str, object] = {
        "t": np.arange(n, dtype=float),
        "y": y,
        **{names[i]: x[:, i] for i in range(k)},
    }
    spec_kw: dict[str, object] = dict(
        targets=["y"],
        features=names,
        penalties=path,
        l1_ratio=l1_ratio,
        max_rows_between_solves=50,
    )
    if mode == "decayed_weighted":
        hl = 200.0
        w_row = rng.uniform(0.5, 2.0, n)
        cols["w"] = w_row
        spec_kw.update(
            clock="t",
            gap_cap=100.0,
            weight="w",
            half_life=hl,
            solve_every=0.0,
            max_rows_between_solves=1,
        )
        sw = w_row * (0.5 ** (((n - 1) - np.arange(n, dtype=float)) / hl))
        sw_norm = sw / sw.sum() * n
        mu_x = np.average(x, axis=0, weights=sw)
        scale = np.sqrt(np.average((x - mu_x) ** 2, axis=0, weights=sw))
        z = (x - mu_x) / scale
        en_kw: dict[str, object] = {"fit_intercept": True, "positive": False}
        fit_kw: dict[str, object] = {"sample_weight": sw_norm}
    elif mode == "positive":
        spec_kw.update(half_life=float("inf"), positive=True)
        scale = x.std(axis=0)
        z = (x - x.mean(axis=0)) / scale
        en_kw = {"fit_intercept": True, "positive": True}
        fit_kw = {}
    else:
        spec_kw.update(half_life=float("inf"), fit_intercept=False)
        scale = np.sqrt(np.mean(x**2, axis=0))
        z = x / scale
        en_kw = {"fit_intercept": False, "positive": False}
        fit_kw = {}

    df = pl.DataFrame(cols)
    bank = rp.ModelBank([rp.spec.lasso("m", **spec_kw)])
    bank.fit_predict(df)
    assert bank.solve_failures()["solve_failures"].sum() == 0
    coef = bank.coef()
    for penalty in path:
        want = ElasticNet(
            alpha=penalty, l1_ratio=l1_ratio, tol=1e-14, max_iter=1_000_000, **en_kw
        ).fit(z, y, **fit_kw)
        rows = coef.filter(pl.col("penalty") == penalty)
        slopes = dict(zip(rows["term"], rows["coef"], strict=True))
        got = np.array([slopes[c] for c in names]) * scale
        assert np.abs(got - want.coef_).max() < 1e-6, (mode, l1_ratio, penalty)


@pytest.mark.parametrize(
    ("window", "positive"), [(8.0, False), (13.0, False), (20.0, False), (8.0, True)]
)
def test_windowed_lone_penalty_matches_geometric_walk_and_fresh_window(window, positive):
    """Under a window, a lone penalty walks down by factors of 3 from the null
    penalty, matching an explicit geometric path bit for bit across singular,
    boundary, full-rank, and ``positive=True`` regimes (PLAN 908, SLV-02)."""
    k = 12
    names = [f"x{i}" for i in range(k)]
    df = _factor_frame(k, 0.8, 80, 90894)
    way = [0.01]
    while way[-1] < 100.0:
        way.append(3.0 * way[-1])
    way.reverse()
    kw = dict(
        targets=["y"],
        features=names,
        half_life=float("inf"),
        window_size=window,
        min_weight=0.0,
        positive=positive,
        solve_every=1.0,
        max_rows_between_solves=1,
    )
    lone = rp.ModelBank([rp.spec.lasso("m", penalties=[0.01], **kw)]).fit_predict(df)["m"]
    walked = rp.ModelBank([rp.spec.lasso("m", penalties=way, **kw)]).fit_predict(df)["m"]
    assert lone.struct.field("pred_y").equals(walked.struct.field("pred_y__p0.01"), null_equal=True)
    # Chunk invariance and mid-stream save/load across the walk.
    bank = rp.ModelBank([rp.spec.lasso("m", penalties=[0.01], **kw)])
    parts = []
    for at in range(0, df.height, 13):
        if at == 39:
            bank = rp.ModelBank.load_bytes(bank.save_bytes())
        parts.append(bank.fit_predict(df[at : at + 13])["m"])
    many = pl.concat(parts)
    assert many.struct.field("pred_y").equals(lone.struct.field("pred_y"), null_equal=True)


@pytest.mark.parametrize("window", [12.0, 24.0])
def test_windowed_closed_both_and_right_drop_expired_rows_on_correlated_features(window):
    """On an exact dyadic clock, ``closed="right"`` drops rows of age
    ``== window_size`` while ``closed="both"`` keeps them; each matches a fresh
    bank fed only the rows inside its window (for both singular ``window < k``
    and full-rank ``window > k``), and the two differ at the exact boundary
    (PLAN 908, SLV-02)."""
    k = 16
    names = [f"x{i}" for i in range(k)]
    df = _factor_frame(k, 0.8, 90, 90895)
    for l1_ratio in (1.0, 0.5):
        preds = {}
        for closed in ("right", "both"):
            spec = rp.spec.lasso(
                "m",
                targets=["y"],
                features=names,
                penalties=[0.01],
                l1_ratio=l1_ratio,
                clock="t",
                gap_cap=100.0,
                half_life=float("inf"),
                window_size=window,
                closed=closed,
                min_weight=5.0,
                solve_every=1.0,
                max_rows_between_solves=1,
            )
            long = rp.ModelBank([spec])
            long.fit_predict(df[:89])
            got = long.fit_predict(df[89:])["m"].struct.unnest()
            # Row 89 has t=89: "right" keeps age < window; "both" keeps age <= window.
            start = 89 - int(window) + (1 if closed == "right" else 0)
            fresh = rp.ModelBank([spec])
            fresh.fit_predict(df[start:89])
            want = fresh.fit_predict(df[89:])["m"].struct.unnest()
            assert got["weight_sum"][0] == pytest.approx(want["weight_sum"][0], abs=1e-12)
            assert got["pred_y"][0] == pytest.approx(want["pred_y"][0], abs=1e-6)
            preds[closed] = got["pred_y"][0]
        assert abs(preds["right"] - preds["both"]) > 1e-4, (window, l1_ratio)


def test_windowed_default_floor_after_gap_matches_predict_on_both_sides():
    """Under a clock window with default ``min_weight``, a gap trims expired
    rows before gating: gaps leaving fewer rows than the ``k + 1`` Kish floor
    are withheld with ``below_min_weight`` and report the trimmed weight, while
    a shorter gap keeping enough rows serves and matches a fresh bank fed only
    the kept rows; ``fit_predict`` and ``predict`` agree on every branch, and
    chunking plus save/load preserve the result (PLAN 1075)."""
    rng = np.random.default_rng(1075)
    n0 = 30
    x = rng.standard_normal((n0 + 1, 4))
    y = 1.0 + x @ np.array([1.0, -0.5, 0.3, 0.8]) + 0.2 * rng.standard_normal(n0 + 1)
    names = [f"x{i}" for i in range(4)]
    base = pl.DataFrame(
        {"t": np.arange(n0, dtype=float), "y": y[:n0], **{names[i]: x[:n0, i] for i in range(4)}}
    )
    spec = rp.spec.lasso(
        "m",
        targets=["y"],
        features=names,
        penalties=[0.1, 0.01],
        clock="t",
        gap_cap=100.0,
        half_life=float("inf"),
        window_size=10.0,
        solve_every=1.0,
        max_rows_between_solves=1,
    )
    for gap, expect_weight, expect_served in (
        (4.5, 6.0, True),
        (9.5, 1.0, False),
        (10.5, 0.0, False),
    ):
        nxt = pl.DataFrame(
            {"t": [29.0 + gap], "y": [y[n0]], **{names[i]: [x[n0, i]] for i in range(4)}}
        )
        full = pl.concat([base, nxt])
        whole = rp.ModelBank([spec]).fit_predict(full)["m"].struct.unnest()[-1:]

        b1 = rp.ModelBank([spec])
        b1.fit(base)
        b2 = rp.ModelBank.load_bytes(b1.save_bytes())
        fp = b1.fit_predict(nxt)["m"].struct.unnest()
        pr = b2.predict(nxt)["m"].struct.unnest()

        assert fp["weight_sum"][0] == pytest.approx(expect_weight, abs=1e-12), gap
        assert pr["weight_sum"][0] == pytest.approx(expect_weight, abs=1e-12), gap
        assert whole.drop("coef").equals(fp.drop("coef"), null_equal=True), gap
        for col in ("pred_y__p0.1", "pred_y__p0.01", "weight_sum", "withheld_reason"):
            assert fp[col].equals(pr[col], null_equal=True), (gap, col)
        if expect_served:
            assert fp["withheld_reason"][0] is None
            assert np.isfinite(fp["pred_y__p0.01"][0])
            # Matches a fresh bank fed only the 6 rows kept inside the window (t=24..29).
            fresh = rp.ModelBank([spec])
            fresh.fit_predict(base[24:])
            want = fresh.fit_predict(nxt)["m"].struct.unnest()
            assert fp["pred_y__p0.01"][0] == pytest.approx(want["pred_y__p0.01"][0], abs=1e-6)
        else:
            assert fp["withheld_reason"][0] == "below_min_weight"
            assert fp["pred_y__p0.01"][0] is None


def test_windowed_selection_keeps_penalty_across_absence_and_first_row_back():
    """After a target is absent longer than ``window_size``, rows that fold no
    selection error (a weight-0 row, a null-target row, and the target's first
    row back before it is predicted) must keep its last ``penalty_selected``
    rather than re-selecting on dropped history remnants; once it warms back up
    and is scored on new errors, selection updates normally (PLAN 1126)."""
    rng = np.random.default_rng(1126)
    spec = rp.spec.lasso(
        "m",
        targets=["y0", "y1"],
        features=["x0", "x1"],
        penalties=[0.05, 0.0],
        clock="t",
        gap_cap=10.0,
        weight="w",
        lam=0.75,
        window_size=5.0,
        min_weight=0.0,
        solve_every=1.0,
        max_rows_between_solves=1,
    )
    bank = rp.ModelBank([spec])
    t = 0.0
    # 59 rows at legal weight 1e-100: clean linear signal makes whole-history sel_err favor 0.0.
    for _ in range(59):
        x0, x1 = float(rng.standard_normal()), float(rng.standard_normal())
        y0 = 0.5 + x0 - x1 + 0.1 * float(rng.standard_normal())
        y1 = -0.2 + 0.8 * x0 + 0.6 * x1 + 0.05 * float(rng.standard_normal())
        bank.fit_predict(
            pl.DataFrame({"t": [t], "x0": [x0], "x1": [x1], "y0": [y0], "y1": [y1], "w": [1e-100]})
        )
        t += 1.0
    # Row 59 hits the 0.05 prediction exactly so the active window chooses 0.05 while the 60-row
    # history still favors 0.0.
    x0, x1 = float(rng.standard_normal()), float(rng.standard_normal())
    y0 = 0.5 + x0 - x1 + 0.1 * float(rng.standard_normal())
    probe59 = pl.DataFrame(
        {"t": [t], "x0": [x0], "x1": [x1], "y0": [y0], "y1": [0.0], "w": [1e-100]}
    )
    p05 = float(bank.predict(probe59)["m"].struct.field("pred_y1__p0.05")[0])
    bank.fit_predict(
        pl.DataFrame({"t": [t], "x0": [x0], "x1": [x1], "y0": [y0], "y1": [p05], "w": [1e-100]})
    )
    t += 1.0

    # 1,800 rows without y1: sel_w[1] decays to the 0.75 subnormal fixed point (> 0) with zero
    # rows of y1 inside the 5-unit window.
    n_abs = 1800
    x_abs = rng.standard_normal((n_abs, 2))
    y0_abs = 0.5 + x_abs[:, 0] - x_abs[:, 1] + 0.1 * rng.standard_normal(n_abs)
    abs_df = pl.DataFrame(
        {
            "t": t + np.arange(n_abs, dtype=float),
            "x0": x_abs[:, 0],
            "x1": x_abs[:, 1],
            "y0": y0_abs,
            "y1": pl.Series([None] * n_abs, dtype=pl.Float64),
            "w": np.ones(n_abs),
        }
    )
    out_abs = bank.fit_predict(abs_df)["m"].struct.unnest()
    t += n_abs
    assert out_abs["penalty_selected_y1"][-1] == 0.05

    # Save/load check right before the non-scoring probes.
    restored = rp.ModelBank.load_bytes(bank.save_bytes())
    for b in (bank, restored):
        # (1) weight-0 row with y1 present leaves penalty_selected_y1 at 0.05
        r_w0 = pl.DataFrame(
            {"t": [t], "x0": [0.5], "x1": [-0.3], "y0": [0.4], "y1": [0.4], "w": [0.0]}
        )
        b.fit_predict(r_w0)
        assert b.predict(r_w0)["m"].struct.field("penalty_selected_y1")[0] == 0.05

        # (2) weight-1 row with y1 null leaves penalty_selected_y1 at 0.05
        r_null = pl.DataFrame(
            {
                "t": [t],
                "x0": [0.5],
                "x1": [-0.3],
                "y0": [0.4],
                "y1": pl.Series([None], dtype=pl.Float64),
                "w": [1.0],
            }
        )
        b.fit_predict(r_null)
        assert b.predict(r_null)["m"].struct.field("penalty_selected_y1")[0] == 0.05

        # (3) y1's first row back (weight 1, not yet predicted -> no error folded) keeps 0.05.
        r_back = pl.DataFrame(
            {"t": [t + 1.0], "x0": [0.7], "x1": [-0.2], "y0": [0.6], "y1": [0.6], "w": [1.0]}
        )
        o_back = b.fit_predict(r_back)["m"].struct.unnest()
        assert o_back["pred_y1__p0"][0] is None
        assert o_back["penalty_selected_y1"][0] == 0.05
        assert b.predict(r_back)["m"].struct.field("penalty_selected_y1")[0] == 0.05

        # (4) PLAN 1143: advancing to the 2nd row back (predict, fit_predict, or a null
        # target row) must keep 0.05 while the window still holds no scored row of y1
        # (kish < floor = 3), even after save/load.
        r_back2 = pl.DataFrame(
            {"t": [t + 2.0], "x0": [-0.4], "x1": [0.8], "y0": [0.1], "y1": [0.1], "w": [1.0]}
        )
        assert b.predict(r_back2)["m"].struct.field("penalty_selected_y1")[0] == 0.05
        b_after_first = rp.ModelBank.load_bytes(b.save_bytes())
        o_back2 = b_after_first.fit_predict(r_back2)["m"].struct.unnest()
        assert o_back2["penalty_selected_y1"][0] == 0.05
        r_back3_null = pl.DataFrame(
            {
                "t": [t + 3.0],
                "x0": [0.2],
                "x1": [-0.5],
                "y0": [0.3],
                "y1": pl.Series([None], dtype=pl.Float64),
                "w": [1.0],
            }
        )
        assert (
            b_after_first.fit_predict(r_back3_null)["m"].struct.field("penalty_selected_y1")[0]
            == 0.05
        )

    # Other side: advance row-by-row on returning clean linear signal. With lam=0.75 and
    # k=2 (scoring floor k + 1 = 3), rows 2, 3, and 4 back have kish = 1.0, 1.96, 2.85 < 3
    # (unscored) and row 5 back is the first scored row (still 0.05 OOS), so rows 0..4 of
    # out_ret (rows 2..5 back) all keep 0.05, and row 6 back switches to 0.0.
    x_ret = rng.standard_normal((15, 2))
    y0_ret = 0.5 + x_ret[:, 0] - x_ret[:, 1] + 0.1 * rng.standard_normal(15)
    y1_ret = -0.2 + 0.8 * x_ret[:, 0] + 0.6 * x_ret[:, 1]
    out_ret = bank.fit_predict(
        pl.DataFrame(
            {
                "t": (t + 2.0) + np.arange(15, dtype=float),
                "x0": x_ret[:, 0],
                "x1": x_ret[:, 1],
                "y0": y0_ret,
                "y1": y1_ret,
                "w": np.ones(15),
            }
        )
    )["m"].struct.unnest()
    assert out_ret["penalty_selected_y1"][:4].to_list() == [0.05, 0.05, 0.05, 0.05]
    assert out_ret["penalty_selected_y1"][4] == 0.0
    assert out_ret["penalty_selected_y1"][-1] == 0.0
