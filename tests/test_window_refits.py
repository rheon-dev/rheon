"""Every model with a hard window against a refit of the rows inside it, by
``numpy`` and ``scipy``, on the streams that used to leave something behind:
a value far off in a target, in a feature or in both, values that grow, a row
of a weight that dwarfs the rest, labels that come late, a clock with gaps
longer than the window, blocks of several rows, and groups.

A window is held as sums of the rows inside it, pooled, and nothing is ever
subtracted, so once a row has left, the fit is the fit of the rows that stay,
to rounding, whatever the row held."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.stats import multivariate_normal

from rheon import polars as rp

TIER = "mixed"

GRID = pytest.mark.extended(reason="a refit of every row's window on each further stream")

KINDS = ("ewridge", "lasso", "ar", "vector_ar", "marginal", "ew_cov", "ew_class")
LAGS = {"ar": 2, "vector_ar": 1}
WINDOW = 60.0
AT, N = 150, 520


def _spec(kind: str, **kw: Any) -> dict[str, Any]:
    f = ["x0", "x1"]
    if kind in ("ewridge", "lasso", "vector_ar"):
        # Solved for every read, not once enough new weight has come.
        kw["max_rows_between_solves"] = 1
    if kind == "ewridge":
        return rp.spec.ewridge(
            "m", targets=["y"], features=f, ridge=1e-12, max_error_inflation=math.inf, **kw
        )
    if kind == "lasso":
        return rp.spec.lasso("m", targets=["y"], features=f, penalties=[1e-12], **kw)
    if kind == "ar":
        return rp.spec.ar(
            "m", targets=["y"], lags=2, ridge=1e-12, max_error_inflation=math.inf, **kw
        )
    if kind == "vector_ar":
        return rp.spec.vector_ar(
            "m",
            targets=["y", "z"],
            lags=1,
            ridge=1e-12,
            max_error_inflation=math.inf,
            **kw,
        )
    if kind == "marginal":
        return rp.spec.marginal("m", targets=["y"], features=f, **kw)
    if kind == "ew_cov":
        return rp.spec.ew_cov("m", features=f, stats=["mean", "var", "cov"], bias=True, **kw)
    return rp.spec.ew_class(
        "m",
        features=f,
        label="lab",
        classes=["a", "b"],
        precision_prior=1e-12,
        reg_param=0.0,
        **kw,
    )


class Stream:
    """A frame, the parameters it is read with, and when each row is learned."""

    def __init__(self, name: str, n: int = N, seed: int = 1205) -> None:
        g = np.random.default_rng(seed)
        self.name, self.n = name, n
        x = g.normal(size=(n, 2))
        z = np.zeros((n, 2))
        e = g.normal(size=(n, 2))
        for i in range(1, n):
            z[i] = [0.5, -0.2] + z[i - 1] @ np.array([[0.5, 0.2], [0.1, 0.4]]) + e[i]
        # `y` follows the features and its own past, so every model has a fit.
        y = z[:, 0] + x @ [0.8, -0.5]
        self.lab = np.where(x[:, 0] + g.normal(0.0, 0.7, n) > 0.0, "a", "b")
        self.w = np.ones(n)
        self.t = np.arange(n, dtype=float)
        self.known = self.t
        self.kw: dict[str, Any] = {}
        self.block = 1
        self.last_far = AT
        if name in ("far", "blocks", "late", "gaps"):
            y[AT] += 1e12
            x[AT + 1, 0] -= 1e9
            x[AT + 2] += [1e6, -1e10]
            self.last_far = AT + 2
        if name == "growing":
            for j in range(12):
                y[AT + j] += 10.0**j
                x[AT + j, 0] -= 10.0 ** (j - 1)
                x[AT + j, 1] += 10.0 ** (j - 2)
            self.last_far = AT + 11
        if name in ("heavy", "late", "gaps"):
            self.w = 10.0 ** g.uniform(-1.0, 1.0, n)
            self.w[AT] = 1e12
            self.kw["weight"] = "w"
        if name == "blocks":
            self.kw["max_rows_between_snapshots"] = self.block = 10
        if name in ("late", "gaps"):
            self.t = np.cumsum(g.choice([0.25, 1.0, 3.0], n))
            self.kw |= {"clock": "t", "gap_cap": 1e6}
            self.known = self.t
        if name == "gaps":
            self.t = self.t + 200.0 * (np.arange(n) >= 300) + 45.0 * (np.arange(n) >= 400)
            self.known = self.t
        if name == "late":
            self.known = self.t + g.integers(0, 25, n)
            self.kw["label_clock"] = "known"
        self.x, self.y, self.z = x, y, z[:, 1]

    def frame(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "t": self.t,
                "known": self.known,
                "w": self.w,
                "x0": self.x[:, 0],
                "x1": self.x[:, 1],
                "y": self.y,
                "z": self.z,
                "lab": self.lab,
            }
        )

    def inside(self, i: int, read_after: bool = False) -> np.ndarray:
        """The rows a read at row ``i`` holds: known by then and younger than
        the window; row ``i`` too where the read comes after it, unless rows
        wait for their labels, which the next row releases."""
        rows = np.arange(i + 1 if read_after and self.name != "late" else i)
        keep = (self.t[i] - self.t[rows] < WINDOW) & (self.known[rows] <= self.t[i])
        return rows[keep]


def _wls(z: np.ndarray, y: np.ndarray, w: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Weighted least squares with an intercept, predicting at ``at``."""
    sw = np.sqrt(w / w.max())
    a = np.column_stack([np.ones(len(z)), z])
    return np.concatenate([[1.0], at]) @ np.linalg.lstsq(a * sw[:, None], (y.T * sw).T)[0]


def refit(kind: str, s: Stream, rows: np.ndarray, i: int, half_life: float) -> dict[str, float]:
    """What ``kind`` reads at row ``i`` from ``rows``, by numpy and scipy."""
    lags = LAGS.get(kind, 0)
    rows = rows[rows >= lags]
    w = s.w[rows] * 0.5 ** ((s.t[i] - s.t[rows]) / half_life)
    if kind in ("ewridge", "lasso"):
        return {"pred_y": float(_wls(s.x[rows], s.y[rows], w, s.x[i]))}
    if kind == "ar":
        z = np.column_stack([s.y[rows - 1], s.y[rows - 2]])
        return {"pred_y": float(_wls(z, s.y[rows], w, s.y[[i - 1, i - 2]]))}
    if kind == "vector_ar":
        both = np.column_stack([s.y, s.z])
        p = _wls(both[rows - 1], both[rows], w, both[i - 1])
        return {"pred_y": float(p[0]), "pred_z": float(p[1])}
    if kind == "ew_class":
        logp = []
        for c in ("a", "b"):
            of = s.lab[rows] == c
            cov = np.cov(s.x[rows][of].T, aweights=w[of], ddof=0)
            mean = np.average(s.x[rows][of], axis=0, weights=w[of])
            logp.append(np.log(w[of].sum()) + multivariate_normal(mean, cov).logpdf(s.x[i]))
        return {"p_a": float(1.0 / (1.0 + np.exp(logp[1] - logp[0])))}
    cols = {"x0": s.x[rows, 0], "x1": s.x[rows, 1]}
    if kind == "ew_cov":
        cov = np.cov(np.vstack(list(cols.values())), aweights=w, ddof=0)
        out = {f"mean_{k}": float(np.average(v, weights=w)) for k, v in cols.items()}
        return out | {"var_x0": cov[0, 0], "var_x1": cov[1, 1], "cov_x0_x1": cov[0, 1]}
    out = {}
    for k, v in cols.items():
        cov = np.cov(np.vstack([v, s.y[rows]]), aweights=w, ddof=0)
        out |= {
            f"{k} mean_x": float(np.average(v, weights=w)),
            f"{k} mean_y": float(np.average(s.y[rows], weights=w)),
            f"{k} var_x": cov[0, 0],
            f"{k} var_y": cov[1, 1],
            f"{k} cov": cov[0, 1],
            f"{k} beta": cov[0, 1] / cov[0, 0],
        }
    return out


def table(bank: rp.ModelBank) -> dict[str, float]:
    """``marginal``'s table as one row."""
    out = {}
    for r in bank.marginal("m").iter_rows(named=True):
        for k in ("mean_x", "mean_y", "var_x", "var_y", "cov", "beta"):
            out[f"{r['feature']} {k}"] = r[k]
    return out


def reads(kind: str, spec: dict[str, Any], df: pl.DataFrame, at: list[int]) -> dict[int, dict]:
    """The model's read at each row of ``at``: the row's own output, or for
    ``marginal`` its table once the row is learned."""
    bank = rp.ModelBank([spec])
    if kind != "marginal":
        out = bank.fit_predict(df)["m"].struct.unnest()
        return {i: out.row(i, named=True) for i in at}
    got, start = {}, 0
    for i in at:
        bank.fit_predict(df[start : i + 1])
        got[i], start = table(bank), i + 1
    return got


def gap(got: dict[str, Any], want: dict[str, float]) -> float:
    """The largest difference, against ``1 + |want|``; a null is infinite."""
    return max(
        math.inf if got[k] is None else abs(got[k] - v) / (1.0 + abs(v)) for k, v in want.items()
    )


STREAMS = ("far", "growing", "heavy", "late", "gaps", "blocks")


def _cases() -> list[Any]:
    """The essentials run each model on one stream and each stream once."""
    keep = {
        ("ewridge", "late", 30.0),
        ("lasso", "gaps", 30.0),
        ("ar", "far", math.inf),
        ("vector_ar", "blocks", 30.0),
        ("marginal", "late", 30.0),
        ("ew_cov", "growing", 30.0),
        ("ew_class", "heavy", math.inf),
    }
    return [
        pytest.param(k, s, h, id=f"{k}-{s}-{h}", marks=() if (k, s, h) in keep else GRID)
        for k in KINDS
        for s in STREAMS
        for h in (math.inf, 30.0)
        # Rows without a target of their own have no label to wait for, and
        # lags are of rows in order.
        if not (s == "late" and k in ("ar", "vector_ar", "ew_cov"))
    ]


@pytest.mark.parametrize(("kind", "stream", "half_life"), _cases())
def test_a_window_reads_as_a_refit_of_its_rows(kind: str, stream: str, half_life: float) -> None:
    s = Stream(stream)
    spec = _spec(kind, half_life=half_life, window_size=WINDOW, min_weight=1e-9, **s.kw)
    after = kind == "marginal"
    lags = LAGS.get(kind, 0)
    # From the first row whose window holds no far value, lagged or not.
    first = int(np.searchsorted(s.t, s.t[s.last_far + lags] + WINDOW)) + s.block + 1
    checked, worst = 0, (0.0, -1)
    at = list(range(first, s.n, 7))
    got = reads(kind, spec, s.frame(), at)
    for i in at:
        rows = s.inside(i, after)
        if len(rows) < 25:
            continue
        # A block of several rows leaves whole, as soon as its oldest row
        # has: the window begins under a block inside its edge.
        starts = [rows[b:] for b in range(s.block)]
        d = min(gap(got[i], refit(kind, s, r, i, half_life)) for r in starts)
        worst = max(worst, (d, i))
        checked += 1
    print(f"{kind} {stream} {half_life}: {worst[0]:.2g} at row {worst[1]}, {checked} rows")
    assert checked >= 25
    assert worst[0] < 1e-9, worst


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("heavy", [1e6, 1e20, 1e60])
def test_light_rows_are_read_once_a_heavy_one_has_left(kind: str, heavy: float) -> None:
    """The rows inside count for all of the window whatever share of the
    stream's weight they are: 1e-5 of it, or 1e-59, which once read as an
    empty window. One that is empty, after a step longer than the window,
    still withholds."""
    s = Stream("plain")
    s.w[AT] = heavy
    s.t = s.t + 2.0 * WINDOW * (np.arange(s.n) >= 400)
    s.known = s.t
    kw = {"half_life": 30.0, "window_size": WINDOW, "weight": "w", "clock": "t", "gap_cap": 1e6}
    spec = _spec(kind, min_weight=1e-9, **kw)
    first = AT + LAGS.get(kind, 0) + int(WINDOW)
    at = [first, first + 1, first + 40]
    got = reads(kind, spec, s.frame(), at)
    for i in at:
        want = refit(kind, s, s.inside(i, kind == "marginal"), i, 30.0)
        assert gap(got[i], want) < 1e-9, i
    if kind == "marginal":
        # Its table is read with the row in it: the first past the step alone.
        table_at = reads(kind, spec, s.frame(), [400])[400]
        assert table_at["x0 mean_x"] == s.x[400, 0]
        return
    out = rp.ModelBank([spec]).fit_predict(s.frame())["m"].struct.unnest()
    assert out["withheld_reason"][400] is not None
    assert out["weight_sum"][400] == 0.0


@pytest.mark.parametrize("kind", ["ewridge", "lasso", "ar", "vector_ar"])
@pytest.mark.parametrize("block", [1, 4])
def test_an_empty_window_reports_no_coefficients(kind: str, block: int) -> None:
    """A call whose last row found no row inside the window, and has no weight
    to teach one, writes no ``coef`` there, and not the fit of rows that have
    left; one a row before does."""
    s = Stream("plain")
    s.t = s.t + 100.0 * WINDOW * (np.arange(s.n) >= 400)
    s.w[400] = 0.0
    kw = {"half_life": 30.0, "window_size": WINDOW, "min_weight": 0.0, "weight": "w"}
    spec = _spec(kind, clock="t", gap_cap=1e6, max_rows_between_snapshots=block, **kw)

    def coef(rows: int) -> pl.Series:
        out = rp.ModelBank([spec]).fit_predict(s.frame().head(rows))["m"].struct.unnest()
        return out["coef"].tail(1).explode(empty_as_null=True).drop_nulls()

    # Whatever the library writes for no fit, no number is one of it.
    assert len(coef(400)) and coef(400).is_finite().all()
    assert not coef(401).is_finite().any()


@pytest.mark.parametrize("kind", KINDS)
def test_two_groups_each_read_their_own_windows(kind: str) -> None:
    """Two groups' rows interleaved, one with far values: each reads as it
    does alone, to the bit."""
    a, b = Stream("far"), Stream("growing", seed=7)
    kw: dict[str, Any] = {"half_life": 30.0, "window_size": WINDOW, "min_weight": 1e-9}
    both = pl.concat(
        [s.frame().with_row_index("i").with_columns(g=pl.lit(g)) for g, s in (("a", a), ("b", b))]
    ).sort("i", "g")
    grouped = rp.ModelBank([_spec(kind, group="g", **kw)])
    out = both.select("g").with_columns(grouped.fit_predict(both)["m"])
    for g, s in (("a", a), ("b", b)):
        alone = rp.ModelBank([_spec(kind, **kw)])
        want = alone.fit_predict(s.frame())["m"].struct.unnest()
        got = out.filter(pl.col("g") == g)["m"].struct.unnest()
        assert got.drop("coef", strict=False).equals(
            want.drop("coef", strict=False), null_equal=True
        )
        if kind == "marginal":
            of = grouped.marginal("m").filter(pl.col("group") == g).drop("group")
            assert of.equals(alone.marginal("m").drop("group"), null_equal=True)


@pytest.mark.parametrize(
    ("covariance", "prior", "half_life"),
    [
        pytest.param(c, p, h, marks=() if (c, p, h) in {("diag", 1e-9, math.inf)} else GRID)
        for c in ("diag", "tied", "full")
        for p in (1e-9, 0.05)
        for h in (math.inf, 3.0)
    ],
)
def test_classes_under_late_labels_read_as_a_fit_of_their_rows(
    covariance: str, prior: float, half_life: float
) -> None:
    """``ew_class`` whose labels come late, and out of order, against a bank
    without a window given the rows inside alone, in the order of their own
    times: a class's rows, its spread and the row its prior starts at are
    those of the window however the labels came. A class's last rows in time
    are not the last learned, and a window of few rows of it holds one or two."""
    g = np.random.default_rng(11)
    n = 300
    x = g.normal(size=(n, 2))
    t = np.cumsum(g.choice([0.25, 1.0, 3.0], n))
    df = pl.DataFrame(
        {
            "t": t,
            "known": t + g.integers(0, 12, n),
            "w": np.exp(g.normal(size=n)),
            "x0": x[:, 0],
            "x1": x[:, 1],
            "lab": np.where(x[:, 0] + g.normal(0.0, 0.7, n) > 0.0, "a", "b"),
        }
    )
    window = 16.0
    spec = {
        "features": ["x0", "x1"],
        "label": "lab",
        "classes": ["a", "b"],
        "covariance_type": covariance,
        "precision_prior": prior,
        "half_life": half_life,
        "min_weight": 1e-9,
        "weight": "w",
        "clock": "t",
        "gap_cap": 1e6,
    }
    late = rp.spec.ew_class("m", window_size=window, label_clock="known", **spec)
    got = rp.ModelBank([late]).fit_predict(df)["m"].struct.unnest()
    known, checked = df["known"].to_numpy(), 0
    for i in range(8, n, 3):
        inside = np.flatnonzero((t[i] - t[:i] < window) & (known[:i] <= t[i]))
        if len(set(df["lab"].gather(inside))) < 2:
            continue
        bank = rp.ModelBank([rp.spec.ew_class("m", **spec)])
        want = bank.fit_predict(df[[*inside.tolist(), i]])["m"].struct.unnest().row(-1, named=True)
        assert got["class"][i] == want["class"], i
        for k in ("p_a", "p_b", "weight_sum"):
            assert abs(got[k][i] - want[k]) < 1e-9 * (1.0 + want["weight_sum"]), (i, k)
        checked += 1
    assert checked > 70


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("block", [1, 4])
@pytest.mark.parametrize("late", [False, pytest.param(True, marks=GRID)])
def test_chunks_and_a_save_at_every_row_change_nothing(kind, block, late, tmp_path) -> None:
    """One call against a call a row, the bank saved and loaded between every
    two: before, on and after the row the window's older half is pooled again
    at, with that half partly gone, and with a block open. To the bit. Once
    more with rows of weight 0 and, where the model waits for a label, labels
    that come up to a window late."""
    s = Stream("far")
    kw: dict[str, Any] = {"half_life": 30.0, "window_size": 16.0, "min_weight": 1e-9}
    if late:
        g = np.random.default_rng(23)
        s.w = np.where(g.random(s.n) < 0.2, 0.0, np.exp(g.normal(size=s.n)))
        s.t = np.cumsum(g.choice([0.0, 0.5, 1.0, 2.0], s.n))
        s.known = s.t + g.integers(0, 17, s.n)
        kw |= {"weight": "w", "clock": "t", "gap_cap": 1e6}
        if kind not in ("ar", "vector_ar", "ew_cov"):
            kw["label_clock"] = "known"
    df = s.frame()[AT - 15 : AT + 55]
    if block > 1:
        kw["max_rows_between_snapshots"] = block
    whole = rp.ModelBank([_spec(kind, **kw)])
    # Written on a call's last row alone, so no field of these rows.
    last = ("coef", "support_coef")
    want = whole.fit_predict(df)["m"].struct.unnest().drop(last, strict=False)
    bank = rp.ModelBank([_spec(kind, **kw)])
    parts = []
    for i in range(len(df)):
        parts.append(bank.fit_predict(df[i])["m"])
        bank.save(tmp_path / "b")
        bank = rp.ModelBank.load(tmp_path / "b")
    got = pl.concat(parts).struct.unnest().drop(last, strict=False)
    assert got.equals(want, null_equal=True)
    if kind == "marginal":
        assert table(bank) == table(whole)
    whole.save(tmp_path / "w")
    assert (tmp_path / "w").read_bytes() == (tmp_path / "b").read_bytes()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("block", [1, 4])
def test_rows_of_weight_0_change_nothing(kind, block) -> None:
    """Rows of weight 0 put anywhere, the window's edges and its first row
    included, leave every other row's read as it was, to the bit."""
    s = Stream("far")
    df = s.frame()[AT - 15 : AT + 55]
    kw: dict[str, Any] = {"half_life": 30.0, "window_size": 16.0, "min_weight": 1e-9}
    if block > 1:
        kw["max_rows_between_snapshots"] = block
    spec = _spec(kind, weight="w", **kw)
    idle = np.random.default_rng(3).integers(0, len(df), 40)
    idle = pl.Series(np.sort(np.append(idle, [0, 0]))).cast(pl.UInt32)
    more = (
        pl.concat(
            [
                df.with_row_index("i").with_columns(o=pl.lit(1)),
                df.with_row_index("i")[idle].with_columns(
                    pl.lit(0.0).alias("w"), pl.col("x0", "x1", "y", "z") * 1e6, o=pl.lit(0)
                ),
            ]
        )
        .sort("i", "o", maintain_order=True)
        .drop("i")
    )
    plain, with_idle = rp.ModelBank([spec]), rp.ModelBank([spec])
    want = plain.fit_predict(df)["m"].struct.unnest().drop("coef", strict=False)
    got = more.select("o").with_columns(with_idle.fit_predict(more.drop("o"))["m"])
    got = got.filter(pl.col("o") == 1)["m"].struct.unnest().drop("coef", strict=False)
    assert got.equals(want, null_equal=True)
    if kind == "marginal":
        assert table(plain) == table(with_idle)


@pytest.mark.parametrize("half_life", [math.inf, 30.0])
def test_a_column_held_over_the_window_reads_exactly_0(half_life: float) -> None:
    """After far values and at weights over 24 decades, a column at one value
    over the window has a variance and covariances of exactly 0, and a target
    there slopes of exactly 0 and a spread of exactly 0."""
    s = Stream("far")
    s.w = 10.0 ** np.random.default_rng(5).uniform(-12.0, 12.0, s.n)
    held = AT + 40
    s.x[held:, 0], s.y[held:] = 0.1, 1234.56789
    kw = {"half_life": half_life, "window_size": WINDOW, "min_weight": 1e-300, "weight": "w"}
    df = s.frame()
    first = held + int(WINDOW)
    cov = rp.ModelBank([_spec("ew_cov", **kw)]).fit_predict(df)["m"].struct.unnest()[first:]
    assert (cov["var_x0"] == 0.0).all() and (cov["cov_x0_x1"] == 0.0).all()
    assert (cov["mean_x0"] == 0.1).all() and (cov["var_x1"] > 0.0).all()
    bank = rp.ModelBank([_spec("marginal", **kw)])
    bank.fit_predict(df)
    pairs = table(bank)
    assert [pairs[f"{x} {k}"] for x in ("x0", "x1") for k in ("var_y", "cov")] == [0.0] * 4
    assert pairs["x0 var_x"] == 0.0 < pairs["x1 var_x"]
    for kind in ("ewridge", "lasso"):
        bank = rp.ModelBank([_spec(kind, emit_sigma=True, **kw)])
        out = bank.fit_predict(df)["m"].struct.unnest()
        assert (out["pred_y"][first:] == 1234.56789).all(), kind
        assert out["coef"][-1].to_list()[1:] == [0.0, 0.0], kind
        assert (out["sigma_y"][first + int(WINDOW) :] == 0.0).all(), kind


@pytest.mark.extended(reason="two million rows for each of the seven models")
@pytest.mark.parametrize("kind", KINDS)
def test_a_row_index_over_two_million_rows(kind: str) -> None:
    """A feature, and for the autoregressions a target, that grows with the
    row: the window's spread is a few dozen at a level of millions, and what
    was subtracted from grew without end."""
    s = Stream("index", n=2_000_000)
    ramp = np.arange(s.n, dtype=float)
    s.x[:, 0] += ramp
    s.y += ramp if kind in LAGS else 0.25 * s.x[:, 0]
    spec = _spec(kind, half_life=math.inf, window_size=WINDOW, min_weight=1e-9)
    df = s.frame()
    at = list(range(s.n - 9000, s.n, 211))
    got = reads(kind, spec, df, at)
    after = kind == "marginal"
    worst = max(gap(got[i], refit(kind, s, s.inside(i, after), i, math.inf)) for i in at)
    print(f"{kind}: {worst:.2g}")
    assert worst < 1e-7
