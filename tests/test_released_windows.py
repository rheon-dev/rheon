"""Banks with a hard window saved by a release, gone on with by this build, on
the streams a release's window could go wrong on or that its file says too
little of: labels that came late, a value far off that has left, lag moments
without their origins, and a memory budget the window just fitted.

Up to 2.4.0 a window was the difference of two running sums. Each is made the
sums of its own rows when the file is loaded, by that subtraction, once for
every row it holds. So what the file does not say right of one row is read when
that row is the window's oldest, up to a window later; each case here goes on
for more than one. ``tests/test_released_state.py`` holds the files of every
release on ordinary streams."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from data import Offline, pypi_releases
from rheon import polars as rp

TIER = "extended"
pytestmark = pytest.mark.extended(reason="the network: two releases' wheels, from PyPI")

REPO = Path(__file__).resolve().parents[1]
#: The last release whose windows subtract that is not the newest: 2.4.0's are
#: of the same form and give the same outputs.
RELEASE = "2.3.0"
#: The release whose lag moments were kept without what brings them to an
#: origin.
NO_ORIGINS = "1.0.0"

SAVE = """
import importlib, importlib.util, json, sys, warnings
from pathlib import Path
import polars as pl

warnings.simplefilter("ignore")
new = importlib.util.find_spec("rheon") is not None
rp = importlib.import_module("rheon.polars" if new else "polars_online")
root = Path(sys.argv[1])
kind, kw, at, policy, name = json.loads(sys.argv[2])
df = pl.read_parquet(root / f"{name}.rows.parquet")


def bank(**more):
    return rp.ModelBank([getattr(rp.spec, kind)("m", **kw, **more)])


def goes_on(budget):
    try:
        bank(window_budget={"refuse": budget / 2**20}).fit_predict(df)
    except ValueError:
        return False
    return True


more = {}
if policy is not None:
    # The least budget, to the byte, the window never passes.
    low, high = 0, 2**24
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (low, mid) if goes_on(mid) else (mid, high)
    more["window_budget"] = {policy: high / 2**20}
b = bank(**more)
b.fit_predict(df[:at])
b.save(root / f"{name}.bank")
if kind == "marginal":
    tables = []
    for i in range(at, len(df)):
        b.fit_predict(df[i])
        tables.append(b.marginal("m").with_columns(row=pl.lit(i)))
    pl.concat(tables).write_parquet(root / f"{name}.out.parquet")
else:
    b.fit_predict(df[at:])["m"].struct.unnest().write_parquet(root / f"{name}.out.parquet")
"""


def _released_python(version: str) -> Path:
    try:
        if version not in pypi_releases():
            pytest.skip(f"{version} is not on PyPI")
    except Offline:
        pytest.skip("offline: the released wheel cannot be downloaded")
    at = importlib.util.spec_from_file_location(
        "compare_release", REPO / "scripts" / "compare_release.py"
    )
    assert at is not None and at.loader is not None
    compare = importlib.util.module_from_spec(at)
    at.loader.exec_module(compare)
    return compare.released_python(version)


def went_on(
    root: Path,
    version: str,
    df: pl.DataFrame,
    kind: str,
    kw: dict[str, Any],
    at: int,
    policy: str | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """The rows from ``at`` on as read by the release, by this build from the
    bank the release saved there, and by this build from the first row."""
    df.write_parquet(root / "case.rows.parquet")
    args = json.dumps([kind, kw, at, policy, "case"])
    # `-I`: the released build imports its own package, not this checkout's.
    python = str(_released_python(version))
    subprocess.run([python, "-I", "-c", SAVE, str(root), args], check=True)
    theirs = pl.read_parquet(root / "case.out.parquet")
    loaded = rp.ModelBank.load(root / "case.bank")
    fresh = rp.ModelBank([getattr(rp.spec, kind)("m", **kw)])

    def rest(bank: rp.ModelBank) -> pl.DataFrame:
        if kind != "marginal":
            return bank.fit_predict(df[at:])["m"].struct.unnest()
        tables = []
        for i in range(at, len(df)):
            bank.fit_predict(df[i])
            tables.append(bank.marginal("m").with_columns(row=pl.lit(i)))
        return pl.concat(tables)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rp.ReadinessWarning)
        fresh.fit_predict(df[:at])
        return theirs, rest(loaded), rest(fresh)


def _float(s: pl.Series) -> np.ndarray:
    return s.cast(pl.Float64).fill_null(math.nan).to_numpy()


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("covariance", ["full", "tied", "diag"])
def test_classes_whose_labels_came_late_go_on(covariance: str, seed: int, tmp_path) -> None:
    """A class's last learned row is not its last in time, and a suffix of the
    window holds few rows of a class, one among them: each reads its own rows'
    mean and spread, as a stream begun on this build."""
    g = np.random.default_rng(seed)
    n, at = 380, 303
    x = g.normal(size=(n, 2))
    t = np.cumsum(g.choice([0.25, 1.0, 3.0], n))
    known = t + g.integers(0, 25, n)
    # A label from long before the save comes last, and one on time after it.
    known[at - 12], known[at - 1] = t[at - 2], t[at - 1]
    lab = np.where(x[:, 0] + g.normal(0.0, 0.7, n) > 0.0, "a", "b")
    df = pl.DataFrame({"t": t, "known": known, "x0": x[:, 0], "x1": x[:, 1], "lab": lab})
    kw = {
        "features": ["x0", "x1"],
        "label": "lab",
        "classes": ["a", "b"],
        "covariance_type": covariance,
        "precision_prior": 1e-9,
        "clock": "t",
        "gap_cap": 1e6,
        "half_life": math.inf,
        "window_size": 50.0,
        "label_clock": "known",
    }
    _, got, want = went_on(tmp_path, RELEASE, df, "ew_class", kw, at)
    assert got["class"].equals(want["class"], null_equal=True)
    for c in ("p_a", "p_b", "weight_sum"):
        assert np.allclose(got[c], want[c], rtol=1e-9, atol=1e-9), c


@pytest.mark.parametrize("spaced", ["by rows", "by the clock"])
@pytest.mark.parametrize(("seed", "at"), [(1, 255), (17, 192)])
def test_a_class_whose_mean_is_a_late_rows_value_keeps_its_spread(
    seed, at, spaced, tmp_path
) -> None:
    """A feature of three levels: a class's rows in the window are 0 and 2, and
    the row learned last, whose label came late and which is not one of them,
    is 1. Their mean is 1 too, and the spread is still theirs, not that row's
    0: more than any stream rounds, so told too where the clock alone spaces the
    blocks, under a decay, and the rows between them are not known."""
    g = np.random.default_rng(seed + 900)
    n = 320
    x = g.normal(size=(n, 2))
    x[:, 1] = g.integers(0, 3, n)
    lab = np.where(x[:, 0] + g.normal(0.0, 0.7, n) > 0.0, "a", "b")
    t = np.cumsum(g.choice([0.25, 1.0, 3.0], n))
    known = t + g.integers(0, 12, n)
    df = pl.DataFrame({"t": t, "known": known, "x0": x[:, 0], "x1": x[:, 1], "lab": lab})
    kw = {
        "features": ["x0", "x1"],
        "label": "lab",
        "classes": ["a", "b"],
        "covariance_type": "diag",
        "precision_prior": 0.05,
        "clock": "t",
        "gap_cap": 1e6,
        "half_life": math.inf,
        "window_size": 16.0,
        "label_clock": "known",
    }
    if spaced == "by the clock":
        kw |= {"snapshot_every": 0.1, "half_life": 400.0}
    theirs, got, want = went_on(tmp_path, RELEASE, df, "ew_class", kw, at)
    assert np.nanmax(np.abs(_float(theirs["p_a"]) - _float(want["p_a"]))) > 0.005
    near = 1e-9 if spaced == "by rows" else 1e-6
    for c in ("p_a", "p_b", "weight_sum"):
        a, b = _float(got[c]), _float(want[c])
        assert np.allclose(a, b, rtol=1e-9, atol=near, equal_nan=True), c


@pytest.mark.parametrize("half_life", [math.inf, 70_000.0])
@pytest.mark.parametrize("held", ["flag", "far", "bernoulli", "multinomial"])
def test_a_feature_held_far_from_its_past_has_no_spread(held, half_life, tmp_path) -> None:
    """A flag that was 0 for a long time and then 1, and a value 1,000 spreads
    from the rows before it: both classes' windows hold the one value, and the
    file goes on as a stream begun on this build. So do a likelihood's counts
    of a feature that has gone to 0: the smoothing alone is the chance of the 1
    that comes back."""
    g = np.random.default_rng(7)
    n, at, window = 200_040, 200_000, 10
    x = np.abs(g.normal(size=(n, 2)))
    x[:, 1] = {"flag": 0.0, "far": x[:, 1]}.get(held, g.integers(0, 2, n))
    x[at - 2 * window - 5 :, 1] = {"flag": 1.0, "far": 1000.0}.get(held, 0.0)
    if held in ("bernoulli", "multinomial"):
        x[at + 7, 1] = 1.0
    lab = np.where(x[:, 0] + g.normal(0.0, 0.7, n) > 0.7, "a", "b")
    w = g.uniform(0.1, 3.0, n)
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "lab": lab, "w": w})
    own = {
        "bernoulli": {"likelihood": "bernoulli", "binarize": 0.5, "alpha": 1e-9},
        "multinomial": {"likelihood": "multinomial", "alpha": 1e-9},
    }.get(held, {"precision_prior": 1e-9})
    kw = {
        "features": ["x0", "x1"],
        "label": "lab",
        "classes": ["a", "b"],
        "covariance_type": "diag",
        "half_life": half_life,
        "window_size": float(window),
        "weight": "w",
        **own,
    }
    _, got, want = went_on(tmp_path, RELEASE, df, "ew_class", kw, at)
    for c in ("p_a", "p_b", "weight_sum"):
        a, b = _float(got[c]), _float(want[c])
        assert np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True), c


@pytest.mark.parametrize("held", [1.7, 30.0])
@pytest.mark.parametrize("version", ["2.0.0", RELEASE, "2.4.0"])
def test_a_held_feature_of_rarely_labelled_rows_has_no_spread(version, held, tmp_path) -> None:
    """One row in 3,000 has a label, and the 2,999 between decay each class as
    it does. Their roundings are more than the labelled rows' own count allows
    for, and a variance of 1e-9 left to the held feature in one class is not
    small to the prior, which is scaled by the features that vary at all: the
    first probabilities were 0.2 off. A file of 2.0.0 holds no sum of the
    squared weights, so a class is as many rows as its weight: 0.004."""
    df, kw, at = rarely_labelled(held)
    own = {"precision_prior": 1e-9, "covariance_type": "diag"}
    _, got, want = went_on(tmp_path, version, df, "ew_class", {**kw, **own}, at)
    near = 5e-3 if version == "2.0.0" else 1e-6
    for c in ("p_a", "p_b", "weight_sum"):
        a, b = _float(got[c]), _float(want[c])
        assert np.allclose(a, b, rtol=1e-9, atol=near, equal_nan=True), c


@pytest.mark.parametrize("version", [RELEASE, "2.4.0"])
@pytest.mark.parametrize("likelihood", ["bernoulli", "multinomial"])
def test_rarely_labelled_counts_go_on(likelihood: str, version: str, tmp_path) -> None:
    """The same rows as counts, which keep no spread: only their means are
    cut from the file's sums, and a held one is the value itself."""
    df, kw, at = rarely_labelled(1.0, counts=True)
    own = {"likelihood": likelihood, "alpha": 1e-9}
    _, got, want = went_on(tmp_path, version, df, "ew_class", {**kw, **own}, at)
    for c in ("p_a", "p_b", "weight_sum"):
        a, b = _float(got[c]), _float(want[c])
        assert np.allclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True), c


#: Each case: how far ``x1`` varies after the save, how far one row of class b
#: inside the window was from the value the others held, and whether the b row
#: before it was labelled late.
STRAYS = {
    "held": (0.0, 1e-3, True),
    "moves a little": (1e-4, 1e-3, True),
    "moves": (1e-2, 1e-3, True),
    "none": (1e-4, 0.0, True),
    "on time": (1e-4, 1e-3, False),
}


@pytest.mark.parametrize("case", STRAYS)
def test_a_row_a_little_off_a_held_value_is_read_no_worse(case: str, tmp_path) -> None:
    """A rare class's feature is held but for one row, 0.001 off, and the row
    of that class before it is labelled late, so its run speaks for windows
    that hold the other value. Whatever is made of those, the rows after the
    save have a spread of their own: where the release is right, so is this
    build."""
    moves, off, late = STRAYS[case]
    df, kw, at = rarely_labelled(1.7)
    n, window = len(df), int(kw["window_size"])
    every = 3000
    b = [i for i in range(at - 2 * window, at) if df["lab"][i] == "b"]
    k = max(j for j, i in enumerate(b) if i <= at - 8 * every)
    x1, known = df["x1"].to_numpy().copy(), np.arange(n, dtype=float)
    x1[b[k]] += off
    x1[at:] += moves * np.random.default_rng(2).normal(size=n - at)
    if late:
        known[b[k - 1]] = b[k + 1] + 1.0
    df = df.with_columns(x1=x1, t=np.arange(n, dtype=float), known=known)
    clock = {"clock": "t", "gap_cap": 1e9, "label_clock": "known"}
    own = {"precision_prior": 0.05, "covariance_type": "diag"}
    no_worse(*went_on(tmp_path, "2.4.0", df, "ew_class", {**kw, **own, **clock}, at))


@pytest.mark.parametrize(
    "how", ["light rows uncounted", "heavy rows uncounted", "thinned", "a row cap", "groups"]
)
def test_rarely_labelled_rows_go_on_whatever_spaces_the_window(how: str, tmp_path) -> None:
    """The rows since a block are counted by its place where a cadence of rows
    or a budget's thinning spaces the blocks. Blocks a clock alone spaces do
    not say how many rows there were, nor do the weights, where the rows with
    no label weigh a millionth of the others. And each group's are its own."""
    df, kw, at = rarely_labelled(1.7)
    row = pl.int_range(pl.len())
    df = df.with_columns(t=row.cast(pl.Float64), w=pl.lit(1.0), g=pl.lit("u"))
    own: dict[str, Any] = {"precision_prior": 1e-9, "covariance_type": "diag"}
    if "uncounted" in how:
        bare = pl.col("lab").is_null()
        light = {"light rows uncounted": 1e-6, "heavy rows uncounted": 1e3}[how]
        df = df.with_columns(w=pl.when(bare).then(light).otherwise(1.0))
        own |= {"snapshot_every": 64.0, "clock": "t", "gap_cap": 1e9, "weight": "w"}
    elif how == "thinned":
        own["window_budget"] = {"thin": 1.5}
    elif how == "a row cap":
        own["max_rows_between_snapshots"] = 64
    else:
        # A second group, of labelled rows alone, one after each 50.
        other = df.filter(row % 50 == 0).with_columns(g=pl.lit("v"), lab=pl.lit("a"))
        df = pl.concat([df, other]).sort("t", maintain_order=True)
        own["group"] = "g"
        at += at // 50 + 1
    theirs, got, want = went_on(tmp_path, "2.4.0", df, "ew_class", {**kw, **own}, at)
    # A stream begun on this build counts more bytes a row, and is thinned at
    # others than the release's.
    right = theirs if how == "thinned" else want
    for c in ("p_a", "p_b", "weight_sum"):
        a, b = _float(got[c]), _float(right[c])
        assert np.allclose(a, b, rtol=1e-9, atol=1e-6, equal_nan=True), c


def no_worse(theirs: pl.DataFrame, got: pl.DataFrame, want: pl.DataFrame) -> None:
    """Every read the release has right from its own file, this build has."""
    for c in ("p_a", "p_b", "weight_sum"):
        a, b, r = (_float(f[c]) for f in (theirs, got, want))
        right = (np.abs(a - r) <= 1e-6) | (np.isnan(a) & np.isnan(r))
        assert right.any(), c
        assert np.allclose(b[right], r[right], rtol=0.0, atol=1e-6, equal_nan=True), c


def rarely_labelled(held: float, counts: bool = False) -> tuple[pl.DataFrame, dict[str, Any], int]:
    """600,000 labelled rows, then one in 3,000 for two windows of 48,000 and
    more, over which ``x1`` is ``held``; and the row to save at."""
    g = np.random.default_rng(1)
    every, window = 3000, 48_000
    turn = 600_000
    at = turn + 2 * window + 5 * every
    n = at + 3_100
    x0, before = g.normal(size=n), g.normal(size=n)
    a = x0 + g.normal(0.0, 0.7, n) > 0.0
    if counts:
        x0, before = (np.minimum(np.floor(np.abs(x)), 1.0) for x in (x0, before))
    row = np.arange(n)
    label = pl.Series((row < turn) | (row % every == every - 1))
    df = pl.DataFrame(
        {"x0": x0, "x1": np.where(row < turn, before, held), "lab": np.where(a, "a", "b")}
    ).with_columns(lab=pl.when(label).then("lab"))
    kw = {
        "features": ["x0", "x1"],
        "label": "lab",
        "classes": ["a", "b"],
        "half_life": 210_000.0,
        "window_size": float(window),
    }
    return df, kw, at


FITS: dict[str, tuple[str, dict[str, Any], tuple[str, ...]]] = {
    "ewridge": (
        "ewridge",
        {"targets": ["y"], "max_rows_between_solves": 1, "emit_sigma": True},
        ("pred_y", "sigma_y"),
    ),
    "lasso": (
        "lasso",
        {"targets": ["y"], "max_rows_between_solves": 1, "penalties": [1.0, 0.001]},
        ("pred_y__p0.001",),
    ),
    "ew_cov": ("ew_cov", {"stats": ["mean", "var", "cov"]}, ("var_x0", "cov_x0_x1")),
    "ew_class": (
        "ew_class",
        {"label": "lab", "classes": ["a", "b"], "precision_prior": 1e-9},
        ("p_a",),
    ),
}


@pytest.mark.parametrize("kind", FITS)
@pytest.mark.parametrize("size", [1e5, 1e7, 1e9])
@pytest.mark.parametrize("half_life", [math.inf, 60.0])
def test_a_far_value_that_has_left_costs_no_more(kind, size, half_life, tmp_path) -> None:
    """A value ``size`` off in a feature and the target left its rounding in
    the release's sums, which the file holds. Where the release could not tell
    a variance from it and withheld, this build does, but on the window's last
    row of the file, where the rows left are few enough to be told; where it
    served, this build serves, with no larger an error by its root mean
    square. One reading is withheld where the release served it: ``sigma``,
    where what it is read from is no larger than that rounding and the release
    was off by a tenth of it or more. Once the file's rows have left, and the
    residuals made while they were inside, nothing of it stays."""
    g = np.random.default_rng(3)
    n, at, window = 400, 300, 40
    x = g.normal(size=(n, 2))
    y = x @ [0.8, -0.5] + g.normal(size=n)
    lab = np.where(x[:, 0] + g.normal(0.0, 0.7, n) > 0.0, "a", "b")
    x[200, 0] += size
    y[200] += size
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y, "lab": lab})
    name, own, fields = FITS[kind]
    kw = {"features": ["x0", "x1"], "half_life": half_life, "window_size": float(window), **own}
    theirs, got, want = went_on(tmp_path, RELEASE, df, name, kw, at)
    for c in fields:
        a, b, r = (_float(f[c]) for f in (theirs, got, want))
        assert np.isfinite(r).all()
        gone = 2 * window if c == "sigma_y" else window
        assert np.allclose(b[gone:], r[gone:], rtol=1e-9, atol=1e-9), c
        a, b, r = a[:window], b[:window], r[:window]
        less = np.isnan(b) & ~np.isnan(a)
        if c == "sigma_y" and less.any():
            assert math.sqrt(np.mean((a / r - 1.0)[less] ** 2)) > 0.1
        else:
            assert not less.any(), c
        assert not (np.isnan(a) & ~np.isnan(b))[:-1].any(), c
        both = ~np.isnan(a) & ~np.isnan(b)
        if both.any():
            was, now = (math.sqrt(np.mean((v - r)[both] ** 2)) for v in (a, b))
            print(f"{kind} {c} {size:g} {half_life}: {was:.2e} before, {now:.2e}")
            assert now <= 1.5 * was + 1e-12, c


def test_lag_correlations_without_origins_are_never_past_one(tmp_path) -> None:
    """``marginal(window_lags=True)``'s lag moments in a file of 1.0.0 are
    about the running means of their rows, and the file does not say where
    those stood. They are brought to the window's means as nearly as it allows:
    no further off than the release's own by their root mean square, never
    past 1, and a stream's own once the file's rows have left."""
    g = np.random.default_rng(7)
    n, at, window = 400, 301, 40
    x = g.normal(size=(n, 2))
    z = np.zeros(n)
    for i in range(1, n):
        z[i] = 0.3 + 0.7 * z[i - 1] + 0.4 * x[i, 0] + g.normal()
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": z})
    kw = {
        "targets": ["y"],
        "features": ["x0", "x1"],
        "lags": [1, 2],
        "window_lags": True,
        "half_life": 25.0,
        "window_size": float(window),
    }
    theirs, got, want = went_on(tmp_path, NO_ORIGINS, df, "marginal", kw, at)
    held, later = got["row"].to_numpy() < at + window, got["row"].to_numpy() > at + window
    fields = [c for c in got.columns if c.startswith("lag_corr")]
    assert fields
    for c in fields:
        a, b, r = (np.stack(f[c].to_list()).astype(float) for f in (theirs, got, want))
        assert (np.abs(b[held & ~np.isnan(b).any(axis=tuple(range(1, b.ndim)))]) <= 1.0).all(), c
        assert np.isnan(b).mean() < 0.05
        assert np.allclose(b[later], r[later], rtol=1e-9, atol=1e-9), c
        both = np.isfinite(a) & np.isfinite(b)
        was, now = (math.sqrt(np.mean((v - r)[both] ** 2)) for v in (a, b))
        print(f"{c}: {was:.3f} before, {now:.3f}")
        assert now <= was, c


@pytest.mark.parametrize("policy", ["refuse", "thin"])
@pytest.mark.parametrize("kind", [*FITS, "marginal"])
def test_a_window_full_to_its_budget_loads_and_goes_on(kind: str, policy: str, tmp_path) -> None:
    """A block counts more bytes than the snapshot a release kept in its place,
    so a window that fitted its ``window_budget`` to the byte no longer does.
    The file loads, no row of the next windows is refused and no row leaves
    early: every read has the weight the release's own had."""
    g = np.random.default_rng(5)
    n, at, window = 700, 300, 100
    x = g.normal(size=(n, 2))
    y = x @ [0.8, -0.5] + g.normal(size=n)
    lab = np.where(x[:, 0] + g.normal(0.0, 0.7, n) > 0.0, "a", "b")
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y, "lab": lab})
    name, own, _ = FITS.get(kind, ("marginal", {"targets": ["y"]}, ()))
    own = {k: v for k, v in own.items() if k != "emit_sigma"}
    kw = {"features": ["x0", "x1"], "half_life": math.inf, "window_size": float(window), **own}
    theirs, got, _ = went_on(tmp_path, RELEASE, df, name, kw, at, policy)
    c = "n_kish" if kind == "marginal" else "weight_sum"
    assert got[c].to_list() == theirs[c].to_list()
    assert got[c].min() > window - 2
