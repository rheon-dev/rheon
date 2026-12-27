"""Every role a spec reads a column in, over a column of several Polars
chunks: what a concatenation, a filter or a sort hands the bank.

A column a row carries (a feature, an offset, an exposure, a limit) reaches
the bank in its own type and in the source's chunks, none joined into a
copy; every other role reads one array of its form. A reader that asks for
the one form where the adapter hands the other refuses the frame, by the
number of its chunks or the width of its type, which no one-chunk
``Float64`` frame shows: ``tobit``'s ``left_column`` and ``right_column``
beside a bracket were refused so. Here each role's column, alone and with
every other, is cut into chunks and must give the whole frame's output to
the bit, on every way in.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

N = 400
CLASSES = ["a", "b", "c"]


def _frame() -> pl.DataFrame:
    """``N`` rows with a column for every role, nulls in most of them."""
    rng = np.random.default_rng(41)
    x = rng.standard_normal((N, 2))
    y = 0.8 + x @ np.array([1.0, -0.6]) + 1.5 * rng.standard_normal(N)
    lo = np.floor(y)
    group = np.repeat(np.arange(4), N // 4)
    null = rng.random((8, N)) < 0.03

    def some(v: Any, k: int) -> pl.Series:
        return pl.Series(v).set(pl.Series(null[k]), None)

    return pl.DataFrame(
        {
            "x0": some(x[:, 0], 0),
            "x1": x[:, 1],
            "y": some(y, 1),
            "z": some(np.sin(np.arange(N) / 9.0), 2),
            "lo": some(lo, 3),
            "hi": lo + 1.0,
            "n": rng.poisson(np.exp(0.3 * x[:, 0])).astype(float),
            "c": some(np.array(CLASSES)[rng.integers(0, 3, N)], 4),
            "flag": rng.random(N) < 0.5,
            "word": np.array(["up", "down"])[rng.integers(0, 2, N)],
            "o": some(np.round(rng.normal(0.0, 1.0, N)), 5),
            "o1": np.round(rng.normal(0.0, 1.0, N)),
            "o2": np.round(rng.normal(0.0, 1.0, N)),
            "u": some(rng.integers(1, 9, N).astype(float), 6),
            "L": some(rng.integers(-3, 0, N).astype(float), 7),
            "U": rng.integers(2, 5, N).astype(float),
            "h": rng.integers(20, 90, N).astype(float),
            "w": rng.integers(1, 4, N).astype(float),
            "t": np.arange(N, dtype=float) * 2.0,
            "lt": np.arange(N, dtype=float) * 2.0 + 6.0,
            "s": np.repeat(np.array(["am", "pm"]), N // 2),
            "g": group,
            "last": np.append(np.diff(group) > 0, True),
            "b": [[0.5, float(v), -0.5] for v in rng.integers(-2, 3, N)],
        }
    )


FRAME = _frame()
CLOCK: dict[str, Any] = {"clock": "t", "gap_cap": 50.0}
LINEAR: dict[str, Any] = {"features": ["x0", "x1"], "half_life": 200.0, **CLOCK}


def _ridge(**kw: Any) -> dict[str, Any]:
    return rp.spec.ewridge("m", **{"targets": ["y"], "ridge": 1e-3, **LINEAR, **kw})


def _tobit(target: Any, **kw: Any) -> dict[str, Any]:
    return rp.spec.tobit("m", targets=[target], **LINEAR, **kw)


BRACKET = rp.target(lower_bound="lo", upper_bound="hi", name="y")


def _ahead(e: pl.Expr) -> pl.Expr:
    window: dict[str, Any] = {"half_life": 5.0, "window_size": 10.0, "reverse": True}
    return rp.ops.ewm_sum(e, **window).alias("ahead")


def _formula(e: pl.Expr) -> dict[str, Any]:
    return _ridge(targets=[_ahead(e)], embargo=10.0)


def _hmm(**kw: Any) -> dict[str, Any]:
    return rp.spec.hmm(
        "m", targets=["z"], n_components=2, precision_prior=1e-2, warm_rows=40, **LINEAR, **kw
    )


#: Each role: the column read in it, and a spec that reads it so.
ROLES: dict[str, tuple[str, Callable[[], dict[str, Any]]]] = {
    "feature": ("x0", _ridge),
    "target": ("y", _ridge),
    "clock": ("t", _ridge),
    "label_clock": ("lt", lambda: _ridge(label_clock="lt")),
    "weight": ("w", lambda: _ridge(weight="w")),
    "session": ("s", lambda: _ridge(session="s", session_gap="reset")),
    "group": ("g", lambda: _ridge(group="g")),
    "group_close_on": (
        "last",
        lambda: _ridge(group="g", group_close=["flag"], group_close_on="last"),
    ),
    "coef_prior": ("b", lambda: _ridge(coef_prior="b", prior_weight=20.0)),
    "glm offset": ("o", lambda: rp.spec.glm("m", targets=["n"], offset="o", **LINEAR)),
    "glm exposure": ("u", lambda: rp.spec.glm("m", targets=["n"], exposure="u", **LINEAR)),
    "label": (
        "c",
        lambda: rp.spec.ew_class("m", label="c", classes=CLASSES, precision_prior=1e-2, **LINEAR),
    ),
    "multinomial offset": (
        "o1",
        lambda: rp.spec.multinomial(
            "m", label="c", classes=CLASSES, offset=["o", "o1", "o2"], **LINEAR
        ),
    ),
    "ordinal offset": (
        "o",
        lambda: rp.spec.ordinal("m", label="c", classes=CLASSES, offset="o", **LINEAR),
    ),
    "tobit offset": ("o", lambda: _tobit("y", offset="o")),
    "tobit offset, bracket": ("o", lambda: _tobit(BRACKET, offset="o", left=-2.0)),
    "left_column": ("L", lambda: _tobit("y", left_column="L")),
    "right_column": ("U", lambda: _tobit("y", right_column="U")),
    "left_column, bracket": ("L", lambda: _tobit(BRACKET, left_column="L")),
    "right_column, bracket": ("U", lambda: _tobit(BRACKET, left_column="L", right_column="U")),
    "lower_bound": ("lo", lambda: _tobit(BRACKET)),
    "upper_bound": ("hi", lambda: _tobit(BRACKET)),
    "arm": ("c", lambda: rp.spec.bandit("m", arm="c", arms=CLASSES, reward="y", **LINEAR)),
    "reward": ("y", lambda: rp.spec.bandit("m", arm="c", arms=CLASSES, reward="y", **LINEAR)),
    "hazard": (
        "h",
        lambda: rp.spec.bocpd(
            "m", hazard_rows=50.0, hazard_col="h", features=["x0", "x1"], **CLOCK
        ),
    ),
    "hmm target": ("z", lambda: _hmm()),
    "exog_tvtp": (
        "o1",
        lambda: _hmm(exog_tvtp="o1", tvtp_coef=[[2.0, 0.0, 0.0, 2.0], [0.0, 0.5, 0.5, 0.0]]),
    ),
    "seqtest target": ("y", lambda: rp.spec.seqtest("m", targets=["y"], **CLOCK)),
    "formula target": ("y", lambda: _formula(pl.col("y"))),
    "formula boolean": ("flag", lambda: _formula(pl.when(pl.col("flag")).then(pl.col("y")))),
    "formula text": ("word", lambda: _formula(pl.when(pl.col("word") == "up").then(pl.col("y")))),
}


def _cut(s: pl.Series, rows: int) -> pl.Series:
    """``s`` in Polars chunks of ``rows`` rows, each its own buffer."""
    parts = [pl.Series(s.name, s[i : i + rows].to_list(), dtype=s.dtype) for i in _starts(s, rows)]
    out = pl.concat(parts, rechunk=False)
    assert out.n_chunks() == len(parts) > 1
    return out


def _starts(s: pl.Series, rows: int) -> range:
    return range(0, len(s), rows)


def _bits(s: pl.Series) -> list[Any]:
    """Every value of ``s``, a float by its bits, a struct field by field."""
    if isinstance(s.dtype, pl.Struct):
        return [(f, _bits(s.struct.field(f))) for f in s.struct.fields]
    if isinstance(s.dtype, pl.List):
        return [s.list.len().to_list(), _bits(s.explode(empty_as_null=False))]
    if s.dtype == pl.Float64:
        words = s.fill_null(0.0).to_numpy().view(np.uint64)
        return [s.is_null().to_list(), words.tolist()]
    return s.to_list()


def _per_row(out: pl.DataFrame) -> pl.Series:
    """The fields written on every row: the lists, `coef` and what goes with
    it, are written at the end of each chunk fed."""
    return out["m"].struct.unnest().select(pl.exclude(pl.List(pl.Float64))).to_struct("m")


def _serves(out: pl.DataFrame) -> bool:
    """Whether some row's output is more than nulls: a spec that withheld
    every row would compare nothing."""
    fields = out["m"].struct.unnest()
    return any(
        fields[c].drop_nulls().len() > 0
        for c in fields.columns
        if c not in ("weight_sum", "withheld_reason")
    )


@pytest.mark.parametrize("role", ROLES)
def test_a_role_read_in_chunks_is_the_role_read_whole(role, tmp_path):
    """The role's column alone in chunks, then every column, by the eager
    call, the frame's namespace, a scan and a scoring call, against the
    one-chunk frame; and what the bank says of its columns after."""
    column, build = ROLES[role]
    spec = build()
    bank = rp.ModelBank([spec])
    whole = bank.fit_predict(FRAME)
    assert _serves(whole)
    want = _bits(whole["m"])

    trained = rp.ModelBank([spec])
    trained.fit_predict(FRAME[: N // 2])
    rest = FRAME[N // 2 :].rechunk()
    scored = _bits(trained.predict(rest)["m"])

    for rows in (1, 7, N - 1):
        alone = FRAME.with_columns(_cut(FRAME[column], rows))
        every = pl.DataFrame([_cut(s, rows) for s in FRAME])
        assert alone[column].n_chunks() > 1
        for df in (alone, every):
            fed = rp.ModelBank([spec])
            assert _bits(fed.fit_predict(df)["m"]) == want, rows
            assert fed.describe().equals(bank.describe()), rows
            assert _bits(df.rheon.fit_predict([spec])["m"]) == want, rows

    many = pl.DataFrame([_cut(s, 7) for s in rest])
    assert _bits(trained.predict(many)["m"]) == scored
    path = tmp_path / "many.parquet"
    FRAME.write_parquet(path, row_group_size=7)
    lazy = pl.scan_parquet(path).rheon.fit_predict([spec], chunk_size=150).collect()
    assert _bits(_per_row(lazy)) == _bits(_per_row(whole))


@pytest.mark.parametrize("role", ["clock", "label_clock", "weight", "group"])
def test_the_rows_already_learned_are_found_in_chunks(role):
    """``skip_learned`` reads the clock, the group and the weight of a frame
    of its own: the rows it leaves are the one-chunk frame's."""
    bank = rp.ModelBank([ROLES[role][1]()])
    bank.fit_predict(FRAME[: N // 2])
    whole = bank.skip_learned(FRAME)
    assert 0 < whole.height < N
    many = pl.DataFrame([_cut(s, 7) for s in FRAME])
    assert bank.skip_learned(many).equals(whole)


NUMBERS = {
    r: c
    for r, (c, _) in ROLES.items()
    if FRAME[c].dtype == pl.Float64 and not r.startswith("clock")
}


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Int32])
@pytest.mark.parametrize("role", NUMBERS)
def test_a_role_read_in_its_own_type_is_the_role_read_as_float64(role, dtype):
    """A number of another type in each role, whole and in chunks, against
    the same values in ``Float64``: the types a column a row carries is
    held in rather than cast."""
    column, build = ROLES[role]
    values = pl.col(column).round() if dtype == pl.Int32 else pl.col(column)
    held = FRAME.with_columns(values.cast(dtype))
    spec = build()
    want = _bits(
        rp.ModelBank([spec]).fit_predict(held.with_columns(pl.col(column).cast(pl.Float64)))["m"]
    )
    assert _bits(rp.ModelBank([spec]).fit_predict(held)["m"]) == want
    cut = held.with_columns(_cut(held[column], 7))
    assert _bits(rp.ModelBank([spec]).fit_predict(cut)["m"]) == want
