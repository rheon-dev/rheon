"""The times contract (docs/records/PLAN.md task 672; docs/records/TIME-RULES.md).

A row has three times: its predict time ``p`` (its clock), its known time
``k`` (``p``, ``p + embargo``, or its ``label_clock`` value) and its learn
time, just before the first row of positive weight at or past ``k`` is
predicted. Three tests hold the library to the rules:

- **T1, an unknown target cannot matter.** Change every target whose ``k``
  is past a cut ``c`` and run both frames: on every row with ``p <= c``
  every field is equal to the bit, except a post-target field
  (``rheon._times.POST_TARGET_KINDS``) on a row whose own target changed.
  For a model without a target its learned columns are changed, and a row
  whose own columns changed is exempt. Every kind, under no delay,
  ``embargo`` and ``label_clock`` (a kind that refuses a delay is held to
  its refusal), then the surfaces: chunks of 7 rows and of 1, a save and
  load at the cut, the IO plugin, the command line, a formula target,
  ``rp.stream.embargo``, ``prior_from`` and ``seqtest``. Its positive
  control: a target built by looking ahead with no ``embargo`` fails it,
  and passes once the ``embargo`` covers the look-ahead.
- **T2**: ``embargo=d`` equals ``label_clock = clock + d`` to the bit,
  windows included.
- **T3**: ``ewridge``'s prediction is statsmodels' weighted least squares
  over the rows learned and under ``window_size`` old, at weights
  ``0.5 ** (age / half_life)``.

Under ``label_clock`` a window keeps a row by its own time, as ``embargo``
does, whatever order the labels arrive in (PLAN 670), and the running-sum
windows are cut at the row predicted (688).

The clock is integer-valued (floats holding whole numbers), so every sum
the tests form is exact.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from conftest import run_online
from kinds import CLASSIFIERS, ordinal_labels
from reference_leverage import judge
from rheon import polars as rp
from rheon._times import POST_TARGET_KINDS, post_target
from rheon.polars import stream
from test_model_registry import MINIMAL, fullest

TIER = "mixed"

N = 240
#: The cut: targets known after it are changed; rows at or before it compared.
CUT = 120.0
#: The embargo, and the least delay of the label times.
D = 5.0
GAP_CAP = 50.0
ESSENTIAL = ("ewridge", "krls", "ew_cov")
#: The kinds without a target: their learned columns are their features.
NO_TARGET = frozenset(
    {
        "ew_cov",
        "kmeans",
        "gmm",
        "micro",
        "deco",
        "corrchange",
        "bocpd",
        "hmm",
        "rcov",
        "audit",
        "pca",
        "ewm_moments",
        "half_space_trees",
        "random_cut_forest",
    }
)
#: The kinds a delay does not apply to, by the message's reason: a model
#: that reads its own lags (``ar``, ``vector_ar``, ``sarima``, ``garch``,
#: ``dcc``), one with nothing to wait for (``audit``), one whose group
#: closes (``rcov``, which needs ``group_close``).
NO_DELAY = frozenset({"ar", "vector_ar", "sarima", "garch", "dcc", "audit", "rcov"})
#: The kinds that refuse ``label_clock`` besides: those that read the clock
#: of the newest row learned forward to the row predicted, and those that
#: multiply each row with the one before it (``realized``,
#: ``power_variation``), which under ``label_clock`` is the row whose label
#: came before, not the row before it in time (PLAN 670), and those that
#: order rows in learn order: ``spectral``'s blocks and phases, and
#: ``corrchange``'s default ``"monitor"`` kind (PLAN 670's follow-up, the
#: user, 2026-12-10). ``corrchange``'s ``"window"`` kind takes it
#: (``LABEL_CLOCK_AS``).
NO_LABEL_CLOCK = NO_DELAY | {
    "hawkes", "hmm", "holt", "kalman", "micro", "realized", "power_variation", "spectral",
    "corrchange",
}  # fmt: skip
#: A kind refused at its default that takes ``label_clock`` in another form,
#: and the model keys of that form.
LABEL_CLOCK_AS: dict[str, dict[str, Any]] = {"corrchange": {"kind": "window", "crit": 1.0}}

KINDS = sorted(MINIMAL)
#: Model keys that make a kind's fullest spec say something within ``N``
#: rows: seeded inside the stream, or a shorter window.
SOONER: dict[str, dict[str, Any]] = {
    "kmeans": {"warm_rows": 20},
    "hmm": {"warm_rows": 20},
    "half_space_trees": {"window_rows": 40},
}
#: The kinds whose rows the change cannot move on this frame, so T1 holds
#: them only to moving nothing early: ``audit``, ``marginal`` and ``rcov``
#: write little but ``weight_sum`` on a row (their estimate is read from
#: the state or a closed group), and ``garch`` withholds its forecasts on
#: these rows, which hold no variance process for its start to identify, as
#: ``gmm`` withholds its mixture, which one Gaussian cloud does not split.
THIN = frozenset({"audit", "marginal", "rcov", "garch", "gmm"})


#: The spec's own keys for the same purpose: ``ordinal`` serves once its
#: start reads the rows as determining the fit, which under a half-life of
#: 50 comes where its last try's rows have faded to 7.5%, at the try at 256
#: rows, past these 240; at a half-life of 10 it comes at 128.
SOONER_SPEC: dict[str, dict[str, Any]] = {"ordinal": {"half_life": 10.0}}


def full(kind: str) -> dict:
    """``fullest(kind)``, with ``SOONER``'s and ``SOONER_SPEC``'s keys."""
    spec = fullest(kind)
    return {
        **spec,
        **SOONER_SPEC.get(kind, {}),
        "model": {**spec["model"], **SOONER.get(kind, {})},
    }


def _param(kind: str):
    if kind in ESSENTIAL:
        return kind
    return pytest.param(kind, marks=pytest.mark.extended(reason="T1 beyond three kinds"))


def base(n: int = N, seed: int = 5) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    t = np.cumsum(np.where(r.random(n) < 0.05, 7.0, 1.0))
    t[0] = 0.0
    x0, x1 = r.normal(size=n), r.normal(size=n)
    y = 1.0 + 2.0 * x0 - x1 + 0.3 * r.normal(size=n)
    z = 0.5 * y + r.normal(size=n)
    return pl.DataFrame(
        {
            "t": t,
            "x0": x0,
            "x1": x1,
            "y": y,
            "z": z,
            # Unequal delays, each at least D, whole numbers.
            "lt": t + D + np.floor(r.random(n) * 4.0),
            "g": np.where(np.arange(n) % 3 == 0, "a", "b"),
        }
    )


def frame(kind: str, n: int = N) -> pl.DataFrame:
    df = base(n)
    if kind == "ftrl":
        df = df.with_columns(
            y=(pl.col("y") > 1).cast(pl.Float64), z=(pl.col("z") > 0).cast(pl.Float64)
        )
    if kind == "glm":
        df = df.with_columns(y=pl.col("y").abs().round(), z=pl.col("z").abs().round())
    if kind == "ordinal":
        df = ordinal_labels(df)
    elif kind in CLASSIFIERS:
        df = df.with_columns(y=pl.when(pl.col("y") > 1).then(pl.lit("a")).otherwise(pl.lit("b")))
    if kind == "rcov":
        # Its block is a group, closed as the keys rise.
        df = df.with_columns(g=pl.Series([f"k{i // 60}" for i in range(n)]))
    if kind == "bandit":
        df = df.with_columns(arm=pl.when(pl.col("x1") > 0).then(pl.lit("a")).otherwise(pl.lit("b")))
    return df


def delayed(spec: dict, delay: str) -> dict:
    """``spec`` on the clock ``t``, under ``delay``: ``"none"``,
    ``"embargo"`` or ``"label_clock"``."""
    s = {**spec, "clock": "t", "gap_cap": GAP_CAP}
    if s.get("emit_drift"):
        # A clock needs the drift detector's threshold in its units.
        s["drift_threshold"] = 20.0
    if delay == "embargo":
        s["embargo"] = D
    if delay == "label_clock":
        s["label_clock"] = "lt"
    return s


def learned_columns(spec: dict, df: pl.DataFrame) -> list[str]:
    """The columns that hold what ``spec`` learns and does not read before:
    its targets, label or reward; a model without a target, its features."""
    model = spec["model"]
    feats = set(spec.get("features") or [])
    cols = [t for t in spec.get("targets") or [] if isinstance(t, str) and t not in feats]
    cols += [model[k] for k in ("label", "reward") if isinstance(model.get(k), str)]
    if not cols:
        cols = [f for f in feats if f in df.columns]
    return [c for c in cols if c in df.columns]


def known(df: pl.DataFrame, delay: str) -> np.ndarray:
    if delay == "embargo":
        return (df["t"] + D).to_numpy()
    if delay == "label_clock":
        return df["lt"].to_numpy()
    return df["t"].to_numpy()


def change(df: pl.DataFrame, cols: list[str], mask: np.ndarray) -> pl.DataFrame:
    """``df`` with ``cols`` changed on the rows of ``mask``: a number to
    ``3 y + 1``, a label to the other label."""
    m = pl.Series(mask)
    out = []
    for c in cols:
        if df.schema[c] == pl.String:
            other = pl.when(pl.col(c) == "a").then(pl.lit("b")).otherwise(pl.lit("a"))
            out.append(pl.when(m).then(other).otherwise(pl.col(c)).alias(c))
        else:
            out.append(pl.when(m).then(pl.col(c) * 3.0 + 1.0).otherwise(pl.col(c)).alias(c))
    return df.with_columns(out)


def unnest(out: pl.DataFrame, name: str = "m") -> pl.DataFrame:
    return out.select(name).unnest(name)


def fit(specs: list[dict], df: pl.DataFrame, **kw: Any) -> pl.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rp.ModelBank(specs, threads=1, **kw).fit_predict(df)


def violations(
    spec: dict,
    a: pl.DataFrame,
    b: pl.DataFrame,
    p: np.ndarray,
    own: np.ndarray,
    cut: float = CUT,
    exempt_own: bool = False,
) -> dict[str, list[int]]:
    """The fields, and their rows, where ``a`` and ``b`` part on a row at or
    before ``cut``, other than a post-target field on a row whose own target
    changed (``own``), or any field there under ``exempt_own``."""
    index = rp.spec.output_index(spec)
    kinds = dict(zip(index["field"], index["kind"], strict=True))
    early = p <= cut
    bad: dict[str, list[int]] = {}
    for f in a.columns:
        same = a[f].eq_missing(b[f]) if a[f].dtype != pl.Object else None
        if same is None:  # pragma: no cover - no output field is an Object
            continue
        moved = ~same.fill_null(False).to_numpy() & early
        allowed = own if (exempt_own or post_target(spec, kinds[f])) else np.zeros_like(own)
        rows = np.nonzero(moved & ~allowed)[0]
        if rows.size:
            bad[f] = rows[:5].tolist()
    return bad


def t1(spec: dict, df: pl.DataFrame, delay: str, run=None) -> dict[str, list[int]]:
    """T1's cut form on ``spec`` over ``df``, run by ``run`` (one chunk by
    default)."""
    run = run or (lambda s, d: unnest(fit([s], d), s["name"]))
    cols = learned_columns(spec, df)
    k = known(df, delay)
    p = df["t"].to_numpy()
    changed = k > CUT
    a, b = run(spec, df), run(spec, change(df, cols, changed))
    no_target = not set(cols) - set(spec.get("features") or [])
    # Rows past the cut whose target changed are the only ones the change
    # reaches beyond the cut; one must exist, or the test proves nothing.
    assert (changed & (p <= CUT)).any() or delay == "none"
    if spec["model"]["type"] not in THIN:
        assert not a.equals(b), f"{spec['model']['type']}: the change moved nothing at all"
    return violations(spec, a, b, p, changed & (p <= CUT), exempt_own=no_target)


# ---------------------------------------------------------------------------
# T1 on every kind, ModelBank, one chunk


@pytest.mark.parametrize("delay", ["none", "embargo", "label_clock"])
@pytest.mark.parametrize("kind", [_param(k) for k in KINDS])
def test_t1_an_unknown_target_moves_nothing(kind, delay):
    refused = NO_LABEL_CLOCK if delay == "label_clock" else NO_DELAY
    if delay != "none" and kind in refused:
        with pytest.raises(ValueError, match=r"label_clock|embargo"):
            rp.ModelBank([delayed(full(kind), delay)])
        return
    spec = delayed(full(kind), delay)
    assert t1(spec, frame(kind), delay) == {}


def test_t1_classes_exactly_the_fields_that_read_the_rows_own_target():
    """``POST_TARGET_KINDS`` is measured: with no delay, a change to one
    row's target moves, on that row, a field of every kind it lists that
    the fullest regressions write, and no field of another kind."""
    seen: set[str] = set()
    for kind in ("ewridge", "kalman", "dist_fit", "realized", "huber"):
        spec = (
            {**fullest(kind), "coef_every": 0} if kind in ("ewridge", "kalman") else fullest(kind)
        )
        df = frame(kind)
        cols = learned_columns(spec, df)
        index = rp.spec.output_index(spec)
        kinds = dict(zip(index["field"], index["kind"], strict=True))
        a = unnest(fit([spec], df))
        for row in (150, 151, 200):
            mask = np.arange(N) == row
            b = unnest(fit([spec], change(df, cols, mask)))
            for f in a.columns:
                if not a[f].slice(row, 1).equals(b[f].slice(row, 1), null_equal=True):
                    assert kinds[f] in POST_TARGET_KINDS, (kind, f)
                    seen.add(kinds[f])
    assert {"resid", "zscore", "coef", "se_coef", "pit", "log_score", "lm"} <= seen


# ---------------------------------------------------------------------------
# T1's positive control


def lookahead_frame(n: int = N, h: int = 3) -> pl.DataFrame:
    """``y`` is the sum of the next ``h`` innovations: known ``h`` rows
    after its row, on a clock of one unit a row."""
    r = np.random.default_rng(11)
    u = r.normal(size=n + h + 1)
    # A feature that leaks the future only to a model that learns y early.
    x = np.array([u[i + 1 : i + 1 + h].sum() for i in range(n)]) * 0.0 + r.normal(size=n)
    y = np.array([u[i + 1 : i + 1 + h].sum() for i in range(n)])
    return pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x, "u": u[:n], "y": y})


@pytest.mark.parametrize("embargo", [None, 3.0])
def test_t1_catches_a_target_that_looks_ahead(embargo):
    """The leak T1 is for. ``y`` on row ``i`` sums the innovations of rows
    ``i + 1`` to ``i + 3``, so it is truly known 3 rows late. Change every
    innovation past the cut: ``y`` changes on the 3 rows at or before the
    cut. With no ``embargo`` the spec declares them known at their row,
    learns them there, and the rows after them, still before the cut,
    move: T1 fails. With ``embargo=3`` nothing at or before the cut moves."""
    df = lookahead_frame()
    p = df["t"].to_numpy()
    true_known = p + 3.0
    changed_u = df.with_columns(
        u=pl.when(pl.col("t") > CUT).then(pl.col("u") * 3.0 + 1.0).otherwise(pl.col("u"))
    )
    u = changed_u["u"].to_numpy()
    y2 = np.array([u[i + 1 : i + 4].sum() if i + 4 <= N else df["y"][i] for i in range(N)])
    df2 = df.with_columns(y=pl.Series(y2))
    own = true_known > CUT
    assert (own & (p <= CUT)).sum() == 3
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0"],
        clock="t",
        gap_cap=GAP_CAP,
        half_life=20.0,
        max_rows_between_solves=1,
        **({"embargo": embargo} if embargo else {}),
    )
    a, b = unnest(fit([spec], df)), unnest(fit([spec], df2))
    bad = violations(spec, a, b, p, own & (p <= CUT))
    if embargo is None:
        assert "pred_y" in bad, "the control did not leak: T1 proves nothing"
    else:
        assert bad == {}


# ---------------------------------------------------------------------------
# T1 across the surfaces

SURFACE_KINDS = [
    "ewridge",
    pytest.param("krls", marks=pytest.mark.extended(reason="a second surface kind")),
    pytest.param("ew_cov", marks=pytest.mark.extended(reason="a third surface kind")),
    pytest.param("isotonic", marks=pytest.mark.extended(reason="a fourth surface kind")),
]


def _chunked(size: int):
    def run(spec: dict, df: pl.DataFrame) -> pl.DataFrame:
        bank = rp.ModelBank([spec], threads=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parts = [bank.fit_predict(df.slice(i, size)) for i in range(0, df.height, size)]
        return unnest(pl.concat(parts), spec["name"])

    return run


def _saved_at_cut(spec: dict, df: pl.DataFrame) -> pl.DataFrame:
    at = int((df["t"] <= CUT).sum())
    bank = rp.ModelBank([spec], threads=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = bank.fit_predict(df.head(at))
        again = rp.ModelBank.load_bytes(bank.save_bytes())
        second = again.fit_predict(df.slice(at))
    return unnest(pl.concat([first, second]), spec["name"])


def _io_plugin(spec: dict, df: pl.DataFrame) -> pl.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = df.lazy().rheon.fit_predict([spec], chunk_size=13).collect()
    return unnest(out, spec["name"])


@pytest.mark.parametrize("delay", ["embargo", "label_clock"])
@pytest.mark.parametrize("kind", SURFACE_KINDS)
@pytest.mark.parametrize(
    "surface", ["chunks_of_7", "chunks_of_1", "save_and_load_at_the_cut", "io_plugin"]
)
def test_t1_holds_on_every_surface(kind, delay, surface):
    run = {
        "chunks_of_7": _chunked(7),
        "chunks_of_1": _chunked(1),
        "save_and_load_at_the_cut": _saved_at_cut,
        "io_plugin": _io_plugin,
    }[surface]
    spec = delayed(fullest(kind), delay)
    df = frame(kind)
    assert t1(spec, df, delay, run) == {}
    # And the surface writes what one chunk does, to the bit: every field
    # but the fit, which is written where each chunk ends.
    index = rp.spec.output_index(spec)
    fits = {
        f
        for f, k in zip(index["field"], index["kind"], strict=True)
        if k in POST_TARGET_KINDS and k.startswith(("coef", "support", "se_coef"))
    }
    got, one = run(spec, df).drop(fits), unnest(fit([spec], df)).drop(fits)
    assert got.equals(one, null_equal=True)


@pytest.mark.extended(reason="the command line builds the binary")
@pytest.mark.parametrize("delay", ["embargo", "label_clock"])
def test_t1_holds_on_the_command_line(rheon_cli, tmp_path, delay):
    spec = delayed(fullest("ewridge"), delay)
    spec = {k: v for k, v in spec.items() if k != "conformal"}

    def run(s: dict, df: pl.DataFrame) -> pl.DataFrame:
        sub = tmp_path / str(abs(hash(df["y"].sum())))
        sub.mkdir(exist_ok=True)
        df.write_parquet(sub / "in.parquet")
        run_online(
            rheon_cli,
            sub,
            [s],
            input=sub / "in.parquet",
            output=sub / "out.parquet",
            chunk_size=11,
        )
        return unnest(pl.read_parquet(sub / "out.parquet"), s["name"])

    df = frame("ewridge")
    assert t1(spec, df, delay, run) == {}


def test_t1_holds_for_a_formula_target():
    """A formula target looks ahead 4 clock units; its known time is the
    later of its window's close and ``p + embargo``. Change every source
    value past the cut: the targets of the rows within 4 of the cut change,
    and nothing at or before the cut that is known at its row moves."""
    df = frame("ewridge")
    fwd = rp.ops.ewm_mean("y", half_life=2.0, window_size=4.0, reverse=True).alias("fy")
    spec = rp.spec.ewridge(
        "m",
        targets=[fwd],
        features=["x0", "x1"],
        clock="t",
        gap_cap=GAP_CAP,
        half_life=30.0,
        embargo=D,
        emit_clocks=True,
        max_rows_between_solves=1,
    )
    p = df["t"].to_numpy()
    a = unnest(fit([spec], df))
    b = unnest(fit([spec], change(df, ["y"], p > CUT)))
    own = (p <= CUT) & (p > CUT - 4.0)
    assert violations(spec, a, b, p, own) == {}
    assert not a.equals(b)
    assert a["known_clock"].null_count() == N


def test_t1_holds_for_the_doubled_stream():
    """``rp.stream.embargo``'s predict copies: a row's learn copy sits at
    its known time, ``p + delay``."""
    df = frame("ewridge")
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap=GAP_CAP,
        half_life=30.0,
        weight=stream.ROLE + "_weight",
        max_rows_between_solves=1,
    )

    def run(d: pl.DataFrame) -> pl.DataFrame:
        doubled = stream.embargo(d, clock="t", delay=D)
        out = fit([spec], doubled).filter(pl.col(stream.ROLE) == "predict")
        return unnest(out)

    p = df["t"].to_numpy()
    changed = p + D > CUT
    a, b = run(df), run(change(df, ["y"], changed))
    assert violations(spec, a, b, p, changed & (p <= CUT)) == {}


@pytest.mark.parametrize("delay", ["embargo", "label_clock"])
def test_t1_holds_across_prior_from_and_seqtest(delay):
    """Specs that read another: a ``prior_from`` child and a ``seqtest`` of
    two sides, each under the delay its source has."""
    df = frame("ewridge")
    common = dict(features=["x0", "x1"], half_life=30.0, max_rows_between_solves=1)
    parent = delayed(rp.spec.ewridge("parent", targets=["y"], **common), delay)
    child = delayed(
        rp.spec.ewridge(
            "child", targets=["y"], prior_from="parent", prior_weight=5.0, group="g", **common
        ),
        delay,
    )
    side = delayed(rp.spec.ewridge("side", targets=["y"], features=["x1"], half_life=30.0), delay)
    test = delayed(rp.spec.seqtest("test", targets=["y"], a="parent", b="side"), delay)
    specs = [parent, child, side, test]
    p = df["t"].to_numpy()
    changed = known(df, delay) > CUT
    a, b = fit(specs, df), fit(specs, change(df, ["y"], changed))
    for s in specs:
        assert (
            violations(s, unnest(a, s["name"]), unnest(b, s["name"]), p, changed & (p <= CUT)) == {}
        ), s["name"]


def test_check_lookahead_finds_nothing_on_a_sound_bank():
    df = frame("ewridge")
    specs = [
        delayed(rp.spec.ewridge("e", targets=["y"], features=["x0"], half_life=30.0), "embargo"),
        delayed(rp.spec.krls("k", targets=["y"], features=["x0"], half_life=30.0), "label_clock"),
        delayed(rp.spec.ewridge("n", targets=["z"], features=["x1"], half_life=30.0), "none"),
    ]
    got = rp.ModelBank(specs).check_lookahead(df, n=6, seed=1)
    assert got.height == 18
    assert got["ok"].all(), got.filter(~pl.col("ok"))
    e = got.filter(spec="e")
    assert (e["first_moved_clock"] >= e["known_clock"]).all()


def test_check_lookahead_reads_a_clockless_group_in_row_order():
    """A spec with no clock counts each group's rows: its ``scored_clock`` is
    the row's index in its group, so a row of another group is on another
    count. The stream's time is the order its rows are fed in, so the check
    compares where rows sit in it. Here a child grouped by ``g`` reads an
    ungrouped parent (``prior_from``), so a changed target moves the other
    group's later rows. Group ``b`` fills the first 30 rows but every
    seventh and ``a`` the rest, so the first row of ``a`` after ``b``'s last
    has a smaller index than it: read on the two counts it was a lookahead
    (the check said ``ok`` false for row 29); in row order it is not. Every
    row is changed, once each."""
    n = 45
    rng = np.random.default_rng(3)
    x = rng.normal(size=n)
    y = 2.0 * x + rng.normal(size=n)
    g = ["b" if i < 30 and i % 7 else "a" for i in range(n)]
    df = pl.DataFrame({"g": g, "x": x, "y": y})
    parent = rp.spec.ewridge("parent", targets=["y"], features=["x"], half_life=30.0)
    child = rp.spec.ewridge(
        "child",
        targets=["y"],
        features=["x"],
        group="g",
        half_life=30.0,
        prior_from="parent",
        prior_weight=3.0,
    )
    got = rp.ModelBank([parent, child]).check_lookahead(df, n=n, seed=2)
    assert got.height == 2 * n
    assert got["ok"].all(), got.filter(~pl.col("ok"))
    last_b = got.filter(spec="child", row=29)
    # The first row moved is row 30, of group ``a``, whose index in its
    # group is below row 29's in ``b``.
    assert last_b["first_moved_clock"][0] < last_b["known_clock"][0], last_b


# ---------------------------------------------------------------------------
# T2: embargo = d is label_clock = clock + d, to the bit

#: The kinds that take both delays.
BOTH = [k for k in KINDS if k not in NO_LABEL_CLOCK and k != "seqtest"]
#: The kinds that take a window.
WINDOWED = {
    "ewridge", "lasso", "ew_cov", "expectile", "ew_class", "marginal", "corrchange",
    "realized", "power_variation", "ddsketch", "ewm_moments", "spectral", "isotonic",
    "krls", "dependence",
}  # fmt: skip


def _t2_param(kind: str, window: bool):
    marks = [] if kind in ESSENTIAL else [pytest.mark.extended(reason="T2 beyond three kinds")]
    return pytest.param(kind, window, marks=marks, id=f"{kind}-{'window' if window else 'decay'}")


T2_CASES = [_t2_param(k, False) for k in BOTH] + [_t2_param(k, True) for k in BOTH if k in WINDOWED]


def windowed(kind: str, window: Any) -> dict:
    """``kind``'s plainest spec, two features where it reads any, on the
    clock ``t`` under a window: with a half-life where the window takes one,
    else an infinite one, else none."""
    kw: dict[str, Any] = {"targets": ["y"], "features": ["x0", "x1"]}
    kw.update(MINIMAL[kind])
    kw = {k: v for k, v in kw.items() if v is not None and k not in ("half_life", "window_rows")}
    kw.update(clock="t", gap_cap=GAP_CAP, window_size=window)
    last: ValueError | None = None
    for decay in ({"half_life": 50.0}, {"half_life": float("inf")}, {}):
        try:
            return getattr(rp.spec, kind)("m", **kw, **decay)
        except ValueError as e:
            last = e
    raise AssertionError(f"{kind} takes no window: {last}")


def both_delays(spec: dict, embargo: Any, gap: Any) -> tuple[dict, dict]:
    common = {**spec, "clock": "t", "gap_cap": gap}
    if common.get("emit_drift"):
        common["drift_threshold"] = 20.0
    label = {**common, "label_clock": "lt"}
    # An embargo is also the target's horizon on the clock, for the
    # diagnostics that read one (PLAN 538/536); a label time says nothing of
    # it, so the label's spec names the same horizon outright.
    readers = ("emit_calibration", "emit_breaks", "emit_specification", "emit_robust_se")
    if any(common.get(k) for k in readers) and common.get("horizon_rows") is None:
        label["horizon_span"] = embargo
    return {**common, "embargo": embargo}, label


def same_fields(a: pl.DataFrame, b: pl.DataFrame) -> list[str]:
    """The fields on which ``a`` and ``b`` part, but ``calibration_wald``:
    under an ``embargo`` with no ``horizon_rows`` the calibration test reads
    the embargo as the target's horizon and widens its variance over the
    residuals within twice it, where a label time tells it no horizon. That
    is what each says about the target, not when a row is known."""
    return [
        f
        for f in a.columns
        if not f.startswith("calibration_wald") and not a[f].equals(b[f], null_equal=True)
    ]


@pytest.mark.parametrize(("kind", "window"), T2_CASES)
def test_t2_embargo_is_a_label_clock_of_one_delay(kind, window):
    """On a clock of whole numbers, at every kind's fullest (its plainest
    under a window), every field."""
    df = frame(kind).with_columns(lt=pl.col("t") + D)
    spec = windowed(kind, 30.0) if window else full(kind)
    by_embargo, by_label = both_delays(spec, D, GAP_CAP)
    assert same_fields(unnest(fit([by_embargo], df)), unnest(fit([by_label], df))) == []


@pytest.mark.parametrize("kind", sorted(WINDOWED - NO_DELAY))
def test_a_window_no_longer_than_the_embargo_is_refused(kind):
    """PLAN 687 (rule 4): a row is learned once it is ``embargo`` old and has
    left the window by ``window_size`` old, so a window no longer than the
    embargo never holds a learned row. Refused when the bank is built, the
    equal case included; a window a half unit longer builds and runs."""
    for window in (D - 0.5, D):
        spec = {**windowed(kind, window), "gap_cap": GAP_CAP, "embargo": D}
        with pytest.raises(ValueError, match="no longer than embargo") as e:
            rp.ModelBank([spec], threads=1)
        assert "Set window_size longer than embargo" in str(e.value)
    spec = {**windowed(kind, D + 0.5), "gap_cap": GAP_CAP, "embargo": D}
    out = unnest(fit([spec], frame(kind)))
    assert out.height == N


TEMPORAL_KINDS = [
    pytest.param("ewridge", False, id="ewridge-decay"),
    pytest.param("krls", False, id="krls-decay"),
    pytest.param("ddsketch", False, id="ddsketch-decay"),
    pytest.param("krls", True, id="krls-window"),
    pytest.param("ewridge", True, id="ewridge-window"),
]


@pytest.mark.extended(reason="T2 on a temporal clock")
@pytest.mark.parametrize(("kind", "window"), TEMPORAL_KINDS)
def test_t2_holds_on_a_temporal_clock(kind, window):
    start = pl.datetime(2026, 1, 1, time_unit="ns")
    df = frame(kind).with_columns(
        t=start + pl.duration(seconds=pl.col("t")),
        lt=start + pl.duration(seconds=pl.col("t") + D),
    )
    kw: dict[str, Any] = {"targets": ["y"], "features": ["x0", "x1"]}
    kw.update(MINIMAL[kind])
    kw = {k: v for k, v in kw.items() if v is not None}
    kw["half_life"] = "50s"
    if window:
        kw["window_size"] = "30s"
        if kind == "krls":  # its window takes no decay beside it
            kw.pop("half_life")
    spec = getattr(rp.spec, kind)("m", clock="t", gap_cap="50s", **kw)
    by_embargo, by_label = both_delays(spec, "5s", "50s")
    assert same_fields(unnest(fit([by_embargo], df)), unnest(fit([by_label], df))) == []


# ---------------------------------------------------------------------------
# T3: statsmodels' weighted least squares over the rows learned and under
# window_size old


def wls_preds(
    df: pl.DataFrame, k: np.ndarray, half_life: float, window: float | None, start: int = 40
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """statsmodels' WLS prediction on each row from ``start``: the rows
    learned before it (``k <= p``, never itself), under ``window`` old,
    weighted ``0.5 ** (age / half_life)``, age the clock to the row
    predicted; and per row whether ``ewridge`` at its default
    ``max_error_inflation`` of ``sqrt 2`` withholds it, by the reference's
    definition: not estimable from those rows, or ``sqrt(1 + max(h(x),
    edf / (n_kish - edf - 1))) >= sqrt 2`` (``tests/reference_leverage.py``)."""
    p = df["t"].to_numpy()
    X = sm.add_constant(df.select("x0", "x1").to_numpy())
    y = df["y"].to_numpy()
    rows, out, held = [], [], []
    for s in range(start, len(p)):
        age = p[s] - p
        inside = (k <= p[s]) & (np.arange(len(p)) != s) & (np.arange(len(p)) < s + 1)
        inside &= k <= p[s]
        if window is not None:
            inside &= age < window
        if inside.sum() < 5:
            continue
        w = 0.5 ** (age[inside] / half_life)
        fit_ = sm.WLS(y[inside], X[inside], weights=w).fit()
        rows.append(s)
        out.append(float(X[s] @ fit_.params))
        estimable, h, average = judge(X[inside, 1:], w, X[s, 1:], bound=True)
        held.append(not estimable or max(h, average) >= 1.0)
    return np.array(rows), np.array(out), np.array(held)


@pytest.mark.parametrize(
    ("delay", "window"),
    [(d, w) for d in ("none", "embargo", "label_clock") for w in (False, True)],
)
def test_t3_ewridge_is_weighted_least_squares_over_the_rows_learned(delay, window):
    df = base()
    hl = 25.0
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=hl,
        ridge=1e-12,
        max_rows_between_solves=1,
        **({"window_size": 30.0} if window else {}),
    )
    spec = delayed(spec, delay)
    spec["gap_cap"] = 1e6
    got = unnest(fit([spec], df))["pred_y"].to_numpy()
    rows, want, held = wls_preds(df, known(df, delay), hl, 30.0 if window else None)
    if window:
        # Under a window a row is judged by its own leverage (PLAN 538 Q6):
        # withheld exactly where the reference says, every other row WLS.
        np.testing.assert_array_equal(np.isnan(got[rows]), held)
        assert 0 < held.sum() < len(rows) // 10, held.sum()
        rows, want = rows[~held], want[~held]
    np.testing.assert_allclose(got[rows], want, rtol=1e-7, atol=1e-9)


def _wls_at(df: pl.DataFrame, k: np.ndarray, hl: float, window: float, r: int):
    """statsmodels' WLS coefficients of the rows learned before the read
    of row ``r`` (``k <= p[r]``, ``j < r``) and under ``window`` old at
    ``p[r]``, weighted ``0.5 ** (age / hl)``; ``None`` under five rows."""
    p = df["t"].to_numpy()
    X = sm.add_constant(df.select("x0", "x1").to_numpy())
    y = df["y"].to_numpy()
    age = p[r] - p
    inside = (k <= p[r]) & (np.arange(len(p)) < r) & (age < window)
    if inside.sum() < 5:
        return None
    return sm.WLS(y[inside], X[inside], weights=0.5 ** (age[inside] / hl)).fit().params


@pytest.mark.parametrize("delay", ["none", "embargo", "label_clock"])
def test_a_cadence_solve_under_a_window_reads_the_window_at_a_read(delay):
    """PLAN 688: under a window a solve the cadence brings due runs at the
    next read, from the window cut there, so every prediction is
    statsmodels' WLS over the rows learned and inside the window at some
    read no more than ``max_rows_between_solves`` rows back -- never the
    window cut at the newest row learned, which held rows up to one step,
    or one delay, older."""
    df = base()
    hl, window, every = 25.0, 30.0, 4
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=hl,
        ridge=1e-12,
        max_rows_between_solves=every,
        window_size=window,
    )
    spec = delayed(spec, delay)
    spec["gap_cap"] = 1e6
    got = unnest(fit([spec], df))["pred_y"].to_numpy()
    k = known(df, delay)
    X = sm.add_constant(df.select("x0", "x1").to_numpy())
    fits = {r: _wls_at(df, k, hl, window, r) for r in range(len(df))}
    checked = 0
    for s in range(40, len(df)):
        cands = [fits[r] for r in range(max(0, s - every - 1), s + 1) if fits[r] is not None]
        if not cands or not np.isfinite(got[s]):
            continue
        checked += 1
        preds = np.array([X[s] @ c for c in cands])
        assert np.min(np.abs(preds - got[s]) / (1.0 + np.abs(preds))) < 1e-7, s
    assert checked > 150


@pytest.mark.parametrize("delay", ["none", "embargo", "label_clock"])
def test_ew_cov_windowed_mean_is_the_mean_of_the_rows_inside_at_the_read(delay):
    """PLAN 688: ``ew_cov``'s windowed mean at each row is the weighted mean
    of the rows learned before it (known by its clock) under ``window_size``
    old at the row itself, each weighted ``0.5 ** (age / half_life)``: the
    definition, with numpy's weighted mean."""
    df = base()
    hl, window = 25.0, 30.0
    spec = delayed(
        rp.spec.ew_cov("m", features=["x0", "x1"], half_life=hl, window_size=window), delay
    )
    spec["gap_cap"] = 1e6
    got = unnest(fit([spec], df))["mean_x0"].to_numpy()
    p, k, x = df["t"].to_numpy(), known(df, delay), df["x0"].to_numpy()
    checked = 0
    for s in range(5, len(df)):
        inside = (k <= p[s]) & (np.arange(len(p)) < s) & (p[s] - p < window)
        if inside.sum() < 3 or not np.isfinite(got[s]):
            continue
        checked += 1
        want = np.average(x[inside], weights=0.5 ** ((p[s] - p[inside]) / hl))
        assert got[s] == pytest.approx(want, rel=1e-9, abs=1e-12), s
    assert checked > 200


def test_known_clock_and_label_max_age():
    """``known_clock`` is the clock plus the embargo, or the label time;
    ``summary()``'s ``label_max_age`` is the largest age at which a row was
    learned since the bank was built or loaded, which a ``label_clock``
    stream's slowest label reaches."""
    df = base()
    by_embargo = {**delayed(fullest("ewridge"), "embargo"), "name": "e"}
    by_label = {**delayed(fullest("ewridge"), "label_clock"), "name": "l"}
    plain = {**delayed(fullest("ewridge"), "none"), "name": "n"}
    bank = rp.ModelBank([by_embargo, by_label, plain])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = bank.fit_predict(df)
    assert (unnest(out, "e")["known_clock"] == df["t"] + D).all()
    assert (unnest(out, "l")["known_clock"] == df["lt"]).all()
    assert (unnest(out, "n")["known_clock"] == df["t"]).all()
    ages = dict(zip(*bank.summary().select("spec", "label_max_age"), strict=True))
    assert ages["n"] is None
    # Learned at the first row at or past its known time: at least the
    # delay, and on this clock (steps of 1 and 7) at most a step more.
    assert D <= ages["e"] <= D + 7.0
    slowest = float((df["lt"] - df["t"]).max())
    assert slowest <= ages["l"] <= slowest + 7.0
    # Not state: a loaded bank counts from its load.
    again = rp.ModelBank.load_bytes(bank.save_bytes())
    assert again.summary()["label_max_age"].null_count() == 3


def test_explain_states_each_time():
    specs = [
        delayed(
            rp.spec.ewridge("e", targets=["y"], features=["x0"], half_life=30.0, window_size=60.0),
            "embargo",
        ),
        delayed(rp.spec.krls("k", targets=["y"], features=["x0"], window_size=60.0), "label_clock"),
        rp.spec.ewridge("n", targets=["y"], features=["x0"], half_life=30.0),
    ]
    text = rp.ModelBank(specs).explain()
    blocks = text.split("\n\n")
    assert len(blocks) == 3
    assert 'spec "e" (ewridge), clock "t"' in blocks[0]
    assert "target known at  t + 5   (embargo)" in blocks[0]
    assert "newest row learned" not in blocks[0]
    assert "the row's lt   (label_clock)" in blocks[1]
    assert "never learned (summary's labels_outside_window)" in blocks[1]
    assert "label time" not in blocks[1]
    assert "newest row learned" not in blocks[1]
    assert "the row's place in its group" in blocks[2]
    assert "right after its own prediction" in blocks[2]


def test_the_rules_are_stated_where_users_read_them():
    """The eight rules for time: in the explanation users read, in the
    glossary, and in CLAUDE.md."""
    root = Path(__file__).resolve().parent.parent
    guide = (root / "docs" / "explanation" / "time-and-decay.md").read_text(encoding="utf-8")
    for rule in ("Known", "Order", "Decay", "Window", "Weight 0", "Reach", "Breaks", "Floats"):
        assert f"**{rule}.**" in guide, rule
    glossary = (root / "docs" / "GLOSSARY.md").read_text(encoding="utf-8")
    for word in ("**known time**", "**age**", "**pre-target field**", "**post-target field**"):
        assert word in glossary, word
    claude = (root / "CLAUDE.md").read_text(encoding="utf-8")
    assert "Rules for time" in claude


# ---------------------------------------------------------------------------
# T4: under label_clock a window is cut by row time (PLAN 670), whatever
# order the labels come in: each row's read is a fresh model's, fed the rows
# learned before it in their own order


#: The windowed kinds under ``label_clock``. ``corrchange`` as its two
#: windows (``kind="window"``, ``LABEL_CLOCK_AS``): its monitor and
#: sequential tests read spans of rows in the order they are learned, and
#: refuse it.
REFIT_KINDS = sorted((WINDOWED - NO_LABEL_CLOCK) | set(LABEL_CLOCK_AS))
#: What a row reports of the rows before it in the order they were learned,
#: not of the window: how settled its reads have been, the rows since a
#: flag, and the penalty ``lasso`` selects, which scores each row by the
#: prediction it was served: a refit with no delay serves other ones.
HISTORY = frozenset({"settled_frac", "penalty_selected_y", "since_flag", "since_change"})


def _outside(df: pl.DataFrame, window: float) -> np.ndarray:
    """The rows whose label comes when the row is ``window`` old or more: a
    row is learned at the first row at or after its label time, so its age
    then is that row's clock less its own. Never learned."""
    t, lt = df["t"].to_numpy(), df["lt"].to_numpy()
    at = np.minimum(np.searchsorted(t, lt, side="left"), len(t) - 1)
    return t[at] - t >= window


#: How many windows back a kind reads: ``corrchange``'s ``"window"`` kind
#: compares two, back to back.
REACH = {"corrchange": 2.0}


def _refit_read(spec: dict, df: pl.DataFrame, s: int, window: float) -> dict[str, Any]:
    """Row ``s``'s read by a fresh model with no delay fed the rows learned
    by ``t[s]`` (``lt <= t[s]``, and not past the window when their label
    came), in their own order, each learned right after its own read, then
    row ``s``: the window at ``t[s]`` over the rows learned by then, none of
    them late."""
    t = df["t"][s]
    learned = pl.Series(~_outside(df, window))
    rows = df.with_row_index("_i").filter((pl.col("lt") <= t) & (pl.col("_i") != s) & learned)
    one = pl.concat([rows.drop("_i"), df.slice(s, 1)])
    return unnest(fit([spec], one)).row(-1, named=True)


@pytest.mark.parametrize(
    ("kind", "window"),
    [
        pytest.param(
            k,
            w,
            marks=[] if k in ESSENTIAL else [pytest.mark.extended(reason="T4 beyond three kinds")],
        )
        for k in REFIT_KINDS
        # A window longer than every delay, and one some labels come after.
        for w in (30.0, 7.0)
    ],
)
def test_t4_a_label_clock_window_reads_the_rows_learned_in_their_own_order(kind, window):
    """The labels come 5 to 8 after their rows, so rows are learned out of
    their own order all through the stream; under the shorter window some
    come when their row has left it already, and are never learned."""
    df = frame(kind)
    spec = windowed(kind, window)
    spec["model"].update(LABEL_CLOCK_AS.get(kind, {}))
    if kind == "krls":
        # Omitted `gamma` freezes per-feature scales from learn-order dyadic
        # blocks and consecutive differences; fix `gamma` so T4 tests the
        # row-time sliding window directly (auto-scale T1/T2 run above).
        spec["model"]["gamma"] = 0.5
    got = unnest(fit([delayed(spec, "label_clock")], df))
    plain = delayed(spec, "none")
    checked = 0
    for s in range(40, N, 9):
        want = _refit_read(plain, df, s, REACH.get(kind, 1.0) * window)
        for f, w in want.items():
            g = got[f][s]
            if f in HISTORY or isinstance(w, list) or isinstance(g, list):
                # The coefficients are emitted on the rows a cadence picks.
                continue
            if isinstance(w, float) and isinstance(g, float):
                if np.isnan(w) and np.isnan(g):
                    continue
                assert g == pytest.approx(w, rel=1e-7, abs=1e-9), (kind, s, f)
            else:
                assert g == w, (kind, s, f)
        checked += 1
    assert checked > 20


@pytest.mark.parametrize("delay", ["none", "embargo", "label_clock"])
def test_lassos_selection_scores_the_predictions_it_served(delay):
    """``lasso`` picks its penalty by the mean squared error of each path
    point's prediction, and the prediction scored is the one served
    (Fable, 2026-12-10, Q2): ``penalty_selected`` on each row is the argmin,
    over the path, of the weighted mean of ``(y - pred_<penalty>)**2`` over
    the rows learned before it (``k <= p``), each weighted
    ``0.5 ** (age / half_life)``, with the emitted ``pred_<penalty>``
    columns, ``y`` and the known times alone. A prediction made when the row
    is learned, from a fit that has learned the rows released since, is one
    nobody was shown. No ``min_weight`` and no inflation gate, so every
    prediction scored is one served. A row is scored once the fit it is
    learned into has a Kish size of a row per coefficient: the rows learned
    before it, in learn order (``k``, then arrival), weighted by their own
    times. Before a row is scored the choice is the path's last point; a tie
    goes to the heavier penalty."""
    df = base()
    hl, penalties = 25.0, [0.3, 0.1, 0.0]
    spec = rp.spec.lasso(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=hl,
        penalties=penalties,
        min_weight=0.0,
        max_error_inflation=1e300,
    )
    out = unnest(fit([delayed(spec, delay)], df))
    preds = np.column_stack([out[f"pred_y__p{p:g}"].to_numpy() for p in penalties])
    got = out["penalty_selected_y"].to_numpy()
    p, k, y = df["t"].to_numpy(), known(df, delay), df["y"].to_numpy()
    idx = np.arange(len(p))
    # Learn order, and each row's fit's Kish size as it is learned.
    order = np.lexsort((idx, k))
    a = 0.5 ** (p[order] / hl)
    sw, sw2 = np.concatenate([[0.0], np.cumsum(a)]), np.concatenate([[0.0], np.cumsum(a * a)])
    kish = np.empty(len(p))
    kish[order] = np.where(sw2[:-1] > 0, sw[:-1] ** 2 / np.where(sw2[:-1] > 0, sw2[:-1], 1), 0)
    scored = np.isfinite(preds).all(axis=1) & (kish >= 3)
    checked = 0
    for s in range(len(p)):
        rows = (k <= p[s]) & (idx < s) & scored
        if not rows.any():
            assert got[s] == penalties[-1], s
            continue
        a = 0.5 ** ((p[s] - p[rows]) / hl)
        err = (a[:, None] * (y[rows, None] - preds[rows]) ** 2).sum(axis=0) / a.sum()
        best = int(np.argmin(err))
        chosen = penalties.index(got[s])
        # A near tie may fall either way under the rounding of the folds.
        assert chosen == best or err[chosen] <= err[best] * (1 + 1e-9), (s, got[s], err)
        checked += 1
    assert checked > 200


@pytest.mark.parametrize("window", [30.0, 7.0])
@pytest.mark.parametrize("delay", ["none", "embargo", "label_clock"])
def test_t4_sigma_is_the_spread_of_the_served_residuals_learned_and_inside_the_window(
    delay, window
):
    """T4's shape for the residual spread (Fable, 2026-12-10, Q3): ``sigma``
    on each row is the weighted root mean square of the served residuals
    (``resid_y``) of the rows learned before it (``k <= p``) and under
    ``window_size`` old at its own ``p``, each weighted
    ``0.5 ** (age / half_life)``: the window the fit is read from, under
    every delay. A row whose label comes once it has left the window is in
    no window at any read, so it drops out by the age alone; a row served no
    prediction has no residual. Where the window holds no residual, ``sigma``
    is null, as the fit is where its window is empty. No ``min_weight`` and
    no inflation gate, so every residual folded is one served.

    Each residual is folded over its row's deflator ``eps² = 1 + q / (n -
    q - 1)``, ``q = 2`` coefficients and ``n`` Kish's size of the same rows
    as that row read them (left out where ``n <= q + 1``), and ``sigma`` is
    the row's own ``eps`` times the root of that mean: the definition, with
    numpy's sums."""
    df = base()
    hl = 25.0
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0"],
        half_life=hl,
        ridge=1.0,
        min_weight=0.0,
        max_error_inflation=1e300,
        window_size=window,
        emit_sigma=True,
    )
    out = unnest(fit([delayed(spec, delay)], df))
    p, k = df["t"].to_numpy(), known(df, delay)
    r, got = out["resid_y"].to_numpy(), out["sigma_y"].to_numpy()
    idx = np.arange(len(p))

    def eps2(s: int) -> float:
        """``eps²`` of row ``s``: Kish's size of the rows it reads."""
        rows = (k <= p[s]) & (idx < s) & (p[s] - p < window)
        a = np.exp2(-(p[s] - p[rows]) / hl)
        n = a.sum() ** 2 / (a**2).sum() if rows.any() else 0.0
        return 1.0 + 2.0 / (n - 3.0) if n > 3.0 * (1 + 1e-12) else np.inf

    e2 = np.array([eps2(s) for s in range(len(p))])
    checked = empty = 0
    for s in range(1, len(p)):
        inside = (k <= p[s]) & (idx < s) & (p[s] - p < window) & np.isfinite(r)
        inside &= np.isfinite(e2)
        if not inside.any() or not np.isfinite(e2[s]):
            assert np.isnan(got[s]), (s, got[s])
            empty += 1
            continue
        a = np.exp2(-(p[s] - p[inside]) / hl)
        want = np.sqrt(e2[s] * np.sum(a * r[inside] ** 2 / e2[inside]) / np.sum(a))
        # A short sliding window subtracts earlier squared residuals from its
        # running sum; where `sigma` drops near 2.6e-3, `sqrt` magnifies ~1e-14
        # variance cancellation across x86/Windows libm to ~1.3e-9 relative.
        assert got[s] == pytest.approx(want, rel=1e-8, abs=1e-12), (s, got[s], want)
        checked += 1
    if delay != "none" and window < 2 * D:
        # A window under two delays holds few rows, most learned too late:
        # never past Kish's size of ``q + 1``, so ``sigma`` is null on
        # every row, as no fit of two coefficients reads the noise there.
        assert checked == 0 and empty == len(p) - 1, (checked, empty)
    else:
        assert checked > 100, checked


@pytest.mark.parametrize("window", [30.0, 7.0])
@pytest.mark.parametrize("delay", ["none", "embargo", "label_clock"])
def test_t4_conformal_p_ranks_the_scores_learned_and_inside_its_window(delay, window):
    """T4's shape for ``conformal_p`` (Fable, 2026-12-10, Q3): on each row,
    ``(sum a_i [s_i >= s_t] + 1) / (sum a_i + 1)`` over the rows learned
    before it (``k <= p``) and under ``conformal_p_window_size`` old at its
    own ``p``, each weighted ``0.5 ** (age / half_life)`` by its own time,
    where ``s = |resid| / sigma`` is each row's served score. A row whose
    label comes late is held by its own time, not the time it is learned."""
    df = base()
    hl = 25.0
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0"],
        half_life=hl,
        ridge=1.0,
        min_weight=0.0,
        max_error_inflation=1e300,
        emit_sigma=True,
        emit_conformal_p=True,
        conformal_p_window_size=window,
    )
    out = unnest(fit([delayed(spec, delay)], df))
    p, k = df["t"].to_numpy(), known(df, delay)
    r, sig = out["resid_y"].to_numpy(), out["sigma_y"].to_numpy()
    got = out["conformal_p_y"].to_numpy()
    score = np.abs(r) / sig
    idx = np.arange(len(p))
    checked = 0
    for s in range(1, len(p)):
        if not np.isfinite(score[s]):
            continue
        inside = (k <= p[s]) & (idx < s) & (p[s] - p < window) & np.isfinite(score)
        if not inside.any():
            assert np.isnan(got[s]), (s, got[s])
            continue
        a = 0.5 ** ((p[s] - p[inside]) / hl)
        want = (np.sum(a * (score[inside] >= score[s])) + 1.0) / (np.sum(a) + 1.0)
        assert got[s] == pytest.approx(want, rel=1e-9, abs=1e-12), (s, got[s], want)
        checked += 1
    assert checked > (100 if window > 2 * D else 30), checked


def test_the_summary_counts_the_labels_that_came_after_their_row_left_the_window():
    """A row whose label comes when the row is ``window_size`` old or more
    is never learned (PLAN 670): counted in ``labels_outside_window``. A
    row is learned at the first row read at or after its label time, so its
    age then is that row's clock less its own."""
    df = base()
    window = 7.0
    spec = delayed(windowed("ewridge", window), "label_clock")
    bank = rp.ModelBank([spec], threads=1)
    bank.fit_predict(df)
    released = np.searchsorted(df["t"].to_numpy(), df["lt"].to_numpy()) < len(df)
    want = int((released & _outside(df, window)).sum())
    assert want > 0
    row = bank.summary().row(0, named=True)
    assert row["labels_outside_window"] == want
    # None under a window longer than every delay, nor without a window.
    for s in (windowed("ewridge", 30.0), full("ewridge")):
        bank = rp.ModelBank([delayed(s, "label_clock")], threads=1)
        bank.fit_predict(df)
        assert bank.summary()["labels_outside_window"][0] == 0


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param(
            k,
            marks=[]
            if k in ESSENTIAL
            else [pytest.mark.extended(reason="chunk invariance beyond three kinds")],
        )
        for k in sorted((WINDOWED - NO_LABEL_CLOCK) | set(LABEL_CLOCK_AS))
    ],
)
@pytest.mark.parametrize("size", [1, 7, 64])
def test_a_label_clock_window_is_the_same_whatever_the_chunks(kind, size):
    """Hard rule 3 with the rows learned out of their own order, and some
    labels after their row has left the window: one chunk or many, and a
    save and a load between two of them, every field to the bit."""
    df = frame(kind)
    spec = delayed(windowed(kind, 7.0), "label_clock")
    spec["model"].update(LABEL_CLOCK_AS.get(kind, {}))
    one = unnest(fit([spec], df))
    bank = rp.ModelBank([spec], threads=1)
    parts = []
    for i in range(0, df.height, size):
        if i == size * 3:
            bank = rp.ModelBank.load_bytes(bank.save_bytes())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parts.append(bank.fit_predict(df.slice(i, size)))
    many = unnest(pl.concat(parts))
    drop = [c for c in ("coef", "support_coef") if c in one.columns]
    assert many.drop(drop).equals(one.drop(drop), null_equal=True)
    assert bank.summary()["labels_outside_window"][0] > 0
