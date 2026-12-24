"""The common parameters' equivalences, on every kind (docs/PLAN.md task 278, batch 16).

Each common stream parameter has spellings and limits that must give the
same numbers, and none of them has a third-party oracle: the oracle is the
library itself under the other spelling. Each relation runs on every kind
it applies to, so a kind whose plumbing reads a parameter its own way
shows here, and a kind left out is a named exception with its reason.

The relations:

- ``gap_cap=c`` is the stream with every clock step cut to ``c`` (under a
  cap no step reaches). Exceptions: ``corrchange`` and ``rcov``, for which
  a capped step is a break by design (the span or the block stretch ends
  there); the test holds each exception to differing, so the list cannot
  hide a kind the relation holds for.
- a cap past every step is the same as any larger cap: no step is cut.
- ``half_life=inf`` is ``lam=1``.
- ``lam=0.5 ** (1 / h)`` is ``half_life=h``: ``weight_sum`` to the bit, the
  rest within a stated tolerance (``lam`` reaches the decay through a
  power where ``half_life`` uses an exponent, so the last bits differ).
  The solving kinds run ``solve_every=0`` here: their default cadence
  reads the half-life, and ``lam`` has none to read.
- a half-life grid's instance is the lone spec at that half-life, to the
  bit, field for field.
- a weight column of ones is no weight column.
- weight ``k`` is the row repeated ``k`` times at one clock instant, where
  the model sums weight as a count: ``marginal``, ``ewridge`` with its
  Kish-reading gate off, ``kalman`` with a fixed ``obs_var`` (past the
  stream's first instant, where its prior is sized on one row). ``rls`` and
  ``ewridge`` under ``ridge_scale="sum"`` sum weight as a count but size
  their prior in rows of the rows' decayed mean weight, to which a row of
  weight ``k`` is one row: for them every row at weight ``k`` is ``k``
  copies of every row under ``k`` times the prior, and at uneven weights
  the two part by the prior's share, which fades with it. The other kinds
  read a weight differently by design (a Kish correction, a count of rows,
  a step size: ``tests/test_weight_scale.py``'s table).
- the order the features are listed in moves no number: each field is the
  same once the names are mapped.
- a temporal clock with duration parameters is a seconds clock with the
  same parameters as numbers.
- no clock is the row-index clock ``0, 1, 2, ...``.
- ``ModelBank.fit(chunk_size=k)`` leaves the same ``save_bytes()`` at every
  ``k``, and the same as one ``fit_predict`` over the frame.

Each relation prints, and asserts, evidence that the parameter took effect
on the stream it compares (the cap binds, the half-life decays, the grid's
instances differ, the weights move the fit, the chunks are many), so no
case compares two runs that would agree with the parameter ignored.

Essentials: three kinds per relation (``ewridge``, ``ew_cov`` and
``kmeans`` where they apply). Extended: every kind the relation applies
to, ``huber`` and ``sgd(loss="huber")`` among them, with the refit of
their first rows on (task 277).
"""

from __future__ import annotations

import datetime as dt
import functools
import math
from typing import Any

import numpy as np
import polars as pl
import pytest

from data import one_factor
from kinds import CLASSIFIERS, ordinal_labels
from rheon import polars as rp
from test_model_registry import MINIMAL

TIER = "mixed"

pytestmark = pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")

N = 400
#: The clock's long steps, and a cap that cuts them.
LONG_STEP = 40.0
CAP = 5.0
HALF_LIFE = 50.0

#: Every kind, each under a name, built from ``MINIMAL`` with the keywords
#: its plainest well-behaved fit needs on this stream. ``corrchange_scalar``
#: is the one ``corrchange`` that decays (its standardiser).
VARIANTS: dict[str, tuple[str, dict[str, Any]]] = {kind: (kind, {}) for kind in sorted(MINIMAL)}
# Seed early, so the clustering and the hidden states learn on these rows
# (``hmm``'s default warm-up is longer than the stream).
VARIANTS["kmeans"] = ("kmeans", {"warm_rows": 20})
VARIANTS["hmm"] = ("hmm", {"warm_rows": 20})
VARIANTS["rcov"] = ("rcov", {"block_rows": 50})
VARIANTS["rcov_spot"] = ("rcov", {"block_rows": 50, "spot_bandwidth": 20.0})
VARIANTS["corrchange_scalar"] = ("corrchange", {"scalar": True, "half_life": HALF_LIFE})
VARIANTS["half_space_trees"] = ("half_space_trees", {"window_rows": 40})
VARIANTS["random_cut_forest"] = ("random_cut_forest", {"n_trees": 8, "tree_size": 32})

# With the refit of its first rows, on by default (task 277).
VARIANTS["sgd_huber"] = ("sgd", {"loss": "huber"})
# Its start opens where every standard error is under the bound; on this
# stream's 400 rows (100 a group) the default 0.1 is not reached, so a loose
# bound opens it and the steps after it run.
# The bound loose: this checks the plumbing, not the accuracy, which the oracle tests hold at the
# default max_se.
# Differenced once: the stream's target has a mean of 1 (then 4), which an
# AR(1) without a constant reads as a root near 1 (`phi` about 0.95), whose
# interval `phi ± 2 se` the start holds inside the region before it opens;
# the differences have none.
VARIANTS["sarima"] = ("sarima", {"max_se": 1e3, "order": (1, 1, 0)})
# These streams hold no two clusters, which two components never separate, so
# the mixture would never start: one component starts inside the first rows.
VARIANTS["gmm"] = ("gmm", {"n_components": 1})

KINDS = tuple(VARIANTS)
ESSENTIAL = ("ewridge", "ew_cov", "kmeans")

#: The kinds whose fit decays: a half-life applies.
DECAYING = tuple(
    k
    for k in KINDS
    if k == "corrchange_scalar" or MINIMAL[VARIANTS[k][0]].get("half_life", 1.0) is not None
)
#: The kinds that refuse a weight column.
UNWEIGHTED = frozenset({"seqtest", "audit"})
#: The kinds that read no features.
NO_FEATURES = frozenset(
    {
        "holt",
        "seqtest",
        "hawkes",
        "garch",
        "dist_fit",
        "dcc",
        "realized",
        "power_variation",
        "tdigest",
        "ddsketch",
        "spectral",
        "dynamic_factor",
    }
)
#: The kinds that read exactly one feature, so have no order of features:
#: ``isotonic``'s target is a function of one column.
ONE_FEATURE = frozenset({"isotonic"})
#: The randomized tree kinds whose Philox feature-split draws index the
#: cumulative feature spans in ``features`` order, so reversing ``features``
#: draws a different random tree. The adaptive random forests draw each
#: leaf's subset of features by index the same way. ``fm`` draws its first
#: latents by a feature's place; given the same draws, its order moves
#: nothing (``crates/rheon-core/src/fm/tests.rs``, PLAN 902).
RANDOM_FEATURE_ORDER = frozenset(
    {
        "fm",
        "half_space_trees",
        "random_cut_forest",
        "amf_classifier",
        "amf_regressor",
        "arf_classifier",
        "arf_regressor",
    }
)
#: The kinds whose clock parameters are rates, which have no unit on a
#: temporal clock: ``hawkes``' ``kernel_decays`` is refused there, by name.
RATES = frozenset({"hawkes"})
#: A capped step is a break by design: ``corrchange`` abandons its span,
#: ``rcov`` splits the block into stretches, ``ar`` and ``vector_ar`` empty
#: their lags, ``spectral`` its transform and ``sarima`` its series, fitting
#: its start again; ``realized`` and ``power_variation`` drop the returns a
#: product or a kernel lag pairs across it, whose rows are not adjacent;
#: ``dynamic_factor`` starts its filter again at the stationary distribution.
CAP_IS_A_BREAK = frozenset(
    {
        "dynamic_factor",
        "corrchange",
        "corrchange_scalar",
        "rcov",
        "rcov_spot",
        "ar",
        "spectral",
        "vector_ar",
        "sarima",
        "realized",
        "power_variation",
    }
)
#: The kinds that sum weight as a count, with what makes it exact: the
#: ewridge readiness gate and bound first-solve floor read Kish's effective
#: count, which copies change, and its default solve cadence counts rows;
#: kalman's learned noise reads a weight as precision.
COPIES: dict[str, dict[str, Any]] = {
    # Every row solved under the weight-sum floor: the bound first-solve floor
    # reads Kish's effective count, and the default cadence's row cap counts
    # copies as rows.
    "ewridge": {
        "error_inflation_form": "in_sample",
        "max_error_inflation": math.inf,
        "solve_every": 0,
    },
    "marginal": {},
    "kalman": {"obs_var": 1.0, "min_weight": 3.0, "max_error_inflation": math.inf},
}
#: The kinds whose sums read weight ``k`` as ``k`` copies but whose prior
#: counts rows of the rows' decayed mean weight (task 788), with the gates
#: that read Kish's size off as in ``COPIES``, and the name of the prior's
#: size. ``rls``: the default ``min_weight`` floor reads Kish's size,
#: (Σw)²/Σw², on which a row of weight 2 is fewer rows than its two copies
#: by design; a floor that is given reads ``weight_sum``, on which they are
#: the same (the default's count, given: the two features and the
#: intercept); the noise gate's bound reads Kish's size too. ``ewridge``
#: under ``ridge_scale="sum"``: ``COPIES``' gates.
PRIOR_COPIES: dict[str, tuple[str, dict[str, Any], str]] = {
    "rls": ("rls", {"min_weight": 3.0, "max_error_inflation": math.inf}, "delta"),
    "ewridge_sum": ("ewridge", {**COPIES["ewridge"], "ridge_scale": "sum"}, "ridge"),
}
#: The columns of a state's table that report how the decay was spelled
#: (``marginal``'s table names its ``half_life`` or its ``lam``).
SPELLING = ("half_life", "lam")
#: The fields that read Kish's effective count ``(sum w)^2 / sum w^2``,
#: which copies change by design: one row of weight 2 is not two rows.
KISH = {"marginal": ("n_kish", "t_stat")}
#: A state table's clock columns are in the clock's own type.
CLOCK_COLUMNS = ("clock_min", "clock_max")
#: The solving kinds, whose default cadence reads the half-life.
SOLVES = frozenset({"ewridge", "lasso", "quantile", "huber", "vector_ar"})


def _params(kinds, essential=ESSENTIAL):
    """Each kind a parameter; extended unless it is one of ``essential``."""
    return [
        k if k in essential else pytest.param(k, marks=pytest.mark.extended(reason="every kind"))
        for k in kinds
    ]


#: The streams a toleranced relation's bound is held over: the essentials'
#: one, and 50 seeds beyond it, so the bound is the worst seed's. Seed 5, the
#: essentials', is the stream every kind runs in the extended tier; the other
#: 49 seeds run in the oracle-grid tier (`.github/workflows/oracles.yml`, on
#: every push), every seed kept: each seed builds the same stream shape, so
#: the grid measures a tolerance rather than reaching a path the first seed
#: does not, which is the work `oracle_grid` exists to take out of a local run.
SEEDS = 50
SEED = 5


def _seeded(kinds, essential=ESSENTIAL):
    """Each (kind, seed): seed 5 on the essential kinds is essential, seed 5
    on every other kind is extended, and every other pair is in the
    oracle-grid tier."""
    ext = pytest.mark.extended(reason="every kind")
    grid = pytest.mark.oracle_grid(reason="every kind, the worst of 50 seeds")
    return [
        (k, seed)
        if (k in essential and seed == SEED)
        else pytest.param(k, seed, marks=ext if seed == SEED else grid)
        for k in kinds
        for seed in range(SEEDS)
    ]


# --- the stream ------------------------------------------------------------


@functools.cache
def _stream(seed: int = 5) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    steps = np.where(rng.random(N) < 0.05, LONG_STEP, 1.0)
    steps[0] = 0.0
    t = np.cumsum(steps)
    x0, x1 = rng.normal(size=N), rng.normal(size=N)
    shift = np.where(np.arange(N) > N // 2, 3.0, 0.0)
    y = 1.0 + 2.0 * x0 - x1 + 0.3 * rng.normal(size=N) + shift
    return pl.DataFrame(
        {
            "t": t,
            "x0": x0,
            "x1": x1,
            "y": y,
            "g": np.arange(N) // 100,
            "w": rng.uniform(0.2, 3.0, N),
        }
    )


STREAM = _stream()


def frame(variant: str, df: pl.DataFrame | None = None) -> pl.DataFrame:
    """The stream as ``variant`` reads it: a label for ``ftrl`` (logistic)
    and ``ew_class``, a count for ``glm``."""
    df = STREAM if df is None else df
    kind = VARIANTS.get(variant, (variant, {}))[0]
    if kind == "ftrl":
        df = df.with_columns(y=(pl.col("y") > 1).cast(pl.Float64))
    if kind == "glm":
        df = df.with_columns(y=pl.col("y").abs().round())
    if kind == "ordinal":
        df = ordinal_labels(df)
    elif kind in CLASSIFIERS:
        df = df.with_columns(y=pl.when(pl.col("y") > 1).then(pl.lit("a")).otherwise(pl.lit("b")))
    if kind == "bandit":
        df = df.with_columns(arm=pl.when(pl.col("y") > 1).then(pl.lit("a")).otherwise(pl.lit("b")))
    if kind == "garch":
        df = df.with_columns(y=garch_returns(df.height))
    if kind == "dynamic_factor":
        df = one_factor(df)
    return df


@functools.cache
def garch_returns(n: int) -> pl.Series:
    """`garch`'s target: a GARCH(1,1) at (0.05, 0.5, 0.45), a variance its
    start identifies. On the linear target, which has none, its start waits
    on every row (PLAN 548) and no field would carry a number."""
    rng = np.random.default_rng([548, n])
    s, e, out = 1.0, 0.0, np.empty(n)
    for i, z in enumerate(rng.standard_normal(n)):
        s = 0.05 + 0.5 * e * e + 0.45 * s
        e = float(np.sqrt(s)) * z
        out[i] = e
    return pl.Series("y", out)


def spec(variant: str, **kw: Any) -> dict:
    """``variant``'s spec with ``kw`` over it; a ``None`` removes a key."""
    kind, extra = VARIANTS[variant]
    a: dict[str, Any] = {"targets": ["y"], "features": ["x0", "x1"], "half_life": HALF_LIFE}
    a.update(MINIMAL[kind])
    a.update(extra)
    a.update(kw)
    return getattr(rp.spec, kind)("m", **{k: v for k, v in a.items() if v is not None})


def _state(bank: rp.ModelBank, kind: str) -> pl.DataFrame | None:
    """What a kind holds outside its rows: the tables it is read from."""
    if kind == "marginal":
        return bank.marginal("m")
    if kind == "audit":
        return bank.audit("m")
    if kind == "rcov":
        return bank.closed_groups("m", drop=False)
    return None


def run(variant: str, df: pl.DataFrame | None = None, **kw: Any):
    """The rows' fields and the state's table, one chunk, one thread."""
    kind = VARIANTS[variant][0]
    bank = rp.ModelBank([spec(variant, **kw)], threads=1)
    out = bank.fit_predict(frame(variant, df)).select("m").unnest("m")
    return out, _state(bank, kind)


# --- comparing -------------------------------------------------------------


def _leaves(s: pl.Series) -> tuple[np.ndarray, np.ndarray] | None:
    """A float column (or a list of floats) as its values and null mask."""
    if s.dtype == pl.List(pl.Float64):
        lengths = s.list.len().fill_null(-1).to_numpy()
        flat = s.explode()
        v = flat.fill_null(np.nan).to_numpy().astype(np.float64)
        return np.concatenate([lengths.astype(np.float64), v]), np.concatenate(
            [np.zeros(len(lengths), bool), flat.is_null().to_numpy()]
        )
    if s.dtype.is_float():
        return s.fill_null(np.nan).to_numpy().astype(np.float64), s.is_null().to_numpy()
    return None


def worst(a: pl.DataFrame, b: pl.DataFrame, skip: tuple[str, ...] = ()) -> dict[str, float]:
    """Each column's largest relative difference: 0 for the same bits, inf
    for a different null, NaN or non-float value; ``skip`` names prefixes
    left out."""
    assert a.columns == b.columns, (a.columns, b.columns)
    out = {}
    for c in a.columns:
        if c.startswith(skip):
            continue
        la, lb = _leaves(a[c]), _leaves(b[c])
        if la is None or lb is None:
            out[c] = 0.0 if a[c].equals(b[c], null_equal=True) else math.inf
            continue
        (x, nx), (y, ny) = la, lb
        if x.shape != y.shape or (nx != ny).any() or (np.isnan(x) != np.isnan(y)).any():
            out[c] = math.inf
            continue
        ok = ~np.isnan(x)
        x, y = x[ok], y[ok]
        moved = x.view(np.uint64) != y.view(np.uint64)
        if not moved.any():
            out[c] = 0.0
            continue
        x, y = x[moved], y[moved]
        if not (np.isfinite(x) & np.isfinite(y)).all():
            out[c] = math.inf
            continue
        out[c] = float((np.abs(x - y) / np.maximum(np.maximum(np.abs(x), np.abs(y)), 1.0)).max())
    return out


def assert_same(a, b, rtol: float = 0.0, skip: tuple[str, ...] = (), label: str = ""):
    """``a`` and ``b`` (each the rows and the state's table) agree: to the
    bit at ``rtol=0``, else each float within ``rtol`` (relative, floored at
    1)."""
    (oa, sa), (ob, sb) = a, b
    w = worst(oa, ob, skip)
    if sa is not None or sb is not None:
        w |= {f"state.{k}": v for k, v in worst(sa, sb, skip).items()}
    top = max(w.values(), default=0.0)
    print(f"{label}: worst relative difference {top:.1e}")
    bad = {k: v for k, v in w.items() if v > rtol}
    assert not bad, f"{label}: differ beyond {rtol:g}: {bad}"


def assert_live(a, label: str = ""):
    """The run produced numbers to compare: a float field other than
    ``weight_sum`` and ``settled_frac`` with a finite non-zero value."""
    out, state = a
    frames = [out] + ([state] if state is not None else [])
    for f in frames:
        for c in f.columns:
            if c.startswith(("weight_sum", "settled_frac")):
                continue
            leaves = _leaves(f[c])
            if leaves is None:
                continue
            v = (
                leaves[0][~leaves[1]]
                if f[c].dtype.is_float()
                else f[c].explode().drop_nulls().to_numpy()
            )
            v = v[np.isfinite(v)]
            if (v != 0).any():
                return
    raise AssertionError(f"{label}: no field carries a number; the comparison would be empty")


def assert_differs(a, b, label: str):
    """Evidence the parameter took effect: the two runs differ somewhere."""
    (oa, sa), (ob, sb) = a, b
    w = worst(oa, ob)
    if sa is not None and sb is not None and sa.columns == sb.columns:
        w |= {f"state.{k}": v for k, v in worst(sa, sb).items()}
    moved = sorted(k for k, v in w.items() if v > 0)
    print(f"{label}: moves {moved[:6]}")
    assert moved, f"{label}: nothing moved; the relation would hold with the parameter ignored"


# --- the relations ---------------------------------------------------------


def _clocked(**kw: Any) -> dict[str, Any]:
    return {"clock": "t", "gap_cap": 1e9} | kw


def _cut(df: pl.DataFrame, cap: float) -> pl.DataFrame:
    """The stream with every clock step cut to ``cap``."""
    t = df["t"].to_numpy()
    steps = np.minimum(np.diff(t, prepend=t[0]), cap)
    return df.with_columns(t=pl.Series(np.cumsum(steps) + t[0]))


@pytest.mark.parametrize("variant", _params([k for k in KINDS if k not in CAP_IS_A_BREAK]))
def test_a_cap_is_every_step_cut_to_it(variant: str):
    capped = run(variant, clock="t", gap_cap=CAP)
    cut = run(variant, _cut(STREAM, CAP), clock="t", gap_cap=1e9)
    assert (np.diff(STREAM["t"].to_numpy()) > CAP).sum() >= 10  # the cap binds
    assert_live(capped, variant)
    if variant in DECAYING:
        assert_differs(capped, run(variant, **_clocked()), f"{variant}: the cap")
    assert_same(capped, cut, label=f"{variant}: cap {CAP} vs steps cut to it")


@pytest.mark.parametrize("variant", sorted(CAP_IS_A_BREAK))
def test_a_cap_is_a_break_where_the_docs_say_so(variant: str):
    """The exceptions differ, so the list holds only kinds the relation
    fails for."""
    capped = run(variant, clock="t", gap_cap=CAP)
    cut = run(variant, _cut(STREAM, CAP), clock="t", gap_cap=1e9)
    assert_differs(capped, cut, f"{variant}: a capped step is a break")


@pytest.mark.parametrize("variant", _params(KINDS))
def test_a_cap_past_every_step_cuts_nothing(variant: str):
    longest = float(np.diff(STREAM["t"].to_numpy()).max())
    assert longest == LONG_STEP
    near = run(variant, clock="t", gap_cap=longest * (1 + 2**-40))
    far = run(variant, clock="t", gap_cap=1e300)
    assert_live(near, variant)
    assert_same(near, far, label=f"{variant}: cap just past the longest step vs 1e300")


@pytest.mark.parametrize("variant", _params(DECAYING))
def test_an_infinite_half_life_is_lam_one(variant: str):
    a = run(variant, half_life=math.inf)
    b = run(variant, half_life=None, lam=1.0)
    assert_live(a, variant)
    assert_differs(a, run(variant), f"{variant}: half_life inf vs {HALF_LIFE}")
    assert_same(a, b, skip=SPELLING, label=f"{variant}: half_life=inf vs lam=1")


#: How far ``lam = 0.5 ** (1 / h)`` may move a field from ``half_life=h``:
#: the two reach a step's decay by different arithmetic (a power of
#: ``lam`` against ``exp2(-d / h)``), so the last bits differ. Measured
#: 2026-10-25 on this stream: TBD.
LAM_RTOL = 1e-11


@pytest.mark.parametrize(("variant", "seed"), _seeded(DECAYING))
def test_lam_is_the_half_life_it_stands_for(variant: str, seed: int):
    kind = VARIANTS[variant][0]
    solve = {"solve_every": 0} if kind in SOLVES else {}
    df = _stream(seed)
    a = run(variant, df, **solve)
    b = run(variant, df, half_life=None, lam=0.5 ** (1 / HALF_LIFE), **solve)
    assert_live(a, variant)
    assert_differs(a, run(variant, df, half_life=math.inf, **solve), f"{variant}: the decay")
    assert_same(
        (a[0].select("weight_sum"), None),
        (b[0].select("weight_sum"), None),
        label=f"{variant}: weight_sum under lam vs half_life",
    )
    assert_same(a, b, rtol=LAM_RTOL, skip=SPELLING, label=f"{variant}: lam vs half_life")


@pytest.mark.parametrize("variant", _params(DECAYING))
def test_a_grid_instance_is_the_lone_spec(variant: str):
    grid = run(variant, half_life=[HALF_LIFE, 10.0])
    lone = run(variant, half_life=10.0)
    suffix = "@h10"
    cols = [c for c in grid[0].columns if c.endswith(suffix)]
    assert cols, grid[0].columns
    picked = grid[0].select(cols).rename({c: c[: -len(suffix)] for c in cols})
    other = grid[0].select(c.replace(suffix, "@h50") for c in cols)
    assert_differs(
        (picked, None),
        (other.rename(dict(zip(other.columns, picked.columns, strict=True))), None),
        f"{variant}: the grid's two instances",
    )
    state = None
    if grid[1] is not None:
        state = grid[1].filter(pl.col("half_life") == 10.0).drop("instance")
        lone_state = lone[1].drop("instance")
        assert state.height == lone_state.height > 0
        lone = (lone[0], lone_state)
    assert_live((picked, state), variant)
    assert_same(
        (picked, state),
        (lone[0].select(picked.columns), lone[1]),
        label=f"{variant}: grid instance h10 vs half_life=10",
    )


@pytest.mark.parametrize("variant", _params([k for k in KINDS if k not in UNWEIGHTED]))
def test_a_weight_of_ones_is_no_weight(variant: str):
    plain = run(variant)
    ones = run(variant, STREAM.with_columns(one=pl.lit(1.0)), weight="one")
    assert_live(plain, variant)
    if variant not in ("rcov", "rcov_spot", "random_cut_forest"):  # 0 or 1 weights only
        assert_differs(plain, run(variant, weight="w"), f"{variant}: a weight")
    assert_same(plain, ones, label=f"{variant}: weight 1 vs none")


#: Weight ``k`` against ``k`` copies: the copies' sums add in another order
#: than one multiplication, so the last bits may differ. Measured
#: 2026-10-25, worst of 50 seeds: 1.3e-15 (``marginal``), 1.6e-14
#: (``kalman``), 2.8e-14 (``ewridge``, seed 15).
COPIES_RTOL = 1e-12
#: Every row at weight ``k`` against ``k`` copies of every row under ``k``
#: times the prior: worst of 50 seeds 3.2e-14 in ``pred`` (``rls``) and
#: 2.5e-14 (sum-scale ``ewridge``), k 2 and 3, with and without decay
#: (Fable, 2026-12-19), and 3.9e-14 over every field, the coefficients
#: included (2026-12-19). Before 788, when the prior was absolute, it
#: failed by 0.23 to 0.37.
PRIOR_COPIES_RTOL = 1e-13
#: Uneven ``k`` (a third of the rows doubled) against the copies at the
#: same prior: the two differ by the prior's share, which fades with it.
#: Past ``PRIOR_COPIES_BURN`` rows at a half-life of 50 the gap in ``pred``
#: was at most 2.2e-6 at a prior of 1 and 2.2e-5 at 10, worst of 50 seeds
#: (Fable, 2026-12-19); a gap that does not fade fails the bound.
PRIOR_COPIES_GAP = 1e-4
PRIOR_COPIES_BURN = 300


def _copies(df: pl.DataFrame, k: np.ndarray) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Each row repeated ``k`` times at its stamp, at weight 1, and each
    original row's first and last copy."""
    copies = (
        df.with_row_index("i")
        .select(pl.all().repeat_by(pl.Series(k)).explode())
        .with_columns(k=pl.lit(1.0))
    )
    ends = (
        copies.with_row_index("r")
        .group_by("i", maintain_order=True)
        .agg(first=pl.col("r").first(), last=pl.col("r").last())
    )
    return copies.drop("i"), ends["first"].to_numpy(), ends["last"].to_numpy()


def _as_rows(b, first: np.ndarray, last: np.ndarray):
    """The copies' run read at the original rows: a row's output is read
    before its update and its coefficients after, the first copy's and the
    last copy's."""
    rows = b[0][first]
    post = [c for c in ("coef", "support_coef") if c in rows.columns]
    return rows.with_columns(b[0][last].select(post)), b[1]


#: A third of the rows doubled. The first row is single: kalman sizes its
#: prior at the stream's weight scale on the first row that observes a
#: target, and before any instant has closed that scale is the row's own
#: weight, which copies split (its module doc, "The noise estimate"). From
#: the second instant on the scale counts the rows of an instant together.
UNEVEN_K = np.where((np.arange(N) % 3 == 0) & (np.arange(N) > 0), 2, 1)


@pytest.mark.parametrize(
    ("variant", "seed"), _seeded(sorted(COPIES), essential=("ewridge", "marginal"))
)
def test_a_weight_k_is_k_copies_of_the_row(variant: str, seed: int):
    df = _stream(seed)
    weighted = df.with_columns(k=pl.Series(UNEVEN_K.astype(np.float64)))
    copies, first, last = _copies(df, UNEVEN_K)
    every = {} if variant == "marginal" else {"coef_every": 0}
    kw = _clocked(weight="k", **every, **COPIES[variant])
    a = run(variant, weighted, **kw)
    b = run(variant, copies, **kw)
    assert_live(a, variant)
    assert_differs(
        a, run(variant, df, **_clocked(**every, **COPIES[variant])), f"{variant}: the weights"
    )
    assert_same(
        a,
        _as_rows(b, first, last),
        rtol=COPIES_RTOL,
        skip=KISH.get(variant, ()),
        label=f"{variant}: weight k vs k copies",
    )


def _prior_cases():
    """(kind, k, half-life, seed): seed 5 at k 2 and a half-life of 50 is
    essential; seed 5 elsewhere is extended; every other seed is in the
    oracle-grid tier."""
    ext = pytest.mark.extended(reason="every k and half-life")
    grid = pytest.mark.oracle_grid(reason="the worst of 50 seeds")
    out = []
    for kind in sorted(PRIOR_COPIES):
        for k in (2, 3):
            for hl in (50.0, math.inf):
                for seed in range(SEEDS):
                    if seed == SEED and k == 2 and hl == 50.0:
                        out.append((kind, k, hl, seed))
                    else:
                        mark = ext if seed == SEED else grid
                        out.append(pytest.param(kind, k, hl, seed, marks=mark))
    return out


@pytest.mark.parametrize(("kind", "k", "half_life", "seed"), _prior_cases())
def test_every_row_at_weight_k_is_k_copies_under_k_times_the_prior(
    kind: str, k: int, half_life: float, seed: int
):
    """``rls``'s prior and sum-scale ``ewridge``'s ridge count rows of the
    rows' decayed mean weight: a row of weight ``k`` is one row to that
    count, so the copies relation leaves the prior. What holds is the sums':
    with every row at weight ``k`` the mean weight is ``k`` and never moves,
    and ``k`` copies of every row under a prior ``k`` times as large are
    the same fit, field for field and null for null."""
    variant, gates, size = PRIOR_COPIES[kind]
    df = _stream(seed)
    copies, first, last = _copies(df, np.full(N, k))
    kw = _clocked(weight="k", coef_every=0, half_life=half_life, **gates)
    a = run(variant, df.with_columns(k=pl.lit(float(k))), **kw, **{size: 1.0})
    b = run(variant, copies, **kw, **{size: float(k)})
    assert_live(a, kind)
    assert_differs(a, run(variant, copies, **kw, **{size: 1.0}), f"{kind}: the prior's size")
    assert_same(
        a,
        _as_rows(b, first, last),
        rtol=PRIOR_COPIES_RTOL,
        label=f"{kind}: weight {k} vs {k} copies under {size} x {k}",
    )


@pytest.mark.parametrize(
    ("kind", "prior", "seed"),
    [
        (kind, prior, seed)
        if seed == SEED and prior == 1.0
        else pytest.param(
            kind,
            prior,
            seed,
            marks=pytest.mark.extended(reason="every prior")
            if seed == SEED
            else pytest.mark.oracle_grid(reason="the worst of 50 seeds"),
        )
        for kind in sorted(PRIOR_COPIES)
        for prior in (1.0, 10.0)
        for seed in range(SEEDS)
    ],
)
def test_uneven_weights_part_from_their_copies_by_the_priors_share(
    kind: str, prior: float, seed: int
):
    """At uneven weights a row of weight 2 is one row of twice the mean to
    the prior's count and its two copies are two rows of 1, so the two
    streams differ, by the prior's share of the fit. That share fades with
    the prior: past ``PRIOR_COPIES_BURN`` rows (a window of this test, not a
    guard in the model) the predictions agree within ``PRIOR_COPIES_GAP``,
    and the rows each withholds are the same."""
    variant, gates, size = PRIOR_COPIES[kind]
    df = _stream(seed)
    copies, first, last = _copies(df, UNEVEN_K)
    kw = _clocked(weight="k", coef_every=0, half_life=50.0, **gates, **{size: prior})
    a = run(variant, df.with_columns(k=pl.Series(UNEVEN_K.astype(np.float64))), **kw)
    b = _as_rows(run(variant, copies, **kw), first, last)
    assert_differs(a, b, f"{kind}: weight k vs k copies")
    x = a[0]["pred_y"].to_numpy().astype(float)
    y = b[0]["pred_y"].to_numpy().astype(float)
    assert np.array_equal(np.isnan(x), np.isnan(y)), f"{kind}: the withheld rows differ"
    ok = ~np.isnan(x)
    ok[:PRIOR_COPIES_BURN] = False
    assert ok.sum() > 50, "the comparison would be empty"
    gap = float((np.abs(x - y)[ok] / np.maximum(1.0, np.maximum(np.abs(x), np.abs(y))[ok])).max())
    print(f"{kind} at {size} {prior:g}: past row {PRIOR_COPIES_BURN}, gap {gap:.2e}")
    assert gap <= PRIOR_COPIES_GAP, (kind, prior, gap)


def _reordered(
    variant: str, out: pl.DataFrame, state: pl.DataFrame | None, forward: dict, backward: dict
):
    """The reversed run's fields in the forward run's order. A field named
    for a feature keeps its name (a pair's name lists its two in the order
    given, so it is turned round); a list indexed by position is gathered
    back by ``coef_fields``' names."""
    out = out.rename({c: c.replace("x1_x0", "x0_x1") for c in out.columns})
    fields = rp.spec.coef_fields(forward)
    rfields = rp.spec.coef_fields(backward)
    for field in fields["field"].unique().to_list():
        names = fields.filter(pl.col("field") == field)["name"].to_list()
        # A pair's name lists its two features in the order given, so the
        # reversed run's is turned round, as the columns' are.
        rnames = [
            n.replace("x1_x0", "x0_x1")
            for n in rfields.filter(pl.col("field") == field)["name"].to_list()
        ]
        order = [rnames.index(n) for n in names]
        cols = [field] + (
            ["support_coef"] if field == "coef" and "support_coef" in out.columns else []
        )
        out = out.with_columns(pl.col(c).list.gather(order) for c in cols)
    if variant == "micro":
        # A row of six a summary (id, label, weight, radius, then the
        # centre's features in order); the count of summaries varies, so
        # ``coef_fields`` has no fixed index for it.
        out = out.with_columns(
            pl.Series(
                "coef",
                [
                    None
                    if c is None
                    else np.asarray(c).reshape(-1, 6)[:, [0, 1, 2, 3, 5, 4]].ravel().tolist()
                    for c in out["coef"].to_list()
                ],
                dtype=pl.List(pl.Float64),
            )
        )
    if state is not None:
        key = STATE_KEY.get(variant)
        if key:
            state = state.sort(key, maintain_order=True)
        else:  # rcov: two features, so each vector and flattened matrix reverses
            state = state.with_columns(
                pl.col(c).list.reverse()
                for c in state.columns
                if state[c].dtype == pl.List(pl.Float64)
            )
    return out, state


#: The state tables keyed by a feature, one row each.
STATE_KEY = {"marginal": "feature", "audit": "column"}


#: Reversing the features permutes every sum a fit takes over them: the
#: same numbers in another order, so the last bits may move. Measured
#: 2026-10-25, worst of 50 seeds: 1.6e-13 (``kalman``), 2.9e-14 (``rls``),
#: at most 1.1e-14 elsewhere; ``lasso`` (run converged, below) 1.1e-12.
#: Measured again 2026-10-26 (task 278, batch 17), after ``quantile``'s
#: band moved to the MAD and its sketch was anchored: ``quantile`` 1.8e-12
#: (seed 15, its residual; 95th percentile 1.2e-13), ``kalman`` 5.9e-13,
#: ``huber`` 4.0e-13 -- the same with the residual spread folding the
#: withheld predictions or not, so the fit's own; ``quantile`` keeps about ten
#: times its worst. Its sketch rounds each ``|e|`` into buckets, and the
#: last bits a reordered sum moves can cross a bucket's edge.
ORDER_RTOL = 1e-12
#: ``glm``'s refit once stopped at a step of 1e-11, so the order of the
#: features picked which point just inside that tolerance it stopped at:
#: 3.5e-9 on ``pred`` at the worst of 50 seeds (2026-11-21). It now runs to
#: its rounding, and after PLAN 691 (unheld intercept re-solve and variance-
#: inflation gating under ``standardize=True``), every seed agrees to under
#: 1.1e-14 (worst of 200 seeds; seed 41 1.3e-15 against 2.6e-11 before),
#: returning ``glm`` to the default ``ORDER_RTOL = 1e-12``.
#: ``ar`` least squares (ridge 0): its first fits read a system just past
#: definite, whose solve carries a reordered sum's last bits further, 2.0e-12
#: at the worst seed (16, 2026-11-23).
#: ``ordinal``'s start fits its rows by Fisher scoring, which for a
#: cumulative link is not Newton's method and converges linearly; it stops
#: at a Newton decrement under 1e-20 of the rows' weight, which leaves the
#: parameters about 1e-10 from the optimum, and the order of the features
#: picks the pass it stops at (seed 5: 7 passes against 6 at the try of
#: 256 rows, the parameters 1.4e-10 apart, 1.4e-11 on ``p`` afterwards).
ORDER_RTOL_BY_KIND = {"lasso": 1e-10, "quantile": 2e-11, "ar": 1e-11, "ordinal": 1e-10}
#: ``lasso``'s descent visits the features in the order given and stops at
#: its sweep cap (100) or its tolerance, so at its defaults the order picks
#: which unconverged point a solve returns: 4.6e-4 relative on ``pred`` at
#: the worst of 50 seeds (seed 15), 2.0e-5 at the 95th percentile, the cap
#: counted in ``solve_failures``; at ``max_iter=10_000`` 1.1e-8. Run
#: converged, it is order-free to 1.1e-12.
CONVERGED = {"lasso": {"max_iter": 100_000, "tol": 1e-14}}
#: The features reversed where ``x0`` and ``x1`` cannot show a number:
#: they are independent and of one spread, so ``pca``'s two components are
#: tied and withheld on every row; ``x0`` and ``y`` are correlated.
FEATURE_PAIR = {"pca": ("x0", "y")}


@pytest.mark.parametrize(
    ("variant", "seed"),
    _seeded([k for k in KINDS if k not in NO_FEATURES | ONE_FEATURE | RANDOM_FEATURE_ORDER]),
)
def test_the_feature_order_moves_no_number(variant: str, seed: int):
    key = "columns" if variant == "audit" else "features"
    extra = CONVERGED.get(variant, {})
    a0, a1 = FEATURE_PAIR.get(variant, ("x0", "x1"))
    fw, bw = {key: [a0, a1], **extra}, {key: [a1, a0], **extra}
    df = _stream(seed)
    a = run(variant, df, **fw)
    b = run(variant, df, **bw)
    b = _reordered(variant, *b, spec(variant, **fw), spec(variant, **bw))
    assert_live(a, variant)
    if variant in STATE_KEY:
        a = (a[0], a[1].sort(STATE_KEY[variant], maintain_order=True))
    assert_same(
        a,
        (b[0].select(a[0].columns), b[1]),
        rtol=ORDER_RTOL_BY_KIND.get(variant, ORDER_RTOL),
        label=f"{variant}: features reversed",
    )


#: The clock parameters each kind takes, as numbers of seconds.
def _clock_parameters(variant: str) -> dict[str, Any]:
    kw: dict[str, Any] = {"gap_cap": 20.0}
    if variant in DECAYING:
        kw["half_life"] = HALF_LIFE
    if variant == "kalman":
        kw["coef_half_life"] = MINIMAL["kalman"]["coef_half_life"]
    if variant == "spectral":
        kw["periods"] = MINIMAL["spectral"]["periods"]
    if variant == "sarima":
        # A slot a second, which a temporal clock must be told.
        kw["spacing"] = 1.0
    if variant == "rcov_spot":
        kw["spot_bandwidth"] = VARIANTS[variant][1]["spot_bandwidth"]
    return kw


def _as_duration(seconds: float) -> dt.timedelta:
    return dt.timedelta(seconds=seconds)


@pytest.mark.parametrize("variant", _params([k for k in KINDS if k not in RATES]))
def test_durations_are_numbers_of_seconds(variant: str):
    origin = dt.datetime(2024, 3, 1, 9, 30)
    when = STREAM.with_columns(
        t=pl.lit(origin) + pl.duration(milliseconds=(pl.col("t") * 1000).cast(pl.Int64))
    ).with_columns(pl.col("t").dt.cast_time_unit("ms"))
    numbers = _clock_parameters(variant)
    durations = {
        k: [_as_duration(x) for x in v] if isinstance(v, list) else _as_duration(v)
        for k, v in numbers.items()
    }
    a = run(variant, clock="t", **numbers)
    b = run(variant, when, clock="t", **durations)
    assert_live(a, variant)
    if variant in DECAYING or variant in CAP_IS_A_BREAK:
        uncapped = run(variant, clock="t", **(numbers | {"gap_cap": 1e9}))
        assert_differs(a, uncapped, f"{variant}: the cap")
    assert_same(a, b, skip=CLOCK_COLUMNS, label=f"{variant}: durations vs seconds")


@pytest.mark.parametrize("variant", _params(KINDS))
def test_no_clock_is_the_row_index(variant: str):
    a = run(variant)
    b = run(
        variant,
        STREAM.with_columns(t=pl.Series(np.arange(N, dtype=np.float64))),
        clock="t",
        gap_cap=2.0,
    )
    assert_live(a, variant)
    assert_same(a, b, skip=CLOCK_COLUMNS, label=f"{variant}: no clock vs the row index")


@pytest.mark.parametrize("variant", _params(KINDS))
def test_fit_leaves_the_same_state_at_every_chunk_size(variant: str):
    def saved(chunk_size: int | None, predict: bool = False) -> bytes:
        bank = rp.ModelBank([spec(variant, clock="t", gap_cap=CAP)], threads=1)
        if predict:
            bank.fit_predict(frame(variant))
        else:
            bank.fit(frame(variant), chunk_size=chunk_size)
        return bank.save_bytes()

    whole = saved(None, predict=True)
    sizes = (1, 7, 600) if variant in ESSENTIAL else (7, 600)
    for k in (None, *sizes):
        assert saved(k) == whole, f"{variant}: fit(chunk_size={k}) left another state"
    # The state is the stream's: a different stream leaves different bytes.
    other = rp.ModelBank([spec(variant, clock="t", gap_cap=CAP)], threads=1)
    other.fit(frame(variant).head(N - 37))
    assert other.save_bytes() != whole


def test_every_kind_is_swept():
    assert set(MINIMAL) == {VARIANTS[v][0] for v in VARIANTS}
