"""``ewridge`` with slope bounds and a parent's prior: which rows it serves.

The bounded fit is the point of the bounds nearest the fit without them, in
the norm of the system both are solved in (the rows' Gram, the ridge and the
prior), and projecting onto a convex set brings a point no farther from any
point of it. So the noise gate reads the unbounded prior fit's error, which
is the bounded fit's own where no bound is active and at least it where one
is: bounds withhold no row that the same spec without them serves.
"""

from __future__ import annotations

import io
import warnings
from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

SLACK = {"coef_min": -100.0, "coef_max": 100.0}
ACTIVE = {"coef_min": -0.5, "coef_max": 0.6}
SIMPLEX = {"coef_min": 0.0, "coef_sum": 1.0}
XY: dict[str, Any] = {"targets": ["y", "z"], "features": ["x0", "x1"]}
CLOCK: dict[str, Any] = {"clock": "t", "gap_cap": 50.0, "half_life": 20.0}


def stream(n: int = 360) -> pl.DataFrame:
    """Two groups, uneven weights with some 0, gaps in ``z``: true slopes 1
    and -0.4 for ``y``, both outside ``ACTIVE``'s or near its edge."""
    r = np.random.default_rng(802)
    x = r.standard_normal((n, 2)) * [1.0, 3.0] + [0.0, 2.0]
    y = 0.5 + x @ np.array([1.0, -0.4]) + 0.4 * r.standard_normal(n)
    z = -1.0 + x @ np.array([0.3, 0.2]) + 0.6 * r.standard_normal(n)
    w = np.exp(r.uniform(-2.3, 2.3, n))
    w[r.choice(n, n // 20, replace=False)] = 0.0
    return pl.DataFrame(
        {
            "t": np.cumsum(r.choice([0.5, 1.0, 2.0], size=n)),
            "g": np.array(["a", "b"])[np.arange(n) % 2],
            "x0": x[:, 0],
            "x1": x[:, 1],
            "y": y,
            "z": pl.Series(z).scatter(r.choice(n, n // 10, replace=False), None),
            "w": w,
            "p": [[0.4, 0.8, -0.3, -0.5, 0.2, 0.1]] * n,
        }
    )


FORMS: dict[str, dict[str, Any]] = {
    "plain": {},
    "weak_prior": {"prior_weight": 0.5},
    "window": {"window_size": 40.0},
    "pairwise": {"target_gaps": "pairwise"},
    "pairwise_window": {"target_gaps": "pairwise", "window_size": 40.0},
    "unstandardized": {"standardize": False},
    "sum_scale": {"ridge_scale": "sum"},
    "no_intercept": {"fit_intercept": False},
    "slopes_alone": {"prior_include_intercept": False},
    "rare_solves": {"solve_every": 15.0},
    "in_sample": {"error_inflation_form": "in_sample"},
    "tight_gate": {"max_error_inflation": 1.1},
}


CASES = [(form, prior) for form in FORMS for prior in ("coef_prior", "prior_from")]


def bank(form: str, prior: str, bounds: dict[str, dict[str, Any]]) -> rp.ModelBank:
    """One child spec per entry of ``bounds``, and the parent where the
    prior is one's."""
    kw = {**XY, **CLOCK, "ridge": 0.05, "weight": "w", "prior_weight": 8.0, **FORMS[form]}
    specs = []
    if prior == "prior_from":
        kw["prior_from"] = "parent"
        parent = {k: v for k, v in kw.items() if not k.startswith("prior_")}
        specs.append(rp.spec.ewridge("parent", **parent))
    else:
        kw["coef_prior"] = "p" if kw.get("fit_intercept", True) else "p_slopes"
    specs += [
        rp.spec.ewridge(name, group="g", coef_every=0.0, **{**kw, **b})
        for name, b in bounds.items()
    ]
    return rp.ModelBank(specs)


def frame() -> pl.DataFrame:
    return stream().with_columns(p_slopes=pl.Series([[0.8, -0.3, 0.2, 0.1]] * 360))


def run(form: str, prior: str, bounds: dict[str, dict[str, Any]]) -> pl.DataFrame:
    with warnings.catch_warnings():
        # `tight_gate` withholds for long enough to be told of.
        warnings.simplefilter("ignore")
        return bank(form, prior, bounds).fit_predict(frame())


def field(out: pl.DataFrame, name: str, f: str) -> np.ndarray:
    return out[name].struct.field(f).cast(pl.Float64).fill_null(np.nan).to_numpy()


def reasons(out: pl.DataFrame, name: str) -> list[str | None]:
    return out[name].struct.field("withheld_reason").cast(pl.String).to_list()


@pytest.mark.parametrize(("form", "prior"), CASES)
def test_slack_bounds_serve_the_unbounded_prior_fit(form, prior):
    out = run(form, prior, {"free": {}, "slack": SLACK})
    for t in XY["targets"]:
        free, slack = field(out, "free", f"pred_{t}"), field(out, "slack", f"pred_{t}")
        assert np.isfinite(free).sum() > 100
        np.testing.assert_array_equal(np.isfinite(free), np.isfinite(slack))
        np.testing.assert_allclose(slack, free, rtol=1e-9, atol=1e-9)
    assert reasons(out, "free") == reasons(out, "slack")


@pytest.mark.parametrize(("form", "prior"), CASES)
@pytest.mark.parametrize("bounds", [ACTIVE, SIMPLEX], ids=["box", "simplex"])
def test_active_bounds_serve_where_the_unbounded_prior_fit_does(form, prior, bounds):
    out = run(form, prior, {"free": {}, "held": bounds})
    free, held = field(out, "free", "pred_y"), field(out, "held", "pred_y")
    np.testing.assert_array_equal(np.isfinite(free), np.isfinite(held))
    # The bounds are active, so the fit is another one, inside them.
    assert np.nanmax(np.abs(free - held)) > 0.1
    k = 3 if FORMS[form].get("fit_intercept", True) else 2
    coef = [c[k - 2 : k] for c in out["held"].struct.field("coef").to_list() if c is not None]
    slopes = np.array([c for c in coef if None not in c], dtype=float)
    assert len(slopes) > 100
    assert slopes.min() >= bounds["coef_min"] - 1e-9
    if "coef_max" in bounds:
        assert slopes.max() <= bounds["coef_max"] + 1e-9
        assert np.isclose(slopes, bounds["coef_max"]).any()
    if "coef_sum" in bounds:
        np.testing.assert_allclose(slopes.sum(axis=1), bounds["coef_sum"], atol=1e-9)


@pytest.mark.parametrize("cut", [101, 180])
@pytest.mark.parametrize("form", ["rare_solves", "window", "pairwise"])
@pytest.mark.parametrize("prior", ["coef_prior", "prior_from"])
def test_a_state_saved_between_solves_serves_the_same_rows(form, cut, prior):
    df = frame()
    whole = bank(form, prior, {"slack": SLACK, "held": ACTIVE}).fit_predict(df)
    first = bank(form, prior, {"slack": SLACK, "held": ACTIVE})
    head = first.fit_predict(df[:cut])
    again = rp.ModelBank.load(io.BytesIO(first.save_bytes()))
    out = pl.concat([head, again.fit_predict(df[cut:])])
    for name in ("slack", "held"):
        a = field(whole, name, "pred_y")
        # Null, by name, only just after the parent's own gate has shut: the
        # group's fit then has no prior and is judged as the spec alone.
        for i in cut + np.flatnonzero(~np.isfinite(a[cut:])):
            assert reasons(whole, name)[i] == "above_max_error_inflation", i
            assert prior == "prior_from" and form == "window", i
            assert np.isnan(field(whole, "parent", "pred_y")[i - 2 : i + 1]).any(), i
        assert np.isfinite(a[cut:]).sum() > 100
        np.testing.assert_array_equal(a, field(out, name, "pred_y"))


@pytest.mark.parametrize("bounds", [SLACK, ACTIVE], ids=["slack", "active"])
def test_what_reads_the_unbounded_inverse_stays_out(bounds):
    """The fit's standard errors, a row's own error and its influence are
    read off the system's inverse, which is the unbounded fit's: on a bound a
    slope has no spread along it. They are refused, prior or not, and the
    share of each slope the rows settle is null."""
    for emit in ("emit_se_coef", "emit_error_inflation", "emit_influence", "emit_cooks_distance"):
        with pytest.raises((ValueError, TypeError), match="coef_min|bound"):
            bank("plain", "coef_prior", {"m": {**bounds, emit: True}})


def panel(n: int = 60, groups: int = 8, k: int = 12) -> pl.DataFrame:
    """Eight groups around a pooled truth, twelve features, weights over two
    decades: at a half-life of 4 a group's Kish size stays near the count
    of its coefficients, so the gate opens on some rows and not on others.
    The last group's first row comes at clock 20, when the parent has a fit."""
    r = np.random.default_rng(886)
    pool = 0.5 * r.standard_normal(k + 1)
    beta = pool + 0.3 * r.standard_normal((groups, k + 1))
    g = np.tile(np.arange(groups), n)
    x = r.standard_normal((groups * n, k))
    y = beta[g, 0] + np.einsum("ij,ij->i", x, beta[g, 1:]) + r.standard_normal(groups * n)
    cols = {f"x{i}": x[:, i] for i in range(k)}
    return pl.DataFrame(
        {
            "t": np.repeat(np.arange(n, dtype=float), groups),
            "g": [f"g{i}" for i in g],
            "y": y,
            "w": np.exp(r.uniform(-2.3, 2.3, groups * n)),
            **cols,
        }
    ).filter((pl.col("g") != f"g{groups - 1}") | (pl.col("t") >= 20.0))


def panel_bank(k: int = 12, targets: tuple[str, ...] = ("y",), **over: Any) -> rp.ModelBank:
    """The parent, and its child free, under slack bounds, under bounds that
    bind and under a fixed sum; ``over`` goes to every spec, less the prior's
    own parameters at the parent."""
    base: dict[str, Any] = {
        "targets": list(targets),
        "features": [f"x{i}" for i in range(k)],
        "clock": "t",
        "gap_cap": 1000.0,
        "half_life": 4.0,
        "weight": "w",
        **over,
    }
    child = {"prior_weight": 1.0, **base, "group": "g", "prior_from": "parent"}
    parent = {n: v for n, v in base.items() if not n.startswith("prior_")}
    return rp.ModelBank(
        [
            rp.spec.ewridge("parent", **parent),
            rp.spec.ewridge("free", **child),
            rp.spec.ewridge("slack", **child, **SLACK),
            rp.spec.ewridge("held", **child, coef_min=-0.3, coef_max=0.4),
            rp.spec.ewridge("summed", **child, coef_min=0.0, coef_sum=1.0),
        ]
    )


BOUNDED = ("slack", "held", "summed")


def test_a_parents_prior_is_gated_under_bounds_as_without_them():
    """At the default gate, on rows of both kinds: a group's Kish size is
    under the coefficients its rows settle on most rows and over it on some."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = panel_bank().fit_predict(panel())
    free = np.isfinite(field(out, "free", "pred_y"))
    assert 30 < free.sum() < free.size - 30
    for name in BOUNDED:
        np.testing.assert_array_equal(np.isfinite(field(out, name, "pred_y")), free)
        assert reasons(out, name) == reasons(out, "free")
    assert set(reasons(out, "free")) == {None, "above_max_error_inflation"}
    # A group's first row is served from the parent's fit, bounds or not.
    late = ((out["g"] == "g7") & (out["t"] == 20.0)).to_numpy()
    assert late.sum() == 1 and free[late].all()


def test_the_bank_says_ready_where_the_next_row_is_served():
    df = panel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank_ = panel_bank()
        bank_.fit_predict(df.filter(pl.col("t") < 40.0))
        ready = bank_.groups(at=40.0)
        nxt = bank_.fit_predict(df.filter(pl.col("t") == 40.0))
    for name in ("free", *BOUNDED):
        said = ready.filter(pl.col("spec") == name).sort("group")["ready"].to_list()
        served = np.isfinite(field(nxt, name, "pred_y")).tolist()
        assert said == served
        assert True in served and False in served


#: Forms the gate is read in, each on the panel, whose rows fall on both
#: sides of it. ``label_clock`` learns each label 1 to 3 clock units late.
GATED: dict[str, dict[str, Any]] = {
    "plain": {},
    "embargo": {"embargo": 2.0},
    "label_clock": {"label_clock": "known"},
    "two_targets": {"targets": ("y", "z")},
    "two_targets_pairwise": {"targets": ("y", "z"), "target_gaps": "pairwise"},
    "standardized": {"standardize": True},
    "raw": {"standardize": False},
    "slopes_alone": {"prior_include_intercept": False},
    "slopes_alone_raw": {"prior_include_intercept": False, "standardize": False},
    "window": {"window_size": 30.0, "half_life": 20.0},
    "in_sample": {"error_inflation_form": "in_sample"},
}


@pytest.mark.parametrize("form", GATED)
def test_every_form_is_gated_and_scored_as_the_unbounded_child(form):
    """The verdicts and reasons of the unbounded child, row by row, in
    ``fit_predict`` and in ``predict``, eager and lazy; slack bounds serve its
    values too."""
    r = np.random.default_rng(887)
    df = panel()
    n = df.height
    z = df["x0"].to_numpy() - 0.5 * df["x1"].to_numpy() + r.standard_normal(n)
    df = df.with_columns(
        z=pl.Series(z).scatter(r.choice(n, n // 5, replace=False), None),
        known=pl.col("t") + pl.Series(r.integers(1, 4, n).astype(float)),
    )
    targets = GATED[form].get("targets", ("y",))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank_ = panel_bank(**GATED[form])
        fitted = bank_.fit_predict(df.filter(pl.col("t") < 40.0))
        later = df.filter(pl.col("t").is_between(40.0, 42.0))
        scored = bank_.predict(later)
        lazy = later.lazy().rheon.predict(bank_).collect()
    assert scored.equals(lazy)
    for out in (fitted, scored):
        for t in targets:
            free = field(out, "free", f"pred_{t}")
            served = np.isfinite(free)
            assert served.any() and not served.all()
            for name in BOUNDED:
                np.testing.assert_array_equal(np.isfinite(field(out, name, f"pred_{t}")), served)
            slack = field(out, "slack", f"pred_{t}")
            np.testing.assert_allclose(slack, free, rtol=1e-8, atol=1e-8)
        for name in BOUNDED:
            assert reasons(out, name) == reasons(out, "free")


def test_an_infinite_limit_serves_every_row_the_parent_reaches():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = panel_bank(max_error_inflation=float("inf")).fit_predict(panel())
        gated = panel_bank().fit_predict(panel())
    for name in BOUNDED:
        all_, some = field(out, name, "pred_y"), field(gated, name, "pred_y")
        assert np.isfinite(all_).sum() > np.isfinite(some).sum() + 30
        # The gate decides which rows are served, and moves no served value.
        kept = np.isfinite(some)
        np.testing.assert_array_equal(all_[kept], some[kept])


@pytest.mark.parametrize("action", ["flag", "reset"])
def test_the_gate_moves_no_score_spread_or_drift(action):
    """What folds each candidate's own residual whether or not its row was
    served does not move with the gate: the spread, the scores that
    ``emit_selected`` and ``emit_averaged`` weigh the candidates by, and the
    drift detector, so a reset falls on the same row and the fit is the same.
    The selection and the average differ only on rows where a candidate is
    withheld. What folds the served rows alone, a conformal interval or a
    metric, moves on later rows."""
    df = panel(160).with_columns(y=pl.col("y") + 6.0 * (pl.col("t") >= 80.0))
    over = {
        "ridge": [0.01, 1.0, 30.0],
        "emit_selected": True,
        "emit_averaged": True,
        "emit_sigma": True,
        "emit_metrics": True,
        "conformal": 0.9,
        "emit_drift": True,
        "drift_action": action,
        "drift_threshold": 2.0,
    }
    base: dict[str, Any] = {
        "targets": ["y"],
        "features": [f"x{i}" for i in range(12)],
        "clock": "t",
        "gap_cap": 1000.0,
        "half_life": 4.0,
        "weight": "w",
    }

    def out(limit: float | None) -> pl.DataFrame:
        child = {**base, **over, "group": "g", "prior_from": "parent", "prior_weight": 1.0}
        held = rp.spec.ewridge(
            "held", **child, coef_min=-0.3, coef_max=0.4, max_error_inflation=limit
        )
        bank_ = rp.ModelBank([rp.spec.ewridge("parent", **base), held])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return bank_.fit_predict(df)["held"].struct.unnest()

    gated, served = out(None), out(float("inf"))
    slots = ["r0.01", "r1", "r30"]
    same = ["weight_sum", "coef"] + [f"{f}_y__{s}" for f in ("sigma", "drift") for s in slots]
    for name in same:
        assert gated[name].equals(served[name], null_equal=True), name
    assert sum(gated[f"drift_y__{s}"].sum() for s in slots) > 20

    whole = gated.select(pl.all_horizontal(pl.col(f"pred_y__{s}").is_not_null() for s in slots))
    whole = whole.to_series()
    assert whole.sum() > 100 and (~whole).sum() > 100
    chosen = [n for n in gated.columns if "selected" in n or "averaged" in n]
    assert len(chosen) >= 2
    for name in chosen:
        assert gated[name].filter(whole).equals(served[name].filter(whole), null_equal=True), name
        assert not gated[name].equals(served[name], null_equal=True), name

    # On rows served by both, what is computed from the served rows moves.
    for prefix in ("lo_y", "ic_y"):
        name = next(n for n in gated.columns if n.startswith(prefix) and n.endswith("r1"))
        assert not gated[name].filter(whole).equals(served[name].filter(whole), null_equal=True)
