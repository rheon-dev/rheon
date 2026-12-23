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


#: Beside `prior_from` a bounded fit reads no noise gate, so a limit tight
#: enough to withhold is held for a prior from a column alone.
CASES = [
    (form, prior)
    for form in FORMS
    for prior in ("coef_prior", "prior_from")
    if (form, prior) != ("tight_gate", "prior_from")
]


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
    # Beside `prior_from` no gate is read under bounds, so a row with no fit
    # yet is null with no reason given.
    if prior == "coef_prior":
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
def test_a_state_saved_between_solves_serves_the_same_rows(form, cut):
    df = frame()
    whole = bank(form, "coef_prior", {"slack": SLACK, "held": ACTIVE}).fit_predict(df)
    first = bank(form, "coef_prior", {"slack": SLACK, "held": ACTIVE})
    head = first.fit_predict(df[:cut])
    again = rp.ModelBank.load(io.BytesIO(first.save_bytes()))
    out = pl.concat([head, again.fit_predict(df[cut:])])
    for name in ("slack", "held"):
        a = field(whole, name, "pred_y")
        assert np.isfinite(a[cut:]).all()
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
