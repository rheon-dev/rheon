"""A row weight scales evidence, not counts (docs/PLAN.md task 147).

Multiplying every row's weight by one constant changes no output -- the EW
models hold to it by construction, since their sums are means -- unless the
model's docs say a weight counts on the sum scale. This fits every spec of
the release probe's workload, every kind the bank builds, at the stream's
weights and at a hundred times them, ``min_weight`` scaled with them, and
holds the set of specs whose outputs move to exactly the exceptions named
below, each with the reason its docs give. ``weight_sum`` is the accumulated
weight, so it scales with the weights where the model counts weight, and
stays where it counts rows.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("release_probe", REPO / "scripts/release_probe.py")
assert _spec and _spec.loader
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)

pytestmark = pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")

#: The specs whose outputs a weight's scale reaches, and why: each is in its
#: builder's docs.
EXCEPTIONS = {
    "rls": "A <- lam A + w z z' starts from delta * I: a sum-scale prior a heavier "
    "stream outweighs sooner (classic RLS regularization)",
    "sgd": "the gradient is d * z * w: a weight is a step size",
    "sgd_huber_mad": "sgd's: the gradient is d * z * w, a weight is a step size",
    # Its refit reads the weights' ratios alone (weighted least squares and
    # a weighted median), so `huber_refit` does not move; the steps around
    # it are sgd's.
    "sgd_huber_refit": "sgd's: the gradient is d * z * w, a weight is a step size",
    "ftrl": "an importance weight, as Vowpal Wabbit's: the gradient carries it "
    "against l1, l2 and beta in absolute weight (task 147 kept VW's semantics)",
    "pa": "a weight below 1 scales tau, one above 1 counts as 1",
    # A weight counts its row that many times in the likelihood
    # (freq_weights), beside a ridge R/2 |b|^2 of fixed mass, as rls's delta.
    "glm": "a freq weight against a sum-scale ridge, which a heavier stream outweighs sooner",
    "glm_tweedie_cap": "glm's: a freq weight against a sum-scale ridge",
    "hmm": "A <- decay A + w xi against the Dirichlet pseudo-count tau",
    # Its `sigma` (and `zscore`, which reads it) folds the predictions
    # `min_weight` withholds, down to ewridge's own floor of a row per
    # unknown -- a weight, 3 here, which a stream a hundred times heavier
    # crosses on its first row instead of its third (task 278, batch 17;
    # the `spec` diagnostics table says so). Its fit does not move.
    "ridge_diag": "sigma reads down to ewridge's own floor of a row per unknown, a weight",
    # Not `ridge_label_window_sigma`, its windowed twin: under `window_size`
    # the identification rule replaces that floor (a row is served where the
    # window's rows identify it, judged by its leverage, no weight), and a
    # row the rule withholds teaches `sigma` nothing, so the spread no longer
    # moves with the weights' scale (PLAN 538 Q6 over PLAN 670 Q3).
    # Its measures are sums of the returns at their weights, and the tests'
    # count of returns is the returns' weight: a weight counts its return
    # that many times (the builder's docs say so).
    "realized": "a weight counts its return that many times: the measures are sums",
    "power_variation": "a weight counts its terms that many times: the terms are sums",
    "krls": "sum-scale ridge penalty r (matching sklearn KernelRidge(alpha=ridge)), "
    "which a heavier stream outweighs sooner",
    "hoeffding_tree_classifier": (
        "grace_period and nb_threshold count weight; the Hoeffding bound and the variances "
        "read Kish's W^2 / sum w^2, which a weight's scale does not move"
    ),
    "hoeffding_tree_regressor": (
        "grace_period counts weight; the Hoeffding bound, the t test, min_child_weight and "
        "the variances read Kish's W^2 / sum w^2, which a weight's scale does not move"
    ),
    "amf_classifier": "a node's log-weight sums step * w * loss, and its class counts meet "
    "the Dirichlet prior's fixed alpha: a heavier stream trusts deep nodes and its counts sooner",
    "amf_regressor": "a node's log-weight sums step * w * loss / s^2: a heavier stream trusts "
    "deep nodes sooner",
    "bandit": "each arm's R_a' R_a <- lam A_a + w z z' starts from ridge * I: a sum-scale prior "
    "a heavier stream outweighs sooner (like rls)",
}

#: ``kalman`` is not among them: a weight is a precision at the stream's own
#: weight scale, the EW mean weight of its clock instants, which the drift
#: and the prior are measured against, so a constant factor cancels (and
#: with it ``seqtest``, which scores ridge against kalman).

#: The specs reaching another path that move where their builder's first
#: spec does not, and why: each is in the builder's docs.
REACH_EXCEPTIONS = {
    # `obs_var` is the noise of a row of weight 1 and an explicit `q` a
    # drift in the target's own units: neither is measured at the weights'
    # scale, so rows a hundred times heavier are a hundred times surer
    # against the same drift.
    "kalman_shared": "an explicit q is absolute and is not scaled",
}

SCALE = 100.0


def _fit(c: float) -> pl.DataFrame:
    specs = []
    for name, builder, kw, _ in probe.WORKLOAD:
        kw = dict(kw)
        # An audit refuses a min_weight: it predicts nothing to withhold.
        # Specs without the stream's `w` column (e.g. `rcov`, `random_cut_forest`)
        # keep unit weights, so their `min_weight` stays on the unit scale.
        if builder not in ("seqtest", "audit") and kw.get("weight") == "w":
            kw["min_weight"] = kw.get("min_weight", 4.0) * c
        specs.append(probe.build(builder, name, kw))
    return rp.ModelBank(specs).fit_predict(probe.stream().with_columns(pl.col("w") * c))


def _moved(a: pl.DataFrame, b: pl.DataFrame, name: str) -> list[str]:
    out = []
    for f in a.schema[name].fields:
        if f.name.startswith(("coef", "support_coef")) or not f.dtype.is_numeric():
            continue
        x = a[name].struct.field(f.name).cast(pl.Float64).to_numpy()
        y = b[name].struct.field(f.name).cast(pl.Float64).to_numpy()
        if f.name.startswith("weight_sum") and not np.allclose(x, y, equal_nan=True):
            y = y / SCALE
        if (np.isnan(x) != np.isnan(y)).any():
            out.append(f.name)
            continue
        ok = ~np.isnan(x)
        if ok.any() and np.max(np.abs(x[ok] - y[ok]) / (1.0 + np.abs(x[ok]))) > 1e-8:
            out.append(f.name)
    return out


def test_the_docs_say_what_each_unit_is():
    """Task 151: ``ftrl``'s penalties are a prior of fixed mass, with
    ``lasso`` named for the mean scale, and ``micro``'s ``beta_mu`` is a point
    density with the rule to set it from the arrival rate."""
    ftrl = inspect.cleandoc(rp.spec.ftrl.__doc__ or "")
    assert "a prior of fixed\nmass against evidence that grows with weight and density" in ftrl
    assert ":func:`lasso`" in ftrl
    micro = inspect.cleandoc(rp.spec.micro.__doc__ or "")
    assert "``1.44 * s * v * h``" in micro
    assert "DBSCAN's\n    ``MinPts``" in micro or "DBSCAN's ``MinPts``" in micro


def test_only_the_documented_exceptions_move_with_the_weights_scale():
    a, b = _fit(1.0), _fit(SCALE)
    # The paths since 2.0 are each a builder's path, held as `REACH` is.
    reach = {name for name, *_ in probe.REACH + probe.SINCE_2_0}
    moved = {
        name: f for name, *_ in probe.WORKLOAD if name not in reach and (f := _moved(a, b, name))
    }
    assert set(moved) == set(EXCEPTIONS), {k: v[:4] for k, v in moved.items()}
    # The specs that reach the other paths move only where their builder's
    # first spec does. `break_wald` moved in four of them until it waited
    # for the `2k` rows its variance needs (task 270 (g)): read sooner, the
    # rounding decided whether it factorized.
    builders = {b for name, b, *_ in probe.WORKLOAD if name in EXCEPTIONS}
    for name, builder, *_ in probe.REACH + probe.SINCE_2_0:
        fields = _moved(a, b, name)
        assert not fields or builder in builders or name in REACH_EXCEPTIONS, (name, fields[:4])
        if name in REACH_EXCEPTIONS:
            assert fields, f"{name}: no longer moves; take it off REACH_EXCEPTIONS"
