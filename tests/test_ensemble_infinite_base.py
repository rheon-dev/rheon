"""A wrapper's ``base`` takes ``float("inf")`` for the settings its kind's own
builder takes it for, and no other.

The base is a model table, so one check sees all its settings at once. It
refused every infinite one, the settings documented at ``inf`` among them,
where the word ``"inf"`` passed.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp
from rheon._spec_words import _INF_OK

TIER = "essential"
INF = float("inf")


def _frame() -> pl.DataFrame:
    rng = np.random.default_rng(985)
    x = rng.standard_normal((200, 2))
    y = 1.0 + x @ [1.5, -0.5] + rng.standard_normal(200)
    y[[4, 120]] += 1e6
    up = np.where(x[:, 0] + rng.standard_normal(200) > 0, "up", "down")
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y, "lab": up})


def _spec(wrapper: str, base: dict) -> dict:
    kw: dict = dict(features=["x0", "x1"], half_life=30.0, base=base, n_models=4, seed=3)
    kw |= (
        {"targets": ["y"]}
        if wrapper == "online_bagging_regressor"
        else {"label": "lab", "classes": ["down", "up"]}
    )
    return getattr(rp.spec, wrapper)("m", **kw)


BAG = "online_bagging_regressor"
PA = {"type": "pa", "eps": 0.1}
TUBE = {"type": "sgd", "loss": "epsilon_insensitive", "eps": 0.1}
MEDIAN = {"type": "sgd", "loss": "quantile", "quantile": 0.5}
FTRL = {"type": "ftrl", "loss": "logistic"}

#: A wrapper, its base and the settings at ``inf``, with the last prediction
#: of rheon 2.4.0, which has no threshold to set and holds no far target.
CASES = [
    (BAG, PA, ("eps_outlier_threshold",), -0.12834221449188987),
    (BAG, TUBE, ("eps_outlier_threshold", "start_outlier_threshold"), 12048.048357211255),
    (BAG, MEDIAN, ("start_outlier_threshold",), 12049.501052020423),
    ("online_bagging_classifier", FTRL, ("max_step",), 0.8188791584604651),
    ("online_boosting_classifier", FTRL, ("max_step",), 0.7899067667581187),
]
IDS = ["pa", "sgd_tube", "sgd_median", "bagged_ftrl", "boosted_ftrl"]


def _last(spec: dict) -> float:
    out = rp.ModelBank([spec]).fit_predict(_frame())["m"].struct
    field = "pred_y" if "pred_y" in out.fields else "p_up"
    return out.field(field)[-1]


@pytest.mark.parametrize(("wrapper", "base", "keys", "released"), CASES, ids=IDS)
def test_a_base_at_inf_is_the_release_before_the_setting(wrapper, base, keys, released):
    spec = _spec(wrapper, {**base, **dict.fromkeys(keys, INF)})
    assert _last(spec) == pytest.approx(released, rel=1e-9)
    word = _spec(wrapper, {**base, **dict.fromkeys(keys, "inf")})
    assert word == spec
    bank = rp.ModelBank([spec])
    bank.fit_predict(_frame())
    assert rp.ModelBank.load_bytes(bank.save_bytes()).specs == [spec]


@pytest.mark.parametrize(("wrapper", "base", "keys", "released"), CASES, ids=IDS)
def test_a_base_refuses_minus_inf_and_nan_there(wrapper, base, keys, released):
    for key in keys:
        with pytest.raises(ValueError, match=f"{key} must be above 0, but it is -inf"):
            rp.ModelBank([_spec(wrapper, {**base, key: -INF})])
        with pytest.raises(ValueError, match="NaN"):
            rp.ModelBank([_spec(wrapper, {**base, key: math.nan})])


@pytest.mark.parametrize(
    ("wrapper", "base"),
    [
        (BAG, {**PA, "eps": INF}),
        (BAG, {**TUBE, "learning_rate": INF}),
        (BAG, {"type": "rls", "delta": INF}),
        ("online_bagging_classifier", {**FTRL, "l1": INF}),
        ("online_boosting_classifier", {**FTRL, "l1": -INF}),
    ],
    ids=["pa", "sgd", "rls", "bagged_ftrl", "boosted_ftrl"],
)
def test_a_base_refuses_inf_where_its_builder_does(wrapper, base):
    """By the setting's name, where it named the base alone."""
    key = next(k for k, v in base.items() if v in (INF, -INF))
    assert key not in _INF_OK["*"] | _INF_OK.get(base["type"], frozenset())
    with pytest.raises(ValueError, match=f'spec "m": {key} in base must be finite, but it is'):
        _spec(wrapper, base)
    # The rest of the base's settings are no part of the refusal.
    rp.ModelBank([_spec(wrapper, {k: v for k, v in base.items() if k != key})])
