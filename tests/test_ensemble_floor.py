"""The wrappers' default ``min_weight``, a count of rows, is met by a count of
rows whatever the weights' scale. One the spec gives is met by weight."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

N = 600
SMALL = 2.0**-10
INF = float("inf")
F2 = ["x0", "x1"]
BASES: dict[str, dict[str, Any]] = {
    "ftrl": {},
    "sgd": {"loss": "logistic"},
    "ew_class": {"precision_prior": 0.01},
}


def _frame(scale: float) -> pl.DataFrame:
    rng = np.random.default_rng(1114)
    x = rng.normal(size=(N, 2))
    up = x[:, 0] + 0.5 * rng.normal(size=N) > 0
    return pl.DataFrame(
        {
            "x0": x[:, 0],
            "x1": x[:, 1],
            "c": np.where(up, "a", "b"),
            "y": x[:, 0] - x[:, 1] + 0.1 * rng.normal(size=N),
            "w": np.full(N, scale),
        }
    )


def _clf(wrapper: str, base: str, **kw: Any) -> dict:
    make = getattr(rp.spec, f"online_{wrapper}_classifier")
    table = {"type": base, **BASES[base]}
    return make(
        "m",
        features=F2,
        label="c",
        classes=["a", "b"],
        base=table,
        n_models=3,
        weight="w",
        half_life=INF,
        **kw,
    )


def _reg(base: str, **kw: Any) -> dict:
    table = {"type": base, **({"loss": "squared"} if base == "ftrl" else {})}
    return rp.spec.online_bagging_regressor(
        "m", features=F2, targets=["y"], base=table, n_models=3, weight="w", half_life=INF, **kw
    )


SPECS = {
    **{
        f"{w} {b}": (lambda w=w, b=b, **kw: _clf(w, b, **kw))
        for w in ("bagging", "boosting")
        for b in BASES
    },
    **{f"regressor {b}": (lambda b=b, **kw: _reg(b, **kw)) for b in ("ftrl", "sgd")},
}


def _out(bank: rp.ModelBank, df: pl.DataFrame) -> pl.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rp.ReadinessWarning)
        return bank.fit_predict(df)["m"].struct.unnest()


def _served(spec: dict, df: pl.DataFrame) -> np.ndarray:
    out = _out(rp.ModelBank([spec]), df)
    field = "class" if "class" in out.columns else "pred_y"
    return out[field].is_not_null().to_numpy()


@pytest.mark.parametrize("name", SPECS)
def test_small_weights_are_served_as_soon_as_weights_of_one(name):
    at_one = _served(SPECS[name](), _frame(1.0))
    assert not at_one[0]
    assert at_one[20:].all()
    np.testing.assert_array_equal(_served(SPECS[name](), _frame(SMALL)), at_one)


@pytest.mark.parametrize("name", SPECS)
def test_a_given_floor_is_a_weight(name):
    """5 rows of a weight of 1 meet a floor of 5, and 600 of 2^-10 do not
    meet it; 512 of them meet a floor of half."""
    spec = SPECS[name](min_weight=5.0)
    assert np.flatnonzero(_served(spec, _frame(1.0)))[0] == 5
    assert not _served(spec, _frame(SMALL)).any()
    half = _served(SPECS[name](min_weight=0.5), _frame(SMALL))
    assert np.flatnonzero(half)[0] == 512


@pytest.mark.parametrize("name", SPECS)
def test_a_bank_saved_midway_serves_the_same_rows(name, tmp_path: Path):
    df = _frame(SMALL)
    bank = rp.ModelBank([SPECS[name]()])
    whole = _out(rp.ModelBank([SPECS[name]()]), df)
    first = _out(bank, df[:3])
    bank.save(tmp_path / "bank")
    rest = _out(rp.ModelBank.load(tmp_path / "bank"), df[3:])
    assert pl.concat([first, rest]).equals(whole, null_equal=True)
