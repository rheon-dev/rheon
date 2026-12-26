"""The compiled bindings at the edge of what they accept: an entry on
float32's own bound, and lists of unequal lengths."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import rheon.polars as rp
from rheon import _rheon as native

TIER = "essential"


def _of_variance_near(scale: float) -> rp.ModelBank:
    """A bank whose one co-moment is ``scale ** 2``: two rows at ``±scale``,
    whose mean is 0."""
    bank = rp.ModelBank([rp.spec.ew_cov("c", features=["x"], stats=["var"], lam=1.0)])
    bank.fit_predict(pl.DataFrame({"x": [scale, -scale]}))
    return bank


def test_float32s_smallest_normal_number_is_handed_over_and_one_below_is_not() -> None:
    """``gram(dtype="float32")`` refuses an entry below float32's smallest
    normal number, 2⁻¹²⁶; that number itself keeps every digit."""
    tiny = np.finfo(np.float32).tiny
    bank = _of_variance_near(2.0**-63)
    (wide,) = bank.gram("c")
    assert wide["comoments"].tolist() == [[float(tiny)]]
    (narrow,) = bank.gram("c", dtype="float32")
    assert narrow["comoments"].dtype == np.float32
    assert narrow["comoments"].tolist() == [[float(tiny)]]
    with pytest.raises(ValueError, match="smaller in size than float32's smallest normal number"):
        _of_variance_near(2.0**-63 * (1 - 2.0**-20)).gram("c", dtype="float32")


@pytest.mark.parametrize(
    ("a", "b"),
    [([1.0], [1.0, 2.0]), ([1.0, 2.0], [1.0]), ([1.0], [1.0])],
    ids=["a", "b", "both"],
)
def test_a_special_function_refuses_lists_of_unequal_lengths(a: list[float], b: list[float]):
    with pytest.raises(ValueError, match="a, b and x have different lengths"):
        native.special_function("beta_inc", a, b, [0.25, 0.5])
