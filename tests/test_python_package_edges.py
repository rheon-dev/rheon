"""Edges of the Python package's helpers: the spec JSON round trip, ``unnest``'s
robust standard errors, ``fourier`` on unsigned clocks, ``sim.regimes``' rates,
the order tables, and ``rheon.gram``'s solves and pooled Kish sizes
(review 2026-12-05: IMP-15 (4), IMP-25 (1), IMP-06 (2), IMP-28, THY-12)."""

from __future__ import annotations

import copy
import json
import math
import types
import typing
import warnings
from datetime import timedelta

import numpy as np
import polars as pl
import pytest

import rheon
import rheon.gram as gram
import rheon.polars as rp
from rheon import _spec
from rheon.polars import _frame
from rheon.polars.ops import fourier

TIER = "essential"

# --- spec JSON -------------------------------------------------------------


def _name_and_number(hint: object) -> tuple[bool, bool]:
    """Whether ``hint`` admits a plain ``str`` (a column's or a label's name,
    or a dict's key, which a builder may write as the first of a pair; not a
    duration's text, which shares its union with ``timedelta``) and whether it
    admits a ``float``, each anywhere inside it."""
    name = number = False
    stack: list[tuple[object, tuple[object, ...]]] = [(hint, ())]
    while stack:
        h, siblings = stack.pop()
        if h is str and timedelta not in siblings:
            name = True
        elif h is float:
            number = True
        if typing.get_origin(h) is typing.Literal:
            continue
        args = typing.get_args(h)
        union = typing.get_origin(h) in (types.UnionType, typing.Union)
        stack.extend((a, args if union else ()) for a in args)
    return name, number


#: Each key whose annotations admit both a name and a number, with a value
#: holding the name ``"inf"`` where a name goes, and the value
#: ``_from_json`` must give back. A new such key fails the test below until
#: it has a case here. ``drift_options``' values take a word or a number;
#: no option's word is ``"inf"``, so there it is the number.
NAME_AND_NUMBER: dict[str, tuple[object, object]] = {
    "coef_prior": ("inf", "inf"),
    "forecast_spans": ([["inf", 5.0]], [["inf", 5.0]]),
    "params": ("inf", "inf"),
    "bin_edges": ({"inf": [1.0, "inf"]}, {"inf": [1.0, math.inf]}),
    "target_bin_edges": ({"inf": ["-inf", 0.0]}, {"inf": [-math.inf, 0.0]}),
    "limits": ({"inf": [0.0, "inf"]}, {"inf": [0.0, math.inf]}),
    "priors": ({"inf": "inf"}, {"inf": math.inf}),
    "drift_options": ({"delta": "inf", "range": "window"}, {"delta": math.inf, "range": "window"}),
}


def test_keys_admitting_a_name_and_a_number_are_each_checked():
    """Every key whose annotations admit a plain ``str`` and a ``float``
    anywhere has a round-trip case: the builders' hints, enumerated."""
    found = set()
    for key, hints in _spec._KEY_HINTS.items():
        flags = [_name_and_number(h) for h in hints]
        if any(n for n, _ in flags) and any(f for _, f in flags):
            found.add(key)
    assert found == set(NAME_AND_NUMBER), sorted(found)


@pytest.mark.parametrize("key", sorted(NAME_AND_NUMBER))
def test_a_name_called_inf_survives_the_json(key: str):
    value, want = NAME_AND_NUMBER[key]
    text = json.dumps({"name": "m", "model": {"type": "x", key: value}})
    assert _spec._from_json(text)["model"][key] == want


def test_a_number_at_infinity_still_comes_back_a_float():
    back = _spec._from_json(
        '{"name": "m", "half_life": "inf", "model": {"type": "x", '
        '"window_budget": {"thin": "inf"}, "coef_min": ["-inf", 1.0], '
        '"coef_prior": [["inf", 0.0]], "forecast_spans": [["a", "inf"], "inf"]}}'
    )
    assert back["half_life"] == math.inf
    model = back["model"]
    assert model["window_budget"] == {"thin": math.inf}
    assert model["coef_min"] == [-math.inf, 1.0]
    assert model["coef_prior"] == [[math.inf, 0.0]]
    assert model["forecast_spans"] == [["a", math.inf], math.inf]


def test_a_bank_hands_back_columns_called_inf():
    """Through the native bank, as ``ModelBank.specs`` reads its specs."""
    s = rheon.spec.ewridge(
        "m", targets=["y"], features=["x"], coef_prior="inf", prior_weight=1.0, half_life=10.0
    )
    h = rheon.spec.holt("h", targets=["y"], forecast_spans={"inf": 5.0}, half_life=math.inf)
    specs = rp.ModelBank([s, h]).specs
    assert specs[0]["model"]["coef_prior"] == "inf"
    assert specs[1]["model"]["forecast_spans"] == [["inf", 5.0]]
    assert specs[1]["half_life"] == math.inf


@pytest.mark.parametrize("bad", ["ridge", b"ab", set(), frozenset()])
def test_to_json_refuses_what_is_no_spec_and_no_list(bad: object):
    with pytest.raises(TypeError, match="to_json"):
        rheon.spec.to_json(bad)  # type: ignore[arg-type]


# --- unnest ----------------------------------------------------------------


def test_unnest_splits_hc2_and_cluster_standard_errors():
    rng = np.random.default_rng(0)
    n = 200
    x0, x1 = rng.normal(size=n), rng.normal(size=n)
    df = pl.DataFrame(
        {"x0": x0, "x1": x1, "y": 1.0 + x0 - x1 + rng.normal(size=n), "s": np.arange(n) // 10}
    )
    spec = rheon.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=math.inf,
        session="s",
        session_gap=1.0,
        emit_robust_se=True,
        robust_se_types=["hc0", "hc2", "cluster"],
        coef_every=0.0,
    )
    out = rp.unnest(rp.ModelBank([spec]).fit_predict(df), [spec])
    for kind in ("hc0", "hc2", "cluster"):
        assert f"se_coef_{kind}" not in out.columns
        for term in ("intercept", "x0", "x1"):
            assert out.schema[f"se_coef_{kind}_y_{term}"] == pl.Float64, (kind, term)


# --- fourier ---------------------------------------------------------------


@pytest.mark.parametrize("big", [2**63, 2**64 - 1, 2**63 + 12345])
def test_fourier_reads_an_unsigned_clock_past_int64(big: int):
    """A ``UInt64`` clock is reduced modulo the period before its cast, so a
    value past ``Int64`` reads as its residue does."""
    p = 7
    got = pl.DataFrame({"t": pl.Series([big, 5], dtype=pl.UInt64)}).select(
        fourier("t", period=p, harmonics=2)
    )
    want = pl.DataFrame({"t": pl.Series([big % p, 5], dtype=pl.Int64)}).select(
        fourier("t", period=p, harmonics=2)
    )
    assert got.equals(want)


def test_fourier_on_an_unsigned_clock_inside_int64_is_unchanged():
    vals = [0, 5, 17, 2**62 + 3, 2**63 - 1]
    got = pl.DataFrame({"t": pl.Series(vals, dtype=pl.UInt64)}).select(
        fourier("t", period=24, harmonics=3)
    )
    want = pl.DataFrame({"t": pl.Series(vals, dtype=pl.Int64)}).select(
        fourier("t", period=24, harmonics=3)
    )
    assert got.equals(want)


# --- sim.regimes -----------------------------------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_regimes_refuses_a_rate_that_is_not_finite(bad: float):
    with pytest.raises(ValueError, match="async_rates"):
        rp.sim.regimes(
            2,
            states=[0.5],
            transition=[[1.0]],
            n_blocks=2,
            rows_per_block=5,
            async_rates=[1.0, bad],
            seed=0,
        )


# --- the order tables ------------------------------------------------------


def test_no_key_sits_in_both_order_tables():
    """``_order_free`` reads ``_ORDER_FREE_ONLY_WHEN`` first, so an entry in
    both tables is dead in ``_ORDER_FREE_ANY``."""
    assert not set(_frame._ORDER_FREE_ONLY_WHEN) & _frame._ORDER_FREE_ANY


# --- rheon.gram ------------------------------------------------------------


def test_ridge_solves_keep_a_singular_systems_nan_without_a_warning():
    a = np.array([[1.0, 1.0], [1.0, 1.0]])
    b = np.array([1.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = gram._ridge_solves(np, a, b, np.array([0.0, 1e-3]))
    assert np.isnan(out[0]).all()
    assert np.isfinite(out[1]).all()


def _small_gram(weight: float = 1.0) -> gram.Gram:
    rng = np.random.default_rng(1)
    n = 3
    x = rng.normal(size=n)
    df = pl.DataFrame({"x": x, "y": 1.0 + 0.5 * x + rng.normal(size=n), "w": [weight] * n})
    bank = rp.ModelBank(
        [rheon.spec.ewridge("m", targets=["y"], features=["x"], weight="w", half_life=math.inf)]
    )
    bank.fit(df)
    g = bank.gram("m")
    return g if isinstance(g, dict) else g[0]


def _scaled(g: gram.Gram, factor: float) -> gram.Gram:
    """The same rows, every weight times ``factor``: the Kish sizes do not move."""
    out = copy.deepcopy(g)
    out["weight_sum"] = float(g["weight_sum"]) * factor
    out["target_weights"] = np.asarray(g["target_weights"], dtype=float) * factor
    return out


@pytest.mark.parametrize("factor", [1e-170, 5e-199, 1e160])
def test_merge_pools_kish_sizes_at_any_scale(factor: float):
    """Kish's size does not move when every weight is scaled, so two parts of
    three rows each pool to six at any scale; ``w**2`` under- or overflowed."""
    g = _small_gram()
    whole = gram.merge([g, g])
    tiny = gram.merge([_scaled(g, factor), _scaled(g, factor)])
    assert tiny["n_kish"] == pytest.approx(whole["n_kish"], rel=1e-12)
    np.testing.assert_allclose(tiny["target_n_kish"], whole["target_n_kish"], rtol=1e-12)


def test_merge_carries_an_unknown_target_count_as_unknown():
    """A part with weight on a target whose count is NaN makes the pooled
    count NaN, not a count read as if that part held one row of infinite
    weight (10201 from 1000 and 10)."""
    a, b = _small_gram(1000.0), _small_gram(10.0)
    a["target_n_kish"] = np.array([np.nan])
    assert np.isnan(gram.merge([a, b])["target_n_kish"]).all()
    assert np.isnan(gram.merge([b, a])["target_n_kish"]).all()


def test_merge_at_ordinary_weights_is_unchanged():
    """The pooled sizes at ordinary weights are the plain formula's, to the
    bit: ``W**2 / sum(W_i**2 / n_i)``."""
    a, b = _small_gram(2.0), _small_gram(3.0)
    m = gram.merge([a, b])
    wa, wb = float(a["weight_sum"]), float(b["weight_sum"])
    q = wa * wa / float(a["n_kish"]) + wb * wb / float(b["n_kish"])
    assert m["n_kish"] == (wa + wb) * (wa + wb) / q
