"""The trees' defaults are one set on every surface.

A spec's model table reaches the Rust side the same way from a Python
builder, a TOML config read by the CLI and a raw table given as a wrapper's
base. A builder's keyword default is a promise about what leaving the key
out means, so each one is held here to what the Rust side resolves when the
key is left out of a raw table. ``hoeffding_tree_regressor``'s
``leaf_prediction`` broke it: the builder wrote ``"adaptive"`` while a table
without the key got mean leaves (the user, 2026-12-19: "Adaptive
everywhere").
"""

from __future__ import annotations

import inspect
import json
import typing

import numpy as np
import polars as pl
import pytest

from rheon import _rheon as native
from rheon import _spec
from rheon import polars as rp

TIER = "essential"

#: Each tree kind with the columns it needs.
REGRESSION = dict(targets=["y"], features=["x0", "x1"])
CLASSIFICATION = dict(features=["x0", "x1"], label="lab", classes=["a", "b"])
KINDS = {
    "hoeffding_tree_regressor": REGRESSION,
    "hat_regressor": REGRESSION,
    "arf_regressor": REGRESSION,
    "sgt_regressor": REGRESSION,
    "amf_regressor": REGRESSION,
    "amrules": REGRESSION,
    "hoeffding_tree_classifier": CLASSIFICATION,
    "hat_classifier": CLASSIFICATION,
    "arf_classifier": CLASSIFICATION,
    "sgt_classifier": CLASSIFICATION,
    "amf_classifier": CLASSIFICATION,
}
#: The keys a raw table must carry.
REQUIRED = {"type", "classes"}
#: Keyword defaults that a raw table refuses on their own: the leaf sketches'
#: size is read only beside `leaf_interval`.
DEPENDENT = {("hoeffding_tree_regressor", "leaf_max_bins")}


def _resolved(spec: dict) -> dict:
    return json.loads(native.resolved_defaults(_spec._json(spec)))


def _raw(kind: str) -> dict:
    """The builder's spec with its model table cut to the keys a table needs."""
    spec = getattr(rp.spec, kind)("m", **KINDS[kind])
    return dict(spec, model={k: v for k, v in spec["model"].items() if k in REQUIRED})


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_each_builder_default_is_what_a_table_without_the_key_gets(kind):
    """Each keyword default, written into a raw table, resolves to what the
    table resolves to without it: the Rust config's default, which the CLI
    reads too."""
    fn = getattr(rp.spec, kind)
    raw = _raw(kind)
    without = _resolved(raw)
    differ = []
    for name, p in inspect.signature(fn).parameters.items():
        if p.kind is not p.KEYWORD_ONLY or p.default is None or p.default is p.empty:
            continue
        if name in KINDS[kind] or (kind, name) in DEPENDENT:
            continue
        given = dict(raw, model={**raw["model"], name: p.default})
        if _resolved(given) != without:
            differ.append((name, p.default))
    assert not differ, f"{kind}: a builder default a table without the key does not get: {differ}"


def _choices(fn) -> dict[str, tuple]:
    """Each keyword-only parameter of ``fn`` that takes one of a set of words,
    with the words."""
    hints = typing.get_type_hints(fn)
    out = {}
    for name, p in inspect.signature(fn).parameters.items():
        if p.kind is not p.KEYWORD_ONLY:
            continue
        for t in (hints.get(name), *typing.get_args(hints.get(name))):
            if typing.get_origin(t) is typing.Literal:
                out[name] = typing.get_args(t)
    return out


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_each_word_a_builder_takes_is_what_the_table_reads(kind):
    """A word given to a builder resolves as the same word written into its
    table: a builder that leaves a word out as the default must leave out
    only the word a table without the key reads. ``leaf_prediction="mean"``
    broke it once the default moved, read as the new default."""
    fn = getattr(rp.spec, kind)
    differ = []
    for name, words in _choices(fn).items():
        if name in KINDS[kind]:
            continue
        for word in words:
            try:
                spec = fn("m", **KINDS[kind], **{name: word})
                got = _resolved(spec)
            except ValueError:
                continue
            written = dict(spec, model={**spec["model"], name: word})
            if got != _resolved(written):
                differ.append((name, word))
    assert not differ, f"{kind}: a word the builder takes that its table reads otherwise: {differ}"


def test_the_dependent_defaults_are_refused_alone():
    """``DEPENDENT`` holds only keys a table refuses without their switch."""
    for kind, name in DEPENDENT:
        raw = _raw(kind)
        default = inspect.signature(getattr(rp.spec, kind)).parameters[name].default
        with pytest.raises(ValueError, match=name):
            _resolved(dict(raw, model={**raw["model"], name: default}))


def _frame(n: int = 1_500, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x0, x1 = rng.uniform(-2.0, 2.0, (2, n))
    y = np.where(x0 > 0.0, 2.0 + x1, -1.0 - x1) + 0.1 * rng.standard_normal(n)
    return pl.DataFrame({"x0": x0, "x1": x1, "y": y})


def test_a_wrappers_raw_tree_base_gets_adaptive_leaves():
    """A wrapper's base given as a raw table without ``leaf_prediction`` fits
    the adaptive leaves, not the mean ones."""
    df = _frame()

    def pred(base: dict) -> list:
        spec = rp.spec.online_bagging_regressor("m", **REGRESSION, base=base, n_models=3)
        return rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_list()

    tree = {"type": "hoeffding_tree_regressor", "grace_period": 50.0}
    plain = pred(tree)
    assert plain == pred({**tree, "leaf_prediction": "adaptive"})
    assert plain != pred({**tree, "leaf_prediction": "mean"})
