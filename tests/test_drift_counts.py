"""The trees' and the rules' own changes on a drift, counted.

``arf_*`` replace a tree, ``hat_*`` replace a subtree by its alternate and
``amrules`` drops a rule when its error rises. Under ``emit_n_replaced``
(``emit_n_dropped`` for ``amrules``) each row carries the count in the state
as the row found it, and ``summary()`` the total since the group began.
Here, on a stream whose concept changes halfway, for each kind:

- the field is absent by default, an ``Int64`` that is never null under the
  switch, starts at 0, never falls and moves after the change;
- it is pre-target: the count at row ``i`` is ``summary()``'s total of a bank
  fed the first ``i`` rows, so a change a row's own label makes shows from
  the next row;
- it is chunk invariant, and the switch moves no other field.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

N = 3_000
FEATURES = ["x0", "x1", "x2", "x3"]
CLASSES = ["neg", "pos"]


def _frame(seed: int = 3) -> pl.DataFrame:
    """A boundary and a plane in two of four features, each reversed halfway."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (N, 4))
    after = np.arange(N) >= N // 2
    c = x[:, 0] + x[:, 1] > 0.0
    y = 3.0 * x[:, 0] - 2.0 * x[:, 1] + 0.1 * rng.standard_normal(N)
    return pl.DataFrame(
        {
            **{f: x[:, j] for j, f in enumerate(FEATURES)},
            "lab": np.where(np.where(after, ~c, c), "pos", "neg"),
            "y": np.where(after, -y + 4.0, y),
        }
    )


CLF = {"features": FEATURES, "label": "lab", "classes": CLASSES}
REG = {"features": FEATURES, "targets": ["y"]}

#: Each kind: its builder, the switch, and the field it adds.
KINDS: dict[str, tuple[Callable[..., dict], str, str]] = {
    "arf_classifier": (
        lambda **k: rp.spec.arf_classifier("m", **CLF, **k),
        "emit_n_replaced",
        "n_replaced",
    ),
    "arf_regressor": (
        lambda **k: rp.spec.arf_regressor("m", **REG, **k),
        "emit_n_replaced",
        "n_replaced_y",
    ),
    "hat_classifier": (
        lambda **k: rp.spec.hat_classifier("m", **CLF, grace_period=50.0, delta=1e-4, **k),
        "emit_n_replaced",
        "n_replaced",
    ),
    "hat_regressor": (
        lambda **k: rp.spec.hat_regressor("m", **REG, grace_period=50.0, delta=1e-4, **k),
        "emit_n_replaced",
        "n_replaced_y",
    ),
    "amrules": (
        lambda **k: rp.spec.amrules("m", **REG, n_min=50.0, **k),
        "emit_n_dropped",
        "n_dropped_y",
    ),
}


def _summary_total(bank: rp.ModelBank, field: str) -> int:
    column = "n_dropped" if field.startswith("n_dropped") else "n_replaced"
    return int(bank.summary("m")[column][0])


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_the_count_before_each_row(kind: str):
    build, switch, field = KINDS[kind]
    df = _frame()
    plain = rp.ModelBank([build()]).fit_predict(df)["m"]
    assert field not in plain.struct.fields
    bank = rp.ModelBank([build(**{switch: True})])
    out = bank.fit_predict(df)["m"]
    got = out.struct.field(field)
    assert got.dtype == pl.Int64 and got.null_count() == 0
    counts = got.to_numpy()
    assert counts[0] == 0 and (np.diff(counts) >= 0).all()
    assert counts[-1] > 0, f"{kind}: no change counted after the concept changed"
    # The switch adds its field and moves no other.
    assert out.struct.unnest().drop(field).equals(plain.struct.unnest())
    # Pre-target: row i reads the state the first i rows left.
    first = int(np.argmax(counts > 0))
    for i in sorted({first - 1, first, first + 1, N // 2, N - 1}):
        part = rp.ModelBank([build(**{switch: True})])
        part.fit(df.head(i))
        assert _summary_total(part, field) == counts[i], (kind, i)
    assert _summary_total(bank, field) >= counts[-1]
    # Chunk invariance.
    chunked = rp.ModelBank([build(**{switch: True})])
    parts = [chunked.fit_predict(c)["m"] for c in df.iter_slices(137)]
    assert pl.concat(parts).struct.field(field).equals(got)


def test_summary_counts_are_null_on_other_kinds():
    df = _frame()
    bank = rp.ModelBank([rp.spec.ewridge("m", features=FEATURES, targets=["y"], half_life=100.0)])
    bank.fit(df)
    s = bank.summary("m")
    assert s["n_replaced"].null_count() == s.height
    assert s["n_dropped"].null_count() == s.height
    assert s["n_passed_over"].null_count() == s.height
