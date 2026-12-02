"""``max_total_bytes``: what one bank, or one stream operator's run, may hold in all.

A group's own state is held to its spec's ``max_state_bytes``, but the count
of groups is the data's: a key of order ids or of days makes a group a row
or a day. So each surface whose groups the data numbers carries a total --
the bank, ``lf.rheon.fit_predict``, ``rp.stream.merge``,
``rp.stream.refresh_time`` and ``df.rheon.with_windows`` -- which, left at
its default of 1 GiB, is said in a warning and not refused (each of these
surfaces held its groups with no bound in rheon 2.0.0), and which, set, refuses
the input that would take the groups past it, naming the group.
"""

from __future__ import annotations

import polars as pl
import pytest

from rheon import polars as rp

_REFUSAL = (pl.exceptions.ComputeError, ValueError)


def _groups(n: int) -> pl.DataFrame:
    """One row a group, ``n`` groups."""
    return pl.DataFrame(
        {
            "g": [f"k{i}" for i in range(n)],
            "x": [float(i) for i in range(n)],
            "y": [2.0 * i for i in range(n)],
        }
    )


def _spec() -> dict:
    return rp.spec.ewridge("r", targets=["y"], features=["x"], half_life=50.0, group="g")


def test_lf_fit_predict_takes_max_total_bytes() -> None:
    """The query form refuses where the bank would, and runs under no bound."""
    probe = rp.ModelBank([_spec()])
    probe.fit_predict(_groups(10))
    ten = probe.total_bytes()
    lf = _groups(40).lazy()
    with pytest.raises(_REFUSAL, match="max_total_bytes"):
        lf.rheon.fit_predict([_spec()], max_total_bytes=ten * 1.5, chunk_size=10).collect()
    out = lf.rheon.fit_predict([_spec()], max_total_bytes=float("inf"), chunk_size=10).collect()
    assert out.height == 40
    with pytest.raises(_REFUSAL, match="max_total_bytes"):
        _groups(40).rheon.fit_predict([_spec()], max_total_bytes=ten * 1.5, chunk_size=10)
    with pytest.raises(_REFUSAL, match="max_total_bytes"):
        rp.fit_predict(lf, [_spec()], max_total_bytes=ten * 1.5, chunk_size=10).collect()
