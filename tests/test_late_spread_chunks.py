"""A label that comes too late for the window is scored whatever the chunks.

Under ``label_clock`` with a ``window_size``, a row whose label comes once
the row is ``window_size`` old is never learned, but the prediction it was
served is still scored: its residual goes into the spread that ``zscore``
and ``sigma`` read. After a gap in the clock several such labels come at one
row, and that row may be the first of its chunk. Fed whole or in chunks of
any size, a stream gives the same outputs and is saved as the same bytes.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp
from test_times_contract import LABEL_CLOCK_AS, NO_LABEL_CLOCK, WINDOWED, frame, windowed

TIER = "mixed"

N = 150
WINDOW = 10.0
ESSENTIAL = ("ewridge", "isotonic")
#: The windowed kinds that take ``label_clock`` and serve ``zscore``.
SERVES = ("ewridge", "expectile", "isotonic", "krls", "lasso")
#: Those of them with coefficients, written by default at a chunk's last row.
REPORTS_COEF = ("ewridge", "expectile", "lasso")
#: Those that take both and serve none, having no residual of a target.
SERVES_NONE = (
    "corrchange", "ddsketch", "dependence", "ew_class", "ew_cov", "ewm_moments", "marginal",
)  # fmt: skip


def spec(kind: str, **more) -> dict:
    s = windowed(kind, WINDOW)
    s = {**s, "model": {**s["model"], **LABEL_CLOCK_AS.get(kind, {})}}
    return {**s, "gap_cap": 50.0, "label_clock": "lt", "weight": "w", **more}


def stream(seed: int, step: float = 1.0) -> pl.DataFrame:
    """Rows ``step`` apart and three gaps past the window, labels up to 9 late (all
    inside the window but for the gaps), a weight of 0 on every eleventh row,
    and two groups."""
    r = np.random.default_rng(seed)
    t = np.cumsum(np.where(np.isin(np.arange(N), (40, 77, 110)), 13.0, step))
    return (
        frame("ewridge")
        .head(N)
        .with_columns(
            t=t,
            lt=t + np.floor(r.random(N) * 10.0),
            w=(np.arange(N) % 11 != 5).astype(float),
            g=pl.Series(["ab"[int(v)] for v in r.integers(0, 2, N)]),
        )
    )


def run(s: dict, df: pl.DataFrame, cuts: list[int]) -> tuple[pl.DataFrame, bytes, int]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank = rp.ModelBank([s], threads=1)
        out = [
            bank.fit_predict(df[a:b]).select("m").unnest("m")
            for a, b in zip(cuts, cuts[1:], strict=False)
        ]
    late = int(bank.summary()["labels_outside_window"].sum())
    return pl.concat(out), bank.save_bytes(), late


def test_the_kinds_are_the_windowed_ones_that_take_a_label_clock():
    """``SERVES`` and ``SERVES_NONE`` are all of them, each as it says."""
    takes = {k for k in WINDOWED if k not in NO_LABEL_CLOCK or k in LABEL_CLOCK_AS}
    assert takes == {*SERVES, *SERVES_NONE}
    for kind in SERVES:
        rp.ModelBank([spec(kind, emit_zscore=True)])
    for kind in SERVES_NONE:
        with pytest.raises(ValueError, match="zscore"):
            rp.ModelBank([spec(kind, emit_zscore=True)])


@pytest.mark.parametrize("grouped", [False, True], ids=["one", "groups"])
@pytest.mark.parametrize("floor", [None, 2.5], ids=["no-floor", "floor"])
@pytest.mark.parametrize(
    "kind",
    [
        k
        if k in ESSENTIAL
        else pytest.param(k, marks=pytest.mark.extended(reason="beyond two kinds"))
        for k in SERVES
    ],
)
def test_a_label_too_late_for_the_window_is_scored_in_any_chunks(kind, floor, grouped):
    s = spec(kind, emit_zscore=True, emit_sigma=True)
    if kind in REPORTS_COEF:
        s["coef_every"] = 0
    if kind == "ewridge":
        # Its noise gate withholds every row of so short a window.
        s["max_error_inflation"] = float("inf")
    if floor is not None:
        s["min_weight"] = floor
    if grouped:
        s["group"] = "g"
    r = np.random.default_rng(978)
    for seed in (1, 2):
        # As many rows of a group in a window as of the one stream.
        df = stream(seed, 0.5 if grouped else 1.0)
        whole, saved, late = run(s, df, [0, N])
        assert late > 0, "no label came too late for the window"
        zscores = [f for f in whole.columns if f.startswith("zscore_")]
        assert zscores
        assert all(whole[f].is_not_null().any() for f in zscores)
        random = [0, *sorted(r.choice(np.arange(1, N), 40, replace=False).tolist()), N]
        for name, cuts in (
            ("1", list(range(N + 1))),
            ("7", [*range(0, N, 7), N]),
            ("random", random),
        ):
            out, state, _ = run(s, df, cuts)
            apart = [f for f in whole.columns if not whole[f].equals(out[f], null_equal=True)]
            assert apart == [], f"seed {seed}, chunks of {name}"
            assert state == saved, f"seed {seed}, chunks of {name}: the saved states differ"


#: The diagnostics that read the served prediction of a row whose label came
#: too late for the window.
DIAGNOSTICS = {
    "conformal": {"conformal": 0.9},
    "conformal_p": {"conformal": 0.9, "emit_conformal_p": True},
    "metrics": {"emit_metrics": True},
    "autocorr": {"emit_autocorr": True},
    "calibration": {"emit_calibration": True},
    "breaks": {"emit_breaks": True},
    "tails": {"emit_tails": True},
}


@pytest.mark.parametrize("size", [1, 7])
@pytest.mark.parametrize("name", DIAGNOSTICS)
def test_every_diagnostic_reads_a_label_too_late_in_any_chunks(name, size):
    """A row a clock unit, one gap of 13 and every label 2 late, so the first
    row after the gap releases two rows too old for the window."""
    n = 60
    r = np.random.default_rng(3)
    t = np.arange(n) + np.where(np.arange(n) >= 30, 13.0, 0.0)
    x = r.normal(size=n)
    df = pl.DataFrame({"t": t, "lt": t + 2.0, "x": x, "y": 2.0 * x + r.normal(size=n)})
    s = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x"],
        clock="t",
        label_clock="lt",
        window_size=WINDOW,
        half_life=20.0,
        gap_cap=50.0,
        coef_every=0,
        **DIAGNOSTICS[name],
    )
    whole, saved, late = run(s, df, [0, n])
    assert late == 2
    out, state, _ = run(s, df, [*range(0, n, size), n])
    assert [f for f in whole.columns if not whole[f].equals(out[f], null_equal=True)] == []
    assert state == saved
