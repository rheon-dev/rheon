"""A state that was saved loads, whatever row it was saved at.

``load`` checks a state's shape, so that a damaged file is refused and not
run. Each check was written for such a file, and some refused what a live
bank holds: a ``kalman`` smoother without the variances after a feature's
jump, an ``isotonic`` window with a late row beside its equals, a metrics
slot whose mean squared error passed the largest double. Each was met on a
few rows of a stream only, so a state saved at a chosen row (``CUTS`` in
``test_state_json_every_kind.py``) met none of them.

So here every kind runs on random streams under random settings, one row a
call, and after each row the state is saved, loaded, saved again to the same
bytes and stepped one row beside the bank that was never saved. The forms of
``FORMS``, which a draw does not make, have cases of their own. The streams
hold nulls, weights of 0, clock ties and gaps, late labels, groups that come
and go, sessions, tied values and values at the input bound; the settings are
windows, delays, caps, detectors that reset the fit and every diagnostic.
"""

from __future__ import annotations

import inspect
import random

import numpy as np
import polars as pl
import pytest

from rheon import _spec
from rheon import polars as rp
from test_label_delay import kind_frame
from test_model_registry import MINIMAL

TIER = "mixed"

N = 90

#: Settings drawn for a spec, each kept where the kind takes it beside those
#: drawn before it. The first ten place a row on the clock or in a window,
#: where a state has the most forms, and are drawn more often.
SETTINGS: list[dict[str, object]] = [
    {"weight": "w"},
    {"label_clock": "label"},
    {"embargo": 3.0},
    {"window_size": 15.0},
    {"window_size": 60.0},
    {"window_size": 6.0, "closed": "both"},
    {"window_rows": 17},
    {"group": "g"},
    {"group": "rising", "group_close": "monotone"},
    {"session": "session", "session_gap": "reset"},
    {"session": "session", "session_gap": 7.0},
    {"group": "g", "group_idle": 20.0},
    {"gap_cap": 0.5},
    {"half_life": 0.5},
    {"half_life": [5.0, 30.0]},
    {"window_size": 40.0, "max_rows_between_snapshots": 5},
    {"window_size": 40.0, "window_budget": {"thin": 0.002}},
    {"max_state_bytes": 20_000},
    {"max_held_rows": 3, "held_overflow": "null"},
    {"solve_every": 4.0},
    {"min_weight": 10.0},
    {"emit_drift": True, "drift_action": "reset", "drift_threshold": 2.0},
    {"emit_drift": True, "drift_action": "reset", "drift_kind": "adwin"},
    {"emit_drift": True, "drift_action": "reset", "drift_kind": "kswin"},
    {"smooth_lag": 3},
    {"smooth_span": 4.0},
    {"horizon_span": 4.0},
    {"conformal": 0.9},
    {"conformal": 0.9, "conformal_symmetric": False},
    {"emit_conformal_p": True, "conformal_p_window_size": 9.0},
    {"resid_quantiles": [0.05, 0.95]},
    {"emit_metrics": True},
    {"emit_zscore": True},
    {"emit_autocorr": True},
    {"emit_calibration": True},
    {"emit_breaks": True},
    {"emit_robust_se": True},
    {"emit_specification": True},
    {"emit_tails": True},
    {"emit_influence": True},
    {"emit_feature_health": True},
    {"ridge": [1e-6, 0.5]},
    {"refit_span": 9.0},
    {"huber_refit_span": 9.0},
    {"warm_span": 20.0},
    {"grace_period": 10.0},
]


#: Forms of a kind that the draws above do not make, given before them. In
#: each, 2.2.0 could save a state it then refused.
FORMS: dict[str, tuple[str, dict[str, object]]] = {
    "isotonic-late-window": (
        "isotonic",
        {"weight": "w", "label_clock": "label", "window_size": 15.0},
    ),
    "dist_fit-johnsonsu": ("dist_fit", {"family": "johnsonsu"}),
    "dist_fit-nig": ("dist_fit", {"family": "nig"}),
    "pca-ccipca": ("pca", {"method": "ccipca"}),
}


def barred(kind: str, kw: dict[str, object]) -> bool:
    """Settings left out, each for a defect of its own that is open."""
    if "window_size" not in kw:
        return False
    # `kind="window"` can save `perm_counts` with no `perm_crit`, which the
    # load refuses.
    if kind == "corrchange" and kw.get("kind") == "window":
        return True
    if "label_clock" not in kw:
        return False
    # A late row leaves `ewm_moments`' ring with its `flip` off a block,
    # refused too; and one that parts two targets' nulls grows a snapshot that
    # `window_budget` does not count until a load does. `isotonic` keeps
    # neither. A call whose first row is a label too late for the window stops
    # the diagnostics that read a prediction, of every kind.
    reads = any(k.startswith(("emit_", "conformal", "resid_quantiles")) for k in kw)
    return kind != "isotonic" or reads


def drawn(
    kind: str, rnd: random.Random, form: dict[str, object] | None = None
) -> tuple[dict, dict[str, object]]:
    """A spec of ``kind`` in ``form``, with the settings it took of those drawn."""
    builder = getattr(rp.spec, kind)
    takes = set(inspect.signature(builder).parameters) | set(
        inspect.signature(_spec._common).parameters
    )

    def built(kw: dict[str, object]) -> dict | None:
        try:
            spec = builder("m", **kw)
            rp.ModelBank([spec], threads=1)
        except (TypeError, ValueError):
            return None
        return spec

    kw: dict[str, object] = {"targets": ["y", "z"], "features": ["x0", "x1"], "half_life": 50.0}
    kw = {k: v for k, v in {**kw, **MINIMAL[kind]}.items() if v is not None}
    if built(kw) is None:
        kw["targets"] = ["y"]
    clocked = {"clock": "t", "gap_cap": 60.0}
    form = form or {}
    for more in [clocked, form, *rnd.sample(SETTINGS[:10], 4), *rnd.sample(SETTINGS, 12)]:
        both = {**kw, **more}
        if kind == "rcov":  # its group and its close are fixed
            both |= {"group": "rising", "group_close": "monotone"}
        if set(more) <= takes and not barred(kind, both) and built(both) is not None:
            kw = both
    spec = built(kw)
    assert spec is not None and set(form) <= set(kw), (kind, form, kw)
    return spec, kw


def stream(kind: str, seed: int) -> pl.DataFrame:
    """``N`` rows ``kind`` runs on. Of three seeds in a row one has values at
    the input bound and one has a few tied values."""
    rng = np.random.default_rng([912, seed])
    steps = rng.exponential(1.0, N)
    steps[rng.random(N) < 0.15] = 0.0
    steps[rng.random(N) < 0.03] = 25.0
    df = kind_frame(kind, n=N, steps=steps, seed=seed)
    late = rng.exponential(3.0, N) * (rng.random(N) < 0.8)
    df = df.with_columns(
        z=pl.col("y").shift(1),
        label=pl.col("t") + pl.Series(late),
        g=pl.Series(rng.integers(0, 3, N)),
        rising=pl.Series(np.cumsum(rng.random(N) < 0.03)),
        session=pl.Series(np.cumsum(rng.random(N) < 0.03)),
        w=pl.when(pl.Series(rng.random(N) < 0.1)).then(0.0).otherwise("w"),
    )
    numbers = [c for c in ("x0", "x1", "y", "z") if df.schema[c] == pl.Float64]
    if seed % 3 == 1:
        ends = pl.Series(rng.choice([1e100, -1e100, 1e60, 1e7, 1e-100, 0.0], N))
        df = df.with_columns(
            pl.when(pl.Series(rng.random(N) < 0.04)).then(ends).otherwise(c).alias(c)
            for c in numbers
        )
    if seed % 3 == 2:
        df = df.with_columns(pl.col(c).round(0).clip(-2, 2) + 0.0 for c in numbers)
    return df.with_columns(
        pl.when(pl.Series(rng.random(N) < p)).then(None).otherwise(c).alias(c)
        for c, p in (("y", 0.1), ("z", 0.3), ("x0", 0.05))
    )


def loads_at_every_row(spec: dict, df: pl.DataFrame, same_bytes: bool = True) -> int:
    """The rows after which ``spec``'s state was saved and loaded. A row the
    kind refuses for its value is passed over, as its refusal has tests."""
    bank = rp.ModelBank([spec], threads=1)
    loaded, saves = None, 0
    for i in range(df.height):
        try:
            out = bank.fit_predict(df[i : i + 1])
        except ValueError:
            loaded = None
            continue
        state = bank.save_bytes()
        if loaded is not None:
            again = loaded.fit_predict(df[i : i + 1])
            assert again.equals(out, null_equal=True), f"row {i} goes on otherwise"
        loaded = rp.ModelBank.load(state, specs=[spec], threads=1)
        if same_bytes:
            assert loaded.save_bytes() == state, f"row {i} saves other bytes"
        saves += 1
    return saves


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param(
            k,
            marks=()
            if k in ("ewridge", "isotonic", "kalman")
            else pytest.mark.extended(reason="a state loaded at every row, a kind each"),
        )
        for k in sorted(MINIMAL)
    ],
)
def test_every_saved_state_loads(kind: str) -> None:
    every_saved_state_loads(kind, {})


@pytest.mark.parametrize(
    "form",
    [
        pytest.param(
            f,
            marks=()
            if f == "isotonic-late-window"
            else pytest.mark.extended(reason="a state loaded at every row, a form each"),
        )
        for f in FORMS
    ],
)
def test_every_saved_state_of_a_form_loads(form: str) -> None:
    every_saved_state_loads(*FORMS[form])


def every_saved_state_loads(kind: str, form: dict[str, object]) -> None:
    saves = 0
    for seed in range(12):
        spec, kw = drawn(kind, random.Random(f"{kind} {seed}"), form)
        # A model's share of the cap is set again as it runs, so the bytes
        # name another; what it holds is the same.
        same_bytes = "max_state_bytes" not in kw
        try:
            saves += loads_at_every_row(spec, stream(kind, seed), same_bytes)
        except (AssertionError, ValueError) as e:
            raise AssertionError(f"{kind}, seed {seed}, {kw}: {e}") from e
    assert saves > 6 * N, saves
