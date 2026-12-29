"""``kalman`` whose coefficients forget at different half-lives, across gaps.

Over a gap ``d`` the slots' factors ``2^(d / 2h_i)`` part: an hour's and a
day's by ``2^31`` over a weekend. The step's definition is in
``reference_kalman_discount.py``, computed there in as many digits as the gap
needs; no eigensolver in doubles is an oracle here, since what one gets wrong is
the thing tested.
"""

from __future__ import annotations

import base64
import json
import zlib
from typing import Any

import numpy as np
import polars as pl
import pytest

import reference_kalman_discount as reference
from rheon import polars as rp

TIER = "essential"

NIGHT = 17.5 * 60.0
WEEKEND = 65.5 * 60.0
INF = float("inf")


def _bank(half: list[float], form: str, **extra: Any) -> rp.ModelBank:
    k = len(half)
    options: dict[str, Any] = {
        "fit_intercept": False,
        "standardize": False,
        "max_error_inflation": INF,
        "min_weight": 0.0,
        **extra,
    }
    off = int(options["fit_intercept"])
    spec = rp.spec.kalman(
        "m",
        targets=["y"],
        features=[f"x{i}" for i in range(k - off)],
        clock="t",
        half_life=INF,
        gap_cap=1e12,
        coef_half_life=half,
        covariance_form=form,  # type: ignore[arg-type]
        **options,
    )
    return rp.ModelBank([spec], threads=1)


def _covariance(bank: rp.ModelBank, k: int) -> np.ndarray:
    model = json.loads(bank.write_json())["states"][0][0][1]["models"][0]["model"]["Kalman"]
    p = np.array(model["p"][0]).reshape(k, k)
    return p if model["covariance_form"] == "covariance" else p.T @ p


def _rows(k: int, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Features correlated 0.6 with the first, and a target linear in them."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, k))
    x = z.copy()
    x[:, 1:] = 0.6 * z[:, :1] + 0.8 * z[:, 1:]
    return x, x.sum(axis=1) + 0.1 * rng.standard_normal(n)


def _frame(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({"t": t, **{f"x{i}": x[:, i] for i in range(x.shape[1])}, "y": y})


@pytest.mark.parametrize("form", ["covariance", "square_root"])
@pytest.mark.parametrize(
    "half",
    [
        [60.0, 1440.0],
        [1440.0, 60.0],
        [5.0, 1440.0],
        [30.0, 390.0],
        [100.0, 130.0, 4000.0],
        [5.0, 1440.0, 1440.0, 390.0],
        [60.0, INF, 1440.0],
    ],
)
def test_the_covariance_after_a_gap_is_its_definition(half: list[float], form: str):
    """600 one-minute rows, then a night or a weekend: a row whose features are
    all 0 leaves the covariance as the gap made it."""
    k, n = len(half), 600
    x, y = _rows(k, n + 1)
    x[n] = 0.0
    for gap in (NIGHT, WEEKEND, 20 * WEEKEND):
        t = np.arange(n + 1, dtype=float)
        t[n] = n - 1 + gap
        frame = _frame(t, x, y)
        bank = _bank(half, form)
        bank.fit_predict(frame[:n])
        before = _covariance(bank, k)
        bank.fit_predict(frame[n:])
        after = _covariance(bank, k)
        want = np.array(reference.step(before.tolist(), half, [1.0] * k, gap, 1.0))
        sd = np.sqrt(np.diag(want))
        off = np.max(np.abs(after - want) / np.outer(sd, sd))
        assert off <= 5e-15, (gap, off, np.diag(after) / np.diag(want))


@pytest.mark.parametrize("standardize", [True, False])
@pytest.mark.parametrize(
    "half", [[100.0, 100.0, 200.0], [100.0, 130.0, 4000.0], [60.0, 60.0, 1440.0]]
)
def test_past_the_gap_that_fills_every_slot_nothing_depends_on_it(
    half: list[float], standardize: bool
):
    """Where the slowest coefficient has filled to its prior, a longer gap
    changes no prediction, and at every gap the two forms give the same ones.
    The coefficients change sign across the gap, so a coefficient that had
    stopped learning would be off by its whole size for the rest of the rows."""
    n = 1000
    x, _ = _rows(2, 2 * n)
    slope = np.where(np.arange(2 * n) < n, 1.0, -1.0)
    y = slope * x.sum(axis=1) + 0.1 * np.random.default_rng(1).standard_normal(2 * n)

    def predictions(form: str, gap: float) -> np.ndarray:
        t = np.arange(2 * n, dtype=float)
        t[n:] += gap
        bank = _bank(half, form, fit_intercept=True, standardize=standardize)
        return bank.fit_predict(_frame(t, x, y)).unnest("m")["pred_y"].to_numpy()[n:]

    filled = predictions("covariance", 1e8)
    for halves in (17.5, 48.0, 65.5, 110.0, 150.0, 200.0, 300.0, 460.0, 1000.0, 3000.0):
        gap = halves * min(half)
        dense, root = predictions("covariance", gap), predictions("square_root", gap)
        assert np.max(np.abs(dense - root)) <= 1e-11, halves
        # The slowest's variance has grown from above 1e-4 to past the cap.
        if gap > 20 * max(half):
            assert np.max(np.abs(dense - filled)) <= 1e-11, halves
            # Both slopes have turned within a tenth of the rows.
            assert np.sqrt(np.mean((dense - y[n:])[100:] ** 2)) <= 0.12, halves


@pytest.mark.parametrize("form", ["covariance", "square_root"])
def test_a_gap_is_the_same_in_any_chunks_and_across_a_save(form: str):
    n = 400
    x, y = _rows(3, n)
    step = np.ones(n)
    step[::60] = NIGHT
    step[::150] = WEEKEND
    frame = _frame(np.cumsum(step), x, y)
    half = [390.0, 5.0, 1440.0, 60.0]

    def bank() -> rp.ModelBank:
        return _bank(half, form, fit_intercept=True, standardize=True, coef_every=0)

    whole = bank().fit_predict(frame)
    by_row = bank()
    assert pl.concat([by_row.fit_predict(frame[i : i + 1]) for i in range(n)]).equals(whole)
    # Saved with the gap still to come, at rows 180 and 300.
    held, parts = bank(), []
    for lo, hi in ((0, 180), (180, 300), (300, n)):
        parts.append(held.fit_predict(frame[lo:hi]))
        held = rp.ModelBank.load_bytes(held.save_bytes())
    assert pl.concat(parts).equals(whole)


#: A bank of `_bank([5, 1440], "covariance")` saved by the released 2.3.0 after the
#: first 200 rows of the test below.
SAVED_BY_2_3_0 = """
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
fWjy8CwNvBt3v/vX8kX0m0/e+1/tijoJ
"""


def test_a_state_2_3_0_saved_goes_on():
    """Over ordinary steps and gaps of 40 the state goes on as 2.3.0 itself did,
    whose predictions these are; over a weekend, where 2.3.0 lost the slow
    coefficient's variance, by the definition."""
    half, n = [5.0, 1440.0], 400
    raw = zlib.decompress(base64.b64decode(SAVED_BY_2_3_0))
    x, y = _rows(2, n)
    step = np.ones(n)
    step[::20] = 40.0
    frame = _frame(np.cumsum(step), x, y)
    out = rp.ModelBank.load_bytes(raw).fit_predict(frame[200:]).unnest("m")["pred_y"]
    at_2_3_0 = {
        0: -0.12245092308025413,
        1: -0.5964912562178231,
        20: 2.040057692652765,
        60: -0.049810423957940664,
        120: -0.6261914555708097,
        199: -1.9982052614413353,
    }
    for row, want in at_2_3_0.items():
        assert out[row] == pytest.approx(want, rel=0, abs=1e-13), row

    bank = rp.ModelBank.load_bytes(raw)
    before = _covariance(bank, 2)
    x[200] = 0.0
    step[200] = WEEKEND
    bank.fit_predict(_frame(np.cumsum(step), x, y)[200:201])
    want = np.array(reference.step(before.tolist(), half, [1.0, 1.0], WEEKEND, 1.0))
    sd = np.sqrt(np.diag(want))
    assert np.max(np.abs(_covariance(bank, 2) - want) / np.outer(sd, sd)) <= 5e-15
