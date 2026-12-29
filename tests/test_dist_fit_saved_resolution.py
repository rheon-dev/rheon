"""A `dist_fit` with a `resolution` saved by 2.3.0 goes on as 2.3.0 did.

A row's likelihood under a `resolution` is that of its cell, and the fit's
information a sum over the cells. The width of a `weibull` cell and the far
tails of an `nig` are now read another way, the same numbers with less
rounding, so a saved fit goes on within a bound and not to the bit. The
states below are 2.3.0's own, saved after 900 rows, with the numbers its
last row reads after 300 more.
"""

from __future__ import annotations

import base64
import zlib

import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

SAVED_AT = 900

# zlib's of `ModelBank.save_bytes()`, 2.3.0 on macOS arm64.
WEIBULL = (
    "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"
)
NIG = (
    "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"
)

# The last row's fields. Against them this build's differ by up to 1.3e-7 for
# the `weibull` (`c`, 4e-9 of it) and 3e-8 for the `nig` (`a`).
WEIBULL_LAST = {
    "loc_y": -40.0,
    "scale_y": 40.574266899596765,
    "c_y": 31.999285854800192,
    "pit_y": 0.3461761287003353,
    "log_score_y": -2.879511287551406,
}
NIG_LAST = {
    "loc_y": 0.0069117034071987035,
    "scale_y": 1.9968112742509547,
    "a_y": 2.3007074310407076,
    "b_y": -0.06675787184978171,
    "pit_y": 0.27461192185166244,
    "log_score_y": -2.688173956512231,
}


def _rows(heavy: bool) -> list[float]:
    """1,200 rows on a step of 0.25, by a congruential generator and the four
    operations, which every platform rounds alike: a sum of twelve uniforms,
    over a uniform where `heavy`."""
    x = 12345
    rows = []
    for _ in range(1200):
        total = 0.0
        for _ in range(12):
            x = (x * 1103515245 + 12345) % 2**31
            total += x / 2**31
        x = (x * 1103515245 + 12345) % 2**31
        z = (total - 6.0) * 1.3
        rows.append(round((z / (0.6 + x / 2**31) if heavy else z) / 0.25) * 0.25)
    return rows


@pytest.mark.parametrize(
    ("saved", "last", "heavy"), [(WEIBULL, WEIBULL_LAST, False), (NIG, NIG_LAST, True)]
)
def test_a_fit_2_3_0_saved_goes_on_within_1e_7(
    saved: str, last: dict[str, float], heavy: bool
) -> None:
    """Each parameter, the `pit` and the log score, 300 rows after the save,
    within 1e-7 of its size, or of 1 where it is smaller: about a millionth
    of a parameter's standard error."""
    bank = rp.ModelBank.load_bytes(zlib.decompress(base64.b64decode(saved)))
    out = bank.fit_predict(pl.DataFrame({"y": _rows(heavy)[SAVED_AT:]})).unnest("m")
    for name, want in last.items():
        got = out[name][-1]
        assert abs(got - want) <= 1e-7 * max(1.0, abs(want)), (name, got, want)
