"""``ModelBank.check``'s ``dominant_value`` beside statsmodels.

The finding reads a column's count, mean, spread and range, and nothing else.
statsmodels reads the rows: ``OLS(x, 1).outlier_test()`` gives every row's
externally studentized residual and its Bonferroni p, and the sum of squared
residuals of the fit without a row, over that of the fit with it, is what the
row's removal leaves of the column's squared deviation. So the finding is
held, column by column, to

- ``value``: ``R = 1 - ssr_without / ssr`` of the farthest row;
- that it is said at all: ``R > 1/2`` and the Bonferroni p under the
  one-sided normal tail at 5 (2.87e-7);
- its severity: ``warning`` from ``R = 0.9``;
- the distance in its message: ``t sqrt(n / (n - 1))``, the farthest value
  from the mean of the others in their standard deviations.

The columns are heavy-tailed, of 3 to 399 rows, at scales and levels drawn at
random, a third with a planted value up to 1e6 standard deviations out; past
that a double's squared deviations hold too few digits of the others' spread
for the two to be compared digit for digit (``test_check_dominant.py`` holds
the bound given there).
"""

from __future__ import annotations

import math
import re

import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy import stats

from rheon import polars as rp

TIER = "essential"

LEVEL = float(stats.norm.sf(5.0))


def _columns(seed: int, count: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for trial in range(count):
        n = int(rng.integers(3, 400))
        x = rng.standard_t(3, n) * rng.lognormal(0, 3) + rng.normal(0, 100)
        if trial % 3 == 0:
            x[rng.integers(n)] += 10 ** rng.uniform(0, 6) * x.std()
        out.append(x)
    return out


def _opinion(x: np.ndarray) -> tuple[float, float, float]:
    """``(R, distance, p)`` of the row farthest from the mean."""
    i = int(np.argmax(np.abs(x - x.mean())))
    fit = sm.OLS(x, np.ones(len(x))).fit()
    table = fit.outlier_test()
    t, p = abs(table[i, 0]), table[i, 2]
    without = sm.OLS(np.delete(x, i), np.ones(len(x) - 1)).fit()
    share = 1.0 - without.ssr / fit.ssr
    return float(share), float(t) * math.sqrt(len(x) / (len(x) - 1)), float(p)


def test_the_finding_is_statsmodels_outlier_test_on_the_column_alone():
    columns = _columns(3, 600)
    groups = np.repeat(np.arange(len(columns)), [len(c) for c in columns])
    df = pl.DataFrame(
        {
            "g": groups,
            "x": np.concatenate(columns),
            "y": np.random.default_rng(1).standard_normal(len(groups)),
        }
    )
    bank = rp.ModelBank(
        [rp.spec.rls("m", targets=["y"], features=["x"], group="g", half_life=float("inf"))]
    )
    bank.fit(df)
    found = {
        int(r["group"]): r
        for r in bank.check().filter(code="dominant_value", column="x").iter_rows(named=True)
    }
    said = warned = 0
    for g, x in enumerate(columns):
        share, distance, p = _opinion(x)
        # A column within rounding of a threshold could fall either way.
        assert abs(share - 0.5) > 1e-9 and abs(share - 0.9) > 1e-9
        assert abs(p / LEVEL - 1.0) > 1e-6
        expected = share > 0.5 and p < LEVEL
        assert (g in found) is expected, (g, len(x), share, p)
        if not expected:
            continue
        said += 1
        row = found[g]
        assert abs(row["value"] - share) <= 1e-9, (g, row["value"], share)
        assert row["severity"] == ("warning" if share >= 0.9 else "info"), (g, share)
        warned += share >= 0.9
        figure = re.search(r"about ([\d.e+]+) of the other values'", row["message"])
        assert figure, row["message"]
        # Four significant figures below 1e5, three past it.
        assert float(figure[1]) == _printed(float(figure[1]), distance), (g, figure[1], distance)
    # Both severities and many silent columns, so each side is exercised.
    assert said >= 100 and warned >= 50 and len(columns) - said >= 300, (said, warned)


def _printed(shown: float, distance: float) -> float:
    """``shown`` where it is ``distance`` to the digits a message prints."""
    digits = 4 if distance < 1e5 else 3
    unit = 10.0 ** (math.floor(math.log10(distance)) - digits + 1)
    return shown if abs(shown - distance) <= 0.75 * unit else distance
