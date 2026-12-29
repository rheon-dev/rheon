"""``check()``'s ``dominant_value``: one value that holds most of a column's
spread, read from the count, mean, spread and range every bank keeps.

Each threshold is tested from both sides, and the false-alarm rate on clean
columns is counted. ``test_second_opinion_dominant.py`` holds the statistic
to statsmodels.
"""

from __future__ import annotations

import math
import re
import warnings

import numpy as np
import polars as pl
import pytest
from scipy import stats

from rheon import polars as rp

TIER = "essential"

LEVEL = float(stats.norm.sf(5.0))


def _spec(features=("x",), **kwargs):
    kwargs.setdefault("half_life", float("inf"))
    kwargs.setdefault("targets", ["y"])
    return rp.spec.ewridge("m", features=list(features), **kwargs)


def _frame(x, **columns) -> pl.DataFrame:
    n = len(x)
    y = np.random.default_rng(99).standard_normal(n)
    return pl.DataFrame({"x": x, "y": y, **columns})


def _findings(df: pl.DataFrame, *specs) -> pl.DataFrame:
    bank = rp.ModelBank(list(specs) or [_spec()])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank.fit_predict(df)
    return bank.check()


def _dominant(df: pl.DataFrame, *specs, column: str | None = "x") -> list[dict]:
    found = _findings(df, *specs).filter(code="dominant_value")
    if column is not None:
        found = found.filter(column=column)
    return found.to_dicts()


def _columns_of(groups: np.ndarray, spec_features=("x",)) -> list[dict]:
    """The finding on each of ``len(groups)`` columns, one group each."""
    n_groups, rows = groups.shape
    df = _frame(groups.ravel(), g=np.repeat(np.arange(n_groups), rows))
    return _dominant(df, _spec(spec_features, group="g"))


def _far(others: np.ndarray, share: float) -> float:
    """The value that, added to ``others``, holds ``share`` of the squared
    deviation from the mean: ``R = z^2 (n-1)/n / (S + z^2 (n-1)/n)`` for a
    value ``z`` from the others' mean, ``S`` their squared deviations."""
    n = len(others) + 1
    spread = float(((others - others.mean()) ** 2).sum())
    return float(others.mean()) + math.sqrt(share / (1 - share) * spread * n / (n - 1))


def _share_at(n: int, t: float) -> float:
    return t * t / (n - 2 + t * t)


def _filter(message: str) -> pl.Expr:
    said = re.search(r"filter the input on (.*?)(?: to find the row|\. If)", message)
    assert said, message
    return eval(said[1], {"pl": pl})


# -- where it is said --------------------------------------------------------


@pytest.mark.parametrize("row", [0, 1, 2, 199])
def test_a_wild_value_is_found_whatever_row_it_came_on(row):
    x = np.random.default_rng(0).standard_normal(200)
    x[row] = 1e6
    df = _frame(x)
    [found] = _dominant(df)
    assert found["severity"] == "warning"
    assert found["threshold"] == 0.9
    assert found["value"] > 0.9999
    message = found["message"]
    assert "feature 'x' took the value 1000000.0 once in the stream" in message
    assert "about 1.0" in message and "e+06 of the other values'" in message
    assert "holds over 99.99% of the column's squared deviation" in message
    assert "the model has learned from it." in message
    assert "rp.spec.audit" in message
    assert message.endswith("DATA-QUALITY.md#dominant_value")
    assert df.filter(_filter(message)).height == 1


@pytest.mark.parametrize(
    ("share", "severity"),
    [(0.49, None), (0.51, "info"), (0.89, "info"), (0.91, "warning")],
)
def test_the_share_is_said_over_a_half_and_is_a_warning_from_nine_tenths(share, severity):
    others = np.random.default_rng(1).standard_normal(399)
    found = _dominant(_frame(np.append(others, _far(others, share))))
    assert [f["severity"] for f in found] == ([severity] if severity else [])
    if found:
        assert found[0]["value"] == pytest.approx(share, abs=1e-9)
        assert found[0]["threshold"] == (0.9 if severity == "warning" else 0.5)
        assert f"holds {share:.1%} of the column's" in found[0]["message"]


@pytest.mark.parametrize("n", [5, 8, 12])
def test_the_value_is_said_only_past_the_level_a_column_of_normal_data_reaches(n):
    # The Bonferroni p of the farthest of n values, on both sides of the level.
    t = float(stats.t.isf(LEVEL / (2 * n), n - 2))
    others = np.random.default_rng(2).standard_normal(n - 1)
    for factor, said in [(0.98, False), (1.02, True)]:
        share = _share_at(n, factor * t)
        assert share > 0.5
        found = _dominant(_frame(np.append(others, _far(others, share))))
        assert bool(found) is said, (n, factor, found)


def test_two_values_and_three_rows():
    others = np.array([0.0, 0.3])
    assert _dominant(_frame(np.array([0.0, 1e9]))) == []
    # One degree of freedom: p under the level wants t over 6.7e6.
    assert _dominant(_frame(np.append(others, 1e5))) == []
    [found] = _dominant(_frame(np.append(others, 1e9)))
    assert found["severity"] == "warning"


def test_a_column_of_two_values_is_reported_only_when_one_of_them_came_once():
    for n, rare in [(4, 2), (7, 2), (7, 3), (50, 2), (50, 25), (1000, 2)]:
        x = np.zeros(n)
        x[:rare] = 1.0
        assert _dominant(_frame(x)) == [], (n, rare)
    for n in (4, 7, 50):
        x = np.zeros(n)
        x[1] = 1.0
        [found] = _dominant(_frame(x))
        assert found["severity"] == "info"
        assert found["value"] == pytest.approx(1.0, abs=1e-12)
        assert (
            f"feature 'x' took one value (0.0) on every one of its {n} usable values "
            "in the stream but one, as near as its running moments tell. That one "
            "is 1.0"
        ) in found["message"]
        assert "An indicator seen once reads the same" in found["message"]


@pytest.mark.parametrize(
    ("level", "step"),
    [
        (0.0, 1.0),
        (5.0, 1e6),
        (-3.0, -7.0),
        (1e6, 1.0),
        (1e9, 1e3),
        (-1e3, 1e-3),
        (0.1, 1e12),
        (1e-9, 1e-12),
    ],
)
def test_one_value_but_one_is_told_apart_at_any_level_and_size(level, step):
    rng = np.random.default_rng(3)
    for n in (3, 4, 17, 1000):
        for row in {0, 1, n - 1, int(rng.integers(n))}:
            x = np.full(n, level)
            x[row] = level + step
            found = _dominant(_frame(x))
            assert [f["severity"] for f in found] == ["info"], (n, row, found)
            assert "but one" in found[0]["message"], (n, row)


def test_a_level_far_above_the_range_hides_the_line_from_three_rows_only():
    # 1e9 above a range of 1e-3 is 1e12 ranges: the mean is rounded by more
    # than the others' spread could be, so "one value but one" is not claimed,
    # and three rows' one degree of freedom cannot tell the share from
    # rounding. A thousand rows can.
    for n, said in [(3, []), (1000, ["warning"])]:
        x = np.full(n, 1e9)
        x[1] = 1e9 + 1e-3
        found = _dominant(_frame(x))
        assert [f["severity"] for f in found] == said, (n, found)
        assert not any("but one" in f["message"] for f in found)


def test_others_that_differ_are_not_read_as_one_value_however_far_the_one_is():
    # 1e9 of the others' standard deviations among 4 values: their share of
    # the squared deviation is under a double's rounding of it, and only the
    # mean still tells them apart.
    rng = np.random.default_rng(4)
    groups = rng.standard_normal((500, 4))
    groups[np.arange(500), rng.integers(4, size=500)] = 1e9
    found = _columns_of(groups)
    assert len(found) == 500
    assert all(f["severity"] == "warning" for f in found)
    assert not any("but one" in f["message"] for f in found)


@pytest.mark.parametrize(
    "placeholder",
    [2.0**53, 9.223372036854775807e18, -9.223372036854775808e18, 3.4028235e38, 1e99],
)
def test_a_placeholder_past_2_to_the_53_is_never_read_as_an_indicator(placeholder):
    # Beside it the others' whole spread is under the mean's rounding, so
    # nothing tells them apart from one value: the finding says the other
    # thing, which is true either way.
    rng = np.random.default_rng(5)
    for others in (rng.standard_normal(999), rng.poisson(3, 999).astype(float)):
        [found] = _dominant(_frame(np.append(others, placeholder)))
        assert found["severity"] == "warning"
        assert "but one" not in found["message"]
        assert "over 99.99%" in found["message"]


def test_a_high_level_does_not_hide_the_others_spread():
    # Nanosecond stamps a second apart, and a 0 for a missing one: at 1.7e18
    # the mean is rounded by more than the whole column's range times
    # sqrt(eps), so one value but one is not claimed.
    stamps = 1.7e18 + 1e9 * np.arange(1000.0)
    x = stamps.copy()
    x[10] = 0.0
    [found] = _dominant(_frame(x))
    assert found["severity"] == "warning"
    assert "but one" not in found["message"]


def test_the_distance_given_is_never_larger_than_the_truth():
    rng = np.random.default_rng(6)
    for true_z in (1e3, 1e6, 3e7, 1e8, 1e9, 1e12):
        for n in (4, 30, 1000):
            others = rng.standard_normal(n - 1)
            value = others.mean() + true_z * others.std(ddof=1)
            found = _dominant(_frame(np.append(others, value)))
            # 1,000 standard deviations among 4 values is under the level.
            t = true_z * math.sqrt((n - 1) / n)
            assert len(found) == (n * 2 * stats.t.sf(t, n - 2) < LEVEL), (true_z, n)
            if not found:
                continue
            [found] = found
            said = re.search(r"(about|over) ([\d.e+]+) of the other", found["message"])
            assert said, found["message"]
            figure = float(said[2])
            if said[1] == "about":
                assert true_z <= 1e8, (true_z, n)
                assert figure == pytest.approx(true_z, rel=0.02), (true_z, n)
            else:
                assert 1e6 <= figure <= true_z, (true_z, n, figure)


# -- what stays quiet ----------------------------------------------------------


def _garch(rng, groups: int, rows: int) -> np.ndarray:
    out = np.empty((groups, rows))
    variance = np.ones(groups)
    for i in range(rows):
        out[:, i] = np.sqrt(variance) * rng.standard_normal(groups)
        variance = 0.05 + 0.1 * out[:, i] ** 2 + 0.85 * variance
    return out


@pytest.mark.parametrize("rows", [3, 4, 5, 10, 30, 100])
def test_normal_columns_raise_nothing(rows):
    # The level is 2.87e-7 a column: under 1 in 1000 runs of this would find
    # one in 2000 columns.
    groups = np.random.default_rng(rows).standard_normal((2000, rows))
    assert _columns_of(groups) == []


def test_clean_counts_volatility_and_indicators_raise_nothing():
    rng = np.random.default_rng(7)
    for rows in (10, 30, 100):
        assert _columns_of(rng.poisson(5.0, (2000, rows)).astype(float)) == []
        assert _columns_of(_garch(rng, 2000, rows)) == []
    # Indicators seen at least twice: seen once is the finding's `info` line.
    indicators = (rng.random((2000, 100)) < 0.1).astype(float)
    indicators = indicators[indicators.sum(axis=1) >= 2]
    assert len(indicators) > 1900
    assert _columns_of(indicators) == []


def test_several_far_values_a_shift_and_a_sentinel_go_unreported():
    # What one farthest value cannot show, as the message says.
    rng = np.random.default_rng(8)
    two = rng.standard_normal(500)
    two[[1, 2]] = 1000.0
    shift = rng.standard_normal(500)
    shift[250:] += 1000.0
    sentinel = rng.standard_normal(500)
    sentinel[::20] = -999999.0
    for x in (two, shift, sentinel):
        assert _dominant(_frame(x)) == []


def test_a_constant_column_is_the_constant_findings():
    df = _frame(np.full(50, 5.0))
    found = _findings(df)
    assert "constant" in found["code"].to_list()
    assert "dominant_value" not in found["code"].to_list()


# -- one value but one, beside the spec's other groups --------------------------


def _by_group(columns: dict[str, list[float]], *specs, **kwargs) -> pl.DataFrame:
    """The ``dominant_value`` findings on ``x``, one group each column."""
    x = np.concatenate([np.asarray(c, dtype=float) for c in columns.values()])
    g = [name for name, c in columns.items() for _ in c]
    bank = rp.ModelBank(list(specs) or [_spec(group="g")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank.fit_predict(_frame(x, g=g))
    return bank.check(**kwargs).filter(code="dominant_value", column="x")


def _said(columns: dict[str, list[float]]) -> list[str]:
    return sorted(_by_group(columns)["group"].to_list())


VARYING = [1.0, 2.0, 4.0, 7.0, 3.0, 5.0]


def test_a_value_the_other_groups_take_is_ordinary():
    # [2, 2, 5] is one value but one by chance: 5 lies in another group's range.
    assert _said({"small": [2.0, 2.0, 5.0], "other": VARYING}) == []
    # The range is inclusive, and a value past it is said.
    assert _said({"small": [2.0, 2.0, 7.0], "other": VARYING}) == []
    assert _said({"small": [2.0, 2.0, 1.0], "other": VARYING}) == []
    assert _said({"small": [2.0, 2.0, 7.5], "other": VARYING}) == ["small"]
    assert _said({"small": [2.0, 2.0, 0.5], "other": VARYING}) == ["small"]
    # An indicator seen once, beside groups that show it twice.
    once = [0.0] * 5 + [1.0]
    assert _said({"once": once, "often": [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]}) == []


def test_a_glitch_in_an_otherwise_constant_group_is_said():
    glitch = [5.0] * 6 + [1e6]
    assert _said({"glitch": glitch, "other": VARYING}) == ["glitch"]
    # A group held by a wilder value does not stretch the range over it: it is
    # reported itself, and shows nothing ordinary.
    wild = list(np.random.default_rng(20).standard_normal(200)) + [1e7]
    assert _said({"glitch": glitch, "wild": wild, "other": VARYING}) == ["glitch", "wild"]


def test_a_placeholder_once_in_several_constant_groups_is_said_in_each():
    columns = {name: [3.0] * 8 + [-999999.0] for name in ("a", "b", "c")}
    columns["d"] = VARYING
    assert _said(columns) == ["a", "b", "c"]
    # Twice in one group, among values that vary, it is in that group's range,
    # and the others go quiet: an `audit` spec's `sentinel` is for that.
    columns["e"] = [*VARYING, -999999.0, -999999.0]
    assert _said(columns) == []


def test_a_group_with_no_varying_group_beside_it_is_said():
    # Constant groups, groups of one value but one, and groups of one or two
    # rows show nothing ordinary.
    assert _said({"a": [1.0, 1.0, 9.0], "b": [4.0] * 5, "c": [2.0, 2.0, 8.0]}) == ["a", "c"]
    assert _said({"a": [1.0, 1.0, 9.0], "b": [0.0, 20.0], "c": [30.0]}) == ["a"]


def test_a_glitch_inside_other_groups_range_goes_quiet():
    # A tick size held per group, and one row of it wrong: it reads as a value
    # the column takes elsewhere, where a group varies over it.
    ticks = {"cheap": [0.01] * 6, "dear": [0.25] * 5 + [1.0]}
    assert _said(ticks) == ["dear"]
    assert _said({**ticks, "mixed": [0.01, 0.05, 0.25, 1.0, 5.0]}) == []


def test_the_answer_for_a_group_does_not_depend_on_the_filter():
    columns = {"small": [2.0, 2.0, 5.0], "apart": [2.0, 2.0, 50.0], "other": VARYING}
    assert _said(columns) == ["apart"]
    for name in columns:
        asked = _by_group(columns, group=name)["group"].to_list()
        assert asked == (["apart"] if name == "apart" else []), name


def test_an_audits_groups_are_read_the_same_way():
    # An audit's own column, where `heavy_tails` did not fire: said alone, and
    # quiet beside a group that takes the value.
    audit = rp.spec.audit("a", columns=["x", "y"], group="g")
    small = {"small": [2.0, 2.0, 5.0]}
    assert _by_group(small, audit)["group"].to_list() == ["small"]
    assert _by_group({**small, "other": VARYING}, audit).height == 0


def test_counts_in_many_small_groups_raise_nothing():
    rng = np.random.default_rng(21)
    for rows in (3, 4, 5, 10):
        assert _columns_of(rng.poisson(5.0, (2000, rows)).astype(float)) == [], rows


# -- which columns, and what the message says of them --------------------------


def test_a_value_on_a_row_of_weight_zero_is_reported_and_the_learning_said():
    x = np.random.default_rng(9).standard_normal(200)
    x[7] = 1e4
    w = np.ones(200)
    w[7] = 0.0
    [found] = _dominant(_frame(x, w=w), _spec(weight="w"))
    assert (
        "1 of the 200 rows fed taught nothing (skipped, of weight 0 or with no target), "
        "and unless its row is one of those, the model has learned from it."
    ) in found["message"]


def test_weights_and_bounds_are_not_reported():
    x = np.random.default_rng(10).standard_normal(200)
    w = np.ones(200)
    w[3] = 1e6
    assert _dominant(_frame(x, w=w), _spec(weight="w"), column=None) == []


def test_nulls_and_nans_are_no_values():
    x = np.random.default_rng(11).standard_normal(200)
    x[5] = 1e5
    x[[1, 2, 3]] = np.nan
    df = _frame(x).with_columns(pl.col("x").fill_nan(None))
    [found] = _dominant(df)
    assert df.filter(_filter(found["message"])).height == 1


@pytest.mark.parametrize(
    "keys",
    [["a b'c", 'd"e'], [7, -2], [None, "z"]],
    ids=["quoted", "integer", "null"],
)
def test_the_group_is_named_and_the_filter_finds_the_one_row(keys):
    rng = np.random.default_rng(12)
    x = rng.standard_normal(200).astype(np.float32)
    x[11] = np.float32(1000000.1)
    y = rng.standard_normal(200)
    y[13] = 123456.7
    df = pl.DataFrame({"x": x, "y": y, "g": [keys[0]] * 100 + [keys[1]] * 100})
    target = rp.target("y", name="price")
    found = _findings(df, _spec(group="g", targets=[target])).filter(code="dominant_value")
    assert sorted(found["column"].to_list()) == ["price", "x"]
    for row in found.iter_rows(named=True):
        hit = df.filter(_filter(row["message"]))
        assert hit.height == 1 and hit["g"].item() == keys[0], row["message"]
        assert f"{row['column']!r} took the value" in row["message"]
        who = "the null group" if keys[0] is None else f"group {str(keys[0])!r}"
        assert f"once in {who}," in row["message"]


def test_a_target_the_spec_builds_is_looked_for_in_its_source():
    rng = np.random.default_rng(13)
    p = rng.standard_normal(200)
    p[100] = 1e5
    df = pl.DataFrame({"t": np.arange(200.0), "p": p, "x": rng.standard_normal(200)})
    ahead = rp.ops.ewm_mean("p", half_life=0.01, window_size=2.0, reverse=True).alias("ahead")
    spec = _spec(targets=[ahead], clock="t", gap_cap=5.0, embargo=2.0)
    [found] = _dominant(df, spec, column="ahead")
    assert "target 'ahead' took the value" in found["message"]
    assert (
        "To find the row, look in 'p', from which the spec's formula builds it."
        in (found["message"])
    )


def test_a_delayed_label_says_the_model_may_not_have_learned_yet():
    x = np.random.default_rng(14).standard_normal(200)
    x[199] = 1e5
    spec = _spec(clock="t", gap_cap=5.0, embargo=3.0)
    [found] = _dominant(_frame(x, t=np.arange(200.0)), spec)
    assert "the model has learned from it (or will, once its label is known)." in (found["message"])


@pytest.mark.parametrize(
    ("spec", "said"),
    [
        (_spec(), "give the spec a finite half_life, so that it fades as rows arrive"),
        (_spec(half_life=50.0), "the spec's half_life already fades it"),
        (
            _spec(clock="t", gap_cap=5.0, half_life=10.0, window_size=20.0),
            "the spec's window_size already drops its row once it is that old",
        ),
        (
            rp.spec.kalman("m", targets=["y"], features=["x"], half_life=50.0, coef_half_life=1e3),
            "the spec's half_life and coef_half_life already fade it",
        ),
        (
            rp.spec.kalman(
                "m", targets=["y"], features=["x"], half_life=float("inf"), coef_half_life=1e3
            ),
            "give the spec a finite half_life and a finite coef_half_life",
        ),
        (
            rp.spec.kalman("m", targets=["y"], features=["x"], half_life=50.0, q=[0.0, 0.01]),
            "transform the column before the bank",
        ),
    ],
    ids=["no half-life", "half-life", "window", "kalman faded", "kalman kept", "kalman q"],
)
def test_what_is_kept_says_how_the_spec_forgets(spec, said):
    x = np.random.default_rng(15).standard_normal(200)
    x[3] = 1e5
    [found] = _dominant(_frame(x, t=np.arange(200.0)), spec)
    assert f"if it is real, {said}" in found["message"], found["message"]


def test_an_audit_reports_it_once_under_heavy_tails():
    x = np.random.default_rng(16).standard_normal(200)
    x[3] = 1e5
    audit = rp.spec.audit("a", columns=["x", "y"])
    alone = _findings(_frame(x), audit).filter(column="x")
    assert alone["code"].to_list() == ["heavy_tails"]
    # A model beside it keeps its own line: it learned from the value.
    beside = _findings(_frame(x), audit, _spec()).filter(column="x")
    assert sorted(beside.select("spec", "code").rows()) == [
        ("a", "heavy_tails"),
        ("m", "dominant_value"),
    ]


def test_seqtest_and_classifier_targets_have_none_of_their_own():
    y = np.random.default_rng(17).standard_normal(200)
    y[9] = 1e8
    df = pl.DataFrame({"y": y, "x": np.random.default_rng(18).standard_normal(200)})
    assert _dominant(df, rp.spec.seqtest("s", targets=["y"]), column=None) == []
    labels = ["0"] * 100 + ["1"] * 100
    labels[3] = "2"
    spec = rp.spec.multinomial(
        "mn", label="lab", features=["x"], classes=["0", "1", "2"], half_life=float("inf")
    )
    assert _dominant(df.with_columns(lab=pl.Series(labels)), spec, column="lab") == []


def test_it_is_the_same_in_chunks_and_after_a_save(tmp_path):
    rng = np.random.default_rng(19)
    x = rng.standard_normal(300)
    x[2] = 1e6
    c = np.full(300, 5.0)
    c[7] = 9.0
    df = _frame(x, c=c, g=["a", "b"] * 150)
    spec = _spec(("x", "c"), group="g")
    whole = rp.ModelBank([spec])
    whole.fit_predict(df)
    parts = rp.ModelBank([spec])
    for start in range(0, 300, 7):
        parts.fit_predict(df.slice(start, 7))
    said = whole.check()
    assert said.filter(code="dominant_value").height == 2
    assert parts.check().equals(said)
    parts.save(tmp_path / "bank.state")
    assert rp.ModelBank.load(tmp_path / "bank.state").check().equals(said)
