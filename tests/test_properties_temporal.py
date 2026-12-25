"""Property tests for durations and temporal clocks (docs/PLAN.md task 88).

``test_properties.py`` generates adversarial streams on a numeric clock. This
file does the same for what task 88 added: a clock parameter written as a
duration, and a ``Datetime``, ``Date`` or ``Duration`` column as the clock.
Review, not a test, found the two subtle bugs of that task, both in the
duration text: ``"1e37w"`` passed as about 218 years through an unchecked
sum, and whitespace in the text reached a grid's field names. Run against a
copy of either bug, the property that covers it fails. Each property states
what must hold for *every* input its strategy draws, and hypothesis shrinks
a failure to a small one.

Durations:

- ``format_duration`` then ``parse_duration`` is the identity on every
  length a clock can hold, and the text is written largest unit first.
- polars' own parser is an oracle for the text.
- A length past an i64 of nanoseconds is refused, and never wraps, in each
  of the three forms a duration takes.
- Whitespace around a text is trimmed from what is stored and named;
  whitespace inside it is refused.
- The three forms of one length store one text.

Temporal clocks, on every kind of temporal column:

- Chunking never changes the numbers (hard rule 3), nor does a save and
  load at any row.
- Labels held back by ``embargo`` across chunk boundaries change no
  number either.
- Gaps are taken in integer nanoseconds, so ``weight_sum`` is the exact
  recursion even centuries after the stream's first instant.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from itertools import pairwise

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from polars_version import needs_polars
from rheon import polars as rp
from rheon._rheon import format_duration, parse_duration
from test_model_registry import MINIMAL, REGRESSIONS, _build
from test_temporal_clock import START, UNIT_KEYWORD, UNIT_NS, _column, _kind, _tables
from tiers import examples

TIER = "essential"

#: The longest duration, and the latest instant, an i64 of nanoseconds holds.
MAX_NS = 2**63 - 1
YEAR_NS = 31_557_600 * 10**9

#: Every spelling of a unit the text takes: ``UNIT_NS``'s nine, whose ``µs``
#: is the micro sign (U+00B5), and the Greek mu (U+03BC) the parser also reads.
TEXT_UNITS = {**UNIT_NS, "\u03bcs": 1_000}

#: Unicode's White_Space: what Rust's ``trim`` and ``char::is_whitespace``
#: and Python's ``str.strip`` all take as whitespace. A space first, so a
#: shrunk counterexample shows one.
WHITESPACE = [
    " ",
    "\t",
    "\n",
    "\x0b",
    "\x0c",
    "\r",
    "\x85",
    "\xa0",
    "\u1680",
    *(chr(c) for c in range(0x2000, 0x200B)),
    "\u2028",
    "\u2029",
    "\u202f",
    "\u205f",
    "\u3000",
]

#: Pure functions: many examples cost little, so the essentials keep 30.
TEXT = settings(max_examples=examples(300, essential=30), deadline=None)
#: A spec per example; the essentials keep 15.
SPECS = settings(max_examples=examples(150, essential=15), deadline=None)
#: A bank fitted on a stream per example, per model; the essentials keep the
#: tier's count (``tiers.ESSENTIAL_EXAMPLES``).
STREAMS = settings(
    max_examples=examples(20),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


# --- durations ----------------------------------------------------------------


def _counts(low: int, high: int):
    """Counts from ``low`` to ``high``, spread evenly over their number of
    digits. Left to itself, hypothesis draws an integer in a wide range
    with few digits: in 300 examples up to 10**40 it drew none past 21, so
    it never reached a count of 24 to 38 digits, the ones whose product
    with a unit overflows an i128 while the count fits one (``"1e37w"``).
    Here a count has ``k`` digits, ``k`` drawn first."""

    def with_digits(k: int):
        return st.integers(low if k == 1 else max(low, 10 ** (k - 1)), min(high, 10**k - 1))

    return st.integers(len(str(low)), len(str(high))).flatmap(with_digits)


@st.composite
def fixed_texts(draw, most=MAX_NS, signs=("", "-", "+"), positive=False):
    """A duration text in fixed units and its exact length, in Python ints.

    One to six parts, each a count and a unit, in any order, repeated, with
    zero counts and leading zeros: the language polars reads, less its
    calendar units. With ``most`` the length is at most that; with
    ``most=None`` a count reaches 10**40, far past what a clock holds.
    ``positive`` makes the first count at least 1."""
    sign = draw(st.sampled_from(signs))
    units = draw(st.lists(st.sampled_from(list(TEXT_UNITS)), min_size=1, max_size=6))
    parts, total = [], 0
    for i, unit in enumerate(units):
        per = TEXT_UNITS[unit]
        high = 10**40 if most is None else (most - total) // per
        n = draw(_counts(1 if positive and i == 0 else 0, high))
        zeros = "0" * draw(st.integers(0, 2))
        parts.append(f"{zeros}{n}{unit}")
        total += n * per
    return sign + "".join(parts), -total if sign == "-" else total


@st.composite
def boundary_texts(draw):
    """A text whose length is within 2 us of the longest a clock holds, on
    either side, split over random units with the rest in nanoseconds."""
    total = MAX_NS + draw(st.integers(-2_000, 2_000))
    units = draw(st.lists(st.sampled_from(list(TEXT_UNITS)), max_size=5))
    parts, left = [], total
    for unit in units:
        n = draw(st.integers(0, left // TEXT_UNITS[unit]))
        parts.append(f"{n}{unit}")
        left -= n * TEXT_UNITS[unit]
    parts.append(f"{left}ns")
    sign = draw(st.sampled_from(["", "-", "+"]))
    return sign + "".join(parts), -total if sign == "-" else total


@st.composite
def by_parts(draw):
    """A length built from its written parts, each zero or not, so every
    pattern of present and absent units is reached."""

    def part(most):
        return draw(st.one_of(st.just(0), st.integers(1, most)))

    days = part(106_750)  # the most whole days, with any rest, below MAX_NS
    total = days
    for most, carry in [(23, 24), (59, 60), (59, 60), (999, 1000), (999, 1000), (999, 1000)]:
        total = total * carry + part(most)
    return total or 1


#: A written duration: whole counts, largest unit first, no zero parts.
CANONICAL = re.compile(
    r"(?:(\d+)d)?(?:(\d+)h)?(?:(\d+)m(?!s))?(?:(\d+)s)?(?:(\d+)ms)?(?:(\d+)us)?(?:(\d+)ns)?"
)
#: Each written part's length, and the most it can be before it carries.
PARTS = [
    (UNIT_NS["d"], 106_751),
    (UNIT_NS["h"], 23),
    (UNIT_NS["m"], 59),
    (UNIT_NS["s"], 59),
    (UNIT_NS["ms"], 999),
    (UNIT_NS["us"], 999),
    (UNIT_NS["ns"], 999),
]


def _halflife(value):
    """The text a spec stores for ``value`` given as a half-life."""
    spec = rp.spec.ewridge(
        "m", targets=["y"], features=["x0"], clock="t", gap_cap="365d", half_life=value
    )
    return spec["half_life"]


class TestDurationText:
    @TEXT
    @given(ns=st.one_of(_counts(1, MAX_NS), by_parts()))
    @example(ns=1)
    @example(ns=MAX_NS)
    @example(ns=86_400 * 10**9)
    def test_format_then_parse_is_the_identity(self, ns):
        text = format_duration(ns)
        assert parse_duration(text) == ns, text
        assert parse_duration(f"-{text}") == -ns and format_duration(-ns) == f"-{text}"
        # Written largest unit first, zero parts left out, each part below
        # the count that would carry it into the next unit.
        m = CANONICAL.fullmatch(text)
        assert m is not None and text, text
        written = [(g, per, most) for g, (per, most) in zip(m.groups(), PARTS, strict=True) if g]
        assert written, text
        for g, _, most in written:
            assert g[0] != "0" and 1 <= int(g) <= most, text
        assert sum(int(g) * per for g, per, _ in written) == ns, text

    # 1.34.0 refused `+0ns` and 1.35.1 reads it (measured 2026-10-07); the
    # floor is 1.37.0 since 2026-10-12, so it runs everywhere.
    @TEXT
    @given(case=fixed_texts())
    def test_the_text_means_what_polars_reads_it_as(self, case):
        """polars' own parser is the oracle: the offset ``dt.offset_by``
        applies to the epoch on a zone-free nanosecond clock. ``d`` and
        ``w`` are calendar units there, but a zone-free clock has no summer
        time, so they are 24 and 168 hours (the test below shows both). The
        lengths stay within an i64, past which polars itself wraps."""
        text, exact = case
        assert parse_duration(text) == exact
        assert _polars_offset(text) == exact, text

    def test_days_and_weeks_are_fixed_on_the_oracles_zone_free_clock(self):
        """Why the oracle is zone-free: across New York's spring change a
        day is 23 hours on a zoned clock, and 24 on a zone-free one."""
        start = datetime(2024, 3, 9, 12)
        for zone, day_hours in [(None, 24), ("America/New_York", 23)]:
            t = pl.Series([start]).cast(pl.Datetime("ns")).dt.replace_time_zone(zone)
            for unit, hours in [("1d", day_hours), ("1w", 6 * 24 + day_hours)]:
                gap = (t.dt.offset_by(unit) - t).dt.total_nanoseconds().item()
                assert gap == hours * UNIT_NS["h"], (zone, unit)
        assert _polars_offset("1d") == _polars_offset("24h")
        assert _polars_offset("1w") == _polars_offset("168h")

    @TEXT
    @given(case=st.one_of(fixed_texts(most=None), boundary_texts(), fixed_texts()))
    def test_a_length_past_an_i64_is_refused_by_name_and_never_wraps(self, case):
        """The unchecked sum once read ``"1e37w"`` as about 218 years. A text
        is its exact length or a refusal, never another length."""
        text, exact = case
        if abs(exact) <= MAX_NS:
            assert parse_duration(text) == exact, text
            return
        with pytest.raises(ValueError) as e:
            parse_duration(text)
        said = str(e.value)
        assert said.startswith(f'"{text}" is not a duration, since '), said
        assert "longer than 292 years, the most a clock can hold" in said or re.search(
            r"since \d+ is too large\. Give a shorter duration\.$", said
        ), said
        with pytest.raises(ValueError, match=re.escape(f'spec "m": half_life "{text}" is not')):
            _halflife(text)

    @SPECS
    @given(case=fixed_texts(signs=("", "+"), positive=True), data=st.data())
    def test_padding_is_trimmed_from_the_stored_text_and_the_field_names(self, case, data):
        text, exact = case
        lead = data.draw(st.text(WHITESPACE, max_size=3), label="lead")
        trail = data.draw(st.text(WHITESPACE, max_size=3), label="trail")
        padded = lead + text + trail
        assert parse_duration(padded) == exact
        other = format_duration(2 if exact == 1 else 1)
        # The Python side strips it ...
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            clock="t",
            gap_cap="365d",
            half_life=[padded, other],
        )
        assert spec["half_life"] == [text, other]
        assert f"pred_y@h{text}" in rp.spec.output_fields(spec)
        # ... and the Rust side, which a config or a hand-written dict reaches
        # without it, trims it too; the state keeps the trimmed text.
        bank = rp.ModelBank([{**spec, "half_life": [padded, other]}])
        assert f"pred_y@h{text}" in bank.output_fields["m"]
        assert rp.ModelBank.load_bytes(bank.save_bytes()).specs[0]["half_life"] == [text, other]

    @SPECS
    @given(case=fixed_texts(), space=st.sampled_from(WHITESPACE), data=st.data())
    def test_whitespace_inside_a_duration_is_refused(self, case, space, data):
        """Anywhere inside, a sign included: the text names a grid's fields,
        and polars refuses it too."""
        text, _ = case
        at = data.draw(st.integers(1, len(text) - 1), label="at")
        spaced = text[:at] + space + text[at:]
        with pytest.raises(ValueError, match="has a space in it"):
            parse_duration(spaced)
        with pytest.raises(ValueError, match='spec "m": half_life .*has a space in it'):
            _halflife(spaced)


@st.composite
def keyword_lengths(draw):
    """A positive length a clock holds, as counts of distinct units that both
    keyword forms name, in a random order: ``{unit: count}``."""
    units = draw(st.lists(st.sampled_from(list(UNIT_KEYWORD)), min_size=1, max_size=8, unique=True))
    parts, total = {}, 0
    for i, unit in enumerate(units):
        n = draw(_counts(1 if i == 0 else 0, (MAX_NS - total) // UNIT_NS[unit]))
        parts[unit] = n
        total += n * UNIT_NS[unit]
    return parts


class TestTheThreeForms:
    @SPECS
    @given(parts=keyword_lengths())
    def test_one_length_is_one_text_in_every_form(self, parts):
        """polars' text is kept as written; ``pl.duration`` and ``timedelta``
        are written by the formatter, so they store the canonical text, which
        the text form stores as it is too."""
        exact = sum(n * UNIT_NS[u] for u, n in parts.items())
        canonical = format_duration(exact)
        text = "".join(f"{n}{u}" for u, n in parts.items())
        assert _halflife(text) == text and parse_duration(text) == exact
        assert _halflife(canonical) == canonical
        assert _halflife(pl.duration(**{UNIT_KEYWORD[u]: n for u, n in parts.items()})) == canonical
        if not parts.get("ns"):  # a timedelta holds nothing finer than a microsecond
            td = timedelta(**{UNIT_KEYWORD[u]: n for u, n in parts.items() if u != "ns"})
            assert _halflife(td) == canonical

    # Before 1.38.0 the length wraps inside Polars, before the package can
    # see it, so there is nothing for it to refuse (measured on 1.37.0 and
    # 1.38.0, 2026-10-07).
    @needs_polars("1.38.0", "pl.duration wraps a length past an i64 inside Polars")
    @SPECS
    @given(data=st.data())
    def test_a_pl_duration_past_an_i64_is_refused_by_name_and_never_wraps(self, data):
        """``pl.duration`` holds microseconds, so it reaches a thousand times
        past what nanoseconds hold; that far is refused, as its text is."""
        unit = data.draw(st.sampled_from([u for u in UNIT_KEYWORD if u != "ns"]), label="unit")
        per_us = UNIT_NS[unit] // 1_000
        n = data.draw(_counts(MAX_NS // UNIT_NS[unit] + 1, MAX_NS // per_us), label="n")
        _assert_refused_as_too_long(pl.duration(**{UNIT_KEYWORD[unit]: n}), n * UNIT_NS[unit])

    @SPECS
    @given(data=st.data())
    def test_a_timedelta_past_an_i64_is_refused_by_name(self, data):
        unit = data.draw(st.sampled_from([u for u in UNIT_KEYWORD if u != "ns"]), label="unit")
        most = timedelta.max // timedelta(**{UNIT_KEYWORD[unit]: 1})
        n = data.draw(_counts(MAX_NS // UNIT_NS[unit] + 1, most), label="n")
        _assert_refused_as_too_long(timedelta(**{UNIT_KEYWORD[unit]: n}), n * UNIT_NS[unit])


def _polars_offset(text: str) -> int:
    """The offset polars' own parser reads ``text`` as, in nanoseconds: from
    the epoch, on a zone-free nanosecond clock. polars spells a microsecond
    ``us`` only."""
    text = text.replace("\u00b5s", "us").replace("\u03bcs", "us")
    t = pl.Series([0]).cast(pl.Datetime("ns"))
    return t.dt.offset_by(text).cast(pl.Int64).item()


def _assert_refused_as_too_long(value, exact: int) -> None:
    """``value``, ``exact`` nanoseconds long, is refused as a half-life by
    name and for its length, and never stored as some other length."""
    try:
        stored = _halflife(value)
    except ValueError as e:
        said = str(e)
        assert said.startswith('spec "m": half_life') and "292 years" in said, said
    else:
        raise AssertionError(
            f"{value!r}, {exact} ns long, was stored as {stored!r}, "
            f"which is {parse_duration(stored)} ns"
        )


# --- temporal clocks ----------------------------------------------------------

#: Zones with summer time (New York), a half-hour change (Lord Howe) and an
#: offset in quarter hours (Chatham); none of them moves an instant.
ZONES = ["UTC", "America/New_York", "Australia/Lord_Howe", "Pacific/Chatham"]


@st.composite
def clock_dtypes(draw):
    """Every kind of column a clock can be: a ``Datetime`` in each unit,
    zone-free or zoned, a ``Date``, and a ``Duration`` in each unit."""
    kind = draw(st.sampled_from(["Datetime", "Date", "Duration"]))
    if kind == "Date":
        return pl.Date
    unit = draw(st.sampled_from(["ms", "us", "ns"]))
    if kind == "Duration":
        return pl.Duration(unit)
    return pl.Datetime(unit, draw(st.one_of(st.none(), st.sampled_from(ZONES))))


def _step(dtype) -> int:
    """The smallest step the column takes, in nanoseconds."""
    return UNIT_NS["d"] if dtype == pl.Date else UNIT_NS[dtype.time_unit]


#: Where a stream starts, in nanoseconds since 1970: 1970 itself, 2024
#: (``START``), and 2**61 either side of 1970, which is 1897 and 2043. Drawn
#: across that range, an instant would sit near 1970: hypothesis draws an
#: integer with few digits.
ANCHORS = [0, START * 10**9, -(2**61), 2**61]


def _instants(step: int):
    """An instant within a thousand steps of an anchor, in whole steps."""
    anchor = st.sampled_from(ANCHORS).map(lambda a: a // step * step)
    return st.builds(lambda a, k: a + k * step, anchor, st.integers(-1_000, 1_000))


#: The models with clock parameters of their own besides the shared ones:
#: every kind the Rust side's tables list (``spec_clock_fields``, which
#: `test_temporal_clock.py` holds to the builders), so a kind that gains one
#: is drawn here the day it does -- `marginal`'s ``window_size`` was missed
#: from a list written by hand (review 2026-10-05, TB5). And `rls`, which
#: has none of its own, for the shared ``embargo`` the strategy draws for it.
CLOCK_MODELS = sorted({b for b in MINIMAL if _kind(b) in _tables()[0]} | {"rls"})


@st.composite
def clock_specs(draw, model: str, step: int, cap: int):
    """One ``model`` spec on clock ``t``, grouped by ``g``, each clock
    parameter a duration in whole steps of the column, ``gap_cap``
    ``cap`` steps, the optional ones drawn in or left out."""

    def steps(lo, hi):
        return format_duration(draw(st.integers(lo, hi)) * step)

    def maybe(key, lo, hi):
        return {key: steps(lo, hi)} if draw(st.booleans()) else {}

    kw: dict = dict(clock="t", group="g", gap_cap=format_duration(cap * step))
    if draw(st.booleans()):
        kw["weight"] = "w"
    xy = dict(targets=["y"], features=["x0", "x1"], half_life=steps(1, 30))
    if model == "ewridge":
        # A window no longer than the embargo is refused (PLAN 687), so the
        # window starts past the longest embargo drawn below.
        kw |= xy | maybe("window_size", 6, 60) | maybe("solve_every", 1, 5) | maybe("embargo", 1, 5)
        if draw(st.booleans()):
            gap = draw(
                st.one_of(
                    st.just("reset"), st.integers(1, cap).map(lambda k: format_duration(k * step))
                )
            )
            kw |= dict(session="s", session_gap=gap)
            # The slow twin is a second history, which a window would cut.
            if gap != "reset" and "window_size" not in kw and draw(st.booleans()):
                kw |= dict(session_shrink=0.5, long_half_life=steps(1, 120))
    elif model == "lasso":
        kw |= xy | dict(penalties=[0.1, 0.0], select_half_life=steps(1, 60))
        kw |= maybe("window_size", 1, 60) | maybe("solve_every", 1, 5)
    elif model == "kalman":
        kw |= xy | dict(coef_half_life=steps(1, 60)) | maybe("revert_half_life", 1, 600)
        kw["covariance_form"] = draw(st.sampled_from(["covariance", "square_root"]))
        if draw(st.booleans()):
            kw["forecast_spans"] = [steps(1, 5)]
    elif model == "holt":
        kw |= dict(targets=["y"], half_life=steps(1, 30), trend_half_life=steps(1, 60))
        if draw(st.booleans()):
            kw["forecast_spans"] = [steps(1, 5)]
    elif model == "ew_cov":
        kw |= dict(features=["x0", "x1"], half_life=steps(1, 30)) | maybe("window_size", 1, 60)
    elif model == "ew_class":
        kw |= dict(label="lab", classes=["a", "b"], precision_prior=1.0, features=["x0", "x1"])
        kw |= dict(half_life=steps(1, 30)) | maybe("window_size", 1, 60)
    elif model in ("huber", "quantile"):
        kw |= xy | maybe("solve_every", 1, 5) | ({"quantile": 0.5} if model == "quantile" else {})
        if model == "huber":
            # Task 271: the scale's own memory, and either scale.
            kw |= maybe("huber_scale_half_life", 1, 60)
            kw["huber_scale"] = draw(st.sampled_from(["mad", "rms"]))
    elif model == "sgd":
        # `sgd`'s one clock parameter is the Huber scale's memory (task 271).
        kw |= xy | dict(loss="huber", huber_scale=draw(st.sampled_from(["mad", "rms"])))
        kw |= maybe("huber_scale_half_life", 1, 60)
    elif model == "marginal":
        kw |= xy | maybe("window_size", 1, 60)
    elif model == "half_space_trees":
        # The tumbling window on the clock, or a count of rows; unsupervised,
        # and no half-life (it forgets by tumbling).
        kw |= dict(features=["x0", "x1"], n_trees=4, height=4, seed=3)
        if draw(st.booleans()):
            kw["window_size"] = steps(2, 40)
        else:
            kw["window_rows"] = draw(st.integers(2, 20))
    elif model == "audit":
        # HyperLogLog++ distinct counts, whole-stream, row-windowed, or
        # clock-windowed with either edge. `audit` refuses `weight`.
        kw.pop("weight", None)
        kw |= dict(columns=["x0", "x1"], distinct_precision=8)
        form = draw(st.sampled_from(["plain", "rows", "clock"]))
        if form == "rows":
            kw["distinct_window_rows"] = draw(st.integers(1, 30))
        elif form == "clock":
            kw["distinct_window_size"] = steps(1, 60)
            kw["closed"] = draw(st.sampled_from(["right", "both"]))
    elif model == "corrchange":
        # Task 538: the window's redraw on the clock, or a count of reports.
        kw |= dict(features=["x0", "x1"], kind="window", window_rows=4, n_perm=20)
        if draw(st.booleans()):
            kw["permute_every"] = steps(0, 6)
        else:
            kw["permute_every_rows"] = draw(st.integers(1, 4))
    elif model == "hmm":
        # Task 538: the warm-up over a span, or a count of rows.
        kw |= dict(features=["x0", "x1"], n_components=2, half_life=steps(1, 30))
        kw |= dict(covariance_type="diag", precision_prior=0.1)
        if draw(st.booleans()):
            kw["warm_span"] = steps(1, 10)
        else:
            kw["warm_rows"] = draw(st.integers(2, 8))
    elif model == "kmeans":
        # Task 538: the warm-up over a span and the cadences on the clock,
        # or their counts.
        kw |= dict(features=["x0", "x1"], n_clusters=2, half_life=steps(1, 30))
        if draw(st.booleans()):
            kw["warm_span"] = steps(1, 10)
        else:
            kw["warm_rows"] = draw(st.integers(2, 8))
        kw |= maybe("update_every", 0, 6)
        kw |= maybe("split_merge_every", 1, 20)
    elif model == "micro":
        # Task 163: the checkpoint on the clock, the learned rows, or both.
        kw |= dict(features=["x0", "x1"], eps=0.5, half_life=steps(1, 30))
        kw |= maybe("prune_every", 1, 20)
        if draw(st.booleans()):
            kw["max_rows_between_prunes"] = draw(st.integers(1, 10))
    elif model == "bocpd":
        # Task 179: the hazard on the clock, each step's chance of a break
        # applied before the row it leads into, ties and capped gaps among
        # the steps drawn; or (task 547) the per-row count, beside the
        # clock's durations.
        kw |= dict(features=["x0", "x1"], degrees_of_freedom_prior=2.0)
        if draw(st.booleans()):
            kw["hazard"] = steps(1, 60)
        else:
            kw["hazard_rows"] = draw(st.floats(1.5, 200.0))
        # Task 538: the prior's scale from a warm-up over a span, or given.
        if draw(st.booleans()):
            kw["warm_span"] = steps(1, 10)
        else:
            kw["covariance_prior"] = [1.0]
    elif model == "hawkes":
        # Task 539: the kernels as durations, the window as a span with its
        # edge, and zero-weight rows that count in no clock.
        # No forgetting beside the window: a half-life within 0.1% of a
        # kernel's is refused, and a drawn one could land there.
        kw |= dict(targets=["y"], half_life=float("inf"))
        kw["kernel_half_lives"] = [steps(1, 6), steps(7, 40)]
        kw |= maybe("window_size", 1, 60)
        if "window_size" in kw:
            kw["closed"] = draw(st.sampled_from(["right", "both"]))
    elif model == "expectile":
        # Task 501: a window of the clock, with its edge, and its zero-weight
        # rows that count in no clock; or decay with the first rows' refit
        # over rows or over a span of the clock.
        kw |= xy | dict(expectile=draw(st.sampled_from([0.2, 0.5, 0.9])))
        form = draw(st.sampled_from(["window", "refit_rows", "refit_span"]))
        if form == "window":
            kw |= dict(half_life=float("inf"), window_size=steps(1, 60))
            kw["closed"] = draw(st.sampled_from(["right", "both"]))
        elif form == "refit_span":
            kw["refit_span"] = steps(1, 30)
        else:
            kw["refit_rows"] = draw(st.integers(0, 12))
    elif model == "glm":
        # Task 538: the first rows' refit over a span of the clock, or of
        # rows, across families and canonical links on derived targets.
        fam, link, tgt = draw(
            st.sampled_from(
                [
                    ("poisson", "log", "c"),
                    ("binomial", "logit", "c_bin"),
                    ("gamma", "log", "c_pos"),
                    ("gamma", "inverse", "c_pos"),
                    ("tweedie", "log", "c"),
                    ("tweedie", "power", "c"),
                ]
            )
        )
        kw |= xy | dict(targets=[tgt], family=fam, link=link)
        if draw(st.booleans()):
            kw["refit_span"] = steps(1, 30)
        else:
            lo = 1 if link in ("inverse", "power") else 0
            kw["refit_rows"] = draw(st.integers(lo, 12))
    elif model == "realized":
        # Task 499: the measures over a window of the clock, with its edge,
        # or under a decay beside Lee and Mykland's own window of returns.
        kw |= dict(targets=["y"])
        if draw(st.booleans()):
            kw |= dict(half_life=float("inf"), window_size=steps(1, 60))
            kw["closed"] = draw(st.sampled_from(["right", "both"]))
        else:
            kw |= dict(half_life=steps(1, 30), lm_window_rows=draw(st.integers(3, 12)))
    elif model == "power_variation":
        # Task 555: the terms over a window of the clock, with its edge, or
        # under a decay.
        kw |= dict(
            targets=["y"],
            terms={
                "rv": {"powers": [2]},
                "rk": {"kernel": "bartlett", "bandwidth": 3, "flat_top": True, "scale": 2},
            },
        )
        if draw(st.booleans()):
            kw |= dict(half_life=float("inf"), window_size=steps(1, 60))
            kw["closed"] = draw(st.sampled_from(["right", "both"]))
        else:
            kw |= dict(half_life=steps(1, 30))
    elif model == "tdigest":
        # Task 544: a digest a target, no decay, no clock parameter.
        kw |= dict(targets=["y"], quantiles=[0.05, 0.25, 0.95])
    elif model == "ddsketch":
        # Task 544, part 7: a sketch a target; a decay on the clock, a
        # window over a span of the clock or of rows, or none.
        kw |= dict(targets=["y"], quantiles=[0.05, 0.25, 0.95])
        form = draw(st.sampled_from(["plain", "decayed", "rows", "clock"]))
        if form == "clock":
            kw["window_size"] = steps(1, 30)
        elif form == "rows":
            # A row window that identifies its lowest level, 0.05: at least
            # 19 rows (`ddsketch` refuses fewer, review 584 M21).
            kw["window_rows"] = draw(st.integers(19, 40))
        elif form == "decayed":
            kw["half_life"] = steps(1, 30)
    elif model == "garch":
        # Task 492: the start as a span of the clock, or of rows; no decay.
        kw |= dict(targets=["y"])
        if draw(st.booleans()):
            kw["warm_span"] = steps(1, 30)
        else:
            kw["warm_rows"] = draw(st.integers(50, 60))
    elif model == "dcc":
        # Task 493: each start a span of the clock, or of rows; a decay on
        # the clock.
        kw |= dict(targets=["y", "x0"], half_life=steps(1, 30))
        if draw(st.booleans()):
            kw["warm_span"] = steps(1, 30)
        else:
            kw["warm_rows"] = draw(st.integers(50, 60))
        if draw(st.booleans()):
            kw["margin_warm_span"] = steps(1, 30)
        else:
            kw["margin_warm_rows"] = draw(st.integers(50, 60))
    elif model == "ewm_moments":
        # Task 554: lags on the clock as durations, as-of within a drawn
        # tolerance, a row lag beside them, a window of the clock or of
        # rows, and the standard errors; zero-weight rows in no lag.
        lag = steps(1, 6)
        kw |= dict(
            features=["x0", "x1"],
            half_life=steps(1, 30),
            terms={
                "skew": {"x0": 3},
                "co": {"x0": 1, "x1": 2},
                "ac": {"x0": 1, f"x0@{lag}": 1},
                "xc": {"x1": 1, f"x0@{steps(1, 6)}": 1},
            },
            kind={"skew": "standardized", "ac": "standardized"},
            emit_se=draw(st.booleans()),
        )
        kw |= maybe("lag_tolerance", 0, 6)
        window = draw(st.sampled_from(["none", "rows", "clock"]))
        if window == "rows":
            kw["window_rows"] = draw(st.integers(1, 12))
        elif window == "clock":
            kw["window_size"] = steps(1, 60)
    elif model == "spectral":
        # Task 491: its periods as durations, optional clock window, and the
        # zero-weight rows that count in no clock.
        kw |= dict(targets=["y"], half_life=steps(1, 30), periods=[steps(2, 9), steps(10, 40)])
        kw["spacing"] = steps(1, 1)
        kw |= maybe("window_size", 4, 40)
    elif model == "ar":
        # Task 486: its lags beside the features, a window of the clock with
        # its edge, and the zero-weight rows that count in no clock. No
        # embargo: `ar` refuses one.
        kw |= xy | dict(lags=draw(st.integers(1, 3)), ridge=1e-6)
        kw |= maybe("window_size", 1, 60)
        if "window_size" in kw:
            kw["closed"] = draw(st.sampled_from(["right", "both"]))
    elif model == "isotonic":
        # Task 573: one feature, a decay on the clock, a window of the clock
        # with its edge or of rows, or both, read at the nearer end.
        kw |= dict(targets=["y"], features=["x0"], out_of_bounds="clip")
        kw["half_life"] = draw(st.sampled_from([float("inf"), steps(1, 30)]))
        window = draw(st.sampled_from(["none", "rows", "clock"]))
        if window == "rows":
            # A row window that identifies its lowest level, 0.05: at least
            # 19 rows (`ddsketch` refuses fewer, review 584 M21).
            kw["window_rows"] = draw(st.integers(19, 40))
        elif window == "clock":
            kw["window_size"] = steps(1, 60)
            kw["closed"] = draw(st.sampled_from(["right", "both"]))
    elif model in ("knn_regressor", "knn_classifier"):
        # Neighbors in a window of rows, or of the clock with its edge, each
        # weighed by its decay on the clock or not; the distance weights and
        # the metric drawn, and `knn_regressor`'s interpolant through them.
        if model == "knn_regressor":
            kw |= dict(targets=["y"], features=["x0", "x1"])
            if draw(st.booleans()):
                kw |= dict(aggregation="rbf", smoothing=draw(st.sampled_from([0.0, 1e-3])))
                kernel = draw(st.sampled_from(["thin_plate_spline", "cubic", "gaussian"]))
                kw["kernel"] = kernel
                if kernel == "gaussian":
                    kw["epsilon"] = 0.5
        else:
            kw |= dict(label="lab", classes=["a", "b"], features=["x0", "x1"])
        # An interpolant's polynomial in two features has three terms, which
        # its neighbors must identify.
        kw["n_neighbors"] = draw(st.integers(3 if "kernel" in kw else 1, 6))
        if "kernel" not in kw:
            kw["weights"] = draw(st.sampled_from(["uniform", "distance"]))
            kw["metric"] = draw(st.sampled_from(["euclidean", "manhattan"]))
        kw["half_life"] = draw(st.sampled_from([float("inf"), steps(1, 30)]))
        if draw(st.booleans()):
            kw["window_rows"] = draw(st.integers(kw["n_neighbors"], 30))
        else:
            kw["window_size"] = steps(6, 60)
            kw["closed"] = draw(st.sampled_from(["right", "both"]))
        kw |= maybe("embargo", 1, 5)
    elif model == "vector_ar":
        # Two targets' lags beside the features, a test read per row, a solve
        # cadence and a window of the clock, each as durations. No embargo:
        # `vector_ar` refuses one.
        kw |= xy | dict(
            targets=["y", "x0"], features=["x1"], lags=draw(st.integers(1, 2)), ridge=1e-6
        )
        kw |= maybe("solve_every", 1, 5)
        kw |= maybe("window_size", 1, 60)
        if "window_size" in kw:
            kw["closed"] = draw(st.sampled_from(["right", "both"]))
    elif model == "krls":
        kw |= dict(
            targets=["y"],
            features=["x0", "x1"],
            kernel=draw(st.sampled_from(["rbf", "laplacian", "poly", "linear"])),
            emit_n_atoms=draw(st.booleans()),
        )
        window = draw(st.sampled_from(["none", "rows", "clock"]))
        if window == "none":
            kw["max_atoms"] = draw(st.integers(5, 25))
            kw["half_life"] = draw(st.sampled_from([float("inf"), steps(1, 30)]))
        elif window == "rows":
            kw["half_life"] = float("inf")
            kw["window_rows"] = draw(st.integers(2, 25))
        else:
            kw["half_life"] = float("inf")
            kw["window_size"] = steps(1, 60)
            kw["closed"] = draw(st.sampled_from(["right", "both"]))
    elif model == "dependence":
        # Nonlinear dependence: decayed MI, row-windowed MI + ranks, or clock-windowed
        # MI + ranks with bin_warm_span, closed edge, and rank_every cadence.
        kw |= dict(targets=["y"], features=["x0", "x1"], bins=5)
        mode = draw(st.sampled_from(["decayed", "rows", "clock"]))
        if mode == "decayed":
            kw["measures"] = ["mi"]
            kw["half_life"] = steps(1, 30)
            if draw(st.booleans()):
                kw["bin_warm_span"] = steps(1, 10)
            else:
                kw["bin_warm_rows"] = draw(st.integers(2, 8))
        elif mode == "rows":
            kw["measures"] = ["mi", "mi_mm", "spearman", "kendall", "xi"]
            kw["window_rows"] = draw(st.integers(4, 25))
            kw["bin_warm_rows"] = draw(st.integers(2, 8))
            kw["rank_every_rows"] = draw(st.integers(1, 4))
        else:
            kw["measures"] = ["mi", "spearman", "kendall", "xi"]
            kw["window_size"] = steps(1, 60)
            kw["closed"] = draw(st.sampled_from(["right", "both"]))
            if draw(st.booleans()):
                kw["bin_warm_span"] = steps(1, 10)
            else:
                kw["bin_warm_rows"] = draw(st.integers(2, 8))
            kw |= maybe("rank_every", 1, 8)
    elif model == "sarima":
        # A slot a step of the column, its zero-weight rows in no clock and
        # its skipped slots predicted through; no half-life and no embargo,
        # both refused; the bound loose, so its start opens in a short stream.
        # The bound loose: this checks the plumbing, not the accuracy, which the oracle tests hold
        # at the default max_se.
        kw |= dict(targets=["y"], features=["x0", "x1"], order=(1, 0, 0), max_se=1e3)
        kw["spacing"] = steps(1, 1)
    elif model == "rcov":
        # The covariance at each row over a bandwidth of the clock, alone or
        # beside a block each session closes; its weights are 0 or 1.
        kw |= dict(features=["x0", "x1"], spot_bandwidth=steps(1, 30))
        kw["spot_kind"] = draw(st.sampled_from(["plain", "lag1"]))
        if "weight" in kw:
            kw["weight"] = "w01"
        if draw(st.booleans()):
            kw |= dict(kind="plain", session="s", group_close="session")
        elif draw(st.booleans()):
            kw |= dict(session="s", session_gap="reset")
    else:
        assert model == "rls", model
        kw |= xy | maybe("embargo", 1, 5)
    return getattr(rp.spec, model)("m", **kw)


@st.composite
def temporal_streams(draw, model: str, min_rows=1, max_rows=40):
    """A stream on a temporal clock and one ``model`` spec to fit it with.

    Each group's clock is non-decreasing (disorder is its own test) in whole
    steps of the column: ties, gaps of a few steps and gaps past
    ``gap_cap``, from an instant near one of ``ANCHORS``. Features,
    targets and weights are seeded, with nulls, and zero weights, which
    teach nothing and count in no clock."""
    dtype = draw(clock_dtypes(), label="dtype")
    step = _step(dtype)
    cap = draw(st.integers(1, 8), label="gap_cap in steps")
    n = draw(st.integers(min_rows, max_rows), label="rows")
    n_groups = draw(st.integers(1, 3))
    groups = draw(st.lists(st.integers(0, n_groups - 1), min_size=n, max_size=n), label="groups")
    gap = st.one_of(st.sampled_from([0, 1, 2, 3]), st.integers(cap + 1, 4 * cap + 4))
    last = dict.fromkeys(range(n_groups), draw(_instants(step), label="start"))
    instants = []
    for g in groups:
        last[g] += draw(gap) * step
        instants.append(last[g])
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1), label="seed"))

    def nulled(values, p):
        return [None if u < p else v for v, u in zip(values.tolist(), rng.random(n), strict=True)]

    x = rng.normal(size=(n, 2))
    y = 0.5 + x @ np.array([1.0, -2.0]) + rng.normal(0.0, 0.3, n)
    w = np.where(rng.random(n) < 0.1, 0.0, rng.uniform(0.1, 2.0, n))
    df = pl.DataFrame(
        {
            "g": [f"g{g}" for g in groups],
            "t": _column(dtype, np.array(instants, dtype=np.int64)),
            "x0": nulled(x[:, 0], 0.08),
            "x1": nulled(x[:, 1], 0.08),
            "y": nulled(y, 0.15),
            "w": nulled(w, 0.05),
            "s": [f"s{k}" for k in np.cumsum(rng.random(n) < 0.15)],
        },
        schema_overrides={c: pl.Float64 for c in ("x0", "x1", "y", "w")},
    ).with_columns(lab=pl.when(pl.col("y") > 0.5).then(pl.lit("a")).otherwise(pl.lit("b")))
    df = df.with_columns(lab=pl.when(pl.col("y").is_null()).then(None).otherwise(pl.col("lab")))
    # Derived targets for `glm` families and `rcov`'s weights, with no extra
    # RNG draw so every other stream stays unchanged.
    df = df.with_columns(
        c=pl.col("y").abs().round(0),
        c_pos=pl.col("y").abs().round(0) + 1.0,
        w01=(pl.col("w") > 0.0).cast(pl.Float64),
        c_bin=pl.when(pl.col("y").is_null())
        .then(None)
        .otherwise((pl.col("y") > 0.5).cast(pl.Float64)),
    )
    spec = draw(clock_specs(model, step, cap), label="spec")
    return df, spec


def _edges(draw, n: int) -> list[int]:
    """Chunk boundaries over ``n`` rows: up to ten cuts anywhere, empty
    chunks included, or a chunk per row, the "1000 chunks" of hard rule 3,
    which puts a boundary between every two rows a delayed label spans."""
    if draw(st.booleans(), label="a chunk per row"):
        return list(range(n + 1))
    cuts = draw(st.lists(st.integers(0, n), max_size=10), label="cuts")
    return [0, *sorted(cuts), n]


def _assert_same_numbers(one: pl.Series, many: pl.Series) -> None:
    """Every field of the one-chunk output equals the chunked one's. The
    lists (``coef``, ``support_coef``) are emitted on each group's last accepted
    row of each chunk, by design, so they are compared on the rows the one-chunk
    run emits them, which are such a row in every chunking."""
    assert one.len() == many.len()
    for f in one.dtype.fields:
        a, b = one.struct.field(f.name), many.struct.field(f.name)
        if isinstance(f.dtype, pl.List):
            emitted = a.is_not_null()
            a, b = a.filter(emitted), b.filter(emitted)
        assert a.equals(b, null_equal=True), f.name


@pytest.mark.parametrize("model", CLOCK_MODELS)
class TestTemporalClockStreams:
    # A tiny or stale fit gets the readiness notice; it is beside the point.
    @pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")
    @STREAMS
    @given(data=st.data())
    def test_chunking_never_changes_the_numbers(self, model, data):
        df, spec = data.draw(temporal_streams(model), label="stream")
        one = rp.ModelBank([spec]).fit_predict(df)["m"]
        bank = rp.ModelBank([spec])
        edges = _edges(data.draw, df.height)
        many = pl.concat([bank.fit_predict(df.slice(a, b - a))["m"] for a, b in pairwise(edges)])
        _assert_same_numbers(one, many)

    # A tiny or stale fit gets the readiness notice; it is beside the point.
    @pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")
    @STREAMS
    @given(data=st.data())
    def test_a_save_and_load_at_any_row_is_transparent(self, model, data):
        df, spec = data.draw(temporal_streams(model, min_rows=2), label="stream")
        split = data.draw(st.integers(1, df.height - 1), label="split")
        kept = rp.ModelBank([spec])
        head = kept.fit_predict(df.slice(0, split))["m"]
        loaded = rp.ModelBank.load_bytes(kept.save_bytes())
        assert loaded.specs == kept.specs  # the durations survive as their text
        assert kept.specs == [spec]  # the dicts the builders made (`ModelBank.specs`)
        rest = df.slice(split)
        tail = loaded.fit_predict(rest)["m"]
        assert tail.equals(kept.fit_predict(rest)["m"], null_equal=True)
        _assert_same_numbers(rp.ModelBank([spec]).fit_predict(df)["m"], pl.concat([head, tail]))


#: What a regression needs beside `MINIMAL`'s arguments on a temporal
#: clock: a plain-number ``coef_half_life`` beside a duration is refused.
DELAYED_ARGS: dict[str, dict] = {"kalman": {"coef_half_life": "1h"}}

#: The models a delayed label is fitted with, and what each needs besides:
#: every regression, since ``embargo`` is a parameter they all share. Built
#: from `test_model_registry.REGRESSIONS`, so a new regression is swept
#: without an edit here (a hand-kept list held five of the ten), less
#: ``ar``, ``vector_ar`` and ``sarima``, which refuse ``embargo``: a delay
#: would make their lags older for the rows they predict than for the rows
#: they learn.
DELAYED_MODELS = {
    name: MINIMAL[name] | DELAYED_ARGS.get(name, {})
    for name in sorted(REGRESSIONS - {"ar", "vector_ar", "sarima"})
}


@st.composite
def delayed_streams(draw):
    """A stream whose spec holds each row's label back ``embargo``, a
    few steps, so several labels are in flight across every chunk boundary.
    The column steps in fractions of a second, whose sums a double rounds
    by their order; whole seconds and days sum exactly in any order."""
    unit = draw(st.sampled_from(["ms", "us", "ns"]), label="unit")
    dtype = draw(st.sampled_from([pl.Datetime(unit), pl.Datetime(unit, "UTC"), pl.Duration(unit)]))
    step = UNIT_NS[unit]
    cap = draw(st.integers(1, 8), label="gap_cap in steps")
    n = draw(st.integers(2, 30), label="rows")
    gaps = draw(st.lists(st.integers(0, cap + 2), min_size=n, max_size=n), label="gaps")
    instants = draw(_instants(step), label="start") + np.cumsum(gaps) * step
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1), label="seed"))
    x = rng.normal(size=n)
    y = x + rng.normal(0.0, 0.3, n)
    df = pl.DataFrame(
        {
            "t": _column(dtype, instants.astype(np.int64)),
            "x0": x,
            "y": [None if u < 0.15 else v for v, u in zip(y.tolist(), rng.random(n), strict=True)],
        },
        schema_overrides={"y": pl.Float64},
    )
    model = draw(st.sampled_from(sorted(DELAYED_MODELS)), label="model")
    kw: dict[str, object] = dict(
        targets=["y"],
        features=["x0"],
        clock="t",
        half_life=format_duration(draw(st.integers(1, 30)) * step),
        gap_cap=format_duration(cap * step),
        embargo=format_duration(draw(st.integers(1, 12), label="delay in steps") * step),
    )
    kw |= DELAYED_MODELS[model]
    # `MINIMAL`'s ``None`` drops an argument, as `test_model_registry._build` reads it.
    spec = getattr(rp.spec, model)("m", **{k: v for k, v in kw.items() if v is not None})
    if model == "glm":
        df = df.with_columns(y=pl.col("y").abs().round())  # a count target
    return df, spec


class TestADelayedLabel:
    # A tiny or stale fit gets the readiness notice; it is beside the point.
    @pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")
    @settings(STREAMS, max_examples=examples(150, essential=20))
    @given(data=st.data())
    def test_labels_in_flight_across_chunks_change_no_number(self, data):
        """Hard rule 3 where the stream properties above rarely reach it:
        rows parked for their label at a chunk boundary, carried in the
        state and released in a later chunk. Drawn among the other clock
        parameters there, a case that tells came up once in 40 to 370
        examples; here, once in 4 to 50 (measured 2026-09-24)."""
        df, spec = data.draw(delayed_streams(), label="stream")
        one = rp.ModelBank([spec]).fit_predict(df)["m"]
        bank = rp.ModelBank([spec])
        edges = _edges(data.draw, df.height)
        many = pl.concat([bank.fit_predict(df.slice(a, b - a))["m"] for a, b in pairwise(edges)])
        _assert_same_numbers(one, many)


#: The kinds whose ``weight_sum`` cannot decay, each refusing a half-life:
#: with nothing to decay there is no gap to round, and the recursion below
#: would be a count. `test_the_exempt_kinds_refuse_a_half_life` holds each
#: reason to the builder's refusal.
N_EFF_EXEMPT = {
    "seqtest": "whose test does not forget",
    "bocpd": "which forgets at each break, at the rate hazard_rows or hazard sets",
    "rcov": "whose covariance is a sum over each block that group_close ends, with no decay",
    "audit": "which counts every row with no decay",
    "hoeffding_tree_classifier": (
        "whose Hoeffding-bound splits accumulate leaf statistics without exponential decay"
    ),
    "hoeffding_tree_regressor": (
        "whose Hoeffding-bound splits accumulate leaf statistics without exponential decay"
    ),
    "amf_classifier": (
        "whose trees and weights over their prunings accumulate every row alike, "
        "without exponential decay"
    ),
    "amf_regressor": (
        "whose trees and weights over their prunings accumulate every row alike, "
        "without exponential decay"
    ),
    "hat_classifier": (
        "whose tree accumulates every row alike, without exponential decay, and forgets a "
        "past concept by its drift detectors"
    ),
    "hat_regressor": (
        "whose tree accumulates every row alike, without exponential decay, and forgets a "
        "past concept by its drift detectors"
    ),
    "sgt_classifier": (
        "whose trees accumulate their gradients over every row alike, without exponential decay"
    ),
    "sgt_regressor": (
        "whose trees accumulate their gradients over every row alike, without exponential decay"
    ),
    "amrules": (
        "whose rules accumulate every row alike, without exponential decay, and forget a "
        "past concept by their drift detectors"
    ),
    "arf_classifier": (
        "whose trees accumulate every row alike, without exponential decay, and forget a past "
        "concept by replacing a tree its drift detector flags"
    ),
    "arf_regressor": (
        "whose trees accumulate every row alike, without exponential decay, and forget a past "
        "concept by replacing a tree its drift detector flags"
    ),
    "half_space_trees": (
        "which forgets by tumbling its reference and latest windows every window_rows learned rows"
    ),
    "random_cut_forest": (
        "which forgets by evicting the oldest point once a tree holds tree_size points"
    ),
}

#: The kinds with a rate for a parameter (``hawkes``' ``kernel_decays``, per
#: clock unit), which a temporal clock has no unit to read, so it refuses
#: one by name (``test_hawkes.py::test_features_and_a_temporal_clock_are_refused``).
#: Its ``weight_sum`` recursion is held on a numeric clock in `model_contract.rs`.
N_EFF_RATES = frozenset({"hawkes"})

#: What a kind needs on this file's frame besides `MINIMAL`'s arguments:
#: `ew_class`'s labels are in ``lab``; `corrchange` takes a half-life only
#: in its scalar form, where it parametrises the standardiser; and beside a
#: duration a plain-number ``coef_half_life`` is refused, which ``inf``,
#: saying nothing about a unit, is not.
N_EFF_ARGS: dict[str, dict] = {
    "ew_class": {"label": "lab"},
    "knn_classifier": {"label": "lab"},
    "multinomial": {"label": "lab"},
    "ordinal": {"label": "lab"},
    "bandit": {"arm": "lab"},
    "corrchange": {"scalar": True},
    "kalman": {"coef_half_life": float("inf")},
    # Its periods as durations, as a temporal clock reads them.
    "spectral": {"periods": ["8s", "3s"]},
    # A slot of the clock, which a temporal clock needs as a duration.
    "sarima": {"spacing": "1d"},
    # A decaying base, whose factor the wrapper's own sums take.
    "online_bagging_classifier": {
        "label": "lab",
        "base": {"type": "ew_class", "precision_prior": 1e-3},
    },
    "online_bagging_regressor": {"base": {"type": "ewridge"}},
    "online_boosting_classifier": {
        "label": "lab",
        "base": {"type": "ew_class", "precision_prior": 1e-3},
    },
}

#: Every kind -- each emits ``weight_sum`` -- with what it needs besides a
#: half-life, but the exempt. Built from `test_model_registry.MINIMAL`: a
#: list written by hand had missed eight kinds (review 2026-10-05, TB5).
N_EFF_MODELS = {
    name: {k: v for k, v in MINIMAL[name].items() if k != "half_life"} | N_EFF_ARGS.get(name, {})
    for name in sorted(MINIMAL)
    if name not in N_EFF_EXEMPT and name not in N_EFF_RATES
}


@pytest.mark.parametrize("name", sorted(N_EFF_EXEMPT))
def test_the_exempt_kinds_refuse_a_half_life(name):
    kw = {"targets": ["y"], "features": ["x0", "x1"], "half_life": 5.0}
    kw |= {k: v for k, v in MINIMAL[name].items() if k != "half_life"}
    with pytest.raises(
        ValueError, match=f"half_life does not apply to {name}, {N_EFF_EXEMPT[name]}"
    ):
        getattr(rp.spec, name)("m", **{k: v for k, v in kw.items() if v is not None})


def test_every_kind_emits_weight_sum():
    for name in MINIMAL:
        assert "weight_sum" in rp.spec.output_fields(_build(name)), name


@st.composite
def late_streams(draw):
    """A stream's first instant, then ticks a few half-lives apart from one
    to two hundred years later, with the half-life, the gaps and the cap in
    whole steps of the column. The age is drawn in years: drawn in steps,
    it would sit near the first instant, where a double is still exact."""
    dtype = draw(clock_dtypes(), label="dtype")
    step = _step(dtype)
    half_life = draw(st.integers(1, 50), label="half_life in steps") * step
    cap = draw(st.one_of(st.none(), st.integers(1, 200)), label="gap_cap in steps")
    gaps = draw(st.lists(st.integers(0, 4 * half_life // step), min_size=1, max_size=60))
    gaps = [g * step for g in gaps]
    first = draw(_instants(step), label="first instant")
    # Four years to spare: the extra thousand steps are 2.7 years of days.
    years = draw(st.integers(1, min(200, (MAX_NS - first - sum(gaps)) // YEAR_NS - 4)))
    age = years * YEAR_NS // step * step + draw(st.integers(0, 1_000)) * step
    instants = [first, *(first + age + np.cumsum(gaps)).tolist()]
    assert instants[-1] <= MAX_NS
    return dtype, instants, half_life, None if cap is None else cap * step


class TestNanosecondsAreExact:
    # A tiny or stale fit gets the readiness notice; it is beside the point.
    @pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")
    @pytest.mark.parametrize("model", sorted(N_EFF_MODELS))
    @STREAMS
    @given(case=late_streams(), data=st.data())
    def test_n_eff_is_the_exact_recursion_at_any_age(self, model, case, data):
        """``w <- w * 2**(-min(gap, cap) / h) + 1`` on the exact integer gaps,
        ``weight_sum`` being ``w`` before the row's own update (hard rule 8), in
        every model and fed in any chunks. ``rls`` stops a long gap's decay at
        ``min(3 / 4, (n_kish - 1) / 2)`` rows, for its three coefficients. Read
        as a double of seconds, even from the stream's first instant, the gaps
        would be rounded to the double's resolution at that age: 1.4 us two
        centuries in."""
        dtype, instants, half_life, cap = case
        n = len(instants)
        rng = np.random.default_rng(0)
        x = rng.normal(size=(n, 2))
        df = pl.DataFrame(
            {
                "t": _column(dtype, np.array(instants, dtype=np.int64)),
                "x0": x[:, 0],
                "x1": x[:, 1],
                "y": (x[:, 0] > 0).astype(float),
                "lab": np.where(x[:, 1] > 0, "a", "b"),
            }
        )
        kw = dict(
            clock="t", half_life=format_duration(half_life), targets=["y"], features=["x0", "x1"]
        )
        kw |= N_EFF_MODELS[model]
        # No cap is a cap as long as the stream: a finite one no gap reaches
        # (task 120 took `inf` away).
        span = instants[-1] - instants[0]
        kw["gap_cap"] = format_duration(span if cap is None else cap)
        spec = getattr(rp.spec, model)("m", **{k: v for k, v in kw.items() if v is not None})
        bank = rp.ModelBank([spec])
        edges = _edges(data.draw, n)
        got = pl.concat([bank.fit_predict(df.slice(a, b - a))["m"] for a, b in pairwise(edges)])
        got = got.struct.field("weight_sum").to_numpy()
        want, w, squares = [], 0.0, 0.0
        for i in range(n):
            want.append(w)
            gap = instants[i] - instants[i - 1] if i else 0
            lam = 2.0 ** (-(gap if cap is None else min(gap, cap)) / half_life)
            if model == "rls" and w:
                line = min(3 / 4, (w * w / squares - 1) / 2)
                lam = line / w if lam * w < line * (1 - 1e-12) else lam
            w, squares = w * lam + 1.0, squares * lam * lam + 1.0
        want = np.array(want)
        assert got[0] == 0.0
        # Tolerance (task 252 (b)): libm, the bank's `exp2` against Python's
        # `pow` over irregular gaps.
        assert np.all(np.abs(got - want) <= 1e-12 * want), np.max(
            np.abs(got - want) / np.maximum(want, 1)
        )


class TestGarchOnATemporalClock:
    """`garch` in `TestTemporalClockStreams` reads streams of at most 40
    rows, short of every start it draws (50 rows or a span), so its every
    output was null and the suite held nothing of a started fit on a
    temporal clock (PLAN 578j, TEST-11). Here it reads returns whose start
    comes, on each kind of temporal clock, with ties and gaps, across GARCH,
    GJR, EGARCH, variance targeting, and normal/t/skew-t innovations, its
    start as rows or as a span: one chunk or many, and a save and load at
    any row, give the same numbers, and the fit has started."""

    @pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")
    @STREAMS
    @given(data=st.data())
    def test_chunking_and_a_save_change_nothing_once_started(self, data):
        from test_properties import _gjr_returns

        dtype = data.draw(clock_dtypes(), label="dtype")
        step = _step(dtype)
        # All six forms (normal, t, skew-t, targeted, GJR-t, EGARCH) clear the
        # LR + Fisher SE identification gates by row 400 on `_gjr_returns`, so
        # draw at least 415 rows.
        n = data.draw(st.integers(415, 460), label="rows")
        gaps = data.draw(st.lists(st.sampled_from([0, 1, 1, 1, 2, 5]), min_size=n, max_size=n))
        start = data.draw(_instants(step), label="start")
        instants = np.cumsum([start + gaps[0] * step, *[g * step for g in gaps[1:]]])
        df = pl.DataFrame(
            {"t": _column(dtype, np.asarray(instants, dtype=np.int64)), "y": _gjr_returns(n)}
        )
        form = data.draw(
            st.sampled_from(
                [
                    {"vol": "garch", "dist": "normal"},
                    {"vol": "garch", "dist": "t"},
                    {"vol": "garch", "dist": "skewt"},
                    {"vol": "garch", "dist": "normal", "variance_targeting": True},
                    {"vol": "gjr", "dist": "t"},
                    {"vol": "egarch", "dist": "normal"},
                ]
            ),
            label="form",
        )
        elapsed_400 = int(instants[399] - instants[0])
        if data.draw(st.booleans(), label="a span") and elapsed_400 > 0:
            kw = {**form, "warm_span": format_duration(elapsed_400)}
        else:
            kw = {**form, "warm_rows": 50}
        spec = rp.spec.garch("m", targets=["y"], clock="t", gap_cap=format_duration(8 * step), **kw)
        one = rp.ModelBank([spec]).fit_predict(df)["m"]
        bank = rp.ModelBank([spec])
        edges = _edges(data.draw, df.height)
        many = pl.concat([bank.fit_predict(df.slice(a, b - a))["m"] for a, b in pairwise(edges)])
        _assert_same_numbers(one, many)
        split = data.draw(st.integers(1, n - 1), label="split")
        kept = rp.ModelBank([spec])
        head = kept.fit_predict(df.slice(0, split))["m"]
        tail = rp.ModelBank.load_bytes(kept.save_bytes()).fit_predict(df.slice(split))["m"]
        _assert_same_numbers(one, pl.concat([head, tail]))
        assert one.struct.field("var_y").is_not_null().any(), "the start never came"


class TestDccOnATemporalClock:
    """`dcc` in `TestTemporalClockStreams` reads streams of at most 40 rows,
    short of its 50-row start. Here it reads two correlated GJR return series
    on each temporal clock dtype, with start as rows or as a span, symmetric
    or asymmetric, holding chunk invariance and save/load transparency once
    started."""

    @pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")
    @STREAMS
    @given(data=st.data())
    def test_chunking_and_a_save_change_nothing_once_started(self, data):
        from test_properties import GARCH_START, _dcc_returns

        dtype = data.draw(clock_dtypes(), label="dtype")
        step = _step(dtype)
        n = data.draw(st.integers(GARCH_START + 30, 140), label="rows")
        gaps = data.draw(st.lists(st.sampled_from([0, 1, 1, 1, 2, 5]), min_size=n, max_size=n))
        start = data.draw(_instants(step), label="start")
        instants = np.cumsum([start + gaps[0] * step, *[g * step for g in gaps[1:]]])
        r0, r1 = _dcc_returns(n)
        df = pl.DataFrame(
            {
                "t": _column(dtype, np.asarray(instants, dtype=np.int64)),
                "y0": r0,
                "y1": r1,
            }
        )
        asym = data.draw(st.booleans(), label="asymmetric")
        kw: dict = {
            "margins": "none",
            "half_life": format_duration(30 * step),
            "alpha": 0.04,
            "beta": 0.90,
            "asymmetric": asym,
        }
        if asym:
            kw["gamma"] = 0.03
        if data.draw(st.booleans(), label="a span"):
            kw["warm_span"] = format_duration(GARCH_START * step)
        else:
            kw["warm_rows"] = 50
        spec = rp.spec.dcc(
            "m", targets=["y0", "y1"], clock="t", gap_cap=format_duration(8 * step), **kw
        )
        one = rp.ModelBank([spec]).fit_predict(df)["m"]
        bank = rp.ModelBank([spec])
        edges = _edges(data.draw, df.height)
        many = pl.concat([bank.fit_predict(df.slice(a, b - a))["m"] for a, b in pairwise(edges)])
        _assert_same_numbers(one, many)
        split = data.draw(st.integers(1, n - 1), label="split")
        kept = rp.ModelBank([spec])
        head = kept.fit_predict(df.slice(0, split))["m"]
        tail = rp.ModelBank.load_bytes(kept.save_bytes()).fit_predict(df.slice(split))["m"]
        _assert_same_numbers(one, pl.concat([head, tail]))
        assert one.struct.field("corr_y0_y1").is_not_null().any(), "the start never came"
