"""The outlier rule (``crates/rheon-core/src/outlier.rs``) against its written
definition in exact rationals, and its cut against ``scipy.stats``.

No spec reaches the rule, so the example ``outlier_rule`` runs it over rows
written to its stdin and prints each factor and the state after it. The
definition here is not the core's recursion: every sum is taken again on every
row over all the rows so far, each at the product of the decays since it, in
``fractions.Fraction``. The scale is the weighted mean of the squares as they
were cut, the centre and the variance those of the values as they were brought
to their limits. The two numbers of the rule that are not rational, the cut and
the limit's root, are ``mpmath``'s at 60 digits, and what is held of a row is
kept to 120, past which the fractions only grow.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import mpmath as mp
import numpy as np
import pytest
from scipy import stats

from cargo_build import built_executable

TIER = "essential"

MIN_NORMAL = Fraction(float(np.finfo(float).tiny))
MAX = Fraction(float(np.finfo(float).max))
EPS = Fraction(float(np.finfo(float).eps))
WILD = (1e6, -1e6, 40.0, -15.0, 1e150)


@pytest.fixture(scope="session")
def outlier_rule(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The example ``outlier_rule``, built once a session."""
    return built_executable(tmp_path_factory, "rheon-core", "outlier_rule", example=True)


def run(exe: Path, lines: list[str]) -> list[str]:
    """What the example prints for the commands ``lines``."""
    res = subprocess.run(
        [str(exe)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return res.stdout.splitlines()


def _mpf(x: Fraction) -> mp.mpf:
    return mp.mpf(x.numerator) / x.denominator


def _fraction(x: mp.mpf) -> Fraction:
    """The rational an ``mpf`` above 0 is."""
    _, man, exp, _ = x._mpf_
    return Fraction(int(man)) * Fraction(2) ** int(exp)


def cut_squared(c: float, nu: Fraction) -> Fraction | None:
    """``nu expm1(c² ((8 nu + 3)/(8 nu + 1))² / nu)`` at 60 digits, or None
    where it is past the largest double."""
    with mp.workdps(60):
        a = _mpf(Fraction(c) ** 2 * ((8 * nu + 3) / (8 * nu + 1)) ** 2 / nu)
        if a > 2000:
            return None
        return _fraction(_mpf(nu) * mp.expm1(a))


def held(x: Fraction) -> Fraction:
    """``x`` to 400 bits: a rounding of 1e-120 of it."""
    if x == 0:
        return x
    shift = 400 - (abs(x.numerator).bit_length() - x.denominator.bit_length())
    scale = Fraction(2) ** shift
    return Fraction(round(x * scale)) / scale


def one_value(a: Fraction, b: Fraction) -> bool:
    """Whether two numbers are one to their last bits."""
    return abs(a - b) <= 8 * EPS * max(abs(a), abs(b))


class Memory:
    """The rows learned so far: each row's weight at its age, and the value
    the sum takes of it."""

    def __init__(self) -> None:
        self.weights: list[Fraction] = []
        self.taken: list[Fraction] = []
        self.candidate, self.net = Fraction(0), Fraction(0)

    def age(self, lam: float) -> None:
        if lam != 1:
            self.weights = [held(w * Fraction(lam)) for w in self.weights]
            self.net = held(self.net * Fraction(lam))

    @property
    def total(self) -> Fraction:
        return sum(self.weights, Fraction(0))

    @property
    def squares(self) -> Fraction:
        return sum((w * w for w in self.weights), Fraction(0))

    @property
    def count(self) -> Fraction:
        """Kish's count; 0 where the squares are out of the doubles."""
        if self.squares < MIN_NORMAL or self.total**2 > MAX:
            return Fraction(0)
        return held(self.total**2 / self.squares)

    def about(self, centre: Fraction, power: int) -> Fraction:
        if not self.weights or self.total == 0:
            return Fraction(0)
        pairs = zip(self.weights, self.taken, strict=True)
        return held(sum((w * (t - centre) ** power for w, t in pairs), Fraction(0)) / self.total)

    @property
    def mean(self) -> Fraction:
        return self.about(Fraction(0), 1)

    @property
    def still(self) -> bool:
        return self.net > self.total / 2

    def add(self, w: float | Fraction, taken: Fraction, value: float) -> None:
        self.weights.append(Fraction(w))
        self.taken.append(held(taken))
        x, weight = Fraction(value), Fraction(w)
        if one_value(x, self.candidate):
            self.net += weight
        elif self.net > weight:
            self.net -= weight
        else:
            self.candidate, self.net = x, weight - self.net


def target_by_definition(c: float, rows: list[tuple[float, ...]]) -> list[dict[str, Fraction]]:
    """Each row's factor and the scale after it. A row counts for its weight
    times the weight, as given, of the rows with the target before it."""
    memory, given, out = Memory(), [], []
    for y, p, w, lam in rows:
        f = Fraction(1)
        if w > 0:
            memory.age(lam)
            given = [held(g * Fraction(lam)) for g in given]
        omega = held(Fraction(w) * sum(given, Fraction(0)))
        if w > 0 and math.isfinite(y):
            given.append(Fraction(w))
        if w > 0 and math.isfinite(y) and math.isfinite(p):
            scale, square = memory.mean, (Fraction(y) - Fraction(p)) ** 2
            n = memory.count
            cut = cut_squared(c, n) if scale > 0 and n > 0 and not memory.still else None
            near = one_value(Fraction(y), Fraction(p))
            if cut is not None and not near and square > cut * scale:
                f = cut * scale / square
                square = cut * scale
            if omega > 0:
                memory.add(omega, square, y)
        out.append(
            {
                "factor": f,
                "given": sum(given, Fraction(0)),
                "weight": memory.total,
                "weight_sq": memory.squares,
                "scale_sq": memory.mean,
                "majority": memory.candidate,
                "majority_net": memory.net,
            }
        )
    return out


def feature_by_definition(c: float, rows: list[tuple[float, ...]]) -> list[dict[str, Fraction]]:
    """Each row's factor and the range after it."""
    memory, out = Memory(), []
    for x, w, lam in rows:
        f = Fraction(1)
        if w > 0:
            memory.age(lam)
        if w > 0 and math.isfinite(x):
            m = memory.mean
            v, n, d = memory.about(m, 2), memory.count, Fraction(x) - m
            cut = cut_squared(c, n - 1) if v > 0 and n > 1 and not memory.still else None
            if (
                cut is not None
                and not one_value(Fraction(x), m)
                and d * d > (limit := cut * v * (n + 1) / (n - 1))
            ):
                f = limit / (d * d)
                with mp.workdps(60):
                    root = _fraction(mp.sqrt(_mpf(limit)))
                d = root if d > 0 else -root
            memory.add(w, m + d, x)
        m = memory.mean
        out.append(
            {
                "factor": f,
                "weight": memory.total,
                "weight_sq": memory.squares,
                "center": m,
                "variance": memory.about(m, 2),
                "majority": memory.candidate,
                "majority_net": memory.net,
            }
        )
    return out


class Shape(NamedTuple):
    """A stream's decays and weights, the level its values are about (None: 0,
    with most of them 1), and their spread."""

    decays: tuple[float, ...]
    weights: tuple[float, ...] = (1.0,)
    level: float | None = 0.0
    spread: float = 1.0
    rows: int = 45


SHAPES = {
    "no decay": Shape((1.0,), rows=150),
    "decay and a level": Shape((0.93, 0.93, 0.6), level=40.0, rows=150),
    "weights": Shape((0.97,), (0.1, 1.0, 7.5), rows=150),
    "a gap that forgets": Shape((0.95,) * 12 + (1e-30,), level=5.0),
    "a gap that leaves a little": Shape((0.95,) * 12 + (1e-3, 1e-7, 1e-12), level=5.0),
    "the ends of the weights": Shape((1.0, 0.9), (1e-100, 1.0, 1e100)),
    "late rows": Shape((1.0,), (1.0, 1e-3, 1e-40, 1e-170)),
    "heavy rows and a gap whose square is 0": Shape((1.0,) * 14 + (2e-162,), (1e50,)),
    "repeats": Shape((0.9,), level=None, rows=150),
    "small values": Shape((0.95,), spread=1e-140),
    "far from 0": Shape((0.95,), level=-3e9),
}


def stream(name: str, seed: int) -> list[tuple[float, float, float]]:
    """``(value, weight, decay)`` rows: normal values, one in seven wild, and
    rows of weight 0 and values that are missing among them."""
    shape = SHAPES[name]
    rng = random.Random(f"{name} {seed}")
    out = []
    for i in range(shape.rows):
        value = shape.spread * rng.gauss(0.0, 1.0) + (shape.level or 0.0)
        if shape.level is None and rng.random() < 0.6:
            value = 1.0
        if i > 2 and rng.random() < 1 / 7:
            value = (shape.level or 0.0) + shape.spread * rng.choice(WILD)
        if rng.random() < 0.06:
            value = rng.choice((math.nan, math.inf, -math.inf))
        weight = 0.0 if rng.random() < 0.1 else rng.choice(shape.weights)
        out.append((value, weight, rng.choice(shape.decays)))
    return out


def errors(line: str, want: dict[str, Fraction]) -> dict[str, float]:
    """How far the factor and the state printed are from the definition's:
    relative errors in units of ε, but a centre's against the larger of it and
    the spread, and the majority's net weight as a share of W. Its candidate
    is compared where it holds more than the sums' own rounding: at a tie, one
    rounding step chooses between two that hold nothing."""
    factor, state = line.split(" ", 1)
    got = json.loads(state)
    if "columns" in got:
        got |= got.pop("columns")[0]
    assert set(got) == set(want) - {"factor"}
    got["factor"] = float(factor)
    off = {}
    for name, exact in want.items():
        if name == "majority" and want["majority_net"] <= 8 * EPS * want["weight"]:
            continue
        # A sum out of the normal doubles has lost its digits.
        if name == "weight_sq" and not MIN_NORMAL <= exact <= MAX:
            continue
        unit = abs(exact)
        if name == "majority_net":
            unit = want["weight"]
        elif name == "center":
            unit = max(unit, Fraction(math.sqrt(want["variance"])))
        gap = abs(Fraction(got[name]) - exact)
        off[name] = 0.0 if gap == 0 else float(gap / unit / EPS) if unit else math.inf
    return off


#: Bounds in units of ε, over the streams above at thresholds up to 8. `expm1`
#: multiplies a rounding of its argument, up to `c²(11/9)²`, by the argument,
#: and each limit is fed by the last. The largest errors measured (Apple
#: arm64, 2026-12-29) were 104 for a factor, 107 for a scale squared, 28 for a
#: centre, 3.1 for the weights and 0.6 for the net weight; the room left is for
#: another platform's `expm1`.
BOUND = {
    "factor": 400,
    "scale_sq": 400,
    "variance": 400,
    "center": 64,
    "given": 8,
    "weight": 8,
    "weight_sq": 16,
    "majority_net": 4,
    "majority": 0,
}
#: And the streams where one is wider. After a gap that leaves a share `s` of
#: the history the centre is `m + a·d` with `m` the old one, off by `ε s^-½` of
#: the spread it leaves: nothing beside a limit of `c` spreads (`s = 1e-12`
#: here; measured 2.5e4 and 6.9e4). A distance from a centre at a level of 3e9
#: spreads is good to 3e9 ε, so its square is too, and the centre moves by the
#: root of a limit read from such squares (measured 1.2e9, and 1.6e5 for the
#: centre).
WIDER = {
    "a gap that leaves a little": {"center": 1e6, "variance": 1e6, "factor": 1e6},
    "far from 0": {"center": 1e7, "variance": 1e10, "factor": 1e10},
}


def held_to_definition(exe: Path, kind: str, name: str, c: float, lines, want) -> int:
    """Check what the example prints for ``lines`` against ``want``; the count
    of rows that were capped."""
    got = run(exe, [f"new {c!r} 1", *(f"{kind} {line}" for line in lines)])
    assert len(got) == len(want)
    worst: dict[str, float] = {}
    for i, (line, exact) in enumerate(zip(got, want, strict=True)):
        assert (float(line.split(" ", 1)[0]) < 1) == (exact["factor"] < 1), (i, line)
        for k, v in errors(line, exact).items():
            worst[k] = max(worst.get(k, 0.0), v)
    bound = BOUND | (WIDER.get(name, {}) if kind == "features" else {})
    assert all(v <= bound[k] for k, v in worst.items()), worst
    return sum(exact["factor"] < 1 for exact in want)


@pytest.mark.parametrize("name", SHAPES)
def test_a_target_is_the_definition(outlier_rule, name):
    shape, capped = SHAPES[name], 0
    for seed in range(2):
        for c in (1.5, 3.0, 5.0, 8.0):
            rng = random.Random(seed)
            rows = []
            for value, w, lam in stream(name, seed):
                p = 0.0
                if shape.level is not None:
                    p = shape.level + shape.spread * rng.gauss(0.0, 1.0)
                if rng.random() < 0.05:
                    p = value * (1 + 2 * float(EPS))
                # A row's count is a weight squared, and its square is summed: at
                # the bounds of a weight that is past the doubles.
                if name == "the ends of the weights":
                    w = w**0.7
                rows.append((value, p, w, lam))
            lines = [f"{y!r} {p!r} {w!r} {lam!r}" for y, p, w, lam in rows]
            want = target_by_definition(c, rows)
            capped += held_to_definition(outlier_rule, "target", name, c, lines, want)
    assert capped >= 5


@pytest.mark.parametrize("name", SHAPES)
def test_a_feature_is_the_definition(outlier_rule, name):
    capped = 0
    for seed in range(2):
        for c in (1.5, 3.0, 5.0, 8.0):
            rows = stream(name, seed)
            lines = [f"{w!r} {lam!r} {x!r}" for x, w, lam in rows]
            want = feature_by_definition(c, rows)
            capped += held_to_definition(outlier_rule, "features", name, c, lines, want)
    assert capped >= 5


@pytest.mark.parametrize("level", [1.0, -3.0e9])
def test_a_column_that_was_one_value_to_its_rounding(outlier_rule, level):
    """A column that moves by a few rounding steps, then by a thousandth of
    itself: no row is capped, by the rule or by the core. The values are a
    thousand times their spread, so a rounding of one is a thousand of its
    distance's."""
    rng = random.Random(976)
    steps = [level * (1 + rng.randrange(4) * float(EPS)) for _ in range(100)]
    rows = [(x, 1.0, 1.0) for x in steps]
    rows += [(level * (1 + 1e-3 * rng.gauss(0.0, 1.0)), 1.0, 1.0) for _ in range(150)]
    got = run(outlier_rule, ["new 5.0 1"] + [f"features {w!r} {lam!r} {x!r}" for x, w, lam in rows])
    want = feature_by_definition(5.0, rows)
    assert len(got) == len(want)
    for i, (line, exact) in enumerate(zip(got, want, strict=True)):
        assert line.startswith("1e0 "), (i, line)
        assert exact["factor"] == 1, i
        if i > 130:
            off = errors(line, exact)
            assert off["center"] <= BOUND["center"], (i, off)
            assert off["variance"] <= 1000 * BOUND["variance"], (i, off)


def test_the_features_of_a_row_share_its_weight(outlier_rule):
    """Four features at once are the four alone: a row's factor is the least
    of theirs, and each range is its own."""
    streams = [stream("weights", seed) for seed in range(4)]
    rows = [(w, lam, [s[i][0] for s in streams]) for i, (_, w, lam) in enumerate(streams[0])]
    # A row with a value missing teaches none of the features.
    rows = [(w, lam, xs if all(map(math.isfinite, xs)) else [math.nan] * 4) for w, lam, xs in rows]
    got = run(
        outlier_rule,
        ["new 3.0 4"]
        + [f"features {w!r} {lam!r} {' '.join(map(repr, xs))}" for w, lam, xs in rows],
    )
    alone = [feature_by_definition(3.0, [(xs[j], w, lam) for w, lam, xs in rows]) for j in range(4)]
    for i, line in enumerate(got):
        factor, state = line.split(" ", 1)
        least = min(a[i]["factor"] for a in alone)
        assert float(factor) == pytest.approx(float(least), rel=400 * float(EPS), abs=0)
        for j, column in enumerate(json.loads(state)["columns"]):
            want = float(alone[j][i]["center"])
            assert column["center"] == pytest.approx(want, rel=1e-12, abs=1e-12)
    assert sum(min(a[i]["factor"] for a in alone) < 1 for i in range(len(got))) >= 5


NUS = np.unique(np.concatenate([np.arange(1.0, 31.0), np.geomspace(1.0, 1000.0, 200)]))
#: A feature reads the cut at ``n - 1`` degrees of freedom, under 1 while it
#: holds fewer than two rows' worth.
FEW = np.geomspace(0.05, 1.0, 40)


def _cuts(exe: Path, c: float, nus: np.ndarray = NUS) -> np.ndarray:
    lines = run(exe, [f"cut {c!r} {float(nu)!r}" for nu in nus])
    return np.sqrt([float(x) for x in lines])


@pytest.mark.parametrize("c", [1.01, 1.5, 2.0, 3.0, 5.0, 8.0])
def test_the_cut_is_wallaces_form(outlier_rule, c):
    got = _cuts(outlier_rule, c) ** 2
    want = [float(cut_squared(c, Fraction(float(nu)))) for nu in NUS]
    # expm1 turns a rounding of its argument, up to c²(11/9)², into that many.
    np.testing.assert_allclose(got, want, rtol=(8 + 4 * c * c) * float(EPS), atol=0)


@pytest.mark.parametrize(
    ("c", "widest"),
    [(2.0, {}), (3.0, {1: 2.53, 5: 0.015, 15: 0.001}), (5.0, {5: 0.097, 15: 0.0046}), (8.0, {})],
)
def test_the_cut_is_never_under_students_quantile(outlier_rule, c, widest):
    """The quantile a normal value passes with the chance it passes ``c`` at a
    known scale, from 1 to 1000 degrees of freedom."""
    exact = stats.t.isf(stats.norm.sf(c), NUS)
    over = _cuts(outlier_rule, c) / exact - 1
    assert over.min() > 0
    assert (np.diff(over) < 0).all()
    for nu, most in widest.items():
        assert over[nu == NUS].item() < most
    assert over[-1] < 2e-6


@pytest.mark.parametrize("c", [1.0001, 1.1, 1.25, 1.5, 1.75])
def test_a_cut_near_one_is_under_the_quantile_by_a_third_of_a_percent(outlier_rule, c):
    """Wallace's form is no bound there; no fit turns on it."""
    exact = stats.t.isf(stats.norm.sf(c), NUS)
    assert (_cuts(outlier_rule, c) / exact - 1).min() > -0.0032


@pytest.mark.parametrize("c", [1.0001, 1.5, 3.0, 5.0, 8.0])
def test_the_cut_under_one_degree_of_freedom(outlier_rule, c):
    """Never under Student's quantile there, and infinite only where the
    definition is past the largest double."""
    got = _cuts(outlier_rule, c, FEW)
    exact = stats.t.isf(stats.norm.sf(c), FEW)
    assert (got >= exact).all()
    for nu, cut in zip(FEW, got, strict=True):
        want = cut_squared(c, Fraction(float(nu)))
        if want is None or want > Fraction(float(np.finfo(float).max)):
            assert math.isinf(cut)
        else:
            argument = c * c * (11 / 3) ** 2 / nu
            assert cut**2 == pytest.approx(float(want), rel=(8 + 4 * argument) * float(EPS), abs=0)
