"""The outlier rule (``crates/rheon-core/src/outlier.rs``) against its written
definition in exact rationals, and its cut against ``scipy.stats``.

No spec reaches the rule, so the example ``outlier_rule`` runs it over rows
written to its stdin and prints each factor and the state after it. The
definition here is not the core's recursion: every sum is taken again on every
row over all the rows so far, each at the product of the decays since it, in
``fractions.Fraction``. The scale is the weighted mean of the squares as they
were cut, the centre and the variance those of the values as they were brought
to their limits. The two numbers of the rule that are not rational, the cut and
the limit's root, are ``mpmath``'s at 60 digits.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
from scipy import stats

from cargo_build import built_executable

TIER = "essential"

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


class Memory:
    """The rows learned so far: each row's weight at its age, and the value
    the sum takes of it."""

    def __init__(self) -> None:
        self.weights: list[Fraction] = []
        self.taken: list[Fraction] = []
        self.candidate, self.net = Fraction(0), Fraction(0)

    def age(self, lam: float) -> None:
        self.weights = [w * Fraction(lam) for w in self.weights]
        self.net *= Fraction(lam)

    @property
    def total(self) -> Fraction:
        return sum(self.weights, Fraction(0))

    @property
    def squares(self) -> Fraction:
        return sum((w * w for w in self.weights), Fraction(0))

    @property
    def count(self) -> Fraction:
        return self.total**2 / self.squares if self.weights else Fraction(0)

    @property
    def mean(self) -> Fraction:
        return self.about(Fraction(0), 1)

    def about(self, centre: Fraction, power: int) -> Fraction:
        if not self.weights:
            return Fraction(0)
        pairs = zip(self.weights, self.taken, strict=True)
        return sum((w * (t - centre) ** power for w, t in pairs), Fraction(0)) / self.total

    @property
    def still(self) -> bool:
        return self.net > self.total / 2

    def add(self, w: float, taken: Fraction, value: float) -> None:
        self.weights.append(Fraction(w))
        self.taken.append(taken)
        x, weight = Fraction(value), Fraction(w)
        if x == self.candidate:
            self.net += weight
        elif self.net > weight:
            self.net -= weight
        else:
            self.candidate, self.net = x, weight - self.net


def target_by_definition(c: float, rows: list[tuple[float, ...]]) -> list[tuple[Fraction, ...]]:
    """Each row's ``(f, W, Q, S, u, g)``."""
    memory, out = Memory(), []
    for y, p, w, lam in rows:
        f = Fraction(1)
        if w > 0:
            memory.age(lam)
        if w > 0 and math.isfinite(y) and math.isfinite(p):
            e = Fraction(y) - Fraction(p)
            if abs(e) <= 8 * EPS * max(abs(Fraction(y)), abs(Fraction(p))):
                e = Fraction(0)
            scale, square = memory.mean, e * e
            cut = cut_squared(c, memory.count) if scale > 0 and not memory.still else None
            if cut is not None and square > cut * scale:
                f = cut * scale / square
                square = cut * scale
            memory.add(w, square, y)
        out.append(
            (f, memory.total, memory.squares, memory.mean, memory.candidate, memory.net),
        )
    return out


def feature_by_definition(c: float, rows: list[tuple[float, ...]]) -> list[tuple[Fraction, ...]]:
    """Each row's ``(g_j, W, Q, m, v, u, g)``."""
    memory, out = Memory(), []
    for x, w, lam in rows:
        f = Fraction(1)
        if w > 0:
            memory.age(lam)
        if w > 0 and math.isfinite(x):
            m = memory.mean
            v, n, d = memory.about(m, 2), memory.count, Fraction(x) - m
            if abs(d) <= 8 * EPS * max(abs(Fraction(x)), abs(m)):
                d = Fraction(0)
            cut = cut_squared(c, n - 1) if v > 0 and n > 1 and not memory.still else None
            if cut is not None and d * d > (limit := cut * v * (n + 1) / (n - 1)):
                f = limit / (d * d)
                with mp.workdps(60):
                    root = _fraction(mp.sqrt(_mpf(limit)))
                d = root if d > 0 else -root
            memory.add(w, m + d, x)
        m = memory.mean
        out.append(
            (
                f,
                memory.total,
                memory.squares,
                m,
                memory.about(m, 2),
                memory.candidate,
                memory.net,
            )
        )
    return out


#: Stream shapes: the decays, the weights, and the values' level.
SHAPES = {
    "no decay": ((1.0,), (1.0,), 0.0),
    "decay and a level": ((0.93, 0.93, 0.6), (1.0,), 40.0),
    "weights": ((0.97,), (0.1, 1.0, 7.5), 0.0),
    "a long gap": ((0.95,) * 12 + (1e-30,), (1.0,), 5.0),
    "the ends of the weights": ((1.0, 0.9), (1e-100, 1.0, 1e100), 0.0),
    "repeats": ((0.9,), (1.0,), None),
}


def stream(shape: str, seed: int, rows: int = 45) -> list[tuple[float, float, float]]:
    """``(value, weight, decay)`` rows: normal values, one in seven wild, and
    rows of weight 0 and values that are missing among them."""
    lams, weights, level = SHAPES[shape]
    rng = random.Random(f"{shape} {seed}")
    out = []
    for i in range(rows):
        value = rng.gauss(0.0, 1.0) + (level or 0.0)
        if level is None and rng.random() < 0.6:
            value = 1.0
        if i > 2 and rng.random() < 1 / 7:
            value = rng.choice(WILD)
        if rng.random() < 0.06:
            value = rng.choice((math.nan, math.inf, -math.inf))
        weight = 0.0 if rng.random() < 0.1 else rng.choice(weights)
        out.append((value, weight, rng.choice(lams)))
    return out


def errors(line: str, want: tuple[Fraction, ...]) -> tuple[list[float], dict[str, float]]:
    """The factor and the state printed against the definition's: relative
    errors in units of ε, but a centre's against the larger of it and the
    spread, and the majority's net weight as a share of W. Its candidate is
    compared where it holds more than the sums' own rounding: at a tie, one
    rounding step chooses between two that hold nothing."""
    factor, state = line.split(" ", 1)
    got = json.loads(state)
    names = ("w", "q", "s", "u", "g") if "s" in got else ("w", "q", "m", "v", "u", "g")
    assert tuple(got) == names
    pairs = [("factor", float(factor), want[0])]
    pairs += [(k, got[k], x) for k, x in zip(names, want[1:], strict=True)]
    off = {}
    for name, have, exact in pairs:
        if name == "u" and want[-1] <= 8 * EPS * want[1]:
            continue
        unit = abs(exact)
        if name == "g":
            unit = want[1]
        elif name == "m":
            unit = max(unit, Fraction(math.sqrt(want[4])))
        gap = abs(Fraction(have) - exact)
        off[name] = 0.0 if gap == 0 else float(gap / unit / EPS) if unit else math.inf
    return [p[1] for p in pairs], off


#: Bounds in units of ε. The largest errors measured on these streams (Apple
#: arm64, 2026-12-29) were 99 for a factor, 92 for a scale squared, 16 for a
#: centre, 2.8 for the weights and 0.7 for the net weight: `expm1` multiplies a
#: rounding of its argument by the argument, and each limit is fed by the last.
#: The room left is for another platform's `expm1`.
BOUND = {"factor": 400, "s": 400, "v": 400, "m": 64, "w": 8, "q": 8, "g": 4, "u": 0}


@pytest.mark.parametrize("shape", SHAPES)
def test_a_target_is_the_definition(outlier_rule, shape):
    worst: dict[str, float] = {}
    capped = 0
    for seed in range(4):
        for c in (3.0, 5.0):
            rng = random.Random(seed)
            rows = []
            for value, w, lam in stream(shape, seed):
                p = rng.gauss(0.0, 1.0) if SHAPES[shape][2] is not None else 0.0
                if rng.random() < 0.05:
                    p = value * (1 + 2 * float(EPS))
                rows.append((value, p, w, lam))
            text = [f"new {c!r}"]
            text += [f"target {y!r} {p!r} {w!r} {lam!r}" for y, p, w, lam in rows]
            got = run(outlier_rule, text)
            want = target_by_definition(c, rows)
            assert len(got) == len(want)
            for line, exact in zip(got, want, strict=True):
                _, off = errors(line, exact)
                capped += exact[0] < 1
                for k, v in off.items():
                    worst[k] = max(worst.get(k, 0.0), v)
    assert capped >= 5
    for k, v in worst.items():
        assert v <= BOUND[k], (k, v)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_feature_is_the_definition(outlier_rule, shape):
    worst: dict[str, float] = {}
    capped = 0
    for seed in range(4):
        for c in (3.0, 5.0):
            rows = stream(shape, seed)
            text = [f"new {c!r}"] + [f"feature {x!r} {w!r} {lam!r}" for x, w, lam in rows]
            got = run(outlier_rule, text)
            want = feature_by_definition(c, rows)
            assert len(got) == len(want)
            for line, exact in zip(got, want, strict=True):
                _, off = errors(line, exact)
                capped += exact[0] < 1
                for k, v in off.items():
                    worst[k] = max(worst.get(k, 0.0), v)
    assert capped >= 5
    for k, v in worst.items():
        assert v <= BOUND[k], (k, v)


@pytest.mark.parametrize("level", [1.0, -3.0e9])
def test_rounding_alone_is_no_spread(outlier_rule, level):
    """A column that moves by a few rounding steps, then by a thousandth of
    itself. The first part is one value, so the second is judged by its own
    rows: some are capped while the range opens on them, and then none, where
    a range read off the rounding capped every one. The values are a thousand
    times their spread, so a rounding of one is a thousand of its distance's."""
    bound = {k: 1000 * v if k in ("factor", "v") else v for k, v in BOUND.items()}
    rng = random.Random(976)
    steps = [level * (1 + rng.randrange(4) * float(EPS)) for _ in range(100)]
    rows = [(x, 1.0, 1.0) for x in steps]
    rows += [(level * (1 + 1e-3 * rng.gauss(0.0, 1.0)), 1.0, 1.0) for _ in range(200)]
    got = run(outlier_rule, ["new 5.0"] + [f"feature {x!r} {w!r} {lam!r}" for x, w, lam in rows])
    want = feature_by_definition(5.0, rows)
    assert len(got) == len(want)
    for i, (line, exact) in enumerate(zip(got, want, strict=True)):
        _, off = errors(line, exact)
        assert all(v <= bound[k] for k, v in off.items()), (i, off)
    assert [w[4] for w in want[:100]] == [0] * 100
    assert want[100][0] == 1
    assert all(w[0] == 1 for w in want[200:])


NUS = np.unique(np.concatenate([np.arange(1.0, 31.0), np.geomspace(1.0, 1000.0, 200)]))


def _cuts(exe: Path, c: float) -> np.ndarray:
    lines = run(exe, [f"cut {c!r} {float(nu)!r}" for nu in NUS])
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
