"""`isotonic` against scikit-learn's ``IsotonicRegression`` (PLAN 573).

The oracle is ``IsotonicRegression(increasing, y_min, y_max,
out_of_bounds).fit(x, y, sample_weight)`` on the rows each row is predicted
from, read with ``predict`` at the row's feature; under a decay the weights
are the decay factors ``w_i 0.5^((t - t_i) / h)``.

Beside it, a longhand transcription of what scikit-learn runs, in plain
Python floats: ``_make_unique`` (ties pooled from 0 in sorted order),
scipy's ``optimize.isotonic_regression`` (Busing's PAVA, line for line),
``np.clip`` and ``numpy.interp``'s rules. Twice: unfused, as the sources
read, and with each ``a * b + c`` fused into one rounding (``math.fma``),
as scipy's, scikit-learn's and numpy's arm64 wheels compile them.

What is held, and why:

- **The bank against the exact fit**, in rationals, of the same rows: the
  bank repairs its fit block by block and values a block by its points'
  compensated sums, where scipy sums each merge's mean times its weight, so
  the two part by a few units in the last place wherever blocks merge. The
  bank is held within ``EXACT`` of the exact fit, and no further from it on
  average than the transcription of scikit-learn's arithmetic, up to the
  rounding of the reads (PLAN 586 C4: over 46,540 rows of twenty forms,
  2.1e-15 at worst for both, the bank's mean error at or below the
  transcription's in every form). Both read the fit with the same
  arithmetic, so a row where the two fits agree reads the same double;
  where they part, each read is rounded once from nearly the same real
  number, and the two can land on neighbouring doubles either way. So the
  bank's summed error is held to the transcription's plus half a unit in
  the last place of each row where they part (``_slack``): a form whose
  clip pins most of the fit (``bounded``) parts on a dozen rows, and there
  the strict comparison was a coin toss on the data's last bits (a run
  under NumPy's baseline ``tanh``, a few ulps from its AVX2 one, failed it
  by 3.6e-17, a third of one ulp of 0.5).
- **scikit-learn against one of the two transcriptions, to the bit**, on
  every fit: so the transcription is scikit-learn's arithmetic, and the
  bank's gap to scikit-learn is measured and bounded (``GAP``).
- **Ties without a window and a decay**: pooled as they arrive, and a
  weight from one ``exp2`` of the clock; within ``1e-14`` of scikit-learn
  on targets of order 1 (measured 2.1e-15 at worst over ten seeds of each
  case, about 10 ulps of 1).

Then the kind through the bank: one chunk against many, a save going on to
the bit, rows of weight 0 and null targets, the withheld reason, the
refusals, and the state's cap as the rows go in, on both sides.
"""

from __future__ import annotations

import io
import math
import warnings
from fractions import Fraction
from typing import Any

import numpy as np
import polars as pl
import pytest
from sklearn.isotonic import IsotonicRegression

import ledger
from rheon import polars as rp

TIER = "mixed"

#: The most a prediction parts from scikit-learn's where the bank computes
#: scikit-learn's order but unfused, on targets of order 1: measured on
#: arm64 at 8.3e-16 at worst over ten seeds of each form (about 4 ulps of 1;
#: more ulps of a prediction near 0, whose ulp is smaller).
GAP = 2e-15

#: The most a prediction parts from the exact fit of the rows before it, on
#: targets of order 1 without a decay (a decayed weight is the oracle's
#: double, one ``exp2`` away from the bank's): about four units in the last
#: place of 1.
EXACT = 1e-15


def _same(a: float | None, b: float) -> bool:
    if a is None:
        return math.isnan(b)
    return np.float64(a).view(np.int64) == np.float64(b).view(np.int64) or (
        math.isnan(a) and math.isnan(b)
    )


def _fma(a: float, b: float, c: float) -> float:
    """``a * b + c`` with one rounding: ``math.fma`` where Python has it (3.13
    on), else the exact rational result rounded once, which is the same
    correctly rounded value."""
    if hasattr(math, "fma"):
        return math.fma(a, b, c)
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def _mul_add(a: float, b: float, c: float, fused: bool) -> float:
    return _fma(a, b, c) if fused else a * b + c


def _pava(x: list[float], w: list[float], fused: bool) -> list[float]:
    """scipy's ``pava`` (Busing 2022, Algorithm 1), line for line."""
    x, w = list(x), list(w)
    n = len(x)
    r = [-1] * (n + 1)
    r[0] = 0
    if n > 1:
        r[1] = 1
    b = 0
    xb_prev, wb_prev = x[0], w[0]
    i = 1
    while i < n:
        b += 1
        xb, wb = x[i], w[i]
        if xb_prev >= xb:
            b -= 1
            sb = _mul_add(wb_prev, xb_prev, wb * xb, fused)
            wb += wb_prev
            xb = sb / wb
            while i < n - 1 and xb >= x[i + 1]:
                i += 1
                sb = _mul_add(w[i], x[i], sb, fused)
                wb += w[i]
                xb = sb / wb
            while b > 0 and x[b - 1] >= xb:
                b -= 1
                sb = _mul_add(w[b], x[b], sb, fused)
                wb += w[b]
                xb = sb / wb
        x[b] = xb_prev = xb
        w[b] = wb_prev = wb
        r[b + 1] = i + 1
        i += 1
    f = n - 1
    for k in range(b, -1, -1):
        t = r[k]
        for j in range(f, t - 1, -1):
            x[j] = x[k]
        f = t - 1
    return x


def _fit(
    rows: list[tuple[float, float, float]], cfg: dict[str, Any], fused: bool
) -> tuple[list[float], list[float]]:
    """scikit-learn's ``_build_y`` in longhand: the distinct ``x`` and the
    fit there."""
    rows = sorted((r for r in rows if r[2] > 0), key=lambda r: (r[0], r[1]))
    ux: list[float] = []
    uy: list[float] = []
    uw: list[float] = []
    if not rows:
        return ux, uy
    cx, cy, cw = rows[0][0], 0.0, 0.0
    for x, y, w in rows:
        if x != cx:
            ux.append(cx)
            uw.append(cw)
            uy.append(cy / cw)
            cx, cw, cy = x, w, y * w
        else:
            cw += w
            cy = _mul_add(y, w, cy, fused)
    ux.append(cx)
    uw.append(cw)
    uy.append(cy / cw)
    if cfg.get("increasing", True):
        fy = _pava(uy, uw, fused)
    else:
        fy = _pava(uy[::-1], uw[::-1], fused)[::-1]
    lo = cfg.get("y_min")
    hi = cfg.get("y_max")
    lo = -math.inf if lo is None else lo
    hi = math.inf if hi is None else hi
    return ux, [min(max(v, lo), hi) for v in fy]


def _exact(
    rows: list[tuple[float, float, float]], cfg: dict[str, Any], x: float
) -> Fraction | None:
    """The isotonic fit of ``rows`` read at ``x`` in exact rationals: ties
    pooled, pool-adjacent-violators, the clip, ``numpy.interp``'s line and
    scikit-learn's bounds; ``None`` where scikit-learn reads NaN."""
    rows = sorted((r for r in rows if r[2] > 0), key=lambda r: (r[0], r[1]))
    if not rows:
        return None
    pts: list[list[Any]] = []
    for rx, ry, rw in rows:
        if pts and pts[-1][0] == rx:
            pts[-1][1] += Fraction(rw)
            pts[-1][2] += Fraction(ry) * Fraction(rw)
        else:
            pts.append([rx, Fraction(rw), Fraction(ry) * Fraction(rw)])
    inc = cfg.get("increasing", True)
    blocks: list[list[Any]] = []
    for _, w, sy in pts if inc else pts[::-1]:
        blocks.append([w, sy, 1])
        while len(blocks) > 1 and blocks[-2][1] / blocks[-2][0] >= blocks[-1][1] / blocks[-1][0]:
            w2, s2, c2 = blocks.pop()
            blocks[-1][0] += w2
            blocks[-1][1] += s2
            blocks[-1][2] += c2
    fy = [b[1] / b[0] for b in blocks for _ in range(b[2])]
    if not inc:
        fy = fy[::-1]
    lo, hi = cfg.get("y_min"), cfg.get("y_max")
    fy = [v if lo is None else max(v, Fraction(lo)) for v in fy]
    fy = [v if hi is None else min(v, Fraction(hi)) for v in fy]
    fx = [p[0] for p in pts]
    if len(fx) == 1:
        return fy[0]
    if cfg.get("out_of_bounds", "nan") == "clip":
        x = min(max(x, fx[0]), fx[-1])
    elif x < fx[0] or x > fx[-1]:
        return None
    j = int(np.searchsorted(fx, x, side="right")) - 1
    if j == len(fx) - 1 or fx[j] == x:
        return fy[j]
    slope = (fy[j + 1] - fy[j]) / (Fraction(fx[j + 1]) - Fraction(fx[j]))
    return slope * (Fraction(x) - Fraction(fx[j])) + fy[j]


def _read(fx: list[float], fy: list[float], x: float, oob: str, fused: bool) -> float:
    """scikit-learn's ``predict``: ``interp1d`` handing ``numpy.interp``
    a one-dimensional fit, ``nan`` or ``clip`` beyond it."""
    n = len(fx)
    if n == 0:
        return math.nan
    if n == 1:
        return fy[0]
    if oob == "clip":
        x = min(max(x, fx[0]), fx[-1])
    elif x < fx[0] or x > fx[-1]:
        return math.nan
    if x == fx[-1]:
        return fy[-1]
    j = int(np.searchsorted(fx, x, side="right")) - 1
    if fx[j] == x:
        return fy[j]
    slope = (fy[j + 1] - fy[j]) / (fx[j + 1] - fx[j])
    r = _mul_add(slope, x - fx[j], fy[j], fused)
    if math.isnan(r):
        r = _mul_add(slope, x - fx[j + 1], fy[j + 1], fused)
        if math.isnan(r) and fy[j] == fy[j + 1]:
            r = fy[j]
    return r


def _sklearn(rows: list[tuple[float, float, float]], cfg: dict[str, Any], x: float) -> float:
    rows = [r for r in rows if r[2] > 0]
    if not rows:
        return math.nan
    a = np.array(rows)
    ir = IsotonicRegression(
        increasing=cfg.get("increasing", True),
        y_min=cfg.get("y_min"),
        y_max=cfg.get("y_max"),
        out_of_bounds=cfg.get("out_of_bounds", "nan"),
    ).fit(a[:, 0], a[:, 1], sample_weight=a[:, 2])
    return float(ir.predict(np.array([x]))[0])


def _errors(cfg: dict[str, Any], df: pl.DataFrame) -> tuple[list[float], list[float], float]:
    """Each row's distance from the exact fit of the rows before it, the
    bank's and the unfused transcription's, and the slack of their sums:
    half an ulp of the exact value on each row where the two reads part."""
    s = rp.spec.isotonic(
        "i", targets=["y"], features=["x"], weight="w", clock="t", gap_cap=10.0, **cfg
    )
    out = _out(s, df)
    oob = cfg.get("out_of_bounds", "nan")
    x = df["x"].to_list()
    bank, longhand, slack = [], [], 0.0
    for i, p in enumerate(out["pred_y"].to_list()):
        past = _past(df, i, cfg)
        exact = _exact(past, cfg, x[i])
        fx, fy = _fit(past, cfg, fused=False)
        want = _read(fx, fy, x[i], oob, fused=False)
        if exact is None:
            assert p is None and math.isnan(want), (i, p, want)
            continue
        assert p is not None, i
        bank.append(float(abs(Fraction(p) - exact)))
        longhand.append(float(abs(Fraction(want) - exact)))
        if p != want:
            slack += 0.5 * math.ulp(float(exact))
    return bank, longhand, slack


def _frame(n: int, seed: int, *, levels: int = 0, weighted: bool = True) -> pl.DataFrame:
    """A score with a monotone trend in its target, continuous or on
    ``levels`` values (repeated), weights 1 or varied, a clock with uneven
    steps."""
    rng = np.random.default_rng(573_000 + seed)
    u = rng.uniform(0.0, 1.0, n)
    x = np.floor(u * levels) * 0.37 if levels else u * 10.0
    y = np.tanh(x - 3.0) + rng.normal(0.0, 0.4, n)
    w = rng.uniform(0.25, 1.5, n) if weighted else np.ones(n)
    t = np.cumsum(rng.integers(1, 4, n)).astype(float)
    return pl.DataFrame({"t": t, "x": x, "y": y, "w": w})


def _out(spec: dict[str, Any], df: pl.DataFrame) -> pl.DataFrame:
    return rp.ModelBank([spec]).fit_predict(df).unnest(spec["name"])


def _past(
    df: pl.DataFrame, i: int, cfg: dict[str, Any], half_life: float | None = None
) -> list[tuple[float, float, float]]:
    """The rows row ``i`` is predicted from, with their weights: every row
    before it, or a window's, each weight times its decay to the last."""
    t = df["t"].to_list()
    x, y, w = df["x"].to_list(), df["y"].to_list(), df["w"].to_list()
    keep = [k for k in range(i) if w[k] > 0 and y[k] is not None]
    if cfg.get("window_rows"):
        keep = keep[-cfg["window_rows"] :]
    if cfg.get("window_size"):
        span = cfg["window_size"]
        both = cfg.get("closed") == "both"
        keep = [k for k in keep if (t[i] - t[k] <= span if both else t[i] - t[k] < span)]
    last = max(keep) if keep else 0
    out = []
    for k in keep:
        d = 1.0 if half_life is None else 0.5 ** ((t[last] - t[k]) / half_life)
        out.append((x[k], y[k], w[k] * d))
    return out


def _late_past(
    df: pl.DataFrame, cfg: dict[str, Any], half_life: float | None
) -> list[list[tuple[float, float, float]]]:
    """The rows each row is predicted from, with their weights, where a
    target is known at its ``label``: learned just before the first row of
    weight above 0 at or after it, in the window by the row's own clock, and
    decayed by its age on it."""
    t, k = df["t"].to_list(), df["label"].to_list()
    x, y, w = df["x"].to_list(), df["y"].to_list(), df["w"].to_list()
    span, both = cfg.get("window_size", math.inf), cfg.get("closed") == "both"
    held: list[int] = []
    learned: list[int] = []
    out = []
    for i in range(df.height):
        if w[i] > 0:
            learned += [r for r in held if k[r] <= t[i]]
            held = [r for r in held if k[r] > t[i]]
        rows = [r for r in learned if (t[i] - t[r] <= span if both else t[i] - t[r] < span)]
        decay = [0.0 if half_life is None else (t[i] - t[r]) / half_life for r in rows]
        out.append([(x[r], y[r], w[r] * 0.5**d) for r, d in zip(rows, decay, strict=True)])
        if w[i] > 0 and y[i] is not None:
            held.append(i)
    return out


def _late_frame(n: int, seed: int) -> pl.DataFrame:
    """Targets known late, out of order, on features and targets that repeat:
    many a late row is learned behind a younger one equal to it in both. The
    clock is in quarters, so a row's age can be the window's size to the bit.
    Weights vary and some are 0, and some targets are null."""
    rng = np.random.default_rng([909, seed])
    t = np.cumsum(rng.integers(0, 9, n)) / 4
    late = rng.integers(1, 30, n) / 4 * (rng.random(n) < 0.6)
    x = rng.integers(0, 4, n).astype(float)
    y = np.round(0.6 * x + rng.normal(size=n))
    w = rng.choice([0.0, 0.5, 1.0, 2.0, 3.5], n, p=[0.1, 0.2, 0.3, 0.2, 0.2])
    df = pl.DataFrame({"t": t, "x": x, "y": y, "w": w, "label": t + late})
    return df.with_columns(y=pl.when(pl.Series(rng.random(n) < 0.1)).then(None).otherwise("y"))


LATE: dict[str, tuple[dict[str, Any], float | None]] = {
    "window": ({"window_size": 6.0, "out_of_bounds": "clip"}, None),
    "window_decayed": ({"window_size": 6.0, "out_of_bounds": "clip"}, 4.0),
    "window_both": ({"window_size": 6.0, "closed": "both", "out_of_bounds": "clip"}, 4.0),
    "window_decreasing": ({"window_size": 6.0, "increasing": False}, 5.0),
    "no_window": ({"out_of_bounds": "clip"}, 4.0),
}


def _late_spec(form: str, **more: Any) -> dict[str, Any]:
    cfg, half_life = LATE[form]
    more |= cfg if half_life is None else {**cfg, "half_life": half_life}
    return rp.spec.isotonic(
        "i",
        targets=["y"],
        features=["x"],
        weight="w",
        clock="t",
        label_clock="label",
        gap_cap=100.0,
        min_weight=0.0,
        **more,
    )


FORMS: dict[str, dict[str, Any]] = {
    "plain": {},
    "decreasing_clip": {"increasing": False, "out_of_bounds": "clip"},
    "bounded": {"y_min": -0.6, "y_max": 0.5, "out_of_bounds": "clip"},
    "rows": {"window_rows": 40},
    "clock": {"window_size": 30.0},
    "clock_both": {"window_size": 30.0, "closed": "both", "increasing": False},
}


class TestAgainstScikitLearn:
    @pytest.mark.parametrize("form", list(FORMS))
    def test_each_row_is_the_exact_fit_of_the_rows_before_it_within_rounding(
        self, form: str
    ) -> None:
        """No repeated feature without a window; a window repeats them. The
        bank within ``EXACT`` of the exact fit, and on average no further
        from it than scikit-learn's arithmetic in longhand."""
        cfg = FORMS[form]
        windowed = "window_rows" in cfg or "window_size" in cfg
        df = _frame(400, 1, levels=17 if windowed else 0)
        bank, longhand, slack = _errors(cfg, df)
        assert max(bank) <= EXACT, (form, max(bank))
        assert sum(bank) <= sum(longhand) + slack, (form, sum(bank), sum(longhand), slack)

    @pytest.mark.extended(reason="Three perturbed-target seeds over 400 exact rational fits.")
    @pytest.mark.parametrize("seed", [3, 6, 10])
    def test_the_read_slack_admits_the_last_bits_of_the_data_and_not_a_worse_fit(
        self, seed: int
    ) -> None:
        """``bounded``, its targets each moved one ulp up or down on three
        rows in ten, as another CPU path's ``tanh`` moves them (on arm64,
        seed 10 fails the strict comparison and seed 6 is the bank's widest
        lead of twelve). Inside: the bank within the slack of the
        transcription. Outside: reads two ulps further from the exact fit on
        each row where the two part, a fit rounded worse than
        scikit-learn's, are not."""
        cfg = FORMS["bounded"]
        df = _frame(400, 1, levels=0)
        rng = np.random.default_rng(seed)
        y = df["y"].to_numpy()
        moved = rng.random(len(y)) < 0.3
        toward = np.where(rng.random(len(y)) < 0.5, np.inf, -np.inf)
        df = df.with_columns(y=pl.Series(np.where(moved, np.nextafter(y, toward), y)))
        bank, longhand, slack = _errors(cfg, df)
        assert slack > 0.0, seed
        assert sum(bank) <= sum(longhand) + slack, (seed, sum(bank), sum(longhand), slack)
        # Half an ulp a parting row is the slack, so two ulps is four slacks.
        worse = sum(bank) + 4.0 * slack
        assert worse > sum(longhand) + slack, (seed, sum(bank), sum(longhand), slack)

    @pytest.mark.parametrize("form", list(FORMS))
    def test_scikit_learn_is_a_transcription_and_the_gap_is_its_fused_rounding(
        self, form: str
    ) -> None:
        cfg = FORMS[form]
        windowed = "window_rows" in cfg or "window_size" in cfg
        df = _frame(300, 2, levels=11 if windowed else 0)
        s = rp.spec.isotonic(
            "i", targets=["y"], features=["x"], weight="w", clock="t", gap_cap=10.0, **cfg
        )
        out = _out(s, df)
        oob = cfg.get("out_of_bounds", "nan")
        x = df["x"].to_list()
        worst = 0.0
        for i, p in enumerate(out["pred_y"].to_list()):
            past = _past(df, i, cfg)
            sk = _sklearn(past, cfg, x[i])
            reads = []
            for fused in (False, True):
                fx, fy = _fit(past, cfg, fused)
                reads.append(_read(fx, fy, x[i], oob, fused))
            assert any(_same(r, sk) for r in reads), (form, i, sk, reads)
            if math.isnan(sk):
                assert p is None, (form, i)
            else:
                assert p is not None, (form, i)
                worst = max(worst, abs(p - sk))
        assert worst <= GAP, (form, worst)

    @pytest.mark.parametrize(
        ("levels", "half_life"),
        [(9, None), (0, 25.0), (9, 25.0), (9, 3.0)],
    )
    def test_ties_and_a_decay_agree_within_their_rounding(
        self, levels: int, half_life: float | None
    ) -> None:
        """A tie pooled as it arrives and a weight from one ``exp2`` of the
        clock: scikit-learn's fit on the decayed weights within 1e-14."""
        df = _frame(500, 3, levels=levels)
        common: dict[str, Any] = {} if half_life is None else {"half_life": half_life}
        s = rp.spec.isotonic(
            "i", targets=["y"], features=["x"], weight="w", clock="t", gap_cap=10.0, **common
        )
        out = _out(s, df)
        x = df["x"].to_list()
        worst = 0.0
        for i, p in enumerate(out["pred_y"].to_list()):
            sk = _sklearn(_past(df, i, {}, half_life), {}, x[i])
            if math.isnan(sk):
                assert p is None, i
                continue
            assert p is not None, i
            worst = max(worst, abs(p - sk))
        assert worst < 1e-14, worst

    @pytest.mark.parametrize("closed", ["right", "both"])
    def test_a_decayed_window_is_scikit_learn_on_its_rows_weighted(self, closed: str) -> None:
        cfg = {"window_size": 25.0, "closed": closed}
        df = _frame(400, 4, levels=13)
        s = rp.spec.isotonic(
            "i",
            targets=["y"],
            features=["x"],
            weight="w",
            clock="t",
            gap_cap=10.0,
            half_life=10.0,
            **cfg,
        )
        out = _out(s, df)
        x = df["x"].to_list()
        for i, p in enumerate(out["pred_y"].to_list()):
            sk = _sklearn(_past(df, i, cfg, 10.0), cfg, x[i])
            if math.isnan(sk):
                assert p is None, i
            else:
                assert p is not None and abs(p - sk) <= 1e-14, (i, p, sk)

    @pytest.mark.parametrize("form", list(LATE))
    def test_late_targets_are_scikit_learn_on_the_rows_known(self, form: str) -> None:
        """Each row is scikit-learn's fit on the rows whose target is known by
        it, though they are learned out of the clock's order."""
        cfg, half_life = LATE[form]
        behind = 0
        for seed in range(3):
            df = _late_frame(300, seed)
            out = _out(_late_spec(form), df)
            t, k, x, y, w = (df[c].to_list() for c in ("t", "label", "x", "y", "w"))
            past = _late_past(df, cfg, half_life)
            for i, p in enumerate(out["pred_y"].to_list()):
                sk = _sklearn(past[i], cfg, x[i])
                if math.isnan(sk):
                    assert p is None, (seed, i, p)
                else:
                    assert p is not None and abs(p - sk) <= 1e-14, (seed, i, p, sk)
            # Late rows learned behind a younger one that differs from them in
            # its weight alone: the window has to tell the two apart.
            behind += sum(
                t[r] < t[q] and k[q] < k[r] < t[r] + 6.0
                for r in range(df.height)
                for q in range(r + 1, min(r + 40, df.height))
                if (x[r], y[r]) == (x[q], y[q]) and 0.0 < w[r] != w[q] > 0.0
            )
        assert behind > 20, behind

    def test_two_targets_are_fitted_each_on_its_own_rows(self) -> None:
        df = _frame(300, 5).with_columns(
            z=pl.when(pl.int_range(pl.len()) % 3 == 0).then(None).otherwise(-pl.col("y"))
        )
        s = rp.spec.isotonic(
            "i", targets=["y", "z"], features=["x"], increasing=False, out_of_bounds="clip"
        )
        out = _out(s, df)
        x, z = df["x"].to_list(), df["z"].to_list()
        for i, p in enumerate(out["pred_z"].to_list()):
            past = [(x[k], z[k], 1.0) for k in range(i) if z[k] is not None]
            want = _exact(past, {"increasing": False, "out_of_bounds": "clip"}, x[i])
            if want is None:
                assert p is None, i
                continue
            assert p is not None and abs(Fraction(p) - want) <= EXACT, i


class TestTheKind:
    def test_the_outputs(self) -> None:
        df = _frame(50, 6)
        out = _out(rp.spec.isotonic("i", targets=["y"], features=["x"]), df)
        fields = [c for c in out.columns if c not in df.columns]
        assert fields == ["pred_y", "resid_y", "weight_sum", "settled_frac", "withheld_reason"]
        assert out["weight_sum"].to_list() == list(map(float, range(50)))

    def test_a_feature_beyond_the_rows_is_withheld_as_not_identified(self) -> None:
        df = pl.DataFrame(
            {"x": [1.0, 2.0, 0.5, 1.5, 3.0, 1.2], "y": [0.0, 1.0, 0.2, 0.8, 1.0, 0.1]}
        )
        out = _out(rp.spec.isotonic("i", targets=["y"], features=["x"]), df)
        # Row 0 has no rows; row 1 one point, read everywhere; row 2 at 0.5
        # is below 1 and 2; row 4 at 3 is above every row.
        assert out["pred_y"].is_null().to_list() == [True, False, True, False, True, False]
        reasons = out["withheld_reason"].cast(pl.String).to_list()
        assert reasons == ["not_identified", None, "not_identified", None, "not_identified", None]
        clip = _out(rp.spec.isotonic("i", targets=["y"], features=["x"], out_of_bounds="clip"), df)
        assert clip["pred_y"].is_null().to_list() == [True] + [False] * 5

    @pytest.mark.parametrize("form", ["plain", "rows", "clock_both"])
    def test_one_chunk_and_many_give_the_same_output(self, form: str) -> None:
        df = _frame(1_200, 7, levels=40).with_columns(g=pl.col("t").cast(pl.Int64) % 3)
        s = rp.spec.isotonic(
            "i",
            targets=["y"],
            features=["x"],
            weight="w",
            clock="t",
            gap_cap=10.0,
            group="g",
            **FORMS[form],
        )
        one = rp.ModelBank([s]).fit_predict(df)
        bank = rp.ModelBank([s])
        many = pl.concat([bank.fit_predict(df.slice(i, 7)) for i in range(0, 1_200, 7)])
        assert one.equals(many, null_equal=True)

    @pytest.mark.parametrize("form", ["window_decayed", "window_both"])
    def test_late_targets_in_many_chunks_and_across_loads(self, form: str) -> None:
        """With the diagnostics that score a prediction, of a row whose label
        comes too late for the window too."""
        df = _late_frame(200, 9)
        s = _late_spec(form, emit_metrics=True, emit_zscore=True, conformal=0.9)
        too_late = (df["label"] - df["t"] > 6.0) & (df["w"] > 0) & df["y"].is_not_null()
        assert too_late.sum() > 5
        one = rp.ModelBank([s]).fit_predict(df)
        many, loaded = rp.ModelBank([s]), rp.ModelBank([s])
        chunks, rows = [], []
        for i in range(0, df.height, 7):
            chunks.append(many.fit_predict(df[i : i + 7]))
        for i in range(df.height):
            rows.append(loaded.fit_predict(df[i : i + 1]))
            state = loaded.save_bytes()
            loaded = rp.ModelBank.load(state, specs=[s])
            assert loaded.save_bytes() == state, i
        assert one.equals(pl.concat(chunks), null_equal=True)
        assert one.equals(pl.concat(rows), null_equal=True)

    @pytest.mark.parametrize("form", ["plain", "rows", "clock"])
    def test_a_save_goes_on_to_the_bit(self, form: str) -> None:
        df = _frame(900, 8, levels=30)
        s = rp.spec.isotonic(
            "i",
            targets=["y"],
            features=["x"],
            weight="w",
            clock="t",
            gap_cap=10.0,
            half_life=40.0,
            **FORMS[form],
        )
        for cut in (1, 333, 899):
            a = rp.ModelBank([s])
            a.fit_predict(df.slice(0, cut))
            buf = io.BytesIO()
            a.save(buf)
            b = rp.ModelBank.load_bytes(buf.getvalue(), specs=[s])
            rest = df.slice(cut)
            assert a.fit_predict(rest).equals(b.fit_predict(rest), null_equal=True), cut

    @pytest.mark.parametrize("form", ["plain", "rows", "clock"])
    def test_a_zero_weight_row_learns_nothing_and_is_still_read(self, form: str) -> None:
        df = _frame(600, 9, levels=20).with_columns(
            w=pl.when(pl.int_range(pl.len()) % 5 == 2).then(0.0).otherwise(pl.col("w"))
        )
        s = rp.spec.isotonic("i", targets=["y"], features=["x"], weight="w", **FORMS[form])
        full = _out(s, df)
        keep = (df["w"] > 0).to_numpy()
        thin = _out(s, df.filter(pl.Series(keep)))
        assert full.filter(pl.Series(keep)).equals(thin, null_equal=True)
        assert full.filter(pl.Series(~keep))["pred_y"].drop_nulls().len() > 100

    def test_the_scale_of_the_weights_moves_only_weight_sum(self) -> None:
        df = _frame(300, 10, levels=12)
        s = rp.spec.isotonic("i", targets=["y"], features=["x"], weight="w", half_life=30.0)
        a = _out(s, df)
        b = _out(s, df.with_columns(pl.col("w") * 1024.0))
        assert a["pred_y"].equals(b["pred_y"], null_equal=True)


class TestRefusals:
    @pytest.mark.parametrize("features", [[], ["x", "z"]])
    def test_one_feature_exactly(self, features: list[str]) -> None:
        with pytest.raises((ValueError, TypeError), match="one"):
            rp.spec.isotonic("i", targets=["y"], features=features)

    @pytest.mark.parametrize(
        ("kw", "says"),
        [
            ({"y_min": 1.0, "y_max": 0.0}, "y_min"),
            ({"y_max": math.inf}, "y_max"),
            ({"out_of_bounds": "raise"}, "out_of_bounds"),
            ({"window_rows": 0}, "window_rows"),
            ({"window_rows": 5, "window_size": 5.0}, "window_rows"),
            ({"closed": "both"}, "window_size"),
            ({"window_size": 0.0}, "window_size"),
            ({"max_state_bytes": 0}, "max_state_bytes"),
        ],
    )
    def test_each_bad_setting_is_refused_by_name(self, kw: dict[str, Any], says: str) -> None:
        with pytest.raises(ValueError, match=says):
            rp.spec.isotonic("i", targets=["y"], features=["x"], **kw)

    @pytest.mark.parametrize("rows", [6_000, 6_600])
    def test_a_row_window_against_the_cap_at_the_call(self, rows: int) -> None:
        """A row window holds 64 bytes a row for one target: 6,000 rows sit
        under 400,000 bytes with the header, 6,600 do not."""
        build = lambda: rp.spec.isotonic(  # noqa: E731
            "i", targets=["y"], features=["x"], window_rows=rows, max_state_bytes=400_000
        )
        if rows == 6_000:
            build()
        else:
            with pytest.raises(ValueError, match="max_state_bytes"):
                build()


class TestTheCap:
    def test_distinct_features_past_the_cap_stop_the_run_naming_it(self) -> None:
        """2,000 distinct scores are 80,000 bytes of points: past a cap of
        64 KB the run is refused; under one of 128 KB it runs, said once
        past half of it."""
        df = pl.DataFrame({"x": np.arange(2_000.0), "y": np.arange(2_000.0) % 7})
        tight = rp.spec.isotonic("i", targets=["y"], features=["x"], max_state_bytes=65_536)
        with pytest.raises(Exception, match="max_state_bytes"):
            rp.ModelBank([tight]).fit_predict(df)
        roomy = rp.spec.isotonic(
            "i", targets=["y"], features=["x"], out_of_bounds="clip", max_state_bytes=131_072
        )
        with pytest.warns(rp.ReadinessWarning, match="past half of max_state_bytes") as said:
            out = _out(roomy, df)
        assert len([w for w in said if "max_state_bytes" in str(w.message)]) == 1
        assert out["pred_y"].drop_nulls().len() == 1_999

    def test_a_rounded_score_stays_under_half_the_cap(self) -> None:
        """The other side: 50,000 rows of a score rounded to 3 places hold
        at most 1,001 points, 40,040 bytes, under half of 128 KB: nothing is
        said, and the fit calibrates."""
        rng = np.random.default_rng(11)
        x = rng.uniform(0.0, 1.0, 50_000).round(3)
        df = pl.DataFrame({"x": x, "y": (rng.uniform(0.0, 1.0, 50_000) < x).astype(float)})
        s = rp.spec.isotonic(
            "i",
            targets=["y"],
            features=["x"],
            half_life=2_000.0,
            out_of_bounds="clip",
            max_state_bytes=131_072,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", rp.ReadinessWarning)
            out = _out(s, df)
        assert out["pred_y"].drop_nulls().len() == 49_999
        # The calibrated probability tracks the score it was drawn from.
        tail = out.tail(10_000).with_columns(x=pl.Series(x[-10_000:]))
        assert (tail["pred_y"] - tail["x"]).abs().mean() < 0.05

    def test_continuous_feature_refusal_is_resumable_under_a_larger_cap(self) -> None:
        """A continuous feature refused by ``max_state_bytes`` leaves the bank
        at its prior chunk; saving and loading under a larger cap resumes to
        the exact same predictions as an uninterrupted run."""
        rng = np.random.default_rng(7)
        x = rng.uniform(0.0, 1.0, 2_000)
        y = (rng.uniform(0.0, 1.0, 2_000) < x).astype(float)
        df = pl.DataFrame({"x": x, "y": y})
        tight = rp.spec.isotonic(
            "i", targets=["y"], features=["x"], out_of_bounds="clip", max_state_bytes=65_536
        )
        roomy = rp.spec.isotonic(
            "i", targets=["y"], features=["x"], out_of_bounds="clip", max_state_bytes=131_072
        )
        bank = rp.ModelBank([tight])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", rp.ReadinessWarning)
            head = bank.fit_predict(df.slice(0, 1_000))
            with pytest.raises(Exception, match="max_state_bytes"):
                bank.fit_predict(df.slice(1_000))
            resumed = rp.ModelBank.load_bytes(bank.save_bytes(), specs=[roomy])
            tail = resumed.fit_predict(df.slice(1_000))
            whole = rp.ModelBank([roomy]).fit_predict(df)
        assert pl.concat([head, tail]).equals(whole, null_equal=True)

    def test_isotonic_docstring_warns_about_continuous_x_at_top(self) -> None:
        """``rp.spec.isotonic``'s opening docstring tells readers before the
        parameter list that a continuous feature needs a window or rounding."""
        doc = rp.spec.isotonic.__doc__ or ""
        top = doc.split(".. rubric:: Parameters")[0].lower()
        assert "continuous" in top and "window" in top and "round" in top


# --- fifty-seed oracle grid (oracles.toml: isotonic.isotonic) ----------------

GRID_SEEDS = range(50)
GRID_ROWS = 160

#: The core forms held against ``sklearn.isotonic.IsotonicRegression`` across
#: 50 seeds: ``(spec kwargs, feature levels [0 = continuous], half_life,
#: round-off floor)``. Every form agrees with scikit-learn to rounding
#: (FMA vs unfused on non-decay forms; plus ``exp2`` and tie-pooling order
#: under a decay). The round-off floors absorb platform/FMA differences while
#: catching any real drift.
GRID_FORMS: dict[str, tuple[dict[str, Any], int, float | None, float]] = {
    "plain": ({}, 0, None, 5e-15),
    "decreasing_clip": ({"increasing": False, "out_of_bounds": "clip"}, 0, None, 5e-15),
    "bounded": ({"y_min": -0.6, "y_max": 0.5, "out_of_bounds": "clip"}, 0, None, 5e-15),
    "window_rows": ({"window_rows": 40}, 17, None, 5e-15),
    "window_size": ({"window_size": 30.0}, 17, None, 5e-15),
    "half_life_ties": ({"half_life": 25.0}, 11, 25.0, 1e-14),
    "decayed_window": (
        {"window_size": 25.0, "closed": "both", "half_life": 10.0},
        13,
        10.0,
        1e-14,
    ),
}


def _grid_outputs(form: str, seed: int) -> tuple[pl.DataFrame, pl.Series]:
    cfg, levels, _, _ = GRID_FORMS[form]
    df = _frame(GRID_ROWS, 100 + seed, levels=levels)
    s = rp.spec.isotonic(
        "i", targets=["y"], features=["x"], weight="w", clock="t", gap_cap=10.0, **cfg
    )
    return df, _out(s, df)["pred_y"]


ledger.guard(
    "isotonic",
    lambda: [_grid_outputs(form, seed)[1] for form in GRID_FORMS for seed in GRID_SEEDS],
    oracles=["scikit-learn"],
    bits=52,
)


class TestFiftySeeds:
    """Each core form over seeds 0-49 of 160 rows against
    ``sklearn.isotonic.IsotonicRegression``, recorded in ``oracles.toml`` as
    ``isotonic.isotonic.*``."""

    @pytest.mark.oracle_grid(
        reason="50 seeds x 7 core isotonic forms held row by row against scikit-learn"
    )
    @pytest.mark.parametrize("form", list(GRID_FORMS))
    def test_fifty_seeds_against_scikit_learn(self, form: str) -> None:
        cfg, _, half_life, floor = GRID_FORMS[form]
        errs: list[float] = []
        for seed in GRID_SEEDS:
            df, pred = _grid_outputs(form, seed)
            x = df["x"].to_list()
            worst = 0.0
            for i, p in enumerate(pred.to_list()):
                sk = _sklearn(_past(df, i, cfg, half_life), cfg, x[i])
                if math.isnan(sk):
                    assert p is None, (form, seed, i)
                else:
                    assert p is not None, (form, seed, i)
                    worst = max(worst, abs(p - sk))
            errs.append(worst)
        ledger.record("isotonic", form, errs, floor=floor)
        assert max(errs) <= floor, (form, max(errs))


def test_near_equal_features_are_two_points_where_scikit_learn_pools_them():
    """scikit-learn pools feature values within 1e-15 of each other; this
    model pools equal values only (review 584 M20-15): `0.1 + 0.2` and `0.3`
    are one point to scikit-learn and two here, so the fits differ exactly
    there and agree on values apart."""
    x = [0.1 + 0.2, 0.3, 1.0, 2.0]
    y = [3.0, 1.0, 5.0, 6.0]
    sk = IsotonicRegression(out_of_bounds="clip").fit(np.array(x), np.array(y))
    assert len(sk.X_thresholds_) == 3
    df = pl.DataFrame({"x": x + [0.3, 0.1 + 0.2], "y": y + [None, None]})
    s = rp.spec.isotonic("i", targets=["y"], features=["x"])
    out = rp.ModelBank([s]).fit_predict(df)["i"].struct.unnest()["pred_y"].to_list()
    # Read at each of the two near-equal values after the four rows: two
    # points here (1 at 0.3, 3 just above it, in order), one (their mean)
    # there.
    assert out[-2] == pytest.approx(1.0) and out[-1] == pytest.approx(3.0)
    assert float(sk.predict([0.3])[0]) == pytest.approx(2.0)
