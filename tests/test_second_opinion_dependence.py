"""``ewridge`` at ``ridge = 0`` on columns with an exact dependence, held to
least squares by three libraries.

A column that repeats another, or is a line or a sum of others, leaves the
normal equations singular up to the rounding of their sums. The coefficients
are then not identified, but the prediction is, on every row that obeys the
dependence: all least-squares solutions agree there. So the fit is served,
and is the solution of the least norm in units of each column's spread, which
is where a ridge on standardized columns goes as it goes to 0:

- the prediction on every row against numpy's ``lstsq`` (an SVD),
  scikit-learn's ``LinearRegression`` (LAPACK's ``gelsd``) and statsmodels'
  ``OLS`` (a pseudo-inverse), each on the rows before it;
- the coefficients against ``lstsq``'s on the standardized columns.

Before, the last bits of the sums decided whether such a row was served or
withheld, and beside a column of a small unit the served ones were wrong by
up to 1.7 standard deviations of the target.

A pair of columns closer than about 1e-7 of their spread is, to a solve of a
Gram held in doubles, one column. The fit on their common part is served where
the target does not depend on their difference, and withheld where the sums
show that it does; past about 1e-9 they show nothing.
``TestNearDuplicates`` holds each side.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

from rheon import polars as rp

TIER = "mixed"

N = 90
#: Rows learned before a row is compared: past the unknowns of every design
#: here, and past the default noise gate.
WARM = 30

DESIGNS = ["copy", "affine", "parts", "dummies", "constant", "small_unit"]


def _design(kind: str, n: int = N, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Columns with one exact dependence, among themselves or with the
    intercept, and a target on them."""
    rng = np.random.default_rng(seed)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    y = 1.0 + a - 0.5 * b + 0.3 * rng.standard_normal(n)
    # Quarters, so that the parts' sum is exact.
    q, r = np.round(a * 4) / 4, np.round(b * 4) / 4
    level = rng.integers(0, 3, n)
    columns: dict[str, list[np.ndarray]] = {
        "copy": [a, b, a],
        "affine": [a, b, 100.0 * a + 3.0],
        "parts": [q, r, q + r],
        "dummies": [(level == j).astype(float) for j in range(3)],
        "constant": [a, np.full(n, 5.0), b],
        "small_unit": [a, 1e-7 * b, a],
    }
    return np.column_stack(columns[kind]), y


def _frame(x: np.ndarray, y: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({**{f"x{i}": x[:, i] for i in range(x.shape[1])}, "y": y})


def _spec(k: int, **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict(
        targets=["y"],
        features=[f"x{i}" for i in range(k)],
        half_life=float("inf"),
        ridge=0.0,
        solve_every=0,
        coef_every=1,
    )
    return rp.spec.ewridge("m", **{**base, **kw})


def _run(spec: dict[str, Any], df: pl.DataFrame) -> tuple[pl.DataFrame, rp.ModelBank]:
    bank = rp.ModelBank([spec])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rp.ReadinessWarning)
        out = bank.fit_predict(df)["m"].struct.unnest()
    return out, bank


def _failures(bank: rp.ModelBank) -> int:
    return int(bank.solve_failures()["solve_failures"].sum())


def _spread(x: np.ndarray, intercept: bool) -> np.ndarray:
    """Each column's standard deviation, its root mean square through the
    origin; 1 for a column with none."""
    s = np.sqrt((((x - x.mean(0)) if intercept else x) ** 2).mean(0))
    return np.where(s > 0, s, 1.0)


def _least_squares(x: np.ndarray, y: np.ndarray, intercept: bool) -> np.ndarray:
    """``lstsq``'s coefficients of the least norm in units of the columns'
    spreads, the intercept (left out of the norm) first."""
    s = _spread(x, intercept)
    mx, my = (x.mean(0), y.mean()) if intercept else (np.zeros(x.shape[1]), 0.0)
    b = np.linalg.lstsq((x - mx) / s, y - my, rcond=1e-10)[0] / s
    return np.concatenate([[my - mx @ b], b])


def _predictions(x: np.ndarray, y: np.ndarray, row: np.ndarray, intercept: bool) -> list[float]:
    """The row's prediction by each library, fitted on ``x`` and ``y`` in
    units of the columns' spreads."""
    s = _spread(x, intercept)
    beta = _least_squares(x, y, intercept)
    sk = LinearRegression(fit_intercept=intercept).fit(x / s, y)
    z = np.column_stack([np.ones(len(x)), x / s]) if intercept else x / s
    zr = np.concatenate([[1.0], row / s]) if intercept else row / s
    ols = sm.OLS(y, z).fit(method="pinv")
    return [
        float(beta[0] + row @ beta[1:]),
        float(sk.predict((row / s)[None])[0]),
        float(zr @ ols.params),
    ]


FORMS: list[dict[str, Any]] = [
    {},
    {"standardize": True},
    {"ridge_scale": "sum"},
    {"fit_intercept": False},
    {"fit_intercept": False, "standardize": True},
]


class TestDependentColumnsAreServed:
    """Every row past the warm-up is served, by the least-squares fit of the
    rows before it."""

    @pytest.mark.parametrize("form", FORMS, ids=str)
    @pytest.mark.parametrize("kind", DESIGNS)
    def test_every_row_is_the_least_squares_prediction(self, kind, form):
        x, y = _design(kind)
        intercept = form.get("fit_intercept", True)
        out, bank = _run(_spec(x.shape[1], **form), _frame(x, y))
        pred = out["pred_y"].to_numpy()
        reasons = out["withheld_reason"].cast(pl.String).to_list()
        assert "ill_conditioned" not in reasons
        assert reasons[WARM:] == [None] * (N - WARM)
        # Without the intercept the dependences on it are none, and a column
        # with no spread is left out by `standardize` before the solve.
        dependent = intercept or kind not in ("affine", "dummies", "constant")
        if kind == "constant" and form.get("standardize"):
            dependent = False
        assert (_failures(bank) >= N - WARM) == dependent
        for i in range(WARM, N):
            for want in _predictions(x[:i], y[:i], x[i], intercept):
                assert abs(pred[i] - want) <= 1e-9 * y.std(), (i, pred[i], want)

    @pytest.mark.parametrize("standardize", [False, True])
    @pytest.mark.parametrize("closed", ["right", "both"])
    def test_a_dependence_inside_a_window_alone(self, closed, standardize):
        # The pair is equal on the middle rows only, and a third column is
        # still there: each window of those is singular, and those around it
        # are not.
        rng = np.random.default_rng(12)
        n, w = 160, 24
        x = rng.standard_normal((n, 3))
        x[50:110, 1] = x[50:110, 0]
        x[50:110, 2] = 2.0
        y = 0.5 + x @ [1.0, -0.4, 0.3] + 0.2 * rng.standard_normal(n)
        spec = _spec(
            3, window_size=float(w), closed=closed, standardize=standardize,
            max_error_inflation=float("inf"),
        )  # fmt: skip
        out, _ = _run(spec, _frame(x, y))
        pred = out["pred_y"].to_numpy()
        assert "ill_conditioned" not in out["withheld_reason"].cast(pl.String).to_list()
        held = w - (closed == "right")
        for i in range(50 + held, 110):
            beta = _least_squares(x[i - held : i], y[i - held : i], True)
            assert abs(pred[i] - beta[0] - x[i] @ beta[1:]) <= 1e-9 * y.std(), i

    @pytest.mark.parametrize("standardize", [False, True])
    @pytest.mark.parametrize("kind", ["copy", "affine", "parts", "dummies", "small_unit"])
    def test_the_coefficients_are_those_of_the_least_norm(self, kind, standardize):
        x, y = _design(kind)
        out, _ = _run(_spec(x.shape[1], standardize=standardize), _frame(x, y))
        got, want = np.array(out["coef"][-1]), _least_squares(x, y, True)
        s = _spread(x, True)
        # Along the dependence the solve keeps the rounding over its raise,
        # about four digits; across it, nine.
        np.testing.assert_allclose(got[1:] * s, want[1:] * s, atol=1e-2)
        if kind == "copy":
            assert got[1] + got[3] == pytest.approx(want[1] + want[3], abs=1e-9)
            assert out["support_coef"][-1].to_list()[1:] == pytest.approx([0.5, 1, 0.5], abs=1e-3)

    @pytest.mark.extended(reason="200,000 rows of a dependent design, solved on 2,000 of them")
    def test_a_long_stream_keeps_the_dependence(self):
        # The sums' rounding grows with the rows; the raise stays past it.
        # That rounding is itself a small raise, so some of the solves pass
        # as given: the predictions are the same whichever is made.
        n = 200_000
        rng = np.random.default_rng(8)
        a, b = rng.standard_normal(n), rng.standard_normal(n)
        x = np.column_stack([a, b, 100.0 * a + 3.0])
        y = 1.0 + a - 0.5 * b + rng.standard_normal(n)
        schedule: dict[str, Any] = dict(solve_every=100, max_rows_between_solves=100, coef_every=0)
        out, bank = _run(_spec(3, **schedule), _frame(x, y))
        alone, whole = _run(_spec(2, **schedule), _frame(x[:, :2], y))
        assert "ill_conditioned" not in out["withheld_reason"].cast(pl.String).to_list()
        assert _failures(bank) > 1_000 and _failures(whole) == 0
        got, want = out["resid_y"].to_numpy()[WARM:], alone["resid_y"].to_numpy()[WARM:]
        # The two warm-ups' schedules differ; past them the solves are on
        # the same rows.
        far = np.abs(got - want)[1_000:]
        assert np.nanmax(far) <= 1e-9 * y.std(), np.nanmax(far)
        assert not np.isnan(far).any()


class TestTheRowThatEndsADependence:
    """Two columns equal for 300 rows, then apart. The first row on which
    they part is not identified by the rows before it: its prediction is
    the least-norm fit's, as ``lstsq``'s is, and its ``error_inflation`` says
    so. The solve after it has both columns, and is made as given."""

    def test_the_parting_row_and_the_next(self):
        rng = np.random.default_rng(5)
        n = 340
        x = rng.standard_normal((n, 2))
        x[:300, 1] = x[:300, 0]
        y = 1.0 + x @ [2.0, -1.0] + 0.3 * rng.standard_normal(n)
        # `emit_error_inflation` writes the row's own under a window; one
        # that holds every row leaves the fit as it is.
        spec = _spec(
            2, window_size=1e6, emit_error_inflation=True, max_error_inflation=float("inf")
        )
        df = _frame(x, y)
        bank = rp.ModelBank([spec])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", rp.ReadinessWarning)
            bank.fit_predict(df[:300])
            # The solve on the last equal row runs when the parting row reads it.
            first = bank.fit_predict(df[300:301])["m"].struct.unnest()
            before = _failures(bank)
            out = pl.concat([first, bank.fit_predict(df[301:])["m"].struct.unnest()])
        assert before > 250
        beta = _least_squares(x[:300], y[:300], True)
        want = beta[0] + x[300] @ beta[1:]
        assert out["pred_y"][0] == pytest.approx(want, abs=1e-2)
        assert out["error_inflation_y"][0] > 1e3
        assert _failures(bank) == before
        for i in range(301, n):
            beta = _least_squares(x[:i], y[:i], True)
            assert out["pred_y"][i - 300] == pytest.approx(beta[0] + x[i] @ beta[1:], abs=1e-8)


class TestNearDuplicates:
    """A Gram in doubles tells two columns apart where the square of their
    distance, in units of their spread, is past the rounding of its sums: a
    distance of about 1e-7 for a solve to keep a digit of both slopes, and
    about 1e-9 for the sums to show that the target depends on the
    difference."""

    @staticmethod
    def _rows(sep: float, signal: float) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(6)
        n = 400
        a, d, b = rng.standard_normal((3, n))
        x = np.column_stack([a, a + sep * d, b])
        return x, 1.0 + a - 0.5 * b + signal * d + 0.3 * rng.standard_normal(n)

    def test_a_pair_the_gram_resolves_is_fitted_as_two(self):
        x, y = self._rows(1e-5, 0.5)
        out, bank = _run(_spec(3), _frame(x[:-1], y[:-1]))
        got = np.array(out["coef"][-1])
        want = _least_squares(x[:-1], y[:-1], True)
        # A condition near 1e10 leaves the slopes about six digits.
        np.testing.assert_allclose(got[1:3], want[1:3], rtol=1e-4)
        before = _failures(bank)
        _run_more = bank.fit_predict(_frame(x[-1:], y[-1:]))["m"].struct.unnest()
        assert _failures(bank) == before, "the last solve was not made as given"
        assert _run_more["pred_y"][0] == pytest.approx(want[0] + x[-1] @ want[1:], abs=1e-4)

    @pytest.mark.parametrize(("sep", "signal"), [(1e-9, 0.0), (1e-10, 0.5)])
    def test_a_pair_it_does_not_is_fitted_as_one(self, sep, signal):
        # With no signal in the difference that is the fit wanted. With one,
        # it is not the least squares of the two columns, whose slopes are of
        # the size `signal / sep`; at 1e-10 the sums hold nothing of the
        # difference, and the fit without it is what is served: a limit of
        # the sums, not a choice.
        x, y = self._rows(sep, signal)
        out, bank = _run(_spec(3), _frame(x, y))
        pred = out["pred_y"].to_numpy()
        assert out["withheld_reason"][WARM:].null_count() == len(y) - WARM
        assert _failures(bank) > len(y) - WARM
        pooled = np.column_stack([x[:, :2].mean(1), x[:, 2]])
        for i in range(WARM, len(y), 7):
            beta = _least_squares(pooled[:i], y[:i], True)
            assert pred[i] == pytest.approx(beta[0] + pooled[i] @ beta[1:], abs=1e-6), i
        # The pair's slopes are read as their sum; their difference is the
        # rounding of the raise, over the pair's distance.
        coef, beta = np.array(out["coef"][-1]), _least_squares(pooled, y, True)
        assert coef[1] + coef[2] == pytest.approx(beta[1], abs=1e-6)
        assert out["support_coef"][-1].to_list()[1:3] == pytest.approx([0.5, 0.5], abs=1e-2)

    @pytest.mark.parametrize("window", [None, 150.0])
    def test_a_pair_the_target_tells_apart_is_withheld(self, window):
        # At 1e-7 the sums hold a digit or so of the difference: too little to
        # fit both slopes, enough to show that the fit of one is far off. A
        # second target that does not load on it is served by the same solve,
        # on these rows: it is so on most rows of a stream, not on all, since
        # the noise along the difference can be worth a tenth of a standard
        # error too.
        x, y = self._rows(1e-7, 0.5)
        _, flat = self._rows(1e-7, 0.0)
        kw = {} if window is None else {"window_size": window}
        df = _frame(x, y).with_columns(z=pl.Series(flat))
        out, bank = _run(_spec(3, targets=["y", "z"], **kw), df)
        reason = out["withheld_reason"].cast(pl.String).to_list()
        half = len(y) // 2
        assert np.isnan(out["pred_y"].to_numpy()[half:]).all()
        assert reason[half:] == ["ill_conditioned"] * (len(y) - half)
        got = out["pred_z"].to_numpy()
        assert not np.isnan(got[half:]).any()
        assert _failures(bank) > len(y) - half
        # What the fit of one would have cost, against the fit of both.
        want = _least_squares(x[:half], y[:half], True)
        one = np.column_stack([x[:, :2].mean(1), x[:, 2]])
        beta = _least_squares(one[:half], y[:half], True)
        gap = (want[0] + x[half:] @ want[1:]) - (beta[0] + one[half:] @ beta[1:])
        assert np.median(np.abs(gap)) > 0.3


class TestCopiesOfAnotherPrecision:
    """Columns equal but for their own rounding: a copy through ``float32``, a
    line in a column far from 0, one clock in two units. No row is withheld,
    and the prediction is that of the columns without the copy."""

    @staticmethod
    def _pairs(n: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(14)
        a = rng.standard_normal(n)
        stamp = 1.7e9 + np.sort(rng.uniform(0.0, 86_400.0, n))
        return {
            "float32": (a, a.astype(np.float32).astype(float)),
            "line far from 0": (1e6 + a, 3.0 * (1e6 + a) - 7.0),
            "seconds and hours": (stamp, stamp / 3_600.0),
        }

    @pytest.mark.parametrize("noise", [0.0, 0.3])
    @pytest.mark.parametrize("kind", ["float32", "line far from 0", "seconds and hours"])
    def test_no_row_is_withheld(self, kind, noise):
        n = 400
        rng = np.random.default_rng(15)
        first, second = self._pairs(n)[kind]
        b = rng.standard_normal(n)
        y = 1.0 + (first - first.mean()) / first.std() - 0.5 * b + noise * rng.standard_normal(n)
        x = np.column_stack([first, b, second])
        out, _ = _run(_spec(3), _frame(x, y))
        alone, _ = _run(_spec(2), _frame(x[:, :2], y))
        assert out["withheld_reason"][WARM:].null_count() == n - WARM
        far = np.abs(out["pred_y"].to_numpy() - alone["pred_y"].to_numpy())[WARM:]
        # A `float32` copy is 3e-8 of its spread away, a variance of about 1e-3
        # of the first raise's 1e-12: that share of the slope the noise has on
        # the difference is fitted, and moves a row by 1e-4 of the noise.
        partly = kind == "float32" and noise > 0.0
        assert np.max(far) <= (3e-4 * noise if partly else 1e-6)


class TestADependenceLateInAWindowedStream:
    """A window's sums are the stream's less those before it, and hold the
    rounding of both. An exact dependence is served all the same, with a target
    that has no noise, where any loss would be past the residual."""

    @pytest.mark.extended(reason="60,000 rows, each solved, over twelve designs and windows")
    @pytest.mark.parametrize("window", [40.0, 400.0])
    @pytest.mark.parametrize(
        "kind",
        [
            "line",
            "sum",
            "far from 0",
            "a level that moved",
            "a level that moved far",
            "a sum whose level moved",
        ],
    )
    def test_no_row_is_withheld(self, kind, window):
        n = 60_000
        rng = np.random.default_rng(23)
        a, b = rng.standard_normal((2, n))
        moved, far = (a + np.where(np.arange(n) < n // 3, by, 0.0) for by in (1e3, 1e5))
        third = {
            "line": (a, 100.0 * a + 3.0),
            "sum": (a, a + b),
            "far from 0": (1e6 + a, 3.0 * (1e6 + a) - 7.0),
            "a level that moved": (moved, 3.0 * moved - 7.0),
            "a level that moved far": (far, 3.0 * far - 7.0),
            "a sum whose level moved": (moved, moved + b),
        }
        first, last = third[kind]
        y = 1.0 + a - 0.5 * b
        x = np.column_stack([first, b, last])
        out, bank = _run(_spec(3, window_size=window, coef_every=0), _frame(x, y))
        assert "ill_conditioned" not in out["withheld_reason"].cast(pl.String).to_list()
        assert _failures(bank) > n // 10


class TestAgreement:
    """What the library says of one design does not depend on which of its
    least-squares models is asked, nor on how the rows arrive."""

    @pytest.mark.parametrize("kind", ["copy", "affine", "parts", "small_unit"])
    def test_rls_and_lasso_at_no_penalty_predict_the_same(self, kind):
        x, y = _design(kind, 200)
        df = _frame(x, y)
        common: dict[str, Any] = dict(
            targets=["y"], features=["x0", "x1", "x2"], half_life=float("inf"),
            max_error_inflation=float("inf"),
        )  # fmt: skip
        ours, _ = _run(_spec(3, max_error_inflation=float("inf")), df)
        rls, _ = _run(rp.spec.rls("m", **common), df)
        lasso, _ = _run(
            rp.spec.lasso(
                "m", penalties=[0.0], solve_every=0, tol=1e-14, max_iter=100_000, **common
            ),
            df,
        )
        got = ours["pred_y"].to_numpy()[WARM:]
        for name, other in [("rls", rls), ("lasso", lasso)]:
            field = next(c for c in other.columns if c.startswith("pred_y"))
            far = np.abs(got - other[field].to_numpy()[WARM:])
            assert np.max(far) <= 1e-9 * y.std(), (name, np.max(far))

    @pytest.mark.parametrize("form", FORMS, ids=str)
    def test_chunks_and_a_save_inside_the_dependence_change_nothing(self, form, tmp_path: Path):
        x, y = _design("copy", 120)
        # Apart for the last 20 rows, so that the stretch also ends.
        x[100:, 2] += np.random.default_rng(1).standard_normal(20)
        df = _frame(x, y)
        spec = _spec(3, emit_se_coef=True, emit_sigma=True, **form)
        whole, _ = _run(spec, df)
        for chunk in (1, 7):
            bank = rp.ModelBank([spec])
            parts = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", rp.ReadinessWarning)
                for start in range(0, 120, chunk):
                    parts.append(bank.fit_predict(df[start : start + chunk])["m"].struct.unnest())
                    if start == 63:
                        bank.save(tmp_path / "bank")
                        bank = rp.ModelBank.load(tmp_path / "bank")
            assert pl.concat(parts).equals(whole, null_equal=True), chunk
