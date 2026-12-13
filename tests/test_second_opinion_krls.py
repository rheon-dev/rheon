"""Second opinions on ``krls``'s digit limit: a solve is read only where
it keeps a digit, against scikit-learn's ``KernelRidge`` and ``Ridge`` and an
80-digit ``mpmath`` fit of the same doubles. The Rust side of the same rule
is ``crates/rheon-core/src/krls/limit_tests.rs``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"


class TestKrlsDigitLimit:
    """``krls`` reads a solve only where it keeps a digit (docs/PLAN.md task
    677): the window's kernel system, scaled to a unit diagonal, inside
    ``3 m γ_{3m+1} ‖H⁻¹‖₁ < 1``. Inside the limit every served prediction is
    scikit-learn's ``KernelRidge`` and the 80-digit fit of the same doubles
    (``mpmath``), within ``u ‖H⁻¹‖₁`` of the residual; past it every
    prediction is null and names ``ill_conditioned``. ``KernelRidge`` is no
    oracle past the limit: it falls back to a least-squares solve on the
    sign of a rounding error, right on some streams and a standard deviation
    off on others the doubles cannot tell apart, so wherever it falls back
    or scipy warns, ``krls`` withholds. The right number past the limit is
    the exact fit, which ``Ridge(solver="svd")`` computes for a linear
    kernel."""

    U = 2.0**-53
    W = 16

    @staticmethod
    def _limit(m: int) -> float:
        g = (3 * m + 1) * 2.0**-53
        return (1 - g) / (3 * m * g)

    @staticmethod
    def _case(name: str, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
        """The reported streams: A, one feature near ``1e10``; B, a second
        feature of unit scale that carries the signal; C, three near
        ``1e10``; S, five features of unit scale."""
        rng = np.random.default_rng({"A": 1, "B": 2, "C": 3, "S": 4}[name])
        if name == "A":
            x = rng.uniform(0.5, 1.5, (n, 1)) * 1e10
            y = 2.5 * x[:, 0] / 1e10 + rng.normal(size=n)
        elif name == "B":
            x = np.c_[rng.uniform(0.5, 1.5, n) * 1e10, rng.normal(size=n)]
            y = 2.5 * x[:, 0] / 1e10 + 3.0 * x[:, 1] + 0.1 * rng.normal(size=n)
        elif name == "C":
            x = rng.uniform(0.5, 1.5, (n, 3)) * 1e10
            y = x @ np.array([1.0, -2.0, 0.5]) / 1e10 + rng.normal(size=n)
        else:
            x = rng.normal(size=(n, 5))
            y = x @ np.array([1.0, -1.0, 0.5, 0.0, 2.0]) + rng.normal(size=n)
        return x, y

    def _run(self, x: np.ndarray, y: np.ndarray, ridge: float, **kw: Any) -> pl.DataFrame:
        k = x.shape[1]
        df = pl.DataFrame({**{f"x{j}": x[:, j] for j in range(k)}, "y": y})
        spec = rp.spec.krls(
            "k",
            targets=["y"],
            features=[f"x{j}" for j in range(k)],
            kernel=kw.pop("kernel", "linear"),
            ridge=ridge,
            window_rows=self.W,
            fit_intercept=False,
            emit_n_atoms=True,
            **kw,
        )
        return rp.ModelBank([spec]).fit_predict(df).unnest("k")

    @staticmethod
    def _exact(x: np.ndarray, y: np.ndarray, ridge: float, xq: np.ndarray) -> tuple[float, float]:
        """The 80-digit linear-kernel ridge fit of the same doubles at ``xq``,
        and ``‖H⁻¹‖₁`` of its dual system."""
        import mpmath

        mpmath.mp.dps = 80
        m = len(y)
        k = mpmath.matrix(m, m)
        for i in range(m):
            for j in range(m):
                k[i, j] = mpmath.fsum(
                    mpmath.mpf(a) * mpmath.mpf(b) for a, b in zip(x[i], x[j], strict=True)
                )
            k[i, i] += mpmath.mpf(ridge)
        alpha = mpmath.lu_solve(k, mpmath.matrix([mpmath.mpf(v) for v in y]))
        kq = [
            mpmath.fsum(mpmath.mpf(a) * mpmath.mpf(b) for a, b in zip(row, xq, strict=True))
            for row in x
        ]
        pred = float(mpmath.fsum(kq[i] * alpha[i] for i in range(m)))
        d = [mpmath.sqrt(k[i, i]) for i in range(m)]
        h = mpmath.matrix(m, m)
        for i in range(m):
            for j in range(m):
                h[i, j] = k[i, j] / (d[i] * d[j])
        hinv = h**-1
        norm1 = max(float(mpmath.fsum(abs(hinv[i, j]) for i in range(m))) for j in range(m))
        return pred, norm1

    @pytest.mark.parametrize(
        ("case", "ridge"),
        [("A", 1.0), ("A", 1e8), ("A", 1e10), ("B", 1.0), ("C", 1.0), ("S", 1.0)],
    )
    def test_served_rows_are_the_exact_fit_and_the_rest_are_past_the_limit(self, case, ridge):
        x, y = self._case(case)
        out = self._run(x, y, ridge)
        pred = out["pred_y"].to_numpy()
        reason = out["withheld_reason"].cast(pl.String).to_list()
        assert out["n_atoms"].to_list() == [min(i, self.W) for i in range(len(y))]
        sd = float(np.std(y))
        limit = self._limit(self.W)
        served = 0
        for i in range(self.W, len(y)):
            want, norm1 = self._exact(x[i - self.W : i], y[i - self.W : i], ridge, x[i])
            if reason[i] is None:
                served += 1
                assert norm1 < limit, (case, ridge, i, norm1)
                # Both sides carry `u ‖H⁻¹‖₁` of the residual; ten times it,
                # and a floor of ten ulps of the target's spread.
                assert abs(pred[i] - want) <= 10 * self.U * max(norm1, 1.0) * self.W * sd, (
                    case,
                    ridge,
                    i,
                    pred[i],
                    want,
                    norm1,
                )
            else:
                assert reason[i] == "ill_conditioned", (case, ridge, i, reason[i])
                assert np.isnan(pred[i])
                # Hager's estimate never exceeds the norm, and the pivot test
                # reads a lower bound: a refusal is past the limit.
                assert norm1 >= limit / 2, (case, ridge, i, norm1)
        if (case, ridge) in {("A", 1.0), ("B", 1.0), ("C", 1.0)}:
            assert served == 0
        if case == "S" or ridge >= 1e10:
            assert served == len(y) - self.W

    @pytest.mark.parametrize("case", ["A", "B"])
    def test_sklearn_ridge_by_svd_is_the_exact_fit(self, case):
        from sklearn.linear_model import Ridge

        x, y = self._case(case, n=40)
        for i in range(self.W, 40, 6):
            want, _ = self._exact(x[i - self.W : i], y[i - self.W : i], 1.0, x[i])
            fit = Ridge(alpha=1.0, fit_intercept=False, solver="svd").fit(
                x[i - self.W : i], y[i - self.W : i]
            )
            got = float(fit.predict(x[i : i + 1])[0])
            assert abs(got - want) <= 1e-12 * float(np.std(y)) + 1e-12 * abs(want), (
                case,
                i,
                got,
                want,
            )

    @pytest.mark.parametrize(
        ("case", "ridge", "kernel"),
        [
            ("A", 1.0, "linear"),
            ("A", 1e6, "linear"),
            ("A", 1e8, "linear"),
            ("B", 1.0, "linear"),
            ("S", 1e-6, "rbf"),
        ],
    )
    def test_kernel_ridge_where_served_and_withheld_where_it_falls_back(self, case, ridge, kernel):
        import warnings

        from scipy.linalg import LinAlgWarning
        from sklearn.kernel_ridge import KernelRidge

        x, y = self._case(case)
        gamma = 1.0 / x.shape[1]
        out = self._run(x, y, ridge, kernel=kernel, **({"gamma": gamma} if kernel == "rbf" else {}))
        pred = out["pred_y"].to_numpy()
        reason = out["withheld_reason"].cast(pl.String).to_list()
        for i in range(self.W, len(y)):
            kw: dict[str, Any] = {"alpha": ridge, "kernel": kernel}
            if kernel == "rbf":
                kw["gamma"] = gamma
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                kr = KernelRidge(**kw).fit(x[i - self.W : i], y[i - self.W : i])
                want = float(kr.predict(x[i : i + 1])[0])
            doubtful = any(
                issubclass(w.category, LinAlgWarning) or "least-squares" in str(w.message)
                for w in caught
            )
            if doubtful:
                assert reason[i] == "ill_conditioned", (
                    case,
                    ridge,
                    i,
                    [str(w.message) for w in caught],
                )
            if reason[i] is None:
                _, norm1 = (
                    self._exact(x[i - self.W : i], y[i - self.W : i], ridge, x[i])
                    if kernel == "linear"
                    else (0.0, 1.0)
                )
                assert (
                    abs(pred[i] - want)
                    <= 10 * self.U * max(norm1, 1.0) * self.W * float(np.std(y)) + 1e-12
                ), (
                    case,
                    ridge,
                    i,
                    pred[i],
                    want,
                )

    def test_the_verdict_is_the_same_in_chunks(self):
        x, y = self._case("A")
        # A stream that moves from scale 1e10 to scale 1, so the window is
        # past the limit, then judged, then served.
        x2, y2 = self._case("S")
        x = np.r_[x, x2[:, :1]]
        y = np.r_[y, y2]
        whole = self._run(x, y, 1.0)
        df = pl.DataFrame({"x0": x[:, 0], "y": y})
        spec = rp.spec.krls(
            "k",
            targets=["y"],
            features=["x0"],
            kernel="linear",
            ridge=1.0,
            window_rows=self.W,
            fit_intercept=False,
            emit_n_atoms=True,
        )
        bank = rp.ModelBank([spec])
        parts = [bank.fit_predict(df.slice(i, 3)) for i in range(0, len(y), 3)]
        chunked = pl.concat(parts).unnest("k")
        assert whole.equals(chunked)
        reasons = whole["withheld_reason"].cast(pl.String).to_list()
        assert "ill_conditioned" in reasons
        assert reasons[-1] is None

    def test_every_ald_admission_has_a_positive_exact_residual(self):
        """Each atom ALD admits has an exact Schur complement (80 digits) on
        the dictionary before it that is positive and at least half the
        threshold's share of ``k(x, x)``: no atom of rounding. The planted
        pair (a second atom of relative pivot ``1e-10``) holds the space's
        rank, 2."""
        import mpmath

        mpmath.mp.dps = 80
        rng = np.random.default_rng(9)
        for kernel, x, threshold in [
            ("linear", np.r_[[[1.0, 0.0], [1.0, 1e-5]], rng.normal(size=(200, 2))], 1e-11),
            ("rbf", rng.normal(size=(100, 2)), 0.0),
        ]:
            y = x[:, 0] - x[:, 1]
            df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y})
            kw: dict[str, Any] = {"gamma": 0.5} if kernel == "rbf" else {}
            spec = rp.spec.krls(
                "k",
                targets=["y"],
                features=["x0", "x1"],
                kernel=kernel,
                ald_threshold=threshold,
                max_atoms=150,
                fit_intercept=False,
                emit_n_atoms=True,
                **kw,
            )
            out = rp.ModelBank([spec]).fit_predict(df).unnest("k")
            atoms_before = out["n_atoms"].to_list() + [None]
            admitted = [i for i in range(len(y) - 1) if atoms_before[i + 1] > atoms_before[i]]

            def kern(a: np.ndarray, b: np.ndarray, kernel: str = kernel) -> Any:
                if kernel == "linear":
                    return mpmath.fsum(
                        mpmath.mpf(p) * mpmath.mpf(q) for p, q in zip(a, b, strict=True)
                    )
                d2 = mpmath.fsum(
                    (mpmath.mpf(p) - mpmath.mpf(q)) ** 2 for p, q in zip(a, b, strict=True)
                )
                return mpmath.exp(-mpmath.mpf(0.5) * d2)

            dictionary: list[np.ndarray] = []
            for i in admitted:
                knn = kern(x[i], x[i])
                if dictionary:
                    m = len(dictionary)
                    kd = mpmath.matrix(m, m)
                    for p in range(m):
                        for q in range(m):
                            kd[p, q] = kern(dictionary[p], dictionary[q])
                    kv = mpmath.matrix([kern(d, x[i]) for d in dictionary])
                    delta = knn - (kv.T * mpmath.lu_solve(kd, kv))[0]
                else:
                    delta = knn
                assert delta > 0 and delta >= max(threshold, 1e-12) * knn / 2, (
                    kernel,
                    i,
                    float(delta),
                )
                dictionary.append(x[i])
            if kernel == "linear":
                assert len(dictionary) == 2
                assert out["n_atoms"].to_list()[-1] == 2
