"""Shrinkage on ``ew_cov`` and ``ew_class`` held to scikit-learn's
``LedoitWolf``, ``OAS``, ``ShrunkCovariance`` and
``LinearDiscriminantAnalysis``, to scipy's Gaussian density, and, under decay
and unequal weights, to the papers' definitions written two-pass.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"


def _shrunk_rows(n: int, p: int, seed: int) -> np.ndarray:
    """``n`` rows of ``p`` correlated features of unequal spread about 3."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, (n, p))
    x = z + 0.6 * np.roll(z, 1, axis=1)
    return 3.0 + x * (1.0 + 0.5 * np.arange(p))


def _shrunk_out(spec: dict[str, Any], x: np.ndarray, w: np.ndarray | None = None) -> Any:
    cols = {f"x{i}": x[:, i] for i in range(x.shape[1])}
    if w is not None:
        cols["w"] = w
    return rp.ModelBank([spec]).fit_predict(pl.DataFrame(cols))["m"].struct.unnest()


def _shrunk_matrix(out: Any, i: int, p: int) -> np.ndarray:
    """Row ``i``'s ``var`` and ``cov`` fields as a matrix."""
    m = np.empty((p, p))
    for a in range(p):
        m[a, a] = out[f"var_x{a}"][i]
        for b in range(a + 1, p):
            m[a, b] = m[b, a] = out[f"cov_x{a}_x{b}"][i]
    return m


def _paper_lw(z: np.ndarray, omega: np.ndarray, n: float) -> float:
    """Ledoit and Wolf (2004), section 3.3, weighted: ``S = Σ ω z z'``, the
    paper's norm ``|A|^2 = tr(A A') / p``, ``m = <S, I>``, ``d^2 = |S - m I|^2``,
    ``b̄^2 = (1/n) Σ ω |z z' - S|^2`` (the paper's ``(1/n^2) Σ`` at
    ``ω = 1/n``), ``b^2 = min(b̄^2, d^2)``, ``s = b^2 / d^2``."""
    p = z.shape[1]
    s = (omega[:, None, None] * z[:, :, None] * z[:, None, :]).sum(0)
    m = np.trace(s) / p
    d2 = ((s - m * np.eye(p)) ** 2).sum() / p
    outer = z[:, :, None] * z[:, None, :] - s
    b_bar2 = (omega * (outer**2).sum(axis=(1, 2)) / p).sum() / n
    return min(b_bar2, d2) / d2 if d2 > 0 else 0.0


def _paper_oas(s: np.ndarray, n: float) -> float:
    """Chen, Wiesel, Eldar and Hero (2010), Eq. 23, with its ``2/p`` terms,
    which scikit-learn's ``OAS`` drops (at two or three features it then
    shrinks more than no shrinkage would cost; review 584, M10-8)."""
    p = s.shape[0]
    tr, tr_s2 = np.trace(s), (s**2).sum()
    den = (n + 1.0 - 2.0 / p) * (tr_s2 - tr**2 / p)
    return 1.0 if den == 0 else min(((1.0 - 2.0 / p) * tr_s2 + tr**2) / den, 1.0)


def _target_d_lw(z: np.ndarray, omega: np.ndarray, n: float) -> float:
    """Ledoit-Wolf / Schaefer-Strimmer Target D intensity on standardized rows
    ``z``: because ``diag(S)`` leaves the diagonal unshrunk, only off-diagonal
    pairs ``i != j`` enter ``b_bar^2`` and ``d^2`` (SHR-01)."""
    q = z.shape[1]
    if q <= 1:
        return 0.0
    r = (omega[:, None, None] * z[:, :, None] * z[:, None, :]).sum(0)
    off = ~np.eye(q, dtype=bool)
    d2 = float((r[off] ** 2).sum())
    if d2 <= 0.0:
        return 0.0
    outer = z[:, :, None] * z[:, None, :] - r
    b_bar2 = float((omega[:, None] * (outer[:, off] ** 2)).sum() / n)
    return min(max(b_bar2, 0.0), d2) / d2


def _target_d_oas(r: np.ndarray, n: float) -> float:
    """Gaussian OAS fixed-point intensity on standardized correlation matrix
    ``r`` toward ``diag(S)``: ``min((q(q - 1) + sum_{i!=j} r_ij^2) / ((n + 1)
    * sum_{i!=j} r_ij^2), 1)`` (SHR-01)."""
    q = r.shape[0]
    if q <= 1:
        return 0.0
    off = ~np.eye(q, dtype=bool)
    off_frob2 = float((r[off] ** 2).sum())
    den = (n + 1.0) * off_frob2
    return 1.0 if den <= 0.0 else min((q * (q - 1.0) + off_frob2) / den, 1.0)


class PaperOAS:
    """OAS by the paper's Eq. 23: scikit-learn's empirical covariance and
    its ``shrunk_covariance`` toward ``mu I``, the intensity
    [`_paper_oas`] written here; ``OAS``'s interface, for the tests and for
    ``LinearDiscriminantAnalysis(covariance_estimator=)``."""

    def __init__(self, assume_centered: bool = False) -> None:
        self.assume_centered = assume_centered

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {"assume_centered": self.assume_centered}

    def set_params(self, **params: Any) -> PaperOAS:
        self.assume_centered = params.get("assume_centered", self.assume_centered)
        return self

    def fit(self, x: np.ndarray, y: Any = None) -> PaperOAS:
        from sklearn.covariance import empirical_covariance, shrunk_covariance

        x = np.asarray(x)
        self.location_ = np.zeros(x.shape[1]) if self.assume_centered else x.mean(axis=0)
        emp = empirical_covariance(x, assume_centered=self.assume_centered)
        self.shrinkage_ = _paper_oas(emp, len(x))
        self.covariance_ = shrunk_covariance(emp, self.shrinkage_)
        return self


class TestShrinkageIsScikitLearns:
    """``ew_cov(shrinkage=...)`` against scikit-learn's ``LedoitWolf``,
    ``OAS`` and ``ShrunkCovariance`` on the rows read, at unit weights with
    no decay (``bias=True``, whose divisor ``n`` is theirs); and, under decay
    and unequal weights, against the papers' definitions written two-pass
    at Kish's ``n``, which scikit-learn, having no sample weights here,
    cannot give.

    Tolerances, measured on these streams on Linux x86-64: the intensity
    agrees to 4.4e-16 at worst, each shrunk entry to 1.6e-15 of the
    matrix's largest (the window's, 1.0e-15 unwindowed, 8.6e-16 weighted),
    and the means to 7.0e-16 relative. Each bound is a few hundred to a
    thousand times its worst: a one-pass sum against scikit-learn's and
    NumPy's two-pass ones, whose last bits follow the CPU's paths."""

    P = 5

    def _est(self, kind: str):
        from sklearn.covariance import LedoitWolf, ShrunkCovariance

        return {
            "ledoit_wolf": LedoitWolf(),
            "oas": PaperOAS(),
            "fixed": ShrunkCovariance(shrinkage=0.3),
        }[kind]

    @pytest.mark.parametrize("kind", ["ledoit_wolf", "oas", "fixed"])
    def test_unit_weights_are_scikit_learns_estimators(self, kind):
        p, n = self.P, 120
        x = _shrunk_rows(n, p, 21)
        spec = rp.spec.ew_cov(
            "m",
            features=[f"x{i}" for i in range(p)],
            stats=["mean", "var", "cov", "shrinkage"],
            half_life=float("inf"),
            min_weight=0,
            bias=True,
            shrinkage=0.3 if kind == "fixed" else kind,
            shrinkage_target="identity",
        )
        out = _shrunk_out(spec, x)
        for i in [3, 4, 6, 10, 25, 60, n - 1]:
            est = self._est(kind).fit(x[:i])
            got = _shrunk_matrix(out, i, p)
            scale = np.abs(est.covariance_).max()
            np.testing.assert_allclose(got, est.covariance_, rtol=0, atol=1e-12 * scale)
            np.testing.assert_allclose(
                [out[f"mean_x{a}"][i] for a in range(p)], est.location_, rtol=1e-13
            )
            want_s = 0.3 if kind == "fixed" else est.shrinkage_
            assert abs(out["shrinkage"][i] - want_s) < 1e-13, (i, out["shrinkage"][i], want_s)
            if kind == "ledoit_wolf":
                from sklearn.covariance import ledoit_wolf_shrinkage

                assert abs(out["shrinkage"][i] - ledoit_wolf_shrinkage(x[:i])) < 1e-13

    def test_bias_false_multiplies_the_shrunk_matrix_and_not_the_intensity(self):
        p, n = self.P, 80
        x = _shrunk_rows(n, p, 22)
        spec = rp.spec.ew_cov(
            "m",
            features=[f"x{i}" for i in range(p)],
            stats=["var", "cov", "shrinkage"],
            half_life=float("inf"),
            min_weight=0,
            shrinkage="oas",
            shrinkage_target="identity",
        )
        out = _shrunk_out(spec, x)
        for i in [5, 30, n - 1]:
            est = PaperOAS().fit(x[:i])
            want = est.covariance_ * i / (i - 1)
            got = _shrunk_matrix(out, i, p)
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())
            assert abs(out["shrinkage"][i] - est.shrinkage_) < 1e-13

    @pytest.mark.parametrize("kind", ["oas", "fixed"])
    def test_a_window_at_unit_weights_is_scikit_learn_on_its_rows(self, kind):
        p, n, window = self.P, 150, 40.0
        x = _shrunk_rows(n, p, 23)
        spec = rp.spec.ew_cov(
            "m",
            features=[f"x{i}" for i in range(p)],
            stats=["var", "cov", "shrinkage"],
            half_life=float("inf"),
            min_weight=0,
            bias=True,
            window_size=window,
            shrinkage=0.3 if kind == "fixed" else kind,
            shrinkage_target="identity",
        )
        out = _shrunk_out(spec, x)
        for i in [10, 39, 40, 41, 75, n - 1]:
            # The rows inside on row i: ages from row i, where the window is
            # cut (PLAN 688), below the window.
            rows = x[:i][i - np.arange(i) < window]
            est = self._est(kind).fit(rows)
            got = _shrunk_matrix(out, i, p)
            np.testing.assert_allclose(
                got, est.covariance_, rtol=0, atol=1e-12 * np.abs(est.covariance_).max()
            )
            want_s = 0.3 if kind == "fixed" else est.shrinkage_
            assert abs(out["shrinkage"][i] - want_s) < 1e-13, (i, out["shrinkage"][i], want_s)

    @pytest.mark.parametrize("kind", ["ledoit_wolf", "oas"])
    def test_decay_and_weights_are_the_papers_definitions_at_kishs_n(self, kind):
        p, n, half_life = self.P, 300, 30.0
        x = _shrunk_rows(n, p, 24)
        w = np.random.default_rng(25).uniform(0.2, 2.0, n)
        spec = rp.spec.ew_cov(
            "m",
            features=[f"x{i}" for i in range(p)],
            stats=["var", "cov", "shrinkage"],
            half_life=half_life,
            min_weight=0,
            bias=True,
            weight="w",
            shrinkage=kind,
            shrinkage_target="identity",
        )
        out = _shrunk_out(spec, x, w)
        for i in [20, 100, n - 1]:
            raw = w[:i] * 0.5 ** (((i - 1) - np.arange(i)) / half_life)
            omega = raw / raw.sum()
            kish = raw.sum() ** 2 / (raw**2).sum()
            m = omega @ x[:i]
            z = x[:i] - m
            s = (omega[:, None, None] * z[:, :, None] * z[:, None, :]).sum(0)
            want_s = _paper_lw(z, omega, kish) if kind == "ledoit_wolf" else _paper_oas(s, kish)
            assert abs(out["shrinkage"][i] - want_s) < 1e-13, (i, out["shrinkage"][i], want_s)
            mu = np.trace(s) / p
            want = (1 - want_s) * s + want_s * mu * np.eye(p)
            got = _shrunk_matrix(out, i, p)
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())

    def test_a_given_target_is_the_mixture(self):
        p, n = 3, 60
        x = _shrunk_rows(n, p, 26)
        target = [[2.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 3.0]]
        spec = rp.spec.ew_cov(
            "m",
            features=[f"x{i}" for i in range(p)],
            stats=["var", "cov"],
            half_life=float("inf"),
            min_weight=0,
            bias=True,
            shrinkage=0.25,
            shrinkage_target=target,
        )
        out = _shrunk_out(spec, x)
        for i in [5, n - 1]:
            s = np.cov(x[:i].T, ddof=0)
            want = 0.75 * s + 0.25 * np.array(target)
            np.testing.assert_allclose(_shrunk_matrix(out, i, p), want, rtol=0, atol=1e-12 * 4)


class TestClassShrinkageIsScikitLearns:
    """``ew_class(shrinkage=...)`` against scikit-learn at unit weights and
    no decay, the class priors the class proportions: ``tied`` is the
    estimator on the class-centred rows (the pooled matrix shrunk once), and
    ``full`` is each class's ``LedoitWolf`` or ``OAS`` covariance through
    ``scipy.stats.multivariate_normal.logpdf`` plus ``ln pi_c``, softmaxed.
    ``precision_prior`` is required and added after shrinkage: at 1e-12 it
    moves the posteriors by under 1e-12 here.

    Measured on these streams on Linux x86-64, the posteriors agree to
    2.1e-15 at worst; the bound, 1e-10, leaves room for the ridge and for
    scikit-learn's ``lstsq`` against the model's Cholesky on another CPU's
    paths."""

    P, NC = 4, 3

    def _rows(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        y = np.arange(n) % self.NC
        z = rng.normal(0.0, 1.0, (n, self.P))
        x = z + 0.5 * np.roll(z, 1, axis=1) + y[:, None] * 0.8
        return x, y

    def _out(self, x: np.ndarray, y: np.ndarray, shape: str, kind: str) -> Any:
        spec = rp.spec.ew_class(
            "m",
            features=[f"x{i}" for i in range(self.P)],
            label="c",
            classes=[str(c) for c in range(self.NC)],
            covariance_type=shape,
            precision_prior=1e-12,
            half_life=float("inf"),
            min_weight=0,
            shrinkage=0.3 if kind == "fixed" else kind,
            shrinkage_target="identity",
        )
        cols = {f"x{i}": x[:, i] for i in range(self.P)}
        cols["c"] = [str(v) for v in y]
        return rp.ModelBank([spec]).fit_predict(pl.DataFrame(cols))["m"].struct.unnest()

    def _est(self, kind: str):
        from sklearn.covariance import LedoitWolf, ShrunkCovariance

        return {
            "ledoit_wolf": LedoitWolf(),
            "oas": PaperOAS(),
            "fixed": ShrunkCovariance(shrinkage=0.3),
        }[kind]

    @pytest.mark.parametrize("kind", ["ledoit_wolf", "oas", "fixed"])
    def test_tied_is_the_estimator_on_the_class_centred_rows(self, kind):
        """``tied`` shrinks the pooled within-class matrix once (review 584,
        M11-3): the estimator on the class-centred rows with
        ``assume_centered=True`` (its matrix the pooled one, its ``n`` the
        rows', its fourth moment the pooled one), then each class's Gaussian
        score against it through scipy plus ``ln pi_c``, softmaxed.
        scikit-learn's ``LinearDiscriminantAnalysis(covariance_estimator=)``
        shrinks each class at its own size and then pools, about as many
        times too hard as there are classes."""
        from scipy.stats import multivariate_normal
        from sklearn.covariance import LedoitWolf, ShrunkCovariance

        x, y = self._rows(240, 31)
        out = self._out(x, y, "tied", kind)
        for i in [30, 31, 90, 239]:
            xs, ys = x[:i], y[:i]
            means = np.array([xs[ys == c].mean(0) for c in range(self.NC)])
            centred = xs - means[ys]
            est = {
                "ledoit_wolf": LedoitWolf(assume_centered=True),
                "oas": PaperOAS(assume_centered=True),
                "fixed": ShrunkCovariance(shrinkage=0.3, assume_centered=True),
            }[kind].fit(centred)
            ell = np.array(
                [
                    np.log((ys == c).mean())
                    + multivariate_normal(means[c], est.covariance_).logpdf(x[i])
                    for c in range(self.NC)
                ]
            )
            want = np.exp(ell - ell.max()) / np.exp(ell - ell.max()).sum()
            got = [out[f"p_{c}"][i] for c in range(self.NC)]
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)

    @pytest.mark.parametrize("kind", ["ledoit_wolf", "oas", "fixed"])
    def test_full_is_each_class_estimator_through_scipy(self, kind):
        from scipy.stats import multivariate_normal

        x, y = self._rows(240, 32)
        out = self._out(x, y, "full", kind)
        for i in [30, 31, 90, 239]:
            ell = []
            for c in range(self.NC):
                xc = x[:i][y[:i] == c]
                cov = self._est(kind).fit(xc).covariance_
                prior = len(xc) / i
                ell.append(np.log(prior) + multivariate_normal(xc.mean(0), cov).logpdf(x[i]))
            ell = np.array(ell)
            want = np.exp(ell - ell.max()) / np.exp(ell - ell.max()).sum()
            got = [out[f"p_{c}"][i] for c in range(self.NC)]
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)


def _exact_lw(x: np.ndarray, age_weights: list[Fraction]) -> float:
    """``_paper_lw`` in exact rationals: the rows' fourth powers pass the
    largest double from deviations of about ``1e77``, which the inputs may
    reach."""
    rows = [[Fraction(v) for v in r] for r in x]
    p = len(rows[0])
    total = sum(age_weights)
    omega = [w / total for w in age_weights]
    kish = total**2 / sum(w * w for w in age_weights)
    m = [sum(o * r[i] for o, r in zip(omega, rows, strict=True)) for i in range(p)]
    z = [[r[i] - m[i] for i in range(p)] for r in rows]
    s = [
        [sum(o * zk[a] * zk[b] for o, zk in zip(omega, z, strict=True)) for b in range(p)]
        for a in range(p)
    ]
    mu = sum(s[a][a] for a in range(p)) / p
    d2 = sum((s[a][b] - (mu if a == b else 0)) ** 2 for a in range(p) for b in range(p)) / p
    b_bar2 = (
        sum(
            o * sum((zk[a] * zk[b] - s[a][b]) ** 2 for a in range(p) for b in range(p)) / p
            for o, zk in zip(omega, z, strict=True)
        )
        / kish
    )
    return float(min(b_bar2, d2) / d2) if d2 > 0 else 0.0


def test_ledoit_wolf_reads_rows_whose_fourth_powers_pass_the_doubles():
    """Two rows at ``±1e80`` among rows near 1, no decay: their fourth
    powers, ``1e320``, are past the largest double, and the fourth moment
    that held them was infinite or not a number for good, so the intensity
    read 0 from then on. Kept at a power of two of its own, it is the
    definition in exact rationals on every row: near ``(n - 2) / n`` with
    the two rows in ``n`` (their rank-one spread is most of ``S``, and most
    of its error), never 0 or 1."""
    rng = np.random.default_rng(0)
    n = 200
    a = rng.normal(size=n)
    x = np.column_stack([a, 0.6 * a + 0.8 * rng.normal(size=n)])
    x[10] = [1e80, -0.5e80]
    x[11] = [-1e80, 0.5e80]
    spec = rp.spec.ew_cov(
        "m", features=["x0", "x1"], stats=["shrinkage"], half_life=float("inf"), min_weight=0,
        shrinkage="ledoit_wolf", shrinkage_target="identity",
    )  # fmt: skip
    got = _shrunk_out(spec, x)["shrinkage"].to_numpy()
    for i in [12, 13, 50, 120, 199]:
        want = _exact_lw(x[:i], [Fraction(1)] * i)
        assert 0.0 < want < 1.0, (i, want)
        assert abs(got[i] - want) < 1e-12, (i, got[i], want)


class TestDiagonalShrinkage:
    """COV-01: ``shrinkage_target="diagonal"`` (default) shrinks toward
    ``diag(S)`` with intensity computed on the correlation matrix ``R``,
    making ``corr`` invariant to per-feature rescaling and matching
    scikit-learn's estimators on standardized columns scaled back."""

    P = 5

    @pytest.mark.parametrize("kind", ["ledoit_wolf", "oas", "fixed"])
    def test_per_feature_rescaling_leaves_corr_invariant_and_scales_cov(self, kind):
        p, n = self.P, 120
        x = _shrunk_rows(n, p, 41)
        scales = np.array([1.0, 100.0, 1e-4, 25.0, 0.02])
        xs = x * scales[None, :]
        sh = 0.25 if kind == "fixed" else kind
        spec = rp.spec.ew_cov(
            "m",
            features=[f"x{i}" for i in range(p)],
            stats=["var", "cov", "corr", "shrinkage"],
            half_life=40.0,
            min_weight=0,
            bias=True,
            shrinkage=sh,
        )
        base = _shrunk_out(spec, x)
        scaled = _shrunk_out(spec, xs)
        d_outer = np.outer(scales, scales)
        for i in [5, 20, 60, n - 1]:
            assert abs(scaled["shrinkage"][i] - base["shrinkage"][i]) < 1e-12, (
                kind,
                i,
                scaled["shrinkage"][i],
                base["shrinkage"][i],
            )
            for a in range(p):
                for b in range(a + 1, p):
                    c0 = base[f"corr_x{a}_x{b}"][i]
                    c1 = scaled[f"corr_x{a}_x{b}"][i]
                    assert abs(c1 - c0) < 1e-12, (kind, i, a, b, c0, c1)
            m0 = _shrunk_matrix(base, i, p)
            m1 = _shrunk_matrix(scaled, i, p)
            want = m0 * d_outer
            np.testing.assert_allclose(m1, want, rtol=1e-12, atol=1e-12 * np.abs(want).max())

    @pytest.mark.parametrize("kind", ["ledoit_wolf", "oas", "fixed"])
    @pytest.mark.parametrize("explicit", [False, True])
    def test_unit_weights_match_target_d_off_diagonal_oracle(self, kind, explicit):
        p, n = self.P, 120
        x = _shrunk_rows(n, p, 42)
        x[:, 1] *= 100.0
        x[:, 2] *= 1e-4
        kw: dict[str, Any] = {}
        if explicit:
            kw["shrinkage_target"] = "diagonal"
        spec = rp.spec.ew_cov(
            "m",
            features=[f"x{i}" for i in range(p)],
            stats=["var", "cov", "corr", "shrinkage"],
            half_life=float("inf"),
            min_weight=0,
            bias=True,
            shrinkage=0.3 if kind == "fixed" else kind,
            **kw,
        )
        out = _shrunk_out(spec, x)
        for i in [3, 4, 6, 10, 25, 60, n - 1]:
            xc = x[:i] - x[:i].mean(axis=0)
            s_emp = (xc.T @ xc) / i
            sd = np.sqrt(np.diag(s_emp))
            z = xc / sd
            r_emp = s_emp / np.outer(sd, sd)
            if kind == "ledoit_wolf":
                want_s = _target_d_lw(z, np.full(i, 1.0 / i), float(i))
            elif kind == "oas":
                want_s = _target_d_oas(r_emp, float(i))
            else:
                want_s = 0.3
            want_cov = (1.0 - want_s) * s_emp + want_s * np.diag(np.diag(s_emp))
            got = _shrunk_matrix(out, i, p)
            assert abs(out["shrinkage"][i] - want_s) < 1e-12, (kind, i, out["shrinkage"][i], want_s)
            np.testing.assert_allclose(
                got, want_cov, rtol=1e-11, atol=1e-12 * np.abs(want_cov).max()
            )

    @pytest.mark.parametrize("kind", ["ledoit_wolf", "oas"])
    def test_decay_and_weights_match_two_pass_standardized_definition(self, kind):
        p, n, half_life = self.P, 200, 30.0
        x = _shrunk_rows(n, p, 43)
        x[:, 1] *= 100.0
        w = np.random.default_rng(44).uniform(0.2, 2.0, n)
        spec = rp.spec.ew_cov(
            "m",
            features=[f"x{i}" for i in range(p)],
            stats=["var", "cov", "shrinkage"],
            half_life=half_life,
            min_weight=0,
            bias=True,
            weight="w",
            shrinkage=kind,
        )
        out = _shrunk_out(spec, x, w)
        for i in [20, 80, n - 1]:
            raw = w[:i] * 0.5 ** (((i - 1) - np.arange(i)) / half_life)
            omega = raw / raw.sum()
            kish = raw.sum() ** 2 / (raw**2).sum()
            m = omega @ x[:i]
            zc = x[:i] - m
            s_emp = (omega[:, None, None] * zc[:, :, None] * zc[:, None, :]).sum(0)
            sd = np.sqrt(np.diag(s_emp))
            z_std = zc / sd
            r_emp = s_emp / np.outer(sd, sd)
            want_s = (
                _target_d_lw(z_std, omega, kish)
                if kind == "ledoit_wolf"
                else _target_d_oas(r_emp, kish)
            )
            assert abs(out["shrinkage"][i] - want_s) < 1e-12, (kind, i, out["shrinkage"][i], want_s)
            want = (1.0 - want_s) * s_emp + want_s * np.diag(np.diag(s_emp))
            got = _shrunk_matrix(out, i, p)
            np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-12 * np.abs(want).max())

    @pytest.mark.parametrize("kind", ["oas", "fixed"])
    def test_window_diagonal_matches_standardized_window_rows(self, kind):
        p, n, window = self.P, 120, 40.0
        x = _shrunk_rows(n, p, 45)
        x[:, 1] *= 100.0
        spec = rp.spec.ew_cov(
            "m",
            features=[f"x{i}" for i in range(p)],
            stats=["var", "cov", "shrinkage"],
            half_life=float("inf"),
            min_weight=0,
            bias=True,
            window_size=window,
            shrinkage=0.3 if kind == "fixed" else kind,
        )
        out = _shrunk_out(spec, x)
        for i in [10, 39, 40, 41, 75, n - 1]:
            rows = x[:i][i - np.arange(i) < window]
            xc = rows - rows.mean(axis=0)
            s_emp = (xc.T @ xc) / len(rows)
            sd = np.sqrt(np.diag(s_emp))
            r_emp = s_emp / np.outer(sd, sd)
            want_s = _target_d_oas(r_emp, float(len(rows))) if kind == "oas" else 0.3
            want = (1.0 - want_s) * s_emp + want_s * np.diag(np.diag(s_emp))
            assert abs(out["shrinkage"][i] - want_s) < 1e-12
            np.testing.assert_allclose(
                _shrunk_matrix(out, i, p), want, rtol=1e-11, atol=1e-12 * np.abs(want).max()
            )

    def test_diagonal_lw_excludes_diagonal_fourth_moment_variance(self):
        """SHR-01: under ``shrinkage_target="diagonal"``, diagonal fourth-moment
        variance ``(kurt_i - 1)`` is excluded because ``diag(S)`` leaves
        variances unshrunk; on heavy-tailed features the diagonal intensity is
        strictly smaller than full-``R`` Ledoit-Wolf."""
        from sklearn.covariance import LedoitWolf

        rng = np.random.default_rng(401)
        n, p = 300, 4
        # Heavy-tailed Student-t(5) factor + noise: large diagonal kurtosis - 1
        f = rng.standard_t(5, size=(n, 1))
        x = 0.6 * f + rng.standard_t(5, size=(n, p))
        spec = rp.spec.ew_cov(
            "m",
            features=[f"x{i}" for i in range(p)],
            stats=["var", "cov", "shrinkage"],
            half_life=float("inf"),
            min_weight=0,
            bias=True,
            shrinkage="ledoit_wolf",
            shrinkage_target="diagonal",
        )
        out = _shrunk_out(spec, x)
        xc = x[:-1] - x[:-1].mean(axis=0)
        sd = np.sqrt((xc**2).mean(axis=0))
        z = xc / sd
        full_lw = LedoitWolf(assume_centered=True).fit(z).shrinkage_
        want_diag = _target_d_lw(z, np.full(n - 1, 1.0 / (n - 1)), float(n - 1))
        got = out["shrinkage"][n - 1]
        assert abs(got - want_diag) < 1e-12
        assert got < full_lw * 0.75, (got, full_lw)

    def test_extreme_per_feature_scales_diagonal_ledoit_wolf(self):
        rng = np.random.default_rng(46)
        n = 120
        z = rng.normal(0.0, 1.0, (n, 3))
        x = np.column_stack([z[:, 0], 0.7 * z[:, 0] + 0.7 * z[:, 1], 0.4 * z[:, 1] + 0.9 * z[:, 2]])
        xs = np.column_stack([x[:, 0] * 1e80, x[:, 1] * 1e-80, x[:, 2]])
        spec = rp.spec.ew_cov(
            "m",
            features=["x0", "x1", "x2"],
            stats=["corr", "shrinkage"],
            half_life=float("inf"),
            min_weight=0,
            bias=True,
            shrinkage="ledoit_wolf",
        )
        base = _shrunk_out(spec, x)
        scaled = _shrunk_out(spec, xs)
        for i in [5, 25, 80, n - 1]:
            assert np.isfinite(scaled["shrinkage"][i])
            assert abs(scaled["shrinkage"][i] - base["shrinkage"][i]) < 1e-12
            for pair in ("x0_x1", "x0_x2", "x1_x2"):
                assert abs(scaled[f"corr_{pair}"][i] - base[f"corr_{pair}"][i]) < 1e-12

    @pytest.mark.parametrize("kind", ["ledoit_wolf", "oas", "fixed"])
    def test_zero_variance_features_produce_no_nan_or_inf(self, kind):
        rng = np.random.default_rng(47)
        n = 80
        a = rng.normal(0.0, 1.0, n)
        x = np.column_stack([a, 0.7 * a + 0.7 * rng.normal(0.0, 1.0, n), np.full(n, 5.0)])
        sh = 0.25 if kind == "fixed" else kind
        spec = rp.spec.ew_cov(
            "m",
            features=["x0", "x1", "x2"],
            stats=["var", "cov", "corr", "shrinkage"],
            half_life=float("inf"),
            min_weight=0,
            bias=True,
            shrinkage=sh,
        )
        out = _shrunk_out(spec, x)
        # Same result on the two active features as without the constant column.
        spec2 = rp.spec.ew_cov(
            "m",
            features=["x0", "x1"],
            stats=["var", "cov", "corr", "shrinkage"],
            half_life=float("inf"),
            min_weight=0,
            bias=True,
            shrinkage=sh,
        )
        out2 = _shrunk_out(spec2, x[:, :2])
        for i in [5, 30, n - 1]:
            assert np.isfinite(out["shrinkage"][i])
            assert abs(out["shrinkage"][i] - out2["shrinkage"][i]) < 1e-12
            assert abs(out["corr_x0_x1"][i] - out2["corr_x0_x1"][i]) < 1e-12
            assert out["var_x2"][i] == 0.0
            assert out["cov_x0_x2"][i] == 0.0
            assert out["cov_x1_x2"][i] == 0.0
        # All-constant columns: finite shrinkage, zero variances/covariances.
        x_const = np.tile([1.0, 2.0, 3.0], (20, 1))
        out_c = _shrunk_out(spec, x_const)
        assert np.isfinite(out_c["shrinkage"][15])
        assert out_c["var_x0"][15] == 0.0

    @pytest.mark.parametrize("shape", ["full", "tied"])
    @pytest.mark.parametrize("kind", ["ledoit_wolf", "oas", "fixed"])
    def test_ew_class_diagonal_oracle_and_rescaling_invariance(self, shape, kind):
        from scipy.stats import multivariate_normal
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        p, nc, n = 4, 3, 240
        rng = np.random.default_rng(48)
        y = np.arange(n) % nc
        z = rng.normal(0.0, 1.0, (n, p))
        x = z + 0.5 * np.roll(z, 1, axis=1) + y[:, None] * 0.8
        scales = np.array([1.0, 100.0, 0.01, 5.0])
        xs = x * scales[None, :]

        def run(arr: np.ndarray, target: str | None = None) -> Any:
            kw: dict[str, Any] = {}
            if target is not None:
                kw["shrinkage_target"] = target
            spec = rp.spec.ew_class(
                "m",
                features=[f"x{i}" for i in range(p)],
                label="c",
                classes=[str(c) for c in range(nc)],
                covariance_type=shape,
                precision_prior=1e-12,
                half_life=float("inf"),
                min_weight=0,
                shrinkage=0.3 if kind == "fixed" else kind,
                **kw,
            )
            cols = {f"x{i}": arr[:, i] for i in range(p)}
            cols["c"] = [str(v) for v in y]
            return rp.ModelBank([spec]).fit_predict(pl.DataFrame(cols))["m"].struct.unnest()

        out_base = run(x)
        out_scaled = run(xs)
        for i in [30, 90, n - 1]:
            p_base = [out_base[f"p_{c}"][i] for c in range(nc)]
            p_scaled = [out_scaled[f"p_{c}"][i] for c in range(nc)]
            np.testing.assert_allclose(p_scaled, p_base, rtol=0, atol=1e-9)

            # Exact oracle on scaled data:
            sub_x, sub_y = xs[:i], y[:i]
            if shape == "full":
                ell = []
                for c in range(nc):
                    xc = sub_x[sub_y == c]
                    xc_c = xc - xc.mean(axis=0)
                    s_emp = (xc_c.T @ xc_c) / len(xc)
                    sd = np.sqrt(np.diag(s_emp))
                    z_c = xc_c / sd
                    r_c = s_emp / np.outer(sd, sd)
                    if kind == "ledoit_wolf":
                        sh_c = _target_d_lw(z_c, np.full(len(xc), 1.0 / len(xc)), float(len(xc)))
                    elif kind == "oas":
                        sh_c = _target_d_oas(r_c, float(len(xc)))
                    else:
                        sh_c = 0.3
                    cov = (1.0 - sh_c) * s_emp + sh_c * np.diag(np.diag(s_emp))
                    ell.append(
                        np.log(len(xc) / i) + multivariate_normal(xc.mean(0), cov).logpdf(xs[i])
                    )
            else:
                means = np.array([sub_x[sub_y == c].mean(0) for c in range(nc)])
                centred = sub_x - means[sub_y]
                s_emp = (centred.T @ centred) / i
                sd = np.sqrt(np.diag(s_emp))
                z_p = centred / sd
                r_p = s_emp / np.outer(sd, sd)
                if kind == "ledoit_wolf":
                    sh_p = _target_d_lw(z_p, np.full(i, 1.0 / i), float(i))
                elif kind == "oas":
                    sh_p = _target_d_oas(r_p, float(i))
                else:
                    sh_p = 0.3
                cov = (1.0 - sh_p) * s_emp + sh_p * np.diag(np.diag(s_emp))
                ell = [
                    np.log((sub_y == c).mean()) + multivariate_normal(means[c], cov).logpdf(xs[i])
                    for c in range(nc)
                ]
            ell_a = np.array(ell)
            want = np.exp(ell_a - ell_a.max()) / np.exp(ell_a - ell_a.max()).sum()
            np.testing.assert_allclose(p_scaled, want, rtol=0, atol=1e-9)

        # Also check scikit-learn LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"):
        # both are scale-equivariant and agree closely on class posteriors at n=239.
        if shape == "tied" and kind == "ledoit_wolf":
            lda_base = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
                x[: n - 1], y[: n - 1]
            )
            lda_scaled = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
                xs[: n - 1], y[: n - 1]
            )
            p_lda_base = lda_base.predict_proba(x[n - 1 : n])[0]
            p_lda_scaled = lda_scaled.predict_proba(xs[n - 1 : n])[0]
            np.testing.assert_allclose(p_lda_scaled, p_lda_base, rtol=0, atol=1e-12)
            p_rheon = np.array([out_scaled[f"p_{c}"][n - 1] for c in range(nc)])
            assert np.argmax(p_rheon) == np.argmax(p_lda_scaled)
            np.testing.assert_allclose(p_rheon, p_lda_scaled, rtol=0, atol=5e-2)

    def test_shrinkage_target_refusals(self):
        # Invalid string target
        for fn, extra in [
            (rp.spec.ew_cov, {}),
            (rp.spec.ew_class, dict(label="y", classes=["a", "b"], precision_prior=1.0)),
        ]:
            with pytest.raises(ValueError, match="shrinkage_target"):
                spec = fn(
                    "m",
                    features=["x0", "x1"],
                    half_life=50.0,
                    shrinkage="oas",
                    shrinkage_target="bad",  # type: ignore[arg-type]
                    **extra,
                )
                rp.ModelBank([spec])
            # shrinkage_target without shrinkage
            with pytest.raises(ValueError, match="shrinkage_target"):
                spec = fn(
                    "m",
                    features=["x0", "x1"],
                    half_life=50.0,
                    shrinkage_target="diagonal",
                    **extra,
                )
                rp.ModelBank([spec])
            # custom matrix target beside named estimator
            with pytest.raises(ValueError, match="shrinkage_target"):
                spec = fn(
                    "m",
                    features=["x0", "x1"],
                    half_life=50.0,
                    shrinkage="oas",
                    shrinkage_target=[[1.0, 0.0], [0.0, 1.0]],
                    **extra,
                )
                rp.ModelBank([spec])
