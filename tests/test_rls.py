"""`rls` against the numpy oracle (`reference.rls_ref`) and against `ewridge`
solved every row, which is the same estimator (docs/PLAN.md section 4.2)."""

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from data import synthetic
from reference import compute_dclock, rls_ref
from rheon import polars as rp

TIER = "essential"

HL = 300.0
MAXD = 50.0


def _close(a: np.ndarray, b: np.ndarray, tol=1e-9):
    both_nan = np.isnan(a) & np.isnan(b)
    ok = both_nan | (np.abs(a - b) < tol * (1.0 + np.abs(a)))
    assert ok.all(), f"max diff {np.nanmax(np.abs(a - b))}, mismatches {np.sum(~ok)}"


def _np(df, col):
    return df["m"].struct.field(col).to_numpy().astype(float)


class TestRls:
    """Task 9: RLS (docs/PLAN.md section 4.2) and its agreement with EW-ridge."""

    def test_matches_ewridge_solved_every_row(self):
        # ewridge with ridge_scale is algebraically the same estimator as RLS
        # with the same prior, `delta` rows of the rows' decayed mean weight.
        # ewridge adds it at the solve at the mean itself; rls holds it in its
        # factor and re-sizes it only once it is off by about 0.001 of a
        # prediction's standard error (task 788), so on these uneven weights
        # (0.5 to 1.5) the two agree within that lag: measured 5.4e-4 of
        # `1 + |pred|`. `test_matches_numpy_oracle` holds rls to its exact
        # recursion, the lag included.
        df, _ = synthetic(seed=21, n_groups=2, n_rows=300, k=3, null_frac=0.0)
        common = dict(
            targets=["y0"],
            features=["x0", "x1", "x2"],
            clock="t",
            half_life=HL,
            gap_cap=MAXD,
            weight="w",
            group="group",
            min_weight=5.0,
        )
        a = rp.ModelBank([rp.spec.rls("m", delta=0.7, **common)]).fit_predict(df)
        b = rp.ModelBank(
            [
                rp.spec.ewridge(
                    "m",
                    ridge=0.7,
                    ridge_scale="sum",
                    max_rows_between_solves=1,
                    **common,
                )
            ]
        ).fit_predict(df)
        pa, pb = _np(a, "pred_y0"), _np(b, "pred_y0")
        m = np.isfinite(pa) & np.isfinite(pb)
        assert m.sum() > 500
        assert np.max(np.abs(pa[m] - pb[m]) / (1.0 + np.abs(pb[m]))) < 1e-3

    def test_leading_zero_weight_rows_age_the_prior_as_rls_does(self):
        """Task 159 (R1): ``ewridge(ridge_scale="sum")`` refused a zero-weight
        row while its weight was still 0, so the prior's scale stayed at 1
        across it, where ``rls`` ages its factor on every row; after two such
        rows a clock unit apart the two, documented as one estimator, were
        6.8e-2 apart. A zero-weight row counts in no clock (hard rule 9), so it
        ages the prior in neither."""
        rng = np.random.default_rng(3)
        n = 60
        x = rng.standard_normal((n, 2))
        df = pl.DataFrame(
            {
                "t": np.arange(float(n)),
                "x0": x[:, 0],
                "x1": x[:, 1],
                "y0": x @ np.array([1.0, -2.0]) + 0.1 * rng.standard_normal(n),
                "w": [0.0, 0.0, 0.0] + [1.0] * (n - 3),
            }
        )
        common = dict(
            targets=["y0"],
            features=["x0", "x1"],
            clock="t",
            half_life=5.0,
            gap_cap=10.0,
            weight="w",
            min_weight=2.0,
        )
        a = rp.ModelBank([rp.spec.rls("m", delta=5.0, **common)]).fit_predict(df)
        b = rp.ModelBank(
            [
                rp.spec.ewridge(
                    "m", ridge=5.0, ridge_scale="sum", max_rows_between_solves=1, **common
                )
            ]
        ).fit_predict(df)
        pa, pb = _np(a, "pred_y0"), _np(b, "pred_y0")
        m = np.isfinite(pa) & np.isfinite(pb)
        assert m.sum() > 40
        assert np.max(np.abs(pa[m] - pb[m])) < 1e-9

    def test_matches_numpy_oracle(self):
        df, _ = synthetic(seed=22, n_groups=1, n_rows=250, k=2, null_frac=0.0)
        spec = rp.spec.rls(
            "m",
            targets=["y0"],
            features=["x0", "x1"],
            clock="t",
            half_life=HL,
            gap_cap=MAXD,
            weight="w",
            delta=1.0,
            min_weight=5.0,
            max_error_inflation=float("inf"),
        )
        out = rp.ModelBank([spec]).fit_predict(df)
        x = np.column_stack([df["x0"].to_numpy(), df["x1"].to_numpy()])
        y = df["y0"].to_numpy().reshape(-1, 1)
        dc, rs = compute_dclock(df["t"].to_numpy(), None, df.height, gap_cap=MAXD)
        ref = rls_ref(
            x,
            y,
            dc,
            df["w"].to_numpy(),
            rs,
            half_life=HL,
            ridge=1.0,
            min_weight=5.0,
            gap_cap=MAXD,
        )
        _close(_np(out, "pred_y0"), ref["pred"][:, 0])

    def test_null_target_is_predict_only(self):
        df = pl.DataFrame(
            {
                "x0": [1.0, 2.0, 0.5, 1.5, 2.5],
                "y0": [2.0, 4.0, 1.0, None, 5.0],
            }
        )
        spec = rp.spec.rls(
            "m",
            targets=["y0"],
            features=["x0"],
            half_life=100.0,
            min_weight=1.0,
            max_error_inflation=float("inf"),
        )
        out = rp.ModelBank([spec]).fit_predict(df)
        row = out.row(3, named=True)["m"]
        assert row["pred_y0"] is not None
        assert row["resid_y0"] is None


class TestDeltaLimits:
    """``delta``'s two limits without decay (task 278, batch 27). The fit
    after ``W`` weight solves ``(X' W X + delta I) b = X' W y + delta b_0``,
    ``b_0`` the ``coef_prior``: as ``delta -> 0`` it is weighted least
    squares (statsmodels' ``WLS``), and as ``delta`` grows it stays at
    ``b_0``, each at the rate ``delta`` (or ``1 / delta``) while the double
    can still tell the two terms apart."""

    @staticmethod
    def frame(seed: int = 278, n: int = 2000) -> pl.DataFrame:
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((n, 3)) * [1.0, 2.0, 0.5] + [0.5, -1.0, 3.0]
        y = 1.0 + x @ np.array([2.0, -1.0, 0.5]) + rng.standard_normal(n)
        w = rng.uniform(0.5, 1.5, n)
        w[::37] = 0.0
        return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y, "w": w})

    @staticmethod
    def last_coef(df: pl.DataFrame, **kw) -> np.ndarray:
        spec = rp.spec.rls(
            "m",
            targets=["y"],
            features=["x0", "x1", "x2"],
            weight="w",
            half_life=float("inf"),
            min_weight=10.0,
            max_error_inflation=float("inf"),
            **kw,
        )
        bank = rp.ModelBank([spec], threads=1)
        bank.fit_predict(df)
        return bank.coef("m")["coef"].to_numpy()

    def test_as_delta_goes_to_zero_rls_is_weighted_least_squares(self):
        """Measured 2026-10-26: 2.1e-5 and 2.1e-8 off ``WLS`` at ``delta``
        1e-3 and 1e-6 -- the rate ``delta`` -- and under 1e-12 at 1e-12,
        where the rounding takes over."""
        df = self.frame()
        x = sm.add_constant(df.select("x0", "x1", "x2").to_numpy())
        wls = sm.WLS(df["y"].to_numpy(), x, weights=df["w"].to_numpy()).fit().params
        errs = {d: float(np.max(np.abs(self.last_coef(df, delta=d) - wls))) for d in (1e-3, 1e-6)}
        print({k: f"{v:.3g}" for k, v in errs.items()})
        assert 5e2 < errs[1e-3] / errs[1e-6] < 2e3, errs
        assert np.max(np.abs(self.last_coef(df, delta=1e-12) - wls)) < 1e-12

    @pytest.mark.parametrize("prior", [None, [1.0, 7.0, 8.0, 6.0]], ids=["zeros", "given"])
    def test_as_delta_grows_the_fit_stays_at_its_prior(self, prior):
        """Measured 2026-10-26: the coefficients 2.5e-2 and 2.5e-6 off the
        default zeros at ``delta`` 1e6 and 1e10, 6.2e-2 and 6.3e-6 off a given
        prior."""
        df = self.frame()
        b0 = np.zeros(4) if prior is None else np.array(prior)
        kw = {} if prior is None else {"coef_prior": [prior]}
        errs = {
            d: float(np.max(np.abs(self.last_coef(df, delta=d, **kw) - b0))) for d in (1e6, 1e10)
        }
        print({k: f"{v:.3g}" for k, v in errs.items()})
        assert errs[1e10] < 1e-5
        assert 5e3 < errs[1e6] / errs[1e10] < 2e4, errs


class TestNoPrior:
    """The default, ``delta=0``: decayed least squares and no prior, against
    statsmodels' WLS over the rows learned (task 906, SLV-01)."""

    K, N, HALF = 3, 400, 60.0

    def stream(self, scale: np.ndarray, level: np.ndarray, target: float) -> pl.DataFrame:
        rng = np.random.default_rng(906)
        x = rng.standard_normal((self.N, self.K))
        y = x @ np.array([1.0, -0.5, 0.25]) + 0.3 * rng.standard_normal(self.N) + target
        cols = {f"x{j}": level[j] + scale[j] * x[:, j] for j in range(self.K)}
        return pl.DataFrame(
            {"t": np.arange(float(self.N)), "y": y, "w": rng.uniform(0.5, 2.0, self.N), **cols}
        )

    def fit(
        self, df: pl.DataFrame, features: list[str] | None = None, **kw: object
    ) -> pl.DataFrame:
        spec = rp.spec.rls(
            "m",
            targets=["y"],
            features=features or ["x0", "x1", "x2"],
            clock="t",
            half_life=self.HALF,
            gap_cap=1e9,
            weight="w",
            coef_every=0,
            emit_se_coef=True,
            **kw,
        )
        return rp.ModelBank([spec]).fit_predict(df)

    def wls(self, df: pl.DataFrame, i: int, features: list[str]):
        """The fit of rows ``0..=i``, decayed to row ``i``."""
        d = df[: i + 1]
        w = d["w"].to_numpy() * 0.5 ** ((i - d["t"].to_numpy()) / self.HALF)
        return sm.WLS(d["y"].to_numpy(), sm.add_constant(d.select(features).to_numpy()), w).fit()

    UNITS = (
        (np.ones(3), np.zeros(3), 0.0),
        (np.array([1e-4, 1e4, 1.0]), np.zeros(3), 0.0),
        (np.ones(3), np.array([50.0, -100.0, 0.0]), 100.0),
        (np.array([1e-6, 1.0, 1e3]), np.array([0.01, 0.0, 1e5]), -1e4),
    )

    def test_the_default_is_the_weighted_fit_in_any_units(self):
        for scale, level, target in self.UNITS:
            df = self.stream(scale, level, target)
            out = self.fit(df)
            coef = out["m"].struct.field("coef").to_list()
            pred = _np(out, "pred_y")
            assert np.isnan(pred[:9]).all() and np.isfinite(pred[12:]).all()
            # The oracle's columns in unit scale: on the raw ones, 11 decades
            # apart, its own pseudo-inverse is off by more than the tolerance.
            unit = df.with_columns((pl.col(f"x{j}") - level[j]) / scale[j] for j in range(self.K))
            for i in (12, 40, 150, self.N - 2):
                fit = self.wls(unit, i, ["x0", "x1", "x2"])
                got = np.array(coef[i], dtype=float).ravel()
                x = unit.select("x0", "x1", "x2").row(i + 1)
                want = float(fit.params @ np.array([1.0, *x]))
                assert abs(pred[i + 1] - want) < 1e-6, (scale, i)
                assert np.allclose(got[1:] * scale, fit.params[1:], atol=1e-6)

    def test_the_fit_is_the_same_in_every_unit_and_under_one_row_is_not(self):
        def error(kw: dict[str, float]) -> list[float]:
            errors = []
            for scale, level, target in self.UNITS:
                pred = _np(self.fit(self.stream(scale, level, target), **kw), "pred_y") - target
                errors.append(pred[20:100])
            return [float(np.max(np.abs(e - errors[0]))) for e in errors[1:]]

        assert max(error({})) < 1e-6
        assert min(error({"delta": 1.0})) > 0.05

    @pytest.mark.parametrize("dead", ["constant", "zero", "copy", "sum"])
    def test_a_feature_the_rows_say_nothing_of_has_no_coefficient(self, dead: str):
        """The fit is the one without it, its coefficient 0 and its standard
        error null; what repeats is the later column."""
        df = self.stream(np.ones(3), np.zeros(3), 1.0)
        column = {
            "constant": pl.lit(0.87),
            "zero": pl.lit(0.0),
            "copy": pl.col("x1"),
            "sum": pl.col("x0") + pl.col("x1"),
        }[dead]
        df = df.with_columns(x9=column)
        base, more = self.fit(df), self.fit(df, ["x0", "x1", "x2", "x9"])
        a, b = _np(base, "pred_y"), _np(more, "pred_y")
        both = np.isfinite(a) & np.isfinite(b)
        assert both[14:].all()
        assert np.max(np.abs(a[both] - b[both])) < 1e-9
        coef = more["m"].struct.field("coef").to_list()
        errors = more["m"].struct.field("se_coef").to_list()
        for i in range(14, self.N):
            assert coef[i][4] == 0.0, i
            assert errors[i][4] is None and None not in errors[i][:4], i

    @pytest.mark.parametrize("dead", ["constant", "copy"])
    def test_robust_errors_leave_it_out_too(self, dead: str):
        df = self.stream(np.ones(3), np.zeros(3), 1.0)
        df = df.with_columns(x9=pl.lit(0.87) if dead == "constant" else 1.7 * pl.col("x1"))
        kw = {"emit_robust_se": True, "robust_se_lags": 2}
        base, more = self.fit(df, **kw), self.fit(df, ["x0", "x1", "x2", "x9"], **kw)
        read = 0
        for name in ("se_coef_hc0", "se_coef_hac"):
            a, b = (o["m"].struct.field(name).to_list() for o in (base, more))
            for i in range(self.N):
                assert (a[i] is None) == (b[i] is None), (name, i)
                if a[i] is not None:
                    read += 1
                    assert b[i][4] is None
                    assert np.allclose(b[i][:4], a[i], rtol=1e-6), (name, i)
        assert read > 200

    def test_a_trend_on_epoch_seconds_is_read_at_a_short_memory(self):
        """The origin of a clock used as a feature is a unit: at a half-life of
        10 rows the fit on epoch seconds is the one on seconds from the start,
        and WLS's on seconds from the row."""
        rng = np.random.default_rng(1970)
        t = np.arange(400.0)
        epoch = 1_790_000_000.0
        y = 0.3 * t + 0.5 * rng.standard_normal(400)
        df = pl.DataFrame({"t": t, "y": y, "w": 1.0, "x0": epoch + t, "near": t})
        preds = {}
        for feature in ("x0", "near"):
            spec = rp.spec.rls(
                "m",
                targets=["y"],
                features=[feature],
                clock="t",
                half_life=10.0,
                gap_cap=1e9,
            )
            preds[feature] = _np(rp.ModelBank([spec]).fit_predict(df), "pred_y")
        assert np.isfinite(preds["x0"][20:]).all()
        assert np.max(np.abs(preds["x0"][20:] - preds["near"][20:])) < 1e-5
        for i in (20, 50, 200, 398):
            w = 0.5 ** ((i - t[: i + 1]) / 10.0)
            fit = sm.WLS(y[: i + 1], sm.add_constant(t[: i + 1] - (i + 1)), w).fit()
            assert abs(preds["x0"][i + 1] - fit.params[0]) < 1e-5, i
