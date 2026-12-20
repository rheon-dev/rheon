"""``ModelBank.check`` (docs/PLAN.md task 223 (a)): findings about the data a
bank was fed, read from what it keeps.

Each check fires on a stream with its problem planted and stays silent on the
clean shapes (``tests/check_streams.py``); a bank loaded from its file gives
the findings the live bank gave; and the findings do not depend on how the
stream was chunked. ``TestTenSeeds`` is the sweep the docstring's rates come
from.
"""

from __future__ import annotations

import builtins
import math
import warnings

import numpy as np
import polars as pl
import pytest

import check_streams as cs
from rheon import _rheon as _native
from rheon import gram as pg
from rheon import polars as rp
from rheon.polars import _check

TIER = "essential"


def _codes(f: pl.DataFrame, code: str) -> set[str]:
    return set(f.filter(pl.col("code") == code)["spec"].to_list())


def test_the_frame_has_its_schema_and_a_clean_stream_raises_nothing_worse_than_info():
    df, specs = cs.clean_independent(0)
    f = cs.findings(df, specs)
    assert f.schema == _check.SCHEMA
    assert f.schema["severity"] == pl.Enum(["error", "warning", "info"])
    assert f.filter(pl.col("severity") != "info").is_empty(), f


@pytest.mark.parametrize("shape", sorted(cs.CLEAN))
def test_a_clean_shape_raises_no_error_or_warning(shape):
    df, specs = cs.CLEAN[shape](0)
    f = cs.findings(df, specs)
    assert f.filter(pl.col("severity") != "info").is_empty(), f


@pytest.mark.parametrize("name", sorted(cs.PLANTED))
def test_each_planted_problem_is_found_where_it_harms_and_nowhere_else(name):
    make, code, must, silent = cs.PLANTED[name]
    df, specs = make(0)
    f = cs.findings(df, specs)
    got = _codes(f, code)
    names = {s["name"] for s in specs}
    expected = must if must is not None else names - silent
    assert expected <= got, (expected - got, f)
    assert not (got & silent), (got & silent, f)


class TestTenSeeds:
    """The measurement the docstring quotes: no error or warning on any of the
    five clean shapes over ten seeds, for any of the fifteen specs (750
    spec-runs), and every planted problem found on every seed."""

    @pytest.mark.parametrize("shape", sorted(cs.CLEAN))
    def test_no_false_alarm(self, shape):
        for seed in range(10):
            df, specs = cs.CLEAN[shape](seed)
            f = cs.findings(df, specs)
            assert f.filter(pl.col("severity") != "info").is_empty(), (seed, f)

    @pytest.mark.parametrize("name", sorted(cs.PLANTED))
    def test_every_seed_finds_it(self, name):
        make, code, must, silent = cs.PLANTED[name]
        for seed in range(1, 10):
            df, specs = make(seed)
            got = _codes(cs.findings(df, specs), code)
            names = {s["name"] for s in specs}
            expected = must if must is not None else names - silent
            assert expected <= got and not (got & silent), (seed, expected, got)


def _troubled() -> tuple[pl.DataFrame, list[dict]]:
    """One stream with most problems at once, grouped: a missing column, a
    constant one, a level, a near-duplicate, a leak, a small group, steps
    back and resets."""
    rng = np.random.default_rng(7)
    n = 3000
    x = rng.normal(size=(n, 3))
    y = x @ np.array([1.0, 0.5, 0.5]) + 0.3 * rng.normal(size=n)
    x[:, 1][rng.random(n) < 0.3] = np.nan
    df = pl.DataFrame(
        {
            "t": np.arange(n, dtype=float),
            "x0": x[:, 0] + 50.0,
            "x1": x[:, 1],
            "x2": np.full(n, 4.0),
            "dup": x[:, 0] + 1e-3 * rng.normal(size=n),
            "leak": y + 1e-4 * rng.normal(size=n),
            "y": y,
            "g": np.where(np.arange(n) % 500 == 0, "tiny", np.where(np.arange(n) % 2, "a", "b")),
            "s": np.arange(n) // 1000,
        }
    )
    feats = ["x0", "x1", "x2", "dup", "leak"]
    specs = cs.every_model(
        feats, half_life=100.0, group="g", clock="t", gap_cap=10.0, session="s", session_gap="reset"
    )
    return df, specs


class TestStateAndChunks:
    def test_a_loaded_bank_finds_what_the_live_bank_found(self, tmp_path):
        df, specs = _troubled()
        bank = rp.ModelBank(specs)
        with pytest.warns(rp.ReadinessWarning):
            bank.fit_predict(df)
        live = bank.check()
        assert {"missing", "constant", "level_over_spread", "collinear", "leakage"} <= set(
            live["code"]
        )
        bank.save(tmp_path / "bank.state")
        loaded = rp.ModelBank.load(tmp_path / "bank.state").check()
        assert loaded.equals(live)

    @pytest.mark.parametrize("chunks", [7, 600])
    def test_the_findings_do_not_depend_on_the_chunking(self, chunks):
        df, specs = _troubled()
        one = cs.findings(df, specs, chunks=1)
        many = cs.findings(df, specs, chunks=chunks)
        assert not one.is_empty()
        assert many.equals(one)

    def test_predict_moves_nothing(self):
        df, specs = _troubled()
        bank = rp.ModelBank(specs)
        with pytest.warns(rp.ReadinessWarning):
            bank.fit_predict(df.head(2000))
        before = bank.check()
        bank.predict(df.tail(1000))
        assert bank.check().equals(before)


class TestNarrowing:
    def test_spec_and_group_narrow_the_frame(self):
        df, specs = _troubled()
        bank = rp.ModelBank(specs)
        with pytest.warns(rp.ReadinessWarning):
            bank.fit_predict(df)
        every = bank.check()
        one = bank.check("rls")
        assert set(one["spec"]) == {"rls"}
        assert one.equals(every.filter(pl.col("spec") == "rls"))
        assert bank.check(7).equals(bank.check(specs[7]["name"]))
        tiny = bank.check("ewridge", group="tiny")
        assert set(tiny["group"]) == {"tiny"}
        assert "few_rows" in set(tiny["code"])
        assert bank.check("ewridge", group="never").is_empty()

    def test_an_unknown_spec_is_refused_as_the_other_readers_refuse_it(self):
        bank = rp.ModelBank(cs.every_model(cs.FEATURES))
        with pytest.raises(KeyError, match="no spec named"):
            bank.check("nope")
        with pytest.raises(IndexError):
            bank.check(99)

    def test_a_bank_that_has_seen_nothing_has_nothing_to_say(self):
        assert rp.ModelBank(cs.every_model(cs.FEATURES)).check().is_empty()


class TestValues:
    """The measured value is the number the bank's own tables give."""

    def test_missing_is_describes_null_share(self):
        df, specs = cs.planted_missing(0)
        bank = rp.ModelBank(specs[:1])
        bank.fit_predict(df)
        row = bank.check().filter(code="missing").row(0, named=True)
        d = bank.describe().filter(column="x1").row(0, named=True)
        assert row["value"] == d["unusable_count"] / (d["count"] + d["unusable_count"])
        assert row["column"] == "x1"
        assert row["threshold"] == _check.MISSING_SHARE

    def test_leakage_is_the_grams_correlation(self):
        df, specs = cs.planted_leakage(0)
        spec = rp.spec.ewridge("m", targets=["y"], features=["x0", "leak"], lam=1.0)
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        row = bank.check().filter(code="leakage").row(0, named=True)
        # lam = 1 weighs every row alike, so numpy's correlation is the oracle.
        want = np.corrcoef(df["leak"].to_numpy(), df["y"].to_numpy())[0, 1]
        assert row["value"] == pytest.approx(abs(want), abs=1e-12)
        assert row["severity"] == "warning"

    def test_leakage_is_a_warning_as_a_long_random_walk_reads_as_it(self):
        """A random walk against its own previous row passes the line once
        the stream is long (review 6, G-7: on five seeds of ten at 30,000
        rows, nine at 100,000), and so does a relation measured with little
        noise. Neither stops a model learning, so ``leakage`` is a warning,
        from a Gram and from a ``marginal`` alike."""
        rng = np.random.default_rng(0)
        walk = np.cumsum(rng.standard_normal(100_001))
        df = pl.DataFrame({"y": walk[1:], "lag": walk[:-1]})
        specs = [
            rp.spec.ewridge("ridge", targets=["y"], features=["lag"], half_life=float("inf")),
            rp.spec.marginal("pairs", targets=["y"], features=["lag"], half_life=float("inf")),
        ]
        bank = rp.ModelBank(specs)
        bank.fit(df)
        f = bank.check().filter(code="leakage")
        assert set(f["spec"]) == {"ridge", "pairs"}, f
        assert set(f["severity"]) == {"warning"}, f
        assert "random walk" in f["message"][0]

    def test_collinear_reads_the_design_the_model_solves(self):
        """Two independent features at levels of 5,000 and 3,000: a model
        that centres them solves the correlation matrix, condition index 1,
        and is told nothing (review 6, G-2: the uncentred index without the
        intercept read 5,061 and warned). A model with no intercept solves
        the raw design, where the two are nearly proportional, and is told.
        The value is the index the model's design reads."""
        rng = np.random.default_rng(0)
        n = 20_000
        p1, p2 = 5000 + rng.standard_normal(n), 3000 + rng.standard_normal(n)
        df = pl.DataFrame({"p1": p1, "p2": p2, "y": 0.5 * (p1 - 5000) + rng.standard_normal(n)})
        c = dict(targets=["y"], features=["p1", "p2"], half_life=500.0)
        specs = [
            rp.spec.ewridge("ewridge", **c),
            rp.spec.lasso("lasso", penalties=[1e-3], **c),
            rp.spec.ew_cov("ew_cov", features=["p1", "p2"], half_life=500.0),
            rp.spec.ewridge("through_origin", fit_intercept=False, **c),
        ]
        bank = rp.ModelBank(specs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bank.fit(df)
        f = bank.check().filter(code="collinear")
        assert set(f["spec"]) == {"through_origin"}, f
        g = bank.gram("through_origin")[0]
        want = max(pg.condition(g, features=["p1", "p2"])["kappa"], *pg.vif(g))
        assert f["value"][0] == pytest.approx(want, rel=1e-12)
        assert f["value"][0] > _check.COLLINEAR

    def test_collinear_in_a_centring_model_is_the_correlations_condition(self):
        """For a model that centres, the condition index is the square root of
        the correlation matrix's largest eigenvalue over its smallest:
        Belsley's index of the centred, column-scaled design."""
        df, _ = cs.planted_collinear(0)
        bank = rp.ModelBank([rp.spec.ewridge("m", targets=["y"], features=cs.FEATURES, lam=1.0)])
        bank.fit(df)
        row = bank.check().filter(code="collinear").row(0, named=True)
        g = bank.gram("m")[0]
        d = np.linalg.eigvalsh(pg.correlation(pg.subset(g, cs.FEATURES)))
        want = max(float(np.sqrt(d[-1] / d[0])), *pg.vif(g))
        assert row["value"] == pytest.approx(want, rel=1e-9)

    def test_rls_is_told_of_a_level_by_the_prior_it_still_holds(self):
        """``rls``'s level limit is ``0.9 sqrt(W / delta_left)``: the prior
        ``delta I`` it still holds, ``delta (1 - settled_frac)`` (all of it
        without decay), against the weight its fit holds. Review 6, G-8's
        decaying streams, levels of 100 to 10,000 over 20,000 rows at
        half-lives of 20 and 200, lost nothing and are not told; the same
        rows with no decay are, at the limit the summary gives."""
        rng = np.random.default_rng(5)
        n = 20_000
        for level in (100.0, 1e3, 1e4):
            x = level + rng.standard_normal(n)
            x2 = rng.standard_normal(n)
            y = 0.5 * (x - level) + 0.5 * x2 + rng.standard_normal(n)
            df = pl.DataFrame({"x": x, "x2": x2, "y": y})
            c = dict(targets=["y"], features=["x", "x2"])
            specs = [rp.spec.rls(f"rls_{hl:g}", half_life=hl, **c) for hl in (20.0, 200.0)]
            specs.append(rp.spec.rls("rls_inf", half_life=float("inf"), delta=4.0, **c))
            bank = rp.ModelBank(specs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bank.fit(df)
            f = bank.check().filter(code="level_over_spread")
            assert set(f["spec"]) == {"rls_inf"}, (level, f)
            row = f.row(0, named=True)
            w = bank.summary().filter(spec="rls_inf")["weight_sum"][0]
            assert row["threshold"] == pytest.approx(_check.RLS_LEVEL * math.sqrt(w / 4.0))
            d = bank.describe("rls_inf").filter(column="x").row(0, named=True)
            assert row["value"] == abs(d["mean"]) / d["std"]

    def test_a_target_missing_by_design_is_information_only(self):
        df, specs = cs.clean_sparse_target(0)
        f = cs.findings(df, specs[:1])
        row = f.filter(code="missing").row(0, named=True)
        assert (row["severity"], row["column"]) == ("info", "y")
        assert row["value"] == pytest.approx(0.6, abs=0.03)

    def test_a_feature_null_on_every_row_is_an_error(self):
        df, specs = cs.planted_missing(0)
        df = df.with_columns(x1=pl.lit(None, pl.Float64))
        f = cs.findings(df, specs[:1])
        got = {(r["code"], r["severity"]) for r in f.iter_rows(named=True)}
        assert ("missing", "error") in got
        assert ("nothing_learned", "error") in got

    def test_the_ridge_read_is_the_one_the_fit_uses(self):
        """The resolved ridge, its smallest value under a grid; a ridge on the
        decaying sum scale fades, and a standardized one is scale-free."""
        df, _ = cs.clean_independent(0)
        c = dict(targets=["y"], features=cs.FEATURES, half_life=200.0)
        specs = [
            rp.spec.ewridge("big", ridge=1.0, **c),
            rp.spec.ewridge("grid", ridge=[1e-6, 1.0], **c),
            rp.spec.ewridge("sum", ridge=1.0, ridge_scale="sum", **c),
            rp.spec.ewridge("std", ridge=1.0, standardize=True, **c),
            rp.spec.huber("huber", ridge=1.0, **c),
        ]
        f = cs.findings(df, specs)
        assert _codes(f, "ridge_shrinks") == {"big", "huber"}
        row = f.filter(code="ridge_shrinks", spec="big", column="x0").row(0, named=True)
        var = df["x0"].var()
        assert row["value"] == pytest.approx(1.0 / var, rel=1e-12)

    def test_an_expectiles_ridge_is_told_its_way_out_only_in_raw_units(self):
        """Review 2026-11-23, PY-11, and PLAN 607: ``expectile``'s ridge is
        in each feature's own spread by default (``standardize=True``), so
        a ridge as large as a feature's variance takes no more of its
        coefficient than of any other's, and nothing is found; under
        ``standardize=False`` it is in the features' squared units, and the
        finding tells it the way back."""
        df, _ = cs.clean_independent(0)
        c = dict(targets=["y"], features=cs.FEATURES, half_life=200.0)
        on = cs.findings(df, [rp.spec.expectile("e", expectile=0.5, ridge=1.0, **c)])
        assert on.filter(code="ridge_shrinks", spec="e").height == 0
        raw = rp.spec.expectile("e", expectile=0.5, ridge=1.0, standardize=False, **c)
        f = cs.findings(df, [raw])
        message = f.filter(code="ridge_shrinks", spec="e", column="x0")["message"][0]
        assert "set standardize=True, or rescale" in message

    def test_glm_is_told_of_an_uncentred_level_and_scales_apart(self):
        """PLAN 692 (updating review 2026-11-23, PY-13 (1)): ``glm`` now
        defaults to ``standardize=True`` (centring its slope penalty while
        leaving its Gram ``[1, x]`` uncentred). Across all ``standardize`` and
        ``fit_intercept`` modes:

        - ``standardize=True, fit_intercept=True`` (default): scale-free
          (no ``scales_apart``), silent through ``L = 1e6`` (e.g. ``50,000 ± 0.3``),
          warns ``level_over_spread`` past ``1e6`` without suggesting
          ``standardize=True``.
        - ``standardize=False`` (with or without intercept): warns
          ``level_over_spread`` past ``1e6`` (without suggesting
          ``standardize=True``) and ``scales_apart`` past ``15`` (suggesting
          ``standardize=True``); stays out of ``ridge_shrinks`` because its
          ridge sits on the sum scale.
        - ``standardize=True, fit_intercept=False``: penalizes raw mean squares,
          so silent on spreads apart and below ``L = 8``, warns
          ``level_over_spread`` past ``8`` without suggesting ``standardize=True``.
        - Legacy ``standardize=None``: penalizes raw mean squares (scale-free);
          warns past ``10`` with an intercept (suggesting ``standardize=True``)
          and past ``8`` without an intercept."""
        rng = np.random.default_rng(13)
        n = 1000
        z = rng.normal(0.0, 0.3, size=n)
        y_one = rng.poisson(np.exp(1.0 + 0.8 * (z / 0.3))).astype(float)

        # Default standardize=True: silent at L ~ 1.67e5 (50,000 +- 0.3), warns past 1e6.
        spec_def = rp.spec.glm(
            "g", targets=["y"], features=["x"], family="poisson", half_life=200.0
        )
        f_mid = cs.findings(pl.DataFrame({"x": 50_000.0 + z, "y": y_one}), [spec_def])
        assert f_mid.filter(code="level_over_spread").is_empty(), f_mid

        x_far = 5e6 * 0.3 + z
        f_far = cs.findings(pl.DataFrame({"x": x_far, "y": y_one}), [spec_def]).filter(
            code="level_over_spread"
        )
        assert f_far.height == 1, f_far
        row = f_far.row(0, named=True)
        assert row["severity"] == "warning"
        assert row["column"] == "x"
        assert row["threshold"] == _check._UNCENTRED_LIMITS["glm"][0]
        assert row["value"] == pytest.approx(
            abs(float(np.mean(x_far))) / float(np.std(x_far, ddof=1)), rel=1e-6
        )
        assert "uncentred Gram" in row["message"]
        assert "standardize=True" not in row["message"]

        # Two features: default standardize=True is scale-free even at 50x and 1e5x apart,
        # and stays silent on ridge_shrinks.
        z0, z1 = rng.normal(size=n), rng.normal(size=n)
        y_clean = rng.poisson(np.exp(0.2 + 0.5 * z0 - 0.3 * z1)).astype(float)
        spec2_def = rp.spec.glm(
            "g", targets=["y"], features=["x0", "x1"], family="poisson", half_life=200.0
        )
        clean_f = cs.findings(pl.DataFrame({"x0": z0, "x1": z1, "y": y_clean}), [spec2_def])
        assert clean_f.filter(pl.col("severity") != "info").is_empty(), clean_f
        wide_def = cs.findings(pl.DataFrame({"x0": z0, "x1": z1 / 50.0, "y": y_clean}), [spec2_def])
        assert wide_def.filter(
            pl.col("code").is_in(["scales_apart", "ridge_shrinks"])
        ).is_empty(), wide_def

        # standardize=False (with and without intercept): silent at L ~ 1.67e5 and 5x spreads,
        # warns past 1e6 level (no standardize=True) and past 15x spread (with standardize=True),
        # and never fires ridge_shrinks (sum-scale ridge).
        for fit_int in (True, False):
            spec2_raw = rp.spec.glm(
                "g",
                targets=["y"],
                features=["x0", "x1"],
                family="poisson",
                half_life=200.0,
                standardize=False,
                fit_intercept=fit_int,
            )
            ok_raw = cs.findings(
                pl.DataFrame({"x0": z0, "x1": z1 / 5.0, "y": y_clean}), [spec2_raw]
            )
            assert ok_raw.filter(
                pl.col("code").is_in(["scales_apart", "ridge_shrinks"])
            ).is_empty(), (fit_int, ok_raw)

            wide_raw = cs.findings(
                pl.DataFrame({"x0": z0, "x1": z1 / 50.0, "y": y_clean}), [spec2_raw]
            )
            sa = wide_raw.filter(code="scales_apart")
            assert sa.height == 1, (fit_int, wide_raw)
            assert sa["severity"][0] == "warning"
            assert sa["column"][0] == "x1"
            assert sa["threshold"][0] == _check._UNCENTRED_LIMITS["glm"][1]
            assert "standardize=True" in sa["message"][0]
            assert wide_raw.filter(code="ridge_shrinks").is_empty(), wide_raw

            mid_raw = cs.findings(
                pl.DataFrame({"x0": z0 + 50_000.0, "x1": z1 + 50_000.0, "y": y_clean}), [spec2_raw]
            )
            assert mid_raw.filter(code="level_over_spread").is_empty(), (fit_int, mid_raw)

            far_raw = cs.findings(
                pl.DataFrame({"x0": z0 + 5e6, "x1": z1 + 5e6, "y": y_clean}), [spec2_raw]
            ).filter(code="level_over_spread")
            assert far_raw.height >= 1, (fit_int, far_raw)
            assert far_raw["severity"][0] == "warning"
            assert far_raw["threshold"][0] == _check._UNCENTRED_LIMITS["glm"][0]
            assert "standardize=True" not in far_raw["message"][0]

        # standardize=True, fit_intercept=False: silent below L = 8 and at 50x spreads,
        # warns past L = 8 without suggesting standardize=True.
        y_noint = rng.poisson(np.exp(0.4 * (z0 - z1))).astype(float)
        spec_noint = rp.spec.glm(
            "g",
            targets=["y"],
            features=["x0", "x1"],
            family="poisson",
            half_life=200.0,
            fit_intercept=False,
        )
        assert (
            cs.findings(pl.DataFrame({"x0": z0 + 4.0, "x1": z1 + 4.0, "y": y_noint}), [spec_noint])
            .filter(code="level_over_spread")
            .is_empty()
        )
        f_noint = cs.findings(
            pl.DataFrame({"x0": z0 + 20.0, "x1": z1 + 20.0, "y": y_noint}), [spec_noint]
        ).filter(code="level_over_spread")
        assert f_noint.height == 2, f_noint
        assert set(f_noint["severity"]) == {"warning"}
        assert set(f_noint["threshold"]) == {_check._NO_INTERCEPT_STANDARDIZED_LEVEL["glm"]}
        assert all("standardize=True" not in m for m in f_noint["message"])
        assert (
            cs.findings(pl.DataFrame({"x0": z0, "x1": z1 / 50.0, "y": y_noint}), [spec_noint])
            .filter(code="scales_apart")
            .is_empty()
        )

        # Legacy standardize=None (key omitted): raw mean-square penalty.
        # Scale-free; warns past L = 10 with intercept (suggesting standardize=True)
        # and past L = 8 without intercept (without suggesting standardize=True).
        spec_leg = rp.spec.glm(
            "g",
            targets=["y"],
            features=["x0", "x1"],
            family="poisson",
            half_life=200.0,
            standardize=None,
        )
        assert "standardize" not in spec_leg["model"]
        assert (
            cs.findings(pl.DataFrame({"x0": z0 + 5.0, "x1": z1, "y": y_clean}), [spec_leg])
            .filter(code="level_over_spread")
            .is_empty()
        )
        assert (
            cs.findings(pl.DataFrame({"x0": z0, "x1": z1 / 50.0, "y": y_clean}), [spec_leg])
            .filter(code="scales_apart")
            .is_empty()
        )
        f_leg = cs.findings(
            pl.DataFrame({"x0": z0 + 30.0, "x1": z1, "y": y_clean}), [spec_leg]
        ).filter(code="level_over_spread")
        assert f_leg.height == 1, f_leg
        assert f_leg["severity"][0] == "warning"
        assert f_leg["threshold"][0] == _check._GLM_LEGACY_LEVEL
        assert "standardize=True" in f_leg["message"][0]

        spec_leg_noint = rp.spec.glm(
            "g",
            targets=["y"],
            features=["x0", "x1"],
            family="poisson",
            half_life=200.0,
            standardize=None,
            fit_intercept=False,
        )
        f_leg_noint = cs.findings(
            pl.DataFrame({"x0": z0 + 20.0, "x1": z1 + 20.0, "y": y_noint}), [spec_leg_noint]
        ).filter(code="level_over_spread")
        assert f_leg_noint.height == 2, f_leg_noint
        assert set(f_leg_noint["threshold"]) == {_check._NO_INTERCEPT_STANDARDIZED_LEVEL["glm"]}
        assert all("standardize=True" not in m for m in f_leg_noint["message"])

    def test_expectile_centres_with_an_intercept_and_holds_no_intercept_limits(self):
        """PLAN 692: with ``fit_intercept=True`` (default), ``expectile``
        centres its moments via Welford's recursion (and ``centred_wls`` in
        refits/windows) for both ``standardize=True`` and ``standardize=False``:
        it emits no ``level_over_spread`` warning (only ``info`` past ``1e6``)
        and no ``scales_apart`` warning (raw-unit ridge shrinkage under
        ``standardize=False`` is caught by ``ridge_shrinks``). Without an
        intercept, it solves uncentred ``G = E[x x']`` with a ``1e-12`` pivot
        floor: ``standardize=True`` with nonzero ridge warns past ``L = 250``
        and ``S = 1e6``, while ``standardize=False`` or ``ridge=0`` warns past
        ``L = 1e6`` and ``S = 1e6``."""
        rng = np.random.default_rng(15)
        n = 1000
        z0, z1 = rng.normal(size=n), rng.normal(size=n)
        y = 0.5 + z0 + 0.5 * z1 + 0.5 * rng.normal(size=n)
        y_noint = z0 - z1 + 0.5 * rng.normal(size=n)

        # fit_intercept=True: both standardize=True (default) and standardize=False
        # stay silent at L = 1e5 and emit info (not warning) past 1e6.
        c = dict(targets=["y"], features=["x0", "x1"], expectile=0.9, half_life=200.0)
        specs_int = [
            rp.spec.expectile("std", **c),
            rp.spec.expectile("raw", standardize=False, **c),
        ]
        f_mid = cs.findings(pl.DataFrame({"x0": z0 + 1e5, "x1": z1, "y": y}), specs_int)
        assert f_mid.filter(code="level_over_spread").is_empty(), f_mid

        f_far = cs.findings(pl.DataFrame({"x0": z0 + 5e6, "x1": z1, "y": y}), specs_int).filter(
            code="level_over_spread"
        )
        assert set(f_far["spec"]) == {"std", "raw"}, f_far
        assert set(f_far["severity"]) == {"info"}
        assert set(f_far["threshold"]) == {_check.LEVEL_INFO}
        assert all("centres it and loses nothing" in m for m in f_far["message"])

        # Spreads 1e7x apart with fit_intercept=True: standardize=True stays quiet
        # on scales_apart and ridge_shrinks; standardize=False with ridge=0 stays quiet
        # on scales_apart too, while default ridge=1e-6 triggers ridge_shrinks (not scales_apart).
        f_sp_std = cs.findings(
            pl.DataFrame({"x0": z0, "x1": z1 / 1e7, "y": y}),
            [
                rp.spec.expectile("std", **c),
                rp.spec.expectile("raw_r0", standardize=False, ridge=0.0, **c),
            ],
        )
        assert f_sp_std.filter(
            pl.col("code").is_in(["scales_apart", "ridge_shrinks"])
        ).is_empty(), f_sp_std

        f_sp_raw = cs.findings(
            pl.DataFrame({"x0": z0, "x1": z1 / 1e3, "y": y}),
            [rp.spec.expectile("raw", standardize=False, **c)],
        )
        assert f_sp_raw.filter(code="scales_apart").is_empty(), f_sp_raw
        assert f_sp_raw.filter(code="ridge_shrinks").height == 1, f_sp_raw

        # fit_intercept=False, standardize=True (default, ridge=1e-6):
        # silent at L = 100 and S = 1e5; warns at L = 500 (limit 250) and S = 5e6 (limit 1e6).
        cn = dict(c, fit_intercept=False)
        spec_n_std = rp.spec.expectile("n_std", **cn)
        assert (
            cs.findings(
                pl.DataFrame({"x0": z0 + 100.0, "x1": z1 + 100.0, "y": y_noint}), [spec_n_std]
            )
            .filter(code="level_over_spread")
            .is_empty()
        )
        f_n_lvl = cs.findings(
            pl.DataFrame({"x0": z0 + 500.0, "x1": z1 + 500.0, "y": y_noint}), [spec_n_std]
        ).filter(code="level_over_spread")
        assert f_n_lvl.height == 2, f_n_lvl
        assert set(f_n_lvl["severity"]) == {"warning"}
        assert set(f_n_lvl["threshold"]) == {_check._NO_INTERCEPT_STANDARDIZED_LEVEL["expectile"]}
        assert all("standardize=True" not in m for m in f_n_lvl["message"])

        assert (
            cs.findings(pl.DataFrame({"x0": z0, "x1": z1 / 1e5, "y": y_noint}), [spec_n_std])
            .filter(code="scales_apart")
            .is_empty()
        )
        f_n_sp = cs.findings(
            pl.DataFrame({"x0": z0, "x1": z1 / 5e6, "y": y_noint}), [spec_n_std]
        ).filter(code="scales_apart")
        assert f_n_sp.height == 1, f_n_sp
        assert f_n_sp["severity"][0] == "warning"
        assert f_n_sp["threshold"][0] == _check._UNCENTRED_LIMITS["expectile"][1]
        assert "standardize=True" not in f_n_sp["message"][0]

        # fit_intercept=False with standardize=False or ridge=0:
        # silent at L = 500; warns at L = 5e6 (limit 1e6) and S = 5e6 (limit 1e6).
        specs_n_raw = [
            rp.spec.expectile("n_raw", standardize=False, **cn),
            rp.spec.expectile("n_r0", ridge=0.0, **cn),
        ]
        assert (
            cs.findings(
                pl.DataFrame({"x0": z0 + 500.0, "x1": z1 + 500.0, "y": y_noint}), specs_n_raw
            )
            .filter(code="level_over_spread")
            .is_empty()
        )
        f_nr_lvl = cs.findings(
            pl.DataFrame({"x0": z0 + 5e6, "x1": z1 + 5e6, "y": y_noint}), specs_n_raw
        ).filter(code="level_over_spread")
        assert set(f_nr_lvl["spec"]) == {"n_raw", "n_r0"}, f_nr_lvl
        assert set(f_nr_lvl["severity"]) == {"warning"}
        assert set(f_nr_lvl["threshold"]) == {_check._UNCENTRED_LIMITS["expectile"][0]}
        assert all("standardize=True" not in m for m in f_nr_lvl["message"])

        f_nr_sp = cs.findings(
            pl.DataFrame({"x0": z0, "x1": z1 / 5e6, "y": y_noint}), specs_n_raw
        ).filter(code="scales_apart")
        assert set(f_nr_sp["spec"]) == {"n_raw", "n_r0"}, f_nr_sp
        assert set(f_nr_sp["threshold"]) == {_check._UNCENTRED_LIMITS["expectile"][1]}
        assert all("standardize=True" not in m for m in f_nr_sp["message"])

    def test_no_intercept_standardized_models_are_told_of_a_level_and_not_spreads(self):
        """With ``fit_intercept=False`` and ``standardize=True``, ``kalman``,
        ``sgd``, ``pa`` and ``ftrl`` scale by raw RMS without centring: spreads
        apart cost them nothing, while elevated features lose accuracy past
        their measured limits (15, 2, 15 and 1). The message does not tell them
        to set ``standardize=True`` (which is already on)."""
        rng = np.random.default_rng(14)
        n = 1000
        z0, z1 = rng.normal(size=n), rng.normal(size=n)
        y = z0 - z1 + 0.5 * rng.normal(size=n)
        c = dict(targets=["y"], features=["x0", "x1"], half_life=200.0, fit_intercept=False)
        specs = [
            rp.spec.kalman("kalman", coef_half_life=1e6, **c),
            rp.spec.sgd("sgd", **c),
            rp.spec.pa("pa", **c),
            rp.spec.ftrl("ftrl", loss="squared", **c),
        ]
        # Elevated features at L = 50 fire level_over_spread warnings for all four.
        f_lvl = cs.findings(pl.DataFrame({"x0": z0 + 50.0, "x1": z1 + 50.0, "y": y}), specs)
        lvl = f_lvl.filter(code="level_over_spread")
        assert set(lvl["spec"]) == {"kalman", "sgd", "pa", "ftrl"}, f_lvl
        for row in lvl.iter_rows(named=True):
            assert row["severity"] == "warning"
            assert row["threshold"] == _check._NO_INTERCEPT_STANDARDIZED_LEVEL[row["spec"]]
            assert "standardize=True" not in row["message"]
            assert "raw RMS" in row["message"]

        # Centered features 50x apart in spread stay quiet on scales_apart.
        f_sp = cs.findings(pl.DataFrame({"x0": z0, "x1": z1 / 50.0, "y": y}), specs)
        assert f_sp.filter(code="scales_apart").is_empty(), f_sp

        # Default standardize=True with an intercept on ftrl stays quiet on
        # elevated levels and wide spreads; standardize=False warns and suggests it.
        f_std = cs.findings(
            pl.DataFrame({"x0": z0 + 50.0, "x1": z1 / 50.0, "y": y}),
            [
                rp.spec.ftrl(
                    "std", targets=["y"], features=["x0", "x1"], half_life=200.0, loss="squared"
                ),
                rp.spec.ftrl(
                    "raw",
                    targets=["y"],
                    features=["x0", "x1"],
                    half_life=200.0,
                    loss="squared",
                    standardize=False,
                ),
            ],
        )
        assert f_std.filter(
            pl.col("spec") == "std", pl.col("code").is_in(["level_over_spread", "scales_apart"])
        ).is_empty()
        raw_codes = set(f_std.filter(pl.col("spec") == "raw")["code"])
        assert {"level_over_spread", "scales_apart"} <= raw_codes
        for row in f_std.filter(
            pl.col("spec") == "raw", pl.col("code").is_in(["level_over_spread", "scales_apart"])
        ).iter_rows(named=True):
            assert "standardize=True" in row["message"]

        # Through-origin ewridge past 1e6 does not claim it centres the column.
        ew = rp.spec.ewridge("ew", **c)
        f_ew = cs.findings(pl.DataFrame({"x0": z0 + 1e7, "x1": z1, "y": y}), [ew])
        ew_row = f_ew.filter(code="level_over_spread").row(0, named=True)
        assert ew_row["severity"] == "info"
        assert "centres it and loses nothing" not in ew_row["message"]

    def test_few_learned_fires_on_more_than_half_skipped_and_not_at_half(self):
        """The docstring's line: more than half the rows skipped for a missing
        feature. At exactly half, ``rows_processed / rows_fed`` is 0.5, which
        is not below ``PROCESSED_SHARE``, so it stays quiet (task 239: the
        docstring said "half the rows or more")."""
        df, _ = cs.clean_independent(0)
        df = df.head(200)
        spec = rp.spec.ewridge("m", targets=["y"], features=cs.FEATURES, half_life=50.0)
        row = pl.int_range(pl.len())
        for skipped, fires in ((100, False), (101, True)):
            holed = df.with_columns(
                pl.when(row < skipped).then(None).otherwise(pl.col("x0")).alias("x0")
            )
            f = cs.findings(holed, [spec])
            assert (not f.filter(code="few_learned").is_empty()) is fires, (skipped, f)
            summary = rp.ModelBank([spec])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                summary.fit_predict(holed)
            assert summary.summary()["rows_skipped"][0] == skipped

    def test_low_support_is_not_repeated_for_a_constant_feature(self):
        df, specs = cs.planted_constant_feature(0)
        bank = rp.ModelBank(specs[:1])
        with pytest.warns(rp.ReadinessWarning):
            bank.fit_predict(df)
        assert bank.summary()["support_coef_min"][0] < _check.SUPPORT
        f = bank.check()
        assert set(f["code"]) == {"constant"}


class TestAudit:
    """An ``audit`` spec's findings (task 223 (b)): silent, but for
    information, on every clean shape of ``cs.AUDIT_CLEAN``, and each problem
    of ``cs.AUDIT_PLANTED`` found on its column with no other error or
    warning. ``TestAuditTenSeeds`` is the sweep the docstring's rates come
    from."""

    @pytest.mark.parametrize("shape", sorted(cs.AUDIT_CLEAN))
    def test_a_clean_shape_raises_no_error_or_warning(self, shape):
        f = cs.audit_findings(cs.AUDIT_CLEAN[shape](0))
        assert f.filter(pl.col("severity") != "info").is_empty(), f

    @pytest.mark.parametrize("name", sorted(cs.AUDIT_PLANTED))
    def test_each_planted_problem_is_found_on_its_column(self, name):
        make, code, column = cs.AUDIT_PLANTED[name]
        f = cs.audit_findings(make(0))
        assert not f.filter(code=code, column=column).is_empty(), f
        others = f.filter(pl.col("severity") != "info", pl.col("code") != code)
        assert others.is_empty(), others

    def test_the_value_is_the_audits_own_number(self):
        df = cs.AUDIT_PLANTED["minus_999_on_5pct"][0](0)
        bank = rp.ModelBank([cs.audit_spec(df)])
        bank.fit_predict(df)
        row = bank.check().filter(code="sentinel", column="x1").row(0, named=True)
        a = bank.audit().filter(column="x1").row(0, named=True)
        assert row["value"] == a["top_count"] / a["count"]
        assert row["threshold"] == _check.SENTINEL_SHARE
        assert "-999" in row["message"]
        df = cs.AUDIT_PLANTED["random_walk"][0](0)
        bank = rp.ModelBank([cs.audit_spec(df)])
        bank.fit_predict(df)
        row = bank.check().filter(code="random_walk").row(0, named=True)
        assert row["value"] == bank.audit().filter(column="x1")["unit_root_t"][0]

    def test_frozen_is_an_atom_of_changes_at_zero(self):
        """``frozen`` weighs the rows equal to the row before against the
        changes at the column's smallest nonzero step (review 6, C-1), less
        the repeats its values' frequencies give by chance: its value is
        ``(repeats - chance - at_step) / sqrt(repeats + at_step)``, against
        five. A column that moves on a coarse grid, its smallest step half
        its moves or more, repeats as one of its own steps, and is not
        told; nor is a sentinel on a fifth of the rows, whose repeats are
        chance's."""
        df = cs.AUDIT_PLANTED["stuck_50_rows"][0](0)
        bank = rp.ModelBank([cs.audit_spec(df)])
        bank.fit_predict(df)
        row = bank.check().filter(code="frozen").row(0, named=True)
        a = bank.audit().filter(column="x1").row(0, named=True)
        repeats, at_step = a["equal_prev"], a["min_change_count"]
        assert (repeats, at_step) == (50, 1)
        chance = a["adjacent"] * a["equal_by_chance"]
        assert row["value"] == (repeats - chance - at_step) / math.sqrt(repeats + at_step)
        assert row["threshold"] == _check.FROZEN_SIGMAS
        df = cs.AUDIT_CLEAN["persistent_discrete"](0)
        bank = rp.ModelBank([cs.audit_spec(df)])
        bank.fit_predict(df)
        moves = bank.audit().select(
            "column", share=pl.col("min_change_count") / (pl.col("adjacent") - pl.col("equal_prev"))
        )
        assert (moves["share"] >= _check.FROZEN_GRID).all(), moves
        assert bank.check().filter(code="frozen").is_empty()

    def test_heavy_tails_reports_the_statistic_that_fired(self):
        """``heavy_tails`` on a kurtosis alone reports the kurtosis beside
        its own threshold, and on a robust z the robust z (review 6, G-11:
        the robust z was reported with its threshold of 10 whichever fired,
        a value below its own line)."""
        rng = np.random.default_rng(0)
        n = cs.N
        # A unit normal with 3% of its rows at +-8: a kurtosis near 12, and
        # no value 10 robust standard deviations out.
        kurt = np.where(rng.random(n) < 0.03, 8.0 * rng.choice([-1.0, 1.0], n), rng.normal(size=n))
        far = rng.normal(size=n)
        far[n // 2] = 30.0
        df = pl.DataFrame({"t": np.arange(n, dtype=float), "kurt": kurt, "far": far})
        bank = rp.ModelBank([cs.audit_spec(df)])
        bank.fit_predict(df)
        a = {r["column"]: r for r in bank.audit().iter_rows(named=True)}
        assert a["kurt"]["kurtosis"] >= _check.HEAVY_KURTOSIS > 0
        assert a["kurt"]["robust_z"] < _check.HEAVY_ROBUST_Z
        assert a["far"]["robust_z"] >= _check.HEAVY_ROBUST_Z
        f = {r["column"]: r for r in bank.check().filter(code="heavy_tails").iter_rows(named=True)}
        assert (f["kurt"]["value"], f["kurt"]["threshold"]) == (
            a["kurt"]["kurtosis"],
            _check.HEAVY_KURTOSIS,
        )
        assert (f["far"]["value"], f["far"]["threshold"]) == (
            a["far"]["robust_z"],
            _check.HEAVY_ROBUST_Z,
        )

    def test_an_audit_alone_reports_steps_back_and_restarts(self):
        """An audit-only bank reports the summary's steps back and restarts
        as a model's spec does (review 6, F-6 first half: the audit's
        findings returned before the clock's were read)."""
        t = np.arange(cs.N, dtype=float)
        t[1200:] -= 600.0  # a restart
        df = cs.AUDIT_CLEAN["model_independent"](0).with_columns(t=pl.Series(t))
        audit = cs.audit_spec(df, restart_after_step_back=100.0)
        model = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            clock="t",
            gap_cap=10.0,
            half_life=50.0,
            restart_after_step_back=100.0,
        )
        alone = cs.findings(df, [audit])
        beside = cs.findings(df, [audit, model])
        for spec, f in (("audit", alone), ("audit", beside), ("m", beside)):
            got = {r["code"]: r["value"] for r in f.filter(spec=spec).iter_rows(named=True)}
            assert got.get("step_back") == 1.0, (spec, f)
            assert got.get("resets") == 1.0, (spec, f)
        msg = alone.filter(code="resets")["message"][0]
        assert "keeps its counts" in msg, msg

    def test_a_column_missing_everywhere_is_an_error_and_partly_information(self):
        df = cs.AUDIT_CLEAN["model_independent"](0).with_columns(
            x1=pl.lit(None, pl.Float64), x2=pl.when(pl.col("t") % 4 == 0).then(None).otherwise("x2")
        )
        f = cs.audit_findings(df).filter(code="missing")
        got = {r["column"]: r["severity"] for r in f.iter_rows(named=True)}
        assert got == {"x1": "error", "x2": "info"}

    @pytest.mark.parametrize("chunks", [7, 600])
    def test_the_findings_do_not_depend_on_the_chunking(self, chunks):
        df = cs.AUDIT_PLANTED["stuck_50_rows"][0](0).with_columns(
            x2=pl.Series(np.where(np.arange(cs.N) % 9 == 0, np.inf, np.arange(cs.N) % 7))
        )
        one = cs.audit_findings(df)
        assert {"frozen", "sentinel", "few_values"} <= set(one["code"])
        assert cs.audit_findings(df, chunks=chunks).equals(one)

    def test_an_audit_beside_the_models_moves_none_of_their_findings(self):
        df, specs = cs.planted_collinear(0)
        alone = cs.findings(df, specs)
        beside = cs.findings(df, [*specs, cs.audit_spec(df)])
        assert beside.filter(pl.col("spec") != "audit").equals(alone)
        assert set(beside.filter(spec="audit")["code"]) <= {"duplicate"}

    def test_every_code_is_in_the_docstring(self):
        doc = rp.ModelBank.check.__doc__ or ""
        codes = {code for _, code, _ in cs.AUDIT_PLANTED.values()}
        assert {f"``{c}``" for c in codes | {"missing", "constant"}} <= {
            w for w in doc.split() if w.startswith("``")
        }


class TestAuditTenSeeds:
    """The measurement the docstring quotes: no error or warning on any of the
    twelve clean shapes over ten seeds, and every planted problem found on
    every seed, on its column. Fast enough for the essentials, as
    ``TestTenSeeds`` is."""

    @pytest.mark.parametrize("shape", sorted(cs.AUDIT_CLEAN))
    def test_no_false_alarm(self, shape):
        for seed in range(10):
            f = cs.audit_findings(cs.AUDIT_CLEAN[shape](seed))
            assert f.filter(pl.col("severity") != "info").is_empty(), (seed, f)

    @pytest.mark.parametrize("name", sorted(cs.AUDIT_PLANTED))
    def test_every_seed_finds_it(self, name):
        make, code, column = cs.AUDIT_PLANTED[name]
        if name == "random_walk":
            # A 1% Dickey-Fuller test (MacKinnon 2010 tau_c(n)) rejects a true
            # random walk on 1% of draws by construction.
            hits = 0
            for seed in range(1, 10):
                df = make(seed)
                bank = rp.ModelBank([cs.audit_spec(df)])
                bank.fit_predict(df)
                a = bank.audit().filter(column=column).row(0, named=True)
                fired = not bank.check().filter(code=code, column=column).is_empty()
                assert fired == _random_walk_rule(a), seed
                hits += int(fired)
            assert hits >= 8
            return
        for seed in range(1, 10):
            f = cs.audit_findings(make(seed))
            assert not f.filter(code=code, column=column).is_empty(), (seed, f)


def test_check_places_every_regression():
    """A new regression joins ``_check._REGRESSIONS`` (``few_rows``), and is
    measured for ``_UNCENTRED_LIMITS`` if it does not centre its features.
    ``holt`` sits out: it fits a level and a trend to the target alone;
    ``ar`` and ``vector_ar``, whose rows before their lags fill teach nothing,
    so a count of their learned rows against their coefficients is not
    ``few_rows``' reading; ``sarima``, whose start reports nothing until its
    standard errors pass its gate, which is its own reading of too few rows;
    and ``isotonic``, which has no coefficients: its fit
    is identified at a feature once rows lie on both sides of it, which it
    reports itself; nor do the trees and forests (``krls``,
    ``hoeffding_tree_regressor``, ``amf_regressor``, ``hat_regressor``, ``sgt_regressor``,
    ``amrules``, ``arf_regressor``), nor ``knn_regressor``, which have no
    coefficients to count rows against; nor ``online_bagging_regressor``,
    which emits none whatever its base."""
    from test_model_registry import REGRESSIONS

    assert (
        REGRESSIONS
        - {
            "holt",
            "ar",
            "isotonic",
            "krls",
            "vector_ar",
            "hoeffding_tree_regressor",
            "amf_regressor",
            "hat_regressor",
            "sgt_regressor",
            "amrules",
            "arf_regressor",
            "online_bagging_regressor",
            "knn_regressor",
            "sarima",
        }
        == _check._REGRESSIONS
    )
    assert set(_check._UNCENTRED_LIMITS) <= _check._REGRESSIONS
    assert _check._RIDGED <= _check._REGRESSIONS
    assert set(_native.model_kinds()) >= _check._GRAMMED


def test_without_numpy_the_gram_checks_say_they_did_not_run(monkeypatch):
    df, specs = cs.planted_collinear(0)
    bank = rp.ModelBank(specs[:1])
    bank.fit_predict(df)
    assert "collinear" in set(bank.check()["code"])
    real_import = builtins.__import__

    def no_numpy(name, *a, **kw):
        if name == "numpy":
            raise ModuleNotFoundError("No module named 'numpy'")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_numpy)
    f = bank.check()
    assert "collinear" not in set(f["code"])
    row = f.filter(code="not_checked").row(0, named=True)
    assert row["severity"] == "info"
    assert "rheon[numpy]" in row["message"]
    # A bank that has seen no rows says nothing: there is no group whose
    # Gram the checks would have read, so nothing was left unchecked.
    unfed = rp.ModelBank(specs[:1]).check()
    assert unfed.is_empty(), unfed
    monkeypatch.setattr(builtins, "__import__", real_import)
    assert rp.ModelBank(specs[:1]).check().is_empty()


def _random_walk_rule(a: dict) -> bool:
    """The rule ``random_walk`` reads, from the audit's own columns: the
    column persists (its lag-1 slope told from 0) and its Dickey-Fuller
    statistic is above MacKinnon's 1% value."""
    n, r, tau = a["adjacent"], a["autocorr"], a["unit_root_t"]
    if tau is None or r is None or n <= 2:
        return False
    persists = r >= 1.0 or r * math.sqrt(n - 2) / math.sqrt(1.0 - r * r) > 1.96
    return persists and tau > _check.mackinnon_tau_c_1pct(n)


def test_mackinnon_tau_c_matches_statsmodels_and_detects_short_random_walk():
    """MacKinnon (2010)'s 5% and 1% critical values match statsmodels to
    1e-12. Review 584, M17-9 and P7-8: ``random_walk`` reads the condition a
    row count stood for, the column persisting and not told from a unit root,
    at the 1% level 2.0.0 read: a random walk of 20 rows is found, where the
    floor of 25 pairs said nothing, and white noise of any length is not."""
    from statsmodels.tsa.adfvalues import mackinnoncrit

    for n in (25, 30, 50, 100, 250, 1000, 10_000):
        crit = mackinnoncrit(N=1, regression="c", nobs=n)
        assert _check.mackinnon_tau_c(n) == pytest.approx(float(crit[1]), abs=1e-12, rel=1e-12)
        assert _check.mackinnon_tau_c_1pct(n) == pytest.approx(float(crit[0]), abs=1e-12, rel=1e-12)

    def audited(x: np.ndarray) -> rp.ModelBank:
        frame = pl.DataFrame({"t": np.arange(len(x), dtype=float), "x": x})
        bank = rp.ModelBank([rp.spec.audit("a", columns=["x"], clock="t", gap_cap=10.0)])
        bank.fit_predict(frame)
        return bank

    rng = np.random.default_rng(7)
    rw = np.cumsum(rng.normal(size=40))
    bank40 = audited(rw)
    f40 = bank40.check().filter(code="random_walk")
    assert f40.height == 1
    assert f40["threshold"][0] == pytest.approx(_check.mackinnon_tau_c_1pct(39), abs=1e-12)

    # 20 rows, below the old floor of 25 pairs: the random walk is found.
    bank20 = audited(rw[:20])
    a20 = bank20.audit().filter(column="x").row(0, named=True)
    assert _random_walk_rule(a20)
    assert bank20.check().filter(code="random_walk").height == 1
    # White noise: the check is the rule, and fires about 1% of the time.
    flagged = 0
    for seed in range(200):
        bw = audited(np.random.default_rng(1000 + seed).normal(size=12))
        aw = bw.audit().filter(column="x").row(0, named=True)
        fired = not bw.check().filter(code="random_walk").is_empty()
        assert fired == _random_walk_rule(aw), seed
        flagged += int(fired)
    assert flagged <= 6, flagged  # about 1% of 200, with room for chance


def test_lasso_solve_failures_uses_rate_threshold():
    """Review 584, P7-4: lasso's ``solve_failures`` is told by its rate over
    the model's own count of descents (one per target and penalty of each
    solve), past the binomial tail at 5%, whatever the solve schedule: at a
    half-life of 50, 500 and 5,000 rows, where a solve runs every
    ``half_life / 50`` rows, a lasso whose every solve fails is told, where
    the rate over rows had gone quiet past 1,000."""
    rng = np.random.default_rng(0)
    n = 2000
    x0 = rng.normal(size=n)
    x1 = x0 + 1e-4 * rng.normal(size=n)
    y = 2.0 * x0 - x1 + 0.1 * rng.normal(size=n)
    df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})
    for half_life in (50.0, 500.0, 5000.0):
        spec = rp.spec.lasso(
            "las",
            targets=["y"],
            features=["x0", "x1"],
            half_life=half_life,
            penalties=[1e-4],
            max_iter=2,
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        n_fail = bank.solve_failures()["solve_failures"].item()
        solves = bank._native.solve_attempts()[0][0][1]
        assert solves is not None and 0 < n_fail <= solves, (half_life, n_fail, solves)
        f = bank.check().filter(code="solve_failures")
        assert f.height == 1, (half_life, n_fail, solves)
        row = f.row(0, named=True)
        assert row["severity"] == "info"
        assert row["threshold"] == _check.LASSO_FAIL_RATE
        assert row["value"] == pytest.approx(n_fail / solves, rel=1e-12)

    # The binomial tail decides, with no floor of rows: 2 of 2 is told, 2 of
    # 20 is not, and 11 of 10,000,000 is not.
    g_key = bank.summary()["group"][0]
    for solves, fails, should_fire in [
        (10_000_000, 11, False),
        (20, 2, False),
        (2, 2, True),
        (100, 12, True),
    ]:
        found = _check._spec_findings(
            bank,
            0,
            None,
            {("las", g_key): fails},
            {("las", g_key): solves},
            np,
        )
        codes = [r.code for r in found]
        assert ("solve_failures" in codes) == should_fire, (solves, fails, codes)


def test_a_vif_and_a_correlation_are_read_against_their_own_noise():
    """No wait of ten Kish rows a coefficient: a VIF is signal where its
    ``R²``'s exact ``F`` tail is under the level, and a correlation where
    its ``t`` is, both sides of each, against scipy's tails."""
    from scipy.stats import f as f_dist
    from scipy.stats import t as t_dist

    level = _check.GRAM_LEVEL
    r2 = 1.0 - 1.0 / 30.0
    for n in (7.0, 12.0, 40.0):
        stat = (r2 / 4.0) / ((1.0 - r2) / (n - 5.0))
        want = f_dist.sf(stat, 4.0, n - 5.0)
        assert _check._f_sf(stat, 4.0, n - 5.0) == pytest.approx(want, rel=1e-10)
        assert _check.vif_is_signal(30.0, n, 5) is bool(want < level)
    assert not _check.vif_is_signal(30.0, 7.0, 5)
    assert _check.vif_is_signal(30.0, 40.0, 5)
    # the edge: the n at which a VIF of 30 among five features passes
    edge = next(
        n for n in range(6, 200) if f_dist.sf((r2 / 4) / ((1 - r2) / (n - 5)), 4, n - 5) < level
    )
    assert not _check.vif_is_signal(30.0, edge - 1.0, 5) and _check.vif_is_signal(
        30.0, float(edge), 5
    )
    for n in (4.0, 9.0):
        r = 0.99999
        tt = r * math.sqrt((n - 2.0) / (1.0 - r * r))
        assert _check.corr_is_signal(r, n) is bool(2.0 * t_dist.sf(tt, n - 2.0) < level)
    assert not _check.corr_is_signal(0.9999, 2.0)


@pytest.mark.parametrize("values", [2, 10])
def test_few_values_waits_for_the_set_to_be_complete_not_a_count(values):
    """Good and Turing: the chance the next row brings an unseen value is
    at most the distinct values over the rows, so ``few_values`` speaks once
    that is at most ``FEW_VALUES_UNSEEN``: a flag at 40 rows and not at 39,
    ten values at 200 and not at 199."""
    edge = int(values / _check.FEW_VALUES_UNSEEN)
    for n, told in [(edge - 1, False), (edge, True)]:
        rng = np.random.default_rng(n)
        df = pl.DataFrame(
            {
                "t": np.arange(n, dtype=float),
                "x": (np.arange(n) % values).astype(float),
                "z": rng.standard_normal(n),
            }
        )
        f = cs.audit_findings(df)
        got = set(f.filter(code="few_values")["column"])
        assert ("x" in got) is told, (n, f)


def test_conformal_delay_fires_past_loop_gain_threshold_and_not_below(tmp_path):
    """A fixed conformal_rate (set explicitly: a delayed spec now defaults to
    ``"auto"``) under a label delay warns once the delayed loop
    gain ``rate * g(alpha) * n_held`` reaches ``CONFORMAL_DELAY_GAIN`` (1.0),
    stays silent below it, under ``conformal_rate="auto"``, and without a delay,
    and matches across chunking, save/load, and ``predict``."""
    from datetime import datetime, timedelta

    rng = np.random.default_rng(42)
    n = 600
    x0 = rng.standard_normal(n)
    y = 1.5 * x0 + rng.standard_normal(n)
    t = np.arange(n, dtype=float)
    df = pl.DataFrame({"t": t, "x0": x0, "y": y})

    # At conformal=0.9 (g = 0.20627) and rate=0.05, k = 0.0103135, so the exact
    # threshold k * n = 1.0 falls between n = 96 (0.990) and n = 97 (1.0004).
    for embargo, should_fire in [(96.0, False), (97.0, True)]:
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            conformal=0.9,
            conformal_rate=0.05,
            embargo=embargo,
        )
        bank = rp.ModelBank([spec])
        bank.fit(df)
        f = bank.check().filter(code="conformal_delay")
        assert (f.height == 1) is should_fire, (embargo, f)
        if should_fire:
            row = f.row(0, named=True)
            assert row["severity"] == "warning"
            assert row["threshold"] == _check.CONFORMAL_DELAY_GAIN
            assert row["value"] == pytest.approx(
                0.05 * _check._conformal_gain(0.9, True) * embargo, rel=1e-12
            )
            assert 'conformal_rate="auto"' in row["message"]

    # Asymmetric conformal halves each side's gain: n = 193 is below 1.0, n = 194 is above.
    for embargo, should_fire in [(193.0, False), (194.0, True)]:
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            conformal=0.9,
            conformal_rate=0.05,
            conformal_symmetric=False,
            embargo=embargo,
        )
        bank = rp.ModelBank([spec])
        bank.fit(df)
        f = bank.check().filter(code="conformal_delay")
        assert (f.height == 1) is should_fire, (embargo, f)

    # Multi-level conformal checks the tightest level (0.5 -> g = 0.6366):
    # at rate=0.05, n = 31 gives 0.987 (silent), n = 32 gives 1.019 (warns).
    for embargo, should_fire in [(31.0, False), (32.0, True)]:
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=200.0,
            conformal=[0.5, 0.9],
            conformal_rate=0.05,
            embargo=embargo,
        )
        bank = rp.ModelBank([spec])
        bank.fit(df)
        f = bank.check().filter(code="conformal_delay")
        assert (f.height == 1) is should_fire, (embargo, f)

    # label_clock (variable delay, mean ~150 rows) warns on a fixed 0.05, stays
    # silent on conformal_rate="auto" and on lowered fixed rate.
    label_t = t + 150.0
    df_lc = df.with_columns(pl.Series("lt", label_t))
    specs_lc = [
        rp.spec.ewridge(
            "fixed",
            targets=["y"],
            features=["x0"],
            clock="t",
            gap_cap=50.0,
            half_life=200.0,
            label_clock="lt",
            conformal=0.9,
            conformal_rate=0.05,
        ),
        rp.spec.ewridge(
            "auto",
            targets=["y"],
            features=["x0"],
            clock="t",
            gap_cap=50.0,
            half_life=200.0,
            label_clock="lt",
            conformal=0.9,
            conformal_rate="auto",
        ),
        rp.spec.ewridge(
            "tuned",
            targets=["y"],
            features=["x0"],
            clock="t",
            gap_cap=50.0,
            half_life=200.0,
            label_clock="lt",
            conformal=0.9,
            conformal_rate=0.015,
        ),
        rp.spec.ewridge(
            "nodelay",
            targets=["y"],
            features=["x0"],
            clock="t",
            gap_cap=50.0,
            half_life=200.0,
            conformal=0.9,
        ),
    ]
    bank = rp.ModelBank(specs_lc)
    bank.fit(df_lc)
    f = bank.check().filter(code="conformal_delay")
    assert set(f["spec"]) == {"fixed"}, f
    assert f["column"][0] == "lt"

    # Temporal clock + duration embargo.
    t0 = datetime(2025, 1, 1)
    df_dt = pl.DataFrame(
        {
            "ts": [t0 + timedelta(minutes=i) for i in range(n)],
            "x0": x0,
            "y": y,
        }
    )
    spec_dt = rp.spec.ewridge(
        "dt",
        targets=["y"],
        features=["x0"],
        clock="ts",
        gap_cap="30m",
        half_life="200m",
        embargo="2h",
        conformal=0.9,
        conformal_rate=0.05,
    )
    bank_dt = rp.ModelBank([spec_dt])
    bank_dt.fit(df_dt)
    f_dt = bank_dt.check().filter(code="conformal_delay")
    assert f_dt.height == 1 and f_dt["column"][0] == "ts", f_dt

    # Save/load, chunk invariance, and predict() non-mutation.
    bank_dt.save(tmp_path / "dt.state")
    assert rp.ModelBank.load(tmp_path / "dt.state").check().equals(bank_dt.check())
    chunked = rp.ModelBank([spec_dt])
    for part in df_dt.iter_slices(37):
        chunked.fit(part)
    assert chunked.check().equals(bank_dt.check())
    before = bank_dt.check()
    bank_dt.predict(df_dt.tail(50))
    assert bank_dt.check().equals(before)
