"""T-A5: the common semantics (docs/PLAN.md section 3) are claimed to be
model-independent, so they are asserted for *every* model rather than only for
ewridge.

Anything a model is genuinely allowed to differ on is listed explicitly here
rather than skipped silently:

- `rls` is predict-only for **all** targets when **any** target is null,
  because `P` is shared across targets (documented deviation, PLAN section 4.2).
- `lasso` names its output slots by path point (`pred_y0__p0.1`), because the
  selected penalty is part of the output semantics.
- `ftrl` predicts a probability, so it is fed a 0/1 target.
"""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from rheon import polars as rp

TIER = "essential"

#: (name, extra spec kwargs). One entry per model the bank can build;
#: `test_model_registry` holds this list to exactly that.
MODELS = [
    ("ewridge", {"max_rows_between_solves": 1}),
    ("rls", {"delta": 1.0}),
    ("kalman", {"coef_half_life": 100.0}),
    ("lasso", {"penalties": [0.0], "max_rows_between_solves": 1}),
    ("huber", {"max_rows_between_solves": 1}),
    ("quantile", {"quantile": 0.5, "max_rows_between_solves": 1}),
    ("ftrl", {}),
    ("sgd", {"learning_rate": 0.01}),
    ("fm", {"n_factors": 3}),
    ("tobit", {}),
    ("pa", {}),
    ("glm", {}),
    ("expectile", {"expectile": 0.8}),
    # Holt is the one model with no features, so it opts out of the shared set.
    ("holt", {"features": None}),  # no features keyword
    # The features as exogenous regressors beside two lags of the target.
    ("ar", {"lags": 1, "ridge": 1e-3}),
    # One feature, read beyond the rows at its nearer end.
    ("isotonic", {"features": ["x0"], "out_of_bounds": "clip"}),
    # Every target's lags in every target's equation, the features beside.
    ("vector_ar", {"lags": 1, "ridge": 1e-3}),
    # Explicit gamma: checks short-frame null/warmup plumbing; automatic scale
    # calibration is tested in test_krls_scale.py.
    ("krls", {"max_atoms": 30, "gamma": 0.5}),
    ("hoeffding_tree_regressor", {"half_life": None, "grace_period": 20.0, "delta": 1e-2}),
    ("amf_regressor", {"half_life": None, "n_estimators": 4}),
    ("hat_regressor", {"half_life": None, "grace_period": 20.0, "delta": 1e-2}),
    ("sgt_regressor", {"half_life": None, "grace_period": 20.0, "delta": 1e-2}),
    ("amrules", {"half_life": None, "n_min": 20.0, "delta": 1e-2}),
    ("arf_regressor", {"half_life": None, "n_models": 3, "grace_period": 20.0}),
    (
        "online_bagging_regressor",
        {
            "half_life": None,
            "n_models": 3,
            "base": {"type": "hoeffding_tree_regressor", "grace_period": 20.0},
        },
    ),
    # Its neighbors in a window of rows; two, so a dozen rows reach them.
    ("knn_regressor", {"window_rows": 40, "n_neighbors": 2}),
    # The features as exogenous regressors of an AR(1); no decay.
    # The bound loose: this checks the plumbing, not the accuracy, which the oracle tests hold at
    # the default max_se.
    ("sarima", {"order": (1, 0, 0), "half_life": None, "max_se": 1e3}),
]

#: The regressions with no `coef`: `isotonic`'s fit is a curve, `krls`'s is in an RKHS,
#: trees partition features, and `knn_regressor` averages its neighbors.
NO_COEF = frozenset(
    {
        "isotonic",
        "krls",
        "hoeffding_tree_regressor",
        "amf_regressor",
        "hat_regressor",
        "sgt_regressor",
        "amrules",
        "arf_regressor",
        "online_bagging_regressor",
        "knn_regressor",
    }
)

#: A second configuration of a model above, swept through the same
#: invariants: `ewridge` with the Gram update blocked (E51). The block is an
#: implementation of the same model, so everything here has to hold for it
#: too. The block, 5, is chosen not to divide the solve cadence, 4 rows, so a
#: solve merges a partial block on every cycle.
VARIANTS = [
    ("ewridge", {"solve_every": 4.0, "max_rows_between_solves": 8, "gram_block_rows": 5}),
]
SWEEP = MODELS + VARIANTS
IDS = [m for m, _ in MODELS] + [f"{m}-blocked" for m, _ in VARIANTS]

#: The models fed a 0/1 target: `ftrl` predicts a probability, and `glm`'s
#: default Poisson family takes counts, which a 0/1 target is and a linear
#: one is not.
BINARY = {"ftrl", "glm"}

#: Models that treat a null in *any* target as predict-only for all targets.
SHARED_STATE_MODELS = {"rls"}

#: What a refusal raises, wrapped or not by version, as `test_frame._REFUSAL`
#: says: a refusal is one of these, never a panic nor any other exception.
_REFUSAL = (pl.exceptions.ComputeError, ValueError)


def build(model, extra, **kw):
    opts = dict(targets=["y0"], features=["x0", "x1"], half_life=200.0, min_weight=2.0)
    opts.update(extra)
    opts.update(kw)
    if opts.get("features", ()) is None:
        del opts["features"]  # a model with no features keyword (holt)
    return getattr(rp.spec, model)("m", **opts)


def slot(out, prefix, model):
    """The first output field with this prefix (lasso suffixes by path point)."""
    fields = [f.name for f in out.schema["m"].fields if f.name.startswith(prefix)]
    assert fields, f"{model}: no field starting with {prefix!r}"
    return out["m"].struct.field(fields[0]).to_list()


def decays(model: str) -> bool:
    """The registry's capability (`test_model_registry.decays`), imported
    here, since that module imports this one's ``MODELS``."""
    from test_model_registry import decays as registered

    return registered(model)


#: The kinds that read a noisy target where the others read the line: an
#: estimated `sarima` on a target its features give exactly has innovations
#: of variance 0, whose likelihood has no maximum, so its start is withheld
#: on every row (held in its own tests); with noise it opens. So does
#: ``tobit``, whose noise ``sigma`` would be 0 on exact rows: no maximum.
NOISY_TARGET = {"sarima": 0.3, "tobit": 0.3}


def frame(n=40, seed=0, binary=False, noise=0.0, model=None):
    """``y0 = 2 x0 - x1`` plus ``noise`` times a standard normal (none by
    default: the line every sweep above reads at a spread of zero; the
    kind's ``NOISY_TARGET`` where it has one)."""
    noise = noise or NOISY_TARGET.get(model, 0.0)
    rng = np.random.default_rng(seed)
    x0, x1 = rng.standard_normal(n), rng.standard_normal(n)
    y = (rng.random(n) < 0.5).astype(float) if binary else x0 * 2.0 - x1
    if noise and not binary:
        y = y + noise * rng.standard_normal(n)
    return pl.DataFrame({"x0": x0, "x1": x1, "y0": y, "t": np.arange(float(n)), "w": np.ones(n)})


def run(model, extra, df, **kw):
    return rp.ModelBank([build(model, extra, **kw)]).fit_predict(df)


#: The sweep less ``holt``, which takes no features to null: generated
#: without it rather than skipped.
WITH_FEATURES = [(m, e) for m, e in SWEEP if m != "holt"]
WITH_FEATURES_IDS = [i for (m, _), i in zip(SWEEP, IDS, strict=True) if m != "holt"]


#: The rows a model learns nothing from before its first learned row:
#: ``ar``'s first ``max(lags)`` values of a target are only lags (one, at
#: the sweep's ``lags=1``), so the target's own weight, which its
#: ``min_weight`` reads (hard rule 8), starts that many rows later than
#: ``weight_sum``.
HOLD_BACK = {"ar": 1, "vector_ar": 1}
#: The kinds whose estimated start waits on its own condition, not a count
#: of rows: ``sarima``'s opens once its fit is identified, every standard
#: error under the bound and ``phi``'s interval ``phi ± 2 se`` inside the
#: region, which on a few rows it is not; ``glm``'s default ``standardize=True``
#: withholds rows whose linear-index variance ``s²(x) = ρ q(x) > 1`` as
#: ``not_identified`` (PLAN 693), so 2 or 3 rows of 0/1 counts do not open
#: a 3-coefficient fit; ``quantile`` withholds its least-squares fit as
#: ``not_identified`` until its rows' Kish size is past ``k + 1`` by enough to
#: know the fit to within the noise, 6.4 rows at three coefficients, whatever
#: the spec says. Where a test counts the rows a ``min_weight`` holds,
#: it switches off that extra wait (``GIVEN``), while the ``withheld_reason``
#: check on ``below_min_weight`` still runs on the default spec.
START_WAIT = {"sarima", "glm", "tobit", "quantile"}
#: ``sarima`` at given parameters, statsmodels' order for two features: the
#: features' coefficients, ``phi``, then ``sigma2``; ``glm`` unstandardized
#: so ``min_weight`` is its only wait.
GIVEN = {
    "sarima": {"order": (1, 0, 0), "half_life": None, "params": [2.0, -1.0, 0.0, 0.09]},
    "glm": {"standardize": False, "max_se": float("inf")},
}
#: The kinds with a noise gate on by default, ``sqrt(1 + edf / (n_kish -
#: edf - 1))`` at ``sqrt(2)``: with as many rows as coefficients there are no
#: residual degrees of freedom, so they withhold on their own account. Off
#: where a test counts the rows a ``min_weight`` holds (`OFF`), with the
#: in-sample warm-up, whose first solve waits on ``min_weight`` alone: the
#: bound's waits too until Kish's size of the rows learned reaches a row per
#: coefficient, and under decay three rows read a hair under three.
NOISE_GATED = frozenset({"ewridge", "ar", "vector_ar", "rls", "kalman", "tobit"})
#: The noise gate off, as `NOISE_GATED` says.
OFF = {"max_error_inflation": float("inf"), "error_inflation_form": "in_sample"}


def off(model: str) -> dict:
    """`OFF` in `model`'s words: ``kalman``'s form before the bound is
    ``"per_row"``, and ``tobit`` has one form, so takes no
    ``error_inflation_form``."""
    if model == "tobit":
        return {"max_error_inflation": float("inf")}
    return {**OFF, "error_inflation_form": "per_row"} if model == "kalman" else OFF


@pytest.mark.parametrize(("model", "extra"), WITH_FEATURES, ids=WITH_FEATURES_IDS)
def test_feature_null_skips_the_row_entirely(model, extra):
    df = frame(binary=model in BINARY, model=model)
    x = df["x0"].to_list()
    x[10] = None
    df = df.with_columns(x0=pl.Series(x, dtype=pl.Float64))
    out = run(model, extra, df)
    assert slot(out, "weight_sum", model)[10] is None
    assert slot(out, "pred_", model)[10] is None
    # ...and the clock still advanced: the next row is not treated as first
    assert slot(out, "weight_sum", model)[11] is not None


#: A clock column, so a skipped row's gap folds into the next row's and a
#: deleted row is the same stream; and a weight column to null or zero.
CLOCKED = dict(clock="t", gap_cap=100.0, weight="w")


def _fields(out):
    return out.select("m").unnest("m")


@pytest.mark.parametrize(("model", "extra"), SWEEP, ids=IDS)
class TestNullPolicy:
    """What a null does to the model, not only to the row: asserted on the
    row alone, these held whatever the model learned from it, since the
    stream layer writes the row's fields (review 2026-10-05, TB13)."""

    def test_target_null_is_predict_only(self, model, extra):
        """A null target is scored and not learned. The row has its
        prediction and no residual. And the model learns nothing from it:
        every later row is what it is with the row at weight 0, field for
        field and ``coef`` included -- but ``weight_sum``, the shared weight,
        which counts every processed row (hard rule 8) and so is the
        zero-weight stream's plus the row's weight, decayed. To rounding: the
        null target's row is a step of the clock and the zero-weight row is
        none (hard rule 9), so the next row's decay is one factor over two
        unit steps against two, ``2^(-2/h)`` against ``2^(-1/h)^2``. `kalman`, `sgd`,
        `pa` and `ftrl` run unstandardized here: their standardizer takes every processed
        row's features, a null target's included, as `kalman.rs`, `sgd.rs` and
        `ftrl.rs` document (`standardize` is their default). `fm` always
        standardizes, so its later rows are held in `tests/test_fm.py`
        (`test_a_null_target_teaches_the_features_spread_and_nothing_else`)."""
        if model in ("kalman", "sgd", "pa", "ftrl"):
            extra = {**extra, "standardize": False}
        if model == "tobit":
            # About half these rows are at the limit, so by row 21 the exact
            # rows' Kish count is near the `2q + 1` its noise gate opens at,
            # and the row is withheld there: the gate off, the row has a
            # prediction to compare.
            extra = {**extra, **off(model)}
        # `sarima` at estimated parameters: a null target is a slot whose
        # features are known (SARIMAX's endog NaN beside its exog), a
        # zero-weight row a slot the next row's step skips, its features
        # unknown. A slot not observed owes its regressors' coefficients
        # nothing of its regressors (its `z` is its prediction), so the
        # estimator's steps after the two are the same (PLAN 584 B2).
        df = frame(binary=model in BINARY, model=model)
        # Row 21: off the blocked variant's solves (rows 4, 8, ... since its
        # first period ran on the default schedule, task 278), where a row
        # of weight 0 would wait a row to solve and a null target would not.
        row = 21
        y = df["y0"].to_list()
        y[row] = None
        out = run(model, extra, df.with_columns(y0=pl.Series(y, dtype=pl.Float64)), **CLOCKED)
        assert slot(out, "resid_", model)[row] is None, "a null target has no residual"
        # Every model still emits a prediction for the row -- it is the update
        # that is skipped, not the prediction.
        assert slot(out, "pred_", model)[row] is not None
        if model == "fm":
            return
        w = df["w"].to_list()
        w[row] = 0.0
        zero = run(model, extra, df.with_columns(w=pl.Series(w, dtype=pl.Float64)), **CLOCKED)
        a, b = _fields(out).slice(row + 1), _fields(zero).slice(row + 1)
        near = dict(check_exact=False, rel_tol=1e-9, abs_tol=1e-12)
        assert_frame_equal(
            a.drop("weight_sum", "settled_frac"), b.drop("weight_sum", "settled_frac"), **near
        )
        # `settled_frac` is read before the row's step, so the row after the
        # null target's has counted its step and the zero-weight one's not.
        assert_frame_equal(a.select("settled_frac")[1:], b.select("settled_frac")[1:], **near)
        # The rows are one clock unit apart; a kind that decays nothing
        # (`decays`) keeps the row's weight whole.
        lam = 0.5 ** (1.0 / 200.0) if decays(model) else 1.0
        more = a["weight_sum"].to_numpy() - b["weight_sum"].to_numpy()
        # From the row after next, for the same reason as `settled_frac`.
        np.testing.assert_allclose(more[1:], lam ** np.arange(1, len(more)), rtol=1e-9)

    def test_null_weight_skips_the_row(self, model, extra):
        """A null weight skips the row: every field of it is null, and every
        other row is what it is with the row deleted, ``coef`` included."""
        df = frame(binary=model in BINARY, model=model)
        w = df["w"].to_list()
        w[15] = None
        out = _fields(run(model, extra, df.with_columns(w=pl.Series(w)), **CLOCKED))
        assert all(out[c][15] is None for c in out.columns), out.row(15, named=True)
        deleted = run(model, extra, pl.concat([df.slice(0, 15), df.slice(16)]), **CLOCKED)
        assert pl.concat([out.slice(0, 15), out.slice(16)]).equals(
            _fields(deleted), null_equal=True
        )

    def test_negative_weight_is_rejected(self, model, extra):
        df = frame(binary=model in BINARY, model=model)
        w = df["w"].to_list()
        w[5] = -1.0
        df = df.with_columns(w=pl.Series(w, dtype=pl.Float64))
        with pytest.raises(_REFUSAL, match="but a weight must be at least 0"):
            run(model, extra, df, weight="w")


@pytest.mark.parametrize(("model", "extra"), SWEEP, ids=IDS)
class TestWarmup:
    def test_outputs_are_null_until_min_periods(self, model, extra):
        df = frame(binary=model in BINARY, model=model)
        out = run(model, extra, df, min_weight=5.0)
        preds = slot(out, "pred_", model)
        neff = slot(out, "weight_sum", model)
        first = next((i for i, p in enumerate(preds) if p is not None), None)
        assert first is not None, f"{model}: never emitted a prediction"
        assert neff[first] >= 5.0, f"{model}: predicted at weight_sum {neff[first]} < 5"
        assert all(p is None for p in preds[:first])

    def test_a_target_counts_toward_min_periods_only_on_rows_that_carry_it(self, model, extra):
        """Hard rule 8 (docs/PLAN.md task 115 (d)): `weight_sum` is the weight of
        every row, and a target's `min_weight` is checked against the
        weight of the rows that carried it. Ten rows with a null target,
        then the target: under a half-life of 200 its own weight is 1.997
        before row 12 and 2.990 before row 13, so at `min_weight = 2.5`
        every model first predicts on row 13. `pa`, `sgd` and `ftrl` did
        from row 3, on coefficients no target had moved, and `rls` from
        row 11, after one. The noise gate (`NOISE_GATED`) is off here: three
        rows for three coefficients leave no residual degrees of freedom, so
        it withholds row 13 on its own account (`above_max_error_inflation`).
        `sarima` runs at given parameters (`GIVEN`): its estimated start
        waits on its own condition. `tobit` has no given form, and its start
        needs more rows than its four parameters before its likelihood has
        a maximum: the gate's verdict is read from `withheld_reason`, which
        names the start's own wait from row 13 on."""
        df = frame(binary=model in BINARY, model=model)
        y = df["y0"].to_list()
        y[:10] = [None] * 10
        df = df.with_columns(y0=pl.Series(y, dtype=pl.Float64))
        gate = off(model) if model in NOISE_GATED else {}
        out = run(model, GIVEN.get(model, extra), df, min_weight=2.5, **gate)
        preds = slot(out, "pred_", model)
        neff = slot(out, "weight_sum", model)
        first = next((i for i, p in enumerate(preds) if p is not None), None)
        want = 13 + HOLD_BACK.get(model, 0)
        if model in START_WAIT and model not in GIVEN:
            why = slot(out, "withheld_reason", model)
            below = [r == "below_min_weight" for r in why]
            assert below == [i < want for i in range(len(why))], f"{model}: {why}"
            assert first is not None and first >= want, f"{model}: first prediction on {first}"
            return
        assert first == want, f"{model}: first prediction on row {first}"
        assert neff[first] > 12.0, "weight_sum counts every row, the null-target ones too"

    def test_coef_is_null_or_complete_never_empty(self, model, extra):
        """A model that has not solved yet has nothing to report, and every
        other output spells that `null`. `coef` used to spell it as an empty
        list on the warmup rows, which made the documented way to read one
        coefficient -- `coef.list.get(position)` -- raise "index out of
        bounds" instead of returning null (IMPROVEMENTS U7)."""
        df = frame(binary=model in BINARY, model=model)
        # The models that solve on a schedule report nothing until the first
        # solve, which is the state this is about; delay it a few rows, with
        # rows of weight 0, which never solve. (A clock schedule did it until
        # its first period solved on the default schedule, from the first row
        # with weight; task 278.) The rest carry coefficients from row one
        # and never had the problem.
        scheduled = model in ("ewridge", "lasso", "huber", "quantile")
        delay = dict(weight="w") if scheduled else {}
        if scheduled:
            df = df.with_columns(w=pl.Series([0.0] * 3 + [1.0] * (df.height - 3)))
        if model in NO_COEF:
            # A curve, not coefficients: no field to be empty, and no cadence
            # for one.
            out = run(model, extra, df, min_weight=5.0, **delay)
            assert not [f for f in out.schema["m"].fields if f.name.startswith("coef")]
            return
        out = run(model, extra, df, min_weight=5.0, coef_every=1, **delay)
        fields = [f.name for f in out.schema["m"].fields if f.name.startswith("coef")]
        assert fields, f"{model}: no coef field"
        for name in fields:
            c = out["m"].struct.field(name)
            lengths = c.list.len().drop_nulls().to_list()
            assert lengths, f"{model}.{name}: every row is null"
            assert all(n > 0 for n in lengths), f"{model}.{name}: an empty coef list"
            # And the access pattern the docstrings show works on every row:
            # the call itself is the test, since it raised "index out of
            # bounds" on an empty list. What it gives is null exactly where
            # the row has no coefficients.
            first = c.list.get(0)
            assert first.is_null().to_list() == c.is_null().to_list(), f"{model}.{name}"
            if delay:
                assert c[0] is None, f"{model}.{name}: unsolved row is not null"

    def test_n_eff_is_reported_before_the_update(self, model, extra):
        df = frame(binary=model in BINARY, model=model)
        out = run(model, extra, df, min_weight=0.0)
        assert slot(out, "weight_sum", model)[0] == 0.0

    def test_min_weight_reads_the_weight_before_the_rows_decay(self, model, extra):
        """Hard rule 8, at a threshold that tells the two readings apart
        (review S7). Under a half-life of 2 rows, `lam = 2^-1/2`, the weight
        before rows 1, 2 and 3 is 1, 1.707 and 2.207, so `min_weight = 1.5`
        first holds on row 2. A gate that read the weight after the row's
        own decay, `lam` times it, would see 0.707, 1.207 and 1.561 and open
        a row late, on row 3. At a half-life of 200 and the thresholds above
        the two readings open on the same row, so they could not tell.
        The gate's verdict is read from `withheld_reason`, since `huber` and
        `quantile` have no fit to read on row 2 whatever the gate says (at
        `min_weight = 0` too); where a model predicts on row 2, the
        prediction is checked as well. The noise gate (`NOISE_GATED`) is off:
        two rows for three coefficients leave no residual degrees of freedom."""
        df = frame(binary=model in BINARY, model=model)
        gate = off(model) if model in NOISE_GATED else {}
        # A kind that decays nothing (`decays`) is held to the same gate on
        # its undecayed weight, 0, 1, 2 and 3 before rows 0 to 3.
        decay = {"half_life": 2.0} if decays(model) else {}
        out = run(model, extra, df, min_weight=1.5, **decay, **gate)
        neff = slot(out, "weight_sum", model)
        lam = 0.5**0.5 if decays(model) else 1.0
        np.testing.assert_allclose(neff[:4], [0.0, 1.0, 1.0 + lam, 1.0 + lam + lam**2], rtol=1e-12)
        why = slot(out, "withheld_reason", model)
        below = [r == "below_min_weight" for r in why[:4]]
        opens = 2 + HOLD_BACK.get(model, 0)
        want = [i < opens for i in range(4)]
        assert below == want, f"{model}: {why[:4]}, weight_sum {neff[:4]}"
        preds = slot(out, "pred_", model)
        if model != "huber" and model not in START_WAIT:
            assert preds[opens] is not None, f"{model}: no prediction on row {opens}"


@pytest.mark.parametrize(("model", "extra"), SWEEP, ids=IDS)
class TestClockSemantics:
    def _clocked(self, model, extra, t, **kw):
        n = len(t)
        rng = np.random.default_rng(1)
        y = (rng.random(n) < 0.5).astype(float) if model in BINARY else np.arange(float(n))
        df = pl.DataFrame({"t": t, "x0": np.arange(float(n)), "x1": np.ones(n), "y0": y})
        return run(
            model,
            extra,
            df,
            clock="t",
            gap_cap=4.0,
            min_weight=0.0,
            **kw,
        )

    def test_gap_is_capped_at_max_dclock(self, model, extra):
        out = self._clocked(model, extra, [0.0, 1.0, 1e9, 1e9 + 1])
        neff = slot(out, "weight_sum", model)
        # after two rows W = 0.5**(1/200) + 1; the huge gap decays it by
        # 0.5**(4/200), not to nothing (or leaves it un-decayed with no decay)
        w2 = neff[2]
        # A kind that decays nothing (`decays`) counts the row whatever the
        # gap.
        lam = 0.5 ** (4 / 200) if decays(model) else 1.0
        assert neff[3] == pytest.approx(w2 * lam + 1.0, rel=1e-9)

    def test_a_backwards_clock_is_refused_by_default(self, model, extra):
        with pytest.raises(ValueError, match="steps back by 50 at row 2"):
            self._clocked(model, extra, [0.0, 100.0, 50.0, 51.0])

    def test_reset_state_restarts_the_stream(self, model, extra):
        # A step back of any size starts over here: none is a late row.
        out = self._clocked(model, extra, [0.0, 10.0, 5.0, 6.0], restart_after_step_back=0.0)
        assert slot(out, "weight_sum", model)[2] == 0.0

    def test_session_reset(self, model, extra):
        n = 4
        rng = np.random.default_rng(2)
        y = (rng.random(n) < 0.5).astype(float) if model in BINARY else np.arange(float(n))
        df = pl.DataFrame(
            {
                "t": [0.0, 1.0, 2.0, 3.0],
                "session": ["a", "a", "b", "b"],
                "x0": np.arange(float(n)),
                "x1": np.ones(n),
                "y0": y,
            }
        )
        out = run(
            model,
            extra,
            df,
            clock="t",
            gap_cap=4.0,
            session="session",
            session_gap="reset",
            min_weight=0.0,
        )
        assert slot(out, "weight_sum", model)[2] == 0.0


@pytest.mark.parametrize(("model", "extra"), SWEEP, ids=IDS)
class TestUniversalInvariants:
    def test_chunk_invariance(self, model, extra):
        df = frame(n=120, seed=3, binary=model in BINARY, model=model)
        spec = build(model, extra, group=None)
        one = rp.ModelBank([spec]).fit_predict(df).select("m").unnest("m")
        bank = rp.ModelBank([spec])
        many = (
            pl.concat([bank.fit_predict(df.slice(i, 13)) for i in range(0, df.height, 13)])
            .select("m")
            .unnest("m")
        )
        keep = [c for c in one.columns if not c.startswith(("coef", "support_coef"))]
        assert one.select(keep).equals(many.select(keep), null_equal=True)

    def test_groups_are_independent(self, model, extra):
        df = frame(n=120, seed=5, binary=model in BINARY, model=model).with_columns(
            g=pl.Series(["a", "b"] * 60)
        )
        spec = build(model, extra, group="g")
        both = rp.ModelBank([spec]).fit_predict(df)
        solo_df = df.filter(pl.col("g") == "a")
        solo = rp.ModelBank([spec]).fit_predict(solo_df)
        a = both.filter(pl.col("g") == "a").select("m").unnest("m")
        b = solo.select("m").unnest("m")
        keep = [c for c in a.columns if not c.startswith("coef")]
        assert a.select(keep).equals(b.select(keep), null_equal=True)

    def test_outputs_are_never_non_finite(self, model, extra):
        rng = np.random.default_rng(7)
        n = 300
        x0 = rng.standard_normal(n) * 1e3
        x0[rng.random(n) < 0.05] = np.inf
        df = pl.DataFrame(
            {
                "x0": x0,
                "x1": rng.standard_normal(n),
                "y0": (rng.random(n) < 0.5).astype(float)
                if model in BINARY
                else rng.standard_normal(n) * 1e4,
                "t": np.arange(float(n)),
                "w": np.ones(n),
            }
        )
        out = run(model, extra, df)
        for f in out.schema["m"].fields:
            # `coef` and `support_coef` are lists; `withheld_reason` an enum.
            if f.name.startswith("coef") or not f.dtype.is_float():
                continue
            vals = np.array(
                [v for v in out["m"].struct.field(f.name).to_list() if v is not None],
                dtype=float,
            )
            assert np.isfinite(vals).all(), f"{model}: {f.name} produced a non-finite value"


@pytest.mark.parametrize(("model", "extra"), SWEEP, ids=IDS)
class TestANoisyLine:
    """The sweeps above feed a target that is a line with no noise, so every
    residual-scale output is read at a spread of 0. The same invariants on
    ``y = 2 x0 - x1 + 0.5 e``, with the residual scale switched on, where a
    spread is a number: chunking and a save in the middle change none of
    it, the groups do not share it, and it is positive once the model is
    ready."""

    NOISE = 0.5

    def _spec(self, model, extra, **kw):
        return build(model, extra, emit_sigma=True, **kw)

    def test_chunk_invariance(self, model, extra):
        df = frame(n=240, seed=13, binary=model in BINARY, noise=self.NOISE, model=model)
        spec = self._spec(model, extra, group=None)
        one = rp.ModelBank([spec]).fit_predict(df).select("m").unnest("m")
        bank = rp.ModelBank([spec])
        many = (
            pl.concat([bank.fit_predict(df.slice(i, 17)) for i in range(0, df.height, 17)])
            .select("m")
            .unnest("m")
        )
        keep = [c for c in one.columns if not c.startswith(("coef", "support_coef"))]
        assert one.select(keep).equals(many.select(keep), null_equal=True)

    def test_save_load_mid_stream(self, model, extra, tmp_path):
        df = frame(n=240, seed=14, binary=model in BINARY, noise=self.NOISE, model=model)
        spec = self._spec(model, extra)
        a = rp.ModelBank([spec])
        a.fit_predict(df.slice(0, 120))
        p = tmp_path / f"{model}.state"
        a.save(p)
        b = rp.ModelBank.load(p, specs=[spec])
        second = df.slice(120, 120)
        ra = a.fit_predict(second).select("m").unnest("m")
        rb = b.fit_predict(second).select("m").unnest("m")
        assert ra.equals(rb, null_equal=True)

    def test_the_spread_is_a_positive_number_once_ready(self, model, extra):
        if model in BINARY:
            pytest.skip("a 0/1 target has no line to put noise on")
        df = frame(n=240, seed=15, noise=self.NOISE, model=model)
        out = run(model, extra, df, emit_sigma=True).select("m").unnest("m")
        sigma = [c for c in out.columns if c.startswith("sigma")]
        assert sigma, f"{model}: emit_sigma emits no sigma field"
        for c in sigma:
            tail = out[c].drop_nulls().to_numpy()[-100:]
            assert len(tail) == 100, f"{model}: {c} is null late in the stream"
            assert (tail > 0.0).all() and np.isfinite(tail).all(), f"{model}: {c}"
