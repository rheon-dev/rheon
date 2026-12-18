"""``pa`` with its own intercept and a tube of positive width, and ``sgd``
under the Poisson loss and AdaGrad, against river row by row.

``tests/test_second_opinion.py`` holds ``pa`` to river's ``PARegressor``
without an intercept and at ``eps = 0``, and ``sgd`` to scikit-learn's
``SGDRegressor`` under the losses and schedules it shares. The forms here
have no scikit-learn twin: river computes each, given the mapping each class
states.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"


class _Tube:
    """The epsilon-insensitive loss with a tube set before each row."""

    eps = 0.0

    def __call__(self, y_true: float, y_pred: float) -> float:
        return max(abs(y_pred - y_true) - self.eps, 0.0)


class TestAPassiveAggressiveInterceptAndTubeAreRivers:
    """``pa`` with its own intercept and a tube of positive width, held to
    river's ``PARegressor`` on every row in every mode. The intercept is a
    column of ``z`` here, inside ``‖z‖²``, so river is given a constant-1
    feature and no intercept of its own: the augmented form. The tube is
    ``eps·σ_y``, ``σ_y`` the target's own EW standard deviation before the
    row (biased, the row's ``y`` joining after it is judged), where river's
    ``eps`` is a number in the target's units; so river's tube is set before
    each row to ``eps`` times pandas' ``ewm(halflife=).var(bias=True)``
    shifted one row (an ``expanding().var(ddof=0)`` without decay), 0 before
    two rows. The coefficients do not decay under a half-life, as river's
    do not; only ``σ_y`` reads it. Measured 2026-11-04: 2.7e-15 on the
    predictions and 1.3e-15 on the coefficients over 600 rows, with about a
    third of the rows inside the tube."""

    @pytest.mark.parametrize("half_life", [float("inf"), 50.0])
    @pytest.mark.parametrize(("mode", "river_mode"), [("pa", 0), ("pa1", 1), ("pa2", 2)])
    def test_every_row_is_rivers_on_a_constant_feature(self, mode, river_mode, half_life):
        import pandas as pd
        from river import linear_model

        rng = np.random.default_rng(11)
        n, c, eps = 600, 0.3, 0.1
        x = rng.normal(0.0, 1.0, (n, 2))
        y = 3.0 + 1.5 * x[:, 0] - 0.5 * x[:, 1] + rng.normal(0.0, 0.3, n)
        spec = rp.spec.pa(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            mode=mode,
            **({} if mode == "pa" else {"c": c}),
            eps=eps,
            fit_intercept=True,
            half_life=half_life,
            min_weight=0.0,
            coef_every=1,
            standardize=False,
        )
        frame = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y})
        out = rp.ModelBank([spec]).fit_predict(frame)["m"].struct
        pred = out.field("pred_y").to_numpy()
        coef = np.array(out.field("coef").to_list(), dtype=float)
        ys = pd.Series(y)
        if np.isinf(half_life):
            var = ys.expanding().var(ddof=0)
        else:
            var = ys.ewm(halflife=half_life, adjust=True).var(bias=True)
        tube = eps * np.sqrt(var.shift(1).fillna(0.0).to_numpy())
        river = linear_model.PARegressor(C=c, mode=river_mode, eps=eps, learn_intercept=False)
        river.loss = _Tube()
        inside = 0
        for i in range(n):
            row = {"one": 1.0, "x0": x[i, 0], "x1": x[i, 1]}
            river.loss.eps = tube[i]
            want_p = river.predict_one(row)
            assert pred[i] == pytest.approx(want_p, abs=1e-13), (mode, i)
            inside += abs(y[i] - want_p) <= tube[i]
            river.learn_one(row, y[i])
            want = [river.weights.get(k, 0.0) for k in ("one", "x0", "x1")]
            assert coef[i] == pytest.approx(want, abs=1e-13), (mode, i)
        # The tube held rows passive, and the intercept took the level.
        assert 100 < inside < n - 100, inside
        assert coef[-1][0] == pytest.approx(3.0, abs=0.2), coef[-1]


class TestSgdPoissonAndAdaGradAreRivers:
    """``sgd`` under the Poisson loss and under AdaGrad, held to river's
    ``LinearRegression`` row by row: the prediction read before each row,
    the coefficients after it. Unstandardized, without the gradient's clip
    (river clips the loss's gradient, ours each coordinate's), and with the
    intercept as a constant-1 feature: river's ``intercept_lr=0`` keeps its
    own at 0, and ours without ``fit_intercept`` takes no running-mean step
    for a level, which river does not have. Weighted rows too: river's
    ``learn_one(x, y, w)`` scales the loss's gradient by ``w``, and ours by
    ``w / u``, the row's weight over the weights' own size ``u = sum(lam^a
    w^2) / sum(lam^a w)`` (docs/PLAN.md task 788), so river is handed
    ``w / u`` row by row.

    - **Poisson, a constant rate:** river's ``Poisson`` loss is ``exp(η) −
      y η``, its gradient ``exp(η) − y`` and its mean ``exp(η)``, ours
      inside the link's ``±30`` clamp, which no row here reaches. Measured:
      0 at unit weights and 4e-16 relative weighted.
    - **AdaGrad:** ours steps ``lr·g/(√G + ε)``, river's ``lr·g/√(G + ε')``,
      the epsilon inside the root. River's is set to ``1e-300``, which moves
      no step past rounding and keeps a zero gradient's step 0 where 0 would
      divide by 0; ours is ``1e-8`` (in ``s_y`` under the squared loss). So
      the two part by about ``ε/√G`` of each step, and the tolerance is
      ``1e-7`` relative: measured 2.7e-9 to 8.6e-9 over 600 rows.
    - **Decayed AdaGrad** (a half-life): ours keeps ``G ← λG + g²``, which
      is river's ``RMSProp`` accumulator ``v ← ρv + (1 − ρ)g²`` over ``1 −
      λ`` at ``ρ = λ``, so river's ``RMSProp(lr·√(1 − λ), rho=λ)`` takes
      the same steps on a row clock, ``λ = 2^(−1/h)``, under the same
      epsilon."""

    LR = 0.05

    @staticmethod
    def rows(n: int = 600, seed: int = 7) -> pl.DataFrame:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, 2))
        y = 0.5 + 1.5 * x[:, 0] - 0.8 * x[:, 1] + 0.5 * rng.standard_t(3, n)
        counts = rng.poisson(np.exp(0.3 + 0.4 * x[:, 0] - 0.3 * x[:, 1])).astype(float)
        w = rng.uniform(0.5, 1.5, n)
        return pl.DataFrame(
            {"one": np.ones(n), "x0": x[:, 0], "x1": x[:, 1], "y": y, "c": counts, "w": w}
        )

    @staticmethod
    def ours(
        frame: pl.DataFrame, target: str, half_life: float, weighted: bool, **kw: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        spec = rp.spec.sgd(
            "s",
            targets=[target],
            features=["one", "x0", "x1"],
            fit_intercept=False,
            half_life=half_life,
            min_weight=0.0,
            weight="w" if weighted else None,
            standardize=False,
            clip_gradient=float("inf"),
            coef_every=1,
            **kw,
        )
        out = rp.ModelBank([spec]).fit_predict(frame)["s"].struct
        coef = np.array(out.field("coef").to_list(), dtype=float)
        return out.field(f"pred_{target}").to_numpy(), coef

    @staticmethod
    def rivers(
        frame: pl.DataFrame,
        target: str,
        weighted: bool,
        optimizer: Any,
        loss: Any,
        half_life: float = float("inf"),
    ) -> tuple[np.ndarray, np.ndarray]:
        from river import linear_model

        model = linear_model.LinearRegression(
            optimizer=optimizer, loss=loss, l2=0.0, intercept_lr=0.0, clip_gradient=float("inf")
        )
        names = ("one", "x0", "x1")
        x = frame.select(names).to_numpy()
        y, w = frame[target].to_numpy(), frame["w"].to_numpy()
        pred, coef = np.zeros(len(y)), np.zeros((len(y), 3))
        lam = 0.5 ** (1.0 / half_life)
        own_num = own_den = 0.0
        for i in range(len(y)):
            row = dict(zip(names, x[i], strict=True))
            pred[i] = model.predict_one(row)
            own_num, own_den = lam * own_num + w[i] ** 2, lam * own_den + w[i]
            model.learn_one(row, y[i], w[i] / (own_num / own_den) if weighted else 1.0)
            coef[i] = [model.weights.get(k, 0.0) for k in names]
        return pred, coef

    @pytest.mark.parametrize("weighted", [False, True], ids=["unit weights", "weighted"])
    def test_poisson_at_a_constant_rate(self, weighted):
        from river import optim

        frame = self.rows()
        got_p, got_c = self.ours(
            frame, "c", float("inf"), weighted, loss="poisson", learning_rate=0.01
        )
        want_p, want_c = self.rivers(frame, "c", weighted, optim.SGD(0.01), optim.losses.Poisson())
        np.testing.assert_allclose(got_p, want_p, rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(got_c, want_c, rtol=0.0, atol=1e-14)
        # The rate moved: the fit is near the counts' log-linear truth.
        assert got_c[-1] == pytest.approx([0.3, 0.4, -0.3], abs=0.2), got_c[-1]

    @pytest.mark.parametrize("weighted", [False, True], ids=["unit weights", "weighted"])
    @pytest.mark.parametrize("half_life", [float("inf"), 50.0], ids=["adagrad", "decayed"])
    @pytest.mark.parametrize("loss", ["squared", "poisson"])
    def test_adagrad(self, loss, half_life, weighted):
        from river import optim

        frame = self.rows()
        target = "c" if loss == "poisson" else "y"
        got_p, got_c = self.ours(
            frame,
            target,
            half_life,
            weighted,
            loss=loss,
            learning_rate=self.LR,
            schedule="adagrad",
        )
        if np.isinf(half_life):
            opt = optim.AdaGrad(self.LR, eps=1e-300)
        else:
            lam = 0.5 ** (1.0 / half_life)
            opt = optim.RMSProp(self.LR * np.sqrt(1.0 - lam), rho=lam, eps=1e-300)
        river_loss = optim.losses.Poisson() if loss == "poisson" else optim.losses.Squared()
        want_p, want_c = self.rivers(frame, target, weighted, opt, river_loss, half_life)
        np.testing.assert_allclose(got_p, want_p, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(got_c, want_c, rtol=1e-7, atol=1e-7)
        # The control: the epsilon's placement is the whole gap. River at
        # the rate ten parts in a million off parts from ours by far more.
        slip = 1.00001
        if np.isinf(half_life):
            off = optim.AdaGrad(self.LR * slip, eps=1e-300)
        else:
            off = optim.RMSProp(self.LR * slip * np.sqrt(1.0 - lam), rho=lam, eps=1e-300)
        far, _ = self.rivers(frame, target, weighted, off, river_loss, half_life)
        assert np.max(np.abs(far - got_p) / (1.0 + np.abs(far))) > 1e-6


class TestSgdUnderAConstraintSettlesOnScipysProjection:
    """``sgd``'s box and sum constraints are projected after each step, so on
    a stationary stream under a schedule that decays the steps the fit
    settles on the constrained least-squares minimum, which
    ``scipy.optimize.minimize`` (SLSQP) finds on the rows directly. The other
    tests of the constraints hold a row-by-row replay (``sgd_ref``) of the
    same projection, which a wrong projection shares; this is the answer a
    library gives. The features are correlated (0.5) and of unequal scales, and
    the least-squares fit lies outside the simplex (a negative slope), so the
    constraint binds and the unconstrained fit is far from the answer."""

    # The first steps of the schedule, a rate of 2 at the first row, are past a
    # constant rate's bound and say so; the schedule is what brings them down.
    @pytest.mark.filterwarnings("ignore:.*past its stability bound")
    @pytest.mark.parametrize("scales", [(1.0, 1.0, 1.0), (1.0, 3.0, 0.5)], ids=["unit", "scaled"])
    def test_simplex(self, scales):
        from scipy.optimize import minimize

        rng = np.random.default_rng(5)
        n = 100_000
        common = rng.normal(0.0, 1.0, (n, 1))
        z = np.sqrt(0.5) * common + np.sqrt(0.5) * rng.normal(0.0, 1.0, (n, 3))
        x = z * np.array(scales)
        truth = np.array([0.8, 0.5, -0.2])
        # `y` is a line in `z`, so the slopes on `x` are `truth / scales`.
        y = 2.0 + (z @ truth) + rng.normal(0.0, 0.5, n)
        spec = rp.spec.sgd(
            "m",
            targets=["y"],
            features=["x0", "x1", "x2"],
            coef_min=0.0,
            coef_sum=1.0,
            schedule="inv_scaling",
            power=1.0,
            learning_rate=2.0,
            half_life=float("inf"),
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y}))
        got = bank.coef("m")["coef"].to_numpy()

        def loss(b: np.ndarray) -> float:
            return float(np.mean((y - b[0] - x @ b[1:]) ** 2))

        res = minimize(
            loss,
            np.array([y.mean(), 0.4, 0.3, 0.3]),
            method="SLSQP",
            bounds=[(None, None)] + [(0.0, None)] * 3,
            constraints=[{"type": "eq", "fun": lambda b: b[1:].sum() - 1.0}],
            options={"ftol": 1e-14, "maxiter": 500},
        )
        assert res.success, res.message
        assert abs(got[1:].sum() - 1.0) < 1e-9 and (got[1:] >= 0.0).all()
        free = np.linalg.lstsq(np.column_stack([np.ones(n), x]), y, rcond=None)[0]
        assert free[1:].min() < -0.05 or free[1:].sum() > 1.05, "the constraint does not bind"
        assert np.max(np.abs(got - res.x)) < 0.02, (got, res.x)


class TestFtrlIsVowpalWabbits:
    """``ftrl`` without a half-life against Vowpal Wabbit's ``--ftrl``, on
    every row: a second FTRL-proximal beside river's (T-R1), reaching the
    options river's comparison does not (docs/PLAN.md task 115; the user:
    "find an alternative oracle for ftrl that supports more options"). VW's
    ``ftrl.cc`` runs the recursion ``ftrl.rs`` states, and predicts as
    McMahan et al.'s Algorithm 1 does, from weights recomputed after the last
    update, where river's ``LogisticRegression`` predicts with the step
    before's. So the whole model is compared here: ``pred`` and ``coef`` on
    every row, under both losses, with and without the intercept and row
    weights (zeros among them), with null targets, two targets, and ``l1``
    and ``l2`` together.

    The mapping: ``--ftrl_alpha``, ``--ftrl_beta``, ``--l1`` and ``--l2`` are
    ours by name. VW's constant feature is the intercept (``--noconstant``
    without one). A row's weight over the weights' own size, ``w / u`` with
    ``u = sum(w^2) / sum(w)`` over the rows that taught the target, the row
    in (docs/PLAN.md task 788), is VW's importance, which scales the
    gradient as ours does. VW's squared loss is ``(p - y)²``, with derivative
    ``2(p - y)`` where ours is ``p - y``, so a row goes in at half its weight;
    and VW clips a squared-loss prediction to the labels seen so far unless
    it is given bounds, so the bounds are set wide. Its logistic loss takes
    labels ``±1`` and has the same derivative in the margin as ours. A null
    target is a VW prediction with no update.

    VW computes in single precision, so the agreement is to its rounding:
    measured at most ``3e-7`` on a probability, ``2.6e-6`` on a squared-loss
    prediction and ``9e-7`` on a coefficient over 400 rows, against ``1e-5``
    here. The control shows a slip in the mapping, the squared loss at its
    full weight, missing by more than ``0.2``. None of the libraries checked
    (river, VW, Keras's ``Ftrl``) forgets as a half-life does, so the finite
    half-life stays with ``tests/reference.py``'s ``ftrl_ref`` and the
    longhand and closed forms in ``ftrl.rs``'s tests (review 2026-09-12,
    C24)."""

    FEATURES = ("x0", "x1", "x2")
    TARGETS = ("y0", "y1")
    #: ``VW::details::CONSTANT``, the constant feature's hash
    #: (``vw/core/constant.h``); pyvw does not expose it.
    CONSTANT = 11650396
    #: ``(alpha, beta, l1, l2)``: the defaults (``l1 = l2 = 0``), and an ``l1``
    #: that holds the noise feature ``x2`` at exactly zero on about half the
    #: rows. VW applies ``--l1`` and ``--l2`` to its constant feature whereas
    #: ``ftrl`` leaves the intercept outside both penalties, so the two agree
    #: row for row whenever ``fit_intercept=False`` or ``l1 = l2 = 0``.
    PENALTIES = {"defaults": (0.1, 1.0, 0.0, 0.0), "sparse": (0.5, 0.3, 2.0, 0.2)}
    TOL = 1e-5

    @staticmethod
    def rows(loss, n=400, seed=11):
        rng = np.random.default_rng(seed)
        x = rng.normal(0.0, 1.0, (n, 3))
        if loss == "logistic":
            p0 = 1.0 / (1.0 + np.exp(-(0.4 + 1.5 * x[:, 0] - 0.5 * x[:, 1])))
            p1 = 1.0 / (1.0 + np.exp(-(-0.3 + 0.8 * x[:, 1])))
            y0 = (rng.random(n) < p0).astype(float)
            y1 = (rng.random(n) < p1).astype(float)
        else:
            y0 = 0.4 + 1.5 * x[:, 0] - 0.5 * x[:, 1] + rng.normal(0.0, 0.3, n)
            y1 = -1.0 + 0.8 * x[:, 1] + rng.normal(0.0, 0.5, n)
        w = rng.uniform(0.0, 2.0, n)
        w[::17] = 0.0
        return pl.DataFrame(
            {
                "x0": x[:, 0],
                "x1": x[:, 1],
                "x2": x[:, 2],
                # Each target null on its own rows, so one learns where the
                # other only predicts.
                "y0": [None if i % 11 == 5 else v for i, v in enumerate(y0.tolist())],
                "y1": [None if i % 7 == 3 else v for i, v in enumerate(y1.tolist())],
                "w": w,
            },
            schema_overrides={"y0": pl.Float64, "y1": pl.Float64},
        )

    def ours(self, frame, loss, intercept, weighted, penalties):
        alpha, beta, l1, l2 = self.PENALTIES[penalties]
        spec = rp.spec.ftrl(
            "m",
            targets=list(self.TARGETS),
            features=list(self.FEATURES),
            loss=loss,
            fit_intercept=intercept,
            alpha=alpha,
            beta=beta,
            l1=l1,
            l2=l2,
            standardize=False,
            half_life=float("inf"),
            min_weight=0.0,
            coef_every=0,
            **({"weight": "w"} if weighted else {}),
        )
        out = rp.ModelBank([spec]).fit_predict(frame)["m"].struct
        pred = np.column_stack([out.field(f"pred_{t}").to_numpy() for t in self.TARGETS])
        # A row of weight 0 carries no `coef` and moves none (hard rule 9):
        # the weights after it are the row's before it.
        rows = out.field("coef").to_list()
        width = len(next(r for r in rows if r is not None))
        for i in range(len(rows)):
            if rows[i] is None:
                # Before any row is learned, the weights are 0.
                rows[i] = rows[i - 1] if i else [0.0] * width
        coef = np.array(rows, dtype=float)
        return pred, coef.reshape(frame.height, len(self.TARGETS), -1)

    def vws(self, frame, target, loss, intercept, weighted, penalties, *, half=True):
        """VW's prediction on each row, before the row, and its weights after
        it, intercept first as in ``coef``."""
        import vowpalwabbit

        alpha, beta, l1, l2 = self.PENALTIES[penalties]
        args = [
            "--ftrl",
            f"--ftrl_alpha {alpha!r}",
            f"--ftrl_beta {beta!r}",
            f"--l1 {l1!r}",
            f"--l2 {l2!r}",
            "--quiet",
            "-b 18",
        ]
        if loss == "logistic":
            args += ["--loss_function logistic", "--link logistic"]
        else:
            args += ["--loss_function squared", "--min_prediction -1e9", "--max_prediction 1e9"]
        if not intercept:
            args.append("--noconstant")
        vw = vowpalwabbit.Workspace(" ".join(args))
        space = vw.hash_space(" ")
        slots = [vw.hash_feature(f, space) for f in self.FEATURES]
        if intercept:
            slots.insert(0, self.CONSTANT)
        # Hashing could put two features on one weight; these do not.
        assert len({s % (1 << 18) for s in slots}) == len(slots)
        pred, coef = [], []
        own_num = own_den = 0.0
        for row in frame.iter_rows(named=True):
            features = "| " + " ".join(f"{f}:{row[f]!r}" for f in self.FEATURES)
            pred.append(vw.predict(features))
            y = row[target]
            if y is not None:
                if row["w"] > 0.0:
                    own_num, own_den = own_num + row["w"] ** 2, own_den + row["w"]
                own = own_num / own_den if own_den > 0.0 else 1.0
                importance = row["w"] / own if weighted else 1.0
                if loss == "logistic":
                    label = "1" if y == 1.0 else "-1"
                else:
                    label = repr(y)
                    if half:
                        importance /= 2.0
                vw.learn(f"{label} {importance!r} {features}")
            coef.append([vw.get_weight(s) for s in slots])
        vw.finish()
        return np.array(pred), np.array(coef)

    @pytest.mark.parametrize("penalties", ["defaults", "sparse"])
    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("intercept", [False, True])
    @pytest.mark.parametrize("loss", ["logistic", "squared"])
    def test_every_row_is_vws(self, loss, intercept, weighted, penalties):
        frame = self.rows(loss)
        pred, coef = self.ours(frame, loss, intercept, weighted, penalties)
        for j, target in enumerate(self.TARGETS):
            want_pred, want_coef = self.vws(frame, target, loss, intercept, weighted, penalties)
            if penalties == "sparse" and intercept:
                # VW applies --l1 and --l2 to its constant feature while our
                # ftrl leaves the intercept unpenalized (GLM-01).
                assert np.abs(coef[:, j, 0] - want_coef[:, 0]).max() > 1e-2
                assert (coef[50:, j, -1] == 0.0).sum() >= 40, (target, loss)
                continue
            np.testing.assert_allclose(pred[:, j], want_pred, rtol=0.0, atol=self.TOL)
            np.testing.assert_allclose(coef[:, j], want_coef, rtol=0.0, atol=self.TOL)
            if penalties == "sparse":
                # The l1 branch ran: the noise feature sat at exactly zero on
                # 49 to 242 of the 350 rows after the 50th, by case.
                assert (coef[50:, j, -1] == 0.0).sum() >= 40, (target, loss)

    def test_a_slip_in_the_mapping_misses(self):
        """The control: VW's squared loss at the row's full weight, where the
        mapping halves it, is off by more than 0.2, so ``1e-5`` separates a
        right mapping from a wrong one by four orders of magnitude."""
        frame = self.rows("squared")
        pred, _ = self.ours(frame, "squared", True, True, "defaults")
        slip, _ = self.vws(frame, "y0", "squared", True, True, "defaults", half=False)
        assert np.abs(pred[:, 0] - slip).max() > 0.2
