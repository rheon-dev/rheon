"""Hoeffding tree regressor (FIMT with bounded QO): reference parity, ``river``
component & accuracy verification, memory-cap bounds, and bank contracts.

What is held, and why:

- **Exact parity against the independent longhand QO reference** (Mastelini &
  de Carvalho 2021, with both bugs in ``river`` 0.26.1's ``QOSplitter.__iter__``
  fixed: non-overlapping partition ``{slots <= i-1} | {slots >= i}`` and
  copied left-child statistics rather than aliasing ``aux_stats`` across
  candidates).
- **Direct component parity against ``river`` 0.26.1** on the variance
  reduction criterion and Hoeffding bound (``R = 1``).
- **50-seed oracle grid** (``@pytest.mark.oracle_grid``, registered in
  ``oracles.toml`` and ``oracle_hashes.toml``) against ``river`` 0.26.1's
  ``HoeffdingTreeRegressor`` with its unbounded ``TEBSTSplitter`` (using
  TE-BST as the accuracy benchmark because ``river``'s ``QOSplitter`` carries
  the two iterator bugs noted above), verifying bounded QO stays within a
  small relative MAE band of unbounded TE-BST across 50 seeds.
- **Multi-target, sparse nulls, formula targets, residual diagnostics,
  wide-feature ``ReadinessWarning``, zero-weight invariance, cap save/resume,
  chunk invariance, and refusals.**
"""

from __future__ import annotations

import math
import re
import warnings
from typing import Any

import numpy as np
import polars as pl
import pytest

import ledger
from rheon import ReadinessWarning
from rheon import polars as rp

TIER = "mixed"

GRID_SEEDS = tuple(range(50))


# ---------------------------------------------------------------------------
# Independent longhand reference for bounded QO (Mastelini & de Carvalho 2021)


def _var_update(s: list[float], y: float, w: float) -> None:
    """Welford's weighted step on ``[W, mean, S]``, and ``W2 = sum w^2`` where
    the list keeps a fourth entry."""
    if w <= 0.0:
        return
    n_old, m_old, s_old = s[0], s[1], s[2]
    n_new = n_old + w
    d1 = y - m_old
    m_new = m_old + (w / n_new) * d1
    d2 = y - m_new
    s[0] = n_new
    s[1] = m_new
    s[2] = s_old + w * d1 * d2
    if len(s) > 3:
        s[3] += w * w


def _var_merge(a: list[float], b: list[float]) -> list[float]:
    if a[0] == 0.0:
        return list(b)
    if b[0] == 0.0:
        return list(a)
    n = a[0] + b[0]
    delta = b[1] - a[1]
    mean = a[1] + delta * (b[0] / n)
    ss = a[2] + b[2] + delta * delta * (a[0] * b[0] / n)
    return [n, mean, ss, _w2(a) + _w2(b)]


def _w2(s: list[float]) -> float:
    """``sum w^2`` of ``s``'s rows, its weight where it keeps none (counts)."""
    return s[3] if len(s) > 3 else s[0]


def _kish(s: list[float]) -> float:
    """Kish's effective sample size ``W^2 / sum w^2``."""
    return s[0] * s[0] / _w2(s) if s[0] > 0.0 else 0.0


def _var_val(s: list[float], kish: bool = False) -> float:
    """``S / (W - 1)``, or the reliability-weights ``S / (W - sum w^2 / W)``
    (numpy's ``cov(aweights=...)``) under ``kish``."""
    if not kish:
        return s[2] / (s[0] - 1.0) if s[0] > 1.0 else 0.0
    d = s[0] - _w2(s) / s[0] if s[0] > 0.0 else 0.0
    return s[2] / d if d > 0.0 else 0.0


def _vr(parent: list[float], left: list[float], right: list[float], kish: bool = False) -> float:
    n = left[0] + right[0]
    if n <= 0.0:
        return 0.0
    return (
        _var_val(parent, kish)
        - (left[0] / n) * _var_val(left, kish)
        - (right[0] / n) * _var_val(right, kish)
    )


class _RefQO:
    def __init__(self, radius: float, max_slots: int) -> None:
        self.radius = radius
        self.max_slots = max_slots
        self.slots: dict[int, list] = {}

    def update(self, x: float, y: float, w: float) -> None:
        idx = int(math.floor(x / self.radius))
        if idx in self.slots:
            slot = self.slots[idx]
            n_new = slot[0] + w
            slot[1] += (w / n_new) * (x - slot[1])
            slot[0] = n_new
            _var_update(slot[2], y, w)
        elif len(self.slots) < self.max_slots:
            self.slots[idx] = [w, x, [w, y, 0.0, w * w]]
        else:
            nearest = min(self.slots, key=lambda k: (abs(k - idx), k))
            slot = self.slots[nearest]
            n_new = slot[0] + w
            slot[1] += (w / n_new) * (x - slot[1])
            slot[0] = n_new
            _var_update(slot[2], y, w)

    def best_split(self, min_samples_split: float, kish: bool = False):
        if len(self.slots) < 2:
            return None
        keys = sorted(self.slots)
        suffix = [None] * len(keys)
        acc = [0.0, 0.0, 0.0, 0.0]
        for i in range(len(keys) - 1, -1, -1):
            acc = _var_merge(self.slots[keys[i]][2], acc)
            suffix[i] = list(acc)
        pre = suffix[0]
        left = [0.0, 0.0, 0.0, 0.0]
        best = None
        size = _kish if kish else (lambda s: s[0])
        for i in range(1, len(keys)):
            left = _var_merge(left, self.slots[keys[i - 1]][2])
            right = suffix[i]
            merit = (
                _vr(pre, left, right, kish)
                if (size(left) >= min_samples_split and size(right) >= min_samples_split)
                else 0.0
            )
            thr = 0.5 * (self.slots[keys[i - 1]][1] + self.slots[keys[i]][1])
            if best is None or merit > best[0]:
                best = (merit, thr, list(left), list(right))
        return best


def _means_differ(ls: list, rs: list, delta: float, tried: int) -> bool:
    """The two-sample t at the pooled spread, against Student's t on n - 2,
    each side counted by Kish's ``n = W^2 / sum w^2`` and its spread ``S n /
    W`` (at unit weights, ``W`` and ``S``)."""
    from scipy import stats

    nl, nr = _kish(ls), _kish(rs)
    w = nl + nr
    if not (w > 2.0 and nl > 0.0 and nr > 0.0):
        return False
    pooled = (ls[2] * nl / ls[0] + rs[2] * nr / rs[0]) / (w - 2.0)
    d = ls[1] - rs[1]
    if not (pooled > 0.0 and math.isfinite(pooled)):
        return d != 0.0 and math.isfinite(d)
    t2 = (nl * nr / w) * d * d / pooled
    if not math.isfinite(t2):
        return True
    p = 2.0 * float(stats.t.sf(math.sqrt(t2), w - 2.0))
    return p * max(1, tried) < delta


class _RefHTRegressor:
    """Longhand FIMT-QO regressor matching the documented recursion."""

    def __init__(
        self,
        k: int,
        *,
        grace_period: float = 200.0,
        delta: float = 1e-7,
        tau: float = 0.05,
        radius: float = 0.25,
        max_slots: int = 32,
        min_samples_split: float = 5.0,
        max_depth: int = 980,
        merit_preprune: bool = True,
    ) -> None:
        self.k = k
        self.grace = grace_period
        self.delta = delta
        self.tau = tau
        self.radius = radius
        self.max_slots = max_slots
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.preprune = merit_preprune
        self.leaves: list[dict] = [
            {
                "stats": [0.0, 0.0, 0.0, 0.0],
                "last": 0.0,
                "depth": 0,
                "active": max_depth > 0,
                "obs": None,
            }
        ]
        self.branches: list[list] = []
        self.root = ~0

    def predict(self, x: list[float]) -> float | None:
        node = self.root
        while node >= 0:
            f, t, le, ri = self.branches[node]
            node = le if x[f] <= t else ri
        leaf = self.leaves[~node]
        return leaf["stats"][1] if leaf["stats"][0] > 0.0 else None

    def learn(self, x: list[float], y: float, w: float) -> None:
        if w <= 0.0:
            return
        node, parent, right = self.root, -1, False
        while node >= 0:
            f, t, le, ri = self.branches[node]
            parent = node
            if x[f] <= t:
                node, right = le, False
            else:
                node, right = ri, True
        li = ~node
        leaf = self.leaves[li]
        _var_update(leaf["stats"], y, w)
        if not leaf["active"]:
            return
        if leaf["obs"] is None:
            leaf["obs"] = [_RefQO(self.radius, self.max_slots) for _ in range(self.k)]
        for f in range(self.k):
            leaf["obs"][f].update(x[f], y, w)
        if leaf["depth"] < self.max_depth:
            if self.preprune:
                slots = leaf["obs"][0].slots
                w_obs = sum(slots[k][2][0] for k in sorted(slots))
                w2_obs = sum(slots[k][2][3] for k in sorted(slots))
                n_obs = (w_obs * (w_obs / w2_obs)) if (w_obs > 0.0 and w2_obs > 0.0) else 0.0
                if n_obs < leaf["last"]:
                    leaf["last"] = n_obs
                if n_obs - leaf["last"] >= self.grace and not self._attempt_split(
                    li, parent, right
                ):
                    leaf["last"] = n_obs
            elif leaf["stats"][0] - leaf["last"] >= self.grace and not self._attempt_split(
                li, parent, right
            ):
                leaf["last"] = leaf["stats"][0]

    def _attempt_split(self, li: int, parent: int, right: bool) -> bool:
        leaf = self.leaves[li]
        if _var_val(leaf["stats"], self.preprune) <= 0.0:
            return False
        cands = []
        tried = 0
        for f in range(self.k):
            c = leaf["obs"][f].best_split(self.min_samples_split, self.preprune)
            if c is not None:
                tried += len(leaf["obs"][f].slots) - 1
                cands.append((c[0], f, c[1], c[2], c[3]))
        if not cands:
            return False
        cands.sort(key=lambda item: item[0])
        best = cands[-1]
        # The bound's n: the weight the observers saw (review 584 M20-7),
        # Kish's n of it under the pre-prune (PLAN 606).
        ls_b, rs_b = best[3], best[4]
        both = _var_merge(ls_b, rs_b)
        n_obs = _kish(both) if self.preprune else both[0]
        eps = math.sqrt(math.log(1.0 / self.delta) / (2.0 * n_obs))
        if len(cands) == 1:
            should = best[0] > 0.0
        else:
            second = cands[-2]
            if best[0] <= 0.0:
                should = False
            else:
                ratio = second[0] / best[0]
                should = (ratio < 1.0 - eps) or (eps < self.tau)
        # Under merit_preprune a split must beat none: the two sides' means
        # differ by the two-sample t at their pooled spread, at delta over the
        # cuts scored (review 584 M20-5).
        if should and self.preprune:
            should = _means_differ(ls_b, rs_b, self.delta, tried)
        if not should:
            return False
        _, f, thr, ls, rs = best
        nd = leaf["depth"] + 1
        new_l = {
            "stats": ls,
            "last": 0.0 if self.preprune else ls[0],
            "depth": nd,
            "active": nd < self.max_depth,
            "obs": None,
        }
        new_r = {
            "stats": rs,
            "last": 0.0 if self.preprune else rs[0],
            "depth": nd,
            "active": nd < self.max_depth,
            "obs": None,
        }
        self.leaves[li] = new_l
        self.leaves.append(new_r)
        bid = len(self.branches)
        self.branches.append([f, thr, ~li, ~(len(self.leaves) - 1)])
        if parent < 0:
            self.root = bid
        elif right:
            self.branches[parent][3] = bid
        else:
            self.branches[parent][2] = bid
        return True


def _reg_stream(
    seed: int,
    *,
    n: int = 1200,
    k: int = 5,
    noise: float = 0.25,
    weighted: bool = False,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Nonlinear piecewise/Friedman-style regression stream."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, k))
    y = (
        2.5 * (x[:, 0] > 0.0).astype(np.float64)
        - 1.8 * (x[:, 1] > 0.25).astype(np.float64)
        + 1.5 * ((x[:, 0] > 0.0) & (x[:, 2] < 0.0)).astype(np.float64)
        + 0.6 * x[:, 0] * x[:, 1]
        + noise * rng.standard_normal(n)
    )
    w = rng.uniform(0.5, 2.0, size=n) if weighted else np.ones(n, dtype=np.float64)
    cols: dict[str, object] = {f"x{j}": x[:, j] for j in range(k)}
    cols["y"] = y
    cols["w"] = w
    return pl.DataFrame(cols), x, y, w


def _rheon_reg_preds(df: pl.DataFrame, k: int, **kw: object) -> np.ndarray:
    # The reference and river's tree here predict leaf means.
    kw.setdefault("leaf_prediction", "mean")
    spec = rp.spec.hoeffding_tree_regressor(
        "m",
        targets=["y"],
        features=[f"x{j}" for j in range(k)],
        **kw,
    )
    out = rp.ModelBank([spec]).fit_predict(df)["m"]
    return out.struct.field("pred_y").fill_null(np.nan).to_numpy()


def _run_river_tebst(
    x: np.ndarray,
    y: np.ndarray,
    *,
    grace_period: int = 50,
    delta: float = 1e-4,
    tau: float = 0.05,
) -> np.ndarray:
    from river.tree import HoeffdingTreeRegressor
    from river.tree.splitter import TEBSTSplitter

    tree = HoeffdingTreeRegressor(
        grace_period=grace_period,
        delta=delta,
        tau=tau,
        leaf_prediction="mean",
        splitter=TEBSTSplitter(),
        stop_mem_management=True,
    )
    n, k = x.shape
    preds = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        xi = {j: float(x[i, j]) for j in range(k)}
        if i > 0:
            preds[i] = float(tree.predict_one(xi))
        tree.learn_one(xi, float(y[i]))
    return preds


# ---------------------------------------------------------------------------
# Oracle-ledger guard (Rheon outputs only — never calls river)


def _reg_grid_outputs() -> list[np.ndarray]:
    out = []
    for s in GRID_SEEDS:
        df, _, _, _ = _reg_stream(s, n=1200, k=5, noise=0.25)
        preds = _rheon_reg_preds(df, 5, grace_period=50.0, delta=1e-4, tau=0.05)
        out.append(np.nan_to_num(preds[-400:], nan=-999.0))
    return out


ledger.guard("river_accuracy", _reg_grid_outputs, oracles=["river"])


# ---------------------------------------------------------------------------
# Reference parity and river component & accuracy checks


@pytest.mark.parametrize(
    ("weighted", "merit_preprune", "radius", "max_slots"),
    [
        (False, True, 0.25, 32),
        (True, True, 0.25, 32),
        (False, False, 0.5, 16),
    ],
)
def test_exact_parity_against_fixed_qo_reference(
    weighted: bool,
    merit_preprune: bool,
    radius: float,
    max_slots: int,
) -> None:
    df, x, y, w = _reg_stream(23, n=800, k=4, noise=0.2, weighted=weighted)
    kw: dict[str, object] = dict(
        grace_period=40.0,
        delta=1e-3,
        tau=0.05,
        radius=radius,
        max_slots=max_slots,
        merit_preprune=merit_preprune,
    )
    if weighted:
        kw["weight"] = "w"
    got = _rheon_reg_preds(df, 4, **kw)
    ref = _RefHTRegressor(
        4,
        grace_period=40.0,
        delta=1e-3,
        tau=0.05,
        radius=radius,
        max_slots=max_slots,
        merit_preprune=merit_preprune,
    )
    want = np.full(len(y), np.nan, dtype=np.float64)
    for i in range(len(y)):
        xi = x[i].tolist()
        p = ref.predict(xi)
        if p is not None:
            want[i] = p
        ref.learn(xi, float(y[i]), float(w[i]))
    assert np.isnan(got[0]) and np.isnan(want[0])
    np.testing.assert_allclose(got[1:], want[1:], rtol=1e-13, atol=1e-13)


def test_variance_reduction_and_hoeffding_bound_match_river_components() -> None:
    """Component-level parity against river's VarianceReductionSplitCriterion
    and Hoeffding bound."""
    from river.stats import Var
    from river.tree.split_criterion import VarianceReductionSplitCriterion

    crit = VarianceReductionSplitCriterion(min_samples_split=5)
    rng = np.random.default_rng(101)
    y_l = rng.normal(2.0, 0.5, size=60)
    y_r = rng.normal(-1.5, 0.7, size=80)
    vl, vr, vp = Var(), Var(), Var()
    sl, sr, sp = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    for v in y_l:
        vl.update(float(v))
        vp.update(float(v))
        _var_update(sl, float(v), 1.0)
        _var_update(sp, float(v), 1.0)
    for v in y_r:
        vr.update(float(v))
        vp.update(float(v))
        _var_update(sr, float(v), 1.0)
        _var_update(sp, float(v), 1.0)
    river_vr = crit.merit_of_split(vp, [vl, vr])
    our_vr = _vr(sp, sl, sr)
    assert math.isclose(our_vr, river_vr, rel_tol=1e-14, abs_tol=1e-14)
    assert crit.range_of_merit(vp) == 1.0


@pytest.mark.oracle_grid(reason="50-seed tail MAE comparison against river HoeffdingTreeRegressor")
def test_river_tebst_accuracy_50_seed_grid() -> None:
    """50-seed tail MAE comparison against river 0.26.1 HoeffdingTreeRegressor
    with unbounded TEBSTSplitter (used as benchmark because river's QOSplitter
    carries the two iterator bugs fixed in Rheon)."""
    rheon_maes = []
    river_maes = []
    excess_ratios = []
    for s in GRID_SEEDS:
        df, x, y, _ = _reg_stream(s, n=1200, k=5, noise=0.25)
        got = _rheon_reg_preds(df, 5, grace_period=50.0, delta=1e-4, tau=0.05)
        want = _run_river_tebst(x, y, grace_period=50, delta=1e-4, tau=0.05)
        tail_y = y[-400:]
        mae_rheon = float(np.mean(np.abs(tail_y - got[-400:])))
        mae_river = float(np.mean(np.abs(tail_y - want[-400:])))
        rheon_maes.append(mae_rheon)
        river_maes.append(mae_river)
        excess_ratios.append(max(0.0, mae_rheon / mae_river - 1.0))
    ledger.record("river_accuracy", "tail_mae_rheon", rheon_maes, ideal=0.0)
    ledger.record("river_accuracy", "tail_mae_excess_vs_tebst", excess_ratios, ideal=0.0)
    assert float(np.median(rheon_maes)) <= float(np.median(river_maes))
    assert float(np.median(excess_ratios)) < 0.05
    assert max(excess_ratios) < 0.30


# ---------------------------------------------------------------------------
# Multi-target, formula targets, diagnostics, ReadinessWarning, cap, contracts


def test_multitarget_sparse_nulls_and_residual_diagnostics() -> None:
    """Each target owns an independent tree: null on y1 teaches only y0,
    and residual diagnostics (sigma, conformal, metrics, drift) work."""
    df, x, y, _ = _reg_stream(7, n=600, k=3, noise=0.2)
    y2 = -2.0 * (x[:, 2] > 0.0).astype(np.float64) + 0.2 * np.random.default_rng(8).normal(
        size=len(y)
    )
    y2_col = [None if i % 5 == 0 else float(v) for i, v in enumerate(y2)]
    df2 = df.with_columns(pl.Series("y2", y2_col))
    spec_multi = rp.spec.hoeffding_tree_regressor(
        "m",
        targets=["y", "y2"],
        features=["x0", "x1", "x2"],
        grace_period=40.0,
        delta=1e-2,
        emit_sigma=True,
        conformal=0.9,
        emit_metrics=True,
        emit_drift=True,
    )
    spec_solo = rp.spec.hoeffding_tree_regressor(
        "s",
        targets=["y"],
        features=["x0", "x1", "x2"],
        grace_period=40.0,
        delta=1e-2,
    )
    out = rp.ModelBank([spec_multi, spec_solo]).fit_predict(df2)
    # Target y's predictions in the multi-target spec match the solo spec to the bit.
    assert out["m"].struct.field("pred_y").equals(out["s"].struct.field("pred_y"), null_equal=True)
    # Residual diagnostics populate cleanly.
    assert out["m"].struct.field("sigma_y").drop_nulls().len() > 500
    assert out["m"].struct.field("lo_y").drop_nulls().len() > 500
    assert out["m"].struct.field("r2_y").tail(1).item() > 0.4


def test_formula_target_matches_column_form() -> None:
    df, _, _, _ = _reg_stream(19, n=300, k=3, noise=0.2)
    df = df.with_columns(t=pl.arange(0, df.height).cast(pl.Float64))
    expr = rp.ops.ewm_mean("y", half_life=3.0, window_size=5.0, reverse=True).alias("fwd_y")
    spec_f = rp.spec.hoeffding_tree_regressor(
        "m",
        targets=[expr],
        features=["x0", "x1", "x2"],
        clock="t",
        gap_cap=10.0,
        embargo=6.0,
        grace_period=30.0,
        delta=1e-2,
    )
    col_df = rp.stream.with_windows(df, expr, like=spec_f)
    spec_c = rp.spec.hoeffding_tree_regressor(
        "m",
        targets=["fwd_y"],
        features=["x0", "x1", "x2"],
        clock="t",
        gap_cap=10.0,
        embargo=6.0,
        grace_period=30.0,
        delta=1e-2,
    )
    a = rp.ModelBank([spec_f]).fit_predict(df)["m"].struct.field("pred_fwd_y")
    b = rp.ModelBank([spec_c]).fit_predict(col_df)["m"].struct.field("pred_fwd_y")
    assert a.equals(b, null_equal=True)


def test_wide_regressor_readiness_warning() -> None:
    """The warning reads how many leaves the cap holds the observers of at
    once, `cap / targets / (k (2 + 48 max_slots))`, and fires under four,
    naming the number (review 584 M20-17: a fixed count of 20 features
    missed ten features at 128 slots and five targets, and warned at 20
    features under eight slots where its own remedy did not silence it)."""
    feats_10 = [f"x{i}" for i in range(10)]
    # 262,144 / (10 * (2 + 48 * 128)) = 4 leaves; over four targets, 1.
    with pytest.warns(ReadinessWarning, match="observers of 1 leaves"):
        rp.spec.hoeffding_tree_regressor(
            "m", targets=["a", "b", "c", "d"], features=feats_10, max_slots=128
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rp.spec.hoeffding_tree_regressor("m", targets=["y"], features=feats_10, max_slots=128)
        rp.spec.hoeffding_tree_regressor(
            "m", targets=["y"], features=[f"x{i}" for i in range(20)], max_slots=8
        )
    assert not [w for w in caught if issubclass(w.category, ReadinessWarning)]


def test_zero_weight_invariance_and_cap_save_resume(tmp_path) -> None:
    df, _, _, _ = _reg_stream(41, n=2400, k=4, noise=0.2)
    # 1 active leaf reserve = 4 * (2 + 48 * 16) = 3080 bytes; cap at 6,000 bytes
    # allows ~2 active leaves at once and crosses the 1,000-row recheck twice.
    spec = rp.spec.hoeffding_tree_regressor(
        "m",
        targets=["y"],
        features=["x0", "x1", "x2", "x3"],
        weight="w",
        grace_period=40.0,
        delta=1e-2,
        max_slots=16,
        max_state_bytes=6000,
    )
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    # Row 0, before any row is learned, the tree's warm-up: its one null.
    assert whole.struct.field("withheld_reason").drop_nulls().to_list() == ["below_warm_rows"]
    assert whole.struct.field("pred_y").null_count() == 1  # only row 0 before any target

    # Save/resume across recheck boundary is bit-identical.
    bank_a = rp.ModelBank([spec])
    p1 = bank_a.fit_predict(df.slice(0, 1234))["m"]
    path = tmp_path / "tree_reg.state"
    bank_a.save(path)
    p2 = rp.ModelBank.load(path).fit_predict(df.slice(1234))["m"]
    assert whole.equals(pl.concat([p1, p2]), null_equal=True)

    # Zero-weight rows with extreme values leave every weighted row bit-identical.
    rows = []
    for i in range(400):
        rows.append(df.row(i, named=True))
        if i % 20 == 7:
            rows.append({"x0": 1e6, "x1": -1e6, "x2": 1e6, "x3": -1e6, "y": 1e9, "w": 0.0})
    with_zeros = pl.DataFrame(rows)
    a = rp.ModelBank([spec]).fit_predict(df.head(400))["m"]
    b = rp.ModelBank([spec]).fit_predict(with_zeros).filter(pl.col("w") > 0.0)["m"]
    assert a.equals(b, null_equal=True)


def test_chunk_invariance() -> None:
    df, _, _, _ = _reg_stream(53, n=500, k=4, noise=0.2)
    spec = rp.spec.hoeffding_tree_regressor(
        "m", targets=["y"], features=["x0", "x1", "x2", "x3"], grace_period=30.0, delta=1e-2
    )
    one = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 17))["m"] for i in range(0, df.height, 17)])
    assert one.equals(many, null_equal=True)


def test_regressor_refusals() -> None:
    base = dict(targets=["y"], features=["x0", "x1"], leaf_prediction="mean")
    with pytest.raises(ValueError, match="half_life"):
        rp.spec.hoeffding_tree_regressor("m", **base, half_life=50.0)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="lam"):
        rp.spec.hoeffding_tree_regressor("m", **base, lam=0.99)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="min_settled_frac"):
        rp.spec.hoeffding_tree_regressor("m", **base, min_settled_frac=0.5)
    with pytest.raises(ValueError, match="emit_se_coef"):
        rp.spec.hoeffding_tree_regressor("m", **base, emit_se_coef=True)
    with pytest.raises(ValueError, match="emit_influence"):
        rp.spec.hoeffding_tree_regressor("m", **base, emit_influence=True)
    with pytest.raises(ValueError, match="emit_robust_se"):
        rp.spec.hoeffding_tree_regressor("m", **base, emit_robust_se=True)
    with pytest.raises(ValueError, match="emit_error_inflation"):
        rp.spec.hoeffding_tree_regressor("m", **base, emit_error_inflation=True)
    with pytest.raises(ValueError, match="radius"):
        rp.spec.hoeffding_tree_regressor("m", **base, radius=0.0)
    with pytest.raises(ValueError, match="max_slots"):
        rp.spec.hoeffding_tree_regressor("m", **base, max_slots=1)
    with pytest.raises(ValueError, match="max_state_bytes"):
        rp.spec.hoeffding_tree_regressor("m", **base, max_state_bytes=100)
    rp.spec.hoeffding_tree_regressor("m", **base, max_state_bytes=64 * 1024 * 1024 + 1)
    # Multi-target splits the group cap equally across targets: cap that fits
    # 1 target (40 header + 51 leaf + 2 * (11 + 48 * 32) adaptive QO reserve = 3,185 B)
    # is too small for 2 targets; fixed explicit `radius=0.25` needs 3,167 B.
    one_leaf_1t = 40 + 51 + 2 * (11 + 48 * 32)
    rp.spec.hoeffding_tree_regressor("m", **base, max_state_bytes=one_leaf_1t)
    with pytest.raises(ValueError, match="max_state_bytes"):
        rp.spec.hoeffding_tree_regressor("m", **base, max_state_bytes=one_leaf_1t - 1)
    with pytest.raises(ValueError, match="max_state_bytes"):
        rp.spec.hoeffding_tree_regressor(
            "m", targets=["y", "z"], features=["x0", "x1"], max_state_bytes=one_leaf_1t
        )
    one_leaf_fixed = 40 + 51 + 2 * (2 + 48 * 32)
    rp.spec.hoeffding_tree_regressor("m", **base, radius=0.25, max_state_bytes=one_leaf_fixed)
    with pytest.raises(ValueError, match="max_state_bytes"):
        rp.spec.hoeffding_tree_regressor(
            "m", **base, radius=0.25, max_state_bytes=one_leaf_fixed - 1
        )


@pytest.mark.parametrize("scale", [0.05, 10.0])
def test_frequency_weights_match_reference_across_scales(scale: float) -> None:
    """Frequency weights match the longhand QO reference across fractional
    (w < 1) and heavy (w > 1) weight scales."""
    df, x, y, w = _reg_stream(29, n=400, k=4, noise=0.2, weighted=True)
    w_scaled = w * scale
    df_scaled = df.with_columns(pl.Series("w", w_scaled))
    got = _rheon_reg_preds(
        df_scaled, 4, weight="w", grace_period=40.0, delta=1e-3, radius=0.25, merit_preprune=True
    )
    ref = _RefHTRegressor(4, grace_period=40.0, delta=1e-3, merit_preprune=True)
    want = np.full(len(y), np.nan, dtype=np.float64)
    for i in range(len(y)):
        p = ref.predict(x[i].tolist())
        if p is not None:
            want[i] = p
        ref.learn(x[i].tolist(), float(y[i]), float(w_scaled[i]))
    assert np.isnan(got[0]) and np.isnan(want[0])
    np.testing.assert_allclose(got[1:], want[1:], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("scale", [1e-10, 1e-3, 1e4, 1e100])
def test_extreme_weight_scales_stay_finite(scale: float) -> None:
    """Tiny and huge constant weights keep predictions finite with zero NaNs."""
    df, _, _, _ = _reg_stream(37, n=300, k=4, noise=0.2)
    df_w = df.with_columns(pl.lit(scale).alias("w"))
    got = _rheon_reg_preds(df_w, 4, weight="w", grace_period=20.0, delta=1e-3)
    assert np.isfinite(got[1:]).all()


class TestConformalIntervals:
    """Bank-level adaptive conformal intervals wired onto hoeffding_tree_regressor."""

    def test_symmetric_asymmetric_multilevel_and_p_values(self, tmp_path) -> None:
        rng = np.random.default_rng(621)
        n = 2500
        x0 = rng.uniform(-2.0, 2.0, n)
        x1 = rng.uniform(-2.0, 2.0, n)
        # Skewed exponential noise (mean 0) to exercise asymmetric conformal intervals.
        noise = rng.exponential(scale=0.6, size=n) - 0.6
        y = np.where(x0 <= 0.0, -2.0 + 0.5 * x1, 2.0 - 0.5 * x1) + noise
        df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

        spec_sym = rp.spec.hoeffding_tree_regressor(
            "sym",
            targets=["y"],
            features=["x0", "x1"],
            grace_period=40.0,
            delta=1e-2,
            conformal=0.90,
            emit_conformal_p=True,
        )
        spec_asym = rp.spec.hoeffding_tree_regressor(
            "asym",
            targets=["y"],
            features=["x0", "x1"],
            grace_period=40.0,
            delta=1e-2,
            conformal=[0.50, 0.90],
            conformal_symmetric=False,
        )

        out = rp.ModelBank([spec_sym, spec_asym]).fit_predict(df)

        # 1. Symmetric 90% coverage holds after warm-up and conformal_p lies in (0, 1].
        sym = out["sym"]
        lo = sym.struct.field("lo_y").to_numpy()
        hi = sym.struct.field("hi_y").to_numpy()
        pvals = sym.struct.field("conformal_p_y").to_numpy()
        tail = slice(500, n)
        valid = np.isfinite(lo[tail]) & np.isfinite(hi[tail])
        assert valid.all()
        cov_sym = float(np.mean((y[tail] >= lo[tail]) & (y[tail] <= hi[tail])))
        assert abs(cov_sym - 0.90) < 0.04, f"symmetric 90% coverage drifted: {cov_sym}"
        p_valid = pvals[tail][np.isfinite(pvals[tail])]
        assert len(p_valid) > 1500
        assert float(p_valid.min()) > 0.0 and float(p_valid.max()) <= 1.0

        # 2. Multi-level asymmetric [50%, 90%] intervals never cross and hold both levels.
        asym = out["asym"]
        lo50 = asym.struct.field("lo_c0.5_y").to_numpy()
        hi50 = asym.struct.field("hi_c0.5_y").to_numpy()
        lo90 = asym.struct.field("lo_c0.9_y").to_numpy()
        hi90 = asym.struct.field("hi_c0.9_y").to_numpy()
        assert (lo90[tail] <= lo50[tail] + 1e-12).all()
        assert (hi50[tail] <= hi90[tail] + 1e-12).all()
        cov50 = float(np.mean((y[tail] >= lo50[tail]) & (y[tail] <= hi50[tail])))
        cov90 = float(np.mean((y[tail] >= lo90[tail]) & (y[tail] <= hi90[tail])))
        assert abs(cov50 - 0.50) < 0.05, f"asymmetric 50% coverage drifted: {cov50}"
        assert abs(cov90 - 0.90) < 0.04, f"asymmetric 90% coverage drifted: {cov90}"

        # 3. Chunk invariance and save/resume bit-identity with conformal enabled.
        bank = rp.ModelBank([spec_sym, spec_asym])
        part1 = bank.fit_predict(df.slice(0, 1000))
        path = tmp_path / "htr_conformal.state"
        bank.save(path)
        part2 = rp.ModelBank.load(path).fit_predict(df.slice(1000))
        resumed = pl.concat([part1, part2])
        assert out["sym"].equals(resumed["sym"], null_equal=True)
        assert out["asym"].equals(resumed["asym"], null_equal=True)


class TestLeafModelsAndIntervals:
    """The leaf keywords (PLAN 621): ``leaf_prediction``, ``leaf_model`` and
    its settings, and ``leaf_interval``; their fields, refusals, chunk
    invariance, a save in the middle and rows of weight 0. Their oracles
    (river, scikit-learn, numpy) are in ``tests/test_second_opinion.py``."""

    FEATURES = ["x0", "x1", "x2", "x3"]

    def _spec(self, name: str = "m", **kw: Any) -> dict[str, Any]:
        return rp.spec.hoeffding_tree_regressor(
            name,
            targets=["y"],
            features=self.FEATURES,
            weight="w",
            grace_period=30.0,
            delta=1e-2,
            max_slots=16,
            **kw,
        )

    LEAVES = [
        dict(leaf_prediction="adaptive", leaf_interval=[0.5, 0.9]),
        dict(leaf_prediction="model", leaf_standardize=False, leaf_l2=0.01, leaf_interval=0.8),
        dict(
            leaf_prediction="adaptive",
            leaf_model="ridge",
            leaf_ridge=0.5,
            leaf_selector_decay=0.9,
            leaf_max_bins=16,
            leaf_relative_accuracy=0.05,
            leaf_interval=0.9,
        ),
    ]

    def test_defaults_write_only_the_adaptive_leaf(self) -> None:
        # The builder writes the leaves it was given, whichever: a table
        # without the key reads adaptive leaves, and one saved by 2.2.0 or
        # earlier without it reads mean ones (the bank pins them at its
        # load), so a word left out would mean two things.
        for word in ("adaptive", "mean", "model"):
            model = self._spec(leaf_prediction=word)["model"]
            leaf = {k: model[k] for k in model if k.startswith("leaf_")}
            assert leaf == {"leaf_prediction": word}

    def test_fields(self) -> None:
        names = rp.spec.output_fields(self._spec(leaf_interval=[0.5, 0.9]))
        assert [n for n in names if n.startswith("leaf_")] == [
            "leaf_lo_c0.5_y",
            "leaf_hi_c0.5_y",
            "leaf_lo_c0.9_y",
            "leaf_hi_c0.9_y",
        ]
        names = rp.spec.output_fields(self._spec(leaf_interval=0.9))
        assert [n for n in names if n.startswith("leaf_")] == ["leaf_lo_y", "leaf_hi_y"]
        idx = rp.spec.output_index(self._spec(leaf_interval=[0.5, 0.9]))
        rows = idx.filter(pl.col("kind").is_in(["leaf_lo", "leaf_hi"]))
        assert rows["coverage"].to_list() == [0.5, 0.5, 0.9, 0.9]
        assert not [n for n in rp.spec.output_fields(self._spec()) if n.startswith("leaf_")]

    @pytest.mark.parametrize("kw", LEAVES)
    def test_chunks_a_save_and_zero_weights(self, kw: dict[str, Any], tmp_path) -> None:
        df, _, _, _ = _reg_stream(621, n=900, k=4, noise=0.3, weighted=True)
        spec = self._spec(**kw)
        whole = rp.ModelBank([spec]).fit_predict(df)["m"]
        unnest = whole.struct.unnest()
        lo_cols = [c for c in unnest.columns if c.startswith("leaf_lo")]
        hi_cols = [c for c in unnest.columns if c.startswith("leaf_hi")]
        assert lo_cols and len(lo_cols) == len(hi_cols)
        for lo, hi in zip(lo_cols, hi_cols, strict=True):
            both = unnest.select(lo, hi).drop_nulls()
            assert both.height > 700, (lo, both.height)
            assert (both[lo] <= both[hi]).all()
            # Null beside a null prediction.
            assert unnest.filter(pl.col("pred_y").is_null())[lo].null_count() == (
                unnest["pred_y"].null_count()
            )
        bank = rp.ModelBank([spec])
        many = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, df.height, 37)])
        assert whole.equals(many, null_equal=True)
        bank = rp.ModelBank([spec])
        first = bank.fit_predict(df.slice(0, 444))["m"]
        bank.save(tmp_path / "s.state")
        second = rp.ModelBank.load(tmp_path / "s.state").fit_predict(df.slice(444))["m"]
        assert whole.equals(pl.concat([first, second]), null_equal=True)
        rows = []
        for i in range(400):
            rows.append(df.row(i, named=True))
            if i % 19 == 6:
                rows.append({"x0": 1e6, "x1": -1e6, "x2": 1e6, "x3": -1e6, "y": 1e9, "w": 0.0})
        a = rp.ModelBank([spec]).fit_predict(df.head(400))["m"]
        b = rp.ModelBank([spec]).fit_predict(pl.DataFrame(rows)).filter(pl.col("w") > 0.0)["m"]
        assert a.equals(b, null_equal=True)

    def test_linear_leaves_fit_a_piecewise_linear_target(self) -> None:
        rng = np.random.default_rng(6211)
        n = 4000
        x = rng.uniform(-1.0, 1.0, (n, 4))
        y = np.where(x[:, 0] <= 0, 1.0 + 3.0 * x[:, 1], -1.0 - 2.0 * x[:, 2]) + 0.05 * rng.normal(
            size=n
        )
        df = pl.DataFrame({**{f"x{j}": x[:, j] for j in range(4)}, "y": y, "w": np.ones(n)})
        tail = {}
        for mode in ("mean", "model", "adaptive"):
            spec = rp.spec.hoeffding_tree_regressor(
                "m", targets=["y"], features=self.FEATURES, weight="w", leaf_prediction=mode
            )
            pred = rp.ModelBank([spec]).fit_predict(df)["m"]
            got = pred.struct.field("pred_y").to_numpy()
            tail[mode] = float(np.mean(np.abs(y[2000:] - got[2000:])))
        # Under the default grace period, linear leaves fit each regime in one
        # split where mean leaves need a deep staircase.
        assert tail["adaptive"] < 0.8 * tail["mean"], tail
        assert tail["model"] < 0.8 * tail["mean"], tail

    @pytest.mark.parametrize(
        ("kw", "msg"),
        [
            (dict(leaf_prediction="median"), 'leaf_prediction must be "mean", "model" or'),
            (dict(leaf_model="lasso"), 'leaf_model must be "perceptron" or "ridge"'),
            (dict(leaf_learning_rate=0.0), "leaf_learning_rate must be finite and above 0"),
            (dict(leaf_l2=-1.0), "leaf_l2 must be finite and at least 0"),
            (dict(leaf_ridge=0.0), "leaf_ridge must be finite and above 0"),
            (dict(leaf_selector_decay=1.5), "leaf_selector_decay must be finite, above 0"),
            (dict(leaf_interval=1.0), "each leaf_interval coverage must be above 0 and below 1"),
            (dict(leaf_interval=[0.9, 0.5]), "leaf_interval must list its coverages once each"),
            (dict(leaf_max_bins=2, leaf_interval=0.9), "leaf_max_bins must be at least 4"),
            (dict(leaf_relative_accuracy=1.0, leaf_interval=0.9), "leaf_relative_accuracy must be"),
            (dict(leaf_max_bins=64), "leaf_interval is not set"),
        ],
    )
    def test_refusals_name_the_keyword(self, kw: dict[str, Any], msg: str) -> None:
        with pytest.raises(ValueError, match=re.escape(msg)):
            self._spec(**kw)

    def test_the_cap_counts_the_leaf_models(self) -> None:
        # One root leaf: 40 + 51 B of tree, 4 * (11 + 48 * 16) B of adaptive observers,
        # and the ridge leaf's 72 + 32 k + 4 k (k + 1) B at k = 4.
        need = 40 + 51 + 4 * (11 + 48 * 16) + (72 + 32 * 4 + 4 * 4 * 5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ReadinessWarning)
            self._spec(leaf_prediction="model", leaf_model="ridge", max_state_bytes=need)
            with pytest.raises(ValueError, match="max_state_bytes"):
                self._spec(leaf_prediction="model", leaf_model="ridge", max_state_bytes=need - 1)
