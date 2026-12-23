"""``lasso``, ``glm``, ``huber``, ``quantile``, ``expectile``, ``isotonic``,
``sgt_classifier``, ``sgt_regressor`` and ``amrules`` as bases of the online
wrappers, through the bank.

In the core each wrapper's prediction is held to the mean or the median of
lone models run apart on the wrapper's own draws, its members to those models
to the bit, and its state to its cap at every row
(``crates/rheon-core/tests/model_contract/more_bases.rs``). Here:

- the oracle: the members fitted by a library. The resampling counts are read
  from NumPy's Philox at the wrapper's counter, each member's rows are fitted
  by scikit-learn (``isotonic``, ``lasso``, ``quantile``) or statsmodels
  (``glm``, ``huber``, ``expectile``), and their predictions averaged. Nothing
  of rheon's is in that number, so it holds the draws, the members' weights
  and the aggregation together;
- ``weight_sum`` is the base's own, run alone as its own spec, to the bit,
  through rows of weight 0, null targets and clock gaps;
- the stream contracts: chunk invariance, rows of weight 0 (hard rule 9),
  save and resume to the bit;
- the two capped cases: a base that refits its first rows holds them inside
  the wrapper's cap, and one its rows size is refused in the cap's words;
- refusals.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import QuantileRegressor

from convergence import expectile_fit, lasso_oracle
from rheon import polars as rp

TIER = "essential"

F2 = ["x0", "x1"]
INF = float("inf")
#: Each regressor base, its features, and the target it fits.
REGRESSORS: dict[str, tuple[dict[str, Any], list[str], str]] = {
    "lasso": ({"type": "lasso", "penalties": [0.05]}, F2, "y"),
    "glm": ({"type": "glm", "family": "poisson"}, F2, "count"),
    "huber": ({"type": "huber"}, F2, "y"),
    "quantile": ({"type": "quantile", "quantile": 0.8}, F2, "y"),
    "expectile": ({"type": "expectile", "expectile": 0.8}, F2, "y"),
    "isotonic": ({"type": "isotonic"}, ["x0"], "y"),
    "sgt_regressor": ({"type": "sgt_regressor", "grace_period": 50.0}, F2, "y"),
    "amrules": ({"type": "amrules"}, F2, "y"),
}
#: Each classifier base.
CLASSIFIERS: dict[str, dict[str, Any]] = {
    "sgt_classifier": {"type": "sgt_classifier", "grace_period": 50.0},
    "glm": {"type": "glm", "family": "binomial"},
}
DECAYS = ["lasso", "glm", "huber", "quantile", "expectile", "isotonic"]


def _frame(seed: int, n: int = 1_200) -> pl.DataFrame:
    """A line in two features with t(4) noise that grows with the first; the
    count, the class and the clock of the same rows."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    eta = 0.4 + 0.5 * x[:, 0] - 0.3 * x[:, 1]
    p = 1.0 / (1.0 + np.exp(-2.0 * eta))
    return pl.DataFrame(
        {
            "x0": x[:, 0],
            "x1": x[:, 1],
            "y": 1.0 + 2.0 * x[:, 0] - x[:, 1] + (1.0 + 0.3 * x[:, 0]) * rng.standard_t(4, n),
            "count": rng.poisson(np.exp(eta)).astype(float),
            "lab": np.where(rng.uniform(size=n) < p, "b", "a"),
            "w": rng.uniform(0.5, 2.0, n),
            "t": np.cumsum(np.where(np.arange(n) % 17 == 9, 4.0, 1.0)),
        }
    )


def _bag(kind: str, base: dict[str, Any] | None = None, **kw: Any) -> dict:
    table, features, target = REGRESSORS[kind]
    return rp.spec.online_bagging_regressor(
        "m", features=features, targets=[target], base={**table, **(base or {})}, **kw
    )


def _clf(kind: str, wrapper: str = "bagging", base: dict | None = None, **kw: Any) -> dict:
    return getattr(rp.spec, f"online_{wrapper}_classifier")(
        "m",
        features=F2,
        label="lab",
        classes=["a", "b"],
        base={**CLASSIFIERS[kind], **(base or {})},
        **kw,
    )


def _out(spec: dict, df: pl.DataFrame) -> pl.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rp.ReadinessWarning)
        return rp.ModelBank([spec]).fit_predict(df)[spec["name"]]


# ---------------------------------------------------------------------------
# The members, fitted by a library

M64 = (1 << 64) - 1


def _slot(name: str) -> int:
    """The counter's word of a spec named ``name`` (at most 7 bytes)."""
    h, raw = 0, name.encode()
    word = int.from_bytes(raw.ljust(7, b"\0") + bytes([len(raw)]), "little")
    for w in (word, 0xFF):
        h = (((h << 5 | h >> 59) & M64) ^ w) * 0x517CC1B727220A95 & M64
    z = (h + 0x9E3779B97F4A7C15) & M64
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & M64
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB & M64
    return z ^ (z >> 31)


def _counts(n: int, members: int, seed: int, name: str = "m") -> np.ndarray:
    """The Poisson(1) count of each row and member: Knuth's products of
    NumPy's Philox at the wrapper's counter, ``[block, 8, row, slot]`` (8 the
    ensembles' lane), its key the seed and no group."""
    k = np.zeros((n, members))
    for row in range(n):
        # NumPy steps its counter before its first block.
        first = int.from_bytes(
            b"".join(v.to_bytes(8, "little") for v in (0, 8, row, _slot(name))), "little"
        )
        raw = iter(np.random.Philox(counter=first - 1, key=seed).random_raw(64 * members))
        for i in range(members):
            prod = float((int(next(raw)) >> 11) | 1) * 2.0**-53
            while prod > math.exp(-1.0):
                k[row, i] += 1
                prod *= float((int(next(raw)) >> 11) | 1) * 2.0**-53
    return k


def _repeated(fit: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> Callable:
    """A fit that takes no weights, on each row as many times as drawn."""

    def of(X: np.ndarray, y: np.ndarray, k: np.ndarray) -> np.ndarray:
        r = np.repeat(np.arange(len(y)), k.astype(int))
        return fit(X[r], y[r])

    return of


def _linear(fit: Callable) -> Callable:
    """A fit of coefficients, read at a row."""

    def at(X: np.ndarray, y: np.ndarray, v: np.ndarray, x: np.ndarray) -> float:
        keep = v > 0
        return float(x @ fit(X[keep], y[keep], v[keep]))

    return at


def _isotonic(X: np.ndarray, y: np.ndarray, v: np.ndarray, x: np.ndarray) -> float:
    keep = v > 0
    ir = IsotonicRegression(out_of_bounds="nan").fit(X[keep, 1], y[keep], sample_weight=v[keep])
    return float(ir.predict(x[1:2])[0])


def _poisson(X: np.ndarray, y: np.ndarray, x: np.ndarray, v: np.ndarray) -> float:
    fit = sm.GLM(y, X, family=sm.families.Poisson(), freq_weights=v).fit(tol=1e-12)
    return math.exp(float(x @ fit.params))


def _quantile(X: np.ndarray, y: np.ndarray, v: np.ndarray) -> np.ndarray:
    fit = QuantileRegressor(quantile=0.8, alpha=0.0).fit(X[:, 1:], y, sample_weight=v)
    return np.concatenate([[fit.intercept_], fit.coef_])


ORACLES: dict[str, Callable[..., float]] = {
    "isotonic": _isotonic,
    "lasso": _linear(lasso_oracle(0.05)),
    "glm": lambda X, y, v, x: _poisson(X, y, x, v),
    "huber": _linear(
        _repeated(
            lambda X, y: np.asarray(
                sm.RLM(y, X, M=sm.robust.norms.HuberT(1.345)).fit(scale_est="mad").params
            )
        )
    ),
    "quantile": _linear(_quantile),
    "expectile": _linear(expectile_fit(0.8)),
}
#: The largest gap allowed. `isotonic` and `lasso` solve the library's own
#: problem at each row, to rounding and to the descent's stop. The others go
#: over the stream once after their first rows' refit, so they end near the
#: batch fit and not on it: each is held under one standard error of the
#: prediction, sqrt(3 v / n) with v the estimator's variance a row (here
#: 0.04, 0.06, 0.095 and 0.09). Measured over four seeds: 0.018, 0.033,
#: 0.046 and 0.008.
GAPS = {
    "isotonic": 1e-12,
    "lasso": 1e-10,
    "glm": 0.04,
    "huber": 0.06,
    "quantile": 0.095,
    "expectile": 0.02,
}


def _gaps(kind: str, seed: int, members: int = 4) -> list[float]:
    df = _frame(seed)
    weighted = kind in ("isotonic", "lasso")
    spec = _bag(
        kind, n_models=members, seed=seed, half_life=INF, **({"weight": "w"} if weighted else {})
    )
    _, features, target = REGRESSORS[kind]
    pred = _out(spec, df).struct.field(f"pred_{target}").to_list()
    X = np.column_stack([np.ones(df.height), df.select(features).to_numpy()])
    y, w = df[target].to_numpy(), df["w"].to_numpy() if weighted else np.ones(df.height)
    k = _counts(df.height, members, seed)
    gaps = []
    for t in range(1_100, 1_200, 9):
        each = [ORACLES[kind](X[:t], y[:t], w[:t] * k[:t, i], X[t]) for i in range(members)]
        read = [p for p in each if math.isfinite(p)]
        if not read:
            assert pred[t] is None
            continue
        gaps.append(abs(pred[t] - float(np.mean(read))))
    return gaps


@pytest.mark.parametrize("kind", sorted(ORACLES))
def test_a_bag_is_the_mean_of_the_librarys_fits_on_its_draws(kind):
    gaps = _gaps(kind, seed=1)
    assert len(gaps) == 12
    assert max(gaps) <= GAPS[kind], gaps


def test_a_bag_of_binomial_glms_is_their_mean_probability():
    """The classifier's pool with its calibration off: the mean of the
    members' probabilities, each a statsmodels fit of the rows it drew."""
    df = _frame(2)
    out = _out(_clf("glm", n_models=4, seed=2, calibration=False, half_life=INF), df)
    pred = out.struct.field("p_b").to_list()
    X = sm.add_constant(df.select(F2).to_numpy())
    y = (df["lab"] == "b").to_numpy().astype(float)
    k = _counts(df.height, 4, 2)
    for t in range(1_100, 1_200, 9):
        each = []
        for i in range(4):
            v = k[:t, i]
            fit = sm.GLM(y[:t], X[:t], family=sm.families.Binomial(), freq_weights=v).fit()
            each.append(float(fit.predict(X[t : t + 1])[0]))
        # One standard error of a probability here is about 0.03.
        assert abs(pred[t] - float(np.mean(each))) < 0.02, (t, pred[t], each)


# ---------------------------------------------------------------------------
# The stream contracts


def _rough(df: pl.DataFrame, target: str) -> pl.DataFrame:
    """Rows of weight 0 and null targets now and then."""
    row = pl.int_range(pl.len())
    return df.with_columns(
        pl.when(row % 11 == 3).then(None).otherwise(pl.col(target)).alias(target),
        w=pl.when(row % 9 == 4).then(0.0).otherwise(pl.col("w")),
    )


def _contract_specs() -> list[tuple[str, dict, str]]:
    kw: dict[str, Any] = {"n_models": 3, "weight": "w", "method": "adwin", "adwin_delta": 0.3}
    decays: dict[str, Any] = {"half_life": 200.0, "clock": "t", "gap_cap": 3.0}
    specs = [
        (k, _bag(k, **kw, **(decays if k in DECAYS else {})), REGRESSORS[k][2]) for k in REGRESSORS
    ]
    specs += [
        (f"{w}_{k}", _clf(k, w, **kw, **(decays if k in DECAYS else {})), "lab")
        for k in CLASSIFIERS
        for w in ("bagging", "boosting")
    ]
    return specs


CONTRACT = _contract_specs()


@pytest.mark.parametrize(
    ("spec", "target"), [c[1:] for c in CONTRACT], ids=[c[0] for c in CONTRACT]
)
def test_the_new_bases_stream(spec, target, tmp_path):
    df = _rough(_frame(4), target)
    one = _out(spec, df)
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 41))["m"] for i in range(0, df.height, 41)])
    assert one.equals(many, null_equal=True)

    # Rule 9: without its rows of weight 0 the stream reads the same, on
    # its clock of rows; the clock column of the decaying ones stays the
    # stream's, whose steps the kept rows span.
    plain = {k: v for k, v in spec.items() if k not in ("clock", "gap_cap")}
    kept = df.filter(pl.col("w") > 0.0)
    whole = _out(plain, df).filter(df["w"] > 0.0)
    assert whole.equals(_out(plain, kept), null_equal=True)

    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 733))["m"]
    bank.save(tmp_path / "bag.state")
    rest = rp.ModelBank.load(tmp_path / "bag.state").fit_predict(df.slice(733))["m"]
    assert one.equals(pl.concat([first, rest]), null_equal=True)


@pytest.mark.parametrize("kind", DECAYS)
def test_weight_sum_is_the_new_bases_own_to_the_bit(kind):
    """Decayed on a clock with gaps, through rows of weight 0 and null
    targets: hard rule 8 at the wrapper."""
    table, features, target = REGRESSORS[kind]
    df = _rough(_frame(5), target)
    kw: dict[str, Any] = {"weight": "w", "clock": "t", "half_life": 90.0, "gap_cap": 3.0}
    bag = _bag(kind, n_models=3, **kw)
    alone = {**bag, "model": {k: v for k, v in table.items()}}
    if kind == "lasso":
        alone = rp.spec.lasso("m", targets=[target], features=features, penalties=[0.05], **kw)
    a, b = (_out(s, df).struct.field("weight_sum") for s in (bag, alone))
    assert a.equals(b)


# ---------------------------------------------------------------------------
# The cap


def test_a_refit_is_held_inside_the_wrappers_cap(tmp_path):
    """Ten members of ten features under the default cap, whose refits alone
    would each take a whole group's: the bank's bytes stay inside it from
    the first row to the last, and a count that does not fit is refused."""
    rng = np.random.default_rng(6)
    x = rng.normal(size=(800, 10))
    names = [f"f{j}" for j in range(10)]
    df = pl.DataFrame({**{f: x[:, j] for j, f in enumerate(names)}, "y": x @ np.ones(10)})
    df = df.with_columns(count=pl.lit(np.asarray(rng.poisson(2.0, 800), dtype=float)))
    for kind in ("glm", "huber", "quantile", "expectile"):
        table, _, target = REGRESSORS[kind]
        spec = rp.spec.online_bagging_regressor(
            "m", features=names, targets=[target], base=table, half_life=INF
        )
        bank = rp.ModelBank([spec])
        for i in range(0, 800, 50):
            bank.fit_predict(df.slice(i, 50))
            bank.save(tmp_path / "bag.state")
            size = (tmp_path / "bag.state").stat().st_size
            assert size < 262_144 + 20_000, (kind, i, size)
        key = {"huber": "huber_refit_rows", "quantile": "quantile_refit_rows"}.get(
            kind, "refit_rows"
        )
        with pytest.raises(ValueError, match=r"members need \d+ bytes, past max_state_bytes"):
            rp.spec.online_bagging_regressor(
                "m", features=names, targets=[target], base={**table, key: 500}, half_life=INF
            )


def test_a_member_its_rows_fill_is_refused_in_the_caps_words():
    """Every distinct value of the feature is a point `isotonic` keeps. A
    member past its share learns nothing more, so the bank refuses the run
    rather than go on with a fit that stopped; a larger cap takes it."""
    n = 6_000
    x = np.random.default_rng(7).permutation(n).astype(float)
    df = pl.DataFrame({"x0": x, "y": 0.01 * x})
    spec = _bag("isotonic", n_models=5, max_state_bytes=100_000)
    bank = rp.ModelBank([spec])
    with (
        pytest.warns(UserWarning, match="past half of"),
        pytest.raises(ValueError, match=r"its members would take its state to \d+ bytes") as e,
    ):
        for i in range(0, n, 100):
            bank.fit_predict(df.slice(i, 100))
    need = int(re.search(r"to (\d+) bytes", str(e.value))[1])  # type: ignore[index]
    assert need > 100_000
    rounded = df.with_columns(x0=(pl.col("x0") / 50).round() * 50)
    rp.ModelBank([spec]).fit_predict(rounded)
    rp.ModelBank([_bag("isotonic", n_models=5, max_state_bytes=4 << 20)]).fit_predict(df)


# ---------------------------------------------------------------------------
# Refusals


REFUSED = [
    ("lasso", {"penalties": [0.1, 0.01]}, "2 models a target"),
    ("lasso", {"window_size": 50.0}, "window_size"),
    ("glm", {"family": "binomial"}, "does not hold"),
    ("glm", {"offset": "x0"}, "offset"),
    ("glm", {"exposure": "x0"}, "exposure"),
    ("glm", {"refit_span": 50.0}, "refit_span"),
    ("glm", {"refit_budget": 1.0}, "refit_budget"),
    ("glm", {"emit_se_eta": True}, "emit_se_eta"),
    ("huber", {"feature_sets": [["a", ["x0"]], ["b", ["x1"]]]}, "2 models a target"),
    ("huber", {"huber_refit_span": 50.0}, "huber_refit_span"),
    ("huber", {"emit_huber_scale": True}, "emit_huber_scale"),
    ("quantile", {"quantile_refit_span": 50.0}, "quantile_refit_span"),
    ("quantile", {"refit_budget": 1.0}, "refit_budget"),
    ("expectile", {"window_rows": 50}, "window_rows"),
    ("expectile", {"refit_span": 50.0}, "refit_span"),
    ("isotonic", {"window_rows": 50}, "window_rows"),
    ("isotonic", {"max_state_bytes": 50_000}, "max_state_bytes"),
]


@pytest.mark.parametrize(("kind", "base", "says"), REFUSED)
def test_a_setting_a_member_cannot_hold_is_refused(kind, base, says):
    with pytest.raises(ValueError, match=says):
        _bag(kind, base)


def test_a_classifiers_base_is_one():
    for kind in ("poisson", "gamma"):
        with pytest.raises(ValueError, match="does not hold"):
            _clf("glm", base={"family": kind})
    with pytest.raises(ValueError, match="does not hold"):
        rp.spec.online_bagging_classifier(
            "m",
            features=F2,
            label="lab",
            classes=["a", "b", "c"],
            base={"type": "glm", "family": "binomial"},
        )
    # A finished spec's classes move to the wrapper.
    tree = rp.spec.sgt_classifier("m", features=F2, label="lab", classes=["a", "b"])
    for bag in (rp.spec.online_bagging(tree), rp.spec.online_boosting(tree)):
        assert "classes" not in bag["model"]["base"]
        _out(bag, _frame(8, 200))
