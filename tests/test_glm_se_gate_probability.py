"""``glm``'s ``se_gate="probability"``: past ``max_se`` a row of a binomial
logit fit is served where the expected error of its probability is under what
a log-odds of 0 has at ``max_se``.

The rule is held to a recursion written here from the docstring's equations,
its integral by ``scipy.integrate.quad`` on its definition, and its use to
simulated streams whose true probabilities are known.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.special import expit, log_expit
from scipy.stats import norm

from rheon import polars as rp

TIER = "essential"
INF = float("inf")
Array = NDArray[np.float64]


def kl(true: Any, served: Any) -> Any:
    """The excess log loss of serving log-odds ``served``, in nats."""
    p, q = expit(true), expit(-np.asarray(true))
    return p * (log_expit(true) - log_expit(served)) + q * (
        log_expit(-np.asarray(true)) - log_expit(-np.asarray(served))
    )


def risk(eta: float, mu: float, s: float) -> float:
    """``E[KL(F(Z) || F(eta))]``, ``Z ~ N(mu, s²)``, by adaptive quadrature."""
    lo, hi = mu - 10 * s, mu + 10 * s
    turns = [p for p in (mu, 0.0, eta) if lo < p < hi]
    val, _ = quad(
        lambda z: float(kl(z, eta)) * float(norm.pdf(z, mu, s)), lo, hi, points=turns, limit=400
    )
    return float(val)


def stream(k: int, signal: float, b0: float, seed: int, n: int, dies: bool = False) -> Any:
    """``(x, eta, y)``: standard normal features, slopes of length
    ``signal`` that fall to 0 half way where ``dies``."""
    rng = np.random.default_rng([864, k, int(10 * signal), int(10 * abs(b0)), dies, seed])
    x = rng.standard_normal((n, k))
    beta = rng.standard_normal(k)
    beta *= signal / np.linalg.norm(beta)
    live = np.ones(n)
    if dies:
        live[n // 2 :] = 0.0
    eta = b0 + (x @ beta) * live
    return x, eta, (rng.random(n) < expit(eta)).astype(float)


def spec(k: int, h: Any, **kw: Any) -> dict[str, Any]:
    return rp.spec.glm(
        "p",
        **{
            "targets": ["y"],
            "features": [f"x{i}" for i in range(k)],
            "family": "binomial",
            "half_life": h,
            "emit_se_eta": True,
            **kw,
        },
    )


def frame(x: Array, **cols: Any) -> pl.DataFrame:
    return pl.DataFrame({**{f"x{i}": x[:, i] for i in range(x.shape[1])}, **cols})


def run(s: dict[str, Any], df: pl.DataFrame, chunks: int = 1) -> pl.DataFrame:
    bank = rp.ModelBank([s])
    size = math.ceil(df.height / chunks)
    parts = [bank.fit_predict(df[i : i + size]) for i in range(0, df.height, size)]
    return fields(pl.concat(parts))


def fields(out: pl.DataFrame) -> pl.DataFrame:
    """The spec's fields but ``coef``, which is written at a chunk's end."""
    return out["p"].struct.unnest().select(pl.exclude("^coef.*$"))


def floats(out: pl.DataFrame, name: str) -> Array:
    return out[name].cast(pl.Float64).to_numpy().astype(float)


@pytest.mark.parametrize("max_se", [1.0, 0.6, 1.5])
def test_the_rule_is_the_docstrings(max_se: float) -> None:
    """Every row past the first 600, over uneven weights, rows of weight 0
    and null targets: served or not as the recursion here says, reading
    each row's log-odds and standard error from the same fit with its gate
    wide open. (The open fit starts its first rows earlier, and the sums
    forget them: 600 rows are 24 half-lives.)"""
    k, h, n = 3, 25.0, 1800
    x, _, y = stream(k, 3.0, 0.3, 1, n)
    rng = np.random.default_rng(8640)
    w = rng.lognormal(0.0, 0.7, n)
    w[rng.random(n) < 0.05] = 0.0
    target = np.where(rng.random(n) < 0.08, np.nan, y)
    df = frame(x, y=target, w=w).with_columns(pl.col("y").fill_nan(None))
    wide = run(spec(k, h, weight="w", max_se=1e6), df)
    out = run(spec(k, h, weight="w", max_se=max_se, se_gate="probability"), df)
    p, s = floats(wide, "pred_y"), floats(wide, "se_eta_y")
    eta = np.log(p) - np.log1p(-p)
    served = np.isfinite(floats(out, "pred_y"))
    cut = risk(0.0, 0.0, max_se)

    # The three sums as means over the rows held, each at its decayed weight.
    held: list[tuple[float, float, float]] = []
    added = withheld = 0
    for t in range(n):
        ok = np.isfinite(eta[t]) and np.isfinite(s[t]) and s[t] > 0
        total = sum(r[0] for r in held)
        m = sum(r[0] * r[1] for r in held) / total if held else eta[t]
        if t >= 600:
            q = sum(r[0] * r[2] for r in held) / total
            c = max(0.0, 1.0 - 1.0 / q)
            want = s[t] <= max_se or risk(eta[t], m + c * (eta[t] - m), s[t]) <= cut
            assert served[t] == want, (t, eta[t], s[t], m, c)
            added += int(want and s[t] > max_se)
            withheld += int(not want)
        if w[t] > 0:
            held = [(v * 0.5 ** (1 / h), a, z) for v, a, z in held if v > 1e-12]
            if ok and np.isfinite(target[t]):
                held.append((w[t], eta[t], ((eta[t] - m) / s[t]) ** 2))
    assert added > 30 and withheld > 30, (added, withheld)
    # The number served, and its standard error, are the fit's own.
    np.testing.assert_array_equal(floats(out, "pred_y")[600:][served[600:]], p[600:][served[600:]])
    np.testing.assert_array_equal(
        floats(out, "se_eta_y")[600:][served[600:]], s[600:][served[600:]]
    )


def test_the_default_limit_is_ninety_four_thousandths_of_a_nat() -> None:
    assert risk(0.0, 0.0, 1.0) == pytest.approx(0.0937, abs=5e-5)


def added_error(k: int, h: float, signal: float, b0: float, dies: bool = False) -> Any:
    """Over 12 streams of 4,000 rows, the rows served by default and the
    rows the setting adds: each one's share of the rows read and mean excess
    log loss against the true probability. The rows from the 500th, or the
    three half-lives after the signal dies."""
    n = 4000
    got: list[list[Array]] = [[], []]
    total = 0
    for seed in range(12):
        x, eta, y = stream(k, signal, b0, seed, n, dies)
        df = frame(x, y=y)
        a = floats(run(spec(k, h), df), "pred_y")
        b = floats(run(spec(k, h, se_gate="probability"), df), "pred_y")
        rows = np.arange(n) >= 500
        if dies:
            rows = (np.arange(n) >= n // 2) & (np.arange(n) < n // 2 + 3 * h)
        by_se = np.isfinite(a)
        assert np.isfinite(b[by_se]).all(), "no row the default serves is lost"
        total += int(rows.sum())
        for slot, mask in zip(got, (by_se, np.isfinite(b) & ~by_se), strict=True):
            q = b[mask & rows]
            slot.append(kl(eta[mask & rows], np.log(q) - np.log1p(-q)))
    default, added = (np.concatenate(g) for g in got)
    return default.size / total, default.mean(), added.size / total, added.mean()


@pytest.mark.parametrize(
    ("k", "h", "signal", "b0", "least"),
    [(3, 20.0, 3.0, 0.0, 0.2), (3, 20.0, 1.0, -2.0, 0.08), (10, 30.0, 3.0, -2.0, 0.3)],
)
def test_the_rows_added_on_a_steady_stream_are_under_the_limit(
    k: int, h: float, signal: float, b0: float, least: float
) -> None:
    """Where the true log-odds spread or sit away from 0, the rows added are
    many and their mean excess log loss is under half the limit."""
    _, _, share, error = added_error(k, h, signal, b0)
    assert share >= least, share
    assert error <= 0.0937 / 2, error


@pytest.mark.parametrize(("k", "h"), [(3, 10.0), (3, 20.0), (10, 30.0)])
def test_a_weak_signal_adds_almost_no_row(k: int, h: float) -> None:
    """Where the predictions' spread is mostly their own error, the pull
    toward the mean leaves almost nothing to add. (The few rows added there
    err by more than the limit, 0.11 to 0.17 nats over 24 streams.)"""
    _, _, share, _ = added_error(k, h, 1.0, 0.0)
    assert share <= 0.01, share


@pytest.mark.parametrize(("k", "h"), [(3, 20.0), (10, 30.0)])
def test_a_signal_that_dies_is_served_worse(k: int, h: float) -> None:
    """The trade-off the docstring states: for three half-lives after every
    slope falls to 0 the rows added carry the old signal's extreme
    probabilities, and err by many times what the default's rows do."""
    _, by_default, share, error = added_error(k, h, 6.0, 0.0, dies=True)
    assert 0.05 <= share <= 0.25, share
    assert error > 1.0 > 0.3 > by_default, (error, by_default)


def bank_frame(n: int = 900) -> pl.DataFrame:
    """Two groups, two targets, a clock with uneven steps, labels that come
    up to 9 clock units late, uneven weights and nulls."""
    x, eta, y = stream(3, 3.0, 0.0, 7, n)
    rng = np.random.default_rng(86)
    t = np.cumsum(rng.exponential(1.0, n))
    z = (rng.random(n) < expit(0.5 - eta)).astype(float)
    return frame(
        x,
        y=y,
        z=z,
        t=t,
        known=t + rng.uniform(0.0, 9.0, n),
        w=np.where(rng.random(n) < 0.05, 0.0, rng.lognormal(0.0, 0.5, n)),
        g=rng.choice(["a", "b"], n),
    ).with_columns(
        pl.when(pl.Series(rng.random(n) < 0.1)).then(None).otherwise(pl.col("z")).alias("z")
    )


@pytest.mark.parametrize(
    "delay", [{}, {"embargo": 4.0}, {"label_clock": "known"}], ids=["none", "embargo", "label"]
)
@pytest.mark.parametrize("extra", [{}, {"solve_every": 5.0}, {"refit_rows": 60}])
def test_chunks_saves_and_groups_move_nothing(
    delay: dict[str, Any], extra: dict[str, Any], tmp_path: Any
) -> None:
    """One chunk, many, a save and a load part way, and each group alone:
    the same output, over two targets and two half-lives, with rows learned
    late."""
    df = bank_frame()
    s = spec(
        3,
        [15.0, 40.0],
        targets=["y", "z"],
        clock="t",
        gap_cap=20.0,
        weight="w",
        group="g",
        se_gate="probability",
        **delay,
        **extra,
    )
    whole = run(s, df)
    assert whole.equals(run(s, df, chunks=90), null_equal=True)
    bank = rp.ModelBank([s])
    first = bank.fit_predict(df[:431])
    bank.save(tmp_path / "bank.state")
    rest = rp.ModelBank.load(tmp_path / "bank.state").fit_predict(df[431:])
    assert whole.equals(fields(pl.concat([first, rest])), null_equal=True)
    for g in ("a", "b"):
        mine = df["g"] == g
        assert whole.filter(mine).equals(run(s, df.filter(mine)), null_equal=True)
    by_se = run({**s, "model": {k: v for k, v in s["model"].items() if k != "se_gate"}}, df)
    more = sum(by_se[c].null_count() - whole[c].null_count() for c in by_se.columns if "pred" in c)
    assert more > 0, "rows were added"


def test_no_limit_leaves_nothing_to_judge() -> None:
    x, _, y = stream(3, 3.0, 0.0, 2, 400)
    df = frame(x, y=y)
    a = run(spec(3, 20.0, max_se=INF), df)
    assert a.equals(run(spec(3, 20.0, max_se=INF, se_gate="probability"), df), null_equal=True)


@pytest.mark.parametrize(
    ("kw", "names"),
    [
        ({"link": "probit"}, ["probit"]),
        ({"link": "cloglog"}, ["cloglog"]),
        ({"family": "poisson"}, ["poisson", "log"]),
        ({"family": "gamma"}, ["gamma", "log"]),
        ({"standardize": False}, ["standardize=True"]),
        ({"fit_intercept": False}, ["intercept"]),
    ],
)
def test_refused_by_name_where_it_does_not_fit(kw: dict[str, Any], names: list[str]) -> None:
    with pytest.raises(ValueError, match="se_gate") as e:
        rp.ModelBank([spec(3, 20.0, emit_se_eta=False, se_gate="probability", **kw)])
    for name in names:
        assert name in str(e.value)


@pytest.mark.parametrize("word", ["odds", "log_odds"])
def test_another_word_is_refused_with_the_two_it_takes(word: str) -> None:
    """By the builder, and in a spec's own table."""
    words = 'se_gate must be "link" or "probability"'
    with pytest.raises(ValueError, match=words):
        spec(3, 20.0, se_gate=word)
    table = spec(3, 20.0)
    table["model"]["se_gate"] = word
    with pytest.raises(ValueError, match=words):
        rp.ModelBank([table])
