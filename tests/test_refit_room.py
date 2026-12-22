"""The adaptive refit's replay and its slide at the room (PLAN 815).

A one-pass fit holds each row at a weight read at the fit before it (a
``glm`` row's Fisher weight, an expectile's side, an M-estimate's IRLS
weight). Where the order of the rows tells of their targets -- a piece of
survival time that ends in an event is known before the same piece of a
survivor -- the fits those weights were read at are off by the stream's
edge, and the gap lasts. So an adaptive try commits only where the one-pass
fit run from the last try is within a quarter of a standard error of the
try's batch fit (its replay), and a ``glm`` or ``expectile`` buffer that
fills its room first freezes its oldest rows at the room's batch fit and
keeps the newest, rather than committing whatever its rows say.

Held here, against statsmodels' fit of the same rows (the third-party
oracle): the hazard-model how-to's survival stream ends within half a
standard error of ``sm.GLM`` at the default room on three seeds (3.5, 2.7
and 11.1 before), the same rows shuffled and the thinner streams no worse;
a stream that slides goes on to the bit across chunks, a save and a load
mid-slide, and rows of weight 0; the notice is said once and counted in
``summary()``'s ``refit_at_room``; and a ``t(4)`` stream whose positive
residuals are known 10 rows late leaves ``huber``, ``quantile`` and
``expectile`` where the same rows shuffled leave them. That the replay is the
gap in the batch fit's standard errors, both sides of its cut, the slide's
bound on the room and the frozen state's forms are held in Rust
(``glm/tests.rs``, ``expectile/tests.rs``, ``state_fixtures``).
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from rheon import polars as rp

TIER = "essential"
INF = float("inf")
F = ["piece_2", "piece_3", "x", "z"]


def _subjects(span: float, n: int, seed: int) -> tuple[pl.DataFrame, np.ndarray]:
    """Subjects of a piecewise-exponential hazard, entering over ``span``."""
    rng = np.random.default_rng(seed)
    cuts = np.array([0.0, 2.0, 5.0, 10.0])
    base = np.array([0.10, 0.05, 0.08])
    x = rng.standard_normal(n)
    z = (rng.random(n) < 0.4).astype(float)
    risk = np.exp(0.5 * x - 0.7 * z)
    need = rng.exponential(size=n) / risk
    cum = np.concatenate([[0.0], np.cumsum(base * np.diff(cuts))])
    k = np.minimum(np.searchsorted(cum, need, side="right") - 1, 2)
    time = np.where(need < cum[-1], cuts[k] + (need - cum[k]) / base[k], np.inf)
    censor = np.minimum(np.floor(rng.uniform(2.0, 15.0, n)), 10.0)
    stop = np.minimum(time, censor)
    entry = rng.uniform(0.0, span, n)
    frame = pl.DataFrame({"entry": entry, "stop": stop, "event": time <= censor, "x": x, "z": z})
    return frame, cuts


def _pieces(span: float = 50.0, n: int = 20_000, seed: int = 4) -> pl.DataFrame:
    """Each subject's pieces of time, in the order each becomes known."""
    s, cuts = _subjects(span, n, seed)
    iv = pl.DataFrame({"k": [0, 1, 2], "lo": cuts[:-1], "hi": cuts[1:]})
    return (
        s.join(iv, how="cross")
        .filter(pl.col("stop") > pl.col("lo"))
        .with_columns(
            exposure=pl.min_horizontal("stop", "hi") - pl.col("lo"),
            died=(pl.col("event") & (pl.col("stop") <= pl.col("hi"))).cast(pl.Float64),
            known=pl.col("entry") + pl.min_horizontal("stop", "hi"),
            piece_2=(pl.col("k") == 1).cast(pl.Float64),
            piece_3=(pl.col("k") == 2).cast(pl.Float64),
        )
        .sort("known")
        .rechunk()
    )


def _poisson(d: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = sm.add_constant(d.select(F).to_numpy())
    fit = sm.GLM(
        d["died"].to_numpy(),
        X,
        family=sm.families.Poisson(),
        exposure=d["exposure"].to_numpy(),
    ).fit()
    return np.asarray(fit.params), np.asarray(fit.bse)


def _hazard(**kw: object) -> dict[str, object]:
    return rp.spec.glm("h", targets=["died"], features=F, exposure="exposure", half_life=INF, **kw)


def _gap(d: pl.DataFrame, **kw: object) -> tuple[float, int]:
    """The bank's end against statsmodels', worst coefficient in its SE."""
    bank = rp.ModelBank([_hazard(**kw)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rp.ReadinessWarning)
        bank.fit(d)
    coef = np.array(bank.coef()["coef"].to_list())
    params, bse = _poisson(d)
    return float(np.abs((coef - params) / bse).max()), int(bank.summary()["refit_at_room"][0])


# Measured on this build: 0.34, 0.08 and 0.24 with the curvature re-read at
# each step's fit (PLAN 871; 0.38, 0.12 and 0.28 before it, and 3.46, 2.66
# and 11.06 with the room committing whatever its rows said); Fable's model of the slide read
# the same three. The bound is the worst with room for the next seed's.
@pytest.mark.parametrize("seed", [4, 5, 6])
def test_the_survival_stream_ends_near_the_batch_fit(seed: int) -> None:
    gap, at_room = _gap(_pieces(50.0, seed=seed))
    assert gap < 0.5, gap
    assert at_room == 1


def test_streams_that_tell_nothing_of_their_targets_do_not_move() -> None:
    # Measured before and after the slide alike (to the printed digits):
    # shuffled 0.02 and 0.11, entries over 200 and 500 0.10 and 0.02; with
    # the curvature re-read (PLAN 871) 0.03, 0.09, 0.04 and 0.06.
    d = _pieces(50.0)
    for seed, bound in [(1, 0.1), (2, 0.2)]:
        gap, at_room = _gap(d.sample(fraction=1.0, shuffle=True, seed=seed))
        assert gap < bound and at_room == 0, (seed, gap)
    for span, bound in [(200.0, 0.2), (500.0, 0.1)]:
        gap, at_room = _gap(_pieces(span))
        assert gap < bound and at_room == 0, (span, gap)


def test_a_larger_room_holds_the_rows_until_the_replay_passes() -> None:
    # 1 MB: 0.03 (0.07 before the re-read, PLAN 871; 3.46 before, where the
    # room's last try committed).
    gap, _ = _gap(_pieces(50.0), max_state_bytes=1 << 20)
    assert gap < 0.15, gap


def test_the_room_is_said_once_and_counted() -> None:
    d = _pieces(50.0, n=4_000)
    bank = rp.ModelBank([_hazard(max_state_bytes=1 << 13)])
    with pytest.warns(rp.ReadinessWarning, match="refit_at_room") as caught:
        bank.fit(d)
    said = [w for w in caught if "refit_at_room" in str(w.message)]
    assert len(said) == 1
    assert "freezes its oldest rows" in str(said[0].message)
    assert bank.summary()["refit_at_room"][0] == 1


def _sliding() -> tuple[pl.DataFrame, list[dict[str, object]]]:
    d = _pieces(50.0, n=3_000).with_columns(
        # Every seventh row teaches nothing (CLAUDE.md hard rule 9).
        w=pl.when(pl.int_range(pl.len()) % 7 == 3).then(0.0).otherwise(1.0)
    )
    return d, [_hazard(max_state_bytes=1 << 13, weight="w")]


def _run(specs: list[dict[str, object]], parts: list[pl.DataFrame]) -> pl.DataFrame:
    bank = rp.ModelBank(specs)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rp.ReadinessWarning)
        for i, part in enumerate(parts):
            if i == 1:
                bank = rp.ModelBank.load_bytes(bank.save_bytes())
            out.append(bank.fit_predict(part))
    # Every output field but the coefficients, which a run writes at its
    # chunks' ends.
    return pl.concat(out).select(pl.col("w"), pl.col("h").struct.unnest()).drop("coef")


def test_a_sliding_refit_goes_on_to_the_bit_across_chunks_and_a_save() -> None:
    d, specs = _sliding()
    whole = _run(specs, [d])
    # Cut mid-slide (the room holds about 70 rows, so its first slide is
    # well before row 900) and in small chunks after.
    parts = [d.slice(0, 900)] + [d.slice(o, 97) for o in range(900, d.height, 97)]
    assert _run(specs, parts).equals(whole)


def test_rows_of_weight_zero_leave_a_sliding_refit_as_it_was() -> None:
    d, specs = _sliding()
    keep = pl.Series(d["w"].to_numpy() > 0)
    got = _run(specs, [d]).filter(keep)
    assert got.equals(_run(specs, [d.filter(keep)]))


def _expectile_batch(X: np.ndarray, y: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """The expectile's definition by IRLS, with its sandwich SE."""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(200):
        w = np.where(y - X @ b > 0, tau, 1 - tau)
        bn = np.linalg.solve((X * w[:, None]).T @ X, X.T @ (w * y))
        if np.abs(bn - b).max() < 1e-13:
            break
        b = bn
    r = y - X @ b
    w = np.where(r > 0, tau, 1 - tau)
    hi = np.linalg.inv((X * w[:, None]).T @ X)
    meat = (X * (w * r)[:, None] ** 2).T @ X
    return b, np.sqrt(np.diag(hi @ meat @ hi))


# Measured, worst coefficient in the oracle's SE over seeds 21 to 23, sorted
# and shuffled: huber 0.15-0.31 and 0.17-0.29, quantile(0.5) 0.17-0.25 and
# 0.13-0.20, quantile(0.9) 0.05-0.22 and 0.08-0.15 (with the vanishing
# bandwidth and centered IQR scale; previously 2.53-2.96 and 2.44-2.84 under
# the fixed 0.2 floor), expectile(0.9) 0.02-0.10 and 0.07-0.08.
@pytest.mark.parametrize("seed", [21, 22])
def test_a_label_known_ten_rows_late_leaves_the_m_estimates_as_shuffled(seed: int) -> None:
    n = 20_000
    rng = np.random.default_rng(seed)
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    eps = rng.standard_t(4, n)
    y = 1 + 0.8 * x1 - 0.5 * x2 + eps
    X = sm.add_constant(np.column_stack([x1, x2]))
    known = np.arange(n) + np.where(eps > 0, 10.0, rng.uniform(0, 1, n))
    d = pl.DataFrame({"x1": x1, "x2": x2, "y": y, "known": known}).sort("known")
    shuffled = d.sample(fraction=1.0, shuffle=True, seed=1)
    fe = ["x1", "x2"]
    expectile = _expectile_batch(X, y, 0.9)
    cases = [
        (
            rp.spec.huber("m", targets=["y"], features=fe, half_life=INF),
            sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit(),
        ),
        (
            rp.spec.quantile("m", targets=["y"], features=fe, quantile=0.5, half_life=INF),
            sm.QuantReg(y, X).fit(q=0.5),
        ),
        (
            rp.spec.quantile("m", targets=["y"], features=fe, quantile=0.9, half_life=INF),
            sm.QuantReg(y, X).fit(q=0.9),
        ),
        (
            rp.spec.expectile("m", targets=["y"], features=fe, expectile=0.9, half_life=INF),
            expectile,
        ),
    ]
    for spec, oracle in cases:
        params, bse = (
            oracle
            if isinstance(oracle, tuple)
            else (np.asarray(oracle.params), np.asarray(oracle.bse))
        )
        gaps = []
        for frame in (d, shuffled):
            bank = rp.ModelBank([spec])
            bank.fit(frame)
            coef = np.array(bank.coef()["coef"].to_list())
            gaps.append(float(np.abs((coef - params) / bse).max()))
        assert gaps[0] < gaps[1] + 0.5, (spec["model"], gaps)
        assert gaps[0] < 0.8, (spec["model"], gaps)
