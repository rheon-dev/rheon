"""``smooth_span``, the fixed-lag smoother on the clock, for ``kalman`` and
``hmm`` (PLAN 538).

Observation ``n`` at clock ``p(n)`` gets the whole-prefix smoother over the
rows learned before the clock reached ``p(n) + D``, written once, on the
first row of weight above 0 at least ``D`` past ``p(n)`` and read before
that row. Held here to:

- statsmodels' ``KalmanSmoother`` on exactly that prefix, with the gap's
  drift ``R (ln 2 / h)^2 D_t^2`` between consecutive rows ``D_t`` apart,
  and to hmmlearn's ``GaussianHMM.predict_proba`` on that prefix;
- ``smooth_lag = D - 1`` on a row clock, each value one row later, to the
  bit;
- the carrier: a row's own target never reaches the value it carries;
- the stream contract: chunks of 1, 7 and 64, rows of weight 0, a save
  and load inside an open span, and the cap's warning and refusal.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
from hmmlearn.hmm import GaussianHMM
from statsmodels.tsa.statespace.initialization import Initialization
from statsmodels.tsa.statespace.kalman_smoother import KalmanSmoother

from rheon import polars as rp

TIER = "essential"

HL = 40.0
R = 0.25


def _kalman(span: float | None = None, lag: int | None = None, **kw) -> dict:
    q_val = R * (np.log(2.0) / HL) ** 2
    base = dict(
        targets=["y"],
        features=["x0", "x1"],
        q=[q_val] * 3,
        standardize=False,
        obs_var=R,
        half_life=100.0,
        min_weight=0.0,
        emit_smoothed_se=True,
        max_state_bytes=64 * 1024 * 1024,
    )
    base.update(kw)
    if "coef_half_life" in kw:
        base.pop("q", None)
    if "clock" in kw:
        base.setdefault("gap_cap", 1e9)
    if span is not None:
        base["smooth_span"] = span
    if lag is not None:
        base["smooth_lag"] = lag
    return rp.spec.kalman("k", **base)


def _data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2)) + np.array([0.5, -0.5])
    beta = 1.0 + np.cumsum(0.05 * rng.standard_normal((n, 3)), axis=0)
    y = beta[:, 0] + np.sum(x * beta[:, 1:], axis=1) + 0.5 * rng.standard_normal(n)
    # Gaps of 0.25 to 3 clock units, no two rows at one instant.
    t = np.cumsum(rng.choice([0.25, 0.5, 1.0, 1.0, 2.0, 3.0], n))
    return x, y, t


def _frame(x: np.ndarray, y: np.ndarray, t: np.ndarray, **cols) -> pl.DataFrame:
    return pl.DataFrame({"t": t, "x0": x[:, 0], "x1": x[:, 1], "y": y, **cols})


def _ks(x: np.ndarray, y: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """statsmodels' smoothed states and covariances over the rows given:
    the drift between consecutive rows grows with the square of their gap."""
    n = len(y)
    k = 3
    ks = KalmanSmoother(k_endog=1, k_states=k)
    ks.bind(y[:, None])
    ks["design"] = np.column_stack([np.ones(n), x]).T[None, :, :]
    ks["obs_cov"] = np.full((1, 1, n), R)
    ks["transition"] = np.eye(k)
    ks["selection"] = np.eye(k)
    gaps = np.append(np.diff(t), 0.0)
    q = R * (np.log(2.0) / HL) ** 2
    ks["state_cov"] = np.einsum("ij,t->ijt", np.eye(k), q * gaps)
    init = Initialization(k)
    init.set(None, "known", constant=np.zeros(k), stationary_cov=R * np.eye(k))
    ks.initialization = init
    res = ks.smooth()
    return res.smoothed_state.T, np.moveaxis(res.smoothed_state_cov, 2, 0)


def _fit(spec: dict, frame: pl.DataFrame, chunk: int | None = None) -> pl.DataFrame:
    bank = rp.ModelBank([spec], threads=1)
    if chunk is None:
        return bank.fit_predict(frame).unnest("k")
    parts = [bank.fit_predict(frame.slice(i, chunk)) for i in range(0, frame.height, chunk)]
    return pl.concat(parts).unnest("k")


def _closed(out: pl.DataFrame, target: str = "y") -> list[tuple[int, int, float]]:
    """``(carrier row, element, label)`` of every value written, in the
    order written: oldest observation first."""
    got = []
    for row, labels in enumerate(out[f"smoothed_for_{target}"].to_list()):
        for e, label in enumerate(labels or []):
            if label is not None:
                got.append((row, e, label))
    return got


def _with_obs(
    closed: list[tuple[int, int, float]], obs: list[int], t: np.ndarray
) -> list[tuple[int, int, int]]:
    """Each value paired with the observation it describes: the values come
    in the observations' order, each labelled with its clock."""
    assert len(closed) == len(obs)
    for (_, _, label), o in zip(closed, obs, strict=True):
        assert label == t[o]
    return [(c, e, o) for (c, e, _), o in zip(closed, obs, strict=True)]


@pytest.mark.parametrize("span", [0.5, 2.0, 6.5])
def test_each_value_is_statsmodels_smoother_on_the_prefix_the_clock_selects(span):
    """Each value against statsmodels on the rows with ``p < p(n) + D``,
    written on the first row at ``p >= p(n) + D``. Within 1e-11 of each
    value's size (at least 1), standard errors included. Measured 2026-12-11
    with statsmodels 0.15.0 over about 155 values a span: at worst 1.1e-15."""
    n = 160
    x, y, t = _data(n, 538)
    spec = _kalman(span, clock="t")
    out = _fit(spec, _frame(x, y, t))
    coef = out["smoothed_coef"].to_list()
    se = out["smoothed_se_coef"].to_list()
    want_rows = [r for r in range(n) if np.any(t >= t[r] + span)]
    closed = _with_obs(_closed(out), want_rows, t)
    worst = 0.0
    for carrier, e, obs in closed:
        assert carrier == int(np.argmax(t >= t[obs] + span))
        prefix = int(np.sum(t < t[obs] + span))
        assert prefix == carrier
        m, v = _ks(x[:prefix], y[:prefix], t[:prefix])
        got = np.array(coef[carrier][e], dtype=float)
        worst = max(worst, float(np.max(np.abs(got - m[obs]) / np.maximum(np.abs(m[obs]), 1.0))))
        want_se = np.sqrt(np.diag(v[obs]))
        got_se = np.array(se[carrier][e], dtype=float)
        worst = max(worst, float(np.max(np.abs(got_se - want_se) / np.maximum(want_se, 1.0))))
    assert worst < 1e-11, worst


@pytest.mark.parametrize("d", [1, 2, 5, 12])
def test_on_a_row_clock_span_d_is_lag_d_minus_1_one_row_later(d):
    """With no clock column each row is one unit: the span closes on the
    row after the lag's, holding the same rows, so the values are the
    lag's to the bit (``smooth_lag = 0`` has no counterpart)."""
    x, y, t = _data(120, 5381)
    frame = _frame(x, y, t)
    sp = _fit(_kalman(float(d)), frame)
    lag = _fit(_kalman(lag=d - 1), frame) if d > 1 else None
    closed = _with_obs(_closed(sp), list(range(120 - d)), np.arange(120.0))
    for carrier, e, obs in closed:
        assert carrier == obs + d
        assert len(sp["smoothed_coef"][carrier]) == 1
        if lag is not None:
            assert lag["smoothed_for_y"][carrier - 1] == obs
            assert (
                sp["smoothed_coef"][carrier][e].to_list()
                == lag["smoothed_coef"][carrier - 1].to_list()
            )
            assert (
                sp["smoothed_se_coef"][carrier][e].to_list()
                == lag["smoothed_se_coef"][carrier - 1].to_list()
            )


def test_the_carrier_never_changes_the_value_it_carries():
    """Every row's target moved in turn: no value that row carries moves,
    nor any written before it."""
    n = 90
    x, y, t = _data(n, 5382)
    spec = _kalman(3.0, clock="t")
    base = _fit(spec, _frame(x, y, t))
    for row in (17, 40, 71):
        y2 = y.copy()
        y2[row] += 7.0
        moved = _fit(spec, _frame(x, y2, t))
        assert base["smoothed_coef"][: row + 1].equals(moved["smoothed_coef"][: row + 1])
        assert base["smoothed_for_y"].equals(moved["smoothed_for_y"])
        assert base["pred_y"][: row + 1].equals(moved["pred_y"][: row + 1])


def test_fields_are_lists_on_every_row_and_null_where_none_closed():
    x, y, t = _data(60, 5383)
    out = _fit(_kalman(2.0, clock="t"), _frame(x, y, t))
    assert out.schema["smoothed_coef"] == pl.List(pl.List(pl.Float64))
    assert out.schema["smoothed_for_y"] == pl.List(pl.Float64)
    for c in ("smoothed_coef", "smoothed_se_coef", "smoothed_for_y"):
        assert int((out[c].list.len() == 0).fill_null(False).sum()) == 0
    lens = out["smoothed_coef"].list.len()
    assert lens.equals(out["smoothed_for_y"].list.len())
    # A burst after a long gap closes many spans at once.
    assert int(lens.max()) > 1


@pytest.mark.parametrize("chunk", [1, 7, 64])
def test_chunks_give_the_same_output_to_the_bit(chunk):
    x, y, t = _data(150, 5384)
    w = np.where(np.arange(150) % 9 == 4, 0.0, 1.0)
    frame = _frame(x, y, t, w=w)
    spec = _kalman(2.5, clock="t", weight="w")
    whole = _fit(spec, frame)
    parts = _fit(spec, frame, chunk)
    for c in ("smoothed_coef", "smoothed_se_coef", "smoothed_for_y", "pred_y"):
        assert whole[c].to_list() == parts[c].to_list(), c


def test_a_row_of_weight_zero_is_no_observation_and_carries_nothing():
    """A row of weight 0 is predicted and learns nothing: it opens no span
    and closes none, and the values are those of the stream without it."""
    x, y, t = _data(100, 5385)
    w = np.ones(100)
    zero = [5, 6, 30, 31, 32, 77]
    w[zero] = 0.0
    spec = _kalman(2.0, clock="t", weight="w")
    out = _fit(spec, _frame(x, y, t, w=w))
    keep = w > 0
    alone = _fit(spec, _frame(x[keep], y[keep], t[keep], w=w[keep]))
    for r in zero:
        assert out["smoothed_coef"][r] is None
    assert (
        out.filter(pl.Series(keep))["smoothed_coef"].to_list() == alone["smoothed_coef"].to_list()
    )


def test_save_and_load_inside_an_open_span_continues_to_the_bit():
    x, y, t = _data(140, 5386)
    frame = _frame(x, y, t)
    spec = _kalman(4.0, clock="t")
    whole = _fit(spec, frame)
    for cut in (1, 63, 139):
        a = rp.ModelBank([spec], threads=1)
        first = a.fit_predict(frame.head(cut))
        b = rp.ModelBank.load_bytes(a.save_bytes(), [spec])
        rest = b.fit_predict(frame.slice(cut))
        both = pl.concat([first, rest]).unnest("k")
        assert both["smoothed_coef"].to_list() == whole["smoothed_coef"].to_list(), cut


def test_embargo_holds_the_rows_known_before_the_span_closes():
    """Under ``embargo = E`` a row is learned ``E`` after its clock, so
    observation ``n``'s value holds the rows with ``p + E < p(n) + D``,
    those known before the span closed: statsmodels on that prefix. Measured
    2026-12-11: at worst 8.3e-16 over 136 values."""
    n, e, d = 140, 1.0, 4.0
    x, y, t = _data(n, 5387)
    out = _fit(_kalman(d, clock="t", embargo=e), _frame(x, y, t))
    obs_rows = [r for r in range(n) if np.any(t >= t[r] + d)]
    closed = _closed(out)
    # The last spans close on rows that arrive, not on releases past the end.
    closed = _with_obs(closed, obs_rows[: len(closed)], t)
    assert closed
    worst = 0.0
    for carrier, el, obs in closed:
        prefix = int(np.sum(t + e < t[obs] + d))
        m, _ = _ks(x[:prefix], y[:prefix], t[:prefix])
        got = np.array(out["smoothed_coef"][carrier][el], dtype=float)
        worst = max(worst, float(np.max(np.abs(got - m[obs]) / np.maximum(np.abs(m[obs]), 1.0))))
        # Read before the carrier: no row learned at or after it.
        assert t[carrier] >= t[obs] + d
    assert worst < 1e-11, worst


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"smooth_span": 0.0}, "smooth_span must be a positive"),
        ({"smooth_span": 2.0, "smooth_lag": 3}, "Leave one of them out"),
        ({"smooth_span": 1.0, "embargo": 1.0, "clock": "t"}, "no longer than embargo"),
        ({"smooth_span": 2.0, "covariance_form": "square_root"}, "square_root"),
        ({"smooth_span": 2.0, "max_state_bytes": 100}, "no span could be"),
    ],
)
def test_refusals(kw, match):
    x, y, t = _data(10, 1)
    with pytest.raises(Exception, match=match):
        if "clock" in kw:
            kw["gap_cap"] = 1e9
        _fit(rp.spec.kalman("k", targets=["y"], features=["x0", "x1"], **kw), _frame(x, y, t))


def test_the_ring_past_half_the_cap_warns_and_past_the_cap_refuses():
    """The ring's size is the data's: one observation of 3 coefficients,
    unstandardized and without standard errors, takes 264 bytes with its
    stamp (measured 2026-12-11), so a span holding 60 warns under a cap of
    25,000 bytes and runs, and one holding 120 is refused, naming the span:
    the 95th observation would pass the cap."""
    n = 200
    x, y, _ = _data(n, 5388)
    t = np.arange(n, dtype=float)
    frame = _frame(x, y, t)
    common = dict(clock="t", emit_smoothed_se=False, max_state_bytes=25_000)
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        _fit(_kalman(60.0, **common), frame)
    assert any("past half of max_state_bytes" in str(w.message) for w in got)
    with pytest.raises(Exception, match="smooth_span"):
        _fit(_kalman(120.0, **common), frame)


# ------------------------------------------------------------------ hmm

RIDGE = 1e-6


def _hmm_case(seed: int):
    rng = np.random.default_rng(seed)
    k, d, n = 3, 2, 70
    m0 = np.array([[-2.0, 0.0], [0.0, 1.5], [2.0, -1.0]])
    states = rng.integers(0, k, n)
    x = m0[states] + rng.standard_normal((n, d))
    w = np.where(rng.uniform(size=n) < 0.12, 0.0, 1.0)
    t = np.cumsum(rng.choice([0.0, 0.5, 1.0, 1.0, 2.5], n))
    pi = np.full((k, k), 0.15 / (k - 1))
    np.fill_diagonal(pi, 0.85)
    pi *= rng.uniform(0.8, 1.2, (k, k))
    pi /= pi.sum(axis=1, keepdims=True)
    return x, w, t, m0, pi


def _hmm_fit(x, w, t, m0, pi, chunk: int | None = None, **kw) -> pl.DataFrame:
    k, d = m0.shape
    sp = rp.spec.hmm(
        "h",
        features=[f"x{i}" for i in range(d)],
        n_components=k,
        covariance_type="spherical",
        precision_prior=RIDGE,
        half_life=1e9,
        learn=False,
        means=m0.ravel().tolist(),
        covs=[0.9, 1.1, 1.3],
        transition=pi.ravel().tolist(),
        weight="w",
        clock="t",
        gap_cap=1e9,
        **kw,
    )
    frame = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "w": w, "t": t})
    bank = rp.ModelBank([sp], threads=1)
    if chunk is None:
        return bank.fit_predict(frame)["h"].struct.unnest()
    parts = [bank.fit_predict(frame.slice(i, chunk)) for i in range(0, frame.height, chunk)]
    return pl.concat(parts)["h"].struct.unnest()


@pytest.mark.parametrize("span", [0.5, 3.0])
def test_hmm_each_value_is_hmmlearn_on_the_prefix_the_clock_selects(span):
    """Each row's smoothed state probabilities against hmmlearn's
    ``predict_proba`` over the learned rows with ``p < p(n) + D``. Within
    1e-10. Measured 2026-12-11 with hmmlearn 0.3.3 over 59 values a span: at
    worst 1.8e-14."""
    x, w, t, m0, pi = _hmm_case(5389)
    k = m0.shape[0]
    out = _hmm_fit(x, w, t, m0, pi, smooth_span=span)
    gh = GaussianHMM(n_components=k, covariance_type="spherical", init_params="")
    gh.startprob_ = np.full(k, 1.0 / k) @ pi
    gh.transmat_ = pi
    gh.means_ = m0
    gh.covars_ = np.array([0.9, 1.1, 1.3]) + RIDGE
    kept = np.flatnonzero(w > 0)
    labels = out["smoothed_for"].to_list()
    states = [out[f"smoothed_state{j}"].to_list() for j in range(k)]
    seen = []
    worst = 0.0
    for carrier, labs in enumerate(labels):
        for e, lab in enumerate(labs or []):
            assert w[carrier] > 0
            seen.append((carrier, e, lab))
    closing = [r for r in kept if np.any(t[kept] >= t[r] + span)]
    assert len(seen) == len(closing)
    for (carrier, e, lab), obs in zip(seen, closing, strict=True):
        assert lab == t[obs]
        first = kept[np.argmax(t[kept] >= t[obs] + span)]
        assert carrier == first
        prefix = kept[t[kept] < t[obs] + span]
        want = gh.predict_proba(x[prefix])[list(prefix).index(obs)]
        got = np.array([states[j][carrier][e] for j in range(k)])
        worst = max(worst, float(np.abs(got - want).max()))
    assert worst < 1e-10, worst


@pytest.mark.parametrize("chunk", [1, 7, 64])
def test_hmm_chunks_give_the_same_output_to_the_bit(chunk):
    x, w, t, m0, pi = _hmm_case(5390)
    whole = _hmm_fit(x, w, t, m0, pi, smooth_span=2.0)
    parts = _hmm_fit(x, w, t, m0, pi, chunk, smooth_span=2.0)
    for c in ("smoothed_state0", "smoothed_state2", "smoothed_for"):
        assert whole[c].to_list() == parts[c].to_list(), c


@pytest.mark.parametrize(("d", "e"), [(4, 1), (7, 3)])
def test_under_an_embargo_on_a_unit_clock_span_d_is_lag_d_minus_e_minus_1(d, e):
    """On a unit clock the rows known before ``p(n) + D`` under ``embargo =
    E`` are ``n`` and the ``D - E - 1`` after it, which ``smooth_lag = D - E
    - 1`` reads: the two give each observation the same value, to the bit."""
    n = 120
    x, y, _ = _data(n, 5391)
    t = np.arange(n, dtype=float)
    frame = _frame(x, y, t)
    sp = _fit(_kalman(float(d), clock="t", embargo=float(e)), frame)
    lag = _fit(_kalman(lag=d - e - 1, clock="t", embargo=float(e)), frame)

    def by_label(out: pl.DataFrame) -> dict[float, list[float]]:
        got = {}
        for labels, coefs in zip(
            out["smoothed_for_y"].to_list(), out["smoothed_coef"].to_list(), strict=True
        ):
            for label, coef in zip(labels or [], coefs or [], strict=True):
                if label is not None:
                    got[label] = coef
        return got

    a, b = by_label(sp), by_label(lag)
    assert len(a) > n // 2
    assert all(a[k] == b[k] for k in a), "a value differs"
