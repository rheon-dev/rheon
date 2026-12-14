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


def _ks_discount(
    x: np.ndarray, y: np.ndarray, t: np.ndarray, hl: float = HL
) -> tuple[np.ndarray, np.ndarray]:
    """Exact numpy RTS smoother for multiplicative discount ageing with
    eigen-direction capping at ``p0`` (matching ``coef_half_life = hl`` on a
    temporal clock)."""
    n = len(y)
    k = 3
    p0 = R
    b_filt = np.zeros((n, k))
    p_filt = np.zeros((n, k, k))
    p_pred = np.zeros((n, k, k))
    b = np.zeros(k)
    p = p0 * np.eye(k)
    for i in range(n):
        if i > 0:
            d = float(t[i] - t[i - 1])
            f2 = 2.0 ** (d / hl)
            evals, evecs = np.linalg.eigh(0.5 * (p + p.T))
            lam_new = np.where(evals >= p0, evals, np.minimum(np.maximum(evals, 0.0) * f2, p0))
            p = (evecs * lam_new) @ evecs.T
            p = 0.5 * (p + p.T)
        p_pred[i] = p
        z = np.array([1.0, x[i, 0], x[i, 1]])
        inn_var = float(z @ p @ z) + R
        gain = (p @ z) / inn_var
        b = b + gain * (float(y[i]) - float(z @ b))
        p = p - np.outer(gain, z @ p)
        p = 0.5 * (p + p.T)
        b_filt[i] = b
        p_filt[i] = p
    b_s = b_filt.copy()
    p_s = p_filt.copy()
    for i in range(n - 2, -1, -1):
        gain = np.linalg.solve(p_pred[i + 1], p_filt[i]).T
        b_s[i] = b_filt[i] + gain @ (b_s[i + 1] - b_filt[i])
        p_s[i] = p_filt[i] + gain @ (p_s[i + 1] - p_pred[i + 1]) @ gain.T
    return b_s, p_s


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
    coef = out["smoothed_coef_y"].to_list()
    se = out["smoothed_se_coef_y"].to_list()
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
        assert len(sp["smoothed_coef_y"][carrier]) == 1
        if lag is not None:
            assert lag["smoothed_for_y"][carrier - 1] == obs
            assert (
                sp["smoothed_coef_y"][carrier][e].to_list()
                == lag["smoothed_coef"][carrier - 1].to_list()
            )
            assert (
                sp["smoothed_se_coef_y"][carrier][e].to_list()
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
        assert base["smoothed_coef_y"][: row + 1].equals(moved["smoothed_coef_y"][: row + 1])
        assert base["smoothed_for_y"].equals(moved["smoothed_for_y"])
        assert base["pred_y"][: row + 1].equals(moved["pred_y"][: row + 1])


def test_fields_are_lists_on_every_row_and_null_where_none_closed():
    x, y, t = _data(60, 5383)
    out = _fit(_kalman(2.0, clock="t"), _frame(x, y, t))
    assert out.schema["smoothed_coef_y"] == pl.List(pl.List(pl.Float64))
    assert out.schema["smoothed_for_y"] == pl.List(pl.Float64)
    for c in ("smoothed_coef_y", "smoothed_se_coef_y", "smoothed_for_y"):
        assert int((out[c].list.len() == 0).fill_null(False).sum()) == 0
    lens = out["smoothed_coef_y"].list.len()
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
    for c in ("smoothed_coef_y", "smoothed_se_coef_y", "smoothed_for_y", "pred_y"):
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
        assert out["smoothed_coef_y"][r] is None
    assert (
        out.filter(pl.Series(keep))["smoothed_coef_y"].to_list()
        == alone["smoothed_coef_y"].to_list()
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
        assert both["smoothed_coef_y"].to_list() == whole["smoothed_coef_y"].to_list(), cut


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
        got = np.array(out["smoothed_coef_y"][carrier][el], dtype=float)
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
        col = "smoothed_coef_y" if "smoothed_coef_y" in out.columns else "smoothed_coef"
        got = {}
        for labels, coefs in zip(out["smoothed_for_y"].to_list(), out[col].to_list(), strict=True):
            for label, coef in zip(labels or [], coefs or [], strict=True):
                if label is not None:
                    got[label] = coef
        return got

    a, b = by_label(sp), by_label(lag)
    assert len(a) > n // 2
    assert all(a[k] == b[k] for k in a), "a value differs"


# ------------------------------------------------------------------ SSP-01


@pytest.mark.parametrize("break_kind", ["gap", "session"])
@pytest.mark.parametrize("n_zero", [1, 4])
def test_ssp01_hmm_weight_zero_past_break_does_not_double_write(break_kind, n_zero):
    """Weight-0 rows right after a capped gap or session change leave the
    open smoother ring untouched and emit null; each ``smoothed_for`` stamp
    appears exactly once across the stream, matching hmmlearn on each prefix,
    and is chunk-invariant across chunk sizes 1, 7 and whole."""
    rng = np.random.default_rng(7101)
    k, d, n = 3, 2, 70
    m0 = np.array([[-2.0, 0.0], [0.0, 1.5], [2.0, -1.0]])
    states = rng.integers(0, k, n)
    x = m0[states] + rng.standard_normal((n, d))
    pi = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    t = np.arange(n, dtype=float)
    w = np.ones(n)
    sess = np.zeros(n, dtype=np.int64)
    break_at = 30
    zero_rows = list(range(break_at, break_at + n_zero))
    w[zero_rows] = 0.0
    if break_kind == "gap":
        t[break_at:] += 50.0  # past gap_cap = 10.0
        extra_spec = {"gap_cap": 10.0}
        extra_cols: dict[str, object] = {}
    else:
        sess[break_at:] = 1
        extra_spec = {"gap_cap": 100.0, "session": "sess", "session_gap": 2.0}
        extra_cols = {"sess": sess}

    span = 5.0
    sp = rp.spec.hmm(
        "h",
        features=["x0", "x1"],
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
        smooth_span=span,
        **extra_spec,
    )
    frame = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "w": w, "t": t, **extra_cols})
    whole = rp.ModelBank([sp], threads=1).fit_predict(frame)["h"].struct.unnest()

    # Weight-0 rows carry no smoothed values.
    for r in zero_rows:
        assert whole["smoothed_for"][r] is None
        for j in range(k):
            assert whole[f"smoothed_state{j}"][r] is None

    # Every smoothed_for stamp appears at most once; pre-break rows 0..29 all appear once.
    emitted: list[tuple[int, int, float]] = []
    for r, labs in enumerate(whole["smoothed_for"].to_list()):
        for e, lab in enumerate(labs or []):
            emitted.append((r, e, lab))
    stamps = [lab for _, _, lab in emitted]
    assert len(stamps) == len(set(stamps)), f"duplicate smoothed_for stamps: {stamps}"
    # Rows 25..29 close on the first positive-weight row after the break (row break_at + n_zero).
    post_row = break_at + n_zero
    closed_at_post = [lab for r, _, lab in emitted if r == post_row]
    assert closed_at_post == [float(i) for i in range(break_at - 5, break_at)]

    # Oracle: hmmlearn on the pre-break prefix 0..29 for rows 25..29.
    gh = GaussianHMM(n_components=k, covariance_type="spherical", init_params="")
    gh.startprob_ = np.full(k, 1.0 / k) @ pi
    gh.transmat_ = pi
    gh.means_ = m0
    gh.covars_ = np.array([0.9, 1.1, 1.3]) + RIDGE
    want_pre = gh.predict_proba(x[:break_at])
    for e, obs in enumerate(range(break_at - 5, break_at)):
        got = np.array([whole[f"smoothed_state{j}"][post_row][e] for j in range(k)])
        assert np.max(np.abs(got - want_pre[obs])) < 1e-10

    # Control: removing weight-0 rows produces the same positive-weight smoothed rows.
    keep = w > 0
    alone = (
        rp.ModelBank([sp], threads=1)
        .fit_predict(frame.filter(pl.Series(keep)))["h"]
        .struct.unnest()
    )
    for c in ("smoothed_for", "smoothed_state0", "smoothed_state1", "smoothed_state2"):
        assert whole.filter(pl.Series(keep))[c].to_list() == alone[c].to_list(), c

    # Chunk invariance: chunks 1 and 7 match whole to the bit.
    for chunk in (1, 7):
        bank = rp.ModelBank([sp], threads=1)
        parts = [bank.fit_predict(frame.slice(i, chunk)) for i in range(0, frame.height, chunk)]
        chunked = pl.concat(parts)["h"].struct.unnest()
        for c in ("smoothed_for", "smoothed_state0", "smoothed_state1", "smoothed_state2"):
            assert chunked[c].to_list() == whole[c].to_list(), (chunk, c)


def test_ssp01_controls_no_break_and_kalman():
    """Controls: hmm without break (with weight 0) and without weight 0 (with
    break), plus kalman with weight 0 after a capped gap and session change."""
    rng = np.random.default_rng(7102)
    k, d, n = 3, 2, 60
    m0 = np.array([[-2.0, 0.0], [0.0, 1.5], [2.0, -1.0]])
    x = m0[rng.integers(0, k, n)] + rng.standard_normal((n, d))
    pi = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    t = np.arange(n, dtype=float)
    w = np.ones(n)
    w[[20, 21, 22, 23]] = 0.0
    sp_no_break = rp.spec.hmm(
        "h",
        features=["x0", "x1"],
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
        gap_cap=10.0,
        smooth_span=5.0,
    )
    f_no_break = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "w": w, "t": t})
    out_nb = rp.ModelBank([sp_no_break], threads=1).fit_predict(f_no_break)["h"].struct.unnest()
    for r in (20, 21, 22, 23):
        assert out_nb["smoothed_for"][r] is None
    stamps_nb = [lab for labs in out_nb["smoothed_for"].to_list() for lab in (labs or [])]
    assert len(stamps_nb) == len(set(stamps_nb))

    # Kalman control with 4 weight-0 rows right after a capped gap and session change.
    xk, yk, _ = _data(60, 7103)
    tk = np.arange(60, dtype=float)
    tk[25:] += 50.0
    sess = np.zeros(60, dtype=np.int64)
    sess[40:] = 1
    wk = np.ones(60)
    wk[[25, 26, 27, 28, 40, 41, 42, 43]] = 0.0
    sp_k = _kalman(5.0, clock="t", gap_cap=10.0, weight="w", session="sess", session_gap=2.0)
    fk = _frame(xk, yk, tk, w=wk, sess=sess)
    out_k = _fit(sp_k, fk)
    for r in (25, 26, 27, 28, 40, 41, 42, 43):
        assert out_k["smoothed_for_y"][r] is None
    stamps_k = [lab for labs in out_k["smoothed_for_y"].to_list() for lab in (labs or [])]
    assert len(stamps_k) == len(set(stamps_k))
    keep = wk > 0
    alone_k = _fit(sp_k, fk.filter(pl.Series(keep)))
    assert (
        out_k.filter(pl.Series(keep))["smoothed_for_y"].to_list()
        == alone_k["smoothed_for_y"].to_list()
    )


# ------------------------------------------------------------------ SSP-03


@pytest.mark.parametrize("reset_kind", ["session", "step_back"])
def test_ssp03_reset_closes_open_observations_on_resetting_row(reset_kind):
    """Session reset and step-back reset close open smooth_span observations
    (55..59) and write each once on the resetting row (row 60), for both
    kalman and hmm, matching statsmodels / hmmlearn on rows 0..59, with chunk
    invariance and strict out-of-sample behaviour."""
    n, cut, span = 120, 60, 5.0
    x, y, _ = _data(n, 7301)
    t = np.arange(n, dtype=float)
    sess = np.zeros(n, dtype=np.int64)
    if reset_kind == "session":
        sess[cut:] = 1
        k_extra = dict(clock="t", gap_cap=1e9, session="sess", session_gap="reset")
        h_extra = dict(clock="t", gap_cap=1e9, session="sess", session_gap="reset")
        cols: dict[str, object] = {"sess": sess}
    else:
        t[cut:] = np.arange(n - cut, dtype=float)
        k_extra = dict(clock="t", gap_cap=1e9, on_step_back="error", restart_after_step_back=10.0)
        h_extra = dict(clock="t", gap_cap=1e9, on_step_back="error", restart_after_step_back=10.0)
        cols = {}

    # --- kalman ---
    sp_k = _kalman(span, **k_extra)
    fk = _frame(x, y, t, **cols)
    out_k = _fit(sp_k, fk)
    assert out_k["smoothed_for_y"][cut].to_list() == [float(i) for i in range(cut - 5, cut)]
    # Observations 0..59 each written once in rows 0..60.
    pre_labels = [
        lab for labs in out_k["smoothed_for_y"][: cut + 1].to_list() for lab in (labs or [])
    ]
    assert pre_labels == [float(i) for i in range(cut)]
    # Oracle: statsmodels KalmanSmoother on rows 0..59.
    m_or, v_or = _ks(x[:cut], y[:cut], t[:cut])
    coef_col = "smoothed_coef_y" if "smoothed_coef_y" in out_k.columns else "smoothed_coef"
    se_col = "smoothed_se_coef_y" if "smoothed_se_coef_y" in out_k.columns else "smoothed_se_coef"
    for e, obs in enumerate(range(cut - 5, cut)):
        got_c = np.array(out_k[coef_col][cut][e], dtype=float)
        got_se = np.array(out_k[se_col][cut][e], dtype=float)
        want_se = np.sqrt(np.diag(v_or[obs]))
        assert np.max(np.abs(got_c - m_or[obs]) / np.maximum(np.abs(m_or[obs]), 1.0)) < 1e-11
        assert np.max(np.abs(got_se - want_se) / np.maximum(want_se, 1.0)) < 1e-11
    # Out-of-sample: changing y[cut] does not move row cut's smoothed values.
    y2 = y.copy()
    y2[cut] += 25.0
    out_k2 = _fit(sp_k, _frame(x, y2, t, **cols))
    assert out_k[coef_col][: cut + 1].equals(out_k2[coef_col][: cut + 1])
    assert out_k[se_col][: cut + 1].equals(out_k2[se_col][: cut + 1])
    # Chunk invariance: chunks 1 and 7.
    for chunk in (1, 7):
        part = _fit(sp_k, fk, chunk)
        for c in (coef_col, se_col, "smoothed_for_y"):
            assert part[c].to_list() == out_k[c].to_list(), (reset_kind, chunk, c)

    # --- hmm ---
    rng = np.random.default_rng(7302)
    k = 3
    m0 = np.array([[-2.0, 0.0], [0.0, 1.5], [2.0, -1.0]])
    xh = m0[rng.integers(0, k, n)] + rng.standard_normal((n, 2))
    pi = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    sp_h = rp.spec.hmm(
        "h",
        features=["x0", "x1"],
        n_components=k,
        covariance_type="spherical",
        precision_prior=RIDGE,
        half_life=1e9,
        learn=False,
        means=m0.ravel().tolist(),
        covs=[0.9, 1.1, 1.3],
        transition=pi.ravel().tolist(),
        smooth_span=span,
        **h_extra,
    )
    fh = pl.DataFrame({"x0": xh[:, 0], "x1": xh[:, 1], "t": t, **cols})
    out_h = rp.ModelBank([sp_h], threads=1).fit_predict(fh)["h"].struct.unnest()
    assert out_h["smoothed_for"][cut].to_list() == [float(i) for i in range(cut - 5, cut)]
    pre_h = [lab for labs in out_h["smoothed_for"][: cut + 1].to_list() for lab in (labs or [])]
    assert pre_h == [float(i) for i in range(cut)]
    gh = GaussianHMM(n_components=k, covariance_type="spherical", init_params="")
    gh.startprob_ = np.full(k, 1.0 / k) @ pi
    gh.transmat_ = pi
    gh.means_ = m0
    gh.covars_ = np.array([0.9, 1.1, 1.3]) + RIDGE
    want_h = gh.predict_proba(xh[:cut])
    for e, obs in enumerate(range(cut - 5, cut)):
        got = np.array([out_h[f"smoothed_state{j}"][cut][e] for j in range(k)])
        assert np.max(np.abs(got - want_h[obs])) < 1e-10
    # Out-of-sample: perturbing xh[cut] leaves row cut's smoothed states bit-identical.
    xh2 = xh.copy()
    xh2[cut] += 50.0
    out_h2 = (
        rp.ModelBank([sp_h], threads=1)
        .fit_predict(pl.DataFrame({"x0": xh2[:, 0], "x1": xh2[:, 1], "t": t, **cols}))["h"]
        .struct.unnest()
    )
    for j in range(k):
        assert out_h[f"smoothed_state{j}"][: cut + 1].equals(
            out_h2[f"smoothed_state{j}"][: cut + 1]
        )
    for chunk in (1, 7):
        bank = rp.ModelBank([sp_h], threads=1)
        parts = [bank.fit_predict(fh.slice(i, chunk)) for i in range(0, fh.height, chunk)]
        part_h = pl.concat(parts)["h"].struct.unnest()
        for c in ("smoothed_for", "smoothed_state0", "smoothed_state1", "smoothed_state2"):
            assert part_h[c].to_list() == out_h[c].to_list(), (reset_kind, chunk, c)


def test_ssp03_drift_reset_closes_open_observations_out_of_sample():
    """Drift reset closes every open smooth_span observation of the old model
    and writes them on the first positive-weight row after the reset, without
    breaking pre-target out-of-sample guarantees or chunk invariance."""
    n, span = 120, 5.0
    x, y, _ = _data(n, 7303)
    # Inject a sharp mean shift at row 60 so Page-Hinkley drift fires cleanly.
    y[60:] += 40.0
    t = np.arange(n, dtype=float)
    sp = _kalman(
        span,
        clock="t",
        emit_drift=True,
        drift_action="reset",
        drift_delta=0.5,
        drift_threshold=8.0,
    )
    frame = _frame(x, y, t)
    out = _fit(sp, frame)
    fired = [i for i, d in enumerate(out["drift_y"].to_list()) if d]
    assert fired, "drift did not fire in test setup"
    f0 = fired[0]
    assert 50 <= f0 < 90
    coef_col = "smoothed_coef_y" if "smoothed_coef_y" in out.columns else "smoothed_coef"
    se_col = "smoothed_se_coef_y" if "smoothed_se_coef_y" in out.columns else "smoothed_se_coef"

    # Every observation 0..=f0 was written once by row f0 + 1 (none discarded by the reset).
    written_up_to = [
        lab for labs in out["smoothed_for_y"][: f0 + 2].to_list() for lab in (labs or [])
    ]
    assert written_up_to == [float(i) for i in range(f0 + 1)]
    # The open observations (f0 - 4 ..= f0) land on row f0 + 1, matching statsmodels on 0..=f0.
    assert out["smoothed_for_y"][f0 + 1].to_list() == [float(i) for i in range(f0 - 4, f0 + 1)]
    m_or, v_or = _ks(x[: f0 + 1], y[: f0 + 1], t[: f0 + 1])
    for e, obs in enumerate(range(f0 - 4, f0 + 1)):
        got_c = np.array(out[coef_col][f0 + 1][e], dtype=float)
        got_se = np.array(out[se_col][f0 + 1][e], dtype=float)
        want_se = np.sqrt(np.diag(v_or[obs]))
        assert np.max(np.abs(got_c - m_or[obs]) / np.maximum(np.abs(m_or[obs]), 1.0)) < 1e-11
        assert np.max(np.abs(got_se - want_se) / np.maximum(want_se, 1.0)) < 1e-11

    # Out-of-sample / pre-target: changing y[f0] does not move row f0's smoothed_coef,
    # and changing y[f0 + 1] does not move row f0 + 1's smoothed_coef.
    y_alt = y.copy()
    y_alt[f0 + 1] += 100.0
    out_alt = _fit(sp, _frame(x, y_alt, t))
    assert out[coef_col][: f0 + 2].equals(out_alt[coef_col][: f0 + 2])

    # Chunk invariance (including chunk=1 across the drift reset boundary).
    for chunk in (1, 7):
        part = _fit(sp, frame, chunk)
        for c in (coef_col, se_col, "smoothed_for_y"):
            assert part[c].to_list() == out[c].to_list(), (chunk, c)

    # Coupled multi-instance grid (half_life list) with drift_action="reset":
    # both instances close and carry their open observations across the reset.
    sp_grid = _kalman(
        span,
        clock="t",
        half_life=[20.0, 100.0],
        emit_drift=True,
        drift_action="reset",
        drift_delta=0.5,
        drift_threshold=8.0,
    )
    out_g = _fit(sp_grid, frame)
    fired_g = [
        i
        for i, (d0, d1) in enumerate(
            zip(out_g["drift_y@h20"].to_list(), out_g["drift_y@h100"].to_list(), strict=True)
        )
        if d0 or d1
    ]
    assert fired_g
    fg = fired_g[0]
    for suf in ("@h20", "@h100"):
        seen_g = [
            lab
            for labs in out_g[f"smoothed_for_y{suf}"][: fg + 2].to_list()
            for lab in (labs or [])
        ]
        assert seen_g == [float(i) for i in range(fg + 1)], suf
        assert out_g[f"smoothed_for_y{suf}"][fg + 1].to_list() == [
            float(i) for i in range(fg - 4, fg + 1)
        ]


def test_ssp03_weight_zero_on_session_reset_defers_close_to_real_resetting_row():
    """Hard rule 9 + SSP-01 + SSP-03: a weight-0 row carrying a new session
    under ``session_gap="reset"`` scores against a fresh model without
    mutating or double-writing the real ring; the subsequent positive-weight
    row in the new session triggers the real reset and writes 55..59 once."""
    n, cut, span = 90, 60, 5.0
    x, y, _ = _data(n, 7305)
    t = np.arange(n, dtype=float)
    sess = np.zeros(n, dtype=np.int64)
    sess[cut:] = 1
    w = np.ones(n)
    w[cut] = 0.0
    w[cut + 1] = 0.0

    sp_k = _kalman(span, clock="t", gap_cap=1e9, session="sess", session_gap="reset", weight="w")
    fk = _frame(x, y, t, sess=sess, w=w)
    out_k = _fit(sp_k, fk)
    assert out_k["smoothed_for_y"][cut] is None
    assert out_k["smoothed_for_y"][cut + 1] is None
    assert out_k["smoothed_for_y"][cut + 2].to_list() == [float(i) for i in range(cut - 5, cut)]
    all_k = [lab for labs in out_k["smoothed_for_y"][: cut + 3].to_list() for lab in (labs or [])]
    assert all_k == [float(i) for i in range(cut)]

    # Same for hmm.
    rng = np.random.default_rng(7306)
    k = 3
    m0 = np.array([[-2.0, 0.0], [0.0, 1.5], [2.0, -1.0]])
    xh = m0[rng.integers(0, k, n)] + rng.standard_normal((n, 2))
    pi = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    sp_h = rp.spec.hmm(
        "h",
        features=["x0", "x1"],
        n_components=k,
        covariance_type="spherical",
        precision_prior=RIDGE,
        half_life=1e9,
        learn=False,
        means=m0.ravel().tolist(),
        covs=[0.9, 1.1, 1.3],
        transition=pi.ravel().tolist(),
        clock="t",
        gap_cap=1e9,
        session="sess",
        session_gap="reset",
        weight="w",
        smooth_span=span,
    )
    fh = pl.DataFrame({"x0": xh[:, 0], "x1": xh[:, 1], "t": t, "sess": sess, "w": w})
    out_h = rp.ModelBank([sp_h], threads=1).fit_predict(fh)["h"].struct.unnest()
    assert out_h["smoothed_for"][cut] is None
    assert out_h["smoothed_for"][cut + 1] is None
    assert out_h["smoothed_for"][cut + 2].to_list() == [float(i) for i in range(cut - 5, cut)]
    all_h = [lab for labs in out_h["smoothed_for"][: cut + 3].to_list() for lab in (labs or [])]
    assert all_h == [float(i) for i in range(cut)]


# ------------------------------------------------------------------ SSP-04


@pytest.mark.parametrize(
    ("span_s", "emb_s", "diff_ms"),
    [
        ("1100ms", "200ms", 900),
        ("900ms", "300ms", 600),
        ("1200ms", "200ms", 1000),
    ],
)
def test_ssp04_temporal_embargo_exact_tie_excluded(span_s, emb_s, diff_ms):
    """On a 100 ms Datetime grid with ``(D, E)`` of (1.1s, 0.2s), (0.9s, 0.3s),
    (1.2s, 0.2s), the exact tie row at ``t[n] + D - E`` (known at ``t[n] + D``,
    not before) is excluded for both kalman and hmm."""
    n = 30
    x, y, _ = _data(n, 7401)
    # 100 ms Datetime("ns") grid.
    t_ns = np.arange(n, dtype=np.int64) * 100_000_000
    t_s = t_ns / 1e9
    t_series = pl.Series("t", t_ns).cast(pl.Datetime("ns"))
    step_rows = diff_ms // 100  # tie row for obs n is n + step_rows

    # --- kalman ---
    sp_k = _kalman(
        span_s,
        clock="t",
        gap_cap="1h",
        embargo=emb_s,
        half_life="100s",
        coef_half_life="40s",
    )
    fk = pl.DataFrame({"t": t_series, "x0": x[:, 0], "x1": x[:, 1], "y": y})
    out_k = _fit(sp_k, fk)
    coef_col = "smoothed_coef_y" if "smoothed_coef_y" in out_k.columns else "smoothed_coef"
    # Check obs 0..5: each must use strictly rows < obs + step_rows (excluding tie row).
    by_obs = {}
    for labs, coefs in zip(
        out_k["smoothed_for_y"].to_list(), out_k[coef_col].to_list(), strict=True
    ):
        for lab, c in zip(labs or [], coefs or [], strict=True):
            if lab is not None:
                by_obs[lab] = np.array(c, dtype=float)
    t_py = t_series.to_list()
    for obs in range(5):
        got = by_obs[t_py[obs]]
        m_excl, _ = _ks_discount(x[: obs + step_rows], y[: obs + step_rows], t_s[: obs + step_rows])
        m_incl, _ = _ks_discount(
            x[: obs + step_rows + 1], y[: obs + step_rows + 1], t_s[: obs + step_rows + 1]
        )
        err_excl = float(np.max(np.abs(got - m_excl[obs])))
        err_incl = float(np.max(np.abs(got - m_incl[obs])))
        assert err_excl < 1e-11, (span_s, emb_s, obs, err_excl, err_incl)
        assert err_incl > 1e-5, "tie row did not separate excluded vs included oracles"

    # --- hmm ---
    rng = np.random.default_rng(7402)
    k = 3
    # Persistent transitions and overlapping clusters so the row at lag 6..10
    # visibly moves observation obs's backward posterior.
    m0 = np.array([[-0.5, 0.0], [0.0, 0.5], [0.5, -0.5]])
    xh = m0[rng.integers(0, k, n)] + 0.9 * rng.standard_normal((n, 2))
    pi = np.array([[0.94, 0.03, 0.03], [0.03, 0.94, 0.03], [0.03, 0.03, 0.94]])
    sp_h = rp.spec.hmm(
        "h",
        features=["x0", "x1"],
        n_components=k,
        covariance_type="spherical",
        precision_prior=RIDGE,
        half_life="1000s",
        learn=False,
        means=m0.ravel().tolist(),
        covs=[0.9, 1.1, 1.3],
        transition=pi.ravel().tolist(),
        clock="t",
        gap_cap="1h",
        embargo=emb_s,
        smooth_span=span_s,
    )
    fh = pl.DataFrame({"t": t_series, "x0": xh[:, 0], "x1": xh[:, 1]})
    out_h = rp.ModelBank([sp_h], threads=1).fit_predict(fh)["h"].struct.unnest()
    h_by_obs = {}
    for r, labs in enumerate(out_h["smoothed_for"].to_list()):
        for e, lab in enumerate(labs or []):
            h_by_obs[lab] = np.array([out_h[f"smoothed_state{j}"][r][e] for j in range(k)])
    gh = GaussianHMM(n_components=k, covariance_type="spherical", init_params="")
    gh.startprob_ = np.full(k, 1.0 / k) @ pi
    gh.transmat_ = pi
    gh.means_ = m0
    gh.covars_ = np.array([0.9, 1.1, 1.3]) + RIDGE
    for obs in range(5):
        got = h_by_obs[t_py[obs]]
        want_excl = gh.predict_proba(xh[: obs + step_rows])[obs]
        want_incl = gh.predict_proba(xh[: obs + step_rows + 1])[obs]
        assert float(np.max(np.abs(got - want_excl))) < 1e-10
        assert float(np.max(np.abs(got - want_incl))) > 1e-6


@pytest.mark.parametrize("delta_ns", [-1, 0, 1])
def test_ssp04_one_nanosecond_either_side_of_tie(delta_ns):
    """1 ns before the tie is included; exact tie and 1 ns after are excluded,
    for both kalman and hmm on ``(D, E) = (1100ms, 200ms)``."""
    # Row 0 at 0 ns, row 1 at 400ms, row 2 at 900ms + delta_ns, row 3 at 1500ms.
    # D = 1100ms, E = 200ms -> D - E = 900_000_000 ns.
    t_ns = np.array([0, 400_000_000, 900_000_000 + delta_ns, 1_500_000_000], dtype=np.int64)
    t_s = t_ns / 1e9
    t_series = pl.Series("t", t_ns).cast(pl.Datetime("ns"))
    x = np.array([[0.5, -0.3], [1.2, 0.8], [-1.5, 1.1], [0.2, -0.9]])
    y = np.array([1.0, 2.5, 12.0, 0.5])  # row 2 has a huge target to clearly separate inclusion

    sp_k = _kalman(
        "1100ms",
        clock="t",
        gap_cap="1h",
        embargo="200ms",
        half_life="100s",
        coef_half_life="40s",
    )
    out_k = _fit(sp_k, pl.DataFrame({"t": t_series, "x0": x[:, 0], "x1": x[:, 1], "y": y}))
    coef_col = "smoothed_coef_y" if "smoothed_coef_y" in out_k.columns else "smoothed_coef"
    # Extract obs 0's smoothed coef.
    got_k = None
    for labs, coefs in zip(
        out_k["smoothed_for_y"].to_list(), out_k[coef_col].to_list(), strict=True
    ):
        for lab, c in zip(labs or [], coefs or [], strict=True):
            if lab == t_series[0]:
                got_k = np.array(c, dtype=float)
    assert got_k is not None
    prefix = 3 if delta_ns < 0 else 2
    want_k, _ = _ks_discount(x[:prefix], y[:prefix], t_s[:prefix])
    other_k, _ = _ks_discount(
        x[: (2 if delta_ns < 0 else 3)],
        y[: (2 if delta_ns < 0 else 3)],
        t_s[: (2 if delta_ns < 0 else 3)],
    )
    assert float(np.max(np.abs(got_k - want_k[0]))) < 1e-11
    assert float(np.max(np.abs(got_k - other_k[0]))) > 1e-2

    # --- hmm ---
    k = 3
    m0 = np.array([[-2.0, 0.0], [0.0, 1.5], [2.0, -1.0]])
    pi = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    xh = np.array([[-0.5, 0.2], [0.1, 0.4], [3.5, -2.5], [0.0, 0.0]])
    sp_h = rp.spec.hmm(
        "h",
        features=["x0", "x1"],
        n_components=k,
        covariance_type="spherical",
        precision_prior=RIDGE,
        half_life="1000s",
        learn=False,
        means=m0.ravel().tolist(),
        covs=[0.9, 1.1, 1.3],
        transition=pi.ravel().tolist(),
        clock="t",
        gap_cap="1h",
        embargo="200ms",
        smooth_span="1100ms",
    )
    out_h = (
        rp.ModelBank([sp_h], threads=1)
        .fit_predict(pl.DataFrame({"t": t_series, "x0": xh[:, 0], "x1": xh[:, 1]}))["h"]
        .struct.unnest()
    )
    got_h = None
    for r, labs in enumerate(out_h["smoothed_for"].to_list()):
        for e, lab in enumerate(labs or []):
            if lab == t_series[0]:
                got_h = np.array([out_h[f"smoothed_state{j}"][r][e] for j in range(k)])
    assert got_h is not None
    gh = GaussianHMM(n_components=k, covariance_type="spherical", init_params="")
    gh.startprob_ = np.full(k, 1.0 / k) @ pi
    gh.transmat_ = pi
    gh.means_ = m0
    gh.covars_ = np.array([0.9, 1.1, 1.3]) + RIDGE
    want_h = gh.predict_proba(xh[:prefix])[0]
    other_h = gh.predict_proba(xh[: (2 if delta_ns < 0 else 3)])[0]
    assert float(np.max(np.abs(got_h - want_h))) < 1e-10
    assert float(np.max(np.abs(got_h - other_h))) > 1e-3


# ------------------------------------------------------------------ SSP-07


@pytest.mark.parametrize("m", [1, 2, 8])
def test_ssp07_multi_target_per_target_fields_no_null_padding(m):
    """Under smooth_span, each target gets its own smoothed_coef_<t>,
    smoothed_se_coef_<t>, and smoothed_for_<t> fields with inner lists of
    exact length k (zero padding nulls), matching the single-target equivalent."""
    rng = np.random.default_rng(7700 + m)
    n, k_feat = 80, 2
    k_total = k_feat + 1
    x = rng.standard_normal((n, k_feat))
    t = np.cumsum(rng.choice([0.5, 1.0, 2.0, 3.0], n))
    names = [f"y{j}" for j in range(m)]
    cols: dict[str, object] = {"t": t, "x0": x[:, 0], "x1": x[:, 1]}
    for j, nm in enumerate(names):
        y = (
            (j + 1)
            + (0.5 * j - 1.0) * x[:, 0]
            + (0.3 * j + 0.4) * x[:, 1]
            + 0.3 * rng.standard_normal(n)
        )
        # Stagger nulls across targets so targets close on different rows.
        vals = [None if (i % (7 + j) == j) else float(v) for i, v in enumerate(y)]
        cols[nm] = vals
    frame = pl.DataFrame(cols)

    sp = _kalman(3.0, targets=names, clock="t")
    idx = rp.spec.output_index(sp)
    fields = set(idx["field"].to_list())
    assert "smoothed_coef" not in fields
    assert "smoothed_se_coef" not in fields
    for nm in names:
        assert f"smoothed_coef_{nm}" in fields
        assert f"smoothed_se_coef_{nm}" in fields
        assert f"smoothed_for_{nm}" in fields

    out = _fit(sp, frame)
    for nm in names:
        c_col = out[f"smoothed_coef_{nm}"].to_list()
        se_col = out[f"smoothed_se_coef_{nm}"].to_list()
        f_col = out[f"smoothed_for_{nm}"].to_list()
        single = _fit(_kalman(3.0, targets=[nm], clock="t"), frame)
        assert c_col == single[f"smoothed_coef_{nm}"].to_list()
        assert se_col == single[f"smoothed_se_coef_{nm}"].to_list()
        assert f_col == single[f"smoothed_for_{nm}"].to_list()
        for cs, ses, fs in zip(c_col, se_col, f_col, strict=True):
            if fs is None:
                assert cs is None and ses is None
            else:
                assert len(cs) == len(fs) == len(ses)
                assert all(lab is not None for lab in fs)
                for inner_c, inner_se in zip(cs, ses, strict=True):
                    assert len(inner_c) == k_total
                    assert len(inner_se) == k_total
                    assert all(v is not None for v in inner_c)
                    assert all(v is not None for v in inner_se)

    # Save / load and last_row round-trip with multi-target smooth_span.
    bank = rp.ModelBank([sp], threads=1)
    first = bank.fit_predict(frame.head(40))
    resumed = rp.ModelBank.load_bytes(bank.save_bytes(), [sp])
    rest = resumed.fit_predict(frame.slice(40))
    both = pl.concat([first, rest]).unnest("k")
    for nm in names:
        assert both[f"smoothed_coef_{nm}"].to_list() == out[f"smoothed_coef_{nm}"].to_list()
        assert both[f"smoothed_se_coef_{nm}"].to_list() == out[f"smoothed_se_coef_{nm}"].to_list()
        assert both[f"smoothed_for_{nm}"].to_list() == out[f"smoothed_for_{nm}"].to_list()
    last = bank.last_row("k")
    assert f"smoothed_coef_{names[0]}" in last.columns

    # share_p=True also emits per-target k-wide lists with zero padding nulls.
    if m == 2:
        sp_shared = _kalman(3.0, targets=names, clock="t", share_p=True)
        out_sh = _fit(sp_shared, frame)
        for nm in names:
            for cs, fs in zip(
                out_sh[f"smoothed_coef_{nm}"].to_list(),
                out_sh[f"smoothed_for_{nm}"].to_list(),
                strict=True,
            ):
                if fs is None:
                    assert cs is None
                else:
                    assert len(cs) == len(fs)
                    assert all(len(inner) == k_total for inner in cs)


# ------------------------------------------------------------------ SSP-09


def test_ssp09_withheld_smoothed_tail_se_is_null_not_zero():
    """Item 5: withheld observations in smoothed_tail emit null SEs, not 0.0."""
    x, y, t = _data(30, 7901)
    frame = _frame(x, y, t)
    for kw in ({"smooth_lag": 4}, {"smooth_span": 5.0}):
        sp = _kalman(clock="t", min_weight=50.0, **kw)
        bank = rp.ModelBank([sp], threads=1)
        bank.fit(frame)
        tail = bank.smoothed_tail("k")
        assert tail.height > 0
        assert all(r == "below_min_weight" for r in tail["withheld_reason"].to_list())
        for coefs, ses in zip(
            tail["smoothed_coef"].to_list(), tail["smoothed_se_coef"].to_list(), strict=True
        ):
            assert all(v is None for v in coefs)
            assert all(v is None for v in ses), f"expected null SEs, got {ses}"


def test_ssp09_sub_resolution_smooth_span_refused():
    """Item 3: a smooth_span finer than the temporal clock's unit is refused
    with gap_cap's reason, while one equal to the clock's unit is accepted."""
    t_us = pl.Series("t", [0, 1_000, 2_000, 3_000], dtype=pl.Datetime("us"))
    frame = pl.DataFrame(
        {
            "t": t_us,
            "x0": [1.0, 2.0, 3.0, 4.0],
            "x1": [0.5, -0.5, 1.0, -1.0],
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    sp_bad_k = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap="1s",
        half_life="10s",
        coef_half_life="10s",
        smooth_span="1ns",
    )
    with pytest.raises(Exception, match="smooth_span is 1ns, less than a microsecond"):
        rp.ModelBank([sp_bad_k], threads=1).fit_predict(frame)

    sp_bad_h = rp.spec.hmm(
        "h",
        features=["x0", "x1"],
        n_components=2,
        precision_prior=0.1,
        clock="t",
        gap_cap="1s",
        half_life="10s",
        smooth_span="1ns",
        warm_rows=2,
    )
    with pytest.raises(Exception, match="smooth_span is 1ns, less than a microsecond"):
        rp.ModelBank([sp_bad_h], threads=1).fit_predict(frame)

    # Exact unit match ("1us" on Datetime("us")) is accepted for both kalman and hmm.
    sp_ok_k = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap="1s",
        half_life="10s",
        coef_half_life="10s",
        smooth_span="1us",
    )
    rp.ModelBank([sp_ok_k], threads=1).fit_predict(frame)
    sp_ok_h = rp.spec.hmm(
        "h",
        features=["x0", "x1"],
        n_components=2,
        precision_prior=0.1,
        clock="t",
        gap_cap="1s",
        half_life="10s",
        smooth_span="1us",
        warm_rows=2,
    )
    rp.ModelBank([sp_ok_h], threads=1).fit_predict(frame)


def test_ssp09_duration_embargo_refusal_and_docstrings():
    """Items 1, 2, 4: refusal names both smooth_lag and smooth_span; D <= E
    prints the duration text (not bare seconds); docstring carries both."""
    # Item 1: refusal without smooth_lag or smooth_span names both.
    for kw in ({"emit_smoothed_se": True}, {"max_state_bytes": 1000}):
        with pytest.raises(ValueError) as exc:
            rp.spec.kalman(
                "k", targets=["y"], features=["x0"], half_life=10.0, coef_half_life=10.0, **kw
            )
        msg = str(exc.value)
        assert "smooth_lag" in msg and "smooth_span" in msg, msg

    # Item 4: D <= E refusal formats durations as durations.
    with pytest.raises(ValueError) as exc:
        rp.spec.kalman(
            "k",
            targets=["y"],
            features=["x0"],
            clock="t",
            gap_cap="1h",
            half_life="10m",
            coef_half_life="10m",
            embargo="10m",
            smooth_span="10m",
        )
    msg = str(exc.value)
    assert "smooth_span = 10m is no longer than embargo = 10m" in msg, msg

    # Items 1 & 2: docstring mentions smooth_span and the non-null-target condition.
    doc = rp.spec.kalman.__doc__ or ""
    assert "Only with ``smooth_lag``." not in doc
    assert "without ``smooth_lag``," not in doc
    assert "every row of weight" in doc and "has its target" in doc
