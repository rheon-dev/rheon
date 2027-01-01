"""Reference (oracle) implementations in numpy: deliberately slow and simple.

These define the semantics the Rust core must match to ~1e-9 (see docs/PLAN.md
section 9). Conventions, shared with the core:

- ``pred`` is out-of-sample: computed from the state *before* the current row's
  update, using the last solved coefficients (references solve every row,
  except ``lasso_ref``, which keeps the documented solve schedule).
- Feature null => the row is skipped: all outputs NaN, no update, but the clock
  still advances (its decay is folded into the next accepted row's delta).
- Target-j null => ``pred_j`` emitted, no update of ``r_j`` / ``sigma2_j``;
  the shared ``S`` still updates.
- Warmup: all outputs NaN (except nothing) while ``weight_sum`` before the update is
  below ``min_weight``; additionally ``pred_j`` is NaN while target j has seen
  no data.
- Accumulators are EW *means* (stable under long runs): ``W = lam*W + w``,
  ``S = (lam*W_prev*S + w*x x^T)/W``. ``ridge`` is applied at solve time on the
  mean scale (per-observation, stable). With ``ridge_scale=True`` here (the
  builder's ``ridge_scale="sum"``; ``False`` is its ``"mean"``) the ridge is a
  decaying prior on the *sum* scale, penalizing the intercept too -- exactly
  classic RLS regularization (used by the RLS agreement test) -- ``ridge``
  pseudo-rows of the target's decayed mean weight (task 788).
- ``sigma2_j`` (EW residual variance) accumulates only on rows where ``pred_j``
  was emitted and ``y_j`` is present.
"""

from __future__ import annotations

import functools
import math
import sys

import numpy as np
from scipy import optimize, special


def compute_dclock(
    t: np.ndarray | None,
    session: np.ndarray | None,
    n: int,
    gap_cap: float = np.inf,
    session_gap: float | str | None = None,
    restart_after_step_back: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row clock deltas and state-reset flags (docs/PLAN.md section 3), as a
    stream learns them.

    Returns ``(dclock, reset)``. Row 0 has delta 0. A session change overrides
    the delta with ``session_gap`` (or resets state if it is "reset"). A step
    back within a session is handled per ``restart_after_step_back`` (task
    120): unset, it raises, naming the row; given, it raises for a step back
    no larger than it (a late row) and resets for a larger one. ``gap_cap`` defaults to
    no cap for a row-count clock (``t`` None),
    which steps by one row.

    Per row only: the references below fold a skipped row's delta into the
    next accepted row's and cap that total at their own ``gap_cap``, as
    the stream does (review 2026-09-12, S3).
    """
    d = np.zeros(n)
    reset = np.zeros(n, dtype=bool)
    if t is None:
        d[1:] = 1.0
    else:
        d[1:] = np.diff(t)
    for i in range(1, n):
        if session is not None and session[i] != session[i - 1]:
            if session_gap == "reset":
                reset[i] = True
                d[i] = 0.0
            else:
                d[i] = float(session_gap) if session_gap is not None else d[i]
                d[i] = min(max(d[i], 0.0), gap_cap)
            continue
        if d[i] < 0:
            back = -d[i]
            if restart_after_step_back is None:
                raise ValueError(f"row {i}: the clock goes backwards by {back}")
            if back <= restart_after_step_back:
                raise ValueError(f"row {i}: a late row, back by {back}")
            reset[i] = True
            d[i] = 0.0
        else:
            d[i] = min(d[i], gap_cap)
    return d, reset


def _solve_ridge(
    S: np.ndarray,
    r: np.ndarray,
    W: float,
    ridge: float,
    fit_intercept: bool,
    standardize: bool,
    ridge_scale: bool,
    prior_scale: float,
) -> np.ndarray:
    """Solve for coefficients from mean-form stats. Returns beta (len k_total)."""
    k_total = S.shape[0]
    if ridge_scale:
        # Sum-scale decaying prior, intercept penalized: (W*S + ps*ridge*I) b = W*r
        A = W * S + prior_scale * ridge * np.eye(k_total)
        return np.linalg.solve(A, W * r)
    if not standardize:
        D = np.eye(k_total)
        if fit_intercept:
            D[0, 0] = 0.0
        return np.linalg.solve(S + ridge * D, r)
    # Standardize features (not the target) using S's own means/variances.
    if not fit_intercept:
        s = np.sqrt(np.maximum(np.diag(S), 0.0))
        keep = s > 1e-12
        b = np.zeros(k_total)
        if keep.any():
            Ss = S[np.ix_(keep, keep)] / np.outer(s[keep], s[keep])
            b[keep] = np.linalg.solve(Ss + ridge * np.eye(keep.sum()), r[keep] / s[keep])
            b[keep] /= s[keep]
        return b
    m = S[0, 1:]
    ybar = r[0]
    C = S[1:, 1:] - np.outer(m, m)
    c = r[1:] - m * ybar
    v = np.diag(C).copy()
    s = np.sqrt(np.maximum(v, 0.0))
    keep = s > 1e-12
    beta = np.zeros(k_total)
    if keep.any():
        Cs = C[np.ix_(keep, keep)] / np.outer(s[keep], s[keep])
        b = np.linalg.solve(Cs + ridge * np.eye(keep.sum()), c[keep] / s[keep])
        beta[1:][keep] = b / s[keep]
    beta[0] = ybar - m @ beta[1:]
    return beta


def ewridge_ref(
    X: np.ndarray,
    Y: np.ndarray,
    dclock: np.ndarray,
    w: np.ndarray,
    reset: np.ndarray | None = None,
    half_life: float = 100.0,
    ridge: float = 1e-6,
    fit_intercept: bool = True,
    min_weight: float | None = None,
    standardize: bool = False,
    ridge_scale: bool = False,
    gap_cap: float = np.inf,
) -> dict[str, np.ndarray]:
    """EW-ridge oracle, solving every row. X: (n,k), Y: (n,m); NaN = null.

    ``target_gaps="own_rows"`` (docs/PLAN.md task 81): each target's Gram is
    over the rows it is present on, and ages with its weight over the rest;
    ``weight_sum`` is the weight over every row."""
    n, k = X.shape
    m = Y.shape[1]
    k_total = k + 1 if fit_intercept else k
    if min_weight is None:
        min_weight = float(k_total)
    if reset is None:
        reset = np.zeros(n, dtype=bool)

    pred = np.full((n, m), np.nan)
    resid = np.full((n, m), np.nan)
    weight_sum = np.full(n, np.nan)
    coef = np.full((n, m, k_total), np.nan)
    sig2_out = np.full((n, m), np.nan)

    def init():
        return {
            "W": 0.0,
            "Wj": np.zeros(m),
            "Wsig": np.zeros(m),
            "S": np.zeros((m, k_total, k_total)),
            "r": np.zeros((k_total, m)),
            "sig2": np.zeros(m),
            "beta": None,
            "prior_scale": 1.0,
            "mean": np.ones(m),
            "pending": 0.0,
        }

    st = init()
    for i in range(n):
        if reset[i]:
            st = init()
        x_raw = X[i]
        if np.isnan(x_raw).any():
            st["pending"] += dclock[i]
            continue
        xi = np.concatenate(([1.0], x_raw)) if fit_intercept else x_raw
        d = min(dclock[i] + st["pending"], gap_cap)
        st["pending"] = 0.0
        lam = 0.5 ** (d / half_life)

        # ---- predict (state before update) ----
        ready = st["W"] >= min_weight and st["beta"] is not None
        # The model's own prediction, which its own statistics fold; what is
        # emitted waits, besides, for each target's own weight (review
        # 2026-09-12, S2) -- a gate on the output, not on the model.
        p_own = np.full(m, np.nan)
        if ready:
            for j in range(m):
                if st["Wj"][j] > 0.0:
                    p_own[j] = xi @ st["beta"][:, j]
                    if st["Wj"][j] >= min_weight:
                        pred[i, j] = p_own[j]
                        if not np.isnan(Y[i, j]):
                            resid[i, j] = Y[i, j] - pred[i, j]
        weight_sum[i] = st["W"]

        # ---- update ----
        W_new = lam * st["W"] + w[i]
        for j in range(m):
            yij = Y[i, j]
            if not np.isnan(yij):
                Wj_new = lam * st["Wj"][j] + w[i]
                if w[i] > 0.0:
                    # The sum scale's pseudo-row: the target's rows' decayed
                    # mean weight (task 788), with the row in.
                    st["mean"][j] = own_size_after(st["mean"][j], lam * st["Wj"][j], w[i])
                if Wj_new > 0.0:
                    keep = lam * st["Wj"][j]
                    st["S"][j] = (keep * st["S"][j] + w[i] * np.outer(xi, xi)) / Wj_new
                    st["r"][:, j] = (keep * st["r"][:, j] + w[i] * xi * yij) / Wj_new
                st["Wj"][j] = Wj_new
                # sigma2, as `ewridge.rs` keeps it: its weight ages on every
                # row, and a row with a weight and a prediction adds its
                # squared residual. A row of weight 0 adds nothing (hard rule
                # 9: with nothing carried, its update is 0/0, a NaN that
                # never washed out), and nor does a row with no prediction,
                # which ages the weight as a null target does (N6).
                aged = lam * st["Wsig"][j]
                if w[i] > 0.0 and not np.isnan(p_own[j]):
                    r_own = yij - p_own[j]
                    Ws_new = aged + w[i]
                    st["sig2"][j] = (aged * st["sig2"][j] + w[i] * r_own**2) / Ws_new
                    st["Wsig"][j] = Ws_new
                else:
                    st["Wsig"][j] = aged
            else:
                st["Wj"][j] *= lam
                st["Wsig"][j] *= lam
        st["W"] = W_new
        st["prior_scale"] *= lam
        sig2_out[i] = st["sig2"]

        # ---- solve (reference solves every row) ----
        beta = np.zeros((k_total, m))
        for j in range(m):
            if st["Wj"][j] > 0.0:
                beta[:, j] = _solve_ridge(
                    st["S"][j],
                    st["r"][:, j],
                    st["Wj"][j],
                    ridge,
                    fit_intercept,
                    standardize,
                    ridge_scale,
                    st["prior_scale"] * st["mean"][j],
                )
        st["beta"] = beta
        coef[i] = beta.T

    return {"pred": pred, "resid": resid, "weight_sum": weight_sum, "coef": coef, "sig2": sig2_out}


#: The share of a prediction's standard error a prior held in a factor may
#: lag the one due before it is re-sized (``rheon-core``'s
#: ``own_size::RESIZE_SHARE``, task 788).
RESIZE_SHARE = 1e-3


def own_size_after(m: float, held: float, w: float) -> float:
    """The rows' decayed mean weight after a row of weight ``w`` over the
    weight ``held`` the fit held before it, aged (task 788): ``m + (w - m)
    / (held / m + 1)``, the row's own weight on the first row, and ``m``
    untouched by a row of weight 0."""
    if w == m or not (w > 0.0 and math.isfinite(w)):
        return m
    if not held > 0.0:
        return w
    nxt = m + (w - m) / (held / m + 1.0)
    return nxt if math.isfinite(nxt) and nxt > 0.0 else m


def resize_due(delta: float, t: float, m: float, sized: float, rows: float) -> bool:
    """Whether a prior of ``delta`` rows held in a factor at the mean weight
    ``sized``, faded to ``t``, is re-sized to the mean weight ``m``: when its
    error, on coefficients of the size the prior states, passes
    ``RESIZE_SHARE`` of the noise in ``rows`` rows' sums."""
    return math.sqrt(delta) * t * abs(m - sized) / m > RESIZE_SHARE * math.sqrt(rows)


def rls_ref(
    X: np.ndarray,
    Y: np.ndarray,
    dclock: np.ndarray,
    w: np.ndarray,
    reset: np.ndarray | None = None,
    half_life: float = 100.0,
    ridge: float = 1.0,
    fit_intercept: bool = True,
    min_weight: float | None = None,
    gap_cap: float = np.inf,
) -> dict[str, np.ndarray]:
    """Classic RLS oracle via direct normal-equation solves (no Sherman-Morrison).

    A = decayed sum of w*x x^T plus the decaying prior ridge*T*s*I (intercept
    penalized; ``T`` the decays' product, ``s`` the rows' decayed mean weight
    the prior was last sized at, re-sized by :func:`resize_due`, task 788);
    b_j = decayed sum of w*x*y_j. Rows with any NaN target are
    predict-only for all targets (RLS null-policy deviation, documented).
    ``min_weight`` reads the weight of the rows learned from (hard rule 8,
    docs/PLAN.md task 115 (d)); ``weight_sum`` is every row's.
    """
    n, k = X.shape
    m = Y.shape[1]
    k_total = k + 1 if fit_intercept else k
    if min_weight is None:
        min_weight = float(k_total)
    if reset is None:
        reset = np.zeros(n, dtype=bool)

    pred = np.full((n, m), np.nan)
    resid = np.full((n, m), np.nan)
    weight_sum = np.full(n, np.nan)
    coef = np.full((n, m, k_total), np.nan)

    def init():
        return {
            "G": np.zeros((k_total, k_total)),
            "b": np.zeros((k_total, m)),
            "T": 1.0,
            "mean": 1.0,
            "sized": 1.0,
            "W": 0.0,
            "Wt": 0.0,
            "beta": None,
            "pending": 0.0,
            "seen": False,
            "taught": False,
        }

    st = init()
    for i in range(n):
        if reset[i]:
            st = init()
        x_raw = X[i]
        if np.isnan(x_raw).any():
            st["pending"] += dclock[i]
            continue
        xi = np.concatenate(([1.0], x_raw)) if fit_intercept else x_raw
        d = min(dclock[i] + st["pending"], gap_cap)
        st["pending"] = 0.0
        lam = 0.5 ** (d / half_life)

        ready = st["Wt"] >= min_weight and st["beta"] is not None and st["seen"]
        if ready:
            pred[i] = xi @ st["beta"]
            for j in range(m):
                if not np.isnan(Y[i, j]):
                    resid[i, j] = Y[i, j] - pred[i, j]
        weight_sum[i] = st["W"]

        st["G"] = lam * st["G"]
        st["b"] = lam * st["b"]
        st["T"] = lam * st["T"]
        st["W"] = lam * st["W"] + w[i]
        learns = not np.isnan(Y[i]).any()
        held = lam * st["Wt"]
        st["Wt"] = lam * st["Wt"] + (w[i] if learns and w[i] > 0.0 else 0.0)
        if learns:
            st["G"] = st["G"] + w[i] * np.outer(xi, xi)
            st["b"] = st["b"] + w[i] * np.outer(xi, Y[i])
            if w[i] > 0.0:
                st["mean"] = own_size_after(st["mean"], held, w[i])
                if not st["taught"] or resize_due(
                    ridge, st["T"], st["mean"], st["sized"], st["Wt"] / st["mean"]
                ):
                    st["sized"] = st["mean"]
                st["taught"] = True
            st["seen"] = True
        prior = ridge * st["T"] * st["sized"]
        st["beta"] = np.linalg.solve(st["G"] + prior * np.eye(k_total), st["b"])
        coef[i] = st["beta"].T

    return {"pred": pred, "resid": resid, "weight_sum": weight_sum, "coef": coef}


def _enet_descent(
    C: np.ndarray, c: np.ndarray, l1: float, l2: float, tol: float, max_sweeps: int = 10_000
) -> np.ndarray:
    """Minimise ``1/2 b'Cb - c'b + l1 |b|_1 + l2/2 |b|^2`` by cyclic coordinate
    descent (Friedman, Hastie & Tibshirani 2010), from zero, until no
    coefficient moves by ``tol``.

    Coordinate ``i`` with the rest held has the minimiser
    ``soft(c_i - sum_{j != i} C_ij b_j, l1) / (C_ii + l2)``, with
    ``soft(v, t) = sign(v) * max(|v| - t, 0)``. The caller has checked that
    the problem is well conditioned, so a descent that has not settled is a
    failure.
    """
    b = np.zeros(len(c))
    for _ in range(max_sweeps):
        moved = 0.0
        for i in range(len(c)):
            rho = c[i] - C[i] @ b + C[i, i] * b[i]
            new = np.sign(rho) * max(abs(rho) - l1, 0.0) / (C[i, i] + l2)
            moved = max(moved, abs(new - b[i]))
            b[i] = new
        if moved < tol:
            return b
    raise RuntimeError(f"coordinate descent did not settle to {tol} in {max_sweeps} sweeps")


def _enet_exact(C: np.ndarray, c: np.ndarray, l1: float, l2: float) -> np.ndarray:
    """The minimiser of ``1/2 b'Cb - c'b + l1 |b|_1 + l2/2 |b|^2`` read off
    its optimality conditions, for a problem too ill-conditioned for a
    descent from zero to settle (``C + l2 I`` positive definite, so the
    minimiser is unique). For each active set ``S`` and sign pattern ``s`` on
    it, ``(C_SS + l2 I) b_S = c_S - l1 s``; the minimiser is the one whose
    ``b_S`` has the signs ``s`` and whose inactive coordinates satisfy
    ``|c_i - C_iS b_S| <= l1``. ``3^k`` patterns, so for the few features
    the tests use. Of the patterns that meet the conditions to rounding, the
    one with the least objective."""
    import itertools

    k = len(c)
    best, best_obj = None, np.inf
    for pattern in itertools.product((-1, 0, 1), repeat=k):
        sgn = np.asarray(pattern, dtype=float)
        act = np.flatnonzero(sgn != 0)
        b = np.zeros(k)
        if act.size:
            A = C[np.ix_(act, act)] + l2 * np.eye(act.size)
            b[act] = np.linalg.solve(A, c[act] - l1 * sgn[act])
            if np.any(np.sign(b[act]) != sgn[act]):
                continue
        g = c - C @ b - l2 * b
        idle = np.flatnonzero(sgn == 0)
        scale = 1e-9 * (1.0 + np.abs(c).max())
        if idle.size and np.any(np.abs(g[idle]) > l1 + scale):
            continue
        obj = 0.5 * b @ C @ b - c @ b + l1 * np.abs(b).sum() + 0.5 * l2 * b @ b
        if obj < best_obj:
            best, best_obj = b, obj
    if best is None:
        raise RuntimeError("no sign pattern meets the lasso's optimality conditions")
    return best


def lasso_ref(
    X: np.ndarray,
    y: np.ndarray,
    dclock: np.ndarray,
    w: np.ndarray,
    lasso_path: list[float],
    l1_ratio: float = 1.0,
    half_life: float = np.inf,
    min_weight: float | None = None,
    solve_every: float | None = None,
    max_rows_between_solves: int | None = None,
    gap_cap: float = np.inf,
    tol: float = 1e-14,
    min_weight_holds_learning: bool = False,
) -> dict[str, np.ndarray]:
    """Lasso / elastic-net path oracle (docs/PLAN.md section 4.3), one target
    with no nulls, written from the objective rather than ported.

    Each solve fits every path point ``l`` to the EW statistics of the rows
    learned so far. In standardized form it minimises::

        1/2 b'Cb - c'b + l1 |b|_1 + l2/2 |b|^2      l1 = l * l1_ratio, l2 = l * (1 - l1_ratio)

    ``C`` is the EW correlation matrix of the features and
    ``c_i = (E[x_i y] - m_i ybar) / s_i``: the target is centred but not
    scaled. ``s_i`` is the EW standard deviation of feature ``i``. Then
    ``coef_i = b_i / s_i`` and the intercept is ``ybar - m . coef``. ``l = 0``
    is the unpenalized EW least squares, with no ridge. The library drops a
    feature whose centred variance is exactly zero (``variance_is_usable``,
    since T-E9), from centred accumulators. This reference takes the variance
    from raw moments, where an exactly constant feature leaves rounding noise,
    so it drops one at 1e-10 of its raw second moment, which no feature in the
    tests comes near.

    :func:`_enet_descent` solves each problem from zero to ``tol``. So the
    library's warm start, along the path and from one solve to the next,
    cannot change the answer it is held to. A problem is held only where the
    smallest eigenvalue ``mu`` of ``C + l2 I`` is at least 1e-2. Below that
    it has no unique minimiser (fewer rows than features), or barely one, and
    a descent from zero takes about ``13 / mu`` sweeps to settle (measured).
    Such problems are the first solves of a stream, before ``min_weight``
    lets a row be scored. Their coefficients are NaN here, and a row scored
    with one raises.

    The schedule is ``ewridge``'s, which ``lasso`` takes:

    - a row is scored with the coefficients of the last solve before it, and
      only once ``weight_sum``, the weight before the row, reaches ``min_weight``.
      Before the first solve nothing is scored;
    - after the row is learned, a solve runs when the clock since the last one
      has reached ``solve_every`` (the capped step counts, so a gap of at
      least ``solve_every`` forces one). One also runs when
      ``max_rows_between_solves`` rows have gone by since it, or on the row
      the Kish size of the rows, ``(sum w)**2 / sum w**2`` at their decayed
      weights, reaches ``k + 1``, the model's floor; with ``min_weight_holds_learning``
      (the form a state saved before task 278 goes on in), when there has
      been none yet and the weight has reached ``min_weight``. A
      zero-weight row is clock alone (hard rule 9): it never solves and is no
      row of the cap, so a solve due on it waits for the next row with weight
      (docs/PLAN.md task 214);
    - left out, ``solve_every`` gives way to the weight rule under a finite
      half-life: a solve once the weight learned since the last reaches
      ``ln 2 / 50`` of the weight the fit holds (docs/PLAN.md task 115 (b));
      every row under an infinite one. ``max_rows_between_solves`` is off by
      default;
    - given, ``solve_every`` starts with a first period (task 278, "Default
      cadence first"): until its clock or ``max_rows_between_solves`` from
      the start comes due, the weight rule solves too, at any half-life,
      and its solves leave that clock and count; the row it comes due on
      solves and starts them over.

    Feature null => the row is skipped. Nothing is scored or learned and it
    is not a row for the schedule. Its clock step folds into the next accepted
    row's, which is capped at ``gap_cap``.

    Returns ``pred`` (n, P) and ``weight_sum`` (n,). ``coef`` (n, P, k+1) holds
    each row's last-solve coefficients. It is NaN before the first solve, on a
    skipped row, and for a problem the reference does not hold. ``solved``
    (n,) marks the rows a solve ran after.
    """
    n, k = X.shape
    kt = k + 1
    npath = len(lasso_path)
    if np.isnan(y).any():
        raise ValueError("lasso_ref takes a target with no nulls")
    if min_weight is None:
        min_weight = float(kt)
    share = np.log(2.0) / 50.0 if solve_every is None and np.isfinite(half_life) else None
    if solve_every is None:
        solve_every = 0.0
    max_rows = np.inf if max_rows_between_solves is None else max_rows_between_solves
    since_w = 0.0
    # An explicit cadence's first period (task 278, "Default cadence first"):
    # until its clock or row count from the start comes due, the default
    # weight rule solves too, and its solves leave that clock and count.
    in_first = share is None and solve_every > 0.0 and not min_weight_holds_learning

    pred = np.full((n, npath), np.nan)
    weight_sum = np.full(n, np.nan)
    coef = np.full((n, npath, kt), np.nan)
    solved = np.zeros(n, dtype=bool)

    def solve(mean: np.ndarray, raw: np.ndarray, ry: np.ndarray) -> np.ndarray:
        cov = raw[1:, 1:] - np.outer(mean[1:], mean[1:])
        cxy = ry[1:] - mean[1:] * ry[0]
        var = np.diag(cov)
        kept = np.flatnonzero(var > 1e-10 * np.abs(np.diag(raw)[1:]))
        s = np.sqrt(var[kept])
        C = cov[np.ix_(kept, kept)] / np.outer(s, s)
        c = cxy[kept] / s
        floor = np.linalg.eigvalsh(C)[0] if kept.size else np.inf
        fit = np.zeros((npath, kt))
        for p, lam in enumerate(lasso_path):
            l1, l2 = lam * l1_ratio, lam * (1.0 - l1_ratio)
            if floor + l2 < 1e-2:
                fit[p] = np.nan
                continue
            fit[p, 1 + kept] = _enet_descent(C, c, l1, l2, tol) / s
            fit[p, 0] = ry[0] - mean[1:] @ fit[p, 1:]
        return fit

    # EW means of z = [1, x]: `mean`, `raw` = E[z z'], `ry` = E[z y].
    w_sum = 0.0
    mean, raw, ry = np.zeros(kt), np.zeros((kt, kt)), np.zeros(kt)
    fit = None
    # Whether a solve has fit the target: one with no weight and no fit
    # before it has none, NaN (review round 4, CC1), where it was the fit of
    # moments that hold no row, zeros. One with a fit before is solved from
    # the moments that hold its history.
    fitted = False
    since_clock, since_rows, pending = 0.0, 0, 0.0
    # Kish's size of the rows learned, `(sum w)**2 / sum w**2` at their
    # decayed weights: the model's floor reads it (review 584, M7-6).
    k1, k2 = 0.0, 0.0
    for i in range(n):
        if np.isnan(X[i]).any():
            pending += dclock[i]
            continue
        z = np.concatenate(([1.0], X[i]))
        d = min(dclock[i] + pending, gap_cap)
        pending = 0.0
        lam = 0.5 ** (d / half_life)

        # ---- score, from the state before the row ----
        weight_sum[i] = w_sum
        if fit is not None and w_sum >= min_weight:
            if np.isnan(fit).any():
                raise ValueError(f"row {i} is scored with a fit the reference does not hold")
            pred[i] = fit @ z

        # ---- learn ----
        w_new = lam * w_sum + w[i]
        if w_new > 0.0:  # a zero-weight first row is 0/0 (hard rule 9)
            a, b = lam * w_sum / w_new, w[i] / w_new
            mean = a * mean + b * z
            raw = a * raw + b * np.outer(z, z)
            ry = a * ry + b * z * y[i]
        w_sum = w_new

        # ---- solve, on the schedule ----
        # A zero-weight row is clock alone (hard rule 9): it never solves and
        # is no row of the cap, and a solve due on it waits for the next row
        # with weight (docs/PLAN.md task 214).
        since_clock += d
        teaches = w[i] > 0.0
        since_rows += int(teaches)
        kish_pre = k1 * k1 / k2 if k2 > 0.0 else 0.0
        k1, k2 = lam * k1 + w[i], lam * lam * k2 + w[i] * w[i]
        kish_now = k1 * k1 / k2 if k2 > 0.0 else 0.0
        since_w += max(w[i], 0.0)
        explicit = share is None and (
            solve_every <= 0.0 or since_clock >= solve_every or since_rows >= max_rows
        )
        if share is not None:
            by_cadence = since_w >= share * w_sum
        else:
            by_cadence = explicit or (in_first and since_w >= np.log(2.0) / 50.0 * w_sum)
        if min_weight_holds_learning:
            first = fit is None and w_sum >= min_weight
        else:
            first = teaches and kish_now >= kt and (kish_pre < kt or not fitted)
        due = by_cadence or since_rows >= max_rows or first
        if teaches and due:
            if w_sum <= 0.0 and not fitted:
                fit = np.full((npath, kt), np.nan)
            else:
                fit = solve(mean, raw, ry)
                fitted = True
            solved[i] = True
            if in_first and not explicit:
                since_w = 0.0
            else:
                since_clock, since_rows, since_w = 0.0, 0, 0.0
                in_first = False
        if fit is not None:
            coef[i] = fit

    return {"pred": pred, "weight_sum": weight_sum, "coef": coef, "solved": solved}


def _kalman_scales(st: dict, kt: int, off: int, standardize: bool) -> np.ndarray:
    """``kalman_ref``'s feature scales from its EW stats ``st`` as they stand:
    all ones with ``standardize`` off, and 1 for the intercept slot and for a
    feature whose variance is not positive -- the core's ``variance_is_usable``
    is exactly that since T-E9, not a fraction of the raw moment (review
    2026-09-25)."""
    scales = np.ones(kt)
    if not standardize:
        return scales
    if off == 0:
        # No intercept: nothing to centre on, so each feature is scaled by
        # its raw second moment and not shifted. Centring here put a hidden
        # intercept into every prediction that `coef` had no slot for; the
        # core stopped doing it (review 2026-09-12, C10) and this oracle,
        # which had copied it, follows.
        for j in range(kt):
            raw = st["raw"][j, j]
            scales[j] = np.sqrt(raw) if raw > 0.0 else 1.0
        return scales
    for j in range(off, kt):
        var = st["raw"][j, j] - st["mean"][j] ** 2
        scales[j] = np.sqrt(var) if var > 0.0 and np.isfinite(var) else 1.0
    return scales


def _weighted_median_over_chi2(rows: list[tuple[float, float]]) -> float:
    """The noise a standardized ``kalman`` prior is sized from (task 214):
    the weighted median of the first three rows' squared innovations -- the
    value with less than half the weight below it and at least half at or
    below it -- over the median of a chi-squared of one degree; 0 before
    there are three."""
    if len(rows) < 3:
        return 0.0
    v = np.array([r[0] for r in rows])
    w = np.array([r[1] for r in rows])
    half = 0.5 * w.sum()
    picks = [x for x in v if w[v < x].sum() < half <= w[v <= x].sum()]
    return float(min(picks)) / 0.4549364231195728


def _kalman_ou_factor(rh: np.ndarray, d: float) -> np.ndarray:
    """Exact OU process-noise factor over clock step ``d``: ``d`` for a random
    walk, ``(1 - 2^(-2 d / r)) / (1 - 2^(-2 / r))`` for reverting half-life
    ``r`` (equals ``1`` at ``d = 1`` and ``-> d`` as ``r -> inf``)."""
    out = np.empty_like(rh, dtype=float)
    for idx, r in enumerate(rh):
        if np.isinf(r):
            out[idx] = d
        else:
            a = 2.0 * np.log(2.0) / r
            out[idx] = np.expm1(-a * d) / np.expm1(-a)
    return out


def _kalman_discount_step(
    P: np.ndarray, d: float, hl: np.ndarray, rh: np.ndarray, cap: float, fit_intercept: bool
) -> np.ndarray:
    """Discount step over clock span ``d``, capping covariance eigenvalues at ``cap``."""
    if d == 0.0:
        return P
    diag = np.diag(P).copy()
    if fit_intercept and diag[0] == 0.0:
        diag[0] = 0.0
    fin = [i for i, d_i in enumerate(diag) if d_i > 0.0 and np.isfinite(d_i) and np.isfinite(hl[i])]
    if not np.isfinite(cap) or len(fin) < 2:
        s = np.ones(len(diag), dtype=float)
        for i, d_i in enumerate(diag):
            if not (d_i > 0.0) or np.isnan(d_i):
                s[i] = 1.0
            elif np.isinf(hl[i]):
                s[i] = 1.0 if np.isinf(rh[i]) else float(np.exp2(-d / rh[i]))
            elif (np.isfinite(cap) and d_i >= cap) or not np.isfinite(d_i):
                s[i] = 1.0
            else:
                f = float(np.exp2(d / (2.0 * hl[i])))
                s[i] = min(f, float(np.sqrt(cap / d_i))) if np.isfinite(cap) else f
        return P * np.outer(s, s)

    inf_ = [i for i, d_i in enumerate(diag) if d_i > 0.0 and np.isfinite(d_i) and np.isinf(hl[i])]
    P_ff = 0.5 * (P[np.ix_(fin, fin)] + P[np.ix_(fin, fin)].T)
    hl_fin = hl[fin]
    uniform = bool(np.all(hl_fin == hl_fin[0]))
    f_vec = np.exp2(d / (2.0 * hl_fin))
    if uniform:
        evals, evecs = np.linalg.eigh(P_ff)
        lam_new = np.empty_like(evals)
        s_m = np.empty_like(evals)
        f2 = float(np.exp2(d / hl_fin[0]))
        for m, ev in enumerate(evals):
            lam = max(float(ev), 0.0)
            if lam <= 0.0:
                lam_new[m] = 0.0
                s_m[m] = 0.0
            elif lam >= cap:
                lam_new[m] = lam
                s_m[m] = 1.0
            else:
                ln = cap if not np.isfinite(f2) else min(lam * f2, cap)
                lam_new[m] = ln
                s_m[m] = float(np.sqrt(ln / lam))
    else:
        P_prop = P_ff * np.outer(f_vec, f_vec)
        P_prop = 0.5 * (P_prop + P_prop.T)
        evals, evecs = np.linalg.eigh(P_prop)
        lam_new = np.empty_like(evals)
        s_m = np.empty_like(evals)
        for m, ev in enumerate(evals):
            lam = max(float(ev), 0.0)
            if lam <= 0.0:
                lam_new[m] = 0.0
                s_m[m] = 0.0
            elif lam <= cap:
                lam_new[m] = lam
                s_m[m] = 1.0
            else:
                u = evecs[:, m]
                pre = float(u @ P_ff @ u)
                ln = min(lam, max(cap, pre))
                lam_new[m] = ln
                s_m[m] = float(np.sqrt(ln / lam))
    P_out = P.copy()
    P_ff_new = (evecs * lam_new) @ evecs.T
    P_out[np.ix_(fin, fin)] = 0.5 * (P_ff_new + P_ff_new.T)
    if inf_:
        phi_inf = np.array(
            [1.0 if np.isinf(rh[i]) else float(np.exp2(-d / rh[i])) for i in inf_], dtype=float
        )
        P_out[np.ix_(inf_, inf_)] = P[np.ix_(inf_, inf_)] * np.outer(phi_inf, phi_inf)
        S_mat = (evecs * s_m) @ evecs.T
        T_ff = S_mat if uniform else S_mat * f_vec[None, :]
        P_fi = (T_ff @ P[np.ix_(fin, inf_)]) * phi_inf[None, :]
        P_out[np.ix_(fin, inf_)] = P_fi
        P_out[np.ix_(inf_, fin)] = P_fi.T
    return P_out


def _kalman_readiness_noise(st: dict, pi: int, obs_var: float | None, share_p: bool) -> float:
    if obs_var is not None:
        return obs_var
    if share_p:
        have = st["sig2"][st["sig2"] > 0.0]
        return float(have.mean()) if have.size else np.nan
    s2 = float(st["sig2"][pi])
    return s2 if s2 > 0.0 else np.nan


def _kalman_scale_of(st: dict, pi: int, m: int, share_p: bool, calibrated: bool) -> float:
    if not calibrated:
        return 1.0
    mine = list(range(m)) if share_p else [pi]
    w_n = sum(st["wn"][j] for j in mine)
    return sum(st["wj"][j] for j in mine) / w_n if w_n > 0.0 else 1.0


def _kalman_prior_cap(
    st: dict,
    pi: int,
    m: int,
    p0: float,
    obs_var: float | None,
    units: bool,
    calibrated: bool,
    share_p: bool,
) -> float:
    w_bar = _kalman_scale_of(st, pi, m, share_p, calibrated)
    if units:
        return p0 / w_bar
    if obs_var is not None:
        return p0 * (obs_var / w_bar)
    noise = _kalman_readiness_noise(st, pi, obs_var, share_p)
    if noise > 0.0 and np.isfinite(noise):
        return p0 * (noise / w_bar)
    basis_r = _weighted_median_over_chi2(st["basis"][pi])
    if basis_r > 0.0:
        return p0 * (basis_r / w_bar)
    return float("inf")


def kalman_ref(
    X: np.ndarray,
    Y: np.ndarray,
    dclock: np.ndarray,
    w: np.ndarray,
    reset: np.ndarray | None = None,
    half_life: float = 500.0,
    coef_half_life: float | list[float] = 100.0,
    q: list[float] | None = None,
    obs_var: float | None = None,
    p0: float = 1.0,
    share_p: bool = False,
    fit_intercept: bool = True,
    min_weight: float = 10.0,
    revert_half_life: float | list[float] = float("inf"),
    standardize: bool = True,
    gap_cap: float = np.inf,
    noise_units: bool = True,
    min_weight_holds_learning: bool | None = None,
    calibrated_noise: bool | None = None,
    forecast_spans: list[float] | None = None,
) -> dict[str, np.ndarray]:
    """Kalman / random-walk-beta oracle (docs/PLAN.md section 4.4), written
    from `kalman.rs`'s module doc (task 211).

    ``calibrated_noise`` (review 584, M1-2 and M1-4; the form the bank
    builds, paired with ``noise_units`` when ``None``) reads a weight as a
    precision throughout: ``sigma2_j`` is the EW mean of each predicted
    row's ``e**2 / s`` with ``s = z' P z + 1 / w`` in units of the noise (over
    ``obs_var`` with it), a row counting once; the derived ``Q`` and the
    prior are over the stream's weight scale ``w_bar``, the EW mean weight of
    the rows that observed the covariance's targets before the row (the
    row's own weight on the first), and ``P`` is sized on that first row,
    unsized before it (with ``obs_var`` too); before a target has a
    ``sigma2_j`` its first noise is the row's innovation squared times its
    weight.

    ``forecast_spans`` (review 584, M1-12): on each row with a prediction,
    the forecast at each span ``s`` past it, from the state after the row's
    transition and before its noise and update, in the current coordinates
    the row is read in, where the transition and the noise are diagonal:
    the mean ``z' Phi(s) b``, its integral ``z' diag(int_0^s 2^(-u/r_i) du)
    b``, and the variance ``s2_j (z' (Phi(s) P Phi(s) + Q g(D + s)**2) z +
    1 / w_bar)`` in units of the noise (``Q`` on the sized slots; ``D`` the
    clock since the covariance's last observation, this row's step in), or
    ``z' (...) z + obs_var / w_bar`` with it. Returned as ``forecast``, shaped
    ``(n, m, spans, 3)``.

    ``min_weight_holds_learning`` (task 278, D10): ``False``, the form the
    bank builds, makes ``min_weight`` a gate on the output alone -- the
    residual variance learns from the filter's own prediction on every row it
    predicts; ``True``, the form a state saved before goes on in, learns it
    only from the predictions the gate lets out. ``None`` pairs it with
    ``noise_units`` as the two forms come: ``not noise_units``.

    ``noise_units`` (task 278, the form the bank builds) holds ``P`` in units
    of the noise when ``obs_var`` is not given: the gain is ``P z / (z' P z
    + 1 / w)``, reading no noise; the process noise from ``coef_half_life``
    is ``(ln 2 / h)**2`` and an explicit ``q`` is divided by the row's noise
    (none added where there is none); each slope's prior is ``p0`` with no
    noise needed -- unstandardized from the start, standardized once its
    scale is usable -- and the intercept's is diffuse: on the first row that
    observes a covariance's target, ``b_0`` takes the whole innovation and
    ``P`` the exact step ``P_00 = z' P z + 1 / w``, ``P_0i = -(P z)_i``, the
    slopes' block unmoved, and a target first seen later is centred the same
    way, ``b_0`` taking its first innovation. Without it, the form a state
    saved before task 278 goes on in, every rule below.

    The state is held here in the *current* coordinates -- the row
    standardized against the EW stats before it -- and re-mapped after every
    row that moves the stats, as task 206 did; the core holds it at an
    anchor and re-maps only when the stats drift from it, which is the same
    filter to rounding. Mirrors the core in every rule:

    - the transition ``b <- Phi b``, ``P <- Phi P Phi`` with
      ``Phi = diag(2^(-d / r_i))`` from ``revert_half_life`` runs first, before
      the prediction, on every accepted row (a null target still advances
      the clock; a row of weight 0 is in no clock, so a caller steps the reference
      over the stream without such rows, as ``tests/counted.py`` does); ``inf`` is
      ``Phi = I`` (E41);
    - features are standardized with the EW stats *before* the row's update,
      using scale 1 for the intercept slot and for a feature whose variance
      is not positive (the core's ``variance_is_usable`` since T-E9; see
      ``_kalman_scales``), and, with no intercept, scaled by each feature's
      raw second moment and not centred;
    - each covariance keeps ``D``, the clock since it last took a row that
      observes its target (present, at a positive weight; under ``share_p``
      any target): every accepted row adds its ``d`` to it, and a row that
      observes the target adds ``Q * D**2`` to ``P`` -- after the transition
      and before the gain -- and clears it (task 211: the noise is not
      additive over a split gap, so it is charged once for the whole clock);
      once per shared P. On a slot reverting at ``r``, ``D**2`` is
      ``((1 - 2**(-D/r)) / theta)**2`` with ``theta = ln 2 / r``: a velocity
      of variance ``q`` held over the gap while the reversion pulls, ``D**2``
      for a short gap and ``1/theta**2`` past ``r`` (task 214);
    - innovation variance is ``z' P z + sigma2 / w`` (row weight scales the
      observation precision);
    - ``sigma2_j`` is the EW variance of the *out-of-sample* residual, updated
      only on rows where the filter predicted (where ``min_weight`` holds
      learning back, where a prediction was emitted). Its weight ages on every
      row the filter sees: a null target and a zero weight (review
      2026-09-12, S9), and a row with a target, a weight and no prediction,
      such as one after rows of weight 0 have taken the weight under
      ``min_weight`` (N6);
    - under ``share_p`` the noise is the mean ``sigma2`` over the targets
      that have one (review round 5, A1) as the row arrives, read once
      before any target's update (review round 4, CC3), and every observed
      target's gain is read from ``P`` as the row found it, ``P`` taking the
      row once, after them (task 204);
    - before a target has a ``sigma2_j`` above 0, its noise (``R`` and the
      ``sigma2`` of ``Q``) is the row's own innovation squared, ``(y_j -
      z' b_j) ** 2`` before the update; under ``share_p``, while the mean
      ``sigma2`` is 0, the mean of those squares over the targets the row
      observes. A noise of 0 (an innovation of exactly 0, or none: a null
      target, a zero weight) corrects nothing and adds no ``Q`` from
      ``coef_half_life`` (review 2026-10-05, CC4);
    - unstandardized, ``P`` starts unsized, all zero, and the first row with
      a noise sets it to ``p0`` times that noise, in place of that row's
      ``Q``; with ``obs_var`` given it is ``p0 * obs_var * I`` from the start
      (CC4);
    - standardized (task 211), each slot's prior ``P_ii = p0 * R`` is set on
      the first row that observes the target on which its scale is usable
      (the intercept's always is), ``R`` the weighted median of the first
      three rows' squared innovations that observed it, over the median of a
      chi-squared of one degree, 0.4549 (task 214; a row counts once, at its
      mean square over the targets it observes, whatever their number); with
      ``obs_var``, ``R = obs_var`` and the intercept is sized from the
      start. An unsized slot takes no noise. A ``P`` whose diagonal leaves
      the numbers of at least 0 is sized again (task 214), never met on the
      streams this is held to and not written here;
    - the EW stats update last, so this row's z used the prior stats; and
      after a row of positive weight the coefficients and ``P`` follow the
      stats to their new coordinates, ``b <- A b`` and ``P <- A P A'``, with
      ``A`` the change of coordinates from the means and scales before the
      row's update to those after it: ``A_00 = 1``, ``A_0i = (m'_i - m_i) /
      s_i`` (with an intercept), ``A_ii = s'_i / s_i``. A change with any
      ``A_ii`` of a sized slot outside ``[1/1024, 1024]``, any such ``|A_0i|``
      above 1024, or any number of ``A b`` or ``A P A'`` not finite, is
      refused whole (never met on the streams this is held to).

    Coefficients come back in the ORIGINAL feature units, read with the
    stats after the row: the means and scales the next row is standardized
    with, as the core's ``coef`` is.
    """
    n, k = X.shape
    m = Y.shape[1]
    off = 1 if fit_intercept else 0
    kt = k + off
    n_p = 1 if share_p else m
    if reset is None:
        reset = np.zeros(n, dtype=bool)
    hl = np.asarray(
        [coef_half_life] * kt if np.isscalar(coef_half_life) else coef_half_life, dtype=float
    )
    if hl.size == 1:
        hl = np.repeat(hl, kt)
    rh = np.asarray(
        [revert_half_life] * kt if np.isscalar(revert_half_life) else revert_half_life, dtype=float
    )
    if rh.size == 1:
        rh = np.repeat(rh, kt)
    reverts = bool(np.isfinite(rh).any())

    pred = np.full((n, m), np.nan)
    resid = np.full((n, m), np.nan)
    weight_sum = np.full(n, np.nan)
    coef = np.full((n, m, kt), np.nan)
    spans = list(forecast_spans or [])
    forecast = np.full((n, m, len(spans), 3), np.nan)

    units = noise_units and obs_var is None
    holds = (not noise_units) if min_weight_holds_learning is None else min_weight_holds_learning
    calibrated = (noise_units if calibrated_noise is None else calibrated_noise) and (
        units or obs_var is not None
    )

    def init():
        if calibrated:
            prior = np.zeros(kt)
        elif units:
            # Slopes at ``p0`` unstandardized; the intercept diffuse.
            prior = np.where(np.arange(kt) < off, 0.0, 0.0 if standardize else p0)
        elif obs_var is None:
            prior = np.zeros(kt)
        elif standardize:
            prior = np.where(np.arange(kt) < off, p0 * obs_var, 0.0)
        else:
            prior = np.full(kt, p0 * obs_var)
        return {
            "W": 0.0,
            "mean": np.zeros(kt),
            "raw": np.zeros((kt, kt)),
            "beta": np.zeros((m, kt)),
            "P": [np.diag(prior) for _ in range(n_p)],
            "observed_at_instant": [False] * n_p,
            # Per covariance: sum w e**2, sum w, rows.
            "basis": [[] for _ in range(n_p)],
            "sig2": np.zeros(m),
            "wsig": np.zeros(m),
            "wj": np.zeros(m),
            "wn": np.zeros(m),
            "pending": 0.0,
        }

    def usable(st: dict) -> np.ndarray:
        """Which slots' scales are usable, the intercept's always."""
        ok = np.ones(kt, dtype=bool)
        for j in range(off, kt):
            if off == 0:
                ok[j] = st["raw"][j, j] > 0.0
            else:
                var = st["raw"][j, j] - st["mean"][j] ** 2
                ok[j] = var > 0.0 and np.isfinite(var)
        return ok

    st = init()
    for i in range(n):
        if reset[i]:
            st = init()
        if np.isnan(X[i]).any():
            st["pending"] += dclock[i]
            continue
        z = np.concatenate(([1.0], X[i])) if fit_intercept else X[i].copy()
        d = min(dclock[i] + st["pending"], gap_cap)
        st["pending"] = 0.0
        lam = 0.5 ** (d / half_life)
        if d > 0.0:
            st["observed_at_instant"] = [False] * n_p

        # Ageing runs on every row (observed and null-target alike) by `d` alone.
        if d > 0.0:
            phi = np.where(np.isinf(rh), 1.0, np.exp2(-(d / rh))) if reverts else np.ones(kt)
            if reverts:
                st["beta"] = st["beta"] * phi
            if q is not None:
                gaps = _kalman_ou_factor(rh, d)
                for pi in range(n_p):
                    P = st["P"][pi]
                    if not np.diag(P).any():
                        continue
                    is_open_pi = units and fit_intercept and P[0, 0] == 0.0
                    sized_before = np.diag(P) != 0.0
                    if reverts:
                        P = P * np.outer(phi, phi)
                    r_noise = _kalman_readiness_noise(st, pi, obs_var, share_p)
                    if units:
                        qv = (
                            np.asarray(q, dtype=float) / r_noise
                            if (r_noise > 0.0 and np.isfinite(r_noise))
                            else np.zeros(kt)
                        )
                    else:
                        qv = np.asarray(q, dtype=float)
                    active = sized_before.copy()
                    if is_open_pi and off > 0:
                        active[:off] = False
                    P = P + np.diag(np.where(active, qv * gaps, 0.0))
                    st["P"][pi] = P
            else:
                for pi in range(n_p):
                    P = st["P"][pi]
                    if not np.diag(P).any():
                        continue
                    cap = _kalman_prior_cap(st, pi, m, p0, obs_var, units, calibrated, share_p)
                    st["P"][pi] = _kalman_discount_step(P, d, hl, rh, cap, fit_intercept)

        # scales from the stats BEFORE this row (all ones, and no
        # centering, with `standardize` off: the state is the coefficient)
        scales = _kalman_scales(st, kt, off, standardize)
        ok = usable(st) if standardize else np.ones(kt, dtype=bool)
        zs = z.copy()
        if standardize and off == 0:
            for j in range(kt):
                zs[j] = z[j] / scales[j]
        elif standardize:
            for j in range(off, kt):
                zs[j] = (z[j] - st["mean"][j]) / scales[j]

        weight_sum[i] = st["W"]
        ready = st["W"] >= min_weight
        # The model's own prediction, which its own statistics fold -- on
        # every row, or where `min_weight` holds learning back, on the rows
        # it lets out; what is emitted waits for `min_weight` and, besides,
        # for each target's own weight (review 2026-09-12, S2) -- a gate on
        # the output, not on the model.
        p_own = np.full(m, np.nan)
        if ready or not holds:
            for j in range(m):
                if st["wj"][j] > 0.0 and np.diag(st["P"][0 if share_p else j]).any():
                    p_own[j] = zs @ st["beta"][j]
                    if ready and st["wj"][j] >= min_weight:
                        pred[i, j] = p_own[j]
                        if not np.isnan(Y[i, j]):
                            resid[i, j] = Y[i, j] - pred[i, j]
                        if spans:
                            forecast[i, j] = _kalman_ref_forecasts(
                                st,
                                j,
                                zs,
                                spans,
                                hl,
                                rh,
                                q,
                                obs_var,
                                p0,
                                units,
                                calibrated,
                                share_p,
                                fit_intercept,
                            )

        # Each observed target's innovation squared, before any update: the
        # noise before there is a residual variance (CC4). NaN where the row
        # does not observe the target, and a square that is not finite sizes
        # nothing.
        seen = ~np.isnan(Y[i]) & (w[i] > 0.0)
        e2 = np.where(seen, (Y[i] - st["beta"] @ zs) ** 2, np.nan)
        e2 = np.where(np.isfinite(e2), e2, np.nan)
        first_shared = float(np.nanmean(e2)) if np.isfinite(e2).any() else 0.0
        # Under ``share_p`` every target's noise is the mean residual
        # variance over the targets that have one, as the row arrives, read
        # once, before any target's update moves its own (review round 4,
        # CC3; review round 5, A1).
        have = st["sig2"][st["sig2"] > 0.0]
        shared_s2 = float(have.mean()) if have.size else 0.0
        noise = np.zeros(m)
        for j in range(m):
            if obs_var is not None:
                noise[j] = obs_var
            else:
                s2 = shared_s2 if share_p else st["sig2"][j]
                if s2 > 0.0:
                    noise[j] = s2
                elif share_p:
                    noise[j] = first_shared * (w[i] if calibrated else 1.0)
                else:
                    first = e2[j] if np.isfinite(e2[j]) else 0.0
                    noise[j] = first * (w[i] if calibrated else 1.0)

        # The squared innovations a standardized prior is sized from.
        if standardize and obs_var is None and not units:
            for pi in range(n_p):
                mine = [
                    e2[j]
                    for j in range(m)
                    if (share_p or j == pi) and np.isfinite(e2[j]) and e2[j] > 0.0
                ]
                if mine and len(st["basis"][pi]) < 3:
                    st["basis"][pi].append((sum(mine) / len(mine), w[i]))

        # Priors and tied-instant tracking, per covariance, on observed rows.
        same_instant = [False] * n_p
        for pi in range(n_p):
            informs = seen.any() if share_p else seen[pi]
            if not informs:
                continue
            same_instant[pi] = st["observed_at_instant"][pi]
            st["observed_at_instant"][pi] = True
            sigma2 = noise[0 if share_p else pi]
            mine = list(range(m)) if share_p else [pi]
            w_n = sum(st["wn"][j] for j in mine)
            w_bar_held = sum(st["wj"][j] for j in mine) / w_n if w_n > 0.0 else 1.0
            w_bar = (w_bar_held if w_n > 0.0 else w[i]) if calibrated else 1.0
            P = st["P"][pi]
            if standardize:
                if units:
                    for a in range(off, kt):
                        if P[a, a] == 0.0 and ok[a]:
                            P[a, a] = p0 / w_bar
                else:
                    r = (
                        obs_var
                        if obs_var is not None
                        else _weighted_median_over_chi2(st["basis"][pi])
                    )
                    if p0 * r > 0.0 and np.isfinite(p0 * r):
                        for a in range(kt):
                            if P[a, a] == 0.0 and ok[a]:
                                P[a, a] = p0 * r / w_bar
            elif units:
                if not np.diag(P).any():
                    diag = np.full(kt, p0 / w_bar)
                    diag[:off] = 0.0
                    P = np.diag(diag)
            elif not np.diag(P).any() and sigma2 > 0.0:
                P = np.eye(kt) * (p0 * sigma2 / w_bar)
            st["P"][pi] = P

        shared_take = None
        # A covariance whose intercept is still diffuse, read before any
        # target's update moves it.
        is_open = [units and fit_intercept and st["P"][pi][0, 0] == 0.0 for pi in range(n_p)]
        for j in range(m):
            pi = 0 if share_p else j
            if not seen[j]:
                # A null target and a zero weight alike: no update, and time
                # passes for both weights (review 2026-09-12, S9).
                st["wj"][j] *= lam
                st["wsig"][j] *= lam
                st["wn"][j] *= lam
                continue
            sigma2 = noise[j]
            r_inn = 1.0 if units else sigma2
            pz = st["P"][pi] @ zs
            s_inn = zs @ pz + r_inn / w[i]
            # The row's predictive variance in units of the noise.
            s_row = s_inn / r_inn if r_inn > 0.0 else np.nan
            if r_inn > 0.0 and s_inn > 0.0:
                gain = pz / s_inn
                err = Y[i, j] - zs @ st["beta"][j]
                if units and fit_intercept and (is_open[pi] or st["wj"][j] == 0.0):
                    # The diffuse intercept's gain: the whole innovation.
                    st["beta"][j][0] += err
                    err = 0.0
                if not is_open[pi]:
                    st["beta"][j] = st["beta"][j] + gain * err
                if is_open[pi]:
                    # The exact step of a prior diffuse in the intercept.
                    diffuse = st["P"][pi].copy()
                    diffuse[0, 0] = s_inn
                    diffuse[0, 1:] = -pz[1:]
                    diffuse[1:, 0] = -pz[1:]
                    if share_p:
                        shared_take = st["P"][0] - diffuse
                    else:
                        st["P"][pi] = diffuse
                elif share_p:
                    # Every target reads ``P`` as the row found it; ``P``
                    # takes the row once, after them (task 204).
                    u = np.outer(gain, pz)
                    shared_take = 0.5 * (u + u.T)
                else:
                    P_new = st["P"][pi] - np.outer(gain, pz)
                    st["P"][pi] = 0.5 * (P_new + P_new.T)
            # sigma2's weight ages on this row whether or not it has a
            # prediction to add a squared residual from (N6, as kalman.rs).
            aged = lam * st["wsig"][j]
            st["wsig"][j] = aged
            if not np.isnan(p_own[j]):
                r = Y[i, j] - p_own[j]
                if calibrated:
                    ws_new = aged + 1.0
                    st["sig2"][j] = (aged * st["sig2"][j] + r * r / s_row) / ws_new
                else:
                    ws_new = aged + w[i]
                    st["sig2"][j] = (aged * st["sig2"][j] + w[i] * r * r) / ws_new
                st["wsig"][j] = ws_new
            st["wj"][j] = lam * st["wj"][j] + w[i]
            new_instant = not (same_instant[pi] and st["wn"][j] > 0.0)
            st["wn"][j] = lam * st["wn"][j] + (1.0 if new_instant else 0.0)
        if shared_take is not None:
            P_new = st["P"][0] - shared_take
            st["P"][0] = 0.5 * (P_new + P_new.T)

        # EW stats update last
        mean_before = st["mean"].copy()
        W_new = lam * st["W"] + w[i]
        if W_new > 0.0:  # a zero-weight first row is 0/0 (hard rule 9)
            a = lam * st["W"] / W_new
            b = w[i] / W_new
            st["mean"] = a * st["mean"] + b * z
            st["raw"] = a * st["raw"] + b * np.outer(z, z)
        st["W"] = W_new

        # The state follows the stats to their new coordinates (tasks 206
        # and 211): from the first row, after every row that moved them.
        if standardize and w[i] > 0.0:
            moved = _kalman_scales(st, kt, off, standardize)
            A = np.eye(kt)
            for j in range(off, kt):
                A[j, j] = moved[j] / scales[j]
                if fit_intercept:
                    A[0, j] = (st["mean"][j] - mean_before[j]) / scales[j]
            held = np.array(
                [
                    any(P[j, j] != 0.0 for P in st["P"]) or (st["beta"][:, j] != 0.0).any()
                    for j in range(kt)
                ]
            )
            diag = np.diag(A)[off:][held[off:]]
            shift = np.abs(A[0, off:][held[off:]]) if fit_intercept else np.zeros(0)
            within = bool(np.all(diag <= 1024.0) and np.all(diag >= 1.0 / 1024.0)) and bool(
                np.all(shift <= 1024.0)
            )
            if within:
                beta2 = st["beta"] @ A.T
                P2 = [0.5 * (M + M.T) for M in (A @ P @ A.T for P in st["P"])]
                if np.isfinite(beta2).all() and all(np.isfinite(P).all() for P in P2):
                    st["beta"], st["P"] = beta2, P2

        # Coefficients back in original units, read with the stats as they
        # stand after the row: the scales and the means of one moment, the
        # ones the next row is standardized with, so ``coef`` applied to the
        # next row's features is its prediction. This unscaled with the
        # scales from before the row and centred with the means after it, a
        # mix no fit has, off by up to 0.38 (docs/PLAN.md task 97).
        after = _kalman_scales(st, kt, off, standardize)
        for j in range(m):
            if not standardize:
                coef[i, j] = st["beta"][j]
                continue
            c = np.zeros(kt)
            c[off:] = st["beta"][j][off:] / after[off:]
            if fit_intercept:
                c[0] = st["beta"][j][0] - c[off:] @ st["mean"][off:]
            coef[i, j] = c

    out = {"pred": pred, "resid": resid, "weight_sum": weight_sum, "coef": coef}
    if spans:
        out["forecast"] = forecast
    return out


def _kalman_ref_forecasts(
    st, j, zs, spans, hl, rh, q, obs_var, p0, units, calibrated, share_p, fit_intercept
):
    """``kalman_ref``'s forecasts for target ``j`` at ``spans`` (its
    docstring), from the state after the row's transition and ageing."""
    m = len(st["sig2"])
    pi = 0 if share_p else j
    w_bar = _kalman_scale_of(st, pi, m, share_p, calibrated)
    noise = _kalman_readiness_noise(st, pi, obs_var, share_p)
    P, b = st["P"][pi], st["beta"][j]
    sized = np.diag(P) != 0.0
    is_open = units and fit_intercept and P[0, 0] == 0.0
    off = 1 if fit_intercept else 0
    rows = []
    for s in spans:
        with np.errstate(divide="ignore", invalid="ignore"):
            phi = np.where(np.isinf(rh), 1.0, np.exp2(-s / rh))
            theta = np.log(2.0) / rh
            bar = np.where(np.isinf(rh), s, -np.expm1(-theta * s) / theta)
        mean = float(zs @ (phi * b))
        area = float(zs @ (bar * b))
        if q is not None:
            qv = (
                np.asarray(q, dtype=float) / noise
                if units and noise > 0.0 and np.isfinite(noise)
                else (np.zeros_like(hl) if units else np.asarray(q, dtype=float))
            )
            active = sized.copy()
            if is_open and off > 0:
                active[:off] = False
            Pt = P * np.outer(phi, phi) + np.diag(
                np.where(active, qv * _kalman_ou_factor(rh, s), 0.0)
            )
        else:
            cap = _kalman_prior_cap(st, pi, m, p0, obs_var, units, calibrated, share_p)
            Pt = _kalman_discount_step(P, s, hl, rh, cap, fit_intercept)
        quad = float(zs @ Pt @ zs)
        if obs_var is not None:
            var = quad + obs_var / w_bar
        elif units:
            var = noise * (quad + 1.0 / w_bar)
        else:
            var = quad + noise
        rows.append((mean, area, var))
    return np.array(rows)


def _leans(present, kt, intercept):
    """Whether a quantile fit has left its warm-up: the expected estimation
    variance of a new row, ``(own + slopes n / (n - k - 1)) / n`` over ``n``
    rows (``own`` the intercept's 1, ``slopes`` the other coefficients),
    is at most 1 (review 584, X2-1)."""
    dof = present - kt - 1.0
    if not dof > 0.0:
        return False
    own = 1.0 if intercept else 0.0
    slopes = kt - 1 if intercept else kt
    return own + slopes * present / dof <= present


def _mean_cdf(c, w):
    """The mean of the normal's ``Φ`` over ``[c - w, c + w]``."""

    def integral(u):
        return u * special.ndtr(u) + math.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)

    return (integral(c + w) - integral(c - w)) / (2.0 * w)


def _band_centre(tau, z, w):
    """Where a check loss at ``tau`` smoothed over ``±w`` settles on normal noise."""
    return optimize.brentq(lambda c: _mean_cdf(c, w) - tau, z - w, z + w, xtol=1e-14)


def _band_share(tau, z, w):
    """The share of the errors the band about that point holds."""
    c = _band_centre(tau, z, w)
    lo, hi = (w - c, -w - c) if tau > 0.5 else (c + w, c - w)
    return special.ndtr(lo) - special.ndtr(hi)


@functools.cache
def _band_enters(tau, kt, intercept, eps):
    """The rows a fit needs, and the least at which a band of them shifts the
    solution by no more than two standard errors of it."""
    own, slopes = (1.0, kt - 1.0) if intercept else (0.0, float(kt))
    need = 1.0
    if slopes > 0.0:
        need = optimize.brentq(
            lambda n: own / n + slopes / (n - kt - 1.0) - 1.0, kt + 1.0 + 1e-9, 1e7, xtol=1e-13
        )
    z = special.ndtri(tau)
    density = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    def over(w):
        error = math.sqrt(kt * tau * (1.0 - tau) * _band_share(tau, z, w) / need) / density
        return abs(_band_centre(tau, z, w) - z) - 2.0 * error

    widest = 6.0 if over(6.0) <= 0.0 else optimize.brentq(over, 0.01, 6.0)
    return need, need / _band_share(tau, z, max(widest, min(eps, 6.0)))


def quantile_band(tau, kt, intercept, eps, n):
    """``(w_h, tau_h)`` of a quantile fit of ``kt`` coefficients at ``n`` rows by
    Kish's size, or ``None`` where it takes least-squares rows: the band as
    ``rp.spec.quantile``'s docstring defines it."""
    need, enters = _band_enters(tau, kt, intercept, eps)
    if not n >= enters:
        return None
    z = special.ndtri(tau)
    q = max(abs(z), math.sqrt(2.0))
    phi = math.exp(-0.5 * q * q) / math.sqrt(2.0 * math.pi)
    w = max(eps, min(1.0, (3.0 * kt / (q * q * phi * n)) ** (1.0 / 3.0)))
    if n * _band_share(tau, z, w) < need:
        w = optimize.brentq(lambda v: n * _band_share(tau, z, v) - need, w, 8.0, xtol=1e-13)
    return w, _mean_cdf(z, w)


def _row_update(
    y, pred, scale, weight, present, aged, kt, loss, delta, tau, eps, intercept=True, kish=None
):
    """What a row does to a target's accumulators, mirroring `robust.rs`'s
    `row_update` (docs/PLAN.md section 4.5).

    Huber reweights the row, bounded by 1. The quantile loss takes one Newton
    step on the check loss smoothed by a uniform kernel of half-width
    ``eps * scale``, linearised at the fit the row was scored with and run at the band's
    level ``tau_h``: inside the band a least-squares row with target
    ``y + 2h(tau_h - 1/2)``, outside it ``2h * psi(r) * z`` into the
    cross-moment and no weight in the Gram at all.
    Until the fit's predictions are known to within the noise over the rows
    the target was present on (``kish``, Kish's size of their weights, each
    row's decay its frequency, ``(Σ λᵃ ω)² / Σ λᵃ ω²``, their decayed count at
    equal weights; :func:`_leans`), and until there is a band to draw
    (:func:`quantile_band`, at ``present``, the Kish size of the decayed
    weights), every row is an ordinary least-squares one. A band holding under
    one row per coefficient (``aged``, its weight
    decayed to the row, in rows of the target's mean weight) is a fit the data
    has left behind, and takes least-squares rows until it holds rows again.
    Both are counts, so a weight's scale reaches neither (docs/PLAN.md task
    147).

    ``scale`` is ``None`` while the target has no residual scale (no
    residual yet, or every one so far exactly zero): Huber then has nothing
    to draw its cut in and down-weights nothing, and the quantile loss has no
    band to draw and takes a least-squares row, as in its warm-up (task 177).

    Returns ``(kind, value, target)``: ``("fit", weight, target)`` or
    ``("nudge", nudge, (curvature, zero))``: the row's secant curvature
    ``w s psi(r) / (r - t0)`` and the target its smoothed score is 0 at,
    ``y - t0``, with ``t0 = -2h(tau_h - 1/2)``.
    """
    if loss == "huber":
        if np.isnan(pred) or scale is None:
            return "fit", weight, y
        cut = delta * scale
        a = abs(y - pred)
        return "fit", weight * (1.0 if (a <= cut or a == 0.0) else cut / a), y
    n = present if kish is None else kish
    if np.isnan(pred) or not _leans(n, kt, intercept) or aged < kt or scale is None:
        return "fit", weight, y
    drawn = quantile_band(tau, kt, intercept, eps, present)
    if drawn is None:
        return "fit", weight, y
    width, tau = drawn
    h = scale * width
    r = y - pred
    if abs(r) < h:
        return "fit", weight / (2.0 * width), y + 2.0 * h * (tau - 0.5)
    nudge = weight * scale * (tau if r > 0.0 else tau - 1.0)
    t0 = -2.0 * h * (tau - 0.5)
    return "nudge", nudge, (nudge / (r - t0), y - t0)


#: ``Φ⁻¹(3/4)``: ``median|e| / NORMAL_Q3`` is the normal's standard deviation.
NORMAL_Q3 = 0.6744897501960817


def _sketch_bucket(v: float) -> int:
    """DDSketch's bucket of a positive normal value, as ``EwQuantile``
    reads it from the float's bits: ``v = m · 2^e`` with ``m`` in ``[1, 2)``
    lands in ``64 e + ⌊64 (m − 1)⌋``. ``math.frexp`` gives ``m/2`` and
    ``e + 1``, exactly."""
    m, e = math.frexp(v)
    return 64 * (e - 1) + math.floor((2.0 * m - 1.0) * 64.0)


def _sketch_value_at(y: float) -> float:
    e = math.floor(y)
    if e + 1023 >= 2047:
        return math.inf
    return (1.0 + (y - e)) * 2.0**e


def _sketch_representative(k: int) -> float:
    """The value a bucket reports: ``2 lo hi / (lo + hi)`` of its bounds,
    the ratio taken an octave down where the top bound overflows."""
    y0, y1 = k / 64.0, (k + 1) / 64.0
    lo, hi = _sketch_value_at(y0), _sketch_value_at(y1)
    r = lo / hi if math.isfinite(hi) else _sketch_value_at(y0 - 1.0) / _sketch_value_at(y1 - 1.0)
    return lo * (2.0 / (1.0 + r))


class EwMedian:
    """The exponentially weighted median of non-negative values on
    DDSketch's buckets (``stats.rs``'s ``EwQuantile`` at 0.5), written from
    its definition: every bucket's weight decays by the row's factor, a value
    adds its weight to its bucket, and the median is the representative of
    the first bucket, ascending, at which the cumulative weight reaches half
    the total. A value below the smallest normal float counts as 0; a weight
    of 0 or a value that is not finite adds nothing. The core keeps the decay
    as one factor beside the buckets; here each bucket is multiplied.

    Every sketch a spec builds is anchored, its values bucketed in units of
    an anchor ``a``, ``v / a`` capped at the largest float, the median read
    ``a`` times the bucket's representative (task 278); no anchor is chosen
    from the values one pass sees, so a sketch no refit anchors keeps the
    grid fixed at ``a = 1``, the fixed buckets (task 323). A refit's rebuilt
    sketch is anchored at its residuals' weighted median, ``anchor=``."""

    def __init__(self, anchor: float = 1.0) -> None:
        self.w: dict[int | None, float] = {}
        self.anchor = anchor

    def age(self, lam: float) -> None:
        for key in self.w:
            self.w[key] *= lam

    def add(self, v: float, weight: float) -> None:
        if not (v >= 0.0 and math.isfinite(v) and weight > 0.0 and math.isfinite(weight)):
            return
        if v >= sys.float_info.min:
            v = min(v / self.anchor, sys.float_info.max)
        key = None if v < sys.float_info.min else _sketch_bucket(v)
        self.w[key] = self.w.get(key, 0.0) + weight

    def get(self) -> float | None:
        total = sum(self.w.values())
        if not total > 0.0:
            return None
        acc = 0.0
        for key in sorted(self.w, key=lambda k: -math.inf if k is None else k):
            acc += self.w[key]
            if acc >= 0.5 * total:
                if key is None:
                    return 0.0
                q = _sketch_representative(key)
                return q * self.anchor
        return None

    def scale(self) -> float | None:
        """The MAD scale, ``median / Φ⁻¹(3/4)``, once it is above 0."""
        q = self.get()
        if q is None:
            return None
        s = q / NORMAL_Q3
        return s if 0.0 < s < math.inf else None


def _sketch_bucket32(v: float) -> int:
    """32-bins/octave DDSketch bucket of a positive normal value (``SignedEwQuantile``)."""
    m, e = math.frexp(v)
    return 32 * (e - 1) + math.floor((2.0 * m - 1.0) * 32.0)


def _sketch_edge32(k: int) -> float:
    """The lower edge of bucket ``k``."""
    return math.ldexp(1.0 + (k % 32) / 32.0, k // 32)


def _sketch_representative32(k: int) -> float:
    """Representative value of a 32-bins/octave bucket."""
    y0, y1 = k / 32.0, (k + 1) / 32.0
    lo, hi = _sketch_value_at(y0), _sketch_value_at(y1)
    r = lo / hi if math.isfinite(hi) else _sketch_value_at(y0 - 1.0) / _sketch_value_at(y1 - 1.0)
    return lo * (2.0 / (1.0 + r))


class SignedEwIqr:
    """Signed exponentially weighted centered-MAD sketch matching ``SignedEwQuantile(32, 6)``."""

    def __init__(self, neg_anchor: float = 1.0, pos_anchor: float = 1.0) -> None:
        self.neg: dict[int, float] = {}
        self.zero: float = 0.0
        self.pos: dict[int, float] = {}
        self.neg_anchor = neg_anchor
        self.pos_anchor = pos_anchor

    def age(self, lam: float) -> None:
        for k in self.neg:
            self.neg[k] *= lam
        self.zero *= lam
        for k in self.pos:
            self.pos[k] *= lam

    def add(self, v: float, weight: float) -> None:
        if not (math.isfinite(v) and weight > 0.0 and math.isfinite(weight)):
            return
        a = abs(v)
        if a < sys.float_info.min:
            self.zero += weight
            return
        if v < 0.0:
            s = min(a / self.neg_anchor, sys.float_info.max)
            if s < sys.float_info.min:
                self.zero += weight
            else:
                k = _sketch_bucket32(s)
                self.neg[k] = self.neg.get(k, 0.0) + weight
        else:
            s = min(a / self.pos_anchor, sys.float_info.max)
            if s < sys.float_info.min:
                self.zero += weight
            else:
                k = _sketch_bucket32(s)
                self.pos[k] = self.pos.get(k, 0.0) + weight

    def quantile(self, p: float) -> float | None:
        total = sum(self.neg.values()) + self.zero + sum(self.pos.values())
        if not total > 0.0:
            return None
        target = p * total
        acc = 0.0
        for k in sorted(self.neg, reverse=True):
            acc += self.neg[k]
            if acc >= target:
                return -(_sketch_representative32(k) * self.neg_anchor)
        acc += self.zero
        if acc >= target:
            return 0.0
        for k in sorted(self.pos):
            acc += self.pos[k]
            if acc >= target:
                return _sketch_representative32(k) * self.pos_anchor
        return None

    def scale(self) -> float | None:
        m = self.quantile(0.5)
        if m is None:
            return None
        items: list[tuple[float, float]] = []
        for k, w in self.neg.items():
            if w > 0.0:
                items.append((abs(-(_sketch_representative32(k) * self.neg_anchor) - m), w))
        if self.zero > 0.0:
            items.append((abs(m), self.zero))
        for k, w in self.pos.items():
            if w > 0.0:
                items.append((abs(_sketch_representative32(k) * self.pos_anchor - m), w))
        total = sum(w for _, w in items)
        if not total > 0.0:
            return None
        items.sort(key=lambda t: t[0])
        acc = 0.0
        for d, w in items:
            acc += w
            if acc >= 0.5 * total:
                s = d / NORMAL_Q3
                return s if 0.0 < s < math.inf else None
        return None


def _times(a: tuple[float, int], b: tuple[float, int]) -> tuple[float, int]:
    """``a * b`` for products kept as ``m * 2**k``, ``m`` in ``[1/2, 1)``:
    the mantissas' product, one rounding, brought back by ``frexp``."""
    m, e = math.frexp(a[0] * b[0])
    return m, a[1] + b[1] + e


def _pow(x: float, n: int) -> tuple[float, int]:
    """``x ** n`` by squaring in the same parts."""
    out, base = (0.5, 1), math.frexp(x)
    while n > 0:
        if n & 1:
            out = _times(out, base)
        base = _times(base, base)
        n >>= 1
    return out


class HeldMedian:
    """The refit buffer's exact MAD while the refit waits (``held_median.rs``),
    written from its definition: row ``i`` held at ``r_i = w_i / D_i``,
    ``D_i`` the product of the scale's decays to it kept as ``m * 2**k``
    (``frexp`` after each product, a run of equal decays by squaring), at
    ``r_i * 2**(K - k_i)`` for a reference exponent ``K`` that every weight
    is rescaled by ``2**-512`` with once ``K - k`` reaches 512; the median
    the first ``|e|``, ascending (ties in arrival order), at which the
    running sum of ``r`` reaches half their sum, both summed in that order
    one addition at a time."""

    def __init__(self, signed: bool = False) -> None:
        self.d: tuple[float, int] = (0.5, 1)
        self.base = self.d
        self.ref: int | None = None
        self.rows: list[list[float]] = []
        self.signed = signed
        # The run of ageings lengthened: its decays and the rows before it.
        self.run_key: tuple | None = None
        self.count = 0

    def decay(self, lam: float) -> None:
        self.d = _times(self.d, math.frexp(lam))
        self.base = self.d

    def age(self, lam: float, lam_s: float) -> None:
        """A row that only aged the target: a run, lengthened while its two
        decays repeat after the same learned rows."""
        if not self.rows:
            return
        key = (lam, lam_s, len(self.rows))
        if key == self.run_key:
            self.count += 1
        else:
            self.run_key, self.count, self.base = key, 1, self.d
        self.d = _times(self.base, _pow(lam_s, self.count))

    def insert(self, e: float | None, w: float) -> None:
        """A learned row, after its decay; ``e`` ``None`` where the scale
        took none (the row is still held, at no weight)."""
        ok = e is not None and math.isfinite(e) and (self.signed or e >= 0.0) and w > 0.0
        if not ok:
            self.rows.append([0.0, 0.0])
            return
        k = self.d[1]
        ref = k if self.ref is None else self.ref
        steps = (ref - k) // 512
        for _ in range(min(steps, 5)):
            for r in self.rows:
                r[1] *= 2.0**-512
        self.ref = ref - steps * 512
        self.rows.append([e, w / self.d[0] * 2.0 ** (self.ref - k)])

    def scale(self) -> float | None:
        """The median over ``Φ⁻¹(3/4)`` (unsigned) or ``IQR / (2 Φ⁻¹(3/4))`` (signed)."""
        rows = sorted((r for r in self.rows if r[1] > 0.0), key=lambda r: r[0])
        total = 0.0
        for _, v in rows:
            total += v
        if not total > 0.0:
            return None
        if self.signed:
            med = None
            acc = 0.0
            for e, v in rows:
                acc += v
                if acc >= 0.5 * total:
                    med = e
                    break
            if med is None:
                return None
            devs = sorted(((abs(e - med), v) for e, v in rows), key=lambda t: t[0])
            acc = 0.0
            for d, v in devs:
                acc += v
                if acc >= 0.5 * total:
                    s = d / NORMAL_Q3
                    return s if 0.0 < s < math.inf else None
            return None
        acc = 0.0
        for e, v in rows:
            acc += v
            if acc >= 0.5 * total:
                s = e / NORMAL_Q3
                return s if 0.0 < s < math.inf else None
        return None


def window_quantile(spans: list[tuple[float, float, float]], p: float, size: float) -> float:
    """The weighted quantile averaged over the ranks ``[p - h, p + h]``, ``h =
    min(1 / (2 size), p, 1 - p)``, of ``(low, high, weight)`` rows, each
    weight lying evenly between its two values: at a point where they are one."""
    spans = sorted((s for s in spans if s[2] > 0.0), key=lambda s: s[0] + s[1])
    total = sum(w for _, _, w in spans)
    h = min(0.5 / size, p, 1.0 - p)
    cum = seen = out = 0.0
    for lo, hi, w in spans:
        a, b = max(cum, (p - h) * total), min(cum + w, (p + h) * total)
        if b > a:
            seen += b - a
            out += (b - a) * (lo + (hi - lo) * (0.5 * (a + b) - cum) / w)
        cum += w
    return out / seen


def _served_share(d: float, tau: float, size: float) -> float:
    """``max(0, 1 - tau (1 - tau) / (size d²))``."""
    noise = tau * (1.0 - tau) / size
    return 1.0 - noise / (d * d) if d * d > noise else 0.0


def share_below_fit(resid: np.ndarray, weight: np.ndarray, size: float) -> float:
    """The share of the weight under 0, each residual's spread evenly to either
    side of it by half the mean distance of the nearest ``1 / size`` of the
    weight at other values; half on each side for one at 0 with no other."""
    row, under = weight.sum() / size, 0.0
    for at, w in zip(resid, weight, strict=True):
        far = np.abs(resid - at)
        order = np.argsort(far, kind="stable")
        order = order[far[order] > 0.0]
        cum = np.cumsum(weight[order])
        took = np.clip(row - (cum - weight[order]), 0.0, weight[order])
        if took.sum() > 0.0:
            wide = took @ far[order] / took.sum()
            under += w * min(max(0.5 - at / wide, 0.0), 1.0)
        else:
            under += w * (0.5 if at == 0.0 else float(at < 0.0))
    return under / weight.sum()


def held_level(resid: np.ndarray, weight: np.ndarray, kt: int, tau: float) -> float:
    """What a quantile fit of ``kt`` coefficients is off its level by, from
    the residuals at it of the rows it was made of: their weighted
    ``tau``-quantile (:func:`window_quantile`), by the share
    (:func:`_served_share`) that ``d = F(0) - tau`` leaves it, over ``1 - kt /
    m``, ``m`` Kish's size of their weights, what such a fit shrinks its rows'
    residuals by; 0 up to ``m = kt + 1``, and where the quantile is on ``d``'s
    side of 0. ``F`` is :func:`share_below_fit`."""
    m = weight.sum() ** 2 / (weight @ weight) if len(weight) else 0.0
    if m <= kt + 1.0:
        return 0.0
    resid, weight = resid[weight > 0.0], weight[weight > 0.0]
    d = share_below_fit(resid, weight, m) - tau
    q = window_quantile([(r, r, v) for r, v in zip(resid, weight, strict=True)], tau, m)
    if q * d >= 0.0:
        return 0.0
    return _served_share(d, tau, m) * q / (1.0 - kt / m)


class LevelStore(SignedEwIqr):
    """The residuals a quantile fit's level is read from once no row is held:
    each at ``r + omega``, ``omega`` what the fit has moved by since the start
    at the features' mean. The sketch's buckets are fine about ``origin``, so
    it holds ``r + omega - origin``, and ``origin`` moves to ``omega`` once
    they are a median absolute deviation apart, every bucket's weight spread
    evenly between its edges."""

    def __init__(self) -> None:
        super().__init__()
        self.moved = 0.0
        self.sums = (0.0, 0.0)

    def age(self, lam: float) -> None:
        super().age(lam)
        self.sums = (lam * self.sums[0], lam * lam * self.sums[1])

    def add(self, v: float, weight: float) -> None:
        if math.isfinite(v) and weight > 0.0:
            super().add(v + self.moved, weight)
            self.sums = (self.sums[0] + weight, self.sums[1] + weight * weight)

    def follow(self, by: float, mad: float | None) -> None:
        self.moved += by
        if abs(self.moved) <= (mad or 0.0):
            return
        old, by = self.edges(), -self.moved
        zero, self.zero, self.neg, self.pos, self.moved = self.zero, 0.0, {}, {}, 0.0
        super().add(by, zero)
        for lo, hi, w in old:
            self.spread(lo + by, hi + by, w)

    def edges(self) -> list[tuple[float, float, float]]:
        neg = [(-_sketch_edge32(k + 1), -_sketch_edge32(k), w) for k, w in self.neg.items()]
        pos = [(_sketch_edge32(k), _sketch_edge32(k + 1), w) for k, w in self.pos.items()]
        return neg + pos

    def spread(self, lo: float, hi: float, w: float) -> None:
        if lo < 0.0 < hi:
            self.spread(lo, 0.0, w * -lo / (hi - lo))
            self.spread(0.0, hi, w * hi / (hi - lo))
            return
        side, (near, far) = (self.neg, (-hi, -lo)) if hi <= 0.0 else (self.pos, (lo, hi))
        # Nothing further under the far end than the band is wide has a
        # bucket of its own.
        first = _sketch_bucket32(max(near, far / 4096.0))
        for k in range(first, _sketch_bucket32(far) + 1):
            a = near if k == first else _sketch_edge32(k)
            part = (min(_sketch_edge32(k + 1), far) - a) / (far - near)
            if part > 0.0:
                side[k] = side.get(k, 0.0) + w * part

    def level(self, tau: float) -> float:
        if not self.sums[0] > 0.0:
            return 0.0
        size, at = self.sums[0] ** 2 / self.sums[1], self.moved
        spans = [*self.edges(), (0.0, 0.0, self.zero)]
        total = sum(w for _, _, w in spans)
        under = sum(w * min(max((at - lo) / (hi - lo), 0.0), 1.0) for lo, hi, w in self.edges())
        under += self.zero * (0.5 if at == 0.0 else float(at > 0.0))
        share = _served_share(under / total - tau, tau, size)
        return share * (window_quantile(spans, tau, size) - at) if share > 0.0 else 0.0


def level_of_state(
    state: dict, x: np.ndarray, y: np.ndarray, weight: np.ndarray, tau: float, by: float
) -> float:
    """The level of a saved ``quantile`` fit of one target were the fit ``by``
    higher: read by the definitions above from what the state holds, its
    buckets and the point they are read at, or, while the refit's rows are
    held, from the residuals of the rows learned."""
    store = state["level"][0]
    sketch, beta = store["sketch"], np.array(state["beta"][0])
    halves = [(side, np.array(sketch[side]["buckets"])) for side in ("neg", "pos")]
    total = sketch["zero"] + sum(w.sum() for _, w in halves)
    if not total > 0.0:
        fit = beta[0] + x @ beta[1:] + by
        return held_level(y - fit, weight, len(beta), tau)
    spans, at = [(0.0, 0.0, sketch["zero"])], store["moved"] + by
    for side, held in halves:
        unit, lo = sketch[side]["anchor"], sketch[side]["lo"]
        for k, w in enumerate(held, lo):
            near, far = unit * _sketch_edge32(k), unit * _sketch_edge32(k + 1)
            spans.append((near, far, w) if side == "pos" else (-far, -near, w))
    under = sum(w * min(max((at - a) / (b - a), 0.0), 1.0) for a, b, w in spans[1:])
    under += spans[0][2] * float(at > 0.0)
    size = 1.0 / store["per_row"]
    share = _served_share(under / total - tau, tau, size)
    return share * (window_quantile(spans, tau, size) - at) if share > 0.0 else 0.0


def robust_ref(
    X: np.ndarray,
    Y: np.ndarray,
    dclock: np.ndarray,
    w: np.ndarray,
    reset: np.ndarray | None = None,
    half_life: float = 300.0,
    loss: str = "huber",
    huber_delta: float = 1.345,
    quantile: float = 0.5,
    quantile_eps: float | None = None,
    ridge: float | None = None,
    standardize: bool = False,
    fit_intercept: bool = True,
    min_weight: float | None = None,
    gap_cap: float = np.inf,
    huber_scale: str = "mad",
    huber_scale_half_life: float | None = None,
    refit_rows: int = 0,
) -> dict[str, np.ndarray]:
    """Huber / quantile oracle (docs/PLAN.md section 4.5).

    ``refit_rows`` is the spec's ``huber_refit_rows`` or
    ``quantile_refit_rows``: while a target has learned fewer rows than it,
    its MAD is read exactly from the ``|e|`` of the rows it learned, their
    weighted median at the weights the scale's clock has left them over
    ``Φ⁻¹(3/4)``, as the refit's buffer holds them (task 323). The refit
    itself is not modelled: a stream that reaches the count is refused.

    Huber's cut is drawn in ``huber_scale``'s scale: ``"mad"``, an
    :class:`EwMedian` of ``|e|`` over ``Φ⁻¹(3/4)`` per target, fed and aged as
    ``sigma2_j`` is, or ``"rms"``, ``sqrt(sigma2_j)``; both age on
    ``huber_scale_half_life``, the model's ``half_life`` unless given (task
    271). The quantile band reads the same MAD, on the model's clock (task
    278, D-Q).

    ``min_weight`` withholds the output alone: the model's own prediction,
    from the fit solved after every row from the first, is what its
    statistics fold, from the row its target has been present on a row per
    coefficient with weight, the model's own floor, on (task 278, D10).

    A quantile's emitted prediction is the fit's plus the level its residuals
    say it is off by (a least-squares row, :func:`_row_update`, fits the
    conditional mean): :func:`held_level` of every row learned while the
    refit waits, at the fit as it stands, and :class:`LevelStore`'s without a
    refit. It is NaN until the fit is known to within the noise at the rows'
    Kish size ``(Σ λᵃ ω)² / Σ (λᵃ ω)²``. ``coef`` here is the solve's own,
    without the level.

    Both losses read each row's *prior* residual, so both stay out-of-sample;
    what they do with it is :func:`_row_update`'s. Because the weights are per
    target, ``S`` is per target here (unlike ewridge, which shares one). Four
    details that matter for agreement:

    - the robust weight scales the accumulator update, but ``sigma2_j`` is
      updated with the *raw* row weight, so the scale estimate is not itself
      shrunk by the reweighting;
    - ``sigma2_j``'s weight ages on every row the model sees, a null target, a
      row of weight 0 and a row with no prediction included (review
      2026-09-12, S13 and N6); ``sigma2_j`` itself moves only on a row with a
      prediction and a weight above 0, so a row of weight 0, a quantile nudge
      among them, moves it by nothing, not by a rounding (review 2026-10-05,
      CC5). The weight aged only on the rows that moved ``sigma2_j`` here
      until task 177, up to 4.6e-2 from the bank on streams with rows of
      weight 0;
    - a row whose robust weight is zero still decays the accumulator;
    - a quantile row outside the band decays the accumulators and adds its
      nudge to the cross-moment, which is a mean, so the nudge enters divided
      by the target's decayed weight (review 2026-09-12, N9).

    Under the default ridge (``ridge=None`` without ``standardize``; PLAN 1088
    and 1089) the features' scales take each learned row at the curvature it
    brings the fit, a least-squares row's weight, huber's reweighted one, and
    outside the quantile band the secant of the smoothed score, ``w s psi(r) /
    (r - t0)``. A row outside the band whose own step would pass the place its
    score is 0, curvature times leverage over the band's weight above 1,
    enters the Gram at that curvature with that place as its target, and not
    the band's weight. The solve is ``b + ridge A^-1 b``, ``b`` the ridge's
    own solution. The size of a solve's own error, within which the models take
    a residual for 0, is not modeled: a stream compared here has a scale far
    past it. ``robust/resolution_tests.rs`` holds that part to an LU.
    """
    n, k = X.shape
    m = Y.shape[1]
    off = 1 if fit_intercept else 0
    kt = k + off
    scaled = standardize or ridge is None
    curved = ridge is None and not standardize
    ridge_val = 1e-6 if ridge is None else float(ridge)
    eps_val = 1e-6 if quantile_eps is None else float(quantile_eps)
    is_quantile = loss == "quantile"
    if min_weight is None:
        min_weight = float(kt)
    if reset is None:
        reset = np.zeros(n, dtype=bool)

    pred = np.full((n, m), np.nan)
    resid = np.full((n, m), np.nan)
    weight_sum = np.full(n, np.nan)
    coef = np.full((n, m, kt), np.nan)

    def init():
        return {
            "W": np.zeros(m),
            "mean": [np.zeros(kt) for _ in range(m)],
            # Centred co-moments and cross-moments, by the weighted Welford
            # recursion `EwCov::update` and `Robust::step` take: `C = E[(z −
            # m)(z − m)']`, `c = E[(z − m)(y − ȳ)]`, `ȳ` beside them. They were
            # the raw `E[z z']` and `E[z·y]`, which the solve centred by
            # subtraction and so lost `level²·ε` (review 2026-09-18, S2).
            "C": [np.zeros((kt, kt)) for _ in range(m)],
            "c": [np.zeros(kt) for _ in range(m)],
            "ybar": np.zeros(m),
            "wj": np.zeros(m),
            "wband": np.zeros(m),
            # The rows each target was present on, at their raw weights: the
            # per-target gate's number (the second review's F1).
            "wobs": np.zeros(m),
            # The same rows counted one each: what the warm-up and the band's
            # floor read (task 147).
            "nobs": np.zeros(m),
            # Their weights' squares, decayed alike: Kish's size of the rows,
            # ``wobs² / wsq``, is what the warm-up reads (PLAN 651).
            "wsq": np.zeros(m),
            # Decayed squared weights Σ (λ^a w)^2 for quantile's true Kish size.
            "vsq": np.zeros(m),
            # The rows with weight each target was present on, to the
            # model's floor of a row per coefficient.
            "seen": np.zeros(m),
            "sig2": np.zeros(m),
            "wsig": np.zeros(m),
            "mad": [EwMedian() for _ in range(m)],
            "iqr": [SignedEwIqr() for _ in range(m)],
            "level": [LevelStore() for _ in range(m)],
            # Under a refit, every row learned: features, target, weight.
            "learned": [[] for _ in range(m)],
            # While the refit waits: each learned row's one-pass |e| (huber)
            # or signed e (quantile) at its weight on the scale's clock.
            "held": [HeldMedian(signed=is_quantile) for _ in range(m)],
            # EW count of observations under the RAW row weights: the
            # accumulators are scaled by the IRLS weights, the count is not.
            "w_raw": 0.0,
            "beta": None,
            "pending": 0.0,
            # Under `standardize`, each target's features' weight, means and
            # second moments about them over every row it is learned on,
            # decayed as `wobs` (review 2026-11-23, REG-18), and the scales
            # they gave at its last row inside the band.
            "sw": np.zeros(m),
            "smean": [np.zeros(X.shape[1]) for _ in range(m)],
            "svar": [np.zeros(X.shape[1]) for _ in range(m)],
            "over": [None for _ in range(m)],
        }

    def spread_update(j, x, lam, wt):
        w_new = lam * st["sw"][j] + wt
        if w_new <= 0.0:
            st["sw"][j] = w_new
            return
        a, b = lam * st["sw"][j] / w_new, wt / w_new
        d = x - st["smean"][j]
        st["svar"][j] = a * st["svar"][j] + a * b * d * d
        st["smean"][j] = st["smean"][j] + b * d
        st["sw"][j] = w_new

    def spread_scales(j):
        if fit_intercept:
            v = st["svar"][j]
            return np.where(v > 0.0, np.sqrt(np.maximum(v, 0.0)), 0.0)
        raw = st["svar"][j] + st["smean"][j] ** 2
        return np.where(raw > 0.0, np.sqrt(np.maximum(raw, 0.0)), 0.0)

    def served(j):
        """What a quantile's emitted prediction adds to its fit's, NaN where
        the fit is not known to within the noise."""
        v = st["vsq"][j]
        n = st["wobs"][j] ** 2 / v if v > 0.0 else st["nobs"][j]
        if not _leans(n, kt, fit_intercept):
            return np.nan
        if refit_rows == 0:
            return st["level"][j].level(quantile)
        zs, ys, ws = (np.array(a) for a in zip(*st["learned"][j], strict=True))
        return held_level(ys - zs @ st["beta"][j], ws, kt, quantile)

    st = init()
    for i in range(n):
        if reset[i]:
            st = init()
        if np.isnan(X[i]).any():
            st["pending"] += dclock[i]
            continue
        z = np.concatenate(([1.0], X[i])) if fit_intercept else X[i].copy()
        d = min(dclock[i] + st["pending"], gap_cap)
        st["pending"] = 0.0
        lam = 0.5 ** (d / half_life)
        lam_s = lam if huber_scale_half_life is None else 0.5 ** (d / huber_scale_half_life)
        mad = loss == "quantile" or huber_scale == "mad"

        weight_sum[i] = st["w_raw"]
        ready = st["w_raw"] >= min_weight
        # The model's own prediction, which its own statistics fold whatever
        # `min_weight` says; what is emitted waits for the weight, and for
        # each target's own (review 2026-09-12, S2) -- a gate on the output,
        # not on the model.
        p_own = np.full(m, np.nan)
        if st["beta"] is not None:
            for j in range(m):
                if st["wj"][j] >= np.finfo(float).tiny and st["seen"][j] >= kt:
                    p_own[j] = z @ st["beta"][j]
                    if ready and st["wobs"][j] >= min_weight:
                        pred[i, j] = p_own[j] + (served(j) if is_quantile else 0.0)
                        if not np.isnan(Y[i, j]):
                            resid[i, j] = Y[i, j] - pred[i, j]

        for j in range(m):
            present = lam * st["wobs"][j]
            rows = lam * st["nobs"][j]
            # sigma2's weight ages on every row the model sees (S13, N6), on
            # the scale's clock, and so does the MAD's sketch.
            st["wsig"][j] *= lam_s
            st["mad"][j].age(lam_s)
            st["iqr"][j].age(lam_s)
            st["level"][j].age(lam)
            st["learned"][j] = [(a, b, lam * c) for a, b, c in st["learned"][j]]
            if np.isnan(Y[i, j]):
                st["held"][j].age(lam, lam_s)
                st["W"][j] *= lam
                st["wj"][j] *= lam
                st["wband"][j] *= lam
                st["wobs"][j] = present
                st["nobs"][j] = rows
                st["wsq"][j] *= lam
                st["vsq"][j] *= lam * lam
                if scaled or is_quantile:
                    spread_update(j, X[i], lam, 0.0)
                continue
            st["wobs"][j] = present + (w[i] if w[i] > 0.0 else 0.0)
            st["nobs"][j] = rows + (1.0 if w[i] > 0.0 else 0.0)
            squares = lam * st["wsq"][j]
            st["wsq"][j] = squares + (w[i] * w[i] if w[i] > 0.0 else 0.0)
            kish = min(rows, present * (present / squares)) if squares > 0.0 else rows
            v_squares = (lam * lam) * st["vsq"][j]
            st["vsq"][j] = v_squares + (w[i] * w[i] if w[i] > 0.0 else 0.0)
            bw_n = present * (present / v_squares) if v_squares > 0.0 else kish
            if not (bw_n > 0.0 and math.isfinite(bw_n)):
                bw_n = kish
            if w[i] > 0.0:
                st["seen"][j] = min(st["seen"][j] + 1.0, kt)
            # The residual scale exists once it is finite and above 0.
            s2 = st["sig2"][j]
            scale = float(np.sqrt(s2)) if 0.0 < s2 < np.inf else None
            if mad:
                scale = st["iqr"][j].scale() if is_quantile else st["mad"][j].scale()
                if refit_rows > 0:
                    scale = st["held"][j].scale()
            aged_w, aged_wj = lam * st["W"][j], lam * st["wj"][j]
            aged_band = lam * st["wband"][j]
            aged_rows = aged_band * (bw_n / present) if present > 0.0 else 0.0
            kind, value, target = _row_update(
                Y[i, j],
                p_own[j],
                scale,
                w[i],
                bw_n if is_quantile else rows,
                aged_rows,
                kt,
                loss,
                huber_delta,
                quantile,
                eps_val,
                fit_intercept,
                kish,
            )
            if scaled or is_quantile:
                held = value if kind == "fit" else target[0]
                held = held if curved else w[i]
                spread_update(j, X[i], lam, held if w[i] > 0.0 and held > 0.0 else 0.0)
            in_band = w[i]
            if kind == "nudge" and curved and w[i] > 0.0 and aged_wj > 0.0:
                move = _band_movement(
                    st["mean"][j],
                    st["C"][j],
                    z,
                    ridge_val,
                    fit_intercept,
                    scaled,
                    st["over"][j],
                )
                if np.isfinite(move) and target[0] * move / aged_wj > 1.0:
                    kind, (value, target), in_band = "fit", target, 0.0
            # The rows the refit's buffer learns: a nudge or a fit of
            # positive weight, at the row's raw weight.
            learns = w[i] > 0.0 and (kind == "nudge" or value > 0.0)
            if refit_rows > 0 and learns:
                st["learned"][j].append((z, Y[i, j], w[i]))
                e = (
                    (Y[i, j] - p_own[j] if is_quantile else abs(Y[i, j] - p_own[j]))
                    if np.isfinite(p_own[j])
                    else None
                )
                st["held"][j].decay(lam_s)
                st["held"][j].insert(e, w[i])
                if len(st["held"][j].rows) >= refit_rows:
                    raise NotImplementedError("robust_ref does not model the refit")
            elif refit_rows > 0:
                st["held"][j].age(lam, lam_s)
            if kind == "nudge":
                st["W"][j] = aged_w
                st["wj"][j] = aged_wj
                st["wband"][j] = aged_band
                if aged_wj > 0.0:
                    # A sum's worth of nudge over the band's weight, centred:
                    # the raw `r += nudge·z/wj` is `ȳ += nudge/wj` and
                    # `c += nudge·(z − m)/wj`, exactly. Bounded so the fit
                    # at the row moves by at most its residual, the step's
                    # effect there being `step·(1 + u'A⁻¹u)`, the row's full
                    # leverage against the solve's own system (review
                    # 2026-09-26, G2; the diagonal of it until 2026-10-05,
                    # TC1b).
                    dev = z - st["mean"][j]
                    move = _band_movement(
                        st["mean"][j],
                        st["C"][j],
                        z,
                        ridge_val,
                        fit_intercept,
                        scaled,
                        st["over"][j],
                    )
                    most = abs(Y[i, j] - p_own[j]) / move if move > 0.0 else np.inf
                    step = value / aged_wj
                    if abs(step) > most:
                        step = np.copysign(most, step)
                    st["c"][j] = st["c"][j] + step * dev
                    st["ybar"][j] += step
            else:
                ww = value
                if not np.isfinite(ww) or ww <= 0.0:
                    st["W"][j] = aged_w
                    st["wj"][j] = aged_wj
                    st["wband"][j] = aged_band
                    continue
                W_new = aged_w + ww
                a, b = aged_w / W_new, ww / W_new
                # Deviations from the means before the row.
                d = z - st["mean"][j]
                dy = target - st["ybar"][j]
                st["C"][j] = a * st["C"][j] + a * b * np.outer(d, d)
                st["c"][j] = a * st["c"][j] + a * b * d * dy
                st["mean"][j] = st["mean"][j] + b * d
                st["ybar"][j] += b * dy
                st["W"][j] = W_new
                st["wj"][j] = aged_wj + ww
                st["wband"][j] = aged_band + in_band
                # The scales move with the band, at the rows that move it.
                if scaled:
                    st["over"][j] = spread_scales(j)

            # sigma2 moves on a row with a prediction and a weight, and a row
            # of weight 0 moves it by nothing (CC5); its weight is aged above.
            if not np.isnan(p_own[j]) and w[i] > 0.0:
                rr = Y[i, j] - p_own[j]
                ws_new = st["wsig"][j] + w[i]
                st["sig2"][j] = (st["wsig"][j] * st["sig2"][j] + w[i] * rr * rr) / ws_new
                st["wsig"][j] = ws_new
                st["mad"][j].add(abs(rr), w[i])
                st["iqr"][j].add(rr, w[i])
                st["level"][j].add(rr, w[i])

        st["w_raw"] = lam * st["w_raw"] + w[i]

        beta = np.zeros((m, kt))
        for j in range(m):
            if st["wj"][j] > 0.0:
                beta[j] = _solve_centred(
                    st["mean"][j],
                    st["C"][j],
                    st["c"][j],
                    st["ybar"][j],
                    ridge_val,
                    fit_intercept,
                    scaled,
                    st["over"][j],
                    refined=curved,
                )
        if is_quantile and st["beta"] is not None:
            for j in range(m):
                by = beta[j] - st["beta"][j]
                centre = np.r_[np.ones(off), st["smean"][j]]
                s = st["iqr"][j].scale()
                st["level"][j].follow(float(by @ centre), s and s * NORMAL_Q3)
        st["beta"] = beta
        coef[i] = beta

    return {"pred": pred, "resid": resid, "weight_sum": weight_sum, "coef": coef}


def _scales(band_var, over, standardize):
    """The scales a standardized solve divides by (review 2026-11-23,
    REG-18): each feature's from its moments over every row the target was
    learned on (``over``, as they stood at the target's last row inside the
    band; 0 where they gave none), and the band's where they give none.
    Unstandardized, 1. ``band_var`` is the band Gram's variance with an
    intercept, its raw second moment without."""
    if not standardize:
        return np.ones(len(band_var))
    band = np.sqrt(np.maximum(band_var, 0.0))
    if over is None or len(over) == 0:
        return band
    over = np.asarray(over, dtype=float)
    return np.where(over > 0.0, over, band)


def _band_movement(mean, C, z, ridge, fit_intercept, standardize, over=None):
    """The row's prediction moved per unit nudge step at the next solve:
    `1 + u'A^-1 u` with an intercept (u the scaled centred deviations over
    the kept features), `u'A^-1 u` through the origin (u the scaled raw
    values), A the solve's own system, ridge included. A kept column with no
    spread on which the row deviates moves it without bound."""
    if fit_intercept:
        Cf = C[1:, 1:]
        dev = (z - mean)[1:]
        var = np.diag(Cf)
        s = _scales(var, over, standardize)
        keep = s > 1e-12
        if np.any(keep & (var <= 0.0) & (dev != 0.0)):
            return np.inf
        if not keep.any():
            return 1.0
        A = Cf[np.ix_(keep, keep)] / np.outer(s[keep], s[keep]) + ridge * np.eye(keep.sum())
        u = dev[keep] / s[keep]
        return 1.0 + float(u @ np.linalg.solve(A, u))
    raw = C + np.outer(mean, mean)
    var = np.diag(raw)
    s = _scales(var, over, standardize)
    keep = s > 0.0
    if np.any(keep & (var <= 0.0) & (z != 0.0)):
        return np.inf
    if not keep.any():
        return 0.0
    A = raw[np.ix_(keep, keep)] / np.outer(s[keep], s[keep]) + ridge * np.eye(keep.sum())
    u = z[keep] / s[keep]
    return float(u @ np.linalg.solve(A, u))


def _solve_centred(
    mean: np.ndarray,
    C: np.ndarray,
    c: np.ndarray,
    ybar: float,
    ridge: float,
    fit_intercept: bool,
    standardize: bool,
    over: np.ndarray | None = None,
    refined: bool = False,
) -> np.ndarray:
    """`Robust::solve` on centred moments (review 2026-09-18, S2).

    With an intercept: the slopes from the centred system, `(C_ff/(s s') +
    ridge I) b = c_f/s`, `s` the feature standard deviations when
    standardized and 1 otherwise, then `beta_0 = ȳ − m_f · beta_f`. Through
    the origin nothing can absorb a level, so the raw system is the fit
    asked for: `E[z z'] = C + m m'` and `E[z·y] = c + m·ȳ`, scaled by the
    raw second-moment diagonals when standardized. ``refined`` gives back the
    first order of what the ridge took, ``b + ridge A^-1 b``."""
    kt = len(mean)

    def solved(A, rhs):
        b = np.linalg.solve(A, rhs)
        return b + ridge * np.linalg.solve(A, b) if refined else b

    if fit_intercept:
        Cf, cf, mf = C[1:, 1:], c[1:], mean[1:]
        s = _scales(np.diag(Cf), over, standardize)
        keep = s > 1e-12
        beta = np.zeros(kt)
        if keep.any():
            A = Cf[np.ix_(keep, keep)] / np.outer(s[keep], s[keep]) + ridge * np.eye(keep.sum())
            beta[1:][keep] = solved(A, cf[keep] / s[keep]) / s[keep]
        beta[0] = ybar - mf @ beta[1:]
        return beta
    raw = C + np.outer(mean, mean)
    r = c + mean * ybar
    s = _scales(np.diag(raw), over, standardize)
    keep = s > 0.0
    beta = np.zeros(kt)
    if keep.any():
        A = raw[np.ix_(keep, keep)] / np.outer(s[keep], s[keep]) + ridge * np.eye(keep.sum())
        beta[keep] = solved(A, r[keep] / s[keep]) / s[keep]
    return beta


def ftrl_ref(
    X: np.ndarray,
    Y: np.ndarray,
    dclock: np.ndarray,
    w: np.ndarray,
    reset: np.ndarray | None = None,
    half_life: float = float("inf"),
    alpha: float = 0.1,
    beta: float = 1.0,
    l1: float = 0.0,
    l2: float = 0.0,
    fit_intercept: bool = True,
    min_weight: float = 10.0,
    strict_binary: bool = False,
    loss: str = "logistic",
    gap_cap: float = np.inf,
    max_step: float | None = None,
) -> dict[str, np.ndarray]:
    """FTRL-proximal oracle (docs/PLAN.md section 4.6, McMahan 2013), for the
    logistic loss and the squared one (E18).

    Without decay the rate is river's ``(beta + sqrt(n)) / alpha``, which the
    proximal steps telescope to (with ``l1`` and ``l2`` on the slopes only,
    leaving the intercept unpenalized at every half-life). Under a half-life
    round 0's proximal weight ``beta / alpha`` starts in ``d`` and ages with
    every other round's proximal weight, while ``n`` (squared gradients) ages
    by ``owed ** 2`` so ``sqrt(n)`` ages at the same rate ``owed`` as ``z``
    and ``d``::

        lam^(t - t_0) (beta / (2 alpha)) |b|^2
            + sum_s lam^(t - t_s) (g_s . b + sigma_s / 2 |b - b_s|^2)
            + l1 |b_slopes|_1 + (l2 / 2) |b_slopes|^2

    over the rows ``s`` that taught it, so the rate is ``d + l2`` on slopes
    and ``d`` on the intercept. A row that teaches the target nothing (a
    null target, a weight of 0, a label ``strict_binary`` refuses) leaves
    ``n``, ``z`` and ``d``, and the fit read from them, as the last row that
    taught it left them; leading non-teaching rows before a target's first
    teaching row do not age round 0's ``beta / alpha``. ``pred_j`` waits for
    the target's own weight, the rows that carried it (a label
    ``strict_binary`` refuses does not), decayed, to reach ``min_weight``
    (hard rule 8, docs/PLAN.md task 115 (d)); ``weight_sum`` is every row's.

    The gradient reads a row's weight over the weights' own size
    ``u = sum(lam^a w) / sum(lam^a)`` of the rows that taught the target,
    the row in (docs/PLAN.md task 788), kept here as the model keeps it:
    by the recursion ``own_size_after`` over the target's decayed weight,
    aged with ``z``: ``g_i = (p - y) z_i w / u``. The ratio of the two sums
    is the same number but for its rounding, and one ulp of ``u`` moves a
    squared-loss prediction under a half-life by 1.5e-10 of itself.
    """
    n, k = X.shape
    m = Y.shape[1]
    off = 1 if fit_intercept else 0
    kt = k + off
    if reset is None:
        reset = np.zeros(n, dtype=bool)
    forgets = np.isfinite(half_life)

    pred = np.full((n, m), np.nan)
    resid = np.full((n, m), np.nan)
    weight_sum = np.full(n, np.nan)
    coef = np.full((n, m, kt), np.nan)

    def init():
        return {
            "n": np.zeros((m, kt)),
            "z": np.zeros((m, kt)),
            "d": np.full((m, kt), beta / alpha) if forgets else np.zeros((m, kt)),
            "w_sum": 0.0,
            "w_target": np.zeros(m),
            # Per target, the clock since the last row that taught it.
            "since": np.zeros(m),
            "taught_any": np.zeros(m, dtype=bool),
            "pending": 0.0,
            "u_num": np.zeros(m),
            "u_mean": np.ones(m),
        }

    def weights(st, j):
        out = np.zeros(kt)
        for i in range(kt):
            zi = st["z"][j, i]
            l1_i, l2_i = (0.0, 0.0) if (fit_intercept and i == 0) else (l1, l2)
            if forgets:
                if abs(zi) > l1_i:
                    rate = st["d"][j, i] + l2_i
                    out[i] = -(zi - np.sign(zi) * l1_i) / rate if rate > 0 else 0.0
            elif abs(zi) > l1_i:
                rate = (beta + np.sqrt(st["n"][j, i])) / alpha
                out[i] = -(zi - np.sign(zi) * l1_i) / (rate + l2_i) if (rate + l2_i) > 0 else 0.0
        return out

    st = init()
    for i in range(n):
        if reset[i]:
            st = init()
        if np.isnan(X[i]).any():
            st["pending"] += dclock[i]
            continue
        z = np.concatenate(([1.0], X[i])) if fit_intercept else X[i].copy()
        d = min(dclock[i] + st["pending"], gap_cap)
        st["pending"] = 0.0
        lam = math.exp2(-d / half_life) if forgets else 1.0

        for j in range(m):
            if st["taught_any"][j]:
                st["since"][j] += d

        weight_sum[i] = st["w_sum"]

        for j in range(m):
            ready = st["w_target"][j] >= min_weight
            # The fit as the last row that taught the target left it.
            b = weights(st, j)
            coef[i, j] = b
            # A plain left fold, the kernel's sum: Python's `sum` of floats
            # is compensated from 3.12 on (Neumaier), so it rounds the dot
            # once where the fold rounds each add.
            raw = 0.0
            for zi, bi in zip(z, b, strict=True):
                raw += float(zi * bi)
            if loss == "squared":
                p = raw
            else:
                eta = min(max(raw, -30.0), 30.0)
                p = 1.0 / (1.0 + np.exp(-eta))
            if ready:
                pred[i, j] = p
                if not np.isnan(Y[i, j]):
                    resid[i, j] = Y[i, j] - p
            if np.isnan(Y[i, j]) or w[i] <= 0.0:
                continue
            yb = Y[i, j]
            if loss == "logistic":
                if strict_binary:
                    if yb not in (0.0, 1.0):
                        continue
                else:
                    yb = min(max(yb, 0.0), 1.0)
            # The row teaches: the sums age by the clock since the last row
            # that taught the target, one factor of the whole of it.
            if st["taught_any"][j]:
                owed = math.exp2(-st["since"][j] / half_life) if forgets else 1.0
                st["since"][j] = 0.0
                st["n"][j] *= owed * owed
                st["z"][j] *= owed
                st["d"][j] *= owed
                st["u_num"][j] *= owed
            st["u_mean"][j] = own_size_after(st["u_mean"][j], st["u_num"][j], w[i])
            st["taught_any"][j] = True
            st["u_num"][j] += w[i]
            w_rel = w[i] / st["u_mean"][j]
            err = p - yb
            use_fisher = loss == "logistic" and forgets
            eff_cap = (1.0 if use_fisher else math.inf) if max_step is None else max_step
            fisher_var = p * (1.0 - p)
            for ii in range(kt):
                # In the kernel's order: under the Fisher information the
                # row's weight joins the feature first, `err·(z·w)` and
                # `v·(zw·zw)`; otherwise the error does, `(err·z)·w`. The
                # orders agree to an ulp; a decayed squared-loss fit
                # amplifies an ulp to 1e-10 and past within 400 rows.
                if use_fisher:
                    zw = z[ii] * w_rel
                    g_raw = err * zw
                    info = fisher_var * (zw * zw)
                else:
                    g_raw = err * z[ii] * w_rel
                    info = g_raw * g_raw
                n_new = st["n"][j, ii] + info
                s = (np.sqrt(n_new) - np.sqrt(st["n"][j, ii])) / alpha
                d_new = st["d"][j, ii] + s
                if math.isfinite(eff_cap):
                    l2_i = 0.0 if (fit_intercept and ii == 0) else l2
                    rate_new = (
                        (d_new + l2_i) if forgets else ((beta + np.sqrt(n_new)) / alpha + l2_i)
                    )
                    g_cap = eff_cap * rate_new
                    g = min(max(g_raw, -g_cap), g_cap)
                else:
                    g = g_raw
                st["z"][j, ii] += g - s * b[ii]
                st["n"][j, ii] = n_new
                st["d"][j, ii] = d_new
        st["w_sum"] = lam * st["w_sum"] + w[i]
        for j in range(m):
            y = Y[i, j]
            refused = loss == "logistic" and strict_binary and y not in (0.0, 1.0)
            carried = not np.isnan(y) and not refused
            st["w_target"][j] = lam * st["w_target"][j] + (w[i] if carried else 0.0)

    return {"pred": pred, "resid": resid, "weight_sum": weight_sum, "coef": coef}


def seqtest_ref(
    Y: np.ndarray,
    w: np.ndarray | None = None,
    reset: np.ndarray | None = None,
    min_weight: float = 0.0,
) -> dict[str, np.ndarray]:
    """Sequential sign test oracle (docs/ENHANCEMENTS.md E42): per target,
    two Kelly bettors with a Krichevsky-Trofimov stake on the sign counts.

    ``Y`` is ``(n, m)`` with NaN for a null. Per row and target, with the
    counts *before* the row and ``s`` the sign of ``Y[i, j]``::

        lam_pos = max(0, (n_pos - n_neg) / (n_pos + n_neg + 1))
        lam_neg = max(0, (n_neg - n_pos) / (n_pos + n_neg + 1))
        log_e_pos += log1p(lam_pos * s);  log_e_neg += log1p(-lam_neg * s)

    A null, zero (or NaN) value bets nothing and counts nothing; a weight of
    0 skips the row; any other weight is one trial and counts itself toward
    ``weight_sum``. No decay, so no clock. ``reset[i]`` restarts the state before
    row ``i`` (a session change under ``session_gap="reset"``, a backwards
    clock of at least ``restart_after_step_back``). Outputs are the state
    before the row, NaN while ``weight_sum < min_weight`` (``weight_sum`` always).
    """
    import math

    n, m = Y.shape
    if w is None:
        w = np.ones(n)
    if reset is None:
        reset = np.zeros(n, dtype=bool)
    log_e_pos = np.full((n, m), np.nan)
    log_e_neg = np.full((n, m), np.nan)
    n_pos = np.full((n, m), np.nan)
    n_neg = np.full((n, m), np.nan)
    weight_sum = np.full(n, np.nan)

    def init():
        return {
            "pos": np.zeros(m),
            "neg": np.zeros(m),
            "lp": np.zeros(m),
            "ln": np.zeros(m),
            "w": 0.0,
        }

    st = init()
    for i in range(n):
        if reset[i]:
            st = init()
        weight_sum[i] = st["w"]
        if st["w"] >= min_weight:
            log_e_pos[i] = st["lp"]
            log_e_neg[i] = st["ln"]
            n_pos[i] = st["pos"]
            n_neg[i] = st["neg"]
        if not w[i] > 0.0:
            continue
        for j in range(m):
            y = Y[i, j]
            if np.isnan(y) or y == 0.0:
                continue
            s = 1.0 if y > 0.0 else -1.0
            n1 = st["pos"][j] + st["neg"][j] + 1.0
            lam_pos = max(0.0, (st["pos"][j] - st["neg"][j]) / n1)
            lam_neg = max(0.0, (st["neg"][j] - st["pos"][j]) / n1)
            st["lp"][j] += math.log1p(lam_pos * s)
            st["ln"][j] += math.log1p(-lam_neg * s)
            if s > 0.0:
                st["pos"][j] += 1.0
            else:
                st["neg"][j] += 1.0
        st["w"] += w[i]
    return {
        "log_e_pos": log_e_pos,
        "log_e_neg": log_e_neg,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "weight_sum": weight_sum,
    }
