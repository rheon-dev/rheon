"""Reference (oracle) implementations for model paths `tests/reference.py`
does not reach, written from the documented objective and semantics rather
than ported from the core.

The models whose state is a sum -- :func:`lasso_paths_ref`,
:func:`ewridge_paths_ref`, :func:`rls_paths_ref` -- are recomputed **from the
raw rows** at the moment each statistic is needed, where
`tests/reference.py` runs each model's own recursion longhand: each past row
at its weight ``w * 0.5 ** (age / half_life)``, the age read on the capped
clock the decay uses. That makes them independent of the mean-form
recursion as well as of the solver, and it is what lets a ``window`` be
written from its definition -- the rows whose age is less than ``window``
(at most it under ``closed="both"``), nothing else -- instead of from the
snapshot subtraction the core uses to get there. The models that keep no
sums -- :func:`pa_ref`, :func:`sgd_ref`, :func:`holt_ref` -- are their
builders' update equations, written out.

Conventions shared with the core (docs/PLAN.md sections 3 and 13, CLAUDE.md
hard rules 2, 8 and 9):

- A row with a null feature is skipped: every output NaN, nothing learned,
  and its clock step folds into the next accepted row's, which
  ``gap_cap`` caps.
- ``weight_sum`` is the weight before the row's update and before its own decay,
  so its ages are counted from the last accepted row; under a ``window`` it
  is the weight inside the window, as seen from there.
- A zero-weight row teaches nothing and counts in no clock: the reference
  steps over the stream without it.
"""

from __future__ import annotations

import numpy as np

from reference import EwMedian, LevelStart, _enet_descent, _enet_exact, resize_due


def _within(horizon: float, closed: str):
    """The rows a window of ``horizon`` holds, by their ages: less than it
    under ``closed=\"right\"``, the default, at most it under ``\"both\"``
    (docs/PLAN.md task 196)."""
    if closed == "right":
        return lambda ages: ages < horizon
    return lambda ages: ages <= horizon


class WindowRing:
    """A window's ring of snapshots, written from its documented rule
    (``crates/rheon-core/src/window.rs``, the ``snapshot_every``,
    ``max_rows_between_snapshots``, ``closed`` and ``window_budget``
    docstrings), holding each snapshot as the row it precedes: the window
    is the rows from the ring's front snapshot on.

    - **The read** (PLAN 688). A window is cut at the row read, at that
      row's own clock, before it is learned: :meth:`read` drops every
      snapshot that has left the window there, so the front is the oldest
      snapshot inside it. Where none is inside, the window reads as empty.
    - **Cadence.** A learned row takes a snapshot when it is the first, when
      its clock is ``every`` past the newest snapshot's, when it is ``cap``
      rows past it (every learned row counts, weight 0 included), or, whatever
      the cadence, when the newest snapshot has left the window (the read
      before it then found the window empty). With neither ``every`` nor
      ``cap`` -- or ``every == 0`` or ``cap == 1`` -- every row.
    - **The edge.** A snapshot has left once it is more than ``window`` old,
      or exactly that old under ``closed="right"``.
    - **Thinning.** Past ``capacity`` snapshots (a thinning budget over a
      snapshot's bytes) the ring keeps the newest and every second one before
      it, and doubles both cadences (none stays none), until it fits. It
      thins as it takes a snapshot, after the read has dropped what has left.
    """

    def __init__(
        self,
        window: float,
        *,
        every: float | None = None,
        cap: int | None = None,
        closed: str = "right",
        capacity: int | None = None,
    ) -> None:
        if every == 0 or cap == 1 or (every is None and cap is None):
            self.spacing, self.rows = np.inf, 1.0
        else:
            self.spacing = np.inf if every is None else float(every)
            self.rows = np.inf if cap is None else float(cap)
        self.window, self.closed, self.capacity = window, closed, capacity
        self.ring: list[tuple[int, float]] = []
        self.since = np.inf
        self.thinned = 0
        self.learned = 0

    def _left(self, now: float, then: float) -> bool:
        age = now - then
        return age > self.window or (self.closed == "right" and age == self.window)

    def read(self, clock: float) -> int:
        """Read the window at the model's ``clock``, the row read's own:
        the first row of the window there, the number of rows learned (an
        empty window) where no snapshot is inside it."""
        self.ring = [e for e in self.ring if not self._left(clock, e[1])]
        return self.front

    def learn(self, row: int, clock: float) -> None:
        """Learn ``row`` at the model's ``clock``, which :meth:`read` has
        read the window at."""
        self.since += 1
        self.learned = row + 1
        newest = self.ring[-1][1] if self.ring else None
        if (
            newest is None
            or self.since >= self.rows
            or clock - newest >= self.spacing
            or self._left(clock, newest)
        ):
            self.since = 0
            self.ring.append((row, clock))
            while self.capacity is not None and len(self.ring) > max(self.capacity, 1):
                n = len(self.ring)
                self.ring = [e for j, e in enumerate(self.ring) if (n - 1 - j) % 2 == 0]
                self.rows *= 2
                self.spacing *= 2
                self.thinned += 1

    def step(self, row: int, clock: float) -> int:
        """Read the window at row ``row``'s ``clock``, then learn the row:
        the first row of the window the row read."""
        start = self.read(clock)
        self.learn(row, clock)
        return start

    @property
    def front(self) -> int:
        """The first row of the window as the last read cut it, and any row
        learned since: the number of rows learned where it holds none."""
        return self.ring[0][0] if self.ring else self.learned


def window_starts(clock: np.ndarray, window: float, **ring: object) -> np.ndarray:
    """:class:`WindowRing` run over every row of ``clock`` (the model's own
    clock, each row learned): entry ``i`` is the first row of the window row
    ``i`` reads, cut at its own clock before it is learned (PLAN 688), so row
    ``i`` reads rows ``starts[i]`` to ``i - 1`` -- none where ``starts[i]`` is
    ``i``. The ring as the last row left it, which a field read after the
    stream reads, is rows ``starts[n - 1]`` to ``n - 1``."""
    r = WindowRing(window, **ring)  # type: ignore[arg-type]
    return np.array([r.step(i, float(c)) for i, c in enumerate(clock)], dtype=int)


def _weighted_mean(v: np.ndarray, om: np.ndarray) -> np.ndarray:
    return (om[:, None] * v).sum(axis=0) / om.sum()


def _held(x: np.ndarray, om: np.ndarray) -> np.ndarray:
    """The columns that hold one value on every row of positive weight: no
    spread at all, which is what a variance of exactly zero means. Tested on
    the values, not on a variance recomputed from them, where the weighted
    mean of equal values can miss them by an ulp and leave a variance of
    ulp squared (docs/PLAN.md task 94)."""
    rows = x[om > 0.0]
    if rows.shape[0] == 0:
        return np.zeros(x.shape[1], dtype=bool)
    return (rows == rows[0]).all(axis=0)


def lasso_paths_ref(
    X: np.ndarray,
    Y: np.ndarray,
    dclock: np.ndarray,
    w: np.ndarray,
    lasso_path: list[float],
    *,
    l1_ratio: float = 1.0,
    half_life: float = np.inf,
    select_half_life: float | None = None,
    min_weight: float | list[float] | None = None,
    solve_every: float | None = None,
    max_rows_between_solves: int | None = None,
    gap_cap: float = np.inf,
    window_size: float | None = None,
    closed: str = "right",
    snapshot_every: float | None = None,
    max_rows_between_snapshots: int | None = None,
    fit_intercept: bool = True,
    target_gaps: str = "own_rows",
    tol: float = 1e-14,
    min_weight_holds_learning: bool = False,
) -> dict[str, np.ndarray]:
    """The ``lasso`` builder's path over several targets, null targets,
    ``target_gaps``, ``window_size``, ``fit_intercept=False`` and
    ``lam_selected`` (docs/PLAN.md section 4.3 and task 81, the ``lasso`` and
    ``ewridge`` docstrings).

    **The fit.** Each solve fits every path point ``l`` of every target
    ``j`` from the rows learned so far, each at ``w * 0.5 ** (age /
    half-life)`` with the age counted from the solve's row, minimising::

        1/2 b'Cb - c'b + l1 |b|_1 + l2/2 |b|^2      l1 = l * l1_ratio, l2 = l * (1 - l1_ratio)

    by :func:`reference._enet_descent`, from zero to ``tol``. Which rows:

    - ``"own_rows"``: ``C``, ``c``, the means and the scales over the rows the
      target is present on -- the fit of the frame with its nulls dropped;
    - ``"pairwise"``: ``C`` and the scales over every row; ``c`` over the
      target's rows, centred at the target's own means (pandas'
      pairwise-complete covariance). The intercept reads the target's own
      means either way;
    - ``window_size``: of those, only the rows whose age *at the row read*
      is less than ``window_size``, or at most it under ``closed="both"``
      (PLAN 688: the window is cut at the row about to be predicted, while
      every weight is still aged from the newest learned row); under a
      snapshot cadence (``snapshot_every``, ``max_rows_between_snapshots``),
      the rows from the front snapshot of :class:`WindowRing` on, as its
      :meth:`WindowRing.read` cuts it there. The selection errors are cut
      there too.

    With an intercept, ``C`` is the correlation matrix of the centred
    features, ``c_i = cov(x_i, y) / s_i``, ``coef_i = b_i / s_i`` and the
    intercept is ``ybar - m . coef``; a feature whose variance is zero is
    dropped with coefficient 0 (the ``ewridge`` docstring; the ``1e-10``
    threshold ``lasso_ref`` cites went with T-E9), which is to say one that
    holds a single value on every row of the Gram (``_held``). Without one
    nothing is centred: ``C = E[x x'] / (r r')``, ``c_i = E[x_i y] / r_i`` with ``r_i``
    the root mean square, ``coef_i = b_i / r_i``, and a column that is all
    zero is dropped.

    A problem is held only where the smallest eigenvalue of ``C + l2 I`` is
    at least 1e-2, and a target with no weight has no problem to hold; either
    is NaN here, and a row scored with one raises (``lasso_ref``'s rule).
    Under a ``window`` a feature can hold one value on every row inside it --
    one row left, say -- and is dropped there. The core rebuilds a window's
    Gram by subtracting the state at its boundary, which left such a
    variance as rounding noise that it kept, so that the zero-penalty slope
    was noise over noise; each feature's run of equal values now says the
    variance is zero exactly (docs/PLAN.md task 94), and these problems are
    held.

    **Scoring.** Row ``i`` is scored with the last solve before it, target
    ``j`` only once its own weight -- the rows it is present on, at their raw
    weights, decayed, inside the window -- reaches its ``min_weight``
    (scalar or one per target). ``weight_sum`` is the weight of every row.

    **Under a window** (PLAN 688) a solve the schedule brings due on a
    learned row is decided there, by the same tests, and the schedule
    restarts there; its arithmetic runs at the next read, from the window
    cut at that row's clock. A fit solved at a read stays current until a
    row is learned that brings no solve due, and a read while it is current
    solves it again at its own cut; a read that finds the window empty
    withholds, and the next read with rows inside solves. ``coef`` after a
    row that brought a solve due is that solve run at the row's own cut.

    **The schedule** is ``lasso_ref``'s: after the row is learned a solve
    runs when the clock since the last one reaches ``solve_every`` (left out:
    once the weight learned since the last reaches ``ln 2 / 50`` of the weight
    the fit holds under a finite half-life, docs/PLAN.md task 115 (b); every row
    for an infinite one), when
    ``max_rows_between_solves`` rows have gone by, or when there has been
    on the row that brings a target's Gram's Kish size, ``(sum w)**2 / sum
    w**2`` at the decayed weights inside the fit (the window as that row sees
    it), to ``kt``, the model's floor of a row per coefficient, or, past it,
    reaches a target no solve has fit yet. With ``min_weight_holds_learning``
    (the form a state saved before task 278 goes on in) the last rule is
    instead: when there has been none yet and ``weight_sum`` has reached
    ``min_weight``. That rule is written for one target and one threshold;
    with several the reference raises if it is ever the one that decides, so
    a test must let the cadence solve first.

    **``lam_selected``.** Per target, the path point with the least weighted
    sum of squared out-of-sample errors so far, each at ``w * 0.5 ** (age /
    select_half_life)`` (default the half-life) and, under a window, inside it
    -- as it stood before the row. The errors are those of the model's own
    predictions, whatever ``min_weight`` withholds of them, on the rows the
    target is present: from the row the target's Gram's Kish size before it
    reaches ``kt``, inside the window under one (task 278, D10; M7-6). With
    ``min_weight_holds_learning``, those of the predictions ``pred`` shows:
    from the row where the target's own weight reaches its own
    ``min_weight``, so a row its threshold withholds adds none, whatever the
    other targets' thresholds (review 2026-10-05, CA3). Either way an error
    read off a fit the reference does not hold raises. NaN where there is no
    error yet, and where the best two
    are within 1e-9 of each other (a tie is not something to hold a library
    to).

    Returns ``pred`` (n, m, P), ``weight_sum`` (n,), ``w_target`` (n, m), each
    target's weight before the row, ``coef`` (n, m, P, kt), the last solve's
    fit, NaN before the first and on skipped rows, ``lam_selected`` (n, m)
    and ``solved`` (n,).
    """
    n, k = X.shape
    m = Y.shape[1]
    kt = k + 1 if fit_intercept else k
    npath = len(lasso_path)
    path = np.asarray(lasso_path, dtype=float)
    if target_gaps not in ("own_rows", "pairwise"):
        raise ValueError(target_gaps)
    if min_weight is None:
        min_weight = float(kt)
    mp = np.broadcast_to(np.asarray(min_weight, dtype=float), (m,))
    share = np.log(2.0) / 50.0 if solve_every is None and np.isfinite(half_life) else None
    if solve_every is None:
        solve_every = 0.0
    since_w = 0.0
    # An explicit cadence's first period (task 278, "Default cadence first"):
    # until its clock or row count from the start comes due, the default
    # weight rule solves too, and its solves leave that clock and count.
    in_first = share is None and solve_every > 0.0 and not min_weight_holds_learning
    if select_half_life is None:
        select_half_life = half_life
    max_rows = np.inf if max_rows_between_solves is None else max_rows_between_solves
    horizon = np.inf if window_size is None else window_size
    within = _within(horizon, closed)
    single = m == 1 and np.ndim(min_weight) == 0
    cadenced = snapshot_every is not None or max_rows_between_snapshots is not None
    ring = (
        WindowRing(horizon, every=snapshot_every, cap=max_rows_between_snapshots, closed=closed)
        if window_size is not None and cadenced
        else None
    )

    def keep(times: np.ndarray, rows: np.ndarray, t_cut: float) -> np.ndarray:
        """The rows inside the window cut at ``t_cut``, the clock of the row
        read (PLAN 688): by age, or from the ring's front snapshot on, which
        :meth:`WindowRing.read` has cut there."""
        if ring is None:
            return within(t_cut - times)
        return rows >= ring.front

    pred = np.full((n, m, npath), np.nan)
    weight_sum = np.full(n, np.nan)
    w_target = np.full((n, m), np.nan)
    coef = np.full((n, m, npath, kt), np.nan)
    lam_selected = np.full((n, m), np.nan)
    solved = np.zeros(n, dtype=bool)

    def decay(ages: np.ndarray, h: float) -> np.ndarray:
        return np.ones_like(ages) if np.isinf(h) else 0.5 ** (ages / h)

    def kish(upto: int, j: int, t_ref: float) -> float:
        """Kish's size ``(sum w)**2 / sum w**2`` of target ``j``'s Gram over
        the first ``upto`` rows learned, inside the window cut at ``t_ref``,
        at their decayed weights: the target's own rows, or every row under
        ``pairwise``. The model's floor reads it (review 584, M7-6). The
        size is a ratio, the same whichever row the weights are aged from."""
        if upto == 0:
            return 0.0
        tt, ww = np.asarray(T[:upto]), np.asarray(Wr[:upto])
        mine = keep(tt, np.arange(upto), t_ref) & (ww > 0.0)
        if target_gaps == "own_rows":
            mine &= ~np.isnan(np.asarray(Yr[:upto])[:, j])
        om = ww[mine] * decay(t_ref - tt[mine], half_life)
        q = float((om**2).sum())
        return float(om.sum()) ** 2 / q if q > 0.0 else 0.0

    def solve_one(xg, omg, xo, yo, omo) -> tuple[np.ndarray, np.ndarray]:
        """One target's path: the Gram's rows ``xg`` at ``omg``, the target's
        own rows ``xo``, ``yo`` at ``omo``. And the same path for the
        selection, which scores the model's own predictions from the floor's
        row on (task 278, D10), where the first solves are too ill-conditioned
        for the descent from zero to hold: a problem whose ``C + l2 I`` is
        positive definite is read off its optimality conditions there
        (:func:`reference._enet_exact`)."""
        fit = np.full((npath, kt), np.nan)
        sel = np.full((npath, kt), np.nan)
        if omo.sum() <= 0.0:
            return fit, sel
        if fit_intercept:
            mg = _weighted_mean(xg, omg)
            cov = (omg[:, None, None] * np.einsum("ri,rj->rij", xg - mg, xg - mg)).sum(
                axis=0
            ) / omg.sum()
            mo = _weighted_mean(xo, omo)
            ybar = float(omo @ yo / omo.sum())
            cxy = ((omo * (yo - ybar))[:, None] * (xo - mo)).sum(axis=0) / omo.sum()
            var = np.diag(cov)
            kept = np.flatnonzero((var > 0.0) & ~_held(xg, omg))
            s = np.sqrt(var[kept])
            C = cov[np.ix_(kept, kept)] / np.outer(s, s)
            c = cxy[kept] / s
        else:
            raw = (omg[:, None, None] * np.einsum("ri,rj->rij", xg, xg)).sum(axis=0) / omg.sum()
            rxy = ((omo * yo)[:, None] * xo).sum(axis=0) / omo.sum()
            r = np.sqrt(np.diag(raw))
            kept = np.flatnonzero(r > 0.0)
            s = r[kept]
            C = raw[np.ix_(kept, kept)] / np.outer(s, s)
            c = rxy[kept] / s
        floor = np.linalg.eigvalsh(C)[0] if kept.size else np.inf
        off = 1 if fit_intercept else 0
        for p, lam in enumerate(path):
            l1, l2 = lam * l1_ratio, lam * (1.0 - l1_ratio)
            if floor + l2 < 1e-2:
                if floor + l2 <= 1e-12:
                    continue
                b = np.zeros(k)
                b[kept] = _enet_exact(C, c, l1, l2) / s
                sel[p, off:] = b
                if fit_intercept:
                    sel[p, 0] = ybar - mo @ b
                continue
            b = np.zeros(k)
            b[kept] = _enet_descent(C, c, l1, l2, tol) / s
            fit[p, off:] = b
            if fit_intercept:
                fit[p, 0] = ybar - mo @ b
            sel[p] = fit[p]
        return fit, sel

    def solve(t_cut: float, t_ref: float) -> tuple[np.ndarray, np.ndarray]:
        """Every target's path over the rows learned, inside the window cut
        at ``t_cut``, each aged from ``t_ref``: the fit and the selection's."""
        ta, wa, xa, ya = (np.asarray(v) for v in (T, Wr, Xr, Yr))
        ages = t_ref - ta
        inside = keep(ta, np.arange(len(ta)), t_cut)
        om = wa * decay(ages, half_life)
        fit = np.full((m, npath, kt), np.nan)
        sel = np.full((m, npath, kt), np.nan)
        for j in range(m):
            own = inside & ~np.isnan(ya[:, j])
            gram = own if target_gaps == "own_rows" else inside
            fit[j], sel[j] = solve_one(xa[gram], om[gram], xa[own], ya[own, j], om[own])
        return fit, sel

    fit_sel = np.full((m, npath, kt), np.nan)
    # Where the fit stands under a window (PLAN 688): "due", a learned row
    # brought a solve due and no read has run it; "current", solved at the
    # last read and no row learned since; "behind", a row learned since
    # that brought none due. Without a window a solve runs on its row.
    state = "behind"

    # The rows learned so far, and the errors each target has been scored by.
    T: list[float] = []
    Wr: list[float] = []
    Xr: list[np.ndarray] = []
    Yr: list[np.ndarray] = []
    errs: list[list[tuple[float, float, np.ndarray, int]]] = [[] for _ in range(m)]

    fit = None
    t_last, pending = 0.0, 0.0
    since_clock, since_rows, since_w = 0.0, 0, 0.0
    own_pred = np.full((m, npath), np.nan)
    for i in range(n):
        if np.isnan(X[i]).any():
            pending += dclock[i]
            continue
        d = min(dclock[i] + pending, gap_cap)
        pending = 0.0
        t_now = (t_last + d) if T else 0.0
        z = np.concatenate(([1.0], X[i])) if fit_intercept else X[i]
        own_pred[:] = np.nan

        # ---- the read: the window cut at this row's clock (PLAN 688) ----
        if ring is not None:
            ring.read(t_now)
        read_fit, read_sel = fit, fit_sel
        if window_size is not None and T:
            if not keep(np.asarray(T), np.arange(len(T)), t_now).any():
                # Every row learned has left: the read withholds, and the
                # first read with rows inside solves.
                state = "due"
            elif state != "behind":
                read_fit, read_sel = solve(t_now, t_last)
                if w[i] > 0.0:
                    # A row of weight 0 reads a copy, and moves nothing.
                    fit, fit_sel, state = read_fit, read_sel, "current"

        # ---- before the row: every weight is seen from the last accepted row ----
        if T:
            ages = t_last - np.asarray(T)
            inside = keep(np.asarray(T), np.arange(len(T)), t_now)
            om = np.where(inside, np.asarray(Wr) * decay(ages, half_life), 0.0)
            present = ~np.isnan(np.asarray(Yr))
            weight_sum[i] = om.sum()
            w_target[i] = om @ present
        else:
            weight_sum[i] = 0.0
            w_target[i] = 0.0
        for j in range(m):
            # The model predicts the target once ``weight_sum`` reaches the
            # smallest threshold and the target has weight; the output shows
            # it once its own weight reaches its own.
            model = (
                read_fit is not None and w_target[i, j] > 0.0 and weight_sum[i] >= float(np.min(mp))
            )
            if model and w_target[i, j] >= mp[j]:
                p = read_fit[j] @ z
                if np.isnan(p).any():
                    raise ValueError(
                        f"row {i}, target {j} is scored with a fit the reference does not hold"
                    )
                pred[i, j] = p
            if not min_weight_holds_learning:
                # The model's own prediction, which the selection scores
                # from the floor's row whatever `min_weight` withholds.
                scored = (
                    read_fit is not None and w_target[i, j] > 0.0 and kish(len(T), j, t_now) >= kt
                )
                own_pred[j] = read_sel[j] @ z if scored else np.nan
                if scored and np.isnan(own_pred[j]).any() and not np.isnan(Y[i, j]):
                    raise ValueError(
                        f"row {i}, target {j}: the selection scores a fit the reference "
                        "does not hold"
                    )
            if errs[j]:
                te, we, ee, re = (np.asarray(v) for v in zip(*errs[j], strict=True))
                ages_e = t_last - te
                wt = np.where(keep(te, re, t_now), we * decay(ages_e, select_half_life), 0.0)
                if wt.sum() > 0.0:
                    score = wt @ (ee**2)
                    lo, second = np.sort(score)[:2]
                    if second - lo > 1e-9 * second:
                        lam_selected[i, j] = path[int(np.argmin(score))]

        # ---- learn ----
        T.append(t_now)
        Wr.append(float(w[i]))
        Xr.append(X[i].copy())
        Yr.append(Y[i].copy())
        if ring is not None:
            ring.learn(len(T) - 1, t_now)
        for j in range(m):
            scored = pred[i, j] if min_weight_holds_learning else own_pred[j]
            if np.isnan(scored).any() or np.isnan(Y[i, j]) or not w[i] > 0.0:
                continue
            errs[j].append((t_now, float(w[i]), Y[i, j] - scored, len(T) - 1))
        t_last = t_now

        # ---- solve, on the schedule ----
        # A zero-weight row is clock alone (hard rule 9): it never solves and
        # is no row of the cap, and a solve due on it waits for the next row
        # with weight (docs/PLAN.md task 214).
        since_clock += d
        teaches = float(w[i]) > 0.0
        since_rows += int(teaches)
        since_w += max(float(w[i]), 0.0)
        explicit = share is None and (
            solve_every <= 0.0 or since_clock >= solve_every or since_rows >= max_rows
        )
        if share is not None or in_first:
            ages = t_now - np.asarray(T)
            inside = keep(np.asarray(T), np.arange(len(T)), t_now)
            held = (np.asarray(Wr) * decay(ages, half_life))[inside].sum()
        if share is not None:
            by_cadence = since_w >= share * held
        else:
            by_cadence = explicit or (in_first and since_w >= np.log(2.0) / 50.0 * held)
        cadence = teaches and (by_cadence or since_rows >= max_rows)
        reached = False
        if teaches and not min_weight_holds_learning:
            # The row brings a target's Gram's Kish size inside the fit (the
            # window as this row sees it) from below the floor to it, or
            # reaches a target no solve has fit yet past it.
            # The model's own fit, which the selection scores (`fit_sel`):
            # where the first solves are too ill-conditioned for the descent
            # the published `fit` is NaN, and the model's is not.
            unfitted = [fit is None or bool(np.isnan(fit_sel[j]).any()) for j in range(m)]
            reached = any(
                not np.isnan(Y[i, j])
                and kish(len(T), j, t_now) >= kt
                and (kish(len(T) - 1, j, t_now) < kt or unfitted[j])
                for j in range(m)
            )
        if not min_weight_holds_learning:
            cadence = cadence or reached
        elif teaches and not cadence and fit is None and state != "due":
            ages = t_now - np.asarray(T)
            inside = keep(np.asarray(T), np.arange(len(T)), t_now)
            weight = (np.asarray(Wr) * decay(ages, half_life))[inside].sum()
            if weight >= float(np.min(mp)):
                if not single:
                    raise ValueError(
                        f"row {i}: the forced first solve decides here, which the reference "
                        "defines for one target and one threshold only"
                    )
                cadence = True
        if cadence:
            if window_size is None:
                fit, fit_sel = solve(t_now, t_now)
            else:
                state = "due"
            solved[i] = True
            if in_first and not explicit:
                since_w = 0.0
            else:
                since_clock, since_rows, since_w = 0.0, 0, 0.0
                in_first = False
        elif teaches and state == "current":
            state = "behind"
        if state == "due":
            # `coef` reads the due solve run at the cut of the last read,
            # with this row learned: this row's own clock.
            coef[i] = solve(t_now, t_now)[0]
        elif fit is not None:
            coef[i] = fit

    return {
        "pred": pred,
        "weight_sum": weight_sum,
        "w_target": w_target,
        "coef": coef,
        "lam_selected": lam_selected,
        "solved": solved,
    }


def _share(kf: np.ndarray, ks: np.ndarray, rows: np.ndarray, f: float) -> np.ndarray:
    """A ``session_shrink`` blend of one accumulator over ``rows``: ``1 - f`` of
    today's kernel ``kf`` and ``f`` of the twin's ``ks``, each normalised by
    its weight there, at today's weight (docs/PLAN.md task 145). Either side
    with no weight there leaves it as it is, as the model's blend does."""
    wf, ws = float(kf[rows].sum()), float(ks[rows].sum())
    if not (wf > 0.0 and ws > 0.0):
        return kf
    out = kf.copy()
    out[rows] = wf * ((1.0 - f) * kf[rows] / wf + f * ks[rows] / ws)
    return out


def _ridge_fit(xg, omg, xo, yo, omo, ridge, standardize, fit_intercept):
    """One ridge problem, from the Gram's rows ``xg`` at ``omg`` and the
    target's own rows ``xo``, ``yo`` at ``omo`` (the ``ewridge`` docstring).

    With an intercept the slopes solve ``(C + ridge I) b = c``, ``C`` the
    centred feature covariance over the Gram's rows and ``c`` the target's
    cross-covariance over its own rows, centred at its own means, and the
    intercept is ``ybar - m . b`` at those means. ``standardize`` solves the
    same system in correlation form, ``(C / (s s') + ridge I) (s * b) = c /
    s``, and drops a feature whose variance is zero. Without an intercept
    nothing is centred: ``(E[x x'] + ridge I) b = E[x y]``, and
    ``standardize`` scales by each column's root mean square instead.

    A feature that holds one value on every row of the Gram (``_held``) has
    a variance and a cross-moment of zero, so the ridge gives it a slope of
    zero and ``standardize`` drops it; under a window that is one row left,
    say (``lasso_paths_ref`` says why this is held now).

    Returns ``(intercept, slopes)``, or ``None`` where the reference does not
    hold the problem: a target with no weight, or a feature set whose
    features are nearly collinear on these rows (the smallest eigenvalue of
    their correlation matrix below 1e-3)."""
    if omo.sum() <= 0.0 or omg.sum() <= 0.0:
        return None
    if fit_intercept:
        mg = _weighted_mean(xg, omg)
        M = (omg[:, None, None] * np.einsum("ri,rj->rij", xg - mg, xg - mg)).sum(axis=0) / omg.sum()
        mo = _weighted_mean(xo, omo)
        ybar = float(omo @ yo / omo.sum())
        v = ((omo * (yo - ybar))[:, None] * (xo - mo)).sum(axis=0) / omo.sum()
        # A feature holding one value on every row of the Gram has no spread
        # and no covariance with anything there, the target's rows included.
        held = _held(xg, omg)
        M[held, :] = 0.0
        M[:, held] = 0.0
        v[held] = 0.0
    else:
        M = (omg[:, None, None] * np.einsum("ri,rj->rij", xg, xg)).sum(axis=0) / omg.sum()
        v = ((omo * yo)[:, None] * xo).sum(axis=0) / omo.sum()
    scale = np.sqrt(np.diag(M))
    kept = np.flatnonzero(scale > 0.0)
    corr = M[np.ix_(kept, kept)] / np.outer(scale[kept], scale[kept])
    if kept.size and np.linalg.eigvalsh(corr)[0] < 1e-3:
        return None
    b = np.zeros(len(scale))
    if standardize:
        b[kept] = np.linalg.solve(corr + ridge * np.eye(kept.size), v[kept] / scale[kept])
        b[kept] /= scale[kept]
    else:
        b = np.linalg.solve(M + ridge * np.eye(len(scale)), v)
    return (ybar - mo @ b if fit_intercept else 0.0), b


def _paths_score(i, z, fast, fast_t, T, Yr, t_cut, within, fit, mp, floor, pred) -> float:
    """``ewridge_paths_ref``'s score of row ``i`` before it is learned, its
    weights seen from the last accepted row and its window cut at ``t_cut``,
    the row's own clock (PLAN 688): each target's prediction into ``pred``
    where its gates let it through, and ``weight_sum``, returned."""
    m = pred.shape[1]
    if fast:
        inside = within(t_cut - np.asarray(T))
        om = np.where(inside, np.asarray(fast), 0.0)
        total = float(om.sum())
        wt = np.where(inside[:, None], np.asarray(fast_t), 0.0)
        w_target = (wt * ~np.isnan(np.asarray(Yr))).sum(axis=0)
    else:
        total, w_target = 0.0, np.zeros(m)
    for j in range(m):
        gated = w_target[j] >= mp[j] and total >= floor
        if fit is not None and w_target[j] > 0.0 and gated:
            if np.isnan(fit[j]).any():
                raise ValueError(f"row {i}, target {j} is scored with an unheld fit")
            pred[i, j] = fit[j] @ z
    return total


def ewridge_paths_ref(
    X: np.ndarray,
    Y: np.ndarray,
    dclock: np.ndarray,
    w: np.ndarray,
    *,
    half_life: float,
    ridge: float | list[float] | None = None,
    feature_sets: list[list[int]] | None = None,
    standardize: bool = False,
    fit_intercept: bool = True,
    target_gaps: str = "own_rows",
    window_size: float | None = None,
    closed: str = "right",
    min_weight: float | list[float] | None = None,
    solve_every: float | None = None,
    max_rows_between_solves: int | None = None,
    gap_cap: float = np.inf,
    session: np.ndarray | None = None,
    session_gap: float | str | None = None,
    session_shrink: float | None = None,
    long_half_life: float | None = None,
) -> dict[str, object]:
    """``ewridge`` on its documented schedule, over a ridge grid and feature
    sets, from the raw rows (the ``ewridge`` builder's docstring, docs/PLAN.md
    section 4.1 and task 81).

    Every past row of the current state enters a solve at its **effective
    weight**: ``w * 0.5 ** (age / half_life)``, with the age on the capped
    clock, inside the window under one. A ``session_shrink`` blend at ``f``
    fits on ``1 - f`` of today's rows and ``f`` of the long run's, at today's
    weight (docs/PLAN.md task 145): each row's weight becomes ``W_h · ((1 -
    f) ω_h / W_h + f ω_H / W_H)``, ``ω_h`` its weight here, ``ω_H`` its
    weight in the slow twin at ``long_half_life``, and ``W`` each side's total,
    as the rows stand before the first row of the new session. The Gram
    normalises over every row, and each target over its own rows, so a row
    keeps one weight per target beside the Gram's; the mean-form sums are
    linear in these weights, so the blend is exact on them
    (``tests/test_second_opinion.py`` ``TestSessionShrinkBlend`` pins that
    reading). The blend leaves the fit and the solve schedule alone: the
    new session's rows are scored with the last solve until the next
    scheduled one, which reads the blended moments, and every row ages from
    there at ``half_life``.
    ``session_gap="reset"`` starts the state over.

    **Scoring.** Target ``j`` is scored with the last solve once its own
    weight (the rows it is present on) reaches its ``min_weight``, scalar or
    one per target. Left out, it is the builder's rule: the model's own
    floor, a row per coefficient (the features and the intercept), on
    ``weight_sum``, and no floor of a target's own beyond a weight above 0
    (``stream.rs::build_one``; ``spec.rs::default_min_periods`` is 0 for
    ``ewridge``). ``weight_sum`` is the weight of every row. Both are seen
    from the last accepted row, before the row's own decay (hard rule 8);
    under a window, inside the window cut at the row's own clock (PLAN 688).

    **Under a window** a solve the schedule brings due is decided on the
    learned row and runs at the next read, from the window cut there, as
    :func:`lasso_paths_ref` states; a row of weight 0 reads a copy that runs
    it, and moves nothing.

    **The schedule** is ``lasso_paths_ref``'s: after the row is learned a
    solve runs when the clock since the last one reaches ``solve_every``
    (left out: once the weight learned since the last reaches ``ln 2 / 50`` of
    the weight the fit holds under a finite half-life, docs/PLAN.md task 115
    (b); every row for ``inf``), when
    ``max_rows_between_solves`` rows have gone by, or when there has been
    none yet and ``weight_sum`` has reached the smallest ``min_weight`` -- by
    default the coefficient count. Under a share of the weight, a solve the
    weight or the row cap brings due is not run while the weight held is
    below ``1 - ln 2 / 50`` of the least of the coefficient count and the
    smallest ``min_weight`` (and a margin of ``2**-16``), outside a window:
    no row is scored from it before the next comes due; the schedule moves
    on as after it. A solve an explicit ``solve_every`` brings due, by its
    clock or its row cap, runs.

    **The combinations** are every feature set (column indices; ``None`` is
    all of them) crossed with every ridge value, set-major. Each is solved by
    :func:`_ridge_fit` into a full-length coefficient vector, zero outside its
    set.

    Returns ``pred`` (n, m, C), ``weight_sum`` (n,), ``coef`` (n, m, C, kt) --
    NaN before the first solve, on a skipped row, and for a problem the
    reference does not hold, which a scored row may not use -- ``solved``
    (n,), ``has_fit`` (n,), the rows after which the model has a solve (a
    reset takes it away), and ``combos``, the (feature set, ridge) of each
    C.
    """
    n, k = X.shape
    m = Y.shape[1]
    kt = k + 1 if fit_intercept else k
    scaled = standardize or ridge is None
    ridges = [1e-6] if ridge is None else ([ridge] if np.isscalar(ridge) else list(ridge))
    sets = [list(range(k))] if feature_sets is None else [list(s) for s in feature_sets]
    combos = [(s, r) for s in sets for r in ridges]
    if min_weight is None:
        floor, mp = float(kt), np.zeros(m)
    else:
        mp = np.broadcast_to(np.asarray(min_weight, dtype=float), (m,))
        floor = float(np.min(mp))
    share = np.log(2.0) / 50.0 if solve_every is None and np.isfinite(half_life) else None
    if solve_every is None:
        solve_every = 0.0
    since_w = 0.0
    max_rows = np.inf if max_rows_between_solves is None else max_rows_between_solves
    horizon = np.inf if window_size is None else window_size
    within = _within(horizon, closed)
    blend = session_shrink is not None
    if blend and long_half_life is None:
        raise ValueError("session_shrink needs long_half_life")

    pred = np.full((n, m, len(combos)), np.nan)
    weight_sum = np.full(n, np.nan)
    coef = np.full((n, m, len(combos), kt), np.nan)
    solved = np.zeros(n, dtype=bool)
    has_fit = np.zeros(n, dtype=bool)

    def factor(d: float, h: float) -> float:
        return 1.0 if np.isinf(h) else 0.5 ** (d / h)

    def solve(t_cut: float) -> np.ndarray:
        """Every problem over the rows inside the window cut at ``t_cut``,
        each at its weight as it stands (aged to the newest learned row)."""
        wa, xa, ya, ta = np.asarray(fast), np.asarray(Xr), np.asarray(Yr), np.asarray(T)
        wt = np.asarray(fast_t)
        inside = within(t_cut - ta)
        fit = np.full((m, len(combos), kt), np.nan)
        for j in range(m):
            own = inside & ~np.isnan(ya[:, j])
            gram = own if target_gaps == "own_rows" else inside
            wg = wt[:, j] if target_gaps == "own_rows" else wa
            for c, (cols, r) in enumerate(combos):
                got = _ridge_fit(
                    xa[gram][:, cols],
                    wg[gram],
                    xa[own][:, cols],
                    ya[own, j],
                    wt[own, j],
                    r,
                    scaled,
                    fit_intercept,
                )
                if got is None:
                    continue
                fit[j, c] = 0.0
                if fit_intercept:
                    fit[j, c, 0] = got[0]
                fit[j, c, (1 if fit_intercept else 0) + np.asarray(cols)] = got[1]
        return fit

    def restart():
        return [], [], [], [], [], None, 0.0, 0

    fast, slow, T, Xr, Yr, fit, since_clock, since_rows = restart()
    # Where the fit stands under a window (PLAN 688; ``lasso_paths_ref``):
    # "due", "current" or "behind".
    state = "behind"

    def read(t_cut: float, moves: bool) -> np.ndarray | None:
        """The fit a read at ``t_cut`` scores with: a due or current fit is
        solved at the read's cut. ``moves``: the read is a row's with
        weight, which keeps what it solved; a row of weight 0 reads a copy."""
        nonlocal fit, state
        if window_size is None or not T:
            return fit
        if not within(t_cut - np.asarray(T)).any():
            if moves:
                state = "due"
            return fit
        if state == "behind":
            return fit
        got = solve(t_cut)
        if moves:
            fit, state = got, "current"
        return got

    # An explicit cadence's first period (task 278, "Default cadence first"):
    # until its clock or row count from the start comes due, the default
    # weight rule solves too, and its solves leave that clock and count. A
    # session reset starts a fresh model, and so a fresh period.
    explicit_cadence = share is None and solve_every > 0.0
    in_first = explicit_cadence
    # Each row's weight in each target's own accumulator: the Gram's, until a
    # blend normalises each over its own rows.
    fast_t: list[np.ndarray] = []

    since_w = 0.0
    t_last, pending, prev_session, started = 0.0, 0.0, None, False
    for i in range(n):
        if np.isnan(X[i]).any():
            pending += dclock[i]
            continue
        changed = session is not None and started and session[i] != prev_session
        # A row of weight 0 counts in no clock (hard rule 9, task 539): it is
        # scored as ``predict`` scores it -- from a fresh model where its
        # session would start one -- and its step joins the next row's.
        if not w[i] > 0.0:
            if not (changed and session_gap == "reset"):
                z = np.concatenate(([1.0], X[i])) if fit_intercept else X[i]
                d0 = min(max(dclock[i], 0.0) + pending, gap_cap) if started else 0.0
                t_read = (t_last + d0) if T else 0.0
                weight_sum[i] = _paths_score(
                    i, z, fast, fast_t, T, Yr, t_read, within, read(t_read, False), mp, floor, pred
                )
            else:
                weight_sum[i] = 0.0
            pending += dclock[i]
            continue
        prev_session = None if session is None else session[i]
        if changed and session_gap == "reset":
            fast, slow, T, Xr, Yr, fit, since_clock, since_rows = restart()
            state = "behind"
            fast_t = []
            since_w = 0.0
            in_first = explicit_cadence
            d = 0.0
        elif changed and session_gap is not None:
            d = min(float(session_gap), gap_cap)
        else:
            d = min(max(dclock[i], 0.0) + pending, gap_cap) if started else 0.0
        pending = 0.0
        started = True
        if changed and blend and fast:
            ks = np.asarray(slow)
            every = np.ones(len(ks), dtype=bool)
            fast = list(_share(np.asarray(fast), ks, every, session_shrink))
            wt = np.asarray(fast_t)
            present = ~np.isnan(np.asarray(Yr))
            for j in range(m):
                wt[:, j] = _share(wt[:, j], ks, present[:, j], session_shrink)
            fast_t = list(wt)
            # The blend moves the moments and nothing else: the fit stands
            # until the next scheduled solve, which reads them (task 278).
        z = np.concatenate(([1.0], X[i])) if fit_intercept else X[i]

        # ---- before the row, seen from the last accepted row, the window
        # cut at the row's own clock (PLAN 688) ----
        t_read = (t_last + d) if T else 0.0
        weight_sum[i] = _paths_score(
            i, z, fast, fast_t, T, Yr, t_read, within, read(t_read, True), mp, floor, pred
        )

        # ---- learn: age every row by this row's step, then take it ----
        lam = factor(d, half_life)
        fast = [v * lam for v in fast] + [float(w[i])]
        fast_t = [v * lam for v in fast_t] + [np.full(m, float(w[i]))]
        if blend:
            lam_s = factor(d, long_half_life)
            slow = [v * lam_s for v in slow] + [float(w[i])]
        t_last = (t_last + d) if T else 0.0
        T.append(t_last)
        Xr.append(X[i].copy())
        Yr.append(Y[i].copy())

        # ---- solve, on the schedule ----
        # A zero-weight row is clock alone (hard rule 9): it never solves and
        # is no row of the cap, and a solve due on it waits for the next row
        # with weight (docs/PLAN.md task 214).
        since_clock += d
        teaches = float(w[i]) > 0.0
        since_rows += int(teaches)
        since_w += max(float(w[i]), 0.0)
        inside = within(t_last - np.asarray(T))
        held = float(np.asarray(fast)[inside].sum())
        explicit = share is None and (
            solve_every <= 0.0 or since_clock >= solve_every or since_rows >= max_rows
        )
        if share is not None:
            by_cadence = since_w >= share * held
        else:
            by_cadence = explicit or (in_first and since_w >= np.log(2.0) / 50.0 * held)
        due = teaches and (by_cadence or since_rows >= max_rows)
        if teaches and not due and fit is None and state != "due":
            due = held >= floor
        # A solve a share of the weight runs, due by the weight or the row
        # cap, while the weight is below ``1 - share`` of the least floor a
        # read uses (and a margin of ``2**-16``) is not run: no row can read
        # it before the next (tasks 311 and 364). The schedule moves on as
        # after it. An explicit cadence's solves run.
        by_share = share if share is not None else (np.log(2.0) / 50.0 if in_first else None)
        unread = (
            by_share is not None
            and not explicit
            and window_size is None
            and held < min(float(kt), floor) * (1.0 - by_share) * (1.0 - 2.0**-16)
        )
        if due:
            if window_size is not None:
                state = "due"
                solved[i] = True
            elif not unread:
                fit = solve(t_last)
                solved[i] = True
            if in_first and not explicit:
                since_w = 0.0
            else:
                since_clock, since_rows, since_w = 0.0, 0, 0.0
                in_first = False
        elif teaches and state == "current":
            state = "behind"
        if state == "due":
            # `coef` reads the due solve run at the cut of the last read,
            # with this row learned: this row's own clock.
            coef[i] = solve(t_last)
            has_fit[i] = True
        elif fit is not None:
            coef[i] = fit
            has_fit[i] = True

    return {
        "pred": pred,
        "weight_sum": weight_sum,
        "coef": coef,
        "solved": solved,
        "has_fit": has_fit,
        "combos": combos,
    }


def rls_paths_ref(
    X: np.ndarray,
    Y: np.ndarray,
    dclock: np.ndarray,
    w: np.ndarray,
    *,
    half_life: float,
    delta: float = 1.0,
    coef_prior: np.ndarray | None = None,
    fit_intercept: bool = True,
    min_weight: float | None = None,
    gap_cap: float = np.inf,
) -> dict[str, np.ndarray]:
    """``rls`` from its documented recursion (the ``rls`` builder's
    docstring), summed from the raw rows rather than rotated in::

        A <- lam * A + w * z z'        b_j <- lam * b_j + w * y_j * z        beta_j = A^-1 b_j
        A_0 = delta * s I              b_0 = delta * s * coef_prior

    so after rows at ages ``a_r`` (the prior's age is the whole stream's),
    ``A = delta * s * lam^T I + sum_r w_r lam^a_r z_r z_r'`` and ``b_j``
    likewise. ``s`` is the rows' decayed mean weight ``m = sum lam^a w / sum
    lam^a`` over the learned rows of weight above 0, taken at the first and
    again each time :func:`reference.resize_due` says the prior held is off
    the one due (task 788).
    The factor ``R`` is shared, so a row with any null target is learned
    for none (it still ages the sums). Scoring: once the weight of the rows
    learned from reaches ``min_weight`` (hard rule 8, docs/PLAN.md task 115
    (d)), or their Kish size reaches the default floor, the number of
    coefficients (PLAN 753); the prior alone
    predicts nothing (review 2026-09-12, S10). ``weight_sum`` is the weight of
    every row. ``coef`` is ``beta`` after the row.

    Returns ``pred`` and ``coef`` per target, and ``weight_sum``."""
    n, k = X.shape
    m = Y.shape[1]
    kt = k + 1 if fit_intercept else k
    # The default floor counts rows, so it is met by Kish's size
    # ``(sum a)^2 / sum a^2`` of the learned rows' aged weights ``a``, within
    # the rounding a computed size carries (PLAN 753); a floor given is met
    # by their weight.
    kish = min_weight is None
    if min_weight is None:
        min_weight = float(kt)
    prior = np.zeros((m, kt)) if coef_prior is None else np.asarray(coef_prior, float)
    pred = np.full((n, m), np.nan)
    weight_sum = np.full(n, np.nan)
    coef = np.full((n, m, kt), np.nan)

    t_now, pending, started = 0.0, 0.0, False
    T: list[float] = []
    Wr: list[float] = []
    learned: list[bool] = []
    Z: list[np.ndarray] = []
    Yr: list[np.ndarray] = []
    beta = None
    sized = 1.0

    def solve(t: float) -> np.ndarray:
        age = t - np.asarray(T)
        om = np.asarray(Wr) * 0.5 ** (age / half_life) * np.asarray(learned)
        prior_w = delta * 0.5 ** (t / half_life) * sized
        za, ya = np.asarray(Z), np.nan_to_num(np.asarray(Yr))
        A = prior_w * np.eye(kt) + (om[:, None, None] * np.einsum("ri,rj->rij", za, za)).sum(axis=0)
        b = prior_w * prior.T + (om[:, None, None] * np.einsum("ri,rj->rij", za, ya)).sum(axis=0)
        return np.linalg.solve(A, b).T

    for i in range(n):
        if np.isnan(X[i]).any():
            pending += dclock[i]
            continue
        d = min(dclock[i] + pending, gap_cap) if started else 0.0
        pending = 0.0
        if started:
            aged = np.asarray(Wr) * 0.5 ** ((t_now - np.asarray(T)) / half_life)
            weight_sum[i] = float(aged.sum())
            mine = aged * np.asarray(learned)
            w_learned = float(mine.sum())
            if kish and w_learned > 0.0:
                w_learned = w_learned**2 / float((mine**2).sum())
        else:
            weight_sum[i], w_learned = 0.0, 0.0
        z = np.concatenate(([1.0], X[i])) if fit_intercept else X[i].copy()
        floor = min_weight * (1.0 - 16.0 * np.finfo(float).eps) if kish else min_weight
        if beta is not None and any(learned) and w_learned >= floor:
            pred[i] = beta @ z
        t_now = t_now + d if started else 0.0
        started = True
        T.append(t_now)
        Wr.append(float(w[i]))
        learned.append(not np.isnan(Y[i]).any())
        Z.append(z)
        Yr.append(Y[i].copy())
        if learned[-1] and w[i] > 0.0:
            ages = t_now - np.asarray(T)
            on = np.asarray(learned) & (np.asarray(Wr) > 0.0)
            decay = 0.5 ** (ages / half_life) * on
            w_now = float((np.asarray(Wr) * decay).sum())
            mean = w_now / float(decay.sum())
            first = int(on.sum()) == 1
            if first or resize_due(delta, 0.5 ** (t_now / half_life), mean, sized, w_now / mean):
                sized = mean
        beta = solve(t_now)
        coef[i] = beta
    return {"pred": pred, "weight_sum": weight_sum, "coef": coef}


def _accepted_steps(X: np.ndarray, dclock: np.ndarray, gap_cap: float):
    """Yield ``(i, d)`` for each accepted row: a row with a null feature is
    skipped, its clock step folding into the next accepted row's, which
    ``gap_cap`` caps; the first accepted row's step is 0."""
    pending, started = 0.0, False
    for i in range(X.shape[0]):
        if np.isnan(X[i]).any():
            pending += dclock[i]
            continue
        d = min(dclock[i] + pending, gap_cap) if started else 0.0
        pending, started = 0.0, True
        yield i, d


def _ew_variance(history: list[list[float]]) -> float:
    """The EW variance of a target around its EW mean, from its definition:
    ``sum(v * (y - m) ** 2) / sum(v)`` with ``m = sum(v * y) / sum(v)``, over
    the ``[y, v]`` pairs of the rows that carried it, ``v`` each row's weight
    aged since. 0 before two rows."""
    if len(history) < 2:
        return 0.0
    y = np.array([h[0] for h in history])
    v = np.array([h[1] for h in history])
    mean = float(np.sum(v * y) / np.sum(v))
    return float(np.sum(v * (y - mean) ** 2) / np.sum(v))


def _age_and_learn(history: list[list[float]], lam: float, y: float, w: float) -> None:
    """One row of a target's spread: every weight aged by ``lam``, and the
    row's ``y`` joining at its weight where it is present with one above 0."""
    for h in history:
        h[1] *= lam
    if not np.isnan(y) and w > 0.0:
        history.append([y, w])


#: The relative standard error each feature's variance is known to when a
#: standardizing model's fit is held in the caller's units, and the target's
#: level's mean is known to (the ``sgd`` builder's ``standardize`` docstring;
#: ``rheon_core::WARMUP_PRECISION``).
WARMUP_PRECISION = 0.3


def _warm_terms(
    rows: list[np.ndarray], om: list[float], x: np.ndarray, w: float, fit_intercept: bool
) -> np.ndarray:
    """Each feature's term of its variance from the row ``x`` at weight
    ``w`` (``rheon_core::Warmup``): with an intercept ``w * a * d**2``, ``d``
    the row's deviation from the EW mean before it and ``a`` the history's
    share of the moments with the row in, ``om`` the history's weights
    already aged into the row (0 on the first row); without one ``w *
    x**2``."""
    if not fit_intercept:
        return w * x * x
    carried = float(np.sum(om)) if om else 0.0
    if not carried > 0.0:
        return np.zeros_like(x)
    mean = np.sum(np.asarray(om)[:, None] * np.vstack(rows), axis=0) / carried
    a = carried / (carried + w)
    return w * a * (x - mean) ** 2


def _scales_known(kw: float, kw2: float, om: list[float], tm: list[np.ndarray]) -> bool:
    """Whether every feature with a spread has its variance's relative
    variance, ``max(n_w / n_t - 1, 2) / (n - 1)``, at most
    ``WARMUP_PRECISION**2``, and some feature has one: ``n`` Kish's count of
    the rows, undecayed, and ``n_w`` and ``n_t`` the Kish counts of the
    rows' weights ``om`` and of each feature's terms ``tm``, both aged as the
    scaler's moments are (``rheon_core::Warmup``)."""
    n = kw * kw / kw2 if kw2 > 0.0 else 0.0
    if not n > 1.0 or not tm:
        return False
    v = np.asarray(om)
    t = np.vstack(tm)
    s1, s2 = t.sum(axis=0), (t * t).sum(axis=0)
    if not np.any(s1 > 0.0):
        return False
    n_w = float(v.sum()) ** 2 / float((v * v).sum())
    for a, b in zip(s1, s2, strict=True):
        if a > 0.0 and not max(n_w / (a * a / b) - 1.0, 2.0) / (n - 1.0) <= WARMUP_PRECISION**2:
            return False
    return True


def _moments(
    rows: list[np.ndarray], om: list[float], fit_intercept: bool
) -> tuple[np.ndarray, np.ndarray]:
    """The scaler's means and scales by their definition, over the rows
    ``rows`` at the aged weights ``om``: ``m_i`` the EW mean and ``s_i`` the
    EW standard deviation, 1 where there is no spread; without an intercept
    ``m_i = 0`` and ``s_i`` the root of the raw second moment, 1 where it is
    0. Two passes over the rows; a feature every weighted row holds at one
    value has no spread, exactly, as the core's pairs give it."""
    k = len(rows[0]) if rows else 0
    m, s = np.zeros(k), np.ones(k)
    if not rows:
        return m, s
    X, v = np.vstack(rows), np.asarray(om)
    if not np.sum(v) > 0.0:
        return m, s
    for i in range(k):
        col = X[:, i]
        if fit_intercept:
            held = col[v > 0.0]
            same = bool(np.all(held == held[0]))
            mean = float(held[0]) if same else float(np.sum(v * col) / np.sum(v))
            var = 0.0 if same else float(np.sum(v * (col - mean) ** 2) / np.sum(v))
            m[i] = mean
            s[i] = np.sqrt(var) if var > 0.0 else 1.0
        else:
            raw = float(np.sum(v * col**2) / np.sum(v))
            s[i] = np.sqrt(raw) if raw > 0.0 else 1.0
    return m, s


def _scaler_weights(
    kish_w: float, kish_w2: float, held: bool, w: float, om: list[float], on: list[float]
) -> tuple[float, float]:
    """The weight a row is read at and the least weight the scaler's history
    keeps into it (the ``sgd`` builder's docstring), both in the stream's
    own unit of weight: one row's, the scaler's weight over its weighted
    rows, each decayed alike (``om`` and ``on``, before this row's decay; 1
    before any). While the scaler warms up the row is read at one row's
    weight and the history keeps ``n / (n + 1)`` of it, ``n`` Kish's count;
    once the fit is held the row is read at its own weight, at most one
    row's, and the history keeps one row's."""
    total, count = (float(np.sum(om)), float(np.sum(on))) if om else (0.0, 0.0)
    one = total / count if total > 0.0 and count > 0.0 else 1.0
    if held:
        return min(one, w), one
    n = kish_w**2 / kish_w2 if kish_w2 > 0.0 else 0.0
    return one, one * (n / (n + 1.0))


def _scaler_factor(om: list[float], lam: float, floor: float) -> float:
    """The factor the scaler's kept weights age by into a row, ``max(lam,
    min(1, floor / W))``, ``W`` their sum, so the history keeps at least
    ``floor``; its weighted rows' counts and the warm-up's terms take it
    too."""
    total = float(np.sum(om)) if om else 0.0
    if floor > 0.0 and total > 0.0:
        lam = max(lam, min(1.0, floor / total))
    return lam


def _row_map(
    rows: list[np.ndarray],
    om: list[float],
    x: np.ndarray,
    fit_intercept: bool,
    admit: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The row's map under ``standardize`` (the ``sgd`` builder's docstring):
    the moments with the row itself admitted at weight ``admit``
    (:func:`_scaler_weights`), ``rows`` and ``om`` the earlier rows already
    aged into this row (:func:`_scaler_factor`). ``z``, ``m`` and ``s`` over
    the coefficient slots, the intercept's ``(1, 0, 1)`` first: ``z_i = (x_i
    - m_i) / s_i``, or ``x_i / s_i`` without an intercept."""
    m, s = _moments([*rows, x], [*om, admit], fit_intercept)
    z = (x - m) / s
    if fit_intercept:
        return (
            np.concatenate(([1.0], z)),
            np.concatenate(([0.0], m)),
            np.concatenate(([1.0], s)),
        )
    return z, m, s


def _read_out(beta: np.ndarray, m: np.ndarray, s: np.ndarray, fit_intercept: bool) -> np.ndarray:
    """Coefficients in the scaler's coordinates read in the caller's units
    with the moments ``m``, ``s`` as they stand: ``b_i = beta_i / s_i`` and
    ``b_0 = beta_0 - sum_i b_i m_i``."""
    off = 1 if fit_intercept else 0
    b = beta.copy()
    b[off:] = beta[off:] / s
    if fit_intercept:
        b[0] = beta[0] - float(np.sum(b[1:] * m))
    return b


def _mapped(dbeta: np.ndarray, m: np.ndarray, s: np.ndarray, fit_intercept: bool) -> np.ndarray:
    """A step taken in the row's standardized coordinates, in the caller's
    units (``m``, ``s`` over the coefficient slots, the intercept's 0 and 1
    in): ``db_i = dbeta_i / s_i``, and ``db_0 = dbeta_0 - sum_i m_i db_i``."""
    db = dbeta / s
    if fit_intercept:
        db[0] = dbeta[0] - float(np.sum(m[1:] * db[1:]))
    return db


def _box(
    k: int, lo: float | None, hi: float | None, total: float | None
) -> tuple[np.ndarray, np.ndarray, float | None] | None:
    """The bounds a constraint gives, one per slope, or ``None`` where none
    is given."""
    if lo is None and hi is None and total is None:
        return None
    return (
        np.full(k, -np.inf if lo is None else lo),
        np.full(k, np.inf if hi is None else hi),
        total,
    )


def _nearest(
    v: np.ndarray,
    step: np.ndarray,
    weight: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    total: float | None,
) -> np.ndarray:
    """``clip(v - mu * step, lo, hi)`` for the one ``mu`` at which ``sum(weight
    * x) = total`` (0 without a sum): the nearest point of the box and the
    sum in the metric ``sum((x_i - v_i) ** 2 / (step_i / weight_i))``, from
    its KKT conditions. ``mu`` is found by bisection on the sum, which falls
    as ``mu`` grows, not by the breakpoints the core sorts."""

    def at(mu: float) -> np.ndarray:
        return np.clip(v - mu * step, lo, hi)

    if total is None:
        return at(0.0)
    lo_mu, hi_mu = -1.0, 1.0
    while float(np.sum(weight * at(lo_mu))) < total:
        lo_mu *= 2.0
    while float(np.sum(weight * at(hi_mu))) > total:
        hi_mu *= 2.0
    for _ in range(400):
        mid = 0.5 * (lo_mu + hi_mu)
        if mid in (lo_mu, hi_mu):
            break
        if float(np.sum(weight * at(mid))) > total:
            lo_mu = mid
        else:
            hi_mu = mid
    return at(0.5 * (lo_mu + hi_mu))


def _projected_standardized(
    beta: np.ndarray, box: tuple, s: np.ndarray, fit_intercept: bool
) -> np.ndarray:
    """While the scaler warms up: the slopes ``beta_i`` in the scaler's
    coordinates, ``beta_i = s_i b_i``, projected Euclidean there, the
    caller's bounds carried over, ``lo_i s_i <= beta_i <= hi_i s_i`` and
    ``sum(beta_i / s_i) = total``; the intercept free (the ``sgd`` builder's
    ``coef_min`` docstring)."""
    lo, hi, total = box
    off = 1 if fit_intercept else 0
    out = beta.copy()
    out[off:] = _nearest(beta[off:], 1.0 / s, 1.0 / s, lo * s, hi * s, total)
    return out


def _projected_in_units(
    b: np.ndarray, box: tuple, m: np.ndarray, s: np.ndarray, fit_intercept: bool
) -> np.ndarray:
    """Past the warm-up: the slopes in the caller's units projected on the
    caller's box and sum in the metric of the row's standardized
    coordinates, ``b_i = clip(b_i - mu / s_i ** 2, lo_i, hi_i)``, and the
    intercept keeping its standardized value ``b_0 + sum_i m_i b_i`` (``m``,
    ``s`` over the coefficient slots)."""
    lo, hi, total = box
    off = 1 if fit_intercept else 0
    out = b.copy()
    sl = s[off:]
    out[off:] = _nearest(b[off:], 1.0 / sl**2, np.ones_like(sl), lo, hi, total)
    if fit_intercept:
        out[0] += float(np.sum(m[1:] * (b[1:] - out[1:])))
    return out


def _decay(half_life: float, decay_lam: float | None, d: float) -> float:
    """The decay over a clock step ``d``: ``decay_lam ** d`` where a factor per
    clock unit is given, else ``0.5 ** (d / half_life)``."""
    if decay_lam is not None:
        return decay_lam**d
    return 1.0 if np.isinf(half_life) else 0.5 ** (d / half_life)


def pa_ref(
    X: np.ndarray,
    Y: np.ndarray,
    dclock: np.ndarray,
    w: np.ndarray,
    *,
    mode: str = "pa1",
    c: float = 1.0,
    eps: float = 0.01,
    half_life: float = np.inf,
    fit_intercept: bool = True,
    min_weight: float = 0.0,
    gap_cap: float = np.inf,
    standardize: bool = False,
    decay_lam: float | None = None,
    coef_min: float | None = None,
    coef_max: float | None = None,
    coef_sum: float | None = None,
) -> dict[str, np.ndarray]:
    """Passive-aggressive regression, Crammer et al. (2006), as the ``pa``
    builder's docstring states it, unstandardized by default
    (``standardize=False``)::

        p = z . b    loss = max(0, |y - p| - eps * sigma)    s = ||z||^2  (the intercept's 1 in)
        pa: tau = loss / s    pa1: tau = min(c, loss / s)    pa2: tau = loss / (s + 1 / (2c))
        u = sum(lam^a w) / sum(lam^a)    (the rows that carried the target, the row in)
        b += min(w / u, 1) * tau * sign(y - p) * z

    per target, from zero. ``u`` is the weights' own size, the rows' mean
    weight each counted by its decay since, so no factor on
    every weight moves the fit (docs/PLAN.md task 788); kept here as its two
    sums. ``sigma`` is the target's own EW std as the row
    arrives: ``sigma ** 2`` the EW variance of ``y`` around its EW mean over
    the rows with the target and a weight above 0, whatever the fit, each
    ``y`` joining after its own row is judged, every weight aged by every
    row's decay, written here as its definition, two passes over the
    history; before it is above 0 the tube has no width (docs/PLAN.md task
    202). A null target or a zero weight moves nothing; the
    coefficients never decay, ``weight_sum`` does. ``pred_j`` is null while the
    target's own weight, the rows that carried it, decayed, is below
    ``min_weight`` (hard rule 8, docs/PLAN.md task 115 (d)); ``weight_sum`` is
    every row's. Returns ``pred``, ``weight_sum`` and ``coef`` (after the row).

    Under ``standardize``, ``z`` is the row standardized against the
    features' EW moments with the row admitted at one row's weight of the
    stream, and its own once the fit is held, and the history kept at no
    less than one row's (:func:`_scaler_weights`, :func:`_row_map`), the
    moments learning each row at its weight. Until every feature's
    variance is known (:func:`_warm_terms`, :func:`_scales_known`), ``b`` is
    in those coordinates, ``p = z . b``, and ``coef`` is it
    read out with the moments as they stand (:func:`_read_out`); on the row
    they are known, ``b`` is read out so once and held in the caller's
    units, and from the next row ``p = [1, x] . b`` and the step is mapped
    by the row's own ``m`` and ``s`` (:func:`_mapped`; docs/PLAN.md task
    206). ``decay_lam``, where given, is the decay per clock unit in place
    of ``half_life``'s. With ``coef_min``, ``coef_max`` or ``coef_sum`` the
    slopes are projected (:func:`_projected_standardized`,
    :func:`_projected_in_units`; Euclidean without a scaler) at the start,
    after each step and, while the scaler warms up, after every row that
    moves it."""
    n, k = X.shape
    m = Y.shape[1]
    kt = k + 1 if fit_intercept else k
    pred = np.full((n, m), np.nan)
    weight_sum = np.full(n, np.nan)
    coef = np.full((n, m, kt), np.nan)
    box = _box(k, coef_min, coef_max, coef_sum)
    b = np.zeros((m, kt))
    if box is not None:
        ones = np.ones(k)
        b = np.array([_projected_standardized(r, box, ones, fit_intercept) for r in b])
    w_sum = 0.0
    w_target = np.zeros(m)
    history: list[list[list[float]]] = [[] for _ in range(m)]
    rows: list[np.ndarray] = []
    om: list[float] = []
    kish_w, kish_w2, held = 0.0, 0.0, False
    on: list[float] = []
    tm: list[np.ndarray] = []
    u_num = np.zeros(m)
    u_den = np.zeros(m)
    for i, d in _accepted_steps(X, dclock, gap_cap):
        lam = _decay(half_life, decay_lam, d)
        carried = ~np.isnan(Y[i]) & (w[i] > 0.0)
        u_num = lam * u_num + np.where(carried, w[i], 0.0)
        u_den = lam * u_den + np.where(carried, 1.0, 0.0)
        xt = np.concatenate(([1.0], X[i])) if fit_intercept else X[i]
        z = xt
        if standardize:
            admit, floor = _scaler_weights(kish_w, kish_w2, held, float(w[i]), om, on)
            factor = _scaler_factor(om, lam, floor)
            om, on, tm = (
                [o * factor for o in om],
                [o * factor for o in on],
                [t * factor for t in tm],
            )
            z, mv, sv = _row_map(rows, om, X[i], fit_intercept, admit)
        weight_sum[i] = w_sum
        p = b @ (xt if (held or not standardize) else z)
        pred[i] = np.where(w_target >= min_weight, p, np.nan)
        s = z @ z
        stepped = np.zeros(m, dtype=bool)
        for j in range(m):
            sigma2 = _ew_variance(history[j])
            _age_and_learn(history[j], lam, Y[i, j], w[i])
            if np.isnan(Y[i, j]) or not w[i] > 0.0:
                continue
            r = Y[i, j] - p[j]
            tube = eps * np.sqrt(sigma2) if sigma2 > 0.0 else 0.0
            if s <= 0.0:
                continue
            loss = max(0.0, abs(r) - tube)
            if loss == 0.0:
                continue
            tau = {
                "pa": loss / s,
                "pa1": min(c, loss / s),
                "pa2": loss / (s + 1.0 / (2.0 * c)),
            }[mode]
            step = min(w[i] / (u_num[j] / u_den[j]), 1.0) * tau * np.sign(r) * z
            if held:
                b[j] += _mapped(step, mv, sv, fit_intercept)
                if box is not None:
                    b[j] = _projected_in_units(b[j], box, mv, sv, fit_intercept)
            else:
                b[j] += step
                stepped[j] = True
        if standardize:
            if not held:
                t = (
                    _warm_terms(rows, om, X[i], float(w[i]), fit_intercept)
                    if w[i] > 0.0
                    else np.zeros(k)
                )
                tm.append(t)
            rows.append(X[i].copy())
            om.append(float(w[i]))
            on.append(1.0 if w[i] > 0.0 else 0.0)
        if box is not None and not held:
            # In the scaler's coordinates the bounds move with the scales:
            # every target is projected when a row moved them.
            if standardize:
                _, s_now = _moments(rows, om, fit_intercept)
                for j in range(m):
                    if w[i] > 0.0 or stepped[j]:
                        b[j] = _projected_standardized(b[j], box, s_now, fit_intercept)
            else:
                for j in np.flatnonzero(stepped):
                    b[j] = _projected_standardized(b[j], box, np.ones(k), fit_intercept)
        if standardize and not held:
            kish_w += w[i]
            kish_w2 += w[i] ** 2
            m_now, s_now = _moments(rows, om, fit_intercept)
            if _scales_known(kish_w, kish_w2, om, tm):
                held = True
                b = np.array([_read_out(r, m_now, s_now, fit_intercept) for r in b])
        w_sum = lam * w_sum + w[i]
        w_target = lam * w_target + np.where(np.isnan(Y[i]), 0.0, w[i])
        if standardize and not held:
            m_now, s_now = _moments(rows, om, fit_intercept)
            coef[i] = np.array([_read_out(r, m_now, s_now, fit_intercept) for r in b])
        else:
            coef[i] = b
    return {"pred": pred, "weight_sum": weight_sum, "coef": coef}


def sgd_ref(
    X: np.ndarray,
    Y: np.ndarray,
    dclock: np.ndarray,
    w: np.ndarray,
    *,
    loss: str = "squared",
    learning_rate: float = 0.01,
    schedule: str = "constant",
    power: float = 0.5,
    huber_delta: float = 1.345,
    quantile: float = 0.5,
    eps: float = 0.01,
    half_life: float = np.inf,
    fit_intercept: bool = True,
    min_weight: float = 0.0,
    gap_cap: float = np.inf,
    l2: float = 0.0,
    clip_gradient: float = np.inf,
    standardize: bool = False,
    decay_lam: float | None = None,
    coef_min: float | None = None,
    coef_max: float | None = None,
    coef_sum: float | None = None,
    huber_scale: str = "mad",
    huber_scale_half_life: float | None = None,
    target_spread: bool = True,
) -> dict[str, np.ndarray]:
    """Stochastic gradient descent as the ``sgd`` builder's docstring states
    it, unstandardized by default (``standardize=False``)::

        eta = z . b    p = link(eta)    d = dL / d eta
        squared: p - y                huber: clamp(p - y, +/- delta * s)
        quantile: 1{y < p} - tau      epsilon_insensitive: 0 within eps * s_y, else sign(p - y)
        poisson: exp(eta) - y         logistic: sigmoid(eta) - clamp(y, 0, 1)
        g_i = clamp(d * z_i * w / u + l2 * b_i, +/- clip_gradient)    b_i -= lr_i * g_i

    ``u = sum(lam^a w) / sum(lam^a)`` is the weights' own size over the
    rows that carried the target, the row in (docs/PLAN.md task 788), aged
    as ``w_target`` is: a row's weight is read over it wherever the step
    reads it (the gradient, the rate's cap, the level's comparison of its
    gains, ``lr * W / u < 1``, and the inverse-scaling rate,
    ``learning_rate / (1 + lam * weight_sum / u) ** power``).

    ``s`` is the scale of the target's out-of-sample residuals as the row
    arrives, under ``huber_scale``: ``"rms"``, the EW std, ``s ** 2`` the EW
    mean of ``(y - p) ** 2`` over the rows with the target, a weight above 0
    and a prediction, each joining after its own step, its weight aged by
    every row's decay (docs/PLAN.md task 195); ``"mad"``, the default, the EW
    median of ``|y - p|`` over the same rows over ``Φ⁻¹(3/4)``
    (``reference.EwMedian``; task 271). Either ages on
    ``huber_scale_half_life``, the model's decay unless given.
    ``s_y`` is the target's own EW std as the row arrives, as ``pa_ref``
    keeps it (docs/PLAN.md task 202). Before ``s`` is above 0 the Huber loss
    cuts nothing, and before ``s_y`` is the tube has no width.

    the ridge on the slopes only (the intercept's ``g_0 = clamp(d * w)``),
    and the clip a cap on each coordinate of the gradient, not on its norm
    (review 2026-10-05, TC6). ``lr`` is ``learning_rate`` for ``"constant"``, ``learning_rate / (1 +
    lam * weight_sum) ** power`` for ``"inv_scaling"`` with ``weight_sum`` the weight
    before the row and ``lam`` the row's decay (task 270 (h)-B), and
    ``learning_rate / (sqrt(G_i) + 1e-8)`` for ``"adagrad"``,
    ``G_i`` the sum of squared gradients with this row's in it. ``weight_sum``
    and ``G`` decay on the clock; the coefficients do not. Per target, from
    zero; a null target or a zero weight moves nothing. ``pred_j`` is ``p``,
    null while the target's own weight, the rows that carried it, decayed,
    is below ``min_weight`` (hard rule 8, docs/PLAN.md task 115 (d));
    ``weight_sum`` is every row's. Returns ``pred``, ``weight_sum`` and ``coef``
    (after the row), and ``clipped``, how many coordinates the clip bound.

    Under ``standardize``, ``z`` is the row standardized against the
    features' EW moments with the row admitted at one row's weight of the
    stream, and its own once the fit is held, and the history kept at no
    less than one row's (:func:`_scaler_weights`, :func:`_row_map`), the
    moments learning each row at its weight. Until every feature's
    variance is known (:func:`_warm_terms`, :func:`_scales_known`), ``b`` is
    in those coordinates, ``eta = z . b``, the ridge is on
    ``b`` there and ``coef`` is ``b`` read out with the moments as they stand
    (:func:`_read_out`); on the row they are known, ``b`` is read out
    so once and held in the caller's units, and from the next row ``eta =
    [1, x] . b``, the gradient is taken on ``z`` with the ridge on ``s_i *
    b_i``, and the step ``-lr_i * g_i`` is mapped by the row's own ``m`` and
    ``s`` (:func:`_mapped`; docs/PLAN.md task 206). ``decay_lam``, where
    given, is the decay per clock unit in place of ``half_life``'s. With
    ``coef_min``, ``coef_max`` or ``coef_sum`` the slopes are projected as
    :func:`pa_ref` projects them.

    ``target_spread`` (the builder's, task 278: D1, D2, D8, D-S): under the
    squared and Huber losses the clip is ``clip_gradient * s_y``, none
    before ``s_y`` is above 0, and AdaGrad's epsilon ``1e-8 * s_y``, its
    step 0 where its denominator is; under an identity link with an
    intercept, the target's level: ``W`` and ``W2`` the sums of its learned
    rows' weights and their squares, undecayed, ``a = w / W`` with the row
    in, the intercept's step is ``-a * d`` under the squared and Huber losses
    (``d`` their gradient) while ``lr * W < 1`` for the shared rate or the
    target's spread is not known, ``(n - 1) * WARMUP_PRECISION**2 < 2`` with
    ``n = W^2 / W2`` Kish's count, and under the sign-valued losses while it
    is not, the weighted median of the learned rows (:class:`LevelStart`),
    in place of its gradient's (AdaGrad's sum
    still learns it), and the gradient's for good once neither holds; on the
    target's first learned row that step alone, nothing else; and under a
    shared rate (not AdaGrad) and a loss with a curvature ``c``, its largest
    between the prediction and the target (1 for squared and Huber,
    ``max(p, y)`` for Poisson, at most 1/4 for logistic), the
    rate is capped so that ``q = lr * (w * c * |z|^2 + l2)`` (``z`` the row
    the step is taken on, the intercept's 1 in it) is at most 1, or ``1 -
    a`` with the intercept's 1 out while the level takes its step (review
    584, M6-1, M6-5). Off, the releases before it.    it."""
    n, k = X.shape
    m = Y.shape[1]
    kt = k + 1 if fit_intercept else k
    pred = np.full((n, m), np.nan)
    weight_sum = np.full(n, np.nan)
    coef = np.full((n, m, kt), np.nan)
    box = _box(k, coef_min, coef_max, coef_sum)
    b = np.zeros((m, kt))
    spread_units = target_spread and loss in ("squared", "huber")
    leveled = target_spread and fit_intercept and loss not in ("poisson", "logistic")
    lev_w, lev_w2 = np.zeros(m), np.zeros(m)
    starts = [LevelStart() for _ in range(m)]
    capped = (
        target_spread and schedule != "adagrad" and loss not in ("quantile", "epsilon_insensitive")
    )
    settled = np.zeros(m, dtype=bool)
    if box is not None:
        ones = np.ones(k)
        b = np.array([_projected_standardized(r, box, ones, fit_intercept) for r in b])
    rows: list[np.ndarray] = []
    om: list[float] = []
    kish_w, kish_w2, held = 0.0, 0.0, False
    on: list[float] = []
    tm: list[np.ndarray] = []
    G = np.zeros((m, kt))
    penalised = np.ones(kt)
    if fit_intercept:
        penalised[0] = 0.0
    clipped = 0
    w_sum = 0.0
    w_target = np.zeros(m)
    u_num, u_den = np.zeros(m), np.zeros(m)
    sig2, wsig = np.zeros(m), np.zeros(m)
    mads = [EwMedian() for _ in range(m)]
    history: list[list[list[float]]] = [[] for _ in range(m)]
    links = {
        "poisson": np.exp,
        "logistic": lambda e: 1.0 / (1.0 + np.exp(-e)),
    }
    for i, d in _accepted_steps(X, dclock, gap_cap):
        lam = _decay(half_life, decay_lam, d)
        G *= lam
        carried = ~np.isnan(Y[i]) & (w[i] > 0.0)
        u_num = lam * u_num + np.where(carried, w[i], 0.0)
        u_den = lam * u_den + np.where(carried, 1.0, 0.0)
        lam_s = lam if huber_scale_half_life is None else 0.5 ** (d / huber_scale_half_life)
        wsig *= lam_s
        for q in mads:
            q.age(lam_s)
        xt = np.concatenate(([1.0], X[i])) if fit_intercept else X[i]
        z, scale = xt, np.ones(kt)
        if standardize:
            admit, floor = _scaler_weights(kish_w, kish_w2, held, float(w[i]), om, on)
            factor = _scaler_factor(om, lam, floor)
            om, on, tm = (
                [o * factor for o in om],
                [o * factor for o in on],
                [t * factor for t in tm],
            )
            z, mv, scale = _row_map(rows, om, X[i], fit_intercept, admit)
        weight_sum[i] = w_sum
        p = links.get(loss, lambda e: e)(b @ (xt if (held or not standardize) else z))
        predicted = w_target >= min_weight
        pred[i] = np.where(predicted, p, np.nan)
        stepped = np.zeros(m, dtype=bool)
        for j in range(m):
            s_y2 = _ew_variance(history[j])
            _age_and_learn(history[j], lam, Y[i, j], w[i])
            if np.isnan(Y[i, j]) or not w[i] > 0.0:
                continue
            own = u_num[j] / u_den[j]
            w_rel = w[i] / own
            unit = (np.sqrt(s_y2) if s_y2 > 0.0 else 0.0) if spread_units else 1.0
            clip = clip_gradient * unit if unit > 0.0 else np.inf
            ada_eps = 1e-8 * unit
            yj = min(max(Y[i, j], 0.0), 1.0) if loss == "logistic" else Y[i, j]
            e = p[j] - yj
            s = np.sqrt(sig2[j]) if sig2[j] > 0.0 else None
            if huber_scale == "mad":
                s = mads[j].scale()
            cut = huber_delta * s if s is not None else np.inf
            tube = eps * np.sqrt(s_y2) if s_y2 > 0.0 else 0.0
            dl = {
                "squared": e,
                "poisson": e,
                "logistic": e,
                "huber": min(max(e, -cut), cut),
                "quantile": float(yj < p[j]) - quantile,
                "epsilon_insensitive": 0.0 if abs(e) <= tube else float(np.sign(e)),
            }[loss]
            # The scale learns from the prediction the fit made, whether or
            # not `min_weight` withholds it from the output (task 278, D10).
            if np.isfinite(p[j]):
                sig2[j] = (wsig[j] * sig2[j] + w[i] * e * e) / (wsig[j] + w[i])
                wsig[j] += w[i]
                mads[j].add(abs(e), w[i])
            if schedule == "constant":
                lr_row = learning_rate
            elif schedule == "inv_scaling":
                lr_row = learning_rate / (1.0 + lam * w_sum / own) ** power
            else:
                lr_row = None
            level_step = None
            level_gain = 0.0
            if leveled and not settled[j]:
                first = lev_w[j] == 0.0
                lev_w[j] += w[i]
                lev_w2[j] += w[i] ** 2
                a = w[i] / lev_w[j]
                young = (lev_w[j] ** 2 / lev_w2[j] - 1.0) * WARMUP_PRECISION**2 < 2.0
                if loss in ("squared", "huber"):
                    step0 = -a * dl
                    warm = young or (lr_row is not None and lr_row * (lev_w[j] / own) < 1.0)
                else:
                    warm = young
                    step0 = starts[j].step(yj - p[j], w[i]) if young else 0.0
                if first:
                    b[j][0] += step0
                    continue
                if warm:
                    level_step, level_gain = step0, a
                else:
                    settled[j] = True
            # The ridge on the slope in the row's coordinates: `b` itself
            # while it is held there, `s_i * b_i` once it is in the caller's
            # units. Clip the unweighted loss gradient before multiplying by
            # the row weight so uniform weight scaling stays invariant (GLF-06).
            g_loss = dl * z
            pen = l2 * penalised * (scale * b[j] if held else b[j])
            clipped += int((np.abs(g_loss) > clip).sum() + (np.abs(pen) > clip).sum())
            g = np.clip(g_loss, -clip, clip) * w_rel + np.clip(pen, -clip, clip)
            if schedule == "constant":
                lr = learning_rate
            elif schedule == "inv_scaling":
                lr = learning_rate / (1.0 + lam * w_sum / own) ** power
            else:
                G[j] += g * g
                den = np.sqrt(G[j]) + ada_eps
                lr = np.where(den > 0.0, learning_rate / np.where(den > 0.0, den, 1.0), 0.0)
            if capped:
                # The rate capped so that the step cannot overshoot its own
                # row: `q = lr * (w * c * |z|^2 + l2)` at most 1, or what the
                # level's step leaves of it (review 584, M6-1).
                # The loss's largest curvature between the prediction and
                # the target, so the step cannot move it past the target.
                if loss == "poisson":
                    c = max(p[j], yj)
                elif loss == "logistic":
                    if (p[j] - 0.5) * (yj - 0.5) <= 0.0:
                        c = 0.25
                    else:
                        c = max(p[j] * (1.0 - p[j]), yj * (1.0 - yj))
                else:
                    c = 1.0
                zs = float(z[1:] @ z[1:]) if fit_intercept else float(z @ z)
                if level_step is not None:
                    along, budget = w_rel * c * zs + l2, 1.0 - level_gain
                else:
                    along, budget = w_rel * c * (zs + float(fit_intercept)) + l2, 1.0
                if lr * along > budget:
                    lr = budget / along
            delta = -lr * g
            if level_step is not None:
                delta[0] = level_step
            if held:
                b[j] += _mapped(delta, mv, scale, fit_intercept)
                if box is not None:
                    b[j] = _projected_in_units(b[j], box, mv, scale, fit_intercept)
            else:
                b[j] += delta
                stepped[j] = True
        if standardize:
            if not held:
                t = (
                    _warm_terms(rows, om, X[i], float(w[i]), fit_intercept)
                    if w[i] > 0.0
                    else np.zeros(k)
                )
                tm.append(t)
            rows.append(X[i].copy())
            om.append(float(w[i]))
            on.append(1.0 if w[i] > 0.0 else 0.0)
        if box is not None and not held:
            # In the scaler's coordinates the bounds move with the scales:
            # every target is projected when a row moved them.
            if standardize:
                _, s_now = _moments(rows, om, fit_intercept)
                for j in range(m):
                    if w[i] > 0.0 or stepped[j]:
                        b[j] = _projected_standardized(b[j], box, s_now, fit_intercept)
            else:
                for j in np.flatnonzero(stepped):
                    b[j] = _projected_standardized(b[j], box, np.ones(k), fit_intercept)
        if standardize and not held:
            kish_w += w[i]
            kish_w2 += w[i] ** 2
            m_now, s_now = _moments(rows, om, fit_intercept)
            if _scales_known(kish_w, kish_w2, om, tm):
                held = True
                b = np.array([_read_out(r, m_now, s_now, fit_intercept) for r in b])
        w_sum = lam * w_sum + w[i]
        w_target = lam * w_target + np.where(np.isnan(Y[i]), 0.0, w[i])
        if standardize and not held:
            m_now, s_now = _moments(rows, om, fit_intercept)
            coef[i] = np.array([_read_out(r, m_now, s_now, fit_intercept) for r in b])
        else:
            coef[i] = b
    return {"pred": pred, "weight_sum": weight_sum, "coef": coef, "clipped": clipped}


def holt_ref(
    Y: np.ndarray,
    t: np.ndarray,
    w: np.ndarray,
    *,
    half_life: float,
    trend_half_life: float | None = None,
    min_weight: float = 0.0,
    gap_cap: float = np.inf,
) -> dict[str, np.ndarray]:
    """Holt's linear trend as the ``holt`` builder's docstring states it, per
    target, with ``s`` the clock since the target was last observed (this
    row's step included) and ``e = y - pred``::

        pred = l + b * s
        g_t  = w / (lam_l * W + w)                 W' = lam_l * W + w
        h_t  = g * (c / s) / (lam_b * V + c)       V' = lam_b * V + c
        c    = min(s, sqrt(3) / ln(2) * trend_half_life)
        g_f  = w * (1 / S0 + a**2 / Q)             h_f = w * a / Q
        l'   = pred + max(g_f, g_t) * e            b' = b + max(h_f, h_t) * e

    ``lam_l = 0.5 ** (s / half_life)`` and ``lam_b`` likewise at
    ``trend_half_life``, default four times the level's. ``S0``, ``a`` and
    ``Q`` are the weighted least-squares line's through every observation so
    far, this row's included, summed here from their definitions: the
    observations' weight, their weighted mean age on the clock and the
    spread of their ages about it (task 278, D-H); with ``Q = 0`` the line
    fit's gains are ``w / S0`` and 0. An infinite half-life gives no textbook
    gain, and ``h_t`` is 0 while the trend has gathered no clock (``V = 0``
    at ``s = 0``). The first observation sets the
    level. A null target or a zero weight leaves ``l``, ``b``, ``W`` and
    ``V`` where they were and carries its clock to the next observation.
    ``pred`` is emitted from the second observation's row on, once the
    target's weight -- the rows it was present on, at their raw weights,
    decayed at the level half-life and seen before the row's own step --
    reaches ``min_weight``; ``weight_sum`` is every row's weight so decayed.
    Each clock step is capped at ``gap_cap``. Returns ``pred``,
    ``weight_sum`` and ``coef`` (``[level, trend]`` after the row, NaN until
    the first observation)."""
    n, m = Y.shape
    th = 4.0 * half_life if trend_half_life is None else trend_half_life

    def lam(s: float, h: float) -> float:
        return 1.0 if np.isinf(h) else 0.5 ** (s / h)

    pred = np.full((n, m), np.nan)
    weight_sum = np.full(n, np.nan)
    coef = np.full((n, m, 2), np.nan)
    level = np.full(m, np.nan)
    trend = np.zeros(m)
    W = np.zeros(m)
    V = np.zeros(m)
    since = np.zeros(m)
    seen = np.zeros(m, dtype=int)
    w_sum, w_own = 0.0, np.zeros(m)
    clock = 0.0
    obs: list[list[tuple[float, float]]] = [[] for _ in range(m)]
    for i in range(n):
        d = 0.0 if i == 0 else min(max(t[i] - t[i - 1], 0.0), gap_cap)
        clock += d
        weight_sum[i] = w_sum
        for j in range(m):
            since[j] += d
            s = since[j]
            if seen[j] >= 1 and w_own[j] >= min_weight and w_own[j] > 0.0:
                pred[i, j] = level[j] + trend[j] * s
            if np.isnan(Y[i, j]) or not w[i] > 0.0:
                continue
            obs[j].append((clock, w[i]))
            if seen[j] == 0:
                level[j], W[j] = Y[i, j], w[i]
            else:
                p = level[j] + trend[j] * s
                e = Y[i, j] - p
                at, wt = np.array(obs[j]).T
                age = clock - at
                s0 = wt.sum()
                a = (wt * age).sum() / s0
                q = (wt * (age - a) ** 2).sum()
                g_f, h_f = (w[i] / s0 + w[i] * a * a / q, w[i] * a / q) if q > 0 else (w[i] / s0, 0)
                ll = lam(s, half_life)
                g_t = 0.0 if np.isinf(half_life) else w[i] / (ll * W[j] + w[i])
                g = max(g_f, g_t)
                W[j] = ll * W[j] + w[i]
                h = h_f
                c = min(s, 3**0.5 / np.log(2) * th)
                V[j] = lam(s, th) * V[j] + c
                if V[j] > 0.0 and not np.isinf(th):
                    h = max(h_f, g * (c / s if s > 0.0 else 1.0) / V[j])
                level[j] = p + g * e
                trend[j] += h * e
            seen[j] += 1
            since[j] = 0.0
        step = lam(d, half_life)
        w_sum = step * w_sum + w[i]
        w_own = step * w_own + w[i] * ~np.isnan(Y[i])
        for j in range(m):
            if seen[j]:
                coef[i, j] = (level[j], trend[j])
    return {"pred": pred, "weight_sum": weight_sum, "coef": coef}
