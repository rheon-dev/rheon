"""The warnings of the library's promise: a name on its way out, and a surface
that is not yet promised. Nothing here imports the rest of the package, so
every module can use it.
"""

from __future__ import annotations

import functools
import os
import sys
import threading
import warnings
from collections.abc import Callable
from types import FrameType

from rheon import _env

#: The environment variable that turns :class:`UnstableWarning` on, as
#: ``POLARS_WARN_UNSTABLE`` does Polars' own: ``1`` and nothing else.
UNSTABLE_VAR = "RHEON_WARN_UNSTABLE"


class RheonWarning(Warning):
    """Base warning class for every warning issued by rheon.

    Filter on :class:`RheonWarning` to silence or elevate all rheon warnings
    at once. Each subclass also inherits from its matching Python built-in
    warning category so existing filters continue to work:

    .. list-table::
       :header-rows: 1
       :widths: 55 45

       * - warning class
         - standard category
       * - :class:`~rheon.ReadinessWarning`,
           :class:`~rheon.polars.OrderNotGuaranteedWarning`,
           :class:`~rheon.polars.ConsumedSourceWarning`, and
           :class:`~rheon.UnstableWarning`
         - ``UserWarning``
       * - :class:`~rheon.RheonDeprecationWarning`
         - ``DeprecationWarning``

    .. rubric:: Examples

    .. code-block:: python

        import warnings

        warnings.simplefilter("ignore", rp.RheonWarning)   # silence every rheon warning
        print(issubclass(rp.ReadinessWarning, rp.RheonWarning))

    .. code-block:: text

        True
    """


class RheonDeprecationWarning(RheonWarning, DeprecationWarning):
    """Warning issued when a deprecated spelling or moved path is used.

    Issued for legacy names still accepted until the next major release:

    - legacy environment variables (``POLARS_ONLINE_MAX_THREADS`` for
      ``RHEON_MAX_THREADS``, and the same prefix for ``RHEON_TIMING``,
      ``RHEON_WARN_UNSTABLE``, and ``RHEON_SKIP_CPU_CHECK``), read once at
      ``import rheon`` when the new name is unset;
    - window operators exported at the root of :mod:`rheon.polars` in 2.0
      (such as ``rp.ewm_mean``), which forward to :mod:`rheon.polars.ops`
      with this warning on each call.

    Any other renamed parameter or function is refused outright with
    ``TypeError`` or ``ValueError`` naming the replacement. Because Python
    displays ``DeprecationWarning`` by default only in ``__main__`` and test
    runners, enable it everywhere with
    ``warnings.simplefilter("default", rheon.RheonDeprecationWarning)``.

    .. rubric:: Examples

    .. code-block:: python

        import warnings

        warnings.simplefilter("error", rp.RheonDeprecationWarning)   # turn into an error
        print(issubclass(rp.RheonDeprecationWarning, DeprecationWarning))

    .. code-block:: text

        True

    .. rubric:: See also

    - :class:`RheonWarning`, the base class shared by every rheon warning.
    """


class UnstableWarning(RheonWarning, UserWarning):
    """Warning issued when an unstable API surface is called.

    Issued only when ``RHEON_WARN_UNSTABLE=1`` is set in the environment,
    matching Polars' ``POLARS_WARN_UNSTABLE``. Once :mod:`rheon.polars` is
    imported, calls emit :class:`rheon.polars.UnstableWarning`, which also
    inherits from ``polars.exceptions.UnstableWarning``.

    Unstable surfaces mark themselves in their docstrings and may change in
    any release without constituting a breaking change:

    - :meth:`rheon.polars.ModelBank.fit_predict_arrow`,
      :meth:`rheon.polars.ModelBank.predict_arrow`, and
      :class:`rheon.ArrowStruct`;
    - :mod:`rheon.polars.sim`, :mod:`rheon.corr`, and the gradient-boosted-tree
      adapters for XGBoost and LightGBM.

    Every other public symbol in ``__all__`` is stable.

    .. rubric:: Examples

    .. code-block:: python

        print(issubclass(rheon.UnstableWarning, rheon.RheonWarning))

    .. code-block:: text

        True

    .. rubric:: See also

    - :class:`RheonWarning`, the base class shared by every rheon warning.
    - :class:`rheon.polars.UnstableWarning`, the Polars-parented subclass.
    """


#: The module that holds the Polars-parented :class:`UnstableWarning`, once
#: `rheon.polars` has imported it.
_POLARS_WARNINGS = "rheon.polars._warnings"


def _unstable_class() -> type[UnstableWarning]:
    """The :class:`UnstableWarning` to issue: ``rheon.polars``'s, a Polars
    ``UnstableWarning`` too, once that is imported, and this module's
    otherwise."""
    polars_warnings = sys.modules.get(_POLARS_WARNINGS)
    if polars_warnings is None:
        return UnstableWarning
    cls: type[UnstableWarning] = polars_warnings.UnstableWarning
    return cls


def _unstable_on() -> bool:
    return _env.get(UNSTABLE_VAR) == "1"


def warn_unstable(what: str, *, stacklevel: int = 3) -> None:
    """An :class:`UnstableWarning` about ``what``, when the variable is ``1``.
    ``stacklevel`` counts from the caller of this function: 3 is the caller's
    caller, the user's line under a wrapper."""
    if not _unstable_on():
        return
    # The variable the `1` was read from: under the old name alone, unsetting
    # the new one silenced nothing (review fable2, Y7).
    var = _env.read_from(UNSTABLE_VAR)
    warnings.warn(
        f"{what}: this is unstable, so it may change in any release without that counting "
        f"as a breaking change. Set {var}=0, or unset it, to silence this warning.",
        _unstable_class(),
        stacklevel=stacklevel,
    )


#: How deep this thread is in calls to functions labelled unstable, so that
#: only the outermost warns: one of a module's functions calling another is
#: one call of the user's.
_inside = threading.local()


def unstable[**P, R](what: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """A function that raises :class:`UnstableWarning` about ``what`` on each
    call, under the variable, and otherwise runs as it is. A call made from
    inside another labelled call does not warn again."""

    def decorate(fn: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            depth = getattr(_inside, "depth", 0)
            if depth == 0:
                warn_unstable(what)
            _inside.depth = depth + 1
            try:
                return fn(*args, **kwargs)
            finally:
                _inside.depth = depth

        return wrapper

    return decorate


#: The attribute that marks a name kept only to refuse its old spelling: the
#: API snapshot and the reference leave such a name out, so both show the new
#: name only (``_renamed.is_renamed`` reads it).
RENAMED_MARK = "__rheon_renamed__"

#: The attribute that marks a forward kept, with a deprecation warning, under
#: the path a function had in a release before it moved (``_renamed.is_moved``
#: reads it). Such a forward carries ``RENAMED_MARK`` too.
MOVED_MARK = "__rheon_moved__"


class ReadinessWarning(RheonWarning, UserWarning):
    """Warning issued when a fit is not ready, hits a cap, or drops rows.

    Surfaces once per event the conditions that rows also record in
    ``withheld_reason``, ``settled_frac``, ``support_coef``, or
    :meth:`~rheon.polars.ModelBank.summary`, so you can adjust settings before
    inspecting the output. Filter it with
    ``warnings.simplefilter("ignore", rheon.ReadinessWarning)`` when an
    emitted condition is intentional.

    Learning calls (:meth:`~rheon.polars.ModelBank.fit`,
    :meth:`~rheon.polars.ModelBank.fit_predict`,
    :meth:`~rheon.polars.ModelBank.fit_predict_batches`, and
    ``lf.rheon.fit_predict``), streaming operators in
    :mod:`rheon.polars.stream`, and offline solvers in :mod:`rheon.gram`
    issue it; serving calls (``predict``) never do. Messages open with the
    spec name, group key when grouped, and session value under
    ``group_close="session"`` (for example,
    ``spec "m" group "g" session "a":``), so separate groups and session spans
    produce distinct warning texts.

    Conditions reported:

    - **Ridge-dominated coefficient.** On an emitted row, ``support_coef``
      falls below ``0.5`` because a duplicated or constant feature or a large
      ridge outweighs the data.
    - **Unmet ``max_error_inflation`` gate.** The gate has withheld every row
      for a further half-life and projects that ``error_inflation`` stays
      above ``max_error_inflation`` at the current arrival rate. Suggests a
      longer ``half_life`` or looser threshold (``kalman`` never issues this
      because its gate evaluates per-row leverage).
    - **A ``max_error_inflation`` gate the settings keep shut.** Emitted once,
      at the first learning call, before any row is read: on ``ewridge``,
      ``ar`` or ``vector_ar`` with no clock column, the decay (or a hard
      window) caps the rows' effective number (Kish's size) at or below what
      the model's coefficients need, so no row can ever be predicted. Names the
      ceiling, the need, and the ``half_life``, ``window_size``, coefficient
      count, ``ridge``, ``max_error_inflation`` or ``error_inflation_form``
      that would open it.
    - **Unmet ``min_weight`` gate.** The gate has withheld every row for a
      further half-life and the projected steady-state weight
      (``weight_sum_settled`` in :meth:`~rheon.polars.ModelBank.summary`)
      sits below ``min_weight``. Notes separately when a sparse target falls
      short because of null target rows.
    - **A ``quantile`` fit with too few rows for its coefficients.** Its
      predictions stay withheld as ``not_identified`` because the decay holds
      the rows' effective number (Kish's size) under about two rows a
      coefficient. Emitted at the first learning call where the settings alone
      say so (no clock and no weight column), and otherwise once every row has
      been withheld for a further half-life. Names the ``half_life`` that
      would serve them.
    - **Diagnostic horizon limits.** Emitted once on the first learning call
      when ``ljung_box`` has no clock-span form under ``clock`` + ``embargo``
      (naming ``horizon_rows`` and ``horizon_span=0``), when ``label_clock``
      supplies no fixed horizon (naming ``horizon_span``), or when row-based
      Newey-West lags derived from ``embargo`` are capped at 64.
    - **Memory caps, refit budgets, and dropped rows.** Emitted once when a
      model, bank, or :mod:`rheon.polars.stream` operator approaches or hits
      ``max_state_bytes``, ``max_total_bytes``, ``refit_budget``, or
      ``max_held_rows``, when ``on_step_back="skip"`` drops step-back rows,
      or when model-specific guards fire (such as ``krls`` scale drift or
      ``half_space_trees`` out-of-range features).
    - **Offline solver iteration limits.** :func:`rheon.gram.lasso_path` issues
      it once per call when coordinate descent hits ``max_iter`` on any
      penalty, and :func:`rheon.gram.solve` issues it if a bounded solve
      ends on a point that is not optimal. Online ``lasso`` counts non-convergence in
      :meth:`~rheon.polars.ModelBank.solve_failures` instead.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        import warnings

        # 400 rows a step apart, with a half-life of 20 steps: the weight tops out near 29.
        spec = rp.spec.ewridge(
            "ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=20.0,
            gap_cap=5.0, min_weight=50.0,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rp.ModelBank([spec]).fit_predict(df)
        for w in caught:
            print(type(w.message).__name__, str(w.message).split(" has not")[0])

    .. code-block:: text

        ReadinessWarning spec "ridge": min_weight = 50

    .. rubric:: See also

    - `Is it ready?
      <https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#is-it-ready>`_,
      for readiness gates and how each warning relates to withheld output.
    - :meth:`rheon.polars.ModelBank.summary`, whose ``weight_sum_settled``
      column reports the steady-state weight ceiling.
    - :class:`RheonWarning`, the base class shared by every rheon warning.

    .. rubric:: Notes

    The first three readiness checks activate only after ``settled_frac``
    reaches ``0.95`` (within 5% of steady state under decay) so early noisy
    variances do not trigger irreversible warnings. When decay is off,
    ``settled_frac`` is null and those checks do not fire; inspect
    ``support_coef``, ``withheld_reason``, and
    :meth:`~rheon.polars.ModelBank.summary` directly.

    The ``max_error_inflation`` and ``min_weight`` checks wait one full
    half-life of consecutive withheld rows along the learned clock; any
    emitted row resets the wait, and saved states preserve the wait across
    resumes. Under ``embargo``, both checks read ``settled_frac`` on the
    learned clock rather than the held-row clock.

    At row spacing ``d`` and weight ``w``, the projected steady-state ceiling
    is ``w / (1 - 2 ** (-d / half_life))``. When rows are too uneven to
    project, or when a target stops arriving altogether, the message omits
    the numeric projection. Zero-weight rows do not advance any clock, do not
    reset the wait, and never trigger a warning.
    """


def _user_stacklevel() -> int:
    """The ``stacklevel`` that attributes a warning to the first frame outside
    this package, so it points at the caller's line and not at the library's.
    Counted from the function that calls this and then ``warnings.warn``."""
    here = os.path.dirname(os.path.abspath(__file__)) + os.sep
    frame: FrameType | None = sys._getframe(1)
    level = 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(here):
        frame = frame.f_back
        level += 1
    return level
