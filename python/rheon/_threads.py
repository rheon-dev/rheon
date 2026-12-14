"""The thread count a bank runs on: the ``threads`` argument checked where it is
given, and the pool size it names. Native calls only, so every module can use it."""

from __future__ import annotations

import operator

from rheon import _rheon as _native


def _threads_refusal(shown: str) -> str:
    """The text that refuses a ``threads`` argument: the Rust side's, word for
    word (``rheon_polars::threads_refusal``), so either side says the same."""
    return (
        f"threads: {shown} is not a number of threads, and 0 is not one thread per core here, "
        "as it is in RHEON_MAX_THREADS. Give an integer of 1 or more, or leave threads "
        "out (None in Python) to take the count from RHEON_MAX_THREADS, else one thread "
        "per core."
    )


def _check_threads(threads: object) -> int | None:
    """``threads`` checked where it is given, before anything is built: ``None``
    or an integer of 1 or more -- anything ``operator.index`` reads as one,
    numpy's integers included (task 269, D-6). A bool, a float or another
    type is a ``TypeError``, and 0, a negative integer or a count above the
    bound one pool may have a ``ValueError``, each with the message the
    native side raises for the same value, and each before any pool is
    built."""
    if threads is None:
        return None
    if isinstance(threads, bool):
        raise TypeError(_threads_refusal(repr(threads)))
    try:
        count = operator.index(threads)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(_threads_refusal(repr(threads))) from None
    if count < 1:
        raise ValueError(_threads_refusal(repr(threads)))
    if count > _native.max_threads():
        raise ValueError(_native.threads_too_many(repr(threads)))
    return count


def thread_pool_size(*, threads: int | None = None) -> int:
    """Return the number of worker threads a model bank runs on.

    Use this function to inspect the effective thread count before creating a
    :class:`~rheon.polars.ModelBank`, or to check how ``RHEON_MAX_THREADS``
    resolves. Polars manages its own threads separately via
    ``POLARS_MAX_THREADS`` and ``pl.thread_pool_size()``.

    .. rubric:: Parameters

    ``threads``
        Worker thread count, matching :class:`~rheon.polars.ModelBank`'s
        ``threads`` argument. Default ``None`` queries the shared bank threads
        governed by ``RHEON_MAX_THREADS`` (unset or ``0`` selects one thread
        per core; fixed on first use and initialized here if not yet started).
        Passing a positive integer validates and returns that count without
        starting new threads.

    .. rubric:: Returns

    ``int``: resolved number of bank worker threads.

    .. rubric:: Raises

    ``TypeError``
        ``threads`` is not an integer (booleans are refused).
    ``ValueError``
        ``threads`` is below ``1`` or above ``max(1024, cpu_count)``, or
        ``threads`` is ``None`` and ``RHEON_MAX_THREADS`` is not a valid
        non-negative integer within the same upper bound.

    .. rubric:: Examples

    .. code-block:: python

        print(rp.thread_pool_size(threads=2))   # 2: validated without starting threads

    .. code-block:: text

        2

    .. rubric:: See also

    - :class:`rheon.polars.ModelBank`, whose ``threads`` argument uses the
      same validation and limits.
    """
    return int(_native.thread_pool_size(_check_threads(threads)))
