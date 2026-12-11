"""Reference (oracle) for ``ewridge``'s identification rule: whether a row's
prediction is estimable from the rows a fit holds, and the row's leverage.

A row ``x`` is estimable from rows ``X`` (each with an intercept) where
``[1, x]`` is in the row space of ``X``: ``scipy.linalg.null_space`` of the
weighted rows spans every direction they leave open, and ``[1, x]`` has no
part along it. Its leverage is the definition, written with ``numpy``'s
pseudo-inverse on the weighted covariance::

    h(x) = (1 + z' C^+ z) / n_kish      z = x - m,  m and C the rows'
                                         weighted mean and covariance,
                                         n_kish = (sum w)^2 / sum w^2

infinite where ``x`` is not estimable. ``ewridge`` withholds the row where
``sqrt(1 + h(x))`` reaches its limit, and its noise gate reads
``max(edf / n_kish, h(x))``, ``edf`` the rows' rank here (the ridge is
numerical), against ``max_error_inflation``.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import null_space


def judge(rows: np.ndarray, w: np.ndarray, x: np.ndarray) -> tuple[bool, float, float]:
    """``(estimable, h, edf / n_kish)`` of row ``x`` from ``rows`` (no
    intercept column) weighted ``w``."""
    a = np.column_stack([np.ones(len(rows)), rows]) * np.sqrt(w)[:, None]
    xa = np.concatenate([[1.0], x])
    open_ = null_space(a)
    estimable = open_.size == 0 or float(np.abs(open_.T @ xa).max()) < 1e-8 * max(
        1.0, float(np.abs(xa).max())
    )
    total = float(w.sum())
    n_kish = total**2 / float((w**2).sum())
    mean = (w[:, None] * rows).sum(axis=0) / total
    centred = rows - mean
    cov = (w[:, None] * centred).T @ centred / total
    z = x - mean
    h = float((1.0 + z @ np.linalg.pinv(cov) @ z) / n_kish) if estimable else np.inf
    edf = float(np.linalg.matrix_rank(a))
    return estimable, h, edf / n_kish


def lstsq_pred(rows: np.ndarray, y: np.ndarray, w: np.ndarray, x: np.ndarray) -> float:
    """``numpy``'s minimum-norm weighted least-squares prediction at ``x``."""
    sw = np.sqrt(w)
    a = np.column_stack([np.ones(len(rows)), rows]) * sw[:, None]
    beta = np.linalg.lstsq(a, y * sw, rcond=None)[0]
    return float(np.concatenate([[1.0], x]) @ beta)
