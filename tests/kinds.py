"""Kinds the tests treat alike, named once.

``CLASSIFIERS`` are the kinds that read a column of classes through
``label`` (and ``classes``) in place of ``targets``: a builder of one takes
``label=`` and ``classes=``, and its fields are ``class`` and ``p_<class>``.
"""

from __future__ import annotations

import numpy as np
import polars as pl

CLASSIFIERS = frozenset(
    {
        "ew_class",
        "hoeffding_tree_classifier",
        "amf_classifier",
        "hat_classifier",
        "sgt_classifier",
        "arf_classifier",
        "online_bagging_classifier",
        "online_boosting_classifier",
        "knn_classifier",
        "ordinal",
    }
)


def ordinal_labels(df: pl.DataFrame, seed: int = 809, scale: float = 1.0) -> pl.DataFrame:
    """``df`` with ``y`` the classes ``a`` and ``b`` of a logistic latent in
    ``x0`` and ``x1``, for ``ordinal``: the classes the sweeps cut from their
    target are near separated, and a near-separated class's threshold rests
    on the few rows at the boundary, so ``ordinal``'s start rightly waits on
    them past these short streams."""
    noise = np.random.default_rng(seed).logistic(size=df.height)
    latent = scale * (2.0 * df["x0"].to_numpy() - df["x1"].to_numpy()) + noise
    return df.with_columns(y=pl.Series(np.where(latent > 0.0, "a", "b")))
