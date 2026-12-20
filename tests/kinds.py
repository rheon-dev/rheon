"""Kinds the tests treat alike, named once.

``CLASSIFIERS`` are the kinds that read a column of classes through
``label`` (and ``classes``) in place of ``targets``: a builder of one takes
``label=`` and ``classes=``, and its fields are ``class`` and ``p_<class>``.
"""

from __future__ import annotations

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
        "multinomial",
    }
)
