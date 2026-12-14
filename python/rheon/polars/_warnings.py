"""Polars-parented :class:`UnstableWarning` issued by :mod:`rheon.polars`.

Inherits from both :class:`rheon.UnstableWarning` and
``polars.exceptions.UnstableWarning`` so filters on either class match
unstable-API warnings on Polars paths.
"""

# Importing this module is what turns `rheon._warnings.warn_unstable` to this
# class: `rheon.polars` imports it first.

from __future__ import annotations

from polars.exceptions import UnstableWarning as _PolarsUnstableWarning

from rheon import _warnings

__all__ = ["UnstableWarning"]


class UnstableWarning(_warnings.UnstableWarning, _PolarsUnstableWarning):
    """Warning issued on Polars paths when an unstable API surface is called.

    Issued only when ``RHEON_WARN_UNSTABLE=1`` is set in the environment.
    Inherits from :class:`rheon.UnstableWarning` and
    ``polars.exceptions.UnstableWarning`` so a filter on either catches it.
    See :class:`rheon.UnstableWarning` for the list of unstable surfaces.

    .. rubric:: Examples

    .. code-block:: python

        print(issubclass(rp.UnstableWarning, pl.exceptions.UnstableWarning))

    .. code-block:: text

        True

    .. rubric:: See also

    - :class:`rheon.UnstableWarning`, the Polars-free base class listing every
      unstable surface.
    - :class:`rheon.RheonWarning`, the base class shared by every rheon
      warning.
    """
