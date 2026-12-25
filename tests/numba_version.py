"""Tests that need numba, on a NumPy newer than numba allows.

numba refuses to import on a NumPy past the cap it declares (0.68.1:
``numpy<2.6``), and hfhd imports numba. The legs of ``suites.yml`` and the
canary that run the suite on the newest NumPy and on its next release
candidate go past that cap, where these tests cannot run and every other test
should. So the cap is read from numba's own metadata, and past it the tests
marked ``needs_numba`` skip, naming both versions. On any NumPy numba allows,
as in every other job, nothing is skipped and an import that fails is an
error: this is a version guard, not an ``importorskip``.
"""

from __future__ import annotations

import re
from importlib.metadata import requires, version

import pytest


def below(numpy: str, cap: str) -> bool:
    """Whether a NumPy is under a cap of ``major.minor``. A prerelease of the
    cap is not, as PEP 440 reads ``<2.6`` for 2.6.0rc1."""
    major, minor = numpy.split(".")[:2]
    top, under = cap.split(".")[:2]
    return (int(major), int(minor)) < (int(top), int(under))


NUMPY = version("numpy")
(CAP,) = (
    m[1] for r in requires("numba") or [] if (m := re.match(r"numpy\b[^;]*<(\d+\.\d+)[^;]*$", r))
)
NUMBA_RUNS = below(NUMPY, CAP)

needs_numba = pytest.mark.skipif(
    not NUMBA_RUNS,
    reason=f"needs numba, whose {version('numba')} takes numpy<{CAP}, and this is {NUMPY}",
)
