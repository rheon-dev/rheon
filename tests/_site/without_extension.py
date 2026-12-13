"""The compiled extension is unimportable while the static checks run.

``scripts/gate.sh`` and ``scripts/quick.sh`` run the checks that need no
build (``tests/static_checks.py``) first, before the extension is built, and
leave them out of the later runs. A static check that read the extension
would read whatever build the checkout last held: a stale one, or none in a
fresh checkout, and the check would never run against the fresh build. So
while they run (``RHEON_STATIC_CHECKS=1``), importing ``rheon._rheon`` -- and
with it ``rheon`` -- fails, in the pytest process (``tests/conftest.py``) and
in every child interpreter whose path holds this directory
(``sitecustomize.py`` beside this file), and ``tests/cargo_build.py`` builds
nothing. A check that fails only under it belongs out of
``tests/static_checks.py``.
"""

from __future__ import annotations

import os
import sys

#: The environment variable that turns the block on.
ENV = "RHEON_STATIC_CHECKS"

#: The extension's module.
EXTENSION = "rheon._rheon"


def active() -> bool:
    """Whether this process runs the static checks."""
    return os.environ.get(ENV) == "1"


class WithoutExtension:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name == EXTENSION:
            raise ImportError(
                f"{EXTENSION} is not importable in the static checks, which run before "
                "the build: a test that needs it belongs out of tests/static_checks.py",
                name=name,
            )
        return None


def install() -> None:
    """Block the extension when the static checks run; nothing otherwise."""
    if active() and WithoutExtension not in sys.meta_path:
        sys.meta_path.insert(0, WithoutExtension)
