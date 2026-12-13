"""Imported by every interpreter the static checks start
(``RHEON_STATIC_CHECKS=1``; ``scripts/gate.sh`` and ``scripts/quick.sh`` put
this directory first on PYTHONPATH): the extension is unimportable there too,
so a check that runs a script or a child interpreter which reads the
extension fails rather than reading a stale build
(``../without_extension.py``). Nothing else of ``../sitecustomize.py``: a
child the tests start without ``tests/child.py``'s environment keeps the
interpreter it would have had."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import without_extension  # noqa: E402

without_extension.install()
