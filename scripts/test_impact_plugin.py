"""pytest plugin for the test-impact map's Python runs (scripts/test_impact.py
build-python): each test's lines of the package are recorded under its own
coverage context, and each test's outcome and time are written beside them.

    python -m pytest -p test_impact_plugin tests/test_x.py   # PYTHONPATH=scripts

The context is the test's node id without its parameters
(`tests/test_x.py::TestA::test_b`): the unit a selection runs, since every
parametrization of a test shares its code. Writes `$TEST_IMPACT_PY_OUT.json`
(the tests) and `$TEST_IMPACT_PY_OUT.coverage` (coverage.py's data).
"""

from __future__ import annotations

import json
import os
import time

import coverage
import pytest

_COV: coverage.Coverage | None = None
_RESULTS: dict[str, dict[str, object]] = {}


def unparametrized(nodeid: str) -> str:
    """`tests/test_x.py::TestA::test_b[1-2]` -> `tests/test_x.py::TestA::test_b`."""
    head, sep, last = nodeid.rpartition("::")
    return f"{head}{sep}{last.split('[', 1)[0]}" if sep else nodeid


def pytest_configure(config: pytest.Config) -> None:
    global _COV
    out = os.environ["TEST_IMPACT_PY_OUT"]
    _COV = coverage.Coverage(data_file=f"{out}.coverage", source_pkgs=["rheon"], branch=False)
    _COV.start()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None):
    assert _COV is not None
    _COV.switch_context(unparametrized(item.nodeid))
    start = time.perf_counter()
    yield
    entry = _RESULTS.setdefault(item.nodeid, {"secs": 0.0, "outcome": "passed"})
    entry["secs"] = time.perf_counter() - start
    _COV.switch_context("")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    entry = _RESULTS.setdefault(report.nodeid, {"secs": 0.0, "outcome": "passed"})
    if report.outcome != "passed" and entry["outcome"] == "passed":
        entry["outcome"] = (
            report.outcome if report.when == "call" else f"{report.when} {report.outcome}"
        )


def pytest_unconfigure(config: pytest.Config) -> None:
    if _COV is not None:
        _COV.stop()
        _COV.save()
    out = os.environ["TEST_IMPACT_PY_OUT"]
    with open(f"{out}.json", "w", encoding="utf-8") as f:
        json.dump(_RESULTS, f)
