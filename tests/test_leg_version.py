"""``scripts/leg_version.py``: which version each leg of ``suites.yml`` is for."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import leg_version as lv  # noqa: E402


def _page(package, *files):
    """PyPI's page: ``(version, requires-python, yanked)`` a file."""
    return {
        "files": [
            {
                "filename": f"{package}-{version}-cp312-abi3-any.whl",
                "requires-python": requires,
                "yanked": yanked,
            }
            for version, requires, yanked in files
        ]
        + [{"filename": f"{package}-99.0.0.tar.gz", "requires-python": None, "yanked": False}]
    }


def _project(tmp_path, polars="polars>=1.37.0,<3"):
    text = f'[project]\noptional-dependencies.polars = ["{polars}"]\n'
    (tmp_path / "pyproject.toml").write_text(text, encoding="utf-8")
    return tmp_path


def _want(leg, root, *versions):
    files = [v if isinstance(v, tuple) else (v, ">=3.10", False) for v in versions]
    return lv.want(leg, root, lambda package: _page(package, *files))


def test_versions_stand_in_pep_440s_order():
    order = ["1.9.0", "1.10.0", "2.0.0a2", "2.0.0b1", "2.0.0rc1", "2.0.0rc2", "2.0.0", "2.0.1"]
    assert sorted(reversed(order), key=lv.key) == order
    assert lv.key("2.0") == lv.key("2.0.0")
    assert lv.key("2.0.0.dev1") is None and lv.key("2.0.0.post1") is None


def test_the_next_leg_is_for_a_prerelease_only_while_one_is_newer(tmp_path):
    root = _project(tmp_path)
    assert _want("numpy-next", root, "2.5.5", "2.6.0rc1") == "2.6.0rc1"
    assert _want("numpy-next", root, "2.5.5", "2.6.0rc1", "2.6.0") == "2.6.0"
    assert _want("numpy-newest", root, "2.5.5", "2.6.0rc1") == "2.5.5"
    assert _want("polars-next", root, "2.2.0", "3.0.0b1") == "3.0.0b1"


def test_only_the_newest_polars_leg_stays_in_the_declared_range(tmp_path):
    root = _project(tmp_path)
    assert _want("polars-newest", root, "2.9.0", "3.0.0") == "2.9.0"
    assert _want("polars-next", root, "2.9.0", "3.0.0") == "3.0.0"
    assert _want("polars-floor", root, "2.9.0", "3.0.0") == "1.37.0"


def test_a_version_that_cannot_be_installed_is_no_legs(tmp_path):
    root = _project(tmp_path)
    assert _want("numpy-next", root, "2.5.5", ("2.6.0", ">=3.12", "broken")) == "2.5.5"
    assert _want("numpy-next", root, "2.5.5", ("2.6.0", ">=3.13", False)) == "2.5.5"
    assert _want("numpy-next", root, "2.5.5", ("2.6.0", ">=3.12", False)) == "2.6.0"
    with pytest.raises(SystemExit, match="no version"):
        _want("numpy-next", root)


def test_the_check_passes_on_that_version_alone(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "numpy", types.SimpleNamespace(__version__="2.5.5"))
    assert lv.main(["check", "numpy-next", "2.5.5"]) == 0
    assert "::error::" not in capsys.readouterr().out
    # The defect: the leg for the release candidate, on the newest stable.
    assert lv.main(["check", "numpy-next", "2.6.0rc1"]) == 1
    assert "is for numpy 2.6.0rc1, and 2.5.5 is installed" in capsys.readouterr().out
    # A lookup that named nothing is no pass.
    assert lv.main(["check", "numpy-next", ""]) == 1


def test_uncapping_adds_one_override_and_refuses_a_second():
    text = '[project]\nname = "x"\n\n[tool.uv]\ndefault-groups = ["dev"]\n'
    out = lv.uncapped(text)
    assert out == text.replace("[tool.uv]\n", '[tool.uv]\noverride-dependencies = ["numpy"]\n')
    for moved in (out, text.replace("[tool.uv]", "[tool.other]")):
        with pytest.raises(RuntimeError, match="moved"):
            lv.uncapped(moved)


def test_the_numba_tests_skip_only_past_numbas_own_cap():
    """numba names one cap on NumPy, and a prerelease of the cap is past it."""
    from numba_version import CAP, NUMBA_RUNS, NUMPY, below, needs_numba

    assert below("2.5.5", "2.6") and below("1.26.4", "2.6")
    assert not below("2.6.0rc1", "2.6") and not below("2.6.0", "2.6") and not below("3.0.0", "2.6")
    assert NUMBA_RUNS == below(NUMPY, CAP) == (not needs_numba.args[0])
    if NUMBA_RUNS:
        import numba  # noqa: F401
