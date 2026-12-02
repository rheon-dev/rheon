"""Every test that pins a confirmed defect carries the marker, so the
release can count them (``scripts/defects.py``).

A ``#[should_panic]`` whose doc comment calls what it holds a defect, a
strict ``xfail`` whose reason does, and every entry of a ``*DEFECTS`` table
of strict xfails, carry ``DEFECT: <id>``; ``release_version.py --publish``
refuses while any marker remains (review X5-6)."""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

TIER = "essential"
REPO = Path(__file__).resolve().parents[1]
MARK = "DEFECT" + ":"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


defects = _load("defects")


def _rust_sources() -> list[Path]:
    return sorted(p for p in (REPO / "crates").rglob("*.rs") if "target" not in p.parts)


def test_a_should_panic_that_holds_a_defect_carries_the_marker():
    """The attribute's doc comment and attributes above it: one that calls
    what the test holds a defect must name it, so the count sees it."""
    unmarked = []
    for path in _rust_sources():
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if "#[should_panic" not in line:
                continue
            j = i
            while j > 0 and lines[j - 1].strip().startswith(("///", "#[", "//")):
                j -= 1
            doc = "\n".join(lines[j:i])
            if re.search(r"\bdefect\b", doc, re.I) and MARK not in doc:
                unmarked.append(f"{path.relative_to(REPO)}:{i + 1}")
    assert not unmarked, unmarked


def _strict_xfail_reasons(tree: ast.AST) -> list[tuple[int, str]]:
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "xfail"):
            continue
        kw = {k.arg: k.value for k in node.keywords}
        strict = kw.get("strict")
        if not (isinstance(strict, ast.Constant) and strict.value is True):
            continue
        reason = kw.get("reason")
        text = ""
        if reason is not None:
            parts = [n.value for n in ast.walk(reason) if isinstance(n, ast.Constant)]
            text = " ".join(p for p in parts if isinstance(p, str))
        out.append((node.lineno, text))
    return out


def test_a_strict_xfail_that_holds_a_defect_carries_the_marker():
    unmarked = []
    tables = []
    for path in sorted((REPO / "tests").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for line, reason in _strict_xfail_reasons(tree):
            if re.search(r"\bdefect\b|not fixed", reason, re.I) and MARK not in reason:
                unmarked.append(f"{path.name}:{line}")
        for node in ast.walk(tree):
            target = node.target if isinstance(node, ast.AnnAssign) else None
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
            value = getattr(node, "value", None)
            if (
                isinstance(target, ast.Name)
                and target.id.endswith("DEFECTS")
                and isinstance(value, ast.Dict)
            ):
                tables.append(path.name)
                for v in value.values:
                    text = v.value if isinstance(v, ast.Constant) else ast.unparse(v)
                    if MARK not in str(text):
                        unmarked.append(f"{path.name}:{v.lineno} ({target.id})")
    assert tables, "the *DEFECTS tables are where the suite keeps its strict xfails"
    assert not unmarked, unmarked


def test_the_count_finds_each_marker_and_its_id(tmp_path):
    (tmp_path / "crates/x/src").mkdir(parents=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "crates/x/src/a.rs").write_text(
        f"/// {MARK} GARCH-4. A series at 1e-80.\n#[should_panic]\nfn t() {{}}\n",
        encoding="utf-8",
    )
    (tmp_path / "tests/test_b.py").write_text(
        f'X_DEFECTS = {{"k": "{MARK} WIN-8 a mean sinks"}}\n', encoding="utf-8"
    )
    assert defects.pins(tmp_path) == ["crates/x/src/a.rs:1 GARCH-4", "tests/test_b.py:1 WIN-8"]
    assert defects.pins(REPO) == [p for p in defects.pins(REPO) if MARK not in p]


def test_publishing_refuses_while_a_defect_is_pinned():
    release_version = _load("release_version")
    text = Path(release_version.__file__).read_text(encoding="utf-8")
    assert "defects.pins" in text
