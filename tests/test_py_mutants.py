"""Pure-Python unit tests for ``scripts/py_mutants.py`` and its committed
verdict files (``scripts/py_mutants_verdicts/*.jsonl``).

Runs without ``cargo``, ``maturin``, or ``/proc`` so the suite passes on macOS
and Windows as well as Linux.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("py_mutants", REPO / "scripts" / "py_mutants.py")
assert _spec and _spec.loader
py_mutants = importlib.util.module_from_spec(_spec)
# Registered first: dataclasses resolve their module via sys.modules.
sys.modules["py_mutants"] = py_mutants
_spec.loader.exec_module(py_mutants)

VALID_VERDICTS = {"caught", "missed", "unviable", "timeout", "error"}
MAX_SOURCE_BYTES = 260_000


def _make_mutants(count: int, file: str = "crates/rheon-py/src/lib.rs", fn: str = "f") -> list:
    return [
        py_mutants.Mutant(
            name=f"{file}:{i + 1}:5: replace + with - in {fn}",
            file=file,
            function=fn,
            diff="",
        )
        for i in range(count)
    ]


@pytest.mark.parametrize("n_shards", [1, 2, 3, 8, 12])
@pytest.mark.parametrize("total", [0, 1, 7, 37, 100])
def test_shard_partitioning_is_disjoint_and_exhaustive(n_shards: int, total: int):
    mutants = _make_mutants(total)
    shards = []
    for i in range(1, n_shards + 1):
        label, chosen = py_mutants.shard_mutants(mutants, f"{i}/{n_shards}")
        assert label == f"shard-{i}-of-{n_shards}"
        shards.append(chosen)
    seen = [m.name for s in shards for m in s]
    assert len(seen) == total
    assert set(seen) == {m.name for m in mutants}
    lengths = [len(s) for s in shards]
    assert max(lengths) - min(lengths) <= 1


@pytest.mark.parametrize(
    "bad_spec",
    ["0/12", "13/12", "foo", "", "1", "1/2/3", "-1/4", "1/0", "1/foo", "foo/2"],
)
def test_invalid_shard_specs_are_refused(bad_spec: str):
    mutants = _make_mutants(12)
    with pytest.raises(py_mutants.Stop):
        py_mutants.parse_shard(bad_spec)
    with pytest.raises(py_mutants.Stop):
        py_mutants.shard_mutants(mutants, bad_spec)


def test_settled_loads_deduplicates_overrides_and_invalidates_stale_hashes(tmp_path: Path):
    src_dir = tmp_path / "crates" / "rheon-py" / "src"
    src_dir.mkdir(parents=True)
    a_rs = "crates/rheon-py/src/a.rs"
    b_rs = "crates/rheon-py/src/b.rs"
    (tmp_path / a_rs).write_text("pub fn a() -> i32 { 1 }\n", encoding="utf-8")
    (tmp_path / b_rs).write_text("pub fn b() -> i32 { 2 }\n", encoding="utf-8")
    src_a = py_mutants.source_id(a_rs, root=tmp_path)
    src_b = py_mutants.source_id(b_rs, root=tmp_path)

    verdicts = tmp_path / "verdicts"
    verdicts.mkdir()
    m1 = f"{a_rs}:1:19: replace 1 with 0 in a"
    m2 = f"{b_rs}:1:19: replace 2 with 0 in b"
    m3 = f"{a_rs}:1:19: replace 1 with -1 in a"
    m4 = f"{b_rs}:1:19: replace 2 with -1 in b"

    (verdicts / "pilot.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"mutant": m1, "src": src_a, "verdict": "missed", "build_s": 1.0}),
                "",
                json.dumps({"mutant": m2, "src": src_b, "verdict": "caught", "build_s": 2.0}),
                "   ",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (verdicts / "shard-1-of-12.jsonl").write_text(
        "\n".join(
            [
                # Overrides pilot's earlier missed verdict for m1.
                json.dumps({"mutant": m1, "src": src_a, "verdict": "caught", "build_s": 1.5}),
                # Stale source hash is ignored and must not override m2's valid entry.
                json.dumps({"mutant": m3, "src": "000000000000", "verdict": "missed"}),
                json.dumps({"mutant": m2, "src": "deadbeef0000", "verdict": "timeout"}),
                # Same-file latest-line override for m4.
                json.dumps({"mutant": m4, "src": src_b, "verdict": "timeout", "build_s": 1.0}),
                json.dumps({"mutant": m4, "src": src_b, "verdict": "caught", "build_s": 1.2}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    got = py_mutants.settled(verdicts_dir=verdicts, root=tmp_path)
    assert set(got) == {m1, m2, m4}
    assert got[m1]["verdict"] == "caught" and got[m1]["in"] == "shard-1-of-12.jsonl"
    assert got[m2]["verdict"] == "caught" and got[m2]["in"] == "pilot.jsonl"
    assert got[m4]["verdict"] == "caught" and got[m4]["in"] == "shard-1-of-12.jsonl"

    # Modifying a.rs invalidates every a.rs entry while keeping b.rs settled.
    (tmp_path / a_rs).write_text("pub fn a() -> i32 { 10 }\n", encoding="utf-8")
    after = py_mutants.settled(verdicts_dir=verdicts, root=tmp_path)
    assert set(after) == {m2, m4}


def test_pending_mutants_and_pilot_selection():
    mutants = _make_mutants(5)
    done = {
        mutants[0].name: {"verdict": "caught"},
        mutants[1].name: {"verdict": "unviable"},
        mutants[2].name: {"verdict": "missed"},
        mutants[3].name: {"verdict": "timeout"},
    }
    assert [m.name for m in py_mutants.pending_mutants(mutants, done)] == [mutants[4].name]
    assert [m.name for m in py_mutants.pending_mutants(mutants, done, {"missed", "timeout"})] == [
        mutants[2].name,
        mutants[3].name,
        mutants[4].name,
    ]

    pilot_pool = [
        *_make_mutants(3, file="crates/rheon-py/src/gbdt.rs"),
        *_make_mutants(2, file="crates/rheon-py/src/gw_metrics.rs"),
        *_make_mutants(2, file="crates/rheon-py/src/class_metrics.rs"),
        *_make_mutants(60, file="crates/rheon-py/src/lib.rs"),
        *_make_mutants(4, file="crates/rheon-py/src/gramfit.rs"),
    ]
    picked = py_mutants.pilot(pilot_pool)
    assert len(picked) == 3 + 2 + 2 + py_mutants.PILOT_DRAWN
    assert not any(m.file.endswith("gramfit.rs") for m in picked)
    reordered = [*pilot_pool[:7], *reversed(pilot_pool[7:67]), *pilot_pool[67:]]
    assert {m.name for m in picked} == {m.name for m in py_mutants.pilot(reordered)}


def test_report_aggregates_counts_across_pilot_and_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    src_dir = tmp_path / "crates" / "rheon-py" / "src"
    src_dir.mkdir(parents=True)
    gbdt_rs = "crates/rheon-py/src/gbdt.rs"
    lib_rs = "crates/rheon-py/src/lib.rs"
    (tmp_path / gbdt_rs).write_text("fn g() {}\n", encoding="utf-8")
    (tmp_path / lib_rs).write_text("fn l() {}\n", encoding="utf-8")
    src_gbdt = py_mutants.source_id(gbdt_rs, root=tmp_path)
    src_lib = py_mutants.source_id(lib_rs, root=tmp_path)

    mutants = [
        *_make_mutants(3, file=gbdt_rs, fn="g"),
        *_make_mutants(3, file=lib_rs, fn="l"),
    ]

    verdicts = tmp_path / "verdicts"
    verdicts.mkdir()
    (verdicts / "pilot.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "mutant": mutants[0].name,
                        "src": src_gbdt,
                        "verdict": "caught",
                        "build_s": 2.0,
                        "test_s": 4.0,
                    }
                ),
                json.dumps(
                    {
                        "mutant": mutants[1].name,
                        "src": src_gbdt,
                        "verdict": "missed",
                        "notes": ["no test enters the function"],
                        "build_s": 2.0,
                        "test_s": 0.0,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (verdicts / "shard-1-of-12.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "mutant": mutants[2].name,
                        "src": src_gbdt,
                        "verdict": "unviable",
                        "msg": "E0308",
                        "build_s": 1.0,
                    }
                ),
                json.dumps(
                    {
                        "mutant": mutants[3].name,
                        "src": src_lib,
                        "verdict": "caught",
                        "build_s": 4.0,
                        "test_s": 6.0,
                    }
                ),
                json.dumps(
                    {
                        "mutant": mutants[4].name,
                        "src": src_lib,
                        "verdict": "timeout",
                        "msg": "timed out",
                        "build_s": 2.0,
                        "test_s": 120.0,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(py_mutants, "REPO", tmp_path)
    monkeypatch.setattr(py_mutants, "VERDICTS", verdicts)
    monkeypatch.setattr(py_mutants, "listed", lambda: (mutants, []))

    rc = py_mutants.cmd_report(argparse.Namespace())
    assert rc == 0
    lines = capsys.readouterr().out.splitlines()

    assert lines[0] == "gbdt.rs: 1 caught, 1 missed, 1 unviable"
    assert lines[1] == "lib.rs: 1 caught, 1 timeout, 1 to run"
    assert "caught: 2, 3.0 s to build and 5.0 s to test, each" in lines
    assert "missed: 1, 2.0 s to build and 0.0 s to test, each" in lines
    assert "unviable: 1, 1.0 s to build and 0.0 s to test, each" in lines
    assert "timeout: 1, 2.0 s to build and 120.0 s to test, each" in lines

    detail_lines = [ln for ln in lines if ln.startswith(("missed:", "timeout:", "error:"))]
    assert any(mutants[1].name in ln and "no test enters the function" in ln for ln in detail_lines)
    assert any(mutants[4].name in ln and "timed out" in ln for ln in detail_lines)
    assert not any(mutants[0].name in ln or mutants[5].name in ln for ln in detail_lines)


def test_committed_verdict_jsonl_files_parse_cleanly():
    files = sorted(py_mutants.VERDICTS.glob("*.jsonl"))
    assert files, f"no verdict jsonl files in {py_mutants.VERDICTS}"
    assert any(p.name == "pilot.jsonl" for p in files)

    total = 0
    for path in files:
        assert path.stat().st_size <= MAX_SOURCE_BYTES, (path.name, path.stat().st_size)
        raw_lines = path.read_text(encoding="utf-8").splitlines()
        assert raw_lines, f"{path.name} is empty"
        for idx, line in enumerate(raw_lines, 1):
            assert line.strip(), f"{path.name}:{idx}: unexpected blank line"
            rec = json.loads(line)
            assert isinstance(rec, dict), (path.name, idx)
            assert {"mutant", "src", "verdict"} <= set(rec), (path.name, idx, rec)
            assert isinstance(rec["mutant"], str) and rec["mutant"].startswith(
                f"{py_mutants.SRC}/"
            ), (path.name, idx, rec["mutant"])
            src_file = rec["mutant"].split(":", 1)[0]
            assert (REPO / src_file).is_file(), (path.name, idx, src_file)
            assert isinstance(rec["src"], str) and re.fullmatch(r"[0-9a-f]{12}", rec["src"]), (
                path.name,
                idx,
                rec["src"],
            )
            verdict = rec["verdict"]
            assert verdict in VALID_VERDICTS, (path.name, idx, verdict)
            if verdict == "caught":
                assert {"by", "how", "stage", "repeated", "library"} <= set(rec), (
                    path.name,
                    idx,
                    rec,
                )
            elif verdict == "missed":
                assert {"files", "tests"} <= set(rec), (path.name, idx, rec)
            elif verdict == "unviable":
                assert "msg" in rec, (path.name, idx, rec)
            total += 1
    assert total > 0


def test_mutant_apply_and_blanked():
    m = py_mutants.Mutant(
        name="m",
        file="f.rs",
        function="f",
        diff="--- f.rs\n+++ m\n@@ -2,1 +2,1 @@\n-let x = 1 + 2;\n+let x = 1 - 2;\n",
    )
    assert m.apply("fn f() {\nlet x = 1 + 2;\n}") == "fn f() {\nlet x = 1 - 2;\n}"

    bad = py_mutants.Mutant(
        name="bad",
        file="f.rs",
        function="f",
        diff="--- f.rs\n+++ bad\n@@ -2,1 +2,1 @@\n-let x = 99;\n+let x = 0;\n",
    )
    with pytest.raises(py_mutants.Stop):
        bad.apply("fn f() {\nlet x = 1 + 2;\n}")

    src = 'let s = "hello {world}"; // comment }\nfn a() {}'
    blank = py_mutants.blanked(src)
    assert len(blank) == len(src)
    assert blank.count("\n") == src.count("\n")
    first_line, second_line = blank.splitlines()
    assert "{" not in first_line and "}" not in first_line
    assert second_line == "fn a() {}"


def test_import_and_pure_helpers_work_under_simulated_win32(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "fcntl", None)
    spec = importlib.util.spec_from_file_location(
        "_py_mutants_win32", REPO / "scripts" / "py_mutants.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "_py_mutants_win32", mod)
    spec.loader.exec_module(mod)

    assert mod.fcntl is None
    assert mod.parse_shard("2/8") == (2, 8)
    with pytest.raises(SystemExit, match="POSIX"):
        mod.main()


def test_report_lines_separates_equivalent_and_tolerated_from_missed(tmp_path: Path):
    src_rel = "crates/rheon-py/src/sample.rs"
    src_path = tmp_path / src_rel
    src_path.parent.mkdir(parents=True)
    src_path.write_text(
        "\n".join(
            [
                "fn f(x: i32) -> i32 {",
                "    if x > 0 { 1 } else { 0 }",
                "    let a = x < 10;",
                "    let b = x + 1;",
                "    let c = x - 1;",
                "    a as i32 + b + c",
                "}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mutants = [
        py_mutants.Mutant(f"{src_rel}:2:10: replace > with >= in f", src_rel, "f", "", 2, 10),
        py_mutants.Mutant(f"{src_rel}:3:15: replace < with <= in f", src_rel, "f", "", 3, 15),
        py_mutants.Mutant(f"{src_rel}:4:15: replace + with * in f", src_rel, "f", "", 4, 15),
        py_mutants.Mutant(f"{src_rel}:5:15: replace - with + in f", src_rel, "f", "", 5, 15),
        py_mutants.Mutant(f"{src_rel}:6:5: replace + with - in f", src_rel, "f", "", 6, 5),
    ]
    done = {
        mutants[0].name: {"verdict": "missed", "build_s": 2.0, "test_s": 10.0},
        mutants[1].name: {"verdict": "missed", "build_s": 2.0, "test_s": 12.0},
        mutants[2].name: {"verdict": "timeout", "build_s": 2.0, "test_s": 120.0},
        mutants[3].name: {"verdict": "missed", "build_s": 4.0, "test_s": 20.0},
        mutants[4].name: {"verdict": "timeout", "build_s": 4.0, "test_s": 120.0},
    }
    equivalents = [
        {
            "file": src_rel,
            "function": "f",
            "mutation": "replace > with >=",
            "line_has": "if x > 0 {",
            "why": "x is strictly nonzero",
        }
    ]
    tolerated = [
        {
            "file": src_rel,
            "function": "f",
            "mutation": "replace < with <=",
            "line_has": "let a = x < 10;",
            "kind": "tie",
            "why": "continuous tie",
        },
        {
            "file": src_rel,
            "function": "f",
            "mutation": "replace + with *",
            "line_has": "let b = x + 1;",
            "kind": "loop",
            "why": "makes loop endless",
        },
        # Non-loop tolerated entry must not excuse a timeout; lapsed line_has must not match.
        {
            "file": src_rel,
            "function": "f",
            "mutation": "replace + with -",
            "line_has": "a as i32 + b + c",
            "kind": "rounding",
            "why": "only for missed, not timeout",
        },
    ]

    lines = py_mutants.report_lines(
        mutants, done, equivalents=equivalents, tolerated=tolerated, root=tmp_path
    )
    assert lines[0] == "sample.rs: 2 tolerated, 1 equivalent, 1 missed, 1 timeout"
    assert "equivalent: 1, 2.0 s to build and 10.0 s to test, each" in lines
    assert "tolerated: 2, 2.0 s to build and 66.0 s to test, each" in lines
    assert "missed: 1, 4.0 s to build and 20.0 s to test, each" in lines
    assert "timeout: 1, 4.0 s to build and 120.0 s to test, each" in lines

    missed_lines = [ln for ln in lines if ln.startswith(f"missed: {src_rel}")]
    timeout_lines = [ln for ln in lines if ln.startswith(f"timeout: {src_rel}")]
    assert len(missed_lines) == 1 and mutants[3].name in missed_lines[0]
    assert len(timeout_lines) == 1 and mutants[4].name in timeout_lines[0]
    assert any(
        ln.startswith("equivalent:") and mutants[0].name in ln and "x is strictly nonzero" in ln
        for ln in lines
    )
    assert any(
        ln.startswith("tolerated:") and mutants[1].name in ln and "continuous tie" in ln
        for ln in lines
    )
    assert any(
        ln.startswith("tolerated:") and mutants[2].name in ln and "makes loop endless" in ln
        for ln in lines
    )


def test_pending_mutants_skips_excused_entries_under_again_missed(tmp_path: Path):
    src_rel = "crates/rheon-py/src/sample.rs"
    src_path = tmp_path / src_rel
    src_path.parent.mkdir(parents=True)
    src_path.write_text(
        "fn f(x: i32) -> i32 {\n    if x > 0 { 1 } else { 0 }\n    let a = x < 10;\n    x + 1\n}\n",
        encoding="utf-8",
    )
    mutants = [
        py_mutants.Mutant(f"{src_rel}:2:10: replace > with >= in f", src_rel, "f", "", 2, 10),
        py_mutants.Mutant(f"{src_rel}:3:15: replace < with <= in f", src_rel, "f", "", 3, 15),
        py_mutants.Mutant(f"{src_rel}:4:7: replace + with - in f", src_rel, "f", "", 4, 7),
        py_mutants.Mutant(f"{src_rel}:4:7: replace + with * in f", src_rel, "f", "", 4, 7),
    ]
    done = {
        mutants[0].name: {"verdict": "missed"},
        mutants[1].name: {"verdict": "missed"},
        mutants[2].name: {"verdict": "missed"},
    }
    equivalents = [
        {
            "file": src_rel,
            "function": "f",
            "mutation": "replace > with >=",
            "line_has": "if x > 0 {",
            "why": "unreachable",
        }
    ]
    tolerated = [
        {
            "file": src_rel,
            "function": "f",
            "mutation": "replace < with <=",
            "line_has": "let a = x < 10;",
            "kind": "tie",
            "why": "continuous tie",
        }
    ]

    kwargs = {"equivalents": equivalents, "tolerated": tolerated, "root": tmp_path}
    assert [m.name for m in py_mutants.pending_mutants(mutants, done, {"missed"}, **kwargs)] == [
        mutants[2].name,
        mutants[3].name,
    ]
    assert [
        m.name for m in py_mutants.pending_mutants(mutants, done, {"equivalent"}, **kwargs)
    ] == [mutants[0].name, mutants[3].name]
    assert [m.name for m in py_mutants.pending_mutants(mutants, done, {"tolerated"}, **kwargs)] == [
        mutants[1].name,
        mutants[3].name,
    ]


def test_repo_kind_errno_equivalents_excuse_only_the_five_unreachable_arms():
    lib_rs = "crates/rheon-py/src/lib.rs"
    equivalents, tolerated = py_mutants.load_excused()
    arms = [
        (285, "NotFound"),
        (286, "PermissionDenied"),
        (287, "IsADirectory"),
        (288, "NotADirectory"),
        (289, "AlreadyExists"),
    ]
    for line, arm in arms:
        m = py_mutants.Mutant(
            f"{lib_rs}:{line}:9: delete match arm {arm} in kind_errno",
            lib_rs,
            "kind_errno",
            "",
            line,
            9,
        )
        verdict, entry = py_mutants.effective_verdict(m, "missed", equivalents, tolerated, REPO)
        assert verdict == "equivalent" and entry is not None, arm

    # InvalidInput IS reachable from Python and must remain an open miss if ever missed.
    reachable = py_mutants.Mutant(
        f"{lib_rs}:290:9: delete match arm InvalidInput in kind_errno",
        lib_rs,
        "kind_errno",
        "",
        290,
        9,
    )
    verdict, entry = py_mutants.effective_verdict(reachable, "missed", equivalents, tolerated, REPO)
    assert verdict == "missed" and entry is None
