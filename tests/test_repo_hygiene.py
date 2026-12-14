"""CLAUDE.md hard rule 1: no data files in the repo, ever.

Tests generate or download what they need and cache it under the gitignored
`.cache/`. Nothing checked in.

This is asserted rather than remembered because it is easy to break by
accident and invisible once broken: 136 files of `cargo mutants` output were
tracked for several commits, swept in by a `git add -A`, and nothing complained.
"""

import re
import subprocess
from pathlib import Path

import pytest

TIER = "essential"

REPO = Path(__file__).resolve().parent.parent

#: Extensions that are data, not source, wherever they appear.
DATA_SUFFIXES = {
    ".parquet",
    ".arrow",
    ".feather",
    ".ipc",
    ".csv",
    ".tsv",
    ".npy",
    ".npz",
    ".pkl",
    ".pickle",
    ".h5",
    ".hdf5",
    ".db",
    ".sqlite",
    ".zip",
    ".gz",
    ".tar",
    ".xz",
    ".parq",
    ".orc",
    ".avro",
    # The suite's own state files, which tests write by the dozen: a frozen
    # one checked in as a fixture would pass every check above (task 160, TC7).
    ".state",
    ".msgpack",
    ".mpk",
    ".bin",
}

#: Generated tool output that belongs in .gitignore, matched on any path part.
TOOL_OUTPUT_DIRS = {"mutants.out", "mutants.out.old", "target", ".venv", "htmlcov", "dist"}

#: The largest a source file has any business being, in bytes. The frozen v1
#: state fixture was the biggest legitimate one, a hex constant, until
#: `crates/rheon-polars/src/bank.rs` passed 200 KB with the readiness fields
#: (task 87, 2026-09-21); a data file would still be caught, only later.
#: `crates/rheon-polars/src/windows.rs` passed 250 KB with the end-of-input
#: rule for a window looking ahead, its brute-force oracle's test module
#: included, and the cap moved to 260 KB with it. `crates/rheon-core/tests/
#: model_contract.rs` reached 263 KB with wave W13's cases and became a root
#: file over `crates/rheon-core/tests/model_contract/`, one file a section,
#: each far under the cap; the cap stayed. `crates/rheon-polars/src/
#: windows_frame.rs` reached 264 KB with wave W13's four window operators and
#: gave the plan's definitions of the moments, cross-group and profile
#: operators to `windows_frame/defs.rs`; the cap stayed.
MAX_SOURCE_BYTES = 260_000

#: Prose gets more room: `docs/PLAN.md` was the design log and passed 200 KB
#: when tasks 45-56 were prepared (2026-09-05), and 1 MB with tasks 221-231
#: (2026-10-09). Task 398 (2026-11-14) moved its finished work, word for
#: word, to `docs/records/PLAN-ARCHIVE-N.md` (each under 240 KB) and left the
#: plan at about 145 KB. The cap fell from 2 MB to 650 KB: the plan's size
#: plus 300 KB would be 450 KB, but CHANGELOG.md (579 KB, the largest prose
#: file now) is one file by its nature, so the cap is its size with some
#: room. A plan that grows past 450 KB wants another archive, not a larger
#: cap (`tests/test_plan_references.py` holds the archives' own cap). Its
#: sections are still cited by number (PLAN §18 D1 in CLAUDE.md), and each
#: keeps its heading. A data file renamed `.md` would still be caught by the
#: cap below, only later. Raised to 700 KB on 2026-11-20 (review C1): the
#: CHANGELOG reached 649 KB with 2.0.0's unreleased fixes, the same reading
#: of "its size with some room". Raised to 750 KB on 2026-11-22: the CHANGELOG
#: reached 711 KB with wave W13's seven branches' entries. Raised to 800 KB
#: on 2026-11-23: it reached 765 KB with the wave's later branches (the
#: `ar` and `spectral` models, the diagnostics and regressions batches).
#: Raised to 850 KB on 2026-11-24: it reached 805 KB with wave W14's nine
#: branches (the horizons, the bars, the isotonic fit, the clock health, the
#: inversion and the review batches). Raised to 870 KB on 2026-11-25: it
#: reached 850 KB with wave W14-15's budget raises. Raised to 920 KB on
#: 2026-11-27: CHANGELOG.md reached 867 KB ahead of the Wave 5 and Wave 6
#: Stage 1d feature additions. On 2026-12-02 (review 584, X5-2) the
#: CHANGELOG left the cap: its size is its history, as a lockfile's is, and
#: both ratchets cite it verbatim (`budgets.py raises`, `oracles.py
#: raises`), so a cap on it squeezed the entries they rely on. What a data
#: file renamed `.md` would hide is a long hex or base64 run or a numeric
#: table, which `test_no_markdown_file_holds_data` finds at any size.
MAX_DOC_BYTES = 920_000

#: Lockfiles are generated but must be tracked, and grow with every wheel a
#: dependency publishes (mypy alone added 65 KB); their size says nothing
#: about data.
LOCKFILES = {"uv.lock", "Cargo.lock"}

#: The oracle and budget ledgers are generated the same way (``scripts/oracles.py
#: apply`` / ``rerun`` and ``scripts/budgets.py apply`` write them, and their
#: ``[[raised]]`` / ``[[signoff]]`` entries accumulate as append-only history),
#: must be tracked, and grow with every model, output field, and audited raise;
#: ``oracles.toml`` reached the source cap at 248,910 bytes with 61 groups
#: (2026-11-04), and ``budgets.toml`` reached 260 KB on 2026-12-14. Their size
#: says nothing about data (both are schema-checked by their own test suites).
GENERATED = LOCKFILES | {"oracles.toml", "budgets.toml"}

#: Prose whose size is its history (review 584, X5-2): held by its content
#: (`test_no_markdown_file_holds_data`), not its bytes.
HISTORY = {"CHANGELOG.md"}

#: A data run in prose: this many characters of hex or base64's alphabet
#: with no space, or this many lines in a row that are mostly digits. The
#: longest such run in the tracked docs on 2026-12-02 was no hex run at all
#: and 14 lines of a numeric table (docs/records/CONFORMAL-STEP.md).
MAX_ENCODED_RUN = 200
MAX_NUMERIC_LINES = 50


def _tracked() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return [Path(p) for p in out.stdout.split("\0") if p]


@pytest.fixture(scope="module")
def tracked():
    files = _tracked()
    assert files, "git ls-files returned nothing -- is this a checkout?"
    return files


def test_no_data_files_are_tracked(tracked):
    offenders = [p for p in tracked if p.suffix.lower() in DATA_SUFFIXES]
    assert not offenders, (
        f"hard rule 1: data files are tracked: {offenders}. "
        "Generate or download them in the test instead, cached under .cache/."
    )


def _binary(path: Path) -> bool:
    """Git's own test: a NUL byte in the first 8,000 bytes."""
    with path.open("rb") as fh:
        return b"\0" in fh.read(8000)


def test_no_binary_file_is_tracked(tracked):
    """A data file by any other name: an image, a state blob, a model dump.
    None is tracked today, and the source tree has no need of one."""
    offenders = [str(p) for p in tracked if (REPO / p).is_file() and _binary(REPO / p)]
    assert not offenders, f"binary files are tracked: {offenders}"


def test_the_checks_know_the_suites_own_formats(tmp_path):
    """The state formats the suite writes itself are data, and a binary file
    is caught whatever its name (task 160, TC7: a 240 KB `bank.state`,
    `.msgpack`, `.bin` or `.png` passed every check)."""
    for name in ("bank.state", "frame.msgpack", "blob.bin"):
        assert Path(name).suffix in DATA_SUFFIXES, name
    blob = tmp_path / "picture.png"
    blob.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    assert _binary(blob)
    text = tmp_path / "notes.txt"
    text.write_text("plain text\n", encoding="utf-8")
    assert not _binary(text)


def test_no_tool_output_is_tracked(tracked):
    offenders = [p for p in tracked if TOOL_OUTPUT_DIRS & set(p.parts)]
    assert not offenders, f"generated tool output is tracked: {offenders[:10]}"


def test_no_tracked_file_is_data_sized(tracked):
    big = []
    for p in tracked:
        f = REPO / p
        if p.name in GENERATED or str(p) in HISTORY:
            continue
        cap = MAX_DOC_BYTES if p.suffix == ".md" else MAX_SOURCE_BYTES
        if f.is_file() and f.stat().st_size > cap:
            big.append((str(p), f.stat().st_size))
    assert not big, f"suspiciously large tracked files (data in disguise?): {big}"


def _data_runs(text: str) -> list[str]:
    """Where `text` holds an encoded blob or a numeric table: each long run
    of hex or base64's alphabet, and each run of more than
    `MAX_NUMERIC_LINES` lines that are mostly digits."""
    found = [
        f"line {i}: {m.group()[:40]}..."
        for i, line in enumerate(text.splitlines(), 1)
        for m in re.finditer(rf"[0-9A-Za-z+/=]{{{MAX_ENCODED_RUN},}}", line)
    ]
    run = 0
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        run = run + 1 if s and sum(c.isdigit() for c in s) > len(s) / 2 else 0
        if run == MAX_NUMERIC_LINES + 1:
            found.append(f"lines {i - MAX_NUMERIC_LINES}-{i}: mostly digits")
    return found


def test_no_markdown_file_holds_data(tracked):
    """The size cap's job for prose, done by content (review 584, X5-2): a
    hex or base64 blob or a numeric table in a `.md` file is data whatever
    the file's size, and the CHANGELOG, exempt from the cap, is held here."""
    offenders = {
        str(p): runs
        for p in tracked
        if p.suffix == ".md"
        and (REPO / p).is_file()
        and (runs := _data_runs((REPO / p).read_text(encoding="utf-8")))
    }
    assert not offenders, f"data in a markdown file: {offenders}"


def test_the_content_check_finds_data():
    """`_data_runs` finds a hex blob and a numeric table, and passes prose."""
    assert _data_runs("ab12" * 60)
    assert _data_runs("\n".join(f"{i}, {i * 3.5}" for i in range(60)))
    assert not _data_runs("plain prose, with 12 numbers and a sha 3d174eac1.\n" * 100)
    assert not _data_runs("\n".join(f"{i}, {i * 3.5}" for i in range(MAX_NUMERIC_LINES)))


def test_the_cache_directory_is_ignored():
    """Downloads land in `.cache/`; if that stops being ignored, the next
    `git add -A` commits a dataset."""
    res = subprocess.run(
        ["git", "check-ignore", "-q", ".cache/anything.parquet"],
        cwd=REPO,
        check=False,
    )
    assert res.returncode == 0, ".cache/ is not gitignored"


@pytest.mark.parametrize("path", ["mutants.out/x.txt", "target/debug/x", ".venv/bin/python"])
def test_generated_directories_are_ignored(path):
    res = subprocess.run(["git", "check-ignore", "-q", path], cwd=REPO, check=False)
    assert res.returncode == 0, f"{path} is not gitignored"


def test_a_clean_checkout_has_what_the_build_needs(tracked):
    """`git archive` is what a fresh clone or an sdist sees. Anything the build
    reads must be in it -- a file that only exists in this working tree would
    make CI and every other machine fail in a way that is invisible here."""
    # `as_posix()`, not `str()`: git always reports forward slashes, while
    # `str(WindowsPath(...))` gives backslashes, so this compared
    # "python\\rheon\\__init__.py" against a forward-slash literal and
    # declared a tracked file missing. Caught by the first Windows CI run.
    names = {p.as_posix() for p in tracked}
    for needed in [
        "Cargo.toml",
        "Cargo.lock",
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "LICENSE",
        "CLAUDE.md",
        "python/rheon/__init__.py",
        "crates/rheon-py/Cargo.toml",
        "crates/rheon-py/src/lib.rs",
        "scripts/env.sh",
        "scripts/env.ps1",
        "scripts/gate.sh",
        "examples/bank.toml",
        "tests/data.py",
        ".github/workflows/ci.yml",
        ".github/workflows/release.yml",
        ".gitattributes",
    ]:
        assert needed in names, f"{needed} is not tracked; a fresh clone would not have it"


def test_every_text_read_and_write_names_its_encoding():
    """`Path.read_text()`, `.write_text()` and a text-mode `open()` without
    `encoding=` use the platform's default: UTF-8 on Linux and macOS, cp1252
    on Windows, where a UTF-8 file with one non-ASCII character fails to
    decode. Both Windows legs of CI failed on such a read of TESTING.md
    (2026-10-12), which no Linux or macOS run can see; this holds it on every
    platform."""
    import ast

    missing = []
    for root in ("tests", "scripts", "python"):
        for path in sorted((REPO / root).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                keywords = {k.arg for k in node.keywords}
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr in ("read_text", "write_text"):
                    # read_text(encoding, errors) and write_text(data, encoding)
                    # take it by position too.
                    positional = len(node.args) > (0 if func.attr == "read_text" else 1)
                    if "encoding" not in keywords and not positional:
                        missing.append(f"{path.relative_to(REPO).as_posix()}:{node.lineno}")
                elif isinstance(func, ast.Name) and func.id == "open":
                    mode = "r"
                    if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                        mode = str(node.args[1].value)
                    for k in node.keywords:
                        if k.arg == "mode" and isinstance(k.value, ast.Constant):
                            mode = str(k.value.value)
                    if "b" not in mode and "encoding" not in keywords:
                        missing.append(f"{path.relative_to(REPO).as_posix()}:{node.lineno}")
                elif _decodes_without_an_encoding(node):
                    missing.append(f"{path.relative_to(REPO).as_posix()}:{node.lineno}")
    assert not missing, "\n".join(missing)


def _decodes_without_an_encoding(node) -> bool:
    """A `subprocess` call that decodes the child's output -- `text=True` or
    `universal_newlines=True` -- with no `encoding=`: it decodes with the
    locale's encoding, cp1252 on the Windows runners until Python 3.15
    (review 8, B-2). Named as `subprocess.<f>` or, imported, as `<f>`."""
    import ast

    func = node.func
    called = (
        func.attr
        if isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "subprocess"
        else func.id
        if isinstance(func, ast.Name)
        else None
    )
    if called not in ("run", "check_output", "check_call", "call", "Popen"):
        return False
    given = {k.arg: k.value for k in node.keywords}
    decodes = any(
        name in given and not (isinstance(given[name], ast.Constant) and not given[name].value)
        for name in ("text", "universal_newlines")
    )
    return decodes and "encoding" not in given
