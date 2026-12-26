"""Mutation testing of `crates/rheon-py`, which only the Python tests exercise.

`cargo mutants` runs Rust tests alone, and the bindings have none: they are
tested by `tests/*.py` through the built extension. This runs their mutants,
as `cargo mutants --list --json --diff -p rheon-py` names them, one at a time:
the diff is applied to a scratch copy, the extension is rebuilt, the tests that
can see the function are run on it, and one line a verdict is appended to a
file that is committed.

    # one shard of the crate, resumable: run the same line again after a stop
    .venv/bin/python scripts/py_mutants.py run --shard 3/12
    # the pilot: gbdt.rs, gw_metrics.rs, class_metrics.rs, 40 at random from lib.rs
    .venv/bin/python scripts/py_mutants.py run --pilot
    # what is left to settle, and the rate
    .venv/bin/python scripts/py_mutants.py report
    # once new tests are written: the missed ones again
    .venv/bin/python scripts/py_mutants.py run --pilot --again missed,timeout
    # the runner's own check, on edits whose verdicts are known (minutes)
    .venv/bin/python scripts/py_mutants.py verify

The verdicts are `scripts/py_mutants_verdicts/<label>.jsonl` (`pilot`,
`shard-3-of-12`): commit and push that file. A mutant settled in any file there
is not run again, by any session, while its source file is unchanged; a later
line for the same mutant replaces an earlier one. A shard is a file of its own,
so two sessions never edit the same one. Use at least 8 shards: one file of
every verdict would pass the size `tests/test_repo_hygiene.py` allows.

Needs `.venv` (`uv sync`), `cargo-mutants`, about 12 GB of disk under `--work`
(`target/py-mutants` unless given) and 2 GB of memory a job. The first run
builds the extension from nothing (half an hour on 4 cores) and runs the suite
once for what each test enters; `--work` keeps both.

How a verdict is reached, and why it can be trusted:

- **The build.** One kept target directory, incremental, with the bindings
  crate unoptimized and all it depends on at `release`'s level, so a rebuild is
  this crate's compile and one link, and every float is the wheel's.
- **`unviable`**: rustc refused the mutant, with an error in this crate. Any
  other failure of the build (a full disk, a killed linker) stops the run.
- **The library is the mutant's.** Every build carries a tag drawn for it
  alone, an exported static compiled in with the sources. The library file must
  hold that tag before the tests and after them, and the pytest process reads
  it back out of the library it has loaded, whose path must be this copy's. A
  build that did not take effect, or another `rheon` on the path, stops the run.
  Each job has a checkout and a virtual environment of its own (hard links),
  whose `rheon.pth` names that checkout, so a child interpreter a test spawns
  finds the same library whatever its environment and flags (`-I`).
- **The tests see clean sources.** The mutant is in the build's copy only; the
  checkout the tests run in holds the real `.rs` files, so a test that reads
  them cannot catch a mutant by its text.
- **`caught`**: a test failed, or the process died, on the mutant twice, and
  the unmutated build passes the very same command. The test and its message
  are kept. A test that does not repeat is set aside, noted, and the rest go on.
- **`missed`**: every test file that ever enters the mutated function passes on
  the mutant, whole. Which files do is recorded, not guessed: a build with a
  probe at the head of each function runs every test file that is not soak or
  oracle grid in a process of its own, and the probe writes down the function
  with the session it ran in, which child processes share. A test that never
  enters the function runs the code of the unmutated build. `--everything` runs
  every file regardless, to check that.
- **`timeout`**: a run passed its limit, several times its unmutated time,
  twice. Neither caught nor missed.

The order: tests that caught another mutant of the function in this run, then
those in files that name it, quickest first and one file after another, a few
seconds' worth; then whole files, the ones that name it first.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import queue
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

REPO = Path(__file__).resolve().parent.parent
VERDICTS = REPO / "scripts" / "py_mutants_verdicts"
SRC = "crates/rheon-py/src"
LIB_RS = f"{SRC}/lib.rs"
SO = "python/rheon/_rheon.abi3.so"

#: The pilot: these files whole, and this many of `lib.rs`'s, drawn by
#: `random.Random(PILOT_SEED).sample` from its mutants' names, sorted.
PILOT_FILES = ("gbdt.rs", "gw_metrics.rs", "class_metrics.rs")
PILOT_SEED = 20261225
PILOT_DRAWN = 40

#: The build: `release`'s code generation without its two slow parts (thin LTO,
#: one codegen unit), and the bindings crate alone unoptimized. Neither moves a
#: number: rustc neither reorders nor fuses floating-point operations.
PROFILE = """\
[profile.pymut]
inherits = "release"
lto = "off"
codegen-units = 256
incremental = true
strip = "none"

[profile.pymut.package.rheon-py]
opt-level = 0
"""

TAG_HEAD = b"pymut:"
TAG_LEN = len(TAG_HEAD) + 32

#: A quick first pass over the likeliest tests: at most this many, and about
#: this many seconds of them on the unmutated build.
FIRST_TESTS = 60
FIRST_SECONDS = 20.0
#: Whole files are then run in batches of about this many seconds.
BATCH_SECONDS = 90.0
#: A run's limit: this many times its unmutated time, on top of a floor that
#: covers starting pytest beside the other jobs.
LIMIT_TIMES = 8.0
LIMIT_FLOOR = 120.0

PLUGIN = '''\
"""Written by scripts/py_mutants.py: what a run did, and on which library."""
import ctypes, json, os, sys, time

_out = open(os.environ["PYMUT_REPORT"], "a", encoding="utf-8")
_seen = False


def _write(**event):
    _out.write(json.dumps(event) + "\\n")
    _out.flush()


def _identity():
    global _seen
    mod = sys.modules.get("rheon._rheon")
    if _seen or mod is None or not getattr(mod, "__file__", None):
        return
    _seen = True
    lib = ctypes.CDLL(mod.__file__)
    tag = (ctypes.c_char * TAG_LEN).in_dll(lib, "RHEON_PYMUT_TAG").raw.decode("ascii")
    with open("/proc/self/maps", encoding="utf-8") as fh:
        mapped = sorted({ln.split(None, 5)[5].strip() for ln in fh if "_rheon.abi3.so" in ln})
    _write(e="identity", file=os.path.realpath(mod.__file__), tag=tag, mapped=mapped)


def _brief(report):
    crash = getattr(report.longrepr, "reprcrash", None)
    text = crash.message if crash else str(report.longrepr)
    return text[:2000]


def pytest_collectreport(report):
    _identity()
    if report.failed:
        _write(e="collect_failed", node=report.nodeid, msg=str(report.longrepr)[-2000:])


def pytest_collection_finish(session):
    _identity()
    serial = [i.nodeid for i in session.items if i.get_closest_marker("serial")]
    _write(e="collected", n=len(session.items), serial=serial)


def pytest_runtest_logstart(nodeid, location):
    _write(e="start", node=nodeid)


def pytest_runtest_logreport(report):
    _identity()
    msg = _brief(report) if report.failed else ""
    _write(e="report", node=report.nodeid, when=report.when, outcome=report.outcome,
           s=round(report.duration, 4), msg=msg)


def pytest_sessionfinish(session, exitstatus):
    _identity()
    _write(e="finish", rc=int(exitstatus))
'''.replace("TAG_LEN", str(TAG_LEN))

#: Appended to `lib.rs` in the probe build. The function's name is written once
#: a (test, function), with the session of the process: the runner starts each
#: pytest in a session of its own, which every process it spawns shares, even
#: one a test starts with an empty environment.
PROBE = """
#[doc(hidden)]
pub(crate) fn __pymut_reach(name: &'static str) {
    use std::io::Write;
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<(String, &'static str)>>> =
        std::sync::Mutex::new(None);
    unsafe extern "C" {
        fn getsid(pid: i32) -> i32;
    }
    let test = std::env::var("PYTEST_CURRENT_TEST").unwrap_or_default();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.get_or_insert_with(Default::default).insert((test.clone(), name)) {
        return;
    }
    // SAFETY: getsid(0) reads the calling process's session id and nothing else.
    let sid = unsafe { getsid(0) };
    let line = format!("{name}\\t{}\\n", test.replace(['\\n', '\\t'], " "));
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(format!("REACH_DIR/{sid}"))
        .and_then(|mut f| f.write_all(line.as_bytes()))
        .expect("the reach log");
}
"""


class Stop(Exception):
    """Something no verdict can be drawn from: the run ends, and says so."""


# --- the mutants --------------------------------------------------------------


@dataclass
class Mutant:
    """One of cargo-mutants', or one `verify` made up."""

    name: str
    file: str
    function: str
    diff: str
    line: int = 0
    column: int = 0

    @property
    def key(self) -> str:
        """The function as the probe names it."""
        return f"{Path(self.file).name}:{self.function}"

    def as_record(self) -> dict[str, Any]:
        """Minimal cargo-mutants record shape for ``mutants_report.matching_entry``."""
        line, col = self.line, self.column
        if (not line or not col) and (
            match := re.match(rf"^{re.escape(self.file)}:(\d+):(\d+): ", self.name)
        ):
            line, col = int(match[1]), int(match[2])
        return {
            "name": self.name,
            "file": self.file,
            "function": {"function_name": self.function} if self.function else None,
            "span": {"start": {"line": line, "column": col}},
        }

    def apply(self, text: str) -> str:
        """The source with this mutant in it. The diff is one hunk, and every
        line of it must be found where it says: nothing is searched for."""
        lines = text.split("\n")
        at = None
        old: list[str] = []
        new: list[str] = []
        for ln in self.diff.split("\n")[2:]:
            if head := re.match(r"@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@", ln):
                if at is not None:
                    raise Stop(f"{self.name}: a diff of two hunks")
                at = int(head[1]) - 1
            elif ln.startswith("-"):
                old.append(ln[1:])
            elif ln.startswith("+"):
                new.append(ln[1:])
            elif ln.startswith(" "):
                old.append(ln[1:])
                new.append(ln[1:])
            elif ln:
                raise Stop(f"{self.name}: a diff line of no kind: {ln!r}")
        if at is None or lines[at : at + len(old)] != old or old == new:
            raise Stop(f"{self.name}: the diff does not apply to {self.file}")
        return "\n".join(lines[:at] + new + lines[at + len(old) :])


def listed() -> tuple[list[Mutant], list[dict[str, Any]]]:
    """Every mutant of the crate, in cargo-mutants' order, and its raw records."""
    res = subprocess.run(
        ["cargo", "mutants", "--list", "--json", "--diff", "-p", "rheon-py"],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=True,
    )  # fmt: skip
    raw = json.loads(res.stdout)
    mutants = [
        Mutant(
            m["name"],
            m["file"],
            (m["function"] or {}).get("function_name", ""),
            m["diff"],
            m["span"]["start"]["line"],
            m["span"]["start"]["column"],
        )
        for m in raw
    ]
    if len({m.name for m in mutants}) != len(mutants):
        raise Stop("two mutants of one name: a verdict could not say which it is of")
    return mutants, raw


def pilot(mutants: list[Mutant]) -> list[Mutant]:
    whole = [m for m in mutants if Path(m.file).name in PILOT_FILES]
    names = sorted(m.name for m in mutants if m.file == LIB_RS)
    drawn = set(random.Random(PILOT_SEED).sample(names, PILOT_DRAWN))
    return whole + [m for m in mutants if m.name in drawn]


def offset(text: str, at: dict[str, int]) -> int:
    """Where a cargo-mutants line and column (both from 1) fall in `text`."""
    lines = text.split("\n")
    return sum(len(ln) + 1 for ln in lines[: at["line"] - 1]) + at["column"] - 1


def blanked(text: str) -> str:
    """Rust source with its comments and literals blanked, every offset kept."""
    dull = re.compile(
        r"""//[^\n]*|/\*.*?\*/|\br(#*)".*?"\1|"(?:\\.|[^"\\])*"|'(?:\\[^']+|[^'\\])'""", re.S
    )
    return dull.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)


def block_around(code: str, body: int, at: int) -> int:
    """Where the innermost block of statements around `at` begins, inside the
    function whose body begins at `body`; `body` itself when none is. Only a
    brace known for a block's by what precedes it is taken: one passed over
    leaves a wider block, and a wrong one would not compile."""
    opened = []
    for i in range(body, at):
        if code[i] == "{":
            opened.append(i)
        elif code[i] == "}" and opened:
            opened.pop()
    for i in reversed(opened):
        before = code[body:i].rstrip()
        head = re.split(r"[;{}]", before)[-1]
        if before.endswith(("else", "=>", "|", "loop")) or (
            re.search(r"\b(if|for|while)\b", head) and not re.search(r"\bmatch\b", head)
        ):
            return i + 1
    return body


def sha(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(len(p).to_bytes(8, "little"))
        h.update(p)
    return h.hexdigest()


def source_id(file: str, root: Path | None = None) -> str:
    root = REPO if root is None else root
    return sha((root / file).read_bytes())[:12]


def parse_shard(spec: str) -> tuple[int, int]:
    """Parse ``I/N`` into 1-based shard index and total, raising ``Stop`` if invalid."""
    parts = spec.split("/")
    if len(parts) != 2:
        raise Stop(f"--shard {spec}: expected I/N with 1 <= I <= N")
    try:
        i, n = int(parts[0]), int(parts[1])
    except ValueError:
        raise Stop(f"--shard {spec}: expected I/N with 1 <= I <= N") from None
    if not 1 <= i <= n:
        raise Stop(f"--shard {spec}: expected 1 <= I <= N")
    return i, n


def shard_mutants(mutants: list[Mutant], spec: str) -> tuple[str, list[Mutant]]:
    """Return ``(label, slice)`` for shard ``spec`` (``I/N``)."""
    i, n = parse_shard(spec)
    return f"shard-{i}-of-{n}", mutants[i - 1 :: n]


def _mutants_report() -> Any:
    """Load sibling ``mutants_report.py`` without requiring ``scripts/`` on ``sys.path``."""
    name = "mutants_report"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parent / f"{name}.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_excused(repo: Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load ``scripts/mutants_equivalent`` and ``scripts/mutants_tolerated`` under ``repo``."""
    root = REPO if repo is None else repo
    mr = _mutants_report()
    eq_dir = root / "scripts" / "mutants_equivalent"
    tol_dir = root / "scripts" / "mutants_tolerated"
    equivalents = mr.load_equivalents(eq_dir) if eq_dir.is_dir() else []
    tolerated = mr.load_tolerated(tol_dir) if tol_dir.is_dir() else []
    return equivalents, tolerated


def _resolve_excused(
    equivalents: list[dict[str, Any]] | None,
    tolerated: list[dict[str, Any]] | None,
    root: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Path]:
    check_root = REPO if root is None else root
    if equivalents is None and tolerated is None:
        loaded_eq, loaded_tol = load_excused(check_root)
        return loaded_eq, loaded_tol, check_root
    return equivalents or [], tolerated or [], check_root


def effective_verdict(
    m: Mutant,
    verdict: str,
    equivalents: list[dict[str, Any]],
    tolerated: list[dict[str, Any]],
    root: Path,
) -> tuple[str, dict[str, Any] | None]:
    """Map excused ``missed`` / ``timeout`` verdicts to ``equivalent`` or ``tolerated``."""
    if verdict not in ("missed", "timeout") or (not equivalents and not tolerated):
        return verdict, None
    mr = _mutants_report()
    rec = m.as_record()
    if verdict == "missed":
        if (entry := mr.matching_entry(rec, equivalents, root)) is not None:
            return "equivalent", entry
        kept = [t for t in tolerated if t.get("kind") != "loop"]
        if (entry := mr.matching_entry(rec, kept, root)) is not None:
            return "tolerated", entry
    elif verdict == "timeout":
        loops = [t for t in tolerated if t.get("kind") == "loop"]
        if (entry := mr.matching_entry(rec, loops, root)) is not None:
            return "tolerated", entry
    return verdict, None


def pending_mutants(
    chosen: list[Mutant],
    done: dict[str, dict[str, Any]],
    again: set[str] | None = None,
    *,
    equivalents: list[dict[str, Any]] | None = None,
    tolerated: list[dict[str, Any]] | None = None,
    root: Path | None = None,
) -> list[Mutant]:
    """Return mutants in ``chosen`` that are unsettled or whose verdict is in ``again``."""
    rerun = again or set()
    eq, tol, check_root = _resolve_excused(equivalents, tolerated, root)
    todo: list[Mutant] = []
    for m in chosen:
        rec = done.get(m.name)
        if rec is None:
            todo.append(m)
            continue
        verdict, _ = effective_verdict(m, rec["verdict"], eq, tol, check_root)
        if verdict in rerun:
            todo.append(m)
    return todo


def settled(
    verdicts_dir: Path | None = None, root: Path | None = None
) -> dict[str, dict[str, Any]]:
    """The last verdict of each mutant whose source has not changed since."""
    verdicts_dir = VERDICTS if verdicts_dir is None else verdicts_dir
    root = REPO if root is None else root
    out: dict[str, dict[str, Any]] = {}
    ids: dict[str, str] = {}
    for path in sorted(verdicts_dir.glob("*.jsonl")):
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                file = rec["mutant"].split(":", 1)[0]
                if file not in ids:
                    ids[file] = source_id(file, root=root)
                if rec["src"] == ids[file]:
                    out[rec["mutant"]] = {**rec, "in": path.name}
    return out


# --- processes ----------------------------------------------------------------

_LIVE: set[int] = set()
_LIVE_LOCK = threading.Lock()


def spawn(cmd: list[str], *, cwd: Path, env: dict[str, str], log: Path, limit: float | None):
    """Run in a session of its own, output to a file; ``(returncode, sid)``,
    the code ``None`` past the limit. Nothing it started is left running."""
    if sys.platform == "win32":
        raise Stop("py_mutants.py needs a POSIX system: sessions, flock and /proc")
    with log.open("wb") as fh:
        p = subprocess.Popen(
            cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=fh,
            stderr=subprocess.STDOUT, start_new_session=True,
        )  # fmt: skip
        with _LIVE_LOCK:
            _LIVE.add(p.pid)
        # Should memory run out, the kernel takes a test before this runner.
        with contextlib.suppress(OSError):
            Path(f"/proc/{p.pid}/oom_score_adj").write_text("800", encoding="ascii")
        try:
            rc: int | None = p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            rc = None
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        with _LIVE_LOCK:
            _LIVE.discard(p.pid)
    return rc, p.pid


def on_signal(signum: int, frame: object) -> None:
    if sys.platform != "win32":
        for pid in list(_LIVE):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGKILL)
    print(f"stopped by signal {signum}; the same command resumes", flush=True)
    os._exit(1)


def say(*parts: object) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


# --- the scratch copies ---------------------------------------------------------


class Work:
    """The build's copy, the jobs' checkouts, and what is known of the tests."""

    def __init__(self, root: Path, jobs: int) -> None:
        self.root = root
        self.jobs = jobs
        self.build = root / "build"
        self.logs = root / "logs"
        self.reach_dir = root / "reach"
        for d in (self.build, self.logs, self.reach_dir, root / "stage"):
            d.mkdir(parents=True, exist_ok=True)
        if fcntl is None:
            raise Stop("py_mutants.py needs a POSIX system: sessions, flock and /proc")
        self._lock = (root / "lock").open("w", encoding="utf-8")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Stop(f"another run holds {root / 'lock'}") from None
        self.original: dict[str, str] = {}
        self.binaries = root / "binaries"

    def sync(self) -> None:
        """The checkout's files as they stand, committed or not, into every
        copy; a file that has not changed is left alone, time and all."""
        out = subprocess.run(
            ["git", "ls-files", "-z", "-co", "--exclude-standard"],
            cwd=REPO, capture_output=True, check=True,
        ).stdout  # fmt: skip
        files = [f for f in out.decode().split("\0") if f and (REPO / f).is_file()]
        self.original = {
            f: (REPO / f).read_text(encoding="utf-8") for f in files if f.startswith(f"{SRC}/")
        }
        of_build = [f for f in files if f.startswith("crates/") or "/" not in f]
        self._copy(of_build, self.build)
        (self.build / "python" / "rheon").mkdir(parents=True, exist_ok=True)
        (self.root / "profile.toml").write_text(PROFILE, encoding="utf-8")
        for name in ["base", *(f"job{i}" for i in range(self.jobs))]:
            at = self.root / name
            if not (at / ".git").exists():
                subprocess.run(["git", "clone", "-q", "--no-checkout", str(REPO), str(at)],
                               check=True)  # fmt: skip
                subprocess.run(["git", "reset", "-q"], cwd=at, check=True)
            self._copy(files, at)
            self._venv(at)
            if (REPO / ".cache").is_dir() and not (at / ".cache").exists():
                subprocess.run(["cp", "-al", str(REPO / ".cache"), str(at / ".cache")], check=True)

    @staticmethod
    def _copy(files: list[str], to: Path) -> None:
        record = to.with_name(f"{to.name}.files")
        before = record.read_text(encoding="utf-8").split("\n") if record.exists() else []
        for f in set(before) - set(files):
            (to / f).unlink(missing_ok=True)
        for f in files:
            src, dst = REPO / f, to / f
            data = src.read_bytes()
            if not dst.is_file() or dst.read_bytes() != data:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
                shutil.copymode(src, dst)
        record.write_text("\n".join(files), encoding="utf-8")

    def _venv(self, at: Path) -> None:
        """`.venv` by hard links, with a `rheon.pth` of its own: `PYTHONPATH`
        alone would leave a child run with `-I` importing the checkout's."""
        venv, real = at / ".venv", REPO / ".venv"
        if not (venv / ".pymut-done").exists():
            shutil.rmtree(venv, ignore_errors=True)
            subprocess.run(["cp", "-al", str(real), str(venv)], check=True)
            for script in (venv / "bin").iterdir():
                if script.is_symlink() or not script.is_file():
                    continue
                data = script.read_bytes()
                if data[:2] == b"#!" or script.name.startswith("activate"):
                    mode = script.stat().st_mode
                    script.unlink()
                    script.write_bytes(data.replace(str(real).encode(), str(venv).encode()))
                    script.chmod(mode)
            (venv / ".pymut-done").touch()
        (site,) = venv.glob("lib/python*/site-packages")
        for name, text in {
            "rheon.pth": f"{at / 'python'}\n",
            "pymut_plugin.py": PLUGIN,
        }.items():
            (site / name).unlink(missing_ok=True)
            (site / name).write_text(text, encoding="utf-8")

    # --- building ---

    def compile(self, change: dict[str, str], label: str, tail: str = "") -> Build:
        """The extension from the sources with `change` over them. The tag is
        of this build alone, so no earlier library can pass for it."""
        sources = {**self.original, **change}
        nonce = os.urandom(16)
        tag = TAG_HEAD.decode() + sha(nonce, *(sources[f].encode() for f in sorted(sources)))[:32]
        sources[LIB_RS] += (
            f"{tail}\n#[doc(hidden)]\n#[used]\n#[unsafe(no_mangle)]\n"
            f'pub static RHEON_PYMUT_TAG: [u8; {TAG_LEN}] = *b"{tag}";\n'
        )
        for f, text in sources.items():
            path = self.build / f
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                path.write_text(text, encoding="utf-8")
        env = {**os.environ, "CARGO_TARGET_DIR": str(self.root / "target"),
               "PYO3_PYTHON": str(REPO / ".venv" / "bin" / "python")}  # fmt: skip
        cmd = ["cargo", "build", "--config", str(self.root / "profile.toml"), "--profile",
               "pymut", "-p", "rheon-py", "--features", "pyo3/extension-module", "--lib",
               "--message-format=json"]  # fmt: skip
        log = self.logs / "build.log"
        start = time.monotonic()
        rc, _ = spawn(cmd, cwd=self.build, env=env, log=log, limit=3600)
        seconds = time.monotonic() - start
        errors = []
        for ln in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.startswith("{"):
                continue
            msg = json.loads(ln)
            if (
                msg.get("reason") == "compiler-message"
                and msg["message"]["level"] == "error"
                and "rheon-py" in msg["package_id"]
                and any(s["file_name"].startswith(SRC) for s in msg["message"]["spans"])
            ):
                code = (msg["message"].get("code") or {}).get("code")
                errors.append(f"{code}: {msg['message']['message']}" if code else
                              msg["message"]["message"])  # fmt: skip
        if rc != 0:
            if rc is None or not errors:
                kept = self.logs / f"build-failed-{int(time.time())}.log"
                shutil.copy(log, kept)
                raise Stop(f"{label}: the build failed, and not on a compile error: {kept}")
            return Build(tag, seconds, None, errors[0], "")
        lib = self.root / "target" / "pymut" / "lib_rheon.so"
        data = lib.read_bytes()
        at = data.find(tag.encode())
        if at < 0:
            raise Stop(f"{label}: the build succeeded and {lib} does not hold its tag")
        body = hashlib.sha256(data[:at])
        body.update(data[at + TAG_LEN :])
        staged = self.root / "stage" / f"{tag[len(TAG_HEAD) :]}.so"
        staged.write_bytes(data)
        return Build(tag, seconds, staged, "", body.hexdigest())


@dataclass
class Build:
    tag: str
    seconds: float
    lib: Path | None
    error: str
    #: The library's hash without its tag: equal to the unmutated build's, the
    #: compiler made the same program of both.
    body: str


# --- running tests --------------------------------------------------------------


@dataclass
class Run:
    kind: str  # passed, failed, timeout
    culprit: str = ""
    how: str = ""  # test, collection, crash
    msg: str = ""
    passed: set[str] = field(default_factory=set)
    failed: set[str] = field(default_factory=set)
    skipped: set[str] = field(default_factory=set)
    serial: set[str] = field(default_factory=set)
    durations: dict[str, float] = field(default_factory=dict)
    loaded: bool = False
    seconds: float = 0.0
    sid: int = 0


class Copy:
    """One checkout the tests run in, holding one library."""

    def __init__(self, work: Work, name: str) -> None:
        self.work = work
        self.name = name
        self.root = work.root / name
        self.so = self.root / SO
        self.tag = ""
        self.lock = threading.Lock()

    def install(self, build: Build) -> None:
        assert build.lib is not None
        if build.lib == self.so:
            return
        new = self.so.with_suffix(".new")
        shutil.copyfile(build.lib, new)
        new.chmod(0o755)
        os.replace(new, self.so)  # a new file: no running process has it mapped
        flags = self.work.build / "python" / "rheon" / "_build_flags.py"
        shutil.copyfile(flags, self.root / "python" / "rheon" / "_build_flags.py")
        self.tag = build.tag
        shutil.rmtree(self.root / ".hypothesis", ignore_errors=True)

    def install_from(self, other: Copy) -> None:
        self.install(Build(other.tag, 0.0, other.so, "", ""))

    def resolves(self) -> None:
        """What `rheon._rheon` names here and the tag it holds, read without
        running its initialisation, for a library that does not import."""
        code = (
            "import ctypes, importlib.machinery as m\n"
            "at = m.PathFinder.find_spec('rheon').submodule_search_locations\n"
            "so = m.PathFinder.find_spec('rheon._rheon', at).origin\n"
            f"tag = (ctypes.c_char * {TAG_LEN}).in_dll(ctypes.CDLL(so), 'RHEON_PYMUT_TAG').raw\n"
            "print(so, tag.decode('ascii'))\n"
        )
        res = subprocess.run(
            [str(self.root / ".venv/bin/python"), "-I", "-c", code],
            cwd="/", capture_output=True, text=True, encoding="utf-8", check=False,
        )  # fmt: skip
        if res.stdout.split() != [str(self.so), self.tag]:
            raise Stop(f"{self.name} would import {res.stdout or res.stderr}, not {self.tag}")

    def holds_its_tag(self) -> None:
        held = re.findall(rb"pymut:[0-9a-f]{32}", self.so.read_bytes())
        if set(held) != {self.tag.encode()}:
            raise Stop(f"{self.so} holds the tags {held}, not {self.tag}")

    def env(self) -> dict[str, str]:
        drop = ("PYTHONPATH", "PYTHONHOME", "CARGO_TARGET_DIR", "PYTEST_ADDOPTS",
                "PYTEST_CURRENT_TEST")  # fmt: skip
        venv = self.root / ".venv"
        env = {k: v for k, v in os.environ.items() if k not in drop}
        path = [p for p in env["PATH"].split(os.pathsep) if p != str(REPO / ".venv" / "bin")]
        env["PATH"] = os.pathsep.join([str(venv / "bin"), *path])
        env["VIRTUAL_ENV"] = str(venv)
        env["PYO3_PYTHON"] = str(venv / "bin" / "python")
        env["RHEON_TEST_BINARIES"] = str(self.work.binaries)
        # Several jobs' OpenMP threads (XGBoost's, LightGBM's) spinning for each
        # other on a few cores take minutes over a second's test; asleep, they
        # compute the same.
        env.setdefault("OMP_WAIT_POLICY", "passive")
        return env

    def pytest(self, args: list[str], *, skip: set[str], limit: float, first: bool = True) -> Run:
        """`pytest` over `args` in this checkout, and what became of it."""
        log = self.work.logs / f"{self.name}.log"
        report = self.work.logs / f"{self.name}.jsonl"
        report.unlink(missing_ok=True)
        cmd = [str(self.root / ".venv" / "bin" / "python"), "-m", "pytest", "-q", "--tb=short",
               "-p", "no:cacheprovider", "-p", "pymut_plugin", *(["-x"] if first else []),
               *(f"--deselect={s}" for s in sorted(skip)), *args]  # fmt: skip
        self.holds_its_tag()
        start = time.monotonic()
        env = {**self.env(), "PYMUT_REPORT": str(report)}
        rc, sid = spawn(cmd, cwd=self.root, env=env, log=log, limit=limit)
        run = Run("passed", seconds=time.monotonic() - start, sid=sid)
        self.holds_its_tag()
        running, finished = "", False
        for ln in report.read_text(encoding="utf-8").splitlines() if report.exists() else []:
            try:
                ev = json.loads(ln)
            except json.JSONDecodeError:
                continue  # the line a killed process was writing
            if ev["e"] == "identity":
                here = str(self.so.resolve())
                if ev["file"] != here or ev["mapped"] != [here] or ev["tag"] != self.tag:
                    raise Stop(f"{self.name} imported another library: {ev}, not {self.tag}")
                run.loaded = True
            elif ev["e"] == "collected":
                run.serial = set(ev["serial"])
            elif ev["e"] == "collect_failed" and not run.culprit:
                run.culprit, run.how, run.msg = ev["node"], "collection", ev["msg"]
            elif ev["e"] == "start":
                running = ev["node"]
            elif ev["e"] == "report":
                node = ev["node"]
                run.durations[node] = run.durations.get(node, 0.0) + ev["s"]
                if ev["outcome"] == "failed":
                    run.failed.add(node)
                    if not run.culprit:
                        run.culprit, run.how, run.msg = node, "test", ev["msg"]
                elif ev["outcome"] == "skipped":
                    run.skipped.add(node)
                elif ev["when"] == "call":
                    run.passed.add(node)
                if ev["when"] == "teardown":
                    running = ""
            elif ev["e"] == "finish":
                finished = True
        run.passed -= run.failed
        if rc is None:
            run.kind, run.culprit = "timeout", running or "(no test running)"
        elif sys.platform != "win32" and rc == -signal.SIGKILL:
            raise Stop(f"{self.name}: pytest was killed from outside (out of memory?): {log}")
        elif rc == 5 and finished and not run.culprit:
            pass  # nothing collected: soak and the oracle grids, which are opt-in
        elif rc != 0 or run.culprit or not finished:
            run.kind = "failed"
            if not run.culprit or rc < 0:
                run.how, run.msg = "crash", f"exit {rc}: {last_words(log)}"
                run.culprit = running or "(no test running)"
        return run


# --- what the tests reach ---------------------------------------------------------


class Tests:
    """The unmutated build's run of every test file, each in a process of its
    own, twice: with the probe, for what each enters, and without, for what
    passes. Kept in `tests.json`, a file at a time, until it changes."""

    def __init__(self, work: Work, raw: list[dict[str, Any]]) -> None:
        self.work = work
        self.path = work.root / "tests.json"
        kept = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.files: dict[str, dict[str, Any]] = kept
        self.raw = raw
        self.base = Copy(work, "base")
        self.base_build: Build | None = None
        self._passes: dict[tuple[str, ...], bool] = {}
        self.killers: dict[str, Counter[str]] = defaultdict(Counter)
        #: A mutant's block, as the probe names it, where it is not the function's.
        self.block: dict[str, str] = {}
        self._words: dict[str, set[str]] = {}
        self._lock = threading.Lock()

    def probed(self) -> dict[str, str]:
        """The sources with a call of the probe at the head of each function
        that has a mutant, and of the innermost block around each mutant that
        is a change inside one (an operator, a guard, an arm): code whose
        block is not entered is not run."""
        points: dict[str, dict[int, str]] = defaultdict(dict)
        for m in self.raw:
            fn = m["function"]
            file = m["file"]
            text = self.work.original[file]
            code = blanked(text)
            at = offset(text, fn["span"]["start"])
            bare = fn["function_name"].split("::")[-1]
            head = re.compile(rf"\bfn {re.escape(bare)}\b").search(code, at)
            if head is None:
                raise Stop(f"no `fn {bare}` after line {fn['span']['start']['line']}")
            body = code.index("{", head.end()) + 1
            name = f"{Path(file).name}:{fn['function_name']}"
            points[file][body] = name
            if m["genre"] == "FnValue":
                continue
            inner = block_around(code, body, offset(text, m["span"]["start"]))
            if inner != body:
                points[file][inner] = f"{name}@{inner}"
                self.block[m["name"]] = f"{name}@{inner}"
        out = {}
        for file, names in points.items():
            text = self.work.original[file]
            for at in sorted(names, reverse=True):
                text = f'{text[:at]} crate::__pymut_reach("{names[at]}");{text[at:]}'
            out[file] = text
        return out

    def where(self, m: Mutant) -> str:
        """The probe whose silence means the mutated code is not run."""
        return self.block.get(m.name, m.key)

    def prepare(self) -> None:
        probed = self.probed()
        self.base_build = self.work.compile({}, "the unmutated build")
        if self.base_build.lib is None:
            raise Stop(f"the unmutated sources do not compile: {self.base_build.error}")
        say(f"unmutated build: {self.base_build.seconds:.0f} s")
        tests = REPO / "tests"
        helpers = [p for p in sorted(tests.rglob("*.py")) if not p.name.startswith("test_")]
        package = sorted((REPO / "python").rglob("*.py"))
        crates = sorted((REPO / "crates").rglob("*.rs"))
        support = sha(
            *(p.read_bytes() for p in [*helpers, *package, *crates, REPO / "pyproject.toml"]
              if p.name != "_build_flags.py"),
            PLUGIN.encode(), PROBE.encode(),
        )  # fmt: skip
        want = {
            f"tests/{p.name}": sha(support.encode(), p.read_bytes())[:16]
            for p in sorted(tests.glob("test_*.py"))
        }
        self.files = {f: r for f, r in self.files.items() if want.get(f) == r["key"]}
        todo = [f for f in want if f not in self.files]
        if todo:
            say(f"{len(todo)} test files to baseline")
            self._baseline(todo, want, probed)
        else:
            self.base.install(self.base_build)
        self.base_build.lib.unlink()
        failing = [n for r in self.files.values() for n in r["failing"]]
        say(f"{len(self.files)} test files, {sum(len(r['tests']) for r in self.files.values())} "
            f"tests, {len(failing)} of which fail unmutated and are left out")  # fmt: skip

    def _baseline(self, todo: list[str], want: dict[str, str], probed: dict[str, str]) -> None:
        assert self.base_build is not None
        for stale in self.work.reach_dir.iterdir():
            stale.unlink()  # a session's number comes round again
        tail = PROBE.replace("REACH_DIR", str(self.work.reach_dir))
        probe = self.work.compile(probed, "the probe build", tail)
        if probe.lib is None:
            raise Stop(f"the probe build does not compile: {probe.error}")
        free: queue.Queue[Copy] = queue.Queue()
        for n in range(self.work.jobs):
            c = Copy(self.work, f"job{n}")
            c.install(probe)
            free.put(c)
        doubtful: list[str] = []
        count = 0

        def one(file: str) -> None:
            nonlocal count
            c = free.get()
            try:
                run, entered = self._probe(c, file)
                with self._lock:
                    count += 1
                    if run.kind == "failed":
                        doubtful.append(file)
                    else:
                        self._keep(file, want[file], run, entered)
                        self._save()
                    if count % 25 == 0:
                        say(f"  {count} of {len(todo)} files")
            finally:
                free.put(c)

        with ThreadPoolExecutor(self.work.jobs) as pool:
            for _ in pool.map(one, todo):
                pass
        # A file with a failure is run again alone, on the probe build and then
        # on the unmutated one, which settles what fails.
        alone: dict[str, tuple[Run, dict[str, set[str]]]] = {}
        self.base.install(probe)
        for file in sorted(doubtful):
            alone[file] = self._probe(self.base, file)
        self.base.install(self.base_build)
        for file, (run, entered) in alone.items():
            self._plain(file, want[file], run, entered)
            self._save()
        probe.lib.unlink()

    def _probe(self, c: Copy, file: str) -> tuple[Run, dict[str, set[str]]]:
        """The functions the file enters, each with the tests it did so in,
        and `*` where it was outside any (an import, or a child whose
        environment had no test's name)."""
        run = c.pytest([file], skip=set(), limit=7200, first=False)
        if run.kind == "timeout":
            raise Stop(f"{file} ran past two hours on the probe build")
        log = self.work.reach_dir / str(run.sid)
        out: dict[str, set[str]] = defaultdict(set)
        if log.exists():
            for ln in log.read_text(encoding="utf-8").splitlines():
                name, test = ln.split("\t")
                node = re.sub(r" \((setup|call|teardown)\)$", "", test)
                out[name].add(node if node.startswith(f"{file}::") else "*")
            log.unlink()
        return run, dict(out)

    def _keep(self, file: str, key: str, run: Run, entered: dict[str, set[str]]) -> None:
        self.files[file] = {
            "key": key,
            "tests": {n: round(run.durations[n], 3) for n in sorted(run.passed)},
            "failing": [],
            "serial": sorted(run.serial),
            "seconds": round(run.seconds, 1),
            "reach": {k: sorted(v) for k, v in sorted(entered.items())},
        }

    def _plain(self, file: str, key: str, probed: Run, entered: dict[str, set[str]]) -> None:
        failing: set[str] = set()
        run = Run("passed")
        if entered:
            run = self.base.pytest([file], skip=set(), limit=7200, first=False)
            failing = set(run.failed)
            if run.kind == "failed" and not failing:
                failing = {file}  # it cannot be collected, or it crashes: all of it is out
            elif failing:
                # What is left must pass without them, as a mutant will be run.
                run = self.base.pytest([file], skip=failing, limit=7200, first=False)
                failing |= run.failed
            if run.passed - probed.passed:
                # Cut short on the probe build: what they enter is not known,
                # so they may enter anything.
                names = {
                    f"{Path(m['file']).name}:{m['function']['function_name']}" for m in self.raw
                }
                entered = {name: {"*"} for name in names | set(self.block.values())}
        self._keep(file, key, run, entered)
        self.files[file]["failing"] = sorted(failing)
        for n in sorted(failing):
            say(f"  fails unmutated, and is left out: {n}")

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(self.files)), encoding="utf-8")
        os.replace(tmp, self.path)

    # --- choosing ---

    def failing(self) -> set[str]:
        return {n for r in self.files.values() for n in r["failing"]}

    def names_it(self, file: str, m: Mutant) -> bool:
        if file not in self._words:
            text = (REPO / file).read_text(encoding="utf-8")
            self._words[file] = set(re.findall(r"\w+", text))
        return m.function.split("::")[-1] in self._words[file]

    def killed(self, m: Mutant, node: str) -> None:
        """Remember the test for the function's next mutants, to run it first."""
        r = self.files.get(node.split("::")[0])
        if r and node in r["tests"] and node not in r["serial"]:
            with self._lock:
                self.killers[m.key][node] += 1

    def reaching(self, m: Mutant, everything: bool = False) -> list[str]:
        """The files that enter the mutant's function, likeliest first."""
        files = [
            f for f, r in self.files.items()
            if f not in r["failing"] and (everything or self.where(m) in r["reach"]) and r["tests"]
        ]  # fmt: skip
        return sorted(files, key=lambda f: (not self.names_it(f, m), self.files[f]["seconds"]))

    def first(self, m: Mutant) -> list[str]:
        """The quick pass: single tests that enter the function."""
        per_file: dict[str, list[str]] = {}
        for f in self.reaching(m):
            r = self.files[f]
            into = r["reach"][self.where(m)]
            nodes = r["tests"] if "*" in into else [n for n in into if n in r["tests"]]
            slow = set(r["serial"])
            per_file[f] = sorted((n for n in nodes if n not in slow), key=r["tests"].__getitem__)
        with self._lock:
            picked = [n for n, _ in self.killers[m.key].most_common(5)]
        seconds = 0.0
        # `reaching` puts the files that name it first; one test of each in turn.
        for named in (True, False):
            files = [v for f, v in per_file.items() if self.names_it(f, m) == named]
            for i in range(max((len(v) for v in files), default=0)):
                for nodes in files:
                    if i >= len(nodes) or nodes[i] in picked:
                        continue
                    cost = self.files[nodes[i].split("::")[0]]["tests"][nodes[i]]
                    if len(picked) < FIRST_TESTS and seconds + cost <= FIRST_SECONDS:
                        picked.append(nodes[i])
                        seconds += cost
                if len(picked) >= FIRST_TESTS:
                    return picked
        return picked

    def limit(self, args: list[str]) -> float:
        cost = 0.0
        for a in args:
            r = self.files[a.split("::")[0]]
            cost += r["tests"].get(a, 0.0) if "::" in a else r["seconds"]
        return LIMIT_FLOOR + LIMIT_TIMES * cost

    def base_passes(self, args: list[str], skip: set[str]) -> bool:
        """Whether the unmutated build passes this very command."""
        key = (*args, "--", *sorted(skip))
        with self.base.lock:
            if key not in self._passes:
                run = self.base.pytest(args, skip=skip, limit=4 * self.limit(args))
                self._passes[key] = run.kind == "passed" and bool(run.passed)
            return self._passes[key]


# --- a verdict --------------------------------------------------------------------


class Judge:
    def __init__(self, work: Work, tests: Tests, *, everything: bool) -> None:
        self.work = work
        self.tests = tests
        self.everything = everything
        #: A mutant's limit a run where it is not its tests' (`verify`'s loop).
        self.limits: dict[str, float] = {}

    def judge(self, m: Mutant, c: Copy) -> dict[str, Any]:
        """Run the tests on the library `c` holds: caught, missed or timeout."""
        skip = self.tests.failing()
        notes: list[str] = []
        loaded = False
        fixed = self.limits.get(m.name)
        files = self.tests.reaching(m, self.everything)
        rounds: list[tuple[str, list[str]]] = []
        if first := self.tests.first(m):
            rounds.append(("first", first))
        batch: list[str] = []
        cost = 0.0
        for f in files:
            if batch and cost + self.tests.files[f]["seconds"] > BATCH_SECONDS:
                rounds.append(("files", batch))
                batch, cost = [], 0.0
            batch.append(f)
            cost += self.tests.files[f]["seconds"]
        if batch:
            rounds.append(("files", batch))
        ran: set[str] = set()
        for stage, args in rounds:
            while args:
                run = c.pytest(args, skip=skip, limit=fixed or self.tests.limit(args))
                loaded |= run.loaded
                if run.kind == "timeout":
                    run = c.pytest(args, skip=skip, limit=2 * (fixed or self.tests.limit(args)))
                    if run.kind == "timeout":
                        return {"verdict": "timeout", "by": run.culprit, "stage": stage}
                    notes.append("one run passed its limit and did not when repeated")
                if run.kind == "passed":
                    ran |= run.passed
                    want: set[str] = set()
                    for a in args:
                        want |= {a} if "::" in a else set(self.tests.files[a]["tests"])
                    # `--deselect` takes a prefix, and so may leave out more.
                    want = {n for n in want if not n.startswith(tuple(skip))} if skip else want
                    if gone := sorted(want - run.passed):
                        return {
                            "verdict": "error", "stage": stage,
                            "msg": f"nothing failed, and {len(gone)} tests that pass unmutated "
                            f"did not run: {gone[:3]}",
                        }  # fmt: skip
                    break
                if sure := self.repeats(c, args, run, skip):
                    if sure == "timeout":
                        return {"verdict": "timeout", "by": run.culprit, "stage": stage}
                    self.tests.killed(m, run.culprit)
                    if not loaded:
                        c.resolves()
                    out = {"verdict": "caught", "by": run.culprit, "how": run.how,
                           "msg": shorten(run.msg), "stage": stage, "repeated": sure,
                           "library": "read back" if loaded else "by its path"}  # fmt: skip
                    file = run.culprit.split("::")[0]
                    if run.culprit in self.tests.files.get(file, {"serial": []})["serial"]:
                        notes.append("by a test that measures memory or time")
                    return {**out, **({"notes": notes} if notes else {})}
                if run.how == "crash" or "::" not in run.culprit:
                    return {"verdict": "error", "by": run.culprit, "msg": shorten(run.msg),
                            "stage": stage}  # fmt: skip
                notes.append(f"did not repeat, set aside: {run.culprit}: {shorten(run.msg, 120)}")
                skip = skip | {run.culprit}
                args = [a for a in args if a != run.culprit]
        if files and not loaded:
            return {"verdict": "error", "msg": "no run read the library's tag back"}
        missed: dict[str, Any] = {"verdict": "missed", "files": len(files), "tests": len(ran)}
        if not files:
            notes.append("no test enters the function")
        return {**missed, **({"notes": notes} if notes else {})}

    def repeats(self, c: Copy, args: list[str], run: Run, skip: set[str]) -> str:
        """How the failure was shown to be the mutant's: the culprit by itself
        fails again, and passes unmutated; or, where it does not by itself, the
        whole command does. Empty when neither holds."""
        alone = [run.culprit] if run.how == "test" else []
        if run.how == "collection" and run.culprit in self.tests.files:
            alone = [run.culprit]
        for how, again in (("alone", alone), ("whole", args)):
            if not again or not self.tests.base_passes(again, skip):
                continue
            second = c.pytest(again, skip=skip, limit=2 * self.tests.limit(again))
            if second.kind == "failed":
                return how
            if second.kind == "timeout":
                return "timeout"
        return ""


def last_words(log: Path) -> str:
    """What a run that died said of it: the panic or the interpreter's own
    fatal error where the log has one, else its last line."""
    lines = [ln.strip() for ln in log.read_text(encoding="utf-8", errors="replace").splitlines()]
    telling = [ln for ln in lines if re.search(r"panicked at|Fatal Python error|^\w*Error: ", ln)]
    said = telling or [ln for ln in lines if ln]
    return said[-1] if said else "nothing"


def shorten(text: str, most: int = 240) -> str:
    text = " ".join(re.sub(r"[\u2500-\u257f]+", " ", text).split())  # less a frame's rules
    return text if len(text) <= most else f"{text[: most - 4]} ..."


# --- the run ----------------------------------------------------------------------


def session(work: Work, tests: Tests, judge: Judge, todo: list[Mutant], record) -> None:
    """Build one after another, a build ahead of the jobs; `record(mutant,
    fields)` for each verdict."""
    assert tests.base_build is not None
    unmutated = tests.base_build.body
    free: queue.Queue[Copy] = queue.Queue()
    for i in range(work.jobs):
        free.put(Copy(work, f"job{i}"))
    ahead = threading.Semaphore(work.jobs + 1)
    broken: list[BaseException] = []

    def test(m: Mutant, build: Build) -> None:
        c = free.get()
        try:
            if broken:
                return
            c.install(build)
            start = time.monotonic()
            out = judge.judge(m, c)
            out["build_s"] = round(build.seconds, 1)
            out["test_s"] = round(time.monotonic() - start, 1)
            if build.body == unmutated:
                out["same_program"] = True
            record(m, out)
        except BaseException as e:  # noqa: BLE001 -- raised again by the builder
            broken.append(e)
        finally:
            assert build.lib is not None
            build.lib.unlink(missing_ok=True)
            free.put(c)
            ahead.release()

    with ThreadPoolExecutor(work.jobs) as pool:
        for m in todo:
            ahead.acquire()
            if broken:
                break
            build = work.compile({m.file: m.apply(work.original[m.file])}, m.name)
            if build.lib is None:
                record(m, {"verdict": "unviable", "msg": shorten(build.error, 100),
                           "build_s": round(build.seconds, 1)})  # fmt: skip
                ahead.release()
            else:
                pool.submit(test, m, build)
    if broken:
        raise broken[0]


def ready(args: argparse.Namespace, raw: list[dict[str, Any]]) -> tuple[Work, Tests, Judge]:
    work = Work(args.work.resolve(), args.jobs)
    for stale in (work.root / "stage").glob("*.so"):
        stale.unlink()
    say("copying the checkout")
    work.sync()
    if not work.binaries.is_dir():
        say("building the binaries the tests run (the command line, the examples)")
        env = {**os.environ, "CARGO_TARGET_DIR": str(work.root / "binaries-target")}
        cmd = [sys.executable, "tests/cargo_build.py", "--out", str(work.root / "binaries.new")]
        log = work.logs / "binaries.log"
        rc, _ = spawn(cmd, cwd=work.root / "base", env=env, log=log, limit=None)
        if rc != 0:
            raise Stop(f"the tests' binaries did not build: {log}")
        shutil.rmtree(work.root / "binaries-target", ignore_errors=True)
        (work.root / "binaries.new").rename(work.binaries)
    tests = Tests(work, raw)
    tests.prepare()
    for name in ["base", *(f"job{i}" for i in range(work.jobs))]:
        c = Copy(work, name)
        c.install_from(tests.base)
        at = subprocess.run(
            [str(c.root / ".venv/bin/python"), "-I", "-c",
             "import rheon._rheon as r; print(r.__file__)"],
            cwd="/", capture_output=True, text=True, encoding="utf-8", check=False,
        )  # fmt: skip
        if at.stdout.strip() != str(c.so):
            raise Stop(f"{name}'s interpreter imports {at.stdout.strip() or at.stderr}")
    judge = Judge(work, tests, everything=args.everything)
    return work, tests, judge


def cmd_run(args: argparse.Namespace) -> int:
    mutants, raw = listed()
    if args.pilot:
        label, chosen = "pilot", pilot(mutants)
    elif args.shard:
        label, chosen = shard_mutants(mutants, args.shard)
    else:
        label, chosen = args.label, mutants
    if args.only:
        chosen = [m for m in chosen if re.search(args.only, m.name)]
    if args.label:
        label = args.label
    if not label:
        raise Stop("--only by itself needs a --label for its verdicts' file")
    if args.list:
        print("\n".join(m.name for m in chosen))
        return 0
    done = settled()
    again = set(args.again.split(",")) if args.again else set()
    todo = pending_mutants(chosen, done, again)
    say(f"{label}: {len(chosen)} mutants, {len(chosen) - len(todo)} settled, {len(todo)} to run")
    if not todo:
        return 0
    work, tests, judge = ready(args, raw)
    VERDICTS.mkdir(exist_ok=True)
    out = VERDICTS / f"{label}.jsonl"
    ids = {f: source_id(f) for f in {m.file for m in todo}}
    lock = threading.Lock()
    n = 0

    def record(m: Mutant, fields: dict[str, Any]) -> None:
        nonlocal n
        line = json.dumps({"mutant": m.name, "src": ids[m.file], **fields}, ensure_ascii=False)
        with lock, out.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            n += 1
            say(f"{n}/{len(todo)} {fields['verdict']} {m.name.split('/')[-1][:110]} "
                f"[{fields.get('build_s')} + {fields.get('test_s', 0)} s] "
                f"{fields.get('by', '')}")  # fmt: skip

    session(work, tests, judge, todo, record)
    say(f"{label}: done")
    return 0


def report_lines(
    mutants: list[Mutant],
    done: dict[str, dict[str, Any]],
    *,
    equivalents: list[dict[str, Any]] | None = None,
    tolerated: list[dict[str, Any]] | None = None,
    root: Path | None = None,
) -> list[str]:
    """Summarize verdict counts per file, average timings, and non-caught mutants."""
    eq, tol, check_root = _resolve_excused(equivalents, tolerated, root)
    by_file: dict[str, Counter[str]] = defaultdict(Counter)
    seconds: dict[str, list[tuple[float, float]]] = defaultdict(list)
    open_details: list[str] = []
    excused_details: list[str] = []
    for m in mutants:
        rec = done.get(m.name)
        if not rec:
            by_file[Path(m.file).name]["to run"] += 1
            continue
        verdict, entry = effective_verdict(m, rec["verdict"], eq, tol, check_root)
        by_file[Path(m.file).name][verdict] += 1
        seconds[verdict].append((rec.get("build_s", 0.0), rec.get("test_s", 0.0)))
        if entry is not None:
            why = " ".join(entry["why"].split())
            excused_details.append(f"{verdict}: {m.name} {why}")
        elif verdict not in ("caught", "unviable"):
            open_details.append(f"{verdict}: {m.name} {rec.get('msg', '')} {rec.get('notes', '')}")
    lines = [
        f"{file}: " + ", ".join(f"{v} {k}" for k, v in counts.most_common())
        for file, counts in by_file.items()
    ]
    for verdict, pairs in seconds.items():
        b = sum(p[0] for p in pairs) / len(pairs)
        t = sum(p[1] for p in pairs) / len(pairs)
        lines.append(f"{verdict}: {len(pairs)}, {b:.1f} s to build and {t:.1f} s to test, each")
    lines.extend(open_details)
    lines.extend(excused_details)
    return lines


def cmd_report(args: argparse.Namespace) -> int:
    mutants, _ = listed()
    done = settled()
    for line in report_lines(mutants, done):
        print(line)
    return 0


# --- the runner's own check ---------------------------------------------------------


def edit(name: str, file: str, function: str, old: str, new: str) -> Mutant:
    """A mutant of our own, in cargo-mutants' form: `old` once, on one line."""
    text = (REPO / SRC / file).read_text(encoding="utf-8")
    if text.count(old) != 1 or "\n" in old:
        raise Stop(f"verify: {old!r} is not on one line of {file}, once")
    ln = text[: text.index(old)].count("\n")
    line = text.split("\n")[ln]
    diff = (
        f"--- {file}\n+++ {name}\n@@ -{ln + 1} +{ln + 1} @@\n-{line}\n+{line.replace(old, new)}\n"
    )
    return Mutant(name, f"{SRC}/{file}", function, diff)


def cmd_verify(args: argparse.Namespace) -> int:
    """Edits whose verdicts are known before they are run."""
    mutants, raw = listed()
    n_getter = "fn n(&self) -> u64 {"
    cm = "class_metrics.rs"
    key = "PyClassMetrics::n"
    cases: list[tuple[str, str, Mutant]] = [
        ("caught", "test", next(m for m in mutants if m.key == f"{cm}:{key}")),
        ("unviable", "", next(m for m in mutants if "PyResult::new" in m.name and cm in m.name)),
        ("missed", "", edit("an edit that changes nothing", "gw_metrics.rs",
                            "PyGwRunner::step_per_row",
                            "let mut out: Vec<Option<f64>> = Vec::with_capacity(n);",
                            "let mut out: Vec<Option<f64>> = Vec::with_capacity(n + 1);")),
        ("timeout", "", edit("a loop with no end", cm, key, n_getter,
                             n_getter + " loop { std::hint::spin_loop(); }")),
        ("caught", "crash", edit("an abort", cm, key, n_getter,
                                 n_getter + " std::process::abort();")),
        ("caught", "", edit("a module that does not import", "lib.rs", "_rheon",
                            "fn _rheon(m: &Bound<'_, PyModule>) -> PyResult<()> {",
                            "fn _rheon(m: &Bound<'_, PyModule>) -> PyResult<()> { "
                            'if true { return Err(PyValueError::new_err("no module")); }')),
    ]  # fmt: skip
    work, tests, judge = ready(args, raw)
    judge.limits["a loop with no end"] = 60.0
    got: dict[str, dict[str, Any]] = {}

    def record(m: Mutant, fields: dict[str, Any]) -> None:
        got[m.name] = fields
        say(m.name, json.dumps(fields))

    session(work, tests, judge, [m for _, _, m in cases], record)
    wrong = [
        m.name for verdict, how, m in cases
        if got[m.name]["verdict"] != verdict or (how and got[m.name]["how"] != how)
    ]  # fmt: skip
    # A library that is not the build's own: the run must stop, not judge.
    c = Copy(work, "job0")
    c.install_from(tests.base)
    c.tag = TAG_HEAD.decode() + "0" * 32
    try:
        c.pytest(["tests/test_classification_metrics.py"], skip=set(), limit=600)
        wrong.append("a stale library was not noticed")
    except Stop as e:
        say("a stale library stops the run:", e)
    print("verify: " + (f"WRONG: {wrong}" if wrong else "every verdict is the one known"))
    return 1 if wrong else 0


def main() -> int:
    if sys.platform == "win32":
        raise SystemExit("py_mutants.py needs a POSIX system: sessions, flock and /proc")
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("command", choices=("run", "report", "verify"))
    ap.add_argument("--work", type=Path, default=REPO / "target" / "py-mutants")
    ap.add_argument("--jobs", type=int, default=3, help="checkouts testing at once (3)")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--pilot", action="store_true")
    which.add_argument("--shard", metavar="I/N", help="every N-th mutant from the I-th")
    ap.add_argument("--only", metavar="REGEX", help="those of the choice whose name matches")
    ap.add_argument("--label", help="the verdicts' file, where not the pilot's or the shard's")
    ap.add_argument("--again", metavar="VERDICTS", help="run these verdicts again: missed,timeout")
    ap.add_argument("--everything", action="store_true",
                    help="every test file on each mutant, not those that enter it")  # fmt: skip
    ap.add_argument("--list", action="store_true", help="name the chosen mutants and stop")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        return {"run": cmd_run, "report": cmd_report, "verify": cmd_verify}[args.command](args)
    except Stop as e:
        print(f"py_mutants: {e}", file=sys.stderr, flush=True)
        for pid in list(_LIVE):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGKILL)
        return 2


if __name__ == "__main__":
    sys.exit(main())
