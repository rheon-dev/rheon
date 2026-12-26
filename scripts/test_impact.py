"""The test-impact map: which tests run which functions, and the tests a
change can reach.

    python scripts/test_impact.py build-rust   --out DIR [--jobs N] [--shard I/N]
    python scripts/test_impact.py build-python --out DIR [--jobs N] [--shard I/N]
    python scripts/test_impact.py part rust    --out DIR [--shard I/N]
    python scripts/test_impact.py part python  --out DIR [--shard I/N]
    python scripts/test_impact.py merge DIR/part-*.json.gz [--map FILE]
    python scripts/test_impact.py fetch        [--base REF]
    python scripts/test_impact.py show         [--map FILE]

**The map.** For every function of the workspace's Rust and of the Python
package, the tests that ran it, read from the coverage each test leaves:

- every Rust test (cargo-nextest runs each in a process of its own) under
  `cargo llvm-cov`'s instrumentation of the workspace's crates, its counters
  written to a file named after the test (`scripts/test_impact_runner.sh`)
  and read at once with `llvm-profdata show --covered`;
- every Python test's lines of `python/rheon`, under a coverage.py context
  of its own (`scripts/test_impact_plugin.py`);
- the Rust each Python test file runs through the extension, from an
  instrumented `dev-wheel` build, one process a file. A file and not a test,
  since the counters live in the process: per test they would need the
  extension to write and reset them between tests.

A function is its source span at the commit the map was built on; a span
comes from the coverage mapping (`llvm-cov export`) for Rust and from `ast`
for Python. The map is a gzipped JSON file named after its commit,
`.cache/test-impact/maps/<sha>.json.gz` here, and an Actions artifact
`test-impact-map-<sha>` from `.github/workflows/test-impact.yml`, never a
file in the repository.

**A selection** (`select`, which `scripts/quick.py` runs): the lines a diff
changes, carried to the map's commit through `git diff`, then the functions
whose spans hold them, then the tests that ran those functions. A change
outside every function of a file (a struct's fields, a constant, an import)
selects the tests that ran any function of that file. Every test, the whole
suite, for a central path (`CENTRAL`), for a function more than
`EVERYTHING_SHARE` of the tests run, and when the map is older than the base
by more than `STALE_COMMITS` commits that touch the changed files. A layout
or serde change in the crates also selects the state tests (`STATE_TESTS`),
which read every model's frozen bytes.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

#: The map's layout; a map of another is not read.
FORMAT = 1

#: A function more than this share of all the tests ran (an allocator, a
#: solve every fit calls, the bank's row loop) selects every test: a change
#: there reaches so much that the selection would save little, and a map
#: entry that wide is the likeliest to have missed a reader.
EVERYTHING_SHARE = 0.5

#: A map older than the base by more than this many commits that touch the
#: changed files is too stale to carry lines across: every test runs.
STALE_COMMITS = 20

#: Paths whose change selects every test: what every test builds, runs
#: under or is selected by. Each a prefix or an exact path.
CENTRAL = (
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "pyproject.toml",
    "uv.lock",
    ".config/nextest.toml",
    "tests/conftest.py",
    "tests/tiers.py",
    "tests/static_checks.py",
    "tests/cargo_build.py",
    "tests/_site/",
    "scripts/quick.py",
    "scripts/quick.sh",
    "scripts/env.sh",
    "scripts/workers.py",
    "scripts/test_impact.py",
    "scripts/test_impact_runner.sh",
    "scripts/test_impact_plugin.py",
)

#: A crate's manifest and build script are central too (any crate's).
CENTRAL_NAMES = ("Cargo.toml", "build.rs")

#: The tests that read every model's saved bytes: a change to a layout or
#: to what serde writes moves them, wherever the change is.
STATE_TESTS = {
    "rheon-core": ("state_fixtures", "state_encoding", "state_repairs"),
    "rheon-polars": ("state_fixtures", "state_portability", "state_frames", "state_checksum"),
}
STATE_PYTHON = re.compile(r"^tests/test_\w*state\w*\.py$")

#: A changed line that can move what serde writes.
SERDE = re.compile(r"\b(serde|Serialize|Deserialize|SCHEMA_VERSION|ModelState)\b")

#: Where the maps are kept here.
CACHE = REPO / ".cache" / "test-impact"

#: The Actions artifact's name: this and the commit.
ARTIFACT = "test-impact-map-"

#: The repository whose Actions build the map.
MAP_REPO = os.environ.get("RHEON_TEST_IMPACT_REPO", "rheon-dev/rheon")


# --------------------------------------------------------------------- git


def git(*args: str, check: bool = True) -> str:
    res = subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=check
    )
    return res.stdout


def is_ancestor(a: str, b: str) -> bool:
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", a, b], cwd=REPO, capture_output=True
        ).returncode
        == 0
    )


def has_commit(sha: str) -> bool:
    return (
        subprocess.run(
            ["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=REPO, capture_output=True
        ).returncode
        == 0
    )


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)


def hunks(diff: str) -> list[tuple[int, int, int, int]]:
    """`(old_start, old_count, new_start, new_count)` of each hunk of a
    `git diff -U0`."""
    return [
        (int(a), int(b) if b else 1, int(c), int(d) if d else 1)
        for a, b, c, d in _HUNK.findall(diff)
    ]


def changed_ranges(diff: str) -> list[tuple[int, int]]:
    """The old side's changed lines of each hunk, inclusive; a pure insertion
    after line `L` touches `L` and `L + 1`, the lines it sits between."""
    out = []
    for old, n_old, _new, _n_new in hunks(diff):
        out.append((old, old + n_old - 1) if n_old else (old, old + 1))
    return out


def carry(ranges: list[tuple[int, int]], diff: str) -> list[tuple[int, int]]:
    """Carry line ranges on a diff's new side to its old side. A line inside
    a hunk goes to the whole of the hunk's old lines (or the two lines an
    insertion sits between); one outside moves by the lines the hunks before
    it added or removed."""
    hs = hunks(diff)
    out = []
    for a, b in ranges:
        lo, hi = _carry_line(a, hs), _carry_line(b, hs)
        out.append((min(lo[0], hi[0]), max(lo[1], hi[1])))
    return out


def _carry_line(x: int, hs: list[tuple[int, int, int, int]]) -> tuple[int, int]:
    shift = 0
    for old, n_old, new, n_new in hs:
        if n_new and new <= x <= new + n_new - 1:
            return (old, old + n_old - 1) if n_old else (old, old + 1)
        # A side of no lines names the line before it.
        new_next = new + n_new if n_new else new + 1
        old_next = old + n_old if n_old else old + 1
        if x < new_next:
            break
        shift = old_next - new_next
    return (x + shift, x + shift)


# --------------------------------------------------------------------- the map


@dataclass
class Map:
    commit: str
    tests: list[dict]
    #: path -> [(start, end, set id)]
    files: dict[str, list[tuple[int, int, int]]]
    sets: list[list[int]]
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Map:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        if d.get("format") != FORMAT:
            raise ValueError(f"{path}: map format {d.get('format')}, this reads {FORMAT}")
        files = {p: [tuple(fn) for fn in fns] for p, fns in d["files"].items()}
        return cls(d["commit"], d["tests"], files, d["sets"], d.get("meta", {}))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(
                {
                    "format": FORMAT,
                    "commit": self.commit,
                    "tests": self.tests,
                    "files": self.files,
                    "sets": self.sets,
                    "meta": self.meta,
                },
                f,
                separators=(",", ":"),
            )
        tmp.replace(path)

    def ids(self) -> list[str]:
        return [t["id"] for t in self.tests]


def map_from(
    hits: dict[str, set[tuple[str, int, int]]], tests: list[dict], commit: str, meta: dict
) -> Map:
    """A map from each test's functions (`hits`: test id -> spans)."""
    index = {t["id"]: i for i, t in enumerate(tests)}
    by_fn: dict[tuple[str, int, int], list[int]] = defaultdict(list)
    for tid, spans in hits.items():
        for span in spans:
            by_fn[span].append(index[tid])
    sets: list[list[int]] = []
    set_ids: dict[tuple[int, ...], int] = {}
    files: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for (path, start, end), ts in sorted(by_fn.items()):
        key = tuple(sorted(set(ts)))
        if key not in set_ids:
            set_ids[key] = len(sets)
            sets.append(list(key))
        files[path].append((start, end, set_ids[key]))
    return Map(commit, tests, dict(files), sets, meta)


# --------------------------------------------------------------------- finding a map


def _maps_here() -> dict[str, Path]:
    d = CACHE / "maps"
    return {p.name.split(".")[0]: p for p in d.glob("*.json.gz")} if d.is_dir() else {}


def _nearest(shas: list[str], base: str) -> str | None:
    """The sha among `shas` that is an ancestor of `base` with the fewest
    commits between them."""
    best, best_n = None, None
    for sha in shas:
        if not has_commit(sha) or not is_ancestor(sha, base):
            continue
        n = int(git("rev-list", "--count", f"{sha}..{base}").strip() or 0)
        if best_n is None or n < best_n:
            best, best_n = sha, n
    return best


def fetch(base: str, *, quiet: bool = False) -> Path | None:
    """The newest map built on an ancestor of `base`: one kept here, or the
    newest Actions artifact for one (`gh`), downloaded into the cache.
    `None` when neither is reachable."""
    here = _maps_here()
    best = _nearest(list(here), base)
    try:
        res = subprocess.run(
            ["gh", "api", f"repos/{MAP_REPO}/actions/artifacts?per_page=100&name="],
            capture_output=True, text=True, encoding="utf-8", timeout=30, check=False,
        )  # fmt: skip
        listed = json.loads(res.stdout).get("artifacts", []) if res.returncode == 0 else []
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        listed = []
    remote = {
        a["name"].removeprefix(ARTIFACT): a
        for a in listed
        if a.get("name", "").startswith(ARTIFACT) and not a.get("expired")
    }
    nearest = _nearest(list(remote) + ([best] if best else []), base)
    if nearest is None:
        return None
    if nearest in here:
        return here[nearest]
    art = remote[nearest]
    dest = CACHE / "download" / nearest
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    res = subprocess.run(
        ["gh", "run", "download", str(art["workflow_run"]["id"]), "-R", MAP_REPO,
         "-n", art["name"], "-D", str(dest)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip
    got = list(dest.glob("*.json.gz"))
    if res.returncode != 0 or not got:
        if not quiet:
            print(
                f"test_impact: could not download {art['name']}: {res.stderr.strip()}",
                file=sys.stderr,
            )
        return here.get(best) if best else None
    target = CACHE / "maps" / f"{nearest}.json.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    got[0].replace(target)
    shutil.rmtree(dest, ignore_errors=True)
    return target


# --------------------------------------------------------------------- selection


@dataclass
class Impact:
    """What a diff reaches, by the map."""

    #: Test ids selected, each with its reasons.
    tests: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    #: Run every test, and why.
    everything: list[str] = field(default_factory=list)
    #: Rust crates whose state tests run (`STATE_TESTS`).
    state: bool = False
    notes: list[str] = field(default_factory=list)
    map_commit: str | None = None
    stale_commits: int | None = None


def central(path: str) -> bool:
    return any(path == c or (c.endswith("/") and path.startswith(c)) for c in CENTRAL) or (
        path.startswith("crates/") and Path(path).name in CENTRAL_NAMES
    )


def _diff(base: str, path: str, head: str | None = None) -> str:
    """`path`'s changes from `base` to `head`, or to the working tree."""
    ends = [base, head] if head else [base]
    return git("diff", "-U0", "--no-color", "--no-ext-diff", *ends, "--", path, check=False)


def select(
    m: Map, base: str, paths: list[str], *, head: str | None = None, check_stale: bool = True
) -> Impact:
    """The tests the changes since `base` reach by `m`: to `head`, or to the
    working tree (committed or not) when `head` is `None`."""
    out = Impact(map_commit=m.commit)
    n_tests = len(m.tests)
    ids = m.ids()
    for path in paths:
        if central(path):
            out.everything.append(f"{path} is central (test_impact.CENTRAL)")
    source = [p for p in paths if p.endswith((".rs", ".py")) and not central(p)]
    if check_stale and source:
        if not has_commit(m.commit):
            out.everything.append(f"the map's commit {m.commit[:9]} is not in this clone")
        else:
            ahead = git("rev-list", "--count", f"{m.commit}..{base}", "--", *source).strip()
            behind = git("rev-list", "--count", f"{base}..{m.commit}", "--", *source).strip()
            out.stale_commits = int(ahead or 0) + int(behind or 0)
            if out.stale_commits > STALE_COMMITS:
                out.everything.append(
                    f"the map ({m.commit[:9]}) is {out.stale_commits} commits touching these "
                    f"files from the base, over {STALE_COMMITS} (test_impact.STALE_COMMITS)"
                )
    for path in source:
        diff = _diff(base, path, head)
        tracked = bool(git("ls-files", "--", path).strip()) or bool(diff)
        exists_then = bool(git("cat-file", "-t", f"{base}:{path}", check=False).strip())
        if not exists_then:
            out.notes.append(f"{path}: new since the base; no test in the map ran it")
            continue
        ranges = changed_ranges(diff)
        if not ranges:
            continue
        if path.startswith("crates/") and "/src/" in path:
            text = "\n".join(
                ln[1:]
                for ln in diff.splitlines()
                if ln[:1] in "+-" and not ln.startswith(("+++", "---"))
            )
            if SERDE.search(text):
                out.state = True
        if m.commit != base and has_commit(m.commit):
            ranges = carry(
                ranges, git("diff", "-U0", "--no-color", m.commit, base, "--", path, check=False)
            )
        fns = m.files.get(path, [])
        if not fns:
            if tracked:
                out.notes.append(f"{path}: no test in the map ran a function of it")
            continue
        outside = False
        for a, b in ranges:
            inside = [fn for fn in fns if fn[0] <= b and a <= fn[1]]
            if not inside:
                outside = True
            for start, end, sid in inside:
                tests = m.sets[sid]
                if len(tests) > EVERYTHING_SHARE * n_tests:
                    out.everything.append(
                        f"{path}:{start}-{end} is run by {len(tests)} of {n_tests} tests, over "
                        f"{EVERYTHING_SHARE:.0%} (test_impact.EVERYTHING_SHARE)"
                    )
                for t in tests:
                    out.tests[ids[t]].append(f"runs {path}:{start}-{end}")
        if outside:
            if path.startswith("crates/") and "/src/" in path:
                out.state = True
            reached = {t for _s, _e, sid in fns for t in m.sets[sid]}
            for t in reached:
                out.tests[ids[t]].append(f"runs a function of {path}, changed outside any function")
    return out


# --------------------------------------------------------------------- building


def _profdata() -> str:
    """llvm-profdata from rustup's llvm-tools."""
    sysroot = subprocess.run(
        ["rustc", "--print", "sysroot"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout.strip()
    found = list(Path(sysroot).glob("lib/rustlib/*/bin/llvm-profdata*"))
    if not found:
        raise SystemExit("llvm-profdata not found: rustup component add llvm-tools")
    return str(found[0])


def _llvm_cov() -> str:
    return str(Path(_profdata()).with_name(Path(_profdata()).name.replace("profdata", "cov")))


def _cov_env() -> dict[str, str]:
    """`cargo llvm-cov show-env`: the wrapper that instruments the
    workspace's crates and nothing else."""
    out = subprocess.run(
        ["cargo", "llvm-cov", "show-env", "--no-cfg-coverage"],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout  # fmt: skip
    env = {}
    for line in out.splitlines():
        k, sep, v = line.partition("=")
        if sep and re.fullmatch(r"[A-Z_][A-Z0-9_]*", k):
            env[k] = v.strip().strip("'\"")
    env.pop("LLVM_PROFILE_FILE", None)
    return env


def _host() -> str:
    out = subprocess.run(
        ["rustc", "-vV"], capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout
    return re.search(r"^host: (\S+)", out, re.M).group(1)  # type: ignore[union-attr]


def parse_shard(spec: str) -> tuple[int, int]:
    """Parse a 1-based shard spec ``I/N`` into ``(I, N)``."""
    parts = spec.split("/")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise argparse.ArgumentTypeError(f"invalid shard {spec!r}: expected I/N (1-based)")
    i, n = int(parts[0]), int(parts[1])
    if not (1 <= i <= n):
        raise argparse.ArgumentTypeError(f"invalid shard {spec!r}: expected 1 <= I <= N")
    return i, n


def shard_items[T](items: Sequence[T], shard: tuple[int, int] | None) -> list[T]:
    """The elements belonging to ``shard`` (1-based ``(I, N)``), dealt round-robin."""
    if shard is None:
        return list(items)
    i, n = shard
    if not (1 <= i <= n):
        raise ValueError(f"invalid shard {shard!r}: expected 1 <= I <= N")
    return list(items[i - 1 :: n])


def build_rust(
    out: Path, jobs: int, extended: bool = True, shard: tuple[int, int] | None = None
) -> None:
    """Every Rust test once (or shard `I/N`), each one's functions kept under `out/rust`."""
    d = out.resolve() / (f"rust-{shard[0]}" if shard is not None else "rust")
    for sub in ("raw", "hits", "keep"):
        shutil.rmtree(d / sub, ignore_errors=True)
        (d / sub).mkdir(parents=True)
    env = {**os.environ, **_cov_env()}
    env["CARGO_TARGET_DIR"] = str(REPO / "target" / "impact")
    runner = f"CARGO_TARGET_{_host().upper().replace('-', '_')}_RUNNER"
    env[runner] = str(REPO / "scripts" / "test_impact_runner.sh")
    env["TEST_IMPACT_DIR"] = str(d)
    env["TEST_IMPACT_PROFDATA"] = _profdata()
    common = ["--cargo-profile", "test-opt", "--workspace", "--exclude", "rheon-py", "--locked"]
    start = time.time()
    subprocess.run(["cargo", "nextest", "run", *common, "--no-run"], cwd=REPO, env=env, check=True)
    built = time.time()
    listing = subprocess.run(
        ["cargo", "nextest", "list", *common, "--message-format", "json", "--run-ignored", "all"],
        cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout  # fmt: skip
    (d / "list.json").write_text(listing, encoding="utf-8")
    part_args = ["--partition", f"count:{shard[0]}/{shard[1]}"] if shard is not None else []
    res = subprocess.run(
        ["cargo", "nextest", "run", *common, "--no-fail-fast", "--test-threads", str(jobs),
         "--run-ignored", "all" if extended else "default", "--failure-output", "never",
         "--success-output", "never", *part_args],
        cwd=REPO, env=env, check=False,
    )  # fmt: skip
    run_meta: dict[str, object] = {
        "build_secs": built - start,
        "run_secs": time.time() - built,
        "rc": res.returncode,
    }
    if shard is not None:
        run_meta["shard"] = f"{shard[0]}/{shard[1]}"
    (d / "run.json").write_text(json.dumps(run_meta), encoding="utf-8")


def build_python(out: Path, jobs: int, shard: tuple[int, int] | None = None) -> None:
    """Every Python test file (or shard `I/N`) in a process of its own, on an instrumented
    `dev-wheel` build in a venv of its own: each test's lines under its own
    context, each file's Rust in its own counters."""
    out = out.resolve()
    d = out / (f"python-{shard[0]}" if shard is not None else "python")
    shutil.rmtree(d, ignore_errors=True)
    for sub in ("raw", "res", "hits", "keep"):
        (d / sub).mkdir(parents=True)
    venv = out / "venv"
    env = {**os.environ}
    env.pop("VIRTUAL_ENV", None)
    start = time.time()
    if venv.exists() and not (venv / "pyvenv.cfg").exists():
        shutil.rmtree(venv, ignore_errors=True)
    subprocess.run(
        ["uv", "sync", "--frozen", "--no-install-project", "--quiet"],
        cwd=REPO, env={**env, "UV_PROJECT_ENVIRONMENT": str(venv)}, check=True,
    )  # fmt: skip
    py = str(venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    wenv = {**env, **_cov_env(), "CARGO_TARGET_DIR": str(REPO / "target" / "impact-wheel")}
    wheels = out / "wheel"
    shutil.rmtree(wheels, ignore_errors=True)
    maturin = shutil.which("maturin") or str(Path(sys.executable).with_name("maturin"))
    subprocess.run(
        [maturin, "build", "--locked", "--profile", "dev-wheel", "-m", "crates/rheon-py/Cargo.toml",
         "-i", py, "-o", str(wheels)],
        cwd=REPO, env={**wenv, "PYO3_PYTHON": py}, check=True,
    )  # fmt: skip
    subprocess.run(
        ["uv", "pip", "install", "--python", py, "--no-deps", "--reinstall", "--quiet",
         str(next(wheels.glob("*.whl")))],
        cwd=REPO, env=env, check=True,
    )  # fmt: skip
    built = time.time()
    all_files = sorted(f"tests/{p.name}" for p in (REPO / "tests").glob("test_*.py"))
    files = shard_items(all_files, shard)
    profdata = _profdata()

    def one(test: str) -> tuple[str, int, float]:
        name = test.replace("/", "~")
        t0 = time.time()
        fenv = {
            **env,
            "PYTHONPATH": os.pathsep.join(
                [str(REPO / "scripts"), env.get("PYTHONPATH", "")]
            ).rstrip(os.pathsep),
            "LLVM_PROFILE_FILE": str(d / "raw" / f"{name}.%p.profraw"),
            "TEST_IMPACT_PY_OUT": str(d / "res" / name),
            "HYPOTHESIS_PROFILE": "extended",
        }
        r = subprocess.run(
            [py, "-m", "pytest", "-q", "-p", "test_impact_plugin", "-p", "no:cacheprovider",
             "-m", "not soak and not oracle_grid", test],
            cwd=REPO, env=fenv, capture_output=True, text=True, encoding="utf-8", check=False,
        )  # fmt: skip
        (d / "res" / f"{name}.log").write_text(
            r.stdout[-20000:] + r.stderr[-5000:], encoding="utf-8"
        )
        names: set[str] = set()
        for raw in sorted((d / "raw").glob(f"{name}.*.profraw")):
            shown = subprocess.run(
                [profdata, "show", "--covered", str(raw)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            ).stdout
            names.update(ln.strip() for ln in shown.splitlines() if ln.strip())
            bid = _binary_id(profdata, raw)
            if bid == "unknown":
                raw.unlink()
                continue
            keep = d / "keep" / bid
            try:
                keep.mkdir()
                shutil.move(str(raw), keep / raw.name)
            except FileExistsError:
                raw.unlink()
        (d / "hits" / f"{name}.txt").write_text(
            f"# {test}\n" + "".join(f"{n}\n" for n in sorted(names)), encoding="utf-8"
        )
        return test, r.returncode, time.time() - t0

    with cf.ThreadPoolExecutor(jobs) as ex:
        runs = list(ex.map(one, files))
    so = (
        next((venv / "lib").glob("python*/site-packages/rheon/_rheon*"))
        if os.name != "nt"
        else None
    )
    py_meta: dict[str, object] = {
        "build_secs": built - start,
        "run_secs": time.time() - built,
        "files": {t: {"rc": rc, "secs": s} for t, rc, s in runs},
        "extension": str(so) if so else None,
    }
    if shard is not None:
        py_meta["shard"] = f"{shard[0]}/{shard[1]}"
    (d / "run.json").write_text(json.dumps(py_meta), encoding="utf-8")


def _binary_id(profdata: str, raw: Path) -> str:
    """What tells the binary that wrote `raw` from the others: its count of
    functions (a profile carries no build id on macOS)."""
    shown = subprocess.run(
        [profdata, "show", str(raw)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    ).stdout
    m = re.search(r"^Total functions: (\d+)", shown, re.M)
    return f"n{m.group(1)}" if m else "unknown"


def _rust_spans(
    objects: list[str], profiles: list[Path], workdir: Path
) -> dict[str, tuple[str, int, int]]:
    """Each function's source span, by its symbol name, from the coverage
    mapping of `objects`: lines of its own file's code regions, for the
    repository's files only."""
    merged = workdir / "spans.profdata"
    lst = workdir / "profiles.txt"
    if not profiles:
        raise RuntimeError(f"test_impact: no .profraw profiles found under {workdir / 'keep'}")
    lst.write_text("".join(f"{p}\n" for p in profiles), encoding="utf-8")
    res = subprocess.run(
        [_profdata(), "merge", "--failure-mode=all", "-f", str(lst), "-o", str(merged)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip
    if res.returncode != 0:
        raise RuntimeError(
            f"test_impact: llvm-profdata merge failed ({res.returncode}): {res.stderr[-500:]}"
        )
    root = str(REPO) + os.sep
    spans: dict[str, tuple[str, int, int]] = {}
    for obj in objects:
        res = subprocess.run(
            [_llvm_cov(), "export", "-format=text", "-skip-expansions", "-instr-profile",
             str(merged), "-object", obj],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )  # fmt: skip
        if res.returncode != 0 or not res.stdout:
            print(f"test_impact: no export for {obj}: {res.stderr[-300:]}", file=sys.stderr)
            continue
        for fn in json.loads(res.stdout)["data"][0]["functions"]:
            name, files, regions = fn["name"], fn["filenames"], fn["regions"]
            if name in spans or not files or not files[0].startswith(root):
                continue
            own = [r for r in regions if r[5] == 0 and r[7] == 0]
            if not own:
                continue
            rel = files[0][len(root) :].replace(os.sep, "/")
            spans[name] = (rel, min(r[0] for r in own), max(r[2] for r in own))
    return spans


def python_spans(root: Path | None = None) -> dict[str, list[tuple[int, int]]]:
    """Every function and method of the package: `path -> [(first, last)]`,
    the first line its decorators' or its `def`'s."""
    root = root if root is not None else REPO / "python" / "rheon"
    out: dict[str, list[tuple[int, int]]] = {}
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(REPO).as_posix()
        tree = ast.parse(p.read_text(encoding="utf-8"))
        spans = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                spans.append((first, node.end_lineno or node.lineno))
        out[rel] = sorted(spans)
    return out


def _innermost(spans: list[tuple[int, int]], line: int) -> tuple[int, int] | None:
    best = None
    for s in spans:
        if s[0] <= line <= s[1] and (best is None or s[1] - s[0] < best[1] - best[0]):
            best = s
    return best


def _read_hits(path: Path) -> tuple[str, dict[str, str], list[str]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    tid = lines[0][2:]
    info = (
        dict(re.findall(r"(\w+) (\S+)", lines[1][2:]))
        if len(lines) > 1 and lines[1].startswith("# ")
        else {}
    )
    names = [
        ln.strip() for ln in lines[2 if info else 1 :] if ln.strip() and not ln.startswith("#")
    ]
    return tid, info, names


def part(out: Path, kind: str, shard: tuple[int, int] | None = None) -> Path:
    """One half of the map (or one shard of it), from what `build-rust` or
    `build-python` left in `out`: each test and the spans of the functions it
    ran, written to `out/part-<kind>.json.gz` (or `part-<kind>-<i>.json.gz`).
    Spans are read here, beside the binaries."""
    out = out.resolve()
    hits: dict[str, set[tuple[str, int, int]]] = defaultdict(set)
    tests: list[dict] = []
    meta: dict = {}
    t0 = time.time()
    suffix = f"-{shard[0]}" if shard is not None else ""
    rust = out / f"rust{suffix}"
    if kind == "rust":
        listing = json.loads((rust / "list.json").read_text(encoding="utf-8"))
        objects = sorted({b["binary-path"] for b in listing["rust-suites"].values()})
        exe = REPO / "target" / "impact" / "test-opt"
        if exe.is_dir():
            objects += sorted(
                str(p) for p in exe.iterdir() if p.is_file() and os.access(p, os.X_OK)
            )
            objects += sorted(
                str(p)
                for p in (exe / "examples").glob("*")
                if p.is_file() and os.access(p, os.X_OK) and "-" not in p.name
            )
        hit_files = sorted((rust / "hits").glob("*.txt"))
        profiles = sorted((rust / "keep").rglob("*.profraw"))
        spans = _rust_spans(objects, profiles, rust) if (hit_files or profiles) else {}
        unknown = set()
        for f in hit_files:
            tid, info, names = _read_hits(f)
            tid = f"rust:{tid}"
            secs = float(info.get("end", 0)) - float(info.get("start", 0))
            tests.append({"id": tid, "secs": round(secs, 3), "rc": int(info.get("rc", 0))})
            for n in names:
                if n in spans:
                    hits[tid].add(spans[n])
                else:
                    unknown.add(n)
            hits.setdefault(tid, set())
        meta["rust"] = json.loads((rust / "run.json").read_text(encoding="utf-8"))
        meta["rust"]["names_without_span"] = len(unknown)
        meta["rust"]["listed"] = sum(len(b["testcases"]) for b in listing["rust-suites"].values())
    py = out / f"python{suffix}"
    if kind == "python":
        run = json.loads((py / "run.json").read_text(encoding="utf-8"))
        meta["python"] = {k: v for k, v in run.items() if k != "files"}
        ext = run.get("extension")
        profiles = sorted((py / "keep").rglob("*.profraw"))
        spans = _rust_spans([ext], profiles, py) if ext and profiles else {}
        pyspans = python_spans()
        import coverage

        for f in sorted((py / "hits").glob("*.txt")):
            tid, _info, names = _read_hits(f)
            fid = f"pyfile:{tid}"
            tests.append(
                {
                    "id": fid,
                    "secs": round(run["files"][tid]["secs"], 3),
                    "rc": run["files"][tid]["rc"],
                }
            )
            hits[fid] = {spans[n] for n in names if n in spans}
        for res in sorted((py / "res").glob("*.json")):
            results = json.loads(res.read_text(encoding="utf-8"))
            per_test: dict[str, float] = defaultdict(float)
            for nodeid, r in results.items():
                per_test[_unparam(nodeid)] += r["secs"]
            for nid, secs in per_test.items():
                tests.append({"id": f"py:{nid}", "secs": round(secs, 3)})
                hits.setdefault(f"py:{nid}", set())
            data_file = res.with_suffix(".coverage")
            if not data_file.exists():
                continue
            data = coverage.CoverageData(basename=str(data_file))
            data.read()
            for measured in data.measured_files():
                rel = _package_path(measured)
                if rel is None or rel not in pyspans:
                    continue
                for line, contexts in (data.contexts_by_lineno(measured) or {}).items():
                    span = _innermost(pyspans[rel], line)
                    if span is None:
                        continue
                    for ctx in contexts:
                        if ctx and f"py:{ctx}" in hits:
                            hits[f"py:{ctx}"].add((rel, span[0], span[1]))
    meta[f"{kind}_part_secs"] = time.time() - t0
    dest = out / f"part-{kind}{suffix}.json.gz"
    with gzip.open(dest, "wt", encoding="utf-8") as f:
        json.dump(
            {"commit": git("rev-parse", "HEAD").strip(), "tests": tests, "meta": meta,
             "hits": {t: sorted(spans) for t, spans in hits.items()}},
            f, separators=(",", ":"),
        )  # fmt: skip
    return dest


def _merge_meta(meta: dict, incoming: dict) -> None:
    """Fold a part's `meta` into the merged map's `meta`, summing shard timings."""
    for k, v in incoming.items():
        if k in ("rust_part_secs", "python_part_secs") and k in meta:
            meta[k] = float(meta[k]) + float(v)
        elif k in ("rust", "python") and isinstance(meta.get(k), dict) and isinstance(v, dict):
            cur = meta[k]
            for sum_key in ("build_secs", "run_secs", "names_without_span"):
                if sum_key in cur and sum_key in v:
                    cur[sum_key] = cur[sum_key] + v[sum_key]
            for max_key in ("rc", "listed"):
                if max_key in cur and max_key in v:
                    cur[max_key] = max(cur[max_key], v[max_key])
            if "shard" in v:
                shards = cur.setdefault("shards", [cur.pop("shard")] if "shard" in cur else [])
                shards.append(v["shard"])
        else:
            meta[k] = dict(v) if isinstance(v, dict) else v


def merge(parts: list[Path], dest: Path | None) -> Path:
    """The map from its parts, which must share a commit."""
    by_id: dict[str, dict] = {}
    hits: dict[str, set[tuple[str, int, int]]] = defaultdict(set)
    meta: dict = {"built": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "platform": sys.platform}
    commits = set()
    for path in parts:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        commits.add(d["commit"])
        for t in d["tests"]:
            by_id.setdefault(t["id"], t)
        _merge_meta(meta, d["meta"])
        for t, spans in d["hits"].items():
            hits[t].update(tuple(s) for s in spans)  # type: ignore[misc]
    if len(commits) != 1:
        raise SystemExit(f"the parts were built on different commits: {sorted(commits)}")
    (commit,) = commits
    tests = [by_id[tid] for tid in sorted(by_id)]
    m = map_from(hits, tests, commit, meta)
    dest = dest or CACHE / "maps" / f"{commit}.json.gz"
    m.save(dest)
    return dest


def _unparam(nodeid: str) -> str:
    head, sep, last = nodeid.rpartition("::")
    return f"{head}{sep}{last.split('[', 1)[0]}" if sep else nodeid


def _package_path(measured: str) -> str | None:
    """A measured file's path as the repository's (`python/rheon/...`), from
    the installed package's or the checkout's."""
    parts = Path(measured).parts
    if "rheon" not in parts:
        return None
    i = len(parts) - 1 - parts[::-1].index("rheon")
    return "python/" + "/".join(parts[i:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build-rust", "build-python", "part"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, default=REPO / "target" / "impact-run")
        p.add_argument("--jobs", type=int, default=4)
        p.add_argument(
            "--shard",
            type=parse_shard,
            default=None,
            help="run/pack shard I of N (1-based, e.g. 1/4)",
        )
        if name == "part":
            p.add_argument("kind", choices=["rust", "python"])
    m = sub.add_parser("merge")
    m.add_argument("parts", nargs="+", type=Path)
    m.add_argument("--map", type=Path, default=None)
    f = sub.add_parser("fetch")
    f.add_argument("--base", default="HEAD")
    s = sub.add_parser("show")
    s.add_argument("--map", type=Path, default=None)
    args = ap.parse_args()
    if args.cmd == "build-rust":
        build_rust(args.out, args.jobs, shard=args.shard)
    elif args.cmd == "build-python":
        build_python(args.out, args.jobs, shard=args.shard)
    elif args.cmd == "part":
        print(part(args.out, args.kind, shard=args.shard))
    elif args.cmd == "merge":
        print(merge(args.parts, args.map))
    elif args.cmd == "fetch":
        got = fetch(git("rev-parse", args.base).strip())
        print(got or "no map reachable")
        return 0 if got else 1
    elif args.cmd == "show":
        path = args.map or fetch(git("rev-parse", "HEAD").strip())
        if path is None:
            print("no map reachable")
            return 1
        mp = Map.load(path)
        n_fn = sum(len(v) for v in mp.files.values())
        print(json.dumps({"commit": mp.commit, "tests": len(mp.tests), "files": len(mp.files),
                          "functions": n_fn, "sets": len(mp.sets), "bytes": path.stat().st_size,
                          "meta": mp.meta}, indent=1))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
