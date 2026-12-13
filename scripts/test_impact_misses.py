"""The failed tests a selection did not choose: the measure of whether
`scripts/quick.sh`'s selection can stand in for the full suite.

    uv run python scripts/test_impact_misses.py --run 12345678901
    uv run python scripts/test_impact_misses.py --junit report.xml --head <sha>

Reads the failures of a CI run (`gh run view --log-failed`: pytest's
`FAILED`/`ERROR` lines and nextest's `FAIL` lines) or of a JUnit report (a
local `pytest --junitxml` or `cargo nextest`'s), and the selections that
`scripts/quick.py` logged for the same commit
(`.claude/coord/test-impact/selections.jsonl`; `--head` picks the commit,
which a run's own defaults to). A failure is chosen when its crate or test
binary ran whole, its file ran whole, the test itself was selected, or the
selection ran everything. Prints each failure that was not; exits 1 when
there is one, 2 when no selection was logged for the commit.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quick  # noqa: E402

#: pytest's summary lines and nextest's failure lines, in a CI log.
PYTEST_FAILED = re.compile(r"\b(?:FAILED|ERROR) (tests/[\w/.-]+\.py(?:::[^\s]+)?)")
NEXTEST_FAILED = re.compile(
    r"\b(?:FAIL|SIGSEGV|SIGABRT|TIMEOUT|ABORT) \[[^\]]*\](?: \([^)]*\))? "
    r"([\w-]+(?:::[\w/.-]+)?) (\S+)"
)


def unparametrized(nodeid: str) -> str:
    head, sep, last = nodeid.rpartition("::")
    return f"{head}{sep}{last.split('[', 1)[0]}" if sep else nodeid


def from_log(text: str) -> set[str]:
    """Failed test ids in a CI log: `py:<node id>` and `rust:<binary> <name>`."""
    out = {f"py:{m.group(1)}" for m in PYTEST_FAILED.finditer(text)}
    out |= {f"rust:{m.group(1)} {m.group(2)}" for m in NEXTEST_FAILED.finditer(text)}
    return out


def from_junit(path: Path) -> set[str]:
    """Failed test ids in a JUnit report: pytest's (`classname` a dotted
    module and class) or nextest's (a suite a test binary)."""
    out = set()
    root = ET.parse(path).getroot()
    for suite in root.iter("testsuite"):
        for case in suite.iter("testcase"):
            if not any(c.tag in ("failure", "error") for c in case):
                continue
            cls, name = case.get("classname") or "", case.get("name") or ""
            if cls.startswith("tests."):
                parts = cls.split(".")
                mod = "/".join(parts[:2]) + ".py"
                out.add("py:" + "::".join([mod, *parts[2:], name]))
            else:
                out.add(f"rust:{suite.get('name') or cls} {name}")
    return out


def chosen(test: str, sel: dict) -> bool:
    """Whether the logged selection `sel` ran `test`."""
    if sel.get("everything"):
        return True
    kind, _, rest = test.partition(":")
    if kind == "rust":
        binary, _, name = rest.partition(" ")
        crate, _, target = binary.partition("::")
        return (
            crate in sel.get("crates", [])
            or f"{crate}::{target}" in sel.get("targets", [])
            or name in sel.get("rust_tests", {}).get(binary, [])
        )
    path = rest.split("::")[0]
    return (
        path in sel.get("py_files", [])
        or path in sel.get("static", [])
        or unparametrized(rest) in sel.get("py_nodes", [])
    )


def selections(log: Path, head: str) -> list[dict]:
    if not log.exists():
        return []
    out = []
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("head", "").removesuffix("+dirty").startswith(head):
            out.append(entry)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", help="a GitHub Actions run id; its failed jobs' logs are read")
    ap.add_argument("--repo", default="rheon-dev/rheon")
    ap.add_argument("--junit", type=Path, action="append", default=[], help="a JUnit report")
    ap.add_argument("--head", help="the commit whose selections to read; a run's own by default")
    ap.add_argument("--log", type=Path, help="the selections log; quick.py's by default")
    args = ap.parse_args()
    failed: set[str] = set()
    head = args.head
    if args.run:
        view = subprocess.run(
            ["gh", "run", "view", args.run, "-R", args.repo, "--json", "headSha"],
            capture_output=True, text=True, encoding="utf-8", check=True,
        )  # fmt: skip
        head = head or json.loads(view.stdout)["headSha"]
        logs = subprocess.run(
            ["gh", "run", "view", args.run, "-R", args.repo, "--log-failed"],
            capture_output=True, text=True, encoding="utf-8", check=False,
        ).stdout  # fmt: skip
        failed |= from_log(logs)
    for junit in args.junit:
        failed |= from_junit(junit)
    if not head:
        ap.error("--head is needed with --junit")
    sels = selections(args.log or quick.log_path(), head)
    if not sels:
        print(f"no selection was logged for {head[:9]}")
        return 2
    missed = sorted(t for t in failed if not any(chosen(t, s) for s in sels))
    print(
        f"{len(failed)} failed; {len(sels)} selections logged for {head[:9]}; {len(missed)} missed"
    )
    for t in missed:
        print(f"missed: {t}")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
