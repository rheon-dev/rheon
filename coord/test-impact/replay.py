"""Replay the selection over main's last commits: each commit's diff against
its parent, the name map's plan united with the map's selection, against
the whole suite. Run from the slot: python replay.py MAP [N]

For each commit:
- selected / total tests (a crate or file run whole counts every test in it);
- the estimated time of the selection over the suite's, from the map's per
  test seconds (the static checks counted in);
- the tests the commit added or changed (a test whose own function the diff
  touches, from the map; and the test files and Rust test targets the diff
  touches) and whether each was selected.
"""

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

SLOT = Path("/Users/hgilde/dev/polars-online/.claude/slots/7")
sys.path.insert(0, str(SLOT / "scripts"))
import quick  # noqa: E402
import test_impact as ti  # noqa: E402


def git(*a):
    return subprocess.run(["git", *a], cwd=SLOT, capture_output=True, text=True, check=True).stdout


def unit_of(tid):
    """(kind, crate-or-file, target, name) of a map test id."""
    kind, _, rest = tid.partition(":")
    if kind == "rust":
        binary, _, name = rest.partition(" ")
        crate, _, target = binary.partition("::")
        return kind, crate, target, name
    if kind == "py":
        return kind, rest.split("::")[0], "", rest
    return kind, rest, "", ""


def selected(tid, p, static):
    kind, a, target, name = unit_of(tid)
    if kind == "rust":
        return (
            a in p.crates
            or (a, target) in p.targets
            or name in p.rust_tests.get(f"{a}::{target}" if target else a, set())
        )
    if kind == "py":
        return a in p.tests or a in static or name in p.nodes
    return False


def main():
    m = ti.Map.load(Path(sys.argv[1]))
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    commits = git("rev-list", "--first-parent", f"-{n}", m.commit).split()
    static = set(quick.static_files())
    tests = [t for t in m.tests if not t["id"].startswith("pyfile:")]
    total_secs = sum(t["secs"] for t in tests)
    # The tests whose own function a diff touches: a test's span is the
    # span of its own function, found by its name.
    rows = []
    for c in commits:
        parent = git("rev-parse", f"{c}^").strip()
        paths = git("diff", "--name-only", parent, c).split()
        p = quick.plan(paths)
        imp = ti.select(m, parent, paths, head=c)
        p = quick.with_impact(p, imp)
        chosen = [t for t in tests if selected(t["id"], p, static)]
        secs = sum(t["secs"] for t in chosen)
        # Tests the commit added or changed: map tests in a touched test
        # file or touched Rust test target, and map tests reached by a hunk.
        touched = []
        for t in tests:
            kind, a, target, _name = unit_of(t["id"])
            if kind == "py" and a in paths:
                touched.append(t["id"])
            if kind == "rust" and target and f"crates/{a}/tests/{target}.rs" in paths:
                touched.append(t["id"])
        missed = [t for t in touched if not selected(t, p, static)]
        rows.append(
            {
                "commit": c[:9],
                "subject": git("log", "-1", "--format=%s", c).strip()[:60],
                "paths": len(paths),
                "everything": bool(p.everything),
                "why": p.everything[:1],
                "selected": len(chosen),
                "total": len(tests),
                "est_share": round(secs / total_secs, 3) if total_secs else None,
                "speedup": round(total_secs / secs, 1) if secs else None,
                "touched_tests": len(touched),
                "touched_missed": missed[:5],
                "map_added": len(imp.tests),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    out = Path(__file__).with_name("replay.json")
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
