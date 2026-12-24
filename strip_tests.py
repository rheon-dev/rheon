#!/usr/bin/env python3
# Call: python3 strip_tests.py DEST 'KEEP_REGEX' (from anywhere), then: cargo mutants --dir DEST ... --cargo-arg=--lib
# Keeps: each `#[cfg(test)] mod` whose path (e.g. multinomial::tests) matches KEEP_REGEX or ALWAYS; the rest get cfg(any()).
"""Make a private copy of the tree for faster mutation runs of `rheon-core`.

Not for merging, and nothing here changes the tree it is run from.

The copy holds the tracked files. In it, the test modules that the run's filter
never runs are compiled out, line numbers kept, so `--in-diff` still finds its
lines, and `rheon-testkit` leaves `rheon-core`'s dev-dependencies (no unit test
in `src/` uses it, and building it builds the library a second time). A build
per mutant took 10 s here instead of 45 s, for the same 47 tests.

KEEP_REGEX must cover every module whose tests the filter after `--` selects.
Check it: `cargo test -p rheon-core --lib -- --list FILTER` must list the same
tests in the copy as in the tree. Examples:

    '^multinomial(::|$)|^ewclass::naive_bayes_tests'            (-- multinomial)
    '^glm(::|$)|^ordinal::tests|^clock_span::atomic_tests'      (-- glm)

A build error naming a missing module means non-test code reads a switch in it:
add its path to ALWAYS.
"""

import pathlib
import re
import shutil
import subprocess
import sys

# The test oracles, and the test-only modules that non-test code reads under
# `cfg(test)` (switches, counters, the test pool).
ALWAYS = r"^oracle(::|$)|(^|::)(switches|test_pool|held)$|^hmm::tests_(584|shape|stabilized|factor)$|^special::gamma::costs$|^(ewcov|sandwich)::rounding$"


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: strip_tests.py DEST KEEP_REGEX")
    root = pathlib.Path(__file__).resolve().parent
    dest = pathlib.Path(sys.argv[1]).resolve()
    if dest.exists() and any(dest.iterdir()):
        sys.exit(f"{dest} is not empty")
    keep = re.compile(f"{sys.argv[2]}|{ALWAYS}")

    listed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True
    ).stdout
    for name in filter(None, listed.decode().split("\0")):
        source = root / name
        if not source.is_file():
            continue
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    src = dest / "crates/rheon-core/src"
    off = kept = 0
    for path in sorted(src.rglob("*.rs")):
        parts = list(path.relative_to(src).with_suffix("").parts)
        if parts[-1] in ("lib", "mod"):
            parts = parts[:-1]
        lines = path.read_text().split("\n")
        changed = False
        for i, line in enumerate(lines):
            if line.strip() != "#[cfg(test)]":
                continue
            j = i + 1
            while j < len(lines) and lines[j].lstrip().startswith(("#[", "//")):
                j += 1
            found = re.match(r"\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)", lines[j])
            if not found:
                continue
            if keep.search("::".join([*parts, found.group(1)])):
                kept += 1
                continue
            lines[i] = line.replace("#[cfg(test)]", "#[cfg(any())]")
            off += 1
            changed = True
        if changed:
            path.write_text("\n".join(lines))

    manifest = dest / "crates/rheon-core/Cargo.toml"
    text = manifest.read_text()
    dep = "\nrheon-testkit.workspace = true\n"
    if dep not in text:
        sys.exit("rheon-core's Cargo.toml has no rheon-testkit dev-dependency line")
    manifest.write_text(text.replace(dep, "\n# rheon-testkit.workspace = true\n"))
    print(f"{dest}: {off} test modules compiled out, {kept} kept")


if __name__ == "__main__":
    main()
