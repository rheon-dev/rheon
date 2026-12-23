"""Start a shard's own tests first: the mutated modules' unit tests.

    python3 scripts/mutants_order.py listed.txt [--config .config/nextest.toml]

A mutant's run ends at its first failing test, and in 86% of the caught
mutants measured that test was a unit test of the mutated file's own module.
So this reads a shard's listing (`cargo mutants --list` with the shard's
arguments, one mutant a line) and appends two overrides to the `mutants`
profile of the checkout's nextest configuration, before cargo-mutants copies
the tree:

- the unit tests of the listing's modules (`crates/rheon-core/src/glm/cfg.rs`
  is module `glm` of `rheon-core`) at priority 100;
- every other test at 0, which stops `profile.default`'s priorities, set for
  runs that go to their end, from starting its slow tests first.

nextest takes a setting from the first override that matches a test, so the
overrides the file already holds, which start the slow tests last, keep
theirs. A priority changes the order of a run and never which tests it has.

It refuses a line it cannot read rather than leave a module out, and a
configuration it has already written to.

Standard library only, so a CI job runs it with the runner's own Python.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / ".config" / "nextest.toml"
#: cargo-mutants colours a listing when CARGO_TERM_COLOR is `always`.
ANSI = re.compile(r"\x1b\[[0-9;]*m")
#: `crates/rheon-core/src/glm/cfg.rs:188:25: replace + with - in ...`
MUTANT = re.compile(r"crates/([\w-]+)/src/(\S+?)\.rs:\d+:\d+: ")
#: The line that marks a configuration this script has written to.
MARK = "# Appended by scripts/mutants_order.py for this shard alone."


def modules(listing: str) -> dict[str, set[str]]:
    """Each crate's top-level modules that the listing mutates. A mutant of
    the crate root (`lib.rs`) belongs to no module."""
    found: dict[str, set[str]] = {}
    for raw in listing.splitlines():
        line = ANSI.sub("", raw).strip()
        if not line:
            continue
        m = MUTANT.match(line)
        if m is None:
            raise ValueError(f"not a mutant of a crate's source: {line!r}")
        module = m.group(2).split("/")[0]
        if module not in ("lib", "main"):
            found.setdefault(m.group(1), set()).add(module)
    return found


def overrides(found: dict[str, set[str]]) -> str:
    """The TOML to append. A crate's unit tests are the binary of its name,
    each test's name beginning with its module's path."""
    text = f"\n{MARK}\n"
    if found:
        own = " | ".join(
            f"(binary_id(={crate}) & test(/^({'|'.join(sorted(found[crate]))})::/))"
            for crate in sorted(found)
        )
        text += f"[[profile.mutants.overrides]]\nfilter = '{own}'\npriority = 100\n\n"
    return text + "[[profile.mutants.overrides]]\nfilter = 'all()'\npriority = 0\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("listing", type=Path, help="the shard's `cargo mutants --list` output")
    ap.add_argument("--config", type=Path, default=CONFIG, help="the nextest configuration")
    args = ap.parse_args()
    config = args.config.read_text(encoding="utf-8")
    if MARK in config:
        print(f"{args.config} already holds a shard's overrides", file=sys.stderr)
        return 1
    found = modules(args.listing.read_text(encoding="utf-8"))
    config = config.rstrip("\n") + "\n" + overrides(found)
    tomllib.loads(config)
    args.config.write_text(config, encoding="utf-8")
    for crate in sorted(found):
        print(f"first, {crate}: {', '.join(sorted(found[crate]))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
