"""Which changed lines the mutation passes still owe a test, file by file.

    python3 scripts/mutants_ledger.py plan --out pass [--base COMMIT]
    python3 scripts/mutants_ledger.py select --out pass --listing listed.txt --most 1440
    python3 scripts/mutants_ledger.py record --out pass --verdict verdict.json --run N

The passes over `main` (mutants.yml) test the lines changed since they were
last tested. Two refs on the remote say since when:

- `refs/mutants/tested`: a commit whose every line has been through a pass;
- `refs/mutants/ledger`: a commit holding one file, `ledger.json`, with
  `files`, a later commit for each source file that is ahead of it, and
  `attempted`, the last pass that took a file and left it outstanding.

`plan` writes the diff of each file from its own commit to HEAD, one after
the other, into `changed.diff`, for cargo-mutants to list. `select` reads that
listing and keeps whole files, up to `--most` mutants, so one pass is bounded;
what it leaves is outstanding. `record` advances each file whose mutants were
all tested and none survived or timed out, and when no file is outstanding
moves `refs/mutants/tested` to HEAD and empties the ledger. It alone writes.

What keeps a line from going untested:

- A file is advanced only on the report's verdict that names it. A file the
  verdict does not name, or one with any mutant untested, stays.
- A diff is of contents, so a base needs no ancestry to be right; still, a
  file's commit that HEAD does not descend from, that is gone, or that is not
  ahead of `refs/mutants/tested` is passed over for `refs/mutants/tested`.
- A renamed file is compared with the file it was at `refs/mutants/tested`,
  as git pairs them, and is a new file, all of it to test, where git does not
  pair them. A deleted file has no line to test, and its entry is dropped.
- A ref that cannot be read is an error, never "nothing tested yet": a guess
  at a later base would drop the lines before it in silence.
- Both refs move in one atomic push, each only from the value read. Where
  another pass has written meanwhile, only the files' own advances are merged
  into what it wrote, and `refs/mutants/tested` is left alone.

With `--base` (a pull request, or a dispatch that names a commit) there is one
base for every file and no ledger; nothing is left out and nothing recorded.

Standard library only, so a CI job runs it with the runner's own Python.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mutants_report

TESTED = "refs/mutants/tested"
LEDGER = "refs/mutants/ledger"
#: The sources the pass mutates (CHANGED_SCOPE in mutants.yml).
SCOPE = ("crates/rheon-core/src", "crates/rheon-polars/src")
EMPTY: dict[str, dict] = {"files": {}, "attempted": {}}


class LedgerError(Exception):
    """The refs or the repository are not in a state to plan or record from."""


def git(*args: str, stdin: str | None = None) -> str:
    """Git's output. Bytes both ways: Windows' text pipes end a line in CR LF,
    and `mktree` takes the CR into the file's name."""
    sent = None if stdin is None else stdin.encode()
    done = subprocess.run(["git", *args], input=sent, capture_output=True, check=False)
    if done.returncode:
        raise LedgerError(f"git {' '.join(args)}: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout.decode()


def _is(*args: str) -> bool:
    """A git question whose answer is its exit status."""
    return subprocess.run(["git", *args], capture_output=True, check=False).returncode == 0


def is_ancestor(old: str, new: str) -> bool:
    return _is("merge-base", "--is-ancestor", old, new)


def diff(*args: str) -> str:
    """A diff in the form cargo-mutants reads, whatever the user's git says."""
    return git(
        *("-c", "core.quotePath=false", "-c", "diff.noprefix=false"),
        *("-c", "diff.mnemonicPrefix=false", "diff", "--no-ext-diff", "--no-color"),
        *args,
    )


def remote_ref(remote: str, ref: str) -> str:
    """The ref's object on the remote, fetched; empty where it has none."""
    line = git("ls-remote", remote, ref).split()
    if not line:
        return ""
    git("fetch", "--quiet", "--no-tags", remote, ref)
    return line[0]


def read_ledger(commit: str) -> dict:
    if not commit:
        return {"files": {}, "attempted": {}}
    data = json.loads(git("show", f"{commit}:ledger.json"))
    return {"files": dict(data["files"]), "attempted": dict(data["attempted"])}


def changed_files(base: str, head: str) -> dict[str, str]:
    """Each source file that is not at `head` what it was at `base`, and its
    path at `base` (itself, unless git pairs it with one that is gone)."""
    fields = diff("--name-status", "-M", "-z", base, head, "--", *SCOPE).split("\0")
    found, i = {}, 0
    while i < len(fields) and fields[i]:
        status = fields[i][0]
        if status in "RC":  # C: a second file git pairs with the one that is gone
            found[fields[i + 2]] = fields[i + 1]
            i += 3
            continue
        if status != "D":
            found[fields[i + 1]] = fields[i + 1]
        i += 2
    return found


def base_of(path: str, ledger: dict, tested: str, head: str) -> str:
    """The commit through which this file's lines have been tested."""
    own = ledger["files"].get(path)
    if (
        own
        and _is("cat-file", "-e", f"{own}^{{commit}}")
        and is_ancestor(own, head)
        and is_ancestor(tested, own)
    ):
        return own
    return tested


def plan(remote: str, base: str | None) -> tuple[dict, dict[str, str]]:
    """The pass over HEAD, and each of its files' diff."""
    head = git("rev-parse", "HEAD").strip()
    if base:
        if not _is("cat-file", "-e", f"{base}^{{commit}}"):
            raise LedgerError(f"the base {base} is not a commit of this repository")
        tested, ledger_ref, ledger = base, "", read_ledger("")
    else:
        tested = remote_ref(remote, TESTED)
        if not tested:
            raise LedgerError(
                f"{remote} has no {TESTED}: set it to the last commit whose lines were all tested"
            )
        ledger_ref = remote_ref(remote, LEDGER)
        ledger = read_ledger(ledger_ref)
    files, diffs = {}, {}
    was = changed_files(tested, head)
    for path in sorted(set(was) | set(ledger["files"])):
        if not _is("cat-file", "-e", f"{head}:{path}"):
            continue  # deleted since: no line of it is left to test
        own = base_of(path, ledger, tested, head)
        old = was.get(path, path) if own == tested else path
        files[path] = {"base": own}
        diffs[path] = diff("-M", own, head, "--", *sorted({old, path}))
    return {
        "head": head,
        "single_base": bool(base),
        "tested": tested,
        "ledger": ledger_ref,
        "attempted": ledger["attempted"],
        "files": files,
    }, diffs


def select(planned: dict, listed: list[str], most: int | None) -> list[str]:
    """The files this pass takes, whole, given the listing over all of them;
    each file's count of mutants goes into the plan. At least one is taken
    where any has a mutant, however many it has.

    First the files no pass has taken, then those longest without one, and
    last those a pass took at this very commit: so a file that keeps a
    survivor never holds up the others."""
    counts = Counter(mutants_report.file_of(name) for name in listed)
    unknown = sorted(set(counts) - set(planned["files"]))
    if unknown:
        raise LedgerError(f"the listing names files outside the plan: {', '.join(unknown)}")
    attempted = planned["attempted"]

    def turn(path: str) -> tuple:
        last = attempted.get(path, {})
        return (last.get("head") == planned["head"], last.get("run", 0), path)

    taken: list[str] = []
    total = 0
    for path in sorted(counts, key=turn):
        if most is None or not taken or total + counts[path] <= most:
            taken.append(path)
            total += counts[path]
    for path, entry in planned["files"].items():
        entry["mutants"] = counts[path]
        entry["taken"] = path in taken
    return sorted(taken)


def advance(planned: dict, verdict: dict, run: int) -> tuple[dict, list[str]]:
    """The ledger after the pass, and the files still outstanding."""
    head = planned["head"]
    ledger: dict[str, dict] = {"files": {}, "attempted": {}}
    outstanding = []
    for path, entry in planned["files"].items():
        judged = verdict["files"].get(path)
        if entry["mutants"] == 0:
            done = True  # changed lines, none of them mutable
        else:
            done = bool(
                entry["taken"]
                and judged
                and judged["done"]
                and judged["mutants"] == entry["mutants"]
            )
        if done:
            ledger["files"][path] = head
            continue
        outstanding.append(path)
        if entry["base"] != planned["tested"]:
            ledger["files"][path] = entry["base"]
        if entry["taken"]:
            judged = judged or {}
            ledger["attempted"][path] = {
                "head": head,
                "run": run,
                "failed": judged.get("failed", 0),
                "untested": judged.get("untested", entry["mutants"]),
            }
        elif path in planned["attempted"]:
            ledger["attempted"][path] = planned["attempted"][path]
    return ledger, outstanding


def merged(ours: dict, theirs: dict, head: str) -> dict:
    """Another pass's ledger with this pass's advances, each only forward."""
    files, attempted = dict(theirs["files"]), dict(theirs["attempted"])
    for path, commit in ours["files"].items():
        if commit == head and (path not in files or is_ancestor(files[path], head)):
            files[path] = head
            attempted.pop(path, None)
    return {"files": files, "attempted": attempted}


def _commit(ledger: dict, parent: str) -> str:
    """A commit holding the ledger, after the one it follows."""
    text = json.dumps(ledger, indent=1, sort_keys=True) + "\n"
    blob = git("hash-object", "-w", "--stdin", stdin=text).strip()
    tree = git("mktree", stdin=f"100644 blob {blob}\tledger.json\n").strip()
    parents = ["-p", parent] if parent else []
    who = ["-c", "user.name=mutants.yml", "-c", "user.email=mutants@localhost"]
    return git(*who, "commit-tree", tree, *parents, "-m", "The mutation passes' ledger").strip()


def record(planned: dict, verdict: dict, run: int, remote: str) -> tuple[list[str], bool]:
    """Write the pass's result. The files still outstanding, and whether some
    of them have not been taken at this commit and this pass worked, so that
    another pass over it has something new to do."""
    if planned["single_base"]:
        raise LedgerError("a pass from one named base records nothing")
    head = planned["head"]
    ledger, outstanding = advance(planned, verdict, run)
    for _ in range(5):
        tested, at = remote_ref(remote, TESTED), remote_ref(remote, LEDGER)
        raced = (tested, at) != (planned["tested"], planned["ledger"])
        if raced and tested and is_ancestor(head, tested):
            print(f"{TESTED} is at {tested}, which already covers {head}: nothing to record")
            return [], False
        if raced:
            print("another pass wrote meanwhile: this one's advances are merged into its ledger")
            write = merged(ledger, read_ledger(at), head)
        else:
            write = ledger if outstanding else EMPTY
        new = _commit(write, at)
        push = ["push", "--atomic", f"--force-with-lease={LEDGER}:{at}", remote, f"{new}:{LEDGER}"]
        if not raced and not outstanding:
            push[2:2] = [f"--force-with-lease={TESTED}:{tested}"]
            push.append(f"{head}:{TESTED}")
        try:
            git(*push)
        except LedgerError as e:
            print(f"the push was refused, reading the refs again: {e}")
            continue
        if raced:
            return outstanding, False  # the pass that wrote goes on from here
        # A pass that tested no file through was broken by something the next
        # would meet too.
        through = any(
            entry["taken"] and verdict["files"].get(path, {}).get("untested") == 0
            for path, entry in planned["files"].items()
        )
        fresh = any(ledger["attempted"].get(p, {}).get("head") != head for p in outstanding)
        return outstanding, through and fresh
    raise LedgerError("the refs could not be written: nothing is recorded")


def summary(planned: dict, ledger: dict, outstanding: list[str], again: bool) -> str:
    """The backlog, in Markdown."""
    files = planned["files"]
    if not outstanding:
        return f"## Nothing outstanding\n\n`{TESTED}` is at {planned['head']}.\n"
    n = sum(files[p]["mutants"] for p in outstanding)
    lines = [
        f"## Outstanding: {n} mutants in {len(outstanding)} files",
        "",
        "Another pass over this commit takes the files none has taken yet."
        if again
        else "No further pass starts by itself: the next push's pass takes these again.",
        "",
        "| file | mutants | the last pass that took it |",
        "|---|---|---|",
    ]
    for p in sorted(outstanding, key=lambda p: (p not in ledger["attempted"], p)):
        a = ledger["attempted"].get(p)
        what = (
            f"run {a['run']} at {a['head'][:9]}: {a['failed']} survived or timed out, "
            f"{a['untested']} untested"
            if a
            else "none yet"
        )
        lines.append(f"| {p} | {files[p]['mutants']} | {what} |")
    return "\n".join(lines) + "\n"


def output(name: str, value: object) -> None:
    """A step's output, or a line for a person where there is no workflow."""
    print(f"{name}={value}")
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["plan", "select", "record"])
    ap.add_argument("--out", type=Path, required=True, help="the pass's directory")
    ap.add_argument("--remote", default="origin")
    ap.add_argument("--base", help="plan: one base for every file, and no ledger")
    ap.add_argument("--listing", type=Path, help="select: the listing over the plan's diff")
    ap.add_argument("--most", type=int, help="select: the most mutants a pass takes")
    ap.add_argument("--verdict", type=Path, help="record: what the report says of each file")
    ap.add_argument("--run", type=int, help="record: the workflow run's number")
    args = ap.parse_args()
    out: Path = args.out
    try:
        if args.step == "plan":
            planned, diffs = plan(args.remote, args.base)
            out.mkdir(parents=True, exist_ok=True)
            (out / "diffs.json").write_text(json.dumps(diffs), encoding="utf-8")
            (out / "changed.diff").write_text("".join(diffs.values()), encoding="utf-8")
            print(f"{len(diffs)} source files differ from where they were last tested")
        else:
            planned = json.loads((out / "plan.json").read_text(encoding="utf-8"))
        if args.step == "select":
            listed = mutants_report.names(args.listing)
            taken = set(select(planned, listed, None if planned["single_base"] else args.most))
            diffs = json.loads((out / "diffs.json").read_text(encoding="utf-8"))
            text = "".join(d for path, d in diffs.items() if path in taken)
            (out / "changed.diff").write_text(text, encoding="utf-8")
            expected = [name for name in listed if mutants_report.file_of(name) in taken]
            (out / "expected.txt").write_text(
                "".join(f"{name}\n" for name in expected), encoding="utf-8"
            )
            print(f"{len(expected)} of {len(listed)} mutants, in {len(taken)} files, this pass")
        if args.step == "record":
            verdict = json.loads(args.verdict.read_text(encoding="utf-8"))
            outstanding, again = record(planned, verdict, args.run, args.remote)
            text = summary(planned, advance(planned, verdict, args.run)[0], outstanding, again)
            print(text)
            if path := os.environ.get("GITHUB_STEP_SUMMARY"):
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(text)
            output("again", str(again).lower())
            output("outstanding", len(outstanding))
        else:
            (out / "plan.json").write_text(json.dumps(planned, indent=1) + "\n", encoding="utf-8")
    except LedgerError as e:
        print(f"::error::{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
