"""X1-10: every [Unreleased] CHANGELOG entry at 3d174eac1 that ends with `Moves:`, its section,
and whether its text names a rule-5 exception. Run from the repo root:
  git show 3d174eac1:CHANGELOG.md | python3 .claude/coord/584/X1-evidence/changelog_moves.py"""
import re, sys
lines = sys.stdin.read().split("\n")
start = next(i for i, l in enumerate(lines) if l.startswith("## [Unreleased]"))
end = next(i for i, l in enumerate(lines) if l.startswith("## [2.0.0]"))
sec = None; entries = []; cur = None
for n, line in enumerate(lines[start:end], start + 1):
    if line.startswith("### "):
        sec = line[4:]; continue
    if line.startswith("- **"):
        if cur: entries.append(cur)
        cur = [sec, n, line]
    elif cur is not None:
        cur.append(line)
if cur: entries.append(cur)
moved = []
for e in entries:
    body = "\n".join(e[2:])
    m = re.search(r"Moves:\s*(.*?)(?:\n\n|\Z)", body, re.S)
    if m:
        moved.append((e[0], e[1], "exception" in body, re.sub(r"\s+", " ", body[:110]), re.sub(r"\s+", " ", m.group(1))[:150]))
print(len(entries), "entries;", len(moved), "with Moves:;", sum(1 for m in moved if m[2]), "of them name an exception")
for sec, n, exc, title, moves in moved:
    print(f"{n:5d} [{sec}] exception={'yes' if exc else 'no '} | {title} || {moves}")
