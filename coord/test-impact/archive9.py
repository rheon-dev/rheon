"""Move §26's oldest single-line finished entries to PLAN-ARCHIVE-9.md, word for word."""
import re
from pathlib import Path
R = Path("docs/records")
plan = (R / "PLAN.md").read_text(encoding="utf-8")
lines = plan.split("\n")
start = next(i for i, l in enumerate(lines) if l.startswith("## 26."))
end = next(i for i, l in enumerate(lines) if l.startswith("## 27."))
BUDGET = 228_000
moved, size = [], 0
out = list(lines)
first_task = last_task = None
for i in range(start, end):
    l = lines[i]
    m = re.match(r"- \[x\] (\d+[a-z]?)\. \*\*(.+?)\*\*", l)
    if not m or re.search(r"-- \[part \d+\]\(PLAN-ARCHIVE-\d+\.md#task-[0-9a-z-]+\)$", l):
        continue
    nxt = lines[i + 1] if i + 1 < len(lines) else ""
    if nxt.strip() and not nxt.startswith("- [") and not nxt.startswith("<a ") and not nxt.startswith("## "):
        continue  # an entry with continuation lines stays
    entry = f'<a id="task-{m.group(1)}"></a>\n{l}\n'
    if size + len(entry.encode()) + 2 > BUDGET:
        break
    title = m.group(2)
    if len(title) > 110:
        cut = title[:110]
        cut = cut[: cut.rfind(" ")] if " " in cut else cut
        # keep backticks balanced
        if cut.count("`") % 2: cut = cut[: cut.rfind("`")].rstrip()
        title = cut.rstrip(" ,;:") + "…"
    out[i] = f"- [x] {m.group(1)}. **{title}** -- [part 9](PLAN-ARCHIVE-9.md#task-{m.group(1)})"
    moved.append(entry)
    size += len(entry.encode()) + 1
    first_task = first_task or m.group(1); last_task = m.group(1)
head = f'''<!-- kind: record -->
# The plan archive, part 9 of 9

Moved out of `docs/records/PLAN.md` on 2026-12-12 (task 704), text unchanged: the plan
had reached 918 KB of its 920 KB cap. This part holds the full entry of each finished
task moved, in the order they stood in the plan. `docs/records/PLAN.md` keeps one line
per finished task, linking the entry here (`#task-N`).

Earlier text is in [part 8](PLAN-ARCHIVE-8.md).

'''
(R / "PLAN-ARCHIVE-9.md").write_text(head + "\n".join(moved), encoding="utf-8")
(R / "PLAN.md").write_text("\n".join(out), encoding="utf-8")
print(len(moved), size, first_task, last_task)
