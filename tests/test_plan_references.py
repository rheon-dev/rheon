"""Every citation of the plan resolves, and the records keep to a final state.

``docs/records/PLAN.md`` keeps the design, the open tasks and the decisions in
force, and ``docs/records/PLAN-INDEX.md`` one line for each finished task.
Citations all over the repository name a task by number ("task 143") or a
section ("PLAN §18 D1"), so this module holds that a cited task has a line in
one of the two, and that a cited section has a heading or a row in the plan's
table of closed sections. It also holds that a finished task leaves the plan,
that the two files' links work, and that no archive, review or log returns to
``docs/records/``.

A task cited as ``task N`` resolves to the plan's line for task ``N`` (or for
``Na``, a lettered step of it); a range ``task N-M`` and ``tasks N and M``
resolve each end. Comma lists are not read: a number after a comma is as often
a date or a count as a task.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

TIER = "essential"

REPO = Path(__file__).resolve().parent.parent
PLAN = REPO / "docs" / "records" / "PLAN.md"
RECORDS = REPO / "docs" / "records"
PLAN_INDEX = RECORDS / "PLAN-INDEX.md"

#: The most the plan or its index may hold, under the 250,000-byte source cap:
#: a plan past it is holding finished work or discussion.
PLAN_CAP = 240_000

TEXT = re.compile(r"\.(rs|py|md|toml|sh|yml|yaml|txt)$")
TASK_LINE = re.compile(r"^- \[[ x]\] (\d+)[a-z]?[. ]", re.M)
CITED_TASK = re.compile(r"\b[Tt]asks? (\d+[a-z]?(?:(?:,? and |\s*[–-]\s*)\d+[a-z]?)*)")
CITED_SECTION = re.compile(r"PLAN(?:\.md`?)? §(\d+[a-z]?)")
HEADING = re.compile(r"^## (\d+[a-z]?)\.", re.M)
#: A row of the plan's closed sections: "| §14 | ..." or "| §19–§23 | ...".
CLOSED = re.compile(r"^\| §(\d+[a-z]?)(?:–§(\d+))? \|", re.M)
#: The files that held discussion, finished text and measurement logs.
DISCUSSION = re.compile(r"ARCHIVE|^REVIEW\b|\bLOGS?\b|ITERATIONS|PROGRESS|OUTCOMES", re.I)


def sections(plan: str) -> set[str]:
    """Every section number the plan resolves: a heading or a closed row."""
    found = set(HEADING.findall(plan))
    table = plan.split("\n## Closed sections\n", 1)[1]
    for first, last in CLOSED.findall(table):
        found |= {str(n) for n in range(int(first), int(last) + 1)} if last else {first}
    return found


def cited_files() -> list[tuple[str, str]]:
    """Every tracked text file that may cite the plan, but the plan and its index."""
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout.splitlines()
    files = []
    for name in tracked:
        if not TEXT.search(name) or name in (
            "docs/records/PLAN.md",
            "docs/records/PLAN-INDEX.md",
        ):
            continue
        path = REPO / name
        if path.is_file():
            files.append((name, path.read_text(encoding="utf-8", errors="replace")))
    return files


def test_every_cited_task_has_a_line_in_the_plan():
    tasks = set(TASK_LINE.findall(PLAN.read_text(encoding="utf-8"))) | set(
        TASK_LINE.findall(PLAN_INDEX.read_text(encoding="utf-8"))
    )
    assert len(tasks) > 300, "the plan lost its task lines"
    missing = {}
    for name, text in cited_files():
        for m in CITED_TASK.finditer(text):
            for n in re.findall(r"\d+", m.group(1)):
                if n not in tasks:
                    missing.setdefault(n, name)
    assert not missing, (
        "tasks cited but absent from docs/records/PLAN.md or PLAN-INDEX.md "
        f"(number: first file): {missing}"
    )


def test_every_cited_plan_section_resolves():
    held = sections(PLAN.read_text(encoding="utf-8"))
    assert {"1", "11", "11a", "18", "26"} <= held
    missing = {}
    for name, text in cited_files():
        for m in CITED_SECTION.finditer(text):
            if m.group(1) not in held:
                missing.setdefault(m.group(1), name)
    assert not missing, (
        f"sections cited but absent from docs/records/PLAN.md (section: first file): {missing}"
    )


def test_a_section_the_plan_does_not_hold_is_missed():
    plan = "## 3. Open\n\n## Closed sections\n\n| §11d | a |\n| §19–§21 | b |\n"
    assert sections(plan) == {"3", "11d", "19", "20", "21"}


def test_a_finished_task_leaves_the_plan_for_one_line_in_the_index():
    plan = PLAN.read_text(encoding="utf-8")
    index = PLAN_INDEX.read_text(encoding="utf-8")
    assert re.findall(r"^- \[x\].*", plan, re.M) == [], (
        "a finished task leaves PLAN.md as one line in PLAN-INDEX.md"
    )
    task = re.compile(r"^- \[([ x])\] (\d+[a-z]?)\. ", re.M)
    open_tasks = {n for _, n in task.findall(plan)}
    assert open_tasks, "the plan lost its open tasks"
    finished = task.findall(index)
    assert {mark for mark, _ in finished} == {"x"}
    both = open_tasks & {n for _, n in finished}
    assert not both, f"tasks both open and finished: {sorted(both)}"
    for line in index.split("\n## ", 1)[1].splitlines()[1:]:
        assert not line or line.startswith(("- [x] ", "## ", "### ")), (
            f"PLAN-INDEX.md holds one line a task: {line[:100]}"
        )


def test_the_plan_and_its_index_are_records_under_the_cap_whose_links_work():
    for path in (PLAN, PLAN_INDEX):
        text = path.read_text(encoding="utf-8")
        assert path.stat().st_size < PLAN_CAP, path.name
        assert text.startswith("<!-- kind: record -->\n"), path.name
        for link in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text):
            if "://" not in link:
                assert (path.parent / link).exists(), (path.name, link)


def test_no_archive_review_or_log_returns_to_the_records():
    """The user, 2026-12-22: no long histories of discussion, only the final
    design. A review or a log in progress lives in ``.claude/coord/``."""
    for name in ("PLAN-ARCHIVE-1", "REVIEW-2026-09-12", "PERFORMANCE-LOG", "README-ITERATIONS"):
        assert DISCUSSION.search(name), name
    names = [p.relative_to(RECORDS).as_posix() for p in RECORDS.rglob("*") if p.is_file()]
    assert len(names) > 30
    assert [n for n in names if DISCUSSION.search(Path(n).stem)] == []
