"""WRITING's step-5 structure checks (docs/WRITING.md §6), over every
Markdown file git tracks, and the checker's rules pinned on small documents.

Every expectation below is what GitHub's renderer did with the same text
on 2026-09-27 (``POST /markdown``, ``mode=markdown``), not what the checker
says: the anchors it wrote, the cells each row kept, and which blocks it
made a table, a paragraph or code.
"""

from __future__ import annotations

import importlib.util
import posixpath
import re
import sys
from pathlib import Path

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "doc_structure", REPO / "scripts" / "doc_structure.py"
)
assert _spec and _spec.loader
doc_structure = importlib.util.module_from_spec(_spec)
# Registered first: a dataclass looks its module up while it is built.
sys.modules["doc_structure"] = doc_structure
_spec.loader.exec_module(doc_structure)


def test_every_tracked_document_keeps_its_structure():
    names = sorted(f for f in doc_structure.tracked(REPO) if f.endswith(".md"))
    problems, counts = doc_structure.check(REPO, names)
    assert not problems, "\n".join(problems)
    # A check that examined nothing has not passed (WRITING §6's traps).
    for what in (
        "headings",
        "tables",
        "table rows",
        "in-page links",
        "links to other files",
        "anchors in other files",
    ):
        assert counts[what] > 0, (what, counts)
    assert counts["files"] == len(names) > 30


def test_every_document_under_docs_has_a_row_in_the_index():
    """The three portals index `docs/`: `docs/README.md` indexes user-facing
    guides, `docs/contributing/README.md` indexes contributor and internal
    guides, and `docs/records/README.md` indexes frozen historical records.
    Every Markdown file under `docs/` has a row in its portal, every row
    links a file that exists, and the two documentation logs (PHRASING and
    README-ITERATIONS) live in `docs/records/README.md` (review 2026-10-06,
    DB14)."""
    docs = REPO / "docs"
    user_index = (docs / "README.md").read_text(encoding="utf-8")
    contrib_index = (docs / "contributing" / "README.md").read_text(encoding="utf-8")
    record_index = (docs / "records" / "README.md").read_text(encoding="utf-8")

    user_rows = re.findall(r"^\| \[[^\]]+\]\(([^)#]+)\)", user_index, re.M)
    user_guides_section = user_index.split("\n## Guides\n", 1)[1].split("\n## ", 1)[0]
    user_guide_rows = set(re.findall(r"^\| \[[^\]]+\]\(([^)#]+)\)", user_guides_section, re.M))

    contrib_rows = re.findall(r"^\| \[[^\]]+\]\(([^)#]+)\)", contrib_index, re.M)
    contrib_docs_rel = {posixpath.normpath(f"contributing/{r}") for r in contrib_rows}

    record_rows = re.findall(r"^\| \[[^\]]+\]\(([^)#]+)\)", record_index, re.M)
    record_docs_rel = {posixpath.normpath(f"records/{r}") for r in record_rows}

    assert [r for r in user_rows if not (docs / r).exists()] == [], "docs/README.md bad rows"
    assert [r for r in contrib_rows if not (docs / "contributing" / r).exists()] == [], (
        "docs/contributing/README.md bad rows"
    )
    assert [r for r in record_rows if not (docs / "records" / r).exists()] == [], (
        "docs/records/README.md bad rows"
    )

    top_files = {p.relative_to(docs).as_posix() for p in docs.glob("*.md")} - {"README.md"}
    user_sub_files = {
        p.relative_to(docs).as_posix()
        for sub in ("models", "tutorials", "how-to", "explanation")
        for p in (docs / sub).glob("*.md")
    }
    contrib_files = {
        p.relative_to(docs).as_posix()
        for p in (docs / "contributing").glob("*.md")
        if p.name != "README.md"
    }
    record_files = {
        p.relative_to(docs).as_posix()
        for p in (docs / "records").glob("*.md")
        if p.name != "README.md"
    }

    assert len(top_files) > 15 and len(contrib_files) > 5 and len(record_files) > 30
    assert sorted(top_files - (user_guide_rows | contrib_docs_rel)) == [], (
        "top-level docs/*.md missing from docs/README.md and docs/contributing/README.md"
    )
    assert sorted(user_sub_files - user_guide_rows) == [], (
        "user subdirectory docs missing from docs/README.md"
    )
    assert sorted(contrib_files - contrib_docs_rel) == [], (
        "docs/contributing/*.md missing from docs/contributing/README.md"
    )
    assert sorted(record_files - record_docs_rel) == [], (
        "docs/records/*.md missing from docs/records/README.md"
    )

    for log in ("PHRASING.md", "README-ITERATIONS.md"):
        assert re.search(rf"^\| \[{re.escape(log)}\]\({re.escape(log)}\)", record_index, re.M), log
        assert log not in user_guides_section, log


def test_the_pages_the_readme_moved_out_are_guides_to_using_it():
    """The README's model entries, its windows and `po.gbdt`'s section moved
    to pages of their own (README-ITERATIONS, I8: C1 to C3). Each is a guide
    a user reads, so `docs/README.md` lists it among the guides, where a
    record's row would mislead, and the README's map links it. From 2.0 the
    trees' helper is kept out of the public names (rheon's `_gbdt`), so its
    page is a record, filed under docs/records/ and listed among them."""
    index = (REPO / "docs" / "README.md").read_text(encoding="utf-8")
    guides = index.split("\n## Guides\n", 1)[1].split("\n## ", 1)[0]
    records = (REPO / "docs" / "records" / "README.md").read_text(encoding="utf-8")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for page in ("MODELS.md", "WINDOWS.md"):
        assert f"| [{page}]({page}) |" in guides, page
        assert f"](docs/{page}" in readme, page
    assert "| [GBDT.md](GBDT.md) |" in records
    assert "GBDT.md" not in guides


def test_anchors_are_githubs():
    doc = doc_structure.read(
        "# A\n\n# A\n\n# A-1\n\n## A-1\n\n"
        "# `po.spec.ew_ridge(...)` and **bold** — with [a link](x.md)\n\n"
        "# Cost at 10⁴ features × 50² targets, ε ≤ 1\n\n"
        '<a id="kept"></a>\n\n# kept\n',
        "x.md",
    )
    assert doc.anchors == {
        "a",
        "a-1",
        "a-1-1",
        "a-1-2",
        "pospecew_ridge-and-bold--with-a-link",
        "cost-at-10-features--50-targets-ε--1",
        "kept",
    }
    assert doc.headings == 7


def _problems(text: str) -> list[str]:
    return doc_structure.read(text, "x.md").problems


def test_a_row_of_the_wrong_width_is_found():
    found = _problems(
        "| a | b |\n|---|---|\n| 1 | 2 |\n| 1 | 2 | 3 |\n| 1 |\n| wrapped\n| `x | y` | 2 |\n"
    )
    assert found == [
        "x.md:4: a table row of 3 cells under a header of 2: GitHub drops the extra cells",
        "x.md:5: a table row of 1 cell under a header of 2: GitHub pads it with empty cells",
        "x.md:6: a table row of 1 cell under a header of 2: GitHub pads it with empty cells",
        # A pipe splits a cell inside a code span too: GitHub showed "`x",
        # "y`" and dropped the 2.
        "x.md:7: a table row of 3 cells under a header of 2: GitHub drops the extra cells",
    ]


def test_an_escaped_pipe_is_no_cell():
    doc = doc_structure.read("| a | b |\n|---|---|\n| x \\| y | 2 |\n", "x.md")
    assert (doc.problems, doc.tables, doc.rows) == ([], 1, 1)


def test_a_table_github_does_not_render_is_found():
    text = (
        "- item text\n\n      | a | b |\n      |---|---|\n      | 1 | 2 |\n\n"
        "- item text\n\n    | c | d |\n    |---|---|\n    | 1 | 2 |\n\n"
        "| e | f |\n|---|---|---|\n| 1 | 2 |\n"
    )
    doc = doc_structure.read(text, "x.md")
    assert doc.problems == [
        "x.md:3: a table GitHub renders as code: it sits four or more spaces past the "
        "text it belongs to",
        "x.md:13: a table GitHub renders as text: its delimiter row is not its header's width",
    ]
    # The table four spaces into its item is one, and nothing is wrong with it.
    assert (doc.tables, doc.rows) == (1, 1)


def test_code_holds_no_links_and_no_headings():
    doc = doc_structure.read(
        "```\n# not a heading\n[x](#nowhere)\n```\n\n`[y](#nowhere)`\n\n    [z](#nowhere)\n",
        "x.md",
    )
    assert (doc.headings, doc.links, doc.problems) == (0, [], [])


def test_links_land_on_headings_in_this_file_and_others(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "a.md").write_text(
        "# Top\n\n"
        "[ok](#top) [gone](#nowhere) [self]() [anchor](#kept) [page](#)\n\n"
        '<a id="kept"></a>\n\n'
        "[there](docs/b.md#there) [missing](docs/b.md#gone) [moved](docs/c.md)\n"
        "[encoded](docs/b.md#%CE%B5-in-a-heading) [dir](docs) [site](https://example.com/#x)\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "b.md").write_text(
        "# There\n\n# ε in a heading\n\n[back](../a.md#top) [up](../../a.md)\n", encoding="utf-8"
    )
    known = {"a.md", "docs/b.md", "docs", "."}
    problems, counts = doc_structure.check(tmp_path, ["a.md", "docs/b.md"], known=known)
    assert problems == [
        "a.md:3: #nowhere is no heading of this file",
        "a.md:7: #gone is no heading of docs/b.md",
        "a.md:7: docs/c.md names no file git tracks",
        "docs/b.md:5: ../../a.md names no file git tracks",
    ]
    assert counts["in-page links"] == 5
    assert counts["anchors in other files"] == 4


def _guides(group: str) -> list[str]:
    """The guides `docs/README.md` lists under one bold group of its table."""
    index = (REPO / "docs" / "README.md").read_text(encoding="utf-8")
    rows = index.split("\n## Guides\n", 1)[1].split("\n## ", 1)[0]
    part = rows.split(f"| **{group}** | |", 1)[1].split("| **", 1)[0]
    return re.findall(r"^\| \[[^\]]+\]\(([^)#]+)\)", part, re.M)


def test_every_guide_is_listed_under_its_kind():
    """`docs/README.md` groups the guides by WRITING §9's kinds, so a page
    sits under the group its declared kind names: each tutorial under
    *Tutorials*, each how-to under a *How-tos* group, each reference page
    under *Reference* and each explanation under *Explanations*. A page
    that declares its kind on its first line is placed by it."""
    index = (REPO / "docs" / "README.md").read_text(encoding="utf-8")
    rows = index.split("\n## Guides\n", 1)[1].split("\n## ", 1)[0]
    groups = re.findall(r"^\| \*\*([^*]+)\*\* \| \|$", rows, re.M)
    kind_of_group = {
        "Tutorials": "tutorial",
        "Reference": "reference",
        "Explanations": "explanation",
    }
    problems = []
    for group in groups:
        want = "how-to" if group.startswith("How-tos") else kind_of_group.get(group)
        for guide in _guides(group):
            first = (REPO / "docs" / guide).read_text(encoding="utf-8").splitlines()[0]
            declared = re.fullmatch(r"<!-- kind: ([\w-]+) -->", first)
            if declared and want and declared.group(1) != want:
                problems.append(f"{guide} declares {declared.group(1)} but sits under {group}")
    assert any(g.startswith("How-tos") for g in groups), groups
    assert not problems, "\n".join(problems)
