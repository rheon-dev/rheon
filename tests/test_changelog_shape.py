"""The CHANGELOG's shape: each release section has each kind of heading
once, and no paragraph is a fragment of another entry (a continuation line
after a blank line, cut from an entry copied twice). Both were in
`[Unreleased]` once: a second `### Changed` 800 lines under the first, and
two entries' tails left behind when the entries were rewritten (PLAN 578j,
DOC-2)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

TIER = "essential"
CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"


def sections(text: str) -> dict[str, list[str]]:
    """Each `## ` section's lines, by its heading."""
    out: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("## "):
            current = line
            out[current] = []
        elif current is not None:
            out[current].append(line)
    return out


def repeated_headings(text: str) -> list[str]:
    found = []
    for release, lines in sections(text).items():
        counts = Counter(line for line in lines if line.startswith("### "))
        found += [f"{release}: {h} x{n}" for h, n in counts.items() if n > 1]
    return found


def fragments(text: str) -> list[str]:
    """Lines that continue a list entry's text (indented, starting with a
    lower-case word) right after a blank line: an entry's own second
    paragraph starts a sentence."""
    lines = text.splitlines()
    return [
        f"{i + 1}: {line.strip()[:80]}"
        for i, line in enumerate(lines)
        if i and not lines[i - 1].strip() and re.match(r"  +[a-z]", line)
    ]


def test_the_unreleased_section_has_each_heading_once():
    """The released sections stay as they were published (0.3.0 has two of
    three headings); the section a release will publish has each once."""
    found = repeated_headings(CHANGELOG.read_text(encoding="utf-8"))
    assert not [f for f in found if f.startswith("## [Unreleased]")], found


def test_no_paragraph_is_a_fragment_of_an_entry():
    assert not fragments(CHANGELOG.read_text(encoding="utf-8"))


def test_the_checks_see_what_they_are_meant_to():
    text = "## [1]\n\n### Changed\n\n- an entry\n  goes on.\n\n  goes on.\n\n### Changed\n"
    assert repeated_headings(text) == ["## [1]: ### Changed x2"]
    assert fragments(text) == ["8: goes on."]
    assert not fragments("## [1]\n\n- an entry:\n\n  ```\n  code\n  ```\n")


def _release_notes():
    import importlib.util

    path = CHANGELOG.parent / "scripts" / "release_notes.py"
    spec = importlib.util.spec_from_file_location("release_notes", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_sections_release_notes_fit_what_github_publishes():
    """GitHub cuts a release body at 125,000 characters (1.0.0's notes
    ended mid-sentence at 124,999). Every section, ``[Unreleased]`` with
    them, makes notes within 120,000: the section where it fits, else its
    entries' leads and a link to the whole section."""
    notes = _release_notes()
    text = CHANGELOG.read_text(encoding="utf-8")
    assert "Unreleased" in notes.sections(text)
    assert not notes.problems(text)


def test_a_section_past_the_limit_publishes_its_digest():
    notes = _release_notes()
    entry = "- **`m` moves a field** because " + "x" * 1_000 + ".\n"
    big = (
        "## [9.9.9] — 2099-01-01\n### Fixed\n\n"
        + entry * 130
        + "## [9.9.8] — x\n### Added\n\n"
        + entry
    )
    out = notes.notes(big, "9.9.9", "o/r")
    assert len(out) <= notes.LIMIT and out.count("- **`m` moves a field**") == 130
    assert "https://github.com/o/r/blob/v9.9.9/CHANGELOG.md" in out and "### Fixed" in out
    assert notes.notes(big, "9.9.8") == "### Added\n\n" + entry
    # Leads that pass the limit even as a digest are refused.
    lead = "- **" + "y" * 1_000 + "** z\n"
    assert notes.problems("## [9.9.7] — x\n" + lead * 130)
