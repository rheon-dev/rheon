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


def api_surface_symbols(text: str) -> set[str]:
    """Every public keyword, spec constructor, ``ModelBank`` method/parameter,
    frame-namespace method and helper function recorded in ``api_surface.txt``."""
    out: set[str] = set()
    sec: str | None = None
    cur: str | None = None
    for line in text.splitlines():
        if line.startswith("["):
            sec = line.split("]", 1)[0][1:]
            cur = None
            continue
        if sec == "common parameters":
            m = re.match(r"^  ([a-z_][a-z0-9_]*)", line)
            if m:
                out.add(m.group(1))
        elif sec == "spec constructors":
            m = re.match(r"^  ([a-z_][a-z0-9_]*):$", line)
            if m:
                cur = m.group(1)
                out.add(cur)
            elif cur:
                m2 = re.match(r"^    ([a-z_][a-z0-9_]*)", line)
                if m2 and m2.group(1) not in ("name", "targets", "features", "common"):
                    out.add(m2.group(1))
        elif sec == "ModelBank":
            m = re.match(r"^  ([a-z][a-z0-9_]*)\((.*)\)", line)
            if m:
                out.add(m.group(1))
                for p in re.findall(r"(?:^|, |\*, )([a-z_][a-z0-9_]*)(?::| =|,|$)", m.group(2)):
                    if p != "self":
                        out.add(p)
        elif sec == "frame namespaces":
            m = re.match(r"^  (?:Lazy|Data)Frame\.rheon\.([a-z_][a-z0-9_]*)\(", line)
            if m:
                out.add(m.group(1))
        elif sec == "helper modules":
            m = re.match(r"^  ([a-z_][a-z0-9_]*):", line)
            if m:
                cur = m.group(1)
            elif cur:
                m2 = re.match(r"^    ([a-z_][a-z0-9_]*)\(", line)
                if m2:
                    out.add(m2.group(1))
    return out


def unnamed_new_keywords(old_surface: str, new_surface: str, changelog_section: str) -> list[str]:
    """New public keywords or functions in ``new_surface`` absent from
    ``old_surface`` that are not mentioned in ``changelog_section``."""
    added = sorted(api_surface_symbols(new_surface) - api_surface_symbols(old_surface))
    return [sym for sym in added if not re.search(rf"\b{re.escape(sym)}\b", changelog_section)]


def _git_show(ref_path: str) -> str | None:
    import subprocess

    res = subprocess.run(
        ["git", "show", ref_path],
        cwd=CHANGELOG.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    return res.stdout if res.returncode == 0 else None


def test_every_new_public_keyword_since_the_last_release_is_in_the_changelog():
    """Review 584, X4-5: every public keyword, builder, method or helper added
    to ``tests/api_surface.txt`` since the last release tag must be named in
    the CHANGELOG section above it."""
    # Self-test on synthetic surfaces: an unnamed new keyword fails.
    old = "[common parameters]\n  half_life = None\n[spec constructors]\n  m:\n    name\n"
    new = old + "    fancy_knob = 1\n"
    assert unnamed_new_keywords(old, new, "### Added\n- unrelated entry\n") == ["fancy_knob"]
    assert unnamed_new_keywords(old, new, "### Added\n- added `fancy_knob` option\n") == []

    # Check both the 2.0.0 -> 2.1.0 release and 2.1.0 -> working tree when tags
    # are present (shallow clones without tags skip the git-tag comparison).
    text = CHANGELOG.read_text(encoding="utf-8")
    surface_now = (CHANGELOG.parent / "tests" / "api_surface.txt").read_text(encoding="utf-8")
    surface_210 = _git_show("v2.1.0:tests/api_surface.txt")
    if surface_210 is not None:
        unreleased = text.split("## [Unreleased]", 1)[1].split("## [2.1.0]", 1)[0]
        missing = unnamed_new_keywords(surface_210, surface_now, unreleased)
        assert not missing, f"new public keywords since v2.1.0 missing from [Unreleased]: {missing}"
    surface_200 = _git_show("v2.0.0:tests/api_surface.txt")
    if surface_200 is not None and surface_210 is not None:
        sec_210 = text.split("## [2.1.0]", 1)[1].split("## [2.0.0]", 1)[0]
        missing_210 = unnamed_new_keywords(surface_200, surface_210, sec_210)
        assert not missing_210, f"new public keywords in v2.1.0 missing from [2.1.0]: {missing_210}"
