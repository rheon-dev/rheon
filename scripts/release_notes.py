"""A release's notes, within what GitHub publishes.

GitHub cuts a release's body at 125,000 characters: 1.0.0's notes ended
mid-sentence at 124,999, and the wheel-size table that follows the notes was
the first thing lost. A section of the CHANGELOG is a
release's notes when it fits in ``LIMIT`` (125,000 less room for the
wheel-size table and the title line). A longer section's notes are its
digest: each entry's bold lead under its heading, and a link to the whole
section in ``CHANGELOG.md`` at the tag. The tag's own annotation, which has
no such limit, keeps the whole section.

``check`` holds every section, ``[Unreleased]`` with them, to notes within
``LIMIT``, so the limit shows on the push that passes it, not on the
release day; ``tests/test_changelog_shape.py`` runs it, and
``release_version.py --publish`` refuses a version whose notes do not fit.

    python3 scripts/release_notes.py VERSION [--repo OWNER/NAME]   # the notes, to stdout
    python3 scripts/release_notes.py VERSION --wheels WHEEL...     # and each wheel's sizes
    python3 scripts/release_notes.py --check                       # every section fits

``--wheels`` ends the notes with a table of the wheels' exact sizes, the one
place a release states them.

Standard library only: the release job runs it with no project environment.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CHANGELOG = REPO / "CHANGELOG.md"
#: GitHub's limit on a release body is 125,000 characters; the wheel-size
#: table (about 2,000) and the title line come after or before the notes.
LIMIT = 120_000
DEFAULT_REPO = "rheon-dev/rheon"

_SECTION = re.compile(r"^## \[([^\]]+)\][^\n]*\n", re.M)
_LEAD = re.compile(r"^- \*\*(.+?)\*\*", re.M | re.S)


def sections(text: str) -> dict[str, str]:
    """Each ``## [name]`` section's body, by its name."""
    found = list(_SECTION.finditer(text))
    return {
        m.group(1): text[m.end() : found[i + 1].start() if i + 1 < len(found) else len(text)]
        for i, m in enumerate(found)
    }


def digest(body: str, version: str, repo: str) -> str:
    """Each entry's bold lead under its ``###`` heading, and the link to the
    whole section at the tag."""
    out: list[str] = []
    for part in re.split(r"(?m)^(?=### )", body):
        heading = part.splitlines()[0] if part.startswith("### ") else ""
        leads = [" ".join(m.group(1).split()) for m in _LEAD.finditer(part)]
        if not leads:
            continue
        if heading:
            out += ["", heading, ""]
        out += [f"- **{lead}**" for lead in leads]
    link = f"https://github.com/{repo}/blob/v{version}/CHANGELOG.md"
    head = (
        f"This release's notes are {len(body):,} characters, more than a GitHub release "
        f"shows; each entry's lead is below, and the whole section is in [CHANGELOG.md]({link})."
    )
    return head + "\n" + "\n".join(out).rstrip() + "\n"


def notes(text: str, version: str, repo: str = DEFAULT_REPO) -> str:
    """The notes of ``version``'s section: the section where it fits, its
    digest where it does not."""
    body = sections(text).get(version)
    if body is None:
        raise KeyError(f"CHANGELOG.md has no `## [{version}]` section")
    body = body.strip("\n") + "\n"
    return body if len(body) <= LIMIT else digest(body, version, repo)


def wheel_sizes(wheels: list[Path]) -> str:
    """Each wheel's exact sizes as a Markdown table: its file's bytes, and
    the sum of its members' unpacked bytes, which is what it installs."""
    lines = [
        "### Wheel sizes",
        "",
        "Each wheel's download, and what it installs (the sum of its files, unpacked).",
        "",
        "| wheel | download | installed |",
        "|---|---|---|",
    ]
    for path in sorted(wheels, key=lambda p: p.name):
        with zipfile.ZipFile(path) as z:
            installed = sum(info.file_size for info in z.infolist())
        download = path.stat().st_size
        lines.append(
            f"| `{path.name}` | {download:,} bytes ({download / 10**6:.1f} MB) "
            f"| {installed:,} bytes ({installed / 10**6:.1f} MB) |"
        )
    return "\n".join(lines) + "\n"


def problems(text: str) -> list[str]:
    """Every section whose notes, digest and all, pass ``LIMIT``."""
    out = []
    for name in sections(text):
        size = len(notes(text, name))
        if size > LIMIT:
            out.append(
                f"CHANGELOG.md's [{name}] makes notes of {size:,} characters even as a "
                f"digest of its entries' leads, past the {LIMIT:,} a release can publish: "
                "shorten the leads"
            )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("version", nargs="?")
    ap.add_argument("--check", action="store_true", help="every section's notes fit")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO))
    ap.add_argument(
        "--wheels", type=Path, nargs="+", default=[], help="end with these wheels' exact sizes"
    )
    args = ap.parse_args(argv)
    text = CHANGELOG.read_text(encoding="utf-8")
    if args.check:
        bad = problems(text)
        for b in bad:
            print(f"error: {b}", file=sys.stderr)
        return 1 if bad else 0
    if not args.version:
        ap.error("a VERSION or --check")
    try:
        sys.stdout.write(notes(text, args.version, args.repo))
    except KeyError as e:
        print(f"error: {e.args[0]}", file=sys.stderr)
        return 1
    if args.wheels:
        sys.stdout.write("\n" + wheel_sizes(args.wheels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
