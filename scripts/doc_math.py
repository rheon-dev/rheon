r"""Does the math in the Markdown docs reach GitHub's renderer intact?

Usage: uv run python scripts/doc_math.py [FILE.md ...]

With no files, every Markdown file git tracks outside ``docs/records/`` and
the CHANGELOG. GitHub renders math in two steps. It renders the Markdown to
HTML, which drops a backslash before punctuation (`\{` becomes `{`, `\,`
becomes `,`, a mid-line `\\` becomes `\`), pairs `*` and `_` into
emphasis, and reads `<y>` as a tag. It then searches each text node of that
HTML for `$...$` and gives what it finds to MathJax, whose macro list is
restricted. A formula that fails either step shows as literal `$` text, as a
different formula (a dropped brace or space), or as a red error.

Each check is a failure that GitHub showed on 2026-12-16, on the rendered
pages at github.com (whose MathJax reports the errors) and through
``POST /markdown`` (``mode=gfm``, which marks each formula it found):

1. No `$$`. A `$$` block is a paragraph to Markdown, so each of the escapes
   above is dropped inside it, and an aligned block loses its braces and
   its spacing. Display math is a ```math fence, whose text reaches MathJax
   as written.
2. A formula reaches MathJax as written. One that does not (an escape,
   emphasis or a tag in it was read) is written `$` + code span + `$`,
   which keeps every character.
3. A `$...$` opens after the start of a text node, a space or `(` and
   before a character that is not a space; it closes before a character
   that is not a letter, digit or `_` and is not the character before the
   closing `$` (`$f(x)$)` is not math). A `$` that is not math, or that is
   inside `*emphasis*` or link text, stays a literal `$`. `$` + code span +
   `$` has none of these rules, except in link text.
4. GitHub's MathJax refuses `\operatorname` (write
   `\mathop{\mathrm{name}}\nolimits`, the macro's own expansion) and `_`,
   `^` and `#` inside `\text{...}` and `\texttt{...}` (write `\_`, `\^{}`
   and `\#`; Markdown drops the backslash in a `$...$`, so the formula is
   written `$` + code span + `$`).
5. A table row ends a cell at every `|`, math included, and `\|` becomes
   `|` (a norm becomes an absolute value), so a formula in a table has
   neither: write `\lvert`, `\rvert`, `\Vert` or `\mid`.

Prints each problem as ``path:line: what``, then what was examined, since a
check that examined nothing has not passed. Exits 1 on any problem.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.token import Token

REPO = Path(__file__).resolve().parents[1]
PARSER = MarkdownIt("commonmark", {"html": True}).enable("table")

# Not checked: the records (history, kept as written) and the CHANGELOG
# (each entry is history; GitHub shows it as it was written).
SKIPPED = ("docs/records/", "CHANGELOG.md")

TEXT_ARGUMENT = re.compile(r"\\(?:text|texttt|textbf|textit|textrm|textsf|mbox|hbox)\s*\{")
FOLLOWER = re.compile(r"[A-Za-z0-9_]")
UNESCAPED_DOLLAR = re.compile(r"(?<!\\)\$")
CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)", re.S)


@dataclass
class Report:
    """What one file or one run found and how much it looked at."""

    problems: list[str] = field(default_factory=list)
    plain: int = 0  # $...$ formulas GitHub recognised
    spans: int = 0  # $`...`$ formulas
    fences: int = 0  # ```math fences
    rows: int = 0  # table rows holding math

    def add(self, other: Report) -> None:
        self.problems += other.problems
        self.plain += other.plain
        self.spans += other.spans
        self.fences += other.fences
        self.rows += other.rows


def scan(s: str) -> tuple[list[tuple[int, int]], list[int]]:
    """GitHub's search of one text node for ``$...$``: the ``(start, end)``
    of each formula (the dollar signs included) and the index of each ``$``
    left over. A ``$`` opens a formula after the start, a space or ``(`` and
    before a character that is not a space; the next ``$`` closes it if the
    character after it is not a letter, digit or ``_`` and is not the one
    before it (so ``$f(x)$)`` is not math, and ``$x $ `` is not either); if
    that ``$`` does not close it, nothing does and the search goes on from
    the next ``$``."""
    spans: list[tuple[int, int]] = []
    p = s.find("$")
    while p != -1:
        opens = (p == 0 or s[p - 1].isspace() or s[p - 1] == "(") and (
            p + 1 < len(s) and not s[p + 1].isspace()
        )
        q = s.find("$", p + 1) if opens else -1
        if q > p + 1 and not (
            q + 1 < len(s) and (s[q + 1] == s[q - 1] or FOLLOWER.match(s[q + 1]))
        ):
            spans.append((p, q + 1))
            p = s.find("$", q + 1)
        else:
            p = s.find("$", p + 1)
    inside = {i for a, b in spans for i in (a, b - 1)}
    strays = [i for i, c in enumerate(s) if c == "$" and i not in inside]
    return spans, strays


def text_mode_problem(tex: str) -> str | None:
    """The first ``_``, ``^`` or ``#`` inside a ``\\text``-like argument that
    MathJax refuses there, or None."""
    for m in TEXT_ARGUMENT.finditer(tex):
        depth, i = 1, m.end()
        while i < len(tex) and depth:
            c = tex[i]
            if c == "\\":
                i += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c in "_^#" and depth:
                return f"`{c}` inside {m.group(0).strip('{ ')}"
            i += 1
    return None


def tex_problem(tex: str) -> str | None:
    """What GitHub's MathJax refuses in ``tex``, or None."""
    if "\\operatorname" in tex:
        return (
            "`\\operatorname` is refused by GitHub's MathJax: write "
            "`\\mathop{\\mathrm{name}}\\nolimits`"
        )
    bad = text_mode_problem(tex)
    if bad:
        return (
            f"{bad} is refused in text mode: write `\\_`, `\\^{{}}` or `\\#` in a "
            "$`...`$ or math fence"
        )
    return None


def runs(inline: Token) -> list[tuple[str, str, frozenset[str]]]:
    """An inline token's children as GitHub's text nodes and code spans, each
    with the elements around it that matter: ``em`` and ``link``."""
    out: list[tuple[str, str, frozenset[str]]] = []
    stack: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            out.append(("text", "".join(buf), frozenset(stack)))
            buf.clear()

    for child in inline.children or []:
        t = child.type
        if t in ("text", "text_special"):
            buf.append(child.content)
        elif t == "softbreak":
            buf.append("\n")
        else:
            flush()
            if t == "code_inline":
                out.append(("code", child.content, frozenset(stack)))
            elif t in ("em_open", "link_open"):
                stack.append(t.split("_")[0])
            elif t in ("em_close", "link_close"):
                stack.pop()
    flush()
    return out


def check_inline(inline: Token, line: int, rel: str, rep: Report) -> None:
    raw = inline.content
    seq = runs(inline)
    # `$` + code span + `$`: the code span is the formula, whole.
    consumed: set[tuple[int, str]] = set()  # (run index, "head" | "tail")
    for k in range(len(seq) - 2):
        a, b, c = seq[k], seq[k + 1], seq[k + 2]
        if (
            a[0] == "text"
            and a[1].endswith("$")
            and b[0] == "code"
            and c[0] == "text"
            and c[1].startswith("$")
            and not (a[1].endswith("$$") or c[1].startswith("$$"))
        ):
            consumed.add((k, "tail"))
            consumed.add((k + 2, "head"))
            tex = b[1].strip() if b[1].strip() else b[1]
            rep.spans += 1
            where = f"{rel}:{line}"
            if "link" in b[2]:
                rep.problems.append(f"{where}: $`{tex}`$ in link text reaches MathJax broken")
            elif (msg := tex_problem(tex)) is not None:
                rep.problems.append(f"{where}: $`{tex[:60]}`$: {msg}")
    for k, (kind, content, ctx) in enumerate(seq):
        if kind != "text":
            continue
        s = content
        if (k, "tail") in consumed:
            s = s[:-1]
        if (k, "head") in consumed:
            s = s[1:]
        if "$$" in s:
            rep.problems.append(
                f"{rel}:{line}: `$$` display math: GitHub eats the backslash escapes in it "
                "(`\\{`, `\\,`, `\\;`, `\\!`, a `\\\\` before a space); write a ```math fence"
            )
            continue
        spans, strays = scan(s)
        blocked = bool(ctx & {"em", "link"})
        for a, b in spans:
            tex = s[a + 1 : b - 1]
            if blocked:
                strays += [a, b - 1]
                continue
            rep.plain += 1
            if tex not in raw:
                rep.problems.append(
                    f"{rel}:{line}: ${tex[:60]}$ reaches MathJax changed by Markdown "
                    "(an escape, emphasis or tag in it was read): write $`...`$"
                )
            elif (msg := tex_problem(tex)) is not None:
                rep.problems.append(f"{rel}:{line}: ${tex[:60]}$: {msg}")
        # A `\$` the author wrote for a dollar sign is a `$` left over by design.
        if strays and UNESCAPED_DOLLAR.search(CODE_SPAN.sub("", raw)):
            i = min(strays)
            near = s[max(0, i - 25) : i + 35].replace("\n", " ")
            rep.problems.append(
                f"{rel}:{line}: a `$` that opens no math, near `{near}`: write $`...`$ (GitHub "
                "opens math only after a space or `(`, never inside emphasis or link text, and "
                "closes it only before a character that is not a letter, digit or `_`)"
            )


def table_problems(lines: list[str], start: int, end: int, rel: str, rep: Report) -> None:
    """A row's cells end at every unescaped ``|``, math included."""
    for n in range(start, end):
        row = lines[n]
        dollars = [m.start() for m in re.finditer(r"(?<!\\)\$", row)]
        if len(dollars) < 2:
            continue
        held = False
        for a, b in zip(dollars[0::2], dollars[1::2], strict=False):
            seg = row[a:b]
            if "|" in seg:
                held = True
                rep.problems.append(
                    f"{rel}:{n + 1}: a `|` inside math in a table row ends the cell there "
                    f"(`\\|` becomes `|`): write \\lvert, \\rvert, \\Vert or \\mid in `{seg[:50]}`"
                )
        rep.rows += 0 if held else 1


def check_text(text: str, rel: str) -> Report:
    rep = Report()
    lines = text.splitlines()
    for tok in PARSER.parse(text):
        line = (tok.map[0] + 1) if tok.map else 0
        if tok.type == "fence" and tok.info.strip().split(" ")[:1] == ["math"]:
            rep.fences += 1
            if (msg := tex_problem(tok.content)) is not None:
                rep.problems.append(f"{rel}:{line}: ```math fence: {msg}")
        elif tok.type == "inline":
            check_inline(tok, line, rel, rep)
        elif tok.type == "table_open" and tok.map:
            table_problems(lines, tok.map[0], tok.map[1], rel, rep)
    return rep


def tracked_markdown(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "*.md"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    return sorted(f for f in out.split("\0") if f and not any(f.startswith(s) for s in SKIPPED))


def check(root: Path, names: list[str]) -> Report:
    rep = Report()
    for name in names:
        rep.add(check_text((root / name).read_text(encoding="utf-8"), name))
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    names = args.files or tracked_markdown(REPO)
    rep = check(REPO, names)
    for p in rep.problems:
        print(p)
    print(
        f"{len(names)} files: {rep.plain} $...$, {rep.spans} $`...`$, "
        f"{rep.fences} math fences, {rep.rows} table rows with math; "
        f"{len(rep.problems)} problems"
    )
    return 1 if rep.problems else 0


if __name__ == "__main__":
    sys.exit(main())
