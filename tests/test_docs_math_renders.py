"""The math in the Markdown docs reaches GitHub's renderer intact
(``scripts/doc_math.py``), over every Markdown file git tracks outside the
records and the CHANGELOG, and the checker's rules pinned on small documents.

Every expectation below is what GitHub did with the same text on 2026-12-16,
read from ``POST /markdown`` (``mode=gfm``, which wraps each formula it
found in a ``math-renderer`` element holding the text MathJax is given) and
from the rendered pages on github.com (whose MathJax reports an error in
place of a formula): which formulas it found, what text each held, and which
macros it refused. The tests are offline; a case here is a check that the
script's reading of GitHub still agrees with what was recorded.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("doc_math", REPO / "scripts" / "doc_math.py")
assert _spec and _spec.loader
doc_math = importlib.util.module_from_spec(_spec)
# Registered first: a dataclass looks its module up while it is built.
sys.modules["doc_math"] = doc_math
_spec.loader.exec_module(doc_math)


def problems(text: str) -> list[str]:
    return doc_math.check_text(text, "t.md").problems


def test_every_tracked_document_reaches_the_renderer_intact():
    names = doc_math.tracked_markdown(REPO)
    rep = doc_math.check(REPO, names)
    assert not rep.problems, "\n".join(rep.problems)
    # A check that examined nothing has not passed.
    assert rep.plain > 500, rep
    assert rep.spans > 100, rep
    assert rep.fences > 50, rep
    assert rep.rows > 50, rep


def test_the_records_and_the_changelog_are_left_as_written():
    names = doc_math.tracked_markdown(REPO)
    assert "docs/GRAM.md" in names
    assert not [n for n in names if n.startswith("docs/records/") or n == "CHANGELOG.md"]


def test_the_robust_forms_pass():
    doc = (
        "A $x_1$ and $`\\{a\\} \\\\ b \\, c`$ and $`\\text{half\\_life}`$ and ($y$) and **$z$**.\n"
        "\n"
        "```math\n"
        "\\begin{aligned}\n"
        "a &= \\{x\\} \\\\\n"
        "b &= \\mathop{\\mathrm{diag}}\\nolimits(y) \\;\\text{(see } \\texttt{a\\_b}\\text{)}\n"
        "\\end{aligned}\n"
        "```\n"
        "\n"
        "| column | formula |\n"
        "|---|---|\n"
        "| a | $\\lvert x \\rvert$ and $`\\Vert y \\Vert`$ |\n"
    )
    assert problems(doc) == []


def test_a_dollar_block_is_refused():
    # GitHub drops `\{`, `\,`, `\;`, `\!` and a mid-line `\\` inside it.
    found = problems("A sentence.\n\n$$\n\\{a\\} \\, b\n$$\n")
    assert len(found) == 1 and "`$$` display math" in found[0]


@pytest.mark.parametrize(
    "tex",
    [
        r"\{x\}",  # GitHub gave {x}
        r"a\,b",  # a,b
        r"x \\ y",  # x \ y
        r"a\;b",
        r"a\!b",
        r"\text{a\_b}",  # \text{a_b}, which MathJax refuses
        r"a<b>c",  # the tag <b> is gone: abc
        r"a_1 \| b",
    ],
)
def test_a_formula_markdown_would_change_is_refused(tex):
    found = problems(f"Take ${tex}$ here, and $y$.\n")
    assert found, tex
    # The same text in the code span form arrives as written.
    assert problems(f"Take $`{tex}`$ here.\n") == []


def test_emphasis_across_two_formulas_leaves_the_dollar_signs():
    # GitHub made `<em>$ equals $y$; beyond it, $y^</em>` of this.
    found = problems("Inside, $y^*$ equals $y$; beyond, $y^*$ clamps.\n")
    assert found and "opens no math" in found[0]
    assert problems("Inside, $`y^*`$ equals $y$; beyond, $`y^*`$ clamps.\n") == []


@pytest.mark.parametrize(
    "text",
    [
        "the Student-$t$ quantile",  # opens only after a space or `(`
        "$x$y",  # closes only before a non-letter
        "$x$_",
        "$1 and $2$s",
        "($f(x)$) and $x$)",  # a closing `$` is not followed by the character before it
        "a $ x $ b",  # a space inside it
        "[$x$](http://example.com)",
        "*the $x$ case*",
        "_the $x$ case_",
        '"$x$" and [$x$] and a-$x$',
    ],
)
def test_a_dollar_that_opens_no_math_is_refused(text):
    found = problems(text + "\n")
    assert found and "opens no math" in found[0], found


@pytest.mark.parametrize(
    "text",
    [
        "the $x$, $y$; ($z$) and $f(x)$.",
        "**bold $w$** and a heading below",
        "- item $a_1$ and $b$",
        "> quote $d$",
        "the Student-$`t`$ quantile and $`x`$y",
    ],
)
def test_what_github_opens_as_math_passes(text):
    assert problems(text + "\n") == []


def test_the_code_span_form_is_refused_in_link_text_only():
    assert problems("[the $`x`$ case](http://example.com)\n")
    assert problems("*the $`x`$ case*\n") == []


@pytest.mark.parametrize(
    "tex",
    [
        r"\operatorname{diag}(S)",
        r"\operatorname*{argmax}_k",
        r"\text{a_b}",
        r"\texttt{leaf_ridge}",
        r"\text{x^2}",
        r"\text{a#b}",
        r"\text{a \textbf{b_c} d}",
    ],
)
def test_what_githubs_mathjax_refuses_is_refused_in_every_form(tex):
    assert problems(f"```math\n{tex}\n```\n")
    assert problems(f"The formula $`{tex}`$ here.\n")


@pytest.mark.parametrize(
    "tex",
    [
        r"\mathop{\mathrm{diag}}\nolimits(S)",
        r"\mathrm{a_b}",
        r"\text{a\_b}",
        r"\texttt{\"full\"}",
        r"\text{(sd units, } \texttt{standardize=False}\text{)}",
        r"\lVert x \rVert^2 \le 1 \quad \max(a, b)",
    ],
)
def test_what_githubs_mathjax_takes_passes(tex):
    assert problems(f"```math\n{tex}\n```\n") == []
    assert problems(f"The formula $`{tex}`$ here.\n") == []


def test_a_pipe_in_a_table_row_cuts_the_formula():
    # GitHub ended the cell at the `|` and turned `\|` into `|`.
    head = "| a | b |\n|---|---|\n"
    assert problems(head + "| $a|b$ | x |\n")
    assert problems(head + "| $`a|b`$ | x |\n")
    assert problems(head + "| $`\\|x\\|`$ | x |\n")
    assert problems(head + "| $`\\Vert x \\Vert`$ and $\\lvert y \\rvert$ | x |\n") == []


def test_code_is_left_alone():
    doc = (
        "A shell `$HOME` and `$$` and `$ x $` and `\\operatorname{x}` in spans.\n"
        "\n"
        "```bash\n"
        "$ echo $$ and $x$y\n"
        "```\n"
        "\n"
        "    $$\n"
        "    \\operatorname{x}\n"
        "    $$\n"
        "\n"
        "```python\n"
        'price = "$5"  # $\\text{a_b}$\n'
        "```\n"
    )
    assert problems(doc) == []


def test_an_escaped_dollar_sign_is_a_dollar_sign():
    assert problems("It costs \\$5 and \\$6 more.\n") == []


def test_the_script_exits_one_on_a_problem(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "bad.md"
    bad.write_text("Take $\\operatorname{x}$ here.\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["doc_math.py", str(bad)])
    monkeypatch.setattr(doc_math, "REPO", tmp_path)
    assert doc_math.main() == 1
    assert "bad.md" in capsys.readouterr().out
