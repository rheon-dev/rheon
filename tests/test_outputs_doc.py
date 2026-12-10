"""`docs/OUTPUTS.md` must still be what the models write.

The outputs *are* the product of a model, and until task 64 the only record
of them per model was a test fixture. The document is generated from
`rheon.spec.output_fields` on a canonical spec, with the meanings written in
`scripts/outputs_doc.py`; this regenerates it and fails on any difference,
so a new field cannot ship undocumented and a removed one cannot linger.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import child

TIER = "essential"

REPO = Path(__file__).resolve().parent.parent
DOC = REPO / "docs" / "OUTPUTS.md"
SCRIPT = REPO / "scripts" / "outputs_doc.py"


def test_the_document_is_what_the_generator_writes():
    got = subprocess.run(
        [sys.executable, str(SCRIPT)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        cwd=REPO,
        env=child.env(),
    ).stdout
    want = DOC.read_text(encoding="utf-8")
    if got != want:
        first = next(
            (
                i
                for i, (a, b) in enumerate(zip(got.splitlines(), want.splitlines(), strict=False))
                if a != b
            ),
            min(len(got.splitlines()), len(want.splitlines())),
        )
        raise AssertionError(
            "docs/OUTPUTS.md is stale. Regenerate it with\n"
            "    uv run python scripts/outputs_doc.py > docs/OUTPUTS.md\n"
            f"first difference at line {first + 1}:\n"
            f"  committed: {(want.splitlines() + [''])[first]!r}\n"
            f"  generated: {(got.splitlines() + [''])[first]!r}"
        )


def test_every_model_has_a_section():
    sys.path.insert(0, str(REPO / "tests"))
    from test_model_registry import MINIMAL

    text = DOC.read_text(encoding="utf-8")
    for name in MINIMAL:
        assert f"\n## `{name}`\n" in text, f"docs/OUTPUTS.md has no section for {name}"


def test_no_field_is_left_undocumented():
    """The generator marks an unmapped field rather than omitting it, so the
    document itself is the check."""
    assert "**undocumented**" not in DOC.read_text(encoding="utf-8")


def _table(section: str) -> tuple[str, list[list[str]]]:
    """The header and the rows of the first field table in ``section``."""
    lines = section.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("| field |"))
    rows = []
    for line in lines[at + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split(" | ")])
    return lines[at], rows


def test_every_field_gives_its_dtype_and_where_else_it_is_null():
    """Review 2026-10-06 (DA14): the page gave no field a dtype, and said when
    a field is null for a few only. Each table gives the dtype
    ``rheon.spec.output_index`` declares, and fills the *also null* column for
    every field, so no reader has to find out where a field is null by
    running it."""
    from rheon import polars as rp
    from rheon._times import post_target

    sys.path.insert(0, str(REPO / "tests"))
    from test_model_registry import MINIMAL, _build

    text = DOC.read_text(encoding="utf-8")
    sections = {
        name: (text.split(f"\n## `{name}`\n", 1)[1].split("\n## ", 1)[0], _build(name))
        for name in MINIMAL
    }
    shared = text.split("\n## Fields most models write\n", 1)[1].split("\n## ", 1)[0]
    sections["the shared fields"] = (shared, _build("ewridge"))
    for name, (section, spec) in sections.items():
        header, rows = _table(section)
        assert header == "| field | dtype | what it holds | also null | known at |", (name, header)
        declared = rp.spec.output_index(spec)
        dtypes = dict(zip(declared["field"], declared["dtype"], strict=True))
        # PLAN 672: each field is pre-target (known at its row) or
        # post-target (known at the row's known time), as rheon._times
        # classes it; tests/test_times_contract.py holds that class to what
        # a one-row target change moves.
        kinds = dict(zip(declared["field"], declared["kind"], strict=True))
        for row in rows:
            assert len(row) == 5 and all(row), (name, row)
            field, dtype = row[0].strip("`"), row[1].strip("`")
            assert dtypes[field] == dtype, (name, field, dtype, dtypes[field])
            known = "the row's known time" if post_target(spec, kinds[field]) else "its row"
            assert row[4] == known, (name, field, row[4])


def test_the_page_names_every_withheld_reason_the_bank_declares():
    """`withheld_reason` is a `Categorical` whose values the bank declares: the page
    lists each one, explains it, and counts them as the bank does, and it
    shows `garch`'s `var_h<h>_<t>`, which `forecast_rows` writes. The
    page once said six over a list of nine, of the bank's ten, and had no
    forecast field (PLAN 578j, DOC-5)."""
    import polars as pl

    from rheon import polars as rp

    sys.path.insert(0, str(REPO / "tests"))
    from rheon import _rheon
    from test_model_registry import _build

    spec = _build("ewridge")
    out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"y": [1.0], "x0": [0.0]}))
    assert out.schema[spec["name"]].to_schema()["withheld_reason"] == pl.Categorical
    reasons = list(_rheon.withheld_reasons())
    text = DOC.read_text(encoding="utf-8")
    shared = text.split("\n## Fields most models write\n", 1)[1].split("\n## ", 1)[0]
    row = next(line for line in shared.splitlines() if line.startswith("| `withheld_reason` |"))
    missing = [r for r in reasons if f"`{r}`" not in row]
    assert not missing, missing
    words = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
    ]
    assert f"`withheld_reason`, one of {words[len(reasons)]} reasons," in text
    garch = text.split("\n## `garch`\n", 1)[1].split("\n## ", 1)[0]
    assert "| `var_h5_y` |" in garch
