"""Every model entry of ``docs/MODELS.md`` outside the linear family shows the
model working: a python block followed by a ```text block of what it prints.

``tests/test_models_page.py`` runs every such block of the page and holds it
to its output. This test holds the other side: that each entry of the three
families (moments and correlation, clustering and classification, sequential
tests and regimes) has one, so an entry cannot drop its recipe and pass.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from doc_recipes import shown_outputs

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]
PAGES = sorted((REPO / "docs" / "models").glob("*.md"))

#: The entries of the three families, by the model each heading names.
MODELS = [
    "ew_cov",
    "marginal",
    "deco",
    "rcov",
    "audit",
    "kmeans",
    "micro",
    "ew_class",
    "hoeffding_tree_classifier",
    "amf_classifier",
    "hat_classifier",
    "sgt_classifier",
    "arf_classifier",
    "online_bagging_classifier",
    "online_boosting_classifier",
    "seqtest",
    "corrchange",
    "bocpd",
    "hmm",
]


def _entries() -> dict[str, tuple[Path, int, int]]:
    """Each entry's page and first/last line, 1-based."""
    out: dict[str, tuple[Path, int, int]] = {}
    for page in PAGES:
        lines = page.read_text(encoding="utf-8").splitlines()
        starts = [
            (i + 1, m.group(1))
            for i, line in enumerate(lines)
            if (m := re.match(r"^### `(\w+)`", line))
        ]
        sections = [i + 1 for i, line in enumerate(lines) if line.startswith("## ")]
        for (start, name), nxt in zip(starts, [*starts[1:], (len(lines) + 1, "")], strict=True):
            end = min([nxt[0], *(s for s in sections if s > start)]) - 1
            out[name] = (page, start, end)
    return out


@pytest.mark.parametrize("model", MODELS)
def test_each_entry_has_a_recipe(model):
    page, start, end = _entries()[model]
    recipes = [line for line, _, _ in shown_outputs(page) if start < line <= end]
    assert recipes, f"`{model}` ({page.name} lines {start}-{end}) shows no recipe with its output"
