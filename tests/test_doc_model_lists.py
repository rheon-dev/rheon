"""The lists of models the guides and docstrings spell out, held to the builders.

A sentence that names "the models that take X" goes stale the day a new
model takes X, and nothing fails: the 2026-11-23 review found the hard
window's five models beside fourteen builders that take ``window_size``,
"the ten linear models" beside thirteen that take the residual switches,
and a list of models with no features that left six out (DOC-3, DOC-6).
Each list here is derived from the builders themselves -- the parameters
their signatures take, or the switches they accept when called -- and every
model so derived must be named where the text lists them.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

from kinds import CLASSIFIERS
from rheon import polars as rp
from rheon import spec as spec_module
from test_model_registry import MINIMAL

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]
MODELS = REPO / "docs" / "MODELS.md"
FEATURES = REPO / "docs" / "FEATURES.md"
DIAGNOSTICS = REPO / "docs" / "DIAGNOSTICS.md"
FORGET = REPO / "docs" / "how-to" / "forget-rows-past-a-window.md"
TIME_AND_DECAY = REPO / "docs" / "explanation" / "time-and-decay.md"

_HELPERS = {
    "output_fields",
    "output_index",
    "coef_fields",
    "coef_index",
    "to_json",
    "online_bagging",
    "online_boosting",
}


def _builders() -> list[str]:
    return [
        name
        for name in spec_module.__all__
        if name not in _HELPERS and callable(getattr(spec_module, name))
    ]


def _taking(param: str) -> set[str]:
    """The builders whose signature names ``param``."""
    return {
        name
        for name in _builders()
        if param in inspect.signature(getattr(spec_module, name)).parameters
    }


def _named(text: str) -> set[str]:
    """Every name in backticks (single or double) in ``text``."""
    return set(re.findall(r"`+([a-z_]+)`+", text))


def _section(text: str, heading: str) -> str:
    """The body of the section under ``heading``, to the next heading."""
    start = text.index(heading)
    rest = text[start + len(heading) :]
    nxt = re.search(r"\n#+ ", rest)
    return rest[: nxt.start()] if nxt else rest


def test_the_hard_window_names_every_model_that_takes_one():
    """MODELS.md's *A hard window* names every builder that takes
    ``window_size``; it, FEATURES.md's row, the how-to and the explanation
    name every one that cuts it from snapshots (``snapshot_every``)."""
    windowed = _taking("window_size")
    snapshots = _taking("snapshot_every")
    assert snapshots <= windowed
    assert len(snapshots) > 1 and windowed - snapshots, "the split this test reads has changed"
    section = _section(MODELS.read_text(encoding="utf-8"), "#### A hard window\n")
    assert windowed <= _named(section), sorted(windowed - _named(section))
    row = next(
        line
        for line in FEATURES.read_text(encoding="utf-8").splitlines()
        if line.startswith("| a hard window")
    )
    assert windowed <= _named(row), sorted(windowed - _named(row))
    for page in (FORGET, TIME_AND_DECAY):
        text = page.read_text(encoding="utf-8")
        assert snapshots <= _named(text), (page.name, sorted(snapshots - _named(text)))


def test_the_spec_module_names_every_model_without_targets_or_features():
    """``rheon.spec``'s ``targets``, ``features`` entry names each builder
    that takes no ``targets`` (``audit`` and ``ew_class`` aside, which it
    names by the column they take instead) and each that takes no
    ``features``."""
    doc = " ".join((spec_module.__doc__ or "").split())
    no_target = doc[doc.index("A model with no target") :]
    no_target = no_target[: no_target.index("alone")]
    untargeted = set(_builders()) - _taking("targets") - CLASSIFIERS - {"audit", "bandit"}
    assert untargeted <= _named(no_target), sorted(untargeted - _named(no_target))
    end = doc.index("take no features")
    no_features = doc[doc.rindex(". ", 0, end) : end]
    featureless = set(_builders()) - _taking("features") - {"audit"}
    assert featureless <= _named(no_features), sorted(featureless - _named(no_features))


def test_the_linear_models_of_the_diagnostics_are_those_that_take_the_residual_switches():
    """DIAGNOSTICS.md's list of *the linear models* is every builder that
    takes ``emit_sigma``, the switch every residual diagnostic shares."""
    takes = set()
    for name in sorted(MINIMAL):
        kw: dict[str, object] = {"targets": ["y"], "features": ["x0"], "half_life": 50.0}
        kw.update(MINIMAL[name])
        kw = {k: v for k, v in kw.items() if v is not None}
        try:
            getattr(rp.spec, name)("m", **kw, emit_sigma=True)
        except ValueError:
            continue
        takes.add(name)
    text = DIAGNOSTICS.read_text(encoding="utf-8")
    sentence = text[text.index("The linear models are") :]
    sentence = sentence[: sentence.index(". ")]
    assert takes == _named(sentence), (
        sorted(takes - _named(sentence)),
        sorted(_named(sentence) - takes),
    )


README = REPO / "README.md"
CHOOSE = REPO / "docs" / "how-to" / "choose-a-model.md"
LLMS = REPO / "llms.txt"

_ONES = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _spelled(n: int) -> str:
    """``n`` (20 to 99) as the guides spell it: ``forty-seven``."""
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")


def _glance() -> dict[str, str]:
    """Each model of MODELS.md's at-a-glance table, with the family whose
    bold row it sits under."""
    text = MODELS.read_text(encoding="utf-8")
    table = _section(text, "## The models at a glance\n")
    family, families = "", {}
    for line in table.splitlines():
        bold = re.match(r"\| \*\*\[([^\]]+)\]", line)
        if bold:
            family = bold.group(1)
            continue
        model = re.match(r"\| \[`([a-z_]+)`\]", line)
        if model:
            families[model.group(1)] = family
    return families


def _strip_fences(text: str) -> str:
    """Drop fenced code blocks so ``# ...`` comments do not match Markdown headings."""
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    return "\n".join(out)


def test_each_family_heading_of_the_models_page_is_there_once():
    """MODELS.md's ``##`` headings are unique, its at-a-glance family links
    map 1-to-1 to the five ``docs/models/*.md`` pages' ``#`` titles, and each
    model's ``###`` entry sits on the family page the at-a-glance table links."""
    text = MODELS.read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", _strip_fences(text), flags=re.MULTILINE)
    assert len(headings) == len(set(headings)), sorted(h for h in headings if headings.count(h) > 1)
    glance = _glance()
    assert set(glance) == set(_builders()), sorted(set(glance) ^ set(_builders()))

    table = _section(text, "## The models at a glance\n")
    family_links: dict[str, str] = {}
    entry_links: dict[str, str] = {}
    for line in table.splitlines():
        bold = re.match(r"\| \*\*\[([^\]]+)\]\((models/[^)]+\.md)\)\*\*", line)
        if bold:
            family_links[bold.group(1)] = bold.group(2)
            continue
        model = re.match(
            r"\| \[`([a-z_]+)`\]\([^)]+\) · \[entry\]\((models/[^)#]+\.md)#[^)]+\)", line
        )
        if model:
            entry_links[model.group(1)] = model.group(2)

    assert set(family_links) == set(glance.values()), (set(family_links), set(glance.values()))
    assert set(entry_links) == set(glance), sorted(set(entry_links) ^ set(glance))

    pages = sorted((REPO / "docs" / "models").glob("*.md"))
    assert {f"models/{p.name}" for p in pages} == set(family_links.values())

    page_titles: dict[str, str] = {}
    filed_family: dict[str, str] = {}
    filed_path: dict[str, str] = {}
    seen_entries: list[str] = []
    for page in pages:
        rel = f"models/{page.name}"
        ptext = _strip_fences(page.read_text(encoding="utf-8"))
        h1s = re.findall(r"^# (.+)$", ptext, flags=re.MULTILINE)
        assert len(h1s) == 1, (rel, h1s)
        page_titles[rel] = h1s[0]
        for m in re.findall(r"^### `([a-z_]+)`", ptext, flags=re.MULTILINE):
            seen_entries.append(m)
            filed_family[m] = h1s[0]
            filed_path[m] = rel

    assert len(seen_entries) == len(set(seen_entries)), sorted(
        m for m in seen_entries if seen_entries.count(m) > 1
    )
    assert {title: rel for rel, title in page_titles.items()} == family_links
    wrong_family = {
        m: (filed_family.get(m), f) for m, f in glance.items() if filed_family.get(m) != f
    }
    assert not wrong_family, wrong_family
    wrong_link = {
        m: (filed_path.get(m), p) for m, p in entry_links.items() if filed_path.get(m) != p
    }
    assert not wrong_link, wrong_link


def test_the_readme_and_choose_a_model_name_every_builder():
    """A reader picks a model from the README's family table or from
    *Choose a model*, so each names every builder; the README's table files
    each once, under the family MODELS.md gives it (review X4-2: `sarima`,
    `dist_fit` and `gmm` were in neither)."""
    builders = set(_builders())
    readme = README.read_text(encoding="utf-8")
    table = _section(readme, "## Models\n")
    rows = {}
    for line in table.splitlines():
        row = re.match(r"\| \[([^\]]+)\]\(docs/models/[^)]+\.md\) \|[^|]*\|(.*)\|$", line)
        if row:
            rows[row.group(1)] = re.findall(r"`([a-z_]+)`", row.group(2))
    listed = [m for models in rows.values() for m in models]
    assert len(listed) == len(set(listed)), sorted(m for m in listed if listed.count(m) > 1)
    assert set(listed) == builders, (sorted(builders - set(listed)), sorted(set(listed) - builders))
    glance = _glance()
    assert {m: f for f, models in rows.items() for m in models} == glance
    named = _named(CHOOSE.read_text(encoding="utf-8"))
    assert builders <= named, sorted(builders - named)


def test_every_count_of_the_models_is_the_builders():
    """Each count of all the models, spelled (``forty-seven models``) or as
    a number (llms.txt's ``all 47``), in the pages a reader counts them on,
    is the number of builders; it was 44, 46 or 47 by page (review X4-2)."""
    n = len(_builders())
    spelled = "|".join(_TENS[2:])
    for page in (README, MODELS, CHOOSE, FEATURES, LLMS):
        text = " ".join(page.read_text(encoding="utf-8").split())
        counts = re.findall(rf"\b((?:{spelled})(?:-[a-z]+)?) models\b", text, flags=re.IGNORECASE)
        counts += re.findall(r"\[Models\]\([^)]*\): all (\d+)\b", text)
        assert counts, f"{page.name} states no count of the models"
        assert all(c.lower() in (_spelled(n), str(n)) for c in counts), (page.name, counts, n)
