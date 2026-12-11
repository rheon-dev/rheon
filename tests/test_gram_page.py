"""``docs/GRAM.md`` (docs/PLAN.md task 237): wide fits from Grams, held to
the code.

The page is an explanation (task 338 stage 9b): how a Gram stands in for the
rows, with a table from each task to its how-to. Its recipes moved to those
how-tos, whose blocks ``tests/test_kind_pages.py`` runs and holds to what
they print, so here the page is held to naming every function of ``rheon.gram``
(with the how-tos), to having no recipe left that no test would run, and to
the links that lead to it.
"""

from __future__ import annotations

from pathlib import Path

from doc_recipes import recipes
from rheon import polars as rp

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "docs" / "GRAM.md"
HOW_TO = REPO / "docs" / "how-to"


def test_the_page_runs_no_recipe_of_its_own():
    """Every recipe is on a how-to, where test_kind_pages runs it; a recipe
    added back to the explanation would run nowhere."""
    assert recipes(PAGE) == []


def test_the_task_table_links_a_how_to_for_each_task():
    text = PAGE.read_text(encoding="utf-8")
    for page in (
        "fit-weekly-grams-in-one-pass",
        "fit-a-ridge-from-a-gram",
        "choose-columns-on-the-lasso-path",
        "select-columns-stably-over-weeks",
        "read-grams-from-saved-files",
        "fit-hundreds-of-features",
    ):
        assert f"how-to/{page}.md" in text, page
        assert (HOW_TO / f"{page}.md").exists(), page
    for target in (
        "how-to/fit-weekly-grams-in-one-pass.md#pool-blocks-and-score-a-fit-on-blocks-held-out",
        "how-to/fit-weekly-grams-in-one-pass.md#age-decayed-blocks-before-you-pool-them",
        "how-to/fit-weekly-grams-in-one-pass.md#pool-within-blocks-to-leave-their-levels-out",
        "how-to/fit-a-ridge-from-a-gram.md#find-the-columns-that-leave-a-fit-undetermined",
        "how-to/fit-a-ridge-from-a-gram.md#run-algorithm-h-over-one-gram",
        "how-to/select-columns-stably-over-weeks.md#fit-each-block-alone-and-read-the-spread",
        "how-to/read-grams-from-saved-files.md#choose-a-compact-form",
    ):
        assert target in text, target


def test_every_gram_function_is_on_the_page():
    """A function added to ``rheon.gram`` and not to the page fails here, so the
    page, with the how-tos its tasks moved to, stays the guide to all of them."""
    text = "\n".join(
        p.read_text(encoding="utf-8")
        for p in [PAGE, *sorted((REPO / "docs" / "how-to").glob("*.md"))]
    )
    functions = [name for name in rp.gram.__all__ if callable(getattr(rp.gram, name))]
    assert len(functions) >= 12, functions
    # Prose names a function `rheon.gram.<name>`, and code `rp.gram.<name>`.
    missing = sorted(
        name
        for name in functions
        if f"rheon.gram.{name}" not in text and f"rp.gram.{name}" not in text
    )
    assert not missing, f"rheon.gram functions the page does not name: {missing}"


def test_the_readme_the_how_to_the_map_and_llms_txt_link_the_page():
    """The README's section on fitting from one pass moved to a how-to
    (task 338 stage 8), which leads to the page; the README keeps a link."""
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "docs/GRAM.md" in readme
    how_to = REPO / "docs" / "how-to" / "fit-weekly-grams-in-one-pass.md"
    assert "](../GRAM.md)" in how_to.read_text(encoding="utf-8")
    assert "](GRAM.md)" in (REPO / "docs" / "README.md").read_text(encoding="utf-8")
    assert "docs/GRAM.md" in (REPO / "llms.txt").read_text(encoding="utf-8")


def test_blocks_pooled_in_one_fixed_order_give_the_same_bits_from_any_workers():
    """The page's advice on reproducible pooling (PLAN 528): fix the blocks,
    keep one Gram each, pool them in one call in one fixed order. Two workers
    that each learn half the blocks give the bits of one worker that learns
    them all; another split of the same rows moves the last bits, as one pass
    fed its rows in another order does, and both stay within 1e-12."""
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(528)
    n, blocks = 3000, 12
    x0, x1 = rng.normal(size=n), rng.normal(size=n)
    df = pl.DataFrame(
        {
            "block": rng.integers(0, blocks, size=n),
            "x0": x0,
            "x1": 0.6 * x0 + 0.8 * x1,
            "y": 1.0 + 1.5 * x0 - 0.8 * x1 + 0.2 * rng.normal(size=n),
        }
    )
    spec = rp.spec.ewridge(
        "r", targets=["y"], features=["x0", "x1"], group="block", half_life=float("inf")
    )

    def grams(frame: pl.DataFrame) -> list:
        bank = rp.ModelBank([spec])
        bank.fit_predict(frame)
        return bank.gram("r")

    def pooled(parts: list) -> rp.gram.Gram:
        return rp.gram.merge(sorted(parts, key=lambda g: g["group"]))

    def bits(g: rp.gram.Gram) -> bytes:
        return np.asarray(g["comoments"], dtype=float).tobytes()

    one = pooled(grams(df))
    workers = grams(df.filter(pl.col("block") < 5)) + grams(df.filter(pl.col("block") >= 5))
    assert bits(pooled(workers)) == bits(one)

    whole = np.asarray(one["comoments"], dtype=float)
    # Another split of the same rows: blocks by row parity.
    other = pooled(grams(df.with_columns(block=pl.int_range(pl.len()) % 2)))
    shuffled = grams(df.sample(fraction=1.0, shuffle=True, seed=1).with_columns(block=pl.lit(0)))
    for g in (other, pooled(shuffled)):
        assert bits(g) != bits(one)
        np.testing.assert_allclose(np.asarray(g["comoments"], dtype=float), whole, rtol=1e-12)
