---
trigger: glob
globs: "**/docs/**, README.md, CONTRIBUTING.md, **/python/rheon/**/*.py"
description: "Reader-facing docs, Python public docstrings, API snapshot updates, and the no-plan-references rule."
---

# Docs, Docstrings & Public API Pointer

When editing documentation or Python public APIs, read and follow these canonical documents first:

- `@CLAUDE.md` — `## Style` (math update equations in docstrings; **no reader-facing doc, public docstring, or error message may cite PLAN, task numbers, reviews, or `docs/records/*`**; Sphinx `-W` builds; `ruff` + `mypy` clean).
- `@docs/WRITING.md` — the 14 writing principles and numbered rules for reader-facing docs and docstrings.
- `@docs/contributing/change-the-api.md` — API surface snapshot (`tests/api_surface.txt`), defaults, and compatibility policy.
- `@tests/test_no_plan_references.py` — automated patterns and file list enforced in the static gate.

**Rule edits:** To add or change any writing or API rule, edit `CLAUDE.md` or `docs/WRITING.md` (not this pointer file).
