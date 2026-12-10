<!-- kind: map -->
# Contributor and internal guides

Maintainer guides cover developing, testing, releasing, and documenting rheon alongside the build and pre-commit steps in [CONTRIBUTING.md](../../CONTRIBUTING.md). User-facing tutorials, how-tos, references, and explanations live in [docs/README.md](../README.md).

## Guides

Contributor guides split into two groups: changing code or releases, and writing documentation.

| document | read it when |
|---|---|
| **Changing the library** | |
| [EXTENDING.md](../EXTENDING.md) | you add a new model — every layer it touches and the test enforcing each contract |
| [add-an-output-or-a-parameter.md](add-an-output-or-a-parameter.md) | you add an output field, spec parameter, input column role, or withheld reason and need to know its state-format impact |
| [change-the-api.md](change-the-api.md) | you add, rename, or remove a public name or change a default and need the API snapshot diff and release policy |
| [iterate-on-a-change.md](iterate-on-a-change.md) | you run targeted tests during development and the full verification suite before pushing |
| [merge-a-wave-of-branches.md](merge-a-wave-of-branches.md) | you land several completed branches onto `main` behind one consolidated test run |
| [use-a-worktree-slot.md](use-a-worktree-slot.md) | you check out a warm worktree slot for parallel development and return it cleanly |
| [clear-the-caches.md](clear-the-caches.md) | you want to reclaim disk space by clearing build caches safely |
| [update-the-oracle-ledger.md](update-the-oracle-ledger.md) | you rerun an independent-check grid touched by your change and tighten its recorded error bound |
| [register-an-oracle-grid.md](register-an-oracle-grid.md) | you add a new independent-check grid to the ledger |
| [TESTING.md](../TESTING.md) | you want the architecture of the test suite — what each tier proves, how to run it, and known coverage gaps |
| [cut-a-release.md](cut-a-release.md) | you cut a release — compare against the prior release, benchmark, bump version, dispatch CI, approve, and verify |
| [move-the-polars-range.md](move-the-polars-range.md) | a Polars release broke compatibility or you need to shift the supported Polars floor or ceiling |
| [RELEASE-READINESS.md](../RELEASE-READINESS.md) | you change the release workflow or review every check required before publishing to PyPI |
| [repository-settings.md](repository-settings.md) | you inspect or modify GitHub rulesets, PyPI publishing environments, and security settings |
| **Writing the documentation** | |
| [WRITING.md](../WRITING.md) | you write or revise reader-facing docs, docstrings, or messages — voice, structure, glossary vocabulary, and automated style checks |
