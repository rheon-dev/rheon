#### The test-impact map

**`scripts/quick.sh` also runs every test that ran the code a branch
changed, read from a map of which tests run which functions.** The name
rules above find a test by its file's name or by what it says it reads. A
test that reaches a function through three calls in another crate names
nothing a rule could match, so the name rules miss it, and a branch's own
run passes while the merged wave fails. The map closes that gap. It is
built from coverage: every Rust test in a process of its own under
`cargo llvm-cov`'s instrumentation, and every Python test under a
coverage.py context of its own, each Python file's process on an
instrumented build of the extension. It records, for every function of the
workspace and of `python/rheon`, the tests that ran it.

**A selection carries the changed lines to the map's commit, finds the
functions that hold them, and runs the tests that ran those.** The lines
come from `git diff` against the base, and `git diff` from the map's commit
to the base moves them to the map's numbering. A change outside every
function of a file (a struct's field, a constant, an import) runs every
test that ran any function of that file. The selection is united with the
name rules' plan, so it never runs fewer tests than they choose.

**Six cases run more than the map shows.**

- A change in a crate's source that touches serde, a `SCHEMA_VERSION` or
  `ModelState`, or falls outside every function, also runs the tests that
  read every model's saved bytes, since a layout change moves them
  wherever it is made.
- A file the tests read by path, not by running it (a config, a fixture,
  a page), runs the Python and Rust test files that name it: coverage sees
  code run, not files read.
- A central path runs every test: a manifest, `Cargo.lock`, a build
  script, the pytest configuration and its helpers, and the scripts that
  select or run the tests (`CENTRAL` in `scripts/test_impact.py`).
- A function that more than half of all tests run runs every test
  (`EVERYTHING_SHARE`). A change there reaches so much that a selection
  would save little.
- A map more than 20 commits touching the changed files away from the
  base runs every test (`STALE_COMMITS`), since its line numbers can no
  longer be carried with confidence.
- No reachable map, offline or before the first build, leaves the name
  rules alone, and `quick.sh` says so.

**The map is built in CI, never kept in the repository.** The `Test
impact` workflow builds it after CI finishes on each push to `main` and
nightly, after CI rather than beside it so it never delays a push's
verdict. A newer run cancels an older one. It keeps the map as an
artifact named `test-impact-map-<commit>`. `quick.sh` downloads the newest
one built on an ancestor of the base with `gh`, into
`.cache/test-impact/`. `uv run python scripts/test_impact.py show` prints
the map in use: its commit, its tests and functions, and its size.

**Every run logs what it chose, so the selection can be checked against
the full suite.** `quick.sh` appends one line to
`.claude/coord/test-impact/selections.jsonl` in the main checkout: the
base, the head, the changed paths, the crates, targets, tests and files it
ran, and the suite's size. `uv run python scripts/test_impact_misses.py
--run <id>` reads a CI run's failures, or `--junit <file>` a local
report's, and lists each failed test that no logged selection for that
commit ran. `quick.sh --dry-run` prints the plan with the reason for each
test.
