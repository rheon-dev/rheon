- **Main's build, shared.** To run a test against `main` (the "before" side of
  a test written first, the control side of an ABBA), do not build `main` in
  the slot: switching the sources and back costs two rebuilds of every crate
  the branch touched. `scripts/main_wheel.sh <sha> [dev-wheel|release]` builds
  main's wheel once per commit into `.claude/coord/wheels/<sha>-<profile>/` in
  the main checkout, in a worktree of its own kept warm between commits, under
  a lock so two callers never both build it; a second caller reuses it.
  `--venv` adds a venv with the dev group and that wheel and prints its
  python: `"$(scripts/main_wheel.sh "$(git rev-parse rheon/main)" dev-wheel
  --venv)" -m pytest tests/test_x.py` runs the slot's tests against main's
  package. Use `release` for a timing, `dev-wheel` (the same bits) for a
  test. Delete `.claude/coord/wheels/<sha>-*` of commits no one needs at the
  next `clear_caches.sh`.
