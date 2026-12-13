P6 evidence (584 review, python package first half), at rheon/main 3d174eac1.

Each *.py has its output beside it as *.out. Nothing here was built.

Two runtimes:
- load.py: loads rheon/polars/_basis.py from a tree without the compiled module (basis_check.py, basis_cost.py).
  It reads the scratch worktree .claude/coord/584/wt-P6, removed when the review finished; recreate it with
    git worktree add --detach .claude/coord/584/wt-P6 3d174eac1
- rt.py: imports P6-evidence/pkg/rheon, the Python of 3d174eac1 beside a native module that was already built
  in slot 2 (branch fix-584-M1 at 6ce02dfc5, built 2026-12-01 04:34: 3d174eac1 plus kalman fixes, which touch
  none of this part). The copy (162 MB) was removed with the worktree. To run the scripts again:
    mkdir -p .claude/coord/584/P6-evidence/pkg
    git archive 3d174eac1 python/rheon | tar -x -C /tmp/p6 && cp -R /tmp/p6/python/rheon .claude/coord/584/P6-evidence/pkg/
    cp <a tree built at 3d174eac1>/python/rheon/_rheon.abi3.so .claude/coord/584/P6-evidence/pkg/rheon/
  and run each with: uv run --no-sync python -I .claude/coord/584/P6-evidence/<script>.py  (from the repo root)

typed_snippet*.py were checked with: MYPYPATH=P6-evidence/pkg uv run --no-sync mypy --follow-imports=silent
  --ignore-missing-imports <file>   (output: typed_snippet.out)

diff-*.patch: git diff v2.0.0 3d174eac1 of each file read. changelog-unreleased.md: CHANGELOG.md lines 30-4251
  (a line n there is line n + 29 of the file).
