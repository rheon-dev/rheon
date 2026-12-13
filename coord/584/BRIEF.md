# Brief for every 584 reviewer

You are one of 36 reviewers in rheon's pre-release review (PLAN 584). The repo is /Users/hgilde/dev/polars-online; the
code under review is `rheon/main` at 3d174eac1 (`git fetch rheon main`). Do not build, do not run cargo or the gate, and
do not edit any tracked file: this is a read-only review. You may run small Python checks with `uv run --no-sync python -I` from the repo root (never `uv run` inside a scratch worktree: it starts a build) against
scipy, statsmodels or sklearn (the repo's dev group) and read anything. Read with
`git show 3d174eac1:<path>` and `git diff v2.0.0 3d174eac1 -- <paths>` (or a scratch `git worktree add` under
`.claude/coord/584/wt-<part>` at 3d174eac1, removed when you finish).

Read first: CLAUDE.md (at 3d174eac1), docs/TESTING.md, docs/EXTENDING.md, docs/WRITING.md, and the plan at
`.claude/coord/584/PLAN-584.md` (the lenses).

The user's words (2026-11-30): "deep review of changes in the next revision ... Check all my decisions and look for better
answers from first principals. Fold in task 552 and 537. Check concepts from First principals as well as code and api docs,
missing test cases." And: "Make sure that it is split into enough parts that it gets a very close read." So read every
changed line in your part, not a sample.

Apply all seven lenses in PLAN-584.md to your part: concept/math against the paper and an oracle library; every user
decision and rule-5 exception touching the part, re-derived; code correctness against hard rules 2, 3, 5, 8, 9 and the
state-bound and libm rules; API names (Polars' where Polars has the concept) and docstrings (math stated, no plan
references, first principles); tests (both sides of every threshold, non-degenerate realistic cases, third-party oracles,
missing cases); 552 (every fixed row count -> its condition); 537 (every data-dependent part of the state named and capped).

Put every scratch script and output in `.claude/coord/584/<part>-evidence/`, never under generic names in the shared
scratchpad (several reviewers run at once).

Verify each finding before you report it: re-read the code path, and where a number decides it, compute it (scipy etc.).
Drop what does not survive.

Write `.claude/coord/584/REVIEW-<part>.md`:
- a one-paragraph verdict on the part;
- findings, most severe first, each with: id (<part>-<n>), class (BUG, PRINCIPLE, TEST, DOC, or USER), file:line at
  3d174eac1, what is wrong, the concrete failure scenario (inputs -> wrong output), the first-principles answer, and the
  fix in one or two sentences. USER only for a pure taste or cost trade-off with no principled answer; say why no
  principle settles it.
- what you checked and found sound (one line each), so the coordinator knows the coverage.

Then reply with: the file path, the counts by class, and the three most important findings in one line each.
