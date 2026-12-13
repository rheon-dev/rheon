# Brief for every 584 fixer

You are a worker on rheon (repo /Users/hgilde/dev/polars-online; remote `rheon` = rheon-dev/rheon). Read CLAUDE.md and
docs/records/AGENT-WORKFLOW.md first and follow them.

Setup: `git fetch rheon main` (rheon/main is 3d174eac1), then `scripts/slot.sh take <your branch> rheon/main`.

Task: fix every finding in the REVIEW file(s) you are given (in /Users/hgilde/dev/polars-online/.claude/coord/584/): all
BUG, PRINCIPLE, TEST and DOC findings, and any coordinator decisions recorded for your part in TRACKER.md there (read it:
lines marked ADOPTED are decided; follow them). The user directed that review findings be fixed, adopting the reviewer's
first-principles improvements even where they reverse an earlier decision of the user's. USER-class items are NOT yours:
leave them. The reviewers' numbers come mostly from Python ports, not the build: re-derive each finding on the build first;
write the failing test before the fix for a BUG or TEST; if a finding does not reproduce, say so and why. Where the review's
fix is wrong or a better one exists, do the better one and say why. Never use a fixed row count as a guard (CLAUDE.md):
guard by the condition. Keep state bounded. Schema 72 is unreleased: a layout change regenerates its fixtures
(PRINT_STATE_FIXTURES=1), no bump, freezes every new form, and reverts writer-label-only churn in unrelated fixtures; the
v71 (2.0.0) sets must keep loading and continuing to the bit. Outputs that move: CHANGELOG with a `Moves:` line (the
CHANGELOG has a size cap: keep entries short). The oracle ledger only tightens (scripts/oracles.py; a raise needs a
[[raised]] entry and a reason). Any per-row cost change: measure it (arm64, ns/row, two runs, log the load) and report it;
the coordinator writes budget [[raised]] entries from CI.

Other fixers work in other slots on other parts at the same time; touch only your part's files plus what a fix strictly
needs elsewhere, and name any shared file you change in your report.

Limits: CARGO_BUILD_JOBS=6, pytest -n 4, check `uptime` first (up to three builds run at once). No cargo mutants, no full
gate, no push, no merge of main. Commit per finding or small group with "PLAN 584 <id>" in the message and the trailer
`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Finish with `scripts/quick.sh --extended --base 3d174eac1`
passing ON YOUR FINAL HEAD (rerun after the last fix) plus lints (cargo fmt --check; clippy -D warnings --all-targets
--locked for the workspace excluding rheon-py, and rheon-py with PYO3_PYTHON set to the slot venv's python; ruff check and
format --check; mypy) and tests/test_tiers.py, tests/test_cpu_paths.py, tests/test_writing_checks.py.

Report under 500 words: per finding id what you did; outputs that moved (sizes); costs measured; shared files touched;
every check's exit line; head sha and slot.

## Wheel and test discipline (the user, 2026-12-01: "Batch more together in the wheel build")
You are given several parts. Build the Python wheel as rarely as possible:
1. Do every part's Rust-side work first, across all your parts: reproduce with Rust tests (`cargo test -p <crate> <filter>`),
   fix, commit. Python-visible changes are written but not yet run.
2. Then build the dev wheel ONCE and run the Python tests for all your parts together; fix what fails in Rust where you
   can before rebuilding. A second wheel build is allowed only if a fix needs one; a third needs a reason in your report.
3. Run `scripts/quick.sh --extended --base 3d174eac1` ONCE, on your final head, for all your parts together.
Report the number of wheel builds you did.

## Logs (2026-12-02)
Write every log to /Users/hgilde/dev/polars-online/.claude/coord/584/<your batch id>-<what>.txt, never to a generic name in the shared scratchpad (e.g. scratchpad/quick.log): several workers run at once and overwrite each other's files.
