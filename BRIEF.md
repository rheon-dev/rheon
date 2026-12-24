# Brief: which rows `multinomial` and `ordinal` serve (task 904)

`DESIGN.md` beside this file is the settled design; build it as it stands. Both models are in no release, so no saved state
of a user's is touched. The design's one open choice is made: `se_gate="log_odds"` is the default, `"probability"` the
opt-in, with `glm`'s names and docs.

Its scripts are not on this branch. If a number in it cannot be reproduced from its text, write a "Question:".

1. Push within the hour: the pure statistic (section 2's `E_row` and `E_share`) with its exact tests (section 11.1).
2. Then the gate in `multinomial`, then in `ordinal`, whose pairs need the full covariance of the cuts, not the diagonal.
3. `coef` stays under today's test. `class` and every `p_<class>` open and shut together. The reason stays `not_identified`.
4. The stream tests of section 11.2, the docs of section 12, and CLS-04's wording there.
5. Measure the per-row cost of both models beside the code at 4ea9419cb (instruction counts under Valgrind;
   `cargo test -p rheon-bench` runs the cases). A rise in their budgets is allowed with a `[[raised]]` entry giving the
   measured figure and a CHANGELOG *Performance* line; report anything above 25%.

Not in this task: section 9 (task 919), section 10 (task 924), `glm`. Another session is writing tests for `ordinal.rs`'s
present code (`vm/survivors-d`): keep what you do not need to change where it is, so the two merge.

**Model:** the work is done by Opus at high effort (a subagent, if the session runs on another model), because it is a new gate from a derived design.
Haiku may coordinate and never does the work.

**Read first:** `CLAUDE.md` (hard rules, "Rules for time", "No row counts", "Output-moving speed changes", oracles, style),
`docs/TESTING.md`, and the task's entry in `docs/records/PLAN.md` where it has one.

## Rules

- The container may restart at any time and lose what is running or not pushed. Commit and push at least every 30 minutes,
  marked `(wip)` while unfinished. After any start or restart, fetch `vm/fix-904` and go on from its last commit.
- Push to `vm/fix-904` of `rheon-dev/rheon-work` only. No pull request, no push to another branch or repository, no change under
  `.github/`, no edit of `CLAUDE.md`, no release step.
- **The saved-state layout does not change.** If the task seems to need it, or needs a frozen fixture's check relaxed, or a
  budget raised past what this file allows, stop that part and write "Question:" in a commit message.
- The smallest change that does the task. Suggest anything else in the last message instead of doing it.
- Test first: a test that fails on the code as it is, then the fix. A test on each side of every condition you add. An oracle
  that shares no arithmetic with the code. No fixed row count as a guard.
- Twenty-one other sessions are adding tests for surviving mutants, some in the same modules. Put new tests in files of their
  own, and leave `scripts/mutants_*.toml` alone. No mutation runs.
- Source files stay under 260,000 bytes. Test names and comments state the behaviour. Reader-facing docs name no task number.
- Add a CHANGELOG entry under Unreleased. Leave PLAN.md and PLAN-INDEX.md alone: the coordinator files the task.
- Ask the owner nothing: write "Question:" in a commit message and go on with what does not depend on it. The coordinating
  session, "polars-online", reads the branch every 20 minutes and answers in this file or by a message.
- At the end, on the last commit: `cargo fmt --check`; `cargo clippy --workspace --all-targets -- -D warnings`;
  `scripts/quick.sh --extended --base 4ea9419cb`; `ruff`, `mypy`, and the Sphinx build with `-W`. Say what each printed.
  If restarts keep one from finishing, say so. Delete this file (and `DESIGN.md`, if there) in the last commit.
- Last commit message: `Done:`, what changed, what a user of it sees, counts of tests, every failure, everything assumed
  or not checked. State as fact only what a command's output showed. A fresh reviewer then checks the build and the
  coordinator merges it; nothing here reaches `main` by itself.
