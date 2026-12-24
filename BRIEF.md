# Brief: a saved `ewm_moments` model that will not load (task 968)

A saved state must always load. One of `ewm_moments`' does not. No release has the fault.

Under a window, a row learned late is put among the held rows in stamp order (`crates/rheon-core/src/ewm_moments.rs`, where
`stamp_slot` finds its place), and the code there sets `r.flip = r.first`. A load (`has_shape`) asks that `flip` be a
multiple of `block_rows()`. `first` is any number, so the state just saved is refused: "its running sums have the wrong
shape". Example: a clock window of 10 (blocks of 16), `learn_at` rows at stamps 0 to 29, then one at 25.5 with a `d_clock`
of 0 (first 20, flip 20); save, restore.

1. Push within the hour: the failing test.
2. Decide from the invariants of the stacks (the doc of `Stacks`, `prepare`, `read_stacks`, `stacks_ready`) which value of
   `flip` is right after a late row: one that every reader accepts, that makes the stacks begin again, and that satisfies the
   load's check. Do not weaken the load's check to fit the state. Say in the commit why the value is right, including where
   `first` is itself a multiple of the block, and where the window lies inside one block.
3. Fix it. Then test, over random streams by rows and by clock with late rows, gaps and rows of weight 0: every state saved
   after every row loads, saves back the same bytes, and goes on to the bit as the model that was not saved; and the outputs
   after a late row equal a computation from the held rows directly.
4. Look for the same fault in every other model that keeps rows and accepts late ones: save after a late row, load, go on.
   Search for `insert_run` and `stamp_slot`. Report each model tried; fix no other without a "Question:".

`vm/survivors-o` holds another session's new tests of this module: do not copy them.

**Model:** the work is done by Opus at high effort (a subagent, if the session runs on another model), because a saved state is at stake; the change itself should be a few lines.
Haiku may coordinate and never does the work.

**Read first:** `CLAUDE.md` (hard rules, "Rules for time", "No row counts", "Output-moving speed changes", oracles, style),
`docs/TESTING.md`, and the task's entry in `docs/records/PLAN.md` where it has one.

## Rules

- The container may restart at any time and lose what is running or not pushed. Commit and push at least every 30 minutes,
  marked `(wip)` while unfinished. After any start or restart, fetch `vm/fix-968` and go on from its last commit.
- Push to `vm/fix-968` of `rheon-dev/rheon-work` only. No pull request, no push to another branch or repository, no change under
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
