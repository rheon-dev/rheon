# Brief: a window's growth that its budget does not count, and the perceptron leaf's overshoot (tasks 998, 982)

Your last task is received: its review runs beside this. Leave those commits as they are; if the review asks for changes,
they come to this branch and go first. Work on top of them, one commit a task, its number in the message.
The entries below are the coordinator's (your branch's PLAN.md does not have them).

1. 998. **A late row grows a window's snapshot and `window_budget` does not count it** (from 909's STA-02, 2026-12-24; in 2.2.0 too; rule 5 (a)). `Snapshots::absorb_late` hands a row learned late under `label_clock` to the snapshots after it. Where one of its targets is null and the others are not, a snapshot takes a second Gram, and `Limit::held` keeps the old count. A load counts the ring afresh. Six streams of 150 rows (`ewridge`, two targets, 30% of one null, a window of 40), budgets from 0.001 to 0.06 MiB, 240 runs of each: under `refuse` the load turned away 18 states the bank had saved, naming a larger budget as the remedy; under `thin` the loaded ring thinned at once in 30, and its predictions part from the bank's that was never saved (a `lasso` read 2.54 for 1.18 on the next row). At the default 256 MiB only a window near it is reached. Count the growth as it comes: the live bank then thins or refuses some rows sooner than 2.2.0 did, which moves its numbers under `thin`, and the shadow that refuses a chunk before it is learned must count it too. Writing `held` in the state instead changes the layout. S to M. Decided (2026-12-24): count the growth as it comes, since the budget is a promise about memory and rule 5 (a) has no exception; `held` stays out of the state.

2. 982. **The trees' perceptron leaf overshoots by the square of a wild target** (975; in 2.2.0). `hoeffding_tree_regressor`, one target 1e6 off: predictions reach 9e8. Also `hat_regressor`, `amrules`, `online_bagging_regressor`; `arf_regressor` to 2e4. `leaf_linear.rs` takes the step in the old spread and reads it in the new. S.

- 998: the decision is made: count the growth as it comes. Hold that the count kept equals a recount of the ring after every row;
  that a row's growth is known before it is taken in, so `refuse` refuses that row; that thinning is the same for any chunking;
  and that every state saved loads and goes on to the bit. It touches a hot path: measure a windowed row's cost before and
  after (`cargo test -p rheon-bench`, Valgrind).
- 982: derive the step that is right for a leaf whose spread the row itself moves, write it in `DESIGN.md` with a table (clean, one
  target 1e3, 1e6 and 1e9 off, features the same, half-lives 30 and none; error over the clean stream's, by blocks after the row),
  and push that with "Question:" before building: it moves released models' predictions, so the coordinator has it reviewed.
  Clean streams must not get worse. 998 goes on meanwhile.

**Model:** the work is done by Opus at high effort (a subagent, if the session runs on another model), because both are correctness bugs in released models, one of them in saved states.
Haiku may coordinate and never does the work.

**Read first:** `CLAUDE.md` (hard rules, "Rules for time", "No row counts", "Output-moving speed changes", oracles, style),
`docs/TESTING.md`, and the task's entry in `docs/records/PLAN.md` where it has one.

## Rules

- The container may restart at any time and lose what is running or not pushed. Commit and push at least every 30 minutes,
  marked `(wip)` while unfinished. After any start or restart, fetch `vm/fix-967` and go on from its last commit.
- Push to `vm/fix-967` of `rheon-dev/rheon-work` only. No pull request, no push to another branch or repository, no change under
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
