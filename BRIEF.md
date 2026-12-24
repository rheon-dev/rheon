# Brief: five small faults before the release (tasks 1003, 1013, 1006, 1008, 1000)

Your last task is received: its review runs beside this. Leave those commits as they are; if the review asks for changes,
they come to this branch and go first. Work on top of them, one commit a task, its number in the message.
The entries below are the coordinator's (your branch's PLAN.md does not have them).

Reproduce each in the crate first. One that does not reproduce: say so with what you ran, and go on.

1. 1003. **`arf` at a budget one byte under two smallest trees refuses its own saved state** (from the reading of the survivors' lists, 2026-12-24; not run against the crate). With a cap of the overhead plus `2 * min_tree_bytes - 1` a member, the main tree's leaf wakes at row 1,052, `reserved_bytes` passes the cap by one and the load's check fails: `split_caps` gives half where `try_spawn_background` left the rest. Classifier 1,502 against 1,501, regressor 3,260 against 3,259. Rule 5 (a): before 2.3.0. S.

2. 1013. **`hmm`'s restore accepts a state under `smooth_span` without its smoother** (from the survivors' work, 2026-12-24). `smoother_ok` reads a missing smoother as right where `smooth_lag()` is None, which it is under a span too: the restored model emits 6 outputs a row where `n_outputs()` says 8. Only a damaged state can hold it. Refuse it, with a test on each side. XS, before 2.3.0.

3. 1006. **`sup_abs_bm_isf` never returns at a level of 1e-323 or less** (from the reading of the survivors' lists, 2026-12-24; not run against the crate). A quarter of the level underflows to 0, the start is infinite, and halving it leaves it so. `corrchange` reaches it with `crit` given and no floor on `alpha`. S.

4. 1008. **A late row whose fast weight underflows teaches the slow health memory zeros** (from the reading of the survivors' lists, 2026-12-24; not run against the crate). `FeatureHealth::update_aged` reads the row as zeros where the fast weight is 0, though the slow weight is above 0: a row 1,200 fast half-lives late. Judge the row by its own weights. S.

5. 1000. **`sgt::tests::a_bin_without_hessians_holds_the_moments_of_one_that_has_them` fails on x86-64 Linux** (seen by the `holt` session, 2026-12-24, on a tree without its change). A `w2` near 37 is 1.4e-14 off against an absolute 1e-14: two last places. State the tolerance in ulps of the value. Before the next push to `main`. S.

- 1003: a state the model saved must load. Find why the two rules differ and make them one; do not loosen the load's check
  past what the running model can hold. A test walks the budget through every byte around two smallest trees, both models.
- 1008: a released model's numbers may move in a late row whose weight underflowed: say how far and in which case.
- 1000: only the test changes. Its tolerance is stated in ulps of the value compared, the smallest that passes here and on arm64
  (the coordinator runs it there).

**Model:** the work is done by Opus at high effort (a subagent, if the session runs on another model), because these are correctness bugs, one of them in saved states.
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
