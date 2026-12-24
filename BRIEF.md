# Brief: the bounded solver says it converged where it has not (task 967)

`solve_qp` in `crates/rheon-core/src/qp.rs` minimises a quadratic under bounds and one equality. It can report `Converged`
at a point that is not optimal and is off the equality. Release 2.2.0 has the same tolerances.

- `h = [1, 0, 0, 1e-17]`, `c = [-3e6, -3e6]`, `0 <= x <= 1e6`, `x0 + x1 = 1e6`, start `[5e5, 5e5]`: returns `[0, 0]`.
- From a regression, through `solve_ridge_qp` with `standardize` on: two orthogonal features of std 1, box `[0, 1]`, sum 1,
  `rhs = [0.3 r, 0.2 r]`. At `r = 1e9` the sum is short by 6e-8; at `r = 3e12` it returns `[0, 0]`.
- In a random search over rows of data, 1 to 5 in 100 solves with a sum left it by more than 1e-6, most with a nearly
  constant column or features' units over 1e6 apart.

What is thought to be the cause: two tolerances are taken relative to one number, `x_scale`, the largest of every scaled
coordinate AND the linear term's norm. The snap to a bound uses `1e-12 * x_scale`, so a feature whose whole box is narrower
than that is snapped; and the exit where a dropped bound blocks again at `alpha = 0` uses `1e-10 * x_scale`. A gradient's
size is not a coordinate's size. Confirm or correct this before you change anything.

1. Push within the hour: a test that fails, with an optimality check of your own (feasibility and the KKT conditions, each
   in the scale of its own coordinate, in exact rationals or against an enumeration of the active sets at small `d`).
2. Derive what each tolerance should be measured against, coordinate by coordinate, and what the solver must check before it
   says `Converged`. The answer must not depend on a feature's units: test that rescaling a column rescales its
   coefficient. Write the derivation in the module's docs, in final form.
3. Fix it. It must still end on degenerate problems (no cycle), and never report `Converged` off the equality or outside the
   box by more than rounding in that coordinate's scale.
4. Where the solver was right, the answer should stay the same to the bit. Measure how many of a wide random set move and by
   how much, and check each that moves by more than 5 ulps against the exact optimum. A frozen saved-state case that moves
   is a "Question:".
5. Measure the cost of a solve beside the old one. Look too at the same pattern elsewhere in the file (`tol_b` near lines
   268 to 319).

Another session adds tests to this module (`qp_mutant_tests.rs` on `vm/survivors-h`), and leaves one mutant for this fix.

**Model:** the work is done by Opus at high effort (a subagent, if the session runs on another model), because it is a correctness bug whose cure must be derived.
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
