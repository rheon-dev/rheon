# Brief: `holt`'s slope on a clock with uneven steps (task 908, FLT-01)

`FINDING.md` beside this file is the review's account with its second run; read it first. `holt`, at its defaults, takes the change
in level over a step, divides by the step, and averages that in at the row's weight whatever the step. A very short step so throws the
trend: on Poisson arrival times the forecast's error is 3 to 100 times what it is without a trend.

1. Push within the hour: failing tests with noise on uneven steps (Poisson arrivals, a bursty clock, steps at the clock's resolution).
2. Derive the weight a slope measured over a step `s` should have, from the model the recursion estimates. The review proposes `w * s`,
   which is the present form wherever the step is constant and needs no special case at a tie; it notes `s^2` for a slope blurred by
   noise alone. Decide by derivation, then by simulation against the best fit of the same model (statsmodels or an exact
   filter with the true parameters), over regular, uniform, lognormal, Poisson and bursty steps, slopes that stand still and that drift,
   half-lives of 20, 50 and 200, uneven weights. On a regular clock the output must not move by more than rounding.
3. Fix `holt.rs` and the fixed starts in `holt/ets.rs`, damped trends included. See what the seasonal forms do with a step.
   The docs' equations and the header's claim about irregular clocks must say what the code then does.
4. Zero weights, null targets, ties in the clock, `gap_cap`, late rows and a step of 1e-300 each keep their rule; chunks and
   save-and-load stay equal to the bit.
5. Look for the same pattern, a change divided by a step and then averaged at the row's weight, in the other models. Report; fix none.

**This moves the output of a released model.** That is wanted, and the owner is asked before it is merged; the build must make the
question easy to answer. A model saved by 2.2.0 must load, save again to bytes that load the same, and go on without a NaN, a null
that neither build gives, or a jump that the new definition does not explain. Do not regenerate or relax a frozen fixture: leave
those tests failing, name each in the last message with its largest move, and measure over many states saved by the 2.2.0 wheel
(`pip download rheon==2.2.0`) how far the first predictions after loading move and how soon they agree with a model that never
stopped. Draft the paragraph for `docs/records/STATE-CONTINUATION.md` in the last commit message, not in the file.

**Model:** the work is done by Opus at high effort (a subagent, if the session runs on another model), because the weight must be derived, and a released model's output moves.
Haiku may coordinate and never does the work.

**Read first:** `CLAUDE.md` (hard rules, "Rules for time", "No row counts", "Output-moving speed changes", oracles, style),
`docs/TESTING.md`, and the task's entry in `docs/records/PLAN.md` where it has one.

## Rules

- The container may restart at any time and lose what is running or not pushed. Commit and push at least every 30 minutes,
  marked `(wip)` while unfinished. After any start or restart, fetch `vm/fix-holt` and go on from its last commit.
- Push to `vm/fix-holt` of `rheon-dev/rheon-work` only. No pull request, no push to another branch or repository, no change under
  `.github/`, no edit of `CLAUDE.md`, no release step.
- **The saved-state layout does not change.** If the task seems to need it, or needs a frozen fixture's check relaxed, or a
  budget raised past what this file allows, stop that part and write "Question:" in a commit message.
- The smallest change that does the task. Suggest anything else in the last message instead of doing it.
- Test first: a test that fails on the code as it is, then the fix. A test on each side of every condition you add. An oracle
  that shares no arithmetic with the code. No fixed row count as a guard.
- Twenty-five other sessions are adding tests for surviving mutants, some in the same modules. Put new tests in files of their
  own, and leave `scripts/mutants_*.toml` alone. No mutation runs.
- Source files stay under 260,000 bytes. Test names and comments state the behaviour. Reader-facing docs name no task number.
- Add a CHANGELOG entry under Unreleased. Leave PLAN.md and PLAN-INDEX.md alone: the coordinator files the task.
- Ask the owner nothing: write "Question:" in a commit message and go on with what does not depend on it. The coordinating
  session, "polars-online", reads the branch every 20 minutes and answers in this file or by a message.
- At the end, on the last commit: `cargo fmt --check`; `cargo clippy --workspace --all-targets -- -D warnings`;
  `scripts/quick.sh --extended --base c6946bbe3`; `ruff`, `mypy`, and the Sphinx build with `-W`. Say what each printed.
  If restarts keep one from finishing, say so. Delete this file (and `FINDING.md` and `DESIGN.md`, if there) in the last commit.
- Last commit message: `Done:`, what changed, what a user of it sees, counts of tests, every failure, everything assumed
  or not checked. State as fact only what a command's output showed. A fresh reviewer then checks the build and the
  coordinator merges it; nothing here reaches `main` by itself.
