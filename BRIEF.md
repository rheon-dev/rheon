# Brief: `ew_class`'s first rows (task 908, CLS-02)

This branch's first work (968, 977, 978) is under review here: leave its commits as they are and build on top. If its closing checks still run,
let them finish and push their `Done:` commit first or beside this.

`FINDING.md` beside this file is the review's account with its second run; read it first. `ew_class` serves from row `k + 1` of the whole
stream, before any class has a usable covariance: the class that occurs is given under one in a million on a tenth to a quarter of
the first rows served, and a declared class not yet seen exactly 0.

1. Push within the hour: failing tests of both faults, against the running class shares and against the true probabilities.
2. Design first, then build. Write `DESIGN.md` on this branch and push it with "Question: design ready" in the message; a reviewer reads
   it within the hour. Go on with what you recommend meanwhile. Weigh at least:
   (a) the posterior predictive density (a multivariate Student t with the class's own effective rows), which widens by itself and
   tends to the present Gaussian as rows come; (b) a class's Gaussian served only where its own effective rows allow the shape asked for,
   and the pooled or diagonal shape before that; (c) a prior share for a declared class not yet seen. Under a short half-life a class's
   effective rows never grow, so say what each form does for good there, not only at the start.
   Judge by log loss and calibration out of sample, first 50, 200 and 1,000 rows and settled; 3, 6 and 12 features; `"full"`,
   `"tied"`, `"diag"`; half-lives of 20, 100 and none; many short groups; a class that comes late, and one that leaves.
   The oracle for (a) is scipy's `multivariate_t` with the conjugate posterior's parameters, from the reference you cite.
3. No fixed row count as a guard. A gate withholds only what more rows would cure. A prediction that is better than the class shares
   should be served.
4. Measure the cost a row, and the state's bytes (it should not grow).
5. `precision_prior` in raw units (CLS-03 in the review) is not this task; keep it as it is.

`vm/survivors-r` holds another session's new tests of `ewclass`: change its present code only where you must, so the two merge.

**This moves the output of a released model.** That is wanted, and the owner is asked before it is merged; the build must make the
question easy to answer. A model saved by 2.2.0 must load, save again to bytes that load the same, and go on without a NaN, a null
that neither build gives, or a jump that the new definition does not explain. Do not regenerate or relax a frozen fixture: leave
those tests failing, name each in the last message with its largest move, and measure over many states saved by the 2.2.0 wheel
(`pip download rheon==2.2.0`) how far the first predictions after loading move and how soon they agree with a model that never
stopped. Draft the paragraph for `docs/records/STATE-CONTINUATION.md` in the last commit message, not in the file.

**Model:** the work is done by Opus at high effort (a subagent, if the session runs on another model), because it is a design for a model's first rows, and a released model's output moves.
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
- Twenty-five other sessions are adding tests for surviving mutants, some in the same modules. Put new tests in files of their
  own, and leave `scripts/mutants_*.toml` alone. No mutation runs.
- Source files stay under 260,000 bytes. Test names and comments state the behaviour. Reader-facing docs name no task number.
- Add a CHANGELOG entry under Unreleased. Leave PLAN.md and PLAN-INDEX.md alone: the coordinator files the task.
- Ask the owner nothing: write "Question:" in a commit message and go on with what does not depend on it. The coordinating
  session, "polars-online", reads the branch every 20 minutes and answers in this file or by a message.
- At the end, on the last commit: `cargo fmt --check`; `cargo clippy --workspace --all-targets -- -D warnings`;
  `scripts/quick.sh --extended --base 7c6fbc587`; `ruff`, `mypy`, and the Sphinx build with `-W`. Say what each printed.
  If restarts keep one from finishing, say so. Delete this file (and `FINDING.md` and `DESIGN.md`, if there) in the last commit.
- Last commit message: `Done:`, what changed, what a user of it sees, counts of tests, every failure, everything assumed
  or not checked. State as fact only what a command's output showed. A fresh reviewer then checks the build and the
  coordinator merges it; nothing here reaches `main` by itself.
