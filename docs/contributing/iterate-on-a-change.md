<!-- kind: how-to -->
# Iterate on a change

This how-to is for a contributor changing the library, who wants to run
the tests that cover a change while working on it, and the full suite
before a push.

**Run the tests for what you changed while you work, the essentials once
on each wave of two or more merged branches, and every test before each
push.** A task here is one change on its own branch. A wave is the set of
finished branches merged together for one test gate. A wave of one
branch skips the essentials and runs only the full suite before its
push. Each level covers more than the previous one and takes longer. The
essentials and the extended tier are the suite's [two
tiers](../TESTING.md#two-tiers). The times come from the project's development
Mac (14 cores shared with another user's jobs). The last two rows were
measured on 2026-10-11 at the load each gives.

| when | what runs | command | time |
|---|---|---|---|
| after each change, inside a task | the tests that cover the changed paths | `scripts/quick.sh` | seconds to a minute |
| at the end of a task | the same, with the mapped files' extended tests | `scripts/quick.sh --extended`, then the lints (step 3) | a minute or two |
| once on each wave of two or more finished branches, merged together; or each commit, working alone | every check, and the tests' essentials | `scripts/gate.sh` | 48 s in 8 processes at a load of 4; 111 s in 2 at a load of 20; 139 to 191 s in one |
| before every push, always | every check and every test, on the exact commit pushed | `scripts/gate.sh --extended` | 224 s in 6 processes at a load of 8; 487 to 501 s in one |

**Working alone, with no other branch in flight, run the essentials test
gate (`scripts/gate.sh`) on each commit in place of steps 1 to 3, and
merge onto `main` in place of step 4.** The quick loop and the wave serve
parallel branches built in worktree slots (git worktrees kept between
tasks with their own builds). Running a full test gate per branch would
crowd the machine.

## Prerequisites

The steps need a checkout to work in and a machine with room to build:

- A checkout of the repository with its environment built (`uv sync`),
  on a branch for the change. A task works in a [worktree
  slot](use-a-worktree-slot.md), which rebuilds only what the change
  touches.
- The 1-minute load under about 20 (`uptime`), as [Keep the machine's load
  down](../TESTING.md#keep-the-machines-load-down) asks before any build.

## Steps

The steps run from the checkout's root, in the order a task reaches them:

1. **Run `scripts/quick.sh` after each change.** It runs the static
   checks first, the tests that need no build (the writing rules, the test
   tiers, the repository's hygiene), in about half a minute. Then it runs
   the tests that cover the paths the branch changed, and its verdict reads `quick: PASS
   (the mapped tests only; the essentials gate runs on the merged wave)`. To
   see what it would run without running it, add `--dry-run`. It also
   decides whether to rebuild the extension, and says why. Each build is
   stamped (in `.venv`) with a hash of the working tree's linked crates. A
   missing stamp, another tree's, or one of an extension that something else
   has since replaced rebuilds it. A slot reused from another branch
   rebuilds once on its first run (`quick: rebuild the extension: it carries
   no stamp ...`), and an unchanged tree after that does not (`quick: the
   extension is built from this tree's linked crates: no rebuild`).
2. **At the end of the task, run `scripts/quick.sh --extended`.** It adds
   the mapped files' extended tests, and builds its Rust tests with the
   gate's `test-opt` profile (opt-level 1), so the ignored Monte Carlo tests
   finish as they do in the gate; plain `quick.sh` stays on `dev`.
3. **Run the lints, the test gate's non-test checks.** Run
   `uv lock --check` before any `uv run` command, because `uv run` rewrites
   a stale `uv.lock` and would hide lock drift. Then run the Rust checks:
   `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets
   --locked -- -D warnings`. Next run the Python and docs checks:
   `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy`,
   and `uv run --group docs sphinx-build -W -q -E docs/reference
   docs/_build/html`. Because `scripts/quick.sh` invokes `uv run`, verify
   with `git status` that steps 1 and 2 left `uv.lock` unchanged. Each
   check passes with zero findings.
4. **Commit the task, and leave `main` unmerged.** The branch joins the
   next wave ([Merge a wave of branches](merge-a-wave-of-branches.md)).
5. **Before every push, run `scripts/gate.sh --extended` on the exact
   commit pushed.** It runs the static checks first and stops there when
   one fails, before any Rust build. Its last line reads `gate: PASS (the extended tier: the
   full suite, the pre-push check)`.

To check the result, read the test gate's last line. `gate: PASS` names
the tier it ran. `gate: FAIL` names the steps that failed, with the last
25 lines of each.

[What `scripts/quick.sh` runs](../TESTING.md#what-scriptsquicksh-runs)
and [How the test gate runs](../TESTING.md#how-the-test-gate-runs)
describe the two scripts these steps call.
