<!-- kind: record -->
# How the coordinator and its workers run

Moved verbatim from CLAUDE.md on 2026-11-14 (the user: cut the size of the
docs read most), so every session loads a short summary and this file holds
the detail and the reason for each rule. CLAUDE.md's "Workflow" section is
the summary.

## Worker rules learned the hard way (from the coordinator's notes, 2026-11-20)

- **The gate.** Never pipe `scripts/gate.sh`, run it inside a monitor, or chain
  `gate && commit`. Read `GATE EXIT 0` from its log in a separate command, and never
  commit in a checkout a running gate reads: a pipe hid a failed exit, and a commit
  under a running gate changed what it tested.
- **Git.** No squash, no rebase of a merged branch: a worker's squash once reverted a
  merge. No `git commit -a` after a merge: it commits conflict markers as resolved, so
  check `git status` and grep for markers first. Before reporting, compare `git diff
  --stat main...<branch>` with what the report claims.
- **Never share `target/` with a clone.** A clone building into another checkout's
  `target/` overwrites its artifacts, and that checkout's gate then tests the wrong binary.
- **Main's build, shared.** To run a test against `main` (the "before" side of
  a test written first, the control side of an ABBA), do not build `main` in
  the slot: switching the sources and back costs two rebuilds of every crate
  the branch touched. `scripts/main_wheel.sh <sha> [dev-wheel|release]` builds
  main's wheel once per commit into `.claude/coord/wheels/<sha>-<profile>/` in
  the main checkout, in a worktree of its own kept warm between commits, under
  a lock so two callers never both build it; a second caller reuses it.
  `--venv` adds a venv with the dev group and that wheel and prints its
  python: `"$(scripts/main_wheel.sh "$(git rev-parse main)" dev-wheel
  --venv)" -m pytest tests/test_x.py` runs the slot's tests against main's
  package. Use `release` for a timing, `dev-wheel` (the same bits) for a
  test. Delete `.claude/coord/wheels/<sha>-*` of commits no one needs at the
  next `clear_caches.sh`.
- **Evidence.** Never `| head` a check that is meant to be complete. A `cargo test`
  filter that matches nothing exits 0, so grep the test count when a run is evidence.
  Print proof that a feature activated (a counter, a path taken) before trusting a green
  number.
- **Batches.** Write a batch's tests first and run them on the old build to see each fail;
  fix them all; run the tests once; commit per batch, naming the findings.
- **Re-measure a premise.** Before acting on a plan row, measure its premise again at
  HEAD; test a numeric fix under short, long and no decay; time a speed change against the
  last release's wheel as well as against `main`.
- **Profile and diff before bisecting performance regressions.** Never start a regression
  hunt with `git bisect` across Rust LTO (`codegen-units = 1`) commits: each checkout costs
  5–15 minutes to rebuild and still leaves you profiling afterward to find the function and
  fix. Build only the two endpoints (`baseline` and `head`) once, fan out deterministic
  `valgrind --tool=callgrind` runs across cores (low RAM, immune to CPU load), diff
  per-function self and inclusive `Ir`, cluster cases that share growing callees or
  identical per-row deltas, and attribute commits directly via `git diff` / `git log -S` /
  `objdump` (paired `callee: 0 -> +X` and `caller: -X` flags lost inlining immediately;
  `--dump-instr=yes` exposes `cmov`/spill regressions in seconds). Bisect only over
  filtered first-parent merges, on one representative case per cluster, when an indirect
  codegen/layout cascade hides the culprit or a brief explicitly asks for the merge commit.
  Keep wall-clock ABBA strictly separate from builds (single pinned core, quiet host,
  default + 64-byte aligned layouts).
- **CLI rebuilt without the wheel.** `cargo build -p rheon-cli` or `cargo test` does not
  rebuild the Python extension (`rheon-py`). Before running any Python test or CLI-vs-wheel
  comparison after editing Rust, rebuild the wheel (`scripts/quick.sh` or `maturin develop`)
  so Python does not silently run against a stale `.so`.

Iterating (task 245; docs/TESTING.md, "Iterating" and "Caches and when to
clear them"): workers run `scripts/quick.sh` while iterating and finish
with `scripts/quick.sh --extended` plus the lints, not a full gate, and
never merge `main` unless asked. The coordinator merges each wave of
finished branches onto an `integration` branch cut from `main`, regenerates
any generated files that conflict (fixtures, goldens, the API snapshot)
once, runs ONE essentials gate, and fast-forwards `main` on PASS; a failure
is mapped to a branch by the files it touched (`scripts/slot.sh overlap`)
or bisected over the wave's merges (the user, 2026-10-26: parallel gates
and the re-gates of conflicting merges were the agents' two bottlenecks).
A wave of one branch skips `integration` and the essentials gate: it merges
onto `main` (a fast-forward where it can be) and the full tier runs once, on
that sha, before the push (the user, 2026-11-03: "why bother with an
integration branch").
`scripts/gate.sh` takes one of two machine-wide tokens and waits for one
(`POLARS_ONLINE_GATES`, now `RHEON_GATES`). The full tier runs, always, before every push to `main` on
the exact sha. A worker or cloud session pushing a `vm/*` branch runs
`scripts/quick.sh --extended` and the lints on the pushed sha, never the full
gate (the user, 2026-11-23: "Agents should test their changes but not a full
gate"): the coordinator's gate before `main` covers the rest.
Run at most two building agents at once on this machine -- three while the
1-minute load stays under about 20 (the user, 2026-11-07) -- each with
`CARGO_BUILD_JOBS=6`, pytest at `-n 4` and the gate at `GATE_WORKERS=4`;
a local `cargo mutants` runs alone, under `.claude/coord/mutants.lock`;
check `uptime` first and wait above a load of about 20 (docs/TESTING.md,
"At most two agents": four parallel mutants runs at a load of 88 panicked
the Mac twice, 2026-10-27/28). Coordination files -- briefs, the queue,
the worker rules, survivor lists -- live in `.claude/coord/` (locally
excluded), never under `/tmp`, which a restart empties. A worker gets a
worktree slot, not a fresh worktree (task 248; docs/TESTING.md, "Worktree
slots"): the coordinator runs `scripts/slot.sh take <branch> main`, starts
the worker without `isolation`, told to work only in that path, and runs
`scripts/slot.sh give <n>` after merging; a warm slot rebuilds the tests in
23 s and the dev wheel in 6 s where a fresh worktree takes 79 s and 145 s. **Keep slots warm, and give
each worker the nearest one** (the user, 2026-12-12: "Make sure that this is a
repo rule"). A given-back slot's `target/` is deleted only when free disk is
under 50 GB; at 50 GB or more it stays (lowered from 100 GB by the user on
2026-12-15: "You can go down to 50gb free if it speeds up builds"), because the next worker's build is
then incremental. And the coordinator gives a new worker the free slot whose
last branch is closest to its work, in area and base, not the lowest free
number: cargo rebuilds by file timestamp, so a checkout far from the slot's
last tree rewrites many timestamps and our crates recompile even where the
content is the same. Measured on 2026-12-12, when every given-back slot had
been cleared at 174 GB free: six workers' logs held 69 builds and 183
minutes of compiling, about a third of their time, with 22 builds over two
minutes (a cold slot's wheel took 4 min 20 s, a warm one 8 s to 1.5 min),
while dependencies stayed cached and only our own crates rebuilt. Nobody runs a full
`cargo mutants` pass locally (the user, 2026-10-11: "Every task seems to
spend a lot of time waiting for mutants", then "we need a thorough mutants
check to run the smallest number of times"): the one thorough check is CI's
changed-lines pass on the push, sharded across runners and free; its
survivors are a follow-up batch, and a fix is checked locally only with an
`--in-diff` of the fix itself (`--copy-target=true --test-tool nextest`).
So push each merged, gated wave as it lands (the user, 2026-10-12: "Yes"
to it): a push needs the full gate on the exact sha and no open bug, and
then no further word; small pushes keep each CI mutants pass short and its
survivors fresh. Dispatching a release still needs the user's explicit
word, and its PyPI approval is always the user's click. Workers lean on activation tests instead. After each push
wave and its branch and worktree cleanup, run `scripts/clear_caches.sh
--worktrees` (or whenever free disk is under 50 GB). sccache stays off:
from a new worktree path a third of the crates miss its cache, so it is
slower there; `POLARS_ONLINE_SCCACHE=1` (now `RHEON_SCCACHE=1`) turns it on for one checkout.

Amended 2026-11-14 (the user: "a too", on the coordinator's count of the day's
gates): a wave pushed at once gets the full tier only, on the exact sha; the
essentials gate on `integration` runs only when the wave waits before its push,
since the full tier re-runs everything it does. Budget tightenings from CI's
counts ride with the next wave rather than taking a gate of their own. Workers
run fmt and clippy `--all-targets` before `scripts/quick.sh --extended`, and
that once, at the end.

## Worker brief (2026-12-15)

Every brief carries these, each from a cost the coordinator paid on 2026-12-14/15:

- **Scratch only in `.claude/coord/<task>/`**, never in a slot's tree. A scratch
  `crates/rheon-bench/examples/p746.rs` left untracked in a slot was compiled by the
  gate's clippy and failed it (14 minutes). `scripts/coord_check.sh` now flags untracked
  files under `crates/ python/ tests/ scripts/ docs/` in a taken slot; run it before a gate.
- **Extension and CLI tests count only in the slot that built the branch.** A doc test
  run with another slot's venv met a different build (schema 75 against 74) and failed
  for nothing. A worktree with no build of its own runs the static, script and doc tests.
- **No `uv sync`, `uv run` or `maturin` outside a slot.** A bare `uv run` in a fresh
  worktree started a full release build. Borrow a slot's venv with `--no-sync` for static tests only.
- **The final `quick.sh --extended` runs on the final commit**; any fix after it re-runs
  it (it is mapped, so cheap). A doc fixed after the last run and checked by one file
  left an unverified tree.
- **Name the garch `vol02` skip until PLAN 749 lands**: `quick.sh --extended` runs ignored
  Rust tests at opt-level 0, and its Monte Carlo ran over 36 minutes, twice.
- **A third builder only when the 5-minute load is under about 15 and one of the three is
  light** (a doc, a script, a timing by instruction counts). Three builders took it to
  45-50 and a terminal-progress test failed under it. While others build, measure by
  instruction counts, not wall time.
- **macOS CI legs run only on a manual CI dispatch, the weekly schedule, a release and the
  push of a version with no tag yet.** Any other push's CI has none; waiting on one for a macOS read cost about an hour.
- **The smallest change that does the task, and a complete report** (2026-12-22, for the
  5.6 models). Suggest any other change instead of making it. The report lists every
  change made, and everything that failed, was assumed, or was not read or tested; it
  states as fact only what a command's output showed.
- **Run independent slow checks side by side**, within the load rule and the job limits
  above, and never drop or shorten a check to save time (2026-12-22, for the 5.6 models).

## Before each push (task 459, review A5)

1. The full tier on the exact sha (above).
2. `uv run python scripts/ci_status.py <sha of the last push>`: every job of
   every workflow on the commit before this one, read from `gh run list
   --commit` and `gh run view --json jobs`. It exits 0 only when every job
   completed with success (or was skipped by its workflow's `if:`). A
   failure, a timeout or a cancelled job is exit 1; a run still queued or in
   progress, or none yet, is exit 2: wait for it, or say in the push's
   report that it was pending. A cancelled job says nothing about that sha
   (a later push cancelled it): read the workflow's last completed run
   before pushing past it. The one red it does not count is a Budgets job
   whose only complaint is a budget to tighten, which rides with the next
   wave (`--strict` counts it too).
3. Push only when step 2 is 0, or its failures are understood and the push
   fixes them (say which, and check the next run's jobs the same way). Why:
   from 2026-11-16 CI on main was red for about two days. All four Windows
   legs failed on eight runs and nine more were cancelled before a Windows
   leg reported (it reports about 90 minutes after a push), while Budgets
   was red on the same shas for tightenings that ride, so a red CI read as
   the expected one. The two failures (`os.getloadavg` in
   `compare_outputs.py`, a 0/0 from Windows' 15.6 ms CPU clock in
   `test_scaling.py`) now each have a test that fails on the Mac:
   `tests/test_platform_calls.py` walks `scripts/` and `tests/` for
   POSIX-only calls outside a platform guard, and `tests/test_scaling.py`
   runs its checks on a stepped fake clock.

## Speed claims (task 459, review A7)

A speed figure that goes into the CHANGELOG, PLAN or a decision is held to
three things before the merge that carries it, not after the push:

1. **x86 before the merge.** Every change claimed as faster, and every change
   to memory layout or call structure on a per-row path, is timed on x86-64
   (the VM) before it merges: the VM's time, not only CI's instruction
   count. The counts are a proxy that has failed both ways here (task 413:
   +5% instructions, 14-17% fewer cycles; 452b: +0.46% instructions, time
   0.87-0.89; 448's `hmm`: -6.4% instructions, 7% slower), and the two
   platform-worse changes that reached main (421: x86 grouped 0.80-0.92;
   450: +19% instructions and k=200 1.17 slower on x86, reverted) were both
   found after the push. A change that is slower on either platform does
   not merge as a speed change (the "no platform worse" rule).
2. **Both layouts.** Each platform's figure is read under the default
   layout and under the aligned one (every function aligned to 64 bytes); a
   slowdown counts only if it persists across both, a gain is quoted as the
   range the two give.
3. **The control's spread with every ABBA.** Each ABBA runs an
   identical-binary control beside the two builds (the shared harness does,
   `vm-tools/abba/abba.py`) and its result is quoted with the control's
   spread: "1.06 (identical binary 0.97-1.04, load 6)". A figure inside the
   control's spread is "no measurable change", not a gain or a loss. At the
   loads this machine runs under, the control has read +-3% to +-6.5%, so
   the many 1.02-1.08 figures the review found were inside it.

Measure the case a user has: a decaying spec, not `lam=1`, at the default
solve schedule. How time and memory are read is in
[PERFORMANCE.md](../PERFORMANCE.md).

A CHANGELOG line that has only arm64 figures says "on arm64"; one with both
platforms gives both. The review's list of lines that named no platform
(`rls`, `kalman`, `ew_cov`, `ewridge` in 1.6.0) is corrected in the
CHANGELOG.

## Cloud sessions and mutant waves (2026-12-25)

Operational lessons from the 2026-12-23..25 cloud sessions (`vm/*`) and mutant waves:

- **Diff against `--base <brief-sha>` on cloud branches.** When a cloud branch
  bases on a wave ahead of `main`, default `scripts/quick.sh` diffs against
  `main` and runs the whole wave; pass `--base <brief-sha>` so only the task's
  changes are mapped.
- **Keep coordination artifacts out of merges.** Before committing a merge of
  a cloud or survivor branch, remove root working files (`BRIEF*`, `NEXT-*`,
  `REVIEW*`, `ANSWER-*`, `EXCEPTION-*`, `TESTS-REVIEW*`, `*.patch`, prototype
  scripts), inspect `git status` and the diff, and accept tests-only branches
  (via `merge-surv.sh` or equivalent) only when they touch tests, mutant
  lists, and `.claude/coord/survivors/`. Review every new `mutants_equivalent/`
  and `mutants_tolerated/` entry for a real mathematical reason (no copied
  arithmetic).
- **Check `#[cfg(test)]` guards and stale calls after merges.** Resolving
  conflicts in modules or test files can drop a closing brace or `#[cfg(test)]`
  attribute (which also breaks `libm_audit`); inspect both sides, compile, and
  run the touched crate's full `cargo test` and `clippy` after each group of
  merges, since branches cut from `main` or an earlier wave may call changed
  signatures.
- **Survivor scope and log verification.** Never ignore "delete field"
  mutants (`cargo-mutants` emits them too), and never hand library code fixes
  to a tests-only survivor session. Never pass a second filter after `--` to
  `cargo test` (cargo refuses the invocation and every mutant reads as
  "caught"): verify mutant logs and prove a sample against failing/passing runs.
  For `rheon-py` mutation testing on Linux (`/proc`), use a test reach map
  (`tests.json`) and a resumable sharded runner rather than running the full
  Python suite per mutant.
- **Separate worktrees for chained batches; build binaries once.** When handing
  a new batch to a session whose final checks still run, tell it to work in a
  separate worktree beside them. Locally and in CI, pre-build Cargo test
  binaries once before launching pytest workers (`tests/cargo_build.py` /
  `RHEON_TEST_BINARIES`) and keep `OMP_WAIT_POLICY=PASSIVE` (`tests/conftest.py`)
  so OpenMP threads sleep instead of spinning during parallel GBDT runs; run a
  non-`--release` wheel build against the Python suite before a release to
  exercise `debug_assert!`s.
