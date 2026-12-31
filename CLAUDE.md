# rheon

Streaming / online regression models for Polars. Rust core, exposed as
(1) a chunk-fed Python "model bank", which also takes a `LazyFrame` and chunks
it, and runs as a streaming `LazyFrame` plan; and (2) a standalone Rust CLI for
deployment. Runs on data that does not fit in memory. Every surface streams:
the expression plugin was removed in task 85 because polars hands a stateful
user expression its whole column, which is the opposite of the point.

**Read `docs/records/PLAN.md` before doing anything.** It is the source of truth for the
design and the task list. A finished task moves to `PLAN-INDEX.md` as one line; add
decisions there, not in chat. Workers should `grep` their task numbers and read
only the relevant task entries and decision sections in `PLAN.md` (checking
`docs/records/PLAN-INDEX.md` only when tracing a cited completed task) rather
than loading the whole file into every turn.

## Stack

- Rust (stable), Cargo workspace. Linear algebra: `faer`. Serialization: `serde` + `rmp-serde`.
- Python bindings: `pyo3` + `pyo3-polars`, built with `maturin`.
- Python: 3.12+, managed with `uv`. Polars version pinned in `pyproject.toml`
  and `Cargo.toml` — they must match.
- Dev on macOS (arm64); deploy on macOS and Windows. Never use platform-specific code paths
  without a cfg-guarded fallback.

## Layout

```
crates/rheon-core/    pure Rust models, NO polars dependency, exhaustively unit-tested
crates/rheon-polars/  Rust-side integration: the model bank over Arrow chunks (a polars adapter
                       builds one from a frame), and the runner over parquet streams
crates/rheon-cli/     binary: parquet in -> parquet out, config from TOML
crates/rheon-py/      pyo3 + pyo3-polars: the Python ModelBank class
crates/rheon-testkit/ tests only: rheon-core's state decoding, compiled once for its test binaries
python/rheon/  Python package (thin wrappers, frame namespaces)
tests/                 pytest (Python) — integration, invariance, oracle tests
docs/records/PLAN.md   design + task list
docs/reference/        Sphinx API reference over the docstrings (RST dialect); -W in gate and CI
docs/EXTENDING.md      every place a new model touches, with the test that catches each omission
```

## Commands

```
uv sync                                  # Python env
scripts/gate.sh                          # the essentials: each commit while a task is in progress
scripts/gate.sh --extended               # everything: before EVERY push to main, always
cargo test --workspace --exclude rheon-py   # Rust essentials only (rheon-py has none; see ci.yml)
cargo test --workspace --exclude rheon-py -- --include-ignored   # every Rust test
maturin develop --release -m crates/rheon-py/Cargo.toml
uv run pytest -x                         # every Python test (downloads/generates data on first run)
HYPOTHESIS_PROFILE=essential uv run pytest -m "not extended and not soak"   # Python essentials
uv run --group docs sphinx-build -W docs/reference docs/_build/html   # API reference (gate + CI)
cargo run -p rheon-cli -- --config examples/bank.toml
scripts/quick.sh                         # inside a task: tests for what the branch changed (dev-wheel build)
scripts/gate.sh --serial                 # either tier in one process (the gate runs tests in parallel)
scripts/clear_caches.sh --worktrees      # build caches: after each push wave, or under 50 GB free
scripts/slot.sh take <branch> [<base>]   # a warm worktree slot for a task (give / list / overlap)
scripts/budgets.py check|raises|apply    # performance and memory budgets (budgets.toml)
scripts/oracles.py check|raises|apply    # the oracle ledger (oracles.toml): each grid's error only tightens
uv run python scripts/oracles.py rerun   # the oracle grids whose hashes the gate's guard says moved
```

Workflow (the detail and each rule's reason: `docs/records/AGENT-WORKFLOW.md`):
- Workers iterate with `scripts/quick.sh` and finish with `scripts/quick.sh --extended`
  plus the lints, never a full gate, never a merge of `main` unless asked. The same holds
  for a cloud session's push of a `vm/*` branch: `quick.sh --extended` and the lints on
  the pushed sha, never the full gate (the user, 2026-11-23: "Agents should test their
  changes but not a full gate").
- The coordinator merges a wave of 2+ branches onto a branch of its own, `wave-YYYY-MM-DD`
  (below); a wave of one merges onto `main` directly. **The full tier runs before every push
  to `main`, on the exact sha**, and is the only gate a wave pushed at once gets; the
  essentials gate runs on the wave branch only when
  the wave will wait before its push (the user, 2026-11-14). Budget tightenings from CI ride
  with the next wave, never a gate of their own. A gated wave with no open bug is pushed
  without asking. A release dispatch needs the user's word; PyPI approval is the user's click.
- At most two building agents (three while the 1-minute load is under about 20), each with
  `CARGO_BUILD_JOBS=6`, pytest `-n 4`, `GATE_WORKERS=4`; check `uptime` first.
- No local full `cargo mutants`: CI's changed-lines pass is the one check; a survivor fix
  is checked locally only by `--in-diff`, alone, under `.claude/coord/mutants.lock`.
- Coordination files live in `.claude/coord/`, never `/tmp`. Workers get a slot
  (`scripts/slot.sh take <branch> main`, `give <n>` after the merge), not a fresh worktree:
  the free slot nearest the work in area and base, its `target/` kept warm unless disk is
  under 50 GB (the user, 2026-12-12, lowered from 100 GB on 2026-12-15; `docs/records/AGENT-WORKFLOW.md` has the measurement).
- After each push wave, `scripts/clear_caches.sh --worktrees` (or under 50 GB free). sccache off.

Two tiers of tests (docs/TESTING.md, "Two tiers"; PLAN task 210). The
essentials gate each commit while a task is in progress, for speed of
iteration; **the full tier runs before every push to `main`, always**
(`scripts/gate.sh --extended`: every test but the oracle grids, which
`oracles.yml` runs on every push and a release runs on its own sha, and the
soak), whatever the essentials said, and CI and a release run it too. The defaults are asymmetric: a plain `uv run pytest`
runs both tiers, but a plain `cargo test` skips the extended Rust tests
(`#[ignore = "extended: ..."]`), so the full Rust run is `cargo test --
--include-ignored`.

## Coordinator

The session that spawns agents, merges and pushes. These rules live here, not in a
memory note, because this file is in context every session (the user, 2026-12-14: "we
want rules in places you will remember"). A rule the user states goes here, or in the
section it belongs to, in the same session.

- **Model and effort per agent.** Every spawn passes `model` and `effort`, and its brief
  opens with `Model: <model> <effort>, because <reason>`; `.claude/hooks/agent_model_check.py`
  refuses a spawn that does not.
  - Sonnet medium: mechanical work, merges, template docs, timing runs, budget applies.
  - Sonnet high: reading a profile to find a hotspot; mechanical bit-identical speedups;
    any Sonnet work whose mistakes no gate, test or oracle would catch.
  - Opus high: a `rheon-core` model build without a settled blueprint, a saved-state
    layout (rule 5), a new algorithm, a correctness bug or a slowdown of unknown cause, a
    derivation.
  - Opus medium: a synthesis or cost-benefit write-up; a build whose full blueprint is
    already derived and reviewed, with no saved-state change (on trial from Opus 5.6, the
    user, 2026-12-22: back to high if such builds fail the gate or need rework).
  - Fable high: output moves past 5 ulps, review of a fix's right answer, and
    model-behaviour questions before they go to the user.
  - Haiku: only jobs without judgement (status checks, log and CI reads, listings, file
    moves, lookups), never code, tests, timing or review (the user, 2026-12-14). A cloud
    session's request names model and effort too; Haiku may coordinate it, never do its work.
- **Keep the Mac busy, not overloaded**: two or three workers on the critical path at all
  times, within the load rule above (overload has crashed this machine twice).
- **After every push, read every workflow**: CI, Budgets, Oracles, Mutants, Benchmark,
  CodeQL. A wide Mutants dispatch can hold every runner for hours: split it.
- **2.3.0 waits for every mutant** (the user, 2026-12-24: "I want to kill all the mutants for the next
  release"): each one caught by a test, or on a list with a reason a second reader has checked, in
  code no run had tested before as well.
- **Releases**: no rehearsals, and no `.github/workflows` change between a dispatch and
  its tag. The push of a version with no tag runs CI with macOS, Suites, Budgets and Oracles,
  and the release accepts those four runs instead of its own (its `accepted` job's summary
  says which): wait for all four. Mutants and Benchmark do not start on that push: dispatch
  `mutants.yml` with `continue=true`, and Benchmark, once the four are green, and read the
  mutants before the release: nothing in the release checks that they ran.
  Before that push and before the release's dispatch, cancel older runs still in flight
  (CodeQL stays): on 2026-12-15 a manual CI run and an older push's Mutants held the runners
  and the release sat queued for an hour. Before the release commit is pushed: a last-minute
  fix gets a local `cargo mutants --in-diff`, alone; the suite passes locally on the oldest
  supported Polars; test tools the workflows install are pinned (the user, 2026-12-29).
  Every case slower than the last release gets a named cause before it ships, found by
  profiling both builds and diffing their hot paths, never by bisecting releases
  (the user, 2026-12-14).
- **Bring the user only real trade-offs**: fix obvious defects without asking; a worker
  whose fix needs the user stops and says so. Anything filed upstream is the user's to file.
  What Fable answers from first principles is implemented without asking; only questions
  of taste go to the user (the user, 2026-12-16: "Implement anything that comes from first
  principles, only bring taste based questions to me").
- Never kill a process this session did not start, and never a bare `git stash`.
- **Keep the root checkout on `main`**: after every push to `main`, `git -C <root> merge
  --ff-only rheon/main`, so the CLAUDE.md a session loads at its start is the live one.
  It fell 2,603 commits behind once, and the coordinator ran on the old rules (2026-12-14).
  Check that it took: the root's `HEAD` equals `rheon/main` afterwards, never judged from
  piped output. An untracked file at a path `main` adds aborts the fast-forward; piped
  through `tail -1` the abort read as success, and the root sat 124 commits behind for
  three days (2026-12-17).
- **The root checkout is never worked in**: no edit, commit or branch switch there. A
  `SessionStart` hook (`.claude/hooks/root_sync.sh`) fetches `rheon` and fast-forwards it,
  or warns when it cannot.
- **One uniquely named branch per merge wave**: `wave-YYYY-MM-DD`, and `-2` for a second
  that day. Never a reused name like `integration`: a worker reset that branch under the
  slot holding it, and the coordinator's tree was left behind its own HEAD (2026-12-15).
- **A slot is taken only through `scripts/slot.sh take <branch> [<base>]`**, never by
  `git switch -C` or `git checkout -B` on a branch by hand: those move a branch another
  worktree holds. `take` refuses a branch checked out elsewhere.
- **Workers base on the current `rheon/main`**, and a brief restates any rule newer than
  the worker's base (a branch cut before a rule landed does not carry it).
- **Run `scripts/coord_check.sh` before each merge wave and before each push**: it is
  read-only and exits 1 on any finding (the root off `rheon/main`, a branch in two
  worktrees, a slot whose record does not match its checkout, a taken slot behind on
  CLAUDE.md, untracked files under `crates/ python/ tests/ scripts/ docs/` in a taken
  slot). Fix a finding before the merge or the push; notes are for the next cleanup.
- **Every brief carries AGENT-WORKFLOW's "Worker brief"** (`docs/records/AGENT-WORKFLOW.md`):
  scratch in `.claude/coord/<task>/`, no build commands outside a slot, the final
  `quick.sh --extended` on the final commit, the load rule for a third builder.
- **Know which CI run measures what**: macOS legs run on a manual CI dispatch, the weekly
  schedule and the push of a version with no tag yet; an ordinary push's CI has none (an
  hour was spent waiting on one, 2026-12-15), and a release runs its own only where it
  accepted no run.

## Hard rules

1. **Tests download or generate their own data.** No data files in the repo, ever.
   Use `tests/data.py` (seeded synthetic generator + cached public download). Downloaded
   data is cached under `.cache/` (gitignored); tests needing it are skipped when offline.
2. **Predictions are out-of-sample by construction**: `pred` is computed before the update
   with the current row's target. Any test that finds otherwise is a bug, not a flake.
3. **Chunk invariance**: feeding a stream as 1 chunk or 1000 chunks must give identical
   output. There is a test for this; keep it passing.
4. Models live in `rheon-core` behind the `OnlineModel` trait and know nothing about
   Polars, Python, or clocks-as-columns. Plumbing lives in `rheon-polars` / `rheon-py`.
5. State files are versioned msgpack and must load on both OSes; bump `SCHEMA_VERSION`
   on any layout change. `SCHEMA_VERSION` and every schema a release carried from
   `MIN_SCHEMA_VERSION` / `MIN_BANK_SCHEMA_VERSION` on (`RELEASED_SCHEMA_VERSIONS`,
   `crates/rheon-core/src/lib.rs`) has frozen fixtures (`crates/*/tests/state_fixtures.rs`): the
   current schema's load, continue to the bit and re-save byte for byte; a previous
   schema's load through its loader, continue to the bit and re-save as the current
   schema's fixture bytes of the same case (`state_fixtures/v<N>/`, found by each crate's `build.rs`).
   A layout change cannot land without them, and a fixture must freeze every form a
   layout can take (a test decodes each file and holds the new forms non-empty; review
   5, B1 and D3). Pre-1.0 (the user, 2026-09-14 and 2026-09-28): a state saved before
   the next release need not load, so regenerate the fixtures (`PRINT_STATE_FIXTURES=1`)
   and raise both minimums instead of writing a loader. From 1.0 (decided 2026-10-06,
   PLAN §18 D1): the minimums stay at 1.0's schema, and each layout change from schema
   `N` ships a loader and regenerates the current sets, first copying them to `v<N>/`
   only if `N` shipped in a release; a schema no release carried keeps no set, and a
   state of it is refused by its number (the user, 2026-12-18; PLAN 791). A release
   adds its schema to `RELEASED_SCHEMA_VERSIONS`. A bank
   file carries no package version (one written with it loads, the value passed
   over), so a version bump regenerates no fixture (review 584, P5-10).
   `ModelState`'s variant names are frozen: they are the file's tags.
   A saved state is owed three things, in three tiers (review 584, X1-10):
   (a) always, with no exception possible: it loads, re-saves bytes that load back
   the same, and no field is read under another meaning; a state that fails this is
   a bug. (b) A change that alters no definition (an order of sums, a kernel)
   continues to the bit, or within a measured bound that its CHANGELOG entry states
   and a test holds on a state that reaches it. (c) A change of definition continues
   under the new definition from what the state holds, and its CHANGELOG entry says
   what continues and what restarts; where there is a real alternative (keep the old
   form for old states, or switch), the choice is the user's. Tiers (b) and (c) apply
   whether or not a frozen fixture reaches the change. Each relaxation of the frozen
   fixtures' checks is the user's, numbered and stated in full in
   `docs/records/STATE-CONTINUATION.md` ("rule 5's Nth exception" means its Nth).
   One hundred and nineteen exceptions are there, numbered to the 120th (the 119th comes with
   the change it covers, after 2.4.0); a new one is added there and counted here.
6. No `unsafe` in `rheon-core`. f64 everywhere.
7. Commit after each completed task in `docs/records/PLAN.md`, with the task number in the message.
8. **`n_eff` -- the models' accessor, emitted as `weight_sum` -- means the same thing in
   every model**: the accumulated weight *before* this
   row's update and *before* its own decay. That is what makes `min_weight` portable
   across a bank. `sgd` and `pa` once applied the row's decay first, so `min_weight`
   quietly meant a different number of rows for them; `crates/rheon-core/tests/model_contract.rs`
   now checks every model against the same recursion. **Under a `window_size`, `n_eff` is the
   weight inside the window** -- in the field a model emits, in its `min_weight` gate,
   and in its accessor -- because that is what the fit is read from (review 2026-09-12,
   pattern D; `lasso`, `ew_class`, `marginal` and `ew_cov`'s accessor each said otherwise
   in one of those three places). The weight a row reports, and every floor it is held
   to, is the weight of the rows its reported fit is read from. Under a window of clock
   units, that is the window at the row's own stamp, without the rows that have left it
   by then: a trim changes which rows the fit is of, where a decay scales every sum
   alike and moves no fit (review 584, M22-3). Between rows, the accessor reads the
   stored weight. A model whose coefficients do not decay (`pa`, `sgd`) still decays
   `n_eff`, so after a gap `min_weight` can withhold a fit exactly as good as before it; `ewridge`'s mean-form fit does not move on a gap either, so this is the
   library's convention, not one model's quirk (review 2026-09-12, D10). Each target's
   `min_weight` is checked against that target's own weight where the model keeps one
   (S2); the emitted `weight_sum` is the shared weight either way. The default
   `min_weight`, a count of rows, is compared with Kish's size `(Σw)²/Σw²` of the
   same rows, decayed, windowed and per target as `n_eff` is; a `min_weight` given
   is compared with `n_eff` (the user, 2026-12-15, PLAN 753). One exception, the
   user's (2026-12-23, PLAN 901): the default noise gate of `kalman` and `rls` may
   count the rows learned since the fit started, each at most once and none aged by
   the decay, and stays open once passed until the fit starts again; `min_weight`, its
   default floor and every other gate keep this rule. After a step of `rls` that stops
   short of its decay (PLAN 923), `weight_sum` reads no less than the weight its fit holds.
   After a step of `dynamic_factor` that stops short of its decay (the user, 2026-12-24,
   PLAN 905), `weight_sum` stops with it and reads the weight the fit holds.
9. **A zero-weight row is legal** and means "learn nothing, and leave the clock where it
   was": the next row decays as if the zero-weight row were not there (the user,
   2026-11-21: "This is always true on every model"). It is still predicted, and it counts
   in no clock: not a row clock, a row-counted span or window, a `gap_cap`, a step-back or
   session rule, or `n_eff`. On a row clock it is in no lag ring, season or phase
   either: a row that must keep its place there takes a null target, not a weight of 0.
   The cut is at exactly 0: any weight from `1e-100` up (`WEIGHT_FLOOR`; a smaller one
   other than 0 is missing, as one past `1e100` is) makes a row that takes
   its step and its slot, so a computed weight that underflows to 0 changes kind
   (review 584, X1-11; `rule_9s_cut_is_at_exactly_zero` in
   `crates/rheon-polars/tests/zero_weight.rs` stands on both sides). This holds including
   as the *first* row of a stream, where `lam*w_sum + w` is 0 and the mean-form update's
   `a` and `b` are both 0/0. Guard every such division; an unguarded one poisons the state
   with a NaN that never washes out.

- **Rules for time** (PLAN 672; `docs/records/TIME-RULES.md`; stated for users in
  `docs/explanation/time-and-decay.md`). A row has a predict time `p` (its clock), a known
  time `k` (`p`, `p + embargo`, or its `label_clock` value) and a learn time (just before
  the first row of weight above 0 at or after `k` is predicted). Age is `p(s) - p(r)`,
  each step at most `gap_cap`. (1) Known: a prediction uses only learned rows, none
  learned before its `k`, a `k` equal to the predicted `p` counts, a row's own target
  never. (2) Order: learned by `k`, ties in arrival order. (3) Decay:
  `weight * 0.5 ** (age / half_life)`; `weight_sum` leaves out the shared age. On `rls` one
  step's decay stops where it would take the rows held, `n = W/m`, through
  `min((k - q)/4, (n_kish - 1)/2)`; an even clock at equal weights never reaches it
  (PLAN 923). On `dynamic_factor`, once started with estimated parameters, one step's
  decay stops where Kish's count of the rows held, the new one among them, would fall
  under the count its start is first tried on, or under the count already held, if less;
  an even clock at equal weights never reaches it (the user, 2026-12-24, PLAN 905).
  (4) Window:
  learned rows of age under `window_size` (`<=` under `closed="both"`); empty withholds
  with a reason. (5) Weight 0: predicted, teaches nothing, releases no held row, moves no
  clock. (6) Reach: `holt`/`kalman` forecast from the newest learned row's `p`.
  (7) Breaks: a fit keeps what it learned; lags and window operators start over.
  (8) Floats: a delay is checked as a difference, never `p + delay`. A spec that reads
  another (`prior_from`, `seqtest`) has a known time at or after its source's. Every
  output field is pre-target or post-target (`docs/OUTPUTS.md`).
  `tests/test_times_contract.py` holds T1-T4. Under `label_clock` a window holds a row by
  its own `p` whatever order the labels come in (670); a label that comes once its row is
  `window_size` old is never learned, counted in `summary()`'s `labels_outside_window`.
- **State stays bounded, of reasonable size, and the fit stays one pass** (the user,
  2026-11-20). New state is fine, log results included, while its size is bounded by
  the model's shape or a window, never by the stream's length, and stays reasonable.
  A significant growth in state or window memory above the current caps is raised with
  the user before it lands: state each change's size (bytes as a function of k, groups
  and window) beside today's. A worker who finds a change would break any of this stops
  and brings it to the user. An earlier rejection may be reopened on these terms; one
  that failed on measurement or correctness stays closed without new evidence.
- **Call the platform's math library, and the pure-Rust `libm` crate only where a case
  needs it** (the user, 2026-11-29: "usually a precise match between platforms is not
  worth a performance degradation unless there are other factors involved or the
  difference is very large"). A last-bit difference between platforms is harmless where
  the output is a continuous function of it. It matters in four cases: a comparison at
  the rounding decides a discrete outcome (a convergence stop at an optimum, a choice
  between fits that tie, a split test); the difference accumulates with the rows (a
  phase that runs on); bytes are compared (held rows); or the function has no platform
  counterpart (a special function). A module that calls the copy names its case in its
  module docs. Bit identity across platforms is not a case by itself: without one of
  the four, use the platform's function, unless a timing shows the copy costs nothing
  (review 584, X1-8; `docs/TESTING.md`, "The math library's last bits").
- **A libm result (`ln`, `exp`, `powf`, ...) may sit in the state** (the user,
  2026-11-20). Such a field continues to the bit on the same OS. Across OSes that field
  alone is compared within the smallest tolerance that passes, stated in ulps beside the
  test, and a tolerance that is not tiny goes to the user before it lands. Every other
  field stays bit-exact across OSes (`docs/TESTING.md`, "The math library's last bits").
- **No row counts as solutions to early-data problems** (the user, 2026-11-22: "Each time
  we need to have an answer that checks for lack of convergence or similar problem rather
  than fixing row counts"). A fixed row count ("start at row N", "a minimum of N rows",
  "first tested row N", a trimming fraction that is a row count in disguise) is tuned on
  the test data, so the model comes to depend on it. When a fit, test or estimate
  misbehaves on early, short or degenerate data, guard by the condition itself and
  withhold with a reason while it fails: convergence (the Newton decrement, the gradient,
  a step at the rounding floor), identifiability (the information matrix's conditioning,
  a likelihood-ratio test against the null model), the estimate's own finite-sample
  uncertainty at the rows in hand, a statistic valid at every sample size
  (self-normalised, exact finite-sample), or calibration. `garch`'s start is the pattern:
  it waits on a likelihood-ratio test and judges convergence by the decrement.
- **Output-moving speed changes are judged in three steps** (the user, 2026-11-20, and
  the yardstick accepted 2026-11-29). (1) At most 5 ulps of the output and faster: take
  it (`scripts/compare_outputs.py` reports ulps). (2) Otherwise compute both forms' error
  against an exact evaluation of the same doubles (exact rationals, or a high-precision
  value): no worse and faster, take it. Ulps of the output are no measure where it is
  formed by subtraction (`resid`, a z-score near 0), which moves by thousands of its own
  ulps when its inputs move by one. (3) A real loss of accuracy for speed is read on the
  yardstick, the error against the statistic's own standard error on realistic streams.
  Under about 1e-3 of a standard error it is cosmetic, and speed decides. A categorical
  failure (NaN, a null pattern, a runaway, a wrong sign), or more than about 0.1 of a
  standard error, is correctness, and speed does not weigh. Between the two, it is the
  user's. A fix that moves outputs past 5 ulps is settled by an oracle first (a
  third-party library, a simulation's true parameters, an exact recursion); only a
  question the oracle leaves open goes to the user (review 584, X1-9).

- **What is left out for its cost becomes a task** (the user, 2026-12-13: "Anything left out
  for performance reasons should become a task to check if we can do it within the bounds").
  When a change drops a piece, a default or a whole proposal because it measured too slow or
  too large, the same change adds a PLAN task naming the piece, the measured cost, the bound
  it missed and how it was measured, to find a form that fits within the bound (a cheaper
  algorithm, an amortised read, a layout). A rejection on measurement stays closed only until
  that task reports.

- **Budgets only tighten** (`budgets.toml`; task 251, the user, 2026-10-11:
  "we want to avoid slipping by 5% repeatedly"). A failure says *over its
  budget*: find the cause; if it buys something worth having, raise the
  budget in the same change, with a `[[raised]]` entry giving the reason and
  quoting a CHANGELOG *Performance* entry (`scripts/budgets.py raises` holds
  this over the file's history). Or it says *tighten the budget to N*: run
  `python scripts/budgets.py apply` on the run's `measured.json` (the
  Budgets artifact) or `memory.json` (`RHEON_BUDGETS_OUT`), so the
  gain is kept. Instruction counts come from CI's Linux Valgrind;
  `cargo test -p rheon-bench` runs the cases natively. A proposal that
  changes a data layout, a per-row path or a default that adds work carries
  its measured memory and speed cost (the coef-as-Array lesson, 2026-10-11).

## Linking

10. **Use the Rust API the way Rust intends, and check the docs rather than
    recalling them.** The Reference is installed locally:
    `$(rustc --print sysroot)/share/doc/rust/html/reference/linkage.html`.
11. **Prefer the Rust-native way to connect Rust components.** That is
    `crate-type = "dylib"` plus `-C prefer-dynamic`, not a hand-rolled C shim.
    The compiler consumes a dependency in exactly two forms — `rlib` or
    `dylib` — and which are available is the *publishing* crate's choice.
12. **Do not add static linking of anything new without raising it first.**
    If a change would statically link a library that is not already linked,
    stop and ask. This includes vendoring a C library through a `-sys` crate.
    The rule covers production deployments -- the wheel, the CLI binary --
    not tests: a dev-dependency linked only into test binaries needs no
    raise (the user, 2026-09-25).

Static linking of Polars into the wheel is what Polars prescribes for a compiled
extension, and the `#[global_allocator] static ALLOC: PolarsAllocator` line in
`rheon-py` must stay: it keeps allocation coherent between the two copies of Polars
(the evidence, raised and resolved 2026-08-31: `docs/records/LINKING.md`).

13. **Know which of the interfaces a change rides on**: the PyO3 extension types
    (`ModelBank`), the IO plugin (`lf.online.fit_predict`, `@unstable` in py-polars),
    an expression's serialized form (the window formulas, `_formula.py`), and the Arrow
    PyCapsule output. The first three carry no stability guarantee from py-polars:
    treat a break on a new Polars as expected maintenance and check those paths first.
    `polars>=1.37.0,<3` is measured, not guaranteed; 1.37.0 is the first whose
    `collect_batches` does not read ahead of a slower consumer. Each interface's
    account and the read-ahead measurements: `docs/records/LINKING.md`.

## Style

- Rust: `cargo fmt`, `cargo clippy -D warnings`. Small files, one model per file.
- Python: `ruff` (format + lint), `mypy` clean (`uv run mypy`), type hints, no pandas
  in the package.
- **Tests may use libraries the package does not depend on**, when a test needs
  one: an oracle, a second opinion, or interop with that library (the user,
  2026-09-24). Declare it in the dev group by name and import it plainly, with
  no `importorskip`. Never add it to the package's dependencies, which stay
  `polars`. `docs/TESTING.md`, "Libraries the package does not depend on", has
  the rules, and `tests/test_dependency_policy.py` checks them.
- **An oracle comes from a third-party library wherever one computes the
  quantity** (the user, 2026-09-27: "Is there no third party oracle
  library?"). Write only the definition by hand, from the paper; let the
  library compute it. In Rust tests, the only ones `cargo mutants` sees, use
  `crate::oracle` (`crates/rheon-core/src/oracle.rs`, compiled for tests
  only; the user, 2026-10-06): faer's partial-pivot LU and self-adjoint
  eigensolver, which share no arithmetic with `solve.rs`'s Cholesky. Add a
  helper there rather than computing a matrix result in a test module. Its
  eigensolver is the one `Pca::of` and `rcov`'s PSD repair run, so it is no
  oracle for them. In Python, scikit-learn, scipy or statsmodels, in
  `tests/test_second_opinion.py`. Where the library is Python's alone, write
  both. `docs/TESTING.md` has the rule beside the one above.
- Docstrings state the math (update equations) for every model.
- **No reader-facing doc references the plan** (the user, 2026-10-10: "No doc
  should reference the plan, everything should be explained from first
  principals"). The README, every guide in `docs/README.md`'s Guides table,
  CONTRIBUTING, `llms.txt`, every public docstring and every error message
  cite no `docs/records/PLAN.md` section, task number, review or record
  (ENHANCEMENTS, the records under `docs/records/`, and the rest that
  `docs/README.md` files as records). State the reason itself: the mechanism,
  the measurement and how it was made, the trade-off. A link to another guide
  that explains the point is fine; a link to a record is not. Code comments,
  tests, the CHANGELOG and the records themselves may keep task numbers.
  `tests/test_no_plan_references.py` holds it, and its file list grows as
  each doc is rewritten.
- **Records hold the final design and its reason; discussion stays in
  `.claude/coord/`, and a finished task leaves `PLAN.md` as one line in
  `PLAN-INDEX.md`** (the user, 2026-12-22).
