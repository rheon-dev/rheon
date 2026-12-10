<!-- kind: record -->
# DELEGATION-2026-12-09

The user, 2026-12-09: "Should we delegate work to the other agent", then, "It will be an agent on a
different computer that can take a branch".

This record is the whole brief for that agent. The coordinator will not answer questions while you work.
Where a task needs a decision that is not yours (section 4), do three things:
- write the question in section 6 of this file;
- do the parts that do not depend on it;
- go on to the next task.

The coordinator reads this branch when you are done, reviews it and merges it. The previous round's
record, `docs/records/DELEGATION-2026-12-06.md`, has the same shape. Its sections 3 and 4 hold here too,
except where this record says otherwise.

Roles:
- **The user** owns the project and decides.
- **The coordinator** is the session on the user's Mac. It merges waves, runs the full gate and pushes
  `main`.
- **You** work only on this branch.

## 1. The branch and the base

- **Branch:** `delegate/2026-12-09` on the remote `rheon` (`https://github.com/rheon-dev/rheon.git`).
  Push your commits here and nowhere else. Never:
  - push `main`;
  - merge `main` into this branch;
  - open a release or a tag;
  - change `.github/workflows`. Write a proposed diff in section 6 instead.
- **Base:** `2bab3ed55`, the coordinator's integration branch, not yet on `rheon/main`. It is ahead of
  `rheon/main` by the whole 2026-12-06 delegation (reviewed and merged) and by tasks 595, 602, 603, 607,
  611's transforms, 662 and 663. Use `scripts/quick.sh --base 2bab3ed55`. Never trust a local `main`.
- **Commits:** one per task, with a message starting `PLAN <n>: ` (CLAUDE.md rule 7). Tick the task in
  `docs/PLAN.md` in the same commit when it is complete. A part-done task stays unticked, and section 6
  says what is left.
- Push after each task that passes its checks, so the work is never only local.
- **Before each push:**
  - `scripts/quick.sh --base 2bab3ed55 --extended`;
  - `cargo fmt --check`;
  - `cargo clippy --workspace --all-targets --locked -D warnings`;
  - `uv run ruff format --check`, `uv run ruff check` and `uv run mypy`;
  - the Sphinx build with `-W` when docstrings change.

  Never run `scripts/gate.sh` and never run local `cargo mutants`.

## 2. Read first

- CLAUDE.md, in full;
- `docs/TESTING.md`;
- `docs/records/AGENT-WORKFLOW.md`;
- `docs/EXTENDING.md`;
- each task's entry in `docs/PLAN.md` (610, 483, 484, 602, 593, 594, 604, 666, 681);
- `docs/records/CLICKHOUSE-DESIGN.md` and `docs/records/KDB-DESIGN.md`, which are your own earlier work.

## 3. The tasks, in order

The user's decisions are stated in each task, and they are settled. Do not reopen them.

### 3.1 PLAN 610: positive families and the lattice setting in `dist_fit`

**Families.** Add `lognormal` and `gamma` first, then `weibull`.
- Both lognormal and gamma are exact from O(1) sufficient statistics, need no start buffer, and merge
  exactly across shards.
- Leave out `exponential` (gamma at `a = 1`) and `invgauss` until asked.

**Names follow scipy.**
- `loc` and `scale` are exactly scipy's. Lognormal's `scale` is `exp(mu)`, so
  `scipy.stats.lognorm(s, floc, scale)` rebuilds the fit.
- Shape fields take scipy's letters, per family: `s_<t>`, `a_<t>`, `c_<t>`. `a_<t>` already means
  something else under `nig`. That is acceptable because fields are per family, as in scipy.

**A row with `y <= floc` is refused, as `glm` refuses one for Gamma.** The message names the row and the
two remedies: set `floc`, or give the row weight 0. Skipping such a row would fit `y | y > floc` without
saying so.

**The lattice setting is named `resolution`.** When it is set:
- `log_score` is the interval's log-probability `F(y + h/2) - F(y - h/2)`. The docs say it is not
  comparable with a density score.
- `pit` is the mid-PIT.
- Quantiles and shortfalls stay on the latent continuous scale.
- `y = floc` is legal, because its interval has positive mass. That covers zeros that are rounding.

**Oracles and tests:**
- scipy's `fit` with `floc` fixed, and the cdf differences for the interval likelihood, in
  `tests/test_second_opinion.py`;
- `crate::oracle` for any matrix result in Rust tests;
- chunk invariance;
- a zero-weight first row;
- both sides of every threshold.

**State.** The schema is 73 and unreleased on this base. Do not bump it. Add the new config and family
forms as optional serde fields that are absent when unused, so an existing state keeps its exact bytes.
Then:
- regenerate the 73 fixtures (`PRINT_STATE_FIXTURES=1`);
- add a fixture case that freezes each new form non-empty;
- make sure the layout check sees it.

The coordinator's concurrent work (section 5) also adds forms to 73. It will regenerate the fixtures once
more at the merge, so keep your fixture changes in their own commit.

**Cost:** per-row time and state bytes for the new families, measured as section 3 of the 2026-12-06
record says.

### 3.2 PLAN 483/484: Arrow IPC on `rheon-cli`, and two recipe pages

Build only this:
- `rheon-cli` reading an Arrow IPC stream on stdin and writing one on stdout. It needs no new crate.
  It serves ClickHouse's `executable()`, a kdb pipe and any other database.
  - Output is the same as the parquet path's, to the bit (the oracle).
  - It streams in bounded memory. Measure the peak RSS against the row count, which should be flat.
  - It works on macOS and Windows, with no platform-specific path unless a cfg-guarded fallback exists.
- One recipe page each for ClickHouse and kdb+, carrying the four measured traps from your design records.
  The Parquet custom-encoder reordering gets a loud warning. The pages are reader-facing guides, so they
  cite no plan, task or record. Add them to `docs/README.md`'s Guides table and to
  `tests/test_no_plan_references.py`'s list.

Do not build:
- a `rheon[clickhouse]` extra or any client dependency (the standard-library HTTP route already measured
  2.3x faster than Parquet);
- a kdb IPC client, since it could only be tested against our own mock;
- anything for .NET (534 stays parked).

The `withheld_reason` export trap is already fixed on this base: it now exports as `large_string`.

Tick 483 and 484 when the CLI path and both pages are in. Record in each entry that the client
integrations were decided against, and why.

### 3.3 x86 timing, only if your machine is x86-64

If your machine is not x86-64, skip this section and say so in section 6.

Time the following on Linux or Windows x86-64, each before and after its commit:
- **602:** `ewridge`'s update path (`2bdb71063` against its parent). It measured +5.5% on arm64.
- **593:** `23c47a048`.
- **594:** `2fcc63fcd`.
- **604:** `b40c4453a`.
- **666:** `0cef25c7f`, at k = 100 and 200 as its entry says.
- **681:** `9dd5c9563`.

Method: a release build, old and new interleaved, an identical-binary control, the load logged, and both
the default and a 64-byte-aligned function layout. A slowdown counts only if it holds in both layouts.

Record the figures in each task's PLAN entry and in section 6. Change no code for a slowdown; report it.

## 4. What is not yours to decide

These rules are as in the 2026-12-06 record, section 4:
- Any relaxation of rule 5's frozen-fixture checks. Exceptions 1-54 are on this base, and the
  coordinator's wave adds 55 and 56. A new one is the user's.
- State growth above the caps.
- A new statically linked library (rule 12).
- A real loss of accuracy.
- A change to a default the user set.
- Any workflow change.
- A public name where Polars has no concept to match.

Write each such question in section 6 with the measured case and the options.

## 5. What the coordinator is doing at the same time (do not touch)

- **611:** one counter per group for the parts that refuse at its cap. This covers the stream and bank
  cap code in `rheon-polars` (`stream/`, `bank.rs`'s caps) and rule 5's exception 55.
- **606:** Kish weights in the Hoeffding trees (`rheon-core`'s tree, observer and `qo` code), plus
  exception 56.
- **Next, in order:**
  1. 608, the opt-in sparse leaf;
  2. the first tree wave (621's leaf options, `arf_classifier`, `arf_regressor`, and the flip of
     `hoeffding_tree_regressor` to "adaptive");
  3. the second tree wave (HAT, AMRules, SGT, bagging and boosting, AMF);
  4. 538, `smooth_lag` on a clock;
  5. 528, shard merge option A;
  6. 664, 665 and 592.

Do not edit the tree, ensemble, rules or AMF modules, the stream and bank cap code, `smooth_lag`, or the
shard merge. If your task needs one of them, say so in section 6.

## 6. Questions and results (the agent writes here)

