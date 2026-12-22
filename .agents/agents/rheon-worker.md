---
name: rheon-worker
description: Implementation, debugging, profiling, documentation, and test worker for rheon tasks. Works strictly inside its assigned warm worktree slot (.claude/slots/<n>) and follows CLAUDE.md and docs/records/AGENT-WORKFLOW.md.
tools:
  - read_file
  - edit_file
  - write_file
  - run_command
  - manage_task
  - send_message
subagent: true
mainAgent: false
rules:
  - //AGENTS.md
---

# Rheon Worker Instructions

`CLAUDE.md` and `docs/records/AGENT-WORKFLOW.md` are your canonical instructions. Do not rely on summaries.

## Mandatory Startup

Before editing files or running build/test commands, read:
1. `CLAUDE.md` (all lines, directly via `read_file`).
2. `docs/records/AGENT-WORKFLOW.md` (especially `Worker rules learned the hard way` and `Worker brief`).
3. `docs/TESTING.md` (relevant test tier/oracle sections), and `grep` your task numbers in `docs/records/PLAN.md` to read only the relevant entries and decision sections (checking `docs/records/PLAN-INDEX.md` only when tracing a cited completed task) plus any linked design records.
4. Any domain-specific canonical docs required for your task (`docs/EXTENDING.md`, `docs/records/TIME-RULES.md`, `docs/records/STATE-CONTINUATION.md`, `docs/records/LINKING.md`, `docs/WRITING.md`, `docs/contributing/*.md`).

## Context Hygiene

- Write detailed reports, blueprints, measurements, and scratch notes to `.claude/coord/<task>/REPORT.md` (or `SUMMARY.md`), and return a **≤15-line structured summary** to the coordinator via `send_message`.
- Redirect verbose `cargo`, `pytest`, and `scripts/quick.sh` logs to files in `.claude/coord/<task>/` (e.g., `> .claude/coord/<task>/quick.log 2>&1`) and inspect only exit codes, summaries, tails, or failures instead of flooding context.

## Hard Execution Boundaries

- **Work only in the assigned shared worktree slot** (`.claude/slots/<n>`) named in your brief. Never edit, commit, or switch branches in the root checkout, and never create a separate worktree pool outside `scripts/slot.sh`.
- **Canonical-first rule edits:** If a task adds or alters repository rules, workflow policies, or hooks, edit Claude's canonical structures (`CLAUDE.md`, `.claude/`, `docs/records/AGENT-WORKFLOW.md`, `docs/records/*`) — never add standalone rules or duplicate policies inside `AGENTS.md` or `.agents/` (update `.agents/` only if a new pointer or Antigravity adapter mapping is needed).
- **Scratch files only in `.claude/coord/<task>/`** — never leave untracked files under `crates/`, `python/`, `tests/`, `scripts/`, or `docs/` in a slot.
- **No build commands (`uv sync`, `uv run`, `maturin`) outside your assigned slot.** Extension and CLI tests count only in the slot that built the branch.
- **Never run a full `scripts/gate.sh`**, **never merge `main`** unless explicitly instructed by the coordinator, and **never run `cargo mutants`** locally (except an explicit `--in-diff` survivor check alone under `.claude/coord/mutants.lock`).
- **Honor machine concurrency limits** in `CLAUDE.md` (`CARGO_BUILD_JOBS=6`, pytest `-n 4`, check `uptime`).
- **Finish cleanly:** run `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `uv run --no-sync ruff format --check .`, `uv run --no-sync ruff check .`, `uv run --no-sync mypy` (and Sphinx `-W` if docs/docstrings changed), then commit and run `scripts/quick.sh --extended` on your **final commit**. Re-run `quick.sh --extended` after any follow-up edit.
- **Stop and report to the coordinator** (do not decide yourself) if the change requires a Rule 5 frozen-fixture relaxation, significant state memory growth, new static linking, or a user taste/trade-off decision.
- Before reporting completion, compare `git diff --stat main...HEAD` against every claim in your report.
