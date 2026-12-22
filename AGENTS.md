# Repository Instructions (Antigravity Bridge)

**`CLAUDE.md` and `.claude/` are canonical.** Never duplicate or fork rules here or in `.agents/`. Edit `CLAUDE.md`, `.claude/`, or `docs/records/*` for policy/hook changes; edit `AGENTS.md` or `.agents/` only for Antigravity pointers, model/tool mappings, or hook bridges.

> `CLAUDE.md` exceeds Antigravity's 24 KB rule cap; primary sessions and build/review subagents MUST read `CLAUDE.md` in full via `read_file`.

## Mandatory Reading

1. `@CLAUDE.md` — **read all lines** (stack, layout, commands, workflow, Coordinator, Hard rules 1–9+, Linking 10–13, Style/oracle/doc rules).
2. `@docs/records/PLAN.md` — `grep` task numbers; read only relevant entries/decisions (`@docs/records/PLAN-INDEX.md` for cited completed tasks).
3. `@docs/records/AGENT-WORKFLOW.md` — worker rules, brief, gates, slots, load limits, ABBA, CI checks.
4. `@docs/TESTING.md` — test tiers, traps, oracles, budgets, load limits.
- Domain docs (`.agents/rules/`): `TIME-RULES.md`, `STATE-CONTINUATION.md`, `LINKING.md` (`docs/records/`), `EXTENDING.md`, `WRITING.md` (`docs/`), `tests/test_no_plan_references.py`, `docs/contributing/{README,add-an-output-or-a-parameter,change-the-api}.md`.

## Antigravity Mapping

- **Shared slots (`.claude/slots/`):** Reuse `scripts/slot.sh` (`take <branch> main`); no separate pool or `Workspace="branch"` for builders (loses warm `target/`/`.venv/`). Pass `Workspace="inherit"`; keep workers in `.claude/slots/<n>`.
- **Subagents (`.agents/agents/`):** `rheon-worker` (slot builds/code/docs/tests), `rheon-reviewer` (read-only math/oracle review = `fable high`), `rheon-lookup` (read-only status/CI/logs = `haiku`; no code/tests/timing/review). `self`/`research` also load this file; restate slot/post-base rules in briefs.
- **Strict 3-model allowlist (`CLAUDE.md` § Coordinator):** `invoke_subagent` (except `browser`/`image-generator`) MUST pass an allowed `Model` (NEVER `pro`/`flash`/`flash_lite`/`inherit`) and start `Prompt` with `Model: <Model>, because <reason>` (`.agents/hooks.json` -> `.claude/hooks/agent_model_check.py`):
  - **`Gemini Neon (XHigh)`** — `opus`, initial analysis, derivations, first-pass `fable high` reviews, review handoffs, `Hydrogen` fallback.
  - **`Gemini Hydrogen (High)`** — `sonnet`/`haiku` (merges, template docs, timing, budget applies, profiling/bit-identical speedups, lookups).
  - **`Gemini Carbon (High)`** — exclusively `rheon-reviewer` reviewing `Neon`/`Hydrogen` work or second opinions; never initial analysis or finished work; hands off to `Gemini Neon (XHigh)`.
- **Hooks & Claude infra:** `SessionStart` runs `.claude/hooks/root_sync.sh`. For Claude-only checks, run local `rheon-reviewer` (`Neon` initial, `Carbon` review) and flag gaps.

## Guardrails (Canonical in `CLAUDE.md`)

- **Root read-only:** keep on `main` synced with `rheon/main`; run `scripts/coord_check.sh` before waves and pushes.
- **Gates:** workers run lints + `scripts/quick.sh --extended` on final commit (never full gate); coordinator runs unpiped `scripts/gate.sh --extended` on exact push SHA. No full local `cargo mutants`.
- **User approval:** Rule 5 frozen-fixture relaxations, new static linking, state-bound growth, or `release.yml` / PyPI publish.
