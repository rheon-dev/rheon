# Repository Instructions (Antigravity Bridge)

**`CLAUDE.md` and `.claude/` are the canonical instruction format and single source of truth for this repository.** This file and `.agents/` are thin Antigravity adapters that reference Claude's files rather than duplicating them. Never treat this file as a substitute for reading the canonical documents.

> **Why `CLAUDE.md` is referenced rather than inlined:** `CLAUDE.md` exceeds Antigravity's 24,000-byte per-rule truncation cap. Every primary session and every subagent MUST read `CLAUDE.md` directly in full via `read_file` rather than relying on truncated rule expansion.

## Altering Rules, Policies, or Hooks (Canonical-First Rule)

- **Always make rule, workflow, policy, or hook changes in the Claude structures first — never fork or duplicate rules into `AGENTS.md` or `.agents/`.**
  - Project rules, coordinator rules, hard rules, linking rules, and style rules belong in `CLAUDE.md`.
  - Worker workflow, gate, git, slot, load, and speed-claim rules belong in `docs/records/AGENT-WORKFLOW.md`.
  - Design decisions and user rulings belong in `docs/records/PLAN.md`, `docs/records/STATE-CONTINUATION.md`, `docs/records/TIME-RULES.md`, or `docs/records/LINKING.md` as appropriate.
  - Hook behavior and model-tier policy belong in `.claude/settings.json` and `.claude/hooks/` (`.agents/hooks/` delegates directly to them).
- **Only edit `AGENTS.md` or `.agents/` when Antigravity's own adapter layer needs updating** (for example, adding a pointer to a newly created canonical document, updating an Antigravity tool/model-tier mapping, or adapting Antigravity's hook JSON contract). Never store standalone repository rules here.

## Mandatory Reading Order (All Agents and Subagents)

Before reading code, editing files, running commands, or answering workflow questions, read the canonical documents in this order:

1. `@CLAUDE.md` — **read all lines** (stack, layout, commands, workflow, Coordinator rules, Hard rules 1–9+, Linking rules 10–13, Style/oracle/doc rules).
2. `@docs/records/PLAN.md` — source of truth for design, user decisions, and open tasks. Tick completed tasks and record design decisions there, not only in chat.
3. `@docs/records/AGENT-WORKFLOW.md` — coordinator/worker rules, Worker brief checklist, gate/git/slot/load rules, ABBA speed-claim rules, and pre-push CI checks.
4. `@docs/TESTING.md` — test tiers, traps, oracles, budgets, and machine load limits.

Read these canonical documents whenever your task touches their domain (also wired as progressive rules in `.agents/rules/`):

- **Time, clocks, decay, windows, delays, zero-weight:** `@docs/records/TIME-RULES.md`
- **Saved state, schema changes, Rule 5 exceptions:** `@docs/records/STATE-CONTINUATION.md`
- **Polars/PyO3/FFI linking and interface stability:** `@docs/records/LINKING.md`
- **Adding a new model:** `@docs/EXTENDING.md`
- **Adding outputs/parameters or changing the public API:** `@docs/contributing/add-an-output-or-a-parameter.md`, `@docs/contributing/change-the-api.md`
- **Reader-facing docs and docstrings:** `@docs/WRITING.md`, `@tests/test_no_plan_references.py`
- **Contributor how-tos (slots, iteration, wave merges, releases, oracles, caches):** `@docs/contributing/README.md`

## Antigravity-to-Claude Mapping

Follow every rule in `CLAUDE.md` and `docs/records/AGENT-WORKFLOW.md` using these Antigravity equivalents:

- **Shared worktree slot pool (`.claude/slots/`):**
  - **Reuse the canonical `.claude/slots/` pool through `scripts/slot.sh` — do NOT create a separate Antigravity slot pool.** `scripts/slot.sh`, `scripts/coord_check.sh`, `scripts/clear_caches.sh`, and `.gitignore` all share `.claude/slots/<n>` and `.git/slots/<n>` so Claude and Antigravity sessions share one warm build cache pool and one branch-lock registry without doubling disk usage.
  - Take a warm slot via `scripts/slot.sh take <branch> main` from the coordinator, pass `Workspace="inherit"` to `invoke_subagent`, and instruct the worker to work **only** inside that `.claude/slots/<n>` path. Do **not** use `Workspace="branch"` for build workers (a fresh worktree loses the warm `target/` and `.venv/` caches required by `CLAUDE.md`).
- **Custom subagents (`.agents/agents/`):**
  - `rheon-worker` — implementation, debugging, profiling, docs, and test worker. Works **only** inside its assigned warm worktree slot (`.claude/slots/<n>`), never in the root checkout.
  - `rheon-reviewer` — read-only first-principles mathematical, statistical, and oracle reviewer (analogous to `fable high` in `CLAUDE.md`).
  - `rheon-lookup` — read-only status, CI, log, and listing helper (analogous to `haiku` in `CLAUDE.md`; never code, tests, timing, or review).
  - Built-in `self` / `research` subagents also load this `AGENTS.md` and `.agents/rules/`; still include the task's assigned slot and any rule newer than the base branch in every brief.
- **Model selection and spawn justification (`CLAUDE.md` § Coordinator):**
  - Every `invoke_subagent` call (except built-in `browser` / `image-generator`) MUST pass `Model` explicitly from the strict 3-model allowlist below (NEVER use `pro`, `flash`, `flash_lite`, `inherit`, or anything else) and open `Prompt` with `Model: <Model>, because <reason>`, enforced by `.agents/hooks.json` (mirroring `.claude/settings.json` and `.claude/hooks/agent_model_check.py`).
  - Map `CLAUDE.md`'s Coordinator tiers to Antigravity `Model` values (strict 3-model allowlist):
    - **`Gemini Neon (XHigh)`** — all `opus` (`opus high`, `opus medium`), **all initial analysis, derivations, and first-pass `fable high` reviews**, all implementation handoffs from reviews, and fallback whenever `Gemini Hydrogen (High)` does not work.
    - **`Gemini Hydrogen (High)`** — all `sonnet` (`sonnet high`, `sonnet medium`) and `haiku` tasks (mechanical work, merges, template docs, timing runs, budget applies, profiling/bit-identical speedups, read-only lookups). If `Gemini Hydrogen (High)` does not work, switch to `Gemini Neon (XHigh)`.
    - **`Gemini Carbon (High)`** — reserved **exclusively** for `rheon-reviewer` when reviewing the finished or in-progress work of `Gemini Neon (XHigh)` or `Gemini Hydrogen (High)`, or for a second opinion. Never does initial analysis or finished work; always hands off back to `Gemini Neon (XHigh)`.
- **Hooks (`.agents/hooks.json`):**
  - `SessionStart` delegates directly to `.claude/hooks/root_sync.sh` (keeping root `main` fast-forwarded to `rheon/main` so `CLAUDE.md` never goes stale).
  - `PreToolUse` on `invoke_subagent` reads the canonical model table from `.claude/hooks/agent_model_check.py` and enforces `CLAUDE.md`'s Coordinator model-justification rule plus the strict 3-model Antigravity allowlist.
- **Claude-only infrastructure:**
  - Where a rule references Claude-only infrastructure (claude.ai cloud sessions Rheon A–F, Artifact exchange pages, or remote Fable sessions), do not silently skip the verification: run equivalent oracle/first-principles checks locally with `rheon-reviewer` (`Model="Gemini Neon (XHigh)"` for initial analysis/reviews, and `Model="Gemini Carbon (High)"` strictly for reviewing Neon/Hydrogen work or second opinions) where possible and flag any remaining infrastructure gap to the user.

## Non-Negotiable Guardrails (Canonical Definitions in `CLAUDE.md`)

- **Root checkout is read-only for development:** keep the root checkout on `main` synced with `rheon/main`; never edit, commit, or switch branches there. Run `scripts/coord_check.sh` before every merge wave and push.
- **Test tiers and gates:** workers finish with lints + `scripts/quick.sh --extended` on their final commit (never a full gate); the coordinator runs full unpiped, unchained `scripts/gate.sh --extended` on the exact commit SHA before every push to `main`. Never run full `cargo mutants` locally.
- **User-approval gates:** never relax a Rule 5 frozen state fixture, add new production static linking, significantly grow per-group state bounds, or dispatch `release.yml` / publish to PyPI without explicit user approval.
