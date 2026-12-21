---
trigger: model_decision
description: "Apply when implementing code, running builds or tests, taking worktree slots, merging waves, checking CI, or preparing a push to main."
---

# Worker & Coordinator Workflow Pointer

Follow the canonical Claude workflow documents (never duplicate or override them):

- `@CLAUDE.md` — `## Commands`, `Workflow`, and `## Coordinator` (load limits, slot reuse in `.claude/slots/`, wave naming `wave-YYYY-MM-DD`, model/effort rules, root checkout sync, CI checks).
- `@docs/records/AGENT-WORKFLOW.md` — Worker rules learned the hard way, `## Worker brief` checklist (scratch only in `.claude/coord/<task>/`, no builds outside a slot, final `quick.sh --extended` on final commit), `## Before each push` (`scripts/ci_status.py`), and `## Speed claims` (ABBA + x86 + both layouts).
- `@docs/TESTING.md` — test tiers, `scripts/quick.sh`, `scripts/gate.sh`, and known test traps.
- `@docs/contributing/use-a-worktree-slot.md`, `@docs/contributing/iterate-on-a-change.md`, `@docs/contributing/merge-a-wave-of-branches.md` — exact step-by-step commands.

Reuse the shared `.claude/slots/` pool via `scripts/slot.sh` (do not create a separate slot pool). Before every merge wave and every push to `main`, run `scripts/coord_check.sh` and resolve all findings.

**Rule edits:** To add or change any workflow rule, edit `CLAUDE.md` or `docs/records/AGENT-WORKFLOW.md` (not this pointer file).
