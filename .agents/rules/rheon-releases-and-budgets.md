---
trigger: model_decision
description: "Apply when touching budgets.toml, oracles.toml, CI workflows, performance benchmarks, or release preparation."
---

# Releases, Budgets & Oracles Pointer

Read and follow these canonical documents before modifying budgets, oracle ledgers, benchmarks, CI workflows, or release files:

- `@CLAUDE.md` — `## Coordinator` (Releases, read every workflow after a push) and `## Hard rules` (Budgets only tighten, what is left out for its cost becomes a PLAN task, 3-step output-moving rule).
- `@docs/records/AGENT-WORKFLOW.md` — `## Before each push` (`scripts/ci_status.py`) and `## Speed claims` (x86-64 timing, default + 64-byte aligned layouts, identical-binary control spread).
- `@docs/contributing/cut-a-release.md` — release checklist (never dispatch `release.yml`, tag, or publish to PyPI without explicit user approval).
- `@docs/contributing/update-the-oracle-ledger.md` and `@docs/contributing/register-an-oracle-grid.md` — oracle ledger rules (`scripts/oracles.py`).
- `@budgets.toml` and `@oracles.toml` — append-only ratchets (`scripts/budgets.py raises`, `scripts/oracles.py raises`).

**Rule edits:** To add or change any budget, oracle, or release rule, edit `CLAUDE.md` or the canonical guide above (not this pointer file).
