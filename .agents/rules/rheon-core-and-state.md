---
trigger: glob
globs: "**/crates/rheon-core/**, **/crates/rheon-polars/**, **/crates/rheon-bank/**, **/crates/rheon-codec/**, **/crates/rheon-py/**, **/crates/rheon-cli/**"
description: "Core Rust models, OnlineModel contracts, time/decay rules, saved-state schema & Rule 5 fixtures, and Polars/PyO3 linking rules."
---

# Rust Core, State & Linking Pointer

When editing or reviewing Rust crates, read and follow these canonical documents first:

- `@CLAUDE.md` — `## Hard rules` (rules 1–9, time rules, bounded state/one pass, platform math vs `libm`, no fixed row counts, 3-step output-moving speed rule, left-out-for-cost -> PLAN task, budgets), `## Linking` (rules 10–13), and `## Style` (third-party oracles, `crate::oracle`, no `unsafe` in `rheon-core`).
- `@docs/EXTENDING.md` — every layer a new model touches and the tests enforcing each contract.
- `@docs/records/TIME-RULES.md` — canonical 8 rules for predict/known/learn time, decay, windows, delays, and zero-weight rows.
- `@docs/records/STATE-CONTINUATION.md` — Rule 5 saved-state compatibility tiers and all numbered user exceptions (never relax a frozen fixture without an explicit numbered user grant).
- `@docs/records/LINKING.md` — Polars/PyO3 static linking, `PolarsAllocator`, and interface stability.
- `@docs/contributing/add-an-output-or-a-parameter.md` — checklist for state-format and API impact.

**Rule edits:** To add or change any rule or exception covered here, edit `CLAUDE.md` or the canonical record above (not this pointer file).
