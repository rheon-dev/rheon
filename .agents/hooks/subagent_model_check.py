#!/usr/bin/env python3
"""Antigravity PreToolUse bridge for CLAUDE.md's Coordinator subagent-model rule.

Mirrors `.claude/hooks/agent_model_check.py` for Antigravity's `invoke_subagent`
tool and reads the canonical model table directly from `.claude/hooks/agent_model_check.py`.
Change model-tier policy in `CLAUDE.md` and `.claude/hooks/agent_model_check.py`,
not in this thin JSON adapter.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

LINE = re.compile(r"^Model:\s*([^,\n]+?),\s*because\s+\S", re.IGNORECASE)
EXEMPT_TYPES = {"browser", "image-generator"}
NEON = "Gemini Neon (XHigh)"
HYDROGEN = "Gemini Hydrogen (High)"
CARBON = "Gemini Carbon (High)"
ALLOWED_MODELS = {NEON, HYDROGEN, CARBON}

AGY_MAPPING = (
    "Antigravity Model allowlist (AGENTS.md -> CLAUDE.md Coordinator; NEVER use pro, flash, "
    "flash_lite, inherit, or any other value):\n"
    f"- {NEON}: all opus (opus high, opus medium), all initial analysis, derivations, "
    "first-pass fable high reviews, all implementation handoffs from reviews, and fallback "
    f"whenever {HYDROGEN} does not work\n"
    f"- {HYDROGEN}: all sonnet (sonnet high, sonnet medium) and haiku tasks (mechanical work, "
    "merges, template docs, timing runs, budget applies, profiling/bit-identical speedups, "
    f"read-only lookups); switch to {NEON} if it does not work\n"
    f"- {CARBON}: reserved exclusively for `rheon-reviewer` when reviewing finished/in-progress "
    f"work of {NEON} or {HYDROGEN} or for a second opinion; never initial analysis or finished "
    f"work; always hands off back to {NEON}\n"
    "Pass an allowed `Model` on `invoke_subagent` and open `Prompt` with "
    '"Model: <Model>, because <reason>".'
)


def _canonical_table() -> str:
    """Read `TABLE` from `.claude/hooks/agent_model_check.py` without duplicating it."""
    hook = Path(__file__).resolve().parents[2] / ".claude" / "hooks" / "agent_model_check.py"
    try:
        tree = ast.parse(hook.read_text(encoding="utf-8"))
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "TABLE"
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                return node.value.value
    except Exception:
        pass
    return "See CLAUDE.md (## Coordinator) for the canonical model and effort rules."


def _emit(decision: str, reason: str | None = None) -> None:
    payload: dict[str, str] = {"decision": decision}
    if reason is not None:
        payload["reason"] = reason
    print(json.dumps(payload))
    sys.exit(0)


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except Exception:
        _emit("allow")

    tool_call = data.get("toolCall") or {}
    if tool_call.get("name") != "invoke_subagent":
        _emit("allow")

    args = tool_call.get("args") or {}
    type_name = str(args.get("TypeName") or "").strip().lower()
    if type_name in EXEMPT_TYPES:
        _emit("allow")

    model = str(args.get("Model") or "").strip()
    prompt = str(args.get("Prompt") or "")

    problems: list[str] = []
    if not model:
        problems.append("no `Model` passed on `invoke_subagent`")
    elif model not in ALLOWED_MODELS:
        allowed = ", ".join(sorted(ALLOWED_MODELS))
        problems.append(f"`Model` `{model}` is not in the Antigravity allowlist ({allowed})")
    elif model == CARBON and type_name != "rheon-reviewer":
        problems.append(
            f"`{CARBON}` is reserved exclusively for `rheon-reviewer` "
            f"(got TypeName `{type_name or '<empty>'}`)"
        )

    first = prompt.lstrip().splitlines()[:1]
    m = LINE.match(first[0]) if first else None
    if not m:
        problems.append('`Prompt` does not open with "Model: <Model>, because ..."')
    elif model and m.group(1).strip().lower() != model.lower():
        problems.append(
            f"the Model line says `{m.group(1).strip()}` but `invoke_subagent` passes `{model}`"
        )

    if problems:
        guide = f"{_canonical_table()}\n\n{AGY_MAPPING}"
        _emit("deny", "Subagent spawn refused: " + "; ".join(problems) + ".\n\n" + guide)

    _emit("allow")


if __name__ == "__main__":
    main()
