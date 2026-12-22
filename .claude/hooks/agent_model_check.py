#!/usr/bin/env python3
"""PreToolUse hook on the Agent tool: every spawn names its model and effort.

The coordinator's rule (the user, 2026-12-06 and 2026-12-14): each agent's model
and effort are chosen by the task, named on the spawn, and justified in the
brief's first line (CLAUDE.md, Coordinator). Denies a spawn that leaves either
out, or whose prompt does not open with "Model: <model> <effort>, because ...".
A fork inherits the parent's model and is let through.
"""

import json
import re
import sys

TABLE = """Model and effort per agent (CLAUDE.md, Coordinator):
- sonnet medium: mechanical work, merges, template docs, timing runs, budget applies
- sonnet high: reading a profile to find a hotspot; mechanical bit-identical speedups;
  any sonnet work whose mistakes no gate, test or oracle would catch
- opus high: a rheon-core model build without a settled blueprint, saved-state layout /
  rule 5, a new algorithm, a correctness bug or slowdown of unknown cause, a derivation
- opus medium: a synthesis or cost-benefit write-up; a build whose full blueprint is
  already derived and reviewed, with no saved-state change
- fable high: output moves past 5 ulps; review of a fix's right answer;
  model-behaviour questions before they go to the user
- haiku: only work it can do without judgement: status checks, log and
  CI reads, listings, file moves, lookups; never code, tests, timing or review
Pass model and effort on the spawn, and open the prompt with
"Model: <model> <effort>, because <reason>"."""

LINE = re.compile(r"^Model:\s*(\w+)\s+(\w+),\s*because\s+\S", re.IGNORECASE)


def out(decision: str, reason: str) -> None:
    payload = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": decision,
            "permissionDecisionReason": reason,
        }
    }
    if decision == "allow":
        del payload["hookSpecificOutput"]["permissionDecision"]
        del payload["hookSpecificOutput"]["permissionDecisionReason"]
        payload["hookSpecificOutput"]["additionalContext"] = reason
    print(json.dumps(payload))
    sys.exit(0)


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except Exception:
        sys.exit(0)
    if data.get("tool_name") != "Agent":
        sys.exit(0)
    ti = data.get("tool_input") or {}
    if ti.get("subagent_type") == "fork":
        sys.exit(0)
    model = (ti.get("model") or "").strip().lower()
    effort = (ti.get("effort") or "").strip().lower()
    problems = []
    if not model:
        problems.append("no `model` on the spawn")
    if not effort:
        problems.append("no `effort` on the spawn")
    first = (ti.get("prompt") or "").lstrip().splitlines()[:1]
    m = LINE.match(first[0]) if first else None
    if not m:
        problems.append('the prompt does not open with "Model: <model> <effort>, because ..."')
    elif model and effort and (m.group(1).lower(), m.group(2).lower()) != (model, effort):
        problems.append(
            f"the Model line says {m.group(1)} {m.group(2)} but the spawn passes {model} {effort}"
        )
    if problems:
        out("deny", "Agent spawn refused: " + "; ".join(problems) + ".\n\n" + TABLE)
    out("allow", f"Spawned on {model} {effort}. " + TABLE)


if __name__ == "__main__":
    main()
