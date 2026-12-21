#!/usr/bin/env python3
"""Antigravity SessionStart bridge to Claude's canonical `.claude/hooks/root_sync.sh`.

Delegates all sync logic to `.claude/hooks/root_sync.sh` so Claude's hook stays
the single source of truth. Change sync behavior in `.claude/hooks/root_sync.sh`,
not in this thin JSON adapter. Any warning line printed by `root_sync.sh` is
wrapped in Antigravity's SessionStart `injectSteps` protojson schema.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    with contextlib.suppress(Exception):
        sys.stdin.read()

    repo_root = Path(__file__).resolve().parents[2]
    hook = repo_root / ".claude" / "hooks" / "root_sync.sh"
    if not hook.is_file():
        print("{}")
        return

    env = dict(os.environ)
    env["CLAUDE_PROJECT_DIR"] = str(repo_root)
    try:
        res = subprocess.run(
            ["bash", str(hook)],
            cwd=str(repo_root),
            env=env,
            input="",
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=25,
            check=False,
        )
    except Exception:
        print("{}")
        return

    msg = res.stdout.strip()
    if msg:
        payload = {"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}
        print(json.dumps(payload))
    else:
        print("{}")


if __name__ == "__main__":
    main()
