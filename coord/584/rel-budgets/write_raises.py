"""Scratch (rel-budgets, not committed): write the [[raised]] entries and the
raised budgets into the slot's budgets.toml from a table of reasons.

    python write_raises.py MEASURED.json RAISES.json

RAISES.json: {case: {"reason": ..., "changelog": ..., "to": optional int}}.
"""

import datetime as dt
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

SLOT = Path("/Users/hgilde/dev/polars-online/.claude/slots/2")
spec = importlib.util.spec_from_file_location("budgets", SLOT / "scripts/budgets.py")
budgets = importlib.util.module_from_spec(spec)
sys.modules["budgets"] = budgets
spec.loader.exec_module(budgets)

measured = json.loads(Path(sys.argv[1]).read_text())
raises = json.loads(Path(sys.argv[2]).read_text())
path = SLOT / "budgets.toml"
text = path.read_text(encoding="utf-8")
doc = tomllib.loads(text)
entries = []
for case, r in raises.items():
    key = f"instructions.{case}"
    old = doc["instructions"][case]["budget"]
    new = int(r.get("to", measured[key]))
    assert new > old, (case, old, new)
    text = budgets._set_number(text, key, "budget", new)
    reason = r["reason"].replace('"', '\\"')
    quote = r["changelog"].replace('"', '\\"')
    entries.append(
        f'[[raised]]\nkey = "{key}"\nfrom = {old}\nto = {new}\n'
        f"date = {dt.date(2026, 12, 3).isoformat()}\n"
        f'reason = "{reason}"\nchangelog = "{quote}"\n'
    )
text = text.rstrip("\n") + "\n\n" + "\n".join(entries)
path.write_text(text, encoding="utf-8")
print(f"{len(entries)} raises written")
