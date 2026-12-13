"""Load rheon.polars._formula and _basis from the 3d174eac1 worktree without the
compiled extension: stub packages (no __init__ run) and a stub parse_duration.
Only Python-side tree building is exercised; nothing native runs."""
import sys, types, importlib, re
WT = "/Users/hgilde/dev/polars-online/.claude/coord/584/wt-P2/python"

def _pkg(name, path):
    m = types.ModuleType(name)
    m.__path__ = [path]
    sys.modules[name] = m
    return m

_pkg("rheon", WT + "/rheon")
_pkg("rheon.polars", WT + "/rheon/polars")
stub = types.ModuleType("rheon._rheon")
_UNITS = {"ns": 1, "us": 1_000, "ms": 1_000_000, "s": 10**9, "m": 60 * 10**9, "h": 3600 * 10**9, "d": 86400 * 10**9, "w": 7 * 86400 * 10**9}
def parse_duration(text):
    parts = re.findall(r"(-?\d+)(ns|us|ms|s|m|h|d|w)", text)
    if not parts or "".join(a + b for a, b in parts) != text:
        raise ValueError(text)
    return sum(int(a) * _UNITS[b] for a, b in parts)
stub.parse_duration = parse_duration
stub.format_duration = lambda ns: f"{ns}ns"
sys.modules["rheon._rheon"] = stub
formula = importlib.import_module("rheon.polars._formula")
basis = importlib.import_module("rheon.polars._basis")
