"""Load pure-Python modules of the reviewed tree without its compiled module."""
import sys, types, importlib
WT = "/Users/hgilde/dev/polars-online/.claude/coord/584/wt-P6/python"
def setup():
    pkg = types.ModuleType("rheon"); pkg.__path__ = [WT + "/rheon"]; sys.modules["rheon"] = pkg
    sub = types.ModuleType("rheon.polars"); sub.__path__ = [WT + "/rheon/polars"]; sys.modules["rheon.polars"] = sub
def mod(name):
    return importlib.import_module(name)
