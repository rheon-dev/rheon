"""Load `_eval_intervals.py` at 3d174eac1 without the compiled extension: the two
`rheon` imports are replaced by stubs, everything else is the file's own text."""
import pathlib, types
import polars as pl

SRC = "python/rheon/polars/_eval_intervals.py"

import subprocess
REPO = pathlib.Path(__file__).resolve().parents[4]
def _at(path, sha="3d174eac1"):
    """The file's text at the reviewed commit, read from git (no worktree needed)."""
    return subprocess.run(["git", "-C", str(REPO), "show", f"{sha}:{path}"], check=True, capture_output=True, text=True).stdout

def load():
    text = _at(SRC)
    text = text.replace("from rheon import spec as _spec_mod\n", "_spec_mod = None\n")
    text = text.replace("from rheon._errors import WrongTypeError\n", "class WrongTypeError(TypeError):\n    pass\n")
    mod = types.ModuleType("_eval_intervals_p7")
    exec(compile(text, str(SRC), "exec"), mod.__dict__)
    return mod

_INPUT_BOUND = 1e100
def _usable(value):
    return value.is_finite() & (value.abs() <= _INPUT_BOUND)
def scored(long):  # eval._scored, verbatim
    long = long.with_columns(pl.col("pred").cast(pl.Float64), pl.col("y").cast(pl.Float64))
    return long.filter(_usable(pl.col("pred")) & _usable(pl.col("y")))
def weighed(long, weight):  # eval._weighed, verbatim
    if weight is not None:
        wexpr = pl.col(weight).cast(pl.Float64)
        long = long.filter(_usable(wexpr) & (wexpr >= 0.0))
    else:
        wexpr = pl.lit(1.0)
    return long.with_columns(wexpr.alias("__w"))
