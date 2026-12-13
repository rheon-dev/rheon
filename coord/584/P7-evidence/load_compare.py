"""Load `_eval_compare.py` at 3d174eac1 without the compiled extension. The `rheon` imports are
replaced by stubs (scipy for the two tail functions); `_GwState` and the rest are the file's own."""
import pathlib, sys, types
from scipy import stats

SRC = "python/rheon/polars/_eval_compare.py"

import subprocess
REPO = pathlib.Path(__file__).resolve().parents[4]
def _at(path, sha="3d174eac1"):
    """The file's text at the reviewed commit, read from git (no worktree needed)."""
    return subprocess.run(["git", "-C", str(REPO), "show", f"{sha}:{path}"], check=True, capture_output=True, text=True).stdout

def load():
    text = _at(SRC)
    text = text.replace("from rheon import _rheon as _native\n", "")
    text = text.replace("from rheon._errors import RefusedValueError, WrongTypeError\n",
                        "class RefusedValueError(ValueError):\n    pass\nclass WrongTypeError(TypeError):\n    pass\n")
    text = text.replace("from rheon._renamed import renamed_keywords\n",
                        "def renamed_keywords(*a, **k):\n    return lambda f: f\n")
    mod = types.ModuleType("_eval_compare_p7")
    mod._native = types.SimpleNamespace(
        special_chi2_sf=lambda x, df: float(stats.chi2.sf(x, df)),
        special_student_t_sf=lambda x, df: float(stats.t.sf(x, df)),
    )
    sys.modules[mod.__name__] = mod  # dataclasses looks the module up
    exec(compile(text, str(SRC), "exec"), mod.__dict__)
    return mod
