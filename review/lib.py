"""Helper: call the library of either build in a subprocess."""
import json, os, subprocess, tempfile, numpy as np
PY = os.environ["HOLT_PY"]
PKG = {"rel": os.environ["HOLT_REL"],
       "new": os.environ["HOLT_NEW"]}
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.path.dirname(HERE), "tmp"); os.makedirs(TMP, exist_ok=True)
_n = [0]
def call(build, op, t, y, w=None, kw=None, state_in=None, state_out=None, chunk=None, y_null=None, extra=None):
    _n[0] += 1
    fin = os.path.join(TMP, f"in_{os.getpid()}_{_n[0]}.npz"); fout = os.path.join(TMP, f"out_{os.getpid()}_{_n[0]}.npz")
    d = {"t": t, "y": y}
    if w is not None: d["w"] = w
    if y_null is not None: d["y_null"] = y_null
    for k_, v_ in (extra or {}).items(): d["x_" + k_] = v_
    np.savez(fin, **d)
    env = dict(os.environ, PYTHONPATH=PKG[build], POLARS_MAX_THREADS="1", RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1")
    args = {"op": op, "kw": kw or {}, "state_in": state_in, "state_out": state_out, "chunk": chunk}
    r = subprocess.run([PY, os.path.join(HERE, "worker.py"), fin, fout, json.dumps(args)], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    out = dict(np.load(fout, allow_pickle=True))
    os.remove(fin); os.remove(fout)
    return out
