import concurrent.futures as cf, subprocess, time, os, sys, json
from pathlib import Path
SLOT = Path("/Users/hgilde/dev/polars-online/.claude/slots/7")
HERE = Path(__file__).resolve().parent
files = sorted(str(p.relative_to(SLOT)) for p in (SLOT / "tests").glob("test_*.py"))
if len(sys.argv) > 1: files = sys.argv[1:]
env = {**os.environ, "PATH": f"{HERE/'bin'}:{os.environ['PATH']}", "PYTHONPATH": str(HERE), "HYPOTHESIS_PROFILE": "essential", "CARGO_BUILD_JOBS": "6"}
def one(f):
    t = time.time()
    try:
        r = subprocess.run([str(SLOT/".venv/bin/python"), "-m", "pytest", "-q", "-p", "noext", "-p", "no:cacheprovider", "-m", "not soak and not oracle_grid", f], cwd=SLOT, env=env, capture_output=True, text=True, timeout=240)
        rc, out = r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        rc, out = "timeout", ""
    (HERE/"logs"/(Path(f).name+".log")).write_text(out)
    last = [l for l in out.splitlines() if l.strip()][-1:] 
    return f, rc, round(time.time()-t, 1), last[0] if last else ""
with cf.ThreadPoolExecutor(4) as ex:
    res = list(ex.map(one, files))
json.dump(res, open(HERE/"result.json","w"), indent=0)
for f, rc, dt, last in res:
    if rc == 0: print(f, dt, last)
