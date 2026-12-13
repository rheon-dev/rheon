"""Every named numeric constant in rheon-core/rheon-polars source (non-test files),
and whether any Rust test file or in-file test module or Python test names it."""
import re, sys, subprocess, collections
from pathlib import Path
wt = Path(sys.argv[1])
files = subprocess.run(["git","ls-files","crates/rheon-core/src","crates/rheon-polars/src"],cwd=wt,capture_output=True,text=True).stdout.split()
def is_test_file(f):
    n = Path(f).name
    return bool(re.search(r"(^|_)tests?(_\w+)?\.rs$|/tests?/", f)) or n.endswith("_tests.rs")
const_re = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?const\s+([A-Z][A-Z0-9_]+)\s*:\s*(f64|usize|u32|u64|i64|f32)\s*=\s*([^;]+);", re.M)
consts = {}
test_text = []
for f in files:
    if not f.endswith(".rs"): continue
    t = (wt/f).read_text(encoding="utf-8", errors="replace")
    if is_test_file(f):
        test_text.append(t); continue
    # split off in-file test module
    m = re.search(r"#\[cfg\(test\)\]\s*mod\s+\w+\s*\{", t)
    body, tail = (t[:m.start()], t[m.start():]) if m else (t, "")
    test_text.append(tail)
    for name, ty, val in const_re.findall(body):
        consts.setdefault(name, []).append((f, ty, val.strip()[:40]))
for d in ["crates/rheon-core/tests","crates/rheon-polars/tests","tests"]:
    for p in (wt/d).rglob("*"):
        if p.suffix in (".rs",".py"):
            test_text.append(p.read_text(encoding="utf-8", errors="replace"))
blob = "\n".join(test_text)
named = {n for n in consts if re.search(r"\b%s\b" % n, blob)}
# a threshold-ish heuristic: used in a comparison in the source
src_blob = "\n".join((wt/f).read_text(encoding="utf-8",errors="replace") for f in files if f.endswith(".rs") and not is_test_file(f))
cmp = {n for n in consts if re.search(r"(<=?|>=?)\s*%s\b|\b%s\s*(<=?|>=?)" % (n,n), src_blob)}
print("named numeric consts:", len(consts), " used in a comparison:", len(cmp))
print("comparison consts named by some test:", len(cmp & named), " named by none:", len(cmp - named))
by_mod = collections.Counter()
for n in sorted(cmp - named):
    f = consts[n][0][0]
    by_mod[f.split("/src/")[1].split("/")[0].removesuffix(".rs")] += 1
print("unnamed comparison consts by module (top 25):", by_mod.most_common(25))
for n in sorted(cmp - named)[:400]:
    f, ty, v = consts[n][0]
    print(f"  {n} = {v}  ({f.split('/src/')[1]})")
