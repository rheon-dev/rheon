"""X2: grep the non-test source at 3d174eac1 for comparisons of a count against a literal.
Run from the worktree root: python -I ../X2-evidence/grep_counts.py > ../X2-evidence/cmp_hits.txt
Cuts each Rust file at its inline `#[cfg(test)] mod x {` so test code is not read."""
import re, sys, pathlib
files = pathlib.Path("../X2-evidence/src_files.txt").read_text().split()
NUM = r"(?:[2-9]|[1-9][0-9_]+)(?:\.[0-9]+)?(?:e[0-9]+)?(?:_?(?:usize|u32|u64|f64|i64))?"
OP = r"(?:<=|>=|<|>|==|!=)"
ident = r"[A-Za-z_][A-Za-z0-9_\.\(\)\[\]]*"
pat1 = re.compile(rf"({ident})\s*{OP}\s*({NUM})\b(?!\s*\*\s*[a-z])")
pat2 = re.compile(rf"\b({NUM})\s*{OP}\s*({ident})")
kw = re.compile(r"row|count|seen|obs|learn|sample|n_kish|n_eff|w_sum|weight|len\(\)|\bn\b|\bm\b|\.n\b|warm|fill|held|buf|pairs|event|steps|age|since|periods|\bnj\b|\bnn\b|size|filled|ticks|runs|cnt|num", re.I)
skip = re.compile(r"^\s*(//|///|//!|#|\*|\"\"\"|assert|debug_assert)")
out = []
for f in files:
    p = pathlib.Path(f)
    lines = p.read_text(errors="replace").split("\n")
    cut = len(lines)
    if f.endswith(".rs"):
        for i, l in enumerate(lines):
            if l.startswith("#[cfg(test)]"):
                nxt = "".join(lines[i+1:i+4])
                if re.search(r"^\s*(pub(\(crate\))? )?mod \w+ \{", nxt, re.M) or re.match(r"\s*mod \w+ \{", lines[i+1] if i+1 < len(lines) else ""):
                    cut = i; break
    for i, l in enumerate(lines[:cut]):
        if skip.match(l): continue
        code = l.split("//")[0]
        for m in list(pat1.finditer(code)) + list(pat2.finditer(code)):
            if kw.search(m.group(0)):
                out.append(f"{f}:{i+1}:{l.strip()[:200]}")
                break
print("\n".join(out))
