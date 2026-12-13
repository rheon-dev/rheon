"""X2: comparisons of a count/weight/Kish size against an expression (not only a literal)."""
import re, pathlib
files = [f for f in pathlib.Path("../X2-evidence/src_files.txt").read_text().split() if f.endswith(".rs")]
lhs = r"(?:kish|n_eff|nobs|n_obs|rows\w*|present|aged|seen|learned|count\(\)|self\.n\b|\bnj\b|w_sum|n_learned|\bnn\b|events|errors|filled|fill\b|held\.len\(\)|buf\.len\(\)|ring\.len\(\)|\blen\b)"
pat = re.compile(rf"\b[\w\.\(\)\[\]]*{lhs}[\w\.\(\)\[\]]*\s*(<=|>=|<|>)\s*[^=;{{]+")
skip = re.compile(r"^\s*(//|assert|debug_assert)")
for f in files:
    lines = pathlib.Path(f).read_text(errors="replace").split("\n")
    cut = len(lines)
    for i, l in enumerate(lines):
        if l.startswith("#[cfg(test)]") and i + 1 < len(lines) and re.match(r"\s*(pub(\(crate\))? )?mod \w+ \{", lines[i+1]):
            cut = i; break
    for i, l in enumerate(lines[:cut]):
        if skip.match(l): continue
        code = l.split("//")[0]
        if "for " in code and " in " in code: continue
        m = pat.search(code)
        if m and not re.search(r"(<=|>=|<|>)\s*(0|0\.0|1|1\.0|self\.cfg\.\w+|cap|n|m|k|len|total|limit|bound|max\w*|capacity|self\.\w*cap\w*)\s*[\)\{&|]*\s*$", m.group(0).strip()):
            print(f"{f}:{i+1}:{l.strip()[:170]}")
