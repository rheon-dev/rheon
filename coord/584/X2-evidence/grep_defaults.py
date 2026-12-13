"""X2: literal defaults and floors in non-test source (unwrap_or(N), .max(N), .min(N), max(a, N), struct defaults)."""
import re, pathlib
files = pathlib.Path("../X2-evidence/src_files.txt").read_text().split()
pats = [re.compile(p) for p in [
    r"unwrap_or\(\s*[0-9][0-9_\.]*(e[0-9]+)?\s*\)",
    r"\.(max|min)\(\s*[0-9][0-9_\.]*\s*\)",
    r"\b(max|min)\(\s*[A-Za-z_][\w\.]*\s*,\s*[0-9][0-9_\.]*\s*\)",
    r"\b(max|min)\(\s*[0-9][0-9_\.]*\s*,",
    r"\b(warm|min_rows|min_obs|burn|grace|start_rows|min_samples|min_periods|min_weight|min_count|min_n|warm_start|n_min|min_len|first_rows|init_rows|refit_rows|window_rows|prior_rows)\w*\s*[:=]\s*[0-9][0-9_\.]*",
]]
skip = re.compile(r"^\s*(//|///|//!|\*|assert|debug_assert)")
for f in files:
    lines = pathlib.Path(f).read_text(errors="replace").split("\n")
    cut = len(lines)
    if f.endswith(".rs"):
        for i, l in enumerate(lines):
            if l.startswith("#[cfg(test)]") and i + 1 < len(lines) and re.match(r"\s*(pub(\(crate\))? )?mod \w+ \{", lines[i+1]):
                cut = i; break
    for i, l in enumerate(lines[:cut]):
        if skip.match(l): continue
        code = l.split("//")[0] if f.endswith(".rs") else l
        if any(p.search(code) for p in pats):
            print(f"{f}:{i+1}:{l.strip()[:190]}")
