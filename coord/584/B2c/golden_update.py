"""Update GOLDEN_* constants from `PRINT_GOLDEN=1` output: args: file, printed-output, map name=CONST ..."""
import re, sys
path, out = sys.argv[1], open(sys.argv[2]).read()
src = open(path).read()
for pair in sys.argv[3:]:
    name, const = pair.split("=")
    m = re.search(r"GOLDEN " + re.escape(name) + r": &\[(.*?)\];", out)
    assert m, name
    vals = m.group(1)
    start = src.index(f"const {const}: &[f64] = &[")
    end = src.index("];", start) + 2
    body = ",\n".join("    " + v.strip() for v in vals.split(",") if v.strip())
    src = src[:start] + f"const {const}: &[f64] = &[\n{body},\n];" + src[end:]
open(path, "w").write(src)
