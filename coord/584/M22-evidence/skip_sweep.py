"""Sweep rheon-core/src for structs (and struct variants) whose derived
Serialize has a skip_serializing_if field that is not the last serialized
field, or more than one such field: the crate's compact-encoding rule
(tests/state_encoding.rs header)."""
import re, sys, pathlib

root = pathlib.Path(sys.argv[1])
out = []
for p in sorted(root.rglob("*.rs")):
    rel = p.relative_to(root)
    s = str(rel)
    if "/tests/" in "/" + s or s.endswith("tests.rs") or "_tests" in s or "/tests_" in s or s.startswith("tests"):
        continue
    text = p.read_text()
    lines = text.split("\n")
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        m = re.match(r"^(\s*)(pub(\([a-z:\s]+\))?\s+)?struct\s+(\w+)[^;{(]*\{\s*$", line)
        if not m:
            i += 1
            continue
        indent = m.group(1)
        name = m.group(4)
        # attributes above
        j = i - 1
        attrs = []
        while j >= 0 and (lines[j].strip().startswith("#[") or lines[j].strip().startswith("///") or lines[j].strip().startswith("//") or lines[j].strip().endswith(")]") or lines[j].strip().startswith(")]") ):
            attrs.append(lines[j])
            j -= 1
        derives = " ".join(attrs)
        ser = "Serialize" in derives
        # walk the body
        k = i + 1
        fields = []  # (lineno, name, skip_if, skipped)
        pend = []
        depth = 1
        while k < n:
            l = lines[k]
            st = l.strip()
            if l.startswith(indent + "}") and depth == 1:
                break
            if st.startswith("#["):
                # gather multi-line attribute
                a = st
                while a.count("[") > a.count("]") and k + 1 < n:
                    k += 1
                    a += " " + lines[k].strip()
                pend.append(a)
            elif st.startswith("//") or st == "":
                pass
            else:
                fm = re.match(r"^(pub(\([a-z:\s]+\))?\s+)?(r#)?(\w+)\s*:", st)
                if fm and l.startswith(indent + "    ") and not l.startswith(indent + "     "):
                    a = " ".join(pend)
                    skipped = bool(re.search(r"serde\([^)]*\bskip\b(?!_)", a)) or "skip_serializing)" in a or "skip_serializing," in a
                    skip_if = "skip_serializing_if" in a
                    fields.append((k + 1, fm.group(4), skip_if, skipped))
                    pend = []
            k += 1
        if ser:
            live = [f for f in fields if not f[3]]
            skips = [f for f in live if f[2]]
            bad = False
            if len(skips) > 1:
                bad = True
            elif len(skips) == 1 and live and skips[0] is not live[-1]:
                bad = True
            if bad:
                out.append((s, i + 1, name, [(f[0], f[1]) for f in skips], live[-1][1] if live else None, len(live)))
        i = k + 1
for s, ln, name, skips, last, nlive in out:
    print(f"{s}:{ln} struct {name} ({nlive} fields, last={last}): skipping fields " + ", ".join(f"{n}@{l}" for l, n in skips))
print(len(out), "structs")
