import re, sys
from pathlib import Path
wt = Path(sys.argv[1])
kinds = re.findall(r'"([a-z_]+)",', re.search(r"KINDS: &'static \[&'static str\] = &\[(.*?)\];", (wt/"crates/rheon-polars/src/spec/kind.rs").read_text(), re.S).group(1))
inv = (wt/"docs/records/ORACLE-COVERAGE.md").read_text().splitlines()[197:524]
for k in kinds:
    pat = re.compile(r"`(po\.|rp\.)?%s[(`]" % re.escape(k))
    ds = []
    for l in inv:
        cells = [c.strip() for c in l.strip().strip("|").split("|")]
        if len(cells) >= 5 and pat.search(cells[0]):
            ds.append(cells[-2])
    real = [d for d in ds if d not in ("—", "-", "") and "known truth" not in d.lower()]
    print(f"{k:26s} rows={len(ds):2d} with a known dataset={len(real):2d}  {'; '.join(sorted(set(real)))[:120]}")
