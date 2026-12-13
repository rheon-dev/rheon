import re, sys, tomllib
from pathlib import Path
wt = Path(sys.argv[1])
kinds = re.findall(r'"([a-z_]+)",', re.search(r"KINDS: &'static \[&'static str\] = &\[(.*?)\];", (wt/"crates/rheon-polars/src/spec/kind.rs").read_text(), re.S).group(1))
cov = (wt/"docs/records/ORACLE-COVERAGE.md").read_text().splitlines()
inv = cov[197:524]
testing = (wt/"docs/TESTING.md").read_text().splitlines()[128:219]
led = tomllib.loads((wt/"oracles.toml").read_text())
groups = led["group"]
tests = sorted(p.name for p in (wt/"tests").glob("test_*.py"))
for k in kinds:
    pat = re.compile(r"`(po\.|rp\.)?%s[(`]" % re.escape(k))
    rows = [l for l in inv if l.startswith("|") and pat.search(l.split("|")[1] if l.count("|")>2 else "")]
    st = {}
    for l in rows:
        s = l.rstrip().rstrip("|").split("|")[-1].strip().split()[0] if l.count("|")>3 else "?"
        st[s] = st.get(s,0)+1
    trows = [l for l in testing if l.startswith("|") and pat.search(l.split("|")[1] if l.count("|")>2 else "")]
    g = [n for n in groups if re.search(r"(^|[._])%s($|[._])" % re.escape(k), n)]
    files = [t for t in tests if k in t]
    print(f"{k:26s} cov_rows={len(rows):3d} {st} testing_rows={len(trows)} ledger_groups={len(g)} files={len(files)}")
