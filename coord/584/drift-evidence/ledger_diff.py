"""Every number of a ledger group family, v2.0.0 against the branch (gaps to the ideal)."""
import sys, tomllib
old = tomllib.load(open(sys.argv[1], "rb")); new = tomllib.load(open(sys.argv[2], "rb"))
pats = sys.argv[3:]
for key in sorted(new["case"]):
    if not any(key.startswith(p) for p in pats): continue
    n = new["case"][key]; o = old["case"].get(key)
    if o is None:
        print(f"{key:75s} NEW"); continue
    row = []
    for f in ("worst", "p95"):
        if f in n and f in o:
            go, gn = abs(o[f] - o.get("ideal", 0)), abs(n[f] - n.get("ideal", 0))
            row.append(f"{f} {go:.6g} -> {gn:.6g} ({(gn / go - 1) * 100 if go else float('nan'):+.1f}%)")
    print(f"{key:75s} " + "   ".join(row))
