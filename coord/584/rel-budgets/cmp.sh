#!/bin/bash
# usage: cmp.sh shaA shaB [shaC ...]: instructions per case, ratio of each to the first
cd /Users/hgilde/dev/polars-online/.claude/coord/584/rel-budgets
python3 - "$@" <<'PY'
import sys
shas=sys.argv[1:]
def load(s):
    d={}
    for line in open(f"t-{s}.txt"):
        p=line.split()
        if len(p)>=5 and p[4]=="ins": d[p[0]]=float(p[3])
    return d
D=[load(s) for s in shas]
print(f"{'case':30s}"+"".join(f"{s[:9]:>12s}" for s in shas))
for c in D[0]:
    row=f"{c:30s}{D[0][c]:12.0f}"
    for d in D[1:]:
        v=d.get(c)
        row+= f"{(v/D[0][c]-1)*100:+11.1f}%" if v else f"{'-':>12s}"
    print(row)
PY
