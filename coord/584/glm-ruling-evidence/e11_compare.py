import json, numpy as np
d = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence/"
base = json.load(open(d + "e11_nulls_slot4.json")); new = json.load(open(d + "e11_nulls_slot3.json"))
def first(nulls, n=3000):
    s = set(nulls); i = 0
    while i in s: i += 1
    return i
for name in ("outlier_at_row_30", "rare_category_near_0"):
    print(name); same = True; tb = tn = 0; cb = []; cn = []
    for seed in range(20):
        b, m = base[f"{name}:{seed}"], new[f"{name}:{seed}"]
        fb, fn = first(b), first(m)
        after_b = [i for i in b if i > fb]; after_n = [i for i in m if i > fn]
        late_n = [i for i in m if i > fb]
        same &= (late_n == after_b); tb += len(b); tn += len(m); cb.append(len(after_b)); cn.append(len(after_n))
        extra = [i for i in after_n if i < fb]
        if after_b or after_n:
            print(f"  seed {seed:2d}: first predicted row base {fb:4d} branch {fn:4d} | counted nulls base {len(after_b):2d} branch {len(after_n):2d} | branch nulls in base's withheld stretch {extra} | rows predicted (non-null) of 3000: base {3000 - len(b)} branch {3000 - len(m)}")
    print(f"  null rows after base's first predicted row identical on every seed: {same}")
    print(f"  all null rows over 20 seeds x 3000 rows: base {tb}, branch {tn}; the grid's count sorted: base {sorted(cb)} branch {sorted(cn)}")
