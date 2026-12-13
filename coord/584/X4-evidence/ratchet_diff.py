import tomllib,sys
W='/Users/hgilde/dev/polars-online/.claude/coord/584/'
new=tomllib.load(open(W+'wt-X4/writing_ratchet.toml','rb')); old=tomllib.load(open(W+'X4-evidence/writing_ratchet_v2.0.0.toml','rb'))
print("top-level keys:",list(new.keys()))
def tot(r): return sum(r.values()) if isinstance(r,dict) else r
for check in [k for k in new if k not in('finished','accepted')]:
    n=new[check]; o=old.get(check,{})
    if not isinstance(n,dict): continue
    tot_new=0; rows=[]
    for path,rules in n.items():
        s=tot(rules)
        if path not in o:
            if s>0: tot_new+=s; rows.append((s,path,rules))
        elif s>tot(o[path]): rows.append((s-tot(o[path]),path+"  (ROSE from %d to %d)"%(tot(o[path]),s),{}))
    print(f"\n== {check}: files={len(n)}; held findings in files added since 2.0.0 = {tot_new}; all held now={sum(tot(r) for r in n.values())}; at 2.0.0={sum(tot(r) for r in o.values())}; new files={len([p for p in n if p not in o])}; new files in [finished]={len([p for p in n if p not in o and p in new['finished'].get(check,[])])}")
    for s,p,r in sorted(rows,key=lambda x:-x[0])[:12]: print("   ",s,p,dict(r) if r else '')
print("\naccepted now:",len(new.get('accepted',[])),"at 2.0.0:",len(old.get('accepted',[])))
