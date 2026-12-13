import re,sys,glob,os
d=sys.argv[1]
names=sys.argv[2:]
res={}
loads={}
for n in names:
    for r in (1,2):
        f=os.path.join(d,f"{n}_{r}.txt")
        txt=open(f).read()
        loads[(n,r)]=re.search(r"load averages: ([\d.]+)",txt).group(1)
        for m in re.finditer(r"hmm k=(\d+) hl=([\d.]+)\s+best\s+([\d.]+)",txt):
            k,h,v=int(m.group(1)),float(m.group(2)),float(m.group(3))
            res.setdefault((k,h),{}).setdefault(n,[]).append(v)
print("loads",loads)
print("k hl "+" ".join(f"{n:>22}" for n in names))
for key in sorted(res):
    row=res[key]
    print(f"{key[0]:2d} {key[1]:6.0f} "+" ".join(f"{min(row[n]):10.1f} ({max(row[n]):7.1f})" for n in names))
