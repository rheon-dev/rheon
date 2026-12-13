import tomllib,os
W='/Users/hgilde/dev/polars-online/.claude/coord/584/wt-X4/'
new=tomllib.load(open(W+'writing_ratchet.toml','rb'))
py=[]
for d,_,fs in os.walk(W+'python/rheon'):
    for f in fs:
        if f.endswith('.py'): py.append(os.path.relpath(os.path.join(d,f),W))
for check in ['docstrings','messages']:
    t=set(new[check]); fin=set(new['finished'][check])
    print(check,"python files with no table:",sorted(p for p in py if p not in t))
    print(check,"python files with a table but not [finished]:",sorted(p for p in py if p in t and p not in fin))
voc=set(new['vocabulary'])
print("vocab: py files lacking #docstrings table:",sorted(p for p in py if p+'#docstrings' not in voc))
import glob
docs=[os.path.relpath(p,W) for p in glob.glob(W+'docs/**/*.md',recursive=True)]
print("sentences table:",list(new['sentences'])[:3],len(new['sentences']))
