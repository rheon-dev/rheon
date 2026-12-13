import re,glob
tot=0
for f in sorted(glob.glob('REVIEW-*.md')):
    txt=open(f).read()
    parts=re.split(r'(?m)^(?=#{2,3} )',txt)
    for p in parts:
        head=p.split('\n',1)[0]
        if re.search(r'537|X3|lens 7|no cap|unbounded|without a cap|not capped|no bound',p):
            m=re.match(r'#+ \(?([A-Z]\d+[ab]?-\d+)',p)
            print(f, len(p), head[:150])
            tot+=len(p)
print(tot)
