import re,sys,glob,os
ids=sys.argv[1:]
out=[]
for f in sorted(glob.glob('REVIEW-*.md')):
    txt=open(f).read()
    # split on '### '
    parts=re.split(r'(?m)^(?=### )',txt)
    for p in parts:
        m=re.match(r'### \(?([A-Z]\d+[ab]?-\d+)',p)
        if m and m.group(1) in ids:
            out.append(f'===== {f}\n'+p.strip()+'\n')
print('\n'.join(out))
