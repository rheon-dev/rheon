import json,sys,subprocess,datetime as d
def p(s): return d.datetime.fromisoformat(s.replace('Z','+00:00')) if s else None
run=sys.argv[1]
out=subprocess.run(['gh','api',f'repos/rheon-dev/rheon/actions/runs/{run}/jobs?per_page=100&filter=all','--paginate','--jq','.jobs[] | select(.name|test("test \\\\(")) | @json'],capture_output=True,text=True).stdout
now=d.datetime.now(d.timezone.utc)
for line in out.splitlines():
    j=json.loads(line)
    s,c=p(j['started_at']),p(j['completed_at']) or now
    print(j['name'], j['conclusion'], round((c-s).total_seconds()/60))
    for st in j['steps']:
        a,b=p(st['started_at']),p(st['completed_at'])
        if a and not b: b=now
        m=(b-a).total_seconds()/60 if a and b else 0
        if m>1: print('   %-40s %s %.1f'%(st['name'][:40],st['conclusion'],m))
