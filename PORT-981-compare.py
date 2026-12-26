import math, sys, numpy as np
from port981 import Reg, Exact
from forms981 import *
N=200
class Port:
    def __init__(s,n,name,**kw): s.m=Reg(1,n,**kw); s.name=name; s.segs=0
    def step(s,x,y,w):
        v=s.m.step([x],y,w); s.ev=s.m.events
        r=Agg()
        if v is None or not v["w"]: return r
        r.n=-1; r.w=v["w"]; r.vx,r.vy,r.c=v["fv"][0],v["yv"],v["c"][0]; return r
FORMS=[lambda n:Port(n,"2.2.0",mend=False),lambda n:Port(n,"981 as built"),lambda n:Port(n,"981 + review",fix_runs=True,fix_snap=True,carry=True,fix_proof=True,floor_target_in_less=False),
       lambda n:Segments(n,"open"),lambda n:Segments(n,"apart"),TwoStacks]
def streams():
    g=np.random.default_rng(3); T=1600; e=lambda:g.standard_normal(T); r=700
    def base():
        x=e(); return x,0.5*x+0.3*e(),np.ones(T)
    x,y,w=base(); yield "normal",x,y,w
    x,y,w=base(); yield "a target of 0, 3 on a row in 200",x,np.where(g.random(T)<1/200,3.0,0.0),w
    x,y,w=base(); yield "a target of 0 or 1",x,np.where(g.random(T)<1/50,1.0,0.0),w
    for s in (1e5,1e7,6e7,1e9,1e14,1e15,1e20,1e100):
        x,y,w=base(); x[r]=s; yield f"x: one of {s:.0e}",x,y,w
        if s in (1e7,1e9,1e15): x,y,w=base(); y[r]=s; yield f"y: one of {s:.0e}",x,y,w
    x,y,w=base(); x[r]=1e9; x[r+30]=1e5; yield "x: 1e9, 1e5 30 on",x,y,w
    x,y,w=base(); y[r:r+5]=[1e12,1e6,1e9,3e5,1e7]; yield "y: five sizes",x,y,w
    for s in (1e3,1e6,1e10): x,y,w=base(); x[r:]+=s; yield f"x: level moves by {s:.0e}",x,y,w
    x,y,w=base(); yield "x: a trend",np.arange(float(T)),y,w
    x,y,w=base(); yield "x: Cauchy",g.standard_cauchy(T),y,w
    x,y,w=base(); x[:r]*=1e9; yield "x: scale falls by 1e9",x,y,w
    x,y,w=base(); x[r:]*=1e9; yield "x: scale rises by 1e9",x,y,w
    x,y,w=base(); yield "x: scale halves every 50",x*0.5**(np.arange(T)//50),y,w
    x,y,w=base(); yield "weights fall 1 to 1e-6",x,y,np.where(np.arange(T)<r,1.0,1e-6)
    x,y,w=base(); yield "weights log-normal(3)",x,y,np.exp(3*e())
def exact(rows):
    from fractions import Fraction as F
    X=[(F(a),F(b),F(c)) for a,b,c in rows]; W=sum(c for *_,c in X); mx=sum(a*c for a,_,c in X)/W; my=sum(b*c for _,b,c in X)/W
    return W and (sum(c*(a-mx)**2 for a,_,c in X)/W,sum(c*(b-my)**2 for _,b,c in X)/W,sum(c*(a-mx)*(b-my) for a,b,c in X)/W)
def main(sel=None):
    for name,x,y,w in streams():
        if sel and sel not in name: continue
        fs=[f(N) for f in FORMS]; rec=[[0.0,0.0,0,0] for _ in fs]
        T=len(x); pick=sorted(set(range(400,T,37))|set(range(705,712))|set(range(898,1115,6))|{899,900,901,902,929,930,931,932})
        pick=set(p for p in pick if p<T)
        for t in range(T):
            vs=[f.step(float(x[t]),float(y[t]),float(w[t])) for f in fs]
            if t in pick:
                ex=exact(list(zip(x[t-N+1:t].tolist(),y[t-N+1:t].tolist(),w[t-N+1:t].tolist()))); W=float(sum(map(float,w[t-N+1:t])))
                sx,sy,c=(float(q) for q in ex)
                for v,rr in zip(vs,rec):
                    if v.w<0.99*W: rr[3]+=1; continue
                    er=max(abs(v.vx-sx)/sx if sx else (1.0 if v.vx else 0),abs(v.vy-sy)/sy if sy else (1.0 if v.vy else 0), abs(v.c-c)/math.sqrt(sx*sy) if sx and sy else 0)
                    if not math.isfinite(er): er=1e300
                    rr[0]=max(rr[0],er); rr[2]+=er>0.1
                    if t>=1105: rr[1]=max(rr[1],er)
        print(f"{name}")
        for f,rr in zip(fs,rec): print(f"   {f.name:18} worst {rr[0]:8.1e}  from the 2nd window {rr[1]:8.1e}  rows off by 10% {rr[2]:3}  rows short of the window {rr[3]:3}  segments {f.segs}")
        sys.stdout.flush()
main(*sys.argv[1:])
