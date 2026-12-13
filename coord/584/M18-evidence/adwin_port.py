"""A Python port of drift/adwin.rs @3d174eac1 (insert, compress, delete_oldest with resum, detect, both ranges),
checked flag for flag against river's ADWIN on shifting streams, then used to measure what river cannot run:
false alarms and delay under range = "window" against range = 1, at several scales of |resid|."""
import math, numpy as np
from collections import deque
class Adwin:
    def __init__(s, delta=0.002, clock=32, M=5, L=5, grace=10, max_width=1_000_000, restart=True, window_range=False, R=1.0):
        s.delta,s.clock,s.M,s.L,s.grace,s.max_width,s.restart=delta,clock,M,L,grace,max_width,restart
        s.wr=window_range; s.R=R; s.reset()
    def reset(s):
        s.total=s.var=s.width=0.0; s.tick=0; s.levels=[deque()]; s.ext=[deque()]
    def insert(s,x):
        s.levels[0].append((x,0.0)); s.ext[0].append((x,x)); s.width+=1.0; inc=0.0
        if s.width>1.0:
            dv=x-s.total/(s.width-1.0); inc=(s.width-1.0)*dv*dv/s.width
        s.var+=inc; s.total+=x
        idx=0
        while len(s.levels[idx])==s.M+1:
            n1=float(1<<idx); t0,v0=s.levels[idx].popleft(); t1,v1=s.levels[idx].popleft()
            mu1,mu2=t0/n1,t1/n1
            if idx+1>=len(s.levels): s.levels.append(deque()); s.ext.append(deque())
            s.levels[idx+1].append((t0+t1, v0+v1+n1*0.5*(mu1-mu2)*(mu1-mu2)))
            a0,b0=s.ext[idx].popleft(); a1,b1=s.ext[idx].popleft(); s.ext[idx+1].append((min(a0,a1),max(b0,b1)))
            if len(s.levels[idx+1])<=s.M: break
            idx+=1
    def delete_oldest(s):
        last=len(s.levels)-1; n=float(1<<last)
        if not s.levels[last]: return
        s.levels[last].popleft(); s.ext[last].popleft(); s.width-=n
        while len(s.levels)>1 and not s.levels[-1]: s.levels.pop(); s.ext.pop()
        n=tot=var=0.0
        for idx in range(len(s.levels)-1,-1,-1):
            nb=float(1<<idx)
            for sb,vb in s.levels[idx]:
                if n==0.0: n,tot,var=nb,sb,vb; continue
                d=tot/n-sb/nb; var=var+vb+n*nb/(n+nb)*d*d; tot+=sb; n+=nb
        s.total,s.var=tot,var
    def range_now(s):
        if not s.wr: return s.R
        lo=min((a for l in s.ext for a,_ in l), default=math.inf); hi=max((b for l in s.ext for _,b in l), default=-math.inf)
        return hi-lo if hi>=lo else 0.0
    def detect(s):
        change=False; s.tick+=1
        if s.tick%s.clock!=0 or s.width<=s.grace: return False
        passes=sum(len(l) for l in s.levels)+1
        for _ in range(passes):
            reduce=False; n0,n1,u0,u1=0.0,s.width,0.0,s.total
            d=math.log(2.0*math.log(s.width)/s.delta); r=s.range_now(); stop=False
            for idx in range(len(s.levels)-1,-1,-1):
                size=float(1<<idx); cnt=len(s.levels[idx])
                for k in range(cnt):
                    n0+=size; n1-=size; tk=s.levels[idx][k][0]; u0+=tk; u1-=tk
                    if (idx==0 and k==cnt-1) or n1<=0.0: stop=True; break
                    dmean=u0/n0-u1/n1
                    if n1>=s.L and n0>=s.L:
                        m=1.0/(n0-s.L+1.0)+1.0/(n1-s.L+1.0)
                        eps=math.sqrt(2.0*m*(s.var/s.width)*d)+2.0/3.0*d*m*r
                        if abs(dmean)>eps:
                            reduce=True; change=True
                            if s.width>0.0: s.delete_oldest(); stop=True; break
                if stop: break
            if not reduce: break
        return change
    def update(s,x):
        s.insert(x)
        while s.width>s.max_width and sum(len(l) for l in s.levels)>0: s.delete_oldest()
        c=s.detect()
        if c and s.restart: s.reset()
        return c
if __name__=="__main__":
    from river import drift
    rng=np.random.default_rng(7)
    # 1. the port against river, flag for flag, on streams that shift several times, at several settings
    for kw in [dict(), dict(clock=1), dict(M=3), dict(clock=4, delta=0.05), dict(L=2, grace=3, clock=1)]:
        x=np.abs(rng.standard_normal(30_000))*np.repeat(rng.choice([0.5,1,2,3],30),1000)+np.repeat(rng.choice([0,0.3],30),1000)
        mine=Adwin(**kw); rv=drift.ADWIN(delta=kw.get("delta",0.002), clock=kw.get("clock",32), max_buckets=kw.get("M",5), min_window_length=kw.get("L",5), grace_period=kw.get("grace",10))
        a=[]; b=[]
        for i,v in enumerate(x):
            if mine.update(float(v)): a.append(i)
            rv.update(float(v))
            if rv.drift_detected: b.append(i)
        print(f"{kw}: port {len(a)} flags, river {len(b)} flags, the same rows: {a==b}")
    # 2. false alarms and delay, range = 1 against range = window, at several scales
    def measure(make, gen, N=200_000):
        a=make(); fa=0
        for v in gen(N): fa+=a.update(float(v))
        delays=[]
        for rep in range(20):
            a=make(); x=np.concatenate([gen(3000), 3.0*gen(3000)]); hit=None
            for i,v in enumerate(x):
                if a.update(float(v)) and i>=3000: hit=i-3000; break
            delays.append(hit if hit is not None else np.inf)
        return fa, float(np.median(delays))
    for name,gen in [("|N(0,1)|", lambda n: np.abs(rng.standard_normal(n))), ("|t3|", lambda n: np.abs(rng.standard_t(3,n)))]:
        for scale in [1.0, 0.01, 100.0]:
            g=lambda n, gen=gen, scale=scale: scale*gen(n)
            f1,d1=measure(lambda: Adwin(), g); fw,dw=measure(lambda: Adwin(window_range=True), g)
            print(f"{name} x {scale}: range=1: {f1} false flags in 200,000 rows, median delay to a threefold rise {d1}; range='window': {fw} false flags, median delay {dw}")
