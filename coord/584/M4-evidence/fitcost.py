# Replica of dcc/fit.rs's projected Fisher scoring (k = 2, DCC), counting passes over the buffer.
import numpy as np, math, itertools, sys
sys.path.insert(0,'.')
from dcc_face import run, corr_stream
CAP = 1-1e-4
def project(x, h, c=np.ones(2), cap=CAP):
    p=len(x)
    try: hinv=np.linalg.inv(h)
    except np.linalg.LinAlgError: h=np.eye(p); hinv=np.eye(p)
    if not np.all(np.isfinite(hinv)): h=np.eye(p); hinv=np.eye(p)
    best=None
    for mask in range(1<<(p+1)):
        held=[r for r in range(p+1) if mask>>r & 1]
        if len(held)>p: continue
        A=np.array([np.eye(p)[r] if r<p else c for r in held]).reshape(len(held),p)
        y=np.array(x,float)
        if held:
            rhs=np.array([0.0 if r<p else cap for r in held])-A@x
            S=A@hinv@A.T
            try: mu=np.linalg.solve(S,rhs)
            except np.linalg.LinAlgError: continue
            y=y+hinv@A.T@mu
        if np.any(y<-1e-12) or c@y>cap+1e-12 or not np.isfinite(c@y): continue
        d=y-x; dist=d@h@d
        if best is None or dist<best[0]: best=(dist,y)
    y=np.zeros(p) if best is None else best[1].copy()
    y=np.maximum(y,0.0)
    for _ in range(4):
        s=c@y
        if s<=cap: break
        y*=cap/s*(1-2.2e-16)
    return y
def fit_count(z):
    passes=0
    best=None
    for a in (0.01,0.03,0.06):
        for b in (0.85,0.93,0.97):
            th=project(np.array([a,b]),np.eye(2)); v=run(z,th[0],th[1]); passes+=1
            if best is None or v>best[0]: best=(v,th)
    theta=best[1]; it=0; why="max_iter"
    while it<100:
        it+=1
        f,g,h,_=run(z,theta[0],theta[1],True); passes+=1
        if f<=-1e299: why="objective none"; break
        hr=h.copy(); hr[0,0]+=1e-10*h[0,0]; hr[1,1]+=1e-10*h[1,1]
        try:
            d=np.linalg.solve(hr,g)
            if not np.all(np.isfinite(d)): raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            why="singular"; break
        acc=None; s=1.0
        for _ in range(31):
            cand=project(theta+s*d,h)
            if np.array_equal(cand,theta): break
            fc=run(z,cand[0],cand[1]); passes+=1
            if fc>-1e299 and fc>=f+1e-4*(g@(cand-theta)):
                acc=(cand,fc); break
            s*=0.5
        if acc is None: why="no ascent"; break
        cand,fc=acc
        small=np.all(np.abs(cand-theta)<=1e-10); flat=abs(fc-f)<=1e-12*(1+abs(f))
        theta=cand
        if small or flat: why="small/flat"; break
    passes+=2  # the meat pass and f(0)
    return passes,it,why,theta
for n in (512, 2048, 8184):
    res=[]
    for seed in range(6):
        z=corr_stream(np.full(n,0.5), 900+seed)
        p,it,why,th=fit_count(z)
        res.append((p,it,why,round(float(th[0]),5),round(float(th[1]),4)))
    print("null stream n=%d:"%n, res)
for n in (2048,):
    for seed in range(3):
        # a true DCC for comparison
        rng=np.random.default_rng(seed); a,b=0.04,0.93; q=np.array([[1,.5],[.5,1.]]); qb=q.copy(); rows=[]
        for _ in range(n):
            d=np.sqrt(np.diag(q)); zt=np.linalg.cholesky(q/np.outer(d,d))@rng.standard_normal(2)
            q=(1-a-b)*qb+a*np.outer(zt,zt)+b*q; rows.append(zt)
        print("DCC stream n=%d:"%n, fit_count(np.array(rows))[:3])
