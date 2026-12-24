"""The level on the library: 2.2.0 against this build, known and heuristic starts, exp5-like, and the load."""
import sys; sys.path.insert(0,"./sim")
import numpy as np; from models import *; from lib import call
hl=20.;r,ql,qb=matched(hl);K=8;N=700
def go(name,step,w,start,seed):
    rng=np.random.default_rng([seed,int(step),len(name)]); s=np.full(N,1.)
    if name=="poisson": s=rng.exponential(1,N)
    s[0]=0;l,b,y=llt_paths(s,K,r,ql,qb,rng);t=np.cumsum(s)*step
    ww=np.full(N,float(w)); 
    kw={"half_life":hl*step,"trend_half_life":4*hl*step,"start":start,"min_weight":0.0}
    if start=="known": kw|={"initial_level":[0.]*K,"initial_trend":[0.]*K}
    p={bd:call(bd,"run",t,y,w=ww,kw=dict(kw))["pred"] for bd in("rel","new")}
    st=f"tmp/l{seed}.state"; c=60
    call("rel","run",t[:c],y[:c],w=ww[:c],kw=dict(kw),state_out=st)
    ld={bd:call(bd,"run",t[c:],y[c:],w=ww[c:],kw=dict(kw),state_in=st)["pred"] for bd in("rel","new")}
    return l,p,ld,c
print("clock step weight start | rms pred-level rows 12-300: 2.2.0, new | largest move of a forecast from scratch | loaded: first, largest move against 2.2.0 | rms 200 rows after load: 2.2.0, loaded, never")
for start in("known","heuristic"):
  for name,step,w in(("even",1,1),("even",3600,1),("even",1/60,1),("even",1,1000),("even",1,.001),("poisson",1,1),("poisson",3600,1)):
    a=[]
    for seed in range(3):
      l,p,ld,c=go(name,step,w,start,seed); f=lambda q,i,j:np.sqrt(np.nanmean((q[i:j]-l[i:j])**2))
      a.append([f(p["rel"],12,300),f(p["new"],12,300),np.nanmax(abs(p["new"]-p["rel"])),abs(ld["new"][0]-ld["rel"][0]).max(),np.nanmax(abs(ld["new"]-ld["rel"])),*[np.sqrt(np.nanmean((q[:200]-l[c:c+200])**2)) for q in(ld["rel"],ld["new"],p["new"][c:])],int(np.isnan(ld["new"]).sum())])
    a=np.array(a);print(name,f"{step:g}",w,start,"|",np.round(a[:,:2].mean(0),3),"|",f"{a[:,2].max():.3g}","|",f"{a[:,3].max():.3g} {a[:,4].max():.3g}","|",np.round(a[:,5:8].mean(0),3),int(a[:,8].sum()),flush=True)
